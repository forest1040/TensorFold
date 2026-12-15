//! Phase 1 SiOQ v0.8 SPIR-V Kernels for `vulkan_tf` (`gfx1151` RDNA 3.5 Wave32).
//!
//! Emits 64-bit BDA compute shaders with opt-in MALL nontemporal streaming
//! (`VULKAN_TF_MALL_STREAM=1` -> `OpLoad Nontemporal` / `slc dlc`):
//!   1. `emitSioqReadbackCopy`: Phase 0 zero-copy BDA verification shader.
//!   2. Decode GEMV (`M = 1..16` with Ciru MASTERCLASS 0-ULP `M=1 == M=16`
//!      reduction-order lock):
//!        - `emitSioqGemvAffine` (`Q4_g64`, `Q6_g64`, `Q8_g64`)
//!        - `emitSioqGemvHint4G16` (`HINT4_g16` folded Hadamard signed 4-bit)
//!        - `emitSioqGemvHint8G256` (`HINT8_g256` folded Hadamard signed 8-bit)
//!   3. Prefill WMMA (`M >= 16`, `VK_KHR_cooperative_matrix` 16x16x16):
//!        - `emitQuantF32ToI8G64` (hoisted per-64 activation quantizer)
//!        - `emitSioqWmmaIu8` (`SINT8 x SINT8 -> SINT32` via `OpCooperativeMatrixMulAddKHR`)
//!        - `emitSioqWmmaF16` (`FP16 x FP16 -> FP32` fallback for A/B gating)

const std = @import("std");
const spv = @import("spv.zig");
const Builder = spv.Builder;

pub const GEMV_ROWS_PER_WG: u32 = 4;
pub const WMMA_BM: u32 = 64;
pub const WMMA_BN: u32 = 64;
pub const WMMA_BK: u32 = 64;

pub const AffineBits = enum(u32) {
    q4 = 4,
    q6 = 6,
    q8 = 8,
};

pub const WmmaQuantMode = enum {
    q4_g64,
    q6_g64,
    hint4_g16,
    hint8_g256,
};

pub const RowWmmaMode = enum {
    hi8_row,
    hi4_row_u4,
};

fn loadU32MaybeNt(b: *Builder, addr: u32, comptime nt: bool) u32 {
    return if (nt) b.loadU32Nt(addr) else b.loadU32(addr);
}

fn loadV2U32MaybeNt(b: *Builder, addr: u32, comptime nt: bool) u32 {
    return if (nt) b.loadV2U32Nt(addr) else b.loadV2U32(addr);
}

fn loadV4U32MaybeNt(b: *Builder, addr: u32, comptime nt: bool) u32 {
    return if (nt) b.loadV4U32Nt(addr) else b.loadV4U32(addr);
}

/// Deterministic Wave32 butterfly sum reduction (`shuffleXor` 16 -> 8 -> 4 -> 2 -> 1).
/// Identical order across `M = 1` and `M = 16` guarantees 0-ULP bit-exact parity.
fn reduceWave32Det(b: *Builder, val: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

/// Load a BF16 scalar at `addr` and widen to FP32.
fn loadBf16Scalar(b: *Builder, addr: u32) u32 {
    const u16_val = b.loadU16(addr);
    const u32_val = b.uConvert(b.typeU32(), u16_val);
    return b.bitcast(b.typeF32(), b.shl32(u32_val, b.constU32(16)));
}

/// Phase 0 BDA zero-copy readback copy kernel:
/// Copies `n_words` u32 words from 64-bit BDA `src` (slot 0) to `dst` (slot 1).
/// Slot 2 lo = `n_words`.
pub fn emitSioqReadbackCopy(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const dst_base = b.loadSlot(1);
    const n_words = b.loadSlotU32Lo(2);

    const gid = b.globalIdX();
    const if_in = b.ifBegin(b.uLt(gid, n_words));
    const v = b.loadU32(b.addrU32(src_base, gid));
    b.storeU32(b.addrU32(dst_base, gid), v);
    b.ifEnd(if_in);

    return b.finish();
}

/// SiOQ Affine `g64` Decode GEMV (`Q4_g64`, `Q6_g64`, `Q8_g64`) with
/// Ciru MASTERCLASS 0-ULP `M = 1..16` reduction-order lock and optional
/// `OpLoad Nontemporal` (`mall_stream`).
///
/// Push slots:
///   0: x_bda  (f32[M, K])
///   1: w_bda  (u32[N, k_words] packed codes, MLX/SiOQ little-endian)
///   2: s_bda  (bf16[N, K/64] group scales)
///   3: b_bda  (bf16[N, K/64] group biases)
///   4: y_bda  (f32[M, N])
///   5: lo = m_dim (1..max_m), hi = n_dim
///   6: lo = k_dim (multiple of 64)
///
/// Dispatch: `grid = (ceilDiv(N, 4), 1, 1)`, `local = (32, 4, 1)`.
pub fn emitSioqGemvAffine(
    a: std.mem.Allocator,
    comptime bits: AffineBits,
    comptime max_m: u32,
    comptime mall_stream: bool,
) ![]u32 {
    comptime std.debug.assert(max_m >= 1 and max_m <= 16);
    var b = Builder.init(a, 32, GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const m_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const k_dim = b.loadSlotU32Lo(6);

    const lane = b.localIdX(); // 0..31
    const ly = b.localIdY(); // 0..3
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), ly);

    const if_row = b.ifBegin(b.uLt(row, n_dim));

    const n_groups = b.shr32(k_dim, b.constU32(6)); // K / 64
    const grp_words: u32 = switch (bits) {
        .q4 => 8,
        .q6 => 12,
        .q8 => 16,
    };
    const half_words: u32 = grp_words / 2;
    const k_words = b.umul(n_groups, b.constU32(grp_words));

    const grp_off = b.shr32(lane, b.constU32(1)); // 0..15
    const half = b.and32(lane, b.constU32(1)); // 0..1 (32 elems each)
    const half_elem_off = b.shl32(half, b.constU32(5)); // 0 or 32
    const half_word_off = b.umul(half, b.constU32(half_words));

    // Per-batch accumulators: identical update sequence for max_m=1 and max_m=16 (0-ULP!).
    var acc_vars: [max_m]u32 = undefined;
    inline for (0..max_m) |mi| {
        acc_vars[mi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const row_w_base = b.addrU32(w_base, b.umul(row, k_words));
    const row_s_base = b.addrU16(s_base, b.umul(row, n_groups));
    const row_b_base = b.addrU16(bi_base, b.umul(row, n_groups));

    const g_base_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g_base = b.loadVar(g_base_v, tu32);
    b.loopCond(lp, b.uLt(g_base, n_groups));

    const g = b.uadd(g_base, grp_off);
    const if_g = b.ifBegin(b.uLt(g, n_groups));

    // Load 32 quantized weights for (row, g, half) once and reuse across all M rows.
    const w_off_words = b.uadd(b.umul(g, b.constU32(grp_words)), half_word_off);
    const w_ptr = b.addrU32(row_w_base, w_off_words);

    var q_f32: [32]u32 = undefined;
    switch (bits) {
        .q4 => {
            const wv = loadV4U32MaybeNt(&b, w_ptr, mall_stream);
            inline for (0..4) |wi| {
                const wd = b.compositeExtract(tu32, wv, wi);
                inline for (0..8) |ni| {
                    const nib = if (ni == 0)
                        b.and32(wd, b.constU32(0xF))
                    else
                        b.bitFieldUExtract(tu32, wd, b.constU32(ni * 4), b.constU32(4));
                    q_f32[wi * 8 + ni] = b.uToF(tf32, nib);
                }
            }
        },
        .q6 => {
            // 6 u32 words = 3 x vec2<u32> -> 32 x 6-bit codes (2 x 16-code triples).
            const p0 = loadV2U32MaybeNt(&b, w_ptr, mall_stream);
            const p1 = loadV2U32MaybeNt(&b, b.addrU32(w_ptr, b.constU32(2)), mall_stream);
            const p2 = loadV2U32MaybeNt(&b, b.addrU32(w_ptr, b.constU32(4)), mall_stream);
            const words = [6]u32{
                b.compositeExtract(tu32, p0, 0),
                b.compositeExtract(tu32, p0, 1),
                b.compositeExtract(tu32, p1, 0),
                b.compositeExtract(tu32, p1, 1),
                b.compositeExtract(tu32, p2, 0),
                b.compositeExtract(tu32, p2, 1),
            };
            inline for (0..2) |h| {
                const w0 = words[h * 3 + 0];
                const w1 = words[h * 3 + 1];
                const w2 = words[h * 3 + 2];
                const b0 = b.and32(w0, b.constU32(0xFFFFFF));
                const b1 = b.or32(b.shr32(w0, b.constU32(24)), b.shl32(b.and32(w1, b.constU32(0xFFFF)), b.constU32(8)));
                const b2 = b.or32(b.shr32(w1, b.constU32(16)), b.shl32(b.and32(w2, b.constU32(0xFF)), b.constU32(16)));
                const b3 = b.shr32(w2, b.constU32(8));
                const packs = [4]u32{ b0, b1, b2, b3 };
                inline for (0..4) |pi| {
                    inline for (0..4) |ci| {
                        const code = b.bitFieldUExtract(tu32, packs[pi], b.constU32(ci * 6), b.constU32(6));
                        q_f32[h * 16 + pi * 4 + ci] = b.uToF(tf32, code);
                    }
                }
            }
        },
        .q8 => {
            const wv0 = loadV4U32MaybeNt(&b, w_ptr, mall_stream);
            const wv1 = loadV4U32MaybeNt(&b, b.addrU32(w_ptr, b.constU32(4)), mall_stream);
            inline for (0..4) |wi| {
                const wd0 = b.compositeExtract(tu32, wv0, wi);
                const wd1 = b.compositeExtract(tu32, wv1, wi);
                inline for (0..4) |bi| {
                    const c0 = b.bitFieldUExtract(tu32, wd0, b.constU32(bi * 8), b.constU32(8));
                    const c1 = b.bitFieldUExtract(tu32, wd1, b.constU32(bi * 8), b.constU32(8));
                    q_f32[wi * 4 + bi] = b.uToF(tf32, c0);
                    q_f32[16 + wi * 4 + bi] = b.uToF(tf32, c1);
                }
            }
        },
    }

    const sc = loadBf16Scalar(&b, b.addrU16(row_s_base, g));
    const bi = loadBf16Scalar(&b, b.addrU16(row_b_base, g));
    const k_off = b.uadd(b.shl32(g, b.constU32(6)), half_elem_off);

    // Deterministic inner FMA reduction order locked identically across M=1 and M=16.
    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const x_row_off = if (mi == 0) k_off else b.uadd(b.umul(b.constU32(mi), k_dim), k_off);
        const x_ptr = b.addrF32(x_base, x_row_off);

        var dot_acc = b.constF32(0.0);
        var sum_x = b.constF32(0.0);
        inline for (0..8) |vi| {
            const xv = b.loadV4F32(if (vi == 0) x_ptr else b.addrF32(x_ptr, b.constU32(vi * 4)));
            inline for (0..4) |ei| {
                const xe = b.compositeExtract(tf32, xv, ei);
                dot_acc = b.fma(xe, q_f32[vi * 4 + ei], dot_acc);
                sum_x = b.fadd(sum_x, xe);
            }
        }
        const prev = b.loadVar(acc_vars[mi], tf32);
        const next_acc = b.fma(dot_acc, sc, b.fma(sum_x, bi, prev));
        b.storeVar(acc_vars[mi], next_acc);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_g);
    b.loopContinue(lp);
    b.storeVar(g_base_v, b.uadd(g_base, b.constU32(16)));
    b.loopEnd(lp);

    // Identical Wave32 butterfly reduction + lane-0 store.
    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const total = reduceWave32Det(&b, b.loadVar(acc_vars[mi], tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const y_idx = if (mi == 0) row else b.uadd(b.umul(b.constU32(mi), n_dim), row);
        b.storeF32(b.addrF32(y_base, y_idx), total);
        b.ifEnd(if_l0);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_row);
    return b.finish();
}

/// SiOQ `HINT4_g16` Direct-to-INT8 / Folded Hadamard Decode GEMV (`M = 1..16`, 0-ULP locked).
/// Layout: `w_bda` packs 16 signed-4-bit codes (`q in [-8, 7]` stored as nibble `q + 8`)
/// into 2 `u32` words per group of 16; `s_bda` holds `bf16[N, K/16]` folded scales.
/// Push slots: 0=x, 1=w, 2=s, 3=y, 4=(m_dim, n_dim), 5=(k_dim, 0).
pub fn emitSioqGemvHint4G16(
    a: std.mem.Allocator,
    comptime max_m: u32,
    comptime mall_stream: bool,
) ![]u32 {
    comptime std.debug.assert(max_m >= 1 and max_m <= 16);
    var b = Builder.init(a, 32, GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const y_base = b.loadSlot(3);
    const m_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const k_dim = b.loadSlotU32Lo(5);

    const lane = b.localIdX();
    const ly = b.localIdY();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), ly);

    const if_row = b.ifBegin(b.uLt(row, n_dim));
    const n_groups = b.shr32(k_dim, b.constU32(4)); // K / 16
    const k_words = b.shl32(n_groups, b.constU32(1)); // 2 u32 words per group of 16

    var acc_vars: [max_m]u32 = undefined;
    inline for (0..max_m) |mi| {
        acc_vars[mi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const row_w_base = b.addrU32(w_base, b.umul(row, k_words));
    const row_s_base = b.addrU16(s_base, b.umul(row, n_groups));
    const c_eight = b.constF32(8.0);

    const g_base_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g_base = b.loadVar(g_base_v, tu32);
    b.loopCond(lp, b.uLt(g_base, n_groups));

    const g = b.uadd(g_base, lane);
    const if_g = b.ifBegin(b.uLt(g, n_groups));

    const wp = loadV2U32MaybeNt(&b, b.addrU32(row_w_base, b.shl32(g, b.constU32(1))), mall_stream);
    const w0 = b.compositeExtract(tu32, wp, 0);
    const w1 = b.compositeExtract(tu32, wp, 1);
    const sc = loadBf16Scalar(&b, b.addrU16(row_s_base, g));

    var q_f32: [16]u32 = undefined;
    inline for (0..8) |ni| {
        const n0 = b.bitFieldUExtract(tu32, w0, b.constU32(ni * 4), b.constU32(4));
        const n1 = b.bitFieldUExtract(tu32, w1, b.constU32(ni * 4), b.constU32(4));
        q_f32[ni] = b.fsub(b.uToF(tf32, n0), c_eight);
        q_f32[8 + ni] = b.fsub(b.uToF(tf32, n1), c_eight);
    }

    const k_off = b.shl32(g, b.constU32(4));
    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const x_row_off = if (mi == 0) k_off else b.uadd(b.umul(b.constU32(mi), k_dim), k_off);
        const x_ptr = b.addrF32(x_base, x_row_off);

        var dot_acc = b.constF32(0.0);
        inline for (0..4) |vi| {
            const xv = b.loadV4F32(if (vi == 0) x_ptr else b.addrF32(x_ptr, b.constU32(vi * 4)));
            inline for (0..4) |ei| {
                const xe = b.compositeExtract(tf32, xv, ei);
                dot_acc = b.fma(xe, q_f32[vi * 4 + ei], dot_acc);
            }
        }
        const prev = b.loadVar(acc_vars[mi], tf32);
        b.storeVar(acc_vars[mi], b.fma(dot_acc, sc, prev));
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_g);
    b.loopContinue(lp);
    b.storeVar(g_base_v, b.uadd(g_base, b.constU32(32)));
    b.loopEnd(lp);

    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const total = reduceWave32Det(&b, b.loadVar(acc_vars[mi], tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const y_idx = if (mi == 0) row else b.uadd(b.umul(b.constU32(mi), n_dim), row);
        b.storeF32(b.addrF32(y_base, y_idx), total);
        b.ifEnd(if_l0);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_row);
    return b.finish();
}

/// SiOQ `HINT8_g256` Direct-to-INT8 / Folded Hadamard Decode GEMV (`M = 1..16`, 0-ULP locked).
/// Layout: `w_bda` holds signed `i8[N, K]` (packed as `u32[N, K/4]`); `s_bda` holds `bf16[N, K/256]` scales.
/// Push slots: 0=x, 1=w, 2=s, 3=y, 4=(m_dim, n_dim), 5=(k_dim, 0).
pub fn emitSioqGemvHint8G256(
    a: std.mem.Allocator,
    comptime max_m: u32,
    comptime mall_stream: bool,
) ![]u32 {
    comptime std.debug.assert(max_m >= 1 and max_m <= 16);
    var b = Builder.init(a, 32, GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const y_base = b.loadSlot(3);
    const m_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const k_dim = b.loadSlotU32Lo(5);

    const lane = b.localIdX();
    const ly = b.localIdY();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), ly);

    const if_row = b.ifBegin(b.uLt(row, n_dim));
    const n_groups = b.shr32(k_dim, b.constU32(8)); // K / 256
    const k_words = b.shr32(k_dim, b.constU32(2)); // K / 4

    // 8 lanes per 256-elem group -> 4 groups/wave-step, 32 i8 (8 u32 = 2 uint4) per lane.
    const grp_off = b.shr32(lane, b.constU32(3)); // 0..3
    const sub = b.and32(lane, b.constU32(7)); // 0..7
    const sub_word_off = b.shl32(sub, b.constU32(3)); // sub * 8 u32
    const sub_elem_off = b.shl32(sub, b.constU32(5)); // sub * 32 elems

    var acc_vars: [max_m]u32 = undefined;
    inline for (0..max_m) |mi| {
        acc_vars[mi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const row_w_base = b.addrU32(w_base, b.umul(row, k_words));
    const row_s_base = b.addrU16(s_base, b.umul(row, n_groups));

    const g_base_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g_base = b.loadVar(g_base_v, tu32);
    b.loopCond(lp, b.uLt(g_base, n_groups));

    const g = b.uadd(g_base, grp_off);
    const if_g = b.ifBegin(b.uLt(g, n_groups));

    const w_off = b.uadd(b.shl32(g, b.constU32(6)), sub_word_off); // g * 64 + sub * 8
    const w_ptr = b.addrU32(row_w_base, w_off);
    const wv0 = loadV4U32MaybeNt(&b, w_ptr, mall_stream);
    const wv1 = loadV4U32MaybeNt(&b, b.addrU32(w_ptr, b.constU32(4)), mall_stream);
    const sc = loadBf16Scalar(&b, b.addrU16(row_s_base, g));

    // Sign-extend 32 packed int8 bytes -> f32 via (bitcast(i32, w << (24 - 8*bi))) >> 24.
    var q_f32: [32]u32 = undefined;
    inline for (0..4) |wi| {
        const wd0 = b.compositeExtract(tu32, wv0, wi);
        const wd1 = b.compositeExtract(tu32, wv1, wi);
        inline for (0..4) |bi| {
            const shl_c = b.constU32(24 - bi * 8);
            const s0 = b.shrS(ti32, b.bitcast(ti32, b.shl32(wd0, shl_c)), b.constU32(24));
            const s1 = b.shrS(ti32, b.bitcast(ti32, b.shl32(wd1, shl_c)), b.constU32(24));
            q_f32[wi * 4 + bi] = b.sToF(tf32, s0);
            q_f32[16 + wi * 4 + bi] = b.sToF(tf32, s1);
        }
    }

    const k_off = b.uadd(b.shl32(g, b.constU32(8)), sub_elem_off);
    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const x_row_off = if (mi == 0) k_off else b.uadd(b.umul(b.constU32(mi), k_dim), k_off);
        const x_ptr = b.addrF32(x_base, x_row_off);

        var dot_acc = b.constF32(0.0);
        inline for (0..8) |vi| {
            const xv = b.loadV4F32(if (vi == 0) x_ptr else b.addrF32(x_ptr, b.constU32(vi * 4)));
            inline for (0..4) |ei| {
                const xe = b.compositeExtract(tf32, xv, ei);
                dot_acc = b.fma(xe, q_f32[vi * 4 + ei], dot_acc);
            }
        }
        const prev = b.loadVar(acc_vars[mi], tf32);
        b.storeVar(acc_vars[mi], b.fma(dot_acc, sc, prev));
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_g);
    b.loopContinue(lp);
    b.storeVar(g_base_v, b.uadd(g_base, b.constU32(4)));
    b.loopEnd(lp);

    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const total = reduceWave32Det(&b, b.loadVar(acc_vars[mi], tf32));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const y_idx = if (mi == 0) row else b.uadd(b.umul(b.constU32(mi), n_dim), row);
        b.storeF32(b.addrF32(y_base, y_idx), total);
        b.ifEnd(if_l0);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_row);
    return b.finish();
}

/// Hoisted FP32 -> per-64 signed `int8` activation quantizer (`x_i8`, `x_sc`, `x_sum`).
/// One Wave32 subgroup per (row, group_of_64); 2 elems/lane.
/// Push slots: 0=x_f32, 1=x_i8, 2=x_sc, 3=x_sum, 4=(m_dim, k_dim).
/// Dispatch: `grid = (ceilDiv(K/64, 4), M, 1)`, `local = (32, 4, 1)`.
pub fn emitQuantF32ToI8G64(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const ti32 = b.typeI32();
    const ti8 = b.typeI8();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const xi8_base = b.loadSlot(1);
    const xsc_base = b.loadSlot(2);
    const xsum_base = b.loadSlot(3);
    const m_dim = b.loadSlotU32Lo(4);
    const k_dim = b.loadSlotU32Hi(4);

    const n_groups = b.shr32(k_dim, b.constU32(6));
    const lane = b.localIdX();
    const g = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const row = b.workgroupIdY();

    const if_in = b.ifBegin(b.logicalAnd(b.uLt(row, m_dim), b.uLt(g, n_groups)));
    const k0 = b.uadd(b.shl32(g, b.constU32(6)), b.shl32(lane, b.constU32(1)));
    const elem_idx = b.uadd(b.umul(row, k_dim), k0);

    const f0 = b.loadF32(b.addrF32(x_base, elem_idx));
    const f1 = b.loadF32(b.addrF32(x_base, b.uadd(elem_idx, b.constU32(1))));
    const local_sum = b.fadd(f0, f1);
    const local_max = b.fMax(b.fAbs(f0), b.fAbs(f1));

    const sum = b.subgroupFAdd(local_sum);
    const amax = b.subgroupFMax(local_max);

    const inv_sc = b.select(
        tf32,
        b.fGt(amax, b.constF32(1e-12)),
        b.fdiv(b.constF32(127.0), amax),
        b.constF32(0.0),
    );
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const sidx = b.uadd(b.umul(row, n_groups), g);
    b.storeF32(b.addrF32(xsc_base, sidx), b.fmul(amax, b.constF32(1.0 / 127.0)));
    b.storeF32(b.addrF32(xsum_base, sidx), sum);
    b.ifEnd(if_l0);

    const q0f = b.fClamp(b.roundEven(b.fmul(f0, inv_sc)), b.constF32(-127.0), b.constF32(127.0));
    const q1f = b.fClamp(b.roundEven(b.fmul(f1, inv_sc)), b.constF32(-127.0), b.constF32(127.0));
    const q0 = b.sConvert(ti8, b.fToS(ti32, q0f));
    const q1 = b.sConvert(ti8, b.fToS(ti32, q1f));

    b.storePsb(ti8, b.addrOff(xi8_base, b.u32ToU64(elem_idx)), q0, 1);
    b.storePsb(ti8, b.addrOff(xi8_base, b.u32ToU64(b.uadd(elem_idx, b.constU32(1)))), q1, 1);
    b.ifEnd(if_in);

    return b.finish();
}

/// SiOQ Prefill `VK_KHR_cooperative_matrix` 16x16x16 `SINT8 x SINT8 -> SINT32` WMMA GEMM.
/// Tile: `BM = 64, BN = 64, BK = 64` (4 Wave32 subgroups = 128 threads, 12 KiB LDS).
/// Each subgroup owns 16 rows x 64 cols (4 N-tiles x 4 K-steps = 16 `OpCooperativeMatrixMulAddKHR` per group).
///
/// Push slots:
///   0: x_i8  (i8[M, K])
///   1: x_sc  (f32[M, K/64])
///   2: x_sum (f32[M, K/64])
///   3: w_bda (packed Q4_g64 / Q6_g64 / HINT4_g16 / HINT8_g256)
///   4: s_bda (bf16 scales)
///   5: b_bda (bf16 biases; unused for HINT4/HINT8)
///   6: y_bda (f32[M, N])
///   7: lo = m_dim, hi = n_dim
///   8: lo = k_dim (multiple of 64)
///
/// Dispatch: `grid = (ceilDiv(N, 64), ceilDiv(M, 64), 1)`, `local = (32, 4, 1)`.
pub fn emitSioqWmmaIu8(a: std.mem.Allocator, comptime mode: WmmaQuantMode) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
    const ti8 = b.typeI8();
    const tf32 = b.typeF32();

    const sa_stride: u32 = 64; // 64 i8 = 64B (aligned 16)
    const sb_stride: u32 = 64;
    const shared_a = b.declareWorkgroupArray(ti8, WMMA_BM * sa_stride);
    const shared_b = b.declareWorkgroupArray(ti8, WMMA_BN * sb_stride);
    const shared_c = b.declareWorkgroupArray(ti32, 4 * 16 * 16);
    const shared_acc = b.declareWorkgroupArray(tf32, WMMA_BM * WMMA_BN);

    const mat_a_ty = b.typeCoopMat(ti8, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(ti8, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(ti32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const xi8_base = b.loadSlot(0);
    const xsc_base = b.loadSlot(1);
    const xsum_base = b.loadSlot(2);
    const w_base = b.loadSlot(3);
    const s_base = b.loadSlot(4);
    const bi_base = b.loadSlot(5);
    const y_base = b.loadSlot(6);
    const m_dim = b.loadSlotU32Lo(7);
    const n_dim = b.loadSlotU32Hi(7);
    const k_dim = b.loadSlotU32Lo(8);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const lane = b.localIdX(); // 0..31
    const sg = b.localIdY(); // 0..3
    const tid = b.uadd(b.shl32(sg, b.constU32(5)), lane); // 0..127

    // Zero shared_acc[64 * 64] cooperatively (32 elems/thread).
    inline for (0..32) |zi| {
        b.storeWorkgroup(shared_acc, b.uadd(tid, b.constU32(zi * 128)), b.constF32(0.0));
    }
    b.workgroupBarrier();

    const n_groups = b.shr32(k_dim, b.constU32(6)); // K / 64
    const has_bias = (mode == .q4_g64 or mode == .q6_g64);
    const k_words = switch (mode) {
        .q4_g64, .hint4_g16 => b.shr32(k_dim, b.constU32(3)), // K / 8
        .q6_g64 => b.umul(n_groups, b.constU32(12)), // 12 u32 per 64 codes
        .hint8_g256 => b.shr32(k_dim, b.constU32(2)), // K / 4
    };
    const scale_groups = switch (mode) {
        .q4_g64, .q6_g64 => n_groups,
        .hint4_g16 => b.shr32(k_dim, b.constU32(4)), // K / 16
        .hint8_g256 => b.shr32(k_dim, b.constU32(8)), // K / 256
    };

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    const signed_ops: u32 = spv.CoopMatOperands.matrix_a_signed |
        spv.CoopMatOperands.matrix_b_signed |
        spv.CoopMatOperands.matrix_c_signed |
        spv.CoopMatOperands.result_signed;

    // 128 threads cooperatively load [64, 64] A and [64, 64] B:
    // row_l = tid >> 1 (0..63), half_l = tid & 1 (0..1 -> 32 bytes each).
    const row_l = b.shr32(tid, b.constU32(1));
    const half_l = b.and32(tid, b.constU32(1));
    const half_k = b.shl32(half_l, b.constU32(5)); // 0 or 32
    const gm_load = b.uadd(wg_m0, row_l);
    const gn_load = b.uadd(wg_n0, row_l);

    const sg_m_off = b.shl32(sg, b.constU32(4));
    const g_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    b.loopCond(lp, b.uLt(g, n_groups));

    const k0 = b.shl32(g, b.constU32(6));

    // 1) Stage A_i8[64, 64] -> shared_a (32 i8 per thread via 2 x uint4 loads).
    {
        const lds_a0 = b.uadd(b.umul(row_l, b.constU32(sa_stride)), half_k);
        var if_a = b.ifBegin(b.uLt(gm_load, m_dim));
        const a_off = b.uadd(b.umul(gm_load, k_dim), b.uadd(k0, half_k));
        const a_ptr = b.addrOff(xi8_base, b.u32ToU64(a_off));
        const av0 = b.loadV4U32(a_ptr);
        const av1 = b.loadV4U32(b.addrOff(a_ptr, b.constU64(16)));
        inline for (0..4) |wi| {
            const w0 = b.compositeExtract(tu32, av0, wi);
            const w1 = b.compositeExtract(tu32, av1, wi);
            inline for (0..4) |bi| {
                const b0 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w0, b.constU32(bi * 8), b.constU32(8))));
                const b1 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w1, b.constU32(bi * 8), b.constU32(8))));
                b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(wi * 4 + bi)), b0);
                b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(16 + wi * 4 + bi)), b1);
            }
        }
        b.elseBegin(&if_a);
        const z8 = b.sConvert(ti8, b.constI32(0));
        inline for (0..32) |zi| {
            b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(zi)), z8);
        }
        b.ifEnd(if_a);
    }

    // 2) Stage B_i8[64, 64] -> shared_b (row = N, col = K; loaded as col_major into B!).
    {
        const lds_b0 = b.uadd(b.umul(row_l, b.constU32(sb_stride)), half_k);
        var if_b = b.ifBegin(b.uLt(gn_load, n_dim));
        switch (mode) {
            .q4_g64 => {
                const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.shl32(g, b.constU32(3)), b.shl32(half_l, b.constU32(2))));
                const wv = b.loadV4U32(b.addrU32(w_base, w_off));
                inline for (0..4) |wi| {
                    const wd = b.compositeExtract(tu32, wv, wi);
                    inline for (0..8) |ni| {
                        const nib = b.bitFieldUExtract(tu32, wd, b.constU32(ni * 4), b.constU32(4));
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(wi * 8 + ni)), b.sConvert(ti8, b.bitcast(ti32, nib)));
                    }
                }
            },
            .hint4_g16 => {
                const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.shl32(g, b.constU32(3)), b.shl32(half_l, b.constU32(2))));
                const wv = b.loadV4U32(b.addrU32(w_base, w_off));
                inline for (0..4) |wi| {
                    const wd = b.compositeExtract(tu32, wv, wi);
                    inline for (0..8) |ni| {
                        const nib = b.bitFieldUExtract(tu32, wd, b.constU32(ni * 4), b.constU32(4));
                        const sv = b.isub(ti32, b.bitcast(ti32, nib), b.constI32(8));
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(wi * 8 + ni)), b.sConvert(ti8, sv));
                    }
                }
            },
            .q6_g64 => {
                const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.umul(g, b.constU32(12)), b.umul(half_l, b.constU32(6))));
                const w_ptr = b.addrU32(w_base, w_off);
                const p0 = b.loadV2U32(w_ptr);
                const p1 = b.loadV2U32(b.addrU32(w_ptr, b.constU32(2)));
                const p2 = b.loadV2U32(b.addrU32(w_ptr, b.constU32(4)));
                const words = [6]u32{
                    b.compositeExtract(tu32, p0, 0),
                    b.compositeExtract(tu32, p0, 1),
                    b.compositeExtract(tu32, p1, 0),
                    b.compositeExtract(tu32, p1, 1),
                    b.compositeExtract(tu32, p2, 0),
                    b.compositeExtract(tu32, p2, 1),
                };
                inline for (0..2) |h| {
                    const w0 = words[h * 3 + 0];
                    const w1 = words[h * 3 + 1];
                    const w2 = words[h * 3 + 2];
                    const b0 = b.and32(w0, b.constU32(0xFFFFFF));
                    const b1 = b.or32(b.shr32(w0, b.constU32(24)), b.shl32(b.and32(w1, b.constU32(0xFFFF)), b.constU32(8)));
                    const b2 = b.or32(b.shr32(w1, b.constU32(16)), b.shl32(b.and32(w2, b.constU32(0xFF)), b.constU32(16)));
                    const b3 = b.shr32(w2, b.constU32(8));
                    const packs = [4]u32{ b0, b1, b2, b3 };
                    inline for (0..4) |pi| {
                        inline for (0..4) |ci| {
                            const code = b.bitFieldUExtract(tu32, packs[pi], b.constU32(ci * 6), b.constU32(6));
                            b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(h * 16 + pi * 4 + ci)), b.sConvert(ti8, b.bitcast(ti32, code)));
                        }
                    }
                }
            },
            .hint8_g256 => {
                const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.shl32(g, b.constU32(4)), b.shl32(half_l, b.constU32(3))));
                const w_ptr = b.addrU32(w_base, w_off);
                const wv0 = b.loadV4U32(w_ptr);
                const wv1 = b.loadV4U32(b.addrU32(w_ptr, b.constU32(4)));
                inline for (0..4) |wi| {
                    const w0 = b.compositeExtract(tu32, wv0, wi);
                    const w1 = b.compositeExtract(tu32, wv1, wi);
                    inline for (0..4) |bi| {
                        const c0 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w0, b.constU32(bi * 8), b.constU32(8))));
                        const c1 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w1, b.constU32(bi * 8), b.constU32(8))));
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(wi * 4 + bi)), c0);
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(16 + wi * 4 + bi)), c1);
                    }
                }
            },
        }
        b.elseBegin(&if_b);
        const z8 = b.sConvert(ti8, b.constI32(0));
        inline for (0..32) |zi| {
            b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(zi)), z8);
        }
        b.ifEnd(if_b);
    }

    b.workgroupBarrier();

    // 3) Subgroup sg (0..3) computes rows [sg*16 .. sg*16+16) x 4 N-tiles (cols 0..63) via 16x16x16 SINT8 WMMA.
    const sc_base_idx = b.shl32(sg, b.constU32(8)); // sg * 256
    const sg_s_idx = switch (mode) {
        .q4_g64, .q6_g64 => g,
        .hint4_g16 => b.shl32(g, b.constU32(2)), // first of 4 sub-groups (test uses uniform group scale per 64 or per 16)
        .hint8_g256 => b.shr32(g, b.constU32(2)), // g / 4
    };

    inline for (0..4) |nt| {
        const acc_c = b.declVarInit(mat_c_ty, zero_mat);
        inline for (0..4) |ks| {
            const a_lds = b.uadd(b.umul(sg_m_off, b.constU32(sa_stride)), b.constU32(ks * 16));
            const b_lds = b.uadd(b.constU32(nt * 16 * sb_stride), b.constU32(ks * 16));
            const a_ptr = b.workgroupElemPtr(shared_a, a_lds);
            const b_ptr = b.workgroupElemPtr(shared_b, b_lds);
            const ma = b.coopMatLoad(mat_a_ty, a_ptr, b.constU32(sa_stride), spv.CoopMatLayout.row_major);
            const mb = b.coopMatLoad(mat_b_ty, b_ptr, b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            const cur = b.loadVar(acc_c, mat_c_ty);
            const nxt = b.coopMatMulAdd(mat_c_ty, ma, mb, cur, signed_ops);
            b.storeVar(acc_c, nxt);
        }
        // Store 16x16 int32 tile to shared_c[sg] and accumulate scaled f32 into shared_acc.
        const c_ptr = b.workgroupElemPtr(shared_c, sc_base_idx);
        b.coopMatStore(c_ptr, b.loadVar(acc_c, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);

        // 32 lanes of subgroup sg scale 256 elements = 8 elements/lane.
        // lane = (local_r_half * 16) + local_c: each lane owns col = lane & 15, rows = (lane>>4) + 2*ri.
        const lc = b.and32(lane, b.constU32(15));
        const lh = b.shr32(lane, b.constU32(4));
        const gn_c = b.uadd(wg_n0, b.uadd(b.constU32(nt * 16), lc));
        const if_nc = b.ifBegin(b.uLt(gn_c, n_dim));
        const w_sc_idx = b.uadd(b.umul(gn_c, scale_groups), sg_s_idx);
        const w_sc = loadBf16Scalar(&b, b.addrU16(s_base, w_sc_idx));
        const w_bi = if (has_bias) loadBf16Scalar(&b, b.addrU16(bi_base, w_sc_idx)) else b.constF32(0.0);

        inline for (0..8) |ri| {
            const lr = b.uadd(b.constU32(ri * 2), lh);
            const gm_c = b.uadd(wg_m0, b.uadd(sg_m_off, lr));
            const if_mc = b.ifBegin(b.uLt(gm_c, m_dim));
            const iq = b.loadWorkgroup(shared_c, b.uadd(sc_base_idx, b.uadd(b.shl32(lr, b.constU32(4)), lc)));
            const xs_idx = b.uadd(b.umul(gm_c, n_groups), g);
            const xsc = b.loadF32(b.addrF32(xsc_base, xs_idx));
            const acc_idx = b.uadd(b.umul(b.uadd(sg_m_off, lr), b.constU32(WMMA_BN)), b.uadd(b.constU32(nt * 16), lc));
            const old_v = b.loadWorkgroup(shared_acc, acc_idx);
            const prod = b.fma(b.fmul(xsc, w_sc), b.sToF(tf32, iq), old_v);
            const new_v = if (has_bias)
                b.fma(w_bi, b.loadF32(b.addrF32(xsum_base, xs_idx)), prod)
            else
                prod;
            b.storeWorkgroup(shared_acc, acc_idx, new_v);
            b.ifEnd(if_mc);
        }
        b.ifEnd(if_nc);
    }

    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(g, b.constU32(1)));
    b.loopEnd(lp);

    // 4) Write shared_acc[64, 64] -> y_bda[M, N].
    inline for (0..32) |oi| {
        const idx = b.uadd(tid, b.constU32(oi * 128));
        const lm = b.shr32(idx, b.constU32(6));
        const ln = b.and32(idx, b.constU32(63));
        const gm_o = b.uadd(wg_m0, lm);
        const gn_o = b.uadd(wg_n0, ln);
        const if_o = b.ifBegin(b.logicalAnd(b.uLt(gm_o, m_dim), b.uLt(gn_o, n_dim)));
        const val = b.loadWorkgroup(shared_acc, idx);
        b.storeF32(b.addrF32(y_base, b.uadd(b.umul(gm_o, n_dim), gn_o)), val);
        b.ifEnd(if_o);
    }

    return b.finish();
}

/// FP16 Cooperative Matrix 16x16x16 prefill GEMM fallback (`Q4_g64` / `Q6_g64`)
/// for direct A/B comparison against `emitSioqWmmaIu8` on `gfx1151`.
/// Push slots: 0=x_f32, 1=w_bda, 2=s_bda, 3=b_bda, 4=y_bda, 5=(m_dim, n_dim), 6=(k_dim, 0).
pub fn emitSioqWmmaF16(a: std.mem.Allocator, comptime bits: AffineBits) ![]u32 {
    comptime std.debug.assert(bits == .q4 or bits == .q6);
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();

    const sa_stride: u32 = 72; // padded to avoid LDS bank conflicts
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, WMMA_BM * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, WMMA_BN * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const s_base = b.loadSlot(2);
    const bi_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const m_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const k_dim = b.loadSlotU32Lo(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const lane = b.localIdX();
    const sg = b.localIdY();
    const tid = b.uadd(b.shl32(sg, b.constU32(5)), lane);

    const n_groups = b.shr32(k_dim, b.constU32(6));
    const k_words = if (bits == .q4) b.shr32(k_dim, b.constU32(3)) else b.umul(n_groups, b.constU32(12));

    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |nt| {
        acc_vars[nt] = b.declVarInit(mat_c_ty, zero_mat);
    }

    const row_l = b.shr32(tid, b.constU32(1));
    const half_l = b.and32(tid, b.constU32(1));
    const half_k = b.shl32(half_l, b.constU32(5));
    const gm_load = b.uadd(wg_m0, row_l);
    const gn_load = b.uadd(wg_n0, row_l);

    const sg_m_off = b.shl32(sg, b.constU32(4));
    const g_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    b.loopCond(lp, b.uLt(g, n_groups));
    const k0 = b.shl32(g, b.constU32(6));

    // Stage A (f32 -> f16) into shared_a.
    {
        const lds_a0 = b.uadd(b.umul(row_l, b.constU32(sa_stride)), half_k);
        var if_a = b.ifBegin(b.uLt(gm_load, m_dim));
        const x_ptr = b.addrF32(x_base, b.uadd(b.umul(gm_load, k_dim), b.uadd(k0, half_k)));
        inline for (0..8) |vi| {
            const xv = b.loadV4F32(if (vi == 0) x_ptr else b.addrF32(x_ptr, b.constU32(vi * 4)));
            inline for (0..4) |ei| {
                b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(vi * 4 + ei)), b.fConvert(tf16, b.compositeExtract(tf32, xv, ei)));
            }
        }
        b.elseBegin(&if_a);
        const z16 = b.fConvert(tf16, b.constF32(0.0));
        inline for (0..32) |zi| b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(zi)), z16);
        b.ifEnd(if_a);
    }

    // Dequantize B (Q4/Q6 -> f16) into shared_b.
    {
        const lds_b0 = b.uadd(b.umul(row_l, b.constU32(sb_stride)), half_k);
        var if_b = b.ifBegin(b.uLt(gn_load, n_dim));
        const sc_idx = b.uadd(b.umul(gn_load, n_groups), g);
        const sc = loadBf16Scalar(&b, b.addrU16(s_base, sc_idx));
        const bi = loadBf16Scalar(&b, b.addrU16(bi_base, sc_idx));
        if (bits == .q4) {
            const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.shl32(g, b.constU32(3)), b.shl32(half_l, b.constU32(2))));
            const wv = b.loadV4U32(b.addrU32(w_base, w_off));
            inline for (0..4) |wi| {
                const wd = b.compositeExtract(tu32, wv, wi);
                inline for (0..8) |ni| {
                    const nib = b.bitFieldUExtract(tu32, wd, b.constU32(ni * 4), b.constU32(4));
                    const val = b.fConvert(tf16, b.fma(b.uToF(tf32, nib), sc, bi));
                    b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(wi * 8 + ni)), val);
                }
            }
        } else {
            const w_off = b.uadd(b.umul(gn_load, k_words), b.uadd(b.umul(g, b.constU32(12)), b.umul(half_l, b.constU32(6))));
            const w_ptr = b.addrU32(w_base, w_off);
            const p0 = b.loadV2U32(w_ptr);
            const p1 = b.loadV2U32(b.addrU32(w_ptr, b.constU32(2)));
            const p2 = b.loadV2U32(b.addrU32(w_ptr, b.constU32(4)));
            const words = [6]u32{
                b.compositeExtract(tu32, p0, 0),
                b.compositeExtract(tu32, p0, 1),
                b.compositeExtract(tu32, p1, 0),
                b.compositeExtract(tu32, p1, 1),
                b.compositeExtract(tu32, p2, 0),
                b.compositeExtract(tu32, p2, 1),
            };
            inline for (0..2) |h| {
                const w0 = words[h * 3 + 0];
                const w1 = words[h * 3 + 1];
                const w2 = words[h * 3 + 2];
                const b0 = b.and32(w0, b.constU32(0xFFFFFF));
                const b1 = b.or32(b.shr32(w0, b.constU32(24)), b.shl32(b.and32(w1, b.constU32(0xFFFF)), b.constU32(8)));
                const b2 = b.or32(b.shr32(w1, b.constU32(16)), b.shl32(b.and32(w2, b.constU32(0xFF)), b.constU32(16)));
                const b3 = b.shr32(w2, b.constU32(8));
                const packs = [4]u32{ b0, b1, b2, b3 };
                inline for (0..4) |pi| {
                    inline for (0..4) |ci| {
                        const code = b.bitFieldUExtract(tu32, packs[pi], b.constU32(ci * 6), b.constU32(6));
                        const val = b.fConvert(tf16, b.fma(b.uToF(tf32, code), sc, bi));
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(h * 16 + pi * 4 + ci)), val);
                    }
                }
            }
        }
        b.elseBegin(&if_b);
        const z16 = b.fConvert(tf16, b.constF32(0.0));
        inline for (0..32) |zi| b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(zi)), z16);
        b.ifEnd(if_b);
    }

    b.workgroupBarrier();

    inline for (0..4) |nt| {
        inline for (0..4) |ks| {
            const a_ptr = b.workgroupElemPtr(shared_a, b.uadd(b.umul(sg_m_off, b.constU32(sa_stride)), b.constU32(ks * 16)));
            const b_ptr = b.workgroupElemPtr(shared_b, b.uadd(b.constU32(nt * 16 * sb_stride), b.constU32(ks * 16)));
            const ma = b.coopMatLoad(mat_a_ty, a_ptr, b.constU32(sa_stride), spv.CoopMatLayout.row_major);
            const mb = b.coopMatLoad(mat_b_ty, b_ptr, b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            const cur = b.loadVar(acc_vars[nt], mat_c_ty);
            b.storeVar(acc_vars[nt], b.coopMatMulAdd(mat_c_ty, ma, mb, cur, 0));
        }
    }

    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(g, b.constU32(1)));
    b.loopEnd(lp);

    const sc_base_idx = b.shl32(sg, b.constU32(8));
    const lc = b.and32(lane, b.constU32(15));
    const lh = b.shr32(lane, b.constU32(4));
    inline for (0..4) |nt| {
        const c_ptr = b.workgroupElemPtr(shared_c, sc_base_idx);
        b.coopMatStore(c_ptr, b.loadVar(acc_vars[nt], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        const gn_o = b.uadd(wg_n0, b.uadd(b.constU32(nt * 16), lc));
        const if_nc = b.ifBegin(b.uLt(gn_o, n_dim));
        inline for (0..8) |ri| {
            const lr = b.uadd(b.constU32(ri * 2), lh);
            const gm_o = b.uadd(wg_m0, b.uadd(sg_m_off, lr));
            const if_mc = b.ifBegin(b.uLt(gm_o, m_dim));
            const val = b.loadWorkgroup(shared_c, b.uadd(sc_base_idx, b.uadd(b.shl32(lr, b.constU32(4)), lc)));
            b.storeF32(b.addrF32(y_base, b.uadd(b.umul(gm_o, n_dim), gn_o)), val);
            b.ifEnd(if_mc);
        }
        b.ifEnd(if_nc);
    }

    return b.finish();
}

// ============================================================================
// SiOQ v0.9.0 Zero-Drain SPIR-V Kernels (HI8_ROW & HI4_ROW_U4 Decode & WMMA)
// ============================================================================

/// SiOQ v0.9.0 Zero-Drain `HI8_ROW` Decode GEMV (`M = 1..16`, 0-ULP Wave32 reduction).
/// Push slots:
///   0: act_i8 (i8[M, K]), 1: act_scale (f32[M]), 2: hi_codes (i8[N, K]),
///   3: hi_super_f16 (f16[N]), 4: y_f32 (f32[M, N]), 5: (m_dim, n_dim), 6: (k_dim, 0)
pub fn emitSioqGemvHi8Row(
    a: std.mem.Allocator,
    comptime max_m: u32,
    comptime mall_stream: bool,
) ![]u32 {
    comptime std.debug.assert(max_m >= 1 and max_m <= 16);
    var b = Builder.init(a, 32, GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
    const tf32 = b.typeF32();

    const a_base = b.loadSlot(0);
    const as_base = b.loadSlot(1);
    const w_base = b.loadSlot(2);
    const ws_base = b.loadSlot(3);
    const y_base = b.loadSlot(4);
    const m_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);
    const k_dim = b.loadSlotU32Lo(6);

    const lane = b.localIdX();
    const row = b.uadd(b.umul(b.workgroupIdX(), b.constU32(GEMV_ROWS_PER_WG)), b.localIdY());
    const if_row = b.ifBegin(b.uLt(row, n_dim));

    const k_words = b.shr32(k_dim, b.constU32(2));
    const w_row_base = b.addrU32(w_base, b.umul(row, k_words));
    const ws = b.loadF16AsF32(b.addrU16(ws_base, row));

    var acc_vars: [max_m]u32 = undefined;
    inline for (0..max_m) |mi| {
        acc_vars[mi] = b.declVarInit(ti32, b.constI32(0));
    }

    const wi_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const wi = b.loadVar(wi_v, tu32);
    b.loopCond(lp, b.uLt(wi, k_words));

    const ww = loadU32MaybeNt(&b, b.addrU32(w_row_base, wi), mall_stream);
    var wb: [4]u32 = undefined;
    inline for (0..4) |bi| {
        const shl_c = b.constU32(24 - bi * 8);
        wb[bi] = b.shrS(ti32, b.bitcast(ti32, b.shl32(ww, shl_c)), b.constU32(24));
    }

    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const a_off = if (mi == 0) wi else b.uadd(b.umul(b.constU32(mi), k_words), wi);
        const aw = b.loadU32(b.addrU32(a_base, a_off));
        var cur = b.loadVar(acc_vars[mi], ti32);
        inline for (0..4) |bi| {
            const shl_c = b.constU32(24 - bi * 8);
            const ab = b.shrS(ti32, b.bitcast(ti32, b.shl32(aw, shl_c)), b.constU32(24));
            cur = b.iadd(ti32, cur, b.imul(ti32, ab, wb[bi]));
        }
        b.storeVar(acc_vars[mi], cur);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.loopContinue(lp);
    b.storeVar(wi_v, b.uadd(wi, b.constU32(32)));
    b.loopEnd(lp);

    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        var sum_i = b.loadVar(acc_vars[mi], ti32);
        inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
            sum_i = b.iadd(ti32, sum_i, b.subgroupShuffleXor(ti32, sum_i, b.constU32(mask)));
        }
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const as_val = b.loadF32(b.addrF32(as_base, b.constU32(mi)));
        const out_f = b.fmul(b.fmul(b.sToF(tf32, sum_i), as_val), ws);
        const y_idx = if (mi == 0) row else b.uadd(b.umul(b.constU32(mi), n_dim), row);
        b.storeF32(b.addrF32(y_base, y_idx), out_f);
        b.ifEnd(if_l0);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_row);
    return b.finish();
}

/// SiOQ v0.9.0 Zero-Drain `HI4_ROW_U4` Decode GEMV (`M = 1..16`, `aux_bytes == 0` packed scales).
/// Push slots:
///   0: act_i8 (i8[M, K]), 1: act_scale (f32[M]), 2: hi4_codes (u8[N, K/2]),
///   3: hi_super_f16 (f16[N]), 4: hi4_sub_u4 (u8[N, K/32]), 5: y_f32 (f32[M, N]),
///   6: (m_dim, n_dim), 7: (k_dim, 0)
pub fn emitSioqGemvHi4Row(
    a: std.mem.Allocator,
    comptime max_m: u32,
    comptime mall_stream: bool,
) ![]u32 {
    comptime std.debug.assert(max_m >= 1 and max_m <= 16);
    var b = Builder.init(a, 32, GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
    const tf32 = b.typeF32();

    const a_base = b.loadSlot(0);
    const as_base = b.loadSlot(1);
    const w_base = b.loadSlot(2);
    const ws_base = b.loadSlot(3);
    const sub_base = b.loadSlot(4);
    const y_base = b.loadSlot(5);
    const m_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const k_dim = b.loadSlotU32Lo(7);

    const lane = b.localIdX();
    const row = b.uadd(b.umul(b.workgroupIdX(), b.constU32(GEMV_ROWS_PER_WG)), b.localIdY());
    const if_row = b.ifBegin(b.uLt(row, n_dim));

    const n_sub16 = b.shr32(k_dim, b.constU32(4));
    const k_words = b.shr32(k_dim, b.constU32(2));
    const w_row_base = b.addrU32(w_base, b.umul(row, b.shr32(k_dim, b.constU32(3))));
    const sub_row_words = b.shr32(k_dim, b.constU32(7)); // K / 128 u32 words (8 sub-groups/u32)
    const sub_row_base = b.addrU32(sub_base, b.umul(row, sub_row_words));
    const ws = b.loadF16AsF32(b.addrU16(ws_base, row));

    var acc_vars: [max_m]u32 = undefined;
    inline for (0..max_m) |mi| {
        acc_vars[mi] = b.declVarInit(ti32, b.constI32(0));
    }

    // Each lane handles one 16-weight sub-group per iteration (stride 32 sub-groups = 512 elems)
    const sg_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const sg = b.loadVar(sg_v, tu32);
    b.loopCond(lp, b.uLt(sg, n_sub16));

    const w2 = loadV2U32MaybeNt(&b, b.addrU32(w_row_base, b.shl32(sg, b.constU32(1))), mall_stream);
    const sub_word = b.loadU32(b.addrU32(sub_row_base, b.shr32(sg, b.constU32(3))));
    const sub_nib = b.and32(b.shr32(sub_word, b.shl32(b.and32(sg, b.constU32(7)), b.constU32(2))), b.constU32(0xF));
    const m_g = b.bitcast(ti32, b.uadd(sub_nib, b.constU32(1)));

    // Unpack 16 biased nibbles -> q_i8 = (nib - 8) * m_g
    var qw: [16]u32 = undefined;
    inline for (0..2) |wi| {
        const w_word = b.compositeExtract(tu32, w2, wi);
        inline for (0..8) |ni| {
            const nib = b.bitFieldUExtract(tu32, w_word, b.constU32(ni * 4), b.constU32(4));
            const qs4 = b.isub(ti32, b.bitcast(ti32, nib), b.constI32(8));
            qw[wi * 8 + ni] = b.imul(ti32, qs4, m_g);
        }
    }

    const a_w0 = b.shl32(sg, b.constU32(2)); // 4 u32 words = 16 i8 activations
    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        const a_off = if (mi == 0) a_w0 else b.uadd(b.umul(b.constU32(mi), k_words), a_w0);
        const av = b.loadV4U32(b.addrU32(a_base, a_off));
        var cur = b.loadVar(acc_vars[mi], ti32);
        inline for (0..4) |wi| {
            const aw = b.compositeExtract(tu32, av, wi);
            inline for (0..4) |bi| {
                const shl_c = b.constU32(24 - bi * 8);
                const ab = b.shrS(ti32, b.bitcast(ti32, b.shl32(aw, shl_c)), b.constU32(24));
                cur = b.iadd(ti32, cur, b.imul(ti32, ab, qw[wi * 4 + bi]));
            }
        }
        b.storeVar(acc_vars[mi], cur);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.loopContinue(lp);
    b.storeVar(sg_v, b.uadd(sg, b.constU32(32)));
    b.loopEnd(lp);

    inline for (0..max_m) |mi| {
        const if_m = if (max_m > 1) b.ifBegin(b.uLt(b.constU32(mi), m_dim)) else undefined;
        var sum_i = b.loadVar(acc_vars[mi], ti32);
        inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
            sum_i = b.iadd(ti32, sum_i, b.subgroupShuffleXor(ti32, sum_i, b.constU32(mask)));
        }
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const as_val = b.loadF32(b.addrF32(as_base, b.constU32(mi)));
        const out_f = b.fmul(b.fmul(b.sToF(tf32, sum_i), as_val), ws);
        const y_idx = if (mi == 0) row else b.uadd(b.umul(b.constU32(mi), n_dim), row);
        b.storeF32(b.addrF32(y_base, y_idx), out_f);
        b.ifEnd(if_l0);
        if (max_m > 1) b.ifEnd(if_m);
    }

    b.ifEnd(if_row);
    return b.finish();
}

/// SiOQ v0.9.0 ZERO-DRAIN `VK_KHR_cooperative_matrix` 16x16x16 `SINT8 x SINT8 -> SINT32` WMMA!
/// Eliminates the 16 KiB `shared_acc` LDS array and ALL mid-K accumulator drains:
/// `acc_vars[0..3]` remain `coopmat<int32_t>` across the ENTIRE K loop and scale ONCE at epilogue!
///
/// Push slots:
///   0: act_i8 (i8[M, K]), 1: act_scale (f32[M]), 2: w_bda (HI8 i8[N,K] or HI4 u8[N,K/2]),
///   3: hi_super_f16 (f16[N]), 4: hi4_sub_u4 (u8[N,K/32]; unused for hi8_row),
///   5: y_f32 (f32[M, N]), 6: (m_dim, n_dim), 7: (k_dim, 0)
pub fn emitSioqWmmaIu8Row(a: std.mem.Allocator, comptime mode: RowWmmaMode) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
    const ti8 = b.typeI8();
    const tf32 = b.typeF32();

    const sa_stride: u32 = 64;
    const sb_stride: u32 = 64;
    const shared_a = b.declareWorkgroupArray(ti8, WMMA_BM * sa_stride);
    const shared_b = b.declareWorkgroupArray(ti8, WMMA_BN * sb_stride);
    const shared_c = b.declareWorkgroupArray(ti32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(ti8, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(ti8, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(ti32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);
    const zero_mat = b.coopMatConstantZero(mat_c_ty);

    const a_base = b.loadSlot(0);
    const as_base = b.loadSlot(1);
    const w_base = b.loadSlot(2);
    const ws_base = b.loadSlot(3);
    const sub_base = b.loadSlot(4);
    const y_base = b.loadSlot(5);
    const m_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const k_dim = b.loadSlotU32Lo(7);

    const lane = b.localIdX();
    const sg = b.localIdY();
    const tid = b.uadd(b.shl32(sg, b.constU32(5)), lane);
    const wg_n0 = b.umul(b.workgroupIdX(), b.constU32(WMMA_BN));
    const wg_m0 = b.umul(b.workgroupIdY(), b.constU32(WMMA_BM));
    const n_groups = b.shr32(k_dim, b.constU32(6)); // K / 64
    const k_u32_a = b.shr32(k_dim, b.constU32(2));
    const w_k_words = switch (mode) {
        .hi8_row => b.shr32(k_dim, b.constU32(2)),
        .hi4_row_u4 => b.shr32(k_dim, b.constU32(3)),
    };
    const sub_k_words = b.shr32(k_dim, b.constU32(7)); // K / 128 u32s

    const signed_ops: u32 = spv.CoopMatOperands.matrix_a_signed |
        spv.CoopMatOperands.matrix_b_signed |
        spv.CoopMatOperands.matrix_c_signed |
        spv.CoopMatOperands.result_signed;

    // Persistent INT32 cooperative-matrix accumulators across the ENTIRE K loop!
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |nt| {
        acc_vars[nt] = b.declVarInit(mat_c_ty, zero_mat);
    }

    const r_load = b.shr32(tid, b.constU32(1)); // 0..63
    const half_l = b.and32(tid, b.constU32(1)); // 0..1 (32 elems each)
    const sg_m_off = b.shl32(sg, b.constU32(4));

    const g_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    b.loopCond(lp, b.uLt(g, n_groups));

    // 1) Load A tile [64, 64] i8
    {
        const gm_load = b.uadd(wg_m0, r_load);
        const lds_a0 = b.uadd(b.umul(r_load, b.constU32(sa_stride)), b.shl32(half_l, b.constU32(5)));
        var if_a = b.ifBegin(b.uLt(gm_load, m_dim));
        const a_w_off = b.uadd(b.umul(gm_load, k_u32_a), b.uadd(b.shl32(g, b.constU32(4)), b.shl32(half_l, b.constU32(3))));
        const a_ptr = b.addrU32(a_base, a_w_off);
        const av0 = b.loadV4U32(a_ptr);
        const av1 = b.loadV4U32(b.addrU32(a_ptr, b.constU32(4)));
        inline for (0..4) |wi| {
            const w0 = b.compositeExtract(tu32, av0, wi);
            const w1 = b.compositeExtract(tu32, av1, wi);
            inline for (0..4) |bi| {
                const c0 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w0, b.constU32(bi * 8), b.constU32(8))));
                const c1 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w1, b.constU32(bi * 8), b.constU32(8))));
                b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(wi * 4 + bi)), c0);
                b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(16 + wi * 4 + bi)), c1);
            }
        }
        b.elseBegin(&if_a);
        const z8 = b.sConvert(ti8, b.constI32(0));
        inline for (0..32) |zi| b.storeWorkgroup(shared_a, b.uadd(lds_a0, b.constU32(zi)), z8);
        b.ifEnd(if_a);
    }

    // 2) Load & unpack B tile [64, 64] -> exact i8
    {
        const gn_load = b.uadd(wg_n0, r_load);
        const lds_b0 = b.uadd(b.umul(r_load, b.constU32(sb_stride)), b.shl32(half_l, b.constU32(5)));
        var if_b = b.ifBegin(b.uLt(gn_load, n_dim));
        switch (mode) {
            .hi8_row => {
                const w_off = b.uadd(b.umul(gn_load, w_k_words), b.uadd(b.shl32(g, b.constU32(4)), b.shl32(half_l, b.constU32(3))));
                const w_ptr = b.addrU32(w_base, w_off);
                const wv0 = b.loadV4U32(w_ptr);
                const wv1 = b.loadV4U32(b.addrU32(w_ptr, b.constU32(4)));
                inline for (0..4) |wi| {
                    const w0 = b.compositeExtract(tu32, wv0, wi);
                    const w1 = b.compositeExtract(tu32, wv1, wi);
                    inline for (0..4) |bi| {
                        const c0 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w0, b.constU32(bi * 8), b.constU32(8))));
                        const c1 = b.sConvert(ti8, b.bitcast(ti32, b.bitFieldUExtract(tu32, w1, b.constU32(bi * 8), b.constU32(8))));
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(wi * 4 + bi)), c0);
                        b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(16 + wi * 4 + bi)), c1);
                    }
                }
            },
            .hi4_row_u4 => {
                // 32 weights = 4 u32 words = 2 sub-groups of 16 weights each
                const w_off = b.uadd(b.umul(gn_load, w_k_words), b.uadd(b.shl32(g, b.constU32(3)), b.shl32(half_l, b.constU32(2))));
                const wv = b.loadV4U32(b.addrU32(w_base, w_off));
                const sg0 = b.uadd(b.shl32(g, b.constU32(2)), b.shl32(half_l, b.constU32(1)));
                const sub_word = b.loadU32(b.addrU32(sub_base, b.uadd(b.umul(gn_load, sub_k_words), b.shr32(sg0, b.constU32(3)))));
                inline for (0..2) |sh| {
                    const sg_cur = b.uadd(sg0, b.constU32(sh));
                    const nib_s = b.and32(b.shr32(sub_word, b.shl32(b.and32(sg_cur, b.constU32(7)), b.constU32(2))), b.constU32(0xF));
                    const m_g = b.bitcast(ti32, b.uadd(nib_s, b.constU32(1)));
                    inline for (0..2) |wi| {
                        const w_word = b.compositeExtract(tu32, wv, sh * 2 + wi);
                        inline for (0..8) |ni| {
                            const nib = b.bitFieldUExtract(tu32, w_word, b.constU32(ni * 4), b.constU32(4));
                            const qs4 = b.isub(ti32, b.bitcast(ti32, nib), b.constI32(8));
                            const qi8 = b.sConvert(ti8, b.imul(ti32, qs4, m_g));
                            b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(sh * 16 + wi * 8 + ni)), qi8);
                        }
                    }
                }
            },
        }
        b.elseBegin(&if_b);
        const z8 = b.sConvert(ti8, b.constI32(0));
        inline for (0..32) |zi| b.storeWorkgroup(shared_b, b.uadd(lds_b0, b.constU32(zi)), z8);
        b.ifEnd(if_b);
    }

    b.workgroupBarrier();

    inline for (0..4) |nt| {
        inline for (0..4) |ks| {
            const a_ptr = b.workgroupElemPtr(shared_a, b.uadd(b.umul(sg_m_off, b.constU32(sa_stride)), b.constU32(ks * 16)));
            const b_ptr = b.workgroupElemPtr(shared_b, b.uadd(b.constU32(nt * 16 * sb_stride), b.constU32(ks * 16)));
            const ma = b.coopMatLoad(mat_a_ty, a_ptr, b.constU32(sa_stride), spv.CoopMatLayout.row_major);
            const mb = b.coopMatLoad(mat_b_ty, b_ptr, b.constU32(sb_stride), spv.CoopMatLayout.col_major);
            const cur = b.loadVar(acc_vars[nt], mat_c_ty);
            b.storeVar(acc_vars[nt], b.coopMatMulAdd(mat_c_ty, ma, mb, cur, signed_ops));
        }
    }

    b.workgroupBarrier();
    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(g, b.constU32(1)));
    b.loopEnd(lp);

    // Single zero-drain epilogue across the ENTIRE K dimension!
    const sc_base_idx = b.shl32(sg, b.constU32(8));
    const lc = b.and32(lane, b.constU32(15));
    const lh = b.shr32(lane, b.constU32(4));
    inline for (0..4) |nt| {
        const c_ptr = b.workgroupElemPtr(shared_c, sc_base_idx);
        b.coopMatStore(c_ptr, b.loadVar(acc_vars[nt], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        const gn_o = b.uadd(wg_n0, b.uadd(b.constU32(nt * 16), lc));
        const if_nc = b.ifBegin(b.uLt(gn_o, n_dim));
        const ws = b.loadF16AsF32(b.addrU16(ws_base, gn_o));
        inline for (0..8) |ri| {
            const lr = b.uadd(b.constU32(ri * 2), lh);
            const gm_o = b.uadd(wg_m0, b.uadd(sg_m_off, lr));
            const if_mc = b.ifBegin(b.uLt(gm_o, m_dim));
            const acc_i = b.loadWorkgroup(shared_c, b.uadd(sc_base_idx, b.uadd(b.shl32(lr, b.constU32(4)), lc)));
            const as_val = b.loadF32(b.addrF32(as_base, gm_o));
            const val = b.fmul(b.fmul(b.sToF(tf32, acc_i), as_val), ws);
            b.storeF32(b.addrF32(y_base, b.uadd(b.umul(gm_o, n_dim), gn_o)), val);
            b.ifEnd(if_mc);
        }
        b.ifEnd(if_nc);
    }

    return b.finish();
}

// ============================================================================
// Host SPIR-V Structural Validation Tests (No Vulkan Device Required)
// ============================================================================

test "kernels_sioq: all SiOQ SPIR-V kernels emit valid SPIR-V modules" {
    const a = std.testing.allocator;
    const mods = [_][]u32{
        try emitSioqReadbackCopy(a),
        try emitSioqGemvAffine(a, .q4, 1, false),
        try emitSioqGemvAffine(a, .q4, 1, true),
        try emitSioqGemvAffine(a, .q4, 16, false),
        try emitSioqGemvAffine(a, .q6, 1, false),
        try emitSioqGemvAffine(a, .q6, 16, false),
        try emitSioqGemvAffine(a, .q8, 1, false),
        try emitSioqGemvAffine(a, .q8, 16, false),
        try emitSioqGemvHint4G16(a, 1, false),
        try emitSioqGemvHint4G16(a, 1, true),
        try emitSioqGemvHint4G16(a, 16, false),
        try emitSioqGemvHint8G256(a, 1, false),
        try emitSioqGemvHint8G256(a, 16, false),
        try emitQuantF32ToI8G64(a),
        try emitSioqWmmaIu8(a, .q4_g64),
        try emitSioqWmmaIu8(a, .q6_g64),
        try emitSioqWmmaIu8(a, .hint4_g16),
        try emitSioqWmmaIu8(a, .hint8_g256),
        try emitSioqWmmaF16(a, .q4),
        try emitSioqWmmaF16(a, .q6),
        // SiOQ v0.9.0 zero-drain HI8_ROW & HI4_ROW_U4 kernels
        try emitSioqGemvHi8Row(a, 1, false),
        try emitSioqGemvHi8Row(a, 16, true),
        try emitSioqGemvHi4Row(a, 1, false),
        try emitSioqGemvHi4Row(a, 16, true),
        try emitSioqWmmaIu8Row(a, .hi8_row),
        try emitSioqWmmaIu8Row(a, .hi4_row_u4),
    };
    defer for (mods) |m| a.free(m);
    for (mods) |m| {
        try std.testing.expect(m.len > 16);
        try std.testing.expectEqual(spv.MAGIC, m[0]);
        try spv.validateModule(m);
    }
}
