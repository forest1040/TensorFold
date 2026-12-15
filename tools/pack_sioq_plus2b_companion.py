#!/usr/bin/env python3
"""
SiOQ v0.9.2 Option B (+2b Nested E2M1 -> E2M3 Refinement Plane) Companion Packer.

Packs a strict `SIOQHI01` v1.0 65,536-byte aligned companion file (`companion_kind = 1 REFINEMENT_PLANE`,
`scale_mode = 1 SCALE_SHARED`, `SIOQ_HI_FLAG_SEALED`, CRC32C, `target_weights_sha256`) directly from:
  1. Ground-truth BF16 MoE weights (`Qwen4-35B-A3B-bf16`)
  2. Existing cold NVFP4 SiOQ checkpoint (`Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x`) — ZERO base repacking!

Exact bit layout matches `Nvfp4Experts.packPart` (`zig/src/cuda/experts.zig:512-535`):
  - Each `(cb, g, part)` block is 32 lanes x 2 u32 (`uint2` = 64 u32 = 256 B = 16 uint4),
    EXACTLY half the size of cold NVFP4 `w` (512 B) with ZERO extra scales!
  - Per-expert payload for Qwen4-35B (`dims=2048, width=512`):
      up_bytes = 524,288 B (0.500 MiB)
      dn_bytes = 262,144 B (0.250 MiB)
      expert_stride = 786,432 B (0.750 MiB = exact 12 x 64 KiB, zero padding waste!)
  - Total 40L x 256E companion size = 7.500 GiB (vs 23.4 GiB for full FP6_E2M3!).
  - Branchless CUDA unpacker maps `(v4, rv2)` to exact E2M3 codes covering [-6.5, +6.5] with zero gaps!
"""
import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
import numpy as np

HI_MAGIC = 0x31304948514F4953  # "SIOQHI01" LE
HI_ALIGN = 65536
HI_FLAG_SEALED = 1 << 0
HI_KIND_REFINEMENT_PLANE = 1
HI_SCALE_SHARED = 1

# Exact E4M3FN lookup table (256 bytes -> float32)
def build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = 0.0
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


E4M3_LUT = build_e4m3_lut()


def e2m3_val(code6: int) -> float:
    s = -1.0 if (code6 & 32) else 1.0
    e = (code6 >> 3) & 3
    m = code6 & 7
    if e == 0:
        return s * (m * 0.125)
    return s * ((1.0 + m / 8.0) * (2.0 ** (e - 1)))


def fp4_plus2b_table() -> np.ndarray:
    """[16, 4] float32 lookup table matching CUDA branchless `fp4pair_plus2b` 0-ULP."""
    tbl = np.zeros((16, 4), dtype=np.float32)
    for v4 in range(16):
        mag = v4 & 7
        nz = (mag | (mag >> 1) | (mag >> 2)) & 1
        z = nz ^ 1
        for rv2 in range(4):
            e2m3_mag = ((mag << 2) + rv2) - ((nz << 1) | ((rv2 >> 1) & z))
            keep_s = nz | ((rv2 & (rv2 >> 1)) & z)
            s_bit = (((v4 >> 3) & 1) & keep_s) | (((rv2 >> 1) & (~rv2 & 1)) & z)
            tbl[v4, rv2] = e2m3_val((s_bit << 5) | e2m3_mag)
    return tbl


PLUS2B_LUT = fp4_plus2b_table()  # [16, 4] float32


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


def load_safetensors_index(model_dir: str) -> dict:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        return json.load(open(idx_path))["weight_map"]
    raise FileNotFoundError(f"No model.safetensors.index.json in {model_dir}")


class StCache:
    """Caches parsed safetensors headers & open file handles for fast layer reads."""
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.wmap = load_safetensors_index(model_dir)
        self.hdrs = {}
        self.fds = {}

    def _open(self, shard: str):
        if shard not in self.fds:
            p = os.path.join(self.model_dir, shard)
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self.fds[shard] = (f, 8 + hlen)
            self.hdrs[shard] = hdr
        return self.fds[shard], self.hdrs[shard]

    def read_f32(self, name: str) -> np.ndarray:
        shard = self.wmap[name]
        (f, base), hdr = self._open(shard)
        info = hdr[name]
        o0, o1 = info["data_offsets"]
        f.seek(base + o0)
        raw = f.read(o1 - o0)
        dtype = info["dtype"]
        shape = info["shape"]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            return (u16 << 16).view(np.float32).reshape(shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dtype} for {name}")

    def close(self):
        for f, _ in self.fds.values():
            f.close()


class SioqStore:
    """Minimal read-only reader for SIOQ0001 multi-shard checkpoints."""
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.shards = sorted(
            f for f in os.listdir(model_dir) if f.endswith(".sioq") and f.startswith("model-")
        )
        self.fds = {}
        self.tensors = {}  # name -> (shard, data_off, data_bytes, scale_off, scale_bytes, aux_off, aux_bytes, rows, cols)
        self.weights_sha256 = b"\x00" * 32
        for sh in self.shards:
            p = os.path.join(model_dir, sh)
            f = open(p, "rb")
            self.fds[sh] = f
            hdr = f.read(256)
            magic, _, _, _, _, s_idx, _, t_cnt, _, t_off = struct.unpack_from("<QHHIIIIIQQ", hdr, 0)
            if s_idx == 0:
                self.weights_sha256 = hdr[104:136]
            f.seek(t_off)
            raw_tbl = f.read(t_cnt * 256)
            for i in range(t_cnt):
                ent = raw_tbl[i * 256 : (i + 1) * 256]
                raw_name = ent[:128]
                nul = raw_name.find(b"\x00")
                name = raw_name[: nul if nul >= 0 else 128].decode("utf-8", errors="replace")
                rows, cols = struct.unpack_from("<II", ent, 156)
                d_off, d_bytes, s_off, s_bytes, a_off, a_bytes = struct.unpack_from("<QQQQQQ", ent, 172)
                self.tensors[name] = (sh, d_off, d_bytes, s_off, s_bytes, a_off, a_bytes, rows, cols)

    def read_raw(self, name: str) -> bytes:
        sh, d_off, d_bytes, _, _, _, _, _, _ = self.tensors[name]
        f = self.fds[sh]
        f.seek(d_off)
        return f.read(d_bytes)

    def close(self):
        for f in self.fds.values():
            f.close()


def quantize_ref2_for_matrix(w_bf16: np.ndarray, codes_u8: np.ndarray, scales_e4m3: np.ndarray, g_scale: float) -> np.ndarray:
    """
    Given:
      w_bf16: [N, K] float32 ground truth
      codes_u8: [N, K//2] uint8 packed NVFP4 nibbles (low nibble = even k, high nibble = odd k)
      scales_e4m3: [N, K//16] uint8 E4M3FN block scales
      g_scale: float32 tensor global scale (w_hat = g_scale * e4m3_scale * code)
    Returns:
      rv2: [N, K] uint8 in {0, 1, 2, 3} minimizing |w_bf16 - g_scale * s * PLUS2B_LUT[v4, rv2]|!
    """
    N, K = w_bf16.shape
    # Unpack nibbles [N, K]
    nib = np.empty((N, K), dtype=np.uint8)
    nib[:, 0::2] = codes_u8 & 0x0F
    nib[:, 1::2] = (codes_u8 >> 4) & 0x0F

    # Effective scale [N, K//16] -> [N, K]
    eff_s = (E4M3_LUT[scales_e4m3] * np.float32(g_scale)).astype(np.float32)
    eff_s_full = np.repeat(eff_s, 16, axis=1)
    safe_s = np.where(np.abs(eff_s_full) > 1e-18, eff_s_full, 1.0)
    u = w_bf16 / safe_s  # normalized target in E2M3 space

    # Candidate 4 values per weight: [N, K, 4]
    cands = PLUS2B_LUT[nib]  # shape [N, K, 4]
    err = np.abs(cands - u[..., None])
    rv2 = np.argmin(err, axis=-1).astype(np.uint8)
    return rv2


def pack_ref2_part(rv2: np.ndarray, out_u32: np.ndarray, parts: int, part: int):
    """
    Vectorized pack of [N, K] uint8 `rv2` (values 0..3) into `out_u32` matching `Nvfp4Experts.packPart` layout:
      out shape: [N//32, K//32, parts, 64] uint32  (each block = 32 lanes x 2 u32 = 256 B = 16 uint4)
      For lane = gq*4 + t (gq in 0..7, t in 0..3), j in 0..3, h in 0..1, q in 0..3:
        row = cb*32 + j*8 + gq
        input = g*32 + h*16 + t*4 + q
        bit shift inside 16-bit half-word = 2 * (2*h + q//2 + 4*(q%2))
        j=0 -> word0[0..15], j=1 -> word0[16..31], j=2 -> word1[0..15], j=3 -> word1[16..31]
    """
    N, K = rv2.shape
    nb = N // 32
    kg = K // 32
    # Reshape rv2 to [nb, 4(j), 8(gq), kg, 2(h), 4(t), 4(q)]
    r = rv2.reshape(nb, 4, 8, kg, 2, 4, 4).astype(np.uint32)
    # Transpose to [nb, kg, 8(gq), 4(t), 4(j), 2(h), 4(q)]
    r = r.transpose(0, 3, 2, 5, 1, 4, 6)
    # Pack 8 x 2-bit codes (h in 0..1, q in 0..3) into a 16-bit half-word per (nb, kg, gq, t, j)
    ref16 = np.zeros((nb, kg, 8, 4, 4), dtype=np.uint32)
    for h in range(2):
        for q in range(4):
            sh = 2 * (2 * h + (q // 2) + 4 * (q % 2))
            ref16 |= r[..., h, q] << sh
    # Merge j=0,1 into word0 and j=2,3 into word1 -> [nb, kg, 32(lane), 2]
    w0 = ref16[..., 0] | (ref16[..., 1] << 16)
    w1 = ref16[..., 2] | (ref16[..., 3] << 16)
    blk = np.stack([w0, w1], axis=-1).reshape(nb, kg, 64)
    out_u32.reshape(nb, kg, parts, 64)[:, :, part, :] = blk


def self_test():
    rng = np.random.default_rng(42)
    N, K = 64, 64
    rv2 = rng.integers(0, 4, size=(N, K), dtype=np.uint8)
    out = np.zeros((N // 32) * (K // 32) * 1 * 64, dtype=np.uint32)
    pack_ref2_part(rv2, out, 1, 0)
    # Verify EVERY single (cb, g, gq, t, j, h, q) position against exact scalar formula
    out_v = out.reshape(N // 32, K // 32, 32, 2)
    for cb in range(N // 32):
        for g in range(K // 32):
            for gq in range(8):
                for t in range(4):
                    lane = gq * 4 + t
                    for j in range(4):
                        word = int(out_v[cb, g, lane, j >> 1])
                        ref16 = (word >> (16 * (j & 1))) & 0xFFFF
                        row = cb * 32 + j * 8 + gq
                        for h in range(2):
                            for q in range(4):
                                inp = g * 32 + h * 16 + t * 4 + q
                                sh = 2 * (2 * h + (q // 2) + 4 * (q % 2))
                                got = (ref16 >> sh) & 3
                                assert got == int(rv2[row, inp]), f"mismatch at ({row},{inp})"
    print("pack_sioq_plus2b_companion self-test PASSED (100% bit-exact)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="/home/gilby/models/Qwen4-35B-A3B-bf16")
    ap.add_argument("--nvfp4-dir", default="/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x")
    ap.add_argument("--out", default="/home/gilby/models/qwen4-35b-hi-plus2b-companion.sioq")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--dims", type=int, default=2048)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    t0 = time.perf_counter()
    st = StCache(args.bf16_dir)
    sq = SioqStore(args.nvfp4_dir)

    # Detect prefix in BF16 and SiOQ checkpoints
    sample_bf16 = next(k for k in st.wmap if ".layers.0.mlp.experts." in k)
    bf16_pfx = sample_bf16.split(".layers.")[0]
    sample_sq = next(k for k in sq.tensors if ".layers.0.mlp.experts.0.gate_proj.weight" in k)
    sq_pfx = sample_sq.split(".layers.")[0]
    print(f"Detected prefixes: bf16='{bf16_pfx}' | sioq='{sq_pfx}'", flush=True)

    up_bytes = (args.width // 32) * (args.dims // 32) * 2 * 256
    dn_bytes = (args.dims // 32) * (args.width // 32) * 1 * 256
    expert_stride = ((up_bytes + dn_bytes + HI_ALIGN - 1) // HI_ALIGN) * HI_ALIGN
    file_bytes = HI_ALIGN + args.layers * args.experts * expert_stride
    print(
        f"Packing SIOQHI01 v0.9.2 +2b companion: {args.layers}L x {args.experts}E | "
        f"up={up_bytes} B dn={dn_bytes} B stride={expert_stride} B | total={file_bytes / (1024**3):.3f} GiB",
        flush=True,
    )

    # Build strict 256-byte SIOQHI01 v0.9.2 header matching zig/src/core/sioq_loader.zig HiCompanionHeader (exact 256 B!)
    hdr_fmt = "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s"
    assert struct.calcsize(hdr_fmt) == 256
    hdr = bytearray(struct.pack(
        hdr_fmt,
        HI_MAGIC, 1, 0, 256, 4, HI_ALIGN, 5, 20,
        HI_KIND_REFINEMENT_PLANE, HI_SCALE_SHARED, 0, 16,
        HI_FLAG_SEALED, args.layers, args.layers, 0,
        args.experts, args.dims, args.width, 0, 0, 0,
        file_bytes, HI_ALIGN, up_bytes, dn_bytes, expert_stride, 0, 0,
        sq.weights_sha256, 0, b"\x00" * 84,
    ))
    crc = crc32c(bytes(hdr))
    struct.pack_into("<I", hdr, 168, crc)

    hdr_page = bytearray(HI_ALIGN)
    hdr_page[:256] = hdr

    layer_buf = bytearray(args.experts * expert_stride)
    sqnr_cold_sum = 0.0
    sqnr_ref_sum = 0.0
    sqnr_cnt = 0

    with open(args.out, "wb") as fout:
        fout.write(hdr_page)
        for l in range(args.layers):
            lt0 = time.perf_counter()
            gu_bf16 = st.read_f32(f"{bf16_pfx}.layers.{l}.mlp.experts.gate_up_proj")  # [E, 2*width, dims]
            dn_bf16 = st.read_f32(f"{bf16_pfx}.layers.{l}.mlp.experts.down_proj")     # [E, dims, width]
            # Validate ordering: gate=[0:width], up=[width:2*width]
            for e in range(args.experts):
                base_k = f"{sq_pfx}.layers.{l}.mlp.experts.{e}"
                # Gate
                gc = np.frombuffer(sq.read_raw(f"{base_k}.gate_proj.weight"), dtype=np.uint8).reshape(args.width, args.dims // 2)
                gs = np.frombuffer(sq.read_raw(f"{base_k}.gate_proj.weight_scale"), dtype=np.uint8).reshape(args.width, args.dims // 16)
                g_s2_key = f"{base_k}.gate_proj.weight_scale_2"
                g_gs = float(np.frombuffer(sq.read_raw(g_s2_key), dtype=np.float32)[0]) if g_s2_key in sq.tensors else 1.0
                # Up
                uc = np.frombuffer(sq.read_raw(f"{base_k}.up_proj.weight"), dtype=np.uint8).reshape(args.width, args.dims // 2)
                us = np.frombuffer(sq.read_raw(f"{base_k}.up_proj.weight_scale"), dtype=np.uint8).reshape(args.width, args.dims // 16)
                u_s2_key = f"{base_k}.up_proj.weight_scale_2"
                u_gs = float(np.frombuffer(sq.read_raw(u_s2_key), dtype=np.float32)[0]) if u_s2_key in sq.tensors else 1.0
                # Down
                dc = np.frombuffer(sq.read_raw(f"{base_k}.down_proj.weight"), dtype=np.uint8).reshape(args.dims, args.width // 2)
                ds = np.frombuffer(sq.read_raw(f"{base_k}.down_proj.weight_scale"), dtype=np.uint8).reshape(args.dims, args.width // 16)
                d_s2_key = f"{base_k}.down_proj.weight_scale_2"
                d_gs = float(np.frombuffer(sq.read_raw(d_s2_key), dtype=np.float32)[0]) if d_s2_key in sq.tensors else 1.0

                w_g = gu_bf16[e, : args.width, :]
                w_u = gu_bf16[e, args.width :, :]
                w_d = dn_bf16[e]

                rg = quantize_ref2_for_matrix(w_g, gc, gs, g_gs)
                ru = quantize_ref2_for_matrix(w_u, uc, us, u_gs)
                rd = quantize_ref2_for_matrix(w_d, dc, ds, d_gs)

                off = e * expert_stride
                up_u32 = np.frombuffer(layer_buf, dtype=np.uint32, count=up_bytes // 4, offset=off)
                dn_u32 = np.frombuffer(layer_buf, dtype=np.uint32, count=dn_bytes // 4, offset=off + up_bytes)
                pack_ref2_part(rg, up_u32, 2, 0)
                pack_ref2_part(ru, up_u32, 2, 1)
                pack_ref2_part(rd, dn_u32, 1, 0)

                if e == 0 and l in (0, 10, 20, 30, 39):
                    # Spot-check actual weight SQNR (cold vs +2b) directly on real stored weights!
                    nib = np.empty((args.dims, args.width), dtype=np.uint8)
                    nib[:, 0::2] = dc & 0x0F
                    nib[:, 1::2] = (dc >> 4) & 0x0F
                    eff_s = np.repeat((E4M3_LUT[ds] * np.float32(d_gs)).astype(np.float32), 16, axis=1)
                    E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
                    w_cold = E2M1_VALS[nib] * eff_s
                    w_ref = PLUS2B_LUT[nib, rd] * eff_s
                    p_sig = float(np.mean(w_d ** 2))
                    s_cold = 10.0 * np.log10(p_sig / max(float(np.mean((w_d - w_cold) ** 2)), 1e-18))
                    s_ref = 10.0 * np.log10(p_sig / max(float(np.mean((w_d - w_ref) ** 2)), 1e-18))
                    sqnr_cold_sum += s_cold
                    sqnr_ref_sum += s_ref
                    sqnr_cnt += 1
                    print(f"  [L{l:02d}.E0 down_proj] real SQNR: cold_NVFP4={s_cold:.2f} dB -> +2b_ref={s_ref:.2f} dB (+{s_ref-s_cold:.2f} dB)", flush=True)

            fout.write(layer_buf)
            if (l + 1) % 8 == 0 or l == args.layers - 1:
                print(f"  packed layer {l + 1:02d}/{args.layers} in {time.perf_counter() - lt0:.1f}s (elapsed {time.perf_counter() - t0:.1f}s)", flush=True)

    st.close()
    sq.close()
    if sqnr_cnt > 0:
        print(
            f"DONE! Wrote {args.out} ({file_bytes / (1024**3):.3f} GiB) in {time.perf_counter() - t0:.1f}s | "
            f"mean spot SQNR: {sqnr_cold_sum/sqnr_cnt:.2f} dB -> {sqnr_ref_sum/sqnr_cnt:.2f} dB",
            flush=True,
        )


if __name__ == "__main__":
    main()
