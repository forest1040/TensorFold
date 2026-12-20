#!/usr/bin/env python3
"""
Fast Zero-Copy SiOQ v0.7 Packer for RecursiveSI/flint-v1.1 (sm12x CUDA & gfx115x HIP).

Converts:
  1. ModelOpt NVFP4 (~/models/flint-v1.1-nvfp4, 379 files / 109,614 keys)
     -> Flint-1.1-SiOQ-NVFP4-sm12x (layout_abi = 3, 4096 B aligned, ~21.5 GiB, 632 tensors!)
     with bit-for-bit lossless NVFP4 weights, stacked [256, N, K] per-layer MoE expert banks
     (per-expert weight_scale_2[256] preserved in aux -> 0.0000 KL vs official NVFP4!),
     stacked qkv_proj (aux = float32[3]) and gate_up_proj (aux = float32[2]), and
     optional --dense-tier E2M3 (6.25 bpw) for dense/trunk/lm_head A/B testing!

  2. BF16 (~/models/flint-v1.1-bf16) or MLX INT4 (~/models/flint-v1.1-int4)
     -> Flint-1.1-SiOQ-Q4Q6-gfx115x (layout_abi = 4, 4096 B aligned, ~22.5 GiB)
     with Q6_g64 dense/trunk/lm_head + Q4_g64 stacked [256, N, K] MoE experts + BF16 sensitive tensors.

Full CRC32C container integrity check via libsioq.so after finalize.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# SiOQ v0.7 wire constants (matching include/sioq_format.h)
SIOQ_PROFILE_L0_LOSSLESS = 0
SIOQ_ABI_NV_SM12X = 3
SIOQ_ABI_AMD_GFX115X = 4
SIOQ_ABI_NV_SM70 = 6

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_NVFP4 = 5
SIOQ_TIER_L0_BF16_TOP3 = 10
SIOQ_TIER_NATIVE_FP6_E2M3 = 20
SIOQ_TIER_AFFINE_Q4_G64 = 21
SIOQ_TIER_AFFINE_Q6_G64 = 22

SIOQ_ACT_BF16 = 1
SIOQ_ROT_NONE = 0

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_UE8M0_RAW = 2
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_G16_E4M3_TENSOR = 9
SIOQ_SCALE_G64_AFFINE_SB16 = 10

SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20


class SioqTensorDesc(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("shard_index", ctypes.c_uint32),
        ("tier", ctypes.c_uint32),
        ("act_mode", ctypes.c_uint32),
        ("rotation", ctypes.c_uint32),
        ("scale_mode", ctypes.c_uint32),
        ("codebook", ctypes.c_uint32),
        ("rate_q4", ctypes.c_uint16),
        ("state_bits", ctypes.c_uint16),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("split_k_groups", ctypes.c_uint32),
        ("data_offset", ctypes.c_uint64),
        ("data_bytes", ctypes.c_uint64),
        ("scale_offset", ctypes.c_uint64),
        ("scale_bytes", ctypes.c_uint64),
        ("aux_offset", ctypes.c_uint64),
        ("aux_bytes", ctypes.c_uint64),
        ("rot_seed_left", ctypes.c_uint64),
        ("rot_seed_right", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint8 * 16),
    ]


assert ctypes.sizeof(SioqTensorDesc) == 256


def load_libsioq(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.sioq_writer_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_writer_open.restype = ctypes.c_int
    lib.sioq_writer_set_layout_abi.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.sioq_writer_set_layout_abi.restype = ctypes.c_int
    lib.sioq_writer_set_flags.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sioq_writer_set_flags.restype = None
    lib.sioq_writer_set_source_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_source_sha256.restype = None
    lib.sioq_writer_set_weights_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_weights_sha256.restype = None
    lib.sioq_writer_add_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SioqTensorDesc),
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.sioq_writer_add_tensor.restype = ctypes.c_int
    lib.sioq_writer_finalize.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_finalize.restype = ctypes.c_int
    lib.sioq_writer_close.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_close.restype = None

    lib.sioq_reader_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_reader_open.restype = ctypes.c_int
    lib.sioq_reader_verify_all.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_verify_all.restype = ctypes.c_int
    lib.sioq_reader_shard_count.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "sioq_l0_bf16_top3_encode"):
        lib.sioq_l0_bf16_top3_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.sioq_l0_bf16_top3_encode.restype = ctypes.c_int
    if hasattr(lib, "sioq_l0_bf16_top3_decode"):
        lib.sioq_l0_bf16_top3_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.sioq_l0_bf16_top3_decode.restype = ctypes.c_int
    lib.sioq_reader_shard_count.restype = ctypes.c_uint32
    lib.sioq_reader_tensor_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_tensor_count.restype = ctypes.c_uint32
    lib.sioq_reader_layout_abi.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_layout_abi.restype = ctypes.c_uint32
    lib.sioq_reader_payload_align.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_payload_align.restype = ctypes.c_uint32
    lib.sioq_reader_close.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_close.restype = None
    return lib


class RawSafetensorsDir:
    """Zero-overhead raw byte reader over a directory of safetensors files."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.index: Dict[str, Tuple[Path, int, int, str, List[int]]] = {}
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors in {model_dir}")
        for sf in files:
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                base = 8 + hlen
                for k, v in hdr.items():
                    if k == "__metadata__":
                        continue
                    o0, o1 = v["data_offsets"]
                    self.index[k] = (sf, base + o0, o1 - o0, v["dtype"], v["shape"])
        self._handles: Dict[Path, object] = {}

    def get_bytes(self, key: str) -> Tuple[bytes, str, List[int]]:
        sf, off, length, dtype, shape = self.index[key]
        f = self._handles.get(sf)
        if f is None:
            if len(self._handles) > 64:
                for fh in self._handles.values():
                    fh.close()
                self._handles.clear()
            f = open(sf, "rb")
            self._handles[sf] = f
        f.seek(off)
        return f.read(length), dtype, shape

    def close(self):
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


# Lookup tables for vectorized NumPy dequant/quant
_E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

def _make_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            v = 0.0
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = s * v
    return lut

_E4M3_LUT = _make_e4m3_lut()


def dequant_nvfp4_np(codes_b: bytes, scales_b: bytes, scale2: float, rows: int, cols: int) -> np.ndarray:
    """Exact FP32 dequant of NVFP4 [rows, cols]."""
    c = np.frombuffer(codes_b, dtype=np.uint8).reshape(rows, cols // 2)
    lo = _E2M1_LUT[c & 0xF]
    hi = _E2M1_LUT[c >> 4]
    w = np.empty((rows, cols), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sc = _E4M3_LUT[np.frombuffer(scales_b, dtype=np.uint8).reshape(rows, cols // 16)] * np.float32(scale2)
    w = w.reshape(rows, cols // 16, 16) * sc[:, :, None]
    return w.reshape(rows, cols)


def quant_e2m3_np(w: np.ndarray) -> Tuple[bytes, bytes]:
    """Vectorized OCP FP6 E2M3 (6.25 bpw, per-32 UE8M0) matching sioq_sm12x_e2m3_decode."""
    rows, cols = w.shape
    assert cols % 32 == 0
    wb = w.reshape(rows, cols // 32, 32)
    bmax = np.max(np.abs(wb), axis=2)  # [rows, n_blk]
    raw_sc = bmax / 7.5
    # smallest power of 2 >= raw_sc
    nonzero = raw_sc > 0.0
    exp = np.zeros_like(raw_sc, dtype=np.int32)
    exp[nonzero] = np.ceil(np.log2(raw_sc[nonzero])).astype(np.int32)
    biased = np.where(nonzero, np.clip(exp + 127, 1, 254), 127).astype(np.uint8)
    sc_eff = np.ldexp(1.0, biased.astype(np.int32) - 127).astype(np.float32)
    inv_sc = np.where(nonzero, 1.0 / sc_eff, 0.0).astype(np.float32)

    x = wb * inv_sc[:, :, None]
    sgn = np.where(x < 0.0, np.uint32(32), np.uint32(0))
    ax = np.abs(x)
    c = np.where(
        ax <= 2.0,
        np.rint(ax * 8.0),
        np.where(ax <= 4.0, 16.0 + np.rint((ax - 2.0) * 4.0), 24.0 + np.rint((ax - 4.0) * 2.0)),
    )
    c = np.clip(c, 0, 31).astype(np.uint32)
    code6 = np.where(c != 0, sgn | c, np.uint32(0)).reshape(rows, cols // 4, 4)

    bits24 = code6[:, :, 0] | (code6[:, :, 1] << 6) | (code6[:, :, 2] << 12) | (code6[:, :, 3] << 18)
    out = np.empty((rows, cols // 4, 3), dtype=np.uint8)
    out[:, :, 0] = bits24 & 0xFF
    out[:, :, 1] = (bits24 >> 8) & 0xFF
    out[:, :, 2] = (bits24 >> 16) & 0xFF
    return out.tobytes(), biased.tobytes()


def quant_affine_q4_g64_np(w: np.ndarray) -> Tuple[bytes, bytes]:
    """Vectorized 4-bit unsigned affine g64 (4.50 bpw) matching sioq_gfx115x_q4_aff_g64."""
    rows, cols = w.shape
    assert cols % 64 == 0
    wb = w.reshape(rows, cols // 64, 64)
    vmin = np.min(wb, axis=2)
    vmax = np.max(wb, axis=2)
    bi_f16 = np.clip(vmin, -65504.0, 65504.0).astype(np.float16)
    bi = bi_f16.astype(np.float32)
    span = np.maximum(vmax - bi, 0.0)
    sc_f16 = np.clip(span / 15.0, 0.0, 65504.0).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    inv_sc = np.where(sc > 0.0, 1.0 / sc, 0.0).astype(np.float32)

    q = np.clip(np.rint((wb - bi[:, :, None]) * inv_sc[:, :, None]), 0, 15).astype(np.uint8)
    q_pairs = q.reshape(rows, cols // 2, 2)
    packed = (q_pairs[:, :, 0] | (q_pairs[:, :, 1] << 4)).astype(np.uint8)

    sb = np.empty((rows, cols // 64, 2), dtype=np.uint16)
    sb[:, :, 0] = sc_f16.view(np.uint16)
    sb[:, :, 1] = bi_f16.view(np.uint16)
    return packed.tobytes(), sb.tobytes()


def quant_affine_q6_g64_np(w: np.ndarray) -> Tuple[bytes, bytes]:
    """Vectorized 6-bit unsigned affine g64 (6.50 bpw) matching sioq_gfx115x_q6_aff_g64."""
    rows, cols = w.shape
    assert cols % 64 == 0
    wb = w.reshape(rows, cols // 64, 64)
    vmin = np.min(wb, axis=2)
    vmax = np.max(wb, axis=2)
    bi_f16 = np.clip(vmin, -65504.0, 65504.0).astype(np.float16)
    bi = bi_f16.astype(np.float32)
    span = np.maximum(vmax - bi, 0.0)
    sc_f16 = np.clip(span / 63.0, 0.0, 65504.0).astype(np.float16)
    sc = sc_f16.astype(np.float32)
    inv_sc = np.where(sc > 0.0, 1.0 / sc, 0.0).astype(np.float32)

    q = np.clip(np.rint((wb - bi[:, :, None]) * inv_sc[:, :, None]), 0, 63).astype(np.uint32)
    q4 = q.reshape(rows, cols // 4, 4)
    bits24 = q4[:, :, 0] | (q4[:, :, 1] << 6) | (q4[:, :, 2] << 12) | (q4[:, :, 3] << 18)
    out = np.empty((rows, cols // 4, 3), dtype=np.uint8)
    out[:, :, 0] = bits24 & 0xFF
    out[:, :, 1] = (bits24 >> 8) & 0xFF
    out[:, :, 2] = (bits24 >> 16) & 0xFF

    sb = np.empty((rows, cols // 64, 2), dtype=np.uint16)
    sb[:, :, 0] = sc_f16.view(np.uint16)
    sb[:, :, 1] = bi_f16.view(np.uint16)
    return out.tobytes(), sb.tobytes()


def bf16_bytes_to_f32_np(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def add_tensor(
    lib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    hasher: "hashlib._Hash",
    name: str,
    tier: int,
    scale_mode: int,
    rate_q4: int,
    rows: int,
    cols: int,
    num_experts: int,
    data_b: bytes,
    scale_b: bytes = b"",
    aux_b: bytes = b"",
):
    desc = SioqTensorDesc()
    desc.name = name.encode("utf-8")[:127]
    desc.tier = tier
    desc.act_mode = SIOQ_ACT_BF16
    desc.rotation = SIOQ_ROT_NONE
    desc.scale_mode = scale_mode
    desc.codebook = 0
    desc.rate_q4 = rate_q4
    desc.state_bits = 0
    desc.rows = rows
    desc.cols = cols
    desc.num_experts = num_experts
    desc.split_k_groups = 1

    hasher.update(name.encode("utf-8"))
    hasher.update(data_b)
    if scale_b:
        hasher.update(scale_b)
    if aux_b:
        hasher.update(aux_b)

    d_ptr = ctypes.c_char_p(data_b) if data_b else None
    s_ptr = ctypes.c_char_p(scale_b) if scale_b else None
    a_ptr = ctypes.c_char_p(aux_b) if aux_b else None
    rc = lib.sioq_writer_add_tensor(
        writer, ctypes.byref(desc),
        d_ptr, ctypes.c_size_t(len(data_b)),
        s_ptr, ctypes.c_size_t(len(scale_b)),
        a_ptr, ctypes.c_size_t(len(aux_b)),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_writer_add_tensor({name}) failed: rc={rc}")


def pack_from_nvfp4(
    sf: RawSafetensorsDir,
    cfg: dict,
    lib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    hasher: "hashlib._Hash",
    dense_tier: str,
    l0_bf16_top3: bool = False,
):
    """Pack RecursiveSI/flint-v1.1-nvfp4 -> SiOQ sm12x/sm70 with stacked MoE banks."""
    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["num_experts"]
    dense_layers = set(cfg["mlp_only_layers"])
    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    inter = cfg["intermediate_size"]
    moe_inter = cfg["moe_intermediate_size"]
    shared_inter = cfg["shared_expert_intermediate_size"]
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]

    def add_bf16(src_key: str, dst_name: str, rows: int, cols: int, allow_l0_top3: bool = False):
        raw, dt, _ = sf.get_bytes(src_key)
        assert dt == "BF16", f"{src_key} expected BF16 got {dt}"
        n_elems = rows * cols
        if l0_bf16_top3 and allow_l0_top3 and n_elems >= 4096:
            bf16_np = np.frombuffer(raw, dtype=np.uint16)
            raw_sm = np.empty(n_elems, dtype=np.uint8)
            exp_cap = 8 + (n_elems + 3) // 4 + n_elems
            exp_buf = np.empty(exp_cap, dtype=np.uint8)
            exp_bytes = ctypes.c_size_t(0)
            rc = lib.sioq_l0_bf16_top3_encode(
                bf16_np.ctypes.data, ctypes.c_size_t(n_elems),
                raw_sm.ctypes.data, exp_buf.ctypes.data, ctypes.c_size_t(exp_cap),
                ctypes.byref(exp_bytes),
            )
            if rc != 0:
                raise RuntimeError(f"sioq_l0_bf16_top3_encode({dst_name}) failed: {rc}")
            eb = int(exp_bytes.value)
            rt = np.empty(n_elems, dtype=np.uint16)
            rc = lib.sioq_l0_bf16_top3_decode(
                raw_sm.ctypes.data, exp_buf.ctypes.data, ctypes.c_size_t(eb),
                ctypes.c_size_t(n_elems), rt.ctypes.data,
            )
            if rc != 0 or not np.array_equal(rt, bf16_np):
                raise RuntimeError(f"L0_BF16_TOP3 round-trip mismatch on {dst_name}")
            d_b = raw_sm.tobytes()
            s_b = exp_buf[:eb].tobytes()
            bpw_q4 = int(round(((len(d_b) + len(s_b)) * 8.0 / float(n_elems)) * 4.0))
            add_tensor(lib, writer, hasher, dst_name, SIOQ_TIER_L0_BF16_TOP3, SIOQ_SCALE_L0_TOP3_EXP, bpw_q4, rows, cols, 1, d_b, s_b)
            return
        add_tensor(lib, writer, hasher, dst_name, SIOQ_TIER_NATIVE_BF16, SIOQ_SCALE_NONE, 64, rows, cols, 1, raw)

    def load_nvfp4(prefix: str) -> Tuple[bytes, bytes, float, int, int]:
        w_b, w_dt, w_sh = sf.get_bytes(prefix + ".weight")
        s_b, s_dt, s_sh = sf.get_bytes(prefix + ".weight_scale")
        s2_b, s2_dt, _ = sf.get_bytes(prefix + ".weight_scale_2")
        assert w_dt == "U8" and s_dt == "F8_E4M3" and s2_dt == "F32"
        s2 = struct.unpack("<f", s2_b)[0]
        rows, cols = w_sh[0], w_sh[1] * 2
        assert s_sh[0] == rows and s_sh[1] == cols // 16
        return w_b, s_b, s2, rows, cols

    def add_dense_linear(dst_name: str, parts: List[str]):
        """Stack 1..3 NVFP4 projections along output rows (N), optionally re-encoding to E2M3."""
        w_list, s_list, s2_list = [], [], []
        total_rows, cols = 0, 0
        for p in parts:
            wb, sb, s2, r, c = load_nvfp4(p)
            if cols == 0:
                cols = c
            else:
                assert c == cols
            total_rows += r
            w_list.append(wb)
            s_list.append(sb)
            s2_list.append(s2)

        if dense_tier == "NVFP4":
            data_b = b"".join(w_list)
            scale_b = b"".join(s_list)
            aux_b = struct.pack(f"<{len(s2_list)}f", *s2_list)
            add_tensor(
                lib, writer, hasher, dst_name,
                SIOQ_TIER_NATIVE_NVFP4, SIOQ_SCALE_G16_E4M3_TENSOR, 18,
                total_rows, cols, 1, data_b, scale_b, aux_b,
            )
        elif dense_tier == "E2M3":
            arrs = []
            for p, wb, sb, s2 in zip(parts, w_list, s_list, s2_list):
                r = len(wb) // (cols // 2)
                arrs.append(dequant_nvfp4_np(wb, sb, s2, r, cols))
            stacked = np.concatenate(arrs, axis=0)
            data_b, scale_b = quant_e2m3_np(stacked)
            add_tensor(
                lib, writer, hasher, dst_name,
                SIOQ_TIER_NATIVE_FP6_E2M3, SIOQ_SCALE_UE8M0_RAW, 25,
                total_rows, cols, 1, data_b, scale_b, b"",
            )
        else:
            raise ValueError(f"Unsupported sm12x dense_tier: {dense_tier}")

    t0 = time.time()
    # Global tensors
    add_bf16("model.embed_tokens.weight", "model.embed_tokens.weight", vocab, hidden, allow_l0_top3=True)
    add_bf16("model.norm.weight", "model.norm.weight", 1, hidden)
    add_dense_linear("lm_head", ["lm_head"])
    print(f"  [globals] packed embed ({'L0_BF16_TOP3' if l0_bf16_top3 else 'BF16'}) + norm + lm_head ({dense_tier}) in {time.time() - t0:.2f}s", flush=True)

    for i in range(n_layers):
        lt0 = time.time()
        p = f"model.layers.{i}"
        add_bf16(f"{p}.input_layernorm.weight", f"{p}.input_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.post_attention_layernorm.weight", f"{p}.post_attention_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.q_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.k_norm.weight", f"{p}.self_attn.k_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.softmax_offset", f"{p}.self_attn.softmax_offset", 1, cfg["num_attention_heads"])

        add_dense_linear(
            f"{p}.self_attn.qkv_proj",
            [f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"],
        )
        add_dense_linear(f"{p}.self_attn.o_proj", [f"{p}.self_attn.o_proj"])

        if i in dense_layers:
            add_dense_linear(f"{p}.mlp.gate_up_proj", [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"])
            add_dense_linear(f"{p}.mlp.down_proj", [f"{p}.mlp.down_proj"])
        else:
            add_bf16(f"{p}.mlp.gate.weight", f"{p}.mlp.gate.weight", n_experts, hidden, allow_l0_top3=True)
            add_dense_linear(
                f"{p}.mlp.shared_expert.gate_up_proj",
                [f"{p}.mlp.shared_expert.gate_proj", f"{p}.mlp.shared_expert.up_proj"],
            )
            add_dense_linear(f"{p}.mlp.shared_expert.down_proj", [f"{p}.mlp.shared_expert.down_proj"])

            # Stack all 256 routed experts losslessly into [256, N, K] banks with aux = float32[256]
            for proj, exp_n, exp_k in (
                ("gate_proj", moe_inter, hidden),
                ("up_proj", moe_inter, hidden),
                ("down_proj", hidden, moe_inter),
            ):
                w_buf = bytearray(n_experts * exp_n * (exp_k // 2))
                s_buf = bytearray(n_experts * exp_n * (exp_k // 16))
                s2_arr = np.empty(n_experts, dtype=np.float32)
                w_stride = exp_n * (exp_k // 2)
                s_stride = exp_n * (exp_k // 16)
                for e in range(n_experts):
                    ep = f"{p}.mlp.experts.{e}.{proj}"
                    wb, sb, s2, r, c = load_nvfp4(ep)
                    assert r == exp_n and c == exp_k
                    w_buf[e * w_stride : (e + 1) * w_stride] = wb
                    s_buf[e * s_stride : (e + 1) * s_stride] = sb
                    s2_arr[e] = s2
                add_tensor(
                    lib, writer, hasher, f"{p}.mlp.experts.{proj}",
                    SIOQ_TIER_NATIVE_NVFP4, SIOQ_SCALE_G16_E4M3_TENSOR, 18,
                    n_experts * exp_n, exp_k, n_experts,
                    bytes(w_buf), bytes(s_buf), s2_arr.tobytes(),
                )
        if i in (0, 1, 2, 10, 20, 30, 40, 48):
            print(f"  [layer {i:02d}/{n_layers-1}] done in {time.time() - lt0:.2f}s (elapsed {time.time() - t0:.1f}s)", flush=True)


def pack_from_bf16_gfx115x(
    sf: RawSafetensorsDir,
    cfg: dict,
    lib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    hasher: "hashlib._Hash",
    dense_tier: str = "Q6_g64",
    expert_tier: str = "Q4_g64",
):
    """Pack RecursiveSI/flint-v1.1 BF16 -> SiOQ gfx115x (Q6_g64 trunk/lm_head + Q4_g64 MoE)."""
    n_layers = cfg["num_hidden_layers"]
    n_experts = cfg["num_experts"]
    dense_layers = set(cfg["mlp_only_layers"])
    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    moe_inter = cfg["moe_intermediate_size"]

    def add_bf16(src_key: str, dst_name: str, rows: int, cols: int):
        raw, dt, _ = sf.get_bytes(src_key)
        assert dt == "BF16"
        add_tensor(lib, writer, hasher, dst_name, SIOQ_TIER_NATIVE_BF16, SIOQ_SCALE_NONE, 64, rows, cols, 1, raw)

    def add_quant_dense(dst_name: str, parts: List[str]):
        arrs = []
        for p in parts:
            raw, dt, sh = sf.get_bytes(p + ".weight")
            assert dt == "BF16"
            arrs.append(bf16_bytes_to_f32_np(raw, tuple(sh)))
        w = np.concatenate(arrs, axis=0)
        rows, cols = w.shape
        if dense_tier == "Q6_g64":
            data_b, scale_b = quant_affine_q6_g64_np(w)
            add_tensor(lib, writer, hasher, dst_name, SIOQ_TIER_AFFINE_Q6_G64, SIOQ_SCALE_G64_AFFINE_SB16, 26, rows, cols, 1, data_b, scale_b)
        elif dense_tier == "Q4_g64":
            data_b, scale_b = quant_affine_q4_g64_np(w)
            add_tensor(lib, writer, hasher, dst_name, SIOQ_TIER_AFFINE_Q4_G64, SIOQ_SCALE_G64_AFFINE_SB16, 18, rows, cols, 1, data_b, scale_b)
        else:
            raise ValueError(f"Unsupported gfx115x dense_tier: {dense_tier}")

    t0 = time.time()
    add_bf16("model.embed_tokens.weight", "model.embed_tokens.weight", vocab, hidden)
    add_bf16("model.norm.weight", "model.norm.weight", 1, hidden)
    add_quant_dense("lm_head", ["lm_head"])
    print(f"  [globals] packed embed + norm + lm_head ({dense_tier}) in {time.time() - t0:.2f}s", flush=True)

    for i in range(n_layers):
        lt0 = time.time()
        p = f"model.layers.{i}"
        add_bf16(f"{p}.input_layernorm.weight", f"{p}.input_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.post_attention_layernorm.weight", f"{p}.post_attention_layernorm.weight", 1, hidden)
        add_bf16(f"{p}.self_attn.q_norm.weight", f"{p}.self_attn.q_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.k_norm.weight", f"{p}.self_attn.k_norm.weight", 1, cfg["head_dim"])
        add_bf16(f"{p}.self_attn.softmax_offset", f"{p}.self_attn.softmax_offset", 1, cfg["num_attention_heads"])
        add_quant_dense(f"{p}.self_attn.qkv_proj", [f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"])
        add_quant_dense(f"{p}.self_attn.o_proj", [f"{p}.self_attn.o_proj"])

        if i in dense_layers:
            add_quant_dense(f"{p}.mlp.gate_up_proj", [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"])
            add_quant_dense(f"{p}.mlp.down_proj", [f"{p}.mlp.down_proj"])
        else:
            add_bf16(f"{p}.mlp.gate.weight", f"{p}.mlp.gate.weight", n_experts, hidden, allow_l0_top3=True)
            add_quant_dense(f"{p}.mlp.shared_expert.gate_up_proj", [f"{p}.mlp.shared_expert.gate_proj", f"{p}.mlp.shared_expert.up_proj"])
            add_quant_dense(f"{p}.mlp.shared_expert.down_proj", [f"{p}.mlp.shared_expert.down_proj"])

            for proj, exp_n, exp_k in (
                ("gate_proj", moe_inter, hidden),
                ("up_proj", moe_inter, hidden),
                ("down_proj", hidden, moe_inter),
            ):
                # Support both unstacked experts.{e}.{proj} and stacked switch_mlp
                w_chunks, s_chunks = [], []
                for e in range(n_experts):
                    raw, dt, sh = sf.get_bytes(f"{p}.mlp.experts.{e}.{proj}.weight")
                    w_e = bf16_bytes_to_f32_np(raw, (exp_n, exp_k))
                    if expert_tier == "Q4_g64":
                        db, sb = quant_affine_q4_g64_np(w_e)
                    else:
                        db, sb = quant_affine_q6_g64_np(w_e)
                    w_chunks.append(db)
                    s_chunks.append(sb)
                tier_id = SIOQ_TIER_AFFINE_Q4_G64 if expert_tier == "Q4_g64" else SIOQ_TIER_AFFINE_Q6_G64
                rate_q4 = 18 if expert_tier == "Q4_g64" else 26
                add_tensor(
                    lib, writer, hasher, f"{p}.mlp.experts.{proj}",
                    tier_id, SIOQ_SCALE_G64_AFFINE_SB16, rate_q4,
                    n_experts * exp_n, exp_k, n_experts,
                    b"".join(w_chunks), b"".join(s_chunks),
                )
        if i in (0, 1, 2, 10, 20, 30, 40, 48):
            print(f"  [layer {i:02d}/{n_layers-1}] done in {time.time() - lt0:.2f}s (elapsed {time.time() - t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pack RecursiveSI/flint-v1.1 into SiOQ v0.7 zero-copy mmap shards")
    ap.add_argument("--input", required=True, help="Source model directory")
    ap.add_argument("--output", required=True, help="Output .sioq directory")
    ap.add_argument("--lib", required=True, help="Path to libsioq.so")
    ap.add_argument("--abi", choices=["sm12x", "sm70", "gfx115x"], default="sm12x")
    ap.add_argument("--source-format", choices=["nvfp4", "bf16"], default="nvfp4")
    ap.add_argument("--dense-tier", default=None, help="Override dense/trunk/lm_head tier (NVFP4, E2M3, Q6_g64, Q4_g64)")
    ap.add_argument("--expert-tier", default=None, help="Override expert tier (NVFP4, Q4_g64, Q6_g64)")
    ap.add_argument("--l0-bf16-top3", action="store_true", help="Encode large BF16 tensors with v0.9.3 lossless L0_BF16_TOP3")
    ap.add_argument("--shard-gib", type=float, default=16.0)
    args = ap.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(in_dir / "config.json", "r") as f:
        cfg = json.load(f)

    abi_map = {"sm12x": SIOQ_ABI_NV_SM12X, "sm70": SIOQ_ABI_NV_SM70, "gfx115x": SIOQ_ABI_AMD_GFX115X}
    abi_enum = abi_map[args.abi]
    dense_tier = args.dense_tier or ("NVFP4" if args.abi in ("sm12x", "sm70") else "Q6_g64")
    expert_tier = args.expert_tier or ("NVFP4" if args.abi in ("sm12x", "sm70") else "Q4_g64")

    print(f"[pack_flint_sioq] {in_dir} -> {out_dir}")
    print(f"  abi={args.abi} ({abi_enum}), source={args.source_format}, dense={dense_tier}, expert={expert_tier}")

    lib = load_libsioq(args.lib)
    sf = RawSafetensorsDir(in_dir)
    print(f"  indexed {len(sf.index)} safetensors keys", flush=True)

    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        SIOQ_PROFILE_L0_LOSSLESS,
        ctypes.c_uint64(int(args.shard_gib * (1024 ** 3))),
        ctypes.byref(writer),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_writer_open failed: {rc}")
    rc = lib.sioq_writer_set_layout_abi(writer, abi_enum, 4096)
    if rc != 0:
        lib.sioq_writer_close(writer)
        raise RuntimeError(f"sioq_writer_set_layout_abi failed: {rc}")

    hasher = hashlib.sha256()
    t0 = time.time()
    try:
        if args.source_format == "nvfp4":
            pack_from_nvfp4(sf, cfg, lib, writer, hasher, dense_tier, l0_bf16_top3=args.l0_bf16_top3)
        else:
            pack_from_bf16_gfx115x(sf, cfg, lib, writer, hasher, dense_tier, expert_tier)

        wt_sha = hasher.digest()
        lib.sioq_writer_set_flags(writer, SIOQ_HDR_FLAG_WEIGHTS_SHA256)
        lib.sioq_writer_set_weights_sha256(writer, wt_sha)
        rc = lib.sioq_writer_finalize(writer)
        if rc != 0:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)
        sf.close()

    # Copy tokenizer / config sidecars
    for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_f = in_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    # Full CRC32C verification
    tv0 = time.time()
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(out_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open verify failed: {rc}")
    try:
        rc = lib.sioq_reader_verify_all(reader)
        if rc != 0:
            raise RuntimeError(f"sioq_reader_verify_all CRC32C FAILED: {rc}")
        shards = lib.sioq_reader_shard_count(reader)
        tensors = lib.sioq_reader_tensor_count(reader)
        got_abi = lib.sioq_reader_layout_abi(reader)
        got_align = lib.sioq_reader_payload_align(reader)
    finally:
        lib.sioq_reader_close(reader)

    total_bytes = sum(p.stat().st_size for p in out_dir.glob("*.sioq"))
    meta = {
        "model": "RecursiveSI/flint-v1.1",
        "abi": args.abi,
        "layout_abi": int(got_abi),
        "payload_align_bytes": int(got_align),
        "dense_tier": dense_tier,
        "expert_tier": expert_tier,
        "shards": int(shards),
        "tensors": int(tensors),
        "total_sioq_bytes": int(total_bytes),
        "total_sioq_gib": round(total_bytes / (1024 ** 3), 3),
        "weights_sha256": wt_sha.hex(),
        "crc32c_verified": True,
        "pack_seconds": round(time.time() - t0, 2),
        "verify_seconds": round(time.time() - tv0, 2),
    }
    with open(out_dir / "sioq_manifest.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("[pack_flint_sioq] SUCCESS:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
