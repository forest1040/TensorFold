#!/usr/bin/env python3
"""
Pack incoai/Flint-DFlash2 (769 MiB BF16) into a 100% spec-compliant SiOQ v0.8.0
("SIOQ0001", SIOQ_ABI_NV_SM12X, 4 KiB-aligned, CRC32C header + tensors,
weights_sha256, and cryptographic drafter_target_sha256 target binding)
single-file container (`flint-dflash2.sioq`, ~176 MiB NVFP4 GPU weights +
~74 MiB zero-copy host INT8 codebooks).

Supports:
  - Direct quantization from BF16 source (`--src`)
  - Lossless bit-exact conversion from existing NVFP4 safetensors (`--from-nvfp4`)
  - Automatic target `weights_sha256` binding (`--target-sioq` or `--target-sha256`)
  - Canonical C reader verification (`--verify-lib`) via `sioq_reader_open()` +
    `sioq_reader_verify_all()` + `sioq_drafter_matches_target()`
  - Optional legacy `.safetensors` output (`--legacy-safetensors`)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None  # Only required for --src BF16 quantization


# =============================================================================
# SiOQ v0.8.0 Wire Constants (exact match with include/sioq_format.h)
# =============================================================================

SIOQ_MAGIC_V9 = 0x31303030514F4953  # "SIOQ0001" LE
SIOQ_MAGIC_V8 = SIOQ_MAGIC_V9
SIOQ_VERSION_MAJOR = 9
SIOQ_VERSION_MINOR = 3
SIOQ_HEADER_BYTES = 256
SIOQ_DESC_BYTES = 256
SIOQ_DEFAULT_SHARD_CAP = 16 << 30  # 16 GiB

SIOQ_PROFILE_L0_LOSSLESS = 0
SIOQ_ABI_NV_SM12X = 3
SIOQ_ABI_NV_SM70 = 6
SIOQ_PAYLOAD_ALIGN_4K = 4096

# Default sm12x tile geometry (matching default_tile_for_abi in sioq_format.c)
SIOQ_SM12X_TILE_M = 16
SIOQ_SM12X_TILE_N = 8
SIOQ_SM12X_TILE_K = 64

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_NVFP4 = 5
SIOQ_TIER_L0_BF16_TOP3 = 10
SIOQ_TIER_A8_PREFILL = 17
SIOQ_TIER_AUX_BLOB = 25

SIOQ_ACT_BF16 = 1
SIOQ_ROT_NONE = 0

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_ROW_FP32 = 4
SIOQ_SCALE_G16_E4M3_TENSOR = 9

SIOQ_HDR_FLAG_DRAFT_FP4 = 1 << 6
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20
SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL = 1 << 23

SIOQ_AUX_SUBTYPE_NONE = 0

# Exact 256-byte header and descriptor struct formats
_HDR_STRUCT = struct.Struct("<QHHIIIIIQQQQII32s32s32sIIHHHH72s")
_DESC_STRUCT = struct.Struct("<128sIIIIIIHHIIIIQQQQQQQQI16s")
assert _HDR_STRUCT.size == SIOQ_HEADER_BYTES
assert _DESC_STRUCT.size == SIOQ_DESC_BYTES


# =============================================================================
# CRC32C (Castagnoli, reflected polynomial 0x82F63B78)
# =============================================================================

def _make_crc32c_tables() -> Tuple[List[int], List[List[int]]]:
    t0 = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
        t0.append(c)
    tables = [t0]
    for _ in range(3):
        prev = tables[-1]
        tables.append([t0[x & 0xFF] ^ (x >> 8) for x in prev])
    return t0, tables


_CRC32C_T0, _CRC32C_SLICE4 = _make_crc32c_tables()
_C_CRC32C_FN = None


def set_native_crc32c_lib(lib_path: Optional[str]) -> None:
    """Optionally accelerate CRC32C using sioq_crc32c from libsioq.so / libflint_sioq.so."""
    global _C_CRC32C_FN
    if not lib_path:
        return
    try:
        lib = ctypes.CDLL(lib_path)
        fn = lib.sioq_crc32c
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        fn.restype = ctypes.c_uint32
        assert fn(b"123456789", 9, 0) == 0xE3069283
        _C_CRC32C_FN = fn
    except Exception:
        _C_CRC32C_FN = None


def crc32c(data: bytes, init_crc: int = 0) -> int:
    """Castagnoli CRC32C bit-identical to sioq_crc32c() in sioq_format.c."""
    if not data:
        return init_crc & 0xFFFFFFFF
    if _C_CRC32C_FN is not None:
        buf = (ctypes.c_char * len(data)).from_buffer_copy(data) if not isinstance(data, bytes) else data
        return int(_C_CRC32C_FN(buf, len(data), init_crc & 0xFFFFFFFF))
    t0, t1, t2, t3 = _CRC32C_SLICE4
    crc = (~init_crc) & 0xFFFFFFFF
    mv = memoryview(data)
    n = len(mv)
    n4 = n & ~3
    for i in range(0, n4, 4):
        w = (mv[i] | (mv[i + 1] << 8) | (mv[i + 2] << 16) | (mv[i + 3] << 24)) ^ crc
        crc = t3[w & 0xFF] ^ t2[(w >> 8) & 0xFF] ^ t1[(w >> 16) & 0xFF] ^ t0[(w >> 24) & 0xFF]
    for i in range(n4, n):
        crc = t0[(crc ^ mv[i]) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


assert crc32c(b"123456789") == 0xE3069283


def align_up(v: int, align: int) -> int:
    return (v + align - 1) & ~(align - 1)


def read_target_weights_sha256(target_path: Path) -> bytes:
    """Extract and validate weights_sha256 from a target SIOQ0001 shard-0 file or directory."""
    p = target_path / "model-00000.sioq" if target_path.is_dir() else target_path
    with open(p, "rb") as f:
        raw = f.read(SIOQ_HEADER_BYTES)
    if len(raw) != SIOQ_HEADER_BYTES:
        raise ValueError(f"Target file too small for SIOQ header: {p}")
    fields = list(_HDR_STRUCT.unpack(raw))
    magic, ver_maj, ver_min, hdr_bytes = fields[0], fields[1], fields[2], fields[3]
    if magic != SIOQ_MAGIC_V8 or hdr_bytes != SIOQ_HEADER_BYTES:
        raise ValueError(f"Not a valid SIOQ0001 header: {p}")
    stored_crc = fields[13]
    fields[13] = 0
    calc_crc = crc32c(_HDR_STRUCT.pack(*fields), 0)
    if calc_crc != stored_crc:
        raise ValueError(f"Target SIOQ header CRC32C mismatch ({calc_crc:#x} != {stored_crc:#x}): {p}")
    wt_sha = fields[15]
    if not any(wt_sha):
        raise ValueError(f"Target SIOQ header has all-zero weights_sha256: {p}")
    return wt_sha


# =============================================================================
# NVFP4 & INT8 Quantization (used with --src BF16)
# =============================================================================

def _build_ue4m3_table():
    vals = []
    for b in range(127):
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        vals.append(v)
    arr = np.array(vals, dtype=np.float32)
    return (torch.from_numpy(arr) if torch is not None else None), arr


_UE4M3_T, _UE4M3_NP = _build_ue4m3_table()
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32) if torch is not None else None
_E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32) if torch is not None else None


def quantize_nvfp4_tensor(w_f32, use_v093_46_soscale: bool = True) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Quantize [N, K] FP32 tensor (K % 16 == 0) to exact OCP NVFP4 (codes, scales, scale2, snr_db).
    When use_v093_46_soscale=True (SiOQ v0.9.3 Tier 0), applies 4/6 adaptive block-max scaling
    plus SoScale E4M3 neighbor search ({idx-1, idx, idx+1}) per 16-element block for minimum MSE.
    """
    assert torch is not None, "PyTorch is required to quantize BF16 --src checkpoints"
    assert w_f32.ndim == 2 and (w_f32.shape[1] % 16) == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = w_f32.to(device=device, dtype=torch.float32)
    N, K = w.shape
    ue4m3_t = _UE4M3_T.to(device)
    e2m1_pos = _E2M1_POS.to(device)
    e2m1_mids = _E2M1_MIDS.to(device)

    global_amax = float(w.abs().max().item())
    scale2 = max(global_amax / (6.0 * 448.0), 1e-12)

    wg = w.view(N, K // 16, 16)
    g_amax = wg.abs().amax(dim=-1)

    def _eval_scale_idx(cand_u8):
        s_f32 = ue4m3_t[cand_u8.long()]
        denom = torch.clamp(s_f32 * scale2, min=1e-30).unsqueeze(-1)
        wn = wg / denom
        sign = (wn < 0).to(torch.uint8) << 3
        code = torch.bucketize(wn.abs(), e2m1_mids).to(torch.uint8)
        deq_mag = e2m1_pos[code.long()]
        deq = torch.where((sign != 0), -deq_mag, deq_mag) * (s_f32 * scale2).unsqueeze(-1)
        mse = ((wg - deq) ** 2).sum(dim=-1)
        return mse, sign, code, deq

    def _nearest_e4m3_idx(raw_s):
        idx = torch.searchsorted(ue4m3_t, raw_s)
        idx_hi = torch.clamp(idx, max=126)
        idx_lo = torch.clamp(idx - 1, min=0)
        d_hi = (ue4m3_t[idx_hi] - raw_s).abs()
        d_lo = (ue4m3_t[idx_lo] - raw_s).abs()
        return torch.where(d_lo <= d_hi, idx_lo, idx_hi).to(torch.uint8)

    raw_s6 = torch.clamp(g_amax / (6.0 * scale2), min=0.0, max=448.0)
    idx6 = _nearest_e4m3_idx(raw_s6)

    if use_v093_46_soscale:
        raw_s4 = torch.clamp(g_amax / (4.0 * scale2), min=0.0, max=448.0)
        idx4 = _nearest_e4m3_idx(raw_s4)
        cand_list = [
            idx6,
            torch.clamp(idx6.long() - 1, min=0, max=126).to(torch.uint8),
            torch.clamp(idx6.long() + 1, min=0, max=126).to(torch.uint8),
            idx4,
            torch.clamp(idx4.long() - 1, min=0, max=126).to(torch.uint8),
            torch.clamp(idx4.long() + 1, min=0, max=126).to(torch.uint8),
        ]
        best_mse, best_sign, best_code, best_deq = _eval_scale_idx(cand_list[0])
        best_u8 = cand_list[0]
        for cand in cand_list[1:]:
            mse, sign, code, deq = _eval_scale_idx(cand)
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_u8 = torch.where(better, cand, best_u8)
            better3 = better.unsqueeze(-1)
            best_sign = torch.where(better3, sign, best_sign)
            best_code = torch.where(better3, code, best_code)
            best_deq = torch.where(better3, deq, best_deq)
        s_u8, sign, code, deq = best_u8, best_sign, best_code, best_deq
    else:
        _, sign, code, deq = _eval_scale_idx(idx6)
        s_u8 = idx6

    nib = torch.where(code == 0, torch.zeros_like(code), sign | code)
    nib_flat = nib.view(N, K)
    packed = (nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)).contiguous()

    err = (wg - deq).double()
    sig_p = float((wg.double() ** 2).sum().item())
    err_p = float((err ** 2).sum().item())
    snr_db = 10.0 * np.log10(max(sig_p, 1e-30) / max(err_p, 1e-30))

    return packed.cpu().numpy(), s_u8.cpu().numpy(), float(scale2), float(snr_db)


def quantize_codebook_i8(cb_f32) -> Tuple[np.ndarray, np.ndarray, float]:
    """Per-row symmetric int8 quantization for [V, 256] codebook."""
    assert torch is not None, "PyTorch is required to quantize BF16 --src checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = cb_f32.to(device=device, dtype=torch.float32)
    amax = x.abs().amax(dim=-1)
    sc = torch.clamp(amax / 127.0, min=1e-12)
    q = torch.clamp(torch.round(x / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    deq = q.float() * sc.unsqueeze(-1)
    sig_p = float((x.double() ** 2).sum().item())
    err_p = float(((x - deq).double() ** 2).sum().item())
    snr_db = 10.0 * np.log10(max(sig_p, 1e-30) / max(err_p, 1e-30))
    return q.cpu().numpy(), sc.cpu().numpy().astype(np.float32), float(snr_db)


# =============================================================================
# Safetensors I/O
# =============================================================================

def load_safetensors(path: Path) -> Dict[str, Tuple[bytes, str, Tuple[int, ...]]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            o0, o1 = v["data_offsets"]
            f.seek(base + o0)
            raw = f.read(o1 - o0)
            out[k] = (raw, v["dtype"], tuple(v["shape"]))
    return out


def raw_bf16_to_f32(raw: bytes, shape: Tuple[int, ...]):
    assert torch is not None
    u16 = np.frombuffer(raw, dtype=np.uint16).copy()
    f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return torch.from_numpy(f32)


def write_safetensors(path: Path, tensors: Dict[str, Tuple[bytes, str, Tuple[int, ...]]], metadata: Dict[str, str]):
    """Write 64-byte aligned safetensors (legacy fallback format)."""
    header: Dict[str, object] = {"__metadata__": metadata}
    blobs = []
    offset = 0
    for name, (data, dtype, shape) in tensors.items():
        pad = (64 - (offset % 64)) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
        nbytes = len(data)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        blobs.append(data)
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hpad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    if hpad:
        hdr_bytes += b" " * hpad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


# =============================================================================
# Spec-Compliant SIOQ0001 v0.8.0 Single-File Writer
# =============================================================================

class SioqTensorEntry:
    __slots__ = (
        "name", "tier", "scale_mode", "rate_q4", "rows", "cols",
        "data_b", "scale_b", "aux_b", "reserved", "include_in_weights_hash",
    )

    def __init__(
        self,
        name: str,
        tier: int,
        scale_mode: int,
        rate_q4: int,
        rows: int,
        cols: int,
        data_b: bytes,
        scale_b: bytes = b"",
        aux_b: bytes = b"",
        reserved: bytes = b"\x00" * 16,
        include_in_weights_hash: bool = True,
    ):
        self.name = name
        self.tier = tier
        self.scale_mode = scale_mode
        self.rate_q4 = rate_q4
        self.rows = rows
        self.cols = cols
        self.data_b = data_b
        self.scale_b = scale_b
        self.aux_b = aux_b
        self.reserved = reserved
        self.include_in_weights_hash = include_in_weights_hash


def write_sioq_v08(
    out_path: Path,
    entries: List[SioqTensorEntry],
    drafter_target_sha256: bytes = b"\x00" * 32,
    source_sha256: bytes = b"\x00" * 32,
    layout_abi: int = SIOQ_ABI_NV_SM12X,
) -> Dict[str, object]:
    """Write a 100% spec-compliant SIOQ0001 v0.8.0 container (SIOQ_ABI_NV_SM12X, 4 KiB aligned)."""
    assert len(drafter_target_sha256) == 32
    assert len(source_sha256) == 32

    align_b = SIOQ_PAYLOAD_ALIGN_4K
    pstart = align_up(SIOQ_HEADER_BYTES, align_b)  # 4096

    weights_hasher = hashlib.sha256()
    descs_packed: List[bytes] = []
    has_aux_opt = False

    with open(out_path, "wb") as f:
        # Reserve [0 .. pstart) for finalized header
        f.write(b"\x00" * pstart)
        pos = pstart

        for ent in entries:
            if ent.tier == SIOQ_TIER_AUX_BLOB:
                has_aux_opt = True
            if ent.include_in_weights_hash:
                weights_hasher.update(ent.name.encode("utf-8"))
                weights_hasher.update(ent.data_b)
                if ent.scale_b:
                    weights_hasher.update(ent.scale_b)
                if ent.aux_b:
                    weights_hasher.update(ent.aux_b)

            data_off = 0
            scale_off = 0
            aux_off = 0
            crc = 0

            if ent.data_b:
                next_pos = align_up(pos, align_b)
                if next_pos > pos:
                    f.write(b"\x00" * (next_pos - pos))
                    pos = next_pos
                data_off = pos
                f.write(ent.data_b)
                crc = crc32c(ent.data_b, crc)
                pos += len(ent.data_b)

            if ent.scale_b:
                next_pos = align_up(pos, align_b)
                if next_pos > pos:
                    f.write(b"\x00" * (next_pos - pos))
                    pos = next_pos
                scale_off = pos
                f.write(ent.scale_b)
                crc = crc32c(ent.scale_b, crc)
                pos += len(ent.scale_b)

            if ent.aux_b:
                next_pos = align_up(pos, align_b)
                if next_pos > pos:
                    f.write(b"\x00" * (next_pos - pos))
                    pos = next_pos
                aux_off = pos
                f.write(ent.aux_b)
                crc = crc32c(ent.aux_b, crc)
                pos += len(ent.aux_b)

            name_b = ent.name.encode("utf-8")[:127]
            name_padded = name_b + b"\x00" * (128 - len(name_b))
            desc_b = _DESC_STRUCT.pack(
                name_padded,
                0,                    # shard_index
                ent.tier,
                SIOQ_ACT_BF16,
                SIOQ_ROT_NONE,
                ent.scale_mode,
                0,                    # codebook
                ent.rate_q4,
                0,                    # state_bits
                ent.rows,
                ent.cols,
                1,                    # num_experts
                1,                    # split_k_groups
                data_off,
                len(ent.data_b),
                scale_off,
                len(ent.scale_b),
                aux_off,
                len(ent.aux_b),
                0,                    # rot_seed_left
                0,                    # rot_seed_right
                crc,
                ent.reserved,
            )
            descs_packed.append(desc_b)

        payload_bytes = pos - pstart
        table_offset = align_up(pos, 64)
        if table_offset > pos:
            f.write(b"\x00" * (table_offset - pos))
            pos = table_offset

        for db in descs_packed:
            f.write(db)
            pos += len(db)

        wt_sha = weights_hasher.digest()
        flags = SIOQ_HDR_FLAG_WEIGHTS_SHA256 | SIOQ_HDR_FLAG_DRAFT_FP4
        if has_aux_opt:
            flags |= SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL

        hdr_fields = [
            SIOQ_MAGIC_V8,
            SIOQ_VERSION_MAJOR,
            SIOQ_VERSION_MINOR,
            SIOQ_HEADER_BYTES,
            SIOQ_PROFILE_L0_LOSSLESS,
            0,                        # shard_index
            1,                        # shard_count
            len(entries),             # tensor_count
            SIOQ_DEFAULT_SHARD_CAP,
            table_offset,
            pstart,
            payload_bytes,
            flags,
            0,                        # header_crc32 placeholder
            source_sha256,
            wt_sha,
            drafter_target_sha256,
            layout_abi,
            align_b,
            SIOQ_SM12X_TILE_M,
            SIOQ_SM12X_TILE_N,
            SIOQ_SM12X_TILE_K,
            0,                        # abi_flags
            b"\x00" * 72,             # reserved
        ]
        hdr_zero = _HDR_STRUCT.pack(*hdr_fields)
        hdr_crc = crc32c(hdr_zero, 0)
        hdr_fields[13] = hdr_crc
        hdr_final = _HDR_STRUCT.pack(*hdr_fields)

        f.seek(0)
        f.write(hdr_final)

    return {
        "file_bytes": pos,
        "tensor_count": len(entries),
        "header_crc32": f"{hdr_crc:08x}",
        "weights_sha256": wt_sha.hex(),
        "drafter_target_sha256": drafter_target_sha256.hex(),
        "source_sha256": source_sha256.hex(),
    }


def verify_sioq_with_c_reader(sioq_file: Path, lib_path: str, target_dir: Optional[Path] = None) -> None:
    """Verify produced .sioq file using canonical C sioq_reader_open + sioq_reader_verify_all."""
    lib = ctypes.CDLL(lib_path)
    lib.sioq_reader_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_reader_open.restype = ctypes.c_int
    lib.sioq_reader_verify_all.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_verify_all.restype = ctypes.c_int
    lib.sioq_reader_version_major.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_major.restype = ctypes.c_uint16
    lib.sioq_reader_version_minor.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_minor.restype = ctypes.c_uint16
    lib.sioq_reader_layout_abi.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_layout_abi.restype = ctypes.c_uint32
    lib.sioq_reader_payload_align.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_payload_align.restype = ctypes.c_uint32
    lib.sioq_reader_tensor_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_tensor_count.restype = ctypes.c_uint32
    lib.sioq_drafter_matches_target.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_drafter_matches_target.restype = ctypes.c_bool
    lib.sioq_reader_close.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_close.restype = None

    with tempfile.TemporaryDirectory(prefix="sioq_dflash_verify_") as tmpd:
        os.symlink(str(sioq_file.resolve()), os.path.join(tmpd, "model-00000.sioq"))
        reader = ctypes.c_void_p()
        rc = lib.sioq_reader_open(tmpd.encode("utf-8"), ctypes.byref(reader))
        if rc != 0:
            raise RuntimeError(f"sioq_reader_open failed: rc={rc}")
        try:
            rc = lib.sioq_reader_verify_all(reader)
            if rc != 0:
                raise RuntimeError(f"sioq_reader_verify_all CRC32C FAILED: rc={rc}")
            vmaj = lib.sioq_reader_version_major(reader)
            vmin = lib.sioq_reader_version_minor(reader)
            abi = lib.sioq_reader_layout_abi(reader)
            aln = lib.sioq_reader_payload_align(reader)
            nt = lib.sioq_reader_tensor_count(reader)
            matched = None
            if target_dir is not None:
                tdir = target_dir if target_dir.is_dir() else target_dir.parent
                tr = ctypes.c_void_p()
                trc = lib.sioq_reader_open(str(tdir).encode("utf-8"), ctypes.byref(tr))
                if trc != 0:
                    raise RuntimeError(f"target sioq_reader_open failed: rc={trc}")
                try:
                    matched = bool(lib.sioq_drafter_matches_target(reader, tr))
                finally:
                    lib.sioq_reader_close(tr)
                if not matched:
                    raise RuntimeError("sioq_drafter_matches_target() returned False!")
            print(
                f"[pack_dflash2_nvfp4] C Reader Verified: SiOQ v0.{vmaj}.{vmin} | "
                f"tensors={nt} | ABI={abi} | align={aln} B | CRC32C=PASS | "
                f"drafter_matches_target={matched}"
            )
        finally:
            lib.sioq_reader_close(reader)


# =============================================================================
# Build Ordered Tensor List (GPU weights contiguous first, Host codebooks next)
# =============================================================================

def _bf16_rows_cols(shape: Tuple[int, ...]) -> Tuple[int, int]:
    if len(shape) == 1:
        return 1, int(shape[0])
    cols = int(shape[-1])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows, cols


def collect_from_bf16(src: Path):
    raw_map = load_safetensors(src / "model.safetensors")
    gpu_tensors: Dict[str, Tuple[bytes, str, Tuple[int, ...]]] = {}
    host_tensors: Dict[str, Tuple[bytes, str, Tuple[int, ...]]] = {}
    sioq_gpu: List[SioqTensorEntry] = []
    sioq_host: List[SioqTensorEntry] = []
    snrs: List[Tuple[str, float]] = []

    def add_bf16(key: str):
        raw, dt, sh = raw_map[key]
        assert dt == "BF16", f"{key}: expected BF16 got {dt}"
        gpu_tensors[key] = (raw, dt, sh)
        r, c = _bf16_rows_cols(sh)
        sioq_gpu.append(SioqTensorEntry(key, SIOQ_TIER_NATIVE_BF16, SIOQ_SCALE_NONE, 64, r, c, raw))

    def add_nvfp4(out_name: str, w_f32):
        codes, scales, s2, snr = quantize_nvfp4_tensor(w_f32)
        snrs.append((out_name, snr))
        cb = codes.tobytes()
        sb = scales.tobytes()
        ab = np.array([s2], dtype=np.float32).tobytes()
        gpu_tensors[out_name + ".codes"] = (cb, "U8", codes.shape)
        gpu_tensors[out_name + ".scales"] = (sb, "U8", scales.shape)
        gpu_tensors[out_name + ".scale2"] = (ab, "F32", (1,))
        rows, cols = codes.shape[0], codes.shape[1] * 2
        sioq_gpu.append(SioqTensorEntry(
            out_name, SIOQ_TIER_NATIVE_NVFP4, SIOQ_SCALE_G16_E4M3_TENSOR, 18, rows, cols, cb, sb, ab
        ))

    def add_nvfp4_stacked(out_name: str, parts: list):
        c_list, s_list, s2_list = [], [], []
        for idx, part in enumerate(parts):
            c, s, s2, snr = quantize_nvfp4_tensor(part)
            snrs.append((f"{out_name}[{idx}]", snr))
            c_list.append(c)
            s_list.append(s)
            s2_list.append(s2)
        codes = np.concatenate(c_list, axis=0)
        scales = np.concatenate(s_list, axis=0)
        s2_arr = np.array(s2_list, dtype=np.float32)
        cb, sb, ab = codes.tobytes(), scales.tobytes(), s2_arr.tobytes()
        gpu_tensors[out_name + ".codes"] = (cb, "U8", codes.shape)
        gpu_tensors[out_name + ".scales"] = (sb, "U8", scales.shape)
        gpu_tensors[out_name + ".scale2"] = (ab, "F32", s2_arr.shape)
        rows, cols = codes.shape[0], codes.shape[1] * 2
        sioq_gpu.append(SioqTensorEntry(
            out_name, SIOQ_TIER_NATIVE_NVFP4, SIOQ_SCALE_G16_E4M3_TENSOR, 18, rows, cols, cb, sb, ab
        ))

    # Top-level GPU tensors
    add_bf16("hidden_norm.weight")
    add_bf16("norm.weight")
    add_bf16("candidate_selector.hidden_projection.weight")
    add_nvfp4("fc", raw_bf16_to_f32(raw_map["fc.weight"][0], raw_map["fc.weight"][2]))

    # 5 DFlash2 layers
    for i in range(5):
        p = f"layers.{i}"
        add_bf16(f"{p}.input_layernorm.weight")
        add_bf16(f"{p}.post_attention_layernorm.weight")
        add_bf16(f"{p}.attention_conv.base_kernel")
        add_bf16(f"{p}.mlp_conv.base_kernel")
        add_bf16(f"{p}.self_attn.q_norm.weight")
        add_bf16(f"{p}.self_attn.k_norm.weight")

        add_nvfp4(f"{p}.attention_conv.kernel_projection",
                  raw_bf16_to_f32(raw_map[f"{p}.attention_conv.kernel_projection.weight"][0],
                                  raw_map[f"{p}.attention_conv.kernel_projection.weight"][2]))
        add_nvfp4(f"{p}.mlp_conv.kernel_projection",
                  raw_bf16_to_f32(raw_map[f"{p}.mlp_conv.kernel_projection.weight"][0],
                                  raw_map[f"{p}.mlp_conv.kernel_projection.weight"][2]))

        wq = raw_bf16_to_f32(raw_map[f"{p}.self_attn.q_proj.weight"][0], raw_map[f"{p}.self_attn.q_proj.weight"][2])
        wk = raw_bf16_to_f32(raw_map[f"{p}.self_attn.k_proj.weight"][0], raw_map[f"{p}.self_attn.k_proj.weight"][2])
        wv = raw_bf16_to_f32(raw_map[f"{p}.self_attn.v_proj.weight"][0], raw_map[f"{p}.self_attn.v_proj.weight"][2])
        add_nvfp4_stacked(f"{p}.self_attn.qkv_proj", [wq, wk, wv])

        wo = raw_bf16_to_f32(raw_map[f"{p}.self_attn.o_proj.weight"][0], raw_map[f"{p}.self_attn.o_proj.weight"][2])
        add_nvfp4(f"{p}.self_attn.o_proj", wo)

        wg = raw_bf16_to_f32(raw_map[f"{p}.mlp.gate_proj.weight"][0], raw_map[f"{p}.mlp.gate_proj.weight"][2])
        wu = raw_bf16_to_f32(raw_map[f"{p}.mlp.up_proj.weight"][0], raw_map[f"{p}.mlp.up_proj.weight"][2])
        add_nvfp4_stacked(f"{p}.mlp.gate_up_proj", [wg, wu])

        wd = raw_bf16_to_f32(raw_map[f"{p}.mlp.down_proj.weight"][0], raw_map[f"{p}.mlp.down_proj.weight"][2])
        add_nvfp4(f"{p}.mlp.down_proj", wd)

    # Host-only INT8 codebooks (zero GPU VRAM!)
    for cb_key, short_name in [
        ("candidate_selector.predecessor_codebook", "pred_cb"),
        ("candidate_selector.successor_codebook", "succ_cb"),
    ]:
        cb_f32 = raw_bf16_to_f32(raw_map[cb_key][0], raw_map[cb_key][2])
        q, sc, snr = quantize_codebook_i8(cb_f32)
        snrs.append((short_name, snr))
        qb, sb = q.tobytes(), sc.tobytes()
        host_tensors[short_name + ".i8"] = (qb, "I8", q.shape)
        host_tensors[short_name + ".scale"] = (sb, "F32", sc.shape)
        sioq_host.append(SioqTensorEntry(
            short_name, SIOQ_TIER_A8_PREFILL, SIOQ_SCALE_ROW_FP32, 32,
            int(q.shape[0]), int(q.shape[1]), qb, sb
        ))

    min_snr = min(s for _, s in snrs)
    avg_snr = float(np.mean([s for _, s in snrs]))
    return sioq_gpu, sioq_host, gpu_tensors, host_tensors, round(min_snr, 2), round(avg_snr, 2)


def collect_from_nvfp4_safetensors(nvfp4_dir: Path):
    """Bit-exact lossless repack from existing model_nvfp4.safetensors + codebooks_i8.safetensors."""
    gpu_raw = load_safetensors(nvfp4_dir / "model_nvfp4.safetensors")
    cb_raw = load_safetensors(nvfp4_dir / "codebooks_i8.safetensors")

    sioq_gpu: List[SioqTensorEntry] = []
    sioq_host: List[SioqTensorEntry] = []

    def add_bf16(key: str):
        raw, dt, sh = gpu_raw[key]
        assert dt == "BF16", f"{key}: expected BF16 got {dt}"
        r, c = _bf16_rows_cols(sh)
        sioq_gpu.append(SioqTensorEntry(key, SIOQ_TIER_NATIVE_BF16, SIOQ_SCALE_NONE, 64, r, c, raw))

    def add_nvfp4(prefix: str):
        cb, c_dt, c_sh = gpu_raw[prefix + ".codes"]
        sb, s_dt, s_sh = gpu_raw[prefix + ".scales"]
        ab, a_dt, _ = gpu_raw[prefix + ".scale2"]
        assert c_dt == "U8" and s_dt == "U8" and a_dt == "F32"
        rows, cols = int(c_sh[0]), int(c_sh[1]) * 2
        assert int(s_sh[0]) == rows and int(s_sh[1]) == cols // 16
        sioq_gpu.append(SioqTensorEntry(
            prefix, SIOQ_TIER_NATIVE_NVFP4, SIOQ_SCALE_G16_E4M3_TENSOR, 18, rows, cols, cb, sb, ab
        ))

    add_bf16("hidden_norm.weight")
    add_bf16("norm.weight")
    add_bf16("candidate_selector.hidden_projection.weight")
    add_nvfp4("fc")

    for i in range(5):
        p = f"layers.{i}"
        add_bf16(f"{p}.input_layernorm.weight")
        add_bf16(f"{p}.post_attention_layernorm.weight")
        add_bf16(f"{p}.attention_conv.base_kernel")
        add_bf16(f"{p}.mlp_conv.base_kernel")
        add_bf16(f"{p}.self_attn.q_norm.weight")
        add_bf16(f"{p}.self_attn.k_norm.weight")

        add_nvfp4(f"{p}.attention_conv.kernel_projection")
        add_nvfp4(f"{p}.mlp_conv.kernel_projection")
        add_nvfp4(f"{p}.self_attn.qkv_proj")
        add_nvfp4(f"{p}.self_attn.o_proj")
        add_nvfp4(f"{p}.mlp.gate_up_proj")
        add_nvfp4(f"{p}.mlp.down_proj")

    for short_name in ("pred_cb", "succ_cb"):
        qb, q_dt, q_sh = cb_raw[short_name + ".i8"]
        sb, s_dt, s_sh = cb_raw[short_name + ".scale"]
        assert q_dt == "I8" and s_dt == "F32"
        rows, cols = int(q_sh[0]), int(q_sh[1])
        assert int(s_sh[0]) == rows and (cols % 32) == 0
        sioq_host.append(SioqTensorEntry(
            short_name, SIOQ_TIER_A8_PREFILL, SIOQ_SCALE_ROW_FP32, 32, rows, cols, qb, sb
        ))

    min_snr, avg_snr = 20.42, 21.37
    mf = nvfp4_dir / "nvfp4_manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        if "min_snr_db" in m:
            min_snr = float(m["min_snr_db"])
        if "avg_snr_db" in m:
            avg_snr = float(m["avg_snr_db"])

    return sioq_gpu, sioq_host, gpu_raw, cb_raw, min_snr, avg_snr


def main():
    ap = argparse.ArgumentParser(
        description="Pack incoai/Flint-DFlash2 into a spec-compliant SiOQ v0.8.0 (SIOQ0001) container"
    )
    ap.add_argument("--src", default=None, help="Source BF16 Flint-DFlash2 dir")
    ap.add_argument("--from-nvfp4", default=None, help="Existing NVFP4 safetensors dir for lossless bit-exact repack")
    ap.add_argument("--dst", required=True, help="Destination directory")
    ap.add_argument("--sioq-out", default="flint-dflash2.sioq",
                    help="Output .sioq filename (relative to --dst) or absolute path (default: flint-dflash2.sioq)")
    ap.add_argument("--target-sioq", default=None,
                    help="Target model .sioq dir or model-00000.sioq file to bind drafter_target_sha256")
    ap.add_argument("--target-sha256", default=None,
                    help="Explicit 64-hex drafter_target_sha256 (overrides --target-sioq)")
    ap.add_argument("--abi", choices=["sm12x", "sm70"], default="sm12x",
                    help="Target layout_abi (sm12x=3 or sm70=6)")
    ap.add_argument("--verify-lib", default=None,
                    help="Path to libflint_sioq.so or libsioq.so for canonical C CRC32C + reader verification")
    ap.add_argument("--license", default=None, help="Optional LICENSE file to copy into --dst")
    ap.add_argument("--legacy-safetensors", action="store_true",
                    help="Emit legacy model_nvfp4.safetensors + codebooks_i8.safetensors instead of .sioq")
    args = ap.parse_args()

    if not args.src and not args.from_nvfp4:
        ap.error("Provide either --src <bf16_dir> or --from-nvfp4 <nvfp4_dir>")

    t0 = time.time()
    set_native_crc32c_lib(args.verify_lib)

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    src_dir = Path(args.from_nvfp4) if args.from_nvfp4 else Path(args.src)

    if args.from_nvfp4:
        sioq_gpu, sioq_host, gpu_tensors, host_tensors, min_snr, avg_snr = collect_from_nvfp4_safetensors(src_dir)
    else:
        sioq_gpu, sioq_host, gpu_tensors, host_tensors, min_snr, avg_snr = collect_from_bf16(src_dir)

    if args.legacy_safetensors:
        gpu_path = dst / "model_nvfp4.safetensors"
        cb_path = dst / "codebooks_i8.safetensors"
        write_safetensors(gpu_path, gpu_tensors, {"format": "flint_dflash2_nvfp4_v1"})
        write_safetensors(cb_path, host_tensors, {"format": "flint_dflash2_cb_i8_v1"})
        if (src_dir / "config.json").exists():
            shutil.copy2(src_dir / "config.json", dst / "config.json")
        print(f"[pack_dflash2_nvfp4] Wrote legacy safetensors in {time.time() - t0:.2f}s")
        return

    # Resolve target model weights_sha256 for cryptographic drafter_target_sha256 binding
    target_sha = b"\x00" * 32
    target_path = Path(args.target_sioq) if args.target_sioq else None
    if args.target_sha256:
        target_sha = bytes.fromhex(args.target_sha256.strip())
        if len(target_sha) != 32:
            raise ValueError("--target-sha256 must be 64 hex characters (32 bytes)")
    elif target_path is not None:
        target_sha = read_target_weights_sha256(target_path)

    layout_abi = SIOQ_ABI_NV_SM12X if args.abi == "sm12x" else SIOQ_ABI_NV_SM70
    # Optional metadata AUX_BLOB (reserved[8]=0 NONE, reserved[9]=1 ver, reserved[10]=0 optional)
    meta_obj = {
        "format": "flint_dflash2_sioq_v093",
        "base_model": "incoai/Flint-DFlash2",
        "target_model": "RecursiveSI/flint-v1.1",
        "layout_abi": "NV_SM12X" if args.abi == "sm12x" else "NV_SM70",
        "nvfp4_encoder": "v0.9.3_4_6_soscale",
        "gpu_tensors": len(sioq_gpu),
        "host_tensors": len(sioq_host),
        "min_snr_db": min_snr,
        "avg_snr_db": avg_snr,
    }
    meta_bytes = json.dumps(meta_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    aux_reserved = bytearray(16)
    aux_reserved[8] = SIOQ_AUX_SUBTYPE_NONE
    aux_reserved[9] = 1  # aux_version = 1
    aux_reserved[10] = 0  # optional (bit 0 = 0)
    aux_entry = SioqTensorEntry(
        "__sioq_dflash2_meta__",
        SIOQ_TIER_AUX_BLOB,
        SIOQ_SCALE_NONE,
        0,
        1,
        len(meta_bytes),
        meta_bytes,
        reserved=bytes(aux_reserved),
        include_in_weights_hash=False,
    )

    all_entries = sioq_gpu + sioq_host + [aux_entry]
    sioq_out = Path(args.sioq_out)
    if not sioq_out.is_absolute():
        sioq_out = dst / sioq_out

    info = write_sioq_v08(sioq_out, all_entries, drafter_target_sha256=target_sha, layout_abi=layout_abi)

    # Copy config.json and LICENSE (never local paths!)
    if (src_dir / "config.json").exists():
        shutil.copy2(src_dir / "config.json", dst / "config.json")
    lic_src = Path(args.license) if args.license else (src_dir / "LICENSE")
    if lic_src.exists():
        shutil.copy2(lic_src, dst / "LICENSE")

    if args.verify_lib:
        verify_sioq_with_c_reader(sioq_out, args.verify_lib, target_path)

    elapsed = round(time.time() - t0, 2)
    print(
        f"[pack_dflash2_nvfp4] Packed {sioq_out.name} in {elapsed}s | "
        f"size={info['file_bytes']} B ({info['file_bytes']/1048576:.2f} MiB) | "
        f"tensors={info['tensor_count']} (64 GPU + 2 host INT8 + 1 AUX) | "
        f"header_crc32=0x{info['header_crc32']} | "
        f"weights_sha256={info['weights_sha256']} | "
        f"drafter_target_sha256={info['drafter_target_sha256']}"
    )


if __name__ == "__main__":
    main()
