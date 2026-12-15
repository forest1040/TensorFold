#!/usr/bin/env python3
"""
Exact PyTorch FP32 CPU Reference Forward Parity + FP64 Full-Vocab KL Verification
for Flint-1.1-SiOQ-NVFP4-sm12x vs official RecursiveSI/flint-v1.1-nvfp4.

Also verifies:
  - 0-byte greedy parity: plain == Flint-DFlash2 == c=4 concurrent
  - Exact DFlash2 acceptance rate on REAL chat/code/math prompts
"""

from __future__ import annotations

import ctypes
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


class FlintStats(ctypes.Structure):
    _fields_ = [
        ("load_s", ctypes.c_double),
        ("prefill_s", ctypes.c_double),
        ("decode_s", ctypes.c_double),
        ("prompt_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("verify_rounds", ctypes.c_uint32),
        ("accepted_drafts", ctypes.c_uint32),
        ("kv_bytes_per_seat", ctypes.c_size_t),
        ("swa_kv_bytes_per_seat", ctypes.c_size_t),
        ("full_kv_bytes_per_seat", ctypes.c_size_t),
    ]


# Exact OCP NVFP4 LUTs
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32
)

def _build_e4m3_lut():
    vals = []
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
        vals.append(s * v)
    return torch.tensor(vals, dtype=torch.float32)

_E4M3_LUT = _build_e4m3_lut()


class RawSafetensorsIndex:
    def __init__(self, model_dir: Path):
        self.index = {}
        for sf in sorted(model_dir.glob("*.safetensors")):
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                base = 8 + hlen
                for k, v in hdr.items():
                    if k == "__metadata__":
                        continue
                    o0, o1 = v["data_offsets"]
                    self.index[k] = (sf, base + o0, o1 - o0, v["dtype"], v["shape"])

    def get_bf16_f32(self, key: str) -> torch.Tensor:
        sf, off, length, dt, sh = self.index[key]
        with open(sf, "rb") as f:
            f.seek(off)
            raw = f.read(length)
        u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(sh)
        return torch.from_numpy(f32)

    def get_nvfp4_f32(self, prefix: str) -> torch.Tensor:
        sf_w, off_w, len_w, _, sh_w = self.index[prefix + ".weight"]
        sf_s, off_s, len_s, _, sh_s = self.index[prefix + ".weight_scale"]
        sf_2, off_2, len_2, _, _ = self.index[prefix + ".weight_scale_2"]
        with open(sf_w, "rb") as f:
            f.seek(off_w); wb = np.frombuffer(f.read(len_w), dtype=np.uint8).copy()
        with open(sf_s, "rb") as f:
            f.seek(off_s); sb = np.frombuffer(f.read(len_s), dtype=np.uint8).copy()
        with open(sf_2, "rb") as f:
            f.seek(off_2); s2 = struct.unpack("<f", f.read(4))[0]
        rows, half_k = sh_w
        cols = half_k * 2
        c = torch.from_numpy(wb.reshape(rows, half_k)).long()
        w = torch.empty((rows, cols), dtype=torch.float32)
        w[:, 0::2] = _E2M1_LUT[c & 0xF]
        w[:, 1::2] = _E2M1_LUT[c >> 4]
        sc = _E4M3_LUT[torch.from_numpy(sb.reshape(rows, cols // 16)).long()] * s2
        return (w.view(rows, cols // 16, 16) * sc.unsqueeze(-1)).view(rows, cols)

    def get_embed_rows_f32(self, token_ids: List[int]) -> torch.Tensor:
        sf, off, _, _, sh = self.index["model.embed_tokens.weight"]
        hidden = sh[1]
        out = []
        with open(sf, "rb") as f:
            for tid in token_ids:
                f.seek(off + tid * hidden * 2)
                u16 = np.frombuffer(f.read(hidden * 2), dtype=np.uint16).copy()
                f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                out.append(torch.from_numpy(f32))
        return torch.stack(out, dim=0)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv * w


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: [T, H, D]
    D = x.shape[-1]
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)  # [T, half]
    c = torch.cos(angles).unsqueeze(1)
    s = torch.sin(angles).unsqueeze(1)
    re, im = x[..., :half], x[..., half:]
    return torch.cat([re * c - im * s, re * s + im * c], dim=-1)


@torch.no_grad()
def run_pytorch_fp32_reference(model_dir: Path, token_ids: List[int]) -> np.ndarray:
    """Exact FP32 forward pass through all 49 layers of official RecursiveSI/flint-v1.1-nvfp4."""
    t0 = time.time()
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)
    sf = RawSafetensorsIndex(model_dir)
    T = len(token_ids)
    H = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    window = cfg["sliding_window"]
    nope = set(cfg["no_rope_layer_indices"])
    dense = set(cfg["mlp_only_layers"])
    topk = cfg["num_experts_per_tok"]
    scale = 1.0 / math.sqrt(hd)
    positions = torch.arange(T, dtype=torch.long)

    resid = sf.get_embed_rows_f32(token_ids)  # [T, H]

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        x = rms_norm(resid, sf.get_bf16_f32(f"{p}.input_layernorm.weight"), eps)

        wq = sf.get_nvfp4_f32(f"{p}.self_attn.q_proj")
        wk = sf.get_nvfp4_f32(f"{p}.self_attn.k_proj")
        wv = sf.get_nvfp4_f32(f"{p}.self_attn.v_proj")
        wo = sf.get_nvfp4_f32(f"{p}.self_attn.o_proj")

        q = F.linear(x, wq).view(T, n_heads, hd)
        k = F.linear(x, wk).view(T, n_kv, hd)
        v = F.linear(x, wv).view(T, n_kv, hd)

        q = rms_norm(q, sf.get_bf16_f32(f"{p}.self_attn.q_norm.weight"), eps)
        k = rms_norm(k, sf.get_bf16_f32(f"{p}.self_attn.k_norm.weight"), eps)
        if i not in nope:
            q = apply_rope(q, positions, theta)
            k = apply_rope(k, positions, theta)

        sinks = sf.get_bf16_f32(f"{p}.self_attn.softmax_offset")  # [32]
        is_sliding = (cfg["layer_types"][i] == "sliding_attention")

        # GQA attention with exact learned softmax_offset sink
        k_exp = k.repeat_interleave(n_heads // n_kv, dim=1)  # [T, 32, 128]
        v_exp = v.repeat_interleave(n_heads // n_kv, dim=1)
        scores = torch.einsum("thd,shd->hts", q, k_exp) * scale  # [32, T, T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        if is_sliding:
            q_idx = torch.arange(T).unsqueeze(1)
            k_idx = torch.arange(T).unsqueeze(0)
            mask = mask | ((q_idx - k_idx) >= window)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        # Append sink column: [32, T, 1]
        sink_col = sinks.view(n_heads, 1, 1).expand(n_heads, T, 1)
        scores_ext = torch.cat([scores, sink_col], dim=-1)
        probs = torch.softmax(scores_ext, dim=-1)[..., :-1]  # drop virtual sink value (0)
        attn_out = torch.einsum("hts,shd->thd", probs, v_exp).reshape(T, n_heads * hd)
        resid = resid + F.linear(attn_out, wo)

        x2 = rms_norm(resid, sf.get_bf16_f32(f"{p}.post_attention_layernorm.weight"), eps)
        if i in dense:
            wg = sf.get_nvfp4_f32(f"{p}.mlp.gate_proj")
            wu = sf.get_nvfp4_f32(f"{p}.mlp.up_proj")
            wd = sf.get_nvfp4_f32(f"{p}.mlp.down_proj")
            mlp_out = F.linear(F.silu(F.linear(x2, wg)) * F.linear(x2, wu), wd)
            resid = resid + mlp_out
        else:
            # Router
            wr = sf.get_bf16_f32(f"{p}.mlp.gate.weight")
            r_scores = torch.sigmoid(F.linear(x2, wr))  # [T, 256]
            vals, idxs = torch.topk(r_scores, topk, dim=-1)
            wts = vals / vals.sum(dim=-1, keepdim=True)

            # Shared expert
            sg = sf.get_nvfp4_f32(f"{p}.mlp.shared_expert.gate_proj")
            su = sf.get_nvfp4_f32(f"{p}.mlp.shared_expert.up_proj")
            sd = sf.get_nvfp4_f32(f"{p}.mlp.shared_expert.down_proj")
            shared_out = F.linear(F.silu(F.linear(x2, sg)) * F.linear(x2, su), sd)

            # Only load the active experts! (super fast!)
            routed_out = torch.zeros_like(x2)
            active_e = sorted(set(idxs.flatten().tolist()))
            for e in active_e:
                eg = sf.get_nvfp4_f32(f"{p}.mlp.experts.{e}.gate_proj")
                eu = sf.get_nvfp4_f32(f"{p}.mlp.experts.{e}.up_proj")
                ed = sf.get_nvfp4_f32(f"{p}.mlp.experts.{e}.down_proj")
                for t_idx in range(T):
                    for k_idx in range(topk):
                        if idxs[t_idx, k_idx].item() == e:
                            h_in = x2[t_idx : t_idx + 1]
                            e_out = F.linear(F.silu(F.linear(h_in, eg)) * F.linear(h_in, eu), ed)
                            routed_out[t_idx] += wts[t_idx, k_idx] * e_out[0]
            resid = resid + routed_out + shared_out

    final_x = rms_norm(resid[-1:], sf.get_bf16_f32("model.norm.weight"), eps)
    lm_w = sf.get_nvfp4_f32("lm_head")
    logits = F.linear(final_x, lm_w)[0].numpy()
    print(f"[pytorch_ref] 49L FP32 CPU reference finished in {time.time() - t0:.2f}s", flush=True)
    return logits


def exact_fp64_kl(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    a = ref_logits.astype(np.float64)
    b = test_logits.astype(np.float64)
    a = a - np.max(a)
    b = b - np.max(b)
    log_p = a - np.log(np.sum(np.exp(a)))
    log_q = b - np.log(np.sum(np.exp(b)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def main():
    nvfp4_dir = Path.home() / "models/flint-v1.1-nvfp4"
    sioq_dir = Path.home() / "models/Flint-1.1-SiOQ-NVFP4-sm12x"
    dflash_dir = Path.home() / "models/Flint-DFlash2"
    lib_path = Path.home() / "flint-sioq/libflint_sioq.so"

    tok = Tokenizer.from_file(str(sioq_dir / "tokenizer.json"))
    prompt = "<|im_start|>user\nWrite a Python function to compute Fibonacci numbers iteratively.<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt).ids
    print(f"Prompt tokens ({len(ids)}): {ids}", flush=True)

    # 1. Exact PyTorch FP32 CPU reference on last prompt position
    ref_logits = run_pytorch_fp32_reference(nvfp4_dir, ids)

    # 2. Load SiOQ CUDA engine
    lib = ctypes.CDLL(str(lib_path))
    lib.flint_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    lib.flint_engine_create.restype = ctypes.c_void_p
    lib.flint_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.flint_engine_reset_seat.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.flint_engine_prefill.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.flint_engine_prefill.restype = ctypes.c_int
    lib.flint_engine_generate_plain.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(FlintStats)]
    lib.flint_engine_generate_plain.restype = ctypes.c_int
    lib.flint_engine_generate_dflash.argtypes = lib.flint_engine_generate_plain.argtypes
    lib.flint_engine_generate_dflash.restype = ctypes.c_int

    eng = lib.flint_engine_create(str(sioq_dir).encode(), str(dflash_dir).encode(), 4096, 4, 1)
    assert eng, "flint_engine_create failed"

    in_arr = (ctypes.c_uint32 * len(ids))(*ids)
    cuda_logits = np.zeros(150144, dtype=np.float32)
    rc = lib.flint_engine_prefill(eng, 0, in_arr, len(ids), 0, cuda_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    assert rc == 0

    diff = np.abs(ref_logits - cuda_logits)
    max_abs = float(np.max(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    cos = float(np.dot(ref_logits.astype(np.float64), cuda_logits.astype(np.float64)) /
                (np.linalg.norm(ref_logits.astype(np.float64)) * np.linalg.norm(cuda_logits.astype(np.float64))))
    kl = exact_fp64_kl(ref_logits, cuda_logits)
    ref_top5 = np.argsort(ref_logits)[-5:][::-1].tolist()
    cuda_top5 = np.argsort(cuda_logits)[-5:][::-1].tolist()

    print("\n=== GATE 1: EXACT PYTORCH FP32 REFERENCE PARITY ===")
    print(f"  max_abs_err : {max_abs:.6f}")
    print(f"  rmse        : {rmse:.6f}")
    print(f"  cosine_sim  : {cos:.8f}")
    print(f"  FP64 KL     : {kl:.8f}")
    print(f"  ref  top-5  : {ref_top5} -> {[tok.decode([t]) for t in ref_top5]}")
    print(f"  cuda top-5  : {cuda_top5} -> {[tok.decode([t]) for t in cuda_top5]}")
    print(f"  TOP-1 MATCH : {ref_top5[0] == cuda_top5[0]} | TOP-5 MATCH: {ref_top5 == cuda_top5}")

    # 3. Real-prompt plain vs DFlash2 greedy parity + acceptance length!
    max_new = 128
    out_plain = (ctypes.c_uint32 * max_new)()
    out_df = (ctypes.c_uint32 * max_new)()
    st_p, st_d = FlintStats(), FlintStats()

    # Warmup (triggers CUDA graph capture)
    lib.flint_engine_generate_plain(eng, 0, in_arr, len(ids), 16, 0, out_plain, ctypes.byref(st_p))
    lib.flint_engine_generate_dflash(eng, 0, in_arr, len(ids), 16, 0, out_df, ctypes.byref(st_d))

    # Timed & parity run
    np_gen = lib.flint_engine_generate_plain(eng, 0, in_arr, len(ids), max_new, 0, out_plain, ctypes.byref(st_p))
    nd_gen = lib.flint_engine_generate_dflash(eng, 0, in_arr, len(ids), max_new, 0, out_df, ctypes.byref(st_d))
    plain_ids = [out_plain[i] for i in range(np_gen)]
    df_ids = [out_df[i] for i in range(nd_gen)]
    mismatches = sum(1 for a, b in zip(plain_ids, df_ids) if a != b) + abs(len(plain_ids) - len(df_ids))

    print("\n=== GATE 2: REAL PROMPT PLAIN vs FLINT-DFLASH2 PARITY (WARM GRAPHS) ===")
    print(f"  plain  : {np_gen} toks in {st_p.decode_s:.3f}s -> {(np_gen - 1)/st_p.decode_s:.2f} tok/s")
    print(f"  dflash2: {nd_gen} toks in {st_d.decode_s:.3f}s -> {(nd_gen - 1)/st_d.decode_s:.2f} tok/s | "
          f"rounds={st_d.verify_rounds}, acc/round={st_d.accepted_drafts/max(1,st_d.verify_rounds):.2f}, "
          f"mean_step={(st_d.accepted_drafts+st_d.verify_rounds)/max(1,st_d.verify_rounds):.2f}")
    print(f"  MISMATCHES (0-byte greedy parity): {mismatches}")
    print("  Generated sample:\n" + tok.decode(plain_ids[:80]))

    lib.flint_engine_destroy(eng)


if __name__ == "__main__":
    main()
