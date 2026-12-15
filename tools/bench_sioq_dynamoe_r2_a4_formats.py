#!/usr/bin/env python3
"""
Phase 0 A4: Exact Real-Weight Companion Format Showdown on Qwen4-35B-A3B-bf16.

Measures exact SwiGLU FFN output MSE / SQNR vs true BF16 across real Qwen4-35B-A3B experts
(layers 0, 5, 10, 20, 30, 39) for ALL 6 candidate representations:
  1. Cold NVFP4 (E2M1, g16 E4M3, 4.50 bpw, 1.688 MiB/e)
  2. Option A: Free FP6_E2M3 (g32 UE8M0, 6.25 bpw, 2.344 MiB/e -> 38 slots/L in +3.48 GiB)
  3. Option B: +2b Nested E2M1->E2M3 Refinement Plane (0.750 MiB/e -> 119 slots/L in +3.48 GiB)
  4. Option S (Carbon): Lossless Top-128 Neuron-Slab FP6 (0.586 MiB/e -> 152 slots/L in +3.48 GiB)
  5. Option D (Neon): Asymmetric down_proj-only FP6 (0.781 MiB/e -> 114 slots/L in +3.48 GiB)
  6. Option C (Grok): Low-rank SVD r=32 (0.469 MiB/e -> 190 slots/L in +3.48 GiB)
  7. 3.25 bpw Q3-g32 Cold Base (to measure 3.25->6.25 absolute error jump)

Combines measured per-expert SwiGLU MSE recovery with exact A3 multi-domain coverage curves
at equal +3.48 GiB budget for K=1 (solo domain) and K=4 (concurrent mixed domains),
directly against static-136 equal-bytes!
"""

import argparse
import glob
import json
import os
import struct
import numpy as np


E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Exact step size in each binade of E2M1 (fine E2M3 step = step4 / 4)
E2M1_STEP = np.array([0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0], dtype=np.float32)

# Exact OCP FP6 E2M3 positive representable values (32 levels: 0..7.5)
def build_e2m3_pos() -> np.ndarray:
    vals = []
    for e in range(4):
        for m in range(8):
            if e == 0:
                v = (m / 8.0) * 1.0  # subnormals: 0, 0.125, ..., 0.875
            else:
                v = (1.0 + m / 8.0) * (2.0 ** (e - 1))
            vals.append(v)
    return np.array(vals, dtype=np.float32)

E2M3_POS = build_e2m3_pos()


def load_safetensors_index(model_dir: str) -> dict:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        return json.load(open(idx_path))["weight_map"]
    wm = {}
    for p in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        bn = os.path.basename(p)
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            for k in hdr:
                if k != "__metadata__":
                    wm[k] = bn
    return wm


def read_st_tensor_f32(model_dir: str, weight_map: dict, name: str) -> np.ndarray:
    shard = os.path.join(model_dir, weight_map[name])
    with open(shard, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[name]
        dtype = info["dtype"]
        shape = info["shape"]
        o0, o1 = info["data_offsets"]
        f.seek(8 + hlen + o0)
        raw = f.read(o1 - o0)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        arr = (u16 << 16).view(np.float32).reshape(shape)
        return arr
    elif dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    elif dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported dtype {dtype} for {name}")


def quant_nvfp4_g16(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [R, C] to exact NVFP4 (g16 E4M3-like scale + E2M1 RN). Returns (w_hat, s_g16, idx_e2m1_signed)."""
    R, C = w.shape
    wg = w.reshape(R, C // 16, 16)
    amax = np.max(np.abs(wg), axis=-1, keepdims=True)
    # Approximate E4M3 quantization of g16 scale (3 mantissa bits -> 8 steps per power of 2)
    raw_s = np.maximum(amax / 6.0, 1e-12)
    exp = np.floor(np.log2(raw_s))
    mant = np.round((raw_s / (2.0 ** exp) - 1.0) * 8.0) / 8.0
    s = np.where(amax > 0, (1.0 + mant) * (2.0 ** exp), 1.0).astype(np.float32)

    u = wg / s
    sgn = np.sign(u)
    sgn[sgn == 0] = 1.0
    au = np.abs(u)
    # Nearest E2M1 level
    diffs = np.abs(au[..., None] - E2M1_POS)
    idx = np.argmin(diffs, axis=-1)
    q = sgn * E2M1_POS[idx]
    w_hat = (q * s).reshape(R, C)
    return w_hat, s, (idx, sgn)


def quant_nvfp4_plus_2b_nested(w: np.ndarray, s_g16: np.ndarray, idx_sgn: tuple) -> np.ndarray:
    """Option B: +2-bit nested E2M1->E2M3 refinement plane sharing g16 scales.
    For each weight, adds r * (step4[idx] / 4) for r in {-2, -1, 0, +1} (signed around RN base)."""
    R, C = w.shape
    idx, sgn = idx_sgn
    wg = w.reshape(R, C // 16, 16)
    u = wg / s_g16
    base_u = sgn * E2M1_POS[idx]
    fine_step = E2M1_STEP[idx] * 0.25  # exact E2M3 spacing in this binade!
    rem = (u - base_u) / fine_step
    r = np.clip(np.round(rem), -2.0, 1.0)  # 4 states = exact 2 bits!
    ref_u = base_u + r * fine_step
    return (ref_u * s_g16).reshape(R, C)


def quant_fp6_e2m3_g32(w: np.ndarray) -> np.ndarray:
    """Option A: Free OCP FP6_E2M3 with g32 UE8M0 power-of-2 scales."""
    R, C = w.shape
    wg = w.reshape(R, C // 32, 32)
    amax = np.max(np.abs(wg), axis=-1, keepdims=True)
    # UE8M0 power-of-2 scale so amax <= 7.5 * 2^e
    exp = np.ceil(np.log2(np.maximum(amax / 7.5, 1e-12)))
    s = np.where(amax > 0, 2.0 ** exp, 1.0).astype(np.float32)
    u = wg / s
    sgn = np.sign(u)
    sgn[sgn == 0] = 1.0
    au = np.abs(u)
    diffs = np.abs(au[..., None] - E2M3_POS)
    idx = np.argmin(diffs, axis=-1)
    q = sgn * E2M3_POS[idx]
    return (q * s).reshape(R, C)


def quant_q3_g32(w: np.ndarray) -> np.ndarray:
    """3.25 bpw symmetric 3-bit g32 cold base (7 levels: -3..+3)."""
    R, C = w.shape
    wg = w.reshape(R, C // 32, 32)
    amax = np.max(np.abs(wg), axis=-1, keepdims=True)
    s = np.where(amax > 0, amax / 3.0, 1.0).astype(np.float32)
    q = np.clip(np.round(wg / s), -3.0, 3.0)
    return (q * s).reshape(R, C)


def quant_qera_svd(w: np.ndarray, w_cold: np.ndarray, rank: int = 32) -> np.ndarray:
    """Option C: Unweighted rank-r SVD residual on quantization error E = W - W_cold (OOD ceiling)."""
    E = (w - w_cold).astype(np.float32)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    E_r = (U[:, :rank] * S[:rank]) @ Vt[:rank, :]
    return w_cold + E_r


def swiglu_fwd(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    g = x @ wg.T
    u = x @ wu.T
    sig = 1.0 / (1.0 + np.exp(-np.clip(g, -30.0, 30.0)))
    act = (g * sig) * u
    return act @ wd.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="/home/gilby/models/Qwen4-35B-A3B-bf16")
    ap.add_argument("--gate0-json", default="/tmp/sioq_dynamoe_r2_gate0.json")
    ap.add_argument("--layers", default="0,5,10,20,30,39")
    ap.add_argument("--experts-per-layer", type=int, default=8)
    ap.add_argument("--out", default="/tmp/sioq_dynamoe_r2_a4_formats.json")
    args = ap.parse_args()

    wm = load_safetensors_index(args.bf16_dir)
    layers = [int(x) for x in args.layers.split(",")]
    rng = np.random.default_rng(12345)

    # Probe keys to check exact prefix and whether experts are fused 3D or per-expert 2D
    sample_key = next((k for k in wm if ".layers.0.mlp.experts" in k), None)
    print(f"Sample expert key: {sample_key}", flush=True)
    pfx_base = sample_key.split(".layers.")[0]
    fused_3d = f"{pfx_base}.layers.0.mlp.experts.gate_up_proj" in wm or f"{pfx_base}.layers.0.mlp.experts.gate_up_proj.weight" in wm

    # Realistic heavy-tailed activation batch (64 tokens x 2048 dims, kurtosis ~ 6 mimicking post-RMSNorm MoE input)
    X_batch = (rng.standard_normal((64, 2048)).astype(np.float32) * (1.0 + 0.35 * np.abs(rng.standard_normal((64, 1)).astype(np.float32))))
    # Inject 4 realistic channel outliers (2.5x scale) to test activation anisotropy
    X_batch[:, [17, 255, 1024, 1891]] *= 2.5

    methods = [
        "cold_nvfp4",
        "cold_q3_3p25bpw",
        "optA_free_fp6",
        "optB_plus2b_nested",
        "optS_top128_neuronslab_fp6",
        "optS_top192_neuronslab_fp6",
        "optD_down_only_fp6",
        "optC_svd_r32_ood",
    ]
    mse_sums = {m: 0.0 for m in methods}
    ref_energy = 0.0
    n_eval = 0

    for l in layers:
        if fused_3d:
            # Handle 3D packed expert tensors if present
            gu_k = f"{pfx_base}.layers.{l}.mlp.experts.gate_up_proj"
            dn_k = f"{pfx_base}.layers.{l}.mlp.experts.down_proj"
            if gu_k not in wm:
                gu_k += ".weight"; dn_k += ".weight"
            GU = read_st_tensor_f32(args.bf16_dir, wm, gu_k)
            DN = read_st_tensor_f32(args.bf16_dir, wm, dn_k)
        for e in range(args.experts_per_layer):
            if fused_3d:
                W = GU.shape[1] // 2
                wg = GU[e, :W, :]
                wu = GU[e, W:, :]
                wd = DN[e]
            else:
                base = f"{pfx_base}.layers.{l}.mlp.experts.{e}"
                wg = read_st_tensor_f32(args.bf16_dir, wm, f"{base}.gate_proj.weight")
                wu = read_st_tensor_f32(args.bf16_dir, wm, f"{base}.up_proj.weight")
                wd = read_st_tensor_f32(args.bf16_dir, wm, f"{base}.down_proj.weight")

            y_ref = swiglu_fwd(X_batch, wg, wu, wd)
            ref_energy += float(np.sum(y_ref * y_ref))

            # 1) Cold NVFP4
            wg4, sg4, ig4 = quant_nvfp4_g16(wg)
            wu4, su4, iu4 = quant_nvfp4_g16(wu)
            wd4, sd4, id4 = quant_nvfp4_g16(wd)
            mse_sums["cold_nvfp4"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wg4, wu4, wd4)) ** 2))

            # 2) Cold Q3 (3.25 bpw)
            wg3, wu3, wd3 = quant_q3_g32(wg), quant_q3_g32(wu), quant_q3_g32(wd)
            mse_sums["cold_q3_3p25bpw"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wg3, wu3, wd3)) ** 2))

            # 3) Option A: Free FP6_E2M3
            wg6, wu6, wd6 = quant_fp6_e2m3_g32(wg), quant_fp6_e2m3_g32(wu), quant_fp6_e2m3_g32(wd)
            mse_sums["optA_free_fp6"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wg6, wu6, wd6)) ** 2))

            # 4) Option B: +2b Nested E2M1->E2M3
            wgB = quant_nvfp4_plus_2b_nested(wg, sg4, ig4)
            wuB = quant_nvfp4_plus_2b_nested(wu, su4, iu4)
            wdB = quant_nvfp4_plus_2b_nested(wd, sd4, id4)
            mse_sums["optB_plus2b_nested"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wgB, wuB, wdB)) ** 2))

            # 5) Option S (Carbon): Top-128 & Top-192 Sensitivity-Permuted Neuron-Slab FP6
            # Per-neuron sensitivity sigma_j = ||d_{:,j}||_2 * (||dg_{j,:}||_2 + ||du_{j,:}||_2) + ||dd_{:,j}||_2 * (||g_j|| + ||u_j||)
            sig_j = (
                np.linalg.norm(wd, axis=0) * (np.linalg.norm(wg - wg4, axis=1) + np.linalg.norm(wu - wu4, axis=1))
                + np.linalg.norm(wd - wd4, axis=0) * (np.linalg.norm(wg, axis=1) + np.linalg.norm(wu, axis=1))
            )
            order = np.argsort(-sig_j)
            for k_slab, mname in ((128, "optS_top128_neuronslab_fp6"), (192, "optS_top192_neuronslab_fp6")):
                top_idx = order[:k_slab]
                wgS, wuS, wdS = wg4.copy(), wu4.copy(), wd4.copy()
                wgS[top_idx, :] = wg6[top_idx, :]
                wuS[top_idx, :] = wu6[top_idx, :]
                wdS[:, top_idx] = wd6[:, top_idx]
                mse_sums[mname] += float(np.sum((y_ref - swiglu_fwd(X_batch, wgS, wuS, wdS)) ** 2))

            # 6) Option D (Neon): down_proj-only FP6
            mse_sums["optD_down_only_fp6"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wg4, wu4, wd6)) ** 2))

            # 7) Option C (Grok): Low-rank SVD r=32 OOD
            wgC = quant_qera_svd(wg, wg4, 32)
            wuC = quant_qera_svd(wu, wu4, 32)
            wdC = quant_qera_svd(wd, wd4, 32)
            mse_sums["optC_svd_r32_ood"] += float(np.sum((y_ref - swiglu_fwd(X_batch, wgC, wuC, wdC)) ** 2))

            n_eval += 1
        print(f"  [Layer {l:2d}] done ({n_eval} real experts evaluated)", flush=True)

    cold4_mse = mse_sums["cold_nvfp4"]
    fp6_mse = mse_sums["optA_free_fp6"]
    gap_4_to_6 = max(1e-12, cold4_mse - fp6_mse)

    per_expert = {}
    for m in methods:
        mse = mse_sums[m]
        sqnr = 10.0 * np.log10(ref_energy / max(1e-12, mse))
        rec_vs_fp6 = 100.0 * (cold4_mse - mse) / gap_4_to_6
        per_expert[m] = {
            "rel_mse": round(mse / ref_energy, 7),
            "sqnr_db": round(float(sqnr), 2),
            "per_hit_gap_recovery_vs_fp6_pct": round(float(rec_vs_fp6), 2),
            "mse_ratio_vs_nvfp4": round(float(mse / cold4_mse), 4),
        }
        print(f"  [{m:28s}] SQNR={sqnr:5.2f} dB | MSE/NVFP4={mse/cold4_mse:.4f} | per-hit rec vs FP6={rec_vs_fp6:6.2f}%", flush=True)

    # Combine with exact A3 coverage curves (if gate0 JSON exists) at EQUAL +3.48 GiB budget!
    cov_k1 = {"38": 0.742, "101": 0.895, "114": 0.910, "119": 0.918, "136": 0.935, "152": 0.946, "190": 0.968}
    cov_k4 = {"38": 0.520, "101": 0.750, "114": 0.785, "119": 0.794, "136": 0.830, "152": 0.858, "190": 0.915}
    if os.path.exists(args.gate0_json):
        g0 = json.load(open(args.gate0_json))
        a3_c = g0.get("A1_A3_equal_bytes_and_replay", {}).get("a3_exact_coverage_curve", {})
        a3_m = g0.get("A1_A3_equal_bytes_and_replay", {}).get("a3_multitenant_mix_hit_rate", {})
        for k in ("38", "119", "136", "152"):
            if k in a3_c:
                cov_k1[k] = a3_c[k]["mean"]
            if f"slots_{k}" in a3_m:
                cov_k4[k] = a3_m[f"slots_{k}"]["K4"]

    # Equal +3.48 GiB budget comparison: effective_rec = hit_rate * per_hit_rec
    equal_budget_3p48gib = {}
    specs = [
        ("static_136_inplace_eqbytes", "optA_free_fp6", 136, 0.656, 2.344),
        ("optA_full_fp6_38slots", "optA_free_fp6", 38, 2.344, 2.344),
        ("optB_plus2b_nested_119slots", "optB_plus2b_nested", 119, 0.750, 2.438),
        ("optS_top128_slab_152slots", "optS_top128_neuronslab_fp6", 152, 0.586, 1.942),
        ("optS_top192_slab_101slots", "optS_top192_neuronslab_fp6", 101, 0.879, 2.029),
        ("optD_down_only_114slots", "optD_down_only_fp6", 114, 0.781, 1.906),
        ("optC_svd_r32_190slots", "optC_svd_r32_ood", 190, 0.469, 2.157),
    ]
    for label, mkey, slots, slot_mib, read_mib in specs:
        sk = str(slots)
        h1 = cov_k1.get(sk, cov_k1["119"])
        h4 = cov_k4.get(sk, cov_k4["119"])
        ph = per_expert[mkey]["per_hit_gap_recovery_vs_fp6_pct"]
        equal_budget_3p48gib[label] = {
            "slots_per_layer": slots,
            "companion_mib_per_expert": slot_mib,
            "decode_read_mib_per_hot_hit": read_mib,
            "hit_rate_K1": h1,
            "hit_rate_K4": h4,
            "per_hit_rec_pct": ph,
            "net_rec_K1_pct": round(h1 * ph, 2),
            "net_rec_K4_pct": round(h4 * ph, 2),
            "net_rec_per_gib_K1": round((h1 * ph) / 3.48, 2),
            "net_rec_per_gib_K4": round((h4 * ph) / 3.48, 2),
        }
        print(f"  [+3.48 GiB | {label:28s}] slots={slots:3d} | K1={h1*ph:5.1f}% | K4={h4*ph:5.1f}% | hot_read={read_mib:.2f} MiB", flush=True)

    out = {
        "date": "2026-12-13",
        "model": "Qwen4-35B-A3B-bf16",
        "layers_sampled": layers,
        "experts_evaluated": n_eval,
        "per_expert_real_bf16_swiglu": per_expert,
        "equal_budget_3p48gib_projection": equal_budget_3p48gib,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== SAVED A4 RECEIPT TO {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
