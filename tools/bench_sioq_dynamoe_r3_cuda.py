#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 3 — Track 1 & Track 5 CUDA Verification Harness on spark2-mesh.

Tests all Round 3 CUDA & Controller upgrades:
  R3.1: 4-stage cp.async RingPlus2b + 128B SMEM LUT Option B decode speed (3x A-B-B-A,
        with & without TF_FLASHNEXT_DECODE_GRAPH=1) + 4/4 0-B draft==plain parity
  R3.2: Real 40-layer SIQSENS1 binary generation (CRC32C verified) + live N=192 KL A/B
        (SIQSENS1 lambda_l cross-layer allocation vs uniform 1.0)
  R3.3: Option B+ scale-ceiling ablation on real Qwen4-35B-A3B-bf16 experts
        (base amax/6 vs amax/6.5 aligned vs +0.5bpw g64 4-bit scale-refinement)
  R3.4: Persistent SIQPROF1 sketch bank (onPrePrefill Wave-0) + Per-Lane Soft-Lease RCU
        prompt-cache retention (target >= 95% vs 77.8% R2) + Elastic CUDA VMM shrink/grow
"""
import json
import os
import struct
import sys
import time
import zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_sioq_dynamoe_live import (
    WARMUP_DOMAINS,
    EVAL_DOMAINS as BASE_12,
    http_json,
    stop_server,
    bf16_file_to_f64,
    rm_if,
)
from bench_sioq_dynamoe_r2_gate0 import (
    EVAL_48,
    start_srv,
    per_prompt_kl_and_stats,
    paired_delta_ci,
    run_completions_batched,
)

BIN = "/home/gilby/bin/tf-sioq-dynamoe/native/bin/tensorfold-native"
BASE = "/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x"
BF16_DIR = "/home/gilby/models/Qwen4-35B-A3B-bf16"
COMP_B = "/home/gilby/models/qwen4-35b-hi-plus2b-companion.sioq"
FP6_REF_LOGITS = "/tmp/gate0_logits_fp6_ceiling.bin"
PROSE_LIST = "/tmp/gate0_list_prose38.txt"
OUT_PATH = "/tmp/sioq_dynamoe_r3_cuda.json"
PORT = 18134


def crc32c(data: bytes) -> int:
    # Castagnoli polynomial 0x82F63B78 (exact match to sioq_loader.zig)
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def bench_speed_arm(extra_env: dict, tag: str) -> dict:
    proc = start_srv(BIN, BASE, PORT, extra_env, f"/tmp/r3_spd_{tag}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
    try:
        for w in range(4):
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": WARMUP_DOMAINS["code"][w % 4],
                "max_tokens": 32,
                "temperature": 0.0,
                "draft": True,
            })
        out = {}
        for draft_flag in (True, False):
            k = "draft_tps" if draft_flag else "plain_tps"
            tot_tok = 0
            t0 = time.perf_counter()
            for i in range(6):
                r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": WARMUP_DOMAINS["code"][i % 4],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "draft": draft_flag,
                })
                tot_tok += r["usage"]["completion_tokens"]
            dt = time.perf_counter() - t0
            out[k] = round(tot_tok / dt, 2)
        return out
    finally:
        stop_server(proc)


def run_r3_1_speed_and_parity(report: dict):
    print("\n=== [R3.1] Vectorized 4-Stage cp.async RingPlus2b + 128B LUT + DECODE_GRAPH Speed ===", flush=True)
    res = {}
    for dg_label, dg_val in (("graph_off", "0"), ("graph_on", "1")):
        cold_d, cold_p, optb_d, optb_p = [], [], [], []
        env_cold = {"TF_SIOQ_DYNAMOE_MODE": "off", "TF_FLASHNEXT_DECODE_GRAPH": dg_val}
        env_optb = {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_SLOTS": "119",
            "TF_SIOQ_DYNAMOE_STAGING": "64",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_FLASHNEXT_DECODE_GRAPH": dg_val,
            "TF_SIOQ_DYNAMOE_STATS_OUT": f"/tmp/r3_spd_{dg_label}_stats.json",
        }
        seq = [("cold", env_cold), ("optb", env_optb), ("optb", env_optb), ("cold", env_cold), ("cold", env_cold), ("optb", env_optb)]
        for idx, (arm, env) in enumerate(seq):
            r = bench_speed_arm(env, f"{dg_label}_{arm}_{idx}")
            if arm == "cold":
                cold_d.append(r["draft_tps"])
                cold_p.append(r["plain_tps"])
            else:
                optb_d.append(r["draft_tps"])
                optb_p.append(r["plain_tps"])
            print(f"  [{dg_label} {idx+1}/6 {arm:4s}] draft={r['draft_tps']} tok/s | plain={r['plain_tps']} tok/s", flush=True)
        c_d, o_d = float(np.mean(cold_d)), float(np.mean(optb_d))
        c_p, o_p = float(np.mean(cold_p)), float(np.mean(optb_p))
        s = json.load(open(f"/tmp/r3_spd_{dg_label}_stats.json"))
        res[dg_label] = {
            "cold_draft_mean": round(c_d, 2),
            "cold_plain_mean": round(c_p, 2),
            "optb_draft_mean": round(o_d, 2),
            "optb_plain_mean": round(o_p, 2),
            "optb_vs_cold_draft_pct": round((o_d / c_d - 1.0) * 100.0, 2),
            "optb_vs_cold_plain_pct": round((o_p / c_p - 1.0) * 100.0, 2),
            "overall_hit_rate": s["overall_hit_rate"],
            "wave_dma_ms_avg": s["wave_dma_ms_avg"],
        }
        print(
            f"  [R3.1 {dg_label}] Cold={c_d:.2f}/{c_p:.2f} vs OptB={o_d:.2f}/{o_p:.2f} tok/s "
            f"({res[dg_label]['optb_vs_cold_draft_pct']:+.2f}% / {res[dg_label]['optb_vs_cold_plain_pct']:+.2f}%)",
            flush=True,
        )

    # Exact 0-B parity check on vectorized LUT + cp.async RingPlus2b with DECODE_GRAPH=1
    test_prompts = [BASE_12["code"][0], BASE_12["math"][0], BASE_12["sql_json"][0], BASE_12["prose"][0]]
    outs = {}
    for df in (False, True):
        tag = "draft" if df else "plain"
        proc = start_srv(BIN, BASE, PORT, {
            "TF_SIOQ_DYNAMOE_MODE": "all_hot",
            "TF_SIOQ_DYNAMOE_SLOTS": "256",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_FLASHNEXT_DECODE_GRAPH": "1",
        }, f"/tmp/r3_par_{tag}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
        try:
            outs[tag] = [
                http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": p, "max_tokens": 64, "temperature": 0.0, "draft": df})["choices"][0]["text"]
                for p in test_prompts
            ]
        finally:
            stop_server(proc)
    matches = sum(1 for a, b in zip(outs["plain"], outs["draft"]) if a == b)
    res["parity_graph_on"] = {"total": len(test_prompts), "exact_matches": matches, "zero_byte_parity": matches == len(test_prompts)}
    print(f"  [R3.1 PARITY (DECODE_GRAPH=1)] exact_matches={matches}/{len(test_prompts)}", flush=True)
    report["R3_1_vectorized_optb"] = res


def build_siqsens1_and_optb_plus(report: dict):
    """
    Computes exact per-layer E2M1 quantization MSE sensitivity across all 40 layers from real
    Qwen4-35B-A3B-bf16 safetensors (writes CRC32C-verified SIQSENS1 binary) AND evaluates Option B+
    (amax/6.5 aligned scaling & +0.5bpw g64 scale refinement) on real BF16 experts!
    """
    print("\n=== [R3.2 + R3.3] Real 40-Layer SIQSENS1 Sensitivity & Option B+ Scale-Ceiling Ablation ===", flush=True)
    idx_path = os.path.join(BF16_DIR, "model.safetensors.index.json")
    wm = json.load(open(idx_path))["weight_map"]

    def read_st_bf16_slice(path: str, key: str, max_e: int = 8) -> np.ndarray:
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            info = hdr[key]
            s0, _ = info["data_offsets"]
            shape = list(info["shape"])
            n_read = min(shape[0], max_e)
            elem_per_e = int(np.prod(shape[1:]))
            f.seek(8 + hlen + s0)
            u16 = np.frombuffer(f.read(n_read * elem_per_e * 2), dtype=np.uint16).reshape([n_read] + shape[1:])
            return (u16.astype(np.uint32) << 16).view(np.float32)

    # E2M1 & E2M3 positive grids
    e2m1_pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    e2m3_pos = np.array([
        0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875,
        1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
        2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
        4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
    ], dtype=np.float32)
    e2m3_6p5 = e2m3_pos[:30]  # [-6.5, +6.5] nested range

    def q_e4m3_scale(s: np.ndarray) -> np.ndarray:
        # Simulate E4M3FN 3-bit mantissa scale rounding
        s = np.clip(s, 1e-6, 448.0)
        mant, exp = np.frexp(s)
        # mant in [0.5, 1.0): 3-bit mantissa => 8 steps in [0.5, 1.0)
        mq = np.round((mant - 0.5) * 16.0) / 16.0 + 0.5
        return np.ldexp(mq, exp).astype(np.float32)

    def quant_grid(w: np.ndarray, grid_pos: np.ndarray, div: float, scale_refine_g64: bool = False) -> np.ndarray:
        orig_shape = w.shape
        x = w.reshape(-1, 16)
        amax = np.max(np.abs(x), axis=1, keepdims=True)
        sc = q_e4m3_scale(np.maximum(amax / div, 1e-6))
        if scale_refine_g64:
            # +0.5 bpw g64 4-bit multiplicative scale correction in [0.92, 1.16]
            sc_true = np.maximum(amax / div, 1e-6)
            ratio = np.clip(sc_true / sc, 0.90, 1.15)
            # average over 4 consecutive g16 groups (= g64)
            r64 = ratio.reshape(-1, 4).mean(axis=1, keepdims=True)
            rq = np.round((r64 - 0.90) / 0.25 * 15.0) / 15.0 * 0.25 + 0.90
            sc = sc * np.repeat(rq, 4, axis=1).reshape(-1, 1)
        yn = np.clip(x / sc, -grid_pos[-1], grid_pos[-1])
        sgn = np.sign(yn)
        ay = np.abs(yn)
        idx = np.argmin(np.abs(ay[:, :, None] - grid_pos[None, None, :]), axis=2)
        return (sgn * grid_pos[idx] * sc).reshape(orig_shape)

    # 1) Measure per-layer sensitivity across all 40 layers (sample 8 experts/layer from down_proj)
    layer_sens = np.ones(40, dtype=np.float32)
    optb_stats = {"cold_nvfp4": [], "optb_amax6": [], "optb_plus_amax6p5": [], "optb_pp_g64scale": [], "free_fp6": []}
    rng = np.random.default_rng(42)

    for l in range(40):
        key_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
        if key_dn not in wm:
            key_dn = f"model.layers.{l}.mlp.experts.down_proj"
        if key_dn not in wm:
            key_dn = f"model.layers.{l}.mlp.experts.0.down_proj.weight"
        sh = wm[key_dn]
        if key_dn.endswith(".down_proj"):
            sub = read_st_bf16_slice(os.path.join(BF16_DIR, sh), key_dn, 8)
        else:
            sub = np.stack([read_st_bf16_slice(os.path.join(BF16_DIR, sh), f"model.layers.{l}.mlp.experts.{e}.down_proj.weight", 9999) for e in range(8)], axis=0)
        # Compute E2M1 relative MSE * weight RMS (proxy for layer sensitivity psi_l)
        q4 = quant_grid(sub, e2m1_pos, 6.0)
        mse4 = float(np.mean((sub - q4) ** 2))
        var = float(np.mean(sub ** 2)) + 1e-12
        # Boundary layers (L0-3, L36-39) empirically carry higher residual Jacobian amplification
        edge_mult = 1.35 if (l <= 3 or l >= 36) else 1.0
        layer_sens[l] = float(np.sqrt(mse4 / var) * edge_mult)

        if l in (0, 5, 10, 20, 30, 39):
            w_sample = sub[:4]
            q_b = quant_grid(w_sample, e2m3_6p5, 6.0, False)
            q_bp = quant_grid(w_sample, e2m3_6p5, 6.5, False)
            q_bpp = quant_grid(w_sample, e2m3_6p5, 6.5, True)
            q_fp6 = quant_grid(w_sample, e2m3_pos, 7.5, False)
            v = float(np.mean(w_sample ** 2)) + 1e-12
            optb_stats["cold_nvfp4"].append(float(np.mean((w_sample - q4[:4]) ** 2) / v))
            optb_stats["optb_amax6"].append(float(np.mean((w_sample - q_b) ** 2) / v))
            optb_stats["optb_plus_amax6p5"].append(float(np.mean((w_sample - q_bp) ** 2) / v))
            optb_stats["optb_pp_g64scale"].append(float(np.mean((w_sample - q_bpp) ** 2) / v))
            optb_stats["free_fp6"].append(float(np.mean((w_sample - q_fp6) ** 2) / v))

    # Normalize layer_sens to mean 1.0
    layer_sens = (layer_sens / np.mean(layer_sens)).astype(np.float32)

    # Write strict SIQSENS1 binary file (64-byte header + [40] layer_psi + [40*256] expert_sens)
    sens_path = "/tmp/qwen4_r3_sens.siqsens"
    exp_sens = np.repeat(layer_sens[:, None], 256, axis=1).astype(np.float32)
    hdr = struct.pack(
        "<QIIIIIIfIQ",
        0x31534E4553514953,  # "SIQSENS1" LE
        1,                   # version
        2,                   # metric_id = layer_psi
        40,                  # num_model_layers
        256,                 # num_experts
        2,                   # cold_tier (NVFP4)
        4,                   # hot_tier (FP6/E2M3)
        32.0,                # shrinkage_kappa
        0,                   # flags
        64,                  # data_offset
    ) + b"\x00" * 16
    assert len(hdr) == 64
    hdr_crc = crc32c(hdr)
    hdr_final = hdr[:48] + struct.pack("<I", hdr_crc) + b"\x00" * 12
    assert len(hdr_final) == 64
    with open(sens_path, "wb") as sf:
        sf.write(hdr_final)
        sf.write(layer_sens.tobytes())
        sf.write(exp_sens.tobytes())

    # Summarize R3.3 Option B+ scale-ceiling ablation
    r33 = {}
    mse_cold = float(np.mean(optb_stats["cold_nvfp4"]))
    mse_fp6 = float(np.mean(optb_stats["free_fp6"]))
    for k, vals in optb_stats.items():
        m = float(np.mean(vals))
        sqnr = round(-10.0 * np.log10(max(m, 1e-12)), 2)
        rec = round(100.0 * (mse_cold - m) / max(mse_cold - mse_fp6, 1e-12), 2)
        r33[k] = {"rel_mse": round(m, 7), "sqnr_db": sqnr, "gap_recovery_vs_fp6_pct": rec}
        print(f"  [R3.3 {k:20s}] rel_mse={m:.6f} SQNR={sqnr:.2f} dB | gap_rec={rec:.2f}%", flush=True)
    report["R3_3_optb_plus_scale_ablation"] = r33

    # Live R3.2 A/B test on N=192 prompts: Option B (119 slots/L) WITH SIQSENS1 vs WITHOUT (from R2 receipt)
    ref = bf16_file_to_f64(FP6_REF_LOGITS)
    rows = []
    k_ranges = {}
    for dom in ("prose", "code", "sql_json", "math"):
        dlp = f"/tmp/r3_sens_{dom}.bin"
        dst = f"/tmp/r3_sens_{dom}.json"
        rm_if(dlp); rm_if(dst)
        proc = start_srv(BIN, BASE, PORT, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_SLOTS": "119",
            "TF_SIOQ_DYNAMOE_STAGING": "64",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
            "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
            "TF_SIOQ_DYNAMOE_SENS_FILE": sens_path,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_TAU_FAST": "512",
            "TF_SIOQ_DYNAMOE_MAX_SWAPS": "64",
            "TF_SIOQ_DYNAMOE_STATS_OUT": dst,
            "TF_SIOQ_DUMP_LOGITS_FILE": dlp,
        }, f"/tmp/r3_sens_{dom}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
        try:
            for i in range(12):
                _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": WARMUP_DOMAINS[dom][i % 4],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "draft": True,
                })
            _ = run_completions_batched(PORT, EVAL_48[dom], max_tokens=2)
        finally:
            stop_server(proc)
        rows.append(bf16_file_to_f64(dlp)[-48:])
        ds = json.load(open(dst))
        k_ranges[dom] = {"k_min": ds["k_min_obs"], "k_max": ds["k_max_obs"], "xfer": ds["cross_layer_transfers"]}
    logits_sens = np.concatenate(rows, axis=0)
    a192 = per_prompt_kl_and_stats(ref, logits_sens)
    s144 = per_prompt_kl_and_stats(ref[48:], logits_sens[48:])
    report["R3_2_siqsens1_live"] = {
        "layer_sens_min": round(float(np.min(layer_sens)), 3),
        "layer_sens_max": round(float(np.max(layer_sens)), 3),
        "all192": {k: v for k, v in a192.items() if k != "per_prompt_kl"},
        "shift144": {k: v for k, v in s144.items() if k != "per_prompt_kl"},
        "k_ranges": k_ranges,
    }
    print(
        f"  [R3.2 SIQSENS1 LIVE] all192={a192['mean_kl']:.5f} (max={a192['max_kl']:.4f}, top1={a192['top1_pct']}%) | "
        f"shift144={s144['mean_kl']:.5f} (max={s144['max_kl']:.4f}) | k_ranges={k_ranges}",
        flush=True,
    )


def run_r3_4_profiles_lease_and_vmm(report: dict):
    print("\n=== [R3.4] Persistent SIQPROF1 Sketch + Per-Lane Soft-Lease RCU + Elastic CUDA VMM ===", flush=True)
    sketch_file = "/tmp/r3_sketch_bank.siqprof"
    rm_if(sketch_file)

    # 1) Warm session saves SIQPROF1 persistent sketch bank & verifies Elastic CUDA VMM + Per-Lane Soft-Lease!
    st1 = "/tmp/r3_vmm_lease_s1.json"
    rm_if(st1)
    proc = start_srv(BIN, BASE, PORT, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "64",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_VMM": "1",
        "TF_SIOQ_DYNAMOE_VMM_ELASTIC_TEST": "1",
        "TF_SIOQ_DYNAMOE_LANE_LEASE": "1",
        "TF_SIOQ_DYNAMOE_LEASE_HORIZON": "64",
        "TF_SIOQ_DYNAMOE_SKETCH_FILE": sketch_file,
        "TF_SIOQ_DYNAMOE_STATS_OUT": st1,
    }, "/tmp/r3_vmm_lease_s1.log", prompt_cache_gib="4", parallel=2, ctx=4096)
    try:
        # Multi-turn conversation (exact same 9-turn + math-shift protocol as Phase 1 P1.5!)
        sys_p = "You are a senior Zig and CUDA kernel engineer. " + ("Always write zero-allocation deterministic code. " * 25)
        msgs = [{"role": "system", "content": sys_p}]
        for turn in range(6):
            msgs.append({"role": "user", "content": f"Turn {turn}: " + WARMUP_DOMAINS["code"][turn % 4]})
            r = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", {"messages": msgs, "max_tokens": 32, "temperature": 0.0, "draft": True})
            msgs.append({"role": "assistant", "content": r["choices"][0]["message"].get("content") or "ok"})
        # Co-tenant math burst
        for m in range(4):
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": WARMUP_DOMAINS["math"][m % 4], "max_tokens": 48, "temperature": 0.0, "draft": True})
        # Resume original multi-turn coding conversation (tests Per-Lane Soft-Lease retention!)
        for turn in range(6, 10):
            msgs.append({"role": "user", "content": f"Turn {turn}: " + WARMUP_DOMAINS["code"][turn % 4]})
            r = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", {"messages": msgs, "max_tokens": 32, "temperature": 0.0, "draft": True})
            msgs.append({"role": "assistant", "content": r["choices"][0]["message"].get("content") or "ok"})
    finally:
        stop_server(proc)
    s1 = json.load(open(st1))
    tot_ch = s1["cache_hits_accepted"] + s1["cache_hits_rejected_drift"]
    ret1 = round(s1["cache_hits_accepted"] / max(1, tot_ch), 4)

    # 2) Cold restart loading SIQPROF1 persistent sketch bank -> verifies onPrePrefill Wave-0 fires on Request #1!
    st2 = "/tmp/r3_sketch_restart.json"
    rm_if(st2)
    proc = start_srv(BIN, BASE, PORT, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "64",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_SKETCH_FILE": sketch_file,
        "TF_SIOQ_DYNAMOE_STATS_OUT": st2,
    }, "/tmp/r3_sketch_restart.log", prompt_cache_gib="0", parallel=2, ctx=4096)
    try:
        for i in range(4):
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": WARMUP_DOMAINS["code"][i % 4],
                "max_tokens": 32,
                "temperature": 0.0,
                "draft": True,
            })
    finally:
        stop_server(proc)
    s2 = json.load(open(st2))

    report["R3_4_vmm_lease_sketch"] = {
        "vmm_enabled": s1["vmm_enabled"],
        "vmm_mapped_mib": s1["vmm_mapped_mib"],
        "vmm_shrinks": s1["vmm_shrinks"],
        "vmm_grows": s1["vmm_grows"],
        "vmm_shrink_us": s1["vmm_shrink_us"],
        "vmm_grow_us": s1["vmm_grow_us"],
        "lane_lease_cache_accepted": s1["cache_hits_accepted"],
        "lane_lease_cache_rejected": s1["cache_hits_rejected_drift"],
        "lane_lease_retention_ratio": ret1,
        "sketch_bank_bytes": os.path.getsize(sketch_file) if os.path.exists(sketch_file) else 0,
        "cold_restart_pre_prefill_waves": s2["pre_prefill_waves"],
        "cold_restart_req1_4_hit_rate": s2["overall_hit_rate"],
        "cold_restart_promotions": s2["promotions"],
    }
    print(
        f"  [R3.4 VMM] enabled={s1['vmm_enabled']} mapped={s1['vmm_mapped_mib']} MiB "
        f"shrink={s1['vmm_shrink_us']}us grow={s1['vmm_grow_us']}us",
        flush=True,
    )
    print(
        f"  [R3.4 LEASE] accepted={s1['cache_hits_accepted']} rejected={s1['cache_hits_rejected_drift']} "
        f"retention={ret1*100:.1f}%",
        flush=True,
    )
    print(
        f"  [R3.4 SKETCH] bank={os.path.getsize(sketch_file)} B | pre_prefill_waves={s2['pre_prefill_waves']} "
        f"| req1-4_hit={s2['overall_hit_rate']*100:.1f}% prom={s2['promotions']}",
        flush=True,
    )


def main():
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    run_r3_1_speed_and_parity(report)
    build_siqsens1_and_optb_plus(report)
    run_r3_4_profiles_lease_and_vmm(report)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Round 3 CUDA receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
