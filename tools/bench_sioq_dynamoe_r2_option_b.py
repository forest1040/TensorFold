#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 2 — Phase 2 Option B (+2b Nested E2M1->E2M3 Single-Pass) Head-to-Head Benchmark on spark2-mesh.

Compares Option B (`qwen4-35b-hi-plus2b-companion.sioq`, 0.75 MiB/e, 119 active slots/L + 64 global staging = 3.53 GiB,
single-pass inside nvfp4_experts.cu!) against Gate 0 baselines (Cold NVFP4, static-136, Option A 38-slot, 100% FP6 ceiling):
  O2.1: 3x A-B-B-A decode speed (draft=True & draft=False) vs Cold NVFP4 & 100% FP6
  O2.2: Exact 248K-vocab KL on N=192 held-out prompts (adaptive Option B 119 slots/L vs Option A 38 slots/L vs static-136)
  O2.3: Multi-tenant K=4 concurrent mix (c=4, all 4 domains interleaved) -> live hit rate, tok/s, wave DMA ms, 0 errors
  O2.4: Exact 0-B draft==plain parity under Option B single-pass
"""
import concurrent.futures
import json
import os
import sys
import time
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
COMP_B = "/home/gilby/models/qwen4-35b-hi-plus2b-companion.sioq"
FP6_REF_LOGITS = "/tmp/gate0_logits_fp6_ceiling.bin"
STATIC136_LOGITS = "/tmp/gate0_logits_static_136_eqbytes.bin"
ADAPT38_LOGITS = "/tmp/gate0_logits_adaptive_38_sync.bin"
COLD_LOGITS = "/tmp/gate0_logits_cold_0pct.bin"
PROSE_LIST = "/tmp/gate0_list_prose38.txt"
OUT_PATH = "/tmp/sioq_dynamoe_r2_option_b.json"
PORT = 18132


def bench_speed_arm(extra_env: dict, tag: str) -> dict:
    proc = start_srv(BIN, BASE, PORT, extra_env, f"/tmp/optb_spd_{tag}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
    try:
        # Warmup (4 prompts so Option B's 119-slot pool warms onto code experts before timing!)
        for w in range(4):
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": WARMUP_DOMAINS["code"][w % 4], "max_tokens": 32, "temperature": 0.0, "draft": True})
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


def run_o2_speed(report: dict):
    print("\n=== [O2.1] 3x A-B-B-A Decode Speed: Cold NVFP4 vs Option B (+2b 119 slots/L Single-Pass) ===", flush=True)
    cold_d, cold_p, optb_d, optb_p = [], [], [], []
    env_cold = {"TF_SIOQ_DYNAMOE_MODE": "off"}
    env_optb = {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "64",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_STATS_OUT": "/tmp/optb_spd_stats.json",
    }
    seq = [("cold", env_cold), ("optb", env_optb), ("optb", env_optb), ("cold", env_cold), ("cold", env_cold), ("optb", env_optb)]
    for idx, (arm, env) in enumerate(seq):
        r = bench_speed_arm(env, f"{arm}_{idx}")
        if arm == "cold":
            cold_d.append(r["draft_tps"])
            cold_p.append(r["plain_tps"])
        else:
            optb_d.append(r["draft_tps"])
            optb_p.append(r["plain_tps"])
        print(f"  [ABBA {idx+1}/6 {arm:4s}] draft={r['draft_tps']} tok/s | plain={r['plain_tps']} tok/s", flush=True)
    c_d, o_d = float(np.mean(cold_d)), float(np.mean(optb_d))
    c_p, o_p = float(np.mean(cold_p)), float(np.mean(optb_p))
    s = json.load(open("/tmp/optb_spd_stats.json"))
    report["O2_speed_abba"] = {
        "cold_draft_mean": round(c_d, 2),
        "cold_plain_mean": round(c_p, 2),
        "optb_draft_mean": round(o_d, 2),
        "optb_plain_mean": round(o_p, 2),
        "optb_vs_cold_draft_pct": round((o_d / c_d - 1.0) * 100.0, 2),
        "optb_vs_cold_plain_pct": round((o_p / c_p - 1.0) * 100.0, 2),
        "pool_mib": s["pool_mib"],
        "overall_hit_rate": s["overall_hit_rate"],
        "wave_dma_ms_avg": s["wave_dma_ms_avg"],
    }
    print(
        f"  [O2.1 SUMMARY] Cold={c_d:.2f}/{c_p:.2f} vs OptionB={o_d:.2f}/{o_p:.2f} tok/s "
        f"({report['O2_speed_abba']['optb_vs_cold_draft_pct']:+.2f}% / {report['O2_speed_abba']['optb_vs_cold_plain_pct']:+.2f}%) "
        f"pool={s['pool_mib']} MiB hit={s['overall_hit_rate']*100:.1f}%",
        flush=True,
    )


def run_o2_kl_192(report: dict):
    print("\n=== [O2.2] Exact 248K KL on N=192 Held-Out Prompts (Option B 119 slots/L vs FP6 Ref) ===", flush=True)
    if not os.path.exists(FP6_REF_LOGITS):
        print("  WARNING: missing /tmp/gate0_ref_fp6_logits.bin; skipping KL!", flush=True)
        return
    ref = bf16_file_to_f64(FP6_REF_LOGITS)
    assert ref.shape[0] == 192, f"Expected 192 ref rows, got {ref.shape}"

    all_prompts = []
    for dom in ("prose", "code", "sql_json", "math"):
        all_prompts.extend(EVAL_48[dom])

    # Run adaptive Option B (119 active slots/L, domain-by-domain warmup + eval) AND all-256 Option B ceiling!
    kl_arms = {}
    for arm_name, mode, slots in (("optb_all256_ceiling", "all_hot", "256"), ("optb_adaptive_119", "adaptive", "119")):
        lp = f"/tmp/optb_kl_{arm_name}.bin"
        st = f"/tmp/optb_kl_{arm_name}.json"
        rm_if(lp)
        rm_if(st)
        if mode == "all_hot":
            proc = start_srv(BIN, BASE, PORT, {
                "TF_SIOQ_DYNAMOE_MODE": "all_hot",
                "TF_SIOQ_DYNAMOE_SLOTS": "256",
                "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
                "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
                "TF_SIOQ_DYNAMOE_STATS_OUT": st,
                "TF_SIOQ_DUMP_LOGITS_FILE": lp,
            }, f"/tmp/optb_kl_{arm_name}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
            try:
                _ = run_completions_batched(PORT, all_prompts, max_tokens=2)
            finally:
                stop_server(proc)
            logits = bf16_file_to_f64(lp)[-192:]
            st_obj = json.load(open(st))
        else:
            # Domain-by-domain realistic session: warm on each domain's 4 warmup prompts, then eval its 48 held-out prompts
            rows = []
            hit_rates = {}
            for dom in ("prose", "code", "sql_json", "math"):
                dlp = f"/tmp/optb_kl_{arm_name}_{dom}.bin"
                dst = f"/tmp/optb_kl_{arm_name}_{dom}.json"
                rm_if(dlp)
                rm_if(dst)
                proc = start_srv(BIN, BASE, PORT, {
                    "TF_SIOQ_DYNAMOE_MODE": "adaptive",
                    "TF_SIOQ_DYNAMOE_SLOTS": slots,
                    "TF_SIOQ_DYNAMOE_STAGING": "64",
                    "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
                    "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
                    "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
                    "TF_SIOQ_DYNAMOE_TAU_FAST": "512",
                    "TF_SIOQ_DYNAMOE_MAX_SWAPS": "64",
                    "TF_SIOQ_DYNAMOE_STATS_OUT": dst,
                    "TF_SIOQ_DUMP_LOGITS_FILE": dlp,
                }, f"/tmp/optb_kl_{arm_name}_{dom}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
                try:
                    # 12 short warmup prompts on target domain (~3s total) to fill the 119-slot pool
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
                hit_rates[dom] = round(ds["windows"][-1]["rate"] if ds["windows"] else ds["overall_hit_rate"], 4)
            logits = np.concatenate(rows, axis=0)
            st_obj = {"domain_final_hit_rates": hit_rates}

        all192 = per_prompt_kl_and_stats(ref, logits)
        shift144 = per_prompt_kl_and_stats(ref[48:], logits[48:])
        kl_arms[arm_name] = {"all192": all192, "shift144": shift144, "meta": st_obj}
        print(
            f"  [{arm_name:20s}] all192={all192['mean_kl']:.5f} (top1={all192['top1_pct']}%, max={all192['max_kl']:.4f}) | "
            f"shift144={shift144['mean_kl']:.5f} (med={shift144['median_kl']:.5f}, max={shift144['max_kl']:.4f}, top1={shift144['top1_pct']}%)",
            flush=True,
        )
    # Paired bootstrap CIs vs Gate 0 baselines (Cold, Static-136, Adaptive-38)
    paired = {}
    optb_kls_all = kl_arms["optb_adaptive_119"]["all192"]["per_prompt_kl"]
    optb_kls_s144 = kl_arms["optb_adaptive_119"]["shift144"]["per_prompt_kl"]
    for bname, bpath in (("cold_0pct", COLD_LOGITS), ("static_136_eqbytes", STATIC136_LOGITS), ("adaptive_38_sync", ADAPT38_LOGITS)):
        if os.path.exists(bpath):
            blog = bf16_file_to_f64(bpath)
            if blog.shape[0] > 192:
                # adaptive_38_sync had 6 warmup prompts before each domain's 48
                # Recover via slices: (6..54), (60..108), (114..162), (168..216)
                blog = np.vstack([blog[i * 54 + 6 : (i + 1) * 54] for i in range(4)])
            ba = per_prompt_kl_and_stats(ref, blog)
            bs = per_prompt_kl_and_stats(ref[48:], blog[48:])
            paired[f"optb119_vs_{bname}_all192"] = paired_delta_ci(ba["per_prompt_kl"], optb_kls_all)
            paired[f"optb119_vs_{bname}_shift144"] = paired_delta_ci(bs["per_prompt_kl"], optb_kls_s144)
    kl_arms["paired_cis"] = paired
    report["O2_kl_192"] = kl_arms


def run_o2_k4_concurrent_and_parity(report: dict):
    print("\n=== [O2.3 + O2.4] Multi-Tenant K=4 Mix (c=4) & Exact 0-B draft==plain Parity ===", flush=True)
    # O2.3: c=4 mixed across ALL 4 domains simultaneously!
    st = "/tmp/optb_k4_mix.json"
    rm_if(st)
    proc = start_srv(BIN, BASE, PORT, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "64",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_TAU_FAST": "512",
        "TF_SIOQ_DYNAMOE_MAX_SWAPS": "64",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st,
    }, "/tmp/optb_k4_mix.log", prompt_cache_gib="0", parallel=4, ctx=4096)
    try:
        doms = ["prose", "code", "sql_json", "math"]
        mixed_prompts = [WARMUP_DOMAINS[doms[i % 4]][(i // 4) % 4] for i in range(48)]
        t0 = time.perf_counter()

        def fire(i):
            r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": mixed_prompts[i],
                "max_tokens": 64,
                "temperature": 0.0,
                "draft": True,
            })
            return r["usage"]["completion_tokens"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            toks = list(ex.map(fire, range(48)))
        dt = time.perf_counter() - t0
    finally:
        stop_server(proc)
    s = json.load(open(st))
    report["O2_k4_concurrent"] = {
        "agg_tok_s": round(sum(toks) / dt, 2),
        "pool_mib": s["pool_mib"],
        "updates": s["updates"],
        "overall_hit_rate": s["overall_hit_rate"],
        "final_window_hit_rate": s["windows"][-1]["rate"] if s["windows"] else 0.0,
        "promotions": s["promotions"],
        "cross_layer_transfers": s["cross_layer_transfers"],
        "k_min_obs": s["k_min_obs"],
        "k_max_obs": s["k_max_obs"],
        "wave_dma_ms_avg": s["wave_dma_ms_avg"],
        "boundary_stall_ms_per_req": round(s["boundary_stall_ms"] / 48.0, 3),
        "dma_errors": s["dma_errors"],
    }
    r = report["O2_k4_concurrent"]
    print(
        f"  [O2.3 K=4 c=4] agg={r['agg_tok_s']} tok/s | pool={r['pool_mib']} MiB | "
        f"hit={r['overall_hit_rate']*100:.1f}% (final={r['final_window_hit_rate']*100:.1f}%) "
        f"prom={r['promotions']} dma_avg={r['wave_dma_ms_avg']:.2f}ms stall/req={r['boundary_stall_ms_per_req']:.3f}ms err={r['dma_errors']}",
        flush=True,
    )

    # O2.4: Exact 0-B draft==plain parity under Option B single-pass
    test_prompts = [BASE_12["code"][0], BASE_12["math"][0], BASE_12["sql_json"][0], BASE_12["prose"][0]]
    outs = {}
    for df in (False, True):
        tag = "draft" if df else "plain"
        proc = start_srv(BIN, BASE, PORT, {
            "TF_SIOQ_DYNAMOE_MODE": "all_hot",
            "TF_SIOQ_DYNAMOE_SLOTS": "256",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP_B,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        }, f"/tmp/optb_par_{tag}.log", prompt_cache_gib="0", parallel=2, ctx=4096)
        try:
            outs[tag] = [
                http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": p, "max_tokens": 64, "temperature": 0.0, "draft": df})["choices"][0]["text"]
                for p in test_prompts
            ]
        finally:
            stop_server(proc)
    matches = sum(1 for a, b in zip(outs["plain"], outs["draft"]) if a == b)
    report["O2_parity"] = {"total": len(test_prompts), "exact_matches": matches, "zero_byte_parity": matches == len(test_prompts)}
    print(f"  [O2.4 PARITY] Option B exact_matches={matches}/{len(test_prompts)}", flush=True)


def main():
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    run_o2_speed(report)
    run_o2_kl_192(report)
    run_o2_k4_concurrent_and_parity(report)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Option B Phase 2 receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
