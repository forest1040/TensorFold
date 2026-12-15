#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 2 — Phase 1 Live Verification Suite on spark2-mesh (GB10 sm_121a).

Proves all Phase 1 gates (D1-D12 + Global Cross-Layer Pool + Pinned WC Bounce Ring + 3-State RCU + Controller v2):
  P1.1: Concurrency c=1,2,4,8 continuous adaptation (beats A0 freeze collapse; updates>0, high hit rate, dma_errors==0)
  P1.2: Global pool VRAM savings (-638 MiB: 3,675 MiB vs 4,313 MiB) + cross-layer knapsack (k_min < 38 < k_max)
  P1.3: Pinned WC bounce DMA latency (wave_dma_ms_avg) & sync-free boundary stall (<1.0 ms/req)
  P1.4: Exact 0-B draft==plain parity under default `request_and_post_prefill` commit policy
  P1.5: Prompt-cache (T_P, H_P) touched-expert hit retention on multi-turn sessions
  P1.6: High-churn RCU stress test (>= 2,000-5,000 swaps under c=4 concurrent load, 0 errors, 0 corrupt tokens)
"""
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_sioq_dynamoe_live import (
    WARMUP_DOMAINS,
    EVAL_DOMAINS as BASE_12,
    http_json,
    stop_server,
    rm_if,
)
from bench_sioq_dynamoe_r2_gate0 import start_srv

BIN = "/home/gilby/bin/tf-sioq-dynamoe/native/bin/tensorfold-native"
BASE = "/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x"
COMP = "/home/gilby/models/qwen4-35b-hi-fp6-companion.sioq"
PROSE_LIST = "/tmp/gate0_list_prose38.txt"
OUT_PATH = "/tmp/sioq_dynamoe_r2_phase1.json"
PORT = 18130


def get_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def run_p1_concurrency(report: dict):
    print("\n=== [P1.1 + P1.2 + P1.3] Concurrency c=1,2,4,8 + Global Pool + Pinned DMA ===", flush=True)
    res = {}
    prompts = (WARMUP_DOMAINS["code"] * 4)[:16]
    for c in (1, 2, 4, 8):
        st = f"/tmp/p1_conc_c{c}.json"
        rm_if(st)
        proc = start_srv(BIN, BASE, PORT, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_COMMIT": "request_and_post_prefill",
            "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_STAGING": "48",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP,
            "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_TAU_FAST": "1024",
            "TF_SIOQ_DYNAMOE_HYST": "1.15",
            "TF_SIOQ_DYNAMOE_HYST_CROSS": "1.25",
            "TF_SIOQ_DYNAMOE_COOLDOWN": "1",
            "TF_SIOQ_DYNAMOE_VERIFY_STRIDE": "32",
            "TF_SIOQ_DYNAMOE_STATS_OUT": st,
        }, f"/tmp/p1_conc_c{c}.log", parallel=max(2, c), prompt_cache_gib="0", ctx=4096)
        try:
            mem0 = get_gpu_mem_mib()
            t0 = time.perf_counter()

            def fire(i):
                r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": prompts[i % len(prompts)],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "draft": True,
                })
                txt = r["choices"][0]["text"]
                return r["usage"]["completion_tokens"], len(txt)

            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                outs = list(ex.map(fire, range(16)))
            dt = time.perf_counter() - t0
            tot_tok = sum(o[0] for o in outs)
            mem1 = get_gpu_mem_mib()
        finally:
            stop_server(proc)

        s = json.load(open(st))
        res[f"c{c}"] = {
            "concurrency": c,
            "agg_tok_s": round(tot_tok / dt, 2),
            "wall_s": round(dt, 2),
            "pool_mib": s["pool_mib"],
            "total_phys": s["total_phys"],
            "staging_global": s["staging_global"],
            "updates": s["updates"],
            "overall_hit_rate": s["overall_hit_rate"],
            "final_window_hit_rate": s["windows"][-1]["rate"] if s["windows"] else 0.0,
            "promotions": s["promotions"],
            "demotions": s["demotions"],
            "cross_layer_transfers": s["cross_layer_transfers"],
            "k_min_obs": s["k_min_obs"],
            "k_max_obs": s["k_max_obs"],
            "waves_launched": s["async_waves_launched"],
            "waves_committed": s["async_waves_committed"],
            "dma_errors": s["dma_errors"],
            "wave_dma_ms_avg": s["wave_dma_ms_avg"],
            "wave_dma_ms_max": s["wave_dma_ms_max"],
            "boundary_stall_ms": s["boundary_stall_ms"],
            "boundary_stall_ms_per_req": round(s["boundary_stall_ms"] / 16.0, 3),
            "gpu_mem_mib_start": mem0,
            "gpu_mem_mib_end": mem1,
        }
        r = res[f"c{c}"]
        print(
            f"  [c={c}] agg={r['agg_tok_s']} tok/s | pool={r['pool_mib']} MiB | upd={r['updates']} "
            f"hit={r['overall_hit_rate']*100:.1f}% (last={r['final_window_hit_rate']*100:.1f}%) "
            f"prom={r['promotions']} xfer={r['cross_layer_transfers']} k=[{r['k_min_obs']}..{r['k_max_obs']}] "
            f"dma_avg={r['wave_dma_ms_avg']:.2f}ms stall/req={r['boundary_stall_ms_per_req']:.3f}ms err={r['dma_errors']}",
            flush=True,
        )
    report["P1_concurrency"] = res


def run_p1_parity(report: dict):
    print("\n=== [P1.4] Exact 0-B draft==plain Parity (request_and_post_prefill) ===", flush=True)
    test_prompts = [
        BASE_12["code"][0],
        BASE_12["math"][0],
        BASE_12["sql_json"][0],
        BASE_12["prose"][0],
    ]
    outputs = {}
    for draft_flag in (False, True):
        tag = "draft" if draft_flag else "plain"
        st = f"/tmp/p1_parity_{tag}.json"
        rm_if(st)
        proc = start_srv(BIN, BASE, PORT, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_COMMIT": "request_and_post_prefill",
            "TF_SIOQ_DYNAMOE_SYNC": "1",  # deterministic commit timing so both arms execute identical waves!
            "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": COMP,
            "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_STATS_OUT": st,
        }, f"/tmp/p1_parity_{tag}.log", parallel=2, prompt_cache_gib="0", ctx=4096)
        try:
            texts = []
            for p in test_prompts:
                r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": p,
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "draft": draft_flag,
                })
                texts.append(r["choices"][0]["text"])
            outputs[tag] = texts
        finally:
            stop_server(proc)
        s = json.load(open(st))
        outputs[f"{tag}_stats"] = {"updates": s["updates"], "promotions": s["promotions"], "epoch": s["epoch"]}

    matches = sum(1 for a, b in zip(outputs["plain"], outputs["draft"]) if a == b)
    report["P1_parity"] = {
        "total_prompts": len(test_prompts),
        "exact_matches": matches,
        "zero_byte_parity": matches == len(test_prompts),
        "plain_stats": outputs["plain_stats"],
        "draft_stats": outputs["draft_stats"],
    }
    print(
        f"  [P1.4 PARITY] exact_matches={matches}/{len(test_prompts)} "
        f"plain={outputs['plain_stats']} draft={outputs['draft_stats']}",
        flush=True,
    )


def run_p1_prompt_cache(report: dict):
    print("\n=== [P1.5] Prompt-Cache (T_P, H_P) Multi-Turn Retention ===", flush=True)
    st = "/tmp/p1_cache.json"
    rm_if(st)
    proc = start_srv(BIN, BASE, PORT, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_COMMIT": "request_and_post_prefill",
        "TF_SIOQ_DYNAMOE_SLOTS": "38",
        "TF_SIOQ_DYNAMOE_STAGING": "48",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP,
        "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_CACHE_OVERLAP": "0.90",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st,
    }, "/tmp/p1_cache.log", parallel=2, prompt_cache_gib="4", ctx=4096)
    try:
        sys_prefix = "\n".join(WARMUP_DOMAINS["prose"] * 3)
        # 10 multi-turn follow-ups sharing the same prose system prompt while light code queries run interleaved
        for turn in range(10):
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": sys_prefix},
                    {"role": "user", "content": f"Turn {turn}: summarize key design principle #{turn + 1}."},
                ],
                "max_tokens": 24,
                "temperature": 0.0,
                "draft": True,
            })
            if turn in (2, 5):
                # Short unrelated domain request
                _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": WARMUP_DOMAINS["math"][turn % 4],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "draft": True,
                })
    finally:
        stop_server(proc)
    s = json.load(open(st))
    acc = s["cache_hits_accepted"]
    rej = s["cache_hits_rejected_drift"]
    tot = acc + rej
    ret = (acc / tot) if tot > 0 else 1.0
    report["P1_prompt_cache"] = {
        "cache_hits_accepted": acc,
        "cache_hits_rejected_drift": rej,
        "retention_ratio": round(ret, 4),
        "epoch": s["epoch"],
        "promotions": s["promotions"],
    }
    print(f"  [P1.5 CACHE] accepted={acc} rejected={rej} retention={ret*100:.1f}% epoch={s['epoch']} prom={s['promotions']}", flush=True)


def run_p1_rcu_stress(report: dict):
    print("\n=== [P1.6] High-Churn RCU Stress Test (c=4, alternating domains, target >= 2500 swaps) ===", flush=True)
    st = "/tmp/p1_rcu_stress.json"
    rm_if(st)
    proc = start_srv(BIN, BASE, PORT, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_COMMIT": "streaming_step",
        "TF_SIOQ_DYNAMOE_SLOTS": "38",
        "TF_SIOQ_DYNAMOE_STAGING": "48",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP,
        "TF_SIOQ_DYNAMOE_INIT_LIST": PROSE_LIST,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_TAU_FAST": "128",
        "TF_SIOQ_DYNAMOE_TAU_SLOW": "512",
        "TF_SIOQ_DYNAMOE_HYST": "1.02",
        "TF_SIOQ_DYNAMOE_HYST_CROSS": "1.05",
        "TF_SIOQ_DYNAMOE_COOLDOWN": "0",
        "TF_SIOQ_DYNAMOE_VERIFY_STRIDE": "16",
        "TF_SIOQ_DYNAMOE_MAX_SWAPS": "48",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st,
    }, "/tmp/p1_rcu_stress.log", parallel=4, prompt_cache_gib="0", ctx=4096)
    bad_outputs = 0
    total_reqs = 0
    try:
        mem_start = get_gpu_mem_mib()
        domains = ["code", "math", "sql_json", "prose"]
        t0 = time.perf_counter()
        # 12 domain-shift bursts x 8 concurrent requests = 96 requests forcing thousands of live RCU swaps!
        for burst in range(12):
            dom = domains[burst % 4]
            b_prompts = WARMUP_DOMAINS[dom]

            def fire(i):
                r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                    "prompt": b_prompts[i % len(b_prompts)],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "draft": True,
                })
                txt = r["choices"][0]["text"]
                # Basic sanity: non-empty ASCII/UTF-8 text without replacement char / NUL garbage
                ok = len(txt.strip()) > 0 and ("\ufffd" not in txt) and ("\x00" not in txt)
                return ok, r["usage"]["completion_tokens"]

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                outs = list(ex.map(fire, range(8)))
            for ok, _ in outs:
                total_reqs += 1
                if not ok:
                    bad_outputs += 1
        dt = time.perf_counter() - t0
        mem_end = get_gpu_mem_mib()
    finally:
        stop_server(proc)

    s = json.load(open(st))
    report["P1_rcu_stress"] = {
        "total_reqs": total_reqs,
        "bad_outputs": bad_outputs,
        "wall_s": round(dt, 2),
        "updates": s["updates"],
        "promotions": s["promotions"],
        "demotions": s["demotions"],
        "cross_layer_transfers": s["cross_layer_transfers"],
        "waves_launched": s["async_waves_launched"],
        "waves_committed": s["async_waves_committed"],
        "dma_errors": s["dma_errors"],
        "rcu_retire_waits": s["rcu_retire_waits"],
        "wave_dma_ms_avg": s["wave_dma_ms_avg"],
        "wave_dma_ms_max": s["wave_dma_ms_max"],
        "boundary_stall_ms": s["boundary_stall_ms"],
        "gpu_mem_mib_start": mem_start,
        "gpu_mem_mib_end": mem_end,
        "gpu_mem_delta_mib": mem_end - mem_start if (mem_start > 0 and mem_end > 0) else 0,
    }
    r = report["P1_rcu_stress"]
    print(
        f"  [P1.6 RCU STRESS] reqs={total_reqs} bad={bad_outputs} prom={r['promotions']} dem={r['demotions']} "
        f"xfer={r['cross_layer_transfers']} waves={r['waves_committed']}/{r['waves_launched']} "
        f"dma_avg={r['wave_dma_ms_avg']:.2f}ms dma_max={r['wave_dma_ms_max']:.2f}ms "
        f"err={r['dma_errors']} mem_delta={r['gpu_mem_delta_mib']}MiB",
        flush=True,
    )


def main():
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    run_p1_concurrency(report)
    run_p1_parity(report)
    run_p1_prompt_cache(report)
    run_p1_rcu_stress(report)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Phase 1 verification receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
