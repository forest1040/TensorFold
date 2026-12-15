#!/usr/bin/env python3
"""
Live Real-Hardware Proof for Track 1: SiOQ-Switch
(Multi-Model Batching, Utility Maximization, Cooperative Preemption & WILLNEED Prefetch).

Runs against a REAL `tensorfold serve --allow-switch` process serving multiple models
(including 287 GiB DeepSeek-V4.1-Flash-SiOQ-L0-msimd, 15 GiB Qwen3.8-27B, 5.6 GiB Qwen3.5-9B)
and compares:
  1) Policy A: `fifo`    (naive FIFO switching)
  2) Policy B: `sticky`  (drain-until-empty, no preemption, no SLA guard)
  3) Policy C: `bw_umb`  (Bounded-Wait Utility-Maximizing Batching + c=4 waves + preemption + prefetch)
Plus a dedicated Preemption + Exact Continuation Proof!
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import subprocess
import sys
import time
import aiohttp


def sha10(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


async def wait_ready(url: str, timeout_s: float = 120.0):
    t0 = time.monotonic()
    async with aiohttp.ClientSession() as sess:
        while time.monotonic() - t0 < timeout_s:
            try:
                async with sess.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"Timeout waiting for {url}/health")


async def force_switch(upstream: str, model_dir: str, preempt: bool = False) -> dict:
    async with aiohttp.ClientSession() as sess:
        async with sess.post(
            f"{upstream}/v1/switch",
            json={"model": model_dir, "preempt": preempt},
            timeout=aiohttp.ClientTimeout(total=300),
        ) as r:
            d = await r.json()
            if r.status != 200:
                raise RuntimeError(f"switch failed {r.status}: {d}")
            return d


async def run_workload(sched_url: str, workload: list) -> dict:
    async with aiohttp.ClientSession() as sess:
        await sess.post(f"{sched_url}/v1/sioq/reset")
        t_start = time.monotonic()

        async def send_one(idx: int, item: dict):
            if item["delay_s"] > 0:
                await asyncio.sleep(item["delay_s"])
            t0 = time.monotonic()
            payload = {
                "model": item["model"],
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": item["max_tokens"],
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            headers = {"X-SLA-Class": item["sla"]}
            async with sess.post(
                f"{sched_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=600),
            ) as resp:
                data = await resp.json()
                t1 = time.monotonic()
                if resp.status != 200:
                    raise RuntimeError(f"req {idx} failed {resp.status}: {data}")
                text = data["choices"][0]["message"]["content"]
                toks = data.get("usage", {}).get("completion_tokens", 0)
                meta = data.get("sioq_meta", {})
                return {
                    "idx": idx,
                    "model": item["model"],
                    "sla": item["sla"],
                    "e2e_s": round(t1 - t0, 3),
                    "tokens": toks,
                    "preempts": meta.get("preempts", 0),
                    "sha": sha10(text),
                }

        tasks = [asyncio.create_task(send_one(i, it)) for i, it in enumerate(workload)]
        results = await asyncio.gather(*tasks)
        wall_s = time.monotonic() - t_start

        async with sess.get(f"{sched_url}/v1/sioq/stats") as r:
            stats = await r.json()

    # Compute summary metrics
    total_toks = sum(r["tokens"] for r in results)
    inter = [rec for rec in stats["completed_records"] if rec["sla"] == "interactive"]
    agent = [rec for rec in stats["completed_records"] if rec["sla"] == "agent"]
    batch = [rec for rec in stats["completed_records"] if rec["sla"] == "batch"]

    def pct(vals, p):
        if not vals:
            return 0.0
        s = sorted(vals)
        k = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
        return round(s[k], 3)

    import math
    inter_ttfts = [x["ttft_s"] for x in inter]
    inter_sla_ok = sum(1 for x in inter_ttfts if x <= 18.0)

    return {
        "policy": stats["policy"],
        "wall_s": round(wall_s, 2),
        "total_tokens": total_toks,
        "agg_tok_s": round(total_toks / wall_s, 2),
        "req_per_min": round(len(results) / (wall_s / 60.0), 2),
        "switches": stats["switches"],
        "switch_time_s": round(stats["switch_time_total_s"], 2),
        "switch_overhead_pct": round(100.0 * stats["switch_time_total_s"] / wall_s, 1),
        "preemptions": stats["preemptions"],
        "resumes": stats["resumes"],
        "prefetches": stats["prefetches"],
        "interactive_p50_ttft_s": pct(inter_ttfts, 0.50),
        "interactive_p95_ttft_s": pct(inter_ttfts, 0.95),
        "interactive_max_ttft_s": round(max(inter_ttfts), 3) if inter_ttfts else 0.0,
        "interactive_sla_pass": f"{inter_sla_ok}/{len(inter)}",
        "agent_p95_e2e_s": pct([x["total_s"] for x in agent], 0.95),
        "batch_p95_e2e_s": pct([x["total_s"] for x in batch], 0.95),
        "switch_history": stats["switch_history"],
        "results": results,
    }


async def run_preemption_proof(sched_url: str, upstream: str, model_map: dict, long_model: str, urgent_model: str) -> dict:
    """Proves cooperative preemption mid-generation + urgent interactive service + exact resume."""
    prompt = "Write a detailed, step-by-step numbered technical guide (steps 1 through 12) explaining how POSIX mmap, virtual memory page tables, TLB shootdowns, and copy-on-write work on modern ARM64 systems."
    max_tok = 220

    # 1) Uninterrupted baseline directly on long_model
    await force_switch(upstream, model_map[long_model])
    async with aiohttp.ClientSession() as sess:
        t0 = time.monotonic()
        async with sess.post(
            f"{upstream}/v1/chat/completions",
            json={"model": long_model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tok, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
            timeout=aiohttp.ClientTimeout(total=180),
        ) as r:
            base_data = await r.json()
        base_s = time.monotonic() - t0
        base_text = base_data["choices"][0]["message"]["content"]

    # 2) Preempted run via BW-UMB scheduler: start long batch request on long_model, then fire urgent interactive on urgent_model after 1.0s!
    async with aiohttp.ClientSession() as sess:
        await sess.post(f"{sched_url}/v1/sioq/reset", json={"current_model": long_model})

        async def long_req():
            t0 = time.monotonic()
            async with sess.post(
                f"{sched_url}/v1/chat/completions",
                json={"model": long_model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tok, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
                headers={"X-SLA-Class": "batch"},
                timeout=aiohttp.ClientTimeout(total=300),
            ) as r:
                d = await r.json()
                return d, time.monotonic() - t0

        async def urgent_req():
            await asyncio.sleep(1.0)
            t0 = time.monotonic()
            async with sess.post(
                f"{sched_url}/v1/chat/completions",
                json={"model": urgent_model, "messages": [{"role": "user", "content": "In one short sentence, what is the capital of Japan?"}], "max_tokens": 24, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
                headers={"X-SLA-Class": "interactive"},
                timeout=aiohttp.ClientTimeout(total=120),
            ) as r:
                d = await r.json()
                return d, time.monotonic() - t0

        (long_res, long_e2e), (urg_res, urg_e2e) = await asyncio.gather(long_req(), urgent_req())
        async with sess.get(f"{sched_url}/v1/sioq/stats") as r:
            st = await r.json()

    resumed_text = long_res["choices"][0]["message"]["content"]
    # Prefix match length
    common = 0
    for a, b in zip(base_text, resumed_text):
        if a == b:
            common += 1
        else:
            break
    exact_match = (base_text == resumed_text)
    return {
        "long_model": long_model,
        "urgent_model": urgent_model,
        "uninterrupted_s": round(base_s, 3),
        "uninterrupted_sha": sha10(base_text),
        "uninterrupted_chars": len(base_text),
        "resumed_sha": sha10(resumed_text),
        "resumed_chars": len(resumed_text),
        "exact_char_match": exact_match,
        "common_prefix_chars": common,
        "common_prefix_pct": round(100.0 * common / max(1, min(len(base_text), len(resumed_text))), 2),
        "preempt_count": long_res.get("sioq_meta", {}).get("preempts", 0),
        "urgent_interactive_e2e_s": round(urg_e2e, 3),
        "urgent_reply": urg_res["choices"][0]["message"]["content"][:120],
        "long_e2e_with_preempt_s": round(long_e2e, 3),
        "switch_history": st["switch_history"],
    }


def make_mixed_workload(models: list) -> list:
    """18-request mixed-arrival multi-model workload designed to expose FIFO thrashing AND sticky starvation."""
    m_small, m_med, m_big = models[0], models[1], models[2]
    # Note: arrival sequence alternates models (triggers FIFO thrashing!) while heavy batch bursts on m_big/m_med
    # overlap with urgent interactive queries on m_small/m_med (triggers sticky starvation!).
    return [
        # Wave 0 (t=0.0s): burst of heavy batch work on m_big + urgent interactive & agent requests
        {"delay_s": 0.0, "model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Explain lock-free ring buffers in Zig with atomic acquire/release ordering and full memory-model examples."},
        {"delay_s": 0.05,"model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "Give a 2-sentence summary of what DNS does."},
        {"delay_s": 0.10,"model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Compare B-trees and LSM-trees for NVMe SSD write amplification in detail."},
        {"delay_s": 0.15,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Write a concise Python binary search function with edge-case handling."},
        {"delay_s": 0.20,"model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Explain virtual memory huge pages, page walks, and TLB miss penalties in detail."},
        {"delay_s": 0.25,"model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "What is the difference between TCP and UDP in 2 sentences?"},
        {"delay_s": 0.30,"model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Describe how Reed-Solomon erasure coding recovers lost disks step by step."},
        {"delay_s": 0.35,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Write a SQL query to find the top 3 customers by spend per region."},
        # Wave 1 (t=2.5s): second interleaved wave while first is executing
        {"delay_s": 2.5, "model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "Name 3 advantages of HTTP/3 over HTTP/2."},
        {"delay_s": 2.55,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Explain how CRC32C hardware acceleration works on ARM64."},
        {"delay_s": 2.60,"model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Explain FlashAttention tiling and online softmax rescaling in detail."},
        {"delay_s": 2.65,"model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "What does idempotent mean in REST APIs?"},
        {"delay_s": 2.70,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Write a short bash one-liner to find the 5 largest files in /var/log."},
        {"delay_s": 2.75,"model": m_big,   "sla": "batch",       "max_tokens": 220, "prompt": "Explain speculative decoding rejection sampling guarantees mathematically."},
        # Wave 2 (t=6.0s): final interactive + agent wave
        {"delay_s": 6.0, "model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "What is a memory barrier in concurrent programming?"},
        {"delay_s": 6.05,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Explain the difference between MAP_SHARED and MAP_PRIVATE in mmap."},
        {"delay_s": 6.10,"model": m_small, "sla": "interactive", "max_tokens": 40,  "prompt": "Why do GPUs use warp/wavefront execution?"},
        {"delay_s": 6.15,"model": m_med,   "sla": "agent",       "max_tokens": 90,  "prompt": "Write a concise Rust function that reverses words in a string."},
    ]


async def main_async(args):
    model_map = json.loads(args.models_json)
    models = list(model_map.keys())
    workload = make_mixed_workload(models)
    report = {"models": model_map, "policies": {}, "preemption_proof": None}

    # Warm up all 3 models once so we measure steady-state warm page-cache behavior fairly across all 3 policies!
    print("[warmup] cycling all models into OS page cache...", flush=True)
    for m in models:
        sw = await force_switch(args.upstream, model_map[m])
        print(f"  warmed {m}: {sw}", flush=True)

    for pol in ("fifo", "sticky", "bw_umb"):
        # Start every policy from the exact same initial model (m_big) for apples-to-apples comparison!
        init_m = models[2]
        await force_switch(args.upstream, model_map[init_m])
        sched_port = args.sched_port + {"fifo": 0, "sticky": 1, "bw_umb": 2}[pol]
        cmd = [
            sys.executable, args.scheduler_py,
            "--upstream", args.upstream,
            "--port", str(sched_port),
            "--models-json", args.models_json,
            "--initial-model", init_m,
            "--policy", pol,
            "--max-batch", "4",
        ]
        proc = subprocess.Popen(cmd)
        try:
            await asyncio.sleep(1.5)
            print(f"\n[bench] running 18-request mixed workload with policy={pol} ...", flush=True)
            res = await run_workload(f"http://127.0.0.1:{sched_port}", workload)
            report["policies"][pol] = res
            print(f"  => policy={pol}: wall={res['wall_s']}s, tok/s={res['agg_tok_s']}, switches={res['switches']} ({res['switch_time_s']}s = {res['switch_overhead_pct']}%), inter_p95_ttft={res['interactive_p95_ttft_s']}s (SLA {res['interactive_sla_pass']}), preempts={res['preemptions']}, prefetches={res['prefetches']}", flush=True)

            if pol == "bw_umb":
                print("\n[proof] running live cooperative preemption + exact resume proof...", flush=True)
                p_res = await run_preemption_proof(f"http://127.0.0.1:{sched_port}", args.upstream, model_map, models[1], models[0])
                report["preemption_proof"] = p_res
                print(f"  => preempt_proof: exact_match={p_res['exact_char_match']} ({p_res['common_prefix_pct']}% prefix), preempts={p_res['preempt_count']}, urgent_e2e={p_res['urgent_interactive_e2e_s']}s, uninterrupted={p_res['uninterrupted_s']}s", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    print("\n=== SUMMARY JSON ===", flush=True)
    summary = {k: {kk: vv for kk, vv in v.items() if kk not in ("results", "switch_history")} for k, v in report["policies"].items()}
    print(json.dumps({"policies": summary, "preemption_proof": report["preemption_proof"]}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:18095")
    ap.add_argument("--sched-port", type=int, default=18110)
    ap.add_argument("--models-json", required=True)
    ap.add_argument("--scheduler-py", required=True)
    ap.add_argument("--out", default="/tmp/sioq_switch_live_proof.json")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
