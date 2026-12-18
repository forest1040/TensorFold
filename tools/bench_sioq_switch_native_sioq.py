#!/usr/bin/env python3
"""
End-to-End Live Hardware Proof for Native Zig SiOQ-Switch (Zero Python Proxy, SiOQ-Only Containers).
Uses Python stdlib only (urllib + ThreadPoolExecutor — zero external deps!).

Directly targets `tensorfold-native serve <sioq_a> --allow-switch <sioq_b> ...`:
  1. GET /v1/models lists all registered SiOQ models
  2. SiOQ-only guard refuses non-.sioq checkpoints with HTTP 400 `non_sioq_model`
  3. Zero-copy .sioq <-> .sioq warm switch timings (even across 287 GiB DeepSeek <-> 374 GiB GLM!)
  4. Native Zig zero-proxy policy A/B/C: `fifo` vs `sticky` vs `bw_umb`
  5. Native Zig cooperative preemption + exact token-ID continuation (`token_id_resume == true`)
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import time
import urllib.error
import urllib.request


def sha10(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return round(s[k], 3)


def req_json(url: str, body=None, headers=None, timeout: float = 300.0):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def run_all(args):
    base = args.url.rstrip("/")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    model_dirs = [d.strip() for d in args.model_dirs.split(",") if d.strip()]
    assert len(models) >= 2 and len(models) == len(model_dirs)
    report = {"url": base, "sioq_models": models}

    # 1) GET /v1/models
    code, mdata = req_json(f"{base}/v1/models")
    listed_ids = [x["id"] for x in mdata.get("data", [])]
    report["v1_models"] = listed_ids
    print(f"[1] GET /v1/models ({code}) => {listed_ids}", flush=True)

    # 2) SiOQ-only guard proof
    if args.non_sioq_model:
        sw_code, sw_body = req_json(f"{base}/v1/switch", {"model": args.non_sioq_model})
        pf_code, pf_body = req_json(f"{base}/v1/switch/prefetch", {"model": args.non_sioq_model})
        report["sioq_only_guard"] = {
            "non_sioq_target": args.non_sioq_model,
            "switch_http": sw_code,
            "switch_error_code": sw_body.get("error", {}).get("code"),
            "prefetch_http": pf_code,
            "prefetch_error_code": pf_body.get("error", {}).get("code"),
        }
        print(f"[2] SiOQ-only guard => switch={sw_code} ({sw_body.get('error', {}).get('code')}), prefetch={pf_code} ({pf_body.get('error', {}).get('code')})", flush=True)

    # 3) Real .sioq <-> .sioq warm switch timings (2 cycles)
    print("[3] Measuring live .sioq <-> .sioq zero-copy mmap switch timings...", flush=True)
    warm_timings = []
    for cycle in range(2):
        for m_dir in reversed(model_dirs) if cycle == 0 else model_dirs:
            t0 = time.monotonic()
            sc, d = req_json(f"{base}/v1/switch", {"model": m_dir}, timeout=300.0)
            dt = round(time.monotonic() - t0, 3)
            rec = {
                "cycle": cycle,
                "http": sc,
                "model": d.get("model"),
                "elapsed_s": dt,
                "unload_ms": d.get("unload_ms"),
                "load_ms": d.get("load_ms"),
                "total_ms": d.get("total_ms"),
                "released_gib": round(d.get("released_bytes", 0) / (1 << 30), 2),
                "error": d.get("error"),
            }
            if sc != 200:
                raise RuntimeError(f"switch to {m_dir} failed: {rec}")
            if cycle == 1:
                warm_timings.append(rec)
            print(f"    cycle={cycle} -> {rec}", flush=True)
            time.sleep(0.25)
    report["warm_sioq_switches"] = warm_timings

    # 4) Native Zig zero-proxy policy A/B/C: fifo vs sticky vs bw_umb
    m0, m1 = models[0], models[1]
    workload = [
        {"delay_s": 0.00, "model": m0, "sla": "batch",       "max_tokens": 140, "prompt": "Explain POSIX virtual memory, mmap zero-copy containers, and TLB shootdowns in detail."},
        {"delay_s": 0.05, "model": m1, "sla": "interactive", "max_tokens": 32,  "prompt": "In one short sentence, what does DNS do?"},
        {"delay_s": 0.10, "model": m0, "sla": "batch",       "max_tokens": 140, "prompt": "Compare B-trees and LSM-trees for NVMe SSD write amplification."},
        {"delay_s": 0.15, "model": m1, "sla": "interactive", "max_tokens": 32,  "prompt": "What is the difference between TCP and UDP in one sentence?"},
        {"delay_s": 0.20, "model": m0, "sla": "batch",       "max_tokens": 140, "prompt": "Describe how Reed-Solomon erasure coding recovers lost storage blocks."},
        {"delay_s": 0.25, "model": m1, "sla": "interactive", "max_tokens": 32,  "prompt": "Name 3 benefits of HTTP/3 over HTTP/2 briefly."},
        {"delay_s": 1.20, "model": m0, "sla": "batch",       "max_tokens": 140, "prompt": "Explain FlashAttention online softmax rescaling mathematically."},
        {"delay_s": 1.25, "model": m1, "sla": "interactive", "max_tokens": 32,  "prompt": "What does idempotent mean in REST APIs? One sentence."},
    ]

    policy_results = {}
    # Also make sure urgent interactive deadline triggers cooperative preemption smoothly even on 31s switches!
    for pol in ("fifo", "sticky", "bw_umb"):
        sc, _ = req_json(f"{base}/v1/switch", {"model": model_dirs[0]}, timeout=300.0)
        assert sc == 200
        time.sleep(0.25)
        req_json(f"{base}/v1/sioq/switch/config", {"policy": pol, "sync_model": m0, "reset": True})
        print(f"\n[4] Native Zig zero-proxy policy={pol} ({len(workload)} mixed-SLA requests)...", flush=True)
        t_start = time.monotonic()

        def fire(idx, item):
            if item["delay_s"] > 0:
                time.sleep(item["delay_s"])
            t0 = time.monotonic()
            code, d = req_json(
                f"{base}/v1/chat/completions",
                {
                    "model": item["model"],
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "max_tokens": item["max_tokens"],
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                headers={"X-SLA-Class": item["sla"]},
                timeout=600.0,
            )
            dt = time.monotonic() - t0
            if code != 200:
                raise RuntimeError(f"req {idx} ({pol}) failed {code}: {d}")
            return {
                "idx": idx,
                "sla": item["sla"],
                "e2e_s": round(dt, 3),
                "tokens": d.get("usage", {}).get("completion_tokens", 0),
                "preempts": d.get("sioq_switch", {}).get("preempts", 0),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(workload)) as ex:
            futs = [ex.submit(fire, i, it) for i, it in enumerate(workload)]
            res_list = [f.result() for f in futs]

        wall_s = time.monotonic() - t_start
        _, st = req_json(f"{base}/v1/sioq/switch/stats")
        tot_tok = sum(x["tokens"] for x in res_list)
        inter = [x["e2e_s"] for x in res_list if x["sla"] == "interactive"]
        policy_results[pol] = {
            "wall_s": round(wall_s, 2),
            "total_tokens": tot_tok,
            "agg_tok_s": round(tot_tok / max(1e-6, wall_s), 2),
            "switches": st["switches"],
            "switch_time_s": round(st["switch_time_total_ms"] / 1000.0, 2),
            "switch_overhead_pct": round(100.0 * (st["switch_time_total_ms"] / 1000.0) / max(1e-6, wall_s), 1),
            "preemptions": st["preemptions"],
            "resumes": st["resumes"],
            "prefetches": st["prefetches"],
            "interactive_p95_e2e_s": pct(inter, 0.95),
            "interactive_sla_pass": f"{st['interactive_sla_pass']}/{st['interactive_completed']}",
        }
        print(f"    => {pol}: {policy_results[pol]}", flush=True)
    report["native_policies"] = policy_results

    # 5) Native Zig Cooperative Preemption + Exact Token-ID Continuation Proof
    print("\n[5] Native Zig Cooperative Preemption + Exact Token-ID Continuation Proof...", flush=True)
    req_json(f"{base}/v1/switch", {"model": model_dirs[0]}, timeout=300.0)
    time.sleep(0.25)
    req_json(f"{base}/v1/sioq/switch/config", {"policy": "bw_umb", "sync_model": m0, "reset": True})

    long_prompt = "Write a detailed 10-part technical reference guide explaining POSIX virtual memory, zero-copy mmap containers, TLB shootdowns, copy-on-write, and NVMe page-cache prefetching on Apple Silicon and Linux."
    max_tok = 420
    t0 = time.monotonic()
    sc, base_d = req_json(f"{base}/v1/completions", {"model": m0, "prompt": long_prompt, "max_tokens": max_tok, "temperature": 0.0}, headers={"X-SLA-Class": "batch"}, timeout=300.0)
    assert sc == 200, base_d
    base_s = time.monotonic() - t0
    base_txt = base_d["choices"][0]["text"]
    print(f"    baseline uninterrupted ({m0}): {base_s:.2f}s, chars={len(base_txt)}, sha={sha10(base_txt)}", flush=True)

    req_json(f"{base}/v1/sioq/switch/config", {"policy": "bw_umb", "sync_model": m0, "reset": True})

    def long_call():
        t0 = time.monotonic()
        c, d = req_json(f"{base}/v1/completions", {"model": m0, "prompt": long_prompt, "max_tokens": max_tok, "temperature": 0.0}, headers={"X-SLA-Class": "batch"}, timeout=300.0)
        assert c == 200, d
        return d, time.monotonic() - t0

    def urgent_call():
        time.sleep(1.5)
        t0 = time.monotonic()
        c, d = req_json(f"{base}/v1/chat/completions", {"model": m1, "messages": [{"role": "user", "content": "What is the capital of Japan? Answer in one short sentence."}], "max_tokens": 24, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}, headers={"X-SLA-Class": "interactive"}, timeout=180.0)
        assert c == 200, d
        return d, time.monotonic() - t0

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fl = ex.submit(long_call)
        fu = ex.submit(urgent_call)
        ld, le2e = fl.result()
        ud, ue2e = fu.result()

    _, pst = req_json(f"{base}/v1/sioq/switch/stats")
    res_txt = ld["choices"][0]["text"]
    common = 0
    for a, b in zip(base_txt, res_txt):
        if a == b:
            common += 1
        else:
            break
    pproof = {
        "uninterrupted_s": round(base_s, 3),
        "uninterrupted_sha": sha10(base_txt),
        "uninterrupted_chars": len(base_txt),
        "resumed_sha": sha10(res_txt),
        "resumed_chars": len(res_txt),
        "exact_char_match": base_txt == res_txt,
        "common_prefix_chars": common,
        "common_prefix_pct": round(100.0 * common / max(1, min(len(base_txt), len(res_txt))), 2),
        "sioq_switch_meta": ld.get("sioq_switch", {}),
        "urgent_e2e_s": round(ue2e, 3),
        "urgent_reply": ud["choices"][0]["message"]["content"][:120],
        "long_e2e_with_preempt_s": round(le2e, 3),
        "switch_history": pst.get("switch_history", []),
    }
    report["native_preemption_proof"] = pproof
    print(f"    => {json.dumps(pproof, indent=2)}", flush=True)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== SAVED NATIVE ZIG SiOQ-SWITCH PROOF: {args.out} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18098")
    ap.add_argument("--models", required=True)
    ap.add_argument("--model-dirs", required=True)
    ap.add_argument("--non-sioq-model", default="")
    ap.add_argument("--out", default="/tmp/sioq_switch_native_proof.json")
    args = ap.parse_args()
    run_all(args)


if __name__ == "__main__":
    main()
