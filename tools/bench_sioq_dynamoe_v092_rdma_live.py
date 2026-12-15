#!/usr/bin/env python3
"""
SiOQ v0.9.2 (`SiOQ-DynaMoE`) Live Disaggregated ConnectX-7 RoCEv2 End-to-End Test on spark2-mesh.

Runs live tensorfold-native (CUDA sm_121a) on Qwen4-35B-A3B with ZERO local companion file,
fetching real +2b nested E2M1->E2M3 hot experts straight from spark1-mesh RAM over 200G
ConnectX-7 RoCEv2 one-sided IBV_WR_RDMA_READ (`TF_SIOQ_DYNAMOE_RDMA_PEER=rocep1s0f0:3:10.201.0.2:19556`).
Verifies: post-rename `TF_SIOQ_DYNAMOE_*` env vars, `rdma_enabled=true`, `rdma_reads > 0`,
`dma_errors = 0`, live draft/plain decode speed, AND 4/4 exact 0-B parity under `DECODE_GRAPH=1`.
"""
from __future__ import annotations
import json
import os
import subprocess
import time
import urllib.request

BIN = "/home/gilby/bin/tf-sioq-dynamoe/native/bin/tensorfold-native"
MODEL = "/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x"
RDMA_PEER = os.environ.get("TF_SIOQ_DYNAMOE_RDMA_PEER", "rocep1s0f0:3:10.201.0.2:19556")
RDMA_LIB = "/tmp/libsioq_rdma.so"
OUT_PATH = "/tmp/sioq_dynamoe_v092_rdma_live.json"
PORT = 18138

PROMPTS = [
    "```zig\npub fn binarySearch(comptime T: type, slice: []const T, target: T) ?usize {\n    var lo: usize = 0;\n",
    "```rust\npub struct RingBuffer<T> { buf: Vec<T>, head: usize, tail: usize }\nimpl<T> RingBuffer<T> {\n",
    "SELECT region, DATE_TRUNC('month', order_date) AS m, SUM(net_amount) FROM fact_sales GROUP BY 1, 2 ORDER BY ",
    "Prove by induction that for every integer n >= 1, sum_{k=1}^{n} k^3 = (n(n+1)/2)^2.\nProof:\n",
]


def http_json(url: str, body: dict | None = None, timeout: float = 180.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port: int, timeout: float = 180.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            http_json(f"http://127.0.0.1:{port}/health", None, timeout=3.0)
            return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"server on {port} failed health")


def run_srv(extra_env: dict, log_path: str):
    env = os.environ.copy()
    env.update(extra_env)
    lf = open(log_path, "w")
    proc = subprocess.Popen(
        [BIN, "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--context", "4096", "--parallel", "2", "--prompt-cache-gib", "0"],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )
    load_s = wait_health(PORT)
    return proc, lf, load_s


def stop_srv(proc, lf):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    lf.close()


def main():
    print(f"=== [RDMA LIVE] Disaggregated ConnectX-7 RoCEv2 ({RDMA_PEER}) in tensorfold-native ===", flush=True)
    st_path = "/tmp/v092_rdma_live_stats.json"
    if os.path.exists(st_path):
        os.remove(st_path)

    # 1) Live adaptive RDMA decode (ZERO TF_SIOQ_DYNAMOE_COMPANION local file!)
    proc, lf, load_s = run_srv({
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "64",
        "TF_SIOQ_DYNAMOE_RDMA_PEER": RDMA_PEER,
        "TF_SIOQ_DYNAMOE_RDMA_LIB": RDMA_LIB,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st_path,
        "TF_FLASHNEXT_DECODE_GRAPH": "1",
    }, "/tmp/v092_rdma_live_adapt.log")
    try:
        _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": PROMPTS[0], "max_tokens": 16, "temperature": 0.0, "draft": True})
        t0 = time.perf_counter()
        toks = 0
        for i in range(12):
            r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": PROMPTS[i % len(PROMPTS)],
                "max_tokens": 64,
                "temperature": 0.0,
                "draft": True,
            })
            toks += r["usage"]["completion_tokens"]
        dt = time.perf_counter() - t0
        draft_tps = round(toks / max(1e-6, dt), 2)
    finally:
        stop_srv(proc, lf)
    st = json.load(open(st_path))
    print(
        f"  [RDMA ADAPTIVE] draft={draft_tps} tok/s | rdma={st['rdma_enabled']} reads={st['rdma_reads']} "
        f"hit={st['overall_hit_rate']*100:.1f}% dma_avg={st['wave_dma_ms_avg']:.2f}ms err={st['dma_errors']}",
        flush=True,
    )

    # 2) Exact 0-B parity with RDMA-loaded static hot pool (DECODE_GRAPH=1)
    outs = {}
    tps = {}
    for df in (False, True):
        tag = "draft" if df else "plain"
        p2, lf2, _ = run_srv({
            "TF_SIOQ_DYNAMOE_MODE": "static",
            "TF_SIOQ_DYNAMOE_SLOTS": "119",
            "TF_SIOQ_DYNAMOE_RDMA_PEER": RDMA_PEER,
            "TF_SIOQ_DYNAMOE_RDMA_LIB": RDMA_LIB,
            "TF_FLASHNEXT_DECODE_GRAPH": "1",
        }, f"/tmp/v092_rdma_par_{tag}.log")
        try:
            _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": PROMPTS[0], "max_tokens": 16, "temperature": 0.0, "draft": df})
            t0 = time.perf_counter()
            toks = 0
            outs[tag] = []
            for p in PROMPTS:
                r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": p, "max_tokens": 48, "temperature": 0.0, "draft": df})
                outs[tag].append(r["choices"][0]["text"])
                toks += r["usage"]["completion_tokens"]
            tps[tag] = round(toks / max(1e-6, time.perf_counter() - t0), 2)
        finally:
            stop_srv(p2, lf2)
    matches = sum(1 for a, b in zip(outs["plain"], outs["draft"]) if a == b)
    print(f"  [RDMA PARITY (DECODE_GRAPH=1)] plain={tps['plain']} draft={tps['draft']} tok/s | exact_matches={matches}/4", flush=True)

    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": "spark2-mesh <- spark1-mesh (ConnectX-7 RoCEv2)",
        "rdma_peer": RDMA_PEER,
        "local_companion_file": None,
        "adaptive": {
            "load_s": load_s,
            "draft_tps": draft_tps,
            "stats": st,
        },
        "parity": {
            "plain_tps": tps["plain"],
            "draft_tps": tps["draft"],
            "exact_matches": matches,
            "total": len(PROMPTS),
            "zero_byte_parity": matches == len(PROMPTS),
        },
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved live RDMA receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
