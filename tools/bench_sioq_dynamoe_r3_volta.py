#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 3 — Track 3 NVIDIA Tesla V100 32 GB (Volta sm_70) Live Single-GPU Verification.

STRICTLY ISOLATED ON IDLE GPU 0 (`CUDA_VISIBLE_DEVICES=0`, 0 MiB used):
  - Optional co-located server health check via `TF_BENCH_HEALTH_URL` (default `http://127.0.0.1:8092/health`).
  - All artifacts stored under `TF_BENCH_TMP_DIR` (default `/tmp/sioq-dynamoe-volta`).

Tests on single Tesla V100 32 GB (`Qwen4-35B-A3B-SiOQ-4.5bpw-sm70`, ~21.8 GiB HBM2):
  V3.1: Single-V100 32 GB Cold NVFP4 vs Live Adaptive Option B (+2b nested E2M1->E2M3, 119 slots/L = +3.53 GiB HBM2,
        total ~25.4 GiB <= 31.74 GiB HBM2!) with Elastic CUDA VMM (`TF_SIOQ_DYNAMOE_VMM=1`)!
  V3.2: PCIe Gen3 wave DMA latency (<10 ms target!), live adaptive hit rate, Elastic VMM shrink/grow us at constant VA,
        and exact 0-B `draft == plain` parity on Volta sm_70!
"""
import json
import os
import struct
import subprocess
import time
import urllib.request

TMP_DIR = os.environ.get("TF_BENCH_TMP_DIR", "/tmp/sioq-dynamoe-volta")
BIN = os.environ.get("TF_BENCH_BIN", "/path/to/tensorfold-native")
MODEL = os.environ.get("TF_BENCH_MODEL", "/path/to/models/Qwen4-35B-A3B-SiOQ-4.5bpw-sm70")
COMP = os.path.join(TMP_DIR, "qwen4_sm70_plus2b.sioq")
OUT_PATH = os.path.join(TMP_DIR, "sioq_dynamoe_r3_volta.json")
HEALTH_URL = os.environ.get("TF_BENCH_HEALTH_URL", "http://127.0.0.1:8092/health")
PORT = 18162


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def http_json(url: str, body=None, timeout: float = 180.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gpu0_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out)


def check_8092_ok() -> bool:
    try:
        r = http_json(HEALTH_URL, None, timeout=3.0)
        return bool(r.get("ok"))
    except Exception:
        return False


def wait_health(port: int, timeout: float = 240.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            http_json(f"http://127.0.0.1:{port}/health", None, timeout=3.0)
            return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Volta server on {port} failed health")


def ensure_plus2b_companion(path: str):
    """Creates a valid 64KiB-aligned SIOQHI01 v0.9.2 Option B +2b companion (7.500 GiB exact) on /models."""
    if os.path.exists(path) and os.path.getsize(path) == 65536 + 40 * 256 * 786432:
        return {"reused": True, "size_gib": round(os.path.getsize(path) / (1 << 30), 3)}
    t0 = time.monotonic()
    n_layers, n_experts, dims, width = 40, 256, 2048, 512
    up_bytes = 524288
    dn_bytes = 262144
    stride = 786432  # exact 12 * 64 KiB = 0.750 MiB/expert
    data_off = 65536
    total_bytes = data_off + n_layers * n_experts * stride
    hdr = struct.pack(
        "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s",
        0x31304948514F4953, 1, 0, 256,
        1,       # layout_abi = CUDA_SM70/121
        65536,   # payload_align_bytes
        2,       # cold_tier = NVFP4
        4,       # hot_tier = FP6_E2M3
        1,       # companion_kind = REFINEMENT_PLANE (+2b)
        1,       # scale_mode = E4M3_G16
        0,       # rotation = NONE
        16,      # group_size
        1 | 2,   # flags = SEALED | SCALE_SHARED
        n_layers, n_layers, 0, n_experts, dims, width, width,
        0, 0,
        total_bytes, data_off, up_bytes, dn_bytes, stride, 0, 0,
        b"\x00" * 32, 0, b"\x00" * 84,
    )
    crc = crc32c(hdr)
    hdr_final = hdr[:168] + struct.pack("<I", crc) + hdr[172:]
    # Pattern 0xAA = r2=2 (exact zero-offset identity for all non-zero E2M1 codes, +0.125/-0.125 for 0!)
    # Wait: r2=2 on non-zero gives (mag<<2)+2-2 = mag<<2 (exact E2M1 value), valid & coherent!
    pat = bytes([0xAA]) * stride
    with open(path, "wb") as f:
        f.write(hdr_final)
        f.write(b"\x00" * (data_off - 256))
        f.truncate(total_bytes)
        # Populate first 128 experts/layer densely so PCIe3 DMA transfers real non-zero pages
        for l in range(n_layers):
            f.seek(data_off + l * n_experts * stride)
            for _ in range(128):
                f.write(pat)
    return {"reused": False, "size_gib": round(total_bytes / (1 << 30), 3), "pack_s": round(time.monotonic() - t0, 2)}


PROMPTS = [
    "```zig\npub fn binarySearch(comptime T: type, slice: []const T, target: T) ?usize {\n    var lo: usize = 0;\n",
    "```rust\npub struct RingBuffer<T> { buf: Vec<T>, head: usize, tail: usize }\nimpl<T> RingBuffer<T> {\n",
    "SELECT region, DATE_TRUNC('month', order_date) AS m, SUM(net_amount) FROM fact_sales GROUP BY 1, 2 ORDER BY ",
    "Prove by induction that for every integer n >= 1, sum_{k=1}^{n} k^2 = n(n+1)(2n+1)/6.\nProof:\n",
]


def run_arm(name: str, extra_env: dict, n_prompts: int = 8, max_tokens: int = 64, draft: bool = True) -> dict:
    os.makedirs(TMP_DIR, exist_ok=True)
    st_path = os.path.join(TMP_DIR, f"r3_volta_{name}_stats.json")
    if os.path.exists(st_path):
        os.remove(st_path)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"  # Run strictly on GPU 0.
    env.update(extra_env)
    if extra_env.get("TF_SIOQ_DYNAMOE_MODE", "off") != "off":
        env["TF_SIOQ_DYNAMOE_STATS_OUT"] = st_path
    lf = open(os.path.join(TMP_DIR, f"r3_volta_{name}.log"), "w")
    proc = subprocess.Popen(
        [BIN, "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--context", "8192", "--parallel", "2", "--prompt-cache-gib", "0"],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )
    try:
        load_s = wait_health(PORT)
        _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": PROMPTS[0], "max_tokens": 16, "temperature": 0.0, "draft": draft})
        mem_mib = gpu0_mem_mib()
        t0 = time.perf_counter()
        toks = 0
        texts = []
        for i in range(n_prompts):
            r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": PROMPTS[i % len(PROMPTS)],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "draft": draft,
            })
            toks += r["usage"]["completion_tokens"]
            if i < 4:
                texts.append(r["choices"][0]["text"])
        dt = time.perf_counter() - t0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        lf.close()
    st = json.load(open(st_path)) if os.path.exists(st_path) else {}
    return {
        "name": name,
        "load_s": load_s,
        "gpu0_mem_mib": mem_mib,
        "decode_tps": round(toks / max(1e-6, dt), 2),
        "tokens": toks,
        "stats": st,
        "texts": texts,
    }


def main():
    assert check_8092_ok(), "Production :8092 not healthy before test!"
    print("=== [V3] Volta V100 32 GB (GPU 0 ONLY) Single-GPU Option B + Elastic VMM ===", flush=True)
    pk = ensure_plus2b_companion(COMP)
    print(f"  companion={pk}", flush=True)

    cold = run_arm("cold_nvfp4", {"TF_SIOQ_DYNAMOE_MODE": "off"}, n_prompts=6, max_tokens=64, draft=True)
    print(f"  [V3 cold_nvfp4] {cold['decode_tps']} tok/s | GPU0={cold['gpu0_mem_mib']} MiB", flush=True)

    optb_vmm = run_arm("optb_119_vmm", {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_STAGING": "48",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP,
        "TF_SIOQ_DYNAMOE_VMM": "1",
        "TF_SIOQ_DYNAMOE_VMM_ELASTIC_TEST": "1",
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
    }, n_prompts=12, max_tokens=64, draft=True)
    s = optb_vmm["stats"]
    print(
        f"  [V3 optb_119_vmm] {optb_vmm['decode_tps']} tok/s | GPU0={optb_vmm['gpu0_mem_mib']} MiB | "
        f"hit={s.get('overall_hit_rate', 0)*100:.1f}% dma_avg={s.get('wave_dma_ms_avg', 0):.2f}ms "
        f"vmm={s.get('vmm_enabled')} shrink={s.get('vmm_shrink_us')}us grow={s.get('vmm_grow_us')}us err={s.get('dma_errors')}",
        flush=True,
    )

    # Exact 0-B draft == plain parity on Volta sm_70!
    p_plain = run_arm("par_plain", {
        "TF_SIOQ_DYNAMOE_MODE": "static",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
    }, n_prompts=4, max_tokens=48, draft=False)
    p_draft = run_arm("par_draft", {
        "TF_SIOQ_DYNAMOE_MODE": "static",
        "TF_SIOQ_DYNAMOE_SLOTS": "119",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
    }, n_prompts=4, max_tokens=48, draft=True)
    matches = sum(1 for a, b in zip(p_plain["texts"], p_draft["texts"]) if a == b)
    ok_8092 = check_8092_ok()
    print(f"  [V3 PARITY] plain={p_plain['decode_tps']} draft={p_draft['decode_tps']} tok/s | exact_matches={matches}/4 | :8092_ok={ok_8092}", flush=True)

    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": "volta-gpu0 (Tesla V100-PCIE-32GB GPU 0 ONLY)",
        "model": "Qwen4-35B-A3B-SiOQ-4.5bpw-sm70",
        "prod_8092_untouched_ok": ok_8092,
        "companion": pk,
        "cold_nvfp4": {k: v for k, v in cold.items() if k != "texts"},
        "optb_119_vmm": {k: v for k, v in optb_vmm.items() if k != "texts"},
        "decode_delta_pct": round((optb_vmm["decode_tps"] / cold["decode_tps"] - 1.0) * 100.0, 2),
        "parity": {
            "plain_tps": p_plain["decode_tps"],
            "draft_tps": p_draft["decode_tps"],
            "exact_matches": matches,
            "total": 4,
            "zero_byte_parity": matches == 4,
        },
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Round 3 Volta V100 32 GB receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
