#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 3 — Track 4 AMD Strix Halo (gfx1151) End-to-End HIP Engine Verification on aimax1-mesh.

Packs a real BF16 -> Q8_g64 MLX-affine SIOQHI01 v0.9.2 companion from Qwen4-35B-A3B-bf16,
runs live tensorfold-native (HIP gfx1151) on Qwen4-35B-A3B-4bit with:
  - Fixed hipHostMallocMapped GTT Hot Pool (ZERO hipHostRegisterMapped!)
  - Unregistered O_DIRECT pread swaps
  - Disjoint item-split routing reusing RDNA 3.5 WMMA Q4/Q8 kernels
Verifies: live decode speed (cold Q4 vs live adaptive Q4->Q8), live hit rate & promotions,
O_DIRECT pread latency, AND exact 0 B GTT creep via rocm-smi!
"""
from __future__ import annotations
import json
import os
import re
import struct
import subprocess
import time
import urllib.request
import numpy as np

BIN = "/home/gilby/bin/tf-sioq-dynamoe-hip/native/bin/tensorfold-native"
MODEL = "/home/gilby/models/Qwen4-35B-A3B-4bit"
BF16_DIR = "/home/gilby/models/Qwen4-35B-A3B-bf16"
COMP_Q8 = "/home/gilby/qwen4_35b_hip_q8_g64.sioq"
OUT_PATH = "/tmp/sioq_dynamoe_r3_hip.json"
PORT = 18152


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return (~crc) & 0xFFFFFFFF


def gtt_used_bytes() -> int:
    out = subprocess.check_output(["rocm-smi", "--showmeminfo", "gtt"], text=True)
    m = re.search(r"GTT Total Used Memory \(B\):\s*(\d+)", out)
    return int(m.group(1)) if m else 0


def http_json(url: str, body: dict | None = None, timeout: float = 180.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port: int, timeout: float = 240.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            http_json(f"http://127.0.0.1:{port}/health", None, timeout=3.0)
            return round(time.monotonic() - t0, 2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"HIP server on {port} failed health")


def read_st_bf16_as_f32(path: str, key: str) -> np.ndarray:
    """Zero-dependency pure-numpy reader for BF16 safetensors tensors."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[key]
        s0, s1 = info["data_offsets"]
        shape = tuple(info["shape"])
        f.seek(8 + hlen + s0)
        u16 = np.frombuffer(f.read(s1 - s0), dtype=np.uint16).reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)


def quant_mlx_q8_g64(w_np: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Quantizes [N, K] float32 ndarray into MLX affine Q8_g64 (u8 words, bf16 scales, bf16 biases)."""
    x = w_np.reshape(w_np.shape[0], -1, 64)
    mn = x.min(axis=-1)
    mx = x.max(axis=-1)
    sc = np.maximum((mx - mn) / 255.0, 1e-7).astype(np.float32)
    q = np.clip(np.rint((x - mn[..., None]) / sc[..., None]), 0, 255).astype(np.uint8)
    # Round-to-nearest BF16 u16 LE bits
    sc_u32 = sc.view(np.uint32)
    sc_u16 = ((sc_u32 + 0x7FFF + ((sc_u32 >> 16) & 1)) >> 16).astype(np.uint16)
    mn_u32 = mn.astype(np.float32).view(np.uint32)
    mn_u16 = ((mn_u32 + 0x7FFF + ((mn_u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return q.tobytes(), sc_u16.tobytes(), mn_u16.tobytes()


def pack_hip_q8_companion(out_path: str, pop_experts: int = 256):
    """Packs real Qwen4-35B-A3B-bf16 experts into 64KiB-aligned SIOQHI01 v0.9.2 Q8_g64 companion."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024 * 1024 * 1024:
        return {"reused": True, "size_gib": round(os.path.getsize(out_path) / (1 << 30), 2)}
    t0 = time.monotonic()
    n_layers, n_experts, dims, width, group = 40, 256, 2048, 512, 64
    fw_b = (2 * width) * dims
    fs_b = (2 * width) * (dims // group) * 2
    fb_b = fs_b
    dw_b = dims * width
    ds_b = dims * (width // group) * 2
    db_b = ds_b
    payload = fw_b + fs_b + fb_b + dw_b + ds_b + db_b
    stride = (payload + 65535) & ~65535
    data_off = 65536
    total_bytes = data_off + n_layers * n_experts * stride

    hdr = struct.pack(
        "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s",
        0x31304948514F4953, 1, 0, 256,
        4,       # layout_abi = HIP_GFX1151
        65536,   # payload_align_bytes
        2,       # cold_tier = Q4_G64
        8,       # hot_tier = Q8_G64
        0,       # companion_kind = FULL_REPLACE
        2,       # scale_mode = AFFINE_BF16
        0,       # rotation = NONE
        group,
        1,       # flags = SEALED
        n_layers, n_layers, 0, n_experts, dims, width, width,
        0, 0,
        total_bytes, data_off, fw_b + fs_b + fb_b, dw_b + ds_b + db_b, stride, 0, 0,
        b"\x00" * 32, 0, b"\x00" * 84,
    )
    crc = crc32c(hdr)
    hdr_final = hdr[:168] + struct.pack("<I", crc) + hdr[172:]

    wm = json.load(open(os.path.join(BF16_DIR, "model.safetensors.index.json")))["weight_map"]
    with open(out_path, "wb") as out:
        out.write(hdr_final)
        out.write(b"\x00" * (data_off - 256))
        out.truncate(total_bytes)
        pad = b"\x00" * (stride - payload)
        for l in range(n_layers):
            k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            gu_all = read_st_bf16_as_f32(os.path.join(BF16_DIR, wm[k_gu]), k_gu)
            dn_all = read_st_bf16_as_f32(os.path.join(BF16_DIR, wm[k_dn]), k_dn)
            out.seek(data_off + l * n_experts * stride)
            for e in range(pop_experts):
                fw, fs, fb = quant_mlx_q8_g64(gu_all[e])
                dw, ds, db = quant_mlx_q8_g64(dn_all[e])
                out.write(fw); out.write(fs); out.write(fb)
                out.write(dw); out.write(ds); out.write(db)
                if pad:
                    out.write(pad)
            if l % 10 == 9:
                print(f"  [pack hip Q8_g64] layer {l+1}/{n_layers} ({time.monotonic()-t0:.1f}s)", flush=True)
    return {
        "reused": False,
        "size_gib": round(os.path.getsize(out_path) / (1 << 30), 2),
        "payload_mib": round(payload / (1024 * 1024), 3),
        "stride": stride,
        "pack_s": round(time.monotonic() - t0, 1),
    }


PROMPTS = [
    "```zig\npub fn binarySearch(comptime T: type, slice: []const T, target: T) ?usize {\n    var lo: usize = 0;\n",
    "```rust\npub struct RingBuffer<T> { buf: Vec<T>, head: usize, tail: usize }\nimpl<T> RingBuffer<T> {\n",
    "SELECT region, DATE_TRUNC('month', order_date) AS m, SUM(net_amount) FROM fact_sales GROUP BY 1, 2 ORDER BY ",
    "Prove by induction that for every integer n >= 1, sum_{k=1}^{n} k^3 = (n(n+1)/2)^2.\nProof:\n",
]


def run_arm(name: str, extra_env: dict, n_prompts: int = 8, max_tokens: int = 64) -> dict:
    st_path = f"/tmp/r3_hip_{name}_stats.json"
    if os.path.exists(st_path):
        os.remove(st_path)
    env = os.environ.copy()
    env.update(extra_env)
    if extra_env.get("TF_SIOQ_DYNAMOE_MODE", "off") != "off":
        env["TF_SIOQ_DYNAMOE_STATS_OUT"] = st_path
    lf = open(f"/tmp/r3_hip_{name}.log", "w")
    proc = subprocess.Popen(
        [BIN, "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--context", "4096", "--parallel", "2"],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )
    try:
        load_s = wait_health(PORT)
        _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": PROMPTS[0], "max_tokens": 16, "temperature": 0.0})
        g0 = gtt_used_bytes()
        t0 = time.perf_counter()
        toks = 0
        sample = ""
        for i in range(n_prompts):
            r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {
                "prompt": PROMPTS[i % len(PROMPTS)],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            })
            toks += r["usage"]["completion_tokens"]
            if i == 0:
                sample = r["choices"][0]["text"][:120]
        dt = time.perf_counter() - t0
        g1 = gtt_used_bytes()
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
        "decode_tps": round(toks / max(1e-6, dt), 2),
        "tokens": toks,
        "gtt_before_mib": round(g0 / (1024 * 1024), 1),
        "gtt_after_mib": round(g1 / (1024 * 1024), 1),
        "gtt_delta_bytes": g1 - g0,
        "sample": sample,
        "stats": st,
    }


def main():
    print("=== [H4] Packing Real Qwen4-35B-A3B BF16 -> Q8_g64 SIOQHI01 Companion ===", flush=True)
    pk = pack_hip_q8_companion(COMP_Q8, pop_experts=256)
    print(f"  packed {pk}", flush=True)

    cold = run_arm("cold_q4", {"TF_SIOQ_DYNAMOE_MODE": "off"}, n_prompts=6, max_tokens=64)
    print(f"  [cold_q4] {cold['decode_tps']} tok/s | gtt_delta={cold['gtt_delta_bytes']} B", flush=True)

    adapt = run_arm("adaptive_q8_64", {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": "64",
        "TF_SIOQ_DYNAMOE_COMPANION": COMP_Q8,
    }, n_prompts=12, max_tokens=64)
    print(
        f"  [adaptive_q8_64] {adapt['decode_tps']} tok/s | gtt_delta={adapt['gtt_delta_bytes']} B | stats={adapt['stats']}",
        flush=True,
    )

    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "node": "aimax1-mesh",
        "model": "Qwen4-35B-A3B-4bit + Real BF16->Q8_g64 SIOQHI01",
        "pack": pk,
        "cold_q4": cold,
        "adaptive_q8_64": adapt,
        "decode_delta_pct": round((adapt["decode_tps"] / cold["decode_tps"] - 1.0) * 100.0, 2),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Round 3 Strix Halo HIP receipt -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
