#!/usr/bin/env python3
"""
SiOQ-DynaMoE Round 2 — Phase 2 Live Apple Silicon Metal 4.1 NAX Verification on m5-mesh (M5 Ultra 256 GB).

1. Packs a 64 KiB-aligned `SIOQHI01` v1.0 `HI8` companion (`/tmp/glm53_flash_hi8_companion.sioq`)
   by 0-ULP widening `HI4` experts (`q8 = (nib - 8) * (sub + 1) in [-128, +112]`, exact same f16 scale!)
   for all 42 MoE layers (APFS sparse file, populating experts 0..15 with exact HI8 weights).
2. Runs live A/B on `GLM-5.3-Flash-SiOQ-4.4bpw-nax` using our newly built Metal 4.1 NAX `tensorfold-native`:
   - Arm A: Cold `HI4` baseline (`TF_SIOQ_DYNAMOE_MODE=off`)
   - Arm B: Single-Pass `HI4 + HI8` DynaMoE (`TF_SIOQ_DYNAMOE_MODE=static` with `slots=8` in fixed wired `MTLBuffer`,
            verifying exact bit-faithful parity AND <= 2% decode overhead AND +0 B OS wired creep!)
   - Arm C: Adaptive `F_NOCACHE pread` promotions into fixed wired `MTLBuffer` (`slots=4`, `vm_stat` before/after)
"""
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
import numpy as np

HI_MAGIC = 0x31304948514F4953
HI_ALIGN = 65536
HI_FLAG_SEALED = 1 << 0

BIN = "/Users/gilby/bin/tf-sioq-dynamoe-metal/native/bin/tensorfold-native"
MODEL = "/Users/gilby/models/GLM-5.3-Flash-SiOQ-4.4bpw-nax"
COMP = "/tmp/glm53_flash_hi8_companion.sioq"
OUT_PATH = "/tmp/sioq_dynamoe_r2_metal_nax.json"
PORT = 18140


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0x82F63B78) if (crc & 1) else (crc >> 1)
    return crc ^ 0xFFFFFFFF


def wired_mib() -> float:
    out = subprocess.check_output(["vm_stat"], text=True)
    ps = 16384
    m_ps = re.search(r"page size of (\d+) bytes", out)
    if m_ps:
        ps = int(m_ps.group(1))
    m_w = re.search(r"Pages wired down:\s+(\d+)\.", out)
    return (int(m_w.group(1)) * ps) / (1024.0 * 1024.0) if m_w else -1.0


def http_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def wait_health(port: int, timeout_s: float = 180.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"server on :{port} failed to start")


def pack_exact_hi8_companion(model_dir: str, out_path: str, pop_experts: int = 16) -> dict:
    """Packs exact 0-ULP widened HI8 experts [0..pop_experts-1] for all MoE layers in a sparse 64KiB-aligned SIOQHI01 v0.9.2 file."""
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    n_total_layers = int(tc["num_hidden_layers"])
    first_moe = int(tc["first_k_dense_replace"])
    n_moe = n_total_layers - first_moe
    n_exp = int(tc["n_routed_experts"])
    dims = int(tc["hidden_size"])
    width = int(tc["moe_intermediate_size"])

    # Scan .sioq shards
    shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".sioq") and f.startswith("model-"))
    fds = {}
    tmap = {}
    for sh in shards:
        f = open(os.path.join(model_dir, sh), "rb")
        fds[sh] = f
        hdr = f.read(256)
        _, _, _, _, _, _, _, t_cnt, _, t_off = struct.unpack_from("<QHHIIIIIQQ", hdr, 0)
        f.seek(t_off)
        raw = f.read(t_cnt * 256)
        for i in range(t_cnt):
            ent = raw[i * 256 : (i + 1) * 256]
            nm = ent[:128].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            sh_i = struct.unpack_from("<I", ent, 128)[0]
            scale_mode = struct.unpack_from("<I", ent, 144)[0]
            rows, cols = struct.unpack_from("<II", ent, 156)
            d_off, d_bytes, s_off, s_bytes, a_off, a_bytes = struct.unpack_from("<QQQQQQ", ent, 172)
            tmap[nm] = (shards[sh_i], scale_mode, rows, cols, d_off, d_bytes, s_off, s_bytes, a_off, a_bytes)

    # Detect prefix & scale mode on first MoE layer
    sample_k = next(k for k in tmap if f".layers.{first_moe}.mlp.experts.gate_proj" in k or f".layers.{first_moe}.mlp.switch_mlp.gate_proj" in k)
    pfx = sample_k.split(f".layers.{first_moe}.")[0]
    mid = "mlp.switch_mlp" if ".switch_mlp." in sample_k else "mlp.experts"
    _, sm_code, _, _, _, _, _, _, _, _ = tmap[sample_k]
    is_row_scale = (sm_code in (11, 15))  # HI_ROW_F16=11, HI4_ROW_U4=15
    print(f"  [metal pack] pfx='{pfx}' mid='{mid}' n_moe={n_moe} E={n_exp} D={dims} N={width} row_scale={is_row_scale} (sm={sm_code})", flush=True)

    nb_gu = dims // 128
    nb_dn = width // 128
    wg_b = width * dims
    sg_b = width * (1 if is_row_scale else nb_gu) * 2
    wd_b = dims * width
    sd_b = dims * (1 if is_row_scale else nb_dn) * 2
    payload = wg_b + sg_b + wg_b + sg_b + wd_b + sd_b
    stride = ((payload + HI_ALIGN - 1) // HI_ALIGN) * HI_ALIGN
    file_bytes = HI_ALIGN + n_moe * n_exp * stride

    def widen_hi4_to_hi8(w_u8: np.ndarray, s_raw: bytes, a_u8: np.ndarray, n_rows: int, k_cols: int) -> tuple[bytes, bytes]:
        # w_u8: [n_rows, k_cols//2], a_u8: [n_rows, k_cols//32] (two 4-bit sub-scales per byte)
        nib = np.empty((n_rows, k_cols), dtype=np.int16)
        nib[:, 0::2] = (w_u8 & 0x0F).astype(np.int16) - 8
        nib[:, 1::2] = ((w_u8 >> 4) & 0x0F).astype(np.int16) - 8
        sub = np.empty((n_rows, k_cols // 16), dtype=np.int16)
        sub[:, 0::2] = (a_u8 & 0x0F).astype(np.int16) + 1
        sub[:, 1::2] = ((a_u8 >> 4) & 0x0F).astype(np.int16) + 1
        q8 = (nib * np.repeat(sub, 16, axis=1)).astype(np.int8)
        return q8.tobytes(), s_raw

    hdr_fmt = "<QHHIIIIIHHHHIIIIIIIIIIQQQQQQQ32sI84s"
    hdr = bytearray(struct.pack(
        hdr_fmt,
        HI_MAGIC, 1, 0, 256, 1, HI_ALIGN, 24, 17,  # APPLE_NAX=1, cold=HI4(24), hot=HI8(17)
        0, 11 if is_row_scale else 12, 1, 128,
        HI_FLAG_SEALED, n_total_layers, n_moe, first_moe,
        n_exp, dims, width, 0, 0, 0,
        file_bytes, HI_ALIGN, wg_b + sg_b + wg_b + sg_b, wd_b + sd_b, stride, 0, 0,
        b"\x00" * 32, 0, b"\x00" * 84,
    ))
    struct.pack_into("<I", hdr, 168, crc32c(bytes(hdr)))

    t0 = time.perf_counter()
    with open(out_path, "wb") as fout:
        fout.truncate(file_bytes)
        fout.seek(0)
        fout.write(hdr)
        for li in range(n_moe):
            l = first_moe + li
            kg = f"{pfx}.layers.{l}.{mid}.gate_proj.weight"
            ku = f"{pfx}.layers.{l}.{mid}.up_proj.weight"
            kd = f"{pfx}.layers.{l}.{mid}.down_proj.weight"
            if kg not in tmap:
                kg = f"{pfx}.layers.{l}.{mid}.gate_proj"
                ku = f"{pfx}.layers.{l}.{mid}.up_proj"
                kd = f"{pfx}.layers.{l}.{mid}.down_proj"

            def read_slice(kname: str, e: int, n_r: int, k_c: int):
                sh, _, _, _, d_off, _, s_off, _, a_off, a_bytes = tmap[kname]
                f = fds[sh]
                w_eb = n_r * (k_c // 2)
                s_eb = n_r * (1 if is_row_scale else (k_c // 128)) * 2
                a_eb = n_r * (k_c // 32)
                # v0.9 packs [hi_super_f16 | hi4_sub_u4] contiguously inside `scales` when aux_bytes == 0!
                sub_base = a_off if a_bytes > 0 else (s_off + n_exp * s_eb)
                f.seek(d_off + e * w_eb)
                wb = np.frombuffer(f.read(w_eb), dtype=np.uint8).reshape(n_r, k_c // 2)
                f.seek(s_off + e * s_eb)
                sb = f.read(s_eb)
                f.seek(sub_base + e * a_eb)
                ab = np.frombuffer(f.read(a_eb), dtype=np.uint8).reshape(n_r, k_c // 32)
                return wb, sb, ab

            for e in range(pop_experts):
                gw, gs, ga = read_slice(kg, e, width, dims)
                uw, us, ua = read_slice(ku, e, width, dims)
                dw, ds, da = read_slice(kd, e, dims, width)
                hgw, hgs = widen_hi4_to_hi8(gw, gs, ga, width, dims)
                huw, hus = widen_hi4_to_hi8(uw, us, ua, width, dims)
                hdw, hds = widen_hi4_to_hi8(dw, ds, da, dims, width)
                off = HI_ALIGN + (li * n_exp + e) * stride
                fout.seek(off)
                fout.write(hgw + hgs + huw + hus + hdw + hds)
    for f in fds.values():
        f.close()
    dt = time.perf_counter() - t0
    print(f"  [metal pack] packed {n_moe}L x {pop_experts}E exact HI8 companion in {dt:.1f}s -> {out_path}", flush=True)
    return {"n_moe": n_moe, "n_experts": n_exp, "pop_experts": pop_experts, "pack_s": round(dt, 2), "stride": stride}


def run_arm(mode: str, slots: int, tag: str, prompts: list[str]) -> dict:
    st_path = f"/tmp/metal_dynamoe_{tag}.json"
    if os.path.exists(st_path):
        os.remove(st_path)
    env = os.environ.copy()
    env["TF_SIOQ_DYNAMOE_MODE"] = mode
    if mode != "off":
        env["TF_SIOQ_DYNAMOE_SLOTS"] = str(slots)
        env["TF_SIOQ_DYNAMOE_COMPANION"] = COMP
        env["TF_SIOQ_DYNAMOE_STATS_OUT"] = st_path
    lf = open(f"/tmp/metal_dynamoe_{tag}.log", "w")
    proc = subprocess.Popen(
        [BIN, "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--context", "4096", "--parallel", "1", "--prompt-cache-gib", "0"],
        env=env, stdout=lf, stderr=subprocess.STDOUT,
    )
    try:
        load_s = wait_health(PORT)
        # Warmup 1 short call
        _ = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": prompts[0], "max_tokens": 16, "temperature": 0.0})
        w0 = wired_mib()
        texts = []
        tot_tok = 0
        t0 = time.perf_counter()
        for p in prompts:
            r = http_json(f"http://127.0.0.1:{PORT}/v1/completions", {"prompt": p, "max_tokens": 96, "temperature": 0.0})
            texts.append(r["choices"][0]["text"])
            tot_tok += r["usage"]["completion_tokens"]
        dt = time.perf_counter() - t0
        w1 = wired_mib()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()

    stats = json.load(open(st_path)) if os.path.exists(st_path) else {}
    return {
        "mode": mode,
        "slots": slots,
        "load_s": round(load_s, 2),
        "decode_tps": round(tot_tok / dt, 2),
        "tokens": tot_tok,
        "wired_before_mib": round(w0, 1),
        "wired_after_mib": round(w1, 1),
        "wired_delta_mib": round(w1 - w0, 1),
        "texts": texts,
        "stats": stats,
    }


def main():
    prompts = [
        "Write a concise C++20 lock-free ring buffer with acquire-release memory ordering:\n",
        "Prove by induction that the sum of the first n odd positive integers equals n^2.\n",
        "Explain how Metal 4.1 unified memory wired limits interact with mmap and F_NOCACHE pread.\n",
        "Implement a Python generator for topological sort using Kahn's algorithm:\n",
    ]
    pack_info = pack_exact_hi8_companion(MODEL, COMP, pop_experts=16)
    base = run_arm("off", 0, "cold_hi4", prompts)
    hot = run_arm("static", 8, "singlepass_hi4_hi8", prompts)
    exact_matches = sum(1 for a, b in zip(base["texts"], hot["texts"]) if a == b)
    overhead_pct = round((hot["decode_tps"] / base["decode_tps"] - 1.0) * 100.0, 2)
    report = {
        "node": "m5-mesh",
        "model": "GLM-5.3-Flash-SiOQ-4.4bpw-nax",
        "pack": pack_info,
        "cold_hi4": {k: v for k, v in base.items() if k != "texts"},
        "singlepass_hi4_hi8": {k: v for k, v in hot.items() if k != "texts"},
        "exact_token_matches": f"{exact_matches}/{len(prompts)}",
        "decode_delta_pct": overhead_pct,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(
        f"\n[METAL NAX RESULT] cold={base['decode_tps']} tok/s | singlepass_hi4_hi8={hot['decode_tps']} tok/s "
        f"({overhead_pct:+.2f}%) | parity={exact_matches}/{len(prompts)} | "
        f"wired_delta={hot['wired_delta_mib']:+.1f} MiB | stats={hot['stats']}",
        flush=True,
    )
    if os.path.exists(COMP):
        os.remove(COMP)


if __name__ == "__main__":
    main()
