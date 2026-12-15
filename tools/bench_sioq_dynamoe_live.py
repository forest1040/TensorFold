#!/usr/bin/env python3
"""
Publication-Grade Live Hardware Proof for Track 2: SiOQ-DynaMoE
(Adaptive Runtime Quantization of MoE Experts in SiOQ).

Runs on NVIDIA DGX Spark GB10 (sm_121a) with Qwen4-35B-A3B (40 layers x 256 experts, top-8):
  - Cold Base:       Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x (NVFP4 4-bit routed experts)
  - Hot Companion:   4 KiB-aligned SIOQHI01 pre-packed FP6_E2M3 companion (23.4 GiB mmap'd)
  - Full Ceiling:    Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x (100% FP6_E2M3 routed experts)

Measures with ZERO approximations and ZERO prompt-cache contamination (--prompt-cache-gib 0):
  1. Exact GPU router Zipfian skew & cross-domain shift (startup warmup excluded)
  2. Exact FULL-VOCABULARY (248,320-dim) FP64 KL divergence & top-1 agreement vs 100% FP6_E2M3 ceiling
     across 48 HELD-OUT real-domain continuation prefixes (12 per domain x 4 domains via /v1/completions,
     zero chat-template boilerplate!):
       - Cold Base (0% hot NVFP4)
       - Static Prose-Calibrated 15% (38/256 hot FP6_E2M3)
       - Live Adaptive 15% SiOQ-DynaMoE (38/256 hot FP6_E2M3 adapting live on disjoint warmup prompts!)
  3. Live domain-shift adaptation curve (prose -> code -> sql_json -> math) + swap latency
  4. Exact 0-B speculative parity (draft=true == draft=false), decode tok/s, & bounded /memory bytes
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import time
import urllib.request
import numpy as np


VOCAB = 248320

# Disjoint warmup prompts used ONLY to let SiOQ-DynaMoE adapt live (never included in held-out KL eval!)
WARMUP_DOMAINS = {
    "prose": [
        "Along the rocky coast of Maine in late October, the foghorn sounded every forty seconds while the harbor master logged incoming timber schooners in his leather-bound ledger and checked the barometer hanging beside the iron stove.",
        "Historians examining medieval Venetian trade archives discovered detailed shipping manifests recording bolts of Damascus silk, barrels of Crete wine, and sacks of pepper bound for northern Alpine passes.",
        "When the conservatory quartet began the adagio movement, sunlight slanted through the tall dusty windows onto polished maple floors while listeners leaned forward in silent concentration.",
        "In the high valleys of the Andes, terraced stone fields built centuries ago still channel glacial meltwater across steep hillsides to irrigate potatoes, quinoa, and hardy alpine herbs.",
    ],
    "code": [
        "```zig\npub fn ringPush(comptime T: type, q: *Ring(T), val: T) bool {\n    const head = q.head.load(.monotonic);\n    const next = (head + 1) & q.mask;\n    if (next == q.tail.load(.acquire)) return false;\n    q.buf[head] = val;\n    q.head.store(next, .release);\n    return true;\n}\npub fn ringPop(comptime T: type, q: *Ring(T)) ?T {\n",
        "```rust\nuse std::sync::atomic::{AtomicUsize, Ordering};\npub struct EpochGuard<'a> { slot: &'a AtomicUsize, epoch: usize }\nimpl<'a> Drop for EpochGuard<'a> { fn drop(&mut self) { self.slot.store(0, Ordering::Release); } }\npub fn enter_epoch(slots: &[AtomicUsize], global: &AtomicUsize, tid: usize) -> EpochGuard<'_> {\n",
        "```cpp\ntemplate <int BM, int BN, int BK>\n__global__ void gemm_nvfp4_kernel(const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int M, int N, int K) {\n    extern __shared__ uint4 smem[];\n    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n    float acc[4] = {0.f, 0.f, 0.f, 0.f};\n",
        "```c\nstatic inline uint32_t crc32c_hw(uint32_t crc, const uint8_t* p, size_t n) {\n    while (n >= 8) { crc = __builtin_arm_crc32cd(crc, *(const uint64_t*)p); p += 8; n -= 8; }\n    if (n >= 4) { crc = __builtin_arm_crc32cw(crc, *(const uint32_t*)p); p += 4; n -= 4; }\n",
    ],
    "sql_json": [
        "SELECT tenant_id, customer_id, created_at,\n       SUM(amount_cents) OVER (\n           PARTITION BY tenant_id, customer_id\n           ORDER BY created_at\n           ROWS BETWEEN 6 PRECEDING AND CURRENT ROW\n       ) AS rolling_7d_cents\nFROM orders\nWHERE status = 'settled'\n  AND ",
        "{\"apiVersion\": \"admission.k8s.io/v1\", \"kind\": \"ValidatingWebhookConfiguration\", \"metadata\": {\"name\": \"enforce-nonroot\"}, \"webhooks\": [{\"name\": \"pods.policy.local\", \"rules\": [{\"operations\": [\"CREATE\", \"UPDATE\"], \"apiGroups\": [\"\"], \"resources\": [\"pods\"]}], \"clientConfig\": {\"service\": {",
        "WITH span_stats AS (\n    SELECT service,\n           toStartOfFiveMinute(ts) AS bucket,\n           quantileExact(0.50)(duration_us) AS p50_us,\n           quantileExact(0.95)(duration_us) AS p95_us,\n           quantileExact(0.99)(duration_us) AS p99_us\n    FROM telemetry_spans\n    WHERE ",
        "{\"tool_call\": {\"name\": \"shard_rebalance\", \"arguments\": {\"cluster\": \"eu-west-1\", \"tables\": [{\"name\": \"events\", \"partitions\": 64, \"compression\": \"zstd\"}], \"rollback_policy\": {\"max_lag_ms\": 250, \"dry_run\": false, \"alert_channels\": [",
    ],
    "math": [
        "Theorem 1 (Courant-Fischer Min-Max Principle). Let A in R^{n x n} be symmetric positive definite with eigenvalues lambda_1 >= lambda_2 >= ... >= lambda_n > 0. Then for every k in {1, ..., n},\n  lambda_k = max_{dim(S)=k} min_{x in S, ||x||_2=1} x^T A x.\nProof. Let v_1, ..., v_n be an orthonormal eigenbasis of A with A v_i = lambda_i v_i. Given any k-dimensional subspace S, ",
        "Proposition 2 (Sub-Gaussian Chernoff Bound). Let X_1, ..., X_n be independent zero-mean sub-Gaussian random variables with variance proxy sigma^2, meaning E[exp(s X_i)] <= exp(s^2 sigma^2 / 2) for all s in R. By Markov's inequality for any s > 0 and t > 0,\n  P((1/n) sum_{i=1}^n X_i >= t) <= exp(-s n t) prod_{i=1}^n E[exp(s X_i)] <= ",
        "Lemma 3 (Conjugate Gradient Convergence). Let x_k be the k-th iterate of the conjugate gradient method on A x = b where A is SPD with condition number kappa = lambda_1 / lambda_n. Using the optimality over degree-k polynomials p_k with p_k(0) = 1 and shifted Chebyshev polynomials T_k, we obtain\n  ||x_k - x*||_A <= 2 ( (sqrt(kappa) - 1) / (sqrt(kappa) + 1) )^k ",
        "Theorem 4 (Walsh-Hadamard Isometry). Let H_d in {-1/sqrt(d), +1/sqrt(d)}^{d x d} be the normalized Walsh-Hadamard matrix for d = 2^m, and let D = diag(epsilon_1, ..., epsilon_d) be a random Rademacher sign matrix. Then H_d^T H_d = I_d and for any vector x in R^d, each coordinate (H_d D x)_j = ",
    ],
}

# 12 HELD-OUT real-domain continuation prefixes per domain (48 total, NEVER seen during warmup!)
EVAL_DOMAINS = {
    "prose": [
        "In the quiet autumn of 1894, the lighthouse keeper climbed the spiral iron staircase every evening at dusk, carrying a brass lantern filled with whale oil while the Atlantic gale rattled the",
        "Botanists exploring high-altitude cloud forests marvel at the intricate symbiosis between epiphytic orchids, nocturnal moths, and mist-catching mosses that cling to the gnarled branches of",
        "Along the northern coast of Norway, wooden fishing villages painted in ochre and deep crimson clung to granite coves where winter light lingered only as a pale violet ribbon above the",
        "In nineteenth-century London, clockmakers along Clerkenwell Green debated escapement friction and temperature-compensated balance wheels while apprentices filed tiny brass pinions under",
        "During the dry season along the savanna riverbeds, elephant herds travel dozens of miles by memory alone, following ancient footpaths worn deep into the red clay toward seasonal",
        "Inside the municipal archive, the archivist lifted the brittle vellum map with cotton-gloved fingers and traced the faded indigo coastline where three seventeenth-century rivers",
        "At daybreak the bakery windows steamed over with warm condensation as trays of rye loaves emerged from the brick oven, filling the cobblestone alley with the scent of",
        "Astronomers stationed at the desert observatory waited for the thin band of cirrus clouds to drift past the southern ridge before opening the steel shutter of the dome to begin",
        "Every spring the wooden bridge over the narrow gorge groaned beneath the snowmelt current, prompting the village carpenter to inspect each timber piling and iron bolt for signs of",
        "Across the silent courtyard of the monastery, swallows nested beneath the terracotta eaves while rain drummed steadily against the stone cistern in the center of the",
        "After three weeks at sea without sighting land, the navigator knelt beside the binnacle compass, double-checking his sextant noon reading against the worn tables of the",
        "When the last ferry departed the island harbor at twilight, the pier lanterns reflected in long golden ribbons across the dark swells while gulls settled silently along the",
    ],
    "code": [
        "```zig\nconst std = @import(\"std\");\npub fn alignForward(addr: usize, alignment: usize) usize {\n    std.debug.assert(std.math.isPowerOfTwo(alignment));\n    return (addr + alignment - 1) & ~(",
        "```rust\nimpl<T> VecDeque<T> {\n    pub fn push_back_unchecked(&mut self, value: T) {\n        debug_assert!(self.len < self.cap());\n        let idx = (self.head + self.len) & (self.cap() - 1);\n        unsafe { self.ptr.add(idx).write(",
        "```cpp\n__device__ __forceinline__ float warp_reduce_sum(float v) {\n    #pragma unroll\n    for (int offset = 16; offset > 0; offset >>= 1) {\n        v += __shfl_xor_sync(0xffffffffu, ",
        "```python\nimport mmap, os, struct\ndef read_sioq_header(path: str) -> tuple:\n    fd = os.open(path, os.O_RDONLY)\n    try:\n        buf = os.pread(fd, 64, 0)\n        magic, ver, layers, experts = struct.unpack_from(\"<",
        "```c\nstatic inline uint64_t splitmix64(uint64_t *state) {\n    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);\n    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;\n    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;\n    return z ^ (",
        "```go\nfunc (c *LRUCache) Get(key string) ([]byte, bool) {\n    c.mu.Lock()\n    defer c.mu.Unlock()\n    if elem, ok := c.items[key]; ok {\n        c.evictList.MoveToFront(",
        "```zig\npub fn madviseDontNeed(slice: []align(4096) const u8) void {\n    _ = std.posix.madvise(@constCast(slice.ptr), slice.len, std.posix.MADV.",
        "```cuda\n__global__ void fp6_unpack_tile(const uint32_t* __restrict__ packed, __nv_bfloat16* __restrict__ out, int n) {\n    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n    if (tid >= n) return;\n    uint32_t w = packed[",
        "```rust\nfn parse_varint(input: &[u8]) -> Result<(u64, usize), ParseError> {\n    let mut result: u64 = 0;\n    let mut shift: u32 = 0;\n    for (i, &byte) in input.iter().enumerate() {\n        result |= ((byte & 0x7f) as u64) << ",
        "```python\nasync def fetch_with_retry(session, url: str, retries: int = 3) -> dict:\n    for attempt in range(retries):\n        try:\n            async with session.get(url, timeout=10) as resp:\n                resp.raise_for_status()\n                return await resp.",
        "```cpp\nstruct SpinLock {\n    std::atomic_flag flag = ATOMIC_FLAG_INIT;\n    void lock() noexcept {\n        while (flag.test_and_set(std::memory_order_",
        "```c\nvoid fwht_128_f32(float *x) {\n    for (int len = 1; len < 128; len <<= 1) {\n        for (int i = 0; i < 128; i += len << 1) {\n            for (int j = 0; j < len; ++j) {\n                float u = x[i + j], v = x[i + j + len];\n                x[i + j] = u + v;\n                x[i + j + len] = ",
    ],
    "sql_json": [
        "SELECT d.department_name, COUNT(e.id) AS headcount, ROUND(AVG(e.salary_cents) / 100.0, 2) AS avg_salary\nFROM departments d\nLEFT JOIN employees e ON e.department_id = d.id\nWHERE e.terminated_at IS NULL\nGROUP BY d.department_name\nHAVING COUNT(e.id) >= 5\nORDER BY ",
        "{\"schema_version\": \"2.1\", \"event_type\": \"invoice.payment_failed\", \"data\": {\"invoice_id\": \"inv_99481\", \"currency\": \"usd\", \"amount_due\": 4900, \"attempt_count\": 3, \"next_payment_attempt\": ",
        "WITH ranked_orders AS (\n    SELECT customer_id, order_id, total_cents,\n           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS rn\n    FROM orders\n)\nSELECT customer_id, jsonb_agg(jsonb_build_object('order_id', order_id, 'total_cents', total_cents))\nFROM ranked_orders\nWHERE rn <= ",
        "CREATE TABLE IF NOT EXISTS metrics_rollup (\n    tenant_id UUID NOT NULL,\n    bucket_ts TIMESTAMPTZ NOT NULL,\n    req_count BIGINT NOT NULL DEFAULT 0,\n    err_count BIGINT NOT NULL DEFAULT 0,\n    p95_ms DOUBLE PRECISION,\n    PRIMARY KEY (",
        "SELECT trace_id, service, duration_us\nFROM telemetry_spans\nWHERE ts >= now() - INTERVAL 15 MINUTE\n  AND status = 2\nORDER BY duration_us DESC\nLIMIT 50\nFORMAT ",
        "{\"type\": \"object\", \"additionalProperties\": false, \"required\": [\"model\", \"messages\", \"max_tokens\"], \"properties\": {\"model\": {\"type\": \"string\"}, \"max_tokens\": {\"type\": \"integer\", \"minimum\": 1}, \"temperature\": {\"type\": \"number\", \"minimum\": ",
        "UPDATE inventory_items\nSET reserved_qty = reserved_qty + $2, updated_at = NOW()\nWHERE sku = $1\n  AND available_qty - reserved_qty >= $2\nRETURNING sku, available_qty, ",
        "SELECT j->>'pod_name' AS pod, (j->'limits'->>'memory') AS mem_limit\nFROM k8s_snapshots, jsonb_array_elements(payload->'items') AS j\nWHERE NOT COALESCE((j->'securityContext'->>'runAsNonRoot')::boolean, ",
        "{\"cluster\": \"us-east-2\", \"nodes\": [{\"id\": \"node-01\", \"gpu\": \"GB10\", \"vram_gib\": 128, \"status\": \"ready\"}, {\"id\": \"node-02\", \"gpu\": \"M5-Ultra\", \"vram_gib\": 512, \"status\": \"",
        "COPY (SELECT dt, region, SUM(revenue_usd) AS total_rev FROM 's3://lake/sales/dt=*/part-*.parquet' GROUP BY dt, region)\nTO 's3://lake/summary/daily_rev.parquet' (FORMAT PARQUET, COMPRESSION ",
        "SELECT o.id, o.created_at, COALESCE(r.refunded_cents, 0) AS refunded\nFROM orders o\nLEFT JOIN LATERAL (\n    SELECT SUM(amount_cents) AS refunded_cents\n    FROM refunds\n    WHERE order_id = o.",
        "{\"jsonrpc\": \"2.0\", \"id\": 42, \"method\": \"tools/call\", \"params\": {\"name\": \"sql_query\", \"arguments\": {\"database\": \"analytics\", \"read_only\": true, \"timeout_ms\": 5000, \"sql\": \"SELECT ",
    ],
    "math": [
        "Let f: R^n -> R be L-smooth and mu-strongly convex with unique minimizer x*. Then for gradient descent x_{k+1} = x_k - eta grad f(x_k) with step size eta = 2 / (L + mu), we have\n  ||x_{k+1} - x*||_2 <= ((L - mu) / (L + mu)) ||",
        "To evaluate the contour integral oint_C (e^{iz} / (z^2 + 4)^2) dz over the upper half-plane semicircle, note that the integrand has a pole of order 2 at z = 2i. The residue at z = 2i is\n  Res(f, 2i) = lim_{z -> 2i} d/dz [ (z - 2i)^2 e^{iz} / ((z - 2i)^2 (z + 2i)^2) ] = ",
        "Consider an irreducible aperiodic Markov chain on finite state space S with transition matrix P reversible with respect to stationary distribution pi. Define the inner product <f, g>_pi = sum_{x in S} pi(x) f(x) g(x). Then <P f, g>_pi = ",
        "By Cauchy-Schwarz inequality, for any vectors u, v in R^d, |<u, v>| <= ||u||_2 ||v||_2, with equality if and only if u and v are",
        "Let X ~ Normal(mu, sigma^2) and Y = exp(X) be log-normally distributed. The moment generating function of X is M_X(t) = exp(mu t + sigma^2 t^2 / 2), so the mean of Y is E[Y] = M_X(1) = ",
        "In information theory, the Kullback-Leibler divergence from distribution Q to P over discrete alphabet V is defined as\n  D_KL(P || Q) = sum_{v in V} P(v) log(P(v) / Q(v)).\nBy Gibbs' inequality (applying Jensen's inequality to the concave function log), D_KL(P || Q) >= ",
        "Let A be an m x n matrix with singular value decomposition A = U Sigma V^T. The Moore-Penrose pseudoinverse A^+ = V Sigma^+ U^T minimizes ||A x - b||_2 over all x in R^n, and among all minimizers it has the smallest",
        "For a Poisson process N(t) with rate lambda > 0, the inter-arrival times T_1, T_2, ... are independent and identically distributed Exponential(lambda) random variables with probability density f(t) = ",
        "By Stirling's approximation, as n -> infinity, the factorial grows asymptotically as\n  n! ~ sqrt(2 pi n) (n / ",
        "Let G = (V, E) be a connected undirected graph with adjacency matrix A and degree matrix D. The graph Laplacian L = D - A is symmetric positive semidefinite because for every x in R^{|V|},\n  x^T L x = sum_{(u,v) in E} (x_u - ",
        "Using Bayes' theorem, given prior P(H) and likelihood P(D | H), the posterior probability of hypothesis H after observing data D is\n  P(H | D) = P(D | H) P(H) / ",
        "Let p(z) = a_n z^n + ... + a_1 z + a_0 be a non-constant polynomial with complex coefficients. By Liouville's theorem, if p(z) had no complex roots then 1 / p(z) would be entire and bounded on C, hence",
    ],
}


def http_json(url: str, body: dict = None, timeout: float = 180.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} on {url}: {e.read().decode('utf-8', errors='replace')}") from e


def wait_health(port: int, timeout_s: float = 360.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timeout waiting for port {port}")


def start_server(binary: str, model_dir: str, port: int, extra_env: dict, log_path: str) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(extra_env)
    # CRITICAL: --prompt-cache-gib 0 prevents stale KV epoch reuse across expert swaps!
    cmd = [
        binary, "serve", model_dir,
        "--host", "127.0.0.1", "--port", str(port),
        "--context", "4096", "--parallel", "2",
        "--prompt-cache-gib", "0",
    ]
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        load_s = wait_health(port)
        print(f"  [srv:{port}] ready in {load_s:.1f}s (mode={extra_env.get('TF_SIOQ_DYNAMOE_MODE', 'base')})", flush=True)
        return proc
    except Exception:
        proc.kill()
        raise


def stop_server(proc: subprocess.Popen):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(1.0)


def bf16_file_to_f64(path: str) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    n_rows = raw.size // VOCAB
    raw = raw[: n_rows * VOCAB].reshape(n_rows, VOCAB)
    u32 = raw.astype(np.uint32) << 16
    f32 = u32.view(np.float32)
    return f32.astype(np.float64)


def exact_full_vocab_kl(oracle_logits: np.ndarray, cand_logits: np.ndarray) -> dict:
    assert oracle_logits.shape == cand_logits.shape, f"shape mismatch {oracle_logits.shape} vs {cand_logits.shape}"
    kls = []
    top1_ok = 0
    top5_ok = 0
    for i in range(oracle_logits.shape[0]):
        lo = oracle_logits[i]
        lc = cand_logits[i]
        lo_s = lo - np.max(lo)
        lc_s = lc - np.max(lc)
        log_po = lo_s - np.log(np.sum(np.exp(lo_s)))
        log_pc = lc_s - np.log(np.sum(np.exp(lc_s)))
        po = np.exp(log_po)
        kl = float(np.sum(po * (log_po - log_pc)))
        kls.append(max(0.0, kl))
        o_top = int(np.argmax(lo))
        c_top = int(np.argmax(lc))
        if o_top == c_top:
            top1_ok += 1
        top5 = np.argpartition(lc, -5)[-5:]
        if o_top in top5:
            top5_ok += 1
    n = oracle_logits.shape[0]
    return {
        "exact_248k_mean_kl": round(sum(kls) / max(1, n), 6),
        "exact_248k_median_kl": round(float(np.median(kls)), 6),
        "exact_248k_max_kl": round(max(kls), 6),
        "top1_match_pct": round(100.0 * top1_ok / max(1, n), 1),
        "top1_str": f"{top1_ok}/{n}",
        "top5_match_pct": round(100.0 * top5_ok / max(1, n), 1),
    }


def read_hist_bin(path: str, n_layers: int = 40, n_experts: int = 256) -> list:
    raw = open(path, "rb").read()
    vals = struct.unpack(f"<{n_layers * n_experts}Q", raw)
    return [list(vals[l * n_experts : (l + 1) * n_experts]) for l in range(n_layers)]


def write_top_k_list(hist: list, k: int, out_path: str):
    with open(out_path, "w") as f:
        for layer_counts in hist:
            ranked = sorted(range(len(layer_counts)), key=lambda e: -layer_counts[e])[:k]
            f.write(",".join(str(e) for e in ranked) + "\n")


def analyze_routing_skew(domain_hists: dict, k: int = 38) -> dict:
    top_sets = {}
    coverage = {}
    for dom, h in domain_hists.items():
        tot, top_tot = 0, 0
        layer_sets = []
        for lc in h:
            tot += sum(lc)
            ranked = sorted(range(len(lc)), key=lambda e: -lc[e])[:k]
            top_tot += sum(lc[e] for e in ranked)
            layer_sets.append(set(ranked))
        coverage[dom] = round(100.0 * top_tot / max(1, tot), 2)
        top_sets[dom] = layer_sets

    overlaps, cross_cov = {}, {}
    doms = list(domain_hists.keys())
    for d1 in doms:
        for d2 in doms:
            if d1 == d2:
                continue
            jacc = [len(a & b) / max(1, len(a | b)) for a, b in zip(top_sets[d1], top_sets[d2])]
            overlaps[f"{d1}_vs_{d2}"] = round(100.0 * sum(jacc) / len(jacc), 1)
            tot2 = sum(sum(lc) for lc in domain_hists[d2])
            hit2 = sum(sum(lc[e] for e in s1) for lc, s1 in zip(domain_hists[d2], top_sets[d1]))
            cross_cov[f"pin_{d1}_on_{d2}"] = round(100.0 * hit2 / max(1, tot2), 2)
    return {"top15_in_domain_coverage_pct": coverage, "cross_domain_jaccard_pct": overlaps, "cross_domain_coverage_pct": cross_cov}


def run_completions(port: int, prompts: list, max_tokens: int = 8) -> float:
    toks_tot, dt_tot = 0, 0.0
    for p in prompts:
        t0 = time.monotonic()
        res = http_json(f"http://127.0.0.1:{port}/v1/completions", {
            "prompt": p,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "draft": False,
        })
        dt_tot += time.monotonic() - t0
        toks_tot += res.get("usage", {}).get("completion_tokens", max_tokens)
    return round(toks_tot / max(1e-6, dt_tot), 2)


def rm_if(p: str):
    if os.path.exists(p):
        os.remove(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/home/gilby/bin/tf-sioq-dynamoe/native/bin/tensorfold-native")
    ap.add_argument("--base-model", default="/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x")
    ap.add_argument("--fp6-model", default="/home/gilby/models/Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x")
    ap.add_argument("--companion", default="/home/gilby/models/qwen4-35b-hi-fp6-companion.sioq")
    ap.add_argument("--slots", type=int, default=38)
    ap.add_argument("--port", type=int, default=18120)
    ap.add_argument("--out", default="/tmp/sioq_dynamoe_v3_heldout_kl.json")
    args = ap.parse_args()

    dom_order = ("prose", "code", "sql_json", "math")
    n_eval = len(EVAL_DOMAINS["prose"])
    report = {"slots_per_layer": args.slots, "pct_hot": round(100.0 * args.slots / 256.0, 1), "heldout_prompts_per_domain": n_eval}

    # 1) 100% FP6_E2M3 Ceiling Full-Vocab 248K Logits on 48 held-out domain continuations
    print(f"\n=== STEP 1: 100% FP6_E2M3 Ceiling ({n_eval * 4} Held-Out Domain Continuations, --prompt-cache-gib 0) ===", flush=True)
    lp_fp6 = "/tmp/dynamoe_v3_logits_fp6.bin"
    rm_if(lp_fp6)
    proc = start_server(args.bin, args.fp6_model, args.port, {"TF_SIOQ_DUMP_LOGITS_FILE": lp_fp6}, "/tmp/dynamoe_v3_fp6.log")
    try:
        report["mem_full_fp6_gib"] = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
        for dom in dom_order:
            tps = run_completions(args.port, EVAL_DOMAINS[dom], max_tokens=2)
            print(f"  fp6 ceiling {dom}: {tps} tok/s", flush=True)
    finally:
        stop_server(proc)
    all_fp6 = bf16_file_to_f64(lp_fp6)
    oracle_logits = {dom: all_fp6[i * n_eval : (i + 1) * n_eval] for i, dom in enumerate(dom_order)}

    # 2) Clean Real-Workload GPU Router Skew (from WARMUP_DOMAINS) + Cold 0% NVFP4 Held-Out Logits
    print("\n=== STEP 2: Clean GPU Router Skew + Cold 0% NVFP4 Held-Out 248K Logits ===", flush=True)
    domain_hists = {}
    cold_logits = {}
    for dom in dom_order:
        hpath = f"/tmp/dynamoe_v3_hist_{dom}.bin"
        lp_c = f"/tmp/dynamoe_v3_logits_cold_{dom}.bin"
        rm_if(hpath)
        rm_if(lp_c)
        proc = start_server(args.bin, args.base_model, args.port, {
            "TF_SIOQ_DYNAMOE_MODE": "observe_only",
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_HIST_OUT": hpath,
            "TF_SIOQ_DUMP_LOGITS_FILE": lp_c,
        }, f"/tmp/dynamoe_v3_obs_{dom}.log")
        try:
            if dom == "prose":
                report["mem_cold_nvfp4_gib"] = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
            # First run held-out eval prompts (exact 248K cold logits), then warmup prompts for clean calibration hist
            _ = run_completions(args.port, EVAL_DOMAINS[dom], max_tokens=2)
            tps = run_completions(args.port, WARMUP_DOMAINS[dom], max_tokens=48)
            print(f"  cold {dom}: {tps} tok/s", flush=True)
        finally:
            stop_server(proc)
        domain_hists[dom] = read_hist_bin(hpath)
        cold_logits[dom] = bf16_file_to_f64(lp_c)[:n_eval]

    skew = analyze_routing_skew(domain_hists, k=args.slots)
    report["clean_routing_skew"] = skew
    print("  CLEAN ROUTING SKEW:", json.dumps(skew["top15_in_domain_coverage_pct"]), flush=True)

    static_prose_list = "/tmp/dynamoe_v3_static_prose_top38.txt"
    write_top_k_list(domain_hists["prose"], args.slots, static_prose_list)

    # 3) Static Prose-Calibrated 15% Arm + 0-B Speculative Parity Proof
    print("\n=== STEP 3: Static Prose-Calibrated 15% Arm + 0-B Speculative Parity ===", flush=True)
    lp_stat = "/tmp/dynamoe_v3_logits_static.bin"
    st_stat = "/tmp/dynamoe_v3_static_stats.json"
    rm_if(lp_stat)
    rm_if(st_stat)
    proc = start_server(args.bin, args.base_model, args.port, {
        "TF_SIOQ_DYNAMOE_MODE": "static",
        "TF_SIOQ_DYNAMOE_SLOTS": str(args.slots),
        "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
        "TF_SIOQ_DYNAMOE_INIT_LIST": static_prose_list,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st_stat,
        "TF_SIOQ_DUMP_LOGITS_FILE": lp_stat,
    }, "/tmp/dynamoe_v3_static.log")
    parity_receipt = {}
    try:
        report["mem_dynamoe_15pct_gib"] = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
        for dom in dom_order:
            tps = run_completions(args.port, EVAL_DOMAINS[dom], max_tokens=2)
            print(f"  static {dom}: {tps} tok/s", flush=True)
        # 0-B Speculative Parity Proof (draft=True vs draft=False on frozen pool)
        p_test = "Write a lock-free ring buffer in Zig using atomic acquire/release ordering."
        t0 = time.monotonic()
        rd = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", {"messages": [{"role": "user", "content": p_test}], "max_tokens": 128, "temperature": 0.0, "draft": True})
        dt_d = time.monotonic() - t0
        t1 = time.monotonic()
        rp = http_json(f"http://127.0.0.1:{args.port}/v1/chat/completions", {"messages": [{"role": "user", "content": p_test}], "max_tokens": 128, "temperature": 0.0, "draft": False})
        dt_p = time.monotonic() - t1
        md, mp = rd["choices"][0]["message"], rp["choices"][0]["message"]
        td = (md.get("reasoning_content") or "") + (md.get("content") or "")
        tp = (mp.get("reasoning_content") or "") + (mp.get("content") or "")
        parity_receipt = {
            "draft_sha": hashlib.sha256(td.encode()).hexdigest()[:10],
            "plain_sha": hashlib.sha256(tp.encode()).hexdigest()[:10],
            "exact_0b_match": td == tp,
            "draft_tok_s": round(rd.get("usage", {}).get("completion_tokens", 128) / max(1e-6, dt_d), 2),
            "plain_tok_s": round(rp.get("usage", {}).get("completion_tokens", 128) / max(1e-6, dt_p), 2),
        }
        print(f"  0-B SPECULATIVE PARITY: {parity_receipt}", flush=True)
    finally:
        stop_server(proc)
    all_stat = bf16_file_to_f64(lp_stat)
    static_logits = {dom: all_stat[i * n_eval : (i + 1) * n_eval] for i, dom in enumerate(dom_order)}
    report["parity_receipt"] = parity_receipt

    # 4) Live Adaptive 15% SiOQ-DynaMoE (Starts on Prose, Adapts Live on Disjoint WARMUP_DOMAINS, Evaluated on Held-Out EVAL_DOMAINS!)
    print("\n=== STEP 4: Live Adaptive 15% SiOQ-DynaMoE (Disjoint Warmup -> Held-Out Exact 248K KL) ===", flush=True)
    lp_ad = "/tmp/dynamoe_v3_logits_adapt.bin"
    st_ad = "/tmp/dynamoe_v3_adapt_stats.json"
    prof_ad = "/tmp/dynamoe_v3_adapt_profile.txt"
    rm_if(lp_ad)
    rm_if(st_ad)
    proc = start_server(args.bin, args.base_model, args.port, {
        "TF_SIOQ_DYNAMOE_MODE": "adaptive",
        "TF_SIOQ_DYNAMOE_SLOTS": str(args.slots),
        "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
        "TF_SIOQ_DYNAMOE_INIT_LIST": static_prose_list,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_DECAY": "0.55",
        "TF_SIOQ_DYNAMOE_HYST": "1.15",
        "TF_SIOQ_DYNAMOE_COOLDOWN": "1",
        "TF_SIOQ_DYNAMOE_MAX_SWAPS": "20",
        "TF_SIOQ_DYNAMOE_STATS_OUT": st_ad,
        "TF_SIOQ_DYNAMOE_PROFILE": prof_ad,
        "TF_SIOQ_DUMP_LOGITS_FILE": lp_ad,
    }, "/tmp/dynamoe_v3_adapt.log")
    adapt_logits = {}
    curve = {}
    row_cursor = 0
    try:
        for dom in dom_order:
            # Adapt live using 4 DISJOINT warmup prompts (64 tokens each)
            _ = run_completions(args.port, WARMUP_DOMAINS[dom], max_tokens=64)
            row_cursor += len(WARMUP_DOMAINS[dom])
            # Evaluate on 12 HELD-OUT domain continuations (never seen before!)
            eval_start = row_cursor
            tps = run_completions(args.port, EVAL_DOMAINS[dom], max_tokens=2)
            row_cursor += n_eval
            st_after = json.load(open(st_ad))
            eval_rates = [w["rate"] for w in st_after["windows"][-n_eval:]]
            curve[dom] = {
                "mean_heldout_hit_rate_pct": round(100.0 * sum(eval_rates) / max(1, len(eval_rates)), 2),
                "peak_heldout_hit_rate_pct": round(100.0 * max(eval_rates), 2),
                "promotions_total": st_after["promotions"],
                "demotions_total": st_after["demotions"],
                "swap_time_ms_total": st_after["swap_time_ms"],
                "eval_slice": [eval_start, row_cursor],
            }
            print(f"  [adapt:{dom}] heldout_hit={curve[dom]['mean_heldout_hit_rate_pct']}% peak={curve[dom]['peak_heldout_hit_rate_pct']}% prom={st_after['promotions']} dem={st_after['demotions']} swap_ms={st_after['swap_time_ms']:.1f}", flush=True)
        report["mem_dynamoe_after_swaps_gib"] = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
    finally:
        stop_server(proc)

    all_ad = bf16_file_to_f64(lp_ad)
    for dom in dom_order:
        s0, s1 = curve[dom]["eval_slice"]
        adapt_logits[dom] = all_ad[s0:s1]

    # 5) Compute EXACT 248,320-Vocab FP64 KL Table across all 48 held-out prompts!
    kl_table = {}
    for dom in dom_order:
        c_kl = exact_full_vocab_kl(oracle_logits[dom], cold_logits[dom])
        s_kl = exact_full_vocab_kl(oracle_logits[dom], static_logits[dom])
        a_kl = exact_full_vocab_kl(oracle_logits[dom], adapt_logits[dom])
        rec_s = round(100.0 * (c_kl["exact_248k_mean_kl"] - s_kl["exact_248k_mean_kl"]) / max(1e-12, c_kl["exact_248k_mean_kl"]), 1)
        rec_a = round(100.0 * (c_kl["exact_248k_mean_kl"] - a_kl["exact_248k_mean_kl"]) / max(1e-12, c_kl["exact_248k_mean_kl"]), 1)
        kl_table[dom] = {
            "cold_0pct": c_kl,
            "static_prose_15pct": s_kl,
            "adaptive_15pct": a_kl,
            "kl_gap_recovered_static_pct": rec_s,
            "kl_gap_recovered_adaptive_pct": rec_a,
        }

    # Aggregate across the 3 domain-shifted domains (code, sql_json, math = 36 held-out prompts!)
    shifted = ("code", "sql_json", "math")
    c_sh = exact_full_vocab_kl(np.vstack([oracle_logits[d] for d in shifted]), np.vstack([cold_logits[d] for d in shifted]))
    s_sh = exact_full_vocab_kl(np.vstack([oracle_logits[d] for d in shifted]), np.vstack([static_logits[d] for d in shifted]))
    a_sh = exact_full_vocab_kl(np.vstack([oracle_logits[d] for d in shifted]), np.vstack([adapt_logits[d] for d in shifted]))
    kl_table["shifted_3domain_aggregate"] = {
        "cold_0pct": c_sh,
        "static_prose_15pct": s_sh,
        "adaptive_15pct": a_sh,
        "kl_gap_recovered_static_pct": round(100.0 * (c_sh["exact_248k_mean_kl"] - s_sh["exact_248k_mean_kl"]) / max(1e-12, c_sh["exact_248k_mean_kl"]), 1),
        "kl_gap_recovered_adaptive_pct": round(100.0 * (c_sh["exact_248k_mean_kl"] - a_sh["exact_248k_mean_kl"]) / max(1e-12, c_sh["exact_248k_mean_kl"]), 1),
    }

    report["domain_adaptation_curve"] = curve
    report["adaptive_stats"] = json.load(open(st_ad))
    report["exact_248k_kl_vs_fp6_ceiling"] = kl_table

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== FINAL HELD-OUT 48-PROMPT EXACT 248K-VOCAB KL PROOF ===", flush=True)
    print(json.dumps({
        "mem_gib": {
            "cold_nvfp4": report["mem_cold_nvfp4_gib"],
            "dynamoe_15pct_start": report["mem_dynamoe_15pct_gib"],
            "dynamoe_15pct_after_swaps": report["mem_dynamoe_after_swaps_gib"],
            "full_fp6": report["mem_full_fp6_gib"],
        },
        "clean_routing_skew": report["clean_routing_skew"],
        "domain_adaptation_curve": report["domain_adaptation_curve"],
        "exact_248k_kl_vs_fp6_ceiling": report["exact_248k_kl_vs_fp6_ceiling"],
        "parity_receipt": report["parity_receipt"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
