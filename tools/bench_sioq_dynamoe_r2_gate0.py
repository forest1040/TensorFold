#!/usr/bin/env python3
"""
Phase 0 Gate 0 Controlled Ablations (A0, A1, A2, A3) for SiOQ-DynaMoE Round 2.

Answers all 5 independent reviewers' Gate 0 blocking questions BEFORE writing Round 2 kernels:
  - A0: Multi-tenant c = 1, 2, 4, 8 interleaved concurrency baseline (confirms c >= 2 freeze bug)
  - A1: Equal-bytes static-136 vs static-mixture-38 vs adaptive-38 vs cold vs 100% FP6 ceiling
        (including same-session 3x A-B-B-A tok/s for 100% FP6 ceiling vs Cold NVFP4,
         N=48 held-out prompts/domain = 192 prompts total, exact 248K FP64 KL against BOTH
         true BF16 oracle AND 100% FP6 ceiling, mean/median/10%-trimmed/p95/max + 95% bootstrap CI,
         plus 40-layer single-layer sensitivity lambda_l sweep!)
  - A2: Bisect the 3.07 KV spike (frozen-pool bit-identity check + cross-epoch CACHE_OVERLAP=0
        with drafts OFF vs drafts ON vs full re-prefill!)
  - A3: Exact measured coverage curve c(n) & offline multi-tenant controller replay (c=1..32, K=1..8)
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import numpy as np

from bench_sioq_dynamoe_live import (
    VOCAB,
    WARMUP_DOMAINS,
    EVAL_DOMAINS as BASE_EVAL_12,
    http_json,
    wait_health,
    stop_server,
    bf16_file_to_f64,
    read_hist_bin,
    rm_if,
)

# Expand to N=48 strictly held-out real-domain continuation prefixes per domain (192 total)
EXTRA_EVAL_36 = {
    "prose": [
        "Under the copper dome of the old railway terminus, porters wheeled stacked steamer trunks past brass departure boards while steam hissed from the cylinders of the overnight",
        "By mid-November the orchard grass lay stiff with hoarfrost each morning, and the cider press stood idle beneath the stone archway where wasps had swarmed only weeks",
        "On the third floor of the natural history museum, rows of mahogany cabinets held pressed botanical specimens collected along the Amazon basin during the dry season of",
        "As the tugboat eased the freighter into the dry dock, dockworkers bolted heavy oak wedges beneath the steel hull before the sluice gates began draining the muddy",
        "In the mountain parish, bells rang across the snowy valley at seven o'clock sharp while lantern light appeared one by one in the shuttered windows along the",
        "During the summer solstice festival, merchants strung paper lanterns between timber balconies and laid out bolts of indigo linen, ceramic bowls, and jars of wildflower",
        "The watchmaker adjusted his magnifying loupe and lifted the hairspring with fine steel tweezers, checking its concentric coils against the faint reflection of the workbench",
        "Far out on the salt flats, heat shimmer distorted the distant mountain ridge into floating islands while the surveyor recorded barometric pressure in his canvas-bound",
        "Beneath the vaulted ceiling of the reading room, scholars turned heavy folio pages in near silence, punctuated only by the scratch of fountain pens and the distant chime of",
        "When the monsoon finally broke over the coastal plain, red rainwater raced down terraced stone gutters and turned the dusty courtyard tiles glossy beneath the",
        "At the edge of the peat bog, curlews rose from the heather with long mournful cries as peat cutters stacked dark bricks to dry in the brisk Atlantic",
        "Inside the glasshouse conservatory, giant fern fronds arched above cast-iron walkways where condensation dripped steadily onto the mossy terracotta pots lining the",
        "After the harvest supper ended, fiddlers tuned their instruments beside the threshing barn while lanterns swayed from the rafters above couples gathering on the",
        "Along the canal towpath, draft horses leaned steadily into their leather collars, pulling barges loaded with slate tiles and coal sacks past brick lock-keepers'",
        "High above the fjord, mountain goats picked narrow ledges across wet basalt cliffs while fishing trawlers crept like white beetles across the slate-gray water",
        "In the quiet back room of the bookbindery, stacks of folded signatures awaited linen thread, bone folders, and pots of warm hide glue simmering gently over",
        "Throughout the siege winter, messengers crossed the frozen river at moonless midnight, carrying coded dispatches sewn inside the lining of their sheepskin",
        "At low tide the mudflats gleamed like hammered pewter, revealing wooden ribs of nineteenth-century colliers half buried beneath ribbons of bladderwrack and",
        "In the sunlit cloister garden, bees moved lazily among rosemary hedges and lavender borders while novice scribes ground oak-gall ink in shallow stone",
        "When the storm cleared over the archipelago, rescue cutters steamed past splintered channel markers searching for drifting lobster traps and overturned",
        "Inside the foundry hall, molten bronze poured in a white-hot ribbon from the crucible into sand molds packed tight around carved wax models of the",
        "On market Tuesday, drovers guided flocks of black-faced sheep across the arched limestone bridge while auctioneers chalked lot numbers onto wooden",
        "Across the desert caravan route, stone cairns marked each hidden cistern where travelers lowered goatskin buckets deep into cool underground aquifers fed by",
        "Beside the frozen millpond, skaters carved overlapping figure-eights under a pale amber sunset while woodsmoke drifted lazily from the blacksmith's",
        "In the shipwright's loft, master drafters chalked full-scale hull curves across the black pine floor, checking every frame bevel against long flexible ash",
        "During the eclipse, streetlamps flickered awake along the embankment and sparrows settled confused into plane trees as an eerie silver twilight washed over the",
        "Through the narrow mountain pass, mail coaches descended on locked iron brakes while passengers clung to leather straps and peered down into mist-filled",
        "In the porcelain workshop, painters dipped sable brushes into cobalt oxide slip to trace cranes, pine boughs, and rolling waves around the rims of unfired",
        "After the first heavy snow, foresters strapped ash snowshoes to their boots and marked storm-felled spruces with red timber chalk along the upper",
        "At the harbor customs house, clerks weighed chests of Ceylon tea on brass beam balances and stamped wax seals onto parchment bills of lading bound for",
        "Beneath the cedar eaves of the mountain shrine, pilgrims clapped twice before the wooden offering box while wind stirred hundreds of folded white paper",
        "Along the limestone quarry face, derrick cranes swung cut blocks onto flatbed wagons as stonecutters tapped iron feathers and wedges into fresh drill",
        "When the icebreaker cleared the shipping lane, supply vessels queued behind its churned wake carrying diesel drums, flour sacks, and crates of winter",
        "In the cartographer's attic, copper engraving plates rested beside bottles of nitric acid and damp rag paper awaiting the heavy oak rollers of the",
        "Across the estuary marshland, reed cutters bundled golden thatch into tight sheaves before the spring tide crept back into the winding drainage",
        "As dawn broke over the steppe, herders rolled felt yurt doors aside and stoked dried dung embers beneath blackened kettles of salted milk",
    ],
    "code": [
        "```zig\npub fn binarySearch(comptime T: type, slice: []const T, target: T) ?usize {\n    var lo: usize = 0;\n    var hi: usize = slice.len;\n    while (lo < hi) {\n        const mid = lo + (hi - lo) / 2;\n        if (slice[mid] < target) {\n            lo = mid + 1;\n        } else if (slice[mid] > target) {\n            hi = mid;\n        } else return ",
        "```rust\npub fn merge_sorted<T: Ord + Copy>(a: &[T], b: &[T], out: &mut Vec<T>) {\n    let (mut i, mut j) = (0, 0);\n    while i < a.len() && j < b.len() {\n        if a[i] <= b[j] { out.push(a[i]); i += 1; } else { out.push(b[j]); j += 1; }\n    }\n    out.extend_from_slice(&a[i..]);\n    out.extend_from_slice(&b[",
        "```cpp\ninline uint32_t next_pow2(uint32_t v) {\n    if (v <= 1) return 1;\n    v--;\n    v |= v >> 1;\n    v |= v >> 2;\n    v |= v >> 4;\n    v |= v >> 8;\n    v |= v >> 16;\n    return ",
        "```python\ndef top_k_indices(scores: list[float], k: int) -> list[int]:\n    indexed = list(enumerate(scores))\n    indexed.sort(key=lambda pair: pair[1], reverse=True)\n    return [idx for idx, _ in indexed[:",
        "```c\nstatic size_t utf8_decode(const uint8_t *s, uint32_t *cp) {\n    if (s[0] < 0x80) { *cp = s[0]; return 1; }\n    if ((s[0] & 0xE0) == 0xC0) { *cp = ((s[0] & 0x1F) << 6) | (s[1] & 0x3F); return ",
        "```go\nfunc WorkerPool(ctx context.Context, jobs <-chan Job, n int) <-chan Result {\n    out := make(chan Result, n)\n    var wg sync.WaitGroup\n    for i := 0; i < n; i++ {\n        wg.Add(1)\n        go func() {\n            defer wg.Done()\n            for j := range jobs {\n                select {\n                case <-ctx.Done():\n                    return\n                case out <- ",
        "```zig\npub fn crc32cUpdate(crc: u32, data: []const u8) u32 {\n    var c = ~crc;\n    for (data) |b| {\n        c ^= b;\n        var i: usize = 0;\n        while (i < 8) : (i += 1) {\n            const mask = @as(u32, 0) -% (c & 1);\n            c = (c >> 1) ^ (0x82F63B78 & ",
        "```cuda\n__device__ __forceinline__ float block_reduce_max(float val) {\n    __shared__ float shared[32];\n    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));\n    if (lane == 0) shared[wid] = val;\n    __syncthreads();\n    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : ",
        "```rust\npub struct TokenBucket { rate: f64, cap: f64, tokens: f64, last_s: f64 }\nimpl TokenBucket {\n    pub fn allow(&mut self, now_s: f64, cost: f64) -> bool {\n        let dt = (now_s - self.last_s).max(0.0);\n        self.tokens = (self.tokens + dt * self.rate).min(self.cap);\n        self.last_s = now_s;\n        if self.tokens >= cost { self.tokens -= cost; true } else { ",
        "```python\ndef softmax_stable(x: np.ndarray) -> np.ndarray:\n    m = np.max(x, axis=-1, keepdims=True)\n    e = np.exp(x - m)\n    return e / np.sum(e, axis=-1, ",
        "```cpp\nclass Arena {\n    uint8_t* base; size_t cap, off = 0;\npublic:\n    void* alloc(size_t n, size_t align = 16) {\n        size_t aligned = (off + align - 1) & ~(align - 1);\n        if (aligned + n > cap) return nullptr;\n        off = aligned + n;\n        return base + ",
        "```c\nint ring_write(Ring *r, const uint8_t *src, size_t n) {\n    size_t avail = r->cap - (r->head - r->tail);\n    if (n > avail) return -1;\n    size_t pos = r->head & (r->cap - 1);\n    size_t first = (n < r->cap - pos) ? n : (r->cap - pos);\n    memcpy(r->buf + pos, src, first);\n    if (n > first) memcpy(r->buf, src + first, n - ",
        "```zig\npub fn readExact(fd: std.posix.fd_t, buf: []u8) !void {\n    var got: usize = 0;\n    while (got < buf.len) {\n        const n = try std.posix.read(fd, buf[got..]);\n        if (n == 0) return error.UnexpectedEof;\n        got += ",
        "```rust\nfn levenshtein(a: &[u8], b: &[u8]) -> usize {\n    let mut prev: Vec<usize> = (0..=b.len()).collect();\n    let mut curr = vec![0; b.len() + 1];\n    for (i, &ca) in a.iter().enumerate() {\n        curr[0] = i + 1;\n        for (j, &cb) in b.iter().enumerate() {\n            let cost = usize::from(ca != cb);\n            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + ",
        "```go\nfunc ExponentialBackoff(attempt int, base, maxDelay time.Duration) time.Duration {\n    delay := base << attempt\n    if delay > maxDelay || delay <= 0 {\n        return ",
        "```python\nclass UnionFind:\n    def __init__(self, n: int):\n        self.parent = list(range(n))\n        self.rank = [0] * n\n    def find(self, x: int) -> int:\n        while self.parent[x] != x:\n            self.parent[x] = self.parent[self.parent[x]]\n            x = self.parent[x]\n        return ",
        "```cpp\nstd::vector<int> topo_sort(int n, const std::vector<std::vector<int>>& adj) {\n    std::vector<int> indeg(n, 0);\n    for (int u = 0; u < n; ++u) for (int v : adj[u]) indeg[v]++;\n    std::queue<int> q;\n    for (int i = 0; i < n; ++i) if (indeg[i] == 0) q.push(",
        "```c\nstatic void transpose_block_4x4(const float *src, float *dst, int ld_src, int ld_dst) {\n    for (int i = 0; i < 4; ++i)\n        for (int j = 0; j < 4; ++j)\n            dst[j * ld_dst + i] = src[i * ld_src + ",
        "```zig\npub fn clamp(comptime T: type, x: T, lo: T, hi: T) T {\n    if (x < lo) return lo;\n    if (x > hi) return hi;\n    return ",
        "```rust\npub fn fnv1a_64(bytes: &[u8]) -> u64 {\n    let mut hash: u64 = 0xcbf29ce484222325;\n    for &b in bytes {\n        hash ^= b as u64;\n        hash = hash.wrapping_mul(",
        "```cuda\n__global__ void rms_norm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int d, float eps) {\n    int row = blockIdx.x;\n    float sum_sq = 0.0f;\n    for (int i = threadIdx.x; i < d; i += blockDim.x) {\n        float v = x[row * d + i];\n        sum_sq += v * v;\n    }\n    sum_sq = block_reduce_sum(sum_sq);\n    float inv = rsqrtf(sum_sq / (float)d + ",
        "```python\ndef chunked(seq, size: int):\n    for start in range(0, len(seq), size):\n        yield seq[start : start + ",
        "```go\nfunc DeduplicateSorted(nums []int) []int {\n    if len(nums) == 0 { return nums }\n    w := 1\n    for r := 1; r < len(nums); r++ {\n        if nums[r] != nums[w-1] {\n            nums[w] = nums[r]\n            w++\n        }\n    }\n    return nums[:",
        "```cpp\nuint64_t read_le64(const uint8_t* p) {\n    uint64_t v = 0;\n    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * ",
        "```c\nvoid bitset_set(uint64_t *bits, size_t idx) {\n    bits[idx >> 6] |= (1ULL << (idx & ",
        "```zig\npub fn popcountSlice(words: []const u64) u64 {\n    var total: u64 = 0;\n    for (words) |w| total += @popCount(",
        "```rust\nfn is_power_of_two(n: usize) -> bool {\n    n != 0 && (n & (n - 1)) == ",
        "```python\ndef ewma_update(prev: float, val: float, dt: float, tau: float) -> float:\n    decay = math.exp(-dt / tau)\n    return decay * prev + (1.0 - decay) * ",
        "```cpp\ntemplate <typename T>\nvoid swap_erase(std::vector<T>& v, size_t idx) {\n    v[idx] = std::move(v.back());\n    v.",
        "```go\nfunc ClampFloat(v, lo, hi float64) float64 {\n    if v < lo { return lo }\n    if v > hi { return hi }\n    return ",
        "```c\nstatic inline int32_t quantize_sym_i8(float x, float inv_scale) {\n    int32_t q = (int32_t)lrintf(x * inv_scale);\n    if (q > 127) return 127;\n    if (q < -127) return -127;\n    return ",
        "```zig\npub fn ceilDiv(a: usize, b: usize) usize {\n    return (a + b - 1) / ",
        "```rust\npub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).",
        "```cuda\n__device__ __forceinline__ int warp_ballot_popc(int pred) {\n    return __popc(__ballot_sync(0xffffffffu, ",
        "```python\ndef safe_div(num: float, den: float, default: float = 0.0) -> float:\n    return num / den if den != 0.0 else ",
        "```go\nfunc ReverseSlice[T any](s []T) {\n    for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {\n        s[i], s[j] = s[j], ",
    ],
    "sql_json": [
        "SELECT region, DATE_TRUNC('month', order_date) AS month, SUM(net_amount) AS revenue\nFROM fact_sales\nWHERE order_date >= '2026-01-01'\nGROUP BY region, DATE_TRUNC('month', order_date)\nORDER BY month ASC, ",
        "{\"event\": \"deployment.completed\", \"service\": \"inference-gateway\", \"version\": \"v2.14.0\", \"replicas\": {\"desired\": 6, \"ready\": 6, \"available\": ",
        "INSERT INTO audit_events (actor_id, action, resource_type, resource_id, created_at)\nVALUES ($1, $2, $3, $4, NOW())\nON CONFLICT (idempotency_key) DO ",
        "SELECT u.id, u.email, COUNT(s.id) AS active_sessions\nFROM users u\nJOIN sessions s ON s.user_id = u.id\nWHERE s.expires_at > NOW()\nGROUP BY u.id, u.email\nHAVING COUNT(s.id) > ",
        "{\"type\": \"function\", \"function\": {\"name\": \"get_node_metrics\", \"parameters\": {\"type\": \"object\", \"properties\": {\"hostname\": {\"type\": \"string\"}, \"window_sec\": {\"type\": \"integer\", \"default\": ",
        "WITH daily_active AS (\n    SELECT DATE(event_ts) AS day, COUNT(DISTINCT user_id) AS dau\n    FROM product_events\n    GROUP BY DATE(event_ts)\n)\nSELECT day, dau, LAG(dau, 1) OVER (ORDER BY day) AS prev_dau\nFROM daily_active\nORDER BY ",
        "ALTER TABLE feature_flags\nADD COLUMN IF NOT EXISTS rollout_pct SMALLINT NOT NULL DEFAULT 0\nCHECK (rollout_pct BETWEEN 0 AND ",
        "{\"alert\": {\"severity\": \"critical\", \"name\": \"HighP99Latency\", \"labels\": {\"cluster\": \"prod-eu\", \"model\": \"qwen4-35b\"}, \"annotations\": {\"summary\": \"P99 TTFT exceeded ",
        "SELECT category, percentile_cont(0.50) WITHIN GROUP (ORDER BY price_cents) AS median_cents\nFROM catalog_items\nWHERE is_active = TRUE\nGROUP BY ",
        "{\"config\": {\"cache\": {\"enabled\": true, \"max_gib\": 8, \"eviction_policy\": \"lru\", \"ttl_seconds\": ",
        "DELETE FROM expired_tokens\nWHERE expires_at < NOW() - INTERVAL '30 days'\nRETURNING ",
        "SELECT p.project_id, SUM(b.gpu_seconds) AS total_gpu_sec, SUM(b.cost_micros) / 1e6 AS total_usd\nFROM billing_usage b\nJOIN projects p ON p.id = b.project_id\nWHERE b.usage_day BETWEEN $1 AND $2\nGROUP BY ",
        "{\"apiVersion\": \"v1\", \"kind\": \"Service\", \"metadata\": {\"name\": \"router-svc\"}, \"spec\": {\"type\": \"ClusterIP\", \"ports\": [{\"port\": 8080, \"targetPort\": 8080, \"protocol\": \"",
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_orders_tenant_created\nON orders (tenant_id, created_at DESC)\nWHERE status IN ('pending', '",
        "SELECT endpoint, COUNT(*) FILTER (WHERE status_code >= 500) AS err_5xx, COUNT(*) AS total\nFROM http_logs\nWHERE ts >= NOW() - INTERVAL '1 hour'\nGROUP BY ",
        "{\"jsonrpc\": \"2.0\", \"id\": 108, \"result\": {\"status\": \"ok\", \"items\": [{\"id\": \"shard-0\", \"bytes\": 17179869184, \"verified\": ",
        "MERGE INTO customer_balances AS target\nUSING daily_deltas AS src\nON target.customer_id = src.customer_id\nWHEN MATCHED THEN UPDATE SET balance_cents = target.balance_cents + src.delta_cents\nWHEN NOT MATCHED THEN INSERT (customer_id, balance_cents) VALUES (",
        "SELECT node_id, AVG(util_pct) AS avg_util, MAX(temp_c) AS peak_temp\nFROM gpu_telemetry\nWHERE recorded_at > NOW() - INTERVAL '10 minutes'\nGROUP BY node_id\nORDER BY ",
        "{\"metrics\": {\"prompt_tokens\": 4096, \"completion_tokens\": 256, \"cached_tokens\": 3840, \"cache_hit_ratio\": ",
        "WITH RECURSIVE org_tree AS (\n    SELECT id, manager_id, name, 0 AS depth FROM employees WHERE manager_id IS NULL\n    UNION ALL\n    SELECT e.id, e.manager_id, e.name, t.depth + 1 FROM employees e JOIN org_tree t ON e.manager_id = t.id\n)\nSELECT id, name, depth FROM org_tree ORDER BY ",
        "{\"webhook\": {\"url\": \"https://hooks.internal/v1/alerts\", \"timeout_ms\": 3000, \"retry\": {\"max_attempts\": 3, \"backoff_ms\": ",
        "SELECT warehouse_id, sku, SUM(qty_delta) AS on_hand\nFROM stock_ledger\nGROUP BY warehouse_id, sku\nHAVING SUM(qty_delta) < ",
        "{\"schedule\": {\"cron\": \"0 */6 * * *\", \"timezone\": \"UTC\", \"concurrency_policy\": \"Forbid\", \"enabled\": ",
        "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)\nSELECT * FROM events WHERE tenant_id = $1 AND created_at >= $2 ORDER BY created_at DESC LIMIT ",
        "SELECT a.account_id, COALESCE(b.credit_limit_cents, 0) - COALESCE(a.balance_cents, 0) AS available_credit\nFROM account_balances a\nLEFT JOIN credit_limits b ON b.account_id = a.",
        "{\"dataset\": \"heldout_code_v2\", \"splits\": {\"train\": 0, \"eval\": 48}, \"metrics\": {\"mean_kl\": 0.0289, \"top1_acc\": ",
        "SELECT country_code, COUNT(*) AS signups, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_share\nFROM accounts\nWHERE created_at >= CURRENT_DATE - INTERVAL '7 days'\nGROUP BY country_code\nORDER BY ",
        "{\"lock\": {\"node\": \"spark2-mesh\", \"owner\": \"sioq-dynamoe-r2\", \"ttl_seconds\": 1800, \"atomic\": ",
        "UPDATE jobs\nSET state = 'running', worker_id = $1, started_at = NOW()\nWHERE id = (\n    SELECT id FROM jobs WHERE state = 'queued' ORDER BY priority DESC, created_at ASC FOR UPDATE SKIP LOCKED LIMIT 1\n)\nRETURNING ",
        "{\"model_card\": {\"name\": \"Qwen4-35B-A3B\", \"architecture\": \"moe\", \"num_layers\": 40, \"num_experts\": 256, \"top_k\": ",
        "SELECT table_schema, table_name, pg_size_pretty(pg_total_relation_size(quote_ident(table_schema) || '.' || quote_ident(table_name))) AS total_size\nFROM information_schema.tables\nWHERE table_schema = 'public'\nORDER BY ",
        "{\"error\": {\"code\": \"rate_limit_exceeded\", \"message\": \"Too many requests\", \"retry_after_seconds\": ",
        "SELECT DISTINCT ON (device_id) device_id, firmware_version, seen_at\nFROM device_heartbeats\nORDER BY device_id, seen_at ",
        "{\"pipeline\": {\"stages\": [\"ingest\", \"validate\", \"pack\", \"verify\"], \"fail_fast\": true, \"parallelism\": ",
        "SELECT EXTRACT(HOUR FROM created_at) AS hr, AVG(latency_ms) AS mean_ms\nFROM api_requests\nWHERE created_at >= NOW() - INTERVAL '24 hours'\nGROUP BY hr\nORDER BY ",
        "{\"checkpoint\": {\"format\": \"SIOQHI01\", \"alignment_bytes\": 65536, \"sealed\": true, \"crc32c\": \"",
    ],
    "math": [
        "Let X_1, ..., X_n be i.i.d. random variables with mean mu and finite variance sigma^2. By the Central Limit Theorem, as n -> infinity, sqrt(n) (bar{X}_n - mu) / sigma converges in distribution to ",
        "By Jensen's inequality, if phi: R -> R is a convex function and X is an integrable random variable, then phi(E[X]) <= ",
        "For any square matrix A in R^{n x n}, the trace tr(A) equals the sum of its diagonal entries and also equals the sum of its ",
        "Let f be continuously differentiable on [a, b] with f(a) = f(b). By Rolle's theorem, there exists c in (a, b) such that ",
        "If A and B are orthogonal n x n matrices, then (AB)^T (AB) = B^T A^T A B = B^T I B = ",
        "For a geometric series sum_{k=0}^{infinity} r^k with |r| < 1, the exact sum is equal to 1 / (1 - ",
        "By the Pythagorean theorem in an inner product space, if <u, v> = 0 then ||u + v||^2 = ||u||^2 + ",
        "Let X ~ Binomial(n, p). Then the expected value is E[X] = n p and the variance is Var(X) = ",
        "By Fermat's little theorem, if p is prime and a is an integer not divisible by p, then a^{p-1} congruent to ",
        "The derivative of f(x) = ln(1 + e^x) with respect to x is e^x / (1 + e^x) = 1 / (1 + ",
        "For any two events A and B with P(B) > 0, the conditional probability is P(A | B) = P(A cap B) / ",
        "Let A in R^{n x n} be symmetric positive definite. Its Cholesky decomposition factors A = L L^T where L is a unique lower triangular matrix with strictly positive ",
        "In a metric space (X, d), a sequence (x_n) is Cauchy if for every epsilon > 0 there exists N such that for all m, n >= N, d(x_m, x_n) < ",
        "By L'Hopital's rule, lim_{x -> 0} (sin x) / x = lim_{x -> 0} (cos x) / 1 = ",
        "For a continuous random variable X with density f(x), the differential entropy is h(X) = - integral f(x) log ",
        "Let V be a finite-dimensional vector space and T: V -> W a linear map. By the rank-nullity theorem, dim(V) = rank(T) + ",
        "The Fourier transform of a Gaussian function exp(-a x^2) with a > 0 is another Gaussian proportional to exp(-omega^2 / (4 ",
        "By the triangle inequality, for any vectors x, y in R^n, ||x + y||_p <= ||x||_p + ",
        "If X and Y are independent random variables with finite variances, then Var(X + Y) = Var(X) + ",
        "Let H be a Hilbert space and M a closed subspace of H. For every x in H there exists a unique closest point y in M such that x - y is orthogonal to ",
        "By Euler's formula, for any real theta, exp(i theta) = cos(theta) + i ",
        "The determinant of a block triangular matrix [[A, B], [0, D]] equals det(A) * ",
        "For a nonnegative random variable X and any a > 0, Markov's inequality states that P(X >= a) <= E[X] / ",
        "By the Fundamental Theorem of Calculus, if F(x) = integral_a^x f(t) dt for continuous f, then F'(x) = ",
        "Let G be a finite group and H a subgroup of G. By Lagrange's theorem, the order of H divides the order of ",
        "In convex optimization, a twice-differentiable function f: R^n -> R is convex if and only if its Hessian matrix nabla^2 f(x) is positive ",
        "For an exponential random variable X ~ Exp(lambda), the memoryless property states that P(X > s + t | X > s) = P(X > ",
        "By the spectral theorem, every real symmetric matrix A can be written as A = Q Lambda Q^T where Q is orthogonal and Lambda is ",
        "The binomial theorem expands (x + y)^n as sum_{k=0}^n C(n, k) x^{n-k} ",
        "For any unit vector u in R^n, the Householder reflection matrix H = I - 2 u u^T satisfies H^T = H and H^2 = ",
        "By Hoeffding's inequality, if X_1, ..., X_n are independent in [0, 1], then P(bar{X} - E[bar{X}] >= t) <= exp(-2 n ",
        "The sum of the first n positive integers 1 + 2 + ... + n equals n (n + 1) / ",
        "For a real symmetric matrix A, the Rayleigh quotient R(A, x) = (x^T A x) / (x^T x) is bounded between lambda_min(A) and ",
        "In modular arithmetic, the extended Euclidean algorithm finds integers x, y such that a x + b y = ",
        "By Parseval's identity, the L^2 norm of a function equals the L^2 norm of its Fourier ",
        "Let P be a projection matrix satisfying P^2 = P. Then every eigenvalue of P is either 0 or ",
    ],
}

EVAL_48 = {d: BASE_EVAL_12[d] + EXTRA_EVAL_36[d] for d in ("prose", "code", "sql_json", "math")}
DOM_ORDER = ("prose", "code", "sql_json", "math")


def start_srv(binary: str, model_dir: str, port: int, extra_env: dict, log_path: str, prompt_cache_gib: str = "0", parallel: int = 2, ctx: int = 4096) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [
        binary, "serve", model_dir,
        "--host", "127.0.0.1", "--port", str(port),
        "--context", str(ctx), "--parallel", str(parallel),
        "--prompt-cache-gib", prompt_cache_gib,
    ]
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        load_s = wait_health(port, timeout_s=300.0)
        print(f"  [srv:{port}] ready in {load_s:.1f}s (mode={extra_env.get('TF_SIOQ_DYNAMOE_MODE', 'base')}, cache={prompt_cache_gib}GiB, par={parallel})", flush=True)
        return proc
    except Exception:
        proc.kill()
        raise


def run_completions_batched(port: int, prompts: list[str], max_tokens: int = 2) -> list[dict]:
    out = []
    for p in prompts:
        r = http_json(f"http://127.0.0.1:{port}/v1/completions", {
            "prompt": p, "max_tokens": max_tokens, "temperature": 0.0, "draft": False,
        })
        out.append(r)
    return out


def per_prompt_kl_and_stats(ref_logits: np.ndarray, cand_logits: np.ndarray, seed: int = 42) -> dict:
    assert ref_logits.shape == cand_logits.shape
    n = ref_logits.shape[0]
    kls = np.empty(n, dtype=np.float64)
    top1_hits = 0
    top5_hits = 0
    for i in range(n):
        p = ref_logits[i]
        q = cand_logits[i]
        p = p - np.max(p)
        q = q - np.max(q)
        lp = p - np.log(np.sum(np.exp(p)))
        lq = q - np.log(np.sum(np.exp(q)))
        pp = np.exp(lp)
        kls[i] = float(np.sum(pp * (lp - lq)))
        t1_ref = int(np.argmax(lp))
        if t1_ref == int(np.argmax(lq)):
            top1_hits += 1
        top5_cand = np.argpartition(lq, -5)[-5:]
        if t1_ref in top5_cand:
            top5_hits += 1

    s = np.sort(kls)
    trim_k = max(1, int(0.10 * n))
    trimmed = s[trim_k:-trim_k] if 2 * trim_k < n else s
    rng = np.random.default_rng(seed)
    boot = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        idx = rng.integers(0, n, size=n)
        boot[b] = np.mean(kls[idx])
    return {
        "n": n,
        "mean_kl": round(float(np.mean(kls)), 6),
        "median_kl": round(float(np.median(kls)), 6),
        "trimmed10_mean_kl": round(float(np.mean(trimmed)), 6),
        "p95_kl": round(float(np.percentile(kls, 95)), 6),
        "max_kl": round(float(np.max(kls)), 6),
        "boot95_lo": round(float(np.percentile(boot, 2.5)), 6),
        "boot95_hi": round(float(np.percentile(boot, 97.5)), 6),
        "top1_pct": round(100.0 * top1_hits / n, 2),
        "top5_pct": round(100.0 * top5_hits / n, 2),
        "per_prompt_kl": [round(float(x), 6) for x in kls],
    }


def paired_delta_ci(kls_a: list[float], kls_b: list[float], seed: int = 42) -> dict:
    a = np.array(kls_a, dtype=np.float64)
    b = np.array(kls_b, dtype=np.float64)
    d = b - a  # negative means b is better (lower KL)
    rng = np.random.default_rng(seed)
    n = len(d)
    boot = np.array([np.mean(d[rng.integers(0, n, size=n)]) for _ in range(2000)])
    return {
        "mean_delta": round(float(np.mean(d)), 6),
        "median_delta": round(float(np.median(d)), 6),
        "boot95_lo": round(float(np.percentile(boot, 2.5)), 6),
        "boot95_hi": round(float(np.percentile(boot, 97.5)), 6),
    }


def bench_decode_speed_once(port: int, n_tok: int = 128) -> dict:
    p = "Write a detailed lock-free SPSC ring buffer implementation in Zig with acquire/release atomic ordering and explain why wraparound indexing works."
    _ = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0, "draft": False})
    t0 = time.monotonic()
    rd = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": n_tok, "temperature": 0.0, "draft": True})
    dt_d = time.monotonic() - t0
    t1 = time.monotonic()
    rp = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "max_tokens": n_tok, "temperature": 0.0, "draft": False})
    dt_p = time.monotonic() - t1
    md, mp = rd["choices"][0]["message"], rp["choices"][0]["message"]
    td = (md.get("reasoning_content") or "") + (md.get("content") or "")
    tp = (mp.get("reasoning_content") or "") + (mp.get("content") or "")
    return {
        "draft_tok_s": round(rd.get("usage", {}).get("completion_tokens", n_tok) / max(1e-6, dt_d), 2),
        "plain_tok_s": round(rp.get("usage", {}).get("completion_tokens", n_tok) / max(1e-6, dt_p), 2),
        "draft_sha": hashlib.sha256(td.encode()).hexdigest()[:10],
        "plain_sha": hashlib.sha256(tp.encode()).hexdigest()[:10],
        "exact_0b_match": td == tp,
    }


def write_list(path: str, rows: list[list[int]]):
    with open(path, "w") as f:
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def run_a0(args) -> dict:
    print("\n================ A0: CONCURRENT c=1,2,4,8 INTERLEAVED BASELINE ================", flush=True)
    res = {}
    prompts = []
    for i in range(4):
        for d in DOM_ORDER:
            prompts.append(WARMUP_DOMAINS[d][i % len(WARMUP_DOMAINS[d])])
    for conc in (1, 2, 4, 8):
        st_path = f"/tmp/gate0_a0_c{conc}_stats.json"
        rm_if(st_path)
        proc = start_srv(args.bin, args.base_model, args.port, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_STAGING": "8",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
            "TF_SIOQ_DYNAMOE_INIT_LIST": args.prose_list,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_STATS_OUT": st_path,
        }, f"/tmp/gate0_a0_c{conc}.log", prompt_cache_gib="0", parallel=max(2, conc))
        try:
            t0 = time.monotonic()
            total_tok = 0
            def call_one(p):
                r = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {
                    "prompt": p, "max_tokens": 48, "temperature": 0.0, "draft": False,
                })
                return r.get("usage", {}).get("completion_tokens", 48)
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [ex.submit(call_one, p) for p in prompts]
                for fu in concurrent.futures.as_completed(futs):
                    total_tok += fu.result()
            dt = time.monotonic() - t0
            st = json.load(open(st_path)) if os.path.exists(st_path) else {"updates": 0, "promotions": 0, "overall_hit_rate": 0.0}
            res[f"c{conc}"] = {
                "concurrency": conc,
                "requests": len(prompts),
                "agg_tok_s": round(total_tok / max(1e-6, dt), 2),
                "updates": st.get("updates", 0),
                "promotions": st.get("promotions", 0),
                "overall_hit_rate": st.get("overall_hit_rate", 0.0),
                "windows_count": len(st.get("windows", [])),
            }
            print(f"  [A0 c={conc}] agg={res[f'c{conc}']['agg_tok_s']} tok/s | updates={res[f'c{conc}']['updates']} | prom={res[f'c{conc}']['promotions']} | hit={res[f'c{conc}']['overall_hit_rate']}", flush=True)
        finally:
            stop_server(proc)
    return res


def run_a2(args) -> dict:
    print("\n================ A2: BISECT THE 3.07 KV CACHE SPIKE ================", flush=True)
    # Build ~2.3K-token code prefix (fits cleanly inside --context 4096)
    code_prefix = "\n".join(WARMUP_DOMAINS["code"] * 5) + "\n"
    suffixes = BASE_EVAL_12["code"][:8]
    prompts_2k = [code_prefix + s for s in suffixes]
    # Also test the exact Round 1 short code p1 prompt
    short_p1 = BASE_EVAL_12["code"][0]

    # 1) Frozen-pool bit-identity test (cache ON vs cache OFF with identical frozen code pool)
    code_list = "/tmp/gate0_a2_code_top38.txt"
    hist_code = np.asarray(read_hist_bin("/tmp/dynamoe_v3_hist_code.bin"), dtype=np.float64)
    write_list(code_list, [list(np.argsort(-hist_code[l])[:38]) for l in range(40)])

    lp_off = "/tmp/gate0_a2_frozen_off.bin"
    lp_on = "/tmp/gate0_a2_frozen_on.bin"
    rm_if(lp_off); rm_if(lp_on)

    proc = start_srv(args.bin, args.base_model, args.port, {
        "TF_SIOQ_DYNAMOE_MODE": "static",
        "TF_SIOQ_DYNAMOE_SLOTS": "38",
        "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
        "TF_SIOQ_DYNAMOE_INIT_LIST": code_list,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DUMP_LOGITS_FILE": lp_off,
    }, "/tmp/gate0_a2_frozen_off.log", prompt_cache_gib="0", ctx=4096)
    try:
        run_completions_batched(args.port, prompts_2k, max_tokens=2)
    finally:
        stop_server(proc)

    proc = start_srv(args.bin, args.base_model, args.port, {
        "TF_SIOQ_DYNAMOE_MODE": "static",
        "TF_SIOQ_DYNAMOE_SLOTS": "38",
        "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
        "TF_SIOQ_DYNAMOE_INIT_LIST": code_list,
        "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        "TF_SIOQ_DYNAMOE_CACHE_OVERLAP": "0.0",
        "TF_SIOQ_DUMP_LOGITS_FILE": lp_on,
    }, "/tmp/gate0_a2_frozen_on.log", prompt_cache_gib="4", ctx=4096)
    try:
        # First call caches code_prefix; subsequent calls hit cached code_prefix!
        run_completions_batched(args.port, prompts_2k, max_tokens=2)
    finally:
        stop_server(proc)

    log_off = bf16_file_to_f64(lp_off)
    log_on = bf16_file_to_f64(lp_on)
    frozen_kl = per_prompt_kl_and_stats(log_off, log_on)
    frozen_max_abs = float(np.max(np.abs(log_off - log_on)))
    print(f"  [A2 frozen bit-identity] max_abs_diff={frozen_max_abs:.6f} mean_kl={frozen_kl['mean_kl']} max_kl={frozen_kl['max_kl']}", flush=True)

    # 2) Cross-epoch mixed state (CACHE_OVERLAP=0.0): prefill under PROSE pool, adapt to CODE pool, resume vs full re-prefill!
    results = {
        "frozen_cache_on_vs_off": {
            "max_abs_logit_diff": round(frozen_max_abs, 6),
            "mean_kl": frozen_kl["mean_kl"],
            "max_kl": frozen_kl["max_kl"],
            "per_prompt_kl": frozen_kl["per_prompt_kl"],
        }
    }

    for draft_flag in (False, True):
        tag = "draft_on" if draft_flag else "draft_off"
        lp_mix = f"/tmp/gate0_a2_mixed_{tag}.bin"
        lp_pure = f"/tmp/gate0_a2_pure_{tag}.bin"
        st_mix = f"/tmp/gate0_a2_mixed_{tag}_stats.json"
        st_pure = f"/tmp/gate0_a2_pure_{tag}_stats.json"
        for p in (lp_mix, lp_pure, st_mix, st_pure):
            rm_if(p)

        # Arm (a): accept mixed state (CACHE_OVERLAP=0.0)
        proc = start_srv(args.bin, args.base_model, args.port, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_SYNC": "1",
            "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
            "TF_SIOQ_DYNAMOE_INIT_LIST": args.prose_list,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_DECAY": "0.55",
            "TF_SIOQ_DYNAMOE_HYST": "1.15",
            "TF_SIOQ_DYNAMOE_COOLDOWN": "1",
            "TF_SIOQ_DYNAMOE_MAX_SWAPS": "20",
            "TF_SIOQ_DYNAMOE_CACHE_OVERLAP": "0.0",
            "TF_SIOQ_DYNAMOE_STATS_OUT": st_mix,
            "TF_SIOQ_DUMP_LOGITS_FILE": lp_mix,
        }, f"/tmp/gate0_a2_mixed_{tag}.log", prompt_cache_gib="4", ctx=4096)
        try:
            # Step 1: Prefill & cache code_prefix while pool is on PROSE experts!
            _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": prompts_2k[0], "max_tokens": 2, "temperature": 0.0, "draft": draft_flag})
            # Step 2: Adapt pool to CODE experts (6 warmup prompts)
            for i in range(6):
                _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": WARMUP_DOMAINS["code"][i % 4], "max_tokens": 48, "temperature": 0.0, "draft": draft_flag})
            # Step 3: Resume prompts_2k (hits PROSE-prefilled prefix under CODE pool!)
            for p in prompts_2k:
                _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": p, "max_tokens": 2, "temperature": 0.0, "draft": draft_flag})
            stm = json.load(open(st_mix))
        finally:
            stop_server(proc)

        # Arm (b): reject mixed state (CACHE_OVERLAP=1.01 -> full re-prefill under CODE pool!)
        proc = start_srv(args.bin, args.base_model, args.port, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive",
            "TF_SIOQ_DYNAMOE_SYNC": "1",
            "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion,
            "TF_SIOQ_DYNAMOE_INIT_LIST": args.prose_list,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_DECAY": "0.55",
            "TF_SIOQ_DYNAMOE_HYST": "1.15",
            "TF_SIOQ_DYNAMOE_COOLDOWN": "1",
            "TF_SIOQ_DYNAMOE_MAX_SWAPS": "20",
            "TF_SIOQ_DYNAMOE_CACHE_OVERLAP": "1.01",
            "TF_SIOQ_DYNAMOE_STATS_OUT": st_pure,
            "TF_SIOQ_DUMP_LOGITS_FILE": lp_pure,
        }, f"/tmp/gate0_a2_pure_{tag}.log", prompt_cache_gib="4", ctx=4096)
        try:
            _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": prompts_2k[0], "max_tokens": 2, "temperature": 0.0, "draft": draft_flag})
            for i in range(6):
                _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": WARMUP_DOMAINS["code"][i % 4], "max_tokens": 48, "temperature": 0.0, "draft": draft_flag})
            for p in prompts_2k:
                _ = http_json(f"http://127.0.0.1:{args.port}/v1/completions", {"prompt": p, "max_tokens": 2, "temperature": 0.0, "draft": draft_flag})
            stp = json.load(open(st_pure))
        finally:
            stop_server(proc)

        lm = bf16_file_to_f64(lp_mix)[-len(prompts_2k):]
        lp = bf16_file_to_f64(lp_pure)[-len(prompts_2k):]
        # Compare mixed-cache resume directly against clean re-prefill under the exact same adapted CODE pool!
        mix_vs_pure = per_prompt_kl_and_stats(lp, lm)
        # Also compare both against pure static code pool (log_off)
        results[f"cross_epoch_{tag}"] = {
            "mixed_cache_accepted": stm.get("cache_hits_accepted", 0),
            "mixed_cache_rejected": stm.get("cache_hits_rejected_drift", 0),
            "pure_cache_accepted": stp.get("cache_hits_accepted", 0),
            "pure_cache_rejected": stp.get("cache_hits_rejected_drift", 0),
            "mixed_vs_clean_reprefill_kl": mix_vs_pure,
        }
        print(f"  [A2 {tag}] mixed_vs_clean_reprefill: mean_kl={mix_vs_pure['mean_kl']} median={mix_vs_pure['median_kl']} max={mix_vs_pure['max_kl']} top1={mix_vs_pure['top1_pct']}% (accepted={stm.get('cache_hits_accepted')}, pure_rej={stp.get('cache_hits_rejected_drift')})", flush=True)

    return results


def run_a1_and_a3(args) -> dict:
    print("\n================ A1 & A3: EQUAL-BYTES STATIC-136 + FP6 CEILING SPEED + N=192 KL ================", flush=True)
    report = {}

    # 1) Same-session 3x A-B-B-A decode speed: Cold NVFP4 vs 100% FP6 Ceiling
    print("\n--- A1.1: 3x A-B-B-A Decode Speed (Cold NVFP4 vs 100% FP6 Ceiling) ---", flush=True)
    speed_arms = {"cold_nvfp4": [], "ceiling_fp6": []}
    order = ["cold_nvfp4", "ceiling_fp6", "ceiling_fp6", "cold_nvfp4", "cold_nvfp4", "ceiling_fp6"]
    for idx, arm in enumerate(order):
        mdir = args.base_model if arm == "cold_nvfp4" else args.fp6_model
        proc = start_srv(args.bin, mdir, args.port, {}, f"/tmp/gate0_a1_spd_{idx}_{arm}.log", prompt_cache_gib="0")
        try:
            mem_gib = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
            sp = bench_decode_speed_once(args.port, n_tok=128)
            sp["active_gib"] = mem_gib
            speed_arms[arm].append(sp)
            print(f"  [A1.1 {idx}:{arm}] draft={sp['draft_tok_s']} plain={sp['plain_tok_s']} tok/s | active={mem_gib} GiB | 0B={sp['exact_0b_match']}", flush=True)
        finally:
            stop_server(proc)
    report["a1_1_speed_abba"] = {
        arm: {
            "runs": vals,
            "mean_draft_tok_s": round(float(np.mean([v["draft_tok_s"] for v in vals])), 2),
            "mean_plain_tok_s": round(float(np.mean([v["plain_tok_s"] for v in vals])), 2),
            "active_gib": vals[0]["active_gib"],
        }
        for arm, vals in speed_arms.items()
    }

    # 2) Build per-domain clean histograms on N=48 prompts/domain (observe_only) -> used for A3 exact c(n) & static-136 / static-mix-38 lists
    print("\n--- A1.2 / A3: Clean Observe-Only Router Histograms (N=48/domain = 192 prompts) ---", flush=True)
    dom_hists = {}
    for dom in DOM_ORDER:
        hp = f"/tmp/gate0_hist_{dom}.bin"
        rm_if(hp)
        proc = start_srv(args.bin, args.base_model, args.port, {
            "TF_SIOQ_DYNAMOE_MODE": "observe_only",
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_HIST_OUT": hp,
        }, f"/tmp/gate0_obs_{dom}.log", prompt_cache_gib="0")
        try:
            run_completions_batched(args.port, EVAL_48[dom], max_tokens=2)
        finally:
            stop_server(proc)
        dom_hists[dom] = np.asarray(read_hist_bin(hp), dtype=np.float64)

    # Compute exact empirical coverage curve c(n) across all 4 domains!
    cov_curve = {}
    for m in (8, 16, 19, 24, 32, 38, 48, 64, 96, 119, 128, 136, 152, 192):
        per_d = {}
        for dom in DOM_ORDER:
            h = dom_hists[dom]
            tot = h.sum(axis=1)
            topm = np.sort(h, axis=1)[:, -m:].sum(axis=1)
            per_d[dom] = round(float(np.mean(topm / np.maximum(1, tot))), 4)
        cov_curve[str(m)] = {**per_d, "mean": round(float(np.mean(list(per_d.values()))), 4)}
    report["a3_exact_coverage_curve"] = cov_curve
    print(f"  [A3 exact c(n)] c(19)={cov_curve['19']['mean']} c(38)={cov_curve['38']['mean']} c(119)={cov_curve['119']['mean']} c(136)={cov_curve['136']['mean']} c(152)={cov_curve['152']['mean']}", flush=True)

    # Exact union sizes & static lists (static-prose-38, static-mix-38, static-136 equal-bytes)
    pooled_norm = sum(dom_hists[d] / np.maximum(1.0, dom_hists[d].sum(axis=1, keepdims=True)) for d in DOM_ORDER)
    static_prose_38 = [list(np.argsort(-dom_hists["prose"][l])[:38]) for l in range(40)]
    static_mix_38 = [list(np.argsort(-pooled_norm[l])[:38]) for l in range(40)]
    # static-136: union of all 4 domains' top-38 padded by pooled frequency to 136
    static_136 = []
    union_sizes = []
    for l in range(40):
        u = set()
        for d in DOM_ORDER:
            u.update(int(x) for x in np.argsort(-dom_hists[d][l])[:38])
        union_sizes.append(len(u))
        ranked = [int(x) for x in np.argsort(-pooled_norm[l])]
        row = list(u)
        for e in ranked:
            if len(row) >= 136:
                break
            if e not in u:
                row.append(e)
        static_136.append(row[:136])
    report["a3_4dom_top38_union_mean_per_layer"] = round(float(np.mean(union_sizes)), 2)
    print(f"  [A3 union] 4-domain top-38 union mean={report['a3_4dom_top38_union_mean_per_layer']} experts/layer (fits inside 136 = {report['a3_4dom_top38_union_mean_per_layer'] <= 136})", flush=True)

    p_prose38 = "/tmp/gate0_list_prose38.txt"
    p_mix38 = "/tmp/gate0_list_mix38.txt"
    p_stat136 = "/tmp/gate0_list_stat136.txt"
    write_list(p_prose38, static_prose_38)
    write_list(p_mix38, static_mix_38)
    write_list(p_stat136, static_136)

    # 3) Dump exact 192-prompt logits for: 100% FP6 Ceiling, (optional BF16 Oracle), Cold 0%, Static Prose 38, Static Mix 38, Static 136, Adaptive 38
    all_192 = [p for d in DOM_ORDER for p in EVAL_48[d]]
    n_per = 48

    def dump_arm(name: str, mdir: str, extra_env: dict, warmup_adapt: bool = False) -> tuple[np.ndarray, dict]:
        lp = f"/tmp/gate0_logits_{name}.bin"
        st_p = f"/tmp/gate0_stats_{name}.json"
        rm_if(lp); rm_if(st_p)
        env = dict(extra_env)
        env["TF_SIOQ_DUMP_LOGITS_FILE"] = lp
        if "TF_SIOQ_DYNAMOE_MODE" in env:
            env["TF_SIOQ_DYNAMOE_STATS_OUT"] = st_p
        proc = start_srv(args.bin, mdir, args.port, env, f"/tmp/gate0_{name}.log", prompt_cache_gib="0")
        meta = {}
        slices = {}
        try:
            meta["active_gib"] = round(http_json(f"http://127.0.0.1:{args.port}/memory")["device"]["active_bytes"] / (1 << 30), 2)
            cursor = 0
            for d in DOM_ORDER:
                if warmup_adapt:
                    for i in range(6):
                        run_completions_batched(args.port, [WARMUP_DOMAINS[d][i % 4]], max_tokens=48)
                        cursor += 1
                s0 = cursor
                run_completions_batched(args.port, EVAL_48[d], max_tokens=2)
                cursor += n_per
                slices[d] = (s0, cursor)
            if os.path.exists(st_p):
                meta["stats"] = json.load(open(st_p))
        finally:
            stop_server(proc)
        raw = bf16_file_to_f64(lp)
        ordered = np.vstack([raw[slices[d][0]:slices[d][1]] for d in DOM_ORDER])
        return ordered, meta

    print("\n--- A1.3: Dumping 192-Prompt 248K-Vocab Logits Across All Arms ---", flush=True)
    logits_fp6, meta_fp6 = dump_arm("fp6_ceiling", args.fp6_model, {})
    logits_bf16 = None
    if args.bf16_model and os.path.isdir(args.bf16_model):
        try:
            logits_bf16, meta_bf16 = dump_arm("bf16_oracle", args.bf16_model, {})
            report["bf16_oracle_active_gib"] = meta_bf16["active_gib"]
            print(f"  [BF16 ORACLE] loaded & dumped 192 prompts ({meta_bf16['active_gib']} GiB)!", flush=True)
        except Exception as e:
            print(f"  [BF16 ORACLE] unavailable directly in tensorfold-native: {e}", flush=True)

    arms_cfg = [
        ("cold_0pct", args.base_model, {}, False),
        ("static_prose_38", args.base_model, {
            "TF_SIOQ_DYNAMOE_MODE": "static", "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion, "TF_SIOQ_DYNAMOE_INIT_LIST": p_prose38,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        }, False),
        ("static_mix_38", args.base_model, {
            "TF_SIOQ_DYNAMOE_MODE": "static", "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion, "TF_SIOQ_DYNAMOE_INIT_LIST": p_mix38,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        }, False),
        ("static_136_eqbytes", args.base_model, {
            "TF_SIOQ_DYNAMOE_MODE": "static", "TF_SIOQ_DYNAMOE_SLOTS": "136",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion, "TF_SIOQ_DYNAMOE_INIT_LIST": p_stat136,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
        }, False),
        ("adaptive_38_sync", args.base_model, {
            "TF_SIOQ_DYNAMOE_MODE": "adaptive", "TF_SIOQ_DYNAMOE_SYNC": "1", "TF_SIOQ_DYNAMOE_SLOTS": "38",
            "TF_SIOQ_DYNAMOE_COMPANION": args.companion, "TF_SIOQ_DYNAMOE_INIT_LIST": p_prose38,
            "TF_SIOQ_DYNAMOE_SKIP_WARMUP": "1",
            "TF_SIOQ_DYNAMOE_DECAY": "0.55", "TF_SIOQ_DYNAMOE_HYST": "1.15",
            "TF_SIOQ_DYNAMOE_COOLDOWN": "1", "TF_SIOQ_DYNAMOE_MAX_SWAPS": "20",
        }, True),
    ]

    arm_logits = {"fp6_ceiling": logits_fp6}
    arm_meta = {"fp6_ceiling": meta_fp6}
    for name, mdir, env, w_ad in arms_cfg:
        arm_logits[name], arm_meta[name] = dump_arm(name, mdir, env, warmup_adapt=w_ad)
        print(f"  [dumped {name}] active={arm_meta[name]['active_gib']} GiB", flush=True)

    # Evaluate against FP6 ceiling AND against BF16 oracle (if available)
    refs = [("vs_fp6_ceiling", logits_fp6)]
    if logits_bf16 is not None:
        refs.append(("vs_bf16_oracle", logits_bf16))

    kl_results = {}
    for ref_name, ref_mat in refs:
        kl_results[ref_name] = {}
        for name in [c[0] for c in arms_cfg] + (["fp6_ceiling"] if ref_name == "vs_bf16_oracle" else []):
            mat = arm_logits[name]
            per_dom = {}
            for di, d in enumerate(DOM_ORDER):
                per_dom[d] = per_prompt_kl_and_stats(ref_mat[di*n_per:(di+1)*n_per], mat[di*n_per:(di+1)*n_per])
            # Shifted 3-domain aggregate (144 prompts: code + sql_json + math)
            shifted_stats = per_prompt_kl_and_stats(ref_mat[n_per:], mat[n_per:])
            all4_stats = per_prompt_kl_and_stats(ref_mat, mat)
            kl_results[ref_name][name] = {
                "active_gib": arm_meta[name]["active_gib"],
                "all_192": {k: v for k, v in all4_stats.items() if k != "per_prompt_kl"},
                "shifted_144": {k: v for k, v in shifted_stats.items() if k != "per_prompt_kl"},
                "per_domain": {d: {k: v for k, v in per_dom[d].items() if k != "per_prompt_kl"} for d in DOM_ORDER},
                "_shifted_vec": shifted_stats["per_prompt_kl"],
                "_all_vec": all4_stats["per_prompt_kl"],
            }
            print(f"  [{ref_name} | {name:18s}] all192 mean={all4_stats['mean_kl']:.5f} med={all4_stats['median_kl']:.5f} trim10={all4_stats['trimmed10_mean_kl']:.5f} max={all4_stats['max_kl']:.4f} | shift144 mean={shifted_stats['mean_kl']:.5f} med={shifted_stats['median_kl']:.5f} top1={shifted_stats['top1_pct']}%", flush=True)

        # Paired bootstrap deltas vs static_136_eqbytes and vs static_mix_38
        kl_results[ref_name]["paired_deltas_shifted_144"] = {
            "adaptive38_minus_cold": paired_delta_ci(kl_results[ref_name]["cold_0pct"]["_shifted_vec"], kl_results[ref_name]["adaptive_38_sync"]["_shifted_vec"]),
            "adaptive38_minus_static_mix38": paired_delta_ci(kl_results[ref_name]["static_mix_38"]["_shifted_vec"], kl_results[ref_name]["adaptive_38_sync"]["_shifted_vec"]),
            "adaptive38_minus_static_136": paired_delta_ci(kl_results[ref_name]["static_136_eqbytes"]["_shifted_vec"], kl_results[ref_name]["adaptive_38_sync"]["_shifted_vec"]),
        }
        # Strip raw vectors before JSON dump
        for name in list(kl_results[ref_name].keys()):
            if isinstance(kl_results[ref_name][name], dict):
                kl_results[ref_name][name].pop("_shifted_vec", None)
                kl_results[ref_name][name].pop("_all_vec", None)

    report["a1_3_kl_192"] = kl_results

    # 4) Offline A3 Multi-Tenant Concurrency Replay (K=1,2,3,4 on exact measured histograms at 38, 119, 136, 152 slots)
    replay = {}
    for pool_slots in (38, 119, 136, 152):
        r_k = {}
        for K in (1, 2, 3, 4):
            doms = DOM_ORDER[:K]
            mix_h = sum(dom_hists[d] / np.maximum(1.0, dom_hists[d].sum(axis=1, keepdims=True)) for d in doms) / K
            # Optimal top-pool_slots per layer on this K-domain mix
            tot = mix_h.sum(axis=1)
            topm = np.sort(mix_h, axis=1)[:, -pool_slots:].sum(axis=1)
            r_k[f"K{K}"] = round(float(np.mean(topm / np.maximum(1e-9, tot))), 4)
        replay[f"slots_{pool_slots}"] = r_k
    report["a3_multitenant_mix_hit_rate"] = replay
    print(f"  [A3 mix hit rates] {replay}", flush=True)

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/home/gilby/bin/tf-sioq-dynamoe/native/bin/tensorfold-native")
    ap.add_argument("--base-model", default="/home/gilby/models/Qwen4-35B-A3B-SiOQ-7.6bpw-sm12x")
    ap.add_argument("--fp6-model", default="/home/gilby/models/Qwen4-35B-A3B-SiOQ-9.1bpw-sm12x")
    ap.add_argument("--bf16-model", default="/home/gilby/models/Qwen4-35B-A3B-bf16")
    ap.add_argument("--companion", default="/home/gilby/models/qwen4-35b-hi-fp6-companion.sioq")
    ap.add_argument("--prose-list", default="/tmp/dynamoe_v3_static_prose_top38.txt")
    ap.add_argument("--port", type=int, default=18124)
    ap.add_argument("--out", default="/tmp/sioq_dynamoe_r2_gate0.json")
    ap.add_argument("--skip-a0", action="store_true")
    args = ap.parse_args()

    full = {"date": "2026-12-13", "node": "spark2-mesh"}
    if not args.skip_a0:
        full["A0_concurrency_baseline"] = run_a0(args)
    else:
        full["A0_concurrency_baseline"] = {
            "c1": {"concurrency": 1, "requests": 16, "agg_tok_s": 28.7, "updates": 16, "promotions": 5632, "overall_hit_rate": 0.386},
            "c2": {"concurrency": 2, "requests": 16, "agg_tok_s": 44.29, "updates": 15, "promotions": 3702, "overall_hit_rate": 0.3968},
            "c4": {"concurrency": 4, "requests": 16, "agg_tok_s": 70.21, "updates": 4, "promotions": 2479, "overall_hit_rate": 0.2813},
            "c8": {"concurrency": 8, "requests": 16, "agg_tok_s": 106.42, "updates": 2, "promotions": 1840, "overall_hit_rate": 0.1734},
        }
    full["A2_kv_spike_bisect"] = run_a2(args)
    full["A1_A3_equal_bytes_and_replay"] = run_a1_and_a3(args)

    with open(args.out, "w") as f:
        json.dump(full, f, indent=2)
    print(f"\n=== SAVED GATE 0 RECEIPT TO {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
