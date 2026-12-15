# SiOQ-Switch: Zero-Proxy Multi-Model Hot-Swap & Live LoRA Bank

SiOQ-Switch turns a single `tensorfold-native` server into a multi-model serving node for `.sioq` checkpoints across **Apple Silicon (Metal 4.1 NAX)**, **NVIDIA Blackwell / DGX Spark (`sm_121`)**, **NVIDIA Volta (`sm_70`)**, and **AMD Strix Halo (`gfx1151` HIP)**.

Requests arrive on standard OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`), or Responses (`/v1/responses`) endpoints with any allowlisted `"model"` name (or mounted LoRA adapter alias). The native Zig `BW-UMB` scheduler batches requests for the active model, switches automatically when another allowlisted `.sioq` model is requested, preserves KV caches in `/dev/shm` or NVMe across evictions, and mounts rank-2 LoRA adapters onto the GPU live without recapturing CUDA graphs.

> **Container Compatibility:** SiOQ-Switch is 100% engine/server work — it requires **no changes** to the `.sioq` v0.9 binary container format and **no model repacking**.

---

## Quick Start

```bash
# Serve Model A and allow hot-switching to Model B (both must be .sioq checkpoints)
TF_SIOQ_RESIDENCY_SLOTS=1 \
TF_SIOQ_KEEP_PAGE_CACHE=1 \
TF_SIOQ_KV_DIR=/dev/shm/sioq-kv \
TF_SIOQ_LORA_BANK_DIR=/srv/lora-bank \
tensorfold-native serve /models/Model-A-SiOQ \
  --allow-switch /models/Model-B-SiOQ \
  --host 0.0.0.0 --port 8080 --context 16384
```

Set `TF_SIOQ_RESIDENCY_SLOTS=2` when both models fit in VRAM/RAM simultaneously for **1–2 ms** co-resident `N6` wave-boundary switches.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TF_SIOQ_RESIDENCY_SLOTS` | `1` | Number of resident model slots (`1` = evict-and-reload with `0 B` residual guarantee; `2+` = co-resident pool with `1–2 ms` `N6` wave-boundary pause/resume switching). |
| `TF_SIOQ_KEEP_PAGE_CACHE` | `0` | Set `1` to keep clean `.sioq` pages warm across `SLOTS=1` switches: disables Linux `O_DIRECT` / `MADV_DONTNEED`, and enables the Apple Silicon deferred-`munmap` UBC standby pool (`85%` RAM LRU cap, `0 B` wired GPU memory on eviction). |
| `TF_SIOQ_STANDBY_CAP_GB` | `85% RAM` | Optional explicit GiB cap for the Apple Silicon deferred-`munmap` UBC standby pool (`zig/src/metal/sioq_standby.zig`). |
| `TF_SIOQ_KV_DIR` | unset | Directory (recommended `/dev/shm/sioq-kv` on Linux) for lossless conversation KV-park persistence across `SLOTS=1` evictions. Auto-enables `learn_conversations` + `spill=.finish` with a `0.25 GiB` disk floor, and gracefully falls back to metadata-only KV park on families without disk imprint support (e.g., Metal `Inkling-2-Mini`). |
| `TF_SIOQ_LORA_BANK_DIR` | unset | Sandboxed directory containing `<alias>.safetensors` rank-2 adapter files for live `W1` multi-adapter mounting. Path traversal (`..`, `/`, symlinks outside the bank dir) is rejected (`404`). |
| `TF_METAL_WIRED_CAP_GB` | `70% RAM` | Optional macOS wired-memory ceiling override (clamped by `device.maxWorkingSet()` and `iogpu.wired_limit_mb`). |
| `TF_CUDA_SYNC_LAUNCH` | `0` | Debug hook: synchronizes after each CUDA kernel launch to isolate illegal-address faults with zero overhead when unset. |

---

## HTTP API & Authentication Scopes

All `/v1/sioq/*` and `/v1/switch*` routes enforce `--api-key` / `--api-key-file` scopes ([`auth_scope.zig`](../zig/src/server/auth_scope.zig)) and keyless loopback-only guards ([`keyless_local.zig`](../zig/src/server/keyless_local.zig)):

| Method & Route | Required Key Scope | Keyless Policy | Purpose |
|---|---|---|---|
| `GET /v1/sioq/switch/cost?model=<id>` | `[read]`, `[admin]`, or unscoped | Allowed | Zero-side-effect routing quote: `resident`, `est_switch_ms`, `switch_epoch`, `as_of_ms`, `residual_bytes`, `inflight`, `queued`. |
| `GET /v1/sioq/switch/stats` | `[read]`, `[admin]`, or unscoped | Allowed | Scheduler telemetry: `switches`, `switch_history`, `n6_pauses`, `n6_resumes`, `kv_park_evictions`, `kv_park_restores`, `fast_fails_503`. |
| `GET /v1/sioq/adapters` | `[read]`, `[admin]`, or unscoped | Allowed | List mounted `W1` LoRA adapters and GPU slot bindings. |
| `POST /v1/switch` | Explicit `[switch]` or `[admin]` | Loopback only | Manual model swap with `N2` never-strand rollback. |
| `POST /v1/switch/prefetch` | Explicit `[switch]` or `[admin]` | Loopback only | Trigger asynchronous `MADV_WILLNEED` page-cache prefetch. |
| `POST /v1/sioq/switch/config` | Explicit `[switch]` or `[admin]` | Loopback only | Live update of BW-UMB policy (`kappa`, `max_preempts`). |
| `POST /v1/sioq/adapters/load` | Explicit `[switch]` or `[admin]` | Loopback only | Live GPU upload of `<bank_dir>/<alias>.safetensors` into fixed-address `Rank2BankSlot` (`0` CUDA graph recaptures). Body: `{"alias":"...","base_model":"...","file":"<alias>.safetensors"}`. |
| `DELETE /v1/sioq/adapters/<alias>` | Explicit `[switch]` or `[admin]` | Loopback only | Unmount adapter and clear GPU slot (`0` KV bleed). |

> **Addressing mounted adapters:** Once mounted under `"alias": "my-lora"`, clients send normal inference requests with `"model": "my-lora"`. Per-slot KV cache salting guarantees zero KV bleed between base (`slot 0`) and adapter (`slot 1..15`) even inside the same concurrent batch.

---

## Building Per Hardware Target

| Target | Build Command | Notes |
|---|---|---|
| **Apple Silicon (Metal 4.1 NAX)** | `zig build native -Doptimize=fast --prefix ~/bin/tf-sioq-switch` | Output: `native/bin/tensorfold-native`. Includes deferred-`munmap` UBC standby (`mtl.sioq_standby`). |
| **NVIDIA DGX Spark (`sm_121`)** | `zig build native -Dsm=121 -Dflashnext-qwen4-moe=true -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix ~/bin/tf-sioq-switch` | Enables 16-thread double-buffered async pinned `cuMemcpyHtoDAsync_v2` and live `W1` rank-2 CUDA bank. |
| **NVIDIA Tesla V100 (`sm_70`)** | `zig build -Dgpu=sm_70 -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix ~/bin/tf-sioq-switch-sm70` | **Important:** Always use `-Dgpu=sm_70` (not `-Dsm=70`) so `built_sm = 70` and QPN2 / `decode_columns=32` paths compile cleanly for cross-family `Qwen4 ↔ Inkling-2-Mini`. |
| **AMD Strix Halo (`gfx1151` HIP)** | `zig build -Dgpu=gfx1151 -Dhipcc=/opt/rocm/bin/hipcc -Doptimize=fast --prefix ~/bin/tf-sioq-switch-hip` | Output: `native-hip/bin/tensorfold-native`. Includes HIP `Rank2Device` live LoRA mount and HIP disk KV-park `.rows` serialization. |

---

## Flint-1.1 Sidecar Integration (Volta / Cluster Routing)

For `Flint-1.1-SiOQ` served via [`engines/flint_sioq/flint_openai_server.py`](../engines/flint_sioq/flint_openai_server.py), the server exposes the same `/v1/sioq/switch/cost` and `/v1/sioq/switch/stats` JSON contract so multi-node routers (such as `cc-router`'s `sioq-cost-router.mjs`) can route across `Qwen4`, `Inkling-2-Mini`, `GLM-5.3-Flash`, and `Flint-1.1` uniformly:

```bash
CUDA_VISIBLE_DEVICES=0 python3 engines/flint_sioq/flint_openai_server.py \
  --lib /models/volta-sioq/flint/bin/libflint_sioq_sm70.so \
  --model /models/volta-sioq/models/Flint-1.1-SiOQ-L0-sm70 \
  --dflash /models/volta-sioq/models/Flint-DFlash2-SiOQ-5.2bpw-sm70 \
  --model-name Flint-1.1-SiOQ-L0-sm70 \
  --host 0.0.0.0 --port 8096 --ctx 16384 --tp 1
```

---

## Verified Hardware Performance & Soak Results

| Platform | Workload | Warm Switch Latency (`SLOTS=1`) | `SLOTS=2` (`N6`) | Live LoRA Mount | `/dev/shm` KV-Park Restore | 20-Cycle Concurrent Soak |
|---|---|---|---|---|---|---|
| **Apple M5 Ultra 256 GB (Metal NAX)** | `GLM-5.3-Flash (164 GiB)` ↔ `Inkling-2-Mini (17 GiB)` | **`6.53 s`** p50 (`164 GiB` GLM via deferred-`munmap`, down from `32.3 s` SSD) / **`8.14 s`** (`17 GiB` Inkling) | — | — | `TF_SIOQ_KV_DIR` graceful cross-family boot | `47` switches, `90` reqs, `100%` SHA parity, `0 B` residual, `0` FD leak |
| **AMD Strix Halo (`gfx1151` HIP)** | `Qwen4-35B mix6` ↔ `4bit` | **`4.36–4.52 s`** switch (**`5.11–5.16 s`** p50 first-req, down from `25.1 s`) | **`1–2 ms`** | **`14.0 ms`** (`gpu_mounted=true`, `0` KV bleed) | **`1,920 / 1,942`** tok (`98.9%`, `110 MiB` saved `47 ms`, restored `37 ms`) | `45` switches, `88` reqs, `100%` SHA parity, `0 B` residual, `0` FD leak |
| **NVIDIA DGX Spark GB10 (`sm_121`)** | `Qwen4-35B 7.6bpw` ↔ `9.1bpw` | **`16.51 s`** p50 (`9.1bpw`) / **`19.70 s`** p50 (`7.6bpw`) | **`1 ms`** | **`2.20–2.89 ms`** (`gpu_mounted=true`, `0` graph recaptures, `0` KV bleed) | **`1,938 / 1,943`** tok (`99.7%`, bit-identical SHA) | `39` switches, `84` reqs, `4/4` live LoRA churns, `100%` SHA parity, `0 B` residual, `fd_delta +1` |
| **NVIDIA Tesla V100-32GB (`sm_70`)** | `Qwen4-4.5bpw` ↔ `Inkling-2-Mini-L0` (+ `Flint-1.1`) | **`17.07 s`** (`→ Inkling`) / **`24.98 s`** (`→ Qwen4`, down from `58–62 s`) | — | **`58.2 ms`** (`0` graph recaptures, KV salt isolated) | **`1,938 / 1,942`** tok (`99.8%`, `109 MiB` in `60 ms`, `TTFT 91 ms`) | `Flint-1.1 + DFlash2` (`tp=1`) loaded in `7.16 s`, `/v1/sioq/switch/cost` `1.0 ms` |
