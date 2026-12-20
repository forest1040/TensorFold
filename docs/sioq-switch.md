# SiOQ-Switch server extension

SiOQ-Switch extends `--allow-switch` with an opt-in, default-off multi-model scheduler for `.sioq` checkpoints,
predictive read-ahead prefetching, a macOS deferred-munmap standby pool, bounded host-RAM KV park tracking, and a
sandboxed virtual-model LoRA bank. When none of the `TF_SIOQ_*` variables below are set, the scheduler stays off and
`model_switch*` keeps `main`'s existing behavior unchanged.

## Environment variables

All settings are validated through `zig/src/platform/environment_sioq_rules.zig`. Malformed values are refused by name.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TF_SIOQ_RESIDENCY_SLOTS` | `1` | Max resident `.sioq` model slots (`1` to `4`). |
| `TF_SIOQ_KEEP_PAGE_CACHE` | `0` | Set `1` to enable the deferred-munmap UBC standby pool on macOS. |
| `TF_SIOQ_STANDBY_CAP_GB` | `85% RAM` | Optional positive finite GiB cap (up to `8192`) for the standby pool. |
| `TF_SIOQ_KV_DIR` | unset | Optional directory for KV park persistence across evictions. |
| `TF_SIOQ_LORA_BANK_DIR` | unset | Optional sandboxed directory for `<alias>.safetensors` adapter files. |

## HTTP routes and scopes

All `/v1/sioq/*` and `/v1/switch/prefetch` routes enforce `--api-key` / `--api-key-file` scopes
([`auth_scope.zig`](../zig/src/server/auth_scope.zig)) and keyless loopback-only checks
([`keyless_local.zig`](../zig/src/server/keyless_local.zig)).

| Method & Route | Key Scope | Keyless Policy | Purpose |
| --- | --- | --- | --- |
| `GET /v1/sioq/switch/cost` | `[read]`, `[admin]`, or unscoped | Allowed | Zero-side-effect routing quote with resident model, queue depth, switch ETA, and epoch. |
| `GET /v1/sioq/switch/stats` | `[read]`, `[admin]`, or unscoped | Allowed | Scheduler counters and circular ring buffer of recent switches. |
| `GET /v1/sioq/adapters` | `[read]`, `[admin]`, or unscoped | Allowed | List mounted adapter slots and digest prefixes. |
| `POST /v1/switch/prefetch` | Explicit `[switch]` or `[admin]` | Loopback only | Bounded background read-ahead over allowlisted `.sioq` shards. |
| `POST /v1/sioq/switch/config` | Explicit `[switch]` or `[admin]` | Loopback only | Update scheduler policy, dwell multiplier `kappa`, `fail_fast_503`, `evict_ratio_guard`, or pin. |
| `POST /v1/sioq/adapters/load` | Explicit `[switch]` or `[admin]` | Loopback only | Validate and mount an adapter strictly inside `TF_SIOQ_LORA_BANK_DIR` (refuses traversal and symlink escapes with `404`; requires `cache_salt`). |
| `DELETE /v1/sioq/adapters/{alias}` | Explicit `[switch]` or `[admin]` | Loopback only | RCU unmount of a mounted adapter alias. |

## Security invariants

- Adapter alias resolution rejects `..`, path separators, and symlinks resolving outside `TF_SIOQ_LORA_BANK_DIR`.
- Adapter KV salts derive from the immutable SHA-256 content digest, operator kind, and rank, never the mutable slot id.
- Adapter mounting fails closed with HTTP `501` when the active backend does not advertise `cache_salt`.
- Mutating switch and adapter routes require explicit `[switch]` or `[admin]` scopes on keyed servers and direct loopback
  callers on keyless servers.
- Unset `TF_SIOQ_*` variables leave `srv.switch_sched` null and keep every existing route and wire format unchanged.
