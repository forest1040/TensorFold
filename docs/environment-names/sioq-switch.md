# SiOQ-Switch environment names

Opt-in switches for the SiOQ-Switch multi-model scheduler, deferred-munmap standby pool, KV park, and sandboxed LoRA
bank. See [Environment validation](../environment.md) for accepted values and the [inventory](../environment-names.md)
for scopes and auditing.

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_SIOQ_KEEP_PAGE_CACHE` | release, tool, test | other |
| `TF_SIOQ_KV_DIR` | release, tool, test | loads, writes |
| `TF_SIOQ_LORA_BANK_DIR` | release, tool, test | loads |
| `TF_SIOQ_RESIDENCY_SLOTS` | release, tool, test | other |
| `TF_SIOQ_STANDBY_CAP_GB` | release, tool, test | other |
