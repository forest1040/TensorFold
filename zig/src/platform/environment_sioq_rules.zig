//! Opt-in SiOQ-Switch server environment rules (all default-off).
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_SIOQ_RESIDENCY_SLOTS", .scope = .common, .kind = .u32, .min = 1, .max = 4, .forms = "max resident .sioq model slots from 1 to 4 (default 1)" },
    .{ .name = "TF_SIOQ_KEEP_PAGE_CACHE", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 enables deferred-munmap UBC standby pool on macOS; default 0)" },
    .{ .name = "TF_SIOQ_STANDBY_CAP_GB", .scope = .common, .kind = .positive_real, .max = 8192, .forms = "a positive finite GiB cap up to 8192 for the macOS standby pool (default 85% RAM)" },
    .{ .name = "TF_SIOQ_KV_DIR", .scope = .common, .kind = .path, .forms = "a directory path without control characters for KV park persistence" },
    .{ .name = "TF_SIOQ_LORA_BANK_DIR", .scope = .common, .kind = .path, .forms = "a directory path without control characters for sandboxed LoRA adapter files" },
};
