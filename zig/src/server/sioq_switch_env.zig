//! Strict opt-in configuration reader for SiOQ-Switch environment variables.
const env = @import("sys").environment;

pub const Error = env.Error;

pub const Config = struct {
    residency_slots: u32 = 1,
    keep_page_cache: bool = false,
    standby_cap_gb: ?f64 = null,
    kv_dir: ?[]const u8 = null,
    lora_bank_dir: ?[]const u8 = null,

    /// True only when at least one opt-in SiOQ-Switch setting is explicitly enabled.
    pub fn enabled(self: Config) bool {
        return self.residency_slots > 1 or
            self.keep_page_cache or
            self.standby_cap_gb != null or
            self.kv_dir != null or
            self.lora_bank_dir != null;
    }
};

/// Reads and validates all registered `TF_SIOQ_*` switch settings from the process environment.
pub fn load() Error!Config {
    return .{
        .residency_slots = try env.read(u32, "TF_SIOQ_RESIDENCY_SLOTS", 1),
        .keep_page_cache = try env.read(bool, "TF_SIOQ_KEEP_PAGE_CACHE", false),
        .standby_cap_gb = try env.read(?f64, "TF_SIOQ_STANDBY_CAP_GB", null),
        .kv_dir = try env.path("TF_SIOQ_KV_DIR", env.rawText("TF_SIOQ_KV_DIR")),
        .lora_bank_dir = try env.path("TF_SIOQ_LORA_BANK_DIR", env.rawText("TF_SIOQ_LORA_BANK_DIR")),
    };
}

/// Returns whether any opt-in SiOQ-Switch setting activates the scheduler.
pub fn anyEnabled() Error!bool {
    return (try load()).enabled();
}
