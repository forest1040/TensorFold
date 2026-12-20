//! Valid parse cases for opt-in SiOQ-Switch environment rules.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_SIOQ_RESIDENCY_SLOTS", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_RESIDENCY_SLOTS", .raw = "2", .n = 2 },
            .{ .name = "TF_SIOQ_RESIDENCY_SLOTS", .raw = "4", .n = 4 },
            .{ .name = "TF_SIOQ_KEEP_PAGE_CACHE", .raw = "0", .n = 0 },
            .{ .name = "TF_SIOQ_KEEP_PAGE_CACHE", .raw = "1", .n = 1 },
            .{ .name = "TF_SIOQ_STANDBY_CAP_GB", .raw = "64.5", .n = @bitCast(@as(f64, 64.5)) },
            .{ .name = "TF_SIOQ_KV_DIR", .raw = "cache/sioq-kv", .n = 0 },
            .{ .name = "TF_SIOQ_LORA_BANK_DIR", .raw = "adapters/bank", .n = 0 },
        };
    };
}
