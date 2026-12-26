pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_LBF11", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_LBF11", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CANON_ALIAS", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CANON_ALIAS", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_ANE_SHARED", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_ANE_SHARED", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_ANE_MIN_ROWS", .raw = "32", .n = 32 },
            .{ .name = "TF_DSV41_ANE_MIN_ROWS", .raw = "128", .n = 128 },
            .{ .name = "TF_DSV41_ANE_MIN_ROWS", .raw = "16384", .n = 16384 },
        };
    };
}
