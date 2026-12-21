//! Weight placement over one CUDA driver and the same stream that owns this engine's inference commands.
const std = @import("std");
pub fn Backend(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const Buffer = cuda.DeviceBuffer;
        pub const supports_fitq = @hasDecl(cuda, "fitq");
        pub const supports_sioq = @hasDecl(cuda, "sioq_hi6_lut64");
        pub const Mapped = struct { host: cuda.HostBuffer, buffer: Buffer };
        pub const Stage = struct {
            slot: usize,
            ptr: [*]u8,
            pub fn contents(self: Stage) [*]u8 {
                return self.ptr;
            }
        };
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        context: ?*const cuda.Context = null,
        uncertain: std.atomic.Value(bool) = .init(false),
        projection: ?@import("cuda_projection_memory.zig").Plan = null,
        stage_slots: [2]cuda.copy_source.Stage = .{ .{}, .{} },
        stage_next: usize = 0,
        pub fn healthy(self: *const Self) bool {
            return !self.uncertain.load(.acquire);
        }
        pub fn checkHealthy(self: *const Self) !void {
            if (!self.healthy()) return error.Qwen4UnprovedCompletion;
        }
        pub fn poison(self: *Self) void {
            self.uncertain.store(true, .release);
        }
        pub fn drainContext(self: *Self) !void {
            try self.enter();
            try self.driver.synchronize();
        }
        /// Every entry can run on a different lane worker; copy-source custody uses this same current context.
        pub fn enter(self: *Self) !void {
            try self.checkHealthy();
            const context = self.context orelse return error.Qwen4ContextMissing;
            if (context.d != self.driver or self.stream.d != self.driver) return error.Qwen4DeviceContext;
            try context.makeCurrent();
        }
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(self: *Self, n: usize) !Buffer {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            return Buffer.alloc(self.driver, n);
        }
        pub fn zero(self: *Self, b: Buffer, offset: usize, n: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or b.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or n > b.len - offset) return error.Qwen4StateRange;
            if (n == 0) return;
            try self.driver.check(self.driver.api.cuMemsetD8Async(try b.at(offset), 0, n, self.stream.handle), "qwen4 state zero");
        }
        pub fn copy(self: *Self, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver or from.d != self.driver) return error.Qwen4DeviceContext;
            if (to_offset > to.len or n > to.len - to_offset or from_offset > from.len or n > from.len - from_offset) return error.Qwen4StateRange;
            if (n == 0) return;
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(try to.at(to_offset), try from.at(from_offset), n, self.stream.handle), "qwen4 state copy");
        }
        /// Single async 2D D2D copy for strided column packing (replaces per-row copy loops).
        pub fn copy2D(self: *Self, to: Buffer, to_offset: usize, dst_pitch: usize, from: Buffer, from_offset: usize, src_pitch: usize, width: usize, height: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver or from.d != self.driver) return error.Qwen4DeviceContext;
            if (width == 0 or height == 0) return;
            const src_need = try std.math.add(usize, try std.math.mul(usize, height - 1, src_pitch), width);
            const dst_need = try std.math.add(usize, try std.math.mul(usize, height - 1, dst_pitch), width);
            if (from_offset > from.len or src_need > from.len - from_offset or to_offset > to.len or dst_need > to.len - to_offset) return error.Qwen4StateRange;
            const desc: cuda.abi.Memcpy2D = .{
                .src = try from.at(from_offset),
                .src_pitch = src_pitch,
                .dst = try to.at(to_offset),
                .dst_pitch = dst_pitch,
                .width = width,
                .height = height,
            };
            try self.driver.check(self.driver.api.cuMemcpy2DAsync_v2(&desc, self.stream.handle), "qwen4 pack copy2d");
        }
        /// Persistent double-buffered pinned host stage: lets embed/PLE batch lookups write directly without extra alloc or memcpy.
        pub fn beginStage(self: *Self, n: usize) !Stage {
            try self.enter();
            const slot = self.stage_next & 1;
            self.stage_next +%= 1;
            const buf = try self.stage_slots[slot].take(self.driver, @max(n, 4096));
            return .{ .slot = slot, .ptr = buf.ptr };
        }
        pub fn commitStage(self: *Self, to: Buffer, offset: usize, staging: Stage, n: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > to.len or n > to.len - offset) return error.Qwen4StateRange;
            if (n == 0) return;
            try self.stage_slots[staging.slot].copyRangeTo(to, offset, 0, n, self.stream);
        }
        pub fn releaseStage(_: *Self, _: Stage) void {}
        pub fn deinit(self: *Self) void {
            for (&self.stage_slots) |*s| s.deinit();
        }
        pub fn upload(self: *Self, bytes: []const u8) !Buffer {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            return Buffer.fromHost(self.driver, bytes);
        }
        pub fn mapEmbedding(self: *Self, bytes: []const u8) !Mapped {
            try self.enter();
            var host = try cuda.HostBuffer.allocMapped(self.driver, bytes.len);
            errdefer host.free();
            @memcpy(host.bytes, bytes);
            return .{ .host = host, .buffer = .{ .d = self.driver, .ptr = try host.device(), .len = bytes.len, .borrowed = true } };
        }
        pub fn unmapEmbedding(_: *Self, mapped: Mapped) void {
            var host = mapped.host;
            host.free();
        }
        /// The shared copy-source owner retains a pinned copy until this inference stream finishes reading it.
        pub fn write(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver) return error.Qwen4DeviceContext;
            try to.uploadAsync(offset, bytes, self.stream.handle);
        }
        /// Waits for the inference stream, then copies device bytes to the host.
        pub fn read(self: *Self, from: Buffer, offset: usize, out: []u8) !void {
            try self.drain();
            if (from.d != self.driver) return error.Qwen4DeviceContext;
            try from.download(offset, out);
        }
        pub fn release(self: *Self, buffer: Buffer) void {
            self.checkHealthy() catch @panic("CUDA completion unproved; owner retained");
            // The owner releases only after its entry/drain proved this thread's context and completion.
            var owned = buffer;
            owned.free();
        }
        pub fn drain(self: *Self) !void {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            try self.stream.synchronize();
        }
    };
}
