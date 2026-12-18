//! Libraries (a build-time metallib, or source compiled at run time) and compute pipelines.
const std = @import("std");
const objc = @import("objc.zig");
const platform = @import("sys");
const metal4 = @import("metal4.zig");
const types = @import("types.zig");
const Device = @import("device.zig").Device;
const built = @import("built.zig");

const Id = objc.Id;

pub const Error = error{ LibraryLoad, NoFunction, PipelineBuild };

var timeline_on: std.atomic.Value(u8) = .init(2);

extern "c" fn mkdir(path: [*:0]const u8, mode: c_uint) c_int;
extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
extern "c" fn getpid() c_int;
extern "c" fn atexit(func: *const fn () callconv(.c) void) c_int;

/// Process-global MTLBinaryArchive disk cache for compiled Metal compute PSOs (TF_METAL_PSO_CACHE=0 disables).
const PsoArchive = struct {
    var lock_state: std.atomic.Value(u32) = .init(0);
    var initialized: bool = false;
    var enabled: bool = false;
    var archive: ?Id = null;
    var path_buf: [512]u8 = undefined;
    var path_len: usize = 0;
    var pending_adds: u32 = 0;

    fn lock() void {
        while (lock_state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    fn unlock() void {
        lock_state.store(0, .release);
    }

    fn cacheEnabled() bool {
        const raw = std.c.getenv("TF_METAL_PSO_CACHE") orelse return true;
        const s = std.mem.span(raw);
        return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
    }

    fn ensureInit(device: Device) ?Id {
        if (initialized) return archive;
        initialized = true;
        enabled = cacheEnabled();
        if (!enabled) return null;
        const home_c = std.c.getenv("HOME") orelse return null;
        const home = std.mem.span(home_c);
        var dir1: [512]u8 = undefined;
        const d1 = std.fmt.bufPrint(dir1[0 .. dir1.len - 1], "{s}/.cache", .{home}) catch return null;
        dir1[d1.len] = 0;
        _ = mkdir(@ptrCast(&dir1), 0o755);
        var dir2: [512]u8 = undefined;
        const d2 = std.fmt.bufPrint(dir2[0 .. dir2.len - 1], "{s}/.cache/tensorfold", .{home}) catch return null;
        dir2[d2.len] = 0;
        _ = mkdir(@ptrCast(&dir2), 0o755);
        const os = objc.osVersion();
        const gen = device.generation();
        const full = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/.cache/tensorfold/pso_v1_g{d}_os{d}_{d}.metallib", .{ home, gen, os.major, os.minor }) catch return null;
        path_buf[full.len] = 0;
        path_len = full.len;

        const pool = objc.Pool.push();
        defer pool.pop();
        const bdesc = objc.msg(Id, objc.msg(Id, objc.class("MTLBinaryArchiveDescriptor"), "alloc", .{}), "init", .{});
        defer objc.release(bdesc);

        // Try loading existing archive from disk first; fall back to fresh empty archive if missing or stale.
        const pstr = objc.string(path_buf[0..path_len]);
        defer objc.release(pstr);
        const url = objc.msg(Id, objc.class("NSURL"), "fileURLWithPath:", .{pstr});
        objc.msg(void, bdesc, "setUrl:", .{url});
        var err: ?Id = null;
        var arch = objc.msg(?Id, device.id, "newBinaryArchiveWithDescriptor:error:", .{ bdesc, &err });
        if (arch == null) {
            objc.msg(void, bdesc, "setUrl:", .{@as(?Id, null)});
            err = null;
            arch = objc.msg(?Id, device.id, "newBinaryArchiveWithDescriptor:error:", .{ bdesc, &err });
        }
        archive = arch;
        if (archive != null) _ = atexit(&flushAtExit);
        return archive;
    }

    fn flushLocked() void {
        const arch = archive orelse return;
        if (pending_adds == 0 or path_len == 0) return;
        const pool = objc.Pool.push();
        defer pool.pop();
        var tmp_buf: [560]u8 = undefined;
        const tmp = std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp.{d}", .{ path_buf[0..path_len], getpid() }) catch return;
        tmp_buf[tmp.len] = 0;
        const tstr = objc.string(tmp);
        defer objc.release(tstr);
        const url = objc.msg(Id, objc.class("NSURL"), "fileURLWithPath:", .{tstr});
        var err: ?Id = null;
        if (objc.msg(bool, arch, "serializeToURL:error:", .{ url, &err })) {
            _ = rename(@ptrCast(&tmp_buf), @ptrCast(&path_buf));
            pending_adds = 0;
        }
    }

    fn flushAtExit() callconv(.c) void {
        lock();
        defer unlock();
        flushLocked();
    }

    fn attach(device: Device, pipe_desc: Id) ?Id {
        lock();
        defer unlock();
        const arch = ensureInit(device) orelse return null;
        var obj: [1]Id = .{arch};
        const arr = objc.msg(Id, objc.msg(Id, objc.class("NSArray"), "alloc", .{}), "initWithObjects:count:", .{ &obj, @as(usize, 1) });
        defer objc.release(arr);
        objc.msg(void, pipe_desc, "setBinaryArchives:", .{arr});
        return arch;
    }

    fn record(arch: Id, pipe_desc: Id) void {
        lock();
        defer unlock();
        const pool = objc.Pool.push();
        defer pool.pop();
        var err: ?Id = null;
        if (objc.msg(bool, arch, "addComputePipelineFunctionsWithDescriptor:error:", .{ pipe_desc, &err })) {
            pending_adds += 1;
            if (pending_adds >= 16) flushLocked();
        }
    }
};

/// TF_METAL4_TIMELINE set above 0, read once.
fn timelineOn() bool {
    const v = timeline_on.load(.monotonic);
    if (v != 2) return v == 1;
    const on: u8 = @intFromBool((platform.environment.read(u32, "TF_METAL4_TIMELINE", 0) catch 0) > 0);
    timeline_on.store(on, .monotonic);
    return on == 1;
}

extern "c" fn dispatch_data_create(buffer: *const anyopaque, size: usize, queue: ?*anyopaque, destructor: ?*anyopaque) ?*anyopaque;
extern "c" fn dispatch_release(object: *anyopaque) void;

/// MTLCompileOptions for a run-time compile; `mlx()` gives what mx.fast.metal_kernel uses on this macOS.
pub const CompileOptions = struct {
    math_mode: types.MathMode = .safe,
    math_functions: types.MathFunctions = .fast,
    language: usize = types.languageVersion(4, 0),

    /// Safe math, fast fp32 functions (Metal's default), and MLX's language version for this OS.
    pub fn mlx() CompileOptions {
        return .{ .language = mlxLanguage(objc.osVersion().major) };
    }
};

/// MLX's custom-kernel language version on macOS `major`: 4.1 from 27, 4.0 on 26, 3.2 on 15, else 3.1.
pub fn mlxLanguage(major: isize) usize {
    if (major >= 27) return types.languageVersion(4, 1);
    if (major >= 26) return types.languageVersion(4, 0);
    if (major >= 15) return types.languageVersion(3, 2);
    return types.languageVersion(3, 1);
}

test "MLX's language version follows the OS" {
    try std.testing.expectEqual(types.languageVersion(4, 0), mlxLanguage(26));
    try std.testing.expectEqual(types.languageVersion(3, 2), mlxLanguage(15));
    try std.testing.expect(objc.osVersion().major >= 11);
}

pub const Library = struct {
    id: Id,

    /// A metallib file on disk.
    pub fn fromFile(device: Device, path: []const u8) Error!Library {
        built.missed(); // bytes from outside the binary: a watching witness covers less than the load
        const str = objc.string(path);
        defer objc.release(str);
        const url = objc.msg(Id, objc.class("NSURL"), "fileURLWithPath:", .{str});
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithURL:error:", .{ url, &err });
        return .{ .id = id orelse return fail("metallib {s}: {s}", path, err) };
    }

    /// A metallib held in memory (for example embedded in the executable); Metal copies the bytes.
    pub fn fromBytes(device: Device, bytes: []const u8) Error!Library {
        built.report(bytes, null);
        const data = dispatch_data_create(bytes.ptr, bytes.len, null, null) orelse return error.LibraryLoad;
        defer dispatch_release(data);
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithData:error:", .{ data, &err });
        return .{ .id = id orelse return fail("embedded metallib ({d} bytes): {s}", bytes.len, err) };
    }

    /// Metal source compiled now with `options`.
    pub fn fromSource(device: Device, source: []const u8, options: CompileOptions) Error!Library {
        return fromSourceImpl(device, source, options, true, null);
    }
    /// The same compile, for callers whose expected failure must not log an error.
    pub fn fromSourceNoLog(device: Device, source: []const u8, options: CompileOptions) Error!Library {
        return fromSourceImpl(device, source, options, false, null);
    }
    /// The same quiet compile, copying any Metal compiler error text into `err_buf` (`err_len` bytes).
    pub fn fromSourceWithLog(device: Device, source: []const u8, options: CompileOptions, err_buf: []u8, err_len: *usize) Error!Library {
        return fromSourceImpl(device, source, options, false, .{ .buf = err_buf, .len = err_len });
    }
    const Capture = struct { buf: []u8, len: *usize };
    fn fromSourceImpl(device: Device, source: []const u8, options: CompileOptions, comptime log_errors: bool, capture: ?Capture) Error!Library {
        if (capture) |c| c.len.* = 0;
        const timing = @import("profile").startup_receipt.span(.metal_source_build);
        defer timing.end();
        built.report(source, .{ @intCast(@backingInt(options.math_mode)), @intCast(@backingInt(options.math_functions)), options.language });
        const str = objc.string(source);
        defer objc.release(str);
        const opts = objc.msg(Id, objc.msg(Id, objc.class("MTLCompileOptions"), "alloc", .{}), "init", .{});
        defer objc.release(opts);
        objc.msg(void, opts, "setMathMode:", .{@backingInt(options.math_mode)});
        objc.msg(void, opts, "setMathFloatingPointFunctions:", .{@backingInt(options.math_functions)});
        objc.msg(void, opts, "setLanguageVersion:", .{options.language});
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithSource:options:error:", .{ str, opts, &err });
        if (id) |value| return .{ .id = value };
        if (capture) |c| copyErrText(c.buf, c.len, err);
        if (log_errors) return fail("source ({d} bytes): {s}", source.len, err);
        return error.LibraryLoad;
    }

    pub fn function(self: Library, name: []const u8) Error!Id {
        return self.functionImpl(name, false);
    }

    fn functionImpl(self: Library, name: []const u8, quiet: bool) Error!Id {
        const str = objc.string(name);
        defer objc.release(str);
        return objc.msg(?Id, self.id, "newFunctionWithName:", .{str}) orelse {
            if (!quiet) std.log.err("no function {s} in the library", .{name});
            return error.NoFunction;
        };
    }

    pub fn deinit(self: Library) void {
        objc.release(self.id);
    }
};

fn copyErrText(dst: []u8, out_len: *usize, err: ?Id) void {
    const txt = std.mem.span(objc.errorText(err));
    const n = @min(dst.len, txt.len);
    @memcpy(dst[0..n], txt[0..n]);
    out_len.* = n;
}

fn fail(comptime fmt: []const u8, what: anytype, err: ?Id) Error {
    std.log.err("library " ++ fmt, .{ what, objc.errorText(err) });
    return error.LibraryLoad;
}

pub const Pipeline = struct {
    id: Id,

    /// Whether pipelines made from now on carry their kernel's name (tests reading the timeline set it on).
    pub fn labels(on: bool) void {
        timeline_on.store(@intFromBool(on), .monotonic);
    }

    /// The kernel `name` of `library`; `indirect` lets indirect command buffers use it.
    pub fn init(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, false, &dummy, &dummy_len, false);
    }

    /// `init` for a pipeline the caller can do without: a failed build is logged as info, not as an error.
    pub fn initOptional(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, true, &dummy, &dummy_len, false);
    }

    /// `init` that captures any missing-function or pipeline error message into `err_buf` without spamming logs.
    pub fn initWithLog(device: Device, library: Library, name: []const u8, indirect: bool, err_buf: []u8, err_len: *usize) Error!Pipeline {
        return make(device, library, name, indirect, true, err_buf, err_len, true);
    }

    fn make(device: Device, library: Library, name: []const u8, indirect: bool, optional: bool, err_buf: []u8, err_len: *usize, capture: bool) Error!Pipeline {
        err_len.* = 0;
        const timing = @import("profile").startup_receipt.span(.metal_pipeline_build);
        defer timing.end();
        const func = library.functionImpl(name, capture) catch |e| {
            if (capture) {
                const msg = std.fmt.bufPrint(err_buf, "missing kernel entry point: {s}", .{name}) catch err_buf[0..0];
                err_len.* = msg.len;
            }
            return e;
        };
        defer objc.release(func);
        var err: ?Id = null;
        const desc = objc.msg(Id, objc.msg(Id, objc.class("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
        defer objc.release(desc);
        objc.msg(void, desc, "setComputeFunction:", .{func});
        objc.msg(void, desc, "setSupportIndirectCommandBuffers:", .{indirect});
        // the kernel's name on the pipeline, for the Metal 4 timeline only (TF_METAL4_TIMELINE): nothing else reads it
        if (metal4.enabled and timelineOn()) {
            const label = objc.string(name);
            defer objc.release(label);
            objc.msg(void, desc, "setLabel:", .{label});
        }
        // Attach process-global MTLBinaryArchive PSO disk cache (skips AIR->AGX recompile on warm starts)
        const pso_arch = PsoArchive.attach(device, desc);
        const id = objc.msg(?Id, device.id, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, @as(usize, 0), @as(?*anyopaque, null), &err });
        const resolved = id orelse {
            if (capture) {
                copyErrText(err_buf, err_len, err);
            } else if (optional) {
                std.log.info("pipeline {s}: {s}", .{ name, objc.errorText(err) });
            } else {
                std.log.err("pipeline {s}: {s}", .{ name, objc.errorText(err) });
            }
            return error.PipelineBuild;
        };
        if (pso_arch) |arch| PsoArchive.record(arch, desc);
        built.reportPipeline(name, indirect);
        return .{ .id = resolved };
    }

    pub fn maxThreads(self: Pipeline) usize {
        return objc.msg(usize, self.id, "maxTotalThreadsPerThreadgroup", .{});
    }

    pub fn simdWidth(self: Pipeline) usize {
        return objc.msg(usize, self.id, "threadExecutionWidth", .{});
    }

    pub fn staticThreadgroupBytes(self: Pipeline) usize {
        return objc.msg(usize, self.id, "staticThreadgroupMemoryLength", .{});
    }

    pub fn deinit(self: Pipeline) void {
        objc.release(self.id);
    }
};
