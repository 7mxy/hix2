// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
const std = @import("std");
const q = @import("hi2_v62");
const sfp = @import("safetensors_portable");
const sw = @import("safetensors_write");
const shards = @import("safetensors_shards");
const v6 = @import("hi2_v6");
const profiles = @import("hi2_v6_profiles");
const hq = @import("hi2_hessian");
const verify = @import("verify");
const build_options = @import("build_options");
const kfd_encoder = if (build_options.kfd_available) @import("kfd_encoder") else struct {
    pub const KfdBatchRuntime = struct {
        fn init(_: std.mem.Allocator, _: std.Io, _: []const u8) !@This() {
            unreachable;
        }

        fn deinit(_: *@This()) void {}

        fn encoder(_: *@This()) q.BatchEncoder {
            unreachable;
        }
    };
};
const KfdBatchRuntime = kfd_encoder.KfdBatchRuntime;
test { _ = hq; }

extern fn kir_metal_encode_batch_codec(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    n_tiles: u32,
    cid: u32,
    q: [*]i8,
    words: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

const MetalBatchState = struct {
    msl_path: [:0]const u8,
};

const MetalCodecCfg = struct {
    ks: u32,
    nw: u32,
};

const MetalBatchRuntime = struct {
    state: MetalBatchState,
    path: [:0]u8,

    fn deinit(self: *MetalBatchRuntime, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        self.* = undefined;
    }

    fn encoder(self: *MetalBatchRuntime) q.BatchEncoder {
        return .{
            .ctx = @ptrCast(&self.state),
            .encode_fn = metalEncodeBatch,
        };
    }
};

fn metalEncodeBatch(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    if (comptime build_options.metal_available) {
        const state: *const MetalBatchState = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
        const cfg: MetalCodecCfg = switch (cid) {
            2 => .{ .ks = 10, .nw = 20 },
            5 => .{ .ks = 7, .nw = 22 },
            8 => .{ .ks = 12, .nw = 24 },
            11 => .{ .ks = 6, .nw = 28 },
            12 => .{ .ks = 6, .nw = 28 },
            15 => .{ .ks = 7, .nw = 22 },
            else => return error.UnsupportedMetalCodec,
        };
        if (targets.len == 0 or targets.len % 256 != 0) return error.InvalidMetalBatchShape;
        const n_tiles = targets.len / 256;
        if (n_tiles == 0 or n_tiles > std.math.maxInt(u32)) return error.InvalidMetalBatchShape;
        if (q_tiles.len != targets.len) return error.InvalidMetalBatchShape;
        if (words.len != n_tiles * @as(usize, cfg.nw)) return error.InvalidMetalBatchShape;

        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            state.msl_path.ptr,
            targets.ptr,
            @intCast(n_tiles),
            cid,
            q_tiles.ptr,
            words.ptr,
            err_buf[0..].ptr,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal batch error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalBatchEncodeFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalRequested() bool {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL")) |raw| {
            const value = std.mem.span(raw);
            if (std.mem.eql(u8, value, "1")) return true;
            if (value.len == 0) return build_options.metal_default;
            return false;
        }
        return build_options.metal_default;
    }
    return false;
}

fn metalPathExists(io: std.Io, path: []const u8) bool {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    file.close(io);
    return true;
}

fn existingMetalPathZ(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !?[:0]u8 {
    if (!metalPathExists(io, path)) return null;
    return try allocator.dupeSentinel(u8, path, 0);
}

fn resolveMetalMslPath(allocator: std.mem.Allocator, io: std.Io, cid: u8) ![:0]u8 {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0) return allocator.dupeSentinel(u8, path, 0);
        }
        const msl_file = switch (cid) {
            5 => "viterbi_u24_f1_k2p75.metal",
            11, 12, 15 => "viterbi_u24_generic.metal",
            else => "viterbi_u24_k2p5.metal",
        };
        const cwd_prefixes = [_][]const u8{
            "kernels/metal/quant/",
            "../../kernels/metal/quant/",
        };
        for (cwd_prefixes) |prefix| {
            const candidate = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, msl_file });
            defer allocator.free(candidate);
            if (try existingMetalPathZ(allocator, io, candidate)) |found| return found;
        }
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.process.executableDirPath(io, &dir_buf)) |dir_len| {
            const exe_dir = dir_buf[0..dir_len];
            const rel_prefixes = [_][]const u8{
                "../../../../kernels/metal/quant/",
                "../../../kernels/metal/quant/",
                "../../kernels/metal/quant/",
            };
            for (rel_prefixes) |prefix| {
                const joined = try std.fmt.allocPrint(
                    allocator,
                    "{s}/{s}{s}",
                    .{ exe_dir, prefix, msl_file },
                );
                defer allocator.free(joined);
                if (try existingMetalPathZ(allocator, io, joined)) |found| return found;
            }
        } else |_| {}
    }
    return error.MetalMslPathNotFound;
}

fn maybeMetalBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    cid: u8,
) !?MetalBatchRuntime {
    if (comptime !build_options.metal_available) return null;
    if (!metalRequested()) return null;
    if (cid != 2 and cid != 5 and cid != 8 and cid != 11 and cid != 12 and cid != 15) return null;
    const path = try resolveMetalMslPath(allocator, io, cid);
    return .{
        .state = .{ .msl_path = path },
        .path = path,
    };
}

fn maybeKfdBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    hsaco_dir: ?[]const u8,
) !?KfdBatchRuntime {
    if (comptime build_options.kfd_available) {
        const dir = hsaco_dir orelse return null;
        return try KfdBatchRuntime.init(allocator, io, dir);
    }
    if (hsaco_dir != null) {
        std.debug.print("quantizer error: --kfd-hsaco requires a Linux build\n", .{});
        return error.KfdHsacoRequiresLinuxBuild;
    }
    return null;
}

const BlkKSpec = struct {
    is_auto: bool = false,
    value: u32 = 0,
};

const QuantCli = struct {
    positional: std.ArrayList([]const u8) = .empty,
    allow_nonproduction: bool = false,
    qad_set: bool = false,
    qad: bool = true,
    blk_set: bool = false,
    blk_auto: bool = false,
    blk_k: u32 = 0,
    hessian_set: bool = false,
    hessian: ?[]const u8 = null,
    target_bpw_set: bool = false,
    target_bpw: f64 = 2.5,
    target_bpw_text: []const u8 = "2.5",
    shard_bytes: ?usize = null,
    kfd_hsaco: ?[]const u8 = null,
    codec: ?[]const u8 = null,

    fn deinit(self: *QuantCli, allocator: std.mem.Allocator) void {
        self.positional.deinit(allocator);
    }
};

const QuantOptions = struct {
    allow_nonproduction: bool = false,
    blk_k_auto: bool = true,
    blk_k: u32 = 0,
    qad: bool = true,
    hessian: ?[]const u8 = null,
    target_bpw: f64 = 2.5,
    target_bpw_text: []const u8 = "2.5",
    codec_id: u8 = 2,
    shard_bytes: ?usize = null,
    kfd_hsaco: ?[]const u8 = null,
};

fn parseQadToken(s: []const u8) !bool {
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or
        std.mem.eql(u8, s, "yes") or std.mem.eql(u8, s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or
        std.mem.eql(u8, s, "no") or std.mem.eql(u8, s, "off")) return false;
    return error.InvalidValueForQadOption;
}

fn parseBlkKToken(s: []const u8) !BlkKSpec {
    if (std.mem.eql(u8, s, "auto")) return .{ .is_auto = true };
    const value = std.fmt.parseInt(u32, s, 10) catch
        return error.InvalidValueForBlkKOption;
    return .{ .value = value };
}

fn parseTargetBpwToken(s: []const u8) !f64 {
    const value = std.fmt.parseFloat(f64, s) catch
        return error.InvalidValueForTargetBpwOption;
    if (!std.math.isFinite(value) or value <= 0)
        return error.InvalidValueForTargetBpwOption;
    return value;
}

fn parseShardBytesToken(s: []const u8) !usize {
    const value = std.fmt.parseInt(usize, s, 10) catch
        return error.InvalidValueForShardBytesOption;
    if (value == 0) return error.InvalidValueForShardBytesOption;
    return value;
}

fn parseQuantCli(allocator: std.mem.Allocator, raw: []const []const u8) !QuantCli {
    var cli = QuantCli{ .positional = .empty };
    errdefer cli.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const a = raw[i];
        if (std.mem.eql(u8, a, "--allow-nonproduction") or
            std.mem.eql(u8, a, "--allow_nonproduction"))
        {
            cli.allow_nonproduction = true;
        } else if (std.mem.eql(u8, a, "--hessian") or
            std.mem.eql(u8, a, "--hess") or
            std.mem.eql(u8, a, "--hessian-file"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForHessianOption;
            i += 1;
            cli.hessian_set = true;
            if (std.mem.eql(u8, raw[i], "none")) {
                cli.hessian = null;
            } else {
                cli.hessian = raw[i];
            }
        } else if (std.mem.startsWith(u8, a, "--hessian=") or
            std.mem.startsWith(u8, a, "--hess=") or
            std.mem.startsWith(u8, a, "--hessian-file="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            cli.hessian_set = true;
            if (std.mem.eql(u8, v, "none")) {
                cli.hessian = null;
            } else {
                cli.hessian = v;
            }
        } else if (std.mem.eql(u8, a, "--blk-k") or
            std.mem.eql(u8, a, "--blk_k") or
            std.mem.eql(u8, a, "--blk"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForBlkKOption;
            i += 1;
            const spec = try parseBlkKToken(raw[i]);
            cli.blk_set = true;
            cli.blk_auto = spec.is_auto;
            cli.blk_k = spec.value;
        } else if (std.mem.startsWith(u8, a, "--blk-k=") or
            std.mem.startsWith(u8, a, "--blk_k=") or
            std.mem.startsWith(u8, a, "--blk="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const spec = try parseBlkKToken(a[eq + 1 ..]);
            cli.blk_set = true;
            cli.blk_auto = spec.is_auto;
            cli.blk_k = spec.value;
        } else if (std.mem.eql(u8, a, "--qad")) {
            if (i + 1 >= raw.len) return error.MissingValueForQadOption;
            i += 1;
            cli.qad_set = true;
            cli.qad = try parseQadToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--qad=")) {
            cli.qad_set = true;
            cli.qad = try parseQadToken(a["--qad=".len..]);
        } else if (std.mem.eql(u8, a, "--target-bpw") or
            std.mem.eql(u8, a, "--target_bpw") or
            std.mem.eql(u8, a, "--bpw"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForTargetBpwOption;
            i += 1;
            cli.target_bpw = try parseTargetBpwToken(raw[i]);
            cli.target_bpw_set = true;
            cli.target_bpw_text = raw[i];
        } else if (std.mem.startsWith(u8, a, "--target-bpw=") or
            std.mem.startsWith(u8, a, "--target_bpw=") or
            std.mem.startsWith(u8, a, "--bpw="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            cli.target_bpw = try parseTargetBpwToken(v);
            cli.target_bpw_set = true;
            cli.target_bpw_text = v;
        } else if (std.mem.eql(u8, a, "--shard-bytes") or
            std.mem.eql(u8, a, "--shard_bytes"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForShardBytesOption;
            i += 1;
            cli.shard_bytes = try parseShardBytesToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--shard-bytes=") or
            std.mem.startsWith(u8, a, "--shard_bytes="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.shard_bytes = try parseShardBytesToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--kfd-hsaco") or
            std.mem.eql(u8, a, "--kfd_hsaco"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForKfdHsacoOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = raw[i];
        } else if (std.mem.startsWith(u8, a, "--kfd-hsaco=") or
            std.mem.startsWith(u8, a, "--kfd_hsaco="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            if (v.len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = v;
        } else if (std.mem.eql(u8, a, "--codec")) {
            if (i + 1 >= raw.len) return error.MissingValueForCodecOption;
            i += 1;
            cli.codec = raw[i];
        } else if (std.mem.startsWith(u8, a, "--codec=")) {
            cli.codec = a["--codec=".len..];
        } else if (std.mem.startsWith(u8, a, "--")) {
            std.debug.print("quantizer error: unknown option {s}\n", .{a});
            return error.UnknownOptionForQuantizerCli;
        } else {
            try cli.positional.append(allocator, a);
        }
    }
    return cli;
}

const OUTPUT_FORMAT_VERSION: profiles.FormatVersion = .v6_2;

fn resolveAutoBlkK(target_bpw: f64) !u32 {
    if (target_bpw < 3.0) return 0;
    return 128;
}

fn resolveQuantOptions(cli: *const QuantCli, required: usize) !QuantOptions {
    const optional = cli.positional.items[required..];
    if (optional.len > 4) return error.TooManyPositionalArgumentsForQuantizerCli;
    var opts = QuantOptions{
        .allow_nonproduction = cli.allow_nonproduction,
        .shard_bytes = cli.shard_bytes,
        .kfd_hsaco = cli.kfd_hsaco,
    };
    if (optional.len > 0) {
        const spec = try parseBlkKToken(optional[0]);
        opts.blk_k_auto = spec.is_auto;
        opts.blk_k = spec.value;
    }
    if (optional.len > 1) opts.qad = try parseQadToken(optional[1]);
    if (optional.len > 2) {
        if (std.mem.eql(u8, optional[2], "none")) {
            opts.hessian = null;
        } else {
            opts.hessian = optional[2];
        }
    }
    if (optional.len > 3) {
        opts.target_bpw = try parseTargetBpwToken(optional[3]);
        opts.target_bpw_text = optional[3];
    }
    if (cli.blk_set) {
        opts.blk_k_auto = cli.blk_auto;
        opts.blk_k = cli.blk_k;
    }
    if (cli.qad_set) opts.qad = cli.qad;
    if (cli.hessian_set) opts.hessian = cli.hessian;
    if (cli.target_bpw_set) {
        opts.target_bpw = cli.target_bpw;
        opts.target_bpw_text = cli.target_bpw_text;
    }
    opts.codec_id = try profiles.codecIdForBpw(opts.target_bpw);
    if (opts.blk_k_auto) opts.blk_k = try resolveAutoBlkK(opts.target_bpw);
    if (cli.codec) |name| {
        opts.codec_id = (try profiles.codecByName(name)).code_id;
    }
    return opts;
}

fn enforceProductionPolicy(opts: *const QuantOptions) !void {
    if (!opts.qad and !opts.allow_nonproduction) {
        std.debug.print("production policy error: qad=0 requires --allow-nonproduction\n", .{});
        return error.ProductionQadOptionRequiresAllowNonproduction;
    }
}

fn shardOutputDir(allocator: std.mem.Allocator, out_path: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, out_path, ".safetensors")) {
        const parent = std.fs.path.dirname(out_path) orelse ".";
        return allocator.dupe(u8, if (parent.len == 0) "." else parent);
    }
    return allocator.dupe(u8, out_path);
}

fn computeHessianInverse(
    allocator: std.mem.Allocator,
    hessian_bytes: []const u8,
    cols: usize,
) ![]f32 {
    if (hessian_bytes.len != cols * cols * 4) return error.InvalidHessianShape;
    const h64 = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h64);
    for (0..cols * cols) |i| {
        h64[i] = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, hessian_bytes[i * 4 ..][0..4], .little))));
    }
    var fac = try hq.inverseFactor(allocator, h64, cols, 0.01);
    defer fac.deinit(allocator);
    const hinv = try allocator.alloc(f32, cols * cols);
    errdefer allocator.free(hinv);
    for (0..cols) |i| for (0..cols) |j| {
        var sum: f64 = 0;
        for (0..cols) |t| sum += fac.u[t * cols + i] * fac.u[t * cols + j];
        hinv[i * cols + j] = @floatCast(sum);
    };
    return hinv;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var args = std.process.Args.iterate(init.minimal.args);
    _ = args.next();
    const cmd = args.next() orelse "selftest";
    if (std.mem.eql(u8, cmd, "bench")) {
        const n_s = args.next() orelse "64";
        const n = try std.fmt.parseInt(usize, n_s, 10);
        if (n == 0) return error.InvalidCount;
        var target: [256]f32 = undefined;
        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        const spec = try v6.codeSpec(2);
        for (0..256) |i| {
            target[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37) % 17)) - 8)) / 4.0;
        }
        var ts0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            try q.encodeTriTile(alloc, 2, &target, &qv, words[0..spec.n_words]);
        }
        var ts1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
        const dt_ns: f64 = @floatFromInt((ts1.sec - ts0.sec) * 1_000_000_000 + (ts1.nsec - ts0.nsec));
        std.debug.print("{d} tiles in {d:.3} s ({d:.3} ms/tile, {d:.1} tiles/s)\n", .{
            n, dt_ns / 1e9, dt_ns / (1e6 * @as(f64, @floatFromInt(n))),
            @as(f64, @floatFromInt(n)) / (dt_ns / 1e9),
        });
        return;
    }
    if (std.mem.eql(u8, cmd, "inspect")) {
        const path = args.next() orelse return error.MissingPath;
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        for (sf.tensors) |tm| {
            std.debug.print("{s}\t{s}\t[", .{ tm.name, tm.dtype.name() });
            for (tm.shapeSlice(), 0..) |d, i| {
                if (i != 0) std.debug.print(",", .{});
                std.debug.print("{d}", .{d});
            }
            std.debug.print("]\t{d} bytes\n", .{tm.data_off_end - tm.data_off_start});
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "verify-model")) {
        const src_path = args.next() orelse return error.MissingPath;
        const quant_path = args.next() orelse return error.MissingQuantPath;
        try verify.run(alloc, init.io, src_path, quant_path);
        return;
    }
    if (std.mem.eql(u8, cmd, "quantize-tensor")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        var cli = try parseQuantCli(alloc, raw_args.items);
        defer cli.deinit(alloc);
        if (cli.positional.items.len < 1) return error.MissingPath;
        const path = cli.positional.items[0];
        if (cli.positional.items.len < 2) return error.MissingTensor;
        const tensor_name = cli.positional.items[1];
        if (cli.positional.items.len < 3) return error.MissingOutput;
        const out_path = cli.positional.items[2];
        const opts = try resolveQuantOptions(&cli, 3);
        try enforceProductionPolicy(&opts);
        if (opts.shard_bytes != null) return error.ShardBytesOptionOnlySupportedForQuantizeModel;
        _ = try profiles.requireWritableVersion(OUTPUT_FORMAT_VERSION);
        const cid = opts.codec_id;
        const blk_k = opts.blk_k;
        const do_qad = opts.qad;
        const hess_path = opts.hessian;
        var metal_batch = try maybeMetalBatch(alloc, init.io, cid);
        defer if (metal_batch) |*m| m.deinit(alloc);
        var kfd_batch = try maybeKfdBatch(alloc, init.io, opts.kfd_hsaco);
        defer if (kfd_batch) |*k| k.deinit();
        const batch: ?q.BatchEncoder = if (metal_batch) |*m| m.encoder() else if (kfd_batch) |*k| k.encoder() else null;
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        const meta = sf.get(tensor_name) orelse return error.TensorNotFound;
        if (meta.ndim != 2) return error.Expected2D;
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidMatrixShape;
        const n: usize = rows * cols;
        const data = try alloc.alloc(f32, n);
        defer alloc.free(data);
        const bytes = sf.data(meta);
        switch (meta.dtype) {
            .f32 => {
                const src: [*]const f32 = @ptrCast(@alignCast(bytes.ptr));
                @memcpy(data, src[0..n]);
            },
            .f16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                    data[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            .bf16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                    data[i] = @bitCast(@as(u32, bits) << 16);
                }
            },
            else => return error.UnsupportedDType,
        }
        var enc = if (hess_path) |hp| blk: {
            const hb = try std.Io.Dir.cwd().readFileAlloc(init.io, hp, alloc, .limited(1 << 34));
            defer alloc.free(hb);
            const hinv = try computeHessianInverse(alloc, hb, cols);
            defer alloc.free(hinv);
            break :blk try q.encodeMatrixGptqWith(alloc, cid, rows, cols, data, hinv, batch);
        } else try q.encodeMatrixBlkWith(alloc, cid, rows, cols, data, blk_k, batch);
        defer enc.deinit(alloc);
        if (do_qad) try q.qadRefineRowScales(alloc, cid, rows, cols, data, &enc);
        var base: []const u8 = tensor_name;
        if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
        if (base.len + 32 > 512) return error.NameTooLong;
        var n_codes: [512]u8 = undefined;
        var n_ids: [512]u8 = undefined;
        var n_scale: [512]u8 = undefined;
        const codes_name = try std.fmt.bufPrint(&n_codes, "{s}.hi2v6_codes", .{base});
        const ids_name = try std.fmt.bufPrint(&n_ids, "{s}.hi2v6_tile_code_id", .{base});
        const scale_name = try std.fmt.bufPrint(&n_scale, "{s}.hi2v6_row_scale", .{base});
        var n_blk: [512]u8 = undefined;
        const blk_name = try std.fmt.bufPrint(&n_blk, "{s}.hi2v6_blk_scale", .{base});
        var fields: [4]sw.Field = undefined;
        const nf: usize = if (enc.blk_scale) |bs| blk: {
            fields[3] = .{ .name = blk_name, .dtype = "F16", .shape = &.{ rows, enc.blk_scale.?.len / rows }, .data = std.mem.sliceAsBytes(bs) };
            break :blk 4;
        } else 3;
        fields[0] = .{ .name = codes_name, .dtype = "I32", .shape = &.{enc.codes.len}, .data = std.mem.sliceAsBytes(enc.codes) };
        fields[1] = .{ .name = ids_name, .dtype = "U8", .shape = &.{enc.tile_code_id.len}, .data = enc.tile_code_id };
        fields[2] = .{ .name = scale_name, .dtype = "F32", .shape = &.{enc.row_scale.len}, .data = std.mem.sliceAsBytes(enc.row_scale) };
        try sw.write(alloc, init.io, out_path, fields[0..nf]);
        std.debug.print("{s}: {d}x{d} -> {s} ({d} codes, {d} row scales)\n", .{
            tensor_name, rows, cols, out_path, enc.codes.len, enc.row_scale.len,
        });
        return;
    }
    if (std.mem.eql(u8, cmd, "quantize-model")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        var cli = try parseQuantCli(alloc, raw_args.items);
        defer cli.deinit(alloc);
        if (cli.positional.items.len < 1) return error.MissingPath;
        const src_st = cli.positional.items[0];
        if (cli.positional.items.len < 2) return error.MissingConfig;
        const src_cfg = cli.positional.items[1];
        if (cli.positional.items.len < 3) return error.MissingOutput;
        const out_st = cli.positional.items[2];
        if (cli.positional.items.len < 4) return error.MissingOutput;
        const out_cfg = cli.positional.items[3];
        const opts = try resolveQuantOptions(&cli, 4);
        try enforceProductionPolicy(&opts);
        const out_profile = try profiles.requireWritableVersion(OUTPUT_FORMAT_VERSION);
        const cid = opts.codec_id;
        const blk_k = opts.blk_k;
        const do_qad = opts.qad;
        const hess_path = opts.hessian;
        var metal_batch = try maybeMetalBatch(alloc, init.io, cid);
        defer if (metal_batch) |*m| m.deinit(alloc);
        var kfd_batch = try maybeKfdBatch(alloc, init.io, opts.kfd_hsaco);
        defer if (kfd_batch) |*k| k.deinit();
        const batch: ?q.BatchEncoder = if (metal_batch) |*m| m.encoder() else if (kfd_batch) |*k| k.encoder() else null;
        if (hess_path != null and blk_k != 0) {
            std.debug.print("production policy error: --hessian/positional HESS GPTQ requires blk_k=0 (got {d}); use --target-bpw <=2.5 or --blk-k 0\n", .{blk_k});
            return error.ProductionHessianOptionConflictsWithBlkKOption;
        }
        const hess_bytes: ?[]u8 = if (hess_path) |hp|
            try std.Io.Dir.cwd().readFileAlloc(init.io, hp, alloc, .limited(1 << 34))
        else
            null;
        defer {
            if (hess_bytes) |hb| alloc.free(hb);
        }
        var hess_hinv: ?[]f32 = null;
        defer {
            if (hess_hinv) |h| alloc.free(h);
        }
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, src_st);
        defer sf.deinit();

        var fields = std.ArrayList(sw.Field).empty;
        defer fields.deinit(alloc);
        var encoded = std.ArrayList(q.MatrixEncoded).empty;
        defer {
            for (encoded.items) |*enc| enc.deinit(alloc);
            encoded.deinit(alloc);
        }
        var owned_names = std.ArrayList([]u8).empty;
        defer { for (owned_names.items) |n| alloc.free(n); owned_names.deinit(alloc); }
        var shape_ptrs = std.ArrayList(*[3]usize).empty;
        defer { for (shape_ptrs.items) |p3| alloc.destroy(p3); shape_ptrs.deinit(alloc); }

        var nq: usize = 0;
        var ncopy: usize = 0;
        for (sf.tensors) |*meta| {
            const is_weight = std.mem.endsWith(u8, meta.name, ".weight");
            const skip = std.mem.indexOf(u8, meta.name, "embed_tokens") != null or
                std.mem.indexOf(u8, meta.name, "lm_head") != null or
                std.mem.indexOf(u8, meta.name, "norm") != null;
            const can = is_weight and !skip and meta.ndim == 2 and
                meta.shape[0] % 16 == 0 and meta.shape[1] % 128 == 0 and
                (meta.dtype == .f32 or meta.dtype == .f16 or meta.dtype == .bf16);
            if (!can) {
                try fields.append(alloc, .{
                    .name = meta.name,
                    .dtype = meta.dtype.name(),
                    .shape = meta.shapeSlice(),
                    .data = sf.data(meta),
                });
                ncopy += 1;
                continue;
            }
            const rows = meta.shape[0];
            const cols = meta.shape[1];
            const n = rows * cols;
            const data = try alloc.alloc(f32, n);
            defer alloc.free(data);
            const bytes = sf.data(meta);
            switch (meta.dtype) {
                .f32 => @memcpy(data, @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0..n]),
                .f16 => {
                    for (0..n) |i| data[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))));
                },
                .bf16 => {
                    for (0..n) |i| data[i] = @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
                },
                else => unreachable,
            }
            var enc = if (hess_bytes) |hb| blk: {
                if (hb.len != cols * cols * 4) return error.InvalidModelHessianShapeForHessianOption;
                if (hess_hinv == null) hess_hinv = try computeHessianInverse(alloc, hb, cols);
                break :blk try q.encodeMatrixGptqWith(alloc, cid, rows, cols, data, hess_hinv.?, batch);
            } else try q.encodeMatrixBlkWith(alloc, cid, rows, cols, data, blk_k, batch);
            errdefer enc.deinit(alloc);
            if (do_qad) try q.qadRefineRowScales(alloc, cid, rows, cols, data, &enc);
            try encoded.append(alloc, enc);
            var base: []const u8 = meta.name;
            if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
            const names = [3][]u8{
                try std.fmt.allocPrint(alloc, "{s}.hi2v6_codes", .{base}),
                try std.fmt.allocPrint(alloc, "{s}.hi2v6_tile_code_id", .{base}),
                try std.fmt.allocPrint(alloc, "{s}.hi2v6_row_scale", .{base}),
            };
            for (names) |nm| try owned_names.append(alloc, nm);
            const dims = try alloc.create([3]usize);
            dims.* = .{ enc.codes.len, enc.tile_code_id.len, enc.row_scale.len };
            try shape_ptrs.append(alloc, dims);
            try fields.append(alloc, .{ .name = names[0], .dtype = "I32", .shape = dims[0..1], .data = std.mem.sliceAsBytes(enc.codes) });
            try fields.append(alloc, .{ .name = names[1], .dtype = "U8", .shape = dims[1..2], .data = enc.tile_code_id });
            try fields.append(alloc, .{ .name = names[2], .dtype = "F32", .shape = dims[2..3], .data = std.mem.sliceAsBytes(enc.row_scale) });
            if (enc.blk_scale) |bs| {
                const bn = try std.fmt.allocPrint(alloc, "{s}.hi2v6_blk_scale", .{base});
                try owned_names.append(alloc, bn);
                const bshape = try alloc.create([3]usize);
                bshape.* = .{ rows, bs.len / rows, 0 };
                try shape_ptrs.append(alloc, bshape);
                try fields.append(alloc, .{ .name = bn, .dtype = "F16", .shape = bshape[0..2], .data = std.mem.sliceAsBytes(bs) });
            }
            nq += 1;
            std.debug.print("quantized {s} [{d},{d}]\n", .{ meta.name, rows, cols });
        }
        var shard_plan: ?shards.Plan = null;
        defer if (shard_plan) |*p| p.deinit();
        var shard_dir_owned: ?[]u8 = null;
        defer if (shard_dir_owned) |d| alloc.free(d);
        if (opts.shard_bytes) |budget_bytes| {
            const shard_dir = try shardOutputDir(alloc, out_st);
            shard_dir_owned = shard_dir;
            try std.Io.Dir.cwd().createDirPath(init.io, shard_dir);
            shard_plan = try shards.writeShards(alloc, init.io, shard_dir, fields.items, budget_bytes);
        } else {
            try sw.write(alloc, init.io, out_st, fields.items);
        }

        const cfg_data = try std.Io.Dir.cwd().readFileAlloc(init.io, src_cfg, alloc, .limited(4 * 1024 * 1024));
        defer alloc.free(cfg_data);
        const close = std.mem.lastIndexOfScalar(u8, cfg_data, '}') orelse return error.InvalidConfig;
        var blk_suffix_buf: [64]u8 = undefined;
        const blk_suffix: []const u8 = if (blk_k != 0)
            try std.fmt.bufPrint(&blk_suffix_buf, ",\"blk_k\":{d}", .{blk_k})
        else
            "";
        const codec_spec = try profiles.codecById(cid);
        const qcfg = try std.fmt.allocPrint(
            alloc,
            ",\"quantization_config\":{{\"quant_method\":\"hi2\",\"format_version\":\"{s}\",\"codebook\":\"u24_trellis\",\"profile\":\"quality\",\"transform\":\"fwht_1d\",\"activation_quant\":\"pertok_sym_int8\",\"outer_svh\":true,\"rot_in\":128,\"rot_out\":1,\"col_seed\":305419896,\"row_seed\":2654435769,\"tile\":[16,16],\"requires\":[\"{s}\"],\"target_bpw\":{s},\"rounding\":\"nearest\",\"qad\":{s},\"tile_alloc\":\"error_v1\"{s}}}",
            .{ out_profile.canonicalVersion(), codec_spec.name, opts.target_bpw_text, if (do_qad) "true" else "false", blk_suffix },
        );
        defer alloc.free(qcfg);
        var out_cfg_data = std.ArrayList(u8).empty;
        defer out_cfg_data.deinit(alloc);
        try out_cfg_data.appendSlice(alloc, cfg_data[0..close]);
        try out_cfg_data.appendSlice(alloc, qcfg);
        try out_cfg_data.append(alloc, '}');
        const cf = if (std.fs.path.isAbsolute(out_cfg))
            try std.Io.Dir.createFileAbsolute(init.io, out_cfg, .{})
        else
            try std.Io.Dir.cwd().createFile(init.io, out_cfg, .{});
        defer cf.close(init.io);
        try cf.writeStreamingAll(init.io, out_cfg_data.items);
        if (shard_plan) |plan| {
            std.debug.print("wrote {s} ({d} shards) and {s}: {d} quantized, {d} copied\n", .{
                shard_dir_owned.?, plan.shardCount(), out_cfg, nq, ncopy,
            });
        } else {
            std.debug.print("wrote {s} and {s}: {d} quantized, {d} copied\n", .{ out_st, out_cfg, nq, ncopy });
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "encode-row")) {


        const path = args.next() orelse return error.MissingPath;
        const tensor_name = args.next() orelse return error.MissingTensor;
        const row_s = args.next() orelse "0";
        const col_s = args.next() orelse "0";
        const row = try std.fmt.parseInt(usize, row_s, 10);
        const col = try std.fmt.parseInt(usize, col_s, 10);
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        const meta = sf.get(tensor_name) orelse return error.TensorNotFound;
        if (meta.ndim != 2) return error.Expected2D;
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        if (row >= rows or col + 256 > cols) return error.OutOfRange;
        const bytes = sf.data(meta);
        var target: [256]f32 = undefined;
        for (0..256) |j| {
            const idx = row * cols + col + j;
            target[j] = switch (meta.dtype) {
                .f32 => @as(*const f32, @ptrCast(@alignCast(bytes.ptr + idx * 4))).*,
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)))),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)) << 16),
                else => return error.UnsupportedDType,
            };
        }
        try q.rot1d(&target, @intCast(col));
        var rms: f64 = 0;
        for (target) |x| rms += @as(f64, x) * @as(f64, x);
        rms = @sqrt(rms / 256.0);
        const sc: f32 = @floatCast(rms);
        for (&target) |*x| x.* /= sc;
        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        const spec = try v6.codeSpec(2);
        try q.encodeTriTile(alloc, 2, &target, &qv, words[0..spec.n_words]);
        var err: f64 = 0;
        for (target, qv) |a, b| { const d = @as(f64, a) - @as(f64, @floatFromInt(b)); err += d * d; }
        std.debug.print("{s} row {d} col {d} scale {d:.6} mse {d:.6}\n", .{
            tensor_name, row, col, sc, err / 256.0,
        });
        for (0..8) |i| std.debug.print("{d} ", .{qv[i]});
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, cmd, "selftest")) {
        var prng = std.Random.DefaultPrng.init(7);
        const rand = prng.random();
        for ([_]u8{ 1, 2 }) |cid| {
            const spec = try @import("hi2_v6").codeSpec(cid);
            var target: [256]f32 = undefined;
            for (&target) |*x| x.* = rand.floatNorm(f32) * 0.8;
            var qv: [256]i8 = undefined;
            var words: [32]u32 = undefined;
            try q.encodeTriTile(alloc, cid, &target, &qv, words[0..spec.n_words]);
            var err: f64 = 0;
            for (target, qv) |x, y| {
                const d = @as(f64, x) - @as(f64, @floatFromInt(y));
                err += d * d;
            }
            std.debug.print("codec {s}: sqnr {d:.3} dB\n", .{
                spec.name,
                10.0 * std.math.log10(256.0 * 0.64 / @max(err, 1e-30)),
            });
            if (cid == 2) {
                std.debug.print("target: {d:.2} {d:.2} {d:.2} {d:.2} q: {d} {d} {d} {d}\n", .{ target[0], target[1], target[2], target[3], qv[0], qv[1], qv[2], qv[3] });
            }
        }
        return;
    }
    std.debug.print("usage: hi2-zig selftest\n", .{});
}

test "parseQuantCli accepts shard-bytes options" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes", "4096",
    });
    defer cli.deinit(allocator);
    try std.testing.expectEqual(@as(?usize, 4096), cli.shard_bytes);
    const opts = try resolveQuantOptions(&cli, 4);
    try std.testing.expectEqual(@as(?usize, 4096), opts.shard_bytes);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes=8192",
    });
    defer cli_eq.deinit(allocator);
    try std.testing.expectEqual(@as(?usize, 8192), cli_eq.shard_bytes);

    try std.testing.expectError(
        error.InvalidValueForShardBytesOption,
        parseQuantCli(allocator, &.{
            "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes", "0",
        }),
    );
}

test "encodeMatrixBlkWith collects all tiles into one batch call" {
    const alloc = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) / 5.0;
    }
    const spec = try v6.codeSpec(2);
    const Recorder = struct {
        calls: usize = 0,
        tiles: usize = 0,

        fn encode(
            ctx: ?*anyopaque,
            _: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
        ) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const n_tiles = targets.len / 256;
            self.tiles += n_tiles;
            @memset(q_tiles, 0);
            const n_words = words.len / n_tiles;
            for (0..n_tiles) |t| {
                for (0..n_words) |w| words[t * n_words + w] = @intCast(t * 100 + w);
            }
        }
    };
    var recorder = Recorder{};
    var encoded = try q.encodeMatrixBlkWith(alloc, 2, rows, cols, &data, 0, .{
        .ctx = &recorder,
        .encode_fn = Recorder.encode,
    });
    defer encoded.deinit(alloc);

    const n_kt = cols / 16;
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);
    try std.testing.expectEqual(n_kt, recorder.tiles);
    try std.testing.expectEqual(n_kt * spec.n_words, encoded.codes.len);
    for (0..n_kt) |t| {
        for (0..@as(usize, spec.n_words)) |w| {
            try std.testing.expectEqual(@as(u32, @intCast(t * 100 + w)), encoded.codes[t * spec.n_words + w]);
        }
    }
}

test "encodeMatrixGptqWith batches row tiles per column step" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 23)) - 11)) / 6.0;
    }
    var hinv: [cols * cols]f32 = undefined;
    @memset(&hinv, 0);
    for (0..cols) |i| hinv[i * cols + i] = 1.0;
    const spec = try v6.codeSpec(2);
    const Recorder = struct {
        calls: usize = 0,
        tiles: usize = 0,

        fn encode(
            ctx: ?*anyopaque,
            _: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
        ) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const n_tiles = targets.len / 256;
            const n_words = words.len / n_tiles;
            self.tiles += n_tiles;
            @memset(q_tiles, 0);
            for (0..n_tiles) |t| {
                for (0..n_words) |w| {
                    words[t * n_words + w] = @intCast(self.calls * 1000 + t * 10 + w);
                }
            }
            self.calls += 1;
        }
    };
    var recorder = Recorder{};
    var encoded = try q.encodeMatrixGptqWith(alloc, 2, rows, cols, &data, &hinv, .{
        .ctx = &recorder,
        .encode_fn = Recorder.encode,
    });
    defer encoded.deinit(alloc);

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    try std.testing.expectEqual(n_kt, recorder.calls);
    try std.testing.expectEqual(n_kt * n_rt, recorder.tiles);
    try std.testing.expectEqual(n_rt * n_kt * spec.n_words, encoded.codes.len);
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            for (0..@as(usize, spec.n_words)) |w| {
                const expected: u32 = @intCast(kt * 1000 + rt * 10 + w);
                try std.testing.expectEqual(expected, encoded.codes[(rt * n_kt + kt) * spec.n_words + w]);
            }
        }
    }
}

test "parseQuantCli accepts forced codec names" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--codec", "u24_p3sum_k2p75",
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expectEqual(@as(u8, 15), opts.codec_id);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--codec=u24_ih4s_k3p5_d3",
    });
    defer cli_eq.deinit(allocator);
    const opts_eq = try resolveQuantOptions(&cli_eq, 3);
    try std.testing.expectEqual(@as(u8, 11), opts_eq.codec_id);
}

test "generic scalar codecs 11 12 15 decode to encoder q with finite MSE" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(29);
    const rand = prng.random();

    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try q.encodeTile(allocator, cid, &target, &qv, words[0..spec.n_words]);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &qv, &decoded);

        var err: f64 = 0;
        for (target, qv) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        const mse = err / 256.0;
        try std.testing.expect(std.math.isFinite(mse));
        try std.testing.expect(mse < 16.0);
    }
}

test "metal batch codecs decode to q" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(31);
    const rand = prng.random();

    for ([_]u8{ 2, 5, 8, 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        const path = try resolveMetalMslPath(allocator, std.testing.io, cid);
        defer allocator.free(path);

        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            path.ptr,
            &target,
            1,
            cid,
            &qv,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &qv, &decoded);
    }
}
