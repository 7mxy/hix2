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
const dequant = @import("dequant");
const port = @import("port_mod");
const extra_codecs = port.codecs_extra;
const build_options = @import("build_options");
const kfd_encoder = if (build_options.kfd_available) @import("kfd_encoder") else struct {
    pub const KfdBatchRuntime = struct {
        codec_id: u8 = 2,
        fn init(_: std.mem.Allocator, _: std.Io, _: []const u8) !@This() {
            unreachable;
        }

        fn deinit(_: *@This()) void {}

        fn encoder(_: *@This()) q.BatchEncoder {
            unreachable;
        }
    };

    pub fn preprocessRowsCb(
        _: ?*anyopaque,
        _: []const f32,
        _: usize,
        _: usize,
        _: f32,
        _: u32,
        _: []f32,
        _: []f32,
        _: ?[]f16,
    ) anyerror!void {
        unreachable;
    }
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

extern fn kir_metal_preprocess_rows(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    rows: u32,
    cols: u32,
    sigma_c: f32,
    blk_k: u32,
    targets: [*]f32,
    row_scale: [*]f32,
    blk_scale: [*]f16,
    err: [*]u8,
    err_cap: usize,
) c_int;

const KIR_HESSIAN_ACCUM_PATH_NAX: c_int = 2;

extern fn kir_metal_hessian_accum_nax_status(
    msl_path: [*:0]const u8,
    available: *c_int,
    detail: [*]u8,
    detail_cap: usize,
) c_int;

extern fn kir_metal_hessian_accum_with_path(
    msl_path: [*:0]const u8,
    x: [*]const f32,
    h: [*]f32,
    m: u32,
    k: u32,
    flags: u32,
    path: c_int,
    used_path: *c_int,
    err: [*]u8,
    err_cap: usize,
) c_int;

const MetalBatchState = struct {
    msl_path: [:0]const u8,
    preprocess_msl_path: ?[:0]const u8 = null,
};

const MetalCodecCfg = struct {
    ks: u32,
    nw: u32,
};

const MetalCodecEntry = struct {
    cid: u8,
    cfg: MetalCodecCfg,
};

const metal_codec_table = [_]MetalCodecEntry{
    .{ .cid = 2, .cfg = .{ .ks = 10, .nw = 20 } },
    .{ .cid = 5, .cfg = .{ .ks = 7, .nw = 22 } },
    .{ .cid = 8, .cfg = .{ .ks = 12, .nw = 24 } },
    .{ .cid = 11, .cfg = .{ .ks = 6, .nw = 28 } },
    .{ .cid = 12, .cfg = .{ .ks = 6, .nw = 28 } },
    .{ .cid = 15, .cfg = .{ .ks = 7, .nw = 22 } },
};

fn metalCodecCfg(cid: u8) ?MetalCodecCfg {
    for (metal_codec_table) |entry| {
        if (entry.cid == cid) return entry.cfg;
    }
    return null;
}

fn metalTableSupports(cid: u8) bool {
    return metalCodecCfg(cid) != null;
}

const kfd_kernel_cids = [_]u8{ 2, 5, 8, 11, 12, 15 };

fn kfdKernelSupports(cid: u8) bool {
    return std.mem.indexOfScalar(u8, &kfd_kernel_cids, cid) != null;
}

const MetalBatchRuntime = struct {
    state: MetalBatchState,
    path: [:0]u8,
    preprocess_path: ?[:0]u8 = null,

    fn deinit(self: *MetalBatchRuntime, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.preprocess_path) |p| allocator.free(p);
        self.* = undefined;
    }

    fn encoder(self: *MetalBatchRuntime) q.BatchEncoder {
        return .{
            .ctx = @ptrCast(&self.state),
            .encode_fn = metalEncodeBatch,
            .preprocess_fn = if (self.preprocess_path != null) metalPreprocessRows else null,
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
        const cfg: MetalCodecCfg = metalCodecCfg(cid) orelse return error.UnsupportedMetalCodec;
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

fn metalPreprocessRows(
    ctx: ?*anyopaque,
    data: []const f32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void {
    if (comptime build_options.metal_available) {
        const state: *const MetalBatchState = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
        const pre_path = state.preprocess_msl_path orelse return error.MetalPreprocessUnavailable;
        if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidMetalPreprocessShape;
        if (rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
            return error.InvalidMetalPreprocessShape;
        const n_elems = std.math.mul(usize, rows, cols) catch
            return error.InvalidMetalPreprocessShape;
        if (data.len != n_elems or targets.len != n_elems or row_scale.len != rows)
            return error.InvalidMetalPreprocessShape;
        var dummy_blk = [_]f16{0};
        var blk_ptr: [*]f16 = dummy_blk[0..].ptr;
        if (blk_k != 0) {
            if (blk_k % 128 != 0 or cols % blk_k != 0)
                return error.InvalidMetalPreprocessShape;
            const bs = blk_scale orelse return error.InvalidMetalPreprocessShape;
            const n_blk = cols / blk_k;
            const n_blk_elems = std.math.mul(usize, rows, n_blk) catch
                return error.InvalidMetalPreprocessShape;
            if (bs.len != n_blk_elems) return error.InvalidMetalPreprocessShape;
            blk_ptr = bs.ptr;
        }

        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_preprocess_rows(
            pre_path.ptr,
            data.ptr,
            @intCast(rows),
            @intCast(cols),
            sigma_c,
            blk_k,
            targets.ptr,
            row_scale.ptr,
            blk_ptr,
            err_buf[0..].ptr,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal preprocess error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalBatchPreprocessFailed;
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

fn resolveMetalShaderPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    msl_file: []const u8,
) ![:0]u8 {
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
    return error.MetalMslPathNotFound;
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
        return resolveMetalShaderPath(allocator, io, msl_file);
    }
    return error.MetalMslPathNotFound;
}

fn resolveMetalPreprocessMslPath(allocator: std.mem.Allocator, io: std.Io) ![:0]u8 {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL_PREPROCESS_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0) return allocator.dupeSentinel(u8, path, 0);
        }
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0 and
                std.mem.indexOf(u8, std.fs.path.basename(path), "preprocess") != null)
            {
                return allocator.dupeSentinel(u8, path, 0);
            }
            if (path.len != 0) {
                if (std.fs.path.dirname(path)) |dir| {
                    const sibling = try std.fmt.allocPrint(
                        allocator,
                        "{s}/preprocess_rows.metal",
                        .{dir},
                    );
                    defer allocator.free(sibling);
                    if (try existingMetalPathZ(allocator, io, sibling)) |found| return found;
                }
            }
        }
        return resolveMetalShaderPath(allocator, io, "preprocess_rows.metal");
    }
    return error.MetalMslPathNotFound;
}

fn resolveHessianMslPath(allocator: std.mem.Allocator, io: std.Io) ![:0]u8 {
    if (comptime build_options.metal_available) {
        const env_names = [_][*:0]const u8{
            "HI2_METAL_HESSIAN_MSL",
            "HI2_HESSIAN_MSL",
            "KIR_HESSIAN_ACCUM_MSL",
        };
        for (env_names) |name| {
            if (std.c.getenv(name)) |raw| {
                const path = std.mem.span(raw);
                if (path.len != 0) return allocator.dupeSentinel(u8, path, 0);
            }
        }
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0 and
                std.mem.indexOf(u8, std.fs.path.basename(path), "hessian") != null)
            {
                return allocator.dupeSentinel(u8, path, 0);
            }
        }
        return resolveMetalShaderPath(allocator, io, "hessian_accum.metal");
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
    if (!metalTableSupports(cid)) return null;
    const path = try resolveMetalMslPath(allocator, io, cid);
    errdefer allocator.free(path);
    const pre_path = resolveMetalPreprocessMslPath(allocator, io) catch |err| switch (err) {
        error.MetalMslPathNotFound => null,
        else => return err,
    };
    return .{
        .state = .{
            .msl_path = path,
            .preprocess_msl_path = if (pre_path) |p| p else null,
        },
        .path = path,
        .preprocess_path = pre_path,
    };
}

fn maybeKfdBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    cid: u8,
    hsaco_dir: ?[]const u8,
) !?KfdBatchRuntime {
    if (!kfdKernelSupports(cid)) return null;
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

fn kfdBatchEncoder(runtime: *KfdBatchRuntime, cid: u8) q.BatchEncoder {
    runtime.codec_id = cid;
    var encoder = runtime.encoder();
    encoder.preprocess_fn = kfd_encoder.preprocessRowsCb;
    return encoder;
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
    hessian_accumulate: bool = false,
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
    hessian_accumulate: bool = false,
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
        } else if (std.mem.eql(u8, a, "--hessian-accumulate") or
            std.mem.eql(u8, a, "--hessian_accumulate"))
        {
            cli.hessian_accumulate = true;
        } else if (std.mem.startsWith(u8, a, "--hessian-accumulate=") or
            std.mem.startsWith(u8, a, "--hessian_accumulate="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hessian_accumulate = try parseQadToken(a[eq + 1 ..]);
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
        .hessian_accumulate = cli.hessian_accumulate,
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
    if (opts.hessian_accumulate and opts.hessian == null)
        return error.HessianAccumulateRequiresHessianOption;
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

const RawF32Bytes = []align(@alignOf(f32)) u8;
const RawF32BytesConst = []align(@alignOf(f32)) const u8;

fn readRawF32Bytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    limit: usize,
) !RawF32Bytes {
    return std.Io.Dir.cwd().readFileAllocOptions(
        io,
        path,
        allocator,
        .limited(limit),
        .of(f32),
        null,
    );
}

fn writeRawF32File(io: std.Io, path: []const u8, values: []const f32) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(values));
}

fn hessianMetalRequested() bool {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL")) |raw| {
            const value = std.mem.span(raw);
            if (std.mem.eql(u8, value, "1") or
                std.mem.eql(u8, value, "true") or
                std.mem.eql(u8, value, "yes") or
                std.mem.eql(u8, value, "on")) return true;
            if (std.mem.eql(u8, value, "0") or
                std.mem.eql(u8, value, "false") or
                std.mem.eql(u8, value, "no") or
                std.mem.eql(u8, value, "off")) return false;
            if (value.len == 0) return true;
            return false;
        }
        return true;
    }
    return false;
}

fn accumulateHessianCpu(h: []f32, x: []const f32, m: usize, k: usize) void {
    std.debug.assert(h.len == k * k and x.len == m * k);
    for (0..k) |i| {
        for (i..k) |j| {
            var acc: f64 = 0;
            for (0..m) |s| {
                acc += @as(f64, x[s * k + i]) * @as(f64, x[s * k + j]);
            }
            const value: f32 = @floatCast(acc);
            h[i * k + j] = value;
            h[j * k + i] = value;
        }
    }
}

/// Accumulate `H = X^T X` for row-major `X [m, k]`. Returns true when the
/// Metal NAX path produced H; otherwise computes on CPU.
fn accumulateHessian(
    allocator: std.mem.Allocator,
    io: std.Io,
    x: []const f32,
    h: []f32,
    m: usize,
    k: usize,
) !bool {
    const x_count = std.math.mul(usize, m, k) catch return error.InvalidHessianShape;
    const h_count = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;
    if (x.len != x_count or h.len != h_count) return error.InvalidHessianShape;
    if (m == 0 or k == 0) return error.InvalidHessianShape;
    if (m > std.math.maxInt(u32) or k > std.math.maxInt(u32))
        return error.InvalidHessianShape;
    if (comptime build_options.metal_available) {
        if (hessianMetalRequested()) {
            if (resolveHessianMslPath(allocator, io)) |msl_path| {
                defer allocator.free(msl_path);
                var available: c_int = 0;
                var status_detail: [256]u8 = undefined;
                status_detail[0] = 0;
                const status_rc = kir_metal_hessian_accum_nax_status(
                    msl_path.ptr,
                    &available,
                    status_detail[0..].ptr,
                    status_detail.len,
                );
                if (status_rc == 0 and available != 0) {
                    var used_path: c_int = -1;
                    var err_buf: [1024]u8 = undefined;
                    err_buf[0] = 0;
                    const rc = kir_metal_hessian_accum_with_path(
                        msl_path.ptr,
                        x.ptr,
                        h.ptr,
                        @intCast(m),
                        @intCast(k),
                        0,
                        KIR_HESSIAN_ACCUM_PATH_NAX,
                        &used_path,
                        err_buf[0..].ptr,
                        err_buf.len,
                    );
                    if (rc == 0 and used_path == KIR_HESSIAN_ACCUM_PATH_NAX) {
                        return true;
                    }
                    if (rc != 0) {
                        const msg = std.mem.sliceTo(&err_buf, 0);
                        std.debug.print(
                            "hessian-accumulate: Metal NAX failed ({d}): {s}; using CPU\n",
                            .{ rc, if (msg.len != 0) msg else "unknown Metal error" },
                        );
                    }
                }
            } else |_| {}
        }
    }
    accumulateHessianCpu(h, x, m, k);
    return false;
}

fn computeHessianInverseFromH64(
    allocator: std.mem.Allocator,
    h64: []const f64,
    cols: usize,
) ![]f32 {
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
    return computeHessianInverseFromH64(allocator, h64, cols);
}

fn computeHessianInverseFromF32(
    allocator: std.mem.Allocator,
    h32: []const f32,
    cols: usize,
) ![]f32 {
    if (h32.len != cols * cols) return error.InvalidHessianShape;
    const h64 = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h64);
    for (h32, 0..) |value, i| h64[i] = @floatCast(value);
    return computeHessianInverseFromH64(allocator, h64, cols);
}

fn extraCodecFor(cid: u8) ?extra_codecs.Codec {
    for (extra_codecs.CODECS) |codec| {
        if (codec.code_id == cid) return codec;
    }
    return null;
}

/// Row scale matching the v6.2 encoder: `rms(row) / sigma_c`, zero rows map to 1.
fn extraRowScale(row: []const f32, sigma_c: f32) f32 {
    if (row.len == 0) return 1.0;
    var sum_sq: f64 = 0;
    for (row) |x| {
        const v: f64 = @floatCast(x);
        sum_sq += v * v;
    }
    const rms: f32 = @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(row.len))));
    if (!(rms > 0.0) or !(sigma_c > 0.0)) return 1.0;
    return rms / sigma_c;
}

/// Encode one normalized 16x16 tile through the ported codec surface.
fn encodeExtraTile(
    codec: extra_codecs.Codec,
    target: *const [256]f32,
    words: []u32,
    q_out: *[256]i8,
) !void {
    if (codec.isPlain()) {
        const ones: [16]f32 = @splat(1.0);
        return extra_codecs.encodePlainSlab(codec, target, 16, null, &ones, q_out, words);
    }
    return extra_codecs.encodeU24Tile(codec, target, words, q_out);
}

fn encodeMatrixBlkExtra(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
) !q.MatrixEncoded {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    @memset(ids, codec.code_id);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const blk_scales: ?[]f16 = if (n_blk == 0) null else try allocator.alloc(f16, rows * n_blk);
    errdefer if (blk_scales) |bs| allocator.free(bs);

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);
    var target: [256]f32 = undefined;
    var q_tile: [256]i8 = undefined;

    var rt: usize = 0;
    while (rt < n_rt) : (rt += 1) {
        for (0..16) |rr| {
            const r = rt * 16 + rr;
            const dst = group[rr * cols ..][0..cols];
            @memcpy(dst, data[r * cols ..][0..cols]);
            try q.rot1d(dst, 0);
            scales[r] = extraRowScale(dst, codec.sigma_c);
            if (blk_scales) |bs| {
                var ss: f64 = 0;
                for (dst) |x| ss += @as(f64, x) * @as(f64, x);
                const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                for (0..n_blk) |b| {
                    const lo = b * blk_k;
                    const hi = lo + blk_k;
                    var sb: f64 = 0;
                    for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                    const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                    const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                    bs[r * n_blk + b] = @floatCast(rel);
                }
            }
        }
        for (0..n_kt) |kt| {
            const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
            for (0..16) |rr| {
                const r = rt * 16 + rr;
                const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                const sc = scales[r] * blk_rel;
                for (0..16) |cc| {
                    target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc] / sc;
                }
            }
            const tile_idx = rt * n_kt + kt;
            const words = codes[tile_idx * n_words ..][0..n_words];
            try encodeExtraTile(codec, &target, words, &q_tile);
        }
    }
    return .{
        .codes = codes,
        .tile_code_id = ids,
        .row_scale = scales,
        .blk_scale = blk_scales,
        .blk_k = blk_k,
    };
}

fn encodeMatrixGptqExtra(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
) !q.MatrixEncoded {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (hinv.len != cols * cols) return error.InvalidHessianShape;

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    @memset(ids, codec.code_id);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const wrot = try allocator.alloc(f32, rows * cols);
    defer allocator.free(wrot);
    for (0..rows) |r| {
        const dst = wrot[r * cols ..][0..cols];
        @memcpy(dst, data[r * cols ..][0..cols]);
        try q.rot1d(dst, 0);
        scales[r] = extraRowScale(dst, codec.sigma_c);
    }

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);
    var target: [256]f32 = undefined;
    var q_tile: [256]i8 = undefined;
    var rt: usize = 0;
    while (rt < n_rt) : (rt += 1) {
        for (0..16) |rr| {
            const r = rt * 16 + rr;
            const sc = scales[r];
            for (0..cols) |j| group[rr * cols + j] = wrot[r * cols + j] / sc;
        }
        for (0..n_kt) |kt| {
            for (0..16) |rr| {
                for (0..16) |cc| {
                    target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc];
                }
            }
            const tile_idx = rt * n_kt + kt;
            const words = codes[tile_idx * n_words ..][0..n_words];
            try encodeExtraTile(codec, &target, words, &q_tile);

            const next_col = (kt + 1) * 16;
            if (next_col >= cols) continue;
            for (0..16) |c| {
                const gc = kt * 16 + c;
                const hdiag = hinv[gc * cols + gc];
                if (hdiag <= 0) continue;
                for (next_col..cols) |j| {
                    const coef = hinv[gc * cols + j] / hdiag;
                    if (coef == 0) continue;
                    for (0..16) |rr| {
                        const e = target[rr * 16 + c] - @as(f32, @floatFromInt(q_tile[rr * 16 + c]));
                        group[rr * cols + j] -= e * coef;
                    }
                }
            }
        }
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales };
}

fn encodeMatrixBlkForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    batch: ?q.BatchEncoder,
) !q.MatrixEncoded {
    if (extraCodecFor(cid)) |codec| {
        return encodeMatrixBlkExtra(allocator, codec, rows, cols, data, blk_k);
    }
    return q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, batch);
}

fn encodeMatrixGptqForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
    batch: ?q.BatchEncoder,
) !q.MatrixEncoded {
    if (extraCodecFor(cid)) |codec| {
        return encodeMatrixGptqExtra(allocator, codec, rows, cols, data, hinv);
    }
    return q.encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, batch);
}

fn qadRefineExtraRowScales(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *q.MatrixEncoded,
) !void {
    if (rows != enc.row_scale.len or cols % 16 != 0 or rows % 16 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);
    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);
    var q_tile: [256]i8 = undefined;
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try q.rot1d(row_buf, 0);
        const rt = r / 16;
        const rr = r % 16;
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..n_kt) |kt| {
            const words = enc.codes[(rt * n_kt + kt) * n_words ..][0..n_words];
            try extra_codecs.decodeTile(codec, extra_codecs.Words.init(words), .{ .strict = true }, &q_tile);
            for (0..16) |cc| {
                const qv: f64 = @floatFromInt(q_tile[rr * 16 + cc]);
                num += @as(f64, row_buf[kt * 16 + cc]) * qv;
                den += qv * qv;
            }
        }
        if (den > 0) enc.row_scale[r] = @floatCast(num / den);
    }
}

fn qadRefineRowScalesForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *q.MatrixEncoded,
) !void {
    if (extraCodecFor(cid)) |codec| {
        return qadRefineExtraRowScales(allocator, codec, rows, cols, data, enc);
    }
    return q.qadRefineRowScales(allocator, cid, rows, cols, data, enc);
}

fn computeHessianInverseFromSamples(
    allocator: std.mem.Allocator,
    io: std.Io,
    sample_bytes: RawF32BytesConst,
    cols: usize,
) ![]f32 {
    if (cols == 0) return error.InvalidHessianShape;
    const row_bytes = std.math.mul(usize, cols, 4) catch return error.InvalidHessianShape;
    if (sample_bytes.len == 0 or sample_bytes.len % row_bytes != 0)
        return error.InvalidHessianSampleShape;
    const m = sample_bytes.len / row_bytes;
    if (m > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
        return error.InvalidHessianShape;
    const h_count = std.math.mul(usize, cols, cols) catch return error.InvalidHessianShape;
    const x: []const f32 = std.mem.bytesAsSlice(f32, sample_bytes);
    const h = try allocator.alloc(f32, h_count);
    defer allocator.free(h);
    _ = try accumulateHessian(allocator, io, x, h, m, cols);
    return computeHessianInverseFromF32(allocator, h, cols);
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
    if (std.mem.eql(u8, cmd, "dequant-model")) {
        const usage = "usage: hi2-zig dequant-model <quant.safetensors> <out_dir>\n";
        const quant_path = args.next() orelse {
            std.debug.print("dequant-model error: missing <quant.safetensors> and <out_dir>\n{s}", .{usage});
            return error.MissingPath;
        };
        if (std.mem.eql(u8, quant_path, "--help") or
            std.mem.eql(u8, quant_path, "-h"))
        {
            std.debug.print("{s}", .{usage});
            return;
        }
        const out_dir = args.next() orelse {
            std.debug.print("dequant-model error: missing <out_dir>\n{s}", .{usage});
            return error.MissingOutput;
        };
        if (args.next() != null) {
            std.debug.print("dequant-model error: unexpected extra arguments\n{s}", .{usage});
            return error.TooManyArgumentsForDequantModel;
        }
        var stderr_buf: [4096]u8 = undefined;
        var stderr_writer = std.Io.File.stderr().writerStreaming(init.io, &stderr_buf);
        defer stderr_writer.interface.flush() catch {};
        _ = try dequant.dequantModel(alloc, quant_path, out_dir, &stderr_writer.interface);
        return;
    }
    if (std.mem.eql(u8, cmd, "hessian-accumulate")) {
        const x_path = args.next() orelse return error.MissingPath;
        const h_path = args.next() orelse return error.MissingOutput;
        const m_s = args.next() orelse return error.MissingHessianRows;
        const k_s = args.next() orelse return error.MissingHessianCols;
        if (args.next() != null) return error.TooManyArgumentsForHessianAccumulate;
        const m = std.fmt.parseInt(usize, m_s, 10) catch return error.InvalidHessianDimensions;
        const k = std.fmt.parseInt(usize, k_s, 10) catch return error.InvalidHessianDimensions;
        if (m == 0 or k == 0 or m > std.math.maxInt(u32) or k > std.math.maxInt(u32))
            return error.InvalidHessianShape;
        const x_elems = std.math.mul(usize, m, k) catch return error.InvalidHessianShape;
        const h_elems = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;
        const x_bytes = std.math.mul(usize, x_elems, @sizeOf(f32)) catch return error.InvalidHessianShape;
        const read_limit = std.math.add(usize, x_bytes, 1) catch return error.InvalidHessianShape;
        const x_raw = readRawF32Bytes(alloc, init.io, x_path, read_limit) catch |err| switch (err) {
            error.StreamTooLong => return error.InvalidHessianInputSize,
            else => return err,
        };
        defer alloc.free(x_raw);
        if (x_raw.len != x_bytes) return error.InvalidHessianInputSize;
        const x: []const f32 = std.mem.bytesAsSlice(f32, x_raw);
        const h = try alloc.alloc(f32, h_elems);
        defer alloc.free(h);
        const used_metal = try accumulateHessian(alloc, init.io, x, h, m, k);
        try writeRawF32File(init.io, h_path, h);
        std.debug.print("hessian-accumulate: {d}x{d} -> {s} ({d}x{d}, {s})\n", .{
            m, k, h_path, k, k, if (used_metal) "metal-nax" else "cpu",
        });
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
        var kfd_batch = try maybeKfdBatch(alloc, init.io, cid, opts.kfd_hsaco);
        defer if (kfd_batch) |*k| k.deinit();
        const batch: ?q.BatchEncoder = if (metal_batch) |*m| m.encoder() else if (kfd_batch) |*k| kfdBatchEncoder(k, cid) else null;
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
            const hinv = if (opts.hessian_accumulate) blk_inv: {
                const xb = try readRawF32Bytes(alloc, init.io, hp, 1 << 34);
                defer alloc.free(xb);
                break :blk_inv try computeHessianInverseFromSamples(alloc, init.io, xb, cols);
            } else blk_inv: {
                const hb = try std.Io.Dir.cwd().readFileAlloc(init.io, hp, alloc, .limited(1 << 34));
                defer alloc.free(hb);
                break :blk_inv try computeHessianInverse(alloc, hb, cols);
            };
            defer alloc.free(hinv);
            break :blk try encodeMatrixGptqForCodec(alloc, cid, rows, cols, data, hinv, batch);
        } else try encodeMatrixBlkForCodec(alloc, cid, rows, cols, data, blk_k, batch);
        defer enc.deinit(alloc);
        if (do_qad) try qadRefineRowScalesForCodec(alloc, cid, rows, cols, data, &enc);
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
        var kfd_batch = try maybeKfdBatch(alloc, init.io, cid, opts.kfd_hsaco);
        defer if (kfd_batch) |*k| k.deinit();
        const batch: ?q.BatchEncoder = if (metal_batch) |*m| m.encoder() else if (kfd_batch) |*k| kfdBatchEncoder(k, cid) else null;
        if (hess_path != null and blk_k != 0) {
            std.debug.print("production policy error: --hessian/positional HESS GPTQ requires blk_k=0 (got {d}); use --target-bpw <=2.5 or --blk-k 0\n", .{blk_k});
            return error.ProductionHessianOptionConflictsWithBlkKOption;
        }
        const hess_bytes: ?RawF32Bytes = if (hess_path) |hp|
            try readRawF32Bytes(alloc, init.io, hp, 1 << 34)
        else
            null;
        defer {
            if (hess_bytes) |hb| alloc.free(hb);
        }
        var hess_hinv: ?[]f32 = null;
        var hess_hinv_cols: usize = 0;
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
                if (opts.hessian_accumulate) {
                    if (hess_hinv == null or hess_hinv_cols != cols) {
                        if (hess_hinv) |old| {
                            alloc.free(old);
                            hess_hinv = null;
                        }
                        hess_hinv = try computeHessianInverseFromSamples(alloc, init.io, hb, cols);
                        hess_hinv_cols = cols;
                    }
                    break :blk try encodeMatrixGptqForCodec(alloc, cid, rows, cols, data, hess_hinv.?, batch);
                }
                if (hb.len != cols * cols * 4) return error.InvalidModelHessianShapeForHessianOption;
                if (hess_hinv == null or hess_hinv_cols != cols) {
                    if (hess_hinv) |old| {
                        alloc.free(old);
                        hess_hinv = null;
                    }
                    hess_hinv = try computeHessianInverse(alloc, hb, cols);
                    hess_hinv_cols = cols;
                }
                break :blk try encodeMatrixGptqForCodec(alloc, cid, rows, cols, data, hess_hinv.?, batch);
            } else try encodeMatrixBlkForCodec(alloc, cid, rows, cols, data, blk_k, batch);
            errdefer enc.deinit(alloc);
            if (do_qad) try qadRefineRowScalesForCodec(alloc, cid, rows, cols, data, &enc);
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
    std.debug.print(
        "usage: hi2-zig <selftest|bench|inspect|verify-model|dequant-model|hessian-accumulate|quantize-tensor|quantize-model|encode-row> ...\n",
        .{},
    );
}

test "batch backend capability lookup rejects unimplemented codecs" {
    for ([_]u8{ 2, 5, 8, 11, 12, 15 }) |cid| {
        try std.testing.expect(kfdKernelSupports(cid));
        try std.testing.expect(metalTableSupports(cid));
    }
    for ([_]u8{ 0, 1, 3, 4, 6, 7, 14, 16, 17, 18 }) |cid| {
        try std.testing.expect(!kfdKernelSupports(cid));
        try std.testing.expect(!metalTableSupports(cid));
    }
    // Scalar-only codecs must not select a KFD batch runtime even when a
    // HSACO directory was requested.
    for ([_]u8{ 0, 16 }) |cid| {
        if (try maybeKfdBatch(std.testing.allocator, std.testing.io, cid, "/nonexistent")) |runtime| {
            var owned = runtime;
            owned.deinit();
            return error.ScalarCodecSelectedKfdBatch;
        }
    }
}

test "parseQuantCli accepts hessian-accumulate option" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "tensor",
        "out.safetensors",
        "--hessian",
        "samples.f32",
        "--hessian-accumulate",
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expect(opts.hessian_accumulate);
    try std.testing.expectEqualStrings("samples.f32", opts.hessian.?);

    var no_hessian = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "tensor",
        "out.safetensors",
        "--hessian-accumulate",
    });
    defer no_hessian.deinit(allocator);
    try std.testing.expectError(
        error.HessianAccumulateRequiresHessianOption,
        resolveQuantOptions(&no_hessian, 3),
    );
}

test "hessian-accumulate CPU and Metal parity" {
    const allocator = std.testing.allocator;
    const shapes = [_]struct { m: usize, k: usize }{
        .{ .m = 16, .k = 16 },
        .{ .m = 33, .k = 65 },
        .{ .m = 65, .k = 33 },
        .{ .m = 2145, .k = 20 },
    };
    for (shapes) |shape| {
        const x = try allocator.alloc(f32, shape.m * shape.k);
        defer allocator.free(x);
        for (x, 0..) |*value, i| {
            const raw: i32 = @as(i32, @intCast((i * 13 + 3) % 17)) - 8;
            value.* = @as(f32, @floatFromInt(raw)) * 0.0625;
        }
        const expected = try allocator.alloc(f32, shape.k * shape.k);
        defer allocator.free(expected);
        accumulateHessianCpu(expected, x, shape.m, shape.k);
        const got = try allocator.alloc(f32, shape.k * shape.k);
        defer allocator.free(got);
        const used_metal = try accumulateHessian(allocator, std.testing.io, x, got, shape.m, shape.k);
        var max_err: f32 = 0;
        for (expected, got) |lhs, rhs| {
            const diff = @abs(lhs - rhs);
            if (diff > max_err) max_err = diff;
        }
        if (used_metal) {
            try std.testing.expect(max_err <= 1e-4);
        } else {
            try std.testing.expectEqual(@as(f32, 0), max_err);
        }
    }
}

test "accumulated Hessian keeps GPTQ inverse-Hessian semantics" {
    const allocator = std.testing.allocator;
    const m: usize = 12;
    const k: usize = 8;
    var x: [m * k]f32 = undefined;
    for (&x, 0..) |*value, i| {
        const raw: i32 = @as(i32, @intCast((i * 7 + 1) % 11)) - 5;
        value.* = @as(f32, @floatFromInt(raw)) * 0.125;
    }
    var h: [k * k]f32 = undefined;
    accumulateHessianCpu(&h, &x, m, k);
    const from_f32 = try computeHessianInverseFromF32(allocator, &h, k);
    defer allocator.free(from_f32);
    const from_bytes = try computeHessianInverse(allocator, std.mem.sliceAsBytes(&h), k);
    defer allocator.free(from_bytes);
    for (from_f32, from_bytes) |lhs, rhs| {
        try std.testing.expectApproxEqAbs(lhs, rhs, 1e-7);
    }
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

test "cli extra codec 9 encodes decodable tile words and verifies with finite SQNR" {
    const allocator = std.testing.allocator;
    const codec = try extra_codecs.codecById(9);
    try std.testing.expectEqual(@as(u8, 9), codec.code_id);
    try std.testing.expectEqual(@as(u16, 32), codec.n_words);

    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "layer.weight", "out.safetensors", "--codec", codec.name,
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expectEqual(@as(u8, 9), opts.codec_id);

    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        const raw: i32 = @intCast((i * 13 + 7) % 29);
        x.* = @as(f32, @floatFromInt(raw - 14)) / 5.0;
    }
    var enc = try encodeMatrixBlkForCodec(allocator, opts.codec_id, rows, cols, &data, 0, null);
    defer enc.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
    try std.testing.expectEqual(@as(u8, 9), enc.tile_code_id[0]);
    try std.testing.expectEqual(rows, enc.row_scale.len);
    const n_kt = cols / 16;
    const n_words: usize = codec.n_words;
    try std.testing.expectEqual(n_kt * n_words, enc.codes.len);

    var nonzero_words: usize = 0;
    var nonzero_q: usize = 0;
    for (0..n_kt) |kt| {
        const words = enc.codes[kt * n_words ..][0..n_words];
        var decoded_port: [256]i8 = undefined;
        try extra_codecs.decodeTile(codec, extra_codecs.Words.init(words), .{ .strict = true }, &decoded_port);
        var decoded_v6: [256]i8 = undefined;
        try v6.decodeTileV6(9, words, null, null, true, &decoded_v6);
        try std.testing.expectEqualSlices(i8, &decoded_port, &decoded_v6);
        for (words) |w| {
            if (w != 0) nonzero_words += 1;
        }
        for (decoded_port) |qv| {
            if (qv != 0) nonzero_q += 1;
        }
    }
    try std.testing.expect(nonzero_words > 0);
    try std.testing.expect(nonzero_q > 0);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/src.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(src_path);
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(quant_path);
    const src_shape = [_]usize{ rows, cols };
    try sw.write(allocator, std.testing.io, src_path, &.{
        .{ .name = "layer.weight", .dtype = "F32", .shape = &src_shape, .data = std.mem.sliceAsBytes(&data) },
    });
    const codes_shape = [_]usize{enc.codes.len};
    const ids_shape = [_]usize{enc.tile_code_id.len};
    const scales_shape = [_]usize{enc.row_scale.len};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &codes_shape, .data = std.mem.sliceAsBytes(enc.codes) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &ids_shape, .data = enc.tile_code_id },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &scales_shape, .data = std.mem.sliceAsBytes(enc.row_scale) },
    });
    var report = try verify.verifyModel(allocator, std.testing.io, src_path, quant_path);
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), report.tensors.len);
    try std.testing.expectEqual(@as(?u8, 9), report.tensors[0].cid);
    try std.testing.expect(std.math.isFinite(report.sqnr_db));
    try std.testing.expect(report.sqnr_db > 0.0);
}
