//! Lossless streaming packer for native DeepSeek-V4.1 safetensors checkpoints.
//! Keep checkpoint tensor names, dtypes, shapes, and bytes, including packed
//! I8 FP4 experts, FP8 32x32 scale tiles, and per-row FP8 Engram scales.

const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const st = @import("../../loader/safetensors.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const model_pack = @import("../pack.zig");
const loader = @import("loader.zig");

const Source = st_dir.SafetensorsDir.LookupResult;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Checkpoint = struct {
    tensors: std.ArrayList(Source) = .empty,
    names: std.StringHashMap(usize),

    fn deinit(self: *Checkpoint, allocator: std.mem.Allocator) void {
        self.names.deinit();
        self.tensors.deinit(allocator);
    }

    fn get(self: *const Checkpoint, name: []const u8) ?Source {
        const idx = self.names.get(name) orelse return null;
        return self.tensors.items[idx];
    }

    fn addFile(self: *Checkpoint, allocator: std.mem.Allocator, file: *const st.SafetensorsFile) !void {
        for (file.tensors) |*tm| {
            if (std.mem.startsWith(u8, tm.name, "meta.")) return error.ReservedTensorName;
            const entry = try self.names.getOrPut(tm.name);
            if (entry.found_existing) return error.DuplicateTensor;
            entry.value_ptr.* = self.tensors.items.len;
            var num_bytes = tm.dtype.byteSize();
            for (tm.shapeSlice()) |dim| num_bytes = try std.math.mul(usize, num_bytes, dim);
            const bytes = file.tensorBytes(tm);
            if (num_bytes != bytes.len) return error.InvalidWeightShape;
            try self.tensors.append(allocator, .{ .meta = tm, .bytes = bytes });
        }
    }
};

fn isIndexedShard(dir: *const st_dir.SafetensorsDir, name: []const u8) bool {
    for (dir.shard_names.items) |shard| {
        if (std.mem.eql(u8, shard, name)) return true;
    }
    return false;
}

fn isArchivedShard(dir: *const st_dir.SafetensorsDir, name: []const u8) bool {
    return isIndexedShard(dir, name) or (std.mem.eql(u8, name, "mtp.safetensors") and dir.mtp_file != null);
}

fn validateSourceDirMembership(dir: *const st_dir.SafetensorsDir) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var source_dir = std.Io.Dir.cwd().openDir(io, dir.dir_path, .{ .iterate = true }) catch return error.CheckpointChanged;
    defer source_dir.close(io);
    var iter = source_dir.iterate();
    while (iter.next(io) catch return error.CheckpointChanged) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (!isArchivedShard(dir, entry.name)) return error.CheckpointChanged;
    }
}

fn collectCheckpoint(allocator: std.mem.Allocator, dir: *st_dir.SafetensorsDir) !Checkpoint {
    // The pack command can prune source shards. Reject unindexed safetensors
    // so no checkpoint tensors would be lost by that existing option.
    const io = std.Io.Threaded.global_single_threaded.io();
    var source_dir = try std.Io.Dir.cwd().openDir(io, dir.dir_path, .{ .iterate = true });
    defer source_dir.close(io);
    var iter = source_dir.iterate();
    while (try iter.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (!isArchivedShard(dir, entry.name)) return error.InvalidSafetensorsIndex;
    }
    var result = Checkpoint{ .names = std.StringHashMap(usize).init(allocator) };
    errdefer result.deinit(allocator);
    for (dir.shard_names.items, 0..) |name, idx| {
        if (!std.mem.eql(u8, std.fs.path.basename(name), name) or !std.mem.endsWith(u8, name, ".safetensors") or std.mem.indexOfAny(u8, name, "\n\t") != null) return error.InvalidSafetensorsIndex;
        const file = try dir.openShard(idx);
        for (file.tensors) |tm| {
            if (dir.key_to_shard.get(tm.name) != idx) return error.InvalidSafetensorsIndex;
        }
        try result.addFile(allocator, file);
    }
    if (result.tensors.items.len != dir.key_to_shard.count()) return error.InvalidSafetensorsIndex;
    if (dir.mtp_file) |*file| {
        if (!isIndexedShard(dir, "mtp.safetensors")) try result.addFile(allocator, file);
    }
    if (result.tensors.items.len == 0) return error.MissingTensor;
    return result;
}

fn nativeScaleName(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    const suffix = ".weight";
    if (std.mem.endsWith(u8, name, suffix)) {
        return std.fmt.allocPrint(allocator, "{s}.scale", .{name[0 .. name.len - suffix.len]});
    }
    return loader.resolveScaleTensorName(allocator, name);
}

fn isMatrixName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, ".blocks") or std.mem.endsWith(u8, name, "_blocks");
}

fn hasScaleSuffix(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".scale") or
        std.mem.endsWith(u8, name, ".scales") or
        std.mem.endsWith(u8, name, "_scales") or
        std.mem.endsWith(u8, name, "_scale_inv");
}

fn validateQuantizedMatrices(allocator: std.mem.Allocator, checkpoint: *const Checkpoint, mc: *const model_config.ModelConfig) !void {
    const matched = try allocator.alloc(bool, checkpoint.tensors.items.len);
    defer allocator.free(matched);
    @memset(matched, false);
    var found_fp4 = false;
    var found_fp8 = false;
    for (checkpoint.tensors.items) |tensor| {
        const tm = tensor.meta;
        if (!isMatrixName(tm.name)) continue;
        if (tm.dtype != .i8 and tm.dtype != .u8 and tm.dtype != .f8_e4m3) continue;
        const kind = loader.classifyLayerMatrixKind(mc, tm.name);
        const packed_fp4 = kind == .mxfp4_ue8m0_32;
        if (kind == .unquantized or (packed_fp4 and tm.dtype == .f8_e4m3) or (!packed_fp4 and tm.dtype == .i8)) return error.InvalidWeightDType;
        if (tm.ndim != 2 or tm.shape[0] == 0 or tm.shape[1] == 0) return error.InvalidWeightShape;
        const rows = tm.shape[0];
        const cols = if (packed_fp4) try std.math.mul(usize, tm.shape[1], 2) else tm.shape[1];
        if (cols % 32 != 0) return error.UnalignedQuantK;

        const native_name = try nativeScaleName(allocator, tm.name);
        defer allocator.free(native_name);
        const alternate_name = try loader.resolveScaleTensorName(allocator, tm.name);
        defer allocator.free(alternate_name);
        const scale_idx = checkpoint.names.get(native_name) orelse checkpoint.names.get(alternate_name) orelse return error.MissingQuantScale;
        if (!std.mem.eql(u8, native_name, alternate_name) and checkpoint.names.contains(native_name) and checkpoint.names.contains(alternate_name)) return error.AmbiguousQuantScale;
        const scale = checkpoint.tensors.items[scale_idx].meta;
        if (scale.dtype != .f8_e8m0 and scale.dtype != .u8) return error.InvalidScaleDType;
        if (scale.ndim != 2 or scale.shape[1] != cols / 32) return error.InvalidScaleShape;
        // FP4 uses per-row groups. Native dense FP8 uses 32x32 tiles; Engram
        // embedding tables use per-row groups (including non-multiple-of-32 N).
        const tiled_rows = rows / 32 + @intFromBool(rows % 32 != 0);
        const row_scales_required = packed_fp4 or std.mem.endsWith(u8, tm.name, ".engram.embed.weight");
        if (scale.shape[0] != rows and (row_scales_required or scale.shape[0] != tiled_rows)) return error.InvalidScaleShape;
        matched[scale_idx] = true;
        if (packed_fp4) found_fp4 = true else found_fp8 = true;
    }
    for (checkpoint.tensors.items, matched) |tensor, is_matched| {
        if (is_matched) continue;
        if (tensor.meta.dtype == .f8_e8m0 or (tensor.meta.dtype == .u8 and hasScaleSuffix(tensor.meta.name))) return error.MissingQuantWeight;
    }
    const want_fp4 = mc.quant_format == .mxfp4 or mc.quant_format == .mxfp4_mxfp8;
    const want_fp8 = mc.quant_format == .mxfp8 or mc.quant_format == .mxfp4_mxfp8;
    if (found_fp4 != want_fp4 or found_fp8 != want_fp8) return error.MissingQuantWeight;
}

fn requireQuantizedMatrix(checkpoint: *const Checkpoint, mc: *const model_config.ModelConfig, prefix: []const u8) !void {
    var name_buf: [128]u8 = undefined;
    for ([_][]const u8{ ".weight", ".blocks", "_blocks" }) |suffix| {
        const name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ prefix, suffix });
        if (checkpoint.get(name)) |tensor| {
            const kind = loader.classifyLayerMatrixKind(mc, name);
            const dtype = tensor.meta.dtype;
            if (kind == .mxfp4_ue8m0_32) {
                if (dtype != .i8 and dtype != .u8) return error.InvalidWeightDType;
            } else if (dtype != .f8_e4m3 and dtype != .u8) return error.InvalidWeightDType;
            return;
        }
    }
    return error.MissingQuantWeight;
}

fn validateLayerCoverage(checkpoint: *const Checkpoint, mc: *const model_config.ModelConfig) !void {
    const dense_projections = [_][]const u8{
        "attn.wq_a",             "attn.wq_b",             "attn.wkv",              "attn.wo_a", "attn.wo_b",
        "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3",
    };
    var prefix_buf: [112]u8 = undefined;
    for (0..mc.num_hidden_layers) |layer| {
        for (dense_projections) |projection| {
            const prefix = try std.fmt.bufPrint(&prefix_buf, "layers.{d}.{s}", .{ layer, projection });
            try requireQuantizedMatrix(checkpoint, mc, prefix);
        }
        for (0..mc.n_routed_experts) |expert| {
            for ([_][]const u8{ "w1", "w2", "w3" }) |projection| {
                const prefix = try std.fmt.bufPrint(&prefix_buf, "layers.{d}.ffn.experts.{d}.{s}", .{ layer, expert, projection });
                try requireQuantizedMatrix(checkpoint, mc, prefix);
            }
        }
    }
}

fn validateCheckpoint(allocator: std.mem.Allocator, checkpoint: *const Checkpoint, mc: *const model_config.ModelConfig) !void {
    if (mc.arch != .deepseek41) return error.UnsupportedModelArchitecture;
    try mc.validateKernelSupport();
    if (!mc.quant_format.isMxfp() or mc.mxfp_group_size != 32) return error.UnsupportedQuantMethod;
    const embed = checkpoint.get("embed.weight") orelse return error.MissingTensor;
    const head = checkpoint.get("head.weight") orelse return error.MissingTensor;
    const norm = checkpoint.get("norm.weight") orelse return error.MissingTensor;
    for ([_]Source{ embed, head }) |tensor| {
        if (tensor.meta.dtype != .bf16 and tensor.meta.dtype != .f16) return error.InvalidWeightDType;
        if (!std.mem.eql(usize, tensor.meta.shapeSlice(), &.{ mc.vocab_size, mc.hidden_size })) return error.InvalidWeightShape;
    }
    if (norm.meta.dtype != .bf16 and norm.meta.dtype != .f16 and norm.meta.dtype != .f32) return error.InvalidWeightDType;
    if (!std.mem.eql(usize, norm.meta.shapeSlice(), &.{mc.hidden_size})) return error.InvalidWeightShape;
    try validateQuantizedMatrices(allocator, checkpoint, mc);
    try validateLayerCoverage(checkpoint, mc);
}

fn readSidecar(allocator: std.mem.Allocator, dir_path: []const u8, name: []const u8, max_bytes: usize) !?[]u8 {
    const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
    defer allocator.free(path);
    return model_config.readSmallFilePosix(allocator, path, max_bytes);
}

const Metadata = struct {
    name: []const u8,
    bytes: []const u8,
};

fn hashSourceFile(allocator: std.mem.Allocator, h: *Sha256, dir_path: []const u8, name: []const u8, file: *const st.SafetensorsFile) !void {
    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, name }, 0);
    defer allocator.free(path);
    const mapped_identity = file.identity orelse return error.CheckpointChanged;
    const current_identity = st.FileIdentity.statPath(path.ptr) catch return error.CheckpointChanged;
    if (!std.meta.eql(mapped_identity, current_identity)) return error.CheckpointChanged;
    h.update(name);
    h.update("\x00");
    var buf: [192]u8 = undefined;
    const identity = try mapped_identity.formatSlice(&buf);
    h.update(identity);
    h.update("\x00");
    h.update(file.raw_slice[0..file.payload_start]);
}

fn sourceId(allocator: std.mem.Allocator, dir: *const st_dir.SafetensorsDir, metadata: []const Metadata) ![32]u8 {
    try validateSourceDirMembership(dir);
    var h = Sha256.init(.{});
    h.update("deepseek41-native-v2\x00");
    for (metadata) |entry| {
        h.update(entry.name);
        h.update("\x00");
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, entry.bytes.len, .little);
        h.update(&len);
        h.update(entry.bytes);
    }
    for (dir.shard_names.items, dir.shard_files.items) |name, *file| {
        try hashSourceFile(allocator, &h, dir.dir_path, name, &file.*.?);
    }
    if (dir.mtp_file) |*file| {
        if (!isIndexedShard(dir, "mtp.safetensors")) try hashSourceFile(allocator, &h, dir.dir_path, "mtp.safetensors", file);
    }
    return h.finalResult();
}

fn openAtReadOnlyFd(dir_fd: st.Fd, name: [*:0]const u8) !st.Fd {
    if (comptime is_linux) {
        const rc = linux.openat(dir_fd, name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.CheckpointChanged;
        return @intCast(rc);
    } else {
        const rc = std.c.openat(dir_fd, name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (rc < 0) return error.CheckpointChanged;
        return @intCast(rc);
    }
}

fn closeFd(fd: st.Fd) void {
    if (comptime is_linux) {
        _ = linux.close(fd);
    } else {
        _ = std.c.close(fd);
    }
}

fn appendVerifiedShardLine(
    allocator: std.mem.Allocator,
    dir_fd: st.Fd,
    name: []const u8,
    mapped_id: st.FileIdentity,
    hash_buf: []u8,
    writer: *std.Io.Writer,
) !void {
    const name_z = try allocator.allocSentinel(u8, name.len, 0);
    defer allocator.free(name_z);
    @memcpy(name_z, name);
    const fd = try openAtReadOnlyFd(dir_fd, name_z.ptr);
    defer closeFd(fd);
    const pre_id = st.FileIdentity.statFd(fd) catch return error.CheckpointChanged;
    if (!std.meta.eql(pre_id, mapped_id)) return error.CheckpointChanged;
    const digest = st.hashFdSha256(fd, mapped_id.size, hash_buf) catch return error.CheckpointChanged;
    const post_id = st.FileIdentity.statFd(fd) catch return error.CheckpointChanged;
    if (!std.meta.eql(post_id, mapped_id)) return error.CheckpointChanged;
    var id_buf: [192]u8 = undefined;
    const id_slice = try mapped_id.formatSlice(&id_buf);
    const hex = std.fmt.bytesToHex(digest, .lower);
    try writer.print("{s}\t{s}\t{s}\n", .{ name, id_slice, &hex });
}

fn validateNativeLayoutConfig(config: std.json.ObjectMap) !void {
    if (config.get("first_k_dense_replace")) |dense_layers| {
        if (dense_layers != .integer or dense_layers.integer != 0) return error.UnsupportedModelDimensions;
    }
    if (config.get("n_shared_experts")) |shared_experts| {
        if (shared_experts != .integer or shared_experts.integer < 1) return error.UnsupportedModelDimensions;
    }
}

pub fn packDeepSeek41CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var cfgs = try model_pack.loadModelConfigs(allocator, model_dir, true);
    defer cfgs.deinit(allocator);
    const cfg_json = cfgs.cfg_json orelse return error.MissingConfigJson;
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{});
    defer parsed.deinit();
    // Hybrid checkpoints use external expert/Engram data instead of native shards.
    if (parsed.value.object.contains("kp_iq")) return error.UnsupportedQuantMethod;
    // The native 1214 short-spelling layout has routed and shared experts in every layer.
    try validateNativeLayoutConfig(parsed.value.object);
    if (parsed.value.object.get("text_config")) |text_config| {
        if (text_config == .object) try validateNativeLayoutConfig(text_config.object);
    }
    if (parsed.value.object.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("scale_fmt")) |fmt| {
                if (fmt != .string or !std.mem.eql(u8, fmt.string, "ue8m0")) return error.UnsupportedQuantMethod;
            }
            if (qc.object.get("weight_block_size")) |block| {
                if (block != .array or block.array.items.len != 2 or block.array.items[0] != .integer or block.array.items[1] != .integer) return error.UnsupportedQuantMethod;
                if ((block.array.items[0].integer != 1 and block.array.items[0].integer != 32) or block.array.items[1].integer != 32) return error.UnsupportedQuantMethod;
            }
        }
    }
    const flags = try loader.packFlagsForConfig(&cfgs.mc);
    const pack_meta: hix2pack.ModelMeta = .{
        .hidden_size = cfgs.mc.hidden_size,
        .num_layers = cfgs.mc.num_hidden_layers,
        .vocab_size = cfgs.mc.vocab_size,
        .n_experts = cfgs.mc.n_routed_experts,
        .intermediate_size = cfgs.mc.intermediate_size,
        .flags = flags,
    };
    const lock = try model_pack.PackLock.acquire(allocator, out_pack_path);
    defer lock.release();
    var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();
    var checkpoint = try collectCheckpoint(allocator, &dir);
    defer checkpoint.deinit(allocator);
    try validateCheckpoint(allocator, &checkpoint, &cfgs.mc);

    const sidecar_names = [_][]const u8{ "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "params.json" };
    const meta_names = [_][]const u8{ "meta.tokenizer_json", "meta.tokenizer_config_json", "meta.chat_template", "meta.params_json" };
    var sidecars: [sidecar_names.len]?[]u8 = @splat(null);
    defer for (sidecars) |bytes| if (bytes) |b| allocator.free(b);
    var metadata: std.ArrayList(Metadata) = .empty;
    defer metadata.deinit(allocator);
    try metadata.append(allocator, .{ .name = "meta.config_json", .bytes = cfg_json });
    if (cfgs.gen_json) |bytes| try metadata.append(allocator, .{ .name = "meta.generation_config_json", .bytes = bytes });
    for (sidecar_names, meta_names, &sidecars) |file_name, meta_name, *sidecar| {
        sidecar.* = try readSidecar(allocator, model_dir, file_name, 96 * 1024 * 1024);
        if (sidecar.*) |bytes| try metadata.append(allocator, .{ .name = meta_name, .bytes = bytes });
    }
    var source_shards_len: usize = 0;
    for (dir.shard_names.items, dir.shard_files.items) |name, *sf_opt| {
        const mapped_id = sf_opt.*.?.identity orelse return error.CheckpointChanged;
        var id_buf: [192]u8 = undefined;
        const id_slice = try mapped_id.formatSlice(&id_buf);
        source_shards_len += name.len + 1 + id_slice.len + 1 + 64 + 1;
    }
    if (dir.mtp_file) |*mtp_sf| {
        if (!isIndexedShard(&dir, "mtp.safetensors")) {
            const mapped_id = mtp_sf.identity orelse return error.CheckpointChanged;
            var id_buf: [192]u8 = undefined;
            const id_slice = try mapped_id.formatSlice(&id_buf);
            source_shards_len += "mtp.safetensors".len + 1 + id_slice.len + 1 + 64 + 1;
        }
    }
    const source_meta_count = metadata.items.len;
    const src_id = try sourceId(allocator, &dir, metadata.items);
    if (model_pack.checkExistingPack(allocator, out_pack_path, flags, &src_id)) |existing| {
        if (std.meta.eql(existing.meta, pack_meta)) {
            const final_id = try sourceId(allocator, &dir, metadata.items);
            if (!std.mem.eql(u8, &src_id, &final_id)) return error.CheckpointChanged;
            try out.print("[pack-deepseek41] reusing up-to-date pack ({d} entries)\n", .{existing.num_entries});
            return existing;
        }
    }
    try metadata.append(allocator, .{ .name = "meta.source_id", .bytes = &src_id });

    // Shapes are borrowed from the stable shard metadata; the stream writer
    // owns its own copy of the plan and reads each mmap slice in turn.
    const plan = try allocator.alloc(hix2pack.PackPlanItem, checkpoint.tensors.items.len + metadata.items.len + 1);
    defer allocator.free(plan);
    const metadata_shapes = try allocator.alloc([1]usize, metadata.items.len + 1);
    defer allocator.free(metadata_shapes);
    for (checkpoint.tensors.items, plan[0..checkpoint.tensors.items.len]) |tensor, *item| {
        item.* = .{ .name = tensor.meta.name, .dtype = tensor.meta.dtype, .shape = tensor.meta.shapeSlice(), .byte_len = tensor.bytes.len };
    }
    for (metadata.items, metadata_shapes[0..metadata.items.len], plan[checkpoint.tensors.items.len .. checkpoint.tensors.items.len + metadata.items.len]) |entry, *shape, *item| {
        shape.* = .{entry.bytes.len};
        item.* = .{ .name = entry.name, .dtype = .u8, .shape = shape, .byte_len = entry.bytes.len };
    }
    metadata_shapes[metadata.items.len] = .{source_shards_len};
    plan[checkpoint.tensors.items.len + metadata.items.len] = .{
        .name = "meta.source_shards",
        .dtype = .u8,
        .shape = &metadata_shapes[metadata.items.len],
        .byte_len = source_shards_len,
    };
    const tmp_path = try model_pack.allocTmpPathZ(allocator, out_pack_path);
    defer allocator.free(tmp_path);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, tmp_path, pack_meta, plan);
    defer sw.deinit();
    errdefer if (comptime is_linux) {
        _ = linux.unlink(tmp_path.ptr);
    } else {
        _ = std.c.unlink(tmp_path.ptr);
    };
    try out.print("[pack-deepseek41] streaming {d} native tensors with original dtypes and shapes\n", .{checkpoint.tensors.items.len});
    try out.flush();
    for (checkpoint.tensors.items) |tensor| try sw.writeNextEntry(tensor.meta.name, tensor.bytes);
    for (metadata.items) |entry| try sw.writeNextEntry(entry.name, entry.bytes);
    const dir_path_z = try allocator.allocSentinel(u8, dir.dir_path.len, 0);
    defer allocator.free(dir_path_z);
    @memcpy(dir_path_z, dir.dir_path);
    const dir_fd: st.Fd = if (comptime is_linux) blk_lnx: {
        const dir_fd_rc = linux.open(dir_path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
        if (linux.errno(dir_fd_rc) != .SUCCESS) return error.CheckpointChanged;
        break :blk_lnx @intCast(dir_fd_rc);
    } else blk_pos: {
        const dir_fd_rc = std.c.open(dir_path_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (dir_fd_rc < 0) return error.CheckpointChanged;
        break :blk_pos @intCast(dir_fd_rc);
    };
    defer closeFd(dir_fd);
    const hash_buf = try allocator.alloc(u8, 1024 * 1024);
    defer allocator.free(hash_buf);
    var source_shards: std.Io.Writer.Allocating = .init(allocator);
    defer source_shards.deinit();
    for (dir.shard_names.items, dir.shard_files.items) |name, *sf_opt| {
        const mapped_id = sf_opt.*.?.identity orelse return error.CheckpointChanged;
        try appendVerifiedShardLine(allocator, dir_fd, name, mapped_id, hash_buf, &source_shards.writer);
    }
    if (dir.mtp_file) |*mtp_sf| {
        if (!isIndexedShard(&dir, "mtp.safetensors")) {
            const mapped_id = mtp_sf.identity orelse return error.CheckpointChanged;
            try appendVerifiedShardLine(allocator, dir_fd, "mtp.safetensors", mapped_id, hash_buf, &source_shards.writer);
        }
    }
    if (source_shards.written().len != source_shards_len) return error.CheckpointChanged;
    try sw.writeNextEntry("meta.source_shards", source_shards.written());
    const hdr = try sw.finish();
    if (comptime is_linux) {
        if (linux.errno(linux.fsync(sw.fd)) != .SUCCESS) return error.WriteFailed;
    } else {
        if (std.c.fsync(sw.fd) != 0) return error.WriteFailed;
    }
    const final_id = try sourceId(allocator, &dir, metadata.items[0..source_meta_count]);
    if (!std.mem.eql(u8, &src_id, &final_id)) return error.CheckpointChanged;
    try model_pack.renameTmpOver(allocator, tmp_path, out_pack_path);
    return hdr;
}

const fixture_config =
    \\{"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],
    \\ "quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"},
    \\ "text_config":{"hidden_size":128,"vocab_size":4,"num_hidden_layers":1,"num_attention_heads":4,
    \\ "qk_rope_head_dim":32,"n_routed_experts":1,"moe_intermediate_size":64}}
;

const FixtureTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeFixtureShard(dir: std.Io.Dir, io: std.Io, name: []const u8, tensors: []const FixtureTensor) !void {
    var header: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer header.deinit();
    try header.writer.writeAll("{");
    var offset: usize = 0;
    for (tensors, 0..) |tensor, i| {
        if (i != 0) try header.writer.writeAll(",");
        try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ tensor.name, tensor.dtype });
        for (tensor.shape, 0..) |dim, j| {
            if (j != 0) try header.writer.writeAll(",");
            try header.writer.print("{d}", .{dim});
        }
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + tensor.data.len });
        offset += tensor.data.len;
    }
    try header.writer.writeAll("}");
    var size: [8]u8 = undefined;
    std.mem.writeInt(u64, &size, header.written().len, .little);
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &size);
    try file.writeStreamingAll(io, header.written());
    for (tensors) |tensor| try file.writeStreamingAll(io, tensor.data);
}

fn writeFixtureIndex(dir: std.Io.Dir, io: std.Io, a: []const FixtureTensor, b: []const FixtureTensor) !void {
    var json: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json.deinit();
    try json.writer.writeAll("{\"weight_map\":{");
    var first = true;
    for ([_][]const FixtureTensor{ a, b }, [_][]const u8{ "a.safetensors", "b.safetensors" }) |tensors, shard| {
        for (tensors) |tensor| {
            if (!first) try json.writer.writeAll(",");
            first = false;
            try json.writer.print("\"{s}\":\"{s}\"", .{ tensor.name, shard });
        }
    }
    try json.writer.writeAll("}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = json.written() });
}

const RenameOnFlush = struct {
    dir: std.Io.Dir,
    io: std.Io,
    src_name: []const u8,
    dst_name: []const u8,

    fn print(_: *RenameOnFlush, comptime _: []const u8, _: anytype) !void {}

    fn flush(self: *RenameOnFlush) !void {
        try self.dir.rename(self.src_name, self.dir, self.dst_name, self.io);
    }
};

fn expectPackedTensor(allocator: std.mem.Allocator, pack: *const hix2pack.Hix2PackStream, tensor: FixtureTensor) !void {
    const entry = pack.getEntry(tensor.name) orelse return error.MissingTensor;
    try std.testing.expectEqual(try st.DType.fromStr(tensor.dtype), entry.dtype);
    try std.testing.expectEqualSlices(usize, tensor.shape, entry.shapeSlice());
    try std.testing.expectEqual(@as(u64, 0), entry.data_offset % hix2pack.ENTRY_PAYLOAD_ALIGN);
    const bytes = try pack.readEntryAlloc(allocator, tensor.name);
    defer allocator.free(bytes);
    try std.testing.expectEqualSlices(u8, tensor.data, bytes);
}

test "pack DeepSeek 1214 preserves native mixed tensor layouts, metadata, and atomic retries" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer allocator.free(path);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/packed.hix2pack", .{path});
    defer allocator.free(out_path);
    const emb: [4 * 128 * 2]u8 = @splat(0x33);
    const norm: [128 * 2]u8 = @splat(0x3f);
    const fp8: [64 * 128]u8 = @splat(0x38);
    const fp4: [64 * 64]u8 = @splat(0xA7);
    const fp4_scales: [64 * 4]u8 = @splat(127);
    const engram: [96]u8 = @splat(0x42);
    const part_a = [_]FixtureTensor{
        .{ .name = "embed.weight", .dtype = "BF16", .shape = &.{ 4, 128 }, .data = &emb },
        .{ .name = "layers.0.attn.wq_a.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.ffn.experts.0.w1.weight", .dtype = "I8", .shape = &.{ 64, 64 }, .data = &fp4 },
        .{ .name = "head.weight", .dtype = "BF16", .shape = &.{ 4, 128 }, .data = &emb },
        .{ .name = "norm.weight", .dtype = "BF16", .shape = &.{128}, .data = &norm },
        .{ .name = "layers.0.attn.wq_b.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.attn.wkv.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.attn.wo_a.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.attn.wo_b.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.ffn.shared_experts.w1.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.ffn.shared_experts.w2.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.ffn.shared_experts.w3.weight", .dtype = "F8_E4M3", .shape = &.{ 64, 128 }, .data = &fp8 },
        .{ .name = "layers.0.ffn.experts.0.w2.weight", .dtype = "I8", .shape = &.{ 128, 32 }, .data = &fp4 },
        .{ .name = "layers.0.ffn.experts.0.w3.weight", .dtype = "I8", .shape = &.{ 64, 64 }, .data = &fp4 },
        .{ .name = "vision.metadata", .dtype = "U8", .shape = &.{1}, .data = &.{7} },
    };
    var part_b = [_]FixtureTensor{
        .{ .name = "layers.0.attn.wq_a.scale", .dtype = "F8_E8M0", .shape = &.{ 2, 4 }, .data = &.{ 125, 126, 127, 128, 128, 127, 126, 125 } },
        .{ .name = "layers.0.ffn.experts.0.w1.scale", .dtype = "F8_E8M0", .shape = &.{ 64, 4 }, .data = &fp4_scales },
        .{ .name = "layers.0.engram.embed.weight", .dtype = "F8_E4M3", .shape = &.{ 3, 32 }, .data = &engram },
        .{ .name = "layers.0.engram.embed.scale", .dtype = "F8_E8M0", .shape = &.{ 3, 1 }, .data = &.{ 125, 127, 129 } },
        .{ .name = "layers.0.attn.wq_b.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.attn.wkv.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.attn.wo_a.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.attn.wo_b.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.ffn.shared_experts.w1.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.ffn.shared_experts.w2.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.ffn.shared_experts.w3.scale", .dtype = "U8", .shape = &.{ 2, 4 }, .data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 } },
        .{ .name = "layers.0.ffn.experts.0.w2.scale", .dtype = "F8_E8M0", .shape = &.{ 128, 2 }, .data = &fp4_scales },
        .{ .name = "layers.0.ffn.experts.0.w3.scale", .dtype = "F8_E8M0", .shape = &.{ 64, 4 }, .data = &fp4_scales },
    };
    const mtp = [_]FixtureTensor{.{ .name = "mtp.0.hc_attn_scale", .dtype = "F32", .shape = &.{1}, .data = &.{ 0, 0, 128, 63 } }};
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fixture_config });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{\"eos_token_id\":1}" });
    try writeFixtureShard(tmp.dir, io, "a.safetensors", &part_a);
    try writeFixtureShard(tmp.dir, io, "b.safetensors", &part_b);
    try writeFixtureShard(tmp.dir, io, "mtp.safetensors", &mtp);
    try writeFixtureIndex(tmp.dir, io, &part_a, &part_b);
    var out: [4096]u8 = undefined;
    var writer = std.Io.Writer.fixed(&out);
    const first = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try std.testing.expectEqual(hix2pack.PACK_FLAG_ARCH_DEEPSEEK41 | hix2pack.PACK_FLAG_SINGLE_COPY_MOE | hix2pack.PACK_FLAG_MXFP4 | hix2pack.PACK_FLAG_MXFP8, first.meta.flags);
    try std.testing.expectEqual(@as(u32, 128), first.meta.hidden_size);
    try std.testing.expectEqual(@as(u32, 1), first.meta.num_layers);
    try std.testing.expectEqual(@as(u32, part_a.len + part_b.len + mtp.len + 5), first.num_entries);
    {
        var stream = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
        defer stream.deinit();
        for (part_a) |tensor| try expectPackedTensor(allocator, &stream, tensor);
        for (part_b) |tensor| try expectPackedTensor(allocator, &stream, tensor);
        try expectPackedTensor(allocator, &stream, mtp[0]);
        const embedded = try stream.readEntryAlloc(allocator, "meta.config_json");
        defer allocator.free(embedded);
        try std.testing.expectEqualStrings(fixture_config, embedded);
        const embedded_shards = try stream.readEntryAlloc(allocator, "meta.source_shards");
        defer allocator.free(embedded_shards);
        var shard_lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, embedded_shards, "\n"), '\n');
        for ([_][]const u8{ "a.safetensors", "b.safetensors", "mtp.safetensors" }) |expected_name| {
            const line = shard_lines.next().?;
            var fields = std.mem.splitScalar(u8, line, '\t');
            try std.testing.expectEqualStrings(expected_name, fields.next().?);
            _ = try st.FileIdentity.parseIdentitySlice(fields.next().?);
            const hex_str = fields.next().?;
            try std.testing.expectEqual(@as(usize, 64), hex_str.len);
            var recorded_sha: [32]u8 = undefined;
            _ = try std.fmt.hexToBytes(&recorded_sha, hex_str);
            try std.testing.expectEqual(@as(?[]const u8, null), fields.next());
            const shard_bytes = try tmp.dir.readFileAlloc(io, expected_name, allocator, .limited(1024 * 1024));
            defer allocator.free(shard_bytes);
            var expected_sha: [32]u8 = undefined;
            Sha256.hash(shard_bytes, &expected_sha, .{});
            try std.testing.expectEqualSlices(u8, &expected_sha, &recorded_sha);
        }
        try std.testing.expectEqual(@as(?[]const u8, null), shard_lines.next());
        const mc = (try hix2pack.loadModelConfigFromPack(allocator, &stream)).?;
        try std.testing.expectEqual(model_config.QuantFormat.mxfp4_mxfp8, mc.quant_format);
        try std.testing.expectEqual(@as(?u32, 1), mc.eos_token_id);
    }
    const retry = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try std.testing.expectEqualSlices(u8, &first.sha256, &retry.sha256);

    // Reject checkpoint variants outside the native all-MoE/shared-expert layout.
    for ([_][]const u8{ "\"first_k_dense_replace\":1,", "\"n_shared_experts\":0," }) |field| {
        const replacement = try std.fmt.allocPrint(allocator, "{s}\"num_hidden_layers\":1", .{field});
        defer allocator.free(replacement);
        const variant_config = try std.mem.replaceOwned(u8, allocator, fixture_config, "\"num_hidden_layers\":1", replacement);
        defer allocator.free(variant_config);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = variant_config });
        try std.testing.expectError(error.UnsupportedModelDimensions, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    }

    // The header cannot claim a layer or expert missing from the index.
    for ([_][]const u8{ "\"num_hidden_layers\":1", "\"n_routed_experts\":1" }, [_][]const u8{ "\"num_hidden_layers\":2", "\"n_routed_experts\":2" }) |original, replacement| {
        const incomplete_config = try std.mem.replaceOwned(u8, allocator, fixture_config, original, replacement);
        defer allocator.free(incomplete_config);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = incomplete_config });
        try std.testing.expectError(error.MissingQuantWeight, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fixture_config });

    // The initial source check must detect a replacement after mapping.
    {
        var dir = try st_dir.SafetensorsDir.open(allocator, path);
        defer dir.deinit();
        var checkpoint = try collectCheckpoint(allocator, &dir);
        defer checkpoint.deinit(allocator);
        try writeFixtureShard(tmp.dir, io, "replacement.pending", &part_b);
        try tmp.dir.rename("replacement.pending", tmp.dir, "b.safetensors", io);
        try std.testing.expectError(error.CheckpointChanged, sourceId(allocator, &dir, &.{}));
    }

    // An unindexed shard must never be silently omitted from a pruneable pack.
    try tmp.dir.writeFile(io, .{ .sub_path = "unindexed.safetensors", .data = "" });
    try std.testing.expectError(error.InvalidSafetensorsIndex, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    try tmp.dir.deleteFile(io, "unindexed.safetensors");

    // Malformed source scales fail before replacing the prior valid output.
    part_b[0].shape = &.{ 4, 2 };
    try writeFixtureShard(tmp.dir, io, "b.safetensors", &part_b);
    try std.testing.expectError(error.InvalidScaleShape, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    var prev = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
    defer prev.deinit();
    try std.testing.expectEqualSlices(u8, &first.sha256, &prev.header.sha256);

    // A same-size change to the source content must invalidate pack reuse.
    part_b[0].shape = &.{ 2, 4 };
    part_b[0].data = &.{ 127, 127, 127, 127, 127, 127, 127, 127 };
    try writeFixtureShard(tmp.dir, io, "b.safetensors", &part_b);
    const updated = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try std.testing.expect(!std.mem.eql(u8, &first.sha256, &updated.sha256));
    var current = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
    defer current.deinit();
    try expectPackedTensor(allocator, &current, part_b[0]);

    // Replace a mapped shard after the initial source check, with unchanged
    // header and file length. The failed attempt must preserve the old pack.
    part_b[0].data = &.{ 129, 129, 129, 129, 129, 129, 129, 129 };
    try writeFixtureShard(tmp.dir, io, "replacement.pending", &part_b);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":1}" });
    var replacing_writer = RenameOnFlush{ .dir = tmp.dir, .io = io, .src_name = "replacement.pending", .dst_name = "b.safetensors" };
    try std.testing.expectError(error.CheckpointChanged, packDeepSeek41CheckpointAtomic(allocator, path, out_path, &replacing_writer));
    {
        var preserved = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
        defer preserved.deinit();
        try std.testing.expectEqualSlices(u8, &updated.sha256, &preserved.header.sha256);
    }
    const replacement_hdr = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try std.testing.expect(!std.mem.eql(u8, &updated.sha256, &replacement_hdr.sha256));
    {
        var replacement_pack = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
        defer replacement_pack.deinit();
        try expectPackedTensor(allocator, &replacement_pack, part_b[0]);
    }

    // The single-file format follows the same validation and stream path.
    try tmp.dir.deleteFile(io, "model.safetensors.index.json");
    try tmp.dir.deleteFile(io, "a.safetensors");
    try tmp.dir.deleteFile(io, "b.safetensors");
    const incomplete = part_a ++ part_b[1..].*;
    try writeFixtureShard(tmp.dir, io, "model.safetensors", &incomplete);
    try std.testing.expectError(error.MissingQuantScale, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    const single = part_a ++ part_b;
    var missing_projection: std.ArrayList(FixtureTensor) = .empty;
    defer missing_projection.deinit(allocator);
    for ([_][]const u8{ "layers.0.attn.wo_b.", "layers.0.ffn.experts.0.w2." }) |prefix| {
        missing_projection.clearRetainingCapacity();
        for (single) |tensor| {
            if (!std.mem.startsWith(u8, tensor.name, prefix)) try missing_projection.append(allocator, tensor);
        }
        try writeFixtureShard(tmp.dir, io, "model.safetensors", missing_projection.items);
        try std.testing.expectError(error.MissingQuantWeight, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    }
    for ([_][]const u8{ "orphan.scale", "orphan.scales", "orphan_scales", "orphan.weight_scale_inv" }) |name| {
        const with_orphan = single ++ [_]FixtureTensor{.{ .name = name, .dtype = "U8", .shape = &.{1}, .data = &.{127} }};
        try writeFixtureShard(tmp.dir, io, "model.safetensors", &with_orphan);
        try std.testing.expectError(error.MissingQuantWeight, model_pack.packCheckpointAtomic(allocator, path, out_path, &writer));
    }
    try writeFixtureShard(tmp.dir, io, "model.safetensors", &single);
    const single_hdr = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try std.testing.expectEqual(first.num_entries, single_hdr.num_entries);
    var single_stream = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
    defer single_stream.deinit();
    for (single) |tensor| try expectPackedTensor(allocator, &single_stream, tensor);

    // A new unarchived shard arriving mid-stream must abort before commit/prune.
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":2}" });
    try writeFixtureShard(tmp.dir, io, "extra.pending", &mtp);
    var extra_writer = RenameOnFlush{ .dir = tmp.dir, .io = io, .src_name = "extra.pending", .dst_name = "extra.safetensors" };
    try std.testing.expectError(error.CheckpointChanged, packDeepSeek41CheckpointAtomic(allocator, path, out_path, &extra_writer));
    {
        var preserved = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
        defer preserved.deinit();
        try std.testing.expectEqualSlices(u8, &single_hdr.sha256, &preserved.header.sha256);
    }
    try tmp.dir.deleteFile(io, "extra.safetensors");

    // A newly arriving mtp.safetensors (when none existed initially) must also abort.
    try tmp.dir.deleteFile(io, "mtp.safetensors");
    const no_mtp_hdr = try model_pack.packCheckpointAtomic(allocator, path, out_path, &writer);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":3}" });
    try writeFixtureShard(tmp.dir, io, "mtp.pending", &mtp);
    var mtp_writer = RenameOnFlush{ .dir = tmp.dir, .io = io, .src_name = "mtp.pending", .dst_name = "mtp.safetensors" };
    try std.testing.expectError(error.CheckpointChanged, packDeepSeek41CheckpointAtomic(allocator, path, out_path, &mtp_writer));
    {
        var preserved = try hix2pack.Hix2PackStream.open(allocator, out_path, false, true);
        defer preserved.deinit();
        try std.testing.expectEqualSlices(u8, &no_mtp_hdr.sha256, &preserved.header.sha256);
    }
}
