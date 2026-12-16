const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const gguf = @import("../../loader/gguf.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const tokenizer = @import("../../loader/tokenizer.zig");
const model_pack = @import("../pack.zig");
const qwen4_ngram = @import("ngram.zig");
const types = @import("types.zig");

const EMBED_STREAM_CHUNK_ROWS: usize = 2048;
const PLE_STREAM_CHUNK_ROWS: usize = 32768;

pub const GgufTensorLoc = struct {
    shard: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
    data: []const u8,
};

pub const GgufDir = struct {
    allocator: std.mem.Allocator,
    shard_paths: [][]u8,
    shards: []gguf.GgufFile,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !GgufDir {
        const paths = try discoverGgufShards(allocator, path);
        errdefer {
            for (paths) |p| allocator.free(p);
            allocator.free(paths);
        }
        var shards = try allocator.alloc(gguf.GgufFile, paths.len);
        var opened: usize = 0;
        errdefer {
            for (0..opened) |i| shards[i].deinit();
            allocator.free(shards);
        }
        for (paths, 0..) |p, i| {
            shards[i] = try gguf.GgufFile.open(allocator, p);
            opened = i + 1;
        }
        return .{
            .allocator = allocator,
            .shard_paths = paths,
            .shards = shards,
        };
    }

    pub fn deinit(self: *GgufDir) void {
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        for (self.shard_paths) |p| self.allocator.free(p);
        self.allocator.free(self.shard_paths);
    }

    pub fn findTensor(self: *const GgufDir, name: []const u8) ?GgufTensorLoc {
        for (self.shards) |*s| {
            if (s.findTensor(name)) |info| {
                const data = s.tensorData(info);
                return .{ .shard = s, .info = info, .data = data };
            }
        }
        return null;
    }

    pub fn getTensorReq(self: *const GgufDir, name: []const u8) !GgufTensorLoc {
        return self.findTensor(name) orelse error.MissingGgufTensor;
    }

    pub fn getKv(self: *const GgufDir, key: []const u8) ?*const gguf.MetadataValue {
        for (self.shards) |*s| {
            if (s.getValue(key)) |v| return v;
        }
        return null;
    }

    pub fn getString(self: *const GgufDir, key: []const u8) ?[]const u8 {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .string_t => |s| s,
            else => null,
        };
    }

    pub fn getU64(self: *const GgufDir, key: []const u8) ?u64 {
        const v = self.getKv(key) orelse return null;
        return metaAsU64(v.*);
    }

    pub fn getU32(self: *const GgufDir, key: []const u8) ?u32 {
        const val = self.getU64(key) orelse return null;
        if (val > std.math.maxInt(u32)) return null;
        return @intCast(val);
    }

    pub fn getF64(self: *const GgufDir, key: []const u8) ?f64 {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .f32_t => |f| @floatCast(f),
            .f64_t => |f| f,
            else => null,
        };
    }

    pub fn getBool(self: *const GgufDir, key: []const u8) ?bool {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .bool_t => |b| b,
            else => null,
        };
    }
};

fn metaAsU64(v: gguf.MetadataValue) ?u64 {
    return switch (v) {
        .u8_t => |x| x,
        .u16_t => |x| x,
        .u32_t => |x| x,
        .u64_t => |x| x,
        .i8_t => |x| if (x >= 0) @intCast(x) else null,
        .i16_t => |x| if (x >= 0) @intCast(x) else null,
        .i32_t => |x| if (x >= 0) @intCast(x) else null,
        .i64_t => |x| if (x >= 0) @intCast(x) else null,
        else => null,
    };
}

fn metaAsI64(v: gguf.MetadataValue) ?i64 {
    return switch (v) {
        .u8_t => |x| x,
        .u16_t => |x| x,
        .u32_t => |x| x,
        .u64_t => |x| if (x <= std.math.maxInt(i64)) @intCast(x) else null,
        .i8_t => |x| x,
        .i16_t => |x| x,
        .i32_t => |x| x,
        .i64_t => |x| x,
        else => null,
    };
}

fn firstPositiveScalarOrArrU32(gd: *const GgufDir, key: []const u8) ?u32 {
    const v = gd.getKv(key) orelse return null;
    switch (v.*) {
        .array_t => |arr| {
            var best: u32 = 0;
            for (arr.items) |it| {
                const x = metaAsU64(it) orelse continue;
                if (x > 0 and x <= std.math.maxInt(u32)) {
                    const xu: u32 = @intCast(x);
                    if (best == 0) best = xu else if (xu != best and xu > best) best = xu;
                }
            }
            return if (best > 0) best else null;
        },
        else => {
            const val = metaAsU64(v.*) orelse return null;
            if (val > std.math.maxInt(u32)) return null;
            return @intCast(val);
        },
    }
}

const SplitShardTag = struct {
    prefix: []const u8,
    idx: u32,
    total: u32,
};

fn parseSplitShardFilename(name: []const u8) ?SplitShardTag {
    // Matches "<prefix>-00001-of-00002.gguf"
    if (!std.mem.endsWith(u8, name, ".gguf")) return null;
    const stem = name[0 .. name.len - ".gguf".len];
    const of_pos = std.mem.lastIndexOf(u8, stem, "-of-") orelse return null;
    const total_str = stem[of_pos + "-of-".len ..];
    if (total_str.len == 0) return null;
    const total = std.fmt.parseInt(u32, total_str, 10) catch return null;
    const before_of = stem[0..of_pos];
    const dash_pos = std.mem.lastIndexOfScalar(u8, before_of, '-') orelse return null;
    const idx_str = before_of[dash_pos + 1 ..];
    if (idx_str.len == 0) return null;
    const idx = std.fmt.parseInt(u32, idx_str, 10) catch return null;
    if (idx == 0 or total == 0 or idx > total) return null;
    return .{
        .prefix = before_of[0..dash_pos],
        .idx = idx,
        .total = total,
    };
}

fn freePathList(allocator: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    for (list.items) |p| allocator.free(p);
    list.deinit(allocator);
}

fn listGgufFilesInDir(allocator: std.mem.Allocator, dir_path: []const u8) ![][]u8 {
    if (builtin.os.tag != .linux) return error.UnsupportedOs;
    const dir_z = try allocator.allocSentinel(u8, dir_path.len, 0);
    defer allocator.free(dir_z);
    @memcpy(dir_z, dir_path);

    const fd_rc = linux.open(dir_z.ptr, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var files = std.ArrayList([]u8).empty;
    errdefer freePathList(allocator, &files);

    const Dirent64Header = extern struct {
        d_ino: u64,
        d_off: i64,
        d_reclen: u16,
        d_type: u8,
    };

    var buf: [32768]u8 align(8) = undefined;
    while (true) {
        const rc = linux.getdents64(fd, &buf, buf.len);
        const err = linux.errno(rc);
        if (err != .SUCCESS) return error.ReadFailed;
        if (rc == 0) break;
        var pos: usize = 0;
        while (pos < rc) {
            const hdr: *const Dirent64Header = @ptrCast(@alignCast(buf[pos..].ptr));
            const rec_len: usize = hdr.d_reclen;
            if (rec_len < @sizeOf(Dirent64Header) or pos + rec_len > rc) return error.ReadFailed;
            const name_off = @offsetOf(Dirent64Header, "d_type") + 1;
            const name_slice = buf[pos + name_off .. pos + rec_len];
            const nul_pos = std.mem.indexOfScalar(u8, name_slice, 0) orelse name_slice.len;
            const entry_name = name_slice[0..nul_pos];
            if (!std.mem.eql(u8, entry_name, ".") and
                !std.mem.eql(u8, entry_name, "..") and
                std.mem.endsWith(u8, entry_name, ".gguf"))
            {
                const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{
                    std.mem.trimEnd(u8, dir_path, "/"),
                    entry_name,
                });
                try files.append(allocator, full);
            }
            pos += rec_len;
        }
    }

    if (files.items.len == 0) return error.NoGgufFiles;
    std.mem.sort([]u8, files.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    return files.toOwnedSlice(allocator);
}

fn validateShardGroup(paths: []const []u8) !void {
    if (paths.len == 0) return error.NoGgufFiles;
    const first_base = std.fs.path.basename(paths[0]);
    if (parseSplitShardFilename(first_base)) |tag0| {
        if (paths.len != tag0.total) return error.MissingGgufShard;
        for (paths, 0..) |p, i| {
            const base = std.fs.path.basename(p);
            const tag = parseSplitShardFilename(base) orelse return error.MissingGgufShard;
            if (!std.mem.eql(u8, tag.prefix, tag0.prefix) or
                tag.total != tag0.total or
                tag.idx != @as(u32, @intCast(i + 1)))
            {
                return error.MissingGgufShard;
            }
        }
    } else if (paths.len > 1) {
        return error.AmbiguousGgufDirectory;
    }
}

/// Discovers GGUF shard paths from either a directory or a `.gguf` file path.
/// For a sharded filename (`-00001-of-00002.gguf`), gathers and orders matching shards in its parent directory.
pub fn discoverGgufShards(allocator: std.mem.Allocator, path: []const u8) ![][]u8 {
    if (std.mem.endsWith(u8, path, ".gguf")) {
        const base = std.fs.path.basename(path);
        const dir_path = std.fs.path.dirname(path) orelse ".";
        if (parseSplitShardFilename(base)) |tag| {
            const all_in_dir = try listGgufFilesInDir(allocator, dir_path);
            defer {
                for (all_in_dir) |p| allocator.free(p);
                allocator.free(all_in_dir);
            }
            var matched = std.ArrayList([]u8).empty;
            errdefer freePathList(allocator, &matched);
            var found_requested = false;
            for (all_in_dir) |cand| {
                const cbase = std.fs.path.basename(cand);
                if (parseSplitShardFilename(cbase)) |ctag| {
                    if (ctag.total == tag.total and std.mem.eql(u8, ctag.prefix, tag.prefix)) {
                        if (std.mem.eql(u8, cbase, base)) found_requested = true;
                        try matched.append(allocator, try allocator.dupe(u8, cand));
                    }
                }
            }
            if (!found_requested) return error.FileNotFound;
            const out = try matched.toOwnedSlice(allocator);
            errdefer {
                for (out) |p| allocator.free(p);
                allocator.free(out);
            }
            try validateShardGroup(out);
            return out;
        }
        const out = try allocator.alloc([]u8, 1);
        out[0] = try allocator.dupe(u8, path);
        return out;
    }

    const out = try listGgufFilesInDir(allocator, path);
    errdefer {
        for (out) |p| allocator.free(p);
        allocator.free(out);
    }
    try validateShardGroup(out);
    return out;
}

/// Returns true when `path` is a `.gguf` file or a directory containing at least one `.gguf` file.
pub fn isGgufSourcePath(allocator: std.mem.Allocator, path: []const u8) bool {
    if (std.mem.endsWith(u8, path, ".gguf")) return true;
    const files = listGgufFilesInDir(allocator, path) catch return false;
    defer {
        for (files) |p| allocator.free(p);
        allocator.free(files);
    }
    return files.len > 0;
}

/// Reads `general.architecture` from the first GGUF shard without opening all tensors' data payloads.
pub fn detectGgufArchitecture(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const paths = try discoverGgufShards(allocator, path);
    defer {
        for (paths) |p| allocator.free(p);
        allocator.free(paths);
    }
    var gf = try gguf.GgufFile.open(allocator, paths[0]);
    defer gf.deinit();
    const arch = gf.getString("general.architecture") orelse return error.MissingGgufArchitecture;
    return allocator.dupe(u8, arch);
}

fn computeGgufSourceId(gd: *const GgufDir) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("hix2-gguf-src-v3:");
    for (gd.shard_paths, gd.shards) |sp, *sh| {
        hasher.update(std.fs.path.basename(sp));
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, sh.raw_slice.len, .little);
        hasher.update(&len_buf);
        std.mem.writeInt(u64, &len_buf, sh.tensors.len, .little);
        hasher.update(&len_buf);
        std.mem.writeInt(u64, &len_buf, sh.data_offset, .little);
        hasher.update(&len_buf);
        // Hash the complete GGUF header (all KV metadata + all tensor descriptors/dims).
        const hdr_n = @min(sh.data_offset, sh.raw_slice.len);
        hasher.update(sh.raw_slice[0..hdr_n]);
        // Plus O(1) payload sample windows (head, middle, tail) beyond the header.
        const pay_n = @min(hdr_n + 4096, sh.raw_slice.len);
        hasher.update(sh.raw_slice[hdr_n..pay_n]);
        if (sh.raw_slice.len > 4096) {
            const mid_start = (sh.raw_slice.len - 4096) / 2;
            const mid_n = @min(@as(usize, 4096), sh.raw_slice.len - mid_start);
            hasher.update(sh.raw_slice[mid_start .. mid_start + mid_n]);
            hasher.update(sh.raw_slice[sh.raw_slice.len - 4096 ..]);
        }
        for (sh.tensors) |t| {
            hasher.update(t.name);
            var t_u32: [4]u8 = undefined;
            std.mem.writeInt(u32, &t_u32, @intFromEnum(t.ggml_type), .little);
            hasher.update(&t_u32);
            std.mem.writeInt(u32, &t_u32, t.n_dims, .little);
            hasher.update(&t_u32);
            for (0..t.n_dims) |di| {
                std.mem.writeInt(u64, &len_buf, t.dims[di], .little);
                hasher.update(&len_buf);
            }
            std.mem.writeInt(u64, &len_buf, t.offset, .little);
            hasher.update(&len_buf);
        }
    }
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

pub fn computeSourceIdForPath(allocator: std.mem.Allocator, path: []const u8) ![32]u8 {
    var gd = try GgufDir.open(allocator, path);
    defer gd.deinit();
    return computeGgufSourceId(&gd);
}

fn appendJsonStringEscaped(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

fn resolveTrunkAndMtpLayerCounts(gd: *const GgufDir) !struct { num_layers: u32, mtp_layers: u32 } {
    const block_count = gd.getU32("qwen4exp.block_count") orelse return error.MissingConfigField;
    if (block_count == 0) return error.UnsupportedModelDimensions;
    var mtp_layers = gd.getU32("qwen4exp.nextn_predict_layers") orelse 0;
    if (mtp_layers == 0) {
        var buf: [64]u8 = undefined;
        const probe = std.fmt.bufPrint(&buf, "blk.{d}.nextn.eh_proj.weight", .{block_count - 1}) catch return error.UnsupportedModelDimensions;
        if (gd.findTensor(probe) != null) mtp_layers = 1;
    }
    if (mtp_layers >= block_count) return error.UnsupportedModelDimensions;
    return .{
        .num_layers = block_count - mtp_layers,
        .mtp_layers = mtp_layers,
    };
}

/// Synthesizes HuggingFace-compatible `config.json` bytes from `qwen4exp.*` GGUF metadata KVs.
pub fn synthesizeConfigJson(allocator: std.mem.Allocator, gd: *const GgufDir) ![]u8 {
    const arch = gd.getString("general.architecture") orelse return error.MissingGgufArchitecture;
    if (!std.mem.eql(u8, arch, "qwen4exp")) return error.UnsupportedModelArchitecture;

    const counts = try resolveTrunkAndMtpLayerCounts(gd);
    const num_layers = counts.num_layers;
    const mtp_layers = counts.mtp_layers;

    const hidden_size = gd.getU32("qwen4exp.embedding_length") orelse return error.MissingConfigField;
    const vocab_size: u32 = gd.getU32("qwen4exp.vocab_size") orelse blk: {
        if (gd.findTensor("token_embd.weight")) |emb| {
            if (emb.info.n_dims >= 2) break :blk @intCast(emb.info.dims[1]);
        }
        const tok_kv = gd.getKv("tokenizer.ggml.tokens") orelse return error.MissingConfigField;
        switch (tok_kv.*) {
            .array_t => |arr| break :blk @intCast(arr.items.len),
            else => return error.MissingConfigField,
        }
    };
    const max_pos = gd.getU32("qwen4exp.context_length") orelse 262144;
    const num_attn_heads = gd.getU32("qwen4exp.attention.head_count") orelse return error.MissingConfigField;
    const num_kv_heads = firstPositiveScalarOrArrU32(gd, "qwen4exp.attention.head_count_kv") orelse return error.MissingConfigField;
    const head_dim = gd.getU32("qwen4exp.attention.key_length") orelse return error.MissingConfigField;
    const rms_eps = gd.getF64("qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6;

    const num_experts = gd.getU32("qwen4exp.expert_count") orelse return error.MissingConfigField;
    const num_experts_per_tok = gd.getU32("qwen4exp.expert_used_count") orelse return error.MissingConfigField;
    const moe_inter = firstPositiveScalarOrArrU32(gd, "qwen4exp.expert_feed_forward_length") orelse return error.MissingConfigField;
    const sh_inter = gd.getU32("qwen4exp.expert_shared_feed_forward_length") orelse moe_inter;

    const hc_count = gd.getU32("qwen4exp.hyper_connection.count") orelse 4;
    const hc_lowrank = gd.getU32("qwen4exp.hyper_connection.low_rank") orelse return error.MissingConfigField;
    const full_attn_interval = gd.getU32("qwen4exp.full_attention_interval") orelse 4;

    const indexer_n_heads = gd.getU32("qwen4exp.attention.indexer.head_count") orelse 0;
    const indexer_head_dim = gd.getU32("qwen4exp.attention.indexer.key_length") orelse 0;
    const indexer_budget = gd.getU32("qwen4exp.attention.indexer.top_k") orelse 0;
    const indexer_compress_ratio = firstPositiveScalarOrArrU32(gd, "qwen4exp.attention.compress_ratios") orelse 4;

    const ssm_conv_k = gd.getU32("qwen4exp.ssm.conv_kernel") orelse 4;
    const ssm_state = gd.getU32("qwen4exp.ssm.state_size") orelse 128;
    const ssm_group = gd.getU32("qwen4exp.ssm.group_count") orelse return error.MissingConfigField;
    const ssm_dt_rank = gd.getU32("qwen4exp.ssm.time_step_rank") orelse return error.MissingConfigField;

    const rope_theta = gd.getF64("qwen4exp.rope.freq_base") orelse 1_000_000.0;
    const rotary_dim = gd.getU32("qwen4exp.rope.dimension_count") orelse head_dim;
    const partial_rotary_factor: f64 = if (head_dim > 0) @as(f64, @floatFromInt(rotary_dim)) / @as(f64, @floatFromInt(head_dim)) else 1.0;

    var mrope_sec = [3]u32{ 11, 11, 10 };
    if (gd.getKv("qwen4exp.rope.dimension_sections")) |mv| {
        if (mv.* == .array_t and mv.array_t.items.len >= 3) {
            for (0..3) |si| {
                if (metaAsU64(mv.array_t.items[si])) |sv| {
                    mrope_sec[si] = @intCast(sv);
                }
            }
        }
    }

    var ple_ids_1based = std.ArrayList(u32).empty;
    defer ple_ids_1based.deinit(allocator);
    if (gd.getKv("qwen4exp.ple.layers")) |pv| {
        if (pv.* == .array_t) {
            for (pv.array_t.items) |it| {
                if (metaAsU64(it)) |idx0| {
                    // ModelConfig.isPleLayer compares (layer_idx + 1) == pid (1-based).
                    try ple_ids_1based.append(allocator, @intCast(idx0 + 1));
                }
            }
        }
    }
    if (ple_ids_1based.items.len > 1) return error.UnsupportedModelDimensions;

    const ngram_size = gd.getU32("qwen4exp.ple.ngram_size") orelse 0;
    const heads_per_ngram = gd.getU32("qwen4exp.ple.heads_per_ngram") orelse 0;
    const ple_conv_k = gd.getU32("qwen4exp.ple.conv_kernel") orelse 4;
    const ple_row_dim = gd.getU32("qwen4exp.embedding_length_per_layer_input") orelse 0;
    const ple_n_heads: u32 = if (ngram_size >= 2 and heads_per_ngram > 0) (ngram_size - 1) * heads_per_ngram else 0;
    const ple_embed_dim: u32 = ple_row_dim * ple_n_heads;

    const bos_id = gd.getU32("tokenizer.ggml.bos_token_id");
    const eos_id = gd.getU32("qwen4exp.ple.eos_token_id") orelse gd.getU32("tokenizer.ggml.eos_token_id");
    const pad_id = gd.getU32("tokenizer.ggml.padding_token_id");
    const image_id = gd.getU32("qwen4exp.ple.image_token_id");
    const tie_emb = gd.getBool("qwen4exp.tie_word_embeddings") orelse (gd.findTensor("output.weight") == null);

    var aw = std.Io.Writer.Allocating.init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n");
    try w.writeAll("  \"architectures\": [\"Qwen4MoeForConditionalGeneration\"],\n");
    try w.writeAll("  \"model_type\": \"qwen4_moe\",\n");
    try w.writeAll("  \"quantization_config\": {\"quant_method\": \"ggml\"},\n");
    try w.print("  \"tie_word_embeddings\": {s},\n", .{if (tie_emb) "true" else "false"});
    if (bos_id) |bid| try w.print("  \"bos_token_id\": {d},\n", .{bid});
    if (eos_id) |eid| try w.print("  \"eos_token_id\": {d},\n", .{eid});
    if (pad_id) |pid| try w.print("  \"pad_token_id\": {d},\n", .{pid});
    if (image_id) |iid| try w.print("  \"image_token_id\": {d},\n", .{iid});
    try w.print("  \"mtp_num_hidden_layers\": {d},\n", .{mtp_layers});
    try w.writeAll("  \"text_config\": {\n");
    try w.print("    \"hidden_size\": {d},\n", .{hidden_size});
    try w.print("    \"num_hidden_layers\": {d},\n", .{num_layers});
    try w.print("    \"vocab_size\": {d},\n", .{vocab_size});
    try w.print("    \"max_position_embeddings\": {d},\n", .{max_pos});
    try w.print("    \"num_attention_heads\": {d},\n", .{num_attn_heads});
    try w.print("    \"num_key_value_heads\": {d},\n", .{num_kv_heads});
    try w.print("    \"head_dim\": {d},\n", .{head_dim});
    try w.print("    \"rms_norm_eps\": {d},\n", .{rms_eps});
    try w.print("    \"num_experts\": {d},\n", .{num_experts});
    try w.print("    \"num_experts_per_tok\": {d},\n", .{num_experts_per_tok});
    try w.print("    \"moe_intermediate_size\": {d},\n", .{moe_inter});
    try w.print("    \"shared_expert_intermediate_size\": {d},\n", .{sh_inter});
    try w.print("    \"hc_count\": {d},\n", .{hc_count});
    try w.print("    \"hc_lowrank\": {d},\n", .{hc_lowrank});
    try w.print("    \"full_attention_interval\": {d},\n", .{full_attn_interval});
    try w.print("    \"linear_conv_kernel_dim\": {d},\n", .{ssm_conv_k});
    try w.print("    \"linear_key_head_dim\": {d},\n", .{ssm_state});
    try w.print("    \"linear_value_head_dim\": {d},\n", .{ssm_state});
    try w.print("    \"linear_num_key_heads\": {d},\n", .{ssm_group});
    try w.print("    \"linear_num_value_heads\": {d},\n", .{ssm_dt_rank});
    try w.writeAll("    \"output_gate_type\": \"sigmoid\",\n");
    try w.print("    \"indexer_n_heads\": {d},\n", .{indexer_n_heads});
    try w.print("    \"indexer_head_dim\": {d},\n", .{indexer_head_dim});
    try w.writeAll("    \"indexer_kv_heads\": 1,\n");
    try w.print("    \"indexer_budget\": {d},\n", .{indexer_budget});
    try w.print("    \"indexer_compress_ratio\": {d},\n", .{indexer_compress_ratio});
    try w.writeAll("    \"ple_layer_ids\": [");
    for (ple_ids_1based.items, 0..) |pid, idx| {
        if (idx > 0) try w.writeAll(", ");
        try w.print("{d}", .{pid});
    }
    try w.writeAll("],\n");
    try w.print("    \"ple_embed_dim\": {d},\n", .{ple_embed_dim});
    try w.print("    \"ngram_size\": {d},\n", .{ngram_size});
    try w.print("    \"heads_per_ngram\": {d},\n", .{heads_per_ngram});
    try w.print("    \"ple_conv_kernel_size\": {d},\n", .{ple_conv_k});
    try w.writeAll("    \"split_ngram_parts\": 128,\n");
    try w.writeAll("    \"make_ngram_vocab_size_divisible_by\": 512,\n");
    try w.print("    \"mtp_num_hidden_layers\": {d},\n", .{mtp_layers});
    try w.writeAll("    \"layer_types\": [");
    const rec_arr = if (gd.getKv("qwen4exp.attention.recurrent_layers")) |rv|
        (if (rv.* == .array_t) rv.array_t.items else null)
    else
        null;
    for (0..num_layers) |l| {
        if (l > 0) try w.writeAll(", ");
        const is_linear = if (rec_arr != null and l < rec_arr.?.len)
            (rec_arr.?[l] == .bool_t and rec_arr.?[l].bool_t)
        else
            ((l + 1) % full_attn_interval != 0);
        try w.writeAll(if (is_linear) "\"linear_attention\"" else "\"full_attention\"");
    }
    try w.writeAll("],\n");
    try w.writeAll("    \"rope_parameters\": {\n");
    try w.print("      \"rope_theta\": {d},\n", .{rope_theta});
    try w.print("      \"partial_rotary_factor\": {d},\n", .{partial_rotary_factor});
    try w.writeAll("      \"mrope_interleaved\": true,\n");
    try w.print("      \"mrope_section\": [{d}, {d}, {d}]\n", .{ mrope_sec[0], mrope_sec[1], mrope_sec[2] });
    try w.writeAll("    }\n");
    try w.writeAll("  }\n");
    try w.writeAll("}\n");

    return aw.toOwnedSlice();
}

/// Synthesizes HuggingFace-compatible `tokenizer.json` bytes from `tokenizer.ggml.*` KVs.
pub fn synthesizeTokenizerJson(allocator: std.mem.Allocator, gd: *const GgufDir) ![]u8 {
    const tokens_kv = gd.getKv("tokenizer.ggml.tokens") orelse return error.MissingGgufTokenizer;
    if (tokens_kv.* != .array_t) return error.InvalidGgufTokenizer;
    const tokens = tokens_kv.array_t.items;

    const types_arr = if (gd.getKv("tokenizer.ggml.token_type")) |tv|
        (if (tv.* == .array_t) tv.array_t.items else null)
    else
        null;
    const merges_arr = if (gd.getKv("tokenizer.ggml.merges")) |mv|
        (if (mv.* == .array_t) mv.array_t.items else null)
    else
        null;

    const pre_str = gd.getString("tokenizer.ggml.pre") orelse "qwen4";
    const ignore_merges = std.mem.eql(u8, pre_str, "qwen4");

    var aw = std.Io.Writer.Allocating.init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("{\n");
    try w.writeAll("  \"version\": \"1.0\",\n");
    try w.writeAll("  \"truncation\": null,\n");
    try w.writeAll("  \"padding\": null,\n");
    try w.writeAll("  \"added_tokens\": [");

    var added_count: usize = 0;
    for (tokens, 0..) |tok_v, tid| {
        if (tok_v != .string_t) return error.InvalidGgufTokenizer;
        const tok_s = tok_v.string_t;
        const ttype: i64 = if (types_arr != null and tid < types_arr.?.len)
            (metaAsI64(types_arr.?[tid]) orelse 1)
        else
            (if (std.mem.startsWith(u8, tok_s, "<|") and std.mem.endsWith(u8, tok_s, "|>")) @as(i64, 3) else @as(i64, 1));
        if (ttype == 3 or ttype == 4) {
            if (added_count > 0) try w.writeByte(',');
            try w.writeAll("\n    {\"id\": ");
            try w.print("{d}", .{tid});
            try w.writeAll(", \"content\": ");
            try appendJsonStringEscaped(w, tok_s);
            try w.print(", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": {s}}}", .{
                if (ttype == 3) "true" else "false",
            });
            added_count += 1;
        }
    }
    if (added_count > 0) try w.writeByte('\n') else {}
    try w.writeAll("  ],\n");

    try w.writeAll("  \"normalizer\": null,\n");
    try w.writeAll(
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {
        \\        "type": "Split",
        \\        "pattern": {
        \\          "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        \\        },
        \\        "behavior": "Isolated",
        \\        "invert": false
        \\      },
        \\      {
        \\        "type": "ByteLevel",
        \\        "add_prefix_space": false,
        \\        "trim_offsets": true,
        \\        "use_regex": false
        \\      }
        \\    ]
        \\  },
        \\  "post_processor": {
        \\    "type": "ByteLevel",
        \\    "add_prefix_space": true,
        \\    "trim_offsets": false,
        \\    "use_regex": true
        \\  },
        \\  "decoder": {
        \\    "type": "ByteLevel",
        \\    "add_prefix_space": true,
        \\    "trim_offsets": true,
        \\    "use_regex": true
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "dropout": null,
        \\    "unk_token": null,
        \\    "continuing_subword_prefix": "",
        \\    "end_of_word_suffix": "",
        \\    "fuse_unk": false,
        \\    "byte_fallback": false,
        \\
    );
    try w.print("    \"ignore_merges\": {s},\n", .{if (ignore_merges) "true" else "false"});
    try w.writeAll("    \"vocab\": {");
    for (tokens, 0..) |tok_v, tid| {
        if (tid > 0) try w.writeByte(',');
        try w.writeAll("\n      ");
        try appendJsonStringEscaped(w, tok_v.string_t);
        try w.print(": {d}", .{tid});
    }
    try w.writeAll("\n    },\n");
    try w.writeAll("    \"merges\": [");
    if (merges_arr) |m_items| {
        for (m_items, 0..) |mv, mi| {
            if (mv != .string_t) return error.InvalidGgufTokenizer;
            if (mi > 0) try w.writeByte(',');
            try w.writeAll("\n      ");
            try appendJsonStringEscaped(w, mv.string_t);
        }
        if (m_items.len > 0) try w.writeAll("\n    ");
    }
    try w.writeAll("]\n");
    try w.writeAll("  }\n");
    try w.writeAll("}\n");

    return aw.toOwnedSlice();
}

pub fn validateQwen4GgufInvariants(mc: *const model_config.ModelConfig) !void {
    if (mc.arch != .qwen4_moe) return error.UnsupportedModelArchitecture;
    if (mc.quant_format != .ggml) return error.UnsupportedQuantMethod;
    if (mc.hidden_size < 128 or
        mc.hidden_size > 4096 or
        (mc.hidden_size % 128) != 0 or
        mc.hc_count != 4 or
        mc.hc_lowrank < 64 or
        (mc.hc_lowrank % 64) != 0 or
        mc.head_dim != 256 or
        mc.linear_conv_kernel_dim != 4 or
        mc.linear_key_head_dim != 128 or
        mc.linear_value_head_dim != 128 or
        mc.indexer_head_dim != 128 or
        mc.indexer_compress_ratio != 4 or
        mc.n_routed_experts == 0 or
        mc.n_routed_experts > 512 or
        mc.num_experts_per_tok == 0 or
        mc.num_experts_per_tok > 16 or
        mc.intermediate_size == 0 or
        (mc.intermediate_size % 128) != 0 or
        mc.shared_expert_intermediate_size == 0 or
        (mc.shared_expert_intermediate_size % 128) != 0)
    {
        return error.UnsupportedModelDimensions;
    }
}

fn tensorRowCount(info: *const gguf.TensorInfo) !usize {
    return switch (info.n_dims) {
        0 => error.ShapeMismatch,
        1 => 1,
        else => blk: {
            var prod: usize = 1;
            for (1..info.n_dims) |i| {
                prod *= @intCast(info.dims[i]);
            }
            break :blk prod;
        },
    };
}

fn tensorColCount(info: *const gguf.TensorInfo) !usize {
    if (info.n_dims == 0) return error.ShapeMismatch;
    return @intCast(info.dims[0]);
}

fn checkDims2D(info: *const gguf.TensorInfo, rows: usize, cols: usize) !void {
    if (info.n_dims != 2 or info.dims[0] != cols or info.dims[1] != rows) return error.ShapeMismatch;
}

fn checkDims1D(info: *const gguf.TensorInfo, len: usize) !void {
    if (info.n_dims != 1 or info.dims[0] != len) return error.ShapeMismatch;
}

fn checkDims3D(info: *const gguf.TensorInfo, d2: usize, d1: usize, d0: usize) !void {
    if (info.n_dims != 3 or info.dims[2] != d2 or info.dims[1] != d1 or info.dims[0] != d0) return error.ShapeMismatch;
}

fn rawRowByteStride(t: gguf.GgmlType, cols: usize) !usize {
    if (ggml_quant.GgmlKind.fromGgufType(t)) |kind| {
        return try kind.rowRawBytes(@intCast(cols));
    }
    return switch (t) {
        .f32 => cols * 4,
        .f16, .bf16 => cols * 2,
        else => error.UnsupportedGgmlType,
    };
}

fn dequantTensorRowToF32(t: gguf.GgmlType, raw_row: []const u8, out_f32: []f32) !void {
    if (ggml_quant.GgmlKind.fromGgufType(t)) |kind| {
        try ggml_quant.dequantRow(kind, raw_row, out_f32);
        return;
    }
    switch (t) {
        .f32 => {
            if (raw_row.len != out_f32.len * 4) return error.InvalidRawLength;
            for (0..out_f32.len) |i| {
                out_f32[i] = @bitCast(std.mem.readInt(u32, raw_row[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            if (raw_row.len != out_f32.len * 2) return error.InvalidRawLength;
            for (0..out_f32.len) |i| {
                out_f32[i] = util.common.f16BitsToF32(std.mem.readInt(u16, raw_row[i * 2 ..][0..2], .little));
            }
        },
        .bf16 => {
            if (raw_row.len != out_f32.len * 2) return error.InvalidRawLength;
            for (0..out_f32.len) |i| {
                out_f32[i] = util.common.bf16BitsToF32(std.mem.readInt(u16, raw_row[i * 2 ..][0..2], .little));
            }
        },
        else => return error.UnsupportedGgmlType,
    }
}

fn dequantTensorRangeToF32(
    t: gguf.GgmlType,
    data: []const u8,
    row_start: usize,
    row_count: usize,
    cols: usize,
    out_f32: []f32,
) !void {
    if (out_f32.len != row_count * cols) return error.LengthMismatch;
    const stride = try rawRowByteStride(t, cols);
    const need_end = (row_start + row_count) * stride;
    if (data.len < need_end) return error.TruncatedTensorData;
    for (0..row_count) |r| {
        const src = data[(row_start + r) * stride ..][0..stride];
        try dequantTensorRowToF32(t, src, out_f32[r * cols ..][0..cols]);
    }
}

fn quantizeRowF32ToQ8_0(src: []const f32, dst_q8: []u8) void {
    const n_blk = src.len / 32;
    for (0..n_blk) |b| {
        const blk_vals = src[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (blk_vals) |v| {
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const d_f32: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const d_f16: f16 = @floatCast(d_f32);
        const d_eff: f32 = @floatCast(d_f16);
        const inv_d: f32 = if (d_eff != 0.0) 1.0 / d_eff else 0.0;

        const out_blk = dst_q8[b * 34 ..][0..34];
        std.mem.writeInt(u16, out_blk[0..2], @bitCast(d_f16), .little);
        for (0..32) |j| {
            const qf = @round(blk_vals[j] * inv_d);
            const qi: i8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(qf, -127.0, 127.0))));
            out_blk[2 + j] = @bitCast(qi);
        }
    }
}

fn quantizeTensorF32ToQ8_0(allocator: std.mem.Allocator, vals: []const f32, rows: usize, cols: usize) ![]u8 {
    if ((cols % 32) != 0) return error.UnalignedKCols;
    if (vals.len != rows * cols) return error.LengthMismatch;
    const row_bytes = (cols / 32) * 34;
    const out = try allocator.alloc(u8, rows * row_bytes);
    for (0..rows) |r| {
        quantizeRowF32ToQ8_0(vals[r * cols ..][0..cols], out[r * row_bytes ..][0..row_bytes]);
    }
    return out;
}

fn quantizeRowSymmetricI8(row_f32: []const f32, out_i8: []i8) u16 {
    var max_abs: f32 = 0.0;
    for (row_f32) |v| {
        const av = @abs(v);
        if (av > max_abs) max_abs = av;
    }
    if (max_abs == 0.0) {
        @memset(out_i8, 0);
        return @bitCast(@as(f16, 0.0));
    }
    const scale_f16: f16 = @floatCast(max_abs / 127.0);
    const scale_eff: f32 = @floatCast(scale_f16);
    const inv_scale: f32 = if (scale_eff > 0.0) 1.0 / scale_eff else 0.0;
    for (row_f32, 0..) |v, j| {
        const qf = @round(v * inv_scale);
        const qi: i32 = @intFromFloat(std.math.clamp(qf, -127.0, 127.0));
        out_i8[j] = @intCast(qi);
    }
    return @bitCast(scale_f16);
}

fn f32SliceToF16Bytes(allocator: std.mem.Allocator, vals: []const f32, subtract_one: bool) ![]u8 {
    const out = try allocator.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| {
        const adj = if (subtract_one) v - 1.0 else v;
        const h: f16 = @floatCast(adj);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
    }
    return out;
}

fn convertTensorSliceToF16Bytes(
    allocator: std.mem.Allocator,
    loc: GgufTensorLoc,
    row_start: usize,
    row_count: usize,
    cols: usize,
    subtract_one: bool,
) ![]u8 {
    const n = row_count * cols;
    const tmp = try allocator.alloc(f32, n);
    defer allocator.free(tmp);
    try dequantTensorRangeToF32(loc.info.ggml_type, loc.data, row_start, row_count, cols, tmp);
    return f32SliceToF16Bytes(allocator, tmp, subtract_one);
}

fn convertTensorToF16Bytes(allocator: std.mem.Allocator, loc: GgufTensorLoc, rows: usize, cols: usize, subtract_one: bool) ![]u8 {
    return convertTensorSliceToF16Bytes(allocator, loc, 0, rows, cols, subtract_one);
}

fn buildSingleQuantBlobFromRaw(
    allocator: std.mem.Allocator,
    ggml_type: gguf.GgmlType,
    raw: []const u8,
    rows: u32,
    cols: u32,
) ![]u8 {
    if (ggml_quant.GgmlKind.fromGgufType(ggml_type)) |kind| {
        var sl = try ggml_quant.repack(allocator, kind, raw, rows, cols);
        defer sl.deinit(allocator);
        return ggml_quant.buildGgmlBlob(allocator, &.{sl});
    }
    const f32_buf = try allocator.alloc(f32, @as(usize, rows) * @as(usize, cols));
    defer allocator.free(f32_buf);
    try dequantTensorRangeToF32(ggml_type, raw, 0, rows, cols, f32_buf);
    const q8_raw = try quantizeTensorF32ToQ8_0(allocator, f32_buf, rows, cols);
    defer allocator.free(q8_raw);
    var sl = try ggml_quant.repack(allocator, .q8_0, q8_raw, rows, cols);
    defer sl.deinit(allocator);
    return ggml_quant.buildGgmlBlob(allocator, &.{sl});
}

const GGML_BLOB_HEADER_BYTES: usize = 16;
const GGML_BLOB_ENTRY_BYTES: usize = 80;

fn measureSingleQuantBlobBytes(ggml_type: gguf.GgmlType, rows: usize, cols: usize) !usize {
    return measureStackedQuantBlobBytes(ggml_type, 1, rows, cols);
}

fn measureStackedQuantBlobBytes(ggml_type: gguf.GgmlType, n_exp: usize, rows_per_exp: usize, cols: usize) !usize {
    const kind = ggml_quant.GgmlKind.fromGgufType(ggml_type) orelse .q8_0;
    const r_total = ((rows_per_exp + ggml_quant.ROW_GROUP - 1) / ggml_quant.ROW_GROUP) * ggml_quant.ROW_GROUP;
    const n_kb = cols / kind.blkElems();
    const blks = (r_total / ggml_quant.ROW_GROUP) * n_kb;
    const table_end = util.common.alignUp(GGML_BLOB_HEADER_BYTES + n_exp * GGML_BLOB_ENTRY_BYTES, 64);
    const slice_bytes =
        util.common.alignUp(blks * kind.qsWordsPerBlk() * 64 * 4, 64) +
        util.common.alignUp(blks * 64 * kind.dWordBytes(), 64) +
        util.common.alignUp(blks * kind.scalesWordsPerBlk() * 64 * 4, 64) +
        util.common.alignUp(blks * kind.auxWordsPerBlk() * 64 * 4, 64);
    return table_end + n_exp * slice_bytes;
}

fn gdnUntileRowIndex(grouped_v_head: usize, h_k: usize, h_v: usize) usize {
    const v_per_k = h_v / h_k;
    const hk = grouped_v_head / v_per_k;
    const sub = grouped_v_head % v_per_k;
    return sub * h_k + hk;
}

/// Copies rows `[row_start .. row_start + total_rows)` from `src_raw`, un-tiling the V-head
/// rows `[v_row_off .. total_rows)` from llama.cpp `[v_per_k, h_k, head_rows]` back to HIX2
/// grouped order `[h_k, v_per_k, head_rows]` when `h_v > h_k`.
fn untileRowsRaw(
    allocator: std.mem.Allocator,
    src_raw: []const u8,
    row_bytes: usize,
    row_start: usize,
    total_rows: usize,
    v_row_off: usize,
    head_rows: usize,
    h_k: usize,
    h_v: usize,
) ![]u8 {
    const out = try allocator.alloc(u8, total_rows * row_bytes);
    errdefer allocator.free(out);
    const src_base = src_raw[row_start * row_bytes ..][0 .. total_rows * row_bytes];
    if (h_k == 0 or h_v <= h_k or (h_v % h_k) != 0) {
        @memcpy(out, src_base);
        return out;
    }
    if (v_row_off > 0) {
        @memcpy(out[0 .. v_row_off * row_bytes], src_base[0 .. v_row_off * row_bytes]);
    }
    const head_bytes = head_rows * row_bytes;
    for (0..h_v) |gh| {
        const th = gdnUntileRowIndex(gh, h_k, h_v);
        @memcpy(
            out[(v_row_off + gh * head_rows) * row_bytes ..][0..head_bytes],
            src_base[(v_row_off + th * head_rows) * row_bytes ..][0..head_bytes],
        );
    }
    return out;
}

fn untileF32Slice(
    allocator: std.mem.Allocator,
    src: []const f32,
    v_row_off: usize,
    head_rows: usize,
    cols: usize,
    h_k: usize,
    h_v: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, src.len);
    if (h_k == 0 or h_v <= h_k or (h_v % h_k) != 0) {
        @memcpy(out, src);
        return out;
    }
    const stride = cols;
    if (v_row_off > 0) {
        @memcpy(out[0 .. v_row_off * stride], src[0 .. v_row_off * stride]);
    }
    const head_elems = head_rows * stride;
    for (0..h_v) |gh| {
        const th = gdnUntileRowIndex(gh, h_k, h_v);
        @memcpy(
            out[(v_row_off + gh * head_rows) * stride ..][0..head_elems],
            src[(v_row_off + th * head_rows) * stride ..][0..head_elems],
        );
    }
    return out;
}

fn buildGdnOutBlob(
    allocator: std.mem.Allocator,
    loc: GgufTensorLoc,
    rows: usize,
    vdim: usize,
    h_k: usize,
    h_v: usize,
    d_v: usize,
) ![]u8 {
    if (h_k == 0 or h_v <= h_k or (h_v % h_k) != 0) {
        return buildSingleQuantBlobFromRaw(allocator, loc.info.ggml_type, loc.data, @intCast(rows), @intCast(vdim));
    }
    if (ggml_quant.GgmlKind.fromGgufType(loc.info.ggml_type)) |kind| {
        const bk = kind.blkElems();
        if ((d_v % bk) == 0) {
            // Lossless raw block permutation per row when d_v is an exact multiple of blkElems (e.g. IQ4_NL/Q8_0).
            const row_bytes = try kind.rowRawBytes(@intCast(vdim));
            const head_blks = d_v / bk;
            const head_bytes = head_blks * kind.rawBlockBytes();
            const perm = try allocator.alloc(u8, rows * row_bytes);
            defer allocator.free(perm);
            for (0..rows) |r| {
                const srow = loc.data[r * row_bytes ..][0..row_bytes];
                const drow = perm[r * row_bytes ..][0..row_bytes];
                for (0..h_v) |gh| {
                    const th = gdnUntileRowIndex(gh, h_k, h_v);
                    @memcpy(drow[gh * head_bytes ..][0..head_bytes], srow[th * head_bytes ..][0..head_bytes]);
                }
            }
            var sl = try ggml_quant.repack(allocator, kind, perm, @intCast(rows), @intCast(vdim));
            defer sl.deinit(allocator);
            return ggml_quant.buildGgmlBlob(allocator, &.{sl});
        }
    }
    // Superblock spans multiple V heads (e.g. Q4_K with d_v=128 < 256): dequant -> permute columns -> Q8_0.
    const f32_src = try allocator.alloc(f32, rows * vdim);
    defer allocator.free(f32_src);
    try dequantTensorRangeToF32(loc.info.ggml_type, loc.data, 0, rows, vdim, f32_src);
    const f32_perm = try allocator.alloc(f32, rows * vdim);
    defer allocator.free(f32_perm);
    for (0..rows) |r| {
        const srow = f32_src[r * vdim ..][0..vdim];
        const drow = f32_perm[r * vdim ..][0..vdim];
        for (0..h_v) |gh| {
            const th = gdnUntileRowIndex(gh, h_k, h_v);
            @memcpy(drow[gh * d_v ..][0..d_v], srow[th * d_v ..][0..d_v]);
        }
    }
    const q8_raw = try quantizeTensorF32ToQ8_0(allocator, f32_perm, rows, vdim);
    defer allocator.free(q8_raw);
    var sl = try ggml_quant.repack(allocator, .q8_0, q8_raw, @intCast(rows), @intCast(vdim));
    defer sl.deinit(allocator);
    return ggml_quant.buildGgmlBlob(allocator, &.{sl});
}

fn measureGdnOutBlobBytes(ggml_type: gguf.GgmlType, rows: usize, vdim: usize, h_k: usize, h_v: usize, d_v: usize) !usize {
    const need_q8_fallback = (h_k > 0 and h_v > h_k and (h_v % h_k) == 0) and blk: {
        const kind = ggml_quant.GgmlKind.fromGgufType(ggml_type) orelse break :blk true;
        break :blk (d_v % kind.blkElems()) != 0;
    };
    const eff_type: gguf.GgmlType = if (need_q8_fallback) .q8_0 else ggml_type;
    return measureSingleQuantBlobBytes(eff_type, rows, vdim);
}

fn streamEntryBegin(sw: *hix2pack.PackStreamWriter, name: []const u8, byte_len: u64) !void {
    if (sw.next_idx >= sw.items.len) return error.TooManyEntries;
    const expected = &sw.items[sw.next_idx];
    if (!std.mem.eql(u8, expected.name, name) or byte_len != expected.byte_len) {
        return error.StreamPlanMismatch;
    }
    const next_off = util.common.alignUpU64(sw.w_cursor, hix2pack.ENTRY_PAYLOAD_ALIGN);
    if (next_off > sw.w_cursor) {
        var zeros: [hix2pack.ENTRY_PAYLOAD_ALIGN]u8 = @splat(0);
        const pad_n: usize = @intCast(next_off - sw.w_cursor);
        try util.common.writeAllFd(sw.fd, zeros[0..pad_n]);
        sw.hasher.update(zeros[0..pad_n]);
    }
}

fn streamEntryChunk(sw: *hix2pack.PackStreamWriter, chunk: []const u8) !void {
    if (chunk.len == 0) return;
    try util.common.writeAllFd(sw.fd, chunk);
    sw.hasher.update(chunk);
}

fn streamEntryFinish(sw: *hix2pack.PackStreamWriter, total_bytes: u64) void {
    const next_off = util.common.alignUpU64(sw.w_cursor, hix2pack.ENTRY_PAYLOAD_ALIGN);
    sw.w_cursor = next_off + total_bytes;
    sw.next_idx += 1;
}

fn readPleI64Kv(allocator: std.mem.Allocator, gd: *const GgufDir, key: []const u8, expected_len: usize) ![]i64 {
    const v = gd.getKv(key) orelse return error.MissingConfigField;
    if (v.* != .array_t) return error.ShapeMismatch;
    const items = v.array_t.items;
    if (items.len != expected_len) return error.ShapeMismatch;
    const out = try allocator.alloc(i64, expected_len);
    errdefer allocator.free(out);
    for (items, 0..) |it, i| {
        out[i] = metaAsI64(it) orelse return error.InvalidGgufMetadata;
    }
    return out;
}

fn resolveEffectiveMoePairType(gate_t: gguf.GgmlType, up_t: gguf.GgmlType) gguf.GgmlType {
    if (gate_t == up_t and ggml_quant.GgmlKind.fromGgufType(gate_t) != null) return gate_t;
    return .q8_0;
}

fn findGdnQkvAndZ(gd: *const GgufDir, l: usize, H: usize, c_gdn: usize, vdim: usize) !struct {
    merged: ?GgufTensorLoc,
    qkv: ?GgufTensorLoc,
    z: ?GgufTensorLoc,
    qkv_type: gguf.GgmlType,
    z_type: gguf.GgmlType,
} {
    var kbuf: [128]u8 = undefined;
    if (gd.findTensor(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_qkv_gate.weight", .{l}))) |m| {
        try checkDims2D(m.info, c_gdn + vdim, H);
        return .{ .merged = m, .qkv = null, .z = null, .qkv_type = m.info.ggml_type, .z_type = m.info.ggml_type };
    }
    const qkv_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_qkv.weight", .{l}));
    const z_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_gate.weight", .{l}));
    try checkDims2D(qkv_loc.info, c_gdn, H);
    try checkDims2D(z_loc.info, vdim, H);
    return .{ .merged = null, .qkv = qkv_loc, .z = z_loc, .qkv_type = qkv_loc.info.ggml_type, .z_type = z_loc.info.ggml_type };
}

fn findTwoPartOrSplit(
    gd: *const GgufDir,
    merged_name: []const u8,
    a_name: []const u8,
    b_name: []const u8,
    rows_a: usize,
    rows_b: usize,
    cols: usize,
) !struct { merged: ?GgufTensorLoc, a: ?GgufTensorLoc, b: ?GgufTensorLoc } {
    if (gd.findTensor(merged_name)) |m| {
        try checkDims2D(m.info, rows_a + rows_b, cols);
        return .{ .merged = m, .a = null, .b = null };
    }
    const al = try gd.getTensorReq(a_name);
    const bl = try gd.getTensorReq(b_name);
    try checkDims2D(al.info, rows_a, cols);
    try checkDims2D(bl.info, rows_b, cols);
    return .{ .merged = null, .a = al, .b = bl };
}

fn writeAtomicFile(allocator: std.mem.Allocator, out_path: []const u8, bytes: []const u8) !void {
    if (builtin.os.tag != .linux) return error.UnsupportedOs;
    const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_path);
    defer allocator.free(tmp_path_z);

    const fd_rc = linux.open(tmp_path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    errdefer _ = linux.unlink(tmp_path_z.ptr);
    {
        defer _ = linux.close(fd);
        try util.common.writeAllFd(fd, bytes);
    }
    try model_pack.renameTmpOver(allocator, tmp_path_z, out_path);
}

pub fn siblingTokenizerPath(allocator: std.mem.Allocator, out_pack_path: []const u8) ![]u8 {
    const stem = if (std.mem.endsWith(u8, out_pack_path, ".hix2pack"))
        out_pack_path[0 .. out_pack_path.len - ".hix2pack".len]
    else
        out_pack_path;
    return std.fmt.allocPrint(allocator, "{s}.tokenizer.json", .{stem});
}

fn writeSiblingTokenizerJson(allocator: std.mem.Allocator, out_pack_path: []const u8, tok_json_bytes: []const u8) !void {
    const tok_out = try siblingTokenizerPath(allocator, out_pack_path);
    defer allocator.free(tok_out);
    try writeAtomicFile(allocator, tok_out, tok_json_bytes);
}

fn checkWriteFileAlreadyOk(
    allocator: std.mem.Allocator,
    out_pack_path: []const u8,
    expected_flags: u32,
    expected_source_id: *const [32]u8,
) ?hix2pack.Hix2PackHeader {
    if (model_pack.checkExistingPack(allocator, out_pack_path, expected_flags, expected_source_id)) |hdr| {
        return hdr;
    }
    return null;
}

pub fn packQwen4GgufCheckpointAtomic(
    allocator: std.mem.Allocator,
    gguf_path_or_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    return packQwen4GgufCheckpointAtomicOpts(allocator, gguf_path_or_dir, out_pack_path, true, out);
}

pub fn packQwen4GgufCheckpointAtomicOpts(
    allocator: std.mem.Allocator,
    gguf_path_or_dir: []const u8,
    out_pack_path: []const u8,
    validate_prod_dims: bool,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var gd = try GgufDir.open(allocator, gguf_path_or_dir);
    defer gd.deinit();

    const cfg_json_bytes = try synthesizeConfigJson(allocator, &gd);
    defer allocator.free(cfg_json_bytes);

    const tok_json_bytes = try synthesizeTokenizerJson(allocator, &gd);
    defer allocator.free(tok_json_bytes);

    const src_id = computeGgufSourceId(&gd);
    const pack_flags: u32 = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE;

    var lock = try model_pack.PackLock.acquire(allocator, out_pack_path);
    defer lock.release();

    if (checkWriteFileAlreadyOk(allocator, out_pack_path, pack_flags, &src_id)) |hdr| {
        try writeSiblingTokenizerJson(allocator, out_pack_path, tok_json_bytes);
        return hdr;
    }

    for (0..64) |_| {
        const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
        defer allocator.free(tmp_path_z);

        const hdr = packQwen4GgufInternal(
            allocator,
            &gd,
            cfg_json_bytes,
            tok_json_bytes,
            tmp_path_z,
            validate_prod_dims,
            &src_id,
            out,
        ) catch |e| {
            if (e == error.PathAlreadyExists) continue;
            return e;
        };
        errdefer _ = linux.unlink(tmp_path_z.ptr);
        try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
        try writeSiblingTokenizerJson(allocator, out_pack_path, tok_json_bytes);
        return hdr;
    }
    return error.TooManyTmpRetries;
}

fn packQwen4GgufInternal(
    allocator: std.mem.Allocator,
    gd: *const GgufDir,
    cfg_json_bytes: []const u8,
    tok_json_bytes: []const u8,
    out_pack_path: []const u8,
    validate_prod_dims: bool,
    src_id: *const [32]u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const mc = try model_config.parseConfigJson(allocator, cfg_json_bytes);
    if (validate_prod_dims) {
        try validateQwen4GgufInvariants(&mc);
    }

    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const vocab_size: usize = @intCast(mc.vocab_size);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);

    const h_k: usize = @intCast(mc.linear_num_key_heads);
    const d_k: usize = @intCast(mc.linear_key_head_dim);
    const h_v: usize = @intCast(mc.linear_num_value_heads);
    const d_v: usize = @intCast(mc.linear_value_head_dim);
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v;
    const vdim: usize = h_v * d_v;

    const h_q: usize = @intCast(mc.num_attention_heads);
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const conv_k: usize = @intCast(mc.linear_conv_kernel_dim);

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);
    const addPlan = model_pack.pushPlanSpec;

    var kbuf: [256]u8 = undefined;
    var kbuf2: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;

    // 1. Global embeddings & final mHC mixer & lm_head
    const emb_loc = try gd.getTensorReq("token_embd.weight");
    const emb_rows = try tensorRowCount(emb_loc.info);
    if (try tensorColCount(emb_loc.info) != H or emb_rows < vocab_size) return error.ShapeMismatch;
    try addPlan(allocator, &specs, "embed.row_i8", .i8, &.{ emb_rows, H });
    try addPlan(allocator, &specs, "embed.row_scale", .f16, &.{emb_rows});

    const f_hc_norm = try gd.getTensorReq("output_hc_norm.weight");
    const f_hc_down = try gd.getTensorReq("output_hc_down.weight");
    const f_hc_up = try gd.getTensorReq("output_hc_up.weight");
    if ((try tensorRowCount(f_hc_norm.info)) * (try tensorColCount(f_hc_norm.info)) != HCH) return error.ShapeMismatch;
    try checkDims2D(f_hc_down.info, R_hc, HCH);
    try checkDims2D(f_hc_up.info, HCH, R_hc);
    try addPlan(allocator, &specs, "final_hc.norm", .f16, &.{HCH});
    try addPlan(allocator, &specs, "final_hc.down", .f16, &.{ R_hc, HCH });
    try addPlan(allocator, &specs, "final_hc.up", .f16, &.{ HCH, R_hc });

    const lm_head_loc = gd.findTensor("output.weight") orelse emb_loc;
    const lm_head_rows = try tensorRowCount(lm_head_loc.info);
    if (try tensorColCount(lm_head_loc.info) != H or lm_head_rows < vocab_size) return error.ShapeMismatch;
    try addPlan(allocator, &specs, "lm_head.ggmlblob", .u8, &.{try measureSingleQuantBlobBytes(lm_head_loc.info.ggml_type, lm_head_rows, H)});

    // Precompute PLE table spec once if any layer is PLE
    var ple_spec: ?qwen4_ngram.NgramTableSpec = null;
    var ple_lm_vals: ?[]i64 = null;
    var ple_no_vals: ?[]i64 = null;
    var ple_nv_vals: ?[]i64 = null;
    var ple_ng_h: usize = 0;
    var ple_ng_e_hd: usize = 0;
    var ple_table_loc: ?GgufTensorLoc = null;
    var ple_gguf_rows: usize = 0;
    defer {
        if (ple_lm_vals) |x| allocator.free(x);
        if (ple_no_vals) |x| allocator.free(x);
        if (ple_nv_vals) |x| allocator.free(x);
    }

    // 2. Per-layer plan
    for (0..num_layers) |l| {
        if (mc.isPleLayer(@intCast(l))) {
            if (mc.ngram_size < 2 or mc.heads_per_ngram == 0) return error.UnsupportedModelDimensions;
            ple_ng_h = @as(usize, @intCast(mc.ngram_size - 1)) * @as(usize, @intCast(mc.heads_per_ngram));
            if (mc.ple_embed_dim == 0 or (mc.ple_embed_dim % @as(u32, @intCast(ple_ng_h))) != 0) return error.UnsupportedModelDimensions;
            ple_ng_e_hd = @intCast(mc.ple_embed_dim / @as(u32, @intCast(ple_ng_h)));
            const ple_dim: usize = @intCast(mc.ple_embed_dim);

            const pk = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_key.weight", .{l}));
            const pv = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_value.weight", .{l}));
            const pnk = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_key.weight", .{l}));
            const pnq = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_query.weight", .{l}));
            const pnc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_conv.weight", .{l}));
            const pc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_conv1d.weight", .{l}));
            try checkDims2D(pk.info, HCH, ple_dim);
            try checkDims2D(pv.info, H, ple_dim);
            if ((try tensorRowCount(pnk.info)) * (try tensorColCount(pnk.info)) != HCH) return error.ShapeMismatch;
            if ((try tensorRowCount(pnq.info)) * (try tensorColCount(pnq.info)) != HCH) return error.ShapeMismatch;
            if ((try tensorRowCount(pnc.info)) * (try tensorColCount(pnc.info)) != HCH) return error.ShapeMismatch;
            const pc_elems = blk: {
                var prod: usize = 1;
                for (0..pc.info.n_dims) |di| prod *= @intCast(pc.info.dims[di]);
                break :blk prod;
            };
            if (pc_elems != HCH * @as(usize, @intCast(mc.ple_conv_kernel_size))) return error.ShapeMismatch;

            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}), .f16, &.{ HCH, ple_dim });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}), .f16, &.{ H, ple_dim });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}), .f16, &.{ HCH, @intCast(mc.ple_conv_kernel_size) });

            ple_lm_vals = try readPleI64Kv(allocator, gd, "qwen4exp.ple.layer_multipliers", @intCast(mc.ngram_size));
            ple_no_vals = try readPleI64Kv(allocator, gd, "qwen4exp.ple.head_offsets", ple_ng_h);
            ple_nv_vals = try readPleI64Kv(allocator, gd, "qwen4exp.ple.head_vocab_sizes", ple_ng_h);

            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}), .i64, &.{@intCast(mc.ngram_size)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}), .i64, &.{ple_ng_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}), .i64, &.{ple_ng_h});

            const ptab = try gd.getTensorReq("per_layer_token_embd.weight");
            const ptab_rows = try tensorRowCount(ptab.info);
            if (try tensorColCount(ptab.info) != ple_ng_e_hd) return error.ShapeMismatch;
            for (ple_no_vals.?, ple_nv_vals.?) |ho, hv| {
                if (ho < 0 or hv <= 0) return error.ShapeMismatch;
                const ho_u: u64 = @intCast(ho);
                const hv_u: u64 = @intCast(hv);
                const h_end = std.math.add(u64, ho_u, hv_u) catch return error.ShapeMismatch;
                if (h_end > ptab_rows) return error.ShapeMismatch;
            }
            ple_table_loc = ptab;
            ple_gguf_rows = ptab_rows;

            const n_parts: u32 = mc.split_ngram_parts;
            const spec = qwen4_ngram.computeTableSpec(
                ple_nv_vals.?,
                n_parts,
                mc.make_ngram_vocab_size_divisible_by,
                @intCast(ple_ng_e_hd),
            );
            ple_spec = spec;
            if (ptab_rows < spec.total_vocab) return error.ShapeMismatch;
            for (ple_no_vals.?, ple_nv_vals.?) |ho, hv| {
                const h_end = std.math.add(u64, @intCast(ho), @intCast(hv)) catch return error.ShapeMismatch;
                if (h_end > spec.total_vocab) return error.ShapeMismatch;
            }

            for (0..n_parts) |s| {
                const start_r = s * spec.shard_rows;
                const sh_rows: usize = if (s + 1 < n_parts)
                    @intCast(spec.shard_rows)
                else if (spec.padded_vocab > start_r)
                    @intCast(spec.padded_vocab - start_r)
                else
                    @intCast(spec.shard_rows);
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }), .i8, &.{ sh_rows, ple_ng_e_hd });
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), .f16, &.{sh_rows});
            }
        }

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), .f16, &.{ HC, HCH });

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), .f16, &.{ HC, HCH });

        if (!mc.isFullAttnLayer(@intCast(l))) {
            const qkv_z = try findGdnQkvAndZ(gd, l, H, c_gdn, vdim);
            const ssm_out = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_out.weight", .{l}));
            try checkDims2D(ssm_out.info, H, vdim);
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(qkv_z.qkv_type, c_gdn, H)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(qkv_z.z_type, vdim, H)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.ggmlblob", .{l}), .u8, &.{try measureGdnOutBlobBytes(ssm_out.info.ggml_type, H, vdim, h_k, h_v, d_v)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), .f16, &.{ c_gdn, conv_k });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), .f32, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), .f16, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}), .f16, &.{d_v});
        } else {
            const ql = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_q.weight", .{l}));
            const kl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_k.weight", .{l}));
            const vl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_v.weight", .{l}));
            const ol = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_output.weight", .{l}));
            try checkDims2D(ql.info, 2 * h_q * D, H);
            try checkDims2D(kl.info, h_kv * D, H);
            try checkDims2D(vl.info, h_kv * D, H);
            try checkDims2D(ol.info, H, h_q * D);
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(ql.info.ggml_type, 2 * h_q * D, H)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(kl.info.ggml_type, h_kv * D, H)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(vl.info.ggml_type, h_kv * D, H)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(ol.info.ggml_type, H, h_q * D)});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}), .f16, &.{ (i_h + 1) * i_d, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}), .f16, &.{i_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}), .f16, &.{i_d});
        }

        const gate_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_exps.weight", .{l}));
        const up_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.ffn_up_exps.weight", .{l}));
        const down_exps = try gd.getTensorReq(try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_exps.weight", .{l}));
        try checkDims3D(gate_exps.info, n_exp, inter, H);
        try checkDims3D(up_exps.info, n_exp, inter, H);
        try checkDims3D(down_exps.info, n_exp, H, inter);
        const w13_type = resolveEffectiveMoePairType(gate_exps.info.ggml_type, up_exps.info.ggml_type);

        const sh_gate = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_shexp.weight", .{l}));
        const sh_up = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.ffn_up_shexp.weight", .{l}));
        const sh_down = try gd.getTensorReq(try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_shexp.weight", .{l}));
        try checkDims2D(sh_gate.info, sh_inter, H);
        try checkDims2D(sh_up.info, sh_inter, H);
        try checkDims2D(sh_down.info, H, sh_inter);

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}), .f16, &.{ n_exp, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}), .f16, &.{H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.ggmlblob", .{l}), .u8, &.{try measureStackedQuantBlobBytes(w13_type, n_exp, 2 * inter, H)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.ggmlblob", .{l}), .u8, &.{try measureStackedQuantBlobBytes(down_exps.info.ggml_type, n_exp, H, inter)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(sh_gate.info.ggml_type, sh_inter, H)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(sh_up.info.ggml_type, sh_inter, H)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.ggmlblob", .{l}), .u8, &.{try measureSingleQuantBlobBytes(sh_down.info.ggml_type, H, sh_inter)});
    }

    // 3. Optional MTP block at blk.{num_layers} (all .f16 matching types.QWEN4_MTP_TENSOR_MAP)
    const mtp_eh_name = try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.eh_proj.weight", .{num_layers});
    const has_mtp = gd.findTensor(mtp_eh_name) != null;
    if (has_mtp) {
        var mtp_dims_buf: [4]usize = undefined;
        for (types.QWEN4_MTP_TENSOR_MAP) |entry| {
            const shp = types.mtpExpectedDims(&mc, entry.shape_kind, &mtp_dims_buf);
            try addPlan(allocator, &specs, entry.pack_name, .f16, shp);
        }
    }

    // 4. Embedded metadata entries
    try addPlan(allocator, &specs, "meta.config_json", .u8, &.{cfg_json_bytes.len});
    try addPlan(allocator, &specs, "meta.source_id", .u8, &.{src_id.len});
    try addPlan(allocator, &specs, "meta.tokenizer_json", .u8, &.{tok_json_bytes.len});

    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);

    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    };

    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, out_pack_path, meta, plan_items);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(out_path_z.ptr);
    };
    defer sw.deinit();

    try out.print("[pack-qwen4-gguf] streaming {d} entries -> {s}\n", .{ specs.items.len, out_pack_path });
    try out.flush();

    // Stream 1: token_embd.weight -> embed.row_i8 (<=4 MiB chunks) + embed.row_scale
    {
        const row_scale_bytes = try allocator.alloc(u8, emb_rows * 2);
        defer allocator.free(row_scale_bytes);
        const f32_chunk = try allocator.alloc(f32, EMBED_STREAM_CHUNK_ROWS * H);
        defer allocator.free(f32_chunk);
        const i8_chunk = try allocator.alloc(i8, EMBED_STREAM_CHUNK_ROWS * H);
        defer allocator.free(i8_chunk);

        try streamEntryBegin(&sw, "embed.row_i8", @as(u64, emb_rows) * @as(u64, H));
        var r0: usize = 0;
        while (r0 < emb_rows) {
            const cnt = @min(EMBED_STREAM_CHUNK_ROWS, emb_rows - r0);
            try dequantTensorRangeToF32(emb_loc.info.ggml_type, emb_loc.data, r0, cnt, H, f32_chunk[0 .. cnt * H]);
            for (0..cnt) |ri| {
                const sc_bits = quantizeRowSymmetricI8(f32_chunk[ri * H ..][0..H], i8_chunk[ri * H ..][0..H]);
                std.mem.writeInt(u16, row_scale_bytes[(r0 + ri) * 2 ..][0..2], sc_bits, .little);
            }
            try streamEntryChunk(&sw, std.mem.sliceAsBytes(i8_chunk[0 .. cnt * H]));
            r0 += cnt;
        }
        streamEntryFinish(&sw, @as(u64, emb_rows) * @as(u64, H));
        try sw.writeNextEntry("embed.row_scale", row_scale_bytes);
    }

    // Final HC mixer (-1.0 on norm) & lm_head
    {
        const fhn = try convertTensorToF16Bytes(allocator, f_hc_norm, 1, HCH, true);
        defer allocator.free(fhn);
        try sw.writeNextEntry("final_hc.norm", fhn);
        const fhd = try convertTensorToF16Bytes(allocator, f_hc_down, R_hc, HCH, false);
        defer allocator.free(fhd);
        try sw.writeNextEntry("final_hc.down", fhd);
        const fhu = try convertTensorToF16Bytes(allocator, f_hc_up, HCH, R_hc, false);
        defer allocator.free(fhu);
        try sw.writeNextEntry("final_hc.up", fhu);

        const lm_blob = try buildSingleQuantBlobFromRaw(allocator, lm_head_loc.info.ggml_type, lm_head_loc.data, @intCast(lm_head_rows), @intCast(H));
        defer allocator.free(lm_blob);
        try sw.writeNextEntry("lm_head.ggmlblob", lm_blob);
    }

    // Stream 2: Per-layer weights
    for (0..num_layers) |l| {
        if (mc.isPleLayer(@intCast(l))) {
            const ple_dim: usize = @intCast(mc.ple_embed_dim);
            const pk = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_key.weight", .{l}));
            const pv = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_value.weight", .{l}));
            const pnk = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_key.weight", .{l}));
            const pnq = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_query.weight", .{l}));
            const pnc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_norm_conv.weight", .{l}));
            const pc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ple_conv1d.weight", .{l}));

            const pk_b = try convertTensorToF16Bytes(allocator, pk, HCH, ple_dim, false);
            defer allocator.free(pk_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}), pk_b);
            const pv_b = try convertTensorToF16Bytes(allocator, pv, H, ple_dim, false);
            defer allocator.free(pv_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}), pv_b);
            const pnk_b = try convertTensorToF16Bytes(allocator, pnk, 1, HCH, true);
            defer allocator.free(pnk_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}), pnk_b);
            const pnq_b = try convertTensorToF16Bytes(allocator, pnq, 1, HCH, true);
            defer allocator.free(pnq_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}), pnq_b);
            const pnc_b = try convertTensorToF16Bytes(allocator, pnc, 1, HCH, true);
            defer allocator.free(pnc_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}), pnc_b);
            const pc_b = try convertTensorToF16Bytes(allocator, pc, HCH, @intCast(mc.ple_conv_kernel_size), false);
            defer allocator.free(pc_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}), pc_b);

            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}), std.mem.sliceAsBytes(ple_lm_vals.?));
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}), std.mem.sliceAsBytes(ple_no_vals.?));
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}), std.mem.sliceAsBytes(ple_nv_vals.?));

            // Stream per_layer_token_embd.weight in <= ~32 MiB chunks
            const ptab = ple_table_loc.?;
            const spec = ple_spec.?;
            const n_parts: u32 = mc.split_ngram_parts;
            const max_shard_rows: usize = @max(@as(usize, @intCast(spec.shard_rows)), if (spec.padded_vocab > (n_parts - 1) * spec.shard_rows) @as(usize, @intCast(spec.padded_vocab - (n_parts - 1) * spec.shard_rows)) else 0);
            const sc_buf = try allocator.alloc(u8, max_shard_rows * 2);
            defer allocator.free(sc_buf);
            const chunk_rows_cap = @min(PLE_STREAM_CHUNK_ROWS, @max(@as(usize, 1), (16 * 1024 * 1024) / (@max(@as(usize, 1), ple_ng_e_hd) * 4)));
            const f32_chunk = try allocator.alloc(f32, chunk_rows_cap * ple_ng_e_hd);
            defer allocator.free(f32_chunk);
            const i8_chunk = try allocator.alloc(i8, chunk_rows_cap * ple_ng_e_hd);
            defer allocator.free(i8_chunk);

            for (0..n_parts) |s| {
                const start_r: usize = s * @as(usize, @intCast(spec.shard_rows));
                const sh_rows: usize = if (s + 1 < n_parts)
                    @intCast(spec.shard_rows)
                else if (spec.padded_vocab > start_r)
                    @intCast(spec.padded_vocab - start_r)
                else
                    @intCast(spec.shard_rows);

                const i8_name = try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s });
                try streamEntryBegin(&sw, i8_name, @as(u64, sh_rows) * @as(u64, ple_ng_e_hd));

                var done_r: usize = 0;
                while (done_r < sh_rows) {
                    const cnt = @min(chunk_rows_cap, sh_rows - done_r);
                    const abs_start = start_r + done_r;
                    const valid_cnt: usize = if (abs_start < ple_gguf_rows) @min(cnt, ple_gguf_rows - abs_start) else 0;
                    if (valid_cnt > 0) {
                        try dequantTensorRangeToF32(ptab.info.ggml_type, ptab.data, abs_start, valid_cnt, ple_ng_e_hd, f32_chunk[0 .. valid_cnt * ple_ng_e_hd]);
                        for (0..valid_cnt) |ri| {
                            const sc_bits = quantizeRowSymmetricI8(f32_chunk[ri * ple_ng_e_hd ..][0..ple_ng_e_hd], i8_chunk[ri * ple_ng_e_hd ..][0..ple_ng_e_hd]);
                            std.mem.writeInt(u16, sc_buf[(done_r + ri) * 2 ..][0..2], sc_bits, .little);
                        }
                    }
                    if (valid_cnt < cnt) {
                        @memset(i8_chunk[valid_cnt * ple_ng_e_hd .. cnt * ple_ng_e_hd], 0);
                        @memset(sc_buf[(done_r + valid_cnt) * 2 .. (done_r + cnt) * 2], 0);
                    }
                    try streamEntryChunk(&sw, std.mem.sliceAsBytes(i8_chunk[0 .. cnt * ple_ng_e_hd]));
                    done_r += cnt;
                }
                streamEntryFinish(&sw, @as(u64, sh_rows) * @as(u64, ple_ng_e_hd));
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), sc_buf[0 .. sh_rows * 2]);
            }
        }

        // Hyper-connections (attn + mlp; -1.0 on hc_*_norm)
        {
            const ah_norm = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_attn_norm.weight", .{l}));
            if ((try tensorRowCount(ah_norm.info)) * (try tensorColCount(ah_norm.info)) != HCH) return error.ShapeMismatch;
            const ah_norm_b = try convertTensorToF16Bytes(allocator, ah_norm, 1, HCH, true);
            defer allocator.free(ah_norm_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}), ah_norm_b);

            const ah_di = try findTwoPartOrSplit(
                gd,
                try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_attn_down_inject.weight", .{l}),
                try std.fmt.bufPrint(&kbuf2, "blk.{d}.hc_attn_down.weight", .{l}),
                try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_attn_inject.weight", .{l}),
                R_hc,
                HC,
                HCH,
            );
            const ah_up = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_attn_up.weight", .{l}));
            try checkDims2D(ah_up.info, HCH, R_hc);
            const ah_up_b = try convertTensorToF16Bytes(allocator, ah_up, HCH, R_hc, false);
            defer allocator.free(ah_up_b);
            if (ah_di.merged) |m| {
                const d_b = try convertTensorSliceToF16Bytes(allocator, m, 0, R_hc, HCH, false);
                defer allocator.free(d_b);
                const i_b = try convertTensorSliceToF16Bytes(allocator, m, R_hc, HC, HCH, false);
                defer allocator.free(i_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), d_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), ah_up_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), i_b);
            } else {
                const d_b = try convertTensorToF16Bytes(allocator, ah_di.a.?, R_hc, HCH, false);
                defer allocator.free(d_b);
                const i_b = try convertTensorToF16Bytes(allocator, ah_di.b.?, HC, HCH, false);
                defer allocator.free(i_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), d_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), ah_up_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), i_b);
            }

            const mh_norm = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_ffn_norm.weight", .{l}));
            if ((try tensorRowCount(mh_norm.info)) * (try tensorColCount(mh_norm.info)) != HCH) return error.ShapeMismatch;
            const mh_norm_b = try convertTensorToF16Bytes(allocator, mh_norm, 1, HCH, true);
            defer allocator.free(mh_norm_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}), mh_norm_b);

            const mh_di = try findTwoPartOrSplit(
                gd,
                try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_ffn_down_inject.weight", .{l}),
                try std.fmt.bufPrint(&kbuf2, "blk.{d}.hc_ffn_down.weight", .{l}),
                try std.fmt.bufPrint(&nbuf, "blk.{d}.hc_ffn_inject.weight", .{l}),
                R_hc,
                HC,
                HCH,
            );
            const mh_up = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.hc_ffn_up.weight", .{l}));
            try checkDims2D(mh_up.info, HCH, R_hc);
            const mh_up_b = try convertTensorToF16Bytes(allocator, mh_up, HCH, R_hc, false);
            defer allocator.free(mh_up_b);
            if (mh_di.merged) |m| {
                const d_b = try convertTensorSliceToF16Bytes(allocator, m, 0, R_hc, HCH, false);
                defer allocator.free(d_b);
                const i_b = try convertTensorSliceToF16Bytes(allocator, m, R_hc, HC, HCH, false);
                defer allocator.free(i_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), d_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), mh_up_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), i_b);
            } else {
                const d_b = try convertTensorToF16Bytes(allocator, mh_di.a.?, R_hc, HCH, false);
                defer allocator.free(d_b);
                const i_b = try convertTensorToF16Bytes(allocator, mh_di.b.?, HC, HCH, false);
                defer allocator.free(i_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), d_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), mh_up_b);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), i_b);
            }
        }

        if (!mc.isFullAttnLayer(@intCast(l))) {
            // GDN layer (un-tile V heads when h_v > h_k)
            const qk_dim = 2 * h_k * d_k;
            const qkv_z = try findGdnQkvAndZ(gd, l, H, c_gdn, vdim);
            if (qkv_z.merged) |m| {
                const rbytes = try rawRowByteStride(m.info.ggml_type, H);
                const qkv_raw = try untileRowsRaw(allocator, m.data, rbytes, 0, c_gdn, qk_dim, d_v, h_k, h_v);
                defer allocator.free(qkv_raw);
                const qkv_blob = try buildSingleQuantBlobFromRaw(allocator, m.info.ggml_type, qkv_raw, @intCast(c_gdn), @intCast(H));
                defer allocator.free(qkv_blob);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.ggmlblob", .{l}), qkv_blob);

                const z_raw = try untileRowsRaw(allocator, m.data, rbytes, c_gdn, vdim, 0, d_v, h_k, h_v);
                defer allocator.free(z_raw);
                const z_blob = try buildSingleQuantBlobFromRaw(allocator, m.info.ggml_type, z_raw, @intCast(vdim), @intCast(H));
                defer allocator.free(z_blob);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.ggmlblob", .{l}), z_blob);
            } else {
                const qkv_loc = qkv_z.qkv.?;
                const qkv_rbytes = try rawRowByteStride(qkv_loc.info.ggml_type, H);
                const qkv_raw = try untileRowsRaw(allocator, qkv_loc.data, qkv_rbytes, 0, c_gdn, qk_dim, d_v, h_k, h_v);
                defer allocator.free(qkv_raw);
                const qkv_blob = try buildSingleQuantBlobFromRaw(allocator, qkv_loc.info.ggml_type, qkv_raw, @intCast(c_gdn), @intCast(H));
                defer allocator.free(qkv_blob);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.ggmlblob", .{l}), qkv_blob);

                const z_loc = qkv_z.z.?;
                const z_rbytes = try rawRowByteStride(z_loc.info.ggml_type, H);
                const z_raw = try untileRowsRaw(allocator, z_loc.data, z_rbytes, 0, vdim, 0, d_v, h_k, h_v);
                defer allocator.free(z_raw);
                const z_blob = try buildSingleQuantBlobFromRaw(allocator, z_loc.info.ggml_type, z_raw, @intCast(vdim), @intCast(H));
                defer allocator.free(z_blob);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.ggmlblob", .{l}), z_blob);
            }

            const ssm_out = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_out.weight", .{l}));
            const out_blob = try buildGdnOutBlob(allocator, ssm_out, H, vdim, h_k, h_v, d_v);
            defer allocator.free(out_blob);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.ggmlblob", .{l}), out_blob);

            // ssm_beta_alpha: rows [0..h_v) = beta (in_proj_b), rows [h_v..2*h_v) = alpha (in_proj_a)
            const ba = try findTwoPartOrSplit(
                gd,
                try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_beta_alpha.weight", .{l}),
                try std.fmt.bufPrint(&kbuf2, "blk.{d}.ssm_beta.weight", .{l}),
                try std.fmt.bufPrint(&nbuf, "blk.{d}.ssm_alpha.weight", .{l}),
                h_v,
                h_v,
                H,
            );
            const b_f32_raw = try allocator.alloc(f32, h_v * H);
            defer allocator.free(b_f32_raw);
            const a_f32_raw = try allocator.alloc(f32, h_v * H);
            defer allocator.free(a_f32_raw);
            if (ba.merged) |m| {
                try dequantTensorRangeToF32(m.info.ggml_type, m.data, 0, h_v, H, b_f32_raw);
                try dequantTensorRangeToF32(m.info.ggml_type, m.data, h_v, h_v, H, a_f32_raw);
            } else {
                try dequantTensorRangeToF32(ba.a.?.info.ggml_type, ba.a.?.data, 0, h_v, H, b_f32_raw);
                try dequantTensorRangeToF32(ba.b.?.info.ggml_type, ba.b.?.data, 0, h_v, H, a_f32_raw);
            }
            const a_untiled = try untileF32Slice(allocator, a_f32_raw, 0, 1, H, h_k, h_v);
            defer allocator.free(a_untiled);
            const b_untiled = try untileF32Slice(allocator, b_f32_raw, 0, 1, H, h_k, h_v);
            defer allocator.free(b_untiled);
            const a_f16 = try f32SliceToF16Bytes(allocator, a_untiled, false);
            defer allocator.free(a_f16);
            const b_f16 = try f32SliceToF16Bytes(allocator, b_untiled, false);
            defer allocator.free(b_f16);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), a_f16);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), b_f16);

            const conv_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_conv1d.weight", .{l}));
            try checkDims2D(conv_loc.info, c_gdn, conv_k);
            const conv_f32_raw = try allocator.alloc(f32, c_gdn * conv_k);
            defer allocator.free(conv_f32_raw);
            try dequantTensorRangeToF32(conv_loc.info.ggml_type, conv_loc.data, 0, c_gdn, conv_k, conv_f32_raw);
            const conv_untiled = try untileF32Slice(allocator, conv_f32_raw, qk_dim, d_v, conv_k, h_k, h_v);
            defer allocator.free(conv_untiled);
            const conv_f16 = try f32SliceToF16Bytes(allocator, conv_untiled, false);
            defer allocator.free(conv_f16);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), conv_f16);

            const ssm_a_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_a", .{l}));
            try checkDims1D(ssm_a_loc.info, h_v);
            const ssm_a_raw = try allocator.alloc(f32, h_v);
            defer allocator.free(ssm_a_raw);
            try dequantTensorRangeToF32(ssm_a_loc.info.ggml_type, ssm_a_loc.data, 0, 1, h_v, ssm_a_raw);
            const ssm_a_untiled = try untileF32Slice(allocator, ssm_a_raw, 0, 1, 1, h_k, h_v);
            defer allocator.free(ssm_a_untiled);
            for (ssm_a_untiled) |*v| {
                v.* = @log(@max(@as(f32, 1e-20), -v.*));
            }
            var a_log_le = try allocator.alloc(u8, h_v * 4);
            defer allocator.free(a_log_le);
            for (ssm_a_untiled, 0..) |v, idx| {
                std.mem.writeInt(u32, a_log_le[idx * 4 ..][0..4], @bitCast(v), .little);
            }
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), a_log_le);

            const dt_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_dt.bias", .{l}));
            try checkDims1D(dt_loc.info, h_v);
            const dt_raw = try allocator.alloc(f32, h_v);
            defer allocator.free(dt_raw);
            try dequantTensorRangeToF32(dt_loc.info.ggml_type, dt_loc.data, 0, 1, h_v, dt_raw);
            const dt_untiled = try untileF32Slice(allocator, dt_raw, 0, 1, 1, h_k, h_v);
            defer allocator.free(dt_untiled);
            const dt_f16 = try f32SliceToF16Bytes(allocator, dt_untiled, false);
            defer allocator.free(dt_f16);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), dt_f16);

            // CRITICAL: GDN ssm_norm uses plain RMSNorm weight (NO +1/-1 shift).
            const gnorm_loc = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ssm_norm.weight", .{l}));
            try checkDims1D(gnorm_loc.info, d_v);
            const gnorm_f16 = try convertTensorToF16Bytes(allocator, gnorm_loc, 1, d_v, false);
            defer allocator.free(gnorm_f16);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}), gnorm_f16);
        } else {
            // QSA layer
            const ql = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_q.weight", .{l}));
            const kl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_k.weight", .{l}));
            const vl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_v.weight", .{l}));
            const ol = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_output.weight", .{l}));

            const qb = try buildSingleQuantBlobFromRaw(allocator, ql.info.ggml_type, ql.data, @intCast(2 * h_q * D), @intCast(H));
            defer allocator.free(qb);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.ggmlblob", .{l}), qb);
            const kb = try buildSingleQuantBlobFromRaw(allocator, kl.info.ggml_type, kl.data, @intCast(h_kv * D), @intCast(H));
            defer allocator.free(kb);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.ggmlblob", .{l}), kb);
            const vb = try buildSingleQuantBlobFromRaw(allocator, vl.info.ggml_type, vl.data, @intCast(h_kv * D), @intCast(H));
            defer allocator.free(vb);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.ggmlblob", .{l}), vb);
            const ob = try buildSingleQuantBlobFromRaw(allocator, ol.info.ggml_type, ol.data, @intCast(H), @intCast(h_q * D));
            defer allocator.free(ob);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.ggmlblob", .{l}), ob);

            const qn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_q_norm.weight", .{l}));
            const kn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_k_norm.weight", .{l}));
            try checkDims1D(qn.info, D);
            try checkDims1D(kn.info, D);
            const qn_b = try convertTensorToF16Bytes(allocator, qn, 1, D, true);
            defer allocator.free(qn_b);
            const kn_b = try convertTensorToF16Bytes(allocator, kn, 1, D, true);
            defer allocator.free(kn_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}), qn_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}), kn_b);

            const iq = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.indexer.q_proj.weight", .{l}));
            const ik = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.indexer.k_proj.weight", .{l}));
            try checkDims2D(iq.info, i_h * i_d, H);
            try checkDims2D(ik.info, i_d, H);
            const iqk_f32 = try allocator.alloc(f32, (i_h + 1) * i_d * H);
            defer allocator.free(iqk_f32);
            try dequantTensorRangeToF32(iq.info.ggml_type, iq.data, 0, i_h * i_d, H, iqk_f32[0 .. i_h * i_d * H]);
            try dequantTensorRangeToF32(ik.info.ggml_type, ik.data, 0, i_d, H, iqk_f32[i_h * i_d * H ..]);
            const iqk_b = try f32SliceToF16Bytes(allocator, iqk_f32, false);
            defer allocator.free(iqk_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}), iqk_b);

            const iqln = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.indexer.q_norm.weight", .{l}));
            const ikln = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.indexer.k_norm.weight", .{l}));
            try checkDims1D(iqln.info, i_d);
            try checkDims1D(ikln.info, i_d);
            const iqln_b = try convertTensorToF16Bytes(allocator, iqln, 1, i_d, true);
            defer allocator.free(iqln_b);
            const ikln_b = try convertTensorToF16Bytes(allocator, ikln, 1, i_d, true);
            defer allocator.free(ikln_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}), iqln_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}), ikln_b);
        }

        // MoE + shared expert
        const mg = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_inp.weight", .{l}));
        try checkDims2D(mg.info, n_exp, H);
        const mg_b = try convertTensorToF16Bytes(allocator, mg, n_exp, H, false);
        defer allocator.free(mg_b);
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}), mg_b);

        const shgw = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}));
        try checkDims1D(shgw.info, H);
        const shgw_b = try convertTensorToF16Bytes(allocator, shgw, 1, H, false);
        defer allocator.free(shgw_b);
        try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}), shgw_b);

        // Routed MoE w13 (.ggmlblob)
        {
            const gate_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_exps.weight", .{l}));
            const up_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.ffn_up_exps.weight", .{l}));
            const slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, n_exp);
            var built: usize = 0;
            defer {
                for (0..built) |bi| slices[bi].deinit(allocator);
                allocator.free(slices);
            }
            if (gate_exps.info.ggml_type == up_exps.info.ggml_type and ggml_quant.GgmlKind.fromGgufType(gate_exps.info.ggml_type) != null) {
                const kind = ggml_quant.GgmlKind.fromGgufType(gate_exps.info.ggml_type).?;
                const exp_bytes = inter * try kind.rowRawBytes(@intCast(H));
                for (0..n_exp) |e| {
                    const ga = gate_exps.data[e * exp_bytes ..][0..exp_bytes];
                    const ua = up_exps.data[e * exp_bytes ..][0..exp_bytes];
                    slices[e] = try ggml_quant.repackConcatRows(allocator, kind, ga, ua, @intCast(H));
                    built = e + 1;
                }
            } else {
                const tmp_f32 = try allocator.alloc(f32, 2 * inter * H);
                defer allocator.free(tmp_f32);
                for (0..n_exp) |e| {
                    try dequantTensorRangeToF32(gate_exps.info.ggml_type, gate_exps.data, e * inter, inter, H, tmp_f32[0 .. inter * H]);
                    try dequantTensorRangeToF32(up_exps.info.ggml_type, up_exps.data, e * inter, inter, H, tmp_f32[inter * H ..]);
                    const q8_raw = try quantizeTensorF32ToQ8_0(allocator, tmp_f32, 2 * inter, H);
                    defer allocator.free(q8_raw);
                    slices[e] = try ggml_quant.repack(allocator, .q8_0, q8_raw, @intCast(2 * inter), @intCast(H));
                    built = e + 1;
                }
            }
            const w13_blob = try ggml_quant.buildGgmlBlob(allocator, slices);
            defer allocator.free(w13_blob);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.ggmlblob", .{l}), w13_blob);
        }

        // Routed MoE w2 (.ggmlblob)
        {
            const down_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_down_exps.weight", .{l}));
            const slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, n_exp);
            var built: usize = 0;
            defer {
                for (0..built) |bi| slices[bi].deinit(allocator);
                allocator.free(slices);
            }
            if (ggml_quant.GgmlKind.fromGgufType(down_exps.info.ggml_type)) |kind| {
                const exp_bytes = H * try kind.rowRawBytes(@intCast(inter));
                for (0..n_exp) |e| {
                    const da = down_exps.data[e * exp_bytes ..][0..exp_bytes];
                    slices[e] = try ggml_quant.repack(allocator, kind, da, @intCast(H), @intCast(inter));
                    built = e + 1;
                }
            } else {
                const tmp_f32 = try allocator.alloc(f32, H * inter);
                defer allocator.free(tmp_f32);
                for (0..n_exp) |e| {
                    try dequantTensorRangeToF32(down_exps.info.ggml_type, down_exps.data, e * H, H, inter, tmp_f32);
                    const q8_raw = try quantizeTensorF32ToQ8_0(allocator, tmp_f32, H, inter);
                    defer allocator.free(q8_raw);
                    slices[e] = try ggml_quant.repack(allocator, .q8_0, q8_raw, @intCast(H), @intCast(inter));
                    built = e + 1;
                }
            }
            const w2_blob = try ggml_quant.buildGgmlBlob(allocator, slices);
            defer allocator.free(w2_blob);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.ggmlblob", .{l}), w2_blob);
        }

        // Shared expert projections (.ggmlblob)
        {
            const sh_gate = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_shexp.weight", .{l}));
            const sh_up = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_up_shexp.weight", .{l}));
            const sh_down = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_down_shexp.weight", .{l}));
            const sg_b = try buildSingleQuantBlobFromRaw(allocator, sh_gate.info.ggml_type, sh_gate.data, @intCast(sh_inter), @intCast(H));
            defer allocator.free(sg_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.ggmlblob", .{l}), sg_b);
            const su_b = try buildSingleQuantBlobFromRaw(allocator, sh_up.info.ggml_type, sh_up.data, @intCast(sh_inter), @intCast(H));
            defer allocator.free(su_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.ggmlblob", .{l}), su_b);
            const sd_b = try buildSingleQuantBlobFromRaw(allocator, sh_down.info.ggml_type, sh_down.data, @intCast(H), @intCast(sh_inter));
            defer allocator.free(sd_b);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.ggmlblob", .{l}), sd_b);
        }
    }

    // 3. Optional MTP block at blk.{num_layers} (emitted in exact QWEN4_MTP_TENSOR_MAP order, all .f16)
    if (has_mtp) {
        try writeMtpBlockEntries(allocator, &sw, gd, num_layers, H, HC, HCH, R_hc, h_q, h_kv, D, i_h, i_d, n_exp, inter, sh_inter);
    }

    try sw.writeNextEntry("meta.config_json", cfg_json_bytes);
    try sw.writeNextEntry("meta.source_id", src_id);
    try sw.writeNextEntry("meta.tokenizer_json", tok_json_bytes);

    const hdr = try sw.finish();
    finished = true;
    out.print("[PASS] pack_qwen4_gguf ({s}): entries={d} payload={d:.2} GiB sha256_ok=true\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    }) catch {};
    out.flush() catch {};
    return hdr;
}

fn writeMtpBlockEntries(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    gd: *const GgufDir,
    il: usize,
    H: usize,
    HC: usize,
    HCH: usize,
    R_hc: usize,
    h_q: usize,
    h_kv: usize,
    D: usize,
    i_h: usize,
    i_d: usize,
    n_exp: usize,
    inter: usize,
    sh_inter: usize,
) !void {
    var kbuf: [128]u8 = undefined;
    var kbuf2: [128]u8 = undefined;
    var kbuf3: [128]u8 = undefined;

    // 1. pre_fc_norm_embedding (-1.0) & pre_fc_norm_hidden (-1.0)
    {
        const en = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.enorm.weight", .{il}));
        try checkDims1D(en.info, H);
        const en_b = try convertTensorToF16Bytes(allocator, en, 1, H, true);
        defer allocator.free(en_b);
        try sw.writeNextEntry("mtp.pre_fc_norm_embedding", en_b);

        const hn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.hnorm.weight", .{il}));
        try checkDims1D(hn.info, HCH);
        const hn_b = try convertTensorToF16Bytes(allocator, hn, 1, HCH, true);
        defer allocator.free(hn_b);
        try sw.writeNextEntry("mtp.pre_fc_norm_hidden", hn_b);
    }

    // 2. fc_embedding & fc_hidden: split columns [0..H) and [H..2*H) of blk.{il}.nextn.eh_proj.weight (dims=[2*H, H])
    {
        const eh = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.eh_proj.weight", .{il}));
        try checkDims2D(eh.info, H, 2 * H);
        const row_f32 = try allocator.alloc(f32, 2 * H);
        defer allocator.free(row_f32);
        const fc_emb = try allocator.alloc(u8, H * H * 2);
        defer allocator.free(fc_emb);
        const fc_hid = try allocator.alloc(u8, H * H * 2);
        defer allocator.free(fc_hid);
        const stride = try rawRowByteStride(eh.info.ggml_type, 2 * H);
        for (0..H) |r| {
            try dequantTensorRowToF32(eh.info.ggml_type, eh.data[r * stride ..][0..stride], row_f32);
            for (0..H) |c| {
                const he: f16 = @floatCast(row_f32[c]);
                const hh: f16 = @floatCast(row_f32[H + c]);
                std.mem.writeInt(u16, fc_emb[(r * H + c) * 2 ..][0..2], @bitCast(he), .little);
                std.mem.writeInt(u16, fc_hid[(r * H + c) * 2 ..][0..2], @bitCast(hh), .little);
            }
        }
        try sw.writeNextEntry("mtp.fc_embedding", fc_emb);
        try sw.writeNextEntry("mtp.fc_hidden", fc_hid);
    }

    // 3. mtp.final_hc.{norm(-1.0), down, up}
    {
        const hcn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.hc_head_norm.weight", .{il}));
        if ((try tensorRowCount(hcn.info)) * (try tensorColCount(hcn.info)) != HCH) return error.ShapeMismatch;
        const hcn_b = try convertTensorToF16Bytes(allocator, hcn, 1, HCH, true);
        defer allocator.free(hcn_b);
        try sw.writeNextEntry("mtp.final_hc.norm", hcn_b);

        const hcd = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.hc_head_down.weight", .{il}));
        try checkDims2D(hcd.info, R_hc, HCH);
        const hcd_b = try convertTensorToF16Bytes(allocator, hcd, R_hc, HCH, false);
        defer allocator.free(hcd_b);
        try sw.writeNextEntry("mtp.final_hc.down", hcd_b);

        const hcu = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.nextn.hc_head_up.weight", .{il}));
        try checkDims2D(hcu.info, HCH, R_hc);
        const hcu_b = try convertTensorToF16Bytes(allocator, hcu, HCH, R_hc, false);
        defer allocator.free(hcu_b);
        try sw.writeNextEntry("mtp.final_hc.up", hcu_b);
    }

    // 4. mtp.L0.attn_hc & mtp.L0.mlp_hc
    inline for (.{
        .{ "hc_attn", "mtp.L0.attn_hc" },
        .{ "hc_ffn", "mtp.L0.mlp_hc" },
    }) |pair| {
        const gn = pair[0];
        const pn = pair[1];
        const hnorm = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.{s}_norm.weight", .{ il, gn }));
        if ((try tensorRowCount(hnorm.info)) * (try tensorColCount(hnorm.info)) != HCH) return error.ShapeMismatch;
        const hnorm_b = try convertTensorToF16Bytes(allocator, hnorm, 1, HCH, true);
        defer allocator.free(hnorm_b);
        try sw.writeNextEntry(pn ++ ".norm", hnorm_b);

        const di = try findTwoPartOrSplit(
            gd,
            try std.fmt.bufPrint(&kbuf, "blk.{d}.{s}_down_inject.weight", .{ il, gn }),
            try std.fmt.bufPrint(&kbuf2, "blk.{d}.{s}_down.weight", .{ il, gn }),
            try std.fmt.bufPrint(&kbuf3, "blk.{d}.{s}_inject.weight", .{ il, gn }),
            R_hc,
            HC,
            HCH,
        );
        const up = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.{s}_up.weight", .{ il, gn }));
        try checkDims2D(up.info, HCH, R_hc);
        const up_b = try convertTensorToF16Bytes(allocator, up, HCH, R_hc, false);
        defer allocator.free(up_b);
        if (di.merged) |m| {
            const d_b = try convertTensorSliceToF16Bytes(allocator, m, 0, R_hc, HCH, false);
            defer allocator.free(d_b);
            const i_b = try convertTensorSliceToF16Bytes(allocator, m, R_hc, HC, HCH, false);
            defer allocator.free(i_b);
            try sw.writeNextEntry(pn ++ ".down", d_b);
            try sw.writeNextEntry(pn ++ ".up", up_b);
            try sw.writeNextEntry(pn ++ ".inj", i_b);
        } else {
            const d_b = try convertTensorToF16Bytes(allocator, di.a.?, R_hc, HCH, false);
            defer allocator.free(d_b);
            const i_b = try convertTensorToF16Bytes(allocator, di.b.?, HC, HCH, false);
            defer allocator.free(i_b);
            try sw.writeNextEntry(pn ++ ".down", d_b);
            try sw.writeNextEntry(pn ++ ".up", up_b);
            try sw.writeNextEntry(pn ++ ".inj", i_b);
        }
    }

    // 5. mtp.L0.qsa (all .f16)
    {
        const ql = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_q.weight", .{il}));
        const kl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_k.weight", .{il}));
        const vl = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_v.weight", .{il}));
        const ol = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_output.weight", .{il}));
        try checkDims2D(ql.info, 2 * h_q * D, H);
        try checkDims2D(kl.info, h_kv * D, H);
        try checkDims2D(vl.info, h_kv * D, H);
        try checkDims2D(ol.info, H, h_q * D);

        const qb = try convertTensorToF16Bytes(allocator, ql, 2 * h_q * D, H, false);
        defer allocator.free(qb);
        try sw.writeNextEntry("mtp.L0.qsa.q", qb);
        const kb = try convertTensorToF16Bytes(allocator, kl, h_kv * D, H, false);
        defer allocator.free(kb);
        try sw.writeNextEntry("mtp.L0.qsa.k", kb);
        const vb = try convertTensorToF16Bytes(allocator, vl, h_kv * D, H, false);
        defer allocator.free(vb);
        try sw.writeNextEntry("mtp.L0.qsa.v", vb);
        const ob = try convertTensorToF16Bytes(allocator, ol, H, h_q * D, false);
        defer allocator.free(ob);
        try sw.writeNextEntry("mtp.L0.qsa.o", ob);

        const qn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_q_norm.weight", .{il}));
        const kn = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.attn_k_norm.weight", .{il}));
        try checkDims1D(qn.info, D);
        try checkDims1D(kn.info, D);
        const qnb = try convertTensorToF16Bytes(allocator, qn, 1, D, true);
        defer allocator.free(qnb);
        const knb = try convertTensorToF16Bytes(allocator, kn, 1, D, true);
        defer allocator.free(knb);
        try sw.writeNextEntry("mtp.L0.qsa.q_norm", qnb);
        try sw.writeNextEntry("mtp.L0.qsa.k_norm", knb);

        const iq = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.indexer.q_proj.weight", .{il}));
        const ik = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.indexer.k_proj.weight", .{il}));
        try checkDims2D(iq.info, i_h * i_d, H);
        try checkDims2D(ik.info, i_d, H);
        const iqk_f32 = try allocator.alloc(f32, (i_h + 1) * i_d * H);
        defer allocator.free(iqk_f32);
        try dequantTensorRangeToF32(iq.info.ggml_type, iq.data, 0, i_h * i_d, H, iqk_f32[0 .. i_h * i_d * H]);
        try dequantTensorRangeToF32(ik.info.ggml_type, ik.data, 0, i_d, H, iqk_f32[i_h * i_d * H ..]);
        const iqk_b = try f32SliceToF16Bytes(allocator, iqk_f32, false);
        defer allocator.free(iqk_b);
        try sw.writeNextEntry("mtp.L0.qsa.idx_qk", iqk_b);

        const iqln = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.indexer.q_norm.weight", .{il}));
        const ikln = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.indexer.k_norm.weight", .{il}));
        try checkDims1D(iqln.info, i_d);
        try checkDims1D(ikln.info, i_d);
        const iql_b = try convertTensorToF16Bytes(allocator, iqln, 1, i_d, true);
        defer allocator.free(iql_b);
        const ikl_b = try convertTensorToF16Bytes(allocator, ikln, 1, i_d, true);
        defer allocator.free(ikl_b);
        try sw.writeNextEntry("mtp.L0.qsa.idx_q_ln", iql_b);
        try sw.writeNextEntry("mtp.L0.qsa.idx_k_ln", ikl_b);
    }

    // 6. mtp.L0.moe (all .f16, streaming w13 and w2 per expert so scratch stays small)
    {
        const mg = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_inp.weight", .{il}));
        try checkDims2D(mg.info, n_exp, H);
        const mg_b = try convertTensorToF16Bytes(allocator, mg, n_exp, H, false);
        defer allocator.free(mg_b);
        try sw.writeNextEntry("mtp.L0.moe.gate", mg_b);

        const shgw = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_inp_shexp.weight", .{il}));
        try checkDims1D(shgw.info, H);
        const shgw_b = try convertTensorToF16Bytes(allocator, shgw, 1, H, false);
        defer allocator.free(shgw_b);
        try sw.writeNextEntry("mtp.L0.moe.sh_gate_w", shgw_b);

        const shg = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_shexp.weight", .{il}));
        const shu = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_up_shexp.weight", .{il}));
        const shd = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_down_shexp.weight", .{il}));
        try checkDims2D(shg.info, sh_inter, H);
        try checkDims2D(shu.info, sh_inter, H);
        try checkDims2D(shd.info, H, sh_inter);
        const shg_b = try convertTensorToF16Bytes(allocator, shg, sh_inter, H, false);
        defer allocator.free(shg_b);
        try sw.writeNextEntry("mtp.L0.moe.sh_gate", shg_b);
        const shu_b = try convertTensorToF16Bytes(allocator, shu, sh_inter, H, false);
        defer allocator.free(shu_b);
        try sw.writeNextEntry("mtp.L0.moe.sh_up", shu_b);
        const shd_b = try convertTensorToF16Bytes(allocator, shd, H, sh_inter, false);
        defer allocator.free(shd_b);
        try sw.writeNextEntry("mtp.L0.moe.sh_down", shd_b);

        const gate_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_gate_exps.weight", .{il}));
        const up_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf2, "blk.{d}.ffn_up_exps.weight", .{il}));
        try checkDims3D(gate_exps.info, n_exp, inter, H);
        try checkDims3D(up_exps.info, n_exp, inter, H);
        const w13_bytes: u64 = @as(u64, n_exp) * @as(u64, 2 * inter) * @as(u64, H) * 2;
        try streamEntryBegin(sw, "mtp.L0.moe.w13", w13_bytes);
        const exp_w13_f32 = try allocator.alloc(f32, 2 * inter * H);
        defer allocator.free(exp_w13_f32);
        for (0..n_exp) |e| {
            try dequantTensorRangeToF32(gate_exps.info.ggml_type, gate_exps.data, e * inter, inter, H, exp_w13_f32[0 .. inter * H]);
            try dequantTensorRangeToF32(up_exps.info.ggml_type, up_exps.data, e * inter, inter, H, exp_w13_f32[inter * H ..]);
            const f16_e = try f32SliceToF16Bytes(allocator, exp_w13_f32, false);
            defer allocator.free(f16_e);
            try streamEntryChunk(sw, f16_e);
        }
        streamEntryFinish(sw, w13_bytes);

        const down_exps = try gd.getTensorReq(try std.fmt.bufPrint(&kbuf, "blk.{d}.ffn_down_exps.weight", .{il}));
        try checkDims3D(down_exps.info, n_exp, H, inter);
        const w2_bytes: u64 = @as(u64, n_exp) * @as(u64, H) * @as(u64, inter) * 2;
        try streamEntryBegin(sw, "mtp.L0.moe.w2", w2_bytes);
        const exp_w2_f32 = try allocator.alloc(f32, H * inter);
        defer allocator.free(exp_w2_f32);
        for (0..n_exp) |e| {
            try dequantTensorRangeToF32(down_exps.info.ggml_type, down_exps.data, e * H, H, inter, exp_w2_f32);
            const f16_e = try f32SliceToF16Bytes(allocator, exp_w2_f32, false);
            defer allocator.free(f16_e);
            try streamEntryChunk(sw, f16_e);
        }
        streamEntryFinish(sw, w2_bytes);
    }
}

fn fillDeterministicF16(buf: []u8, seed_base: f32, add_one: bool) void {
    const n = buf.len / 2;
    for (0..n) |i| {
        const fi: f32 = @floatFromInt(i % 29);
        const val = seed_base + (fi - 14.0) * 0.03125 + (if (add_one) @as(f32, 1.0) else @as(f32, 0.0));
        const h: f16 = @floatCast(val);
        std.mem.writeInt(u16, buf[i * 2 ..][0..2], @bitCast(h), .little);
    }
}

const TestKvSpec = struct {
    key: []const u8,
    value: union(enum) {
        u32_v: u32,
        f32_v: f32,
        str_v: []const u8,
        arr_u32: []const u32,
        arr_u64: []const u64,
        arr_bool: []const bool,
        arr_str: []const []const u8,
    },
};

fn testAppendInt(comptime T: type, list: *std.ArrayList(u8), allocator: std.mem.Allocator, val: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, val, .little);
    try list.appendSlice(allocator, &buf);
}

fn testAppendStr(list: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try testAppendInt(u64, list, allocator, s.len);
    try list.appendSlice(allocator, s);
}

fn buildTestGgufEx(
    allocator: std.mem.Allocator,
    alignment: u64,
    kvs: []const TestKvSpec,
    tensors: []const gguf.SyntheticTensorSpec,
) ![]u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, &gguf.GGUF_MAGIC);
    try testAppendInt(u32, &buf, allocator, 3);
    try testAppendInt(u64, &buf, allocator, tensors.len);
    const has_align = alignment != gguf.DEFAULT_ALIGNMENT;
    try testAppendInt(u64, &buf, allocator, kvs.len + @intFromBool(has_align));

    if (has_align) {
        try testAppendStr(&buf, allocator, "general.alignment");
        try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.u32_t));
        try testAppendInt(u32, &buf, allocator, @intCast(alignment));
    }
    for (kvs) |kv| {
        try testAppendStr(&buf, allocator, kv.key);
        switch (kv.value) {
            .u32_v => |v| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.u32_t));
                try testAppendInt(u32, &buf, allocator, v);
            },
            .f32_v => |v| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.f32_t));
                try testAppendInt(u32, &buf, allocator, @bitCast(v));
            },
            .str_v => |s| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.string_t));
                try testAppendStr(&buf, allocator, s);
            },
            .arr_u32 => |arr| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.array_t));
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.u32_t));
                try testAppendInt(u64, &buf, allocator, arr.len);
                for (arr) |x| try testAppendInt(u32, &buf, allocator, x);
            },
            .arr_u64 => |arr| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.array_t));
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.u64_t));
                try testAppendInt(u64, &buf, allocator, arr.len);
                for (arr) |x| try testAppendInt(u64, &buf, allocator, x);
            },
            .arr_bool => |arr| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.array_t));
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.bool_t));
                try testAppendInt(u64, &buf, allocator, arr.len);
                for (arr) |x| try testAppendInt(u8, &buf, allocator, @intFromBool(x));
            },
            .arr_str => |arr| {
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.array_t));
                try testAppendInt(u32, &buf, allocator, @intFromEnum(gguf.GgufValueType.string_t));
                try testAppendInt(u64, &buf, allocator, arr.len);
                for (arr) |s| try testAppendStr(&buf, allocator, s);
            },
        }
    }

    var offsets = try allocator.alloc(u64, tensors.len);
    defer allocator.free(offsets);
    var cur_off: u64 = 0;
    for (tensors, 0..) |t, i| {
        const mask = alignment - 1;
        cur_off = (cur_off + mask) & ~mask;
        offsets[i] = cur_off;
        cur_off += t.data.len;
    }
    for (tensors, 0..) |t, i| {
        try testAppendStr(&buf, allocator, t.name);
        try testAppendInt(u32, &buf, allocator, @intCast(t.dims.len));
        for (t.dims) |d| try testAppendInt(u64, &buf, allocator, d);
        try testAppendInt(u32, &buf, allocator, @intFromEnum(t.ggml_type));
        try testAppendInt(u64, &buf, allocator, offsets[i]);
    }
    if (tensors.len > 0) {
        const mask: usize = @intCast(alignment - 1);
        const data_start = (buf.items.len + mask) & ~mask;
        try buf.appendNTimes(allocator, 0, data_start - buf.items.len);
        for (tensors, 0..) |t, i| {
            const want = data_start + @as(usize, @intCast(offsets[i]));
            if (want > buf.items.len) try buf.appendNTimes(allocator, 0, want - buf.items.len);
            try buf.appendSlice(allocator, t.data);
        }
    }
    return buf.toOwnedSlice(allocator);
}

fn buildSyntheticQwen4GgufTestShards(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
) !void {
    const H: usize = 64;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const R_hc: usize = 16;
    const vocab_size: usize = 32;
    const num_layers: usize = 2; // L0 = GDN+PLE, L1 = QSA; L2 = MTP
    const block_count: usize = 3;
    const n_exp: usize = 2;
    const inter: usize = 64;
    const sh_inter: usize = 64;
    const h_k: usize = 2;
    const d_k: usize = 32;
    const h_v: usize = 4;
    const d_v: usize = 32;
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v; // 64 + 128 = 192
    const vdim: usize = h_v * d_v; // 128
    const conv_k: usize = 4;
    const h_q: usize = 2;
    const h_kv: usize = 1;
    const D: usize = 32;
    const i_h: usize = 2;
    const i_d: usize = 16;
    const ple_ng_size: usize = 3;
    const ple_hpn: usize = 2;
    const ple_row_dim: usize = 32;
    const ple_dim: usize = ple_row_dim * (ple_ng_size - 1) * ple_hpn;
    const ple_total_rows: usize = 512; // 128 shards * 4 rows

    var kvs1 = [_]TestKvSpec{
        .{ .key = "general.architecture", .value = .{ .str_v = "qwen4exp" } },
        .{ .key = "qwen4exp.block_count", .value = .{ .u32_v = block_count } },
        .{ .key = "qwen4exp.nextn_predict_layers", .value = .{ .u32_v = 1 } },
        .{ .key = "qwen4exp.embedding_length", .value = .{ .u32_v = H } },
        .{ .key = "qwen4exp.vocab_size", .value = .{ .u32_v = vocab_size } },
        .{ .key = "qwen4exp.context_length", .value = .{ .u32_v = 4096 } },
        .{ .key = "qwen4exp.attention.head_count", .value = .{ .u32_v = h_q } },
        .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .u32_v = h_kv } },
        .{ .key = "qwen4exp.attention.key_length", .value = .{ .u32_v = D } },
        .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .f32_v = 1e-6 } },
        .{ .key = "qwen4exp.expert_count", .value = .{ .u32_v = n_exp } },
        .{ .key = "qwen4exp.expert_used_count", .value = .{ .u32_v = 1 } },
        .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .u32_v = inter } },
        .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .u32_v = sh_inter } },
        .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .u32_v = HC } },
        .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .u32_v = R_hc } },
        .{ .key = "qwen4exp.full_attention_interval", .value = .{ .u32_v = 2 } },
        .{ .key = "qwen4exp.attention.recurrent_layers", .value = .{ .arr_bool = &.{ true, false, false } } },
        .{ .key = "qwen4exp.attention.compress_ratios", .value = .{ .arr_u32 = &.{ 0, 4, 4 } } },
        .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .u32_v = i_h } },
        .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .u32_v = i_d } },
        .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .u32_v = 16 } },
        .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .u32_v = conv_k } },
        .{ .key = "qwen4exp.ssm.state_size", .value = .{ .u32_v = d_v } },
        .{ .key = "qwen4exp.ssm.group_count", .value = .{ .u32_v = h_k } },
        .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .u32_v = h_v } },
        .{ .key = "qwen4exp.rope.freq_base", .value = .{ .f32_v = 1_000_000.0 } },
        .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .u32_v = 16 } },
        .{ .key = "qwen4exp.rope.dimension_sections", .value = .{ .arr_u32 = &.{ 4, 2, 2, 0 } } },
        .{ .key = "qwen4exp.ple.layers", .value = .{ .arr_u32 = &.{0} } },
        .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .u32_v = ple_row_dim } },
        .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .u32_v = ple_ng_size } },
        .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .u32_v = ple_hpn } },
        .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .u32_v = 4 } },
        .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .u32_v = 1 } },
        .{ .key = "qwen4exp.ple.layer_multipliers", .value = .{ .arr_u64 = &.{ 101, 203, 307 } } },
        .{ .key = "qwen4exp.ple.head_offsets", .value = .{ .arr_u64 = &.{ 0, 127, 254, 381 } } },
        .{ .key = "qwen4exp.ple.head_vocab_sizes", .value = .{ .arr_u64 = &.{ 127, 127, 127, 131 } } },
        .{ .key = "tokenizer.ggml.pre", .value = .{ .str_v = "qwen4" } },
        .{ .key = "tokenizer.ggml.bos_token_id", .value = .{ .u32_v = 0 } },
        .{ .key = "tokenizer.ggml.eos_token_id", .value = .{ .u32_v = 1 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .arr_str = &.{
            "<|bos|>", "<|endoftext|>", "h", "e", "l", "o", "w", "r", "d", " ",
            "he", "ll", "lo", "wo", "rl", "ld", "hello", "world", "t0", "t1",
            "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "ta", "tb", "tc", "td",
        } } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .arr_u32 = &.{
            3, 3, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        } } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .arr_str = &.{ "h e", "l l", "l o", "w o", "r l" } } },
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var s1_tensors = std.ArrayList(gguf.SyntheticTensorSpec).empty;
    var s2_tensors = std.ArrayList(gguf.SyntheticTensorSpec).empty;

    const addF16 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(gguf.SyntheticTensorSpec), name: []const u8, dims: []const u64, seed: f32, add_one: bool) !void {
            var cnt: usize = 1;
            for (dims) |d| cnt *= @intCast(d);
            const bytes = try al.alloc(u8, cnt * 2);
            fillDeterministicF16(bytes, seed, add_one);
            try list.append(al, .{ .name = name, .dims = try al.dupe(u64, dims), .ggml_type = .f16, .data = bytes });
        }
    }.go;

    const addQ8 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(gguf.SyntheticTensorSpec), name: []const u8, dims: []const u64, seed: f32) !void {
            const cols: usize = @intCast(dims[0]);
            var rows: usize = 1;
            for (dims[1..]) |d| rows *= @intCast(d);
            const f32_vals = try al.alloc(f32, rows * cols);
            for (0..rows * cols) |i| f32_vals[i] = seed + @as(f32, @floatFromInt(i % 17)) * 0.05;
            const q8 = try quantizeTensorF32ToQ8_0(al, f32_vals, rows, cols);
            try list.append(al, .{ .name = name, .dims = try al.dupe(u64, dims), .ggml_type = .q8_0, .data = q8 });
        }
    }.go;

    try addQ8(aa, &s1_tensors, "token_embd.weight", &.{ H, vocab_size }, 0.25);
    try addF16(aa, &s1_tensors, "output_hc_norm.weight", &.{HCH}, 0.5, true);
    try addF16(aa, &s1_tensors, "output_hc_down.weight", &.{ HCH, R_hc }, 0.1, false);
    try addF16(aa, &s1_tensors, "output_hc_up.weight", &.{ R_hc, HCH }, -0.1, false);
    try addQ8(aa, &s1_tensors, "output.weight", &.{ H, vocab_size }, -0.2);

    // Layer 0 (PLE + GDN + MoE)
    try addF16(aa, &s1_tensors, "blk.0.ple_key.weight", &.{ ple_dim, HCH }, 0.1, false);
    try addF16(aa, &s1_tensors, "blk.0.ple_value.weight", &.{ ple_dim, H }, 0.2, false);
    try addF16(aa, &s1_tensors, "blk.0.ple_norm_key.weight", &.{HCH}, 0.3, true);
    try addF16(aa, &s1_tensors, "blk.0.ple_norm_query.weight", &.{HCH}, 0.4, true);
    try addF16(aa, &s1_tensors, "blk.0.ple_norm_conv.weight", &.{HCH}, 0.5, true);
    try addF16(aa, &s1_tensors, "blk.0.ple_conv1d.weight", &.{ 4, 1, HCH }, 0.05, false);

    // GDN with known tiled marker on V head 1 (tiled index 1 = grouped hk=1, sub=0; grouped index 1 = tiled index 2)
    try addQ8(aa, &s1_tensors, "blk.0.attn_qkv_gate.weight", &.{ H, c_gdn + vdim }, 0.12);
    try addQ8(aa, &s1_tensors, "blk.0.ssm_out.weight", &.{ vdim, H }, 0.18);
    try addF16(aa, &s1_tensors, "blk.0.ssm_beta_alpha.weight", &.{ H, 2 * h_v }, 0.08, false);
    try addF16(aa, &s1_tensors, "blk.0.ssm_conv1d.weight", &.{ conv_k, c_gdn }, 0.04, false);
    {
        const sa = try aa.alloc(u8, h_v * 4);
        // Set tiled ssm_a = [-1.0, -2.0, -4.0, -8.0] -> untiled grouped order is [-1.0, -4.0, -2.0, -8.0]
        const neg_exps = [_]f32{ -1.0, -2.0, -4.0, -8.0 };
        for (neg_exps, 0..) |nv, i| std.mem.writeInt(u32, sa[i * 4 ..][0..4], @bitCast(nv), .little);
        try s1_tensors.append(aa, .{ .name = "blk.0.ssm_a", .dims = try aa.dupe(u64, &.{h_v}), .ggml_type = .f32, .data = sa });
    }
    try addF16(aa, &s1_tensors, "blk.0.ssm_dt.bias", &.{h_v}, 0.02, false);
    try addF16(aa, &s1_tensors, "blk.0.ssm_norm.weight", &.{d_v}, 0.75, false); // NO +1 shift!

    // Put PLE table in shard 2!
    try addQ8(aa, &s2_tensors, "per_layer_token_embd.weight", &.{ ple_row_dim, ple_total_rows }, 0.35);

    // HC + MoE for L0 and L1
    for (0..num_layers) |l| {
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_attn_norm.weight", .{l}), &.{HCH}, 0.25, true);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_attn_down_inject.weight", .{l}), &.{ HCH, R_hc + HC }, 0.1, false);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_attn_up.weight", .{l}), &.{ R_hc, HCH }, -0.1, false);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_ffn_norm.weight", .{l}), &.{HCH}, 0.25, true);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_ffn_down_inject.weight", .{l}), &.{ HCH, R_hc + HC }, 0.15, false);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.hc_ffn_up.weight", .{l}), &.{ R_hc, HCH }, -0.15, false);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_gate_inp.weight", .{l}), &.{ H, n_exp }, 0.05, false);
        try addF16(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), &.{H}, 0.07, false);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_gate_exps.weight", .{l}), &.{ H, inter, n_exp }, 0.11);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_up_exps.weight", .{l}), &.{ H, inter, n_exp }, 0.13);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_down_exps.weight", .{l}), &.{ inter, H, n_exp }, -0.09);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_gate_shexp.weight", .{l}), &.{ H, sh_inter }, 0.06);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_up_shexp.weight", .{l}), &.{ H, sh_inter }, 0.08);
        try addQ8(aa, &s1_tensors, try std.fmt.allocPrint(aa, "blk.{d}.ffn_down_shexp.weight", .{l}), &.{ sh_inter, H }, -0.05);
    }

    // Layer 1 (QSA)
    try addQ8(aa, &s1_tensors, "blk.1.attn_q.weight", &.{ H, 2 * h_q * D }, 0.2);
    try addQ8(aa, &s1_tensors, "blk.1.attn_k.weight", &.{ H, h_kv * D }, 0.21);
    try addQ8(aa, &s1_tensors, "blk.1.attn_v.weight", &.{ H, h_kv * D }, 0.22);
    try addQ8(aa, &s1_tensors, "blk.1.attn_output.weight", &.{ h_q * D, H }, -0.15);
    try addF16(aa, &s1_tensors, "blk.1.attn_q_norm.weight", &.{D}, 0.5, true);
    try addF16(aa, &s1_tensors, "blk.1.attn_k_norm.weight", &.{D}, 0.6, true);
    try addF16(aa, &s1_tensors, "blk.1.indexer.q_proj.weight", &.{ H, i_h * i_d }, 0.1, false);
    try addF16(aa, &s1_tensors, "blk.1.indexer.k_proj.weight", &.{ H, i_d }, 0.2, false);
    try addF16(aa, &s1_tensors, "blk.1.indexer.q_norm.weight", &.{i_d}, 0.25, true);
    try addF16(aa, &s1_tensors, "blk.1.indexer.k_norm.weight", &.{i_d}, 0.35, true);

    // Block 2 (MTP) in shard 2
    try addF16(aa, &s2_tensors, "blk.2.nextn.enorm.weight", &.{H}, 0.4, true);
    try addF16(aa, &s2_tensors, "blk.2.nextn.hnorm.weight", &.{HCH}, 0.5, true);
    try addQ8(aa, &s2_tensors, "blk.2.nextn.eh_proj.weight", &.{ 2 * H, H }, 0.1);
    try addF16(aa, &s2_tensors, "blk.2.nextn.hc_head_norm.weight", &.{HCH}, 0.6, true);
    try addF16(aa, &s2_tensors, "blk.2.nextn.hc_head_down.weight", &.{ HCH, R_hc }, 0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.nextn.hc_head_up.weight", &.{ R_hc, HCH }, -0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.hc_attn_norm.weight", &.{HCH}, 0.2, true);
    try addF16(aa, &s2_tensors, "blk.2.hc_attn_down_inject.weight", &.{ HCH, R_hc + HC }, 0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.hc_attn_up.weight", &.{ R_hc, HCH }, -0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.hc_ffn_norm.weight", &.{HCH}, 0.3, true);
    try addF16(aa, &s2_tensors, "blk.2.hc_ffn_down_inject.weight", &.{ HCH, R_hc + HC }, 0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.hc_ffn_up.weight", &.{ R_hc, HCH }, -0.1, false);
    try addQ8(aa, &s2_tensors, "blk.2.attn_q.weight", &.{ H, 2 * h_q * D }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.attn_k.weight", &.{ H, h_kv * D }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.attn_v.weight", &.{ H, h_kv * D }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.attn_output.weight", &.{ h_q * D, H }, 0.1);
    try addF16(aa, &s2_tensors, "blk.2.attn_q_norm.weight", &.{D}, 0.5, true);
    try addF16(aa, &s2_tensors, "blk.2.attn_k_norm.weight", &.{D}, 0.5, true);
    try addF16(aa, &s2_tensors, "blk.2.indexer.q_proj.weight", &.{ H, i_h * i_d }, 0.1, false);
    try addF16(aa, &s2_tensors, "blk.2.indexer.k_proj.weight", &.{ H, i_d }, 0.2, false);
    try addF16(aa, &s2_tensors, "blk.2.indexer.q_norm.weight", &.{i_d}, 0.2, true);
    try addF16(aa, &s2_tensors, "blk.2.indexer.k_norm.weight", &.{i_d}, 0.2, true);
    try addF16(aa, &s2_tensors, "blk.2.ffn_gate_inp.weight", &.{ H, n_exp }, 0.05, false);
    try addF16(aa, &s2_tensors, "blk.2.ffn_gate_inp_shexp.weight", &.{H}, 0.05, false);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_gate_shexp.weight", &.{ H, sh_inter }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_up_shexp.weight", &.{ H, sh_inter }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_down_shexp.weight", &.{ sh_inter, H }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_gate_exps.weight", &.{ H, inter, n_exp }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_up_exps.weight", &.{ H, inter, n_exp }, 0.1);
    try addQ8(aa, &s2_tensors, "blk.2.ffn_down_exps.weight", &.{ inter, H, n_exp }, 0.1);

    const b1 = try buildTestGgufEx(allocator, gguf.DEFAULT_ALIGNMENT, &kvs1, s1_tensors.items);
    defer allocator.free(b1);
    const kvs2 = [_]TestKvSpec{
        .{ .key = "general.architecture", .value = .{ .str_v = "qwen4exp" } },
    };
    const b2 = try buildTestGgufEx(allocator, gguf.DEFAULT_ALIGNMENT, &kvs2, s2_tensors.items);
    defer allocator.free(b2);

    const p1 = try std.fmt.allocPrint(allocator, "{s}/model-00001-of-00002.gguf", .{dir_path});
    defer allocator.free(p1);
    const p2 = try std.fmt.allocPrint(allocator, "{s}/model-00002-of-00002.gguf", .{dir_path});
    defer allocator.free(p2);
    try writeAtomicFile(allocator, p1, b1);
    try writeAtomicFile(allocator, p2, b2);
}

test "synthesizeConfigJson and synthesizeTokenizerJson work via parseSlice" {
    const kvs = [_]TestKvSpec{
        .{ .key = "general.architecture", .value = .{ .str_v = "qwen4exp" } },
        .{ .key = "qwen4exp.block_count", .value = .{ .u32_v = 5 } },
        .{ .key = "qwen4exp.nextn_predict_layers", .value = .{ .u32_v = 1 } },
        .{ .key = "qwen4exp.embedding_length", .value = .{ .u32_v = 2048 } },
        .{ .key = "qwen4exp.vocab_size", .value = .{ .u32_v = 8 } },
        .{ .key = "qwen4exp.attention.head_count", .value = .{ .u32_v = 16 } },
        .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .u32_v = 2 } },
        .{ .key = "qwen4exp.attention.key_length", .value = .{ .u32_v = 256 } },
        .{ .key = "qwen4exp.expert_count", .value = .{ .u32_v = 256 } },
        .{ .key = "qwen4exp.expert_used_count", .value = .{ .u32_v = 8 } },
        .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .u32_v = 512 } },
        .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .u32_v = 512 } },
        .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .u32_v = 4 } },
        .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .u32_v = 256 } },
        .{ .key = "qwen4exp.ssm.group_count", .value = .{ .u32_v = 16 } },
        .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .u32_v = 32 } },
        .{ .key = "qwen4exp.ple.layers", .value = .{ .arr_u32 = &.{1} } },
        .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .u32_v = 128 } },
        .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .u32_v = 5 } },
        .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .u32_v = 4 } },
        .{ .key = "qwen4exp.attention.recurrent_layers", .value = .{ .arr_bool = &.{ true, true, true, false, false } } },
        .{ .key = "tokenizer.ggml.pre", .value = .{ .str_v = "qwen4" } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .arr_str = &.{ "<|endoftext|>", "h", "e", "l", "o", "he", "ll", "hello" } } },
        .{ .key = "tokenizer.ggml.token_type", .value = .{ .arr_u32 = &.{ 3, 1, 1, 1, 1, 1, 1, 1 } } },
        .{ .key = "tokenizer.ggml.merges", .value = .{ .arr_str = &.{ "h e", "l l" } } },
    };
    const raw = try buildTestGgufEx(std.testing.allocator, gguf.DEFAULT_ALIGNMENT, &kvs, &.{});
    defer std.testing.allocator.free(raw);

    var gf = try gguf.GgufFile.parseSlice(std.testing.allocator, raw);
    defer gf.deinit();

    var path_owned = try std.testing.allocator.dupe(u8, "mem.gguf");
    var gd = GgufDir{
        .allocator = std.testing.allocator,
        .shard_paths = (&path_owned)[0..1],
        .shards = (&gf)[0..1],
    };
    defer std.testing.allocator.free(path_owned);

    const cfg_bytes = try synthesizeConfigJson(std.testing.allocator, &gd);
    defer std.testing.allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(std.testing.allocator, cfg_bytes);

    try std.testing.expectEqual(model_config.ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(model_config.QuantFormat.ggml, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 4), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 1), mc.mtp_num_hidden_layers);
    try std.testing.expect(mc.isPleLayer(1));
    try std.testing.expect(!mc.isPleLayer(0));
    try std.testing.expectEqual(@as(u32, 2048), mc.ple_embed_dim);

    const tok_bytes = try synthesizeTokenizerJson(std.testing.allocator, &gd);
    defer std.testing.allocator.free(tok_bytes);
    var tok = try tokenizer.BpeTokenizer.loadFromSlice(std.testing.allocator, tok_bytes);
    defer tok.deinit();
    const ids = try tok.encode(std.testing.allocator, "hello", false);
    defer std.testing.allocator.free(ids);
    try std.testing.expect(ids.len >= 1);
}

fn cleanupTestTmpDir(allocator: std.mem.Allocator, dir_path: []const u8) void {
    const names = [_][]const u8{
        "model-00001-of-00002.gguf",
        "model-00002-of-00002.gguf",
        "model.hix2pack",
        "model.hix2pack.lock",
        "model.tokenizer.json",
        "tokenizer.json",
    };
    for (names) |nm| {
        const p_z = std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, nm }, 0) catch continue;
        _ = linux.unlink(p_z.ptr);
        allocator.free(p_z);
    }
    const dir_z = allocator.allocSentinel(u8, dir_path.len, 0) catch return;
    @memcpy(dir_z, dir_path);
    _ = linux.rmdir(dir_z.ptr);
    allocator.free(dir_z);
}

test "packQwen4GgufCheckpointAtomicOpts packs multi-shard GGUF and verifies stream/values" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const tmp_dir = try util.common.createPrivateTmpDir(std.testing.allocator, "/tmp/hix2_qwen4_gguf_pack_test");
    defer {
        cleanupTestTmpDir(std.testing.allocator, tmp_dir);
        std.testing.allocator.free(tmp_dir);
    }

    try buildSyntheticQwen4GgufTestShards(std.testing.allocator, tmp_dir);
    const pack_path = try std.fmt.allocPrint(std.testing.allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer std.testing.allocator.free(pack_path);

    var sink: [4096]u8 = undefined;
    var fw = std.Io.Writer.fixed(&sink);
    const hdr = try packQwen4GgufCheckpointAtomicOpts(std.testing.allocator, tmp_dir, pack_path, false, &fw);

    const want_flags = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE;
    try std.testing.expectEqual(want_flags, hdr.meta.flags);
    try std.testing.expectEqual(@as(u32, 2), hdr.meta.num_layers);

    var stream = try hix2pack.Hix2PackStream.open(std.testing.allocator, pack_path, false, false);
    defer stream.deinit();

    // Verify meta.config_json and meta.tokenizer_json
    const cfg_bytes = (try stream.readEntryOptAlloc(std.testing.allocator, "meta.config_json")).?;
    defer std.testing.allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(std.testing.allocator, cfg_bytes);
    try std.testing.expectEqual(model_config.QuantFormat.ggml, mc.quant_format);
    try std.testing.expect(mc.isPleLayer(0));
    try std.testing.expect(!mc.isPleLayer(1));

    const tok_bytes = (try stream.readEntryOptAlloc(std.testing.allocator, "meta.tokenizer_json")).?;
    defer std.testing.allocator.free(tok_bytes);
    var tok = try tokenizer.BpeTokenizer.loadFromSlice(std.testing.allocator, tok_bytes);
    defer tok.deinit();

    // Verify GGMLBLB1 blob magic on quantized projections
    const qkv_blob = (try stream.readEntryOptAlloc(std.testing.allocator, "L0.gdn.qkv.ggmlblob")).?;
    defer std.testing.allocator.free(qkv_blob);
    try std.testing.expectEqual(@as(u32, 1), try ggml_quant.parseGgmlBlobNumDescs(qkv_blob));

    const w13_blob = (try stream.readEntryOptAlloc(std.testing.allocator, "L0.moe.w13.ggmlblob")).?;
    defer std.testing.allocator.free(w13_blob);
    try std.testing.expectEqual(@as(u32, 2), try ggml_quant.parseGgmlBlobNumDescs(w13_blob));

    // Verify GDN a_log untiled & converted: tiled [-1, -2, -4, -8] -> grouped [-1, -4, -2, -8] -> ln(-v) = [0, ln4, ln2, ln8]
    const alog_bytes = (try stream.readEntryOptAlloc(std.testing.allocator, "L0.gdn.a_log")).?;
    defer std.testing.allocator.free(alog_bytes);
    const alog_vals: [4]f32 = .{
        @bitCast(std.mem.readInt(u32, alog_bytes[0..4], .little)),
        @bitCast(std.mem.readInt(u32, alog_bytes[4..8], .little)),
        @bitCast(std.mem.readInt(u32, alog_bytes[8..12], .little)),
        @bitCast(std.mem.readInt(u32, alog_bytes[12..16], .little)),
    };
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), alog_vals[0], 1e-5);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), alog_vals[1], 1e-5);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 2.0)), alog_vals[2], 1e-5);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 8.0)), alog_vals[3], 1e-5);

    // Verify GDN norm had NO -1 shift (stored 0.75..), while attn_q_norm HAD -1 shift
    const gnorm_b = (try stream.readEntryOptAlloc(std.testing.allocator, "L0.gdn.norm")).?;
    defer std.testing.allocator.free(gnorm_b);
    const gnorm0 = util.common.f16BitsToF32(std.mem.readInt(u16, gnorm_b[0..2], .little));
    try std.testing.expect(gnorm0 > 0.25);

    const qnorm_b = (try stream.readEntryOptAlloc(std.testing.allocator, "L1.qsa.q_norm")).?;
    defer std.testing.allocator.free(qnorm_b);
    const qnorm0 = util.common.f16BitsToF32(std.mem.readInt(u16, qnorm_b[0..2], .little));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 - 14.0 * 0.03125), qnorm0, 1e-2);

    // Verify MTP entries present and .f16
    var mtp_dims_buf: [4]usize = undefined;
    for (types.QWEN4_MTP_TENSOR_MAP) |entry| {
        const mb = (try stream.readEntryOptAlloc(std.testing.allocator, entry.pack_name)).?;
        defer std.testing.allocator.free(mb);
        const shp = types.mtpExpectedDims(&mc, entry.shape_kind, &mtp_dims_buf);
        var elems: usize = 1;
        for (shp) |d| elems *= d;
        try std.testing.expectEqual(elems * 2, mb.len);
    }

    const expected_tok = try siblingTokenizerPath(std.testing.allocator, pack_path);
    defer std.testing.allocator.free(expected_tok);
    try std.testing.expect(std.mem.endsWith(u8, expected_tok, "model.tokenizer.json"));
    std.Io.Dir.cwd().access(std.Io.Threaded.global_single_threaded.io(), expected_tok, .{}) catch return error.MissingTokenizerFile;
}

test "validateShardGroup rejects ambiguous directory with multiple standalone gguf files" {
    const alloc = std.testing.allocator;
    const p0 = try alloc.dupe(u8, "/tmp/model-a.gguf");
    const p1 = try alloc.dupe(u8, "/tmp/model-b.gguf");
    defer {
        alloc.free(p0);
        alloc.free(p1);
    }
    const paths = [_][]u8{ p0, p1 };
    try std.testing.expectError(error.AmbiguousGgufDirectory, validateShardGroup(&paths));
}
