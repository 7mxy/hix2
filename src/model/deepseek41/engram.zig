//! DeepSeek-V4.1 Engram conditional memory: exact `inference/engram.py` compressed
//! tokenizer vocab, prime-bucket rolling XOR hash, and O(1) NVMe/mmap lossless
//! MXFP8 (`F8_E4M3` + `F8_E8M0`) row gather with direct-mapped userspace row cache.
//!
//! Shared identically across AMD RDNA (`hix2-kir`) and Apple Silicon (`hix2-kir-metal`).

const std = @import("std");
const builtin = @import("builtin");
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const model_config = @import("../../loader/model_config.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const st = @import("../../loader/safetensors.zig");
const common = @import("util").common;
const fitq2 = @import("../../loader/fitq2.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const mxfp = @import("../../quant/mxfp.zig");
const ds41_cfg = @import("config.zig");
const uni = @import("engram_unicode.zig");
const pool_mod = @import("../../cpu/pool.zig");

pub const DEAD_TOKEN: i32 = -1;
pub const MAX_ENGRAM_LAYERS: usize = 8;
pub const MAX_NGRAM_SIZE: usize = 8;
pub const MAX_HEADS: usize = 16;
pub const MAX_HASH_COLS: usize = (MAX_NGRAM_SIZE - 1) * MAX_HEADS;

// ---------------------------------------------------------------------------
// 1. Exact HuggingFace normalizer + compressed token map
// ---------------------------------------------------------------------------

fn isMarkCp(cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = uni.mark_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = uni.mark_ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

fn lookupNfkd(cp: u21) ?[]const u21 {
    var lo: usize = 0;
    var hi: usize = uni.nfkd_entries.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = uni.nfkd_entries[mid];
        if (cp < e.cp) {
            hi = mid;
        } else if (cp > e.cp) {
            lo = mid + 1;
        } else {
            return uni.nfkd_pool[e.off .. e.off + e.len];
        }
    }
    return null;
}

fn lookupLower(cp: u21) ?uni.LowerEntry {
    var lo: usize = 0;
    var hi: usize = uni.lower_entries.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = uni.lower_entries[mid];
        if (cp < e.cp) {
            hi = mid;
        } else if (cp > e.cp) {
            lo = mid + 1;
        } else {
            return e;
        }
    }
    return null;
}

fn isRustWhitespace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D,
        0x20,
        0x85,
        0xA0,
        0x1680,
        0x2000...0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
        => true,
        else => false,
    };
}

fn appendCodepointUtf8(allocator: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return error.InvalidUtf8;
    try out.appendSlice(allocator, buf[0..n]);
}

fn appendLowercaseStrippedCp(
    allocator: std.mem.Allocator,
    cps_out: *std.ArrayList(u21),
    cp: u21,
) !void {
    if (isMarkCp(cp)) return;
    if (lookupLower(cp)) |le| {
        try cps_out.append(allocator, le.c0);
        if (le.c1 != 0) try cps_out.append(allocator, le.c1);
    } else {
        try cps_out.append(allocator, cp);
    }
}

fn decomposeAndStripMarksNfkd(
    allocator: std.mem.Allocator,
    cps_out: *std.ArrayList(u21),
    cp: u21,
) !void {
    if (cp >= 0xAC00 and cp <= 0xD7A3) {
        const s_idx = cp - 0xAC00;
        const l: u21 = 0x1100 + s_idx / 588;
        const v: u21 = 0x1161 + (s_idx % 588) / 28;
        const t_idx = s_idx % 28;
        try appendLowercaseStrippedCp(allocator, cps_out, l);
        try appendLowercaseStrippedCp(allocator, cps_out, v);
        if (t_idx > 0) {
            try appendLowercaseStrippedCp(allocator, cps_out, 0x11A7 + t_idx);
        }
        return;
    }
    if (lookupNfkd(cp)) |seq| {
        for (seq) |sub_cp| {
            try appendLowercaseStrippedCp(allocator, cps_out, sub_cp);
        }
        return;
    }
    try appendLowercaseStrippedCp(allocator, cps_out, cp);
}

/// Applies HuggingFace's exact normalizer pipeline from `inference/engram.py`:
/// `NFKC -> NFD -> StripAccents(M*) -> Lowercase -> Replace("[ \t\r\n]+", " ") -> RustTrim (except "^ $")`.
pub fn normalizeStrForEngram(
    allocator: std.mem.Allocator,
    text: []const u8,
    cps_scratch: *std.ArrayList(u21),
    utf8_scratch: *std.ArrayList(u8),
) ![]const u8 {
    cps_scratch.clearRetainingCapacity();
    utf8_scratch.clearRetainingCapacity();

    var view = std.unicode.Utf8View.initUnchecked(text);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        try decomposeAndStripMarksNfkd(allocator, cps_scratch, cp);
    }

    // Collapse `[ \t\r\n]+` runs into single `' '`
    var collapsed_len: usize = 0;
    var prev_space = false;
    for (cps_scratch.items) |cp| {
        const is_ascii_ws = (cp == ' ' or cp == '\t' or cp == '\r' or cp == '\n');
        if (is_ascii_ws) {
            if (!prev_space) {
                cps_scratch.items[collapsed_len] = ' ';
                collapsed_len += 1;
                prev_space = true;
            }
        } else {
            cps_scratch.items[collapsed_len] = cp;
            collapsed_len += 1;
            prev_space = false;
        }
    }
    const items = cps_scratch.items[0..collapsed_len];

    var lo: usize = 0;
    var hi: usize = items.len;
    if (!(items.len == 1 and items[0] == ' ')) {
        while (lo < hi and isRustWhitespace(items[lo])) : (lo += 1) {}
        while (hi > lo and isRustWhitespace(items[hi - 1])) : (hi -= 1) {}
    }

    for (items[lo..hi]) |cp| {
        try appendCodepointUtf8(allocator, utf8_scratch, cp);
    }
    return utf8_scratch.items;
}

pub const CompressedTokenMap = struct {
    lookup: []u32,
    compressed_vocab_size: u32,

    pub fn deinit(self: *CompressedTokenMap, allocator: std.mem.Allocator) void {
        allocator.free(self.lookup);
    }
};

fn containsReplacementChar(text: []const u8) bool {
    return std.mem.indexOf(u8, text, "\xEF\xBF\xBD") != null;
}

/// Builds the exact compressed token ID mapping over a loaded `BpeTokenizer`.
/// Matches `build_compressed_token_map(tokenizer)` in `inference/engram.py`.
pub fn buildCompressedTokenMap(
    allocator: std.mem.Allocator,
    tok: *const tokenizer_mod.BpeTokenizer,
) !CompressedTokenMap {
    const vocab_len = tok.id_to_token.len;
    const lookup = try allocator.alloc(u32, vocab_len);
    errdefer allocator.free(lookup);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var key_to_new = std.StringHashMap(u32).init(allocator);
    defer key_to_new.deinit();
    try key_to_new.ensureTotalCapacity(@intCast(@min(vocab_len, 131072)));

    var cps_scratch = std.ArrayList(u21).empty;
    defer cps_scratch.deinit(allocator);
    var utf8_scratch = std.ArrayList(u8).empty;
    defer utf8_scratch.deinit(allocator);

    for (0..vocab_len) |tid| {
        const raw_tok = tok.id_to_token[tid];
        const decoded = tok.id_to_bytes[tid];
        const is_valid_utf8 = std.unicode.utf8ValidateSlice(decoded);

        const key: []const u8 = if (!is_valid_utf8 or containsReplacementChar(decoded)) blk: {
            break :blk raw_tok;
        } else blk: {
            const norm = try normalizeStrForEngram(allocator, decoded, &cps_scratch, &utf8_scratch);
            break :blk if (norm.len > 0) norm else decoded;
        };

        if (key_to_new.get(key)) |existing| {
            lookup[tid] = existing;
        } else {
            const next_id: u32 = @intCast(key_to_new.count());
            const key_owned = try aa.dupe(u8, key);
            try key_to_new.put(key_owned, next_id);
            lookup[tid] = next_id;
        }
    }

    return .{
        .lookup = lookup,
        .compressed_vocab_size = @intCast(key_to_new.count()),
    };
}

// ---------------------------------------------------------------------------
// 2. Deterministic Primality & NumPy PCG64 Multipliers
// ---------------------------------------------------------------------------

fn mulModU64(a: u64, b: u64, mod: u64) u64 {
    return @intCast((@as(u128, a) * @as(u128, b)) % @as(u128, mod));
}

fn powModU64(base_in: u64, exp_in: u64, mod: u64) u64 {
    var result: u64 = 1;
    var base: u64 = base_in % mod;
    var exp = exp_in;
    while (exp > 0) {
        if ((exp & 1) != 0) result = mulModU64(result, base, mod);
        base = mulModU64(base, base, mod);
        exp >>= 1;
    }
    return result;
}

/// Deterministic Miller-Rabin primality test exact for all 64-bit unsigned integers.
pub fn isPrimeU64(n: u64) bool {
    if (n < 2) return false;
    const small_primes = [_]u64{ 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (small_primes) |p| {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    var d = n - 1;
    var s: u6 = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        s += 1;
    }
    for (small_primes) |a| {
        if (a >= n) continue;
        var x = powModU64(a, d, n);
        if (x == 1 or x == n - 1) continue;
        var composite = true;
        for (1..s) |_| {
            x = mulModU64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

fn seedSeqHashmix(value: u32, hash_const: *u32) u32 {
    var v = value ^ hash_const.*;
    hash_const.* = hash_const.* *% 0x931e8875;
    v = v *% hash_const.*;
    v ^= v >> 16;
    return v;
}

fn seedSeqMix(x: u32, y: u32) u32 {
    const r = (0xca01f9dd *% x) -% (0x4973f715 *% y);
    return r ^ (r >> 16);
}

const NumpyPcg64 = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 0x2360ed051fc65da4) << 64) | @as(u128, 0x4385df649fccf645);

    fn init(seed: u64) NumpyPcg64 {
        const ent: [2]u32 = .{ @truncate(seed), @truncate(seed >> 32) };
        const ent_len: usize = if (ent[1] != 0) 2 else 1;

        var pool = [4]u32{ 0, 0, 0, 0 };
        var hc: u32 = 0x43b0d7e5;
        for (0..4) |i| {
            const v: u32 = if (i < ent_len) ent[i] else 0;
            pool[i] = seedSeqHashmix(v, &hc);
        }
        for (0..4) |i| {
            for (0..4) |j| {
                if (i != j) {
                    const v = seedSeqHashmix(pool[i], &hc);
                    pool[j] = seedSeqMix(pool[j], v);
                }
            }
        }
        if (ent_len > 4) {
            for (4..ent_len) |i_src| {
                for (0..4) |j| {
                    const v = seedSeqHashmix(ent[i_src], &hc);
                    pool[j] = seedSeqMix(pool[j], v);
                }
            }
        }

        var hc_g: u32 = 0x8b51f9dd;
        var w32: [8]u32 = undefined;
        for (0..8) |k| {
            var dv = pool[k % 4] ^ hc_g;
            hc_g = hc_g *% 0x58f38ded;
            dv = dv *% hc_g;
            dv ^= dv >> 16;
            w32[k] = dv;
        }
        var w64: [4]u64 = undefined;
        for (0..4) |i| {
            w64[i] = @as(u64, w32[2 * i]) | (@as(u64, w32[2 * i + 1]) << 32);
        }
        const s0: u128 = (@as(u128, w64[0]) << 64) | @as(u128, w64[1]);
        const s1: u128 = (@as(u128, w64[2]) << 64) | @as(u128, w64[3]);

        var self = NumpyPcg64{
            .state = 0,
            .inc = (s1 << 1) | 1,
        };
        self.step();
        self.state +%= s0;
        self.step();
        return self;
    }

    fn step(self: *NumpyPcg64) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn nextU64(self: *NumpyPcg64) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        const rot: u6 = @intCast(self.state >> 122);
        return std.math.rotr(u64, x, rot);
    }

    /// Exact match for `np.random.Generator.integers(low=0, high=bound, dtype=np.int64)`.
    fn nextBoundedU64(self: *NumpyPcg64, bound: u64) u64 {
        std.debug.assert(bound > 0);
        var r = self.nextU64();
        var m = @as(u128, r) * @as(u128, bound);
        var l: u64 = @truncate(m);
        if (l < bound) {
            const t = (0 -% bound) % bound;
            while (l < t) {
                r = self.nextU64();
                m = @as(u128, r) * @as(u128, bound);
                l = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

// ---------------------------------------------------------------------------
// 3. Engram Layout & Rolling XOR N-gram Hash State
// ---------------------------------------------------------------------------

pub const EngramLayerLayout = struct {
    layer_id: u32,
    num_embeddings: u64,
    n_hash_cols: u32,
    /// [shift_idx][head_idx] where shift_idx is 0..(max_ngram_size - 2)
    primes: [MAX_NGRAM_SIZE - 1][MAX_HEADS]u64 = @splat(@splat(0)),
    /// Prefix sum bucket offsets over flattened `(shift_idx, head_idx)` -> `[0..n_hash_cols)`
    offsets: [MAX_HASH_COLS]u64 = @splat(0),
    /// Per-lookback odd multipliers for `shift = 0..max_ngram_size-1`
    multipliers: [MAX_NGRAM_SIZE]i64 = @splat(0),
};

pub const EngramLayout = struct {
    max_ngram_size: u32,
    n_heads: u32,
    head_dim: u32,
    pad_compressed_id: i32,
    compressed_vocab_size: u32,
    layers: [MAX_ENGRAM_LAYERS]EngramLayerLayout = undefined,
    n_layers: usize = 0,

    pub fn fromConfig(mc: *const model_config.ModelConfig, tmap: *const CompressedTokenMap) !EngramLayout {
        const max_ngram = if (mc.engram_max_ngram_size > 0) mc.engram_max_ngram_size else ds41_cfg.DeepSeek41Defaults.engram_max_ngram_size;
        const n_heads = if (mc.engram_n_heads > 0) mc.engram_n_heads else ds41_cfg.DeepSeek41Defaults.engram_n_heads;
        const head_dim = if (mc.engram_head_dim > 0) mc.engram_head_dim else ds41_cfg.DeepSeek41Defaults.engram_head_dim;
        const engram_vocab_size = if (mc.engram_vocab_size > 0) mc.engram_vocab_size else ds41_cfg.DeepSeek41Defaults.engram_vocab_size;
        if (max_ngram < 2 or max_ngram > MAX_NGRAM_SIZE) return error.UnsupportedModelDimensions;
        if (n_heads == 0 or n_heads > MAX_HEADS or head_dim == 0 or (head_dim % 32) != 0) return error.UnsupportedModelDimensions;
        if (engram_vocab_size < 2) return error.UnsupportedModelDimensions;
        if (mc.engram_compressed_vocab_size != 0 and tmap.compressed_vocab_size != mc.engram_compressed_vocab_size) {
            return error.InvalidTokenizerCompressedVocab;
        }
        if (mc.engram_pad_token_id >= tmap.lookup.len) return error.InvalidTokenizerCompressedVocab;

        var layer_ids_buf: [MAX_ENGRAM_LAYERS]u32 = @splat(0);
        var n_layers: usize = 0;
        if (mc.engram_layer_ids_len > 0) {
            for (mc.engram_layer_ids[0..mc.engram_layer_ids_len]) |lid| {
                if (n_layers >= MAX_ENGRAM_LAYERS) return error.UnsupportedModelDimensions;
                layer_ids_buf[n_layers] = lid;
                n_layers += 1;
            }
        } else {
            for (0..64) |li| {
                if ((mc.engram_layer_mask & (@as(u64, 1) << @intCast(li))) != 0) {
                    if (n_layers >= MAX_ENGRAM_LAYERS) return error.UnsupportedModelDimensions;
                    layer_ids_buf[n_layers] = @intCast(li);
                    n_layers += 1;
                }
            }
        }
        if (n_layers == 0) return error.InvalidArgs;

        var out = EngramLayout{
            .max_ngram_size = max_ngram,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .pad_compressed_id = @intCast(tmap.lookup[mc.engram_pad_token_id]),
            .compressed_vocab_size = tmap.compressed_vocab_size,
            .n_layers = n_layers,
        };

        var seen = std.AutoHashMap(u64, void).init(std.heap.page_allocator);
        defer seen.deinit();

        const comp_v: u64 = tmap.compressed_vocab_size;
        const max_long: u64 = std.math.maxInt(i64);
        const mult_bound: u64 = @max(@as(u64, 1), (max_long / comp_v) / 2);
        const n_hash_cols = (max_ngram - 1) * n_heads;

        for (0..n_layers) |li| {
            const lid = layer_ids_buf[li];
            var lay = EngramLayerLayout{
                .layer_id = lid,
                .num_embeddings = 0,
                .n_hash_cols = n_hash_cols,
            };

            var col_idx: usize = 0;
            var running_off: u64 = 0;
            for (0..max_ngram - 1) |si| {
                var cand: u64 = engram_vocab_size - 1;
                for (0..n_heads) |hi| {
                    cand += 1;
                    while (!isPrimeU64(cand) or seen.contains(cand)) : (cand += 1) {}
                    try seen.put(cand, {});
                    lay.primes[si][hi] = cand;
                    lay.offsets[col_idx] = running_off;
                    running_off += cand;
                    col_idx += 1;
                }
            }
            const cfg_rows = mc.engram_num_embeddings_per_layer[li];
            if (cfg_rows != 0 and cfg_rows != running_off) return error.InvalidEngramTableRows;
            lay.num_embeddings = running_off;

            var rng = NumpyPcg64.init(@as(u64, 10007) * @as(u64, lid));
            for (0..max_ngram) |si| {
                const v = rng.nextBoundedU64(mult_bound);
                lay.multipliers[si] = @intCast(v * 2 + 1);
            }
            out.layers[li] = lay;
        }
        return out;
    }

    pub fn slotForLayer(self: *const EngramLayout, layer_id: u32) ?usize {
        for (self.layers[0..self.n_layers], 0..) |lay, idx| {
            if (lay.layer_id == layer_id) return idx;
        }
        return null;
    }
};

pub const NgramHashState = struct {
    allocator: std.mem.Allocator,
    history: std.ArrayList(i32) = .empty,

    pub fn init(allocator: std.mem.Allocator) NgramHashState {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *NgramHashState) void {
        self.history.deinit(self.allocator);
    }

    pub fn reset(self: *NgramHashState) void {
        self.history.clearRetainingCapacity();
    }

    pub fn truncate(self: *NgramHashState, len: usize) void {
        if (len < self.history.items.len) self.history.items.len = len;
    }

    /// Computes `[tokens.len, n_hash_cols]` row IDs for `layer_slot` at `start_pos` and updates `history`.
    /// Passing `token_mask = null` treats all tokens as active text (`true`); `false` sets `DEAD_TOKEN`.
    pub fn computeLayerHashes(
        self: *NgramHashState,
        layout: *const EngramLayout,
        tmap: *const CompressedTokenMap,
        tokens: []const u32,
        start_pos: u32,
        token_mask: ?[]const bool,
        layer_slot: usize,
        out_hashes: []u64,
    ) !void {
        const lay = &layout.layers[layer_slot];
        const m_tokens = tokens.len;
        const n_cols = lay.n_hash_cols;
        if (out_hashes.len != m_tokens * n_cols) return error.LengthMismatch;
        if (token_mask) |tm| if (tm.len != m_tokens) return error.LengthMismatch;

        const end_pos: usize = start_pos + m_tokens;
        if (self.history.items.len < end_pos) {
            const old_len = self.history.items.len;
            try self.history.resize(self.allocator, end_pos);
            @memset(self.history.items[old_len..end_pos], DEAD_TOKEN);
        }
        for (tokens, 0..) |tok, mi| {
            const masked_in = if (token_mask) |tm| tm[mi] else true;
            self.history.items[start_pos + mi] = if (!masked_in or tok >= tmap.lookup.len)
                DEAD_TOKEN
            else
                @intCast(tmap.lookup[tok]);
        }

        const hist = self.history.items;
        const pad_id: i64 = layout.pad_compressed_id;
        for (0..m_tokens) |mi| {
            const pos: usize = start_pos + mi;
            var blocked = false;
            var rolling: i64 = 0;

            const src0 = hist[pos];
            if (src0 == DEAD_TOKEN) blocked = true;
            const t0: i64 = if (blocked) pad_id else src0;
            rolling = t0 * lay.multipliers[0];

            var col_idx: usize = 0;
            for (1..layout.max_ngram_size) |shift| {
                if (pos < shift) {
                    blocked = true;
                } else {
                    const srci = hist[pos - shift];
                    if (srci == DEAD_TOKEN) blocked = true;
                }
                const ti: i64 = if (blocked) pad_id else hist[pos - shift];
                rolling ^= (ti * lay.multipliers[shift]);
                const ur: u64 = @intCast(rolling);
                for (0..layout.n_heads) |hi| {
                    const prime = lay.primes[shift - 1][hi];
                    out_hashes[mi * n_cols + col_idx] = (ur % prime) + lay.offsets[col_idx];
                    col_idx += 1;
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4. O(1) NVMe / pread Lossless MXFP8 Engram Table Store + Row Cache
// ---------------------------------------------------------------------------

const cache_policy = @import("engram_cache.zig");
const DEFAULT_CACHE_BUCKETS = cache_policy.small;
const defaultCacheBuckets = cache_policy.defaultBuckets;
const EMPTY_TAG: u64 = std.math.maxInt(u64);

pub fn openNvmeFd(path: []const u8, no_cache: bool) !st.Fd {
    const path_z = try std.heap.page_allocator.allocSentinel(u8, path.len, 0);
    defer std.heap.page_allocator.free(path_z);
    @memcpy(path_z, path);
    const fd: st.Fd = try common.openFd(path_z.ptr, .read, 0);
    if (comptime builtin.os.tag == .macos) {
        if (no_cache) {
            _ = std.c.fcntl(fd, 48, @as(c_int, 1)); // F_NOCACHE
        } else {
            _ = std.c.fcntl(fd, 45, @as(c_int, 0)); // F_RDAHEAD = 0 for random small reads
        }
    } else if (comptime is_linux) {
        const POSIX_FADV_RANDOM = 1;
        _ = linux.syscall4(.fadvise64, @as(usize, @bitCast(@as(isize, fd))), 0, 0, POSIX_FADV_RANDOM);
    }
    return fd;
}

pub fn closeNvmeFd(fd: st.Fd) void {
    common.closeFd(fd);
}

pub fn preadExact(fd: st.Fd, dst: []u8, off: u64) !void {
    return common.preadExactFd(fd, dst, off);
}

const LayerNvmeTable = struct {
    const PackedRows = struct { code: fitq2.Code, unit: f32, row_fp32: []f32 };

    allocator: std.mem.Allocator,
    w_fd: st.Fd,
    s_fd: st.Fd,
    same_fd: bool,
    w_file_off: u64,
    s_file_off: u64,
    total_rows: u64,
    head_dim: u32,
    n_scales: u32,
    cache_buckets: usize,
    n_sets: usize,
    cache_tags: []u64,
    cache_q: []u8,
    cache_sc: []u8,
    set_rr: []u8,
    batch_miss_pos: []i32,
    packed_rows: ?PackedRows = null,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    // Bounded, table-local copy of the exact FP16 expansion. Independent
    // tags keep it valid when a packed entry is evicted or overwritten.
    expanded_tags: []u64 = &.{},
    expanded_data: []u8 = &.{},

    fn enableExpanded(self: *LayerNvmeTable, capacity: usize) !void {
        if (self.expanded_tags.len != 0) return;
        const stride = self.projectionRowBytes();
        if (self.packed_rows == null or stride == 0 or capacity < 2 or
            !std.math.isPowerOfTwo(capacity) or capacity > (64 * 1024 * 1024) / stride)
            return error.InvalidEngramCacheSize;
        const tags = try self.allocator.alloc(u64, capacity);
        errdefer self.allocator.free(tags);
        const data = try self.allocator.alloc(u8, capacity * stride);
        @memset(tags, EMPTY_TAG);
        self.expanded_tags = tags;
        self.expanded_data = data;
    }

    fn openReadOnlyNoReadahead(path: []const u8) !st.Fd {
        return openNvmeFd(path, false);
    }

    fn closeFd(fd: st.Fd) void {
        closeNvmeFd(fd);
    }

    fn init(
        allocator: std.mem.Allocator,
        w_path: []const u8,
        w_file_off: u64,
        s_path: []const u8,
        s_file_off: u64,
        total_rows: u64,
        head_dim: u32,
        n_scales: u32,
    ) !LayerNvmeTable {
        return initWithBuckets(
            allocator,
            w_path,
            w_file_off,
            s_path,
            s_file_off,
            total_rows,
            head_dim,
            n_scales,
            defaultCacheBuckets(),
        );
    }

    fn initWithBuckets(
        allocator: std.mem.Allocator,
        w_path: []const u8,
        w_file_off: u64,
        s_path: []const u8,
        s_file_off: u64,
        total_rows: u64,
        head_dim: u32,
        n_scales: u32,
        req_buckets: usize,
    ) !LayerNvmeTable {
        const w_fd = try openReadOnlyNoReadahead(w_path);
        errdefer closeFd(w_fd);
        const same_fd = std.mem.eql(u8, w_path, s_path);
        const s_fd = if (same_fd) w_fd else try openReadOnlyNoReadahead(s_path);
        errdefer if (!same_fd) closeFd(s_fd);

        const raw_buckets = @max(@as(usize, 2), req_buckets);
        const cache_buckets = std.math.ceilPowerOfTwo(usize, raw_buckets) catch DEFAULT_CACHE_BUCKETS;
        const n_sets = cache_buckets >> 1;

        const cache_tags = try allocator.alloc(u64, cache_buckets);
        errdefer allocator.free(cache_tags);
        @memset(cache_tags, EMPTY_TAG);
        const cache_q = try allocator.alloc(u8, cache_buckets * head_dim);
        errdefer allocator.free(cache_q);
        @memset(cache_q, 0);
        const cache_sc = try allocator.alloc(u8, cache_buckets * n_scales);
        errdefer allocator.free(cache_sc);
        @memset(cache_sc, 0);
        const set_rr = try allocator.alloc(u8, n_sets);
        errdefer allocator.free(set_rr);
        @memset(set_rr, 0);
        const batch_miss_pos = try allocator.alloc(i32, cache_buckets);
        errdefer allocator.free(batch_miss_pos);
        @memset(batch_miss_pos, -1);

        return .{
            .allocator = allocator,
            .w_fd = w_fd,
            .s_fd = s_fd,
            .same_fd = same_fd,
            .w_file_off = w_file_off,
            .s_file_off = s_file_off,
            .total_rows = total_rows,
            .head_dim = head_dim,
            .n_scales = n_scales,
            .cache_buckets = cache_buckets,
            .n_sets = n_sets,
            .cache_tags = cache_tags,
            .cache_q = cache_q,
            .cache_sc = cache_sc,
            .set_rr = set_rr,
            .batch_miss_pos = batch_miss_pos,
        };
    }

    fn deinit(self: *LayerNvmeTable) void {
        self.allocator.free(self.expanded_data);
        self.allocator.free(self.expanded_tags);
        if (self.packed_rows) |packed_rows| self.allocator.free(packed_rows.row_fp32);
        self.allocator.free(self.batch_miss_pos);
        self.allocator.free(self.set_rr);
        self.allocator.free(self.cache_tags);
        self.allocator.free(self.cache_q);
        self.allocator.free(self.cache_sc);
        closeFd(self.w_fd);
        if (!self.same_fd) closeFd(self.s_fd);
    }

    pub fn projectionRowWidth(self: *const LayerNvmeTable) usize {
        return if (self.packed_rows) |packed_rows| packed_rows.row_fp32.len else self.head_dim;
    }

    pub fn projectionRowBytes(self: *const LayerNvmeTable) usize {
        return if (self.packed_rows != null) self.projectionRowWidth() * @sizeOf(f16) else self.head_dim;
    }

    fn gatherRows(self: *LayerNvmeTable, row_ids: []const u64, out_q: []u8, out_sc: []u8) !void {
        return self.gatherRowsWithPool(row_ids, out_q, out_sc, null);
    }

    fn hasAnyMiss(self: *const LayerNvmeTable, row_ids: []const u64) bool {
        const set_mask = self.n_sets - 1;
        for (row_ids) |rid| {
            if (rid >= self.total_rows) return true;
            const set_idx: usize = @intCast((rid *% 0x9e3779b97f4a7c15) & set_mask);
            const slot0: usize = set_idx * 2;
            if (self.cache_tags[slot0] != rid and self.cache_tags[slot0 + 1] != rid) return true;
        }
        return false;
    }

    fn gatherRowsWithPool(
        self: *LayerNvmeTable,
        row_ids: []const u64,
        out_q: []u8,
        out_sc: []u8,
        pool_opt: ?*pool_mod.ThreadPool,
    ) !void {
        const hd: usize = self.head_dim;
        const ns: usize = self.n_scales;
        if (out_q.len != row_ids.len * hd or out_sc.len != row_ids.len * ns) return error.LengthMismatch;

        const Miss = struct { idx: usize, rid: u64, slot: usize };
        const Dup = struct { dst_idx: usize, src_idx: usize };
        var misses_buf: [6144]Miss = undefined;
        var dups_buf: [6144]Dup = undefined;
        var miss_slice: []Miss = &misses_buf;
        var dup_slice: []Dup = &dups_buf;
        var heap_misses: ?[]Miss = null;
        var heap_dups: ?[]Dup = null;
        defer if (heap_misses) |hm| self.allocator.free(hm);
        defer if (heap_dups) |hdp| self.allocator.free(hdp);
        if (row_ids.len > misses_buf.len) {
            heap_misses = try self.allocator.alloc(Miss, row_ids.len);
            heap_dups = try self.allocator.alloc(Dup, row_ids.len);
            miss_slice = heap_misses.?;
            dup_slice = heap_dups.?;
        }
        var n_misses: usize = 0;
        var n_dups: usize = 0;

        const set_mask = self.n_sets - 1;
        for (row_ids, 0..) |rid, i| {
            if (rid >= self.total_rows) return error.IndexOutOfRange;
            const set_idx: usize = @intCast((rid *% 0x9e3779b97f4a7c15) & set_mask);
            const slot0: usize = set_idx * 2;
            const slot1: usize = slot0 + 1;
            const dst_q = out_q[i * hd ..][0..hd];
            const dst_sc = out_sc[i * ns ..][0..ns];

            if (self.cache_tags[slot0] == rid) {
                @memcpy(dst_q, self.cache_q[slot0 * hd ..][0..hd]);
                @memcpy(dst_sc, self.cache_sc[slot0 * ns ..][0..ns]);
                self.cache_hits += 1;
            } else if (self.cache_tags[slot1] == rid) {
                @memcpy(dst_q, self.cache_q[slot1 * hd ..][0..hd]);
                @memcpy(dst_sc, self.cache_sc[slot1 * ns ..][0..ns]);
                self.cache_hits += 1;
            } else {
                const prev0 = self.batch_miss_pos[slot0];
                if (prev0 >= 0) {
                    const p_ms0 = miss_slice[@intCast(prev0)];
                    if (p_ms0.rid == rid) {
                        dup_slice[n_dups] = .{ .dst_idx = i, .src_idx = p_ms0.idx };
                        n_dups += 1;
                        self.cache_hits += 1;
                        continue;
                    }
                }
                const prev1 = self.batch_miss_pos[slot1];
                if (prev1 >= 0) {
                    const p_ms1 = miss_slice[@intCast(prev1)];
                    if (p_ms1.rid == rid) {
                        dup_slice[n_dups] = .{ .dst_idx = i, .src_idx = p_ms1.idx };
                        n_dups += 1;
                        self.cache_hits += 1;
                        continue;
                    }
                }
                const slot: usize = blk: {
                    if (prev0 < 0 and (self.cache_tags[slot0] == EMPTY_TAG or (self.set_rr[set_idx] == 0 and self.cache_tags[slot1] != EMPTY_TAG))) {
                        self.set_rr[set_idx] = 1;
                        break :blk slot0;
                    }
                    if (prev1 < 0 and (self.cache_tags[slot1] == EMPTY_TAG or self.set_rr[set_idx] == 1 or prev0 >= 0)) {
                        self.set_rr[set_idx] = 0;
                        break :blk slot1;
                    }
                    if (prev0 < 0) {
                        self.set_rr[set_idx] = 1;
                        break :blk slot0;
                    }
                    const way: usize = self.set_rr[set_idx] & 1;
                    self.set_rr[set_idx] = @intCast(way ^ 1);
                    break :blk slot0 + way;
                };
                if (self.batch_miss_pos[slot] < 0) self.batch_miss_pos[slot] = @intCast(n_misses);
                miss_slice[n_misses] = .{ .idx = i, .rid = rid, .slot = slot };
                n_misses += 1;
            }
        }
        if (n_misses == 0) return;
        errdefer for (miss_slice[0..n_misses]) |ms| {
            self.batch_miss_pos[ms.slot] = -1;
        };

        const sorted = n_misses >= 256;
        if (sorted) {
            std.mem.sort(Miss, miss_slice[0..n_misses], {}, struct {
                fn lessThan(_: void, a: Miss, b: Miss) bool {
                    return a.rid < b.rid;
                }
            }.lessThan);
        }

        const WorkerCtx = struct {
            tbl: *const LayerNvmeTable,
            misses: []const Miss,
            out_q: []u8,
            out_sc: []u8,
            hd: usize,
            ns: usize,
            sorted: bool,
            failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

            const COALESCE_MAX_BYTES: usize = 16 * 1024;

            fn readSpanField(
                chunk: []const Miss,
                fd: st.Fd,
                file_off: u64,
                out_buf: []u8,
                row_bytes: usize,
            ) !void {
                var scratch: [COALESCE_MAX_BYTES]u8 = undefined;
                var mi: usize = 0;
                while (mi < chunk.len) {
                    const first = chunk[mi];
                    var end_mi = mi + 1;
                    if (row_bytes <= COALESCE_MAX_BYTES) {
                        var last_rid = first.rid;
                        while (end_mi < chunk.len) : (end_mi += 1) {
                            const nxt = chunk[end_mi];
                            if (nxt.rid < last_rid) break;
                            if (nxt.rid > last_rid + 1) break;
                            const span_bytes = (nxt.rid - first.rid + 1) * row_bytes;
                            if (span_bytes > COALESCE_MAX_BYTES) break;
                            last_rid = nxt.rid;
                        }
                    }
                    if (end_mi == mi + 1) {
                        const dst = out_buf[first.idx * row_bytes ..][0..row_bytes];
                        try preadExact(fd, dst, file_off + first.rid * row_bytes);
                    } else {
                        const span_len: usize = @intCast((chunk[end_mi - 1].rid - first.rid + 1) * row_bytes);
                        try preadExact(fd, scratch[0..span_len], file_off + first.rid * row_bytes);
                        for (chunk[mi..end_mi]) |ms| {
                            const rel: usize = @intCast((ms.rid - first.rid) * row_bytes);
                            @memcpy(out_buf[ms.idx * row_bytes ..][0..row_bytes], scratch[rel..][0..row_bytes]);
                        }
                    }
                    mi = end_mi;
                }
            }

            fn run(ctx: *@This(), start: usize, end: usize) void {
                const chunk = ctx.misses[start..end];
                if (chunk.len == 0) return;
                if (!ctx.sorted) {
                    for (chunk) |ms| {
                        const dq = ctx.out_q[ms.idx * ctx.hd ..][0..ctx.hd];
                        const dsc = ctx.out_sc[ms.idx * ctx.ns ..][0..ctx.ns];
                        preadExact(ctx.tbl.w_fd, dq, ctx.tbl.w_file_off + ms.rid * ctx.hd) catch {
                            ctx.failed.store(true, .release);
                            return;
                        };
                        preadExact(ctx.tbl.s_fd, dsc, ctx.tbl.s_file_off + ms.rid * ctx.ns) catch {
                            ctx.failed.store(true, .release);
                            return;
                        };
                    }
                    return;
                }
                readSpanField(chunk, ctx.tbl.w_fd, ctx.tbl.w_file_off, ctx.out_q, ctx.hd) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                readSpanField(chunk, ctx.tbl.s_fd, ctx.tbl.s_file_off, ctx.out_sc, ctx.ns) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
            }
        };

        var wctx = WorkerCtx{
            .tbl = self,
            .misses = miss_slice[0..n_misses],
            .out_q = out_q,
            .out_sc = out_sc,
            .hd = hd,
            .ns = ns,
            .sorted = sorted,
        };
        if (pool_opt) |pool| {
            if (n_misses >= 2) {
                // Small (decode) batches: one row per task so every row's reads are in flight at
                // once; on NFS each pread is a ~2 ms round trip.
                const grain: usize = if (n_misses >= 256) @max(@as(usize, 1), n_misses / 128) else 1;
                pool.parallelFor(n_misses, grain, &wctx, struct {
                    fn work(ctx: *WorkerCtx, s: usize, e: usize) void {
                        ctx.run(s, e);
                    }
                }.work);
            } else {
                wctx.run(0, n_misses);
            }
        } else if (n_misses >= 4) {
            const max_workers: usize = 8;
            const nw = @min(max_workers, @max(@as(usize, 2), n_misses / 4));
            var threads: [max_workers - 1]std.Thread = undefined;
            var spawned: usize = 0;
            const chunk = (n_misses + nw - 1) / nw;
            for (1..nw) |wi| {
                const s = wi * chunk;
                if (s >= n_misses) break;
                const e = @min(s + chunk, n_misses);
                threads[spawned] = std.Thread.spawn(.{}, WorkerCtx.run, .{ &wctx, s, e }) catch {
                    wctx.run(s, e);
                    continue;
                };
                spawned += 1;
            }
            wctx.run(0, @min(chunk, n_misses));
            for (threads[0..spawned]) |th| th.join();
        } else {
            wctx.run(0, n_misses);
        }
        if (wctx.failed.load(.acquire)) return error.ReadFailed;

        for (miss_slice[0..n_misses]) |ms| {
            self.batch_miss_pos[ms.slot] = -1;
            const dq = out_q[ms.idx * hd ..][0..hd];
            const dsc = out_sc[ms.idx * ns ..][0..ns];
            @memcpy(self.cache_q[ms.slot * hd ..][0..hd], dq);
            @memcpy(self.cache_sc[ms.slot * ns ..][0..ns], dsc);
            self.cache_tags[ms.slot] = ms.rid;
            self.cache_misses += 1;
        }
        for (dup_slice[0..n_dups]) |dp| {
            @memcpy(out_q[dp.dst_idx * hd ..][0..hd], out_q[dp.src_idx * hd ..][0..hd]);
            @memcpy(out_sc[dp.dst_idx * ns ..][0..ns], out_sc[dp.src_idx * ns ..][0..ns]);
        }
    }
};

pub const EngramNvmeStore = struct {
    allocator: std.mem.Allocator,
    tables: [MAX_ENGRAM_LAYERS]?LayerNvmeTable = @splat(null),
    /// One row-read pool per Engram layer, so the layers of one step can be gathered at the same
    /// time (`gatherRowsMulti`). A pool runs one job at a time.
    io_pools: [MAX_ENGRAM_LAYERS]?*pool_mod.ThreadPool = @splat(null),
    /// Persistent pool for multi-layer gather fan-out in `gatherRowsMulti` (avoids per-step spawn/join).
    multi_pool: ?*pool_mod.ThreadPool = null,

    // Keep the file read width fixed. Each slot owns all its mutable state,
    // including its optional expansion pool, even when both tables run at once.
    expansion_pools: [MAX_ENGRAM_LAYERS]?*pool_mod.ThreadPool = @splat(null),

    fn expansionPool(self: *EngramNvmeStore, slot: usize, requested: usize) ?*pool_mod.ThreadPool {
        const fallback = self.io_pools[slot] orelse return null;
        if (requested <= fallback.num_threads) return fallback;
        const width = @min(requested, std.Thread.getCpuCount() catch return fallback);
        if (width <= fallback.num_threads) return fallback;
        const ptr = &self.expansion_pools[slot];
        if (ptr.*) |p| {
            if (p.num_threads == width) return p;
            p.deinit();
            ptr.* = null;
        }
        ptr.* = pool_mod.ThreadPool.init(self.allocator, width) catch return fallback;
        return ptr.*;
    }

    pub fn init(allocator: std.mem.Allocator) EngramNvmeStore {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *EngramNvmeStore) void {
        if (self.multi_pool) |mp| mp.deinit();
        self.multi_pool = null;
        for (&self.expansion_pools) |*p_opt| {
            if (p_opt.*) |p| p.deinit();
            p_opt.* = null;
        }
        for (&self.io_pools) |*p_opt| {
            if (p_opt.*) |p| p.deinit();
            p_opt.* = null;
        }
        for (&self.tables) |*t_opt| {
            if (t_opt.*) |*t| {
                t.deinit();
                t_opt.* = null;
            }
        }
    }

    pub fn registerLayerTableWithBuckets(
        self: *EngramNvmeStore,
        slot: usize,
        w_path: []const u8,
        w_file_off: u64,
        s_path: []const u8,
        s_file_off: u64,
        total_rows: u64,
        head_dim: u32,
        n_scales: u32,
        cache_buckets: usize,
    ) !void {
        if (slot >= MAX_ENGRAM_LAYERS) return error.InvalidTableIndex;
        const table = try LayerNvmeTable.initWithBuckets(
            self.allocator,
            w_path,
            w_file_off,
            s_path,
            s_file_off,
            total_rows,
            head_dim,
            n_scales,
            cache_buckets,
        );
        if (self.tables[slot]) |*old| old.deinit();
        self.tables[slot] = table;
    }

    pub fn registerLayerTable(
        self: *EngramNvmeStore,
        slot: usize,
        w_path: []const u8,
        w_file_off: u64,
        s_path: []const u8,
        s_file_off: u64,
        total_rows: u64,
        head_dim: u32,
        n_scales: u32,
    ) !void {
        // Don't spend more RAM on small tables. Explicit sizes are left
        // alone, and a failed large allocation can retry the prior default.
        const buckets = if (total_rows <= DEFAULT_CACHE_BUCKETS) DEFAULT_CACHE_BUCKETS else defaultCacheBuckets();
        self.registerLayerTableWithBuckets(slot, w_path, w_file_off, s_path, s_file_off, total_rows, head_dim, n_scales, buckets) catch |err| {
            if (err != error.OutOfMemory or buckets == DEFAULT_CACHE_BUCKETS) return err;
            try self.registerLayerTableWithBuckets(slot, w_path, w_file_off, s_path, s_file_off, total_rows, head_dim, n_scales, DEFAULT_CACHE_BUCKETS);
        };
    }

    fn ensureIoPool(self: *EngramNvmeStore, slot: usize) void {
        if (self.io_pools[slot] != null) return;
        const cpus = std.Thread.getCpuCount() catch 8;
        const n_threads = @min(@as(usize, 16), @max(@as(usize, 8), cpus / 2));
        self.io_pools[slot] = pool_mod.ThreadPool.init(self.allocator, n_threads) catch null;
    }

    fn gatherRowsNoInit(self: *EngramNvmeStore, slot: usize, row_ids: []const u64, out_q: []u8, out_sc: []u8) !void {
        if (slot >= self.tables.len) return error.InvalidTableIndex;
        const tbl = &(self.tables[slot] orelse return error.MissingEngramWeights);
        try tbl.gatherRowsWithPool(row_ids, out_q, out_sc, self.io_pools[slot]);
    }

    pub fn gatherRows(self: *EngramNvmeStore, slot: usize, row_ids: []const u64, out_q: []u8, out_sc: []u8) !void {
        if (slot >= self.tables.len) return error.InvalidTableIndex;
        const tbl = &(self.tables[slot] orelse return error.MissingEngramWeights);
        if (row_ids.len >= 2 and tbl.hasAnyMiss(row_ids)) self.ensureIoPool(slot);
        try self.gatherRowsNoInit(slot, row_ids, out_q, out_sc);
    }

    /// Open the packed streams and scales using the verified container's file offsets.
    /// The row cache retains the packed bytes, with expansion into FP16 on gather.
    pub fn registerFitq2Table(
        self: *EngramNvmeStore,
        slot: usize,
        container: *const fitq2.Container,
        dir: []const u8,
        name: []const u8,
        expected_rows: u64,
        expected_width: u32,
    ) !void {
        const rec = try container.index().lookup(name, null);
        if (rec.kind != .packedrow or rec.rank != 2) return error.UnsupportedEngramTableFormat;
        if (rec.shape[0] != expected_rows or rec.shape[1] != expected_width) return error.InvalidEngramTableShape;
        const code = rec.code2 orelse return error.UnsupportedEngramTableFormat;
        const row_bytes: u32 = @intCast(4 * try fitq2.packedRowWords(code.spec(), expected_width));
        const fp16_row_bytes = @as(usize, expected_width) * @sizeOf(f16);
        if (row_bytes > fp16_row_bytes) return error.InvalidEngramTableShape;
        const stream_ref = fitq_loader_common.findPartRef(rec.refs, "streams") orelse return error.MissingEngramWeights;
        const scale_ref = fitq_loader_common.findPartRef(rec.refs, "scale") orelse return error.MissingEngramWeights;
        const stream = container.head.shards[stream_ref.shard_idx];
        const scale = container.head.shards[scale_ref.shard_idx];
        const stream_path = try std.fs.path.join(self.allocator, &.{ dir, stream.file });
        defer self.allocator.free(stream_path);
        const scale_path = try std.fs.path.join(self.allocator, &.{ dir, scale.file });
        defer self.allocator.free(scale_path);
        const row_fp32 = try self.allocator.alloc(f32, expected_width);
        errdefer self.allocator.free(row_fp32);
        try self.registerLayerTable(
            slot,
            stream_path,
            stream.data_offset + stream_ref.offset,
            scale_path,
            scale.data_offset + scale_ref.offset,
            expected_rows,
            row_bytes,
            2,
        );
        self.tables[slot].?.packed_rows = .{ .code = code, .unit = rec.unit32(), .row_fp32 = row_fp32 };
    }

    pub fn gatherFitq2Rows(
        self: *EngramNvmeStore,
        slot: usize,
        row_ids: []const u64,
        streams: []u8,
        scales: []u8,
        row_fp32: []f32,
        out: []f16,
    ) !void {
        if (slot >= self.tables.len) return error.InvalidTableIndex;
        const tbl = &(self.tables[slot] orelse return error.MissingEngramWeights);
        const packed_rows = tbl.packed_rows orelse return error.UnsupportedEngramTableFormat;
        const width = packed_rows.row_fp32.len;
        if (out.len % width != 0 or out.len / width != row_ids.len or row_fp32.len != width) return error.LengthMismatch;
        for (row_ids) |row| if (row >= tbl.total_rows) return error.IndexOutOfRange;
        try self.gatherRows(slot, row_ids, streams, scales);
        const row_bytes: usize = tbl.head_dim;
        for (0..row_ids.len) |i| {
            try decodeFitq2Row(packed_rows, streams, scales, row_bytes, i, row_fp32);
            for (out[i * width ..][0..width], row_fp32) |*dst, v| dst.* = @floatCast(v);
        }
    }

    fn decodeFitq2Row(packed_rows: LayerNvmeTable.PackedRows, streams: []const u8, scales: []const u8, row_bytes: usize, i: usize, out: []f32) !void {
        const scale = std.mem.readInt(u16, scales[i * 2 ..][0..2], .little);
        try fitq2.decodePackedRow(packed_rows.code, packed_rows.unit, streams[i * row_bytes ..][0..row_bytes], scale, out);
    }

    /// Stage legacy quantized rows or FP16 FITQ2 rows in row-id order for WKV.
    pub fn gatherProjectionRows(self: *EngramNvmeStore, slot: usize, row_ids: []const u64, out_q: []u8, out_sc: []u8) !void {
        return self.project(slot, row_ids, out_q, out_sc, null);
    }

    // Streams and FP16 output share one allocation. For a remaining prefix
    // of end packed rows, output starting at ceil(end * packed / 512) is
    // disjoint from every unread byte. Complete each suffix before reusing
    // the pool for the next one. Small prefixes use the existing reverse loop.
    const ExpandSuffix = struct {
        encoding: LayerNvmeTable.PackedRows,
        streams: []const u8,
        scales: []const u8,
        out: []u8,
        row_bytes: usize,
        failed: std.atomic.Value(bool) = .init(false),

        fn expand(ctx: *@This(), start: usize, end: usize) void {
            var row: [256]f32 = undefined;
            for (start..end) |i| {
                decodeFitq2Row(ctx.encoding, ctx.streams, ctx.scales, ctx.row_bytes, i, &row) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                const dst = ctx.out[i * 512 ..][0..512];
                for (row, 0..) |v, j| {
                    const half: f16 = @floatCast(v);
                    std.mem.writeInt(u16, dst[j * 2 ..][0..2], @bitCast(half), .little);
                }
            }
        }
    };

    pub const ProjectionStats = struct {
        parallel: bool = false,
        requested_workers: usize = 0,
        parallel_rows: usize = 0,
        workers: usize = 0,
        cache: bool,
        reset: bool,
        io: std.Io,
        hits: usize = 0,
        gather_us: i96 = 0,
        expand_us: i96 = 0,
    };

    pub fn project(self: *EngramNvmeStore, slot: usize, row_ids: []const u64, out_q: []u8, out_sc: []u8, stats: ?*ProjectionStats) !void {
        if (slot >= self.tables.len) return error.InvalidTableIndex;
        const tbl = &(self.tables[slot] orelse return error.MissingEngramWeights);
        if (row_ids.len >= 2 and tbl.hasAnyMiss(row_ids)) self.ensureIoPool(slot);
        try self.gatherProjectionRowsNoInit(slot, row_ids, out_q, out_sc, stats);
    }

    fn gatherProjectionRowsNoInit(self: *EngramNvmeStore, slot: usize, row_ids: []const u64, out_q: []u8, out_sc: []u8, stats: ?*ProjectionStats) !void {
        if (slot >= self.tables.len) return error.InvalidTableIndex;
        const tbl = &(self.tables[slot] orelse return error.MissingEngramWeights);
        const packed_rows = tbl.packed_rows orelse return self.gatherRowsNoInit(slot, row_ids, out_q, out_sc);
        const fp16_row_bytes = tbl.projectionRowBytes();
        if (out_q.len != row_ids.len * fp16_row_bytes or out_sc.len != row_ids.len * 2) return error.LengthMismatch;
        for (row_ids) |row| if (row >= tbl.total_rows) return error.IndexOutOfRange;

        const cached = if (stats) |stx| stx.cache else false;
        if (cached) {
            try tbl.enableExpanded(131072);
            if (stats.?.reset) @memset(tbl.expanded_tags, EMPTY_TAG);
        }
        const packed_row_bytes = tbl.head_dim;
        const streams = out_q[0 .. row_ids.len * packed_row_bytes];
        const start = if (stats) |x| std.Io.Timestamp.now(x.io, .awake) else undefined;
        try self.gatherRowsNoInit(slot, row_ids, streams, out_sc);
        const gathered = if (stats) |x| std.Io.Timestamp.now(x.io, .awake) else undefined;
        // Expand in reverse so FP16 writes cannot clobber any earlier packed row.
        var i = row_ids.len;
        if (stats) |meter| {
            if (meter.parallel and !cached and fp16_row_bytes == 512 and packed_row_bytes < 512) {
                if (self.expansionPool(slot, meter.requested_workers)) |pool| {
                    while (i >= 1024 and pool.num_threads > 1) {
                        const begin = (i * packed_row_bytes + 511) / 512;
                        if (i - begin < 512) break;
                        var ctx: ExpandSuffix = .{
                            .encoding = packed_rows,
                            .streams = streams[begin * packed_row_bytes .. i * packed_row_bytes],
                            .scales = out_sc[begin * 2 .. i * 2],
                            .out = out_q[begin * 512 .. i * 512],
                            .row_bytes = packed_row_bytes,
                        };
                        pool.parallelForStatic(i - begin, &ctx, ExpandSuffix.expand);
                        if (ctx.failed.load(.acquire)) return error.InvalidEngramExpansion;
                        meter.parallel_rows += i - begin;
                        meter.workers = pool.num_threads;
                        i = begin;
                    }
                }
            }
        }
        while (i > 0) {
            i -= 1;
            const expanded = out_q[i * fp16_row_bytes ..][0..fp16_row_bytes];
            const index: usize = if (cached) @intCast((row_ids[i] *% 0x9e3779b97f4a7c15) >> @intCast(64 - @ctz(tbl.expanded_tags.len))) else 0;
            if (cached and tbl.expanded_tags[index] == row_ids[i]) {
                @memcpy(expanded, tbl.expanded_data[index * fp16_row_bytes ..][0..fp16_row_bytes]);
                stats.?.hits += 1;
                continue;
            }
            try decodeFitq2Row(packed_rows, streams, out_sc, packed_row_bytes, i, packed_rows.row_fp32);
            f32SliceToF16LeBytes(packed_rows.row_fp32, expanded);
            if (cached) {
                @memcpy(tbl.expanded_data[index * fp16_row_bytes ..][0..fp16_row_bytes], expanded);
                tbl.expanded_tags[index] = row_ids[i];
            }
        }
        if (stats) |x| {
            x.gather_us = @divTrunc(start.durationTo(gathered).nanoseconds, 1000);
            x.expand_us = @divTrunc(gathered.durationTo(std.Io.Timestamp.now(x.io, .awake)).nanoseconds, 1000);
        }
    }

    fn f32SliceToF16LeBytes(src: []const f32, dst: []u8) void {
        var col: usize = 0;
        while (col + 8 <= src.len) : (col += 8) {
            const v: @Vector(8, f32) = src[col..][0..8].*;
            const h: @Vector(8, f16) = @floatCast(v);
            const bits: u128 = @bitCast(h);
            std.mem.writeInt(u128, dst[col * 2 ..][0..16], bits, .little);
        }
        while (col < src.len) : (col += 1) {
            const half: f16 = @floatCast(src[col]);
            std.mem.writeInt(u16, dst[col * 2 ..][0..2], @bitCast(half), .little);
        }
    }

    pub const GatherReq = struct {
        slot: usize,
        row_ids: []const u64,
        out_q: []u8,
        out_sc: []u8,
        stage_projection: bool = false,
    };

    /// Gathers several Engram layers at the same time using a persistent worker pool (`multi_pool`)
    /// and pre-initialized per-layer I/O pools on the caller thread. Cache-hit-only requests run
    /// inline with zero wakeup overhead.
    /// Output bytes are the same as calling `gatherRows` for each request in turn.
    pub fn gatherRowsMulti(self: *EngramNvmeStore, reqs: []const GatherReq) !void {
        if (reqs.len == 0) return;
        for (reqs, 0..) |a, i| for (reqs[i + 1 ..]) |b| std.debug.assert(a.slot != b.slot);
        const n = @min(reqs.len, MAX_ENGRAM_LAYERS);

        // Pre-initialize per-layer pools on the caller thread only for requests with cache misses,
        // so all-hit steps never spawn/retain worker threads and workers never race on allocator.
        var miss_idx: [MAX_ENGRAM_LAYERS]usize = undefined;
        var n_miss_reqs: usize = 0;
        for (reqs[0..n], 0..) |r, i| {
            if (r.slot < self.tables.len) {
                if (self.tables[r.slot]) |*tbl| {
                    if (tbl.hasAnyMiss(r.row_ids)) {
                        if (r.row_ids.len >= 2) self.ensureIoPool(r.slot);
                        miss_idx[n_miss_reqs] = i;
                        n_miss_reqs += 1;
                    }
                    continue;
                }
            }
            miss_idx[n_miss_reqs] = i;
            n_miss_reqs += 1;
        }

        const runOne = struct {
            fn call(store: *EngramNvmeStore, r: GatherReq) !void {
                if (r.stage_projection) {
                    try store.gatherProjectionRowsNoInit(r.slot, r.row_ids, r.out_q, r.out_sc, null);
                } else {
                    try store.gatherRowsNoInit(r.slot, r.row_ids, r.out_q, r.out_sc);
                }
            }
        }.call;

        if (n_miss_reqs <= 1) {
            for (reqs[0..n]) |r| try runOne(self, r);
            return;
        }

        // Handle cache-hit-only requests inline first (zero wakeup overhead).
        var is_miss: [MAX_ENGRAM_LAYERS]bool = @splat(false);
        for (miss_idx[0..n_miss_reqs]) |idx| is_miss[idx] = true;
        for (reqs[0..n], 0..) |r, i| {
            if (!is_miss[i]) try runOne(self, r);
        }

        const Job = struct {
            store: *EngramNvmeStore,
            req: GatherReq,
            err: ?anyerror = null,
        };
        var jobs: [MAX_ENGRAM_LAYERS]Job = undefined;
        for (miss_idx[0..n_miss_reqs], 0..) |idx, ji| {
            jobs[ji] = .{ .store = self, .req = reqs[idx] };
        }

        if (self.multi_pool == null) {
            self.multi_pool = pool_mod.ThreadPool.init(self.allocator, MAX_ENGRAM_LAYERS - 1) catch null;
        }
        if (self.multi_pool) |mp| {
            const Ctx = struct {
                items: []Job,
                fn work(ctx: *@This(), start: usize, end: usize) void {
                    for (ctx.items[start..end]) |*j| {
                        runOne(j.store, j.req) catch |e| {
                            j.err = e;
                        };
                    }
                }
            };
            var ctx = Ctx{ .items = jobs[0..n_miss_reqs] };
            mp.parallelFor(n_miss_reqs, 1, &ctx, Ctx.work);
        } else {
            for (jobs[0..n_miss_reqs]) |*j| {
                runOne(j.store, j.req) catch |e| {
                    j.err = e;
                };
            }
        }
        for (jobs[0..n_miss_reqs]) |j| if (j.err) |e| return e;
    }
};

/// Reads `[offset, offset + nbytes)` from `path` via `pread` without mmap-ing large shards.
pub fn preadFileRangeAlloc(allocator: std.mem.Allocator, path: []const u8, offset: u64, nbytes: usize) ![]u8 {
    const fd = try LayerNvmeTable.openReadOnlyNoReadahead(path);
    defer LayerNvmeTable.closeFd(fd);
    const out = try allocator.alloc(u8, nbytes);
    errdefer allocator.free(out);
    if (nbytes > 0) try preadExact(fd, out, offset);
    return out;
}

pub const EngramRuntimeData = struct {
    tmap: CompressedTokenMap,
    layout: EngramLayout,
    nvme: EngramNvmeStore,

    pub fn openFitq2(
        allocator: std.mem.Allocator,
        mc: *const model_config.ModelConfig,
        container: *const fitq2.Container,
        model_dir: []const u8,
        tokenizer_path: ?[]const u8,
    ) !EngramRuntimeData {
        const default_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(default_path);
        var tokenizer = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tokenizer_path orelse default_path);
        defer tokenizer.deinit();
        var tmap = try buildCompressedTokenMap(allocator, &tokenizer);
        errdefer tmap.deinit(allocator);
        const layout = try EngramLayout.fromConfig(mc, &tmap);
        var nvme = EngramNvmeStore.init(allocator);
        errdefer nvme.deinit();
        for (layout.layers[0..layout.n_layers], 0..) |layer, slot| {
            var name_buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "layers.{d}.engram.embed.weight", .{layer.layer_id});
            try nvme.registerFitq2Table(slot, container, model_dir, name, layer.num_embeddings, layout.head_dim);
        }
        return .{ .tmap = tmap, .layout = layout, .nvme = nvme };
    }

    pub fn deinit(self: *EngramRuntimeData) void {
        self.tmap.deinit(self.nvme.allocator);
        self.nvme.deinit();
    }
};

// ---------------------------------------------------------------------------
// 5. CPU f64 Reference Oracle (Parity Gate 1)
// ---------------------------------------------------------------------------

pub fn dequantMxfp8RowF64(q_row: []const u8, sc_row: []const u8, out_f64: []f64) void {
    const hd = q_row.len;
    const gs: usize = 32;
    std.debug.assert(out_f64.len == hd and sc_row.len == hd / gs);
    for (0..hd / gs) |g| {
        const sc: f64 = mxfp.ue8m0OcpToF32(sc_row[g]);
        for (0..gs) |k| {
            const qv: f64 = mxfp.fp8E4m3ToF32(q_row[g * gs + k]);
            out_f64[g * gs + k] = qv * sc;
        }
    }
}

pub fn engramGateAddF64(
    res_io: []f64, // [M, hc_mult, D]
    kv_in: []const f64, // [M, (hc_mult + 1) * D]
    qk_weight: []const f64, // [hc_mult, D]
    token_mask: ?[]const bool,
    m_tokens: usize,
    hc_mult: usize,
    hidden: usize,
    rms_eps: f64,
    clamp_val: f64,
) void {
    const inv_sqrt_dim = 1.0 / @sqrt(@as(f64, @floatFromInt(hidden)));
    const kv_stride = (hc_mult + 1) * hidden;
    for (0..m_tokens) |m| {
        const active = if (token_mask) |tm| tm[m] else true;
        const val = kv_in[m * kv_stride + hc_mult * hidden ..][0..hidden];
        for (0..hc_mult) |c| {
            const h_row = res_io[(m * hc_mult + c) * hidden ..][0..hidden];
            const k_row = kv_in[m * kv_stride + c * hidden ..][0..hidden];
            const w_row = qk_weight[c * hidden ..][0..hidden];

            var gate: f64 = 0.0;
            if (active) {
                var h_sq: f64 = 0.0;
                var k_sq: f64 = 0.0;
                var dot: f64 = 0.0;
                for (0..hidden) |d| {
                    h_sq += h_row[d] * h_row[d];
                    k_sq += k_row[d] * k_row[d];
                    dot += h_row[d] * w_row[d] * k_row[d];
                }
                const rstd_h = 1.0 / @sqrt(h_sq / @as(f64, @floatFromInt(hidden)) + rms_eps);
                const rstd_k = 1.0 / @sqrt(k_sq / @as(f64, @floatFromInt(hidden)) + rms_eps);
                const dnorm = dot * rstd_h * rstd_k * inv_sqrt_dim;
                const mag = @sqrt(@max(@abs(dnorm), clamp_val));
                const signed_sq = if (dnorm < 0.0) -mag else mag;
                gate = 1.0 / (1.0 + @exp(-signed_sq));
            }
            for (0..hidden) |d| {
                h_row[d] += gate * val[d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "deepseek41 engram normalization matches HF tokenizers rules" {
    const allocator = std.testing.allocator;
    var cps = std.ArrayList(u21).empty;
    defer cps.deinit(allocator);
    var u8b = std.ArrayList(u8).empty;
    defer u8b.deinit(allocator);

    try std.testing.expectEqualStrings("the", try normalizeStrForEngram(allocator, " The", &cps, &u8b));
    try std.testing.expectEqualStrings("the", try normalizeStrForEngram(allocator, "THE\n", &cps, &u8b));
    try std.testing.expectEqualStrings(" ", try normalizeStrForEngram(allocator, "   ", &cps, &u8b));
    try std.testing.expectEqualStrings("cafe", try normalizeStrForEngram(allocator, "Café", &cps, &u8b));
    try std.testing.expectEqualStrings("", try normalizeStrForEngram(allocator, "া", &cps, &u8b));
    try std.testing.expectEqualStrings("\x1c", try normalizeStrForEngram(allocator, "\x1c", &cps, &u8b));
}

test "deepseek41 engram primes and PCG64 multipliers match official inference/engram.py" {
    const allocator = std.testing.allocator;
    // Construct a minimal synthetic tokenizer JSON matching vocab size = 4
    const tok_json =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"<s>":0,"</s>":1,"<pad>":2," The":3,"the":4},"merges":[]},"added_tokens":[{"id":0,"content":"<s>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<pad>","special":true}]}
    ;
    var tok = try tokenizer_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();
    var tmap = try buildCompressedTokenMap(allocator, &tok);
    defer tmap.deinit(allocator);
    // " The" and "the" collapse to the same compressed id -> 4 unique ids total
    try std.testing.expectEqual(@as(u32, 4), tmap.compressed_vocab_size);
    try std.testing.expectEqual(tmap.lookup[3], tmap.lookup[4]);

    // Check deterministic primes & PCG64 multipliers directly for DeepSeek-V4.1 Flash values (vocab=99092)
    var p: u64 = 15_999_999;
    var sum_l1: u64 = 0;
    for (0..24) |_| {
        p += 1;
        while (!isPrimeU64(p)) : (p += 1) {}
        sum_l1 += p;
    }
    try std.testing.expectEqual(@as(u64, 384_006_168), sum_l1);
    var sum_l14: u64 = 0;
    for (0..24) |_| {
        p += 1;
        while (!isPrimeU64(p)) : (p += 1) {}
        sum_l14 += p;
    }
    try std.testing.expectEqual(@as(u64, 384_016_682), sum_l14);

    // PCG64 multipliers for layer 1 & layer 14 with compressed_vocab_size=99092
    const comp_v: u64 = 99_092;
    const bound: u64 = (@as(u64, std.math.maxInt(i64)) / comp_v) / 2;
    var rng1 = NumpyPcg64.init(10007 * 1);
    const exp_l1 = [_]i64{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 };
    for (exp_l1) |ev| {
        const got: i64 = @intCast(rng1.nextBoundedU64(bound) * 2 + 1);
        try std.testing.expectEqual(ev, got);
    }
    var rng14 = NumpyPcg64.init(10007 * 14);
    const exp_l14 = [_]i64{ 67716810739261, 51510806800915, 30921347202721, 82619226485591 };
    for (exp_l14) |ev| {
        const got: i64 = @intCast(rng14.nextBoundedU64(bound) * 2 + 1);
        try std.testing.expectEqual(ev, got);
    }
}

test "deepseek41 NgramHashState handles DEAD spans, decode continuation, and MTP truncate" {
    const allocator = std.testing.allocator;
    const tok_json =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"<s>":0,"</s>":1,"<pad>":2,"a":3,"b":4,"c":5},"merges":[]},"added_tokens":[{"id":0,"content":"<s>","special":true},{"id":1,"content":"</s>","special":true},{"id":2,"content":"<pad>","special":true}]}
    ;
    var tok = try tokenizer_mod.BpeTokenizer.loadFromSlice(allocator, tok_json);
    defer tok.deinit();
    var tmap = try buildCompressedTokenMap(allocator, &tok);
    defer tmap.deinit(allocator);

    var mc = model_config.defaultsForArch(.deepseek41);
    mc.engram_layer_mask = (@as(u64, 1) << 1);
    mc.engram_layer_ids = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
    mc.engram_layer_ids_len = 1;
    mc.engram_max_ngram_size = 4;
    mc.engram_n_heads = 2;
    mc.engram_head_dim = 32;
    mc.engram_vocab_size = 100;
    mc.engram_pad_token_id = 2;
    mc.engram_compressed_vocab_size = tmap.compressed_vocab_size;

    const layout = try EngramLayout.fromConfig(&mc, &tmap);
    const n_cols = layout.layers[0].n_hash_cols; // 6

    var hs_full = NgramHashState.init(allocator);
    defer hs_full.deinit();
    const out_full = try allocator.alloc(u64, 4 * n_cols);
    defer allocator.free(out_full);
    try hs_full.computeLayerHashes(&layout, &tmap, &.{ 3, 4, 5, 3 }, 0, &.{ true, false, true, true }, 0, out_full);

    // Token at index 2 follows DEAD index 1: its bigram/trigram hashes must match a fresh sequence [3, 5] at index 1 where shift>=1 sees pad!
    var hs_split = NgramHashState.init(allocator);
    defer hs_split.deinit();
    const out_pf = try allocator.alloc(u64, 3 * n_cols);
    defer allocator.free(out_pf);
    try hs_split.computeLayerHashes(&layout, &tmap, &.{ 3, 4, 5 }, 0, &.{ true, false, true }, 0, out_pf);
    const out_dec = try allocator.alloc(u64, n_cols);
    defer allocator.free(out_dec);
    try hs_split.computeLayerHashes(&layout, &tmap, &.{3}, 3, null, 0, out_dec);
    try std.testing.expectEqualSlices(u64, out_full[0 .. 3 * n_cols], out_pf);
    try std.testing.expectEqualSlices(u64, out_full[3 * n_cols ..][0..n_cols], out_dec);

    // Truncate (simulating MTP reject of token 3) and re-verify token 4 gives identical clean continuation
    hs_split.truncate(3);
    try hs_split.computeLayerHashes(&layout, &tmap, &.{4}, 3, null, 0, out_dec);
    var hs_clean = NgramHashState.init(allocator);
    defer hs_clean.deinit();
    const out_clean = try allocator.alloc(u64, 4 * n_cols);
    defer allocator.free(out_clean);
    try hs_clean.computeLayerHashes(&layout, &tmap, &.{ 3, 4, 5, 4 }, 0, &.{ true, false, true, true }, 0, out_clean);
    try std.testing.expectEqualSlices(u64, out_clean[3 * n_cols ..][0..n_cols], out_dec);
}

test "deepseek41 EngramNvmeStore gathers exact MXFP8 weight and scale bytes with cache hits" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const io = std.Io.Threaded.global_single_threaded.io();
    const pat = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    var w_bytes: [256]u8 = undefined;
    for (0..w_bytes.len) |bi| w_bytes[bi] = pat[bi & 3];
    const s_bytes = [_]u8{ 125, 127, 128, 130, 124, 126, 129, 131 }; // 4 rows x 2 scales
    {
        var f = try tmp.dir.createFile(io, "engram_test.bin", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, &w_bytes);
        try f.writeStreamingAll(io, &s_bytes);
    }
    const path = try tmp.dir.realPathFileAlloc(io, "engram_test.bin", allocator);
    defer allocator.free(path);

    var store = EngramNvmeStore.init(allocator);
    defer store.deinit();
    try store.registerLayerTable(0, path, 0, path, w_bytes.len, 4, 64, 2);

    var out_q: [3 * 64]u8 = undefined;
    var out_sc: [3 * 2]u8 = undefined;
    try store.gatherRows(0, &.{ 2, 0, 2 }, &out_q, &out_sc);
    try std.testing.expectEqualSlices(u8, w_bytes[2 * 64 ..][0..64], out_q[0..64]);
    try std.testing.expectEqualSlices(u8, w_bytes[0..64], out_q[64..128]);
    try std.testing.expectEqualSlices(u8, w_bytes[2 * 64 ..][0..64], out_q[128..192]);
    try std.testing.expectEqualSlices(u8, s_bytes[2 * 2 ..][0..2], out_sc[0..2]);
    try std.testing.expectEqualSlices(u8, s_bytes[0..2], out_sc[2..4]);
    try std.testing.expectEqual(@as(u64, 2), store.tables[0].?.cache_misses);
    try std.testing.expectEqual(@as(u64, 1), store.tables[0].?.cache_hits);

    var partial_mc = model_config.ModelConfig{};
    partial_mc.engram_layer_mask = @as(u64, 1) << 1;
    const tok_json2 =
        \\{"version":"1.0","model":{"type":"BPE","vocab":{"<s>":0,"</s>":1,"<pad>":2},"merges":[]}}
    ;
    var tok2 = try tokenizer_mod.BpeTokenizer.loadFromSlice(allocator, tok_json2);
    defer tok2.deinit();
    var tmap2 = try buildCompressedTokenMap(allocator, &tok2);
    defer tmap2.deinit(allocator);
    const def_lay = try EngramLayout.fromConfig(&partial_mc, &tmap2);
    try std.testing.expectEqual(ds41_cfg.DeepSeek41Defaults.engram_max_ngram_size, def_lay.max_ngram_size);
    try std.testing.expectEqual(ds41_cfg.DeepSeek41Defaults.engram_n_heads, def_lay.n_heads);
    try std.testing.expectEqual(ds41_cfg.DeepSeek41Defaults.engram_head_dim, def_lay.head_dim);
    try std.testing.expect(def_lay.layers[0].primes[0][0] >= ds41_cfg.DeepSeek41Defaults.engram_vocab_size);
}

test "deepseek41 FITQ2 Engram gathers packed rows from shard offsets" {
    const t = std.testing;
    const allocator = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);
    const rows = 2;
    const width = 256;
    const spec = comptime fitq2.Code.fq6.spec();
    const row_bytes = 4 * @as(usize, spec.W);
    const stream_bytes = rows * row_bytes;
    const data_offset = 8;
    var bytes: [data_offset + stream_bytes + rows * 2]u8 = @splat(0);
    bytes[0] = 0xff;
    std.mem.writeInt(u16, bytes[data_offset + stream_bytes ..][0..2], 0x3800, .little);
    std.mem.writeInt(u16, bytes[data_offset + stream_bytes + 2 ..][0..2], 0x4000, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = &bytes });
    const records = [_]fitq2.Record{.{
        .name = "engram",
        .kind = .packedrow,
        .layer = 1,
        .role = "table",
        .rank = 2,
        .shape = .{ rows, width, 1, 1, 1, 1, 1, 1 },
        .code2 = .fq6,
        .unit = spec.unit64(),
        .refs = &.{
            .{ .name = "streams", .offset = 0, .nbytes = stream_bytes },
            .{ .name = "scale", .offset = stream_bytes, .nbytes = rows * 2 },
        },
    }};
    var fixture: fitq2.Container = undefined;
    fixture.head.records = &records;
    fixture.head.skipped = &.{};
    fixture.head.shards = &.{.{ .file = "table.safetensors", .bytes = bytes.len, .data_offset = data_offset, .sha256 = @splat(0), .group = "engram" }};

    var store = EngramNvmeStore.init(allocator);
    defer store.deinit();
    try store.registerFitq2Table(0, &fixture, dir, "engram", rows, width);
    try t.expectError(error.InvalidEngramTableShape, store.registerFitq2Table(0, &fixture, dir, "engram", rows, 128));
    var streams: [3 * row_bytes]u8 = undefined;
    var scales: [3 * 2]u8 = undefined;
    var scratch: [width]f32 = undefined;
    var gathered: [3 * width]f16 = undefined;
    try t.expectError(error.IndexOutOfRange, store.gatherFitq2Rows(0, &.{ 1, 0, 2 }, &streams, &scales, &scratch, &gathered));
    try store.gatherFitq2Rows(0, &.{ 1, 0, 1 }, &streams, &scales, &scratch, &gathered);
    for ([_]f32{ 2, 0.5, 2 }, 0..) |scale, row| {
        const want: f16 = @floatCast(fitq2.weight(spec, 0, spec.unit32(), scale));
        for (gathered[row * width ..][0..width]) |value| try t.expectEqual(want, value);
    }
    try t.expectEqual(@as(u64, 2), store.tables[0].?.cache_misses);
    try store.gatherFitq2Rows(0, &.{ 1, 0, 1 }, &streams, &scales, &scratch, &gathered);
    try t.expectEqual(@as(u64, 4), store.tables[0].?.cache_hits);

    const tbl = &store.tables[0].?;
    try t.expectEqual(@as(usize, width), tbl.projectionRowWidth());
    try t.expectEqual(@as(usize, width * 2), tbl.projectionRowBytes());
    var staged: [3 * width * 2]u8 = @splat(0xAB);
    try t.expectError(error.IndexOutOfRange, store.gatherProjectionRows(0, &.{ 1, 0, 2 }, &staged, &scales));
    for (staged) |v| try t.expectEqual(@as(u8, 0xAB), v);
    try t.expectError(error.LengthMismatch, store.gatherProjectionRows(0, &.{ 1, 0, 1 }, staged[1..], &scales));
    try store.gatherRowsMulti(&.{.{ .slot = 0, .row_ids = &.{ 1, 0, 1 }, .out_q = &staged, .out_sc = &scales, .stage_projection = true }});
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&gathered), &staged);
    try t.expectEqual(@as(u64, 7), tbl.cache_hits);
    try t.expectError(error.InvalidEngramCacheSize, tbl.enableExpanded(3));
    try tbl.enableExpanded(2);
    var stats: EngramNvmeStore.ProjectionStats = .{ .cache = true, .reset = true, .io = io };
    for ([_]usize{ 1, 3, 1 }, 0..) |hits, j| {
        stats.reset = j != 1;
        stats.hits = 0;
        @memset(&staged, 0xAB);
        try store.project(0, &.{ 1, 0, 1 }, &staged, &scales, &stats);
        try t.expectEqual(hits, stats.hits);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&gathered), &staged);
    }

    // Odd lengths exercise partial suffixes and the in-place boundary.
    const many = try allocator.alloc(u64, 8195);
    defer allocator.free(many);
    for (many, 0..) |*id, j| id.* = (j ^ (j >> 3)) & 1;
    const wide_sc = try allocator.alloc(u8, many.len * 2);
    defer allocator.free(wide_sc);
    const wide_out = try allocator.alloc(u8, many.len * 512);
    defer allocator.free(wide_out);
    const serial = try allocator.alloc(u8, wide_out.len);
    defer allocator.free(serial);
    for ([_]usize{ 1023, 1024, 4095, 8195 }) |n| {
        const ids = many[0..n];
        const sc = wide_sc[0 .. n * 2];
        const dst = wide_out[0 .. n * 512];
        try store.project(0, ids, serial[0..dst.len], sc, null);
        @memset(dst, 0xa5);
        var meter: EngramNvmeStore.ProjectionStats = .{ .parallel = true, .cache = false, .reset = true, .io = io };
        try store.project(0, ids, dst, sc, &meter);
        try t.expectEqualSlices(u8, serial[0..dst.len], dst);
        try t.expectEqual(n >= 1024, meter.parallel_rows > 0);
        try t.expect(n - meter.parallel_rows < 1024);
        if (n == many.len) {
            const baseline = meter.workers;
            for ([_]usize{ 24, 48, 48, 24, 0 }) |requested| {
                meter.requested_workers = requested;
                meter.parallel_rows = 0;
                meter.workers = 0;
                @memset(dst, 0x5a);
                try store.project(0, ids, dst, sc, &meter);
                try t.expectEqualSlices(u8, serial[0..dst.len], dst);
                try t.expectEqual(baseline, store.io_pools[0].?.num_threads);
                try t.expect(meter.workers >= baseline and meter.workers <= @max(requested, baseline));
            }
        }
    }
}

test "deepseek41 EngramNvmeStore gatherRowsMulti matches per-layer gatherRows" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    const n_rows = 64;
    const hd = 64;
    const ns = 2;
    var w_bytes: [n_rows * hd]u8 = undefined;
    var s_bytes: [n_rows * ns]u8 = undefined;
    for (&w_bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    for (&s_bytes, 0..) |*b, i| b.* = @truncate(120 + i % 13);
    {
        var f = try tmp.dir.createFile(io, "engram_multi.bin", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, &w_bytes);
        try f.writeStreamingAll(io, &s_bytes);
    }
    const path = try tmp.dir.realPathFileAlloc(io, "engram_multi.bin", allocator);
    defer allocator.free(path);

    var a = EngramNvmeStore.init(allocator);
    defer a.deinit();
    var b = EngramNvmeStore.init(allocator);
    defer b.deinit();
    for (0..2) |slot| {
        try a.registerLayerTable(slot, path, 0, path, w_bytes.len, n_rows, hd, ns);
        try b.registerLayerTable(slot, path, 0, path, w_bytes.len, n_rows, hd, ns);
    }
    const ids0 = [_]u64{ 3, 17, 3, 40, 63, 0, 22, 9 };
    const ids1 = [_]u64{ 5, 5, 61, 2, 33, 47, 18, 11, 29 };
    var q0a: [ids0.len * hd]u8 = undefined;
    var s0a: [ids0.len * ns]u8 = undefined;
    var q1a: [ids1.len * hd]u8 = undefined;
    var s1a: [ids1.len * ns]u8 = undefined;
    try a.gatherRows(0, &ids0, &q0a, &s0a);
    try a.gatherRows(1, &ids1, &q1a, &s1a);
    var q0b: [ids0.len * hd]u8 = undefined;
    var s0b: [ids0.len * ns]u8 = undefined;
    var q1b: [ids1.len * hd]u8 = undefined;
    var s1b: [ids1.len * ns]u8 = undefined;
    try b.gatherRowsMulti(&.{
        .{ .slot = 0, .row_ids = &ids0, .out_q = &q0b, .out_sc = &s0b },
        .{ .slot = 1, .row_ids = &ids1, .out_q = &q1b, .out_sc = &s1b },
    });
    try std.testing.expectEqualSlices(u8, &q0a, &q0b);
    try std.testing.expectEqualSlices(u8, &s0a, &s0b);
    try std.testing.expectEqualSlices(u8, &q1a, &q1b);
    try std.testing.expectEqualSlices(u8, &s1a, &s1b);
    for (ids1, 0..) |rid, i| try std.testing.expectEqualSlices(u8, w_bytes[rid * hd ..][0..hd], q1b[i * hd ..][0..hd]);
}

test "deepseek41 EngramNvmeStore 2-way cache handles set collisions and sorted multi-miss coalescing" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const io = std.Io.Threaded.global_single_threaded.io();
    const n_rows: usize = 512;
    const hd: usize = 64;
    const ns: usize = 2;
    var w_bytes: [n_rows * hd]u8 = undefined;
    var s_bytes: [n_rows * ns]u8 = undefined;
    for (0..n_rows) |r| {
        for (0..hd) |c| w_bytes[r * hd + c] = @truncate((r * 17 + c) & 0xff);
        for (0..ns) |c| s_bytes[r * ns + c] = @truncate((100 + r * 3 + c) & 0xff);
    }
    {
        var f = try tmp.dir.createFile(io, "engram_2way.bin", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, &w_bytes);
        try f.writeStreamingAll(io, &s_bytes);
    }
    const path = try tmp.dir.realPathFileAlloc(io, "engram_2way.bin", allocator);
    defer allocator.free(path);

    // 2 buckets = 1 single 2-way set: every row hashes to set 0, verifying 2-way retention + round-robin eviction.
    var store = EngramNvmeStore.init(allocator);
    defer store.deinit();
    try store.registerLayerTableWithBuckets(0, path, 0, path, w_bytes.len, n_rows, hd, ns, 2);

    var out_q: [300 * hd]u8 = undefined;
    var out_sc: [300 * ns]u8 = undefined;

    // 2 distinct rows fit in the single 2-way set without evicting each other.
    try store.gatherRows(0, &.{ 5, 19 }, out_q[0 .. 2 * hd], out_sc[0 .. 2 * ns]);
    try store.gatherRows(0, &.{ 19, 5 }, out_q[0 .. 2 * hd], out_sc[0 .. 2 * ns]);
    try std.testing.expectEqual(@as(u64, 2), store.tables[0].?.cache_misses);
    try std.testing.expectEqual(@as(u64, 2), store.tables[0].?.cache_hits);

    // Small batch (< 256) uses fast paired path.
    const multi_rids = [_]u64{ 31, 0, 2, 1, 29, 3, 28, 30, 10, 11, 12, 1 };
    try store.gatherRows(0, &multi_rids, out_q[0 .. multi_rids.len * hd], out_sc[0 .. multi_rids.len * ns]);
    for (multi_rids, 0..) |rid, i| {
        const exp_w = w_bytes[@as(usize, @intCast(rid)) * hd ..][0..hd];
        const exp_s = s_bytes[@as(usize, @intCast(rid)) * ns ..][0..ns];
        try std.testing.expectEqualSlices(u8, exp_w, out_q[i * hd ..][0..hd]);
        try std.testing.expectEqualSlices(u8, exp_s, out_sc[i * ns ..][0..ns]);
    }

    // Large batch (>= 256) triggers ascending rid sort + contiguous coalescing (including adjacent runs).
    var large_rids: [300]u64 = undefined;
    for (0..300) |li| large_rids[li] = @intCast(330 - li);
    try store.gatherRows(0, &large_rids, &out_q, &out_sc);
    for (large_rids, 0..) |rid, i| {
        const exp_w = w_bytes[@as(usize, @intCast(rid)) * hd ..][0..hd];
        const exp_s = s_bytes[@as(usize, @intCast(rid)) * ns ..][0..ns];
        try std.testing.expectEqualSlices(u8, exp_w, out_q[i * hd ..][0..hd]);
        try std.testing.expectEqualSlices(u8, exp_s, out_sc[i * ns ..][0..ns]);
    }
}

test "deepseek41 engram f32SliceToF16LeBytes matches scalar floatCast bit-for-bit" {
    const src = [_]f32{ 0.0, -0.0, 1.0, -1.5, 3.1415927, 65504.0, -65504.0, 0.00006103515625, 0.125, -42.25, 1e-6 };
    for ([_]usize{ 0, 1, 7, 8, 9, src.len }) |len| {
        var got: [src.len * 2]u8 = @splat(0);
        var exp: [src.len * 2]u8 = @splat(0);
        EngramNvmeStore.f32SliceToF16LeBytes(src[0..len], got[0 .. len * 2]);
        for (src[0..len], 0..) |v, i| {
            const h: f16 = @floatCast(v);
            std.mem.writeInt(u16, exp[i * 2 ..][0..2], @bitCast(h), .little);
        }
        try std.testing.expectEqualSlices(u8, exp[0 .. len * 2], got[0 .. len * 2]);
    }
}

test "deepseek41 EngramNvmeStore gatherRowsMulti pre-inits pools and skips multi_pool on hits" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const rows: usize = 32;
    const hd: usize = 64;
    const ns: usize = 2;
    var w_bytes: [rows * hd]u8 = undefined;
    var s_bytes: [rows * ns]u8 = undefined;
    for (0..w_bytes.len) |i| w_bytes[i] = @truncate(i *% 29 +% 7);
    for (0..s_bytes.len) |i| s_bytes[i] = @truncate(i *% 11 +% 3);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "w.bin", .data = &w_bytes });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "s.bin", .data = &s_bytes });
    const w_path = try tmp.dir.realPathFileAlloc(std.testing.io, "w.bin", allocator);
    defer allocator.free(w_path);
    const s_path = try tmp.dir.realPathFileAlloc(std.testing.io, "s.bin", allocator);
    defer allocator.free(s_path);

    var store = EngramNvmeStore.init(allocator);
    defer store.deinit();
    try store.registerLayerTableWithBuckets(0, w_path, 0, s_path, 0, rows, hd, ns, 64);
    try store.registerLayerTableWithBuckets(1, w_path, 0, s_path, 0, rows, hd, ns, 64);

    // Populate caches via multi-layer gather: pre-inits both io_pools and creates multi_pool.
    const ids0 = [_]u64{ 1, 3, 5, 7 };
    const ids1 = [_]u64{ 2, 4, 6, 8 };
    var q0: [ids0.len * hd]u8 = undefined;
    var s0: [ids0.len * ns]u8 = undefined;
    var q1: [ids1.len * hd]u8 = undefined;
    var s1: [ids1.len * ns]u8 = undefined;
    try store.gatherRowsMulti(&.{
        .{ .slot = 0, .row_ids = &ids0, .out_q = &q0, .out_sc = &s0 },
        .{ .slot = 1, .row_ids = &ids1, .out_q = &q1, .out_sc = &s1 },
    });
    try std.testing.expect(store.io_pools[0] != null);
    try std.testing.expect(store.io_pools[1] != null);
    const mp_ptr = store.multi_pool;
    try std.testing.expect(mp_ptr != null);

    // Warm repeat: all hits run inline with exact bytes and reuse the same multi_pool pointer.
    var q0b: [ids0.len * hd]u8 = undefined;
    var s0b: [ids0.len * ns]u8 = undefined;
    var q1b: [ids1.len * hd]u8 = undefined;
    var s1b: [ids1.len * ns]u8 = undefined;
    try store.gatherRowsMulti(&.{
        .{ .slot = 0, .row_ids = &ids0, .out_q = &q0b, .out_sc = &s0b },
        .{ .slot = 1, .row_ids = &ids1, .out_q = &q1b, .out_sc = &s1b },
    });
    try std.testing.expectEqualSlices(u8, &q0, &q0b);
    try std.testing.expectEqualSlices(u8, &s0, &s0b);
    try std.testing.expectEqualSlices(u8, &q1, &q1b);
    try std.testing.expectEqualSlices(u8, &s1, &s1b);
    try std.testing.expectEqual(mp_ptr, store.multi_pool);

    // Cold all-hit store verifies multi_pool is never even allocated when all rows hit cache.
    var store2 = EngramNvmeStore.init(allocator);
    defer store2.deinit();
    try store2.registerLayerTableWithBuckets(0, w_path, 0, s_path, 0, rows, hd, ns, 64);
    try store2.registerLayerTableWithBuckets(1, w_path, 0, s_path, 0, rows, hd, ns, 64);
    for (ids0, 0..) |id, i| try store2.gatherRows(0, &.{id}, q0[i * hd ..][0..hd], s0[i * ns ..][0..ns]);
    for (ids1, 0..) |id, i| try store2.gatherRows(1, &.{id}, q1[i * hd ..][0..hd], s1[i * ns ..][0..ns]);
    try store2.gatherRowsMulti(&.{
        .{ .slot = 0, .row_ids = &ids0, .out_q = &q0b, .out_sc = &s0b },
        .{ .slot = 1, .row_ids = &ids1, .out_q = &q1b, .out_sc = &s1b },
    });
    try std.testing.expect(store2.multi_pool == null);
    try std.testing.expect(store2.io_pools[0] == null);
    try std.testing.expect(store2.io_pools[1] == null);
}

test "deepseek41 Engram cache preserves explicit sizes and can run on a small allocation budget" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try tmp.dir.writeFile(io, .{ .sub_path = "rows", .data = &.{ 41, 17 } });
    const file = try tmp.dir.realPathFileAlloc(io, "rows", t.allocator);
    defer t.allocator.free(file);
    // Smaller than just the large tag array, enough for the small table.
    const mem = try t.allocator.alloc(u8, 4 * 1024 * 1024);
    defer t.allocator.free(mem);
    var fixed = std.heap.FixedBufferAllocator.init(mem);
    var store = EngramNvmeStore.init(fixed.allocator());
    defer store.deinit();
    try store.registerLayerTable(0, file, 0, file, 1, cache_policy.large, 1, 1);
    try t.expectEqual(DEFAULT_CACHE_BUCKETS, store.tables[0].?.cache_buckets);
    try store.registerLayerTableWithBuckets(1, file, 0, file, 1, cache_policy.large, 1, 1, 8);
    try t.expectEqual(8, store.tables[1].?.cache_buckets);
    var q: [1]u8 = undefined;
    var sc: [1]u8 = undefined;
    try store.gatherRows(0, &.{0}, &q, &sc);
    try t.expectEqual(41, q[0]);
    try t.expectEqual(17, sc[0]);
}
