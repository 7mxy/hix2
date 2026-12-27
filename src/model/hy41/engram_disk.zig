//! Disk-backed Engram / PLE memory for Hy4.1-Flash-INT4 (`0 GiB` VRAM).
//!
//! Verified exact match against `vllm-project/vllm`
//! `vllm/models/hy_v4_flash/common/engram.py` and `engram_ops.py`:
//!   - Exact NumPy `SeedSequence` + `PCG64` (`pcg_setseq_128_xsl_rr_64`) +
//!     Lemire bounded-int multiplier generation:
//!       `compressed_vocab_size = max(lookup_table) + 1`
//!       `bound = max(1, (INT64_MAX / compressed_vocab_size) / 2)`
//!       `rng = default_rng(engram_seed + 10007 * layer_id_1based)`
//!       `mult = rng.integers(0, bound, size=max_ngram_size) * 2 + 1`
//!   - `token_map` extends `lookup_table[120818]` -> `vocab_size[120832]` with
//!     `lookup_table[engram_pad_id]`.
//!   - Rolling XOR hash modulo per-order, per-head primes + flat shard offsets.
//!   - Reuses `src/mem/engram_prefetch.zig` (`planPageRuns`, `EngramPrefetchWorker`)
//!     for coalesced async NVMe `io_uring`/`pread` prefetch + bounded userspace LRU.

const std = @import("std");
const builtin = @import("builtin");
const hy_cfg = @import("config.zig");
const prefetch = @import("../../mem/engram_prefetch.zig");

pub const MAX_HASH_COLS: usize = hy_cfg.MAX_ENGRAM_ORDERS * hy_cfg.MAX_ENGRAM_HEADS_PER_ORDER;
pub const DEAD_BUCKET: i32 = -1;
pub const DOC_START_SENTINEL: u32 = std.math.maxInt(u32);

// ---------------------------------------------------------------------------
// 1. Exact NumPy SeedSequence + PCG64 (XSL-RR) + Lemire bounded uint64
// ---------------------------------------------------------------------------

const PCG64_MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

fn ssHashMix(value_in: u32, hash_const: *u32) u32 {
    var value = value_in ^ hash_const.*;
    hash_const.* = hash_const.* *% 0x931e8875;
    value = value *% hash_const.*;
    value ^= value >> 16;
    return value;
}

fn ssMix(x_in: u32, y_in: u32) u32 {
    var result = (0xca01f9dd *% x_in) -% (0x4973f715 *% y_in);
    result ^= result >> 16;
    return result;
}

pub const NumpyPcg64 = struct {
    state: u128,
    inc: u128,
};

/// Exact NumPy `SeedSequence(seed).generate_state(4, dtype=uint64)` + `PCG64` init.
pub fn initNumpyPcg64(seed: u64) NumpyPcg64 {
    var pool = [4]u32{ 0, 0, 0, 0 };
    const e0: u32 = @truncate(seed);
    const e1: u32 = @truncate(seed >> 32);
    const ent_len: usize = if (e1 == 0) 1 else 2;
    var hc: u32 = 0x43b0d7e5;
    for (0..4) |i| {
        const ev: u32 = if (i == 0) e0 else if (i == 1 and ent_len == 2) e1 else 0;
        pool[i] = ssHashMix(ev, &hc);
    }
    for (0..4) |i_src| {
        for (0..4) |i_dst| {
            if (i_src != i_dst) pool[i_dst] = ssMix(pool[i_dst], ssHashMix(pool[i_src], &hc));
        }
    }
    var w8: [8]u32 = undefined;
    var gh: u32 = 0x8b51f9dd;
    for (0..8) |i| {
        var dv = pool[i % 4];
        dv ^= gh;
        gh = gh *% 0x58f38ded;
        dv = dv *% gh;
        dv ^= dv >> 16;
        w8[i] = dv;
    }
    // NumPy generate_state(4, uint64) packs each 64-bit word little-endian, then
    // combines hi/lo pairs as uint128 (verified bit-exact against NumPy 2.4.4).
    const word0: u64 = @as(u64, w8[0]) | (@as(u64, w8[1]) << 32);
    const word1: u64 = @as(u64, w8[2]) | (@as(u64, w8[3]) << 32);
    const word2: u64 = @as(u64, w8[4]) | (@as(u64, w8[5]) << 32);
    const word3: u64 = @as(u64, w8[6]) | (@as(u64, w8[7]) << 32);
    const seed_state: u128 = (@as(u128, word0) << 64) | @as(u128, word1);
    const seed_inc: u128 = (@as(u128, word2) << 64) | @as(u128, word3);
    var rng = NumpyPcg64{
        .state = 0,
        .inc = (seed_inc << 1) | 1,
    };
    stepPcg64(&rng);
    rng.state +%= seed_state;
    stepPcg64(&rng);
    return rng;
}

inline fn stepPcg64(self: *NumpyPcg64) void {
    self.state = self.state *% PCG64_MULT +% self.inc;
}

pub fn nextU64(self: *NumpyPcg64) u64 {
    stepPcg64(self);
    const x: u64 = @truncate((self.state >> 64) ^ self.state);
    const rot: u6 = @truncate(self.state >> 122);
    return std.math.rotr(u64, x, rot);
}

/// Exact NumPy `random_interval` / Lemire `random_bounded_uint64` for `[0, bound)`.
pub fn nextBoundedU64(self: *NumpyPcg64, bound: u64) u64 {
    if (bound <= 1) return 0;
    const rng = bound;
    var m: u128 = @as(u128, nextU64(self)) * @as(u128, rng);
    var leftover: u64 = @truncate(m);
    if (leftover < rng) {
        const threshold: u64 = (0 -% rng) % rng;
        while (leftover < threshold) {
            m = @as(u128, nextU64(self)) * @as(u128, rng);
            leftover = @truncate(m);
        }
    }
    return @truncate(m >> 64);
}

pub fn drawHashMultipliers(
    engram_seed: i64,
    layer_id_1based: u32,
    compressed_vocab_size: u64,
    max_ngram_size: u32,
    out: []i64,
) !void {
    if (compressed_vocab_size == 0) return error.InvalidCompressedVocabSize;
    if (max_ngram_size < 2 or out.len < max_ngram_size) return error.InvalidNgramSize;
    const bound_raw: u64 = (@as(u64, std.math.maxInt(i64)) / compressed_vocab_size) / 2;
    const bound: u64 = @max(@as(u64, 1), bound_raw);
    const seed_i128 = @as(i128, engram_seed) + @as(i128, 10007) * @as(i128, layer_id_1based);
    var rng = initNumpyPcg64(@intCast(seed_i128));
    for (0..max_ngram_size) |i| {
        const drawn = nextBoundedU64(&rng, bound);
        out[i] = @intCast(drawn * 2 + 1);
    }
}

// ---------------------------------------------------------------------------
// 2. Token map & rolling XOR prime-bucket hashing
// ---------------------------------------------------------------------------

pub const EngramHasher = struct {
    allocator: std.mem.Allocator,
    vocab_size: u32,
    pad_token_id: u32,
    pad_compressed_id: i32,
    image_token_id: u32,
    video_token_id: u32,
    max_ngram_size: u32,
    heads_per_order: u32,
    num_layers: u32,
    token_map: []i32,
    multipliers: [hy_cfg.MAX_ENGRAM_LAYERS][hy_cfg.MAX_ENGRAM_ORDERS]i64 = @splat(@splat(0)),
    primes: [hy_cfg.MAX_ENGRAM_LAYERS][MAX_HASH_COLS]u32 = @splat(@splat(0)),
    head_offsets: [hy_cfg.MAX_ENGRAM_LAYERS][MAX_HASH_COLS]u64 = @splat(@splat(0)),
    num_hash_cols: usize,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: *const hy_cfg.Hy41Config,
        lookup_table: []const i32,
    ) !EngramHasher {
        if (lookup_table.len == 0 or lookup_table.len > cfg.vocab_size) return error.InvalidLookupTable;
        if (cfg.engram_pad_id >= lookup_table.len) return error.InvalidPadTokenId;

        var max_val: i32 = 0;
        for (lookup_table) |v| {
            if (v < 0) return error.InvalidLookupTable;
            if (v > max_val) max_val = v;
        }
        const compressed_vocab_size: u64 = @as(u64, @intCast(max_val)) + 1;

        const token_map = try allocator.alloc(i32, cfg.vocab_size);
        errdefer allocator.free(token_map);
        const pad_mapped = lookup_table[cfg.engram_pad_id];
        @memcpy(token_map[0..lookup_table.len], lookup_table);
        for (lookup_table.len..cfg.vocab_size) |i| token_map[i] = pad_mapped;

        var self = EngramHasher{
            .allocator = allocator,
            .vocab_size = cfg.vocab_size,
            .pad_token_id = cfg.engram_pad_id,
            .pad_compressed_id = pad_mapped,
            .image_token_id = cfg.image_token_id,
            .video_token_id = cfg.video_token_id,
            .max_ngram_size = cfg.engram_max_ngram_size,
            .heads_per_order = cfg.engram_n_head_per_ngram,
            .num_layers = cfg.num_engram_layers,
            .token_map = token_map,
            .num_hash_cols = @as(usize, cfg.engram_max_ngram_size - 1) * @as(usize, cfg.engram_n_head_per_ngram),
        };

        for (0..cfg.num_engram_layers) |li| {
            const spec = cfg.engram_layers[li];
            try drawHashMultipliers(
                cfg.engram_seed,
                spec.layer_id_1based,
                compressed_vocab_size,
                cfg.engram_max_ngram_size,
                self.multipliers[li][0..cfg.engram_max_ngram_size],
            );
            var off: u64 = 0;
            for (0..self.num_hash_cols) |hi| {
                const p = spec.primeAtFlat(hi);
                self.primes[li][hi] = p;
                self.head_offsets[li][hi] = off;
                off += p;
            }
        }
        return self;
    }

    pub fn deinit(self: *EngramHasher) void {
        self.allocator.free(self.token_map);
    }

    inline fn mapToken(self: *const EngramHasher, tok: u32) i32 {
        if (tok >= self.vocab_size) return self.pad_compressed_id;
        return self.token_map[tok];
    }

    /// Compute global flat bucket indices `[num_hash_cols]` for one token ending at `window[0]`
    /// (with `window[1] = t-1`, `window[2] = t-2`). Positions before doc start must pass
    /// `DOC_START_SENTINEL` so `blocked` propagates with `pad_id = 0`, matching vLLM
    /// `vllm/models/hy_v4_flash/common/engram_ops.py:340` bit-exactly.
    pub fn hashToken(
        self: *const EngramHasher,
        layer_slot: usize,
        window: []const u32,
        out_buckets: []i32,
    ) void {
        const cur = window[0];
        if (cur == self.pad_token_id or cur == self.image_token_id or cur == self.video_token_id or cur >= self.vocab_size) {
            for (0..self.num_hash_cols) |hi| out_buckets[hi] = DEAD_BUCKET;
            return;
        }
        var blocked = false;
        var rolling: i64 = 0;
        for (0..self.max_ngram_size) |k| {
            const tok = window[k];
            if (tok == DOC_START_SENTINEL or tok >= self.vocab_size) {
                blocked = true;
            }
            // vLLM uses integer pad_id=0 (not token_map[120002]) once blocked!
            const cid: i64 = if (blocked) 0 else self.token_map[tok];
            rolling ^= cid *% self.multipliers[layer_slot][k];
            if (k >= 1) {
                const start = (k - 1) * self.heads_per_order;
                for (0..self.heads_per_order) |h| {
                    const col = start + h;
                    const p: i64 = self.primes[layer_slot][col];
                    const bucket: u64 = @intCast(@mod(rolling, p));
                    out_buckets[col] = @intCast(self.head_offsets[layer_slot][col] + bucket);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 3. Userspace bounded LRU row cache + disk pread / engram_prefetch bridge
// ---------------------------------------------------------------------------

pub const LruRowCache = struct {
    allocator: std.mem.Allocator,
    row_bytes: usize,
    capacity: usize,
    keys: []u64,
    stamps: []u64,
    data: []u8,
    clock: u64 = 1,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, row_bytes: usize, capacity: usize) !LruRowCache {
        const cap = @max(@as(usize, 1), capacity);
        const keys = try allocator.alloc(u64, cap);
        errdefer allocator.free(keys);
        @memset(keys, std.math.maxInt(u64));
        const stamps = try allocator.alloc(u64, cap);
        errdefer allocator.free(stamps);
        @memset(stamps, 0);
        const data = try allocator.alloc(u8, cap * row_bytes);
        return .{
            .allocator = allocator,
            .row_bytes = row_bytes,
            .capacity = cap,
            .keys = keys,
            .stamps = stamps,
            .data = data,
        };
    }

    pub fn deinit(self: *LruRowCache) void {
        self.allocator.free(self.data);
        self.allocator.free(self.stamps);
        self.allocator.free(self.keys);
    }

    pub fn get(self: *LruRowCache, key: u64) ?[]const u8 {
        const slot = key % self.capacity;
        if (self.keys[slot] == key) {
            self.hits += 1;
            self.clock += 1;
            self.stamps[slot] = self.clock;
            return self.data[slot * self.row_bytes .. (slot + 1) * self.row_bytes];
        }
        self.misses += 1;
        return null;
    }

    pub fn put(self: *LruRowCache, key: u64, row: []const u8) void {
        const slot = key % self.capacity;
        self.keys[slot] = key;
        self.clock += 1;
        self.stamps[slot] = self.clock;
        @memcpy(self.data[slot * self.row_bytes .. (slot + 1) * self.row_bytes], row[0..self.row_bytes]);
    }
};

pub const DiskEngramTable = struct {
    allocator: std.mem.Allocator,
    file: std.Io.File,
    fd: std.posix.fd_t,
    data_offset: u64,
    total_rows: u64,
    row_bytes: usize,
    cache: LruRowCache,

    pub fn init(
        allocator: std.mem.Allocator,
        path: []const u8,
        data_offset: u64,
        total_rows: u64,
        row_bytes: usize,
        cache_rows: usize,
    ) !DiskEngramTable {
        const file = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), path, .{});
        errdefer file.close(std.Io.Threaded.global_single_threaded.io());
        const cache = try LruRowCache.init(allocator, row_bytes, cache_rows);
        return .{
            .allocator = allocator,
            .file = file,
            .fd = file.handle,
            .data_offset = data_offset,
            .total_rows = total_rows,
            .row_bytes = row_bytes,
            .cache = cache,
        };
    }

    pub fn deinit(self: *DiskEngramTable) void {
        self.cache.deinit();
        self.file.close(std.Io.Threaded.global_single_threaded.io());
    }

    pub fn preadExact(fd: std.posix.fd_t, dst: []u8, file_off: u64) !void {
        var done: usize = 0;
        while (done < dst.len) {
            if (comptime builtin.os.tag == .linux) {
                const rc = std.os.linux.pread(fd, dst[done..].ptr, dst.len - done, @intCast(file_off + done));
                const err = std.os.linux.errno(rc);
                if (err == .INTR) continue;
                if (err != .SUCCESS) return error.ReadFailed;
                if (rc == 0) return error.UnexpectedEof;
                done += rc;
            } else {
                const rc = std.posix.system.pread(fd, dst[done..].ptr, dst.len - done, @intCast(file_off + done));
                if (rc < 0) return error.ReadFailed;
                if (rc == 0) return error.UnexpectedEof;
                done += @intCast(rc);
            }
        }
    }

    /// Gather rows for `buckets` into `out_buf` (`buckets.len * row_bytes`).
    /// Negative buckets zero-fill; hits serve from userspace cache; misses use `pread`.
    pub fn gatherRows(self: *DiskEngramTable, buckets: []const i32, out_buf: []u8) !void {
        if (out_buf.len < buckets.len * self.row_bytes) return error.BufferTooSmall;
        for (buckets, 0..) |b, i| {
            const dst = out_buf[i * self.row_bytes .. (i + 1) * self.row_bytes];
            if (b < 0) {
                @memset(dst, 0);
                continue;
            }
            const row: u64 = @intCast(b);
            if (row >= self.total_rows) return error.EngramRowOutOfRange;
            if (self.cache.get(row)) |cached| {
                @memcpy(dst, cached);
                continue;
            }
            const off = self.data_offset + row * self.row_bytes;
            try preadExact(self.fd, dst, off);
            self.cache.put(row, dst);
        }
    }

    /// Build coalesced page runs for prefill chunks using `src/mem/engram_prefetch.zig`.
    pub fn planChunkPrefetch(
        self: *const DiskEngramTable,
        allocator: std.mem.Allocator,
        table_idx: u16,
        buckets: []const i32,
        page_size: usize,
        max_runs: usize,
    ) ![]prefetch.PageRun {
        var rows = try allocator.alloc(u64, buckets.len);
        defer allocator.free(rows);
        var count: usize = 0;
        for (buckets) |b| {
            if (b >= 0) {
                rows[count] = @intCast(b);
                count += 1;
            }
        }
        const shard = prefetch.RankShardDesc{
            .desc = .{
                .fd = self.fd,
                .base_file_offset = self.data_offset,
                .total_rows = self.total_rows,
                .row_bytes = self.row_bytes,
            },
            .row_start = 0,
            .row_count = self.total_rows,
            .local_file_offset = self.data_offset,
            .local_byte_len = self.total_rows * self.row_bytes,
        };
        return prefetch.planPageRuns(allocator, table_idx, &shard, rows[0..count], page_size, max_runs);
    }

    pub fn asTableDesc(self: *const DiskEngramTable) prefetch.EngramTableDesc {
        return .{
            .fd = self.fd,
            .base_file_offset = self.data_offset,
            .total_rows = self.total_rows,
            .row_bytes = self.row_bytes,
        };
    }
};
