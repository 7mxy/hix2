//! Native KFD DSpine2 b8 drafter for DeepSeek-V4.1-Flash TP4.
//! Loads directly from HuggingFace safetensors + target FITQ2 tables with zero
//! offline Python packing, zero 5.3 GiB host projection table, dynamic prompt
//! lengths (>= 128), sliding window support for unbounded generation, and
//! sequential multi-request reuse.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const head = @import("dspine_head.zig");
const body = @import("dspine_body.zig");
const manifest = @import("dspine_sizes.zig");
const tail = @import("dspine_tail.zig");
const loader = @import("dspine_loader.zig");
const d7 = @import("d7.zig");

const a = std.heap.page_allocator;
const D = tail.D;
const K = tail.K;
const V = tail.V;
const captured = d7.CAPTURED_SLOTS;
const window_rows = d7.WINDOW_ROWS;
const exchange = (32 * D + 8 * (1280 + 512)) * 4;
const history = captured * 3 * 512 * 4;
const picks = captured * 512 * 4;
const freq_rows = captured + 8;

/// Upload source backed by open HF safetensors + target FITQ2 embed/head tables.
const HfFixture = struct {
    hf: *const loader.HfBundle,
    target: *const loader.TargetTables,
    embed_f16: []const f16,
    core_ids: *const [loader.CORE_K]u32,
    dev: hal.DeviceHAL,
    mem: *arena.VramArena,

    fn uploadBytes(self: HfFixture, bytes: []const u8) !u64 {
        const sl = try self.mem.alloc(bytes.len, 256);
        try self.dev.copyH2D(self.mem.buf, sl.offset, bytes);
        return sl.va;
    }

    fn uploadF32Name(self: HfFixture, hf_name: []const u8, n: usize) !u64 {
        const buf = try a.alloc(f32, n);
        defer a.free(buf);
        try self.hf.readF32(hf_name, buf);
        return self.uploadBytes(std.mem.sliceAsBytes(buf));
    }

    fn uploadF16Name(self: HfFixture, hf_name: []const u8, n: usize) !u64 {
        const buf = try a.alloc(f16, n);
        defer a.free(buf);
        try self.hf.readF16(hf_name, buf);
        return self.uploadBytes(std.mem.sliceAsBytes(buf));
    }

    fn readStackedExperts(self: HfFixture, stage: u8, wname: []const u8, suffix: []const u8, begin: u32, count: u32) !u64 {
        var name_buf: [128]u8 = undefined;
        const first_name = try std.fmt.bufPrint(&name_buf, "mtp.{d}.ffn.experts.{d}.{s}.{s}", .{ stage, begin, wname, suffix });
        const first_raw = try self.hf.readRawBytes(first_name);
        const elem_bytes = first_raw.len;
        const sl = try self.mem.alloc(elem_bytes * @as(usize, count), 256);
        for (0..count) |i| {
            const ename = try std.fmt.bufPrint(&name_buf, "mtp.{d}.ffn.experts.{d}.{s}.{s}", .{ stage, begin + i, wname, suffix });
            const raw = try self.hf.readRawBytes(ename);
            if (raw.len != elem_bytes) return error.TensorSizeMismatch;
            try self.dev.copyH2D(self.mem.buf, sl.offset + i * elem_bytes, raw);
        }
        return sl.va;
    }

    fn hfTensorName(comptime name: []const u8, buf: *[128]u8) ?[]const u8 {
        if (std.mem.eql(u8, name, "norm")) return "mtp.2.norm.weight";
        if (std.mem.eql(u8, name, "mask_gate")) return "mtp.0.mtp_fusion.gate";
        if (std.mem.eql(u8, name, "fuse")) return "mtp.0.mtp_fusion.eh_proj.weight";
        if (std.mem.eql(u8, name, "ctx_down")) return "mtp.0.ctx_slot_init.down.weight";
        if (std.mem.eql(u8, name, "auxl40_norm")) return "aux_hidden_fusion.l40_norm.weight";
        if (std.mem.eql(u8, name, "auxdown")) return "aux_hidden_fusion.down.weight";
        if (std.mem.eql(u8, name, "auxgate")) return "aux_hidden_fusion.gate.weight";
        if (std.mem.eql(u8, name, "auxgatebias")) return "aux_hidden_fusion.gate.bias";
        if (std.mem.eql(u8, name, "auxup")) return "aux_hidden_fusion.up.weight";
        if (std.mem.eql(u8, name, "read_res_scales")) return "selected_prefix_bridge.fp32_controls.read_res_scales";
        if (std.mem.eql(u8, name, "raw_inv_temp")) return "selected_prefix_bridge.fp32_controls.raw_inv_temp";
        if (std.mem.eql(u8, name, "write_scales")) return "selected_prefix_bridge.fp32_controls.write_scales";
        if (std.mem.eql(u8, name, "rec_gate_biases")) return "selected_prefix_bridge.fp32_controls.rec_gate_biases";
        if (std.mem.eql(u8, name, "tail_scales")) return "selected_prefix_bridge.fp32_controls.tail_scales";
        if (std.mem.eql(u8, name, "spine_pfx_q")) return "selected_prefix_bridge.spine_pfx_q.weight";
        if (std.mem.eql(u8, name, "spine_pfx_k")) return "selected_prefix_bridge.spine_pfx_k.weight";
        if (std.mem.eql(u8, name, "spine_pfx_v")) return "selected_prefix_bridge.spine_pfx_v.weight";
        inline for (.{ "read_norms", "read_down", "read_gate", "read_up", "emb_norms", "state_norms", "write_projs" }) |pfx| {
            inline for (0..2) |idx| {
                if (std.mem.eql(u8, name, std.fmt.comptimePrint("{s}{d}", .{ pfx, idx }))) {
                    return std.fmt.bufPrint(buf, "selected_prefix_bridge.{s}.{d}.weight", .{ pfx, idx }) catch unreachable;
                }
            }
        }
        inline for (0..4) |idx| {
            if (std.mem.eql(u8, name, std.fmt.comptimePrint("auxaux_norms{d}", .{idx}))) {
                return std.fmt.bufPrint(buf, "aux_hidden_fusion.aux_norms.{d}.weight", .{idx}) catch unreachable;
            }
        }
        inline for (0..3) |s| {
            const st = std.fmt.comptimePrint("{d}", .{s});
            inline for (.{ "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base" }) |k| {
                if (std.mem.eql(u8, name, k ++ st)) return std.fmt.bufPrint(buf, "mtp.{d}.{s}", .{ s, k }) catch unreachable;
            }
            inline for (.{
                .{ "ffn_norm", "ffn_norm.weight" },
                .{ "attn_norm", "attn_norm.weight" },
                .{ "wq_a", "attn.wq_a.weight" },
                .{ "wq_b", "attn.wq_b.weight" },
                .{ "wkv", "attn.wkv.weight" },
                .{ "wo_a", "attn.wo_a.weight" },
                .{ "wo_b", "attn.wo_b.weight" },
                .{ "kv_norm", "attn.kv_norm.weight" },
                .{ "q_norm", "attn.q_norm.weight" },
                .{ "swa_wkv", "attn.swa_wkv.weight" },
                .{ "swa_in_norm", "attn.swa_in_norm.weight" },
                .{ "swa_kv_norm", "attn.swa_kv_norm.weight" },
                .{ "sink", "attn.attn_sink" },
                .{ "swa_gate", "attn.swa_gate" },
                .{ "gate_w", "ffn.gate.weight" },
                .{ "gate_b", "ffn.gate.bias" },
                .{ "sh_w1", "ffn.shared_experts.w1.weight" },
                .{ "sh_w2", "ffn.shared_experts.w2.weight" },
                .{ "sh_w3", "ffn.shared_experts.w3.weight" },
            }) |pair| {
                if (std.mem.eql(u8, name, pair[0] ++ st)) return std.fmt.bufPrint(buf, "mtp.{d}.{s}", .{ s, pair[1] }) catch unreachable;
            }
        }
        return null;
    }

    pub fn shard(self: HfFixture, comptime name: []const u8, r: usize) !u64 {
        const size = @field(manifest.weights, name);
        const bytes = size[0] * size[1];
        const routed = comptime std.mem.startsWith(u8, name, "w1") or std.mem.startsWith(u8, name, "w2") or std.mem.startsWith(u8, name, "w3");
        if (routed) {
            const wname = name[0..2];
            const is_scale = comptime std.mem.startsWith(u8, name[2..], "scale");
            const stage_char = name[name.len - 1];
            const stage: u8 = stage_char - '0';
            const slice = body.ExpertSlice.forRank(r);
            return self.readStackedExperts(stage, wname, if (is_scale) "scale" else "weight", slice.begin, slice.count);
        }
        if (comptime std.mem.eql(u8, name, "corehead")) {
            const rows = loader.CORE_K / 4;
            const buf = try a.alloc(f16, rows * D);
            defer a.free(buf);
            var row_tmp: [D]f16 = undefined;
            for (0..rows) |i| {
                try self.target.readHeadRows(self.core_ids[r * rows + i], 1, &row_tmp);
                @memcpy(buf[i * D ..][0..D], &row_tmp);
            }
            return self.uploadBytes(std.mem.sliceAsBytes(buf));
        }
        var nbuf: [128]u8 = undefined;
        const hname = hfTensorName(name, &nbuf) orelse return error.UnknownDSpineTensor;
        if (comptime std.mem.startsWith(u8, name, "wo_b")) {
            // wo_b is [D, 8192] FP16, sharded by column into 2048 cols/rank.
            const full = try a.alloc(f16, size[0]);
            defer a.free(full);
            try self.hf.readF16(hname, full);
            const shard_buf = try a.alloc(f16, size[0] / 4);
            defer a.free(shard_buf);
            const cols_full = 8192;
            const cols_part = cols_full / 4;
            const rows = size[0] / cols_full;
            for (0..rows) |row| {
                @memcpy(shard_buf[row * cols_part ..][0..cols_part], full[row * cols_full + r * cols_part ..][0..cols_part]);
            }
            return self.uploadBytes(std.mem.sliceAsBytes(shard_buf));
        }
        const span = bytes / 4;
        const first = r * span;
        if (size[1] == 2) {
            const full = try a.alloc(f16, size[0]);
            defer a.free(full);
            try self.hf.readF16(hname, full);
            return self.uploadBytes(std.mem.sliceAsBytes(full)[first..][0..span]);
        } else {
            const full = try a.alloc(f32, size[0]);
            defer a.free(full);
            try self.hf.readF32(hname, full);
            return self.uploadBytes(std.mem.sliceAsBytes(full)[first..][0..span]);
        }
    }

    pub fn tensor(self: HfFixture, comptime name: []const u8) !u64 {
        const size = @field(manifest.weights, name);
        if (comptime std.mem.eql(u8, name, "tnorm")) {
            const buf = try a.alloc(f32, size[0]);
            defer a.free(buf);
            try self.target.readNormF32(buf);
            return self.uploadBytes(std.mem.sliceAsBytes(buf));
        }
        if (comptime std.mem.eql(u8, name, "mask")) {
            const buf = try a.alloc(f32, D);
            defer a.free(buf);
            const row = self.embed_f16[@as(usize, self.hf.rope.noise_token_id) * D ..][0..D];
            for (row, buf) |s, *d| d.* = @floatCast(s);
            return self.uploadBytes(std.mem.sliceAsBytes(buf));
        }
        if (comptime std.mem.eql(u8, name, "core")) {
            return self.uploadBytes(std.mem.sliceAsBytes(self.core_ids));
        }
        if (comptime std.mem.eql(u8, name, "slot")) {
            // Transpose [7, D] -> [D, 7]
            const src = try a.alloc(f32, 7 * D);
            defer a.free(src);
            const dst = try a.alloc(f32, 7 * D);
            defer a.free(dst);
            try self.hf.readF32("mtp.0.slot_conv.slot_embed", src);
            for (0..7) |i| {
                for (0..D) |j| dst[j * 7 + i] = src[i * D + j];
            }
            return self.uploadBytes(std.mem.sliceAsBytes(dst));
        }
        if (comptime std.mem.eql(u8, name, "ctx_up")) {
            const sl = try self.mem.alloc(size[0] * size[1], 256);
            const part = size[0] / 7;
            const buf = try a.alloc(f16, part);
            defer a.free(buf);
            var nbuf: [128]u8 = undefined;
            for (0..7) |i| {
                const hn = try std.fmt.bufPrint(&nbuf, "mtp.0.ctx_slot_init.up.{d}.weight", .{i});
                try self.hf.readF16(hn, buf);
                try self.dev.copyH2D(self.mem.buf, sl.offset + i * part * 2, std.mem.sliceAsBytes(buf));
            }
            return sl.va;
        }
        if (comptime std.mem.eql(u8, name, "enorm") or std.mem.eql(u8, name, "hnorm")) {
            const part = size[0] / 2;
            const buf = try a.alloc(f32, size[0]);
            defer a.free(buf);
            try self.hf.readF32("mtp.0.mtp_fusion." ++ name ++ ".weight", buf[0..part]);
            try self.hf.readF32("mtp.0.ctx_slot_init." ++ name ++ ".weight", buf[part..]);
            return self.uploadBytes(std.mem.sliceAsBytes(buf));
        }
        var nbuf: [128]u8 = undefined;
        const hname = hfTensorName(name, &nbuf) orelse return error.UnknownDSpineTensor;
        if (size[1] == 2) return self.uploadF16Name(hname, size[0]);
        return self.uploadF32Name(hname, size[0]);
    }

    pub fn load(self: HfFixture, name: []const u8, n: usize, width: usize) !u64 {
        if (std.mem.eql(u8, name, "coreembed")) {
            const buf = try a.alloc(f16, loader.CORE_K * D);
            defer a.free(buf);
            for (self.core_ids, 0..) |id, i| {
                @memcpy(buf[i * D ..][0..D], self.embed_f16[@as(usize, id) * D ..][0..D]);
            }
            return self.uploadBytes(std.mem.sliceAsBytes(buf));
        }
        if (std.mem.eql(u8, name, "hn")) return self.uploadF32Name("selected_prefix_bridge.tail_h_norm.weight", n);
        if (std.mem.eql(u8, name, "en")) return self.uploadF32Name("selected_prefix_bridge.tail_embed_norm.weight", n);
        if (std.mem.eql(u8, name, "scale")) {
            var ts: [3]f32 = undefined;
            try self.hf.readF32("selected_prefix_bridge.fp32_controls.tail_scales", &ts);
            const v = ts[1];
            return self.uploadBytes(std.mem.asBytes(&v));
        }
        if (std.mem.eql(u8, name, "gate")) return self.uploadF16Name("selected_prefix_bridge.tail_gate_proj.weight", n);
        if (std.mem.eql(u8, name, "up")) return self.uploadF16Name("selected_prefix_bridge.tail_up_proj.weight", n);
        if (std.mem.eql(u8, name, "down")) return self.uploadF16Name("selected_prefix_bridge.tail_down_proj.weight", n);
        if (std.mem.eql(u8, name, "head")) {
            const sl = try self.mem.alloc(n * width, 256);
            const chunk_rows: usize = 2048;
            const buf = try a.alloc(f16, chunk_rows * D);
            defer a.free(buf);
            var r0: usize = 0;
            while (r0 < V) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, V - r0);
                try self.target.readHeadRows(r0, rc, buf[0 .. rc * D]);
                try self.dev.copyH2D(self.mem.buf, sl.offset + r0 * D * 2, std.mem.sliceAsBytes(buf[0 .. rc * D]));
            }
            return sl.va;
        }
        return error.UnknownDSpineTensor;
    }

    pub fn floats(self: HfFixture, n: usize) !u64 {
        return (try self.mem.alloc(4 * n, 256)).va;
    }
};

pub const MAX_SLOTS: usize = 4;

const SlotState = struct {
    source: body.Window.Source,
    source_freq_slice: arena.VramSlice,
    l36_va: u64,
    l32_va: u64,
    history_va: u64,
    local_history: [4]u64,
    bank_freq_slices: [4]arena.VramSlice,
    filled: [captured]u16 = @splat(0),
    prompt: usize = 0,
    window_base: usize = 0,
    last: usize = 0,
    freq_valid_base: usize = 0,
    freq_initialized: bool = false,
};

pub const Native = struct {
    dev: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: hal.Signal,
    mem: arena.VramArena,
    bus: arena.VramArena,
    ep: arena.VramArena,
    tail_mem: arena.VramArena,
    cpu_embed: arena.VramArena,
    key_mem: arena.VramArena,
    arenas: [4]arena.VramArena,
    extra_r0: [MAX_SLOTS - 1]arena.VramArena = undefined,
    extra_hist: [MAX_SLOTS - 1][4]arena.VramArena = undefined,
    extra_inited: usize = 0,
    sigs: [4]hal.Signal,
    qs: [4]hal.QueueHandle,
    banks: [4]body.Bank,
    slots: [MAX_SLOTS]SlotState = undefined,
    rope_cfg: loader.RopeConfig,
    window: body.Window,
    network: body.Body,
    anchor: arena.VramSlice,
    ids: arena.VramSlice,
    hk: [4]head.Kernels,
    ha: [4]head.Args,
    kernels: tail.Kernels,
    args: tail.Args,
    timing: [4]i128,

    pub fn create(
        io: std.Io,
        dev: hal.DeviceHAL,
        hsaco_dir: []const u8,
        draft_dir: []const u8,
        target_model_dir: []const u8,
        qs: [4]hal.QueueHandle,
        q: hal.QueueHandle,
    ) !*Native {
        var hf = try loader.HfBundle.open(a, io, draft_dir);
        defer hf.deinit();
        var target = try loader.TargetTables.open(a, io, target_model_dir);
        defer target.deinit();
        var core_ids: [loader.CORE_K]u32 = undefined;
        try hf.readCoreIds(&core_ids);

        // Unrotate target embed.weight once on CPU (reused for cpu_embed, coreembed, and mask).
        const embed_f16 = try a.alloc(f16, V * D);
        defer a.free(embed_f16);
        {
            const chunk_rows: usize = 4096;
            var r0: usize = 0;
            while (r0 < V) : (r0 += chunk_rows) {
                const rc: usize = @min(chunk_rows, V - r0);
                try target.readEmbedRows(r0, rc, embed_f16[r0 * D ..][0 .. rc * D]);
            }
        }

        const self = try a.create(Native);
        errdefer a.destroy(self);
        self.dev = dev;
        self.qs = qs;
        self.q = q;
        self.rope_cfg = hf.rope;
        self.timing = @splat(0);
        self.extra_inited = 0;
        self.sig = try dev.allocSignal(0);
        errdefer dev.freeSignal(0, self.sig);

        const mod = try dev.loadHsacoFile(a, io, 3, hsaco_dir, "dspine_tail.hsaco");
        const kernels = try tail.Kernels.load(dev, mod);

        var mem = try arena.VramArena.init(dev, 0, 1060 * 1024 * 1024, .host_vram_bar);
        errdefer mem.deinit(dev);
        const f = HfFixture{ .hf = &hf, .target = &target, .embed_f16 = embed_f16, .core_ids = &core_ids, .dev = dev, .mem = &mem };

        const src_freq_sl = try mem.alloc(freq_rows * 64 * 4, 256);
        const source = body.Window.Source{
            .pre = .{ try f.floats(captured * 4 * D), try f.floats(captured * 4 * D), try f.floats(captured * 4 * D), try f.floats(captured * 4 * D) },
            .post = try f.floats(captured * 4 * D),
            .gates = try f.floats(captured * 24),
            .kv = .{ try f.floats(captured * 256), try f.floats(captured * 256), try f.floats(captured * 256) },
            .freq = src_freq_sl.va,
        };
        self.anchor = try mem.alloc(4, 256);

        var bus = try arena.VramArena.init(dev, 0, (16 * D + 256) * 4, .host_pinned);
        errdefer bus.deinit(dev);
        var ep = try arena.VramArena.init(dev, 0, exchange + history + 2 * picks, .device_uncached);
        errdefer ep.deinit(dev);

        const bus_rows = try bus.alloc(8 * D * 4, 256);
        const bases = bus_rows.va;

        var tail_mem = try arena.VramArena.init(dev, 3, 1520 * 1024 * 1024, .host_vram_bar);
        errdefer tail_mem.deinit(dev);
        const ft = HfFixture{ .hf = &hf, .target = &target, .embed_f16 = embed_f16, .core_ids = &core_ids, .dev = dev, .mem = &tail_mem };

        var cpu_embed = try arena.VramArena.init(dev, 0, V * D * 2, .host_gpu_cached);
        errdefer cpu_embed.deinit(dev);
        try dev.copyH2D(cpu_embed.buf, 0, std.mem.sliceAsBytes(embed_f16));
        const embed_r0 = cpu_embed.buf.va;
        // Zero-proj tail path (d7_enorm + d7_gate) reads embed directly on rank 3,
        // eliminating the 5.3 GiB offline pinned host projection table.
        const embed_r3 = try dev.enablePeerAccess(0, 3, cpu_embed.buf);

        const short = try ft.floats(7 * K);
        const ids = try tail_mem.alloc(@sizeOf(d7.Packet), 256);
        const args = tail.Args{
            .proj = 0,
            .base = try ft.floats(7 * D),
            .hn = try ft.load("hn", D, 4),
            .en = try ft.load("en", D, 4),
            .scale = try ft.load("scale", 1, 4),
            .embed = embed_r3,
            .head = try ft.load("head", V * D, 2),
            .gate = try ft.load("gate", D * D * 2, 2),
            .up = try ft.load("up", D * D * 2, 2),
            .down = try ft.load("down", D * D, 2),
            .shortlist = short,
            .ids = ids.va,
            .norm = try ft.floats(6 * D),
            .gu = try ft.floats(12 * D),
            .act = try ft.floats(D),
            .corr = try ft.floats(D),
            .scores = try ft.floats(K),
        };

        const body_mod = try dev.loadHsacoFile(a, io, 0, hsaco_dir, "dspine_body.hsaco");
        var network = try body.Body.init(dev, q, body_mod, f, embed_r0);
        network.broadcast = (try bus.alloc((8 * D + 256) * 4, 256)).va;
        const window = try body.Window.init(dev, body_mod, f, ep.buf.va + exchange, captured);
        var key_mem = try arena.VramArena.init(dev, 3, 7 * V * 2, .host_vram_bar);
        errdefer key_mem.deinit(dev);
        const keys = key_mem.buf.va;

        var arenas: [4]arena.VramArena = undefined;
        var hk: [4]head.Kernels = undefined;
        var ha: [4]head.Args = undefined;
        var banks: [4]body.Bank = undefined;
        var bank_freq_slices: [4]arena.VramSlice = undefined;
        var initialized: usize = 0;
        errdefer for (0..initialized) |r| {
            dev.freeSignal(@intCast(r), self.sigs[r]);
            arenas[r].deinit(dev);
        };
        for (0..4) |r| {
            const rank: u32 = @intCast(r);
            const md = try dev.loadHsacoFile(a, io, rank, hsaco_dir, "dspine_head.hsaco");
            hk[r] = try head.Kernels.load(dev, md);
            if (r != 3 and try dev.enablePeerAccess(3, rank, key_mem.buf) != keys) return error.PeerMapping;
            if (r != 0 and try dev.enablePeerAccess(0, rank, bus.buf) != bases) return error.PeerMapping;
            if (r != 0 and try dev.enablePeerAccess(0, rank, ep.buf) != ep.buf.va) return error.PeerMapping;
            arenas[r] = try arena.VramArena.init(dev, rank, ([4]usize{ 1530, 2820, 2820, 1990 })[r] * 1024 * 1024, .host_vram_bar);
            errdefer arenas[r].deinit(dev);
            self.sigs[r] = try dev.allocSignal(rank);
            initialized += 1;
        }
        const head_chunk_rows: usize = head.prefix_rows;
        const shard_size = head_chunk_rows * D * 2;
        const head_buf = try a.alloc(f16, head_chunk_rows * D);
        defer a.free(head_buf);
        for (0..4) |r| {
            const fr = HfFixture{ .hf = &hf, .target = &target, .embed_f16 = embed_f16, .core_ids = &core_ids, .dev = dev, .mem = &arenas[r] };
            const bf = try arenas[r].alloc(freq_rows * 64 * 4, 256);
            bank_freq_slices[r] = bf;
            banks[r] = .{
                .local_history = try fr.floats(3 * captured * 512),
                .nkeys = try fr.floats(769),
                .global = try fr.floats(768 * 512),
                .source = 0,
                .freq = bf.va,
                .l36 = ep.buf.va + exchange + history,
                .l32 = ep.buf.va + exchange + history + picks,
            };
            const rank_body = if (r == 0) body_mod else try dev.loadHsacoFile(a, io, @intCast(r), hsaco_dir, "dspine_body.hsaco");
            try network.addRank(rank_body, fr, r, qs[r], &self.sigs[r], ep.buf.va, &self.sig);
            if (r == 3) {
                ha[r] = .{ .base = bases, .head = args.head + 3 * shard_size, .packed_va = try fr.floats(7 * D / 2), .keys = keys, .ids = short, .local = args.base, .start = head.last };
                continue;
            }
            const shard_sl = try arenas[r].alloc(shard_size, 256);
            try target.readHeadRows(r * head_chunk_rows, head_chunk_rows, head_buf);
            try dev.copyH2D(arenas[r].buf, shard_sl.offset, std.mem.sliceAsBytes(head_buf));
            ha[r] = .{ .base = bases, .head = shard_sl.va, .packed_va = try fr.floats(7 * D / 2), .keys = keys, .ids = short, .start = @intCast(r * head_chunk_rows) };
        }
        self.slots[0] = .{
            .source = source,
            .source_freq_slice = src_freq_sl,
            .l36_va = ep.buf.va + exchange + history,
            .l32_va = ep.buf.va + exchange + history + picks,
            .history_va = ep.buf.va + exchange,
            .local_history = .{ banks[0].local_history, banks[1].local_history, banks[2].local_history, banks[3].local_history },
            .bank_freq_slices = bank_freq_slices,
        };
        // Allocate per-slot capture rings for c=2..4 batched DSpine2 verification.
        // Fits inside rank 0's existing slack vs rank 3 (0 MiB extra ds41MemFloor).
        var extra_inited: usize = 0;
        errdefer for (0..extra_inited) |ei| {
            for (0..4) |r| self.extra_hist[ei][r].deinit(dev);
            self.extra_r0[ei].deinit(dev);
        };
        for (1..MAX_SLOTS) |si| {
            const ei = si - 1;
            var r0a = try arena.VramArena.init(dev, 0, 264 * 1024 * 1024, .host_vram_bar);
            errdefer r0a.deinit(dev);
            for (1..4) |r| {
                if (try dev.enablePeerAccess(0, @intCast(r), r0a.buf) != r0a.buf.va) return error.PeerMapping;
            }
            const sf_sl = try r0a.alloc(freq_rows * 64 * 4, 256);
            const src_s = body.Window.Source{
                .pre = .{
                    (try r0a.alloc(captured * 4 * D * 4, 256)).va,
                    (try r0a.alloc(captured * 4 * D * 4, 256)).va,
                    (try r0a.alloc(captured * 4 * D * 4, 256)).va,
                    (try r0a.alloc(captured * 4 * D * 4, 256)).va,
                },
                .post = (try r0a.alloc(captured * 4 * D * 4, 256)).va,
                .gates = (try r0a.alloc(captured * 24 * 4, 256)).va,
                .kv = .{
                    (try r0a.alloc(captured * 256 * 4, 256)).va,
                    (try r0a.alloc(captured * 256 * 4, 256)).va,
                    (try r0a.alloc(captured * 256 * 4, 256)).va,
                },
                .freq = sf_sl.va,
            };
            const l36_s = (try r0a.alloc(picks, 256)).va;
            const l32_s = (try r0a.alloc(picks, 256)).va;
            const hist_va_s = (try r0a.alloc(history, 256)).va;
            var hist_s: [4]arena.VramArena = undefined;
            var lh_vas: [4]u64 = undefined;
            var bf_sls: [4]arena.VramSlice = undefined;
            var hr_init: usize = 0;
            errdefer for (0..hr_init) |r| hist_s[r].deinit(dev);
            for (0..4) |r| {
                hist_s[r] = try arena.VramArena.init(dev, @intCast(r), 5 * 1024 * 1024, .device_uncached);
                hr_init += 1;
                lh_vas[r] = (try hist_s[r].alloc(3 * captured * 512 * 4, 256)).va;
                bf_sls[r] = try hist_s[r].alloc(freq_rows * 64 * 4, 256);
            }
            self.extra_r0[ei] = r0a;
            self.extra_hist[ei] = hist_s;
            self.slots[si] = .{
                .source = src_s,
                .source_freq_slice = sf_sl,
                .l36_va = l36_s,
                .l32_va = l32_s,
                .history_va = hist_va_s,
                .local_history = lh_vas,
                .bank_freq_slices = bf_sls,
            };
            extra_inited += 1;
        }
        self.extra_inited = extra_inited;
        for (&arenas, 0..) |*m, r| {
            var extra_b: usize = 0;
            for (0..extra_inited) |ei| {
                extra_b += self.extra_hist[ei][r].buf.size;
                if (r == 0) extra_b += self.extra_r0[ei].buf.size;
            }
            std.debug.print("[dspine2] rank={d} vram_used={d}\n", .{ r, extra_b + m.usedBytes() + switch (r) {
                0 => mem.usedBytes() + bus.usedBytes() + ep.buf.size,
                3 => tail_mem.usedBytes() + key_mem.buf.size,
                else => 0,
            } });
        }
        self.mem = mem;
        self.bus = bus;
        self.ep = ep;
        self.tail_mem = tail_mem;
        self.cpu_embed = cpu_embed;
        self.key_mem = key_mem;
        self.arenas = arenas;
        self.banks = banks;
        self.window = window;
        self.network = network;
        self.ids = ids;
        self.ha = ha;
        self.hk = hk;
        self.kernels = kernels;
        self.args = args;
        return self;
    }

    pub fn destroy(self: *Native) void {
        const dev = self.dev;
        for (0..self.extra_inited) |ei| {
            for (0..4) |r| self.extra_hist[ei][r].deinit(dev);
            self.extra_r0[ei].deinit(dev);
        }
        for (0..4) |r| {
            dev.freeSignal(@intCast(r), self.sigs[r]);
            self.arenas[r].deinit(dev);
        }
        self.key_mem.deinit(dev);
        self.cpu_embed.deinit(dev);
        self.tail_mem.deinit(dev);
        self.ep.deinit(dev);
        self.bus.deinit(dev);
        self.mem.deinit(dev);
        dev.freeSignal(0, self.sig);
        a.destroy(self);
    }

    pub fn slotWindowBase(self: *const Native, slot: usize) usize {
        return self.slots[slot].window_base;
    }

    fn ensureFreqForSlot(self: *Native, slot: usize, base: usize) !void {
        const ss = &self.slots[slot];
        if (ss.freq_initialized and ss.freq_valid_base == base) return;
        const buf = try a.alloc(f32, freq_rows * loader.R);
        defer a.free(buf);
        try loader.computeCompressedRope(self.rope_cfg, base, freq_rows, buf);
        const bytes = std.mem.sliceAsBytes(buf);
        const r0_buf = if (slot == 0) self.mem.buf else self.extra_r0[slot - 1].buf;
        try self.dev.copyH2D(r0_buf, ss.source_freq_slice.offset, bytes);
        for (0..4) |r| {
            const rb = if (slot == 0) self.arenas[r].buf else self.extra_hist[slot - 1][r].buf;
            try self.dev.copyH2D(rb, ss.bank_freq_slices[r].offset, bytes);
        }
        ss.freq_valid_base = base;
        ss.freq_initialized = true;
    }

    /// Reset the sliding capture ring for a new request of arbitrary length >= 128.
    pub fn resetForRequest(self: *Native, prompt_len: usize) !void {
        return self.resetForRequestSlot(0, prompt_len);
    }

    pub fn resetForRequestSlot(self: *Native, slot: usize, prompt_len: usize) !void {
        if (slot >= MAX_SLOTS or prompt_len < window_rows) return error.InvalidD7;
        const ss = &self.slots[slot];
        ss.prompt = prompt_len;
        ss.window_base = prompt_len - window_rows;
        ss.last = 0;
        ss.filled = @splat(0);
        try self.ensureFreqForSlot(slot, ss.window_base);
    }

    /// Slide the 648-slot capture ring down to keep only the trailing 128 live rows.
    /// Guarantees zero mid-layer slides and supports unbounded generation lengths.
    fn slideWindowForSlot(self: *Native, slot: usize, count: usize) !void {
        const ss = &self.slots[slot];
        const shift = count - window_rows;
        if (shift < window_rows) return error.InvalidD7; // disjointness guard
        const dev = self.dev;
        inline for (0..4) |i| {
            try self.network.copyTap(self.q, ss.source.pre[i], ss.source.pre[i] + shift * 4 * D * 4, window_rows * 4 * D * 4);
        }
        try self.network.copyTap(self.q, ss.source.post, ss.source.post + shift * 4 * D * 4, window_rows * 4 * D * 4);
        try self.network.copyTap(self.q, ss.source.gates, ss.source.gates + shift * 96, window_rows * 96);
        inline for (0..3) |i| {
            try self.network.copyTap(self.q, ss.source.kv[i], ss.source.kv[i] + shift * 1024, window_rows * 1024);
        }
        try self.network.copyTap(self.q, ss.l36_va, ss.l36_va + shift * 2048, window_rows * 2048);
        try self.network.copyTap(self.q, ss.l32_va, ss.l32_va + shift * 2048, window_rows * 2048);
        try dev.submitBarrier(self.q, &.{}, &self.sig);
        try dev.waitSignal(self.q, &self.sig, 3_000_000_000);
        std.mem.copyForwards(u16, ss.filled[0..window_rows], ss.filled[shift .. shift + window_rows]);
        @memset(ss.filled[window_rows..], 0);
        ss.window_base += shift;
        ss.last = 0;
        try self.ensureFreqForSlot(slot, ss.window_base);
    }

    pub fn capture(self: *Native, q: hal.QueueHandle, name: []const u8, layer: usize, first: usize, src: u64, n: usize, stride: usize) !void {
        return self.captureSlot(0, q, name, layer, first, src, n, stride);
    }

    pub const TapInfo = struct {
        base_va: u64,
        index: u4,
    };

    pub fn slotTapInfo(self: *const Native, slot: usize, name: []const u8, layer: usize, stride: usize) !TapInfo {
        if (slot >= MAX_SLOTS) return error.InvalidD7;
        const ss = &self.slots[slot];
        const index: usize = if (std.mem.eql(u8, name, "pre")) switch (layer) {
            21 => 0,
            37...39 => layer - 36,
            else => return error.InvalidD7,
        } else if (std.mem.eql(u8, name, "post") and layer == 39) 4 else if (std.mem.eql(u8, name, "gates") and layer == 39) 5 else if (std.mem.eql(u8, name, "kv") and layer >= 37 and layer <= 39) layer - 31 else if (std.mem.eql(u8, name, "picks") and (layer == 36 or layer == 32)) (if (layer == 36) @as(usize, 9) else 10) else return error.InvalidD7;
        const expected: usize = switch (index) {
            0...4 => 4 * D * 4,
            5 => 96,
            6...8 => 1024,
            else => 2048,
        };
        if (stride != expected) return error.InvalidD7;
        const dst = switch (index) {
            0...3 => ss.source.pre[index],
            4 => ss.source.post,
            5 => ss.source.gates,
            6...8 => ss.source.kv[index - 6],
            9 => ss.l36_va,
            else => ss.l32_va,
        };
        return .{ .base_va = dst, .index = @intCast(index) };
    }

    pub fn markSlotFilled(self: *Native, slot: usize, first: usize, rows: usize, index: u4) !void {
        if (slot >= MAX_SLOTS) return error.InvalidD7;
        const ss = &self.slots[slot];
        const start = ss.window_base;
        if (first < start or first + rows > start + captured) return error.InvalidD7;
        const off = first - start;
        for (ss.filled[off..][0..rows]) |*m| {
            if (index == 0) m.* = 0;
            m.* |= @as(u16, 1) << index;
        }
    }

    pub fn captureSlot(self: *Native, slot: usize, q: hal.QueueHandle, name: []const u8, layer: usize, first: usize, src: u64, n: usize, stride: usize) !void {
        if (slot >= MAX_SLOTS) return error.InvalidD7;
        const ss = &self.slots[slot];
        const start = ss.window_base;
        if (first < start or n == 0 or stride == 0 or n % stride != 0 or first + n / stride > start + captured) return error.InvalidD7;
        const info = try self.slotTapInfo(slot, name, layer, stride);
        const off = first - start;
        try self.network.copyTap(q, info.base_va + off * stride, src, n);
        try self.markSlotFilled(slot, first, n / stride, info.index);
    }

    pub fn draft(self: *Native, pos: usize, token: u32, global: [4]u64) ![7]u32 {
        return self.draftSlotRkv(0, pos, token, global, @splat(0), 0, 1024, 0);
    }

    pub fn draftRkv(self: *Native, pos: usize, token: u32, global: [4]u64, sink: [4]u64, kv_mode: u32, row_bytes: u32, sink_rows: u32) ![7]u32 {
        return self.draftSlotRkv(0, pos, token, global, sink, kv_mode, row_bytes, sink_rows);
    }

    pub fn draftSlotRkv(self: *Native, slot: usize, pos: usize, token: u32, global: [4]u64, sink: [4]u64, kv_mode: u32, row_bytes: u32, sink_rows: u32) ![7]u32 {
        return (try self.draftPrefix(slot, pos, token, global, sink, kv_mode, row_bytes, sink_rows, 0)).ids;
    }

    pub fn draftPrefix(self: *Native, slot: usize, pos: usize, token: u32, global: [4]u64, sink: [4]u64, kv_mode: u32, row_bytes: u32, sink_rows: u32, floor: u8) !d7.Draft {
        if (slot >= MAX_SLOTS) return error.InvalidD7;
        const ss = &self.slots[slot];
        if (pos < ss.prompt or token >= V or
            (if (ss.last == 0) pos < ss.window_base + window_rows else pos <= ss.last or pos > ss.last + 16))
        {
            std.debug.print("[d7-native] InvalidD7 bounds slot={d} pos={d} prompt={d} window_base={d} last={d} tok={d}\n", .{ slot, pos, ss.prompt, ss.window_base, ss.last, token });
            return error.InvalidD7;
        }
        var count = pos - ss.window_base;
        if (count >= captured - 16) {
            try self.slideWindowForSlot(slot, count);
            count = pos - ss.window_base;
        }
        for (ss.filled[count - window_rows .. count]) |m| if (m != 2047) return error.IncompleteD7Window;
        for (&self.banks, global, sink, 0..) |*bank, ptr, sptr, r| {
            bank.local_history = ss.local_history[r];
            bank.freq = ss.bank_freq_slices[r].va;
            bank.l36 = ss.l36_va;
            bank.l32 = ss.l32_va;
            bank.source = ptr;
            bank.sink = sptr;
            bank.kv_mode = kv_mode;
            bank.row_bytes = row_bytes;
            bank.sink_rows = sink_rows;
        }
        const dev = self.dev;
        const now = @import("util").common.nowNs;
        const started = now();
        try self.mem.copyIn(dev, self.anchor, std.mem.asBytes(&token));
        // Each slot owns its own window.history slice, so switching slots in c=2..4
        // batched DSpine2 mode never replays the 15-block prefix.
        self.window.history = ss.history_va;
        if (ss.last == 0) {
            const base_row = count - window_rows;
            for (0..15) |prefix| try self.window.extend(&self.network, ss.source, base_row + prefix * 8);
        } else if (pos > ss.last + 8) {
            // Chained m=9..16 verify advanced > 8 rows: extend skipped 8-row block(s)
            // before prepare() extends [count - 8 .. count).
            var row = ss.last - ss.window_base;
            while (row < count - 8) : (row += 8) {
                try self.window.extend(&self.network, ss.source, row);
            }
        }
        const in = try self.window.prepare(&self.network, ss.source, self.banks, count, @intCast(pos), self.anchor.va);
        try self.network.submit(in, self.bus.buf.va, &self.sig);
        try dev.waitSignal(self.q, &self.sig, 3_000_000_000);
        const projected = now();
        for (0..3) |r| try self.hk[r].project(dev, self.qs[r], self.ha[r], &self.sigs[r]);
        try self.hk[3].project(dev, self.qs[3], self.ha[3], null);
        try self.kernels.prepare(dev, self.qs[3], self.args, &self.sigs[3]);
        for (0..4) |r| try dev.waitSignal(self.qs[r], &self.sigs[r], 3_000_000_000);
        const selected = now();
        try dev.launch(self.qs[3], self.hk[3].select, 7, 512, self.ha[3], null);
        const ordered_kv = kv_mode == @backingInt(kv_pager.KvCacheMode.fp16) or
            kv_mode == @backingInt(kv_pager.KvCacheMode.hi2_8b);
        const scored = d7.scoreDraft(ordered_kv, self.kernels.pick_scored != null, floor);
        try self.kernels.submit(dev, self.qs[3], self.args, scored, &self.sigs[3]);
        try dev.waitSignal(self.qs[3], &self.sigs[3], 3_000_000_000);
        const ended = now();
        var packet: d7.Packet = undefined;
        const bytes: []u8 = if (scored) std.mem.asBytes(&packet) else std.mem.asBytes(&packet.ids);
        try self.tail_mem.copyOut(dev, bytes, self.ids);
        for (packet.ids) |id| if (id >= V) return error.InvalidD7;
        self.timing = .{ projected - started, selected - projected, ended - selected, now() - ended };
        ss.last = pos;
        return packet.draft(scored, floor);
    }
};
