//! DSpine2 b8. Native KFD reference execution from a prepared target window.
//! Give rank zero fewer routed experts to make room for the shared branch. It
//! combines outputs in router order after all unique owners publish.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const bundle = @import("../../hal/kernel_bundle.zig");
const D = 5120;
const I = 2304;
const B = 8;
const K = hal.KernelDesc;
const Op = extern struct {
    o: u64,
    x: u64,
    w: u64 = 0,
    z: u64 = 0,
    p: u64 = 0,
    q: u64 = 0,
    r: u64 = 0,
    s: u64 = 0,
    n: u32 = 0,
    k: u32 = 0,
    m: u32 = 0,
    flag: u32 = 0,
};
const Kernels = struct {
    linear: K,
    norm: K,
    init_norm: K,
    slots: K,
    swiglu: K,
    mhc_dot: K,
    mhc_mix: K,
    collapse: K,
    post: K,
    route: K,
    expert: K,
    combine: K,
    rope: K,
    reduce: K,
    att_score: K,
    att_prob: K,
    att_value: K,
    core_pack: K,
    soft_tokens: K,
    message: K,
    lift: K,
};
pub const Bank = struct {
    local_history: u64,
    offset: usize = 0,
    hyb: u64 = 0,
    stride: usize = 0,
    global: u64,
    nkeys: u64,
    freq: u64,
    source: u64,
    sink: u64 = 0,
    kv_mode: u32 = 0,
    row_bytes: u32 = 1024,
    sink_rows: u32 = 0,
    l36: u64,
    l32: u64,
};
pub const Inputs = struct { banks: [4]Bank, context: u64, anchor: u64, freq: u64 };
pub const Window = struct {
    const Aux = struct { tnorm: u64, auxl40_norm: u64, auxaux_norms0: u64, auxaux_norms1: u64, auxaux_norms2: u64, auxaux_norms3: u64, auxdown: u64, auxgate: u64, auxgatebias: u64, auxup: u64 };
    const Swa = struct { swa_wkv: u64, swa_gate: u64, swa_in_norm: u64, swa_kv_norm: u64 };
    pub const Source = struct {
        pre: [4]u64,
        post: u64,
        gates: u64,
        kv: [3]u64,
        freq: u64,
    };
    const Ops = struct { collapse: K, gate: K, add: K, hybrid: K };
    ops: Ops,
    aux: Aux,
    swa: [3]Swa,
    state: u64,
    joined: u64,
    hidden: u64,
    latent: u64,
    g: u64,
    normed: u64,
    delta: u64,
    proj: u64,
    history: u64,
    capacity: usize,
    pub fn init(dev: hal.DeviceHAL, md: hal.ModuleHandle, f: anytype, history: u64, capacity: usize) !Window {
        @setEvalBranchQuota(30000);
        var aux: Aux = undefined;
        var swa: [3]Swa = undefined;
        inline for (@typeInfo(Aux).@"struct".field_names) |field| @field(aux, field) = try f.tensor(field);
        inline for (0..3) |i| {
            inline for (@typeInfo(Swa).@"struct".field_names) |field| @field(swa[i], field) = try f.tensor(field ++ std.fmt.comptimePrint("{d}", .{i}));
        }
        return .{ .ops = try bundle.loadRequired(Ops, dev, md, .{ .collapse = "d7_target_norm", .gate = "d7_target_gate", .add = "d7_target_sum", .hybrid = "d7_hybrid" }), .aux = aux, .swa = swa, .state = try f.floats(B * D), .joined = try f.floats(B * 4 * D), .hidden = try f.floats(B * D), .latent = try f.floats(B * 1024), .g = try f.floats(B * 1024), .normed = try f.floats(B * D), .delta = try f.floats(B * D), .proj = try f.floats(B * 512), .history = history, .capacity = capacity };
    }
    pub fn extend(self: *const Window, body: *const Body, src: Source, start: usize) !void {
        if (start + B > self.capacity) return error.InvalidWindow;
        const aux = self.aux;
        const weights = [5]u64{ aux.auxaux_norms0, aux.auxaux_norms1, aux.auxaux_norms2, aux.auxaux_norms3, aux.tnorm };
        for (weights, 0..) |w, i| {
            const x = if (i == 4) src.post else src.pre[i];
            const out = if (i == 4) self.hidden else self.joined + i * D * 4;
            try body.dev.launch(body.q, self.ops.collapse, B, 256, Op{ .o = out, .x = x + start * 4 * D * 4, .w = w, .z = src.gates + start * 24 * 4, .flag = @intCast(i), .k = if (i == 4) D else 4 * D }, null);
        }
        try body.linear(self.latent, self.joined, aux.auxdown, 1024, 4 * D, B, 0);
        try body.norm(self.normed, self.hidden, aux.auxl40_norm, D);
        try body.linear(self.g, self.normed, aux.auxgate, 1024, D, B, 0);
        try body.dev.launch(body.q, self.ops.gate, B * 1024 / 256, 256, Op{ .o = self.g, .x = self.latent, .w = self.g, .z = aux.auxgatebias }, null);
        try body.linear(self.delta, self.g, aux.auxup, D, 1024, B, 0);
        try body.dev.launch(body.q, self.ops.add, B * D / 256, 256, Op{ .o = self.state, .x = self.hidden, .w = self.delta }, null);
        for (self.swa, 0..) |w, i| {
            try body.norm(self.normed, self.state, w.swa_in_norm, D);
            try body.linear(self.proj, self.normed, w.swa_wkv, 512, D, B, 0);
            try body.dev.launch(body.q, self.ops.hybrid, B, 256, Op{ .o = self.history + (i * self.capacity + start) * 512 * 4, .x = self.proj, .w = w.swa_kv_norm, .z = src.freq + start * 64 * 4, .p = src.kv[i] + start * 512 * 2, .q = w.swa_gate }, null);
        }
    }
    pub fn prepare(self: *const Window, body: *const Body, src: Source, banks: [4]Bank, count: usize, pos: u32, anchor: u64) !Inputs {
        if (count < 128 or count > self.capacity) return error.InvalidWindow;
        var local = banks;
        for (&local, &body.ranks) |*bank, *rank| {
            bank.offset = (count - 128) * 512 * 4;
            bank.hyb = self.history + bank.offset;
            bank.stride = self.capacity * 512 * 4;
            bank.freq += count * 64 * 4;
            try body.dev.launch(rank.q, rank.k.pick, 1, 256, Op{ .o = bank.nkeys, .x = bank.l36 + (count - 1) * 512 * 4, .w = bank.l32 + (count - 1) * 512 * 4, .n = pos }, null);
            if (bank.kv_mode != 0) {
                try body.dev.launchEx(rank.q, rank.k.global_kv_rkv, .{ 768, 2, 1 }, .{ 256, 1, 1 }, 0, Op{ .o = bank.global, .x = bank.nkeys, .w = bank.source, .p = bank.sink, .k = bank.row_bytes, .m = bank.sink_rows, .flag = bank.kv_mode }, null, .{ .flush_doorbell = true });
            } else {
                try body.dev.launchEx(rank.q, rank.k.global_kv, .{ 768 * 512 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, Op{ .o = bank.global, .x = bank.nkeys, .w = bank.source }, null, .{ .flush_doorbell = true });
            }
        }
        try self.extend(body, src, count - B);
        return .{ .context = self.state + (B - 1) * D * 4, .anchor = anchor, .banks = local, .freq = src.freq + count * 64 * 4 };
    }
};
const Weights = struct {
    hc_attn_fn: u64,
    hc_attn_scale: u64,
    hc_attn_base: u64,
    hc_ffn_fn: u64,
    hc_ffn_scale: u64,
    hc_ffn_base: u64,
    ffn_norm: u64,
    attn_norm: u64,
    wq_a: u64,
    wkv: u64,
    kv_norm: u64,
    q_norm: u64,
    gate_w: u64,
    gate_b: u64,
    sh_w1: u64,
    sh_w2: u64,
    sh_w3: u64,
};
const Experts = struct {
    wo_b: u64,
    wq_b: u64,
    wo_a: u64,
    sink: u64,
    w1weight: u64,
    w1scale: u64,
    w2weight: u64,
    w2scale: u64,
    w3weight: u64,
    w3scale: u64,
};
pub const ExpertSlice = struct {
    begin: u32,
    count: u32,

    pub fn forRank(r: usize) ExpertSlice {
        const offsets = [_]u32{ 0, 16, 56, 96, 128 };
        return .{ .begin = offsets[r], .count = offsets[r + 1] - offsets[r] };
    }

    pub fn packedRange(self: ExpertSlice) u32 {
        return self.begin | (self.count << 8);
    }
};

const RankKernels = struct { core: K, core_out: K, pick: K, global_kv: K, global_kv_rkv: K, linear: K, rope: K, score: K, prob: K, value: K, gather: K, expert: K, act: K, scatter: K };
const Rank = struct {
    corehead: u64,
    fuse: u64,
    ctx_down: u64,
    weights: [3]Experts,
    query: u64,
    rot: u64,
    prob: u64,
    k: RankKernels,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    x: u64,
    route: u64,
    gate: u64,
    up: u64,
    act: u64,
    out: u64,
    fn init(device: hal.DeviceHAL, md: hal.ModuleHandle, f: anytype, r: usize, q: hal.QueueHandle, sig: *hal.Signal) !Rank {
        @setEvalBranchQuota(30000);
        var weights: [3]Experts = undefined;
        inline for (0..3) |i| {
            inline for (@typeInfo(Experts).@"struct".field_names) |name| {
                @field(weights[i], name) = try f.shard(name ++ std.fmt.comptimePrint("{d}", .{i}), r);
            }
        }
        const x = try f.floats(B * D + 256);
        return .{ .corehead = try f.shard("corehead", r), .fuse = try f.shard("fuse", r), .ctx_down = try f.shard("ctx_down", r), .query = try f.floats(B * 8192), .rot = try f.floats(B * 8192), .prob = try f.floats(128 * 904), .k = try bundle.loadRequired(RankKernels, device, md, .{ .core = "d7_core", .core_out = "d7_core_out", .linear = "d7_linear", .rope = "d7_rope", .pick = "d7_union", .global_kv = "d7_global_kv", .global_kv_rkv = "d7_global_kv_rkv", .score = "d7_att_score", .prob = "d7_att_prob", .value = "d7_att_value", .gather = "d7_expert_in", .expert = "d7_expert", .act = "d7_swiglu", .scatter = "d7_expert_out" }), .weights = weights, .q = q, .sig = sig, .x = x, .route = x + B * D * 4, .gate = try f.floats(24 * I), .up = try f.floats(24 * I), .act = try f.floats(24 * I), .out = try f.floats(24 * D) };
    }
    fn attention(self: *const Rank, dev: hal.DeviceHAL, rank: u32, layer: usize, src: u64, dst: u64, in: Bank) !void {
        const w = self.weights[layer];
        // A verifier turn commits 1..8 contiguous rows. The existing
        // window stays in this rank's VRAM, including rejected-row repairs.
        const win = in.local_history + in.offset + layer * in.stride;
        const rows: u32 = if (in.offset == 0) 128 else B;
        const skip = (128 - rows) * 512 * 4;
        try dev.launch(self.q, self.k.gather, rows * 512 / 256, 256, Op{ .o = win + skip, .x = in.hyb + layer * in.stride + skip }, null);
        const block = [3]u32{ 256, 1, 1 };
        const key = self.x + B * 1280 * 4;
        try dev.launch(self.q, self.k.gather, B * (1280 + 512) / 256, 256, Op{ .o = self.x, .x = src }, null);
        try dev.launch(self.q, self.k.linear, 8192 / 8, 256, Op{ .o = self.query, .x = self.x, .w = w.wq_b, .n = 8192, .k = 1280, .m = B }, null);
        try dev.launch(self.q, self.k.rope, B * 8192 / 256, 256, Op{ .o = self.rot, .x = self.query, .w = in.freq, .m = 16 }, null);
        const sc = Op{ .o = self.prob, .x = self.rot, .w = win, .z = in.global, .p = key, .q = in.nkeys };
        try dev.submitKernel(self.q, self.k.score, .{ 904 / 8, 16, 1 }, block, 0, std.mem.asBytes(&sc), null);
        try dev.launch(self.q, self.k.prob, 128, 256, Op{ .o = self.prob, .x = self.prob, .w = w.sink }, null);
        const val = Op{ .o = self.query, .x = self.prob, .w = win, .z = in.global, .p = key };
        try dev.submitKernel(self.q, self.k.value, .{ 2, 128, 1 }, block, 0, std.mem.asBytes(&val), null);
        try dev.launch(self.q, self.k.rope, B * 8192 / 256, 256, Op{ .o = self.rot, .x = self.query, .w = in.freq, .m = 16, .flag = 1 }, null);
        try dev.launch(self.q, self.k.linear, 2048 / 8, 256, Op{ .o = self.out, .x = self.rot, .w = w.wo_a, .n = 2048, .k = 4096, .m = B, .flag = 1024 }, null);
        try dev.launch(self.q, self.k.linear, D / 8, 256, Op{ .o = self.query, .x = self.out, .w = w.wo_b, .n = D, .k = 2048, .m = B }, null);
        try dev.launch(self.q, self.k.gather, B * D / 256, 256, Op{ .o = dst + rank * B * D * 4, .x = self.query }, self.sig);
    }
    fn start(self: *const Rank, dev: hal.DeviceHAL, rank: u32, layer: usize, src: u64, dst: u64) !void {
        const w = self.weights[layer];
        const range = ExpertSlice.forRank(rank).packedRange();
        try dev.launch(self.q, self.k.gather, B * D / 256 + 1, 256, Op{ .o = self.x, .x = src }, null);
        const gate = Op{ .o = self.gate, .x = self.x, .w = w.w1weight, .z = w.w1scale, .p = self.route, .n = I, .k = D, .m = 3, .flag = range };
        const up = Op{ .o = self.up, .x = self.x, .w = w.w3weight, .z = w.w3scale, .p = self.route, .n = I, .k = D, .m = 3, .flag = range };
        const down = Op{ .o = self.out, .x = self.act, .w = w.w2weight, .z = w.w2scale, .p = self.route, .n = D, .k = I, .m = 1, .flag = range };
        const block = [3]u32{ 256, 1, 1 };
        try dev.submitKernel(self.q, self.k.expert, .{ I / 8, 21, 1 }, block, 0, std.mem.asBytes(&gate), null);
        try dev.submitKernel(self.q, self.k.expert, .{ I / 8, 21, 1 }, block, 0, std.mem.asBytes(&up), null);
        try dev.launch(self.q, self.k.act, 21 * I / 256, 256, Op{ .o = self.act, .x = self.gate, .w = self.up, .n = 21 * I, .flag = 1 }, null);
        try dev.submitKernel(self.q, self.k.expert, .{ D / 8, 21, 1 }, block, 0, std.mem.asBytes(&down), null);
        try dev.launch(self.q, self.k.scatter, 21 * D / 256, 256, Op{ .o = dst, .x = self.out, .p = self.route, .flag = range }, self.sig);
    }
};
const Bridge = struct { read_norms: u64, read_down: u64, read_gate: u64, read_up: u64, emb_norms: u64, state_norms: u64, write_projs: u64 };
const Shared = struct { norm: u64, mask: u64, mask_gate: u64, ctx_up: u64, slot: u64, enorm: u64, hnorm: u64, core: u64, read_res_scales: u64, raw_inv_temp: u64, write_scales: u64, rec_gate_biases: u64, spine_pfx_q: u64, spine_pfx_k: u64, spine_pfx_v: u64 };
const Scratch = struct {
    res: u64,
    gates: [2]u64,
    mixes: u64,
    h: u64,
    x: u64,
    y: u64,
    z: u64,
    act: u64,
    down: u64,
    route: u64,
    shared: u64,
    query: u64,
    rot: u64,
    kv: u64,
    key: u64,
    prob: u64,
    msg: u64,
    em: u64,
    sn: u64,
    soft: u64,
    core: u64,
};
pub const Profile = struct {
    bus: ?hal.GpuBuf = null,
    sig: *hal.Signal,
    phases: [5]i128 = @splat(0),
    elapsed: [@typeInfo(Kernels).@"struct".field_names.len]i128 = @splat(0),
    pub fn report(self: *const Profile, count: usize) void {
        inline for (.{ "init", "mix", "attention", "hop", "moe" }, 0..) |label, i| std.debug.print("phase {s} {d}\n", .{ label, @divTrunc(self.phases[i], count) });
        inline for (@typeInfo(Kernels).@"struct".field_names, 0..) |field, i| std.debug.print("profile {s} {d}\n", .{ field, @divTrunc(self.elapsed[i], count) });
    }
};
pub const Body = struct {
    profile: ?*Profile = null,
    transfer: K = undefined,
    bus: u64 = 0,
    broadcast: u64 = 0,
    ranks: [4]Rank = undefined,
    configured: usize = 0,
    ready: ?*hal.Signal = null,
    dev: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    w: [3]Weights,
    b: [2]Bridge,
    l: Shared,
    v: Scratch,
    core_embed: u64,
    embed: u64,
    pub fn copyTap(self: *const Body, q: hal.QueueHandle, dst: u64, src: u64, n: usize) !void {
        if (n == 0 or n % 4 != 0) return error.InvalidTap;
        try self.dev.launch(q, self.transfer, @intCast((n + 1023) / 1024), 256, Op{ .o = dst, .x = src, .n = @intCast(n / 4) }, null);
    }
    pub fn addRank(self: *Body, md: hal.ModuleHandle, f: anytype, r: usize, q: hal.QueueHandle, sig: *hal.Signal, bus: u64, ready: *hal.Signal) !void {
        if (r != self.configured or r >= 4) return error.InvalidRank;
        self.ranks[r] = try Rank.init(self.dev, md, f, r, q, sig);
        self.bus = bus;
        if (r == 0) self.transfer = self.ranks[r].k.gather;
        self.ready = ready;
        self.configured += 1;
    }
    pub fn init(dev: hal.DeviceHAL, q: hal.QueueHandle, md: hal.ModuleHandle, f: anytype, embed: u64) !Body {
        @setEvalBranchQuota(30000);
        var w: [3]Weights = undefined;
        var b: [2]Bridge = undefined;
        var l: Shared = undefined;
        inline for (0..3) |i| {
            inline for (@typeInfo(Weights).@"struct".field_names) |field| @field(w[i], field) = try f.tensor(field ++ std.fmt.comptimePrint("{d}", .{i}));
        }
        inline for (0..2) |i| {
            inline for (@typeInfo(Bridge).@"struct".field_names) |field| @field(b[i], field) = try f.tensor(field ++ std.fmt.comptimePrint("{d}", .{i}));
        }
        inline for (@typeInfo(Shared).@"struct".field_names) |field| @field(l, field) = try f.tensor(field);
        const k = try bundle.loadRequired(Kernels, dev, md, .{
            .linear = "d7_linear",
            .norm = "d7_norm",
            .init_norm = "d7_init_norm",
            .slots = "d7_slots",
            .swiglu = "d7_swiglu",
            .mhc_dot = "d7_mhc_dot",
            .mhc_mix = "d7_mhc_mix",
            .collapse = "d7_collapse",
            .post = "d7_post",
            .route = "d7_route",
            .expert = "d7_expert",
            .combine = "d7_combine",
            .rope = "d7_rope",
            .reduce = "d7_att_reduce",
            .att_score = "d7_att_score",
            .att_prob = "d7_att_prob",
            .att_value = "d7_att_value",
            .core_pack = "d7_core_pack",
            .soft_tokens = "d7_soft_tokens",
            .message = "d7_message",
            .lift = "d7_lift",
        });
        return .{ .dev = dev, .q = q, .k = k, .w = w, .b = b, .l = l, .embed = embed, .core_embed = try f.load("coreembed", 8192 * D, 2), .v = .{
            .res = try f.floats(4 * B * D),
            .gates = .{ try f.floats(24 * B), try f.floats(24 * B) },
            .mixes = try f.floats(24 * B),
            .h = try f.floats(B * D),
            .x = try f.floats(B * D),
            .y = try f.floats(3 * B * D),
            .z = try f.floats(3 * B * D),
            .act = try f.floats(3 * B * D),
            .down = try f.floats(3 * B * D),
            .route = try f.floats(48),
            .shared = try f.floats(B * D),
            .query = try f.floats(B * 32768),
            .rot = try f.floats(B * 32768),
            .kv = try f.floats(B * 512),
            .key = try f.floats(B * 512),
            .prob = try f.floats(B * 64 * 904),
            .msg = try f.floats(B * 512),
            .em = try f.floats(B * D),
            .sn = try f.floats(B * D),
            .soft = try f.floats(B * D),
            .core = try f.floats(7 * 8192),
        } };
    }
    fn run(self: *const Body, k: K, grid: u32, y: u32, arg: Op) !void {
        if (self.profile) |prof| {
            const now = @import("util").common.nowNs;
            const t = now();
            try self.dev.submitKernel(self.q, k, .{ grid, y, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&arg), prof.sig);
            try self.dev.waitSignal(self.q, prof.sig, 3_000_000_000);
            const elapsed = now() - t;
            inline for (@typeInfo(Kernels).@"struct".field_names, 0..) |field, i| if (@field(self.k, field).symbol_ptr == k.symbol_ptr) {
                prof.elapsed[i] += elapsed;
                return;
            };
            return error.UnrecognizedKernel;
        }
        try self.dev.submitKernel(self.q, k, .{ grid, y, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&arg), null);
    }
    fn linear(self: *const Body, o: u64, x: u64, w: u64, n: u32, k: u32, m: u32, group: u32) !void {
        try self.run(self.k.linear, n / 8, 1, .{ .o = o, .x = x, .w = w, .n = n, .k = k, .m = m, .flag = group });
    }
    fn norm(self: *const Body, o: u64, x: u64, w: u64, k: u32) !void {
        try self.run(self.k.norm, B, 1, .{ .o = o, .x = x, .w = w, .k = k });
    }
    fn act(self: *const Body, o: u64, x: u64, w: u64, n: u32, clamp: u32) !void {
        try self.run(self.k.swiglu, (n + 255) / 256, 1, .{ .o = o, .x = x, .w = w, .n = n, .flag = clamp });
    }
    fn initSlots(self: *const Body, in: Inputs) !void {
        const v = self.v;
        const l = self.l;
        // Each rank owns complete output rows, so partial sums never cross ranks.
        const fused = self.bus + 4 * D * 4;
        const down = fused + D * 4;
        try self.dev.launch(self.q, self.k.init_norm, 4, 256, Op{ .o = self.broadcast, .x = in.context, .w = l.hnorm, .z = in.anchor, .p = self.embed, .q = l.enorm }, self.ready.?);
        try self.dev.waitSignal(self.q, self.ready.?, 3_000_000_000);
        const n = D / 4;
        const m = 7 * 512 / 4;
        for (&self.ranks, 0..) |*rank, i| {
            try self.dev.launch(rank.q, rank.k.gather, 4 * D / 256, 256, Op{ .o = rank.x, .x = self.broadcast }, null);
            try self.dev.launch(rank.q, rank.k.linear, n / 8, 256, Op{ .o = rank.out, .x = rank.x, .w = rank.fuse, .n = n, .k = 2 * D, .m = 1 }, null);
            try self.dev.launch(rank.q, rank.k.linear, m / 8, 256, Op{ .o = rank.out + n * 4, .x = rank.x + 2 * D * 4, .w = rank.ctx_down, .n = m, .k = 2 * D, .m = 1 }, null);
            try self.dev.launch(rank.q, rank.k.gather, n / 256, 256, Op{ .o = fused + i * n * 4, .x = rank.out }, null);
            try self.dev.launch(rank.q, rank.k.gather, (m + 255) / 256, 256, Op{ .o = down + i * m * 4, .x = rank.out + n * 4, .n = m }, rank.sig);
        }
        for (&self.ranks) |*rank| try self.dev.waitSignal(rank.q, rank.sig, 3_000_000_000);
        try self.dev.launch(self.q, self.transfer, D / 256, 256, Op{ .o = v.h, .x = fused }, null);
        try self.dev.launch(self.q, self.transfer, 7 * 512 / 256, 256, Op{ .o = v.y, .x = down }, null);
        try self.act(v.act, v.y, 0, 7 * 512, 0);
        try self.linear(v.z, v.act, l.ctx_up, 7 * D, 512, 1, D);
        try self.run(self.k.slots, B, 1, .{ .o = v.res, .x = v.h, .w = l.mask_gate, .z = in.anchor, .p = self.embed, .q = l.mask, .r = l.slot, .s = v.z });
    }
    fn collapse(self: *const Body, prev: u64) !void {
        try self.run(self.k.collapse, B * D / 256, 1, .{ .o = self.v.h, .x = self.v.res, .w = prev });
    }
    fn pre(self: *const Body, w: Weights, ffn: bool, first: bool) !void {
        const v = self.v;
        try self.run(self.k.mhc_dot, B * 24, 1, .{ .o = v.mixes, .x = v.res, .w = if (ffn) w.hc_ffn_fn else w.hc_attn_fn, .z = if (ffn) w.hc_ffn_scale else w.hc_attn_scale, .p = if (ffn) w.hc_ffn_base else w.hc_attn_base });
        try self.run(self.k.mhc_mix, B, 1, .{ .o = v.gates[@intFromBool(ffn)], .x = v.mixes });
        try self.collapse(if (first) 0 else v.gates[@intFromBool(!ffn)]);
        try self.norm(v.x, v.h, if (ffn) w.ffn_norm else w.attn_norm, D);
    }
    fn post(self: *const Body, ffn: bool) !void {
        const v = self.v;
        try self.run(self.k.post, B * D / 256, 1, .{ .o = v.res, .x = v.res, .w = v.gates[@intFromBool(ffn)], .z = v.y });
    }
    fn attend(self: *const Body, w: Weights, in: Inputs, i: usize) !void {
        const v = self.v;
        try self.linear(v.y, v.x, w.wq_a, 1280, D, B, 0);
        try self.linear(v.z, v.x, w.wkv, 512, D, B, 0);
        try self.norm(v.x, v.y, w.q_norm, 1280);
        try self.norm(v.kv, v.z, w.kv_norm, 512);
        try self.run(self.k.rope, B * 512 / 256, 1, .{ .o = v.x + B * 1280 * 4, .x = v.kv, .w = in.freq, .m = 1 });
        try self.dev.launch(self.q, self.transfer, B * (1280 + 512) / 256, 256, Op{ .o = self.broadcast, .x = v.x }, self.ready.?);
        try self.dev.waitSignal(self.q, self.ready.?, 3_000_000_000);
        const dest = self.bus + B * (1280 + 512) * 4;
        for (&self.ranks, 0..) |*rank, r| try rank.attention(self.dev, @intCast(r), i, self.broadcast, dest, in.banks[r]);
        for (&self.ranks) |*rank| try self.dev.waitSignal(rank.q, rank.sig, 3_000_000_000);
        try self.run(self.k.reduce, B * D / 256, 1, .{ .o = v.y, .x = dest });
    }
    fn moe(self: *const Body, w: Weights, layer: usize) !void {
        const v = self.v;
        try self.linear(v.y, v.x, w.gate_w, 128, D, B, 0);
        const dest = self.bus + (B * D + 256) * 4;
        try self.dev.launch(self.q, self.transfer, B * D / 256, 256, Op{ .o = self.broadcast, .x = v.x }, null);
        const route = self.broadcast + B * D * 4;
        try self.run(self.k.route, B, 1, .{ .o = route, .x = v.y, .w = w.gate_b });
        try self.dev.submitBarrier(self.q, &.{}, self.ready.?);
        try self.dev.waitSignal(self.q, self.ready.?, 3_000_000_000);
        if (self.profile) |profile| if (profile.bus) |buf| {
            var ids: [21]u32 = undefined;
            if (route < buf.va or route - buf.va + @sizeOf(@TypeOf(ids)) > buf.size) return error.InvalidTraceStorage;
            try self.dev.copyD2H(std.mem.asBytes(&ids), buf, route - buf.va);
            for (ids) |id| if (id >= 128) return error.InvalidExpert;
            std.debug.print("experts {d} {any}\n", .{ layer, ids });
        };
        for (&self.ranks, 0..) |*rank, r| try rank.start(self.dev, @intCast(r), layer, self.broadcast, dest);
        try self.linear(v.y, v.x, w.sh_w1, I, D, B, 0);
        try self.linear(v.z, v.x, w.sh_w3, I, D, B, 0);
        try self.act(v.act, v.y, v.z, I * B, 1);
        // Ring now so the shared projection runs while other ranks finish their routes.
        try self.dev.launchEx(self.q, self.k.linear, .{ D / 8, 1, 1 }, .{ 256, 1, 1 }, 0, Op{ .o = v.shared, .x = v.act, .w = w.sh_w2, .n = D, .k = I, .m = B }, null, .{ .flush_doorbell = true });
        for (&self.ranks) |*rank| try self.dev.waitSignal(rank.q, rank.sig, 3_000_000_000);
        try self.run(self.k.combine, D * B / 256, 1, .{ .o = v.y, .x = dest, .w = route, .z = v.shared });
    }
    fn hop(self: *const Body, i: u32, anchor: u64) !void {
        const v = self.v;
        const l = self.l;
        const w = self.b[i];
        try self.collapse(v.gates[0]);
        try self.norm(v.x, v.h, w.read_norms, D);
        try self.linear(v.y, v.x, w.read_gate, 512, D, 7, 0);
        try self.linear(v.z, v.x, w.read_down, 512, D, 7, 0);
        try self.act(v.act, v.y, v.z, 7 * 512, 0);
        try self.linear(v.down, v.act, w.read_up, D, 512, 7, 0);
        // The attention scratch is idle during the lexical projection.
        // Exchange seven packed inputs and disjoint rows of seven logits.
        const logits = self.bus + 7 * D * 2;
        try self.dev.launch(self.q, self.k.core_pack, 7 * D / 512, 256, Op{ .o = self.broadcast, .x = v.x, .p = v.down, .q = l.read_res_scales, .flag = i }, self.ready.?);
        try self.dev.waitSignal(self.q, self.ready.?, 3_000_000_000);
        for (&self.ranks, 0..) |*rank, r| {
            try self.dev.launch(rank.q, rank.k.gather, 7 * D / 512, 256, Op{ .o = rank.x, .x = self.broadcast }, null);
            try self.dev.launch(rank.q, rank.k.core, 2048 / 8, 256, Op{ .o = rank.query, .x = rank.x, .w = rank.corehead }, null);
            try self.dev.launch(rank.q, rank.k.core_out, 7 * 2048 / 256, 256, Op{ .o = logits + r * 2048 * 4, .x = rank.query }, rank.sig);
        }
        for (&self.ranks) |*rank| try self.dev.waitSignal(rank.q, rank.sig, 3_000_000_000);
        try self.dev.launch(self.q, self.transfer, 7 * 8192 / 256, 256, Op{ .o = v.core, .x = logits }, null);
        try self.run(self.k.soft_tokens, B, 1, .{ .o = v.soft, .x = v.core, .w = self.core_embed, .z = anchor, .p = self.embed, .q = l.raw_inv_temp, .flag = i });
        try self.norm(v.em, v.soft, w.emb_norms, D);
        try self.norm(v.sn, v.h, w.state_norms, D);
        try self.linear(v.x, v.sn, l.spine_pfx_q, 512, D, B, 0);
        try self.linear(v.y, v.em, l.spine_pfx_k, 512, D, B, 0);
        try self.linear(v.z, v.em, l.spine_pfx_v, 512, D, B, 0);
        try self.run(self.k.message, B, 8, .{ .o = v.msg, .x = v.x, .w = v.y, .z = v.z, .p = l.rec_gate_biases, .flag = i });
        try self.linear(v.down, v.msg, w.write_projs, D, 512, B, 0);
        try self.run(self.k.lift, 7, 1, .{ .o = v.res, .x = v.h, .w = v.gates[0], .z = v.down, .p = l.write_scales, .flag = i });
    }
    pub fn diagnose(self: *const Body, in: Inputs, trace: anytype) !void {
        const v = self.v;
        if (self.configured != 4) return error.MissingRank;
        try self.initSlots(in);
        try trace.write(0, "slots", v.res, B * 4 * D);
        for (self.w, 0..) |w, i| {
            try self.pre(w, false, i == 0);
            try trace.write(i, "pre", v.gates[0], B * 24);
            try trace.write(i, "x", v.x, B * D);
            try self.attend(w, in, i);

            try trace.write(i, "att", v.y, B * D);
            try self.post(false);
            try trace.write(i, "post", v.res, B * 4 * D);
            if (i != 0) {
                try self.hop(@intCast(i - 1), in.anchor);
                try trace.write(i, "hop", v.res, B * 4 * D);
                try trace.write(i, "soft", v.soft, B * D);
                try trace.write(i, "msg", v.msg, B * 512);
            }
            try self.pre(w, true, false);
            try trace.write(i, "moex", v.x, B * D);
            try self.moe(w, i);
            try trace.write(i, "route", self.broadcast + B * D * 4, 48);
            try trace.write(i, "moey", v.y, B * D);
            try self.post(true);
            try trace.write(i, "out", v.res, B * 4 * D);
        }
    }
    fn stamp(self: *const Body, phase: usize, t: *i128) !void {
        if (self.profile) |prof| {
            try self.dev.submitBarrier(self.q, &.{}, prof.sig);
            try self.dev.waitSignal(self.q, prof.sig, 3_000_000_000);
            const n = @import("util").common.nowNs();
            prof.phases[phase] += n - t.*;
            t.* = n;
        }
    }
    pub fn submit(self: *const Body, in: Inputs, out: u64, sig: *hal.Signal) !void {
        if (self.configured != 4) return error.MissingRank;
        var t = if (self.profile != null) @import("util").common.nowNs() else @as(i128, 0);
        try self.initSlots(in);
        try self.stamp(0, &t);
        for (self.w, 0..) |w, i| {
            try self.pre(w, false, i == 0);
            try self.stamp(1, &t);
            try self.attend(w, in, i);
            try self.stamp(2, &t);
            try self.post(false);
            try self.stamp(1, &t);
            if (i != 0) {
                try self.hop(@intCast(i - 1), in.anchor);
                try self.stamp(3, &t);
            }
            try self.pre(w, true, false);
            try self.stamp(1, &t);
            try self.moe(w, i);
            try self.stamp(4, &t);
            try self.post(true);
            try self.stamp(1, &t);
        }
        try self.collapse(self.v.gates[1]);
        try self.dev.launch(self.q, self.k.norm, B, 256, Op{ .o = out, .x = self.v.h, .w = self.l.norm, .k = D }, sig);
    }
};
