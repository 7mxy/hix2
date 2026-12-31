//! Native DSpine2 b8, one greedy C1 request on four V620 ranks.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena = @import("../../mem/arena.zig");
const head = @import("dspine_head.zig");
const body = @import("dspine_body.zig");
const manifest = @import("dspine_sizes.zig");
const tail = @import("dspine_tail.zig");
const a = std.heap.page_allocator;
const D = tail.D;
const K = tail.K;
const V = tail.V;

pub const Fixture = struct {
    root: []const u8 = ".",
    io: std.Io,
    dev: hal.DeviceHAL,
    mem: *arena.VramArena,

    pub fn file(self: Fixture, name: []const u8, idx: usize, n: usize) ![]u8 {
        var buf: [768]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "{s}/{s}.{d}", .{ self.root, name, idx });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, a, .limited(n + 1));
        errdefer a.free(bytes);
        if (bytes.len != n) return error.BadFixtureSize;
        return bytes;
    }
    pub fn shard(self: Fixture, comptime name: []const u8, r: usize) !u64 {
        const size = @field(manifest.weights, name);
        const bytes = size[0] * size[1];
        const chunk = 12 * 1024 * 1024 * size[1];
        const routed = comptime std.mem.startsWith(u8, name, "w1") or std.mem.startsWith(u8, name, "w2") or std.mem.startsWith(u8, name, "w3");
        const slice = body.ExpertSlice.forRank(r);
        const span: usize = if (routed) (bytes / 128) * @as(usize, slice.count) else bytes / 4;
        const first: usize = if (routed) (bytes / 128) * @as(usize, slice.begin) else r * span;
        const sl = try self.mem.alloc(span, 256);
        if (comptime std.mem.startsWith(u8, name, "wo_b")) {
            // Original chunks are aligned to full 8192-wide rows.
            var begin: usize = 0;
            while (begin < bytes) : (begin += chunk) {
                const b = try self.file(name, begin / chunk, @min(chunk, bytes - begin));
                defer a.free(b);
                const buf = try a.alloc(u8, b.len / 4);
                defer a.free(buf);
                for (0..b.len / 16384) |row| @memcpy(buf[row * 4096 ..][0..4096], b[row * 16384 + r * 4096 ..][0..4096]);
                try self.dev.copyH2D(self.mem.buf, sl.offset + begin / 4, buf);
            }
            return sl.va;
        }
        var off: usize = 0;
        while (off < span) {
            const j = first + off;
            const idx = j / chunk;
            const b = try self.file(name, idx, @min(chunk, bytes - idx * chunk));
            defer a.free(b);
            const n = @min(span - off, b.len - j % chunk);
            try self.dev.copyH2D(self.mem.buf, sl.offset + off, b[j % chunk ..][0..n]);
            off += n;
        }
        return sl.va;
    }
    pub fn tensor(self: Fixture, comptime name: []const u8) !u64 {
        const size = @field(manifest.weights, name);
        return self.load(name, size[0], size[1]);
    }
    pub fn load(self: Fixture, name: []const u8, n: usize, width: usize) !u64 {
        const sl = try self.mem.alloc(n * width, 256);
        const chunk = if (std.mem.eql(u8, name, "proj")) @as(usize, 1228) * 2 * D * width else 12 * 1024 * 1024 * width;
        var off: usize = 0;
        while (off < n * width) : (off += chunk) {
            const b = try self.file(name, off / chunk, @min(chunk, n * width - off));
            defer a.free(b);
            if (std.mem.eql(u8, name, "core")) {
                for (std.mem.bytesAsSlice(u32, b)) |id| if (id >= V) return error.BadCandidate;
            }
            try self.dev.copyH2D(self.mem.buf, sl.offset + off, b);
        }
        return sl.va;
    }
    pub fn floats(self: Fixture, n: usize) !u64 {
        return (try self.mem.alloc(4 * n, 256)).va;
    }
};

const captured = 648;
const window_rows = 128;
const exchange = (32 * D + 8 * (1280 + 512)) * 4;
const history = captured * 3 * 512 * 4;
const picks = captured * 512 * 4;
pub const Native = struct {
    dev: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: hal.Signal,
    mem: arena.VramArena,
    bus: arena.VramArena,
    ep: arena.VramArena,
    tail_mem: arena.VramArena,
    cpu_embed: arena.VramArena,
    host: arena.VramArena,
    key_mem: arena.VramArena,
    arenas: [4]arena.VramArena,
    sigs: [4]hal.Signal,
    qs: [4]hal.QueueHandle,
    banks: [4]body.Bank,
    source: body.Window.Source,
    window: body.Window,
    network: body.Body,
    anchor: arena.VramSlice,
    ids: arena.VramSlice,
    hk: [4]head.Kernels,
    ha: [4]head.Args,
    kernels: tail.Kernels,
    args: tail.Args,
    last: usize,
    timing: [4]i128,
    filled: [captured]u16,
    prompt: usize,

    pub fn create(io: std.Io, dev: hal.DeviceHAL, dir: []const u8, root: []const u8, qs: [4]hal.QueueHandle, q: hal.QueueHandle) !*Native {
        const self = try a.create(Native);
        errdefer a.destroy(self);
        self.dev = dev;
        self.qs = qs;
        self.last = 0;
        self.timing = @splat(0);
        self.filled = @splat(0);
        // The target owns this queue. After syncAll the expert copy queue is
        // idle until draft completion, so rank zero needs no extra queue.
        self.q = q;
        self.sig = try dev.allocSignal(0);
        errdefer dev.freeSignal(0, self.sig);
        const mod = try dev.loadHsacoFile(a, io, 3, dir, "dspine_tail.hsaco");
        const kernels = try tail.Kernels.load(dev, mod);
        var mem = try arena.VramArena.init(dev, 0, 1060 * 1024 * 1024, .host_vram_bar);
        errdefer mem.deinit(dev);
        const f = Fixture{ .root = root, .io = io, .dev = dev, .mem = &mem };

        // Only the compressed RoPE table depends on the prompt length.
        const header = try f.file("prompt_length", 0, 4);
        defer a.free(header);
        self.prompt = std.mem.readInt(u32, header[0..4], .little);
        if (!@import("d7.zig").supported(self.prompt, 512)) return error.InvalidD7;
        const source = body.Window.Source{
            .pre = .{ try f.floats(captured * 4 * D), try f.floats(captured * 4 * D), try f.floats(captured * 4 * D), try f.floats(captured * 4 * D) },
            .post = try f.floats(captured * 4 * D),
            .gates = try f.floats(captured * 24),
            .kv = .{ try f.floats(captured * 256), try f.floats(captured * 256), try f.floats(captured * 256) },
            .freq = try f.load("livefreq", (captured + 8) * 64, 4),
        };
        self.source = source;
        self.anchor = try mem.alloc(4, 256);
        var banks: [4]body.Bank = undefined;
        var bus = try arena.VramArena.init(dev, 0, (16 * D + 256) * 4, .host_pinned);

        errdefer bus.deinit(dev);
        var ep = try arena.VramArena.init(dev, 0, exchange + history + 2 * picks, .device_uncached);
        errdefer ep.deinit(dev);

        const bus_rows = try bus.alloc(8 * D * 4, 256);
        const bases = bus_rows.va;
        var tail_mem = try arena.VramArena.init(dev, 3, 1520 * 1024 * 1024, .host_vram_bar);
        errdefer tail_mem.deinit(dev);
        const ft = Fixture{ .root = root, .io = io, .dev = dev, .mem = &tail_mem };
        var cpu_embed = try arena.VramArena.init(dev, 0, V * D * 2, .host_gpu_cached);
        errdefer cpu_embed.deinit(dev);
        const fe = Fixture{ .root = root, .io = io, .dev = dev, .mem = &cpu_embed };
        const embed = try fe.load("embed", V * D, 2);
        const short = try ft.floats(7 * K);
        const ids = try tail_mem.alloc(7 * 4, 256);
        var host = try arena.VramArena.init(dev, 3, V * D * 8, .host_gpu_cached);
        errdefer host.deinit(dev);
        const table = Fixture{ .root = root, .io = io, .dev = dev, .mem = &host };
        const args = tail.Args{
            .proj = try table.load("proj", V * D * 2, 4),
            .base = try ft.floats(7 * D),
            .hn = try ft.load("hn", D, 4),
            .en = try ft.load("en", D, 4),
            .scale = try ft.load("scale", 1, 4),
            .embed = 0,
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
        const body_mod = try dev.loadHsacoFile(a, io, 0, dir, "dspine_body.hsaco");
        var network = try body.Body.init(dev, q, body_mod, f, embed);
        // Stage broadcasts in coherent host memory for all four readers.
        // Disjoint rank outputs still land in the owner's uncached VRAM.
        network.broadcast = (try bus.alloc((8 * D + 256) * 4, 256)).va;
        const window = try body.Window.init(dev, body_mod, f, ep.buf.va + exchange, captured);
        var key_mem = try arena.VramArena.init(dev, 3, 7 * V * 2, .host_vram_bar);
        errdefer key_mem.deinit(dev);
        const keys = key_mem.buf.va;

        const sigs = &self.sigs;
        var arenas: [4]arena.VramArena = undefined;
        var hk: [4]head.Kernels = undefined;
        var ha: [4]head.Args = undefined;
        var initialized: usize = 0;
        errdefer for (0..initialized) |r| {
            dev.freeSignal(@intCast(r), sigs[r]);

            arenas[r].deinit(dev);
        };
        for (0..4) |r| {
            const rank: u32 = @intCast(r);
            const md = try dev.loadHsacoFile(a, io, rank, dir, "dspine_head.hsaco");
            hk[r] = try head.Kernels.load(dev, md);
            if (r != 3 and try dev.enablePeerAccess(3, rank, key_mem.buf) != keys) return error.PeerMapping;
            if (r != 0 and try dev.enablePeerAccess(0, rank, bus.buf) != bases) return error.PeerMapping;
            if (r != 0 and try dev.enablePeerAccess(0, rank, ep.buf) != ep.buf.va) return error.PeerMapping;
            arenas[r] = try arena.VramArena.init(dev, rank, ([4]usize{ 1530, 2820, 2820, 1990 })[r] * 1024 * 1024, .host_vram_bar);
            errdefer arenas[r].deinit(dev);

            sigs[r] = try dev.allocSignal(rank);
            initialized += 1;
        }
        for (0..4) |r| {
            const fr = Fixture{ .root = root, .io = io, .dev = dev, .mem = &arenas[r] };
            banks[r] = .{ .local_history = try fr.floats(3 * captured * 512), .nkeys = try fr.floats(769), .global = try fr.floats(768 * 512), .source = 0, .freq = try fr.load("livefreq", (captured + 8) * 64, 4), .l36 = ep.buf.va + exchange + history, .l32 = ep.buf.va + exchange + history + picks };
            const rank_body = if (r == 0) body_mod else try dev.loadHsacoFile(a, io, @intCast(r), dir, "dspine_body.hsaco");
            try network.addRank(rank_body, fr, r, qs[r], &sigs[r], ep.buf.va, &self.sig);
            const shard_size = head.prefix_rows * D * 2;
            if (r == 3) {
                ha[r] = .{ .base = bases, .head = args.head + 3 * shard_size, .packed_va = try fr.floats(7 * D / 2), .keys = keys, .ids = short, .local = args.base, .start = head.last };
                continue;
            }
            const shard = try arenas[r].alloc(shard_size, 256);
            const chunk = 12 * 1024 * 1024 * 2;
            var offset: usize = 0;
            while (offset < shard_size) {
                const off = r * shard_size + offset;
                const idx = off / chunk;
                const b = try f.file("head", idx, @min(chunk, V * D * 2 - idx * chunk));
                defer a.free(b);
                const len = @min(shard_size - offset, b.len - off % chunk);
                try dev.copyH2D(arenas[r].buf, shard.offset + offset, b[off % chunk ..][0..len]);
                offset += len;
            }
            ha[r] = .{ .base = bases, .head = shard.va, .packed_va = try fr.floats(7 * D / 2), .keys = keys, .ids = short, .start = @intCast(r * head.prefix_rows) };
        }
        for (&arenas, 0..) |*m, r| std.debug.print("used {d} {d}\n", .{ r, m.usedBytes() + switch (r) {
            0 => mem.usedBytes() + bus.usedBytes() + ep.buf.size,
            3 => tail_mem.usedBytes() + key_mem.buf.size,
            else => 0,
        } });
        self.mem = mem;
        self.bus = bus;
        self.ep = ep;
        self.tail_mem = tail_mem;
        self.cpu_embed = cpu_embed;
        self.host = host;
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
        for (0..4) |r| {
            dev.freeSignal(@intCast(r), self.sigs[r]);
            self.arenas[r].deinit(dev);
        }
        self.key_mem.deinit(dev);
        self.host.deinit(dev);
        self.cpu_embed.deinit(dev);
        self.tail_mem.deinit(dev);
        self.ep.deinit(dev);
        self.bus.deinit(dev);
        self.mem.deinit(dev);
        dev.freeSignal(0, self.sig);
        a.destroy(self);
    }
    pub fn capture(self: *Native, q: hal.QueueHandle, name: []const u8, layer: usize, first: usize, src: u64, n: usize, stride: usize) !void {
        const start = self.prompt - window_rows;
        if (first < start or n == 0 or stride == 0 or n % stride != 0 or first + n / stride > start + captured) return error.InvalidD7;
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
            0...3 => self.source.pre[index],
            4 => self.source.post,
            5 => self.source.gates,
            6...8 => self.source.kv[index - 6],
            9 => self.banks[0].l36,
            else => self.banks[0].l32,
        };
        const off = first - start;
        try self.network.copyTap(q, dst + off * stride, src, n);
        for (self.filled[off..][0 .. n / stride]) |*m| {
            if (index == 0) m.* = 0;
            m.* |= @as(u16, 1) << @intCast(index);
        }
    }

    pub fn draft(self: *Native, pos: usize, token: u32, global: [4]u64) ![7]u32 {
        if (pos < self.prompt or pos > self.prompt + 511 or token >= V or
            (if (self.last == 0) pos != self.prompt else pos <= self.last or pos > self.last + 8)) return error.InvalidD7;
        const count = pos - self.prompt + window_rows;
        for (self.filled[count - 128 .. count]) |m| if (m != 2047) return error.IncompleteD7Window;
        for (&self.banks, global) |*bank, ptr| bank.source = ptr;
        const dev = self.dev;
        const now = @import("util").common.nowNs;
        const started = now();
        try self.mem.copyIn(dev, self.anchor, std.mem.asBytes(&token));
        if (self.last == 0) for (0..15) |prefix| try self.window.extend(&self.network, self.source, prefix * 8);
        const in = try self.window.prepare(&self.network, self.source, self.banks, count, @intCast(pos), self.anchor.va);
        try self.network.submit(in, self.bus.buf.va, &self.sig);
        try dev.waitSignal(self.q, &self.sig, 3_000_000_000);
        const projected = now();
        for (0..3) |r| try self.hk[r].project(dev, self.qs[r], self.ha[r], &self.sigs[r]);
        // The local base is written by pack. No candidate IDs are consumed until select.
        try self.hk[3].project(dev, self.qs[3], self.ha[3], null);
        try self.kernels.prepare(dev, self.qs[3], self.args, &self.sigs[3]);
        for (0..4) |r| try dev.waitSignal(self.qs[r], &self.sigs[r], 3_000_000_000);
        const selected = now();
        try dev.launch(self.qs[3], self.hk[3].select, 7, 512, self.ha[3], null);
        try self.kernels.submit(dev, self.qs[3], self.args, &self.sigs[3]);
        try dev.waitSignal(self.qs[3], &self.sigs[3], 3_000_000_000);
        const ended = now();
        var result: [7]u32 = undefined;
        try self.tail_mem.copyOut(dev, std.mem.asBytes(&result), self.ids);
        for (result) |id| if (id >= V) return error.InvalidD7;
        self.timing = .{ projected - started, selected - projected, ended - selected, now() - ended };
        self.last = pos;
        return result;
    }
};
