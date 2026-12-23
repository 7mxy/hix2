//! Pure-host Zig reference VM stepping a compact `Hix2MegaTapeOp` tape on tiny
//! synthetic dims to bisect megakernel wrong-output bugs locally by phase index (`kir sim-mega`).

const std = @import("std");

pub const MegaOpKind = enum(u8) {
    nop = 0,
    barrier = 1,
    copy = 2,
    add = 3,
    scale = 4,
    rms_norm = 5,
    silu = 6,
    swiglu = 7,
    linear = 8,
    rope = 9,
    softmax = 10,
    attn_dot = 11,
    quant_i8 = 12,
    argmax = 13,
    halt = 255,

    pub fn name(self: MegaOpKind) []const u8 {
        return @tagName(self);
    }

    pub fn fromByte(b: u8) ?MegaOpKind {
        return switch (b) {
            0 => .nop,
            1 => .barrier,
            2 => .copy,
            3 => .add,
            4 => .scale,
            5 => .rms_norm,
            6 => .silu,
            7 => .swiglu,
            8 => .linear,
            9 => .rope,
            10 => .softmax,
            11 => .attn_dot,
            12 => .quant_i8,
            13 => .argmax,
            255 => .halt,
            else => null,
        };
    }

    pub fn parseName(s: []const u8) ?MegaOpKind {
        const info = @typeInfo(MegaOpKind).@"enum";
        inline for (info.field_names, info.field_values) |fname, fval| {
            if (std.mem.eql(u8, s, fname)) return @fromBackingInt(@intCast(fval));
        }
        return null;
    }
};

/// Compact 24-byte ABI-friendly megakernel tape instruction.
pub const Hix2MegaTapeOp = extern struct {
    op: u8,
    flags: u8 = 0,
    dst: u16 = 0,
    src_a: u16 = 0,
    src_b: u16 = 0,
    src_c: u16 = 0,
    len: u16 = 0,
    aux0: u16 = 0,
    aux1: u16 = 0,
    phase: u32 = 0,
    imm_f32: f32 = 0.0,
};

comptime {
    if (@sizeOf(Hix2MegaTapeOp) != 24) {
        @compileError("Hix2MegaTapeOp must be exactly 24 bytes");
    }
}

pub const VmError = error{
    InvalidSlot,
    OutOfBounds,
    UnknownOp,
    InvalidDim,
    OutOfMemory,
    InvalidTape,
};

pub const PhaseTrace = struct {
    phase: u32,
    op: MegaOpKind,
    dst: u16,
    len: u16,
    checksum: u64,
    max_abs: f32,
    non_finite: usize,
};

pub const BisectResult = struct {
    matched: bool,
    first_diverging_phase: ?u32 = null,
    op: ?MegaOpKind = null,
    dst_slot: ?u16 = null,
    first_bad_elem: ?usize = null,
    ref_val: f32 = 0,
    cand_val: f32 = 0,
    max_abs_diff: f32 = 0,
    max_rel_diff: f32 = 0,
    non_finite: bool = false,
};

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn hashF32Slice(data: []const f32) struct { checksum: u64, max_abs: f32, non_finite: usize } {
    var h: u64 = 0xcbf29ce484222325;
    var max_abs: f32 = 0.0;
    var non_finite: usize = 0;
    for (data) |v| {
        const bits: u32 = @bitCast(v);
        var tmp: [4]u8 = undefined;
        std.mem.writeInt(u32, &tmp, bits, .little);
        for (tmp) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        if (!std.math.isFinite(v)) {
            non_finite += 1;
        } else {
            const av = @abs(v);
            if (av > max_abs) max_abs = av;
        }
    }
    return .{ .checksum = h, .max_abs = max_abs, .non_finite = non_finite };
}

pub const MegaVm = struct {
    allocator: std.mem.Allocator,
    slots: [][]f32,

    pub fn init(allocator: std.mem.Allocator, slot_sizes: []const usize) !MegaVm {
        const slots = try allocator.alloc([]f32, slot_sizes.len);
        var initialized: usize = 0;
        errdefer {
            for (slots[0..initialized]) |s| allocator.free(s);
            allocator.free(slots);
        }
        for (slot_sizes, 0..) |sz, i| {
            slots[i] = try allocator.alloc(f32, sz);
            @memset(slots[i], 0.0);
            initialized += 1;
        }
        return .{ .allocator = allocator, .slots = slots };
    }

    pub fn deinit(self: *MegaVm) void {
        for (self.slots) |s| self.allocator.free(s);
        self.allocator.free(self.slots);
    }

    pub fn clone(self: MegaVm, allocator: std.mem.Allocator) !MegaVm {
        const sizes = try allocator.alloc(usize, self.slots.len);
        defer allocator.free(sizes);
        for (self.slots, 0..) |s, i| sizes[i] = s.len;
        const dst = try MegaVm.init(allocator, sizes);
        for (self.slots, 0..) |s, i| @memcpy(dst.slots[i], s);
        return dst;
    }

    pub fn fillDeterministic(self: *MegaVm, slot: usize, seed: u64, scale: f32) VmError!void {
        if (slot >= self.slots.len) return error.InvalidSlot;
        var st = seed;
        for (self.slots[slot]) |*v| {
            const u = @as(f64, @floatFromInt(splitmix64(&st) >> 11)) / 9007199254740992.0;
            v.* = @floatCast((u * 2.0 - 1.0) * @as(f64, scale));
        }
    }

    fn slotSlice(self: MegaVm, idx: u16, need: usize) VmError![]f32 {
        if (idx >= self.slots.len) return error.InvalidSlot;
        if (need > self.slots[idx].len) return error.OutOfBounds;
        return self.slots[idx][0..need];
    }

    pub fn step(self: *MegaVm, inst: Hix2MegaTapeOp) VmError!MegaOpKind {
        const kind = MegaOpKind.fromByte(inst.op) orelse return error.UnknownOp;
        const n: usize = inst.len;
        switch (kind) {
            .nop, .barrier, .halt => {},
            .copy => {
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                @memcpy(d, a);
            },
            .add => {
                const a = try self.slotSlice(inst.src_a, n);
                const b = try self.slotSlice(inst.src_b, n);
                const d = try self.slotSlice(inst.dst, n);
                for (0..n) |i| d[i] = a[i] + b[i];
            },
            .scale => {
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                for (0..n) |i| d[i] = a[i] * inst.imm_f32;
            },
            .rms_norm => {
                if (n == 0) return error.InvalidDim;
                const a = try self.slotSlice(inst.src_a, n);
                const w = try self.slotSlice(inst.src_b, n);
                const d = try self.slotSlice(inst.dst, n);
                var sq: f64 = 0.0;
                for (a) |v| sq += @as(f64, v) * @as(f64, v);
                const eps: f64 = if (inst.imm_f32 > 0.0) inst.imm_f32 else 1e-5;
                const inv: f64 = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(n)) + eps);
                for (0..n) |i| d[i] = @floatCast(@as(f64, a[i]) * inv * @as(f64, w[i]));
            },
            .silu => {
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                for (0..n) |i| {
                    const x = a[i];
                    d[i] = x / (1.0 + @exp(-x));
                }
            },
            .swiglu => {
                const a = try self.slotSlice(inst.src_a, n);
                const b = try self.slotSlice(inst.src_b, n);
                const d = try self.slotSlice(inst.dst, n);
                for (0..n) |i| {
                    const g = a[i];
                    d[i] = (g / (1.0 + @exp(-g))) * b[i];
                }
            },
            .linear => {
                const k: usize = inst.aux0;
                if (n == 0 or k == 0) return error.InvalidDim;
                const a_in = try self.slotSlice(inst.src_a, k);
                const w = try self.slotSlice(inst.src_b, n * k);
                const d = try self.slotSlice(inst.dst, n);
                const a_tmp = if (inst.dst == inst.src_a) try self.allocator.dupe(f32, a_in) else null;
                defer if (a_tmp) |t| self.allocator.free(t);
                const a = a_tmp orelse a_in;
                for (0..n) |row| {
                    var acc: f64 = 0.0;
                    const base = row * k;
                    for (0..k) |col| {
                        acc += @as(f64, a[col]) * @as(f64, w[base + col]);
                    }
                    d[row] = @floatCast(acc);
                }
            },
            .rope => {
                if (n == 0 or (n & 1) != 0) return error.InvalidDim;
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                const pos: f64 = @floatFromInt(inst.aux0);
                const base: f64 = if (inst.imm_f32 > 0.0) inst.imm_f32 else 10000.0;
                var i: usize = 0;
                while (i < n) : (i += 2) {
                    const exp = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n));
                    const theta = pos / std.math.pow(f64, base, exp);
                    const c = @cos(theta);
                    const s = @sin(theta);
                    const x0 = @as(f64, a[i]);
                    const x1 = @as(f64, a[i + 1]);
                    d[i] = @floatCast(x0 * c - x1 * s);
                    d[i + 1] = @floatCast(x0 * s + x1 * c);
                }
            },
            .softmax => {
                if (n == 0) return error.InvalidDim;
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                var max_v: f32 = a[0];
                for (a[1..]) |v| if (v > max_v) {
                    max_v = v;
                };
                var sum: f64 = 0.0;
                for (0..n) |i| {
                    const ev = @exp(@as(f64, a[i] - max_v));
                    d[i] = @floatCast(ev);
                    sum += ev;
                }
                const inv = 1.0 / sum;
                for (0..n) |i| d[i] = @floatCast(@as(f64, d[i]) * inv);
            },
            .attn_dot => {
                const seq: usize = inst.aux0;
                const hd: usize = inst.aux1;
                if (seq == 0 or hd == 0) return error.InvalidDim;
                const q = try self.slotSlice(inst.src_a, hd);
                const k = try self.slotSlice(inst.src_b, seq * hd);
                const v = try self.slotSlice(inst.src_c, seq * hd);
                const d = try self.slotSlice(inst.dst, hd);
                const inv_sqrt = if (inst.imm_f32 > 0.0) @as(f64, inst.imm_f32) else 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
                const scores = try self.allocator.alloc(f64, seq);
                defer self.allocator.free(scores);
                var max_s: f64 = -std.math.inf(f64);
                for (0..seq) |t| {
                    var dot: f64 = 0.0;
                    const kb = t * hd;
                    for (0..hd) |j| dot += @as(f64, q[j]) * @as(f64, k[kb + j]);
                    scores[t] = dot * inv_sqrt;
                    if (scores[t] > max_s) max_s = scores[t];
                }
                var sum: f64 = 0.0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum += s.*;
                }
                for (0..hd) |j| {
                    var acc: f64 = 0.0;
                    for (0..seq) |t| acc += (scores[t] / sum) * @as(f64, v[t * hd + j]);
                    d[j] = @floatCast(acc);
                }
            },
            .quant_i8 => {
                if (n == 0) return error.InvalidDim;
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, n);
                var absmax: f32 = 0.0;
                for (a) |x| {
                    const ax = @abs(x);
                    if (ax > absmax) absmax = ax;
                }
                if (absmax == 0.0) {
                    @memset(d, 0.0);
                } else {
                    const sc = absmax / 127.0;
                    for (0..n) |i| {
                        const qv = std.math.clamp(@round(a[i] / sc), -127.0, 127.0);
                        d[i] = qv * sc;
                    }
                }
            },
            .argmax => {
                if (n == 0) return error.InvalidDim;
                const a = try self.slotSlice(inst.src_a, n);
                const d = try self.slotSlice(inst.dst, 1);
                var best_i: usize = 0;
                var best_v: f32 = a[0];
                for (a[1..], 1..) |v, i| {
                    if (v > best_v) {
                        best_v = v;
                        best_i = i;
                    }
                }
                d[0] = @floatFromInt(best_i);
            },
        }
        return kind;
    }

    pub fn run(
        self: *MegaVm,
        allocator: std.mem.Allocator,
        tape: []const Hix2MegaTapeOp,
        stop_after_phase: ?u32,
        trace_out: ?*std.ArrayList(PhaseTrace),
    ) !void {
        for (tape) |inst| {
            if (stop_after_phase) |stop| {
                if (inst.phase > stop) break;
            }
            const kind = try self.step(inst);
            if (trace_out) |tr| {
                if (inst.dst < self.slots.len and kind != .nop and kind != .barrier and kind != .halt) {
                    const hlen = switch (kind) {
                        .argmax => @as(usize, 1),
                        .attn_dot => @min(self.slots[inst.dst].len, @as(usize, inst.aux1)),
                        else => @min(self.slots[inst.dst].len, @as(usize, inst.len)),
                    };
                    const hs = hashF32Slice(self.slots[inst.dst][0..hlen]);
                    try tr.append(allocator, .{
                        .phase = inst.phase,
                        .op = kind,
                        .dst = inst.dst,
                        .len = @intCast(hlen),
                        .checksum = hs.checksum,
                        .max_abs = hs.max_abs,
                        .non_finite = hs.non_finite,
                    });
                }
            }
            if (kind == .halt) break;
        }
    }
};

fn compareSlots(ref_vm: MegaVm, cand_vm: MegaVm, slot: u16, tol: f32) struct {
    ok: bool,
    first_bad: ?usize,
    ref_v: f32,
    cand_v: f32,
    max_abs: f32,
    max_rel: f32,
    non_finite: bool,
} {
    if (slot >= ref_vm.slots.len or slot >= cand_vm.slots.len) {
        return .{ .ok = false, .first_bad = 0, .ref_v = 0, .cand_v = 0, .max_abs = 0, .max_rel = 0, .non_finite = false };
    }
    const a = ref_vm.slots[slot];
    const b = cand_vm.slots[slot];
    const n = @min(a.len, b.len);
    var first_bad: ?usize = null;
    var ref_v: f32 = 0;
    var cand_v: f32 = 0;
    var max_abs: f32 = 0;
    var max_rel: f32 = 0;
    var non_finite = false;
    for (0..n) |i| {
        if (!std.math.isFinite(a[i]) or !std.math.isFinite(b[i])) {
            non_finite = true;
            if (first_bad == null) {
                first_bad = i;
                ref_v = a[i];
                cand_v = b[i];
            }
            continue;
        }
        const d = @abs(a[i] - b[i]);
        const rel = d / (@abs(a[i]) + 1e-6);
        if (d > max_abs) max_abs = d;
        if (rel > max_rel) max_rel = rel;
        if (d > tol and first_bad == null) {
            first_bad = i;
            ref_v = a[i];
            cand_v = b[i];
        }
    }
    return .{
        .ok = (first_bad == null and !non_finite),
        .first_bad = first_bad,
        .ref_v = ref_v,
        .cand_v = cand_v,
        .max_abs = max_abs,
        .max_rel = max_rel,
        .non_finite = non_finite,
    };
}

/// Steps reference and candidate tapes phase by phase, comparing all slots at
/// every phase boundary so earlier scratch divergences overwritten by later
/// phases are never skipped.
pub fn bisectByPhase(
    allocator: std.mem.Allocator,
    initial_vm: MegaVm,
    ref_tape: []const Hix2MegaTapeOp,
    cand_tape: []const Hix2MegaTapeOp,
    tol: f32,
) !BisectResult {
    return bisectByPhaseWithVms(allocator, initial_vm, initial_vm, ref_tape, cand_tape, tol);
}

/// Like `bisectByPhase`, but runs the reference and candidate tapes against
/// their respective initial VMs so candidate-declared initial slots are honored.
pub fn bisectByPhaseWithVms(
    allocator: std.mem.Allocator,
    ref_initial_vm: MegaVm,
    cand_initial_vm: MegaVm,
    ref_tape: []const Hix2MegaTapeOp,
    cand_tape: []const Hix2MegaTapeOp,
    tol: f32,
) !BisectResult {
    return bisectByPhaseWithOpts(allocator, ref_initial_vm, cand_initial_vm, ref_tape, cand_tape, tol, null);
}

pub fn bisectByPhaseWithOpts(
    allocator: std.mem.Allocator,
    ref_initial_vm: MegaVm,
    cand_initial_vm: MegaVm,
    ref_tape: []const Hix2MegaTapeOp,
    cand_tape: []const Hix2MegaTapeOp,
    tol: f32,
    stop_after_phase: ?u32,
) !BisectResult {
    if (!std.math.isFinite(tol) or tol < 0.0) return error.InvalidTolerance;
    if (ref_initial_vm.slots.len != cand_initial_vm.slots.len) {
        return .{
            .matched = false,
            .first_diverging_phase = 0,
            .dst_slot = @intCast(@min(ref_initial_vm.slots.len, cand_initial_vm.slots.len)),
        };
    }
    for (ref_initial_vm.slots, cand_initial_vm.slots, 0..) |rs, cs, si| {
        if (rs.len != cs.len) {
            return .{
                .matched = false,
                .first_diverging_phase = 0,
                .dst_slot = @intCast(si),
            };
        }
    }
    var rv = try ref_initial_vm.clone(allocator);
    defer rv.deinit();
    var cv = try cand_initial_vm.clone(allocator);
    defer cv.deinit();

    // Compare initial slot values before executing (or returning early for empty tapes).
    {
        var slot: usize = 0;
        while (slot < @min(rv.slots.len, cv.slots.len)) : (slot += 1) {
            const cmp = compareSlots(rv, cv, @intCast(slot), tol);
            if (!cmp.ok) {
                return .{
                    .matched = false,
                    .first_diverging_phase = 0,
                    .op = null,
                    .dst_slot = @intCast(slot),
                    .first_bad_elem = cmp.first_bad,
                    .ref_val = cmp.ref_v,
                    .cand_val = cmp.cand_v,
                    .max_abs_diff = cmp.max_abs,
                    .max_rel_diff = cmp.max_rel,
                    .non_finite = cmp.non_finite,
                };
            }
        }
    }
    if (ref_tape.len == 0 and cand_tape.len == 0) return .{ .matched = true };

    var r_idx: usize = 0;
    var c_idx: usize = 0;
    var r_halted = false;
    var c_halted = false;

    while ((!r_halted and r_idx < ref_tape.len) or (!c_halted and c_idx < cand_tape.len)) {
        const has_r = !r_halted and r_idx < ref_tape.len;
        const has_c = !c_halted and c_idx < cand_tape.len;
        const phase = if (has_r and has_c)
            @min(ref_tape[r_idx].phase, cand_tape[c_idx].phase)
        else if (has_r)
            ref_tape[r_idx].phase
        else
            cand_tape[c_idx].phase;
        if (stop_after_phase) |stop| {
            if (phase > stop) break;
        }

        const r_start = r_idx;
        while (!r_halted and r_idx < ref_tape.len and ref_tape[r_idx].phase == phase) : (r_idx += 1) {
            if (try rv.step(ref_tape[r_idx]) == .halt) r_halted = true;
        }
        const r_end = r_idx;

        const c_start = c_idx;
        while (!c_halted and c_idx < cand_tape.len and cand_tape[c_idx].phase == phase) : (c_idx += 1) {
            if (try cv.step(cand_tape[c_idx]) == .halt) c_halted = true;
        }
        const c_end = c_idx;

        var slot: usize = 0;
        while (slot < @min(rv.slots.len, cv.slots.len)) : (slot += 1) {
            const cmp = compareSlots(rv, cv, @intCast(slot), tol);
            if (!cmp.ok) {
                // Only attribute `op` when a single non-control writer touched `slot` in this phase.
                var op_kind: ?MegaOpKind = null;
                var ref_writers: usize = 0;
                for (ref_tape[r_start..r_end]) |op| {
                    const k = MegaOpKind.fromByte(op.op) orelse continue;
                    if (k == .nop or k == .barrier or k == .halt) continue;
                    if (op.dst == slot) {
                        ref_writers += 1;
                        op_kind = k;
                    }
                }
                if (ref_writers > 1) {
                    op_kind = null;
                } else if (ref_writers == 0) {
                    var cand_writers: usize = 0;
                    for (cand_tape[c_start..c_end]) |op| {
                        const k = MegaOpKind.fromByte(op.op) orelse continue;
                        if (k == .nop or k == .barrier or k == .halt) continue;
                        if (op.dst == slot) {
                            cand_writers += 1;
                            op_kind = k;
                        }
                    }
                    if (cand_writers > 1) op_kind = null;
                }
                return .{
                    .matched = false,
                    .first_diverging_phase = phase,
                    .op = op_kind,
                    .dst_slot = @intCast(slot),
                    .first_bad_elem = cmp.first_bad,
                    .ref_val = cmp.ref_v,
                    .cand_val = cmp.cand_v,
                    .max_abs_diff = cmp.max_abs,
                    .max_rel_diff = cmp.max_rel,
                    .non_finite = cmp.non_finite,
                };
            }
        }
    }

    return .{ .matched = true };
}

pub const DemoBundle = struct {
    vm: MegaVm,
    tape: []Hix2MegaTapeOp,

    pub fn deinit(self: *DemoBundle, allocator: std.mem.Allocator) void {
        self.vm.deinit();
        allocator.free(self.tape);
    }
};

/// Tiny synthetic transformer block: dim=8, seq=4, ffn=16.
pub fn buildDemoTape(allocator: std.mem.Allocator) !DemoBundle {
    const dim: usize = 8;
    const seq: usize = 4;
    const ffn: usize = 16;
    const slot_sizes = [_]usize{
        dim, // 0: x (input residual)
        dim, // 1: norm_w1
        dim, // 2: normed
        dim * dim, // 3: Wq
        dim, // 4: q
        dim, // 5: q_rope
        seq * dim, // 6: K cache
        seq * dim, // 7: V cache
        dim, // 8: attn_out
        dim, // 9: x1 = x + attn_out
        dim, // 10: norm_w2
        dim, // 11: normed2
        ffn * dim, // 12: Wgate
        ffn * dim, // 13: Wup
        ffn, // 14: gate
        ffn, // 15: up
        ffn, // 16: swiglu
        dim * ffn, // 17: Wdown
        dim, // 18: ffn_out
        dim, // 19: x2 = x1 + ffn_out
        dim, // 20: q_i8
        1, // 21: argmax
    };
    var vm = try MegaVm.init(allocator, &slot_sizes);
    errdefer vm.deinit();

    try vm.fillDeterministic(0, 0x101, 0.5);
    @memset(vm.slots[1], 1.0);
    try vm.fillDeterministic(3, 0x202, 0.3);
    try vm.fillDeterministic(6, 0x303, 0.4);
    try vm.fillDeterministic(7, 0x404, 0.4);
    @memset(vm.slots[10], 1.0);
    try vm.fillDeterministic(12, 0x505, 0.25);
    try vm.fillDeterministic(13, 0x606, 0.25);
    try vm.fillDeterministic(17, 0x707, 0.25);

    const ops = [_]Hix2MegaTapeOp{
        .{ .op = @backingInt(MegaOpKind.rms_norm), .dst = 2, .src_a = 0, .src_b = 1, .len = dim, .phase = 0, .imm_f32 = 1e-5 },
        .{ .op = @backingInt(MegaOpKind.linear), .dst = 4, .src_a = 2, .src_b = 3, .len = dim, .aux0 = dim, .phase = 1 },
        .{ .op = @backingInt(MegaOpKind.rope), .dst = 5, .src_a = 4, .len = dim, .aux0 = 3, .phase = 2, .imm_f32 = 10000.0 },
        .{ .op = @backingInt(MegaOpKind.attn_dot), .dst = 8, .src_a = 5, .src_b = 6, .src_c = 7, .len = dim, .aux0 = seq, .aux1 = dim, .phase = 3 },
        .{ .op = @backingInt(MegaOpKind.add), .dst = 9, .src_a = 0, .src_b = 8, .len = dim, .phase = 4 },
        .{ .op = @backingInt(MegaOpKind.rms_norm), .dst = 11, .src_a = 9, .src_b = 10, .len = dim, .phase = 5, .imm_f32 = 1e-5 },
        .{ .op = @backingInt(MegaOpKind.linear), .dst = 14, .src_a = 11, .src_b = 12, .len = ffn, .aux0 = dim, .phase = 6 },
        .{ .op = @backingInt(MegaOpKind.linear), .dst = 15, .src_a = 11, .src_b = 13, .len = ffn, .aux0 = dim, .phase = 7 },
        .{ .op = @backingInt(MegaOpKind.swiglu), .dst = 16, .src_a = 14, .src_b = 15, .len = ffn, .phase = 8 },
        .{ .op = @backingInt(MegaOpKind.linear), .dst = 18, .src_a = 16, .src_b = 17, .len = dim, .aux0 = ffn, .phase = 9 },
        .{ .op = @backingInt(MegaOpKind.add), .dst = 19, .src_a = 9, .src_b = 18, .len = dim, .phase = 10 },
        .{ .op = @backingInt(MegaOpKind.quant_i8), .dst = 20, .src_a = 19, .len = dim, .phase = 11 },
        .{ .op = @backingInt(MegaOpKind.argmax), .dst = 21, .src_a = 20, .len = dim, .phase = 12 },
        .{ .op = @backingInt(MegaOpKind.halt), .phase = 13 },
    };
    return .{
        .vm = vm,
        .tape = try allocator.dupe(Hix2MegaTapeOp, &ops),
    };
}

fn jsonGetU16(obj: std.json.ObjectMap, key: []const u8, default: u16) !u16 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u16)) @intCast(i) else error.InvalidTape,
        else => error.InvalidTape,
    };
}

fn jsonGetU32(obj: std.json.ObjectMap, key: []const u8, default: u32) !u32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else error.InvalidTape,
        else => error.InvalidTape,
    };
}

fn jsonGetF32(obj: std.json.ObjectMap, key: []const u8, default: f32) !f32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => error.InvalidTape,
    };
}

pub fn loadJsonTape(allocator: std.mem.Allocator, bytes: []const u8) !DemoBundle {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return error.InvalidTape;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidTape;
    const root = parsed.value.object;

    const slots_val = root.get("slots") orelse return error.InvalidTape;
    if (slots_val != .array) return error.InvalidTape;
    const slot_sizes = try allocator.alloc(usize, slots_val.array.items.len);
    defer allocator.free(slot_sizes);
    for (slots_val.array.items, 0..) |sv, i| {
        slot_sizes[i] = switch (sv) {
            .integer => |n| if (n >= 0) @intCast(n) else return error.InvalidTape,
            .array => |arr| arr.items.len,
            else => return error.InvalidTape,
        };
    }

    var vm = try MegaVm.init(allocator, slot_sizes);
    errdefer vm.deinit();
    for (slots_val.array.items, 0..) |sv, i| {
        switch (sv) {
            .integer => try vm.fillDeterministic(i, 0x1000 + i, 0.5),
            .array => |arr| {
                for (arr.items, 0..) |ev, j| {
                    vm.slots[i][j] = switch (ev) {
                        .float => |f| @floatCast(f),
                        .integer => |n| @floatFromInt(n),
                        else => return error.InvalidTape,
                    };
                }
            },
            else => return error.InvalidTape,
        }
    }

    const ops_val = root.get("ops") orelse return error.InvalidTape;
    if (ops_val != .array) return error.InvalidTape;
    const ops = try allocator.alloc(Hix2MegaTapeOp, ops_val.array.items.len);
    errdefer allocator.free(ops);
    for (ops_val.array.items, 0..) |ov, i| {
        if (ov != .object) return error.InvalidTape;
        const obj = ov.object;
        const op_v = obj.get("op") orelse return error.InvalidTape;
        const kind: MegaOpKind = switch (op_v) {
            .string => |s| MegaOpKind.parseName(s) orelse return error.UnknownOp,
            .integer => |n| if (n >= 0 and n <= 255) (MegaOpKind.fromByte(@intCast(n)) orelse return error.UnknownOp) else return error.UnknownOp,
            else => return error.InvalidTape,
        };
        const raw_flags = try jsonGetU16(obj, "flags", 0);
        if (raw_flags > std.math.maxInt(u8)) return error.InvalidTape;
        ops[i] = .{
            .op = @backingInt(kind),
            .flags = @intCast(raw_flags),
            .dst = try jsonGetU16(obj, "dst", 0),
            .src_a = try jsonGetU16(obj, "src_a", 0),
            .src_b = try jsonGetU16(obj, "src_b", 0),
            .src_c = try jsonGetU16(obj, "src_c", 0),
            .len = try jsonGetU16(obj, "len", 0),
            .aux0 = try jsonGetU16(obj, "aux0", 0),
            .aux1 = try jsonGetU16(obj, "aux1", 0),
            .phase = try jsonGetU32(obj, "phase", @intCast(i)),
            .imm_f32 = try jsonGetF32(obj, "imm_f32", 0.0),
        };
    }
    return .{ .vm = vm, .tape = ops };
}

fn injectFaultCopy(allocator: std.mem.Allocator, vm: MegaVm, ref_tape: []const Hix2MegaTapeOp, fault_phase: u32) ![]Hix2MegaTapeOp {
    const cand = try allocator.dupe(Hix2MegaTapeOp, ref_tape);
    errdefer allocator.free(cand);
    var injected = false;
    for (cand) |*op| {
        if (op.phase != fault_phase) continue;
        const kind = MegaOpKind.fromByte(op.op) orelse continue;
        if (kind == .nop or kind == .barrier or kind == .halt or op.len == 0) continue;
        // Skip ops whose src_a/dst cannot support an in-place `scale` of length `op.len`.
        if (op.dst >= vm.slots.len or op.src_a >= vm.slots.len) continue;
        if (op.len > vm.slots[op.dst].len or op.len > vm.slots[op.src_a].len) continue;
        if (kind == .scale and op.imm_f32 == 1.25) {
            op.imm_f32 = 1.5;
        } else {
            op.op = @backingInt(MegaOpKind.scale);
            op.imm_f32 = 1.25;
        }
        injected = true;
        break;
    }
    if (!injected) return error.PhaseNotFound;
    return cand;
}

fn writeJsonF32(out: anytype, v: f32) !void {
    if (std.math.isFinite(v)) {
        try out.print("{d:.6}", .{v});
    } else {
        try out.writeAll("null");
    }
}

pub fn runCli(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var demo = false;
    var tape_path: ?[]const u8 = null;
    var cand_tape_path: ?[]const u8 = null;
    var stop_phase: ?u32 = null;
    var inject_fault_phase: ?u32 = null;
    var tol: f32 = 1e-4;
    var dump_trace = false;
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--demo")) {
            demo = true;
        } else if (std.mem.eql(u8, arg, "--tape")) {
            tape_path = it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--cand-tape")) {
            cand_tape_path = it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--stop-phase")) {
            stop_phase = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--inject-fault-phase")) {
            inject_fault_phase = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--tol")) {
            tol = std.fmt.parseFloat(f32, it.next() orelse return error.InvalidArgs) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--dump-trace")) {
            dump_trace = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir sim-mega (--demo | --tape <json>) [--cand-tape <json> | --inject-fault-phase <p>] [--stop-phase <p>] [--tol <f>] [--dump-trace] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown sim-mega flag: {s}\n", .{arg});
            return 2;
        }
    }

    if (demo == (tape_path != null)) {
        try err_w.writeAll("sim-mega: pass exactly one of --demo or --tape <json>\n");
        return 2;
    }
    if (!std.math.isFinite(tol) or tol < 0.0) {
        try err_w.writeAll("sim-mega: --tol must be finite and non-negative\n");
        return 2;
    }

    var bundle = if (demo)
        try buildDemoTape(allocator)
    else blk: {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, tape_path.?, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(raw);
        break :blk try loadJsonTape(allocator, raw);
    };
    defer bundle.deinit(allocator);

    // Optional candidate tape bisection mode.
    var cand_owned: ?[]Hix2MegaTapeOp = null;
    defer if (cand_owned) |c| allocator.free(c);
    var cand_bundle_opt: ?DemoBundle = null;
    defer if (cand_bundle_opt) |*cb| cb.deinit(allocator);

    const cand_tape_opt: ?[]const Hix2MegaTapeOp = if (inject_fault_phase) |fp| blk: {
        cand_owned = injectFaultCopy(allocator, bundle.vm, bundle.tape, fp) catch |err| switch (err) {
            error.PhaseNotFound => {
                try err_w.print("sim-mega: fault phase {d} not found in tape\n", .{fp});
                return 2;
            },
            else => return err,
        };
        break :blk cand_owned.?;
    } else if (cand_tape_path) |cp| blk: {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, cp, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(raw);
        cand_bundle_opt = try loadJsonTape(allocator, raw);
        break :blk cand_bundle_opt.?.tape;
    } else null;

    if (cand_tape_opt) |cand_tape| {
        const cand_vm = if (cand_bundle_opt) |cb| cb.vm else bundle.vm;
        const br = try bisectByPhaseWithOpts(allocator, bundle.vm, cand_vm, bundle.tape, cand_tape, tol, stop_phase);
        if (inject_fault_phase != null and br.matched) {
            try err_w.print("sim-mega: fault phase {d} produced no observable divergence at tol={e}\n", .{ inject_fault_phase.?, tol });
            return 2;
        }
        if (json_mode) {
            try out.print("{{\"matched\":{s}", .{if (br.matched) "true" else "false"});
            if (br.first_diverging_phase) |p| {
                try out.print(",\"first_diverging_phase\":{d},\"op\":\"{s}\",\"dst_slot\":{d},\"first_bad_elem\":{d},\"ref_val\":", .{
                    p,
                    if (br.op) |ok| ok.name() else "unknown",
                    br.dst_slot orelse 0,
                    br.first_bad_elem orelse 0,
                });
                try writeJsonF32(out, br.ref_val);
                try out.writeAll(",\"cand_val\":");
                try writeJsonF32(out, br.cand_val);
                try out.writeAll(",\"max_abs_diff\":");
                try writeJsonF32(out, br.max_abs_diff);
                try out.writeAll(",\"max_rel_diff\":");
                try writeJsonF32(out, br.max_rel_diff);
                try out.print(",\"non_finite\":{s}", .{if (br.non_finite) "true" else "false"});
            }
            try out.writeAll("}\n");
        } else if (br.matched) {
            try out.writeAll("kir sim-mega: MATCH (0 diverging phases)\n");
        } else {
            try out.print(
                "kir sim-mega: DIVERGENCE at phase={d} op={s} dst_slot={d} elem={d} ref={d:.6} cand={d:.6} max_abs={d:.6} max_rel={d:.6}\n",
                .{
                    br.first_diverging_phase.?,
                    if (br.op) |ok| ok.name() else "unknown",
                    br.dst_slot orelse 0,
                    br.first_bad_elem orelse 0,
                    br.ref_val,
                    br.cand_val,
                    br.max_abs_diff,
                    br.max_rel_diff,
                },
            );
        }
        return if (br.matched) 0 else 1;
    }

    var trace: std.ArrayList(PhaseTrace) = .empty;
    defer trace.deinit(allocator);
    var run_vm = try bundle.vm.clone(allocator);
    defer run_vm.deinit();
    try run_vm.run(allocator, bundle.tape, stop_phase, &trace);

    if (json_mode) {
        try out.print("{{\"op_sizeof\":{d},\"steps\":{d},\"phases\":[", .{ @sizeOf(Hix2MegaTapeOp), trace.items.len });
        for (trace.items, 0..) |t, i| {
            if (i > 0) try out.writeByte(',');
            try out.print(
                "{{\"phase\":{d},\"op\":\"{s}\",\"dst\":{d},\"len\":{d},\"checksum\":\"0x{x:0>16}\",\"max_abs\":",
                .{ t.phase, t.op.name(), t.dst, t.len, t.checksum },
            );
            try writeJsonF32(out, t.max_abs);
            try out.print(",\"non_finite\":{d}}}", .{t.non_finite});
        }
        try out.writeAll("]}\n");
    } else {
        if (dump_trace) {
            for (trace.items) |t| {
                try out.print(
                    "  phase={d:>2} op={s:<10} dst={d:>2} len={d:>3} csum=0x{x:0>16} max_abs={d:.6} nf={d}\n",
                    .{ t.phase, t.op.name(), t.dst, t.len, t.checksum, t.max_abs, t.non_finite },
                );
            }
        }
        try out.print("kir sim-mega: ran {d} steps (Hix2MegaTapeOp={d}B)\n", .{ trace.items.len, @sizeOf(Hix2MegaTapeOp) });
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "sim-mega demo tape runs cleanly and bisects injected fault by phase" {
    const allocator = std.testing.allocator;
    var bundle = try buildDemoTape(allocator);
    defer bundle.deinit(allocator);

    var trace: std.ArrayList(PhaseTrace) = .empty;
    defer trace.deinit(allocator);
    var vm = try bundle.vm.clone(allocator);
    defer vm.deinit();
    try vm.run(allocator, bundle.tape, null, &trace);

    try std.testing.expectEqual(@as(usize, 13), trace.items.len);
    for (trace.items) |t| {
        try std.testing.expectEqual(@as(usize, 0), t.non_finite);
    }
    const argmax_idx = vm.slots[21][0];
    try std.testing.expect(argmax_idx >= 0.0 and argmax_idx < 8.0);

    // Identical tape matches.
    const ok_res = try bisectByPhase(allocator, bundle.vm, bundle.tape, bundle.tape, 1e-5);
    try std.testing.expect(ok_res.matched);

    // Fault at phase 8 (swiglu) is pinpointed to phase 8.
    const bad_tape = try injectFaultCopy(allocator, bundle.vm, bundle.tape, 8);
    defer allocator.free(bad_tape);
    const bad_res = try bisectByPhase(allocator, bundle.vm, bundle.tape, bad_tape, 1e-4);
    try std.testing.expect(!bad_res.matched);
    try std.testing.expectEqual(@as(?u32, 8), bad_res.first_diverging_phase);
    try std.testing.expectEqual(@as(?MegaOpKind, .swiglu), bad_res.op);

    // Phase 12 (argmax) has a 1-element dst with len=8; replacing it with `scale` would OOB.
    try std.testing.expectError(error.PhaseNotFound, injectFaultCopy(allocator, bundle.vm, bundle.tape, 12));
}

test "sim-mega JSON tape loader executes custom ops" {
    const allocator = std.testing.allocator;
    const json_tape =
        \\{
        \\  "slots": [[1.0, -2.0, 3.0, -4.0], [2.0, 2.0, 2.0, 2.0], 4],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 4, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    var bundle = try loadJsonTape(allocator, json_tape);
    defer bundle.deinit(allocator);
    try bundle.vm.run(allocator, bundle.tape, null, null);
    try std.testing.expectEqualSlices(f32, &.{ 3.0, 0.0, 5.0, -2.0 }, bundle.vm.slots[2]);
}

test "sim-mega finishes all ops in stop_after_phase and bisects multi-op phases" {
    const allocator = std.testing.allocator;
    const ref_json =
        \\{
        \\  "slots": [[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 4, 4],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 4, "phase": 0},
        \\    {"op": "add", "dst": 3, "src_a": 2, "src_b": 1, "len": 4, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    const cand_json =
        \\{
        \\  "slots": [[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 4, 4],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 4, "phase": 0},
        \\    {"op": "copy", "dst": 3, "src_a": 2, "len": 4, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    var ref_b = try loadJsonTape(allocator, ref_json);
    defer ref_b.deinit(allocator);
    var cand_b = try loadJsonTape(allocator, cand_json);
    defer cand_b.deinit(allocator);

    var stop_vm = try ref_b.vm.clone(allocator);
    defer stop_vm.deinit();
    try stop_vm.run(allocator, ref_b.tape, 0, null);
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 3.0, 4.0, 5.0 }, stop_vm.slots[2]);
    try std.testing.expectEqualSlices(f32, &.{ 3.0, 4.0, 5.0, 6.0 }, stop_vm.slots[3]);

    const res = try bisectByPhase(allocator, ref_b.vm, ref_b.tape, cand_b.tape, 1e-5);
    try std.testing.expect(!res.matched);
    try std.testing.expectEqual(@as(?u32, 0), res.first_diverging_phase);
    try std.testing.expectEqual(@as(?u16, 3), res.dst_slot);
}

test "sim-mega preserves early scratch divergence overwritten by later phase" {
    const allocator = std.testing.allocator;
    const ref_json =
        \\{
        \\  "slots": [[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 4],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 4, "phase": 0},
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 4, "phase": 1},
        \\    {"op": "halt", "phase": 2}
        \\  ]
        \\}
    ;
    const cand_json =
        \\{
        \\  "slots": [[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 4],
        \\  "ops": [
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 4, "phase": 0},
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 4, "phase": 1},
        \\    {"op": "halt", "phase": 2}
        \\  ]
        \\}
    ;
    var ref_b = try loadJsonTape(allocator, ref_json);
    defer ref_b.deinit(allocator);
    var cand_b = try loadJsonTape(allocator, cand_json);
    defer cand_b.deinit(allocator);

    const res = try bisectByPhase(allocator, ref_b.vm, ref_b.tape, cand_b.tape, 1e-5);
    try std.testing.expect(!res.matched);
    try std.testing.expectEqual(@as(?u32, 0), res.first_diverging_phase);
    try std.testing.expectEqual(@as(?u16, 2), res.dst_slot);
}

test "sim-mega honors candidate initial slots and rejects missing fault phase" {
    const allocator = std.testing.allocator;
    const ref_json =
        \\{
        \\  "slots": [[1.0, 2.0], [1.0, 1.0], 2],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 2, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    const cand_diff_init =
        \\{
        \\  "slots": [[10.0, 2.0], [1.0, 1.0], 2],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 2, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    const cand_diff_len =
        \\{
        \\  "slots": [[1.0, 2.0, 3.0], [1.0, 1.0], 2],
        \\  "ops": [
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 2, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    var ref_b = try loadJsonTape(allocator, ref_json);
    defer ref_b.deinit(allocator);
    var cand_init_b = try loadJsonTape(allocator, cand_diff_init);
    defer cand_init_b.deinit(allocator);
    var cand_len_b = try loadJsonTape(allocator, cand_diff_len);
    defer cand_len_b.deinit(allocator);

    const r1 = try bisectByPhaseWithVms(allocator, ref_b.vm, cand_init_b.vm, ref_b.tape, cand_init_b.tape, 1e-5);
    try std.testing.expect(!r1.matched);
    try std.testing.expectEqual(@as(?u32, 0), r1.first_diverging_phase);
    try std.testing.expectEqual(@as(?u16, 0), r1.dst_slot);

    const r2 = try bisectByPhaseWithVms(allocator, ref_b.vm, cand_len_b.vm, ref_b.tape, cand_len_b.tape, 1e-5);
    try std.testing.expect(!r2.matched);
    try std.testing.expectEqual(@as(?u16, 0), r2.dst_slot);

    try std.testing.expectError(error.PhaseNotFound, injectFaultCopy(allocator, ref_b.vm, ref_b.tape, 999));
    // Phase 1 is a control `halt` (len=0) and must not silently become a no-op fault.
    try std.testing.expectError(error.PhaseNotFound, injectFaultCopy(allocator, ref_b.vm, ref_b.tape, 1));

    // Empty tapes still compare initial VM states.
    const empty_ref =
        \\{"slots": [[1.0, 2.0]], "ops": []}
    ;
    const empty_cand =
        \\{"slots": [[9.0, 2.0]], "ops": []}
    ;
    var er = try loadJsonTape(allocator, empty_ref);
    defer er.deinit(allocator);
    var ec = try loadJsonTape(allocator, empty_cand);
    defer ec.deinit(allocator);
    const r3 = try bisectByPhaseWithVms(allocator, er.vm, ec.vm, er.tape, ec.tape, 1e-5);
    try std.testing.expect(!r3.matched);
    try std.testing.expectEqual(@as(?u32, 0), r3.first_diverging_phase);
    try std.testing.expectEqual(@as(?MegaOpKind, null), r3.op);
    try std.testing.expectEqual(@as(?u16, 0), r3.dst_slot);

    // Multi-writer same-phase slot avoids attributing divergence to a `nop` or first writer.
    const mw_ref =
        \\{
        \\  "slots": [[1.0, 2.0], [1.0, 1.0], 2],
        \\  "ops": [
        \\    {"op": "nop", "phase": 0},
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 0},
        \\    {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 2, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    const mw_cand =
        \\{
        \\  "slots": [[1.0, 2.0], [1.0, 1.0], 2],
        \\  "ops": [
        \\    {"op": "nop", "phase": 0},
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 0},
        \\    {"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 0},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    var mr = try loadJsonTape(allocator, mw_ref);
    defer mr.deinit(allocator);
    var mc = try loadJsonTape(allocator, mw_cand);
    defer mc.deinit(allocator);
    const r4 = try bisectByPhaseWithVms(allocator, mr.vm, mc.vm, mr.tape, mc.tape, 1e-5);
    try std.testing.expect(!r4.matched);
    try std.testing.expectEqual(@as(?u32, 0), r4.first_diverging_phase);
    try std.testing.expectEqual(@as(?MegaOpKind, null), r4.op);
    try std.testing.expectEqual(@as(?u16, 2), r4.dst_slot);
}

test "sim-mega mutates scale(1.25) observably and encodes non-finite JSON floats as null" {
    const allocator = std.testing.allocator;
    const scale_json =
        \\{
        \\  "slots": [[2.0, -4.0], 2],
        \\  "ops": [
        \\    {"op": "scale", "dst": 1, "src_a": 0, "len": 2, "phase": 0, "imm_f32": 1.25},
        \\    {"op": "halt", "phase": 1}
        \\  ]
        \\}
    ;
    var sb = try loadJsonTape(allocator, scale_json);
    defer sb.deinit(allocator);
    const bad = try injectFaultCopy(allocator, sb.vm, sb.tape, 0);
    defer allocator.free(bad);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), bad[0].imm_f32, 1e-6);
    const sr = try bisectByPhase(allocator, sb.vm, sb.tape, bad, 1e-4);
    try std.testing.expect(!sr.matched);
    try std.testing.expectEqual(@as(?u32, 0), sr.first_diverging_phase);

    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    try aw.writer.writeAll("{\"fin\":");
    try writeJsonF32(&aw.writer, 1.5);
    try aw.writer.writeAll(",\"pinf\":");
    try writeJsonF32(&aw.writer, std.math.inf(f32));
    try aw.writer.writeAll(",\"ninf\":");
    try writeJsonF32(&aw.writer, -std.math.inf(f32));
    try aw.writer.writeAll(",\"nan\":");
    try writeJsonF32(&aw.writer, std.math.nan(f32));
    try aw.writer.writeAll("}");
    const json_bytes = try aw.toOwnedSlice();
    defer allocator.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("pinf").? == .null);
    try std.testing.expect(parsed.value.object.get("ninf").? == .null);
    try std.testing.expect(parsed.value.object.get("nan").? == .null);

    try std.testing.expectError(error.InvalidTolerance, bisectByPhaseWithVms(allocator, sb.vm, sb.vm, sb.tape, sb.tape, -1.0));
    try std.testing.expectError(error.InvalidTolerance, bisectByPhaseWithVms(allocator, sb.vm, sb.vm, sb.tape, sb.tape, std.math.nan(f32)));

    const bad_flags =
        \\{"slots": [[1.0]], "ops": [{"op": "nop", "flags": 300, "phase": 0}]}
    ;
    try std.testing.expectError(error.InvalidTape, loadJsonTape(allocator, bad_flags));

    const two_phase_ref =
        \\{"slots": [[1.0, 2.0], [1.0, 1.0], 2], "ops": [{"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 0}, {"op": "add", "dst": 2, "src_a": 0, "src_b": 1, "len": 2, "phase": 1}]}
    ;
    const two_phase_cand =
        \\{"slots": [[1.0, 2.0], [1.0, 1.0], 2], "ops": [{"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 0}, {"op": "copy", "dst": 2, "src_a": 0, "len": 2, "phase": 1}]}
    ;
    var tpr = try loadJsonTape(allocator, two_phase_ref);
    defer tpr.deinit(allocator);
    var tpc = try loadJsonTape(allocator, two_phase_cand);
    defer tpc.deinit(allocator);
    const p0_res = try bisectByPhaseWithOpts(allocator, tpr.vm, tpc.vm, tpr.tape, tpc.tape, 1e-5, 0);
    try std.testing.expect(p0_res.matched);
}
