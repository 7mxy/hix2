//! Bounded FSM model checker & deterministic shrinking property test helpers (`§20`).
//!
//! Zero runtime overhead, zero GPU dependency, zero model-vs-code drift: tests drive
//! real production Zig types directly via:
//!   - `exploreBfs`: exhaustive small-`N` BFS state-space explorer with visited-state
//!     deduplication, transition/depth budgets, and shortest counterexample trace.
//!   - `forAllShrink`: deterministic SplitMix64 seeded property runner with iterative
//!     shrinking to a minimal failing witness.

const std = @import("std");
const common = @import("common.zig");

/// Deterministic SplitMix64 PRNG for reproducible property tests.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        self.state +%= common.SPLITMIX_GAMMA;
        return common.splitmix64Mix(self.state);
    }

    pub fn nextU32(self: *Rng) u32 {
        return @truncate(self.nextU64() >> 32);
    }

    pub fn rangeUsize(self: *Rng, bound: usize) usize {
        if (bound <= 1) return 0;
        return @intCast(self.nextU64() % @as(u64, bound));
    }

    pub fn nextBool(self: *Rng) bool {
        return (self.nextU64() & 1) != 0;
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn nextF64Unit(self: *Rng) f64 {
        const top53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(top53)) * (1.0 / 9007199254740992.0);
    }
};

pub const ExploreConfig = struct {
    max_states: usize = 4096,
    max_depth: usize = 64,
};

pub fn TraceStep(comptime State: type, comptime Action: type) type {
    return struct {
        /// `null` for the initial state at trace index `0`.
        action: ?Action,
        state: State,
    };
}

pub fn ExploreOutcome(comptime State: type, comptime Action: type) type {
    return union(enum) {
        ok: struct {
            visited_states: usize,
            explored_transitions: usize,
            max_depth_reached: usize,
        },
        budget_exceeded: struct {
            visited_states: usize,
            explored_transitions: usize,
            max_depth_reached: usize,
        },
        violated: struct {
            visited_states: usize,
            explored_transitions: usize,
            /// Shortest sequence from `initial` (index `0`, `action == null`) to the violating state.
            trace: []TraceStep(State, Action),
        },

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            switch (self.*) {
                .violated => |v| allocator.free(v.trace),
                .ok, .budget_exceeded => {},
            }
            self.* = .{ .ok = .{ .visited_states = 0, .explored_transitions = 0, .max_depth_reached = 0 } };
        }
    };
}

/// Exhaustively explores states reachable from `initial` via `actions` in BFS order.
/// `step_fn(state, action)` returns the next state, or `null` when `action` is disabled.
/// `invariant_fn(state)` returns `true` if `state` satisfies all invariants.
/// On the first violation found, reconstructs and returns the shortest counterexample trace.
pub fn exploreBfs(
    comptime State: type,
    comptime Action: type,
    allocator: std.mem.Allocator,
    initial: State,
    actions: []const Action,
    comptime step_fn: fn (State, Action) ?State,
    comptime invariant_fn: fn (State) bool,
    cfg: ExploreConfig,
) !ExploreOutcome(State, Action) {
    const Step = TraceStep(State, Action);
    const Node = struct {
        state: State,
        parent: ?usize,
        action: ?Action,
        depth: usize,
    };

    if (!invariant_fn(initial)) {
        const trace = try allocator.alloc(Step, 1);
        trace[0] = .{ .action = null, .state = initial };
        return .{ .violated = .{
            .visited_states = 1,
            .explored_transitions = 0,
            .trace = trace,
        } };
    }

    var visited: std.AutoHashMapUnmanaged(State, void) = .empty;
    defer visited.deinit(allocator);
    var queue: std.ArrayList(Node) = .empty;
    defer queue.deinit(allocator);

    try visited.put(allocator, initial, {});
    try queue.append(allocator, .{ .state = initial, .parent = null, .action = null, .depth = 0 });

    var head: usize = 0;
    var explored_transitions: usize = 0;
    var max_depth_reached: usize = 0;

    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        if (cur.depth > max_depth_reached) max_depth_reached = cur.depth;
        if (cur.depth >= cfg.max_depth) continue;

        for (actions) |act| {
            const next_state = step_fn(cur.state, act) orelse continue;
            explored_transitions += 1;
            const next_depth = cur.depth + 1;
            if (next_depth > max_depth_reached) max_depth_reached = next_depth;

            if (!invariant_fn(next_state)) {
                var trace_list: std.ArrayList(Step) = .empty;
                errdefer trace_list.deinit(allocator);
                try trace_list.append(allocator, .{ .action = act, .state = next_state });
                var back: ?usize = head;
                while (back) |idx| {
                    const node = queue.items[idx];
                    try trace_list.append(allocator, .{ .action = node.action, .state = node.state });
                    back = node.parent;
                }
                std.mem.reverse(Step, trace_list.items);
                return .{ .violated = .{
                    .visited_states = visited.count(),
                    .explored_transitions = explored_transitions,
                    .trace = try trace_list.toOwnedSlice(allocator),
                } };
            }

            if (visited.contains(next_state)) continue;
            if (visited.count() >= cfg.max_states) {
                return .{ .budget_exceeded = .{
                    .visited_states = visited.count(),
                    .explored_transitions = explored_transitions,
                    .max_depth_reached = max_depth_reached,
                } };
            }
            try visited.put(allocator, next_state, {});
            try queue.append(allocator, .{
                .state = next_state,
                .parent = head,
                .action = act,
                .depth = next_depth,
            });
        }
    }

    return .{ .ok = .{
        .visited_states = visited.count(),
        .explored_transitions = explored_transitions,
        .max_depth_reached = max_depth_reached,
    } };
}

pub fn PropertyResult(comptime T: type) type {
    return union(enum) {
        passed: struct {
            trials_run: usize,
        },
        failed: struct {
            seed: u64,
            failing_trial: usize,
            shrink_steps: usize,
            original: T,
            minimal: T,
        },
    };
}

/// Deterministic seeded property runner with iterative shrinking.
/// `shrink_fn(cur, attempt)` yields candidate strictly smaller than `cur`, or `null` when done.
pub fn forAllShrink(
    comptime T: type,
    seed: u64,
    trials: usize,
    max_shrinks: usize,
    comptime gen_fn: fn (*Rng) T,
    comptime shrink_fn: fn (T, usize) ?T,
    comptime prop_fn: fn (T) bool,
) PropertyResult(T) {
    var rng = Rng.init(seed);
    for (0..trials) |trial| {
        const input = gen_fn(&rng);
        if (prop_fn(input)) continue;

        var minimal = input;
        var shrink_steps: usize = 0;
        while (shrink_steps < max_shrinks) {
            var improved = false;
            var attempt: usize = 0;
            while (shrink_fn(minimal, attempt)) |cand| : (attempt += 1) {
                if (!prop_fn(cand)) {
                    minimal = cand;
                    shrink_steps += 1;
                    improved = true;
                    break;
                }
            }
            if (!improved) break;
        }
        return .{ .failed = .{
            .seed = seed,
            .failing_trial = trial,
            .shrink_steps = shrink_steps,
            .original = input,
            .minimal = minimal,
        } };
    }
    return .{ .passed = .{ .trials_run = trials } };
}

/// Binary/linear shrinker for `u64` moving `value` toward `target`.
pub fn shrinkU64Toward(value: u64, target: u64, attempt: usize) ?u64 {
    if (value == target) return null;
    const dist = if (value > target) value - target else target - value;
    return switch (attempt) {
        0 => target,
        1 => if (dist > 1) (if (value > target) value - dist / 2 else value + dist / 2) else null,
        2 => if (dist > 1) (if (value > target) value - 1 else value + 1) else null,
        else => null,
    };
}

/// Binary/linear shrinker for `u32` moving `value` toward `target`.
pub fn shrinkU32Toward(value: u32, target: u32, attempt: usize) ?u32 {
    const out = shrinkU64Toward(value, target, attempt) orelse return null;
    return @intCast(out);
}

/// Halving shrinker for finite `f64` moving `value` toward `0.0`.
pub fn shrinkF64TowardZero(value: f64, attempt: usize) ?f64 {
    if (!std.math.isFinite(value) or value == 0.0) return null;
    return switch (attempt) {
        0 => 0.0,
        1 => blk: {
            const half = value * 0.5;
            if (half == value or @abs(half) < 1e-12) break :blk null;
            break :blk half;
        },
        else => null,
    };
}

test "exploreBfs deduplicates cycles, finds shortest counterexample, and reports budget" {
    const Action = enum { inc, dec, jump3 };
    const acts = [_]Action{ .inc, .dec, .jump3 };
    const step = struct {
        fn f(s: u8, a: Action) ?u8 {
            return switch (a) {
                .inc => if (s < 10) s + 1 else null,
                .dec => if (s > 0) s - 1 else null,
                .jump3 => if (s + 3 <= 10) s + 3 else null,
            };
        }
    }.f;
    const inv_ok = struct {
        fn f(s: u8) bool {
            return s <= 10;
        }
    }.f;
    const inv_bad = struct {
        fn f(s: u8) bool {
            return s < 6;
        }
    }.f;

    var ok_res = try exploreBfs(u8, Action, std.testing.allocator, 0, &acts, step, inv_ok, .{});
    defer ok_res.deinit(std.testing.allocator);
    try std.testing.expect(ok_res == .ok);
    try std.testing.expectEqual(@as(usize, 11), ok_res.ok.visited_states);

    // Shortest path from 0 to 6 is 0 -> 3 -> 6 (length 3 states, 2 transitions).
    var bad_res = try exploreBfs(u8, Action, std.testing.allocator, 0, &acts, step, inv_bad, .{});
    defer bad_res.deinit(std.testing.allocator);
    try std.testing.expect(bad_res == .violated);
    try std.testing.expectEqual(@as(usize, 3), bad_res.violated.trace.len);
    try std.testing.expectEqual(@as(?Action, null), bad_res.violated.trace[0].action);
    try std.testing.expectEqual(@as(u8, 0), bad_res.violated.trace[0].state);
    try std.testing.expectEqual(@as(u8, 3), bad_res.violated.trace[1].state);
    try std.testing.expectEqual(@as(u8, 6), bad_res.violated.trace[2].state);

    // Budget cap triggers cleanly.
    var bud_res = try exploreBfs(u8, Action, std.testing.allocator, 0, &acts, step, inv_ok, .{ .max_states = 4 });
    defer bud_res.deinit(std.testing.allocator);
    try std.testing.expect(bud_res == .budget_exceeded);
    try std.testing.expectEqual(@as(usize, 4), bud_res.budget_exceeded.visited_states);
}

test "forAllShrink reproduces seed and shrinks to minimal failing witness" {
    const gen = struct {
        fn f(rng: *Rng) u32 {
            return rng.nextU32() % 500;
        }
    }.f;
    const shrink = struct {
        fn f(v: u32, attempt: usize) ?u32 {
            return shrinkU32Toward(v, 0, attempt);
        }
    }.f;
    const prop_fail = struct {
        fn f(v: u32) bool {
            return v < 37;
        }
    }.f;
    const prop_pass = struct {
        fn f(v: u32) bool {
            return v < 500;
        }
    }.f;

    const pass_res = forAllShrink(u32, 0x1234, 200, 64, gen, shrink, prop_pass);
    try std.testing.expect(pass_res == .passed);
    try std.testing.expectEqual(@as(usize, 200), pass_res.passed.trials_run);

    const f1 = forAllShrink(u32, 0xBEEF_CAFE, 200, 64, gen, shrink, prop_fail);
    const f2 = forAllShrink(u32, 0xBEEF_CAFE, 200, 64, gen, shrink, prop_fail);
    try std.testing.expect(f1 == .failed and f2 == .failed);
    try std.testing.expectEqual(f1.failed.original, f2.failed.original);
    try std.testing.expectEqual(@as(u32, 37), f1.failed.minimal);
    try std.testing.expectEqual(@as(u32, 37), f2.failed.minimal);
    try std.testing.expect(f1.failed.shrink_steps > 0);
}
