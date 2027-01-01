//! Native greedy D7 correction. Queue dependencies carry previous-token IDs
//! directly from the preceding pick. Only the final pick signals the caller.
const hal = @import("../../hal/hal.zig");
const bundle = @import("../../hal/kernel_bundle.zig");
pub const D = 5120;
pub const K = 1024;
pub const V = 129280;
pub const Args = extern struct {
    base: u64,
    hn: u64,
    en: u64,
    scale: u64,
    embed: u64,
    head: u64,
    gate: u64,
    up: u64,
    down: u64,
    shortlist: u64,
    ids: u64,
    norm: u64,
    gu: u64,
    act: u64,
    corr: u64,
    scores: u64,
    proj: u64 = 0,
    step: u32 = 0,
};
const Kernel = hal.KernelDesc;
pub const Kernels = struct {
    hnorm: Kernel,
    hoist: Kernel,
    enorm: Kernel,
    gate: Kernel,
    lookup: Kernel,
    down: Kernel,
    rescale: Kernel,
    score: Kernel,
    pick: Kernel,
    pick_scored: ?Kernel,
    pub fn load(device: hal.DeviceHAL, mod: hal.ModuleHandle) !Kernels {
        var result: Kernels = undefined;
        try bundle.loadRequiredInto(&result, device, mod, .{
            .hnorm = "d7_hnorm",
            .hoist = "d7_hoist",
            .enorm = "d7_enorm",
            .gate = "d7_gate",
            .lookup = "d7_lookup",
            .down = "d7_down",
            .rescale = "d7_rescale",
            .score = "d7_score",
            .pick = "d7_pick",
        });
        try bundle.loadOptionalInto(&result, device, mod, .{ .pick_scored = "d7_pick_scored" }, .allow_missing);
        return result;
    }
    pub fn prepare(self: *const Kernels, dev: hal.DeviceHAL, q: hal.QueueHandle, args: Args, sig: *hal.Signal) !void {
        try dev.launch(q, self.hnorm, 6, 256, args, null);
        try dev.launch(q, self.hoist, 2 * D / 8, 256, args, sig);
    }
    pub fn submit(self: *const Kernels, dev: hal.DeviceHAL, q: hal.QueueHandle, args: Args, scored: bool, sig: *hal.Signal) !void {
        var a = args;
        for (1..7) |j| {
            a.step = @intCast(j);
            if (a.proj != 0) {
                try dev.launch(q, self.lookup, D / 256, 256, a, null);
            } else {
                try dev.launch(q, self.enorm, 1, 256, a, null);
                try dev.launch(q, self.gate, D / 8, 256, a, null);
            }
            try dev.launch(q, self.down, D / 8, 256, a, null);
            try dev.launch(q, self.rescale, 1, 256, a, null);
            try dev.launch(q, self.score, K / 8, 256, a, null);
            try dev.launch(q, if (scored) self.pick_scored.? else self.pick, 1, 256, a, if (j == 6) sig else null);
        }
    }
};
