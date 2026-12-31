//! Four rank head. All ranks receive the same normalized rows.
//! Map the selection rank key buffer for peer writes before calling project.
const hal = @import("../../hal/hal.zig");
const bundle = @import("../../hal/kernel_bundle.zig");
const tail = @import("dspine_tail.zig");
// Rank 3 also projects the six hidden states for the correction branch.
// Assign ~3.5k more rows to each of the other ranks to overlap those reads.
pub const prefix_rows = 35840;
pub const last = prefix_rows * 3;
comptime {
    if (last >= tail.V or prefix_rows % 8 != 0 or (tail.V - last) % 8 != 0) @compileError("Invalid D7 output split");
}
pub const Args = extern struct {
    base: u64,
    head: u64,
    packed_va: u64,
    keys: u64,
    ids: u64,
    local: u64 = 0,
    start: u32,
};
pub const Kernels = struct {
    pack: hal.KernelDesc,
    head: hal.KernelDesc,
    select: hal.KernelDesc,
    pub fn load(dev: hal.DeviceHAL, mod: hal.ModuleHandle) !Kernels {
        return bundle.loadRequired(Kernels, dev, mod, .{ .pack = "d7_pack", .head = "d7_head", .select = "d7_select" });
    }
    pub fn project(self: *const Kernels, dev: hal.DeviceHAL, q: hal.QueueHandle, args: Args, sig: ?*hal.Signal) !void {
        try dev.launch(q, self.pack, 7 * tail.D / 512, 256, args, null);
        const rows: u32 = if (args.start == last) tail.V - last else prefix_rows;
        try dev.launch(q, self.head, rows / 8, 256, args, sig);
    }
};
