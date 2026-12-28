//! `MiniMax-H3` video DiT + `hw_encode` CPU reference module (`§10F`, `§10C.5`).

pub const config = @import("config.zig");
pub const tensor_map = @import("tensor_map.zig");
pub const loader = @import("loader.zig");
pub const pipeline = @import("pipeline.zig");

test {
    _ = config;
    _ = tensor_map;
    _ = loader;
    _ = pipeline;
}
