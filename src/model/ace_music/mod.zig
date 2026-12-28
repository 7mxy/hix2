//! `ACE-Music-V1-Flash` CPU scaffolding module (`§10E`).
//! Reuses `src/model/dit/` and `src/loader/safetensors.zig`.

pub const config = @import("config.zig");
pub const tensor_map = @import("tensor_map.zig");
pub const wav = @import("wav.zig");
pub const pipeline = @import("pipeline.zig");
pub const loader = @import("loader.zig");

test {
    _ = config;
    _ = tensor_map;
    _ = wav;
    _ = pipeline;
    _ = loader;
}
