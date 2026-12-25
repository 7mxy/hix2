// Standalone test entry root allowing `zig build test` to resolve both
// `src/quant/hi2_v7.zig` and `src/loader/hi2_v6.zig` with zero module conflicts.
test {
    _ = @import("quant/hi2_v7.zig");
}
