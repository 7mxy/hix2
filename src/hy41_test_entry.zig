//! Host test entry point for Hy4.1-Flash-INT4 + DFly2.1 (module root at `src/`).

comptime {
    _ = @import("model/hy41/oracle_test.zig");
    _ = @import("model/hy41/pr_b_test.zig");
}
