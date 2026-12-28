//! Root test entry for `src/spec/dspine.zig` (allows `patch_table.zig` to import `../hal/aql_graph.zig`).
test {
    _ = @import("spec/dspine.zig");
}
