//! Module root entry inside `src/` for `kv-o1-test` and `kv-o1-smoke`
//! so relative imports across `src/mem/` and `src/hal/` stay within Zig's module root.
const runner = @import("model/kv_o1_test.zig");

pub const main = runner.main;

test {
    _ = @import("mem/kv_o1.zig");
    _ = @import("model/kv_o1_test.zig");
}
