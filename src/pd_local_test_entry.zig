const std = @import("std");
const local_sdma = @import("pd/local_sdma.zig");

test {
    std.testing.refAllDecls(local_sdma);
}
