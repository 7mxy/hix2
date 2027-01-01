const std = @import("std");
const transport = @import("pd/transport.zig");
const local_sdma = @import("pd/local_sdma.zig");

test {
    std.testing.refAllDecls(transport);
    std.testing.refAllDecls(local_sdma);
}
