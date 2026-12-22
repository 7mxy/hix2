const std = @import("std");

comptime {
    _ = @import("model/spotlight_types.zig");
    _ = @import("server/spotlight.zig");
    _ = @import("loader/tokenizer.zig");
}
