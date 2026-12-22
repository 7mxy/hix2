const std = @import("std");

comptime {
    _ = @import("model/spotlight_types.zig");
    _ = @import("server/spotlight.zig");
    _ = @import("loader/tokenizer.zig");
    _ = @import("model/lfm3/config.zig");
    _ = @import("model/lfm3/loader.zig");
    _ = @import("model/lfm3/spotlight_head.zig");
}
