const std = @import("std");

comptime {
    _ = @import("model/modernbert/test.zig");
    _ = @import("loader/tokenizer.zig");
    _ = @import("loader/model_config.zig");
    _ = @import("model/spotlight_types.zig");
}
