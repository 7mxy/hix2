const std = @import("std");
const transport = @import("pd/transport.zig");
const transport_common = @import("pd/transport_common.zig");
const transport_tcp_uring = @import("pd/transport_tcp_uring.zig");
const transport_rdma_dmabuf = @import("pd/transport_rdma_dmabuf.zig");
const transport_zcrx_dmabuf = @import("pd/transport_zcrx_dmabuf.zig");
const transport_homa = @import("pd/transport_homa.zig");
const local_sdma = @import("pd/local_sdma.zig");

test {
    std.testing.refAllDecls(transport);
    std.testing.refAllDecls(transport_common);
    std.testing.refAllDecls(transport_tcp_uring);
    std.testing.refAllDecls(transport_rdma_dmabuf);
    std.testing.refAllDecls(transport_zcrx_dmabuf);
    std.testing.refAllDecls(transport_homa);
    std.testing.refAllDecls(local_sdma);
}
