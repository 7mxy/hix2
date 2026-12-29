//! HIX2-KIR Host, KFD, DRM, PCIe & Silicon Unit Prober (`kir probe-hw`).
//!
//! Probes Linux host kernel configuration (`CONFIG_PCI_P2PDMA`, `CONFIG_DMABUF_MOVE_NOTIFY`,
//! `CONFIG_HMM_MIRROR`, `CONFIG_HSA_AMD_P2P`), KFD topology nodes/caches/links/GDS, KFD & AMDGPU
//! DRM ioctls (`AMDKFD_IOC_EXPORT_DMABUF`, `AMDKFD_IOC_IMPORT_DMABUF`, `AMDKFD_IOC_GET_CLOCK_COUNTERS`,
//! `AMDGPU_INFO_DEV_INFO`, `AMDGPU_INFO_HW_IP_INFO`), PCIe topology/ACS/IOMMU/Resizeable-BAR/P2PDMA/ACP
//! devices, and optional compiled `kir_hw_probes.hsaco` kernel metadata.

const std = @import("std");
const builtin = @import("builtin");
const verify_isa = @import("verify_isa.zig");
const targets = @import("targets.zig");

pub const SCHEMA_VERSION = "hix2_probe_hw_v1";

pub const AMDKFD_IOC_MAGIC: u32 = 'K';
pub const AMDKFD_IOC_GET_VERSION = kfdIor(0x01, KfdGetVersionArgs);
pub const AMDKFD_IOC_GET_CLOCK_COUNTERS = kfdIowr(0x05, KfdClockCountersArgs);
pub const AMDKFD_IOC_IMPORT_DMABUF = kfdIowr(0x1D, KfdImportDmabufArgs);
pub const AMDKFD_IOC_EXPORT_DMABUF = kfdIowr(0x24, KfdExportDmabufArgs);

pub const DRM_IOCTL_BASE: u32 = 'd';
pub const DRM_COMMAND_BASE: u32 = 0x40;
pub const DRM_AMDGPU_INFO: u32 = 0x05;
pub const DRM_IOCTL_AMDGPU_INFO = drmIow(DRM_COMMAND_BASE + DRM_AMDGPU_INFO, DrmAmdgpuInfo);

pub const AMDGPU_INFO_HW_IP_INFO: u32 = 0x02;
pub const AMDGPU_INFO_DEV_INFO: u32 = 0x16;

pub fn kfdIor(nr: u32, comptime T: type) u32 {
    return (2 << 30) | (@as(u32, @sizeOf(T)) << 16) | (AMDKFD_IOC_MAGIC << 8) | nr;
}

pub fn kfdIowr(nr: u32, comptime T: type) u32 {
    return (3 << 30) | (@as(u32, @sizeOf(T)) << 16) | (AMDKFD_IOC_MAGIC << 8) | nr;
}

pub fn drmIow(nr: u32, comptime T: type) u32 {
    return (1 << 30) | (@as(u32, @sizeOf(T)) << 16) | (DRM_IOCTL_BASE << 8) | nr;
}

pub const KfdGetVersionArgs = extern struct {
    major_version: u32 = 0,
    minor_version: u32 = 0,
};

pub const KfdClockCountersArgs = extern struct {
    gpu_clock_counter: u64 = 0,
    cpu_clock_counter: u64 = 0,
    system_clock_counter: u64 = 0,
    system_clock_freq: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

pub const KfdImportDmabufArgs = extern struct {
    va_addr: u64 = 0,
    handle: u64 = 0,
    gpu_id: u32 = 0,
    dmabuf_fd: u32 = 0,
};

pub const KfdExportDmabufArgs = extern struct {
    handle: u64 = 0,
    flags: u32 = 0,
    dmabuf_fd: u32 = 0,
};

pub const DrmAmdgpuInfo = extern struct {
    return_pointer: u64 = 0,
    return_size: u32 = 0,
    query: u32 = 0,
    u: extern union {
        query_hw_ip: extern struct {
            ip_type: u32 = 0,
            ip_instance: u32 = 0,
        },
        pad: [4]u32,
    } = .{ .pad = .{ 0, 0, 0, 0 } },
};

pub const DrmAmdgpuInfoHwIp = extern struct {
    hw_ip_version_major: u32 = 0,
    hw_ip_version_minor: u32 = 0,
    capabilities_flags: u64 = 0,
    ib_start_alignment: u32 = 0,
    ib_size_alignment: u32 = 0,
    available_rings: u32 = 0,
    ip_discovery_version: u32 = 0,
};

// Matches Linux UAPI `struct drm_amdgpu_info_device` prefix through high_va_offset.
pub const DrmAmdgpuInfoDevicePrefix = extern struct {
    device_id: u32 = 0,
    chip_rev: u32 = 0,
    external_rev: u32 = 0,
    pci_rev: u32 = 0,
    family: u32 = 0,
    num_shader_engines: u32 = 0,
    num_shader_arrays_per_engine: u32 = 0,
    _pad0: u32 = 0,
    gpu_counter_freq: u64 = 0,
    max_engine_clock: u64 = 0,
    max_memory_clock: u64 = 0,
    cu_active_number: u32 = 0,
    cu_ao_mask: u32 = 0,
    cu_bitmap: [4][4]u32 = @splat(@splat(0)),
    enabled_rb_pipes_mask: u32 = 0,
    num_rb_pipes: u32 = 0,
    num_hw_gfx_contexts: u32 = 0,
    _pad1: u32 = 0,
    virtual_address_offset: u64 = 0,
    virtual_address_max: u64 = 0,
    virtual_address_alignment: u32 = 0,
    pte_fragment_size: u32 = 0,
    gart_page_size: u32 = 0,
    ce_ram_size: u32 = 0,
    vram_type: u32 = 0,
    vram_bit_width: u32 = 0,
    vce_harvest_config: u32 = 0,
    gc_double_offchip_lds_buf: u32 = 0,
    prim_buf_gpu_addr: u64 = 0,
    pos_buf_gpu_addr: u64 = 0,
    cntl_sb_gpu_addr: u64 = 0,
    param_sb_gpu_addr: u64 = 0,
    wave_front_size: u32 = 0,
    num_shader_visible_vgprs: u32 = 0,
    cu_per_shader_array: u32 = 0,
    max_waves_per_cu: u32 = 0,
    max_sclk_level: u32 = 0,
    max_mclk_level: u32 = 0,
    ids_flags: u64 = 0,
};

comptime {
    if (@sizeOf(KfdGetVersionArgs) != 8) @compileError("KfdGetVersionArgs size");
    if (@sizeOf(KfdClockCountersArgs) != 40) @compileError("KfdClockCountersArgs size");
    if (@sizeOf(KfdImportDmabufArgs) != 24) @compileError("KfdImportDmabufArgs size");
    if (@sizeOf(KfdExportDmabufArgs) != 16) @compileError("KfdExportDmabufArgs size");
    if (@sizeOf(DrmAmdgpuInfo) != 32) @compileError("DrmAmdgpuInfo size");
    if (@sizeOf(DrmAmdgpuInfoHwIp) != 32) @compileError("DrmAmdgpuInfoHwIp size");
}

pub const KernelConfigState = enum {
    y,
    m,
    n,
    unknown,

    pub fn asStr(self: KernelConfigState) []const u8 {
        return switch (self) {
            .y => "y",
            .m => "m",
            .n => "n",
            .unknown => "unknown",
        };
    }
};

pub const KernelConfigSummary = struct {
    source_path: []u8,
    pci_p2pdma: KernelConfigState = .unknown,
    dmabuf_move_notify: KernelConfigState = .unknown,
    hmm_mirror: KernelConfigState = .unknown,
    hsa_amd: KernelConfigState = .unknown,
    hsa_amd_p2p: KernelConfigState = .unknown,
    drm_amdgpu: KernelConfigState = .unknown,

    pub fn deinit(self: *KernelConfigSummary, allocator: std.mem.Allocator) void {
        allocator.free(self.source_path);
        self.source_path = &.{};
    }
};

pub const KfdCacheInfo = struct {
    level: u32 = 0,
    size_kb: u32 = 0,
    line_size: u32 = 0,
    cache_type: u32 = 0,
};

pub const KfdLinkInfo = struct {
    link_type: u32 = 0,
    node_to: u32 = 0,
    max_bandwidth_mbps: u32 = 0,
    min_latency_ns: u32 = 0,
    flags: u32 = 0,
};

pub const KfdGpuNode = struct {
    node_id: u32,
    gpu_id: u32,
    name: []u8,
    gfx_target_version: u32 = 0,
    drm_render_minor: u32 = 0,
    simd_count: u32 = 0,
    simd_per_cu: u32 = 0,
    max_waves_per_simd: u32 = 0,
    lds_size_kb: u32 = 0,
    gds_size_bytes: u32 = 0,
    num_gws: u32 = 0,
    vram_bytes: u64 = 0,
    location_id: u32 = 0,
    domain: u32 = 0,
    capability: u32 = 0,
    caches: []KfdCacheInfo = &.{},
    io_links: []KfdLinkInfo = &.{},

    pub fn deinit(self: *KfdGpuNode, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.caches);
        allocator.free(self.io_links);
    }
};

pub const AcsInfo = struct {
    readable: bool = false,
    present: bool = false,
    ext_cap_offset: u16 = 0,
    cap_reg: u16 = 0,
    ctrl_reg: u16 = 0,
    source_validation: bool = false,
    translation_blocking: bool = false,
    p2p_request_redirect: bool = false,
    p2p_completion_redirect: bool = false,
    upstream_forwarding: bool = false,
    p2p_egress_control: bool = false,
    direct_translated_p2p: bool = false,
};

pub const PciRole = enum {
    gpu_vga,
    gpu_display,
    acp_audio_coprocessor,
    hda_audio,
    pci_bridge,
    other,

    pub fn asStr(self: PciRole) []const u8 {
        return switch (self) {
            .gpu_vga => "gpu_vga",
            .gpu_display => "gpu_display",
            .acp_audio_coprocessor => "acp_audio_coprocessor",
            .hda_audio => "hda_audio",
            .pci_bridge => "pci_bridge",
            .other => "other",
        };
    }
};

pub const PciBridgeHop = struct {
    bdf: []u8,
    vendor_id: u16 = 0,
    device_id: u16 = 0,
    acs: AcsInfo = .{},

    pub fn deinit(self: *PciBridgeHop, allocator: std.mem.Allocator) void {
        allocator.free(self.bdf);
    }
};

pub const PciAmdDevice = struct {
    bdf: []u8,
    device_id: u16 = 0,
    class_code: u32 = 0,
    role: PciRole = .other,
    iommu_group: ?u32 = null,
    numa_node: i32 = -1,
    current_link_speed: []u8,
    current_link_width: []u8,
    max_link_speed: []u8,
    max_link_width: []u8,
    p2pdma_present: bool = false,
    bar0_bytes: u64 = 0,
    resizeable_bar: bool = false,
    acs: AcsInfo = .{},
    upstream_bridges: []PciBridgeHop = &.{},

    pub fn deinit(self: *PciAmdDevice, allocator: std.mem.Allocator) void {
        allocator.free(self.bdf);
        allocator.free(self.current_link_speed);
        allocator.free(self.current_link_width);
        allocator.free(self.max_link_speed);
        allocator.free(self.max_link_width);
        for (self.upstream_bridges) |*b| b.deinit(allocator);
        allocator.free(self.upstream_bridges);
    }
};

pub const IoctlProbeStatus = struct {
    attempted: bool = false,
    kfd_opened: bool = false,
    kfd_version_major: u32 = 0,
    kfd_version_minor: u32 = 0,
    clock_counter_ok: bool = false,
    gpu_clock_counter: u64 = 0,
    system_clock_freq: u64 = 0,
    export_dmabuf_supported: ?bool = null,
    export_dmabuf_errno: i32 = 0,
    import_dmabuf_supported: ?bool = null,
    import_dmabuf_errno: i32 = 0,
    drm_dev_info_ok: bool = false,
    drm_family: u32 = 0,
    drm_num_shader_engines: u32 = 0,
    drm_num_sh_per_se: u32 = 0,
    drm_cu_active: u32 = 0,
    drm_enabled_rb_pipes_mask: u32 = 0,
    drm_vram_type: u32 = 0,
    drm_vram_bit_width: u32 = 0,
    drm_ids_flags: u64 = 0,
    vcn_dec_rings: u32 = 0,
    vcn_enc_rings: u32 = 0,
    vcn_jpeg_rings: u32 = 0,
    sdma_rings: u32 = 0,
    gfx_rings: u32 = 0,
    note: []u8,

    pub fn deinit(self: *IoctlProbeStatus, allocator: std.mem.Allocator) void {
        allocator.free(self.note);
        self.note = &.{};
    }
};

pub const HsacoKernelSummary = struct {
    name: []u8,
    present: bool = false,
    vgpr_count: u32 = 0,
    sgpr_count: u32 = 0,
    lds_bytes: u32 = 0,
    scratch_bytes: u32 = 0,
};

pub const HsacoAuditSummary = struct {
    path: []u8,
    loaded: bool = false,
    error_detail: []u8,
    kernels: []HsacoKernelSummary = &.{},

    pub fn deinit(self: *HsacoAuditSummary, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.error_detail);
        for (self.kernels) |k| allocator.free(k.name);
        allocator.free(self.kernels);
    }
};

pub const HwProbeReport = struct {
    schema: []const u8 = SCHEMA_VERSION,
    os_tag: []const u8,
    arch_tag: []const u8,
    kernel_config: KernelConfigSummary,
    kfd_nodes: []KfdGpuNode = &.{},
    pci_amd_devices: []PciAmdDevice = &.{},
    acp_devices_found: u32 = 0,
    acs_p2p_redirect_bridges: u32 = 0,
    ioctls: IoctlProbeStatus,
    hsaco_audit: ?HsacoAuditSummary = null,

    pub fn deinit(self: *HwProbeReport, allocator: std.mem.Allocator) void {
        self.kernel_config.deinit(allocator);
        for (self.kfd_nodes) |*n| n.deinit(allocator);
        allocator.free(self.kfd_nodes);
        for (self.pci_amd_devices) |*d| d.deinit(allocator);
        allocator.free(self.pci_amd_devices);
        self.ioctls.deinit(allocator);
        if (self.hsaco_audit) |*ha| ha.deinit(allocator);
    }
};

pub const ProbeOptions = struct {
    sys_root: []const u8 = "/sys",
    proc_root: []const u8 = "/proc",
    boot_dir: []const u8 = "/boot",
    dev_root: []const u8 = "/dev",
    hsaco_path: ?[]const u8 = null,
    llvm_bin: ?[]const u8 = null,
};

fn readSmallFileOpt(allocator: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes)) catch null;
}

fn readTrimmedOpt(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !?[]u8 {
    const raw = readSmallFileOpt(allocator, io, path, 4096) orelse return null;
    defer allocator.free(raw);
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return try allocator.dupe(u8, trimmed);
}

fn parsePropU32(text: []const u8, key: []const u8) ?u32 {
    var it = std.mem.tokenizeAny(u8, text, "\r\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u32, v, 10) catch null;
        }
    }
    return null;
}

fn parsePropU64(text: []const u8, key: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, text, "\r\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u64, v, 10) catch null;
        }
    }
    return null;
}

fn parseKernelConfigKey(text: []const u8, key: []const u8) KernelConfigState {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, key)) {
            if (line.len > key.len and line[key.len] == '=') {
                const val = line[key.len + 1 ..];
                if (std.mem.eql(u8, val, "y")) return .y;
                if (std.mem.eql(u8, val, "m")) return .m;
                if (std.mem.eql(u8, val, "n")) return .n;
            }
        }
        if (std.mem.startsWith(u8, line, "# ") and std.mem.endsWith(u8, line, " is not set")) {
            const inner = line[2 .. line.len - " is not set".len];
            if (std.mem.eql(u8, inner, key)) return .n;
        }
    }
    return .unknown;
}

fn populateKernelConfigFromText(text: []const u8, out: *KernelConfigSummary) void {
    out.pci_p2pdma = parseKernelConfigKey(text, "CONFIG_PCI_P2PDMA");
    out.dmabuf_move_notify = parseKernelConfigKey(text, "CONFIG_DMABUF_MOVE_NOTIFY");
    out.hmm_mirror = parseKernelConfigKey(text, "CONFIG_HMM_MIRROR");
    out.hsa_amd = parseKernelConfigKey(text, "CONFIG_HSA_AMD");
    out.hsa_amd_p2p = parseKernelConfigKey(text, "CONFIG_HSA_AMD_P2P");
    out.drm_amdgpu = parseKernelConfigKey(text, "CONFIG_DRM_AMDGPU");
}

pub fn probeKernelConfig(
    allocator: std.mem.Allocator,
    io: std.Io,
    proc_root: []const u8,
    boot_dir: []const u8,
) !KernelConfigSummary {
    // 1. Plain `<proc_root>/config` (used in tests or custom mounts)
    const plain_proc = try std.fmt.allocPrint(allocator, "{s}/config", .{proc_root});
    defer allocator.free(plain_proc);
    if (readSmallFileOpt(allocator, io, plain_proc, 8 * 1024 * 1024)) |txt| {
        defer allocator.free(txt);
        var sum = KernelConfigSummary{ .source_path = try allocator.dupe(u8, plain_proc) };
        populateKernelConfigFromText(txt, &sum);
        return sum;
    }

    // 2. `<proc_root>/config.gz`
    const gz_proc = try std.fmt.allocPrint(allocator, "{s}/config.gz", .{proc_root});
    defer allocator.free(gz_proc);
    if (readSmallFileOpt(allocator, io, gz_proc, 4 * 1024 * 1024)) |gz_bytes| {
        defer allocator.free(gz_bytes);
        var window_buf: [std.compress.flate.max_window_len]u8 = undefined;
        var in: std.Io.Reader = .fixed(gz_bytes);
        var stream: std.compress.flate.Decompress = .init(&in, .gzip, &window_buf);
        if (stream.reader.allocRemaining(allocator, .limited(8 * 1024 * 1024))) |txt| {
            defer allocator.free(txt);
            var sum = KernelConfigSummary{ .source_path = try allocator.dupe(u8, gz_proc) };
            populateKernelConfigFromText(txt, &sum);
            return sum;
        } else |_| {}
    }

    // 3. Fallback `<boot_dir>/config-*`
    var bdir = std.Io.Dir.cwd().openDir(io, boot_dir, .{ .iterate = true }) catch {
        return .{ .source_path = try allocator.dupe(u8, "unavailable") };
    };
    defer bdir.close(io);
    var it = bdir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory) continue;
        if (!std.mem.startsWith(u8, entry.name, "config-")) continue;
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ boot_dir, entry.name });
        defer allocator.free(full);
        if (readSmallFileOpt(allocator, io, full, 8 * 1024 * 1024)) |txt| {
            defer allocator.free(txt);
            var sum = KernelConfigSummary{ .source_path = try allocator.dupe(u8, full) };
            populateKernelConfigFromText(txt, &sum);
            return sum;
        }
    }

    return .{ .source_path = try allocator.dupe(u8, "unavailable") };
}

pub fn probeKfdTopology(allocator: std.mem.Allocator, io: std.Io, sys_root: []const u8) ![]KfdGpuNode {
    const nodes_dir_path = try std.fmt.allocPrint(allocator, "{s}/class/kfd/kfd/topology/nodes", .{sys_root});
    defer allocator.free(nodes_dir_path);

    var nodes_dir = std.Io.Dir.cwd().openDir(io, nodes_dir_path, .{ .iterate = true }) catch {
        return try allocator.alloc(KfdGpuNode, 0);
    };
    defer nodes_dir.close(io);

    var nodes = std.ArrayList(KfdGpuNode).empty;
    errdefer {
        for (nodes.items) |*n| n.deinit(allocator);
        nodes.deinit(allocator);
    }

    var it = nodes_dir.iterate();
    while (try it.next(io)) |entry| {
        const node_id = std.fmt.parseInt(u32, entry.name, 10) catch continue;
        const gid_path = try std.fmt.allocPrint(allocator, "{s}/{s}/gpu_id", .{ nodes_dir_path, entry.name });
        defer allocator.free(gid_path);
        const gid_str = (try readTrimmedOpt(allocator, io, gid_path)) orelse continue;
        defer allocator.free(gid_str);
        const gpu_id = std.fmt.parseInt(u32, gid_str, 10) catch continue;
        if (gpu_id == 0) continue;

        const props_path = try std.fmt.allocPrint(allocator, "{s}/{s}/properties", .{ nodes_dir_path, entry.name });
        defer allocator.free(props_path);
        const props = readSmallFileOpt(allocator, io, props_path, 32 * 1024) orelse continue;
        defer allocator.free(props);

        const name_path = try std.fmt.allocPrint(allocator, "{s}/{s}/name", .{ nodes_dir_path, entry.name });
        defer allocator.free(name_path);
        const dev_name = (try readTrimmedOpt(allocator, io, name_path)) orelse try allocator.dupe(u8, "unknown");
        errdefer allocator.free(dev_name);

        const mb_path = try std.fmt.allocPrint(allocator, "{s}/{s}/mem_banks/0/properties", .{ nodes_dir_path, entry.name });
        defer allocator.free(mb_path);
        const vram_bytes: u64 = if (readSmallFileOpt(allocator, io, mb_path, 8192)) |mb| blk: {
            defer allocator.free(mb);
            break :blk parsePropU64(mb, "size_in_bytes") orelse 0;
        } else 0;

        // Caches
        var caches_list = std.ArrayList(KfdCacheInfo).empty;
        errdefer caches_list.deinit(allocator);
        const caches_path = try std.fmt.allocPrint(allocator, "{s}/{s}/caches", .{ nodes_dir_path, entry.name });
        defer allocator.free(caches_path);
        if (std.Io.Dir.cwd().openDir(io, caches_path, .{ .iterate = true })) |cdir_val| {
            var cdir = cdir_val;
            defer cdir.close(io);
            var cit = cdir.iterate();
            while (try cit.next(io)) |ce| {
                _ = std.fmt.parseInt(u32, ce.name, 10) catch continue;
                const cp = try std.fmt.allocPrint(allocator, "{s}/{s}/properties", .{ caches_path, ce.name });
                defer allocator.free(cp);
                const ctxt = readSmallFileOpt(allocator, io, cp, 4096) orelse continue;
                defer allocator.free(ctxt);
                try caches_list.append(allocator, .{
                    .level = parsePropU32(ctxt, "level") orelse 0,
                    .size_kb = parsePropU32(ctxt, "size_in_kb") orelse 0,
                    .line_size = parsePropU32(ctxt, "cache_line_size") orelse 0,
                    .cache_type = parsePropU32(ctxt, "type") orelse 0,
                });
            }
        } else |_| {}

        // IO Links
        var links_list = std.ArrayList(KfdLinkInfo).empty;
        errdefer links_list.deinit(allocator);
        const links_path = try std.fmt.allocPrint(allocator, "{s}/{s}/io_links", .{ nodes_dir_path, entry.name });
        defer allocator.free(links_path);
        if (std.Io.Dir.cwd().openDir(io, links_path, .{ .iterate = true })) |ldir_val| {
            var ldir = ldir_val;
            defer ldir.close(io);
            var lit = ldir.iterate();
            while (try lit.next(io)) |le| {
                _ = std.fmt.parseInt(u32, le.name, 10) catch continue;
                const lp = try std.fmt.allocPrint(allocator, "{s}/{s}/properties", .{ links_path, le.name });
                defer allocator.free(lp);
                const ltxt = readSmallFileOpt(allocator, io, lp, 4096) orelse continue;
                defer allocator.free(ltxt);
                try links_list.append(allocator, .{
                    .link_type = parsePropU32(ltxt, "type") orelse 0,
                    .node_to = parsePropU32(ltxt, "node_to") orelse 0,
                    .max_bandwidth_mbps = parsePropU32(ltxt, "max_bandwidth") orelse 0,
                    .min_latency_ns = parsePropU32(ltxt, "min_latency") orelse 0,
                    .flags = parsePropU32(ltxt, "flags") orelse 0,
                });
            }
        } else |_| {}

        try nodes.append(allocator, .{
            .node_id = node_id,
            .gpu_id = gpu_id,
            .name = dev_name,
            .gfx_target_version = parsePropU32(props, "gfx_target_version") orelse 0,
            .drm_render_minor = parsePropU32(props, "drm_render_minor") orelse 0,
            .simd_count = parsePropU32(props, "simd_count") orelse 0,
            .simd_per_cu = parsePropU32(props, "simd_per_cu") orelse 0,
            .max_waves_per_simd = parsePropU32(props, "max_waves_per_simd") orelse 0,
            .lds_size_kb = parsePropU32(props, "lds_size_in_kb") orelse 0,
            .gds_size_bytes = parsePropU32(props, "gds_size_in_bytes") orelse 0,
            .num_gws = parsePropU32(props, "num_gws") orelse 0,
            .vram_bytes = vram_bytes,
            .location_id = parsePropU32(props, "location_id") orelse 0,
            .domain = parsePropU32(props, "domain") orelse 0,
            .capability = parsePropU32(props, "capability") orelse 0,
            .caches = try caches_list.toOwnedSlice(allocator),
            .io_links = try links_list.toOwnedSlice(allocator),
        });
    }

    std.mem.sort(KfdGpuNode, nodes.items, {}, struct {
        fn lessThan(_: void, a: KfdGpuNode, b: KfdGpuNode) bool {
            return a.node_id < b.node_id;
        }
    }.lessThan);
    return try nodes.toOwnedSlice(allocator);
}

fn readU16Le(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

fn readU32Le(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

/// Decodes PCIe Extended Capability 0x000D (Access Control Services, ACS) from PCI config space.
pub fn parsePciConfigAcs(cfg: []const u8) AcsInfo {
    if (cfg.len < 0x104) {
        return .{ .readable = false };
    }
    var off: usize = 0x100;
    var hops: usize = 0;
    while (off >= 0x100 and off + 8 <= cfg.len and hops < 128) : (hops += 1) {
        const hdr = readU32Le(cfg, off);
        if (hdr == 0 or hdr == 0xffff_ffff) break;
        const cap_id: u16 = @intCast(hdr & 0xffff);
        const next_off: usize = @intCast((hdr >> 20) & 0xffc);
        if (cap_id == 0x000D) {
            const cap_reg = readU16Le(cfg, off + 4);
            const ctrl_reg = readU16Le(cfg, off + 6);
            return .{
                .readable = true,
                .present = true,
                .ext_cap_offset = @intCast(off),
                .cap_reg = cap_reg,
                .ctrl_reg = ctrl_reg,
                .source_validation = (ctrl_reg & (1 << 0)) != 0,
                .translation_blocking = (ctrl_reg & (1 << 1)) != 0,
                .p2p_request_redirect = (ctrl_reg & (1 << 2)) != 0,
                .p2p_completion_redirect = (ctrl_reg & (1 << 3)) != 0,
                .upstream_forwarding = (ctrl_reg & (1 << 4)) != 0,
                .p2p_egress_control = (ctrl_reg & (1 << 5)) != 0,
                .direct_translated_p2p = (ctrl_reg & (1 << 6)) != 0,
            };
        }
        if (next_off == 0 or next_off == off) break;
        off = next_off;
    }
    return .{ .readable = true, .present = false };
}

/// Returns true when PCIe Extended Capability 0x0015 (Resizable BAR) is present
/// with at least one advertised resizable BAR entry (ctrl bits [7:5] != 0).
/// Returns false when config space is unreadable/truncated or lacks the capability.
pub fn parsePciConfigRebar(cfg: []const u8) bool {
    if (cfg.len < 0x10C) return false;
    var off: usize = 0x100;
    var hops: usize = 0;
    while (off >= 0x100 and off + 4 <= cfg.len and hops < 128) : (hops += 1) {
        const hdr = readU32Le(cfg, off);
        if (hdr == 0 or hdr == 0xffff_ffff) break;
        const cap_id: u16 = @intCast(hdr & 0xffff);
        const next_off: usize = @intCast((hdr >> 20) & 0xffc);
        if (cap_id == 0x0015) {
            if (off + 12 > cfg.len) return false;
            const ctrl_reg = readU32Le(cfg, off + 8);
            const num_bars = (ctrl_reg >> 5) & 0x7;
            return num_bars != 0;
        }
        if (next_off == 0 or next_off == off) break;
        off = next_off;
    }
    return false;
}

fn parseHexPrefixed(s: []const u8) ?u32 {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.startsWith(u8, t, "0x") or std.mem.startsWith(u8, t, "0X")) {
        return std.fmt.parseInt(u32, t[2..], 16) catch null;
    }
    return std.fmt.parseInt(u32, t, 16) catch null;
}

fn parseBar0Size(resource_text: []const u8) u64 {
    var lines = std.mem.splitScalar(u8, resource_text, '\n');
    const first = lines.next() orelse return 0;
    var cols = std.mem.tokenizeAny(u8, first, " \t\r");
    const start_s = cols.next() orelse return 0;
    const end_s = cols.next() orelse return 0;
    const start_v = std.fmt.parseInt(u64, if (std.mem.startsWith(u8, start_s, "0x")) start_s[2..] else start_s, 16) catch return 0;
    const end_v = std.fmt.parseInt(u64, if (std.mem.startsWith(u8, end_s, "0x")) end_s[2..] else end_s, 16) catch return 0;
    if (end_v <= start_v) return 0;
    return (end_v - start_v) + 1;
}

fn classifyPciRole(class_code: u32) PciRole {
    const base_sub = class_code >> 8;
    return switch (base_sub) {
        0x0300 => .gpu_vga,
        0x0380 => .gpu_display,
        0x0480 => .acp_audio_coprocessor,
        0x0403 => .hda_audio,
        0x0604 => .pci_bridge,
        else => .other,
    };
}

fn isBdfSegment(seg: []const u8) bool {
    // Expect DDDD:BB:DD.F (12 chars)
    if (seg.len != 12) return false;
    return seg[4] == ':' and seg[7] == ':' and seg[10] == '.';
}

pub fn probePciTopology(
    allocator: std.mem.Allocator,
    io: std.Io,
    sys_root: []const u8,
) !struct { devices: []PciAmdDevice, acp_count: u32, acs_redirect_bridges: u32 } {
    const pci_dir_path = try std.fmt.allocPrint(allocator, "{s}/bus/pci/devices", .{sys_root});
    defer allocator.free(pci_dir_path);

    var pdir = std.Io.Dir.cwd().openDir(io, pci_dir_path, .{ .iterate = true }) catch {
        return .{ .devices = try allocator.alloc(PciAmdDevice, 0), .acp_count = 0, .acs_redirect_bridges = 0 };
    };
    defer pdir.close(io);

    var devs = std.ArrayList(PciAmdDevice).empty;
    errdefer {
        for (devs.items) |*d| d.deinit(allocator);
        devs.deinit(allocator);
    }
    var seen_bridges = std.StringHashMapUnmanaged(void).empty;
    defer {
        var sit = seen_bridges.keyIterator();
        while (sit.next()) |k| allocator.free(k.*);
        seen_bridges.deinit(allocator);
    }
    var acp_count: u32 = 0;
    var acs_redirect_bridges: u32 = 0;

    var it = pdir.iterate();
    while (try it.next(io)) |entry| {
        const dev_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ pci_dir_path, entry.name });
        defer allocator.free(dev_dir);

        const vend_path = try std.fmt.allocPrint(allocator, "{s}/vendor", .{dev_dir});
        defer allocator.free(vend_path);
        const vend_s = (try readTrimmedOpt(allocator, io, vend_path)) orelse continue;
        defer allocator.free(vend_s);
        const vend = parseHexPrefixed(vend_s) orelse continue;
        if (vend != 0x1002) continue;

        const devid_path = try std.fmt.allocPrint(allocator, "{s}/device", .{dev_dir});
        defer allocator.free(devid_path);
        const devid_s = (try readTrimmedOpt(allocator, io, devid_path)) orelse try allocator.dupe(u8, "0x0");
        defer allocator.free(devid_s);
        const dev_id: u16 = @truncate(parseHexPrefixed(devid_s) orelse 0);

        const cls_path = try std.fmt.allocPrint(allocator, "{s}/class", .{dev_dir});
        defer allocator.free(cls_path);
        const cls_s = (try readTrimmedOpt(allocator, io, cls_path)) orelse try allocator.dupe(u8, "0x0");
        defer allocator.free(cls_s);
        const class_code = parseHexPrefixed(cls_s) orelse 0;
        const role = classifyPciRole(class_code);
        if (role == .acp_audio_coprocessor) acp_count += 1;

        var iommu_group: ?u32 = null;
        const iommu_path = try std.fmt.allocPrint(allocator, "{s}/iommu_group", .{dev_dir});
        defer allocator.free(iommu_path);
        var link_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.Io.Dir.cwd().readLink(io, iommu_path, &link_buf)) |n| {
            const target = link_buf[0..n];
            const base = std.fs.path.basename(target);
            iommu_group = std.fmt.parseInt(u32, base, 10) catch null;
        } else |_| {}

        const numa_path = try std.fmt.allocPrint(allocator, "{s}/numa_node", .{dev_dir});
        defer allocator.free(numa_path);
        const numa_node: i32 = if (try readTrimmedOpt(allocator, io, numa_path)) |ns| blk: {
            defer allocator.free(ns);
            break :blk std.fmt.parseInt(i32, ns, 10) catch -1;
        } else -1;

        const cls_spd = try std.fmt.allocPrint(allocator, "{s}/current_link_speed", .{dev_dir});
        defer allocator.free(cls_spd);
        const cur_spd = (try readTrimmedOpt(allocator, io, cls_spd)) orelse try allocator.dupe(u8, "unknown");
        errdefer allocator.free(cur_spd);

        const cls_w = try std.fmt.allocPrint(allocator, "{s}/current_link_width", .{dev_dir});
        defer allocator.free(cls_w);
        const cur_w = (try readTrimmedOpt(allocator, io, cls_w)) orelse try allocator.dupe(u8, "unknown");
        errdefer allocator.free(cur_w);

        const max_spd_p = try std.fmt.allocPrint(allocator, "{s}/max_link_speed", .{dev_dir});
        defer allocator.free(max_spd_p);
        const max_spd = (try readTrimmedOpt(allocator, io, max_spd_p)) orelse try allocator.dupe(u8, "unknown");
        errdefer allocator.free(max_spd);

        const max_w_p = try std.fmt.allocPrint(allocator, "{s}/max_link_width", .{dev_dir});
        defer allocator.free(max_w_p);
        const max_w = (try readTrimmedOpt(allocator, io, max_w_p)) orelse try allocator.dupe(u8, "unknown");
        errdefer allocator.free(max_w);

        const p2p_dist = try std.fmt.allocPrint(allocator, "{s}/p2pdma/dist", .{dev_dir});
        defer allocator.free(p2p_dist);
        const p2p_dir_p = try std.fmt.allocPrint(allocator, "{s}/p2pdma", .{dev_dir});
        defer allocator.free(p2p_dir_p);
        var p2pdma_present = false;
        if (readSmallFileOpt(allocator, io, p2p_dist, 256)) |b| {
            allocator.free(b);
            p2pdma_present = true;
        } else if (std.Io.Dir.cwd().openDir(io, p2p_dir_p, .{})) |d| {
            var tmp_d = d;
            tmp_d.close(io);
            p2pdma_present = true;
        } else |_| {}

        const res_path = try std.fmt.allocPrint(allocator, "{s}/resource", .{dev_dir});
        defer allocator.free(res_path);
        const bar0_bytes: u64 = if (readSmallFileOpt(allocator, io, res_path, 4096)) |rtxt| blk: {
            defer allocator.free(rtxt);
            break :blk parseBar0Size(rtxt);
        } else 0;

        const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config", .{dev_dir});
        defer allocator.free(cfg_path);
        var acs: AcsInfo = .{ .readable = false };
        var resizeable_bar = false;
        if (readSmallFileOpt(allocator, io, cfg_path, 4096)) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            acs = parsePciConfigAcs(cfg_bytes);
            resizeable_bar = parsePciConfigRebar(cfg_bytes);
        }

        // Walk upstream bridges via realPathFile of dev_dir
        var bridges = std.ArrayList(PciBridgeHop).empty;
        errdefer {
            for (bridges.items) |*b| b.deinit(allocator);
            bridges.deinit(allocator);
        }
        var real_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.Io.Dir.cwd().realPathFile(io, dev_dir, &real_buf)) |n| {
            const real_p = real_buf[0..n];
            var seg_it = std.mem.splitScalar(u8, real_p, '/');
            while (seg_it.next()) |seg| {
                if (!isBdfSegment(seg)) continue;
                if (std.mem.eql(u8, seg, entry.name)) continue;
                const b_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ pci_dir_path, seg });
                defer allocator.free(b_dir);
                const bv_p = try std.fmt.allocPrint(allocator, "{s}/vendor", .{b_dir});
                defer allocator.free(bv_p);
                const bd_p = try std.fmt.allocPrint(allocator, "{s}/device", .{b_dir});
                defer allocator.free(bd_p);
                const bc_p = try std.fmt.allocPrint(allocator, "{s}/config", .{b_dir});
                defer allocator.free(bc_p);

                const bv: u16 = if (try readTrimmedOpt(allocator, io, bv_p)) |s| blk: {
                    defer allocator.free(s);
                    break :blk @truncate(parseHexPrefixed(s) orelse 0);
                } else 0;
                const bd: u16 = if (try readTrimmedOpt(allocator, io, bd_p)) |s| blk: {
                    defer allocator.free(s);
                    break :blk @truncate(parseHexPrefixed(s) orelse 0);
                } else 0;
                const b_acs: AcsInfo = if (readSmallFileOpt(allocator, io, bc_p, 4096)) |cfg| blk: {
                    defer allocator.free(cfg);
                    break :blk parsePciConfigAcs(cfg);
                } else .{ .readable = false };

                if (b_acs.p2p_request_redirect or b_acs.p2p_completion_redirect) {
                    if (!seen_bridges.contains(seg)) {
                        try seen_bridges.put(allocator, try allocator.dupe(u8, seg), {});
                        acs_redirect_bridges += 1;
                    }
                }
                try bridges.append(allocator, .{
                    .bdf = try allocator.dupe(u8, seg),
                    .vendor_id = bv,
                    .device_id = bd,
                    .acs = b_acs,
                });
            }
        } else |_| {}

        try devs.append(allocator, .{
            .bdf = try allocator.dupe(u8, entry.name),
            .device_id = dev_id,
            .class_code = class_code,
            .role = role,
            .iommu_group = iommu_group,
            .numa_node = numa_node,
            .current_link_speed = cur_spd,
            .current_link_width = cur_w,
            .max_link_speed = max_spd,
            .max_link_width = max_w,
            .p2pdma_present = p2pdma_present,
            .bar0_bytes = bar0_bytes,
            .resizeable_bar = resizeable_bar,
            .acs = acs,
            .upstream_bridges = try bridges.toOwnedSlice(allocator),
        });
    }

    std.mem.sort(PciAmdDevice, devs.items, {}, struct {
        fn lessThan(_: void, a: PciAmdDevice, b: PciAmdDevice) bool {
            return std.mem.order(u8, a.bdf, b.bdf) == .lt;
        }
    }.lessThan);

    return .{
        .devices = try devs.toOwnedSlice(allocator),
        .acp_count = acp_count,
        .acs_redirect_bridges = acs_redirect_bridges,
    };
}

pub fn probeKfdAndDrmIoctls(
    allocator: std.mem.Allocator,
    dev_root: []const u8,
    kfd_nodes: []const KfdGpuNode,
) !IoctlProbeStatus {
    if (comptime builtin.os.tag != .linux) {
        return .{
            .attempted = false,
            .note = try allocator.dupe(u8, "skipped_non_linux_host"),
        };
    }

    const linux = std.os.linux;
    var res = IoctlProbeStatus{
        .attempted = true,
        .note = try allocator.dupe(u8, "ok"),
    };
    errdefer res.deinit(allocator);

    const kfd_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/kfd", .{dev_root}, 0);
    defer allocator.free(kfd_path_z);

    var kfd_fd: i32 = -1;
    const rc_rw = linux.open(kfd_path_z.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    if (linux.errno(rc_rw) == .SUCCESS) {
        kfd_fd = @intCast(rc_rw);
    } else {
        const rc_ro = linux.open(kfd_path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc_ro) == .SUCCESS) kfd_fd = @intCast(rc_ro);
    }

    if (kfd_fd < 0) {
        allocator.free(res.note);
        res.note = try allocator.dupe(u8, "kfd_open_failed");
        return res;
    }
    defer _ = linux.close(kfd_fd);
    res.kfd_opened = true;

    var ver = KfdGetVersionArgs{};
    if (linux.errno(linux.ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, @intFromPtr(&ver))) == .SUCCESS) {
        res.kfd_version_major = ver.major_version;
        res.kfd_version_minor = ver.minor_version;
    }

    if (kfd_nodes.len > 0) {
        var clk = KfdClockCountersArgs{ .gpu_id = kfd_nodes[0].gpu_id };
        if (linux.errno(linux.ioctl(kfd_fd, AMDKFD_IOC_GET_CLOCK_COUNTERS, @intFromPtr(&clk))) == .SUCCESS) {
            res.clock_counter_ok = true;
            res.gpu_clock_counter = clk.gpu_clock_counter;
            res.system_clock_freq = clk.system_clock_freq;
        }
    }

    // Safe non-allocating ioctl availability probes (invalid handle/fd tests ENOTTY vs EINVAL/BADF)
    var exp_args = KfdExportDmabufArgs{ .handle = 0, .flags = 0, .dmabuf_fd = 0 };
    const exp_e = linux.errno(linux.ioctl(kfd_fd, AMDKFD_IOC_EXPORT_DMABUF, @intFromPtr(&exp_args)));
    res.export_dmabuf_errno = @intCast(@backingInt(exp_e));
    res.export_dmabuf_supported = (exp_e != .NOTTY and exp_e != .NOSYS);

    var imp_args = KfdImportDmabufArgs{
        .va_addr = 0,
        .handle = 0,
        .gpu_id = if (kfd_nodes.len > 0) kfd_nodes[0].gpu_id else 0,
        .dmabuf_fd = 0xffff_ffff,
    };
    const imp_e = linux.errno(linux.ioctl(kfd_fd, AMDKFD_IOC_IMPORT_DMABUF, @intFromPtr(&imp_args)));
    res.import_dmabuf_errno = @intCast(@backingInt(imp_e));
    res.import_dmabuf_supported = (imp_e != .NOTTY and imp_e != .NOSYS);

    if (kfd_nodes.len > 0 and kfd_nodes[0].drm_render_minor > 0) {
        const drm_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}/dri/renderD{d}", .{ dev_root, kfd_nodes[0].drm_render_minor }, 0);
        defer allocator.free(drm_path_z);
        const drm_rc = linux.open(drm_path_z.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        const drm_fd: i32 = if (linux.errno(drm_rc) == .SUCCESS) @intCast(drm_rc) else blk: {
            const ro_rc = linux.open(drm_path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            break :blk if (linux.errno(ro_rc) == .SUCCESS) @intCast(ro_rc) else -1;
        };
        if (drm_fd >= 0) {
            defer _ = linux.close(drm_fd);
            var dev_info = DrmAmdgpuInfoDevicePrefix{};
            var req = DrmAmdgpuInfo{
                .return_pointer = @intFromPtr(&dev_info),
                .return_size = @sizeOf(DrmAmdgpuInfoDevicePrefix),
                .query = AMDGPU_INFO_DEV_INFO,
            };
            if (linux.errno(linux.ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, @intFromPtr(&req))) == .SUCCESS) {
                res.drm_dev_info_ok = true;
                res.drm_family = dev_info.family;
                res.drm_num_shader_engines = dev_info.num_shader_engines;
                res.drm_num_sh_per_se = dev_info.num_shader_arrays_per_engine;
                res.drm_cu_active = dev_info.cu_active_number;
                res.drm_enabled_rb_pipes_mask = dev_info.enabled_rb_pipes_mask;
                res.drm_vram_type = dev_info.vram_type;
                res.drm_vram_bit_width = dev_info.vram_bit_width;
                res.drm_ids_flags = dev_info.ids_flags;
            }
            const ip_targets = [_]struct { ip: u32, dst: *u32 }{
                .{ .ip = 0, .dst = &res.gfx_rings },
                .{ .ip = 2, .dst = &res.sdma_rings },
                .{ .ip = 6, .dst = &res.vcn_dec_rings },
                .{ .ip = 7, .dst = &res.vcn_enc_rings },
                .{ .ip = 8, .dst = &res.vcn_jpeg_rings },
            };
            for (ip_targets) |item| {
                var ip_info = DrmAmdgpuInfoHwIp{};
                var ip_req = DrmAmdgpuInfo{
                    .return_pointer = @intFromPtr(&ip_info),
                    .return_size = @sizeOf(DrmAmdgpuInfoHwIp),
                    .query = AMDGPU_INFO_HW_IP_INFO,
                    .u = .{ .query_hw_ip = .{ .ip_type = item.ip, .ip_instance = 0 } },
                };
                if (linux.errno(linux.ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, @intFromPtr(&ip_req))) == .SUCCESS) {
                    item.dst.* = ip_info.available_rings;
                }
            }
        }
    }

    return res;
}

pub fn auditProbeHsaco(
    allocator: std.mem.Allocator,
    io: std.Io,
    hsaco_path: []const u8,
) !HsacoAuditSummary {
    const probe_names = [_][]const u8{
        "hix2_probe_bvh4",
        "hix2_probe_gds_gws",
        "hix2_probe_tmu_dcc",
        "hix2_probe_pcie_bar_atomic",
    };

    const elf_bytes = std.Io.Dir.cwd().readFileAlloc(io, hsaco_path, allocator, .limited(32 * 1024 * 1024)) catch |err| {
        return .{
            .path = try allocator.dupe(u8, hsaco_path),
            .loaded = false,
            .error_detail = try std.fmt.allocPrint(allocator, "{s}", .{@errorName(err)}),
            .kernels = try allocator.alloc(HsacoKernelSummary, 0),
        };
    };
    defer allocator.free(elf_bytes);

    var list = std.ArrayList(HsacoKernelSummary).empty;
    errdefer {
        for (list.items) |k| allocator.free(k.name);
        list.deinit(allocator);
    }

    for (probe_names) |kname| {
        const meta_opt: ?verify_isa.KernelMetadata = verify_isa.parseElfKernelMetadata(allocator, elf_bytes, kname) catch null;
        if (meta_opt) |meta| {
            try list.append(allocator, .{
                .name = try allocator.dupe(u8, kname),
                .present = true,
                .vgpr_count = meta.vgpr_count,
                .sgpr_count = meta.sgpr_count,
                .lds_bytes = meta.group_segment_fixed_size,
                .scratch_bytes = meta.private_segment_fixed_size,
            });
        } else {
            try list.append(allocator, .{
                .name = try allocator.dupe(u8, kname),
                .present = false,
            });
        }
    }

    return .{
        .path = try allocator.dupe(u8, hsaco_path),
        .loaded = true,
        .error_detail = try allocator.dupe(u8, "ok"),
        .kernels = try list.toOwnedSlice(allocator),
    };
}

pub fn collectReport(allocator: std.mem.Allocator, io: std.Io, opts: ProbeOptions) !HwProbeReport {
    var kcfg = try probeKernelConfig(allocator, io, opts.proc_root, opts.boot_dir);
    errdefer kcfg.deinit(allocator);

    const kfd_nodes = try probeKfdTopology(allocator, io, opts.sys_root);
    errdefer {
        for (kfd_nodes) |*n| n.deinit(allocator);
        allocator.free(kfd_nodes);
    }

    const pci_res = try probePciTopology(allocator, io, opts.sys_root);
    errdefer {
        for (pci_res.devices) |*d| d.deinit(allocator);
        allocator.free(pci_res.devices);
    }

    var ioctls = try probeKfdAndDrmIoctls(allocator, opts.dev_root, kfd_nodes);
    errdefer ioctls.deinit(allocator);

    var hsaco_audit: ?HsacoAuditSummary = null;
    if (opts.hsaco_path) |hp| {
        hsaco_audit = try auditProbeHsaco(allocator, io, hp);
    }
    errdefer if (hsaco_audit) |*ha| ha.deinit(allocator);

    return .{
        .os_tag = @tagName(builtin.os.tag),
        .arch_tag = @tagName(builtin.cpu.arch),
        .kernel_config = kcfg,
        .kfd_nodes = kfd_nodes,
        .pci_amd_devices = pci_res.devices,
        .acp_devices_found = pci_res.acp_count,
        .acs_p2p_redirect_bridges = pci_res.acs_redirect_bridges,
        .ioctls = ioctls,
        .hsaco_audit = hsaco_audit,
    };
}

fn writeJsonStr(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

fn writeOptBoolJson(w: anytype, b: ?bool) !void {
    if (b) |v| {
        try w.writeAll(if (v) "true" else "false");
    } else {
        try w.writeAll("null");
    }
}

pub fn writeJsonReport(w: anytype, rep: HwProbeReport) !void {
    try w.writeAll("{\"schema\":");
    try writeJsonStr(w, rep.schema);
    try w.writeAll(",\"os\":");
    try writeJsonStr(w, rep.os_tag);
    try w.writeAll(",\"arch\":");
    try writeJsonStr(w, rep.arch_tag);

    try w.writeAll(",\"kernel_config\":{\"source\":");
    try writeJsonStr(w, rep.kernel_config.source_path);
    try w.print(
        ",\"CONFIG_PCI_P2PDMA\":\"{s}\",\"CONFIG_DMABUF_MOVE_NOTIFY\":\"{s}\",\"CONFIG_HMM_MIRROR\":\"{s}\",\"CONFIG_HSA_AMD\":\"{s}\",\"CONFIG_HSA_AMD_P2P\":\"{s}\",\"CONFIG_DRM_AMDGPU\":\"{s}\"}}",
        .{
            rep.kernel_config.pci_p2pdma.asStr(),
            rep.kernel_config.dmabuf_move_notify.asStr(),
            rep.kernel_config.hmm_mirror.asStr(),
            rep.kernel_config.hsa_amd.asStr(),
            rep.kernel_config.hsa_amd_p2p.asStr(),
            rep.kernel_config.drm_amdgpu.asStr(),
        },
    );

    try w.writeAll(",\"kfd_nodes\":[");
    for (rep.kfd_nodes, 0..) |n, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{{\"node_id\":{d},\"gpu_id\":{d},\"name\":", .{ n.node_id, n.gpu_id });
        try writeJsonStr(w, n.name);
        try w.print(
            ",\"gfx_target_version\":{d},\"drm_render_minor\":{d},\"simd_count\":{d},\"simd_per_cu\":{d},\"max_waves_per_simd\":{d},\"lds_size_kb\":{d},\"gds_size_bytes\":{d},\"num_gws\":{d},\"vram_bytes\":{d},\"location_id\":{d},\"domain\":{d},\"capability\":{d},\"caches\":[",
            .{
                n.gfx_target_version,
                n.drm_render_minor,
                n.simd_count,
                n.simd_per_cu,
                n.max_waves_per_simd,
                n.lds_size_kb,
                n.gds_size_bytes,
                n.num_gws,
                n.vram_bytes,
                n.location_id,
                n.domain,
                n.capability,
            },
        );
        for (n.caches, 0..) |c, ci| {
            if (ci > 0) try w.writeByte(',');
            try w.print("{{\"level\":{d},\"size_kb\":{d},\"line_size\":{d},\"type\":{d}}}", .{ c.level, c.size_kb, c.line_size, c.cache_type });
        }
        try w.writeAll("],\"io_links\":[");
        for (n.io_links, 0..) |l, li| {
            if (li > 0) try w.writeByte(',');
            try w.print("{{\"type\":{d},\"node_to\":{d},\"max_bandwidth_mbps\":{d},\"min_latency_ns\":{d},\"flags\":{d}}}", .{ l.link_type, l.node_to, l.max_bandwidth_mbps, l.min_latency_ns, l.flags });
        }
        try w.writeAll("]}");
    }

    try w.print("],\"acp_devices_found\":{d},\"acs_p2p_redirect_bridges\":{d},\"pci_amd_devices\":[", .{ rep.acp_devices_found, rep.acs_p2p_redirect_bridges });
    for (rep.pci_amd_devices, 0..) |d, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("{\"bdf\":");
        try writeJsonStr(w, d.bdf);
        try w.print(",\"device_id\":\"0x{x:0>4}\",\"class_code\":\"0x{x:0>6}\",\"role\":\"{s}\",\"iommu_group\":", .{ d.device_id, d.class_code, d.role.asStr() });
        if (d.iommu_group) |ig| try w.print("{d}", .{ig}) else try w.writeAll("null");
        try w.print(",\"numa_node\":{d},\"current_link_speed\":", .{d.numa_node});
        try writeJsonStr(w, d.current_link_speed);
        try w.writeAll(",\"current_link_width\":");
        try writeJsonStr(w, d.current_link_width);
        try w.writeAll(",\"max_link_speed\":");
        try writeJsonStr(w, d.max_link_speed);
        try w.writeAll(",\"max_link_width\":");
        try writeJsonStr(w, d.max_link_width);
        try w.print(",\"p2pdma_present\":{s},\"bar0_bytes\":{d},\"resizeable_bar\":{s},\"acs\":{{\"readable\":{s},\"present\":{s},\"p2p_request_redirect\":{s},\"p2p_completion_redirect\":{s},\"upstream_forwarding\":{s},\"ctrl_reg\":\"0x{x:0>4}\"}},\"upstream_bridges\":[", .{
            if (d.p2pdma_present) "true" else "false",
            d.bar0_bytes,
            if (d.resizeable_bar) "true" else "false",
            if (d.acs.readable) "true" else "false",
            if (d.acs.present) "true" else "false",
            if (d.acs.p2p_request_redirect) "true" else "false",
            if (d.acs.p2p_completion_redirect) "true" else "false",
            if (d.acs.upstream_forwarding) "true" else "false",
            d.acs.ctrl_reg,
        });
        for (d.upstream_bridges, 0..) |b, bi| {
            if (bi > 0) try w.writeByte(',');
            try w.writeAll("{\"bdf\":");
            try writeJsonStr(w, b.bdf);
            try w.print(",\"vendor_id\":\"0x{x:0>4}\",\"device_id\":\"0x{x:0>4}\",\"acs_readable\":{s},\"acs_present\":{s},\"p2p_request_redirect\":{s},\"p2p_completion_redirect\":{s}}}", .{
                b.vendor_id,
                b.device_id,
                if (b.acs.readable) "true" else "false",
                if (b.acs.present) "true" else "false",
                if (b.acs.p2p_request_redirect) "true" else "false",
                if (b.acs.p2p_completion_redirect) "true" else "false",
            });
        }
        try w.writeAll("]}");
    }

    try w.print(
        "],\"ioctls\":{{\"attempted\":{s},\"kfd_opened\":{s},\"kfd_version\":\"{d}.{d}\",\"clock_counter_ok\":{s},\"gpu_clock_counter\":{d},\"system_clock_freq\":{d},\"export_dmabuf_supported\":",
        .{
            if (rep.ioctls.attempted) "true" else "false",
            if (rep.ioctls.kfd_opened) "true" else "false",
            rep.ioctls.kfd_version_major,
            rep.ioctls.kfd_version_minor,
            if (rep.ioctls.clock_counter_ok) "true" else "false",
            rep.ioctls.gpu_clock_counter,
            rep.ioctls.system_clock_freq,
        },
    );
    try writeOptBoolJson(w, rep.ioctls.export_dmabuf_supported);
    try w.print(",\"export_dmabuf_errno\":{d},\"import_dmabuf_supported\":", .{rep.ioctls.export_dmabuf_errno});
    try writeOptBoolJson(w, rep.ioctls.import_dmabuf_supported);
    try w.print(
        ",\"import_dmabuf_errno\":{d},\"drm_dev_info_ok\":{s},\"drm_family\":{d},\"drm_se\":{d},\"drm_sh_per_se\":{d},\"drm_cu_active\":{d},\"drm_enabled_rb_pipes_mask\":\"0x{x}\",\"drm_vram_type\":{d},\"drm_vram_bit_width\":{d},\"drm_ids_flags\":\"0x{x}\",\"gfx_rings\":\"0x{x}\",\"sdma_rings\":\"0x{x}\",\"vcn_dec_rings\":\"0x{x}\",\"vcn_enc_rings\":\"0x{x}\",\"vcn_jpeg_rings\":\"0x{x}\",\"note\":",
        .{
            rep.ioctls.import_dmabuf_errno,
            if (rep.ioctls.drm_dev_info_ok) "true" else "false",
            rep.ioctls.drm_family,
            rep.ioctls.drm_num_shader_engines,
            rep.ioctls.drm_num_sh_per_se,
            rep.ioctls.drm_cu_active,
            rep.ioctls.drm_enabled_rb_pipes_mask,
            rep.ioctls.drm_vram_type,
            rep.ioctls.drm_vram_bit_width,
            rep.ioctls.drm_ids_flags,
            rep.ioctls.gfx_rings,
            rep.ioctls.sdma_rings,
            rep.ioctls.vcn_dec_rings,
            rep.ioctls.vcn_enc_rings,
            rep.ioctls.vcn_jpeg_rings,
        },
    );
    try writeJsonStr(w, rep.ioctls.note);
    try w.writeByte('}');

    if (rep.hsaco_audit) |ha| {
        try w.writeAll(",\"hsaco_audit\":{\"path\":");
        try writeJsonStr(w, ha.path);
        try w.print(",\"loaded\":{s},\"error\":", .{if (ha.loaded) "true" else "false"});
        try writeJsonStr(w, ha.error_detail);
        try w.writeAll(",\"kernels\":[");
        for (ha.kernels, 0..) |k, ki| {
            if (ki > 0) try w.writeByte(',');
            try w.writeAll("{\"name\":");
            try writeJsonStr(w, k.name);
            try w.print(",\"present\":{s},\"vgpr\":{d},\"sgpr\":{d},\"lds_bytes\":{d},\"scratch_bytes\":{d}}}", .{
                if (k.present) "true" else "false",
                k.vgpr_count,
                k.sgpr_count,
                k.lds_bytes,
                k.scratch_bytes,
            });
        }
        try w.writeAll("]}");
    }
    try w.writeAll("}\n");
}

pub fn writeHumanReport(w: anytype, rep: HwProbeReport) !void {
    try w.print("kir probe-hw ({s}/{s})\n", .{ rep.os_tag, rep.arch_tag });
    try w.print("  kernel_config ({s}): P2PDMA={s} DMABUF_MOVE_NOTIFY={s} HMM_MIRROR={s} HSA_AMD_P2P={s} DRM_AMDGPU={s}\n", .{
        rep.kernel_config.source_path,
        rep.kernel_config.pci_p2pdma.asStr(),
        rep.kernel_config.dmabuf_move_notify.asStr(),
        rep.kernel_config.hmm_mirror.asStr(),
        rep.kernel_config.hsa_amd_p2p.asStr(),
        rep.kernel_config.drm_amdgpu.asStr(),
    });
    try w.print("  kfd_nodes={d} pci_amd_devices={d} acp_devices={d} acs_redirect_bridges={d}\n", .{
        rep.kfd_nodes.len,
        rep.pci_amd_devices.len,
        rep.acp_devices_found,
        rep.acs_p2p_redirect_bridges,
    });
    for (rep.kfd_nodes) |n| {
        try w.print("  [KFD node {d}] gpu_id={d} gfx={d} name={s} simd={d} gds={d}B gws={d} vram={d}MiB drm=renderD{d} caches={d} links={d}\n", .{
            n.node_id,
            n.gpu_id,
            n.gfx_target_version,
            n.name,
            n.simd_count,
            n.gds_size_bytes,
            n.num_gws,
            n.vram_bytes / (1024 * 1024),
            n.drm_render_minor,
            n.caches.len,
            n.io_links.len,
        });
    }
    for (rep.pci_amd_devices) |d| {
        try w.print("  [PCI {s}] dev=0x{x:0>4} class=0x{x:0>6} ({s}) link={s}x{s} bar0={d}MiB(rebar={s}) p2pdma={s} bridges={d}\n", .{
            d.bdf,
            d.device_id,
            d.class_code,
            d.role.asStr(),
            d.current_link_speed,
            d.current_link_width,
            d.bar0_bytes / (1024 * 1024),
            if (d.resizeable_bar) "y" else "n",
            if (d.p2pdma_present) "y" else "n",
            d.upstream_bridges.len,
        });
    }
    try w.print("  [IOCTL] note={s} kfd_ver={d}.{d} clock={s} export_dmabuf={any}(err={d}) import_dmabuf={any}(err={d})\n", .{
        rep.ioctls.note,
        rep.ioctls.kfd_version_major,
        rep.ioctls.kfd_version_minor,
        if (rep.ioctls.clock_counter_ok) "ok" else "no",
        rep.ioctls.export_dmabuf_supported,
        rep.ioctls.export_dmabuf_errno,
        rep.ioctls.import_dmabuf_supported,
        rep.ioctls.import_dmabuf_errno,
    });
    if (rep.hsaco_audit) |ha| {
        try w.print("  [HSACO {s}] loaded={s} ({s})\n", .{ ha.path, if (ha.loaded) "y" else "n", ha.error_detail });
        for (ha.kernels) |k| {
            try w.print("    - {s}: present={s} vgpr={d} sgpr={d} lds={d}B scratch={d}B\n", .{ k.name, if (k.present) "y" else "n", k.vgpr_count, k.sgpr_count, k.lds_bytes, k.scratch_bytes });
        }
    }
}

pub fn runCli(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var opts = ProbeOptions{};
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--sys-root")) {
            opts.sys_root = it.next() orelse {
                try err_w.writeAll("Missing value for --sys-root\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--proc-root")) {
            opts.proc_root = it.next() orelse {
                try err_w.writeAll("Missing value for --proc-root\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--boot-dir")) {
            opts.boot_dir = it.next() orelse {
                try err_w.writeAll("Missing value for --boot-dir\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--dev-root")) {
            opts.dev_root = it.next() orelse {
                try err_w.writeAll("Missing value for --dev-root\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--hsaco")) {
            opts.hsaco_path = it.next() orelse {
                try err_w.writeAll("Missing value for --hsaco\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir probe-hw [--sys-root <dir>] [--proc-root <dir>] [--boot-dir <dir>] [--dev-root <dir>] [--hsaco <path>] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown probe-hw flag: {s}\n", .{arg});
            return 2;
        }
    }

    var rep = try collectReport(allocator, io, opts);
    defer rep.deinit(allocator);

    if (json_mode) {
        try writeJsonReport(out, rep);
    } else {
        try writeHumanReport(out, rep);
    }
    return 0;
}

// ===========================================================================
// LDS Bank-Conflict Stride & Padding Analyzer (`kir probe-lds`)
// ===========================================================================

pub const LDS_SCHEMA_VERSION = "hix2_probe_lds_v1";

pub const LdsAccessPattern = enum {
    row_major,
    col_major,
    strided,

    pub fn asStr(self: LdsAccessPattern) []const u8 {
        return switch (self) {
            .row_major => "row_major",
            .col_major => "col_major",
            .strided => "strided",
        };
    }

    pub fn parse(raw: []const u8) ?LdsAccessPattern {
        if (std.mem.eql(u8, raw, "row_major") or std.mem.eql(u8, raw, "row-major")) return .row_major;
        if (std.mem.eql(u8, raw, "col_major") or std.mem.eql(u8, raw, "col-major")) return .col_major;
        if (std.mem.eql(u8, raw, "strided")) return .strided;
        return null;
    }
};

pub const LdsProbeOptions = struct {
    arch: []const u8 = "gfx1030",
    banks_override: ?u32 = null,
    bank_width_bytes: u32 = 4,
    lds_limit_override: ?u32 = null,
    elem_bytes: u32 = 2,
    width: u32 = 32,
    height: u32 = 32,
    pad_bytes: u32 = 0,
    pattern: LdsAccessPattern = .col_major,
    stride_elems: ?u32 = null,
    threads_per_wg: u32 = 0,
};

pub const LdsProbeReport = struct {
    schema: []const u8 = LDS_SCHEMA_VERSION,
    arch: []const u8,
    wave_size: u32,
    num_banks: u32,
    bank_width_bytes: u32,
    lds_per_cu_bytes: u32,
    lds_alloc_granule: u32,
    elem_bytes: u32,
    width: u32,
    height: u32,
    pattern: LdsAccessPattern,
    stride_elems: u32,
    pad_bytes: u32,
    row_stride_bytes: u32,
    row_stride_elems_f64: f64,
    conflict_wayness: u32,
    words_per_lane: u32,
    lanes_per_phase: u32,
    total_lds_bytes: u32,
    lds_alloc_bytes: u32,
    lds_max_wgs_per_cu: u32,
    threads_per_wg: u32,
    max_wgs_per_cu: u32,
    active_waves_per_simd: ?u32,
    recommended_pad_bytes: u32,
    recommended_pad_elems: f64,
    recommended_aligned_pad_bytes: u32,
    recommended_aligned_pad_elems: f64,
    recommended_row_stride_bytes: u32,
    recommended_lds_bytes: u32,
    recommended_max_wgs_per_cu: u32,
    recommended_wayness: u32,
};

fn alignUpU32Checked(val: u32, align_to: u32) !u32 {
    if (align_to <= 1) return val;
    const rem = val % align_to;
    if (rem == 0) return val;
    return std.math.add(u32, val, align_to - rem) catch error.InvalidLdsParams;
}

fn divCeilU32(num: u32, den: u32) u32 {
    const q = num / den;
    return if ((num % den) == 0) q else q + 1;
}

/// Computes exact bank-conflict wayness across one wavefront phase using distinct
/// bank-word (DWORD) tracking so broadcasts and sub-word accesses within the same
/// 4B bank word do not spuriously count as conflicts.
///
/// For wide accesses (`elem_bytes > bank_width_bytes`, e.g. `ds_read_b64` /
/// `ds_read_b128`), models hardware multi-cycle bank phases of
/// `lanes_per_phase = max(1, num_banks / words_per_lane)` lanes.
pub fn computeLdsConflictWayness(
    num_banks: u32,
    bank_width_bytes: u32,
    wave_size: u32,
    elem_bytes: u32,
    tile_width: u32,
    row_stride_bytes: u32,
    pattern: LdsAccessPattern,
    stride_elems: u32,
) u32 {
    const bw = @max(@as(u32, 1), bank_width_bytes);
    const nb = @max(@as(u32, 1), num_banks);
    const ws = @max(@as(u32, 1), wave_size);
    const eb = @max(@as(u32, 1), elem_bytes);
    const tw = @max(@as(u32, 1), tile_width);
    const words_per_lane: u32 = @max(@as(u32, 1), @as(u32, @intCast((@as(u64, eb) + bw - 1) / bw)));
    const lanes_per_phase = @max(@as(u32, 1), @min(ws, nb / words_per_lane));

    const max_banks = 256;
    const eff_nb = @min(nb, max_banks);
    const max_hits_per_bank = 64;
    var bank_words: [max_banks][max_hits_per_bank]u64 = undefined;
    var bank_counts: [max_banks]u32 = undefined;

    var worst_way: u32 = 1;
    var phase_start: u32 = 0;
    while (phase_start < ws) : (phase_start += lanes_per_phase) {
        const phase_end = @min(ws, phase_start + lanes_per_phase);
        @memset(bank_counts[0..eff_nb], 0);
        var lane: u32 = phase_start;
        while (lane < phase_end) : (lane += 1) {
            const base_addr: u64 = switch (pattern) {
                .row_major => @as(u64, lane / tw) * row_stride_bytes + @as(u64, lane % tw) * eb,
                .col_major => @as(u64, lane) * row_stride_bytes,
                .strided => @as(u64, lane) * @as(u64, stride_elems) * eb,
            };
            const first_word = base_addr / bw;
            const last_word = (base_addr + eb - 1) / bw;
            var word_id = first_word;
            while (word_id <= last_word) : (word_id += 1) {
                const bank: usize = @intCast(word_id % eff_nb);
                const cnt = bank_counts[bank];
                var seen = false;
                var si: u32 = 0;
                while (si < cnt) : (si += 1) {
                    if (bank_words[bank][si] == word_id) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and cnt < max_hits_per_bank) {
                    bank_words[bank][cnt] = word_id;
                    bank_counts[bank] = cnt + 1;
                    if (cnt + 1 > worst_way) worst_way = cnt + 1;
                }
            }
        }
    }
    return worst_way;
}

fn findMinimalConflictFreePad(
    num_banks: u32,
    bank_width_bytes: u32,
    cycle_bytes: u32,
    base_row_bytes: u32,
    wave_size: u32,
    elem_bytes: u32,
    tile_width: u32,
    pattern: LdsAccessPattern,
    explicit_stride_elems: ?u32,
    step_bytes: u32,
) struct { pad_bytes: u32, wayness: u32 } {
    var best_pad: u32 = 0;
    var best_way: u32 = std.math.maxInt(u32);
    var p: u32 = 0;
    while (p <= cycle_bytes) {
        const cand_row_bytes = std.math.add(u32, base_row_bytes, p) catch break;
        const cand_stride_elems = explicit_stride_elems orelse divCeilU32(cand_row_bytes, elem_bytes);
        const way = computeLdsConflictWayness(
            num_banks,
            bank_width_bytes,
            wave_size,
            elem_bytes,
            tile_width,
            cand_row_bytes,
            pattern,
            cand_stride_elems,
        );
        if (way == 1) return .{ .pad_bytes = p, .wayness = 1 };
        if (way < best_way) {
            best_way = way;
            best_pad = p;
        }
        p = std.math.add(u32, p, step_bytes) catch break;
    }
    return .{ .pad_bytes = best_pad, .wayness = best_way };
}

pub fn analyzeLds(opts: LdsProbeOptions) !LdsProbeReport {
    const arch_id = targets.parseArchName(opts.arch) orelse return error.UnsupportedArch;
    const spec = targets.specFor(arch_id);
    if (opts.elem_bytes == 0 or opts.width == 0 or opts.height == 0 or opts.bank_width_bytes == 0) {
        return error.InvalidLdsParams;
    }

    const num_banks = opts.banks_override orelse spec.lds_banks;
    if (num_banks == 0 or num_banks > 256) return error.InvalidLdsParams;
    const lds_limit = opts.lds_limit_override orelse spec.lds_per_cu_bytes;
    const gran = @max(@as(u32, 1), spec.lds_alloc_granule);
    const ws = spec.wave_size;
    const eb = opts.elem_bytes;
    const bw = opts.bank_width_bytes;
    const cycle_bytes = std.math.mul(u32, num_banks, bw) catch return error.InvalidLdsParams;
    const words_per_lane: u32 = @max(@as(u32, 1), divCeilU32(eb, bw));
    const lanes_per_phase = @max(@as(u32, 1), @min(ws, num_banks / words_per_lane));

    const base_row_bytes = std.math.mul(u32, opts.width, eb) catch return error.InvalidLdsParams;
    const row_stride_bytes = std.math.add(u32, base_row_bytes, opts.pad_bytes) catch return error.InvalidLdsParams;
    const eff_stride_elems = opts.stride_elems orelse divCeilU32(row_stride_bytes, eb);

    const way = computeLdsConflictWayness(
        num_banks,
        bw,
        ws,
        eb,
        opts.width,
        row_stride_bytes,
        opts.pattern,
        eff_stride_elems,
    );

    const total_lds_bytes = std.math.mul(u32, opts.height, row_stride_bytes) catch return error.InvalidLdsParams;
    const lds_alloc_bytes = try alignUpU32Checked(total_lds_bytes, gran);
    const max_waves_per_cu = std.math.mul(u32, spec.max_waves_per_simd, spec.simds_per_cu) catch return error.InvalidLdsParams;
    const lds_max_wgs = if (lds_alloc_bytes == 0) max_waves_per_cu else lds_limit / lds_alloc_bytes;

    var max_wgs = lds_max_wgs;
    var active_waves_per_simd: ?u32 = null;
    if (opts.threads_per_wg > 0) {
        const waves_per_wg = divCeilU32(opts.threads_per_wg, ws);
        const wave_cap_wgs = max_waves_per_cu / @max(@as(u32, 1), waves_per_wg);
        max_wgs = @min(lds_max_wgs, wave_cap_wgs);
        const active_waves = std.math.mul(u32, max_wgs, waves_per_wg) catch return error.InvalidLdsParams;
        active_waves_per_simd = divCeilU32(active_waves, @max(@as(u32, 1), spec.simds_per_cu));
    }

    const min_rec = findMinimalConflictFreePad(num_banks, bw, cycle_bytes, base_row_bytes, ws, eb, opts.width, opts.pattern, opts.stride_elems, eb);
    const aligned_step = @max(eb, bw);
    const aligned_rec = findMinimalConflictFreePad(num_banks, bw, cycle_bytes, base_row_bytes, ws, eb, opts.width, opts.pattern, opts.stride_elems, aligned_step);

    const rec_row_stride = std.math.add(u32, base_row_bytes, min_rec.pad_bytes) catch return error.InvalidLdsParams;
    const rec_lds_bytes = std.math.mul(u32, opts.height, rec_row_stride) catch return error.InvalidLdsParams;
    const rec_alloc = try alignUpU32Checked(rec_lds_bytes, gran);
    const rec_lds_max_wgs = if (rec_alloc == 0) max_waves_per_cu else lds_limit / rec_alloc;
    const rec_max_wgs = if (opts.threads_per_wg > 0) blk: {
        const waves_per_wg = divCeilU32(opts.threads_per_wg, ws);
        break :blk @min(rec_lds_max_wgs, max_waves_per_cu / @max(@as(u32, 1), waves_per_wg));
    } else rec_lds_max_wgs;

    return .{
        .arch = spec.name(),
        .wave_size = ws,
        .num_banks = num_banks,
        .bank_width_bytes = bw,
        .lds_per_cu_bytes = lds_limit,
        .lds_alloc_granule = gran,
        .elem_bytes = eb,
        .width = opts.width,
        .height = opts.height,
        .pattern = opts.pattern,
        .stride_elems = eff_stride_elems,
        .pad_bytes = opts.pad_bytes,
        .row_stride_bytes = row_stride_bytes,
        .row_stride_elems_f64 = @as(f64, @floatFromInt(row_stride_bytes)) / @as(f64, @floatFromInt(eb)),
        .conflict_wayness = way,
        .words_per_lane = words_per_lane,
        .lanes_per_phase = lanes_per_phase,
        .total_lds_bytes = total_lds_bytes,
        .lds_alloc_bytes = lds_alloc_bytes,
        .lds_max_wgs_per_cu = lds_max_wgs,
        .threads_per_wg = opts.threads_per_wg,
        .max_wgs_per_cu = max_wgs,
        .active_waves_per_simd = active_waves_per_simd,
        .recommended_pad_bytes = min_rec.pad_bytes,
        .recommended_pad_elems = @as(f64, @floatFromInt(min_rec.pad_bytes)) / @as(f64, @floatFromInt(eb)),
        .recommended_aligned_pad_bytes = aligned_rec.pad_bytes,
        .recommended_aligned_pad_elems = @as(f64, @floatFromInt(aligned_rec.pad_bytes)) / @as(f64, @floatFromInt(eb)),
        .recommended_row_stride_bytes = rec_row_stride,
        .recommended_lds_bytes = rec_lds_bytes,
        .recommended_max_wgs_per_cu = rec_max_wgs,
        .recommended_wayness = min_rec.wayness,
    };
}

pub fn writeLdsJsonReport(w: anytype, rep: LdsProbeReport) !void {
    try w.writeAll("{\"schema\":");
    try writeJsonStr(w, rep.schema);
    try w.writeAll(",\"arch\":");
    try writeJsonStr(w, rep.arch);
    try w.print(
        ",\"wave_size\":{d},\"num_banks\":{d},\"bank_width_bytes\":{d},\"lds_per_cu_bytes\":{d},\"lds_alloc_granule\":{d},\"elem_bytes\":{d},\"width\":{d},\"height\":{d},\"pattern\":\"{s}\",\"stride_elems\":{d},\"pad_bytes\":{d},\"row_stride_bytes\":{d},\"row_stride_elems\":{d:.2},\"conflict_wayness\":{d},\"words_per_lane\":{d},\"lanes_per_phase\":{d},\"total_lds_bytes\":{d},\"lds_alloc_bytes\":{d},\"lds_max_wgs_per_cu\":{d},\"threads_per_wg\":{d},\"max_wgs_per_cu\":{d},\"active_waves_per_simd\":",
        .{
            rep.wave_size,
            rep.num_banks,
            rep.bank_width_bytes,
            rep.lds_per_cu_bytes,
            rep.lds_alloc_granule,
            rep.elem_bytes,
            rep.width,
            rep.height,
            rep.pattern.asStr(),
            rep.stride_elems,
            rep.pad_bytes,
            rep.row_stride_bytes,
            rep.row_stride_elems_f64,
            rep.conflict_wayness,
            rep.words_per_lane,
            rep.lanes_per_phase,
            rep.total_lds_bytes,
            rep.lds_alloc_bytes,
            rep.lds_max_wgs_per_cu,
            rep.threads_per_wg,
            rep.max_wgs_per_cu,
        },
    );
    if (rep.active_waves_per_simd) |aw| {
        try w.print("{d}", .{aw});
    } else {
        try w.writeAll("null");
    }
    try w.print(
        ",\"recommended\":{{\"pad_bytes\":{d},\"pad_elems\":{d:.2},\"aligned_pad_bytes\":{d},\"aligned_pad_elems\":{d:.2},\"row_stride_bytes\":{d},\"lds_bytes\":{d},\"max_wgs_per_cu\":{d},\"conflict_wayness\":{d}}}}}\n",
        .{
            rep.recommended_pad_bytes,
            rep.recommended_pad_elems,
            rep.recommended_aligned_pad_bytes,
            rep.recommended_aligned_pad_elems,
            rep.recommended_row_stride_bytes,
            rep.recommended_lds_bytes,
            rep.recommended_max_wgs_per_cu,
            rep.recommended_wayness,
        },
    );
}

pub fn writeLdsHumanReport(w: anytype, rep: LdsProbeReport) !void {
    const status = if (rep.conflict_wayness == 1) "CONFLICT-FREE" else "BANK-CONFLICT";
    try w.print("kir probe-lds [{s}] arch={s} ({d} banks x {d}B, {d}B/CU, granule={d}B, wave={d})\n", .{
        status,
        rep.arch,
        rep.num_banks,
        rep.bank_width_bytes,
        rep.lds_per_cu_bytes,
        rep.lds_alloc_granule,
        rep.wave_size,
    });
    try w.print("  tile={d}x{d} elem={d}B pattern={s} stride_elems={d} pad={d}B row_stride={d}B ({d:.2} elems)\n", .{
        rep.height,
        rep.width,
        rep.elem_bytes,
        rep.pattern.asStr(),
        rep.stride_elems,
        rep.pad_bytes,
        rep.row_stride_bytes,
        rep.row_stride_elems_f64,
    });
    try w.print("  conflicts={d}x (words/lane={d}, lanes/phase={d})\n", .{
        rep.conflict_wayness,
        rep.words_per_lane,
        rep.lanes_per_phase,
    });
    try w.print("  lds_footprint={d}B (alloc={d}B) lds_max_wgs/CU={d}", .{
        rep.total_lds_bytes,
        rep.lds_alloc_bytes,
        rep.lds_max_wgs_per_cu,
    });
    if (rep.active_waves_per_simd) |aw| {
        try w.print(" threads/wg={d} max_wgs/CU={d} ({d} waves/SIMD)\n", .{
            rep.threads_per_wg,
            rep.max_wgs_per_cu,
            aw,
        });
    } else {
        try w.writeByte('\n');
    }
    try w.print("  recommended_min_pad={d}B ({d:.2} elems) -> stride={d}B lds={d}B max_wgs/CU={d} ({d}x)\n", .{
        rep.recommended_pad_bytes,
        rep.recommended_pad_elems,
        rep.recommended_row_stride_bytes,
        rep.recommended_lds_bytes,
        rep.recommended_max_wgs_per_cu,
        rep.recommended_wayness,
    });
    if (rep.recommended_aligned_pad_bytes != rep.recommended_pad_bytes) {
        try w.print("  recommended_aligned_pad={d}B ({d:.2} elems, {d}B-aligned)\n", .{
            rep.recommended_aligned_pad_bytes,
            rep.recommended_aligned_pad_elems,
            @max(rep.elem_bytes, rep.bank_width_bytes),
        });
    }
}

pub fn runLdsCli(
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var opts = LdsProbeOptions{};
    var pad_bytes_set = false;
    var pad_elems_opt: ?u32 = null;
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--arch")) {
            opts.arch = it.next() orelse {
                try err_w.writeAll("Missing value for --arch\n");
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--banks")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --banks\n");
                return 2;
            };
            opts.banks_override = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--bank-width")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --bank-width\n");
                return 2;
            };
            opts.bank_width_bytes = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--lds-limit")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --lds-limit\n");
                return 2;
            };
            opts.lds_limit_override = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--elem-bytes")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --elem-bytes\n");
                return 2;
            };
            opts.elem_bytes = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--width") or std.mem.eql(u8, arg, "--tile-w")) {
            const v = it.next() orelse {
                try err_w.print("Missing value for {s}\n", .{arg});
                return 2;
            };
            opts.width = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--height") or std.mem.eql(u8, arg, "--tile-h")) {
            const v = it.next() orelse {
                try err_w.print("Missing value for {s}\n", .{arg});
                return 2;
            };
            opts.height = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--pad-bytes")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --pad-bytes\n");
                return 2;
            };
            opts.pad_bytes = std.fmt.parseInt(u32, v, 10) catch return 2;
            pad_bytes_set = true;
        } else if (std.mem.eql(u8, arg, "--pad-elems")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --pad-elems\n");
                return 2;
            };
            pad_elems_opt = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--pattern")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --pattern\n");
                return 2;
            };
            opts.pattern = LdsAccessPattern.parse(v) orelse {
                try err_w.print("Invalid --pattern: {s} (expected row_major, col_major, or strided)\n", .{v});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--stride-elems")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --stride-elems\n");
                return 2;
            };
            opts.stride_elems = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            const v = it.next() orelse {
                try err_w.writeAll("Missing value for --threads\n");
                return 2;
            };
            opts.threads_per_wg = std.fmt.parseInt(u32, v, 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll(
                \\Usage: kir probe-lds [options]
                \\
                \\Options:
                \\  --arch <name>         Target RDNA arch for bank/LDS defaults (default: gfx1030)
                \\  --banks <n>           Override LDS bank count (default: from targets.zig, 32)
                \\  --bank-width <bytes>  Bank word width in bytes (default: 4)
                \\  --lds-limit <bytes>   Override LDS bytes per CU (default: from targets.zig, 65536)
                \\  --elem-bytes <bytes>  Element size in bytes: 1, 2, 4, 8, 16 (default: 2)
                \\  --width, --tile-w <n> Logical row width in elements (default: 32)
                \\  --height, --tile-h <n> Tile height in rows (default: 32)
                \\  --pad-bytes <bytes>   Explicit per-row padding in bytes (default: 0)
                \\  --pad-elems <elems>   Explicit per-row padding in elements (mutually exclusive with --pad-bytes)
                \\  --pattern <mode>      Access pattern: row_major | col_major | strided (default: col_major)
                \\  --stride-elems <n>    Lane stride in elements for strided pattern
                \\  --threads <n>         Workgroup threads for wave-capped CU residency calculation
                \\  --json                Emit structured JSON report
                \\
            );
            return 0;
        } else {
            try err_w.print("Unknown probe-lds flag: {s}\n", .{arg});
            return 2;
        }
    }

    if (pad_bytes_set and pad_elems_opt != null) {
        try err_w.writeAll("probe-lds: pass only one of --pad-bytes or --pad-elems\n");
        return 2;
    }
    if (pad_elems_opt) |pe| {
        opts.pad_bytes = std.math.mul(u32, pe, opts.elem_bytes) catch {
            try err_w.writeAll("probe-lds error: InvalidLdsParams\n");
            return 2;
        };
    }

    const rep = analyzeLds(opts) catch |err| {
        try err_w.print("probe-lds error: {s}\n", .{@errorName(err)});
        return 2;
    };

    if (json_mode) {
        try writeLdsJsonReport(out, rep);
    } else {
        try writeLdsHumanReport(out, rep);
    }
    return 0;
}

// ===========================================================================
// Unit tests
// ===========================================================================

test "probe_hw IOCTL constants match Linux KFD and DRM UAPI encodings" {
    try std.testing.expectEqual(@as(u32, 0xc0104b24), AMDKFD_IOC_EXPORT_DMABUF);
    try std.testing.expectEqual(@as(u32, 0xc0184b1d), AMDKFD_IOC_IMPORT_DMABUF);
    try std.testing.expectEqual(@as(u32, 0x40206445), DRM_IOCTL_AMDGPU_INFO);
}

test "probe_hw parses PCIe ACS extended capability 0x000D accurately" {
    var cfg: [512]u8 = @splat(0);
    // Ext cap at 0x100: cap_id=0x0001 (AER), next=0x140
    std.mem.writeInt(u32, cfg[0x100..][0..4], 0x0001 | (0x140 << 20), .little);
    // Ext cap at 0x140: cap_id=0x000D (ACS), next=0
    std.mem.writeInt(u32, cfg[0x140..][0..4], 0x000D, .little);
    std.mem.writeInt(u16, cfg[0x144..][0..2], 0x007F, .little);
    // Set SV (bit 0), RR (bit 2), CR (bit 3), UF (bit 4) = 0x001D
    std.mem.writeInt(u16, cfg[0x146..][0..2], 0x001D, .little);

    const acs = parsePciConfigAcs(&cfg);
    try std.testing.expect(acs.readable);
    try std.testing.expect(acs.present);
    try std.testing.expectEqual(@as(u16, 0x140), acs.ext_cap_offset);
    try std.testing.expect(acs.source_validation);
    try std.testing.expect(!acs.translation_blocking);
    try std.testing.expect(acs.p2p_request_redirect);
    try std.testing.expect(acs.p2p_completion_redirect);
    try std.testing.expect(acs.upstream_forwarding);
    try std.testing.expect(!acs.p2p_egress_control);
}

test "probe_hw parses PCIe Resizable BAR extended capability 0x0015 accurately" {
    // Truncated/unreadable config space must not report ReBAR.
    var short_cfg: [0x100]u8 = @splat(0);
    try std.testing.expect(!parsePciConfigRebar(&short_cfg));

    // Config with AER (0x0001) + ACS (0x000D) but no ReBAR (0x0015).
    var no_rebar: [512]u8 = @splat(0);
    std.mem.writeInt(u32, no_rebar[0x100..][0..4], 0x0001 | (0x140 << 20), .little);
    std.mem.writeInt(u32, no_rebar[0x140..][0..4], 0x000D, .little);
    try std.testing.expect(!parsePciConfigRebar(&no_rebar));

    // Config with AER (0x0001) -> ReBAR (0x0015) advertising 1 resizable BAR (ctrl[7:5]=1).
    var with_rebar: [512]u8 = @splat(0);
    std.mem.writeInt(u32, with_rebar[0x100..][0..4], 0x0001 | (0x180 << 20), .little);
    std.mem.writeInt(u32, with_rebar[0x180..][0..4], 0x0015, .little);
    std.mem.writeInt(u32, with_rebar[0x184..][0..4], 0x0000_00F0, .little); // supported sizes
    std.mem.writeInt(u32, with_rebar[0x188..][0..4], 1 << 5, .little); // num_bars=1
    try std.testing.expect(parsePciConfigRebar(&with_rebar));

    // ReBAR header with num_bars=0 is rejected.
    std.mem.writeInt(u32, with_rebar[0x188..][0..4], 0, .little);
    try std.testing.expect(!parsePciConfigRebar(&with_rebar));
}

test "probe_hw collects synthetic KFD, PCI (incl ACP + ACS), and kernel config into JSON without leaks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];

    try tmp.dir.createDirPath(io, "proc");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proc/config",
        .data = "CONFIG_PCI_P2PDMA=y\nCONFIG_DMABUF_MOVE_NOTIFY=y\n# CONFIG_HMM_MIRROR is not set\nCONFIG_HSA_AMD_P2P=y\nCONFIG_DRM_AMDGPU=m\n",
    });

    try tmp.dir.createDirPath(io, "sys/class/kfd/kfd/topology/nodes/1/mem_banks/0");
    try tmp.dir.createDirPath(io, "sys/class/kfd/kfd/topology/nodes/1/caches/0");
    try tmp.dir.createDirPath(io, "sys/class/kfd/kfd/topology/nodes/1/io_links/0");
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/kfd/kfd/topology/nodes/1/gpu_id", .data = "54321\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/kfd/kfd/topology/nodes/1/name", .data = "Navi21\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sys/class/kfd/kfd/topology/nodes/1/properties",
        .data = "gfx_target_version 100300\ndrm_render_minor 128\nsimd_count 144\nsimd_per_cu 2\nmax_waves_per_simd 16\nlds_size_in_kb 64\ngds_size_in_bytes 65536\nnum_gws 64\nlocation_id 800\ndomain 0\ncapability 0\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/kfd/kfd/topology/nodes/1/mem_banks/0/properties", .data = "size_in_bytes 34359738368\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/kfd/kfd/topology/nodes/1/caches/0/properties", .data = "level 3\nsize_in_kb 131072\ncache_line_size 64\ntype 1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/class/kfd/kfd/topology/nodes/1/io_links/0/properties", .data = "type 2\nnode_to 0\nmax_bandwidth 31504\nmin_latency 100\nflags 1\n" });

    try tmp.dir.createDirPath(io, "sys/bus/pci/devices/0000:0a:00.0/p2pdma");
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/vendor", .data = "0x1002\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/device", .data = "0x73a1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/class", .data = "0x038000\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/current_link_speed", .data = "16.0 GT/s PCIe\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/current_link_width", .data = "16\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.0/resource", .data = "0x0000001000000000 0x00000017ffffffff 0x0014220c\n" });

    try tmp.dir.createDirPath(io, "sys/bus/pci/devices/0000:0a:00.1");
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.1/vendor", .data = "0x1002\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.1/device", .data = "0x15e2\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sys/bus/pci/devices/0000:0a:00.1/class", .data = "0x048000\n" });

    const sys_p = try std.fmt.allocPrint(allocator, "{s}/sys", .{root});
    defer allocator.free(sys_p);
    const proc_p = try std.fmt.allocPrint(allocator, "{s}/proc", .{root});
    defer allocator.free(proc_p);
    const boot_p = try std.fmt.allocPrint(allocator, "{s}/boot_missing", .{root});
    defer allocator.free(boot_p);
    const dev_p = try std.fmt.allocPrint(allocator, "{s}/dev_missing", .{root});
    defer allocator.free(dev_p);

    var rep = try collectReport(allocator, io, .{
        .sys_root = sys_p,
        .proc_root = proc_p,
        .boot_dir = boot_p,
        .dev_root = dev_p,
    });
    defer rep.deinit(allocator);

    try std.testing.expectEqual(KernelConfigState.y, rep.kernel_config.pci_p2pdma);
    try std.testing.expectEqual(KernelConfigState.y, rep.kernel_config.dmabuf_move_notify);
    try std.testing.expectEqual(KernelConfigState.n, rep.kernel_config.hmm_mirror);
    try std.testing.expectEqual(@as(usize, 1), rep.kfd_nodes.len);
    try std.testing.expectEqual(@as(u32, 65536), rep.kfd_nodes[0].gds_size_bytes);
    try std.testing.expectEqual(@as(u32, 64), rep.kfd_nodes[0].num_gws);
    try std.testing.expectEqual(@as(u32, 1), rep.acp_devices_found);
    try std.testing.expectEqual(@as(usize, 2), rep.pci_amd_devices.len);
    // BAR0 is 32 GiB, but no PCI config file provides ext cap 0x0015 -> must be false.
    try std.testing.expect(!rep.pci_amd_devices[0].resizeable_bar);
    try std.testing.expect(rep.pci_amd_devices[0].p2pdma_present);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try writeJsonReport(&aw.writer, rep);
    const json = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, json, "\"CONFIG_PCI_P2PDMA\":\"y\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"role\":\"acp_audio_coprocessor\"") != null);
}

test "probe_lds derives bank/LDS defaults from targets.zig and analyzes common RDNA tiles" {
    // 1. f32 32x32 col_major: unpadded 128B -> 32x conflict; +4B (+1 elem) -> 1x conflict-free.
    const f32_unpad = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 4, .width = 32, .height = 32, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 32), f32_unpad.num_banks);
    try std.testing.expectEqual(@as(u32, 65536), f32_unpad.lds_per_cu_bytes);
    try std.testing.expectEqual(@as(u32, 32), f32_unpad.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 128), f32_unpad.row_stride_bytes);
    try std.testing.expectEqual(@as(u32, 4), f32_unpad.recommended_pad_bytes);
    try std.testing.expectEqual(@as(u32, 132), f32_unpad.recommended_row_stride_bytes);
    try std.testing.expectEqual(@as(u32, 1), f32_unpad.recommended_wayness);
    try std.testing.expectEqual(@as(u32, 4096), f32_unpad.total_lds_bytes);
    try std.testing.expectEqual(@as(u32, 16), f32_unpad.lds_max_wgs_per_cu);

    const f32_pad1 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 4, .width = 32, .height = 32, .pad_bytes = 4, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 1), f32_pad1.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 132), f32_pad1.row_stride_bytes);
    try std.testing.expectEqual(@as(u32, 4224), f32_pad1.total_lds_bytes);
    try std.testing.expectEqual(@as(u32, 5120), f32_pad1.lds_alloc_bytes); // aligned to 1024B RDNA2 granule
    try std.testing.expectEqual(@as(u32, 12), f32_pad1.lds_max_wgs_per_cu);

    // 2. fp16 32x32 and 64x32 col_major: unpadded 64B -> 16x; +2B (+1 elem) -> 1x; 4B-aligned pad is +4B.
    const fp16_32 = try analyzeLds(.{ .arch = "gfx1100", .elem_bytes = 2, .width = 32, .height = 32, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 16), fp16_32.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 2), fp16_32.recommended_pad_bytes);
    try std.testing.expectEqual(@as(u32, 4), fp16_32.recommended_aligned_pad_bytes);
    try std.testing.expectEqual(@as(u32, 1), fp16_32.recommended_wayness);

    const fp16_64x32 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 2, .width = 32, .height = 64, .pad_bytes = 4, .pattern = .col_major, .threads_per_wg = 256 });
    try std.testing.expectEqual(@as(u32, 1), fp16_64x32.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 4352), fp16_64x32.total_lds_bytes);
    try std.testing.expectEqual(@as(u32, 4), fp16_64x32.max_wgs_per_cu); // capped by 32 waves/CU / 8 waves/WG
    try std.testing.expectEqual(@as(u32, 16), fp16_64x32.active_waves_per_simd.?);

    // 3. fp16 16x16 col_major: unpadded 32B -> 8x; +2B (34B) still collides (t=1 & t=16 -> bank 8), minimal 1x is +4B (+2 elems, 36B).
    const fp16_16 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 2, .width = 16, .height = 16, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 8), fp16_16.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 4), fp16_16.recommended_pad_bytes);
    try std.testing.expectEqual(@as(u32, 4), fp16_16.recommended_aligned_pad_bytes);
    const fp16_16_pad2 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 2, .width = 16, .height = 16, .pad_bytes = 2, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 2), fp16_16_pad2.conflict_wayness);

    // 4. i8 32x32 row_major vs col_major.
    const i8_row = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 1, .width = 32, .height = 32, .pattern = .row_major });
    try std.testing.expectEqual(@as(u32, 1), i8_row.conflict_wayness);
    const i8_col = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 1, .width = 32, .height = 32, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 8), i8_col.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 1), i8_col.recommended_pad_bytes);
    try std.testing.expectEqual(@as(u32, 4), i8_col.recommended_aligned_pad_bytes);

    // 5. WPAD=20 vs WPAD=17 vs WPAD=16 (w4a4_prefill.hip u32[BN][WPAD] tiles).
    const wpad16_u32 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 4, .width = 16, .height = 128, .pad_bytes = 0, .pattern = .col_major });
    const wpad17_u32 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 4, .width = 16, .height = 128, .pad_bytes = 4, .pattern = .col_major });
    const wpad20_u32 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 4, .width = 16, .height = 128, .pad_bytes = 16, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 16), wpad16_u32.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 1), wpad17_u32.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 4), wpad20_u32.conflict_wayness);

    // 6. Wide 16B ds_load_b128 (`uint4`) with WPAD=20 (80B stride = 5 uint4s) is 1x conflict-free!
    const wpad16_b128 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 16, .width = 4, .height = 128, .pad_bytes = 0, .pattern = .col_major });
    const wpad20_b128 = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 16, .width = 4, .height = 128, .pad_bytes = 16, .pattern = .col_major });
    try std.testing.expectEqual(@as(u32, 4), wpad16_b128.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 1), wpad20_b128.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 8), wpad20_b128.lanes_per_phase);

    // 7. Strided pattern (explicit stride and default row-derived stride recomputed during padding search).
    const strided_rep = try analyzeLds(.{ .arch = "gfx1011", .elem_bytes = 4, .width = 32, .height = 32, .pattern = .strided, .stride_elems = 16 });
    try std.testing.expectEqual(@as(u32, 512), strided_rep.lds_alloc_granule);
    try std.testing.expectEqual(@as(u32, 16), strided_rep.conflict_wayness);

    const strided_auto = try analyzeLds(.{ .arch = "gfx1030", .elem_bytes = 2, .width = 32, .height = 32, .pattern = .strided });
    try std.testing.expectEqual(@as(u32, 32), strided_auto.stride_elems);
    try std.testing.expectEqual(@as(u32, 16), strided_auto.conflict_wayness);
    try std.testing.expectEqual(@as(u32, 2), strided_auto.recommended_pad_bytes);
    try std.testing.expectEqual(@as(u32, 4), strided_auto.recommended_aligned_pad_bytes);
    try std.testing.expectEqual(@as(u32, 1), strided_auto.recommended_wayness);

    // 8. JSON formatting smoke check.
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try writeLdsJsonReport(&aw.writer, wpad20_b128);
    const json = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, json, "\"schema\":\"hix2_probe_lds_v1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"conflict_wayness\":1") != null);

    // 9. Unaligned element spanning two bank words (bytes 127..130 -> words 31 & 32 -> 2x conflict).
    const unaligned_rep = try analyzeLds(.{
        .arch = "gfx1030",
        .elem_bytes = 4,
        .width = 8,
        .height = 32,
        .pad_bytes = 1,
        .pattern = .row_major,
    });
    try std.testing.expectEqual(@as(u32, 33), unaligned_rep.row_stride_bytes);
    try std.testing.expectEqual(@as(u32, 2), unaligned_rep.conflict_wayness);

    // 10. Overflowing LDS parameters return InvalidLdsParams instead of panicking/wrapping.
    try std.testing.expectError(error.InvalidLdsParams, analyzeLds(.{ .arch = "gfx1030", .width = 32768, .height = 65536, .elem_bytes = 2 }));
    try std.testing.expectError(error.InvalidLdsParams, analyzeLds(.{ .arch = "gfx1030", .width = 1073741824, .height = 1, .elem_bytes = 4 }));
    try std.testing.expectError(error.InvalidLdsParams, analyzeLds(.{ .arch = "gfx1030", .bank_width_bytes = 134217728, .width = 4, .height = 4, .elem_bytes = 4 }));
    try std.testing.expectError(error.InvalidLdsParams, analyzeLds(.{ .arch = "gfx1030", .width = 4, .height = 1, .elem_bytes = 4, .pad_bytes = std.math.maxInt(u32) }));
    try std.testing.expectError(error.InvalidLdsParams, analyzeLds(.{ .arch = "gfx1030", .width = 1, .height = 1, .elem_bytes = 4, .pad_bytes = std.math.maxInt(u32) - 4 }));

    // 11. Active waves per SIMD rounds up (1 WG x 1 wave across 2 SIMDs -> 1, not 0).
    const one_wave_rep = try analyzeLds(.{
        .arch = "gfx1030",
        .width = 32,
        .height = 512,
        .elem_bytes = 4,
        .threads_per_wg = 32,
    });
    try std.testing.expectEqual(@as(u32, 1), one_wave_rep.max_wgs_per_cu);
    try std.testing.expectEqual(@as(u32, 1), one_wave_rep.active_waves_per_simd.?);
}
