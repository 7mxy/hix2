//! LFM3-Omni-2B text backbone: weights upload + layer forward on the shared LFM block kernels.
//!
//! One layer = `h += post_norm(op(op_norm(h)))` then `h += post_norm(mlp(ffn_norm(h)))`, where `op` is
//! the gated short conv (13 layers) or gated GQA attention (6 full + 5 sliding-window layers).
//! Projections: batched GEMV for decode-sized batches, the shared tiled `dense_gemm` (fused per input) for prefill.
//! Attention: split-K kernel pair for decode-sized batches, the tiled GQA kernel for prefill (see `launchAttn`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const mega_diag = @import("../mega_diag.zig");
const dense_gemm = @import("../dense_gemm.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const cfgm = @import("config.zig");
const a8_sim = @import("a8_sim.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const hi4_dequant = @import("../../loader/hi4_dequant.zig");
const kv_pager = @import("../../mem/kv_pager.zig");

pub const RKV_SINK_ROWS_FULL: u32 = 4;
pub const RKV_WIN_CAP: u32 = 32;

pub fn rkvModeIdx(kv_mode: kv_pager.KvCacheMode) usize {
    return switch (kv_mode) {
        .hi2_8b => 0,
        .hi2_6b => 1,
        .hi2_5b => 2,
        .hi2_4b => 3,
        .hi4_kv => 4,
        else => unreachable,
    };
}

pub fn rkvKvModeAbi(kv_mode: kv_pager.KvCacheMode) u32 {
    return switch (kv_mode) {
        .hi2_8b => abi.HIX2_KV_MODE_HI2_8B,
        .hi2_6b => abi.HIX2_KV_MODE_HI2_6B,
        .hi2_5b => abi.HIX2_KV_MODE_HI2_5B,
        .hi2_4b => abi.HIX2_KV_MODE_HI2_4B,
        .hi4_kv => abi.HIX2_KV_MODE_HI4_KV,
        else => 0,
    };
}

pub fn rkvSinkRows(kd: @TypeOf(C.kinds[0])) u32 {
    return if (kd == .full_attn) RKV_SINK_ROWS_FULL else 0;
}

pub fn rkvSideKhStride(sink_rows: u32, win_cap: u32) usize {
    const n_slots: usize = @as(usize, sink_rows) + win_cap;
    const raw: usize = n_slots * (2 * @as(usize, C.head_dim) * 2 + 4);
    return std.mem.alignForward(usize, raw, 256);
}

pub fn rkvSideLayerBytes(kd: @TypeOf(C.kinds[0])) usize {
    return switch (kd) {
        .conv => 0,
        .full_attn => @as(usize, C.n_kv) * rkvSideKhStride(RKV_SINK_ROWS_FULL, RKV_WIN_CAP),
        .sliding_attn => @as(usize, C.n_kv) * rkvSideKhStride(0, RKV_WIN_CAP),
    };
}

pub fn rkvSideBytesTotal() usize {
    var total: usize = 0;
    for (C.kinds) |kd| total += rkvSideLayerBytes(kd);
    return total;
}

const C = cfgm.Lfm3Config;
const lfm3_pipe: hal.DispatchOpts = .{ .flush_doorbell = false };

/// True when this build carries the env-gated A8 activation simulation hook.
pub fn a8SimAvailable() bool {
    return true;
}

fn a8SimEnabled() bool {
    return a8_sim.enabled();
}

pub const HI4_FLAG_MIDRISE16: u32 = abi.HIX2_HI4_FLAG_MIDRISE16;
pub const HI4_FLAG_ASYM_ZP: u32 = abi.HIX2_HI4_FLAG_ASYM_ZP;
pub const HI4_FLAG_OUT_F32: u32 = abi.HIX2_HI4_FLAG_OUT_F32;

pub const Hi4ActPrepArgs = abi.Hix2Hi4ActPrepArgs;
pub const Hi4GemmArgs = abi.Hix2Hi4GemmArgs;

comptime {
    std.debug.assert(@sizeOf(Hi4ActPrepArgs) == 80);
    std.debug.assert(@sizeOf(Hi4GemmArgs) == 112);
    std.debug.assert(@sizeOf(abi.Hix2Lfm3QkPrepArgs) == 120);
    std.debug.assert(@sizeOf(abi.Hix2Lfm3AttnArgs) == 104);
    std.debug.assert(@sizeOf(abi.Hix2Lfm3QkPrepRkvArgs) == 152);
    std.debug.assert(@sizeOf(abi.Hix2Lfm3AttnRkvArgs) == 136);
}

pub const Hi4Mat = struct {
    wq: u64,
    s1: u64,
    s2: u64,
    sumq: u64,
    signs: u64,
    rows: u32,
    k: u32,
    group: u32,
    esc_cols: u64 = 0,
    esc_col_w8: u64 = 0,
    esc_scale: u64 = 0,
    n_esc_cols: u32 = 0,
    use_asym_zp: bool = false,
    had_block: u32 = 128,
};

pub const FitqMat = struct {
    desc: abi.Hix2FitqDesc,
    desc_va: u64,

    pub fn isFitq2(self: FitqMat) bool {
        return (self.desc.flags & abi.HIX2_FITQ_FLAG_V2) != 0;
    }
};

pub const Mat = struct {
    f16: u64 = 0,
    hi4: ?Hi4Mat = null,
    hi2v7: ?hi2_v7_loader.Hi2V7Mat = null,
    fitq2: ?FitqMat = null,
};

pub const hi4_max_k: u32 = @max(C.hidden, @max(C.inter, @max(C.n_q * C.head_dim, C.n_kv * C.head_dim)));
pub const hi4_max_group: u32 = 32;
pub const hi4_max_esc_cols: u32 = hi4_dequant.max_esc_cols;
fn hi4ScratchBytes(max_m: u32) usize {
    const m: usize = max_m;
    return m * (hi4_max_k / 8) * 4 + 2 * m * (hi4_max_k / hi4_max_group) * 4 + m * hi4_max_esc_cols * 2 + 3 * 256;
}

pub fn fitq2ScratchBytes(max_m: u32) usize {
    const m: usize = max_m;
    const k_blk: usize = (hi4_max_k + 127) / 128;
    return std.mem.alignForward(usize, m * hi4_max_k, 256) +
        std.mem.alignForward(usize, m * k_blk * 4, 256) +
        std.mem.alignForward(usize, m * k_blk * 4, 256) +
        256;
}

pub fn hi2v7ScratchBytes(max_m: u32) usize {
    const m: usize = max_m;
    return std.mem.alignForward(usize, m * hi4_max_k, 256) +
        std.mem.alignForward(usize, m * @sizeOf(f32), 256) +
        std.mem.alignForward(usize, m * hi4_max_k * @sizeOf(u16), 256) +
        256;
}

pub fn quantScratchBytes(max_m: u32) usize {
    return @max(@max(hi4ScratchBytes(max_m), fitq2ScratchBytes(max_m)), hi2v7ScratchBytes(max_m));
}

pub const Kernels = struct {
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    post_add_rmsnorm: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    short_conv: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn_split: hal.KernelDesc,
    attn_combine: hal.KernelDesc,
    attn_tiled: hal.KernelDesc,
    attn_tiled_split: ?hal.KernelDesc = null,
    spotlight_lse: ?hal.KernelDesc = null,
    spotlight_accum: ?hal.KernelDesc = null,
    attn_tiled_fast: ?hal.KernelDesc = null,
    attn_d1: ?hal.KernelDesc = null,
    attn_d1_split: ?hal.KernelDesc = null,
    mlp_swiglu_gemm: ?hal.KernelDesc,
    decode_mega_b1: ?hal.KernelDesc,
    decode_mega_b1_hi4v2: ?hal.KernelDesc = null,
    quant_rows_i8: ?hal.KernelDesc = null,
    decode_mega_b4: ?hal.KernelDesc,
    decode_mega_batch: ?hal.KernelDesc,
    dense_multi: hal.KernelDesc,
    gemv_f16_multi: hal.KernelDesc,
    hi4_act_prep: ?hal.KernelDesc = null,
    hi4_gemv_g32: ?hal.KernelDesc = null,
    hi4_gemv_g32_asym: ?hal.KernelDesc = null,
    hi4_gemv_g128: ?hal.KernelDesc = null,
    hi4_gemv_g128_asym: ?hal.KernelDesc = null,
    hi4_gemm_g32: ?hal.KernelDesc = null,
    hi4_gemm_g32_asym: ?hal.KernelDesc = null,
    hi4_gemm_g128: ?hal.KernelDesc = null,
    hi4_gemm_g128_asym: ?hal.KernelDesc = null,
    hi4_gemm_g128_128x128: ?hal.KernelDesc = null,
    hi2_v7: ?hi2_v7_loader.Hi2V7Kernels = null,
    fitq2: fitq_loader_common.Fitq2Kernels = .{},
    rkv_qk_prep: ?hal.KernelDesc = null,
    rkv_attn_split: [5]?hal.KernelDesc = .{ null, null, null, null, null },
    rkv_attn_prefill: [5]?hal.KernelDesc = .{ null, null, null, null, null },
    rkv_attn_prefill_split: [5]?hal.KernelDesc = .{ null, null, null, null, null },
    argmax_rows: hal.KernelDesc,
    sample: hal.KernelDesc,
    gemm: dense_gemm.Kernels,
};

pub fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) !hal.ModuleHandle {
    var file_buf: [128]u8 = undefined;
    const filename = try std.fmt.bufPrint(&file_buf, "{s}.hsaco", .{name});
    return device.loadHsacoFile(allocator, io, 0, hsaco_dir, filename);
}

fn loadOptionalModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) ?hal.ModuleHandle {
    return loadModule(allocator, io, device, hsaco_dir, name) catch null;
}

pub fn loadKernels(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Kernels {
    const blk = try loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
    const common = try loadModule(allocator, io, device, hsaco_dir, "common_ops");
    const gemm = try loadModule(allocator, io, device, hsaco_dir, "dense_gemm");
    const hi4 = loadOptionalModule(allocator, io, device, hsaco_dir, "hi4_fused");
    const tgt = device.gfxTarget(0);
    const load_fast_attn = device.vtable.gpuInfo != null and tgt != hal.METAL_GFX_TARGET and tgt != hal.CPU_GFX_TARGET and tgt < 110000;
    var k: Kernels = undefined;
    try kernel_bundle.loadRequiredInto(&k, device, blk, .{
        .embed_gather = "hix2_lfm3_embed_gather_f16",
        .rmsnorm = "hix2_lfm3_rmsnorm_f16",
        .post_add_rmsnorm = "hix2_lfm3_post_add_rmsnorm_f16",
        .swiglu = "hix2_lfm3_swiglu_f16",
        .short_conv = "hix2_lfm3_short_conv_f16",
        .qk_prep = "hix2_lfm3_qk_prep_f16",
        .attn_split = "hix2_lfm3_attn_split_f16",
        .attn_combine = "hix2_lfm3_attn_combine_f16",
        .attn_tiled = "hix2_lfm3_attn_tiled_f16",
    });
    try kernel_bundle.loadOptionalInto(&k, device, blk, .{
        .attn_tiled_split = "hix2_lfm3_attn_tiled_split_f16",
        .spotlight_lse = "hix2_lfm3_spotlight_lse_f16",
        .spotlight_accum = "hix2_lfm3_spotlight_accum_f16",
        .attn_d1 = "hix2_lfm3_attn_d1_f16",
        .attn_d1_split = "hix2_lfm3_attn_d1_split_f16",
        .mlp_swiglu_gemm = "hix2_lfm3_mlp_swiglu_gemm_64x64",
        .decode_mega_b1 = "hix2_lfm3_decode_mega_b1_f16",
        .decode_mega_b1_hi4v2 = "hix2_lfm3_decode_mega_b1_hi4v2",
        .quant_rows_i8 = "hix2_lfm3_quant_rows_i8",
        .decode_mega_b4 = "hix2_lfm3_decode_mega_b4_f16",
        .decode_mega_batch = "hix2_lfm3_decode_mega_batch_f16",
    }, .require_on_rocm);
    k.attn_tiled_fast = null;
    if (load_fast_attn) {
        try kernel_bundle.loadOptionalInto(&k, device, blk, .{
            .attn_tiled_fast = "hix2_lfm3_attn_tiled_fast_f16",
        }, .require_on_rocm);
    }
    try kernel_bundle.loadRequiredInto(&k, device, common, .{
        .dense_multi = "hix2_batched_dense_multi",
        .gemv_f16_multi = "hix2_gemv_f16_multi",
        .argmax_rows = "hix2_batched_softcap_argmax",
        .sample = "hix2_sample_logits_f32",
    });
    try kernel_bundle.loadOptionalInto(&k, device, hi4, .{
        .hi4_act_prep = "hix2_hi4_fused_act_prep",
        .hi4_gemv_g32 = "hix2_hi4_gemv_g32_fused_epilogue",
        .hi4_gemv_g32_asym = "hix2_hi4_gemv_g32_asym_fused_epilogue",
        .hi4_gemv_g128 = "hix2_hi4_gemv_g128_fused_epilogue",
        .hi4_gemv_g128_asym = "hix2_hi4_gemv_g128_asym_fused_epilogue",
        .hi4_gemm_g32 = "hix2_hi4_gemm_g32_fused_epilogue",
        .hi4_gemm_g32_asym = "hix2_hi4_gemm_g32_asym_fused_epilogue",
        .hi4_gemm_g128 = "hix2_hi4_gemm_g128_fused_epilogue",
        .hi4_gemm_g128_asym = "hix2_hi4_gemm_g128_asym_fused_epilogue",
        .hi4_gemm_g128_128x128 = "hix2_hi4_gemm_g128_128x128_fused_epilogue",
    }, .require_on_rocm);
    k.hi2_v7 = hi2_v7_loader.loadOptionalKernels(allocator, io, device, hsaco_dir);
    k.fitq2 = fitq_loader_common.Fitq2Kernels.load(allocator, io, device, 0, hsaco_dir) catch .{};
    k.rkv_qk_prep = null;
    k.rkv_attn_split = .{ null, null, null, null, null };
    k.rkv_attn_prefill = .{ null, null, null, null, null };
    k.rkv_attn_prefill_split = .{ null, null, null, null, null };
    if (loadOptionalModule(allocator, io, device, hsaco_dir, "lfm3_rkv_attn") orelse (if (tgt == hal.METAL_GFX_TARGET) blk else null)) |rm| {
        k.rkv_qk_prep = device.getKernel(rm, "hix2_lfm3_qk_prep_rkv") catch null;
        k.rkv_attn_split = .{
            device.getKernel(rm, "hix2_lfm3_attn_split_rkv_8b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_split_rkv_6b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_split_rkv_5b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_split_rkv_4b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_split_rkv_hi4") catch null,
        };
        k.rkv_attn_prefill = .{
            device.getKernel(rm, "hix2_lfm3_attn_prefill_rkv_8b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_rkv_6b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_rkv_5b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_rkv_4b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_rkv_hi4") catch null,
        };
        k.rkv_attn_prefill_split = .{
            device.getKernel(rm, "hix2_lfm3_attn_prefill_split_rkv_8b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_split_rkv_6b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_split_rkv_5b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_split_rkv_4b") catch null,
            device.getKernel(rm, "hix2_lfm3_attn_prefill_split_rkv_hi4") catch null,
        };
    }
    k.gemm = try dense_gemm.Kernels.load(device, gemm);
    return k;
}

/// Batches at or above this use tiled attention; GEMMs switch at `gemm_min_m`.
pub const prefill_min_m: u32 = 8;
pub const gemm_min_m: u32 = 17;

pub const max_attn_splits: u32 = 32;
pub const tiled_split_max_m: u32 = 64;
const attn_split_keys: u32 = 256;
const gemm_partial_bytes: usize = 8 * 1024 * 1024;
const mega_max_ctas: u32 = 512;

fn computeLfm3AttnSplitsForMode(device: hal.DeviceHAL, dev_idx: u32, m_tokens: u32, span: u32, br: u32, target_waves: u32, kv_mode: kv_pager.KvCacheMode) u32 {
    const spec = arch_spec.specForGfxTarget(device.gfxTarget(dev_idx));
    const cu_count = prefill_heuristics.cuCount(device, dev_idx);
    const kv_bytes_per_key: u64 = @as(u64, C.n_kv) *
        (kv_pager.headRecordBytesK(kv_mode, C.head_dim) + kv_pager.headRecordBytesV(kv_mode, C.head_dim));
    return prefill_heuristics.computeAttnSplitsForArch(
        spec,
        cu_count,
        m_tokens,
        br,
        C.n_kv,
        span,
        attn_split_keys,
        1,
        max_attn_splits,
        target_waves,
        kv_bytes_per_key,
    );
}

fn computeLfm3AttnSplits(device: hal.DeviceHAL, dev_idx: u32, m_tokens: u32, span: u32, br: u32, target_waves: u32) u32 {
    return computeLfm3AttnSplitsForMode(device, dev_idx, m_tokens, span, br, target_waves, .fp16);
}

fn launchAttnRkvImpl(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    kv_mode: kv_pager.KvCacheMode,
    args: abi.Hix2Lfm3AttnRkvArgs,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
    graph_opt: ?*aql_graph.AqlGraph,
) !void {
    var a = args;
    const mode_idx = rkvModeIdx(kv_mode);
    const group = a.base.n_q / a.base.n_kv;
    if (a.base.head_dim != 128 or group != 4) return error.Unsupported;
    const ctx = a.base.start_pos + a.base.m_tokens;
    const span = if (a.base.window != 0) @min(ctx, a.base.window) else ctx;
    // LFM3 prefill has no attn_res_va ring-streaming pool (swa_page_mask is an in-VRAM power-of-2 mask).
    if (a.base.m_tokens >= prefill_min_m and a.base.desc_va == 0) {
        const bq: u32 = 8;
        const pf_splits: u32 = if (k.rkv_attn_prefill_split[mode_idx] != null and a.base.partial_va != 0 and a.base.m_tokens <= tiled_split_max_m)
            computeLfm3AttnSplitsForMode(device, q.dev_idx, a.base.m_tokens, span, bq, 3, kv_mode)
        else
            1;
        // Tiled prefill reads rotated quantized KV rows directly (S4+W32 FP16 side-slot is decode-only).
        var a_pf = a;
        a_pf.side_slot_va = 0;
        a_pf.batch_side_va = 0;
        a_pf.side_sink_rows = 0;
        a_pf.side_win_cap = 0;
        a_pf.base.n_splits = pf_splits;
        const gx = (a.base.m_tokens + bq - 1) / bq;
        if (pf_splits > 1) {
            const pf_sp_k = k.rkv_attn_prefill_split[mode_idx].?;
            try device.submitKernelEx(q, pf_sp_k, .{ gx, a.base.n_kv, pf_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_pf), null, lfm3_pipe);
            if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
            try device.submitKernelEx(q, k.attn_combine, .{ a.base.m_tokens, a.base.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a_pf.base), sig, opts);
            return;
        } else if (k.rkv_attn_prefill[mode_idx]) |pf_k| {
            a_pf.base.partial_va = 0;
            try device.submitKernelEx(q, pf_k, .{ gx, a.base.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_pf), sig, opts);
            if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
            return;
        }
    }
    const split_k = k.rkv_attn_split[mode_idx] orelse return error.MissingHi2KvKernels;
    if (a.base.m_tokens > tiled_split_max_m or a.base.partial_va == 0) {
        a.base.n_splits = 1;
        a.base.partial_va = 0;
    } else {
        a.base.n_splits = computeLfm3AttnSplitsForMode(device, q.dev_idx, a.base.m_tokens, span, 1, 1, kv_mode);
        if (a.base.n_splits == 1) a.base.partial_va = 0;
    }
    if (a.base.n_splits == 1) {
        try device.submitKernelEx(q, split_k, .{ 1, a.base.n_kv, a.base.m_tokens }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        return;
    }
    try device.submitKernelEx(q, split_k, .{ a.base.n_splits, a.base.n_kv, a.base.m_tokens }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
    if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
    try device.submitKernelEx(q, k.attn_combine, .{ a.base.m_tokens, a.base.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a.base), sig, opts);
}

/// Bytes of split-K scratch `launchAttn` may use for a call with `m` tokens.
pub fn attnPartialBytes(m: u32, n_q: u32, head_dim: u32) usize {
    return @as(usize, m) * n_q * max_attn_splits * (head_dim + 2) * 4;
}

fn megaAttnPartialBytes(max_batch: u32) usize {
    return @max(attnPartialBytes(@max(tiled_split_max_m, max_batch), C.n_q, C.head_dim), @as(usize, 128) * C.n_q * (C.head_dim + 2) * 4);
}

/// Attention launch. Prefill-sized batches of head_dim 128 GQA (32 % group == 0) run the tiled kernel; everything
/// else (decode, speculative batches, other head dims) runs split-K + combine on `a.partial_va`
/// (>= `attnPartialBytes`). `a.n_splits` is chosen here from the context length.
pub fn launchAttn(device: hal.DeviceHAL, q: hal.QueueHandle, k: Kernels, args: abi.Hix2Lfm3AttnArgs, sig: ?*hal.Signal) !void {
    const opts: hal.DispatchOpts = .{ .flush_doorbell = (sig != null) };
    return launchAttnImpl(device, q, k, args, sig, opts, null);
}

fn launchAttnImpl(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    args: abi.Hix2Lfm3AttnArgs,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
    graph_opt: ?*aql_graph.AqlGraph,
) !void {
    var a = args;
    const group = a.n_q / a.n_kv;
    const ctx = a.start_pos + a.m_tokens;
    const span = if (a.window != 0) @min(ctx, a.window) else ctx;
    if (a.m_tokens >= prefill_min_m and a.head_dim == 128 and group != 0 and 32 % group == 0) {
        const bq = 32 / group;
        a.n_splits = if (k.attn_tiled_split != null and a.partial_va != 0 and a.m_tokens <= tiled_split_max_m)
            computeLfm3AttnSplits(device, q.dev_idx, a.m_tokens, span, bq, 3)
        else
            1;
        if (a.n_splits > 1) {
            try device.submitKernelEx(q, k.attn_tiled_split.?, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, a.n_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
            if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
            try device.submitKernelEx(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        } else if (group == 4 and k.attn_tiled_fast != null) {
            const fast_bq: u32 = 8;
            try device.submitKernelEx(q, k.attn_tiled_fast.?, .{ (a.m_tokens + fast_bq - 1) / fast_bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
            if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        } else {
            try device.submitKernelEx(q, k.attn_tiled, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
            if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        }
        return;
    }
    a.n_splits = computeLfm3AttnSplits(device, q.dev_idx, a.m_tokens, span, 1, 1);
    if (a.n_splits == 1) {
        a.partial_va = 0;
        try device.submitKernelEx(q, k.attn_split, .{ 1, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        return;
    }
    try device.submitKernelEx(q, k.attn_split, .{ a.n_splits, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
    if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
    try device.submitKernelEx(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
}

/// D1 bidirectional / set / state attention launch for `full_attention` layers.
pub fn launchAttnD1(device: hal.DeviceHAL, q: hal.QueueHandle, k: Kernels, args: abi.Hix2Lfm3D1AttnArgs, sig: ?*hal.Signal) !void {
    const opts: hal.DispatchOpts = .{ .flush_doorbell = (sig != null) };
    return launchAttnD1Impl(device, q, k, args, sig, opts);
}

fn launchAttnD1Impl(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    args: abi.Hix2Lfm3D1AttnArgs,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
) !void {
    var a = args;
    const group = a.n_q / a.n_kv;
    if (a.head_dim != 128 or group == 0 or 32 % group != 0) return error.Unsupported;
    const d1_kern = k.attn_d1 orelse return error.KernelNotFound;
    const bq = 32 / group;
    const span = a.start_pos + a.m_tokens;
    a.n_splits = if (k.attn_d1_split != null and a.partial_va != 0 and a.m_tokens <= tiled_split_max_m)
        computeLfm3AttnSplits(device, q.dev_idx, a.m_tokens, span, bq, 3)
    else
        1;
    if (a.n_splits > 1) {
        try device.submitKernelEx(q, k.attn_d1_split.?, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, a.n_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
        try device.submitKernelEx(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
    } else {
        try device.submitKernelEx(q, d1_kern, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
    }
}

pub const LayerW = struct {
    op_norm: u64 = 0,
    post_op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    post_ffn_norm: u64 = 0,
    w1: Mat = .{},
    w2: Mat = .{},
    w3: Mat = .{},
    // conv layers
    in_proj: Mat = .{},
    conv_w: u64 = 0,
    out_proj: Mat = .{},
    // attention layers
    q_proj: Mat = .{},
    k_proj: Mat = .{},
    v_proj: Mat = .{},
    o_proj: Mat = .{},
    gate_proj: Mat = .{},
    q_norm: u64 = 0,
    k_norm: u64 = 0,
};

pub const Weights = struct {
    layers: [C.layers]LayerW,
    embed: arena_mod.VramSlice,
    embed_norm: u64,
    lm_head: ?Mat = null,
    has_hi4: bool = false,
    has_hi2v7: bool = false,
    has_fitq2: bool = false,
};

pub fn upload(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const e = pack.getEntry(name) orelse {
        std.debug.print("lfm3: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
    if (e.dtype != .f16) return error.UnexpectedDType;
    var n: usize = 1;
    for (e.shapeSlice()) |d| n *= d;
    if (n != expect_elems) {
        std.debug.print("lfm3: {s} has {d} elements, expected {d}\n", .{ name, n, expect_elems });
        return error.UnexpectedShape;
    }
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return arena.allocUpload(device, buf, 256);
}

fn uploadEntry(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
) !u64 {
    if (pack.getEntry(name) == null) return error.MissingTensor;
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return (try arena.allocUpload(device, buf, 256)).va;
}

pub fn parseHi4MetaBytes(raw: []const u8, group: u32, rot_signs_dim1: ?usize, out: *Hi4Mat) !void {
    if (raw.len != 16) return error.InvalidHi4Meta;
    const ver = std.mem.readInt(u32, raw[0..4], .little);
    const flags = std.mem.readInt(u32, raw[4..8], .little);
    const had_block = std.mem.readInt(u32, raw[8..12], .little);
    const meta_group = std.mem.readInt(u32, raw[12..16], .little);
    // Reject legacy v0/v1 metadata fail-closed; canonical HI4 stores version=2 for wire compatibility.
    if (ver != 2) return error.UnsupportedHi4Version;
    if ((flags & HI4_FLAG_MIDRISE16) == 0) return error.UnsupportedHi4Config;
    if (had_block != 32 and had_block != 64 and had_block != 128) return error.InvalidHi4HadBlock;
    if (group != 32 and group != 128) return error.UnsupportedHi4Group;
    if (meta_group != group) return error.InvalidHi4Meta;
    if (rot_signs_dim1) |d1| {
        if (d1 != had_block) return error.InvalidHi4RotSignsShape;
    }
    out.use_asym_zp = (flags & HI4_FLAG_ASYM_ZP) != 0;
    out.had_block = had_block;
}

pub fn loadHi4Meta(
    allocator: std.mem.Allocator,
    pack: *const hix2pack.Hix2PackStream,
    base: []const u8,
    out: *Hi4Mat,
) !void {
    var mbuf: [320]u8 = undefined;
    // Canonical sidecar is `.hi4_meta`; accept legacy `.hi4_v2_meta` as read-only alias.
    const primary_name = try std.fmt.bufPrint(&mbuf, "{s}.hi4_meta", .{base});
    var alias_buf: [320]u8 = undefined;
    const me_opt: ?struct { name: []const u8, entry: @TypeOf(pack.getEntry(primary_name).?) } = if (pack.getEntry(primary_name)) |e|
        .{ .name = primary_name, .entry = e }
    else blk: {
        const alias_name = try std.fmt.bufPrint(&alias_buf, "{s}.hi4_v2_meta", .{base});
        break :blk if (pack.getEntry(alias_name)) |e| .{ .name = alias_name, .entry = e } else null;
    };

    var signs_buf: [320]u8 = undefined;
    const sname = try std.fmt.bufPrint(&signs_buf, "{s}.hi4_rot_signs", .{base});
    const rot_entry = pack.getEntry(sname);
    const rot_d1: ?usize = if (rot_entry) |se| blk: {
        const ss = se.shapeSlice();
        break :blk if (ss.len == 2) ss[1] else return error.InvalidHi4RotSignsShape;
    } else null;

    if (me_opt) |meta| {
        if (meta.entry.dtype != .u32 or meta.entry.byte_len != 16) return error.InvalidHi4Meta;
        const raw = try pack.readEntryAlloc(allocator, meta.name);
        defer allocator.free(raw);
        try parseHi4MetaBytes(raw, out.group, rot_d1, out);
    } else {
        if (out.group != 32 and out.group != 128) return error.UnsupportedHi4Group;
        if (rot_d1) |d1| {
            if (d1 != 32 and d1 != 64 and d1 != 128) return error.InvalidHi4RotSignsShape;
            out.had_block = @intCast(d1);
        }
    }

    if (out.k == 0 or (out.k % 256) != 0) return error.InvalidHi4Shape;
    if (rot_entry) |se| {
        const ss = se.shapeSlice();
        if (ss[0] != out.k / out.had_block) return error.InvalidHi4RotSignsShape;
    }
    if (out.n_esc_cols > 0) {
        var ecbuf: [320]u8 = undefined;
        const ecname = try std.fmt.bufPrint(&ecbuf, "{s}.hi4_esc_cols", .{base});
        const ec_entry = pack.getEntry(ecname) orelse return error.InvalidHi4EscCols;
        if (ec_entry.dtype != .i32) return error.InvalidHi4EscCols;
        const ec_raw = try pack.readEntryAlloc(allocator, ecname);
        defer allocator.free(ec_raw);
        try hi4_dequant.validateEscColsBytes(ec_raw, out.k, hi4_dequant.max_esc_cols);
    }
}

fn loadHi4Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    base: []const u8,
    rows: usize,
    cols: usize,
) !Hi4Mat {
    var nbuf: [320]u8 = undefined;
    var out: Hi4Mat = .{
        .wq = 0,
        .s1 = 0,
        .s2 = 0,
        .sumq = 0,
        .signs = 0,
        .rows = @intCast(rows),
        .k = @intCast(cols),
        .group = 0,
    };
    const wname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_weight", .{base});
    const we = pack.getEntry(wname) orelse return error.MissingHi4Weight;
    const wshape = we.shapeSlice();
    if (wshape.len != 2 or wshape[0] != rows or wshape[1] * 8 != cols) return error.InvalidHi4Shape;
    out.wq = try uploadEntry(allocator, device, arena, pack, wname);

    const gsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_group_scale", .{base});
    const ge = pack.getEntry(gsname) orelse return error.MissingHi4GroupScale;
    const gshape = ge.shapeSlice();
    if (gshape.len != 2 or gshape[0] != rows or gshape[1] == 0) return error.InvalidHi4Shape;
    const group: u32 = @intCast(cols / gshape[1]);
    if (group != 32 and group != 128) return error.UnsupportedHi4Group;
    out.group = group;
    out.s2 = try uploadEntry(allocator, device, arena, pack, gsname);

    const s1name = try std.fmt.bufPrint(&nbuf, "{s}.hi4_row_scale", .{base});
    out.s1 = try uploadEntry(allocator, device, arena, pack, s1name);

    const sqname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_sumq", .{base});
    out.sumq = try uploadEntry(allocator, device, arena, pack, sqname);

    const signsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_rot_signs", .{base});
    if (pack.getEntry(signsname) != null) out.signs = try uploadEntry(allocator, device, arena, pack, signsname);

    var b2: [320]u8 = undefined;
    const ern = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_rows", .{base});
    if (pack.getEntry(ern) != null) return error.UnsupportedHi4EscRows;
    const ecn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_cols", .{base});
    if (pack.getEntry(ecn) != null) {
        const ece = pack.getEntry(ecn).?;
        out.esc_cols = try uploadEntry(allocator, device, arena, pack, ecn);
        const ecs_shape = ece.shapeSlice();
        var n_ec: usize = 1;
        for (ecs_shape) |d| n_ec *= d;
        out.n_esc_cols = @intCast(n_ec);
        const ecw = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_weight8", .{base});
        out.esc_col_w8 = try uploadEntry(allocator, device, arena, pack, ecw);
        const ecs = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_scale", .{base});
        out.esc_scale = try uploadEntry(allocator, device, arena, pack, ecs);
        if (out.n_esc_cols > hi4_max_esc_cols) return error.TooManyHi4EscCols;
    }
    try loadHi4Meta(allocator, pack, base, &out);
    return out;
}

pub fn loadWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
) !Weights {
    const H: usize = C.hidden;
    var w: Weights = undefined;
    w.lm_head = null;
    w.has_hi4 = false;
    w.has_hi2v7 = false;
    w.has_fitq2 = false;
    const prefix: []const u8 = if (pack.getEntry("model.language_model.embed_tokens.weight") != null)
        "model.language_model."
    else
        "model.";
    var emb_buf: [96]u8 = undefined;
    w.embed = try upload(allocator, device, arena, pack, try std.fmt.bufPrint(&emb_buf, "{s}embed_tokens.weight", .{prefix}), @as(usize, C.vocab_size) * H);
    w.embed_norm = (try upload(allocator, device, arena, pack, try std.fmt.bufPrint(&emb_buf, "{s}embedding_norm.weight", .{prefix}), H)).va;
    var nb: [160]u8 = undefined;
    for (0..C.layers) |i| {
        var l = LayerW{};
        const T = struct {
            fn get(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, buf: []u8, pfx: []const u8, idx: usize, suffix: []const u8, n: usize) !u64 {
                const name = try std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx, idx, suffix });
                return (try upload(a, d, ar, p, name, n)).va;
            }
            fn mat(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, buf: []u8, pfx: []const u8, idx: usize, suffix: []const u8, rows: usize, cols: usize) !Mat {
                const base = try std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx, idx, suffix });
                if (try hi2_v7_loader.loadHi2V7FromPack(a, d, ar, p, base, rows, cols)) |v7| return .{ .hi2v7 = v7 };
                var nbuf: [320]u8 = undefined;
                const wname = try std.fmt.bufPrint(&nbuf, "{s}.weight", .{base});
                if (p.getEntry(wname) != null) return .{ .f16 = (try upload(a, d, ar, p, wname, rows * cols)).va };
                return .{ .hi4 = try loadHi4Mat(a, d, ar, p, base, rows, cols) };
            }
        };
        l.op_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "operator_norm.weight", H);
        l.post_op_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "post_operator_norm.weight", H);
        l.ffn_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "ffn_norm.weight", H);
        l.post_ffn_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "post_ffn_norm.weight", H);
        l.w1 = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "feed_forward.w1", C.inter, H);
        l.w3 = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "feed_forward.w3", C.inter, H);
        l.w2 = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "feed_forward.w2", H, C.inter);
        switch (C.kinds[i]) {
            .conv => {
                l.in_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "conv.in_proj", 3 * H, H);
                l.conv_w = try T.get(allocator, device, arena, pack, &nb, prefix, i, "conv.conv.weight", H * C.conv_k);
                l.out_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "conv.out_proj", H, H);
            },
            .full_attn, .sliding_attn => {
                const qd: usize = @as(usize, C.n_q) * C.head_dim;
                const kd: usize = @as(usize, C.n_kv) * C.head_dim;
                l.q_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "self_attn.q_proj", qd, H);
                l.k_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "self_attn.k_proj", kd, H);
                l.v_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "self_attn.v_proj", kd, H);
                l.o_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "self_attn.o_proj", H, qd);
                l.gate_proj = try T.mat(allocator, device, arena, pack, &nb, prefix, i, "self_attn.gate_proj", C.n_q, H);
                l.q_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "self_attn.q_norm.weight", C.head_dim);
                l.k_norm = try T.get(allocator, device, arena, pack, &nb, prefix, i, "self_attn.k_norm.weight", C.head_dim);
            },
        }
        if (l.w1.hi4 != null or l.w2.hi4 != null or l.w3.hi4 != null or
            l.in_proj.hi4 != null or l.out_proj.hi4 != null or l.q_proj.hi4 != null or
            l.k_proj.hi4 != null or l.v_proj.hi4 != null or l.o_proj.hi4 != null or
            l.gate_proj.hi4 != null) w.has_hi4 = true;
        if (l.w1.hi2v7 != null or l.w2.hi2v7 != null or l.w3.hi2v7 != null or
            l.in_proj.hi2v7 != null or l.out_proj.hi2v7 != null or l.q_proj.hi2v7 != null or
            l.k_proj.hi2v7 != null or l.v_proj.hi2v7 != null or l.o_proj.hi2v7 != null or
            l.gate_proj.hi2v7 != null) w.has_hi2v7 = true;
        w.layers[i] = l;
    }
    return w;
}

pub const Observer = struct {
    ctx: *anyopaque,
    /// Called after every layer (the queue is drained first); `h_va` is [m, hidden] f16.
    on_layer: *const fn (ctx: *anyopaque, layer: u32, h_va: u64, m: u32) anyerror!void,
};

pub const page_size: u32 = 256;

/// Per-sequence state: conv ring buffers and paged K/V (identity block table) for one sequence of up to `max_ctx` tokens.
pub const SeqState = struct {
    /// Sliding-window attention uses a power-of-2 ring of pages (`16 * 256 = 4096 >= 16 * 256`-token window) so
    /// long-context allocations stay O(1) across `.sliding_attn` layers while `max_ctx <= 4096` stays linear.
    pub const swa_ring_pages: usize = 16;

    /// All conv rings, contiguous (`conv_bytes`), so one copy snapshots/restores the whole recurrent state.
    conv_all: arena_mod.VramSlice,
    conv: [C.layers]arena_mod.VramSlice,
    rkv_side_all: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    rkv_side: [C.layers]arena_mod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
    k_cache: [C.layers]u64,
    v_cache: [C.layers]u64,
    block_table: u64,
    swa_page_mask: u32 = 0,
    kv_mode: kv_pager.KvCacheMode = .fp16,

    pub const conv_layer_count: usize = blk: {
        var n: usize = 0;
        for (C.kinds) |kd| n += @intFromBool(kd == .conv);
        break :blk n;
    };
    pub const conv_ring_bytes: usize = @as(usize, C.hidden) * (C.conv_k - 1) * 2;
    pub const conv_bytes: usize = conv_layer_count * conv_ring_bytes;
    pub const conv_bcx_row_bytes: usize = 3 * @as(usize, C.hidden) * 2;

    pub fn convLayerIndex(li: usize) ?usize {
        if (li >= C.layers or C.kinds[li] != .conv) return null;
        var idx: usize = 0;
        for (C.kinds[0..li]) |kd| idx += @intFromBool(kd == .conv);
        return idx;
    }

    pub fn convLayerOffset(li: usize) ?usize {
        const idx = convLayerIndex(li) orelse return null;
        return idx * conv_ring_bytes;
    }

    pub fn convLayerBcxVa(bcx_stage_va: u64, stride_rows: u32, li: usize) ?u64 {
        if (bcx_stage_va == 0 or stride_rows == 0) return null;
        const idx = convLayerIndex(li) orelse return null;
        return bcx_stage_va + @as(u64, idx) * @as(u64, stride_rows) * conv_bcx_row_bytes;
    }

    pub fn convBcxStageBytes(stride_rows: u32) usize {
        return conv_layer_count * @as(usize, stride_rows) * conv_bcx_row_bytes;
    }
    comptime {
        std.debug.assert(conv_ring_bytes % 256 == 0);
        std.debug.assert(std.math.isPowerOfTwo(swa_ring_pages));
        std.debug.assert(swa_ring_pages * page_size >= C.sliding_window * 2);
    }

    pub fn layerPages(max_ctx: u32, kd: @TypeOf(C.kinds[0])) usize {
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        return switch (kd) {
            .conv => 0,
            .full_attn => n_pages,
            .sliding_attn => @min(n_pages, swa_ring_pages),
        };
    }

    /// K/V bytes of the first `tokens` positions of one attention layer (identity block table => contiguous).
    pub fn kvPrefixBytes(tokens: u32) usize {
        return kvPrefixBytesK(tokens, .fp16);
    }

    pub fn kvPrefixBytesK(tokens: u32, kv_mode: kv_pager.KvCacheMode) usize {
        return @as(usize, tokens) * C.n_kv * kv_pager.headRecordBytesK(kv_mode, C.head_dim);
    }

    pub fn kvPrefixBytesV(tokens: u32, kv_mode: kv_pager.KvCacheMode) usize {
        return @as(usize, tokens) * C.n_kv * kv_pager.headRecordBytesV(kv_mode, C.head_dim);
    }

    pub fn bytesForMode(max_ctx: u32, kv_mode: kv_pager.KvCacheMode) usize {
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const k_rec = kv_pager.headRecordBytesK(kv_mode, C.head_dim);
        const v_rec = kv_pager.headRecordBytesV(kv_mode, C.head_dim);
        var total: usize = n_pages * 4 + 256 + conv_bytes + 256;
        if (kv_pager.isHi2Kv(kv_mode)) total += rkvSideBytesTotal() + 256;
        for (C.kinds) |kd| {
            const lp = layerPages(max_ctx, kd);
            if (lp == 0) continue;
            const k_bytes = lp * page_size * @as(usize, C.n_kv) * k_rec;
            const v_bytes = lp * page_size * @as(usize, C.n_kv) * v_rec;
            total += k_bytes + 256 + v_bytes + 256;
        }
        return total;
    }

    pub fn bytes(max_ctx: u32) usize {
        return bytesForMode(max_ctx, .fp16);
    }

    pub fn initForMode(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, max_ctx: u32, kv_mode: kv_pager.KvCacheMode) !SeqState {
        var st: SeqState = undefined;
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const k_rec = kv_pager.headRecordBytesK(kv_mode, C.head_dim);
        const v_rec = kv_pager.headRecordBytesV(kv_mode, C.head_dim);
        const full_k_bytes = layerPages(max_ctx, .full_attn) * page_size * @as(usize, C.n_kv) * k_rec;
        const full_v_bytes = layerPages(max_ctx, .full_attn) * page_size * @as(usize, C.n_kv) * v_rec;
        const swa_k_bytes = layerPages(max_ctx, .sliding_attn) * page_size * @as(usize, C.n_kv) * k_rec;
        const swa_v_bytes = layerPages(max_ctx, .sliding_attn) * page_size * @as(usize, C.n_kv) * v_rec;
        st.swa_page_mask = if (n_pages > swa_ring_pages) @intCast(swa_ring_pages - 1) else 0;
        st.kv_mode = kv_mode;
        st.conv_all = try arena.alloc(conv_bytes, 256);
        const side_total = if (kv_pager.isHi2Kv(kv_mode)) rkvSideBytesTotal() else 0;
        st.rkv_side_all = if (side_total > 0) try arena.alloc(side_total, 256) else .{ .va = 0, .offset = 0, .size = 0 };
        var conv_off: usize = 0;
        var side_off: usize = 0;
        for (0..C.layers) |i| {
            st.k_cache[i] = 0;
            st.v_cache[i] = 0;
            st.conv[i] = .{ .va = 0, .offset = 0, .size = 0 };
            st.rkv_side[i] = .{ .va = 0, .offset = 0, .size = 0 };
            switch (C.kinds[i]) {
                .conv => {
                    st.conv[i] = .{ .va = st.conv_all.va + conv_off, .offset = st.conv_all.offset + conv_off, .size = conv_ring_bytes };
                    conv_off += conv_ring_bytes;
                },
                .full_attn => {
                    st.k_cache[i] = (try arena.alloc(full_k_bytes, 256)).va;
                    st.v_cache[i] = (try arena.alloc(full_v_bytes, 256)).va;
                    if (side_total > 0) {
                        const sb = rkvSideLayerBytes(.full_attn);
                        st.rkv_side[i] = .{ .va = st.rkv_side_all.va + side_off, .offset = st.rkv_side_all.offset + side_off, .size = sb };
                        side_off += sb;
                    }
                },
                .sliding_attn => {
                    st.k_cache[i] = (try arena.alloc(swa_k_bytes, 256)).va;
                    st.v_cache[i] = (try arena.alloc(swa_v_bytes, 256)).va;
                    if (side_total > 0) {
                        const sb = rkvSideLayerBytes(.sliding_attn);
                        st.rkv_side[i] = .{ .va = st.rkv_side_all.va + side_off, .offset = st.rkv_side_all.offset + side_off, .size = sb };
                        side_off += sb;
                    }
                },
            }
        }
        const bt = try allocator.alloc(i32, n_pages);
        defer allocator.free(bt);
        for (bt, 0..) |*v, i| v.* = @intCast(i);
        st.block_table = (try arena.allocUpload(device, std.mem.sliceAsBytes(bt), 256)).va;
        try st.reset(allocator, device, arena);
        return st;
    }

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, max_ctx: u32) !SeqState {
        return initForMode(allocator, device, arena, max_ctx, .fp16);
    }

    /// Start a new sequence: zero the conv rings and any HI2-KV side-slot tags (K/V need no clearing; they are written before being read).
    pub fn reset(self: *const SeqState, allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena) !void {
        try arena.zeroSlice(allocator, device, self.conv_all);
        if (self.rkv_side_all.size > 0) {
            try arena.zeroSlice(allocator, device, self.rkv_side_all);
        }
    }
};

/// A run of `rows` consecutive hidden-state rows belonging to one sequence, at positions start_pos...
pub const SeqRef = struct {
    st: *const SeqState,
    start_pos: u32,
    rows: u32,
    is_decode: bool = true,
    /// When false, short-conv layers read `conv_all` without mutating it (SoloSpec / speculative verify).
    update_conv_state: bool = true,
    steer_alpha: ?f32 = null,
    d1_mode: u32 = 0,
    d1_state_len: u32 = 0,
    d1_groups_va: u64 = 0,
};

pub fn glpHookTable() glp_runtime.GlpHookTable {
    return .{
        .model_name = "lfm3",
        .supported_hooks_mask = glp.HookPoint.residual_stream_post_layer.bit() |
            glp.HookPoint.attn_out_pre_residual.bit() |
            glp.HookPoint.ffn_out_pre_residual.bit(),
        .default_hook = .residual_stream_post_layer,
        .hidden_size = C.hidden,
        .hc_count = 1,
        .is_hc_model = false,
        .supports_companion_attn_writer = false,
        .suppresses_next_layer_norm_fuse = true,
    };
}

pub const Lfm3SteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    rt: glp_runtime.GlpRuntime,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        max_batch_tokens: u32,
    ) !Lfm3SteerRuntime {
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, C.layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = glpHookTable();
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            C.layers,
            steer_allow_hook_mismatch,
            filter_opt,
        ));
        var owned_by_rt = false;
        errdefer if (!owned_by_rt) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const cap_m: usize = @max(@as(usize, max_batch_tokens), 64);
        const host_tok_alphas = try allocator.alloc(f32, cap_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        const glp_k = try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir);
        const rt = try glp_runtime.GlpRuntime.init(allocator, device, dev_idx, glp_k, &plan, @intCast(cap_m));
        owned_by_rt = true;
        return .{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .rt = rt,
        };
    }

    pub fn deinit(self: *Lfm3SteerRuntime) void {
        self.rt.deinit();
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }
};

pub inline fn nowNs() u64 {
    return @intCast(util.common.nowNs());
}

const Lfm3GraphKey = struct {
    block_table: u64,
    conv_all_va: u64,
    h_va: u64,
    full_splits: u32,
    sliding_splits: u32,
    steer_enabled: bool = false,
    update_conv_state: bool = true,
};
const Lfm3GraphCache = aql_graph.AqlGraphCache(Lfm3GraphKey, 8, 512 * 1024);
const Lfm3SampleGraphKey = struct {
    rows_va: u64,
    n: u8,
    include_logits: bool,
    stoch_mask: u32,
};
const Lfm3SampleGraphCache = aql_graph.AqlGraphCache(Lfm3SampleGraphKey, 8, 64 * 1024);

pub const SpotlightCapture = struct {
    ctx_start: u32,
    ctx_len: u32,
    query_start: u32,
    query_end: u32,
    inv_q_total: f32,
    per_head: bool,
    lse_va: u64,
    out_scores_va: u64,
    layer_head_w_va: [C.layers]u64 = @splat(0),
    layer_head_inv_temp_va: [C.layers]u64 = @splat(0),
    layer_full_idx: [C.layers]u8 = @splat(0),
    layer_active: [C.layers]bool = @splat(false),
};

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Kernels,
    w: Weights,
    max_m: u32,
    max_batch: u32,
    attn_partial: u64,
    gemm_partial: u64,
    /// Per-sequence descriptors of the current decode batch (batched conv / QK / attention launches).
    desc_va: u64,
    /// Per-layer batched HI2-KV side-slot pointer table `[C.layers][HIX2_LFM3_MEGA_MAX_B]u64`.
    bat_side_va: u64 = 0,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    batched: bool,
    bat_conv: bool,
    bat_attn: bool,
    graph_cache: Lfm3GraphCache = .{},
    sample_graph_cache: Lfm3SampleGraphCache = .{},
    active_graph: ?*aql_graph.AqlGraph = null,
    enforce_zero_eager_decode: bool = false,
    steer: ?Lfm3SteerRuntime = null,
    active_steer_ctx: glp_runtime.GlpStepCtx = .{},
    spotlight: ?*const SpotlightCapture = null,
    batch_n: u32,
    batch_max_ctx: u32,
    is_rdna3: bool = false,
    mega_enabled: bool = false,
    mega_hi4_enabled: bool = false,
    mega_hi4_available: bool = false,
    mega_hi4_ctas: u32 = 0,
    mega_hi4_state_va: u64 = 0,
    mega_hi4_state_off: usize = 0,
    mega_hi4_state_cpu: abi.Hix2Lfm3Hi4MegaState = std.mem.zeroes(abi.Hix2Lfm3Hi4MegaState),
    mega_hi4_lm_i8_buf: ?hal.GpuBuf = null,
    mega_hi4_lm_sc_buf: ?hal.GpuBuf = null,
    lm_head_i8_active: bool = false,
    mega_ctas_b1: u32 = 0,
    mega_ctas_batch: u32 = 0,
    mega_state_b1_va: u64 = 0,
    mega_state_batch_va: u64 = 0,
    mega_bgen_slice: ?arena_mod.VramSlice = null,
    mega_hi4_bgen_slice: ?arena_mod.VramSlice = null,
    mega_io_buf: ?hal.GpuBuf = null,
    mega_step: u32 = 0,
    /// Optional SoloSpec staging base `[conv_layer_count][conv_spec_bcx_stride_rows][3*H]` f16.
    conv_spec_bcx_va: u64 = 0,
    conv_spec_bcx_stride_rows: u32 = 0,
    /// Host scratch for the env-gated A8 activation simulation (`HIX2_A8_SIM=1`).
    a8_scratch: []f16 = &.{},
    cached_desc_n: usize = 0,
    cached_desc_conv: [abi.HIX2_LFM3_MEGA_MAX_B]u64 = @splat(0),
    cached_desc_bt: [abi.HIX2_LFM3_MEGA_MAX_B]u64 = @splat(0),
    // activations
    n: u64,
    t1: u64,
    bcx: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    gate: u64,
    qo: u64,
    ao: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    ids: u64,
    buf: hal.GpuBuf,
    logits: u64,
    out_tok: u64,
    hi4_enabled: bool,
    hi4_aq: u64,
    hi4_sa: u64,
    hi4_zp: u64,
    hi4_esc_x: u64,
    hi2v7_enabled: bool,
    hi2v7_x_i8: u64,
    hi2v7_x_sc: u64,
    hi2v7_x_clean: u64,
    fitq2_enabled: bool,
    fitq2_x_i8: u64,
    fitq2_x_sc: u64,
    fitq2_x_sum: u64,
    /// Arena bytes `init` consumes for chunks of up to `max_m` tokens.
    pub fn bytes(max_m: u32, max_batch: u32) usize {
        const per_tok: usize = 2 * (C.hidden * 6 + 3 * C.hidden + 2 * C.n_kv * C.head_dim + C.n_q + 3 * C.inter) + 4;
        const mega_bytes: usize = gemm_partial_bytes +
            C.layers * @sizeOf(abi.Hix2Lfm3MegaLayerDesc) +
            C.layers * @sizeOf(abi.Hix2Lfm3Hi4LayerDesc) +
            2 * @sizeOf(abi.Hix2Lfm3MegaState) +
            @sizeOf(abi.Hix2Lfm3Hi4MegaState) +
            4096 +
            @as(usize, mega_max_ctas) * @max(@as(usize, 1), max_batch) * 8 +
            4096;
        return per_tok * max_m + megaAttnPartialBytes(max_batch) + @as(usize, @max(@as(u32, 1), max_batch)) * @sizeOf(abi.Hix2Lfm3SeqDesc) + C.layers * abi.HIX2_LFM3_MEGA_MAX_B * 8 + 256 + @as(usize, @max(@as(u32, 1), max_batch)) * C.vocab_size * 4 + 24 * 256 + mega_bytes + quantScratchBytes(max_m);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: Kernels,
        w: Weights,
        arena: *arena_mod.VramArena,
        max_m: u32,
        max_batch: u32,
    ) !Runner {
        if (w.has_fitq2 and !k.fitq2.loaded) return error.MissingKernelModule;
        const H: usize = C.hidden;
        const M: usize = max_m;
        var r: Runner = undefined;
        r.allocator = allocator;
        r.device = device;
        r.q = q;
        r.sig = sig;
        r.k = k;
        r.w = w;
        r.max_m = max_m;
        r.attn_partial = (try arena.alloc(megaAttnPartialBytes(max_batch), 256)).va;
        r.gemm_partial = (try arena.alloc(gemm_partial_bytes, 256)).va;
        r.desc_va = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * @sizeOf(abi.Hix2Lfm3SeqDesc), 256)).va;
        r.bat_side_va = (try arena.alloc(C.layers * abi.HIX2_LFM3_MEGA_MAX_B * 8, 256)).va;
        r.kv_mode = .fp16;
        r.batched = false;
        r.bat_conv = false;
        r.bat_attn = false;
        r.graph_cache = .{};
        r.sample_graph_cache = .{};
        r.active_graph = null;
        r.enforce_zero_eager_decode = false;
        r.steer = null;
        r.active_steer_ctx = .{};
        r.spotlight = null;
        r.batch_n = 0;
        r.batch_max_ctx = 0;
        r.is_rdna3 = false;
        r.mega_enabled = false;
        r.mega_hi4_enabled = false;
        r.mega_hi4_available = false;
        r.mega_hi4_ctas = 0;
        r.mega_hi4_state_va = 0;
        r.mega_hi4_state_off = 0;
        r.mega_hi4_state_cpu = std.mem.zeroes(abi.Hix2Lfm3Hi4MegaState);
        r.mega_hi4_lm_i8_buf = null;
        r.mega_hi4_lm_sc_buf = null;
        r.lm_head_i8_active = false;
        r.mega_ctas_b1 = 0;
        r.mega_ctas_batch = 0;
        r.mega_state_b1_va = 0;
        r.mega_state_batch_va = 0;
        r.mega_bgen_slice = null;
        r.mega_hi4_bgen_slice = null;
        r.mega_io_buf = null;
        r.mega_step = 0;
        r.conv_spec_bcx_va = 0;
        r.conv_spec_bcx_stride_rows = 0;
        r.a8_scratch = &.{};
        r.cached_desc_n = 0;
        r.cached_desc_conv = @splat(0);
        r.cached_desc_bt = @splat(0);
        r.n = (try arena.alloc(M * H * 2, 256)).va;
        r.t1 = (try arena.alloc(M * H * 2, 256)).va;
        r.bcx = (try arena.alloc(M * 3 * H * 2, 256)).va;
        r.qb = (try arena.alloc(M * H * 2, 256)).va;
        r.kb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.vb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.gate = (try arena.alloc(M * C.n_q * 2, 256)).va;
        r.qo = (try arena.alloc(M * H * 2, 256)).va;
        r.ao = (try arena.alloc(M * H * 2, 256)).va;
        // Allocate gate+up contiguously ([M, 2*inter] f16; inter*2 is 256-byte aligned)
        // so FITQ 2.0 `swiglu_quant_a8_blk128_dual` can consume strided projections with zero extra VRAM.
        const mgu = try arena.alloc(M * 2 * C.inter * 2, 256);
        r.ma = mgu.va;
        r.mb = mgu.va + M * C.inter * 2;
        r.ms = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.ids = (try arena.alloc(M * 4, 256)).va;
        r.buf = arena.buf;
        r.max_batch = max_batch;
        r.logits = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * C.vocab_size * 4, 256)).va;
        r.out_tok = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * 4 + 256, 256)).va;
        r.hi4_enabled = w.has_hi4;
        const q_base = (try arena.alloc(quantScratchBytes(max_m), 256)).va;
        const hi4_aq_sz = std.mem.alignForward(usize, M * (hi4_max_k / 8) * 4, 256);
        const hi4_sa_sz = std.mem.alignForward(usize, M * (hi4_max_k / hi4_max_group) * 4, 256);
        const hi4_zp_sz = std.mem.alignForward(usize, M * (hi4_max_k / hi4_max_group) * 4, 256);
        r.hi4_aq = q_base;
        r.hi4_sa = q_base + hi4_aq_sz;
        r.hi4_zp = r.hi4_sa + hi4_sa_sz;
        r.hi4_esc_x = r.hi4_zp + hi4_zp_sz;
        // HI2 v7, FITQ 2.0, and HI4 never execute concurrently in `proj()`, so reuse the reserved scratch budget.
        r.hi2v7_enabled = w.has_hi2v7;
        r.hi2v7_x_i8 = q_base;
        r.hi2v7_x_sc = q_base + std.mem.alignForward(usize, M * hi4_max_k, 256);
        r.hi2v7_x_clean = r.hi2v7_x_sc + std.mem.alignForward(usize, M * @sizeOf(f32), 256);
        const fitq2_k_blk: usize = (hi4_max_k + 127) / 128;
        const fitq2_i8_sz = std.mem.alignForward(usize, M * hi4_max_k, 256);
        const fitq2_sc_sz = std.mem.alignForward(usize, M * fitq2_k_blk * 4, 256);
        r.fitq2_enabled = w.has_fitq2;
        r.fitq2_x_i8 = q_base;
        r.fitq2_x_sc = q_base + fitq2_i8_sz;
        r.fitq2_x_sum = r.fitq2_x_sc + fitq2_sc_sz;

        if (!w.has_hi4 and !w.has_hi2v7 and !w.has_fitq2 and device.vtable.gpuInfo != null and max_batch <= abi.HIX2_LFM3_MEGA_MAX_B and
            k.decode_mega_b1 != null and k.decode_mega_b4 != null and k.decode_mega_batch != null and !a8SimEnabled())
        {
            const gpu = device.gpuInfo(q.dev_idx);
            r.is_rdna3 = hal.isRdna3PlusGfxTarget(gpu.gfx_target);
            const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
            const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
            const res_b1 = maxResidentCtasWithSgpr(gpu, 256, 0, k.decode_mega_b1.?);
            const res_b4 = maxResidentCtasWithSgpr(gpu, 256, 0, k.decode_mega_b4.?);
            const res_batch = maxResidentCtasWithSgpr(gpu, 256, 0, k.decode_mega_batch.?);
            var ctas_b1 = @min(@min(cu_count * 2, res_b1), mega_max_ctas);
            if (ctas_b1 >= 4) ctas_b1 = (ctas_b1 / 4) * 4;
            const ctas_batch = @min(@min(cu_count * 2, @min(res_b4, res_batch)), mega_max_ctas);
            if (ctas_b1 >= cu_count and ctas_batch >= cu_count) {
                var m_layers: [C.layers]abi.Hix2Lfm3MegaLayerDesc = undefined;
                for (0..C.layers) |li| {
                    const lw = w.layers[li];
                    const kd = C.kinds[li];
                    m_layers[li] = .{
                        .op_norm = lw.op_norm,
                        .post_op_norm = lw.post_op_norm,
                        .ffn_norm = lw.ffn_norm,
                        .post_ffn_norm = lw.post_ffn_norm,
                        .w1 = lw.w1.f16,
                        .w3 = lw.w3.f16,
                        .w2 = lw.w2.f16,
                        .in_proj = lw.in_proj.f16,
                        .conv_w = lw.conv_w,
                        .out_proj = lw.out_proj.f16,
                        .q_proj = lw.q_proj.f16,
                        .k_proj = lw.k_proj.f16,
                        .v_proj = lw.v_proj.f16,
                        .o_proj = lw.o_proj.f16,
                        .gate_proj = lw.gate_proj.f16,
                        .q_norm = lw.q_norm,
                        .k_norm = lw.k_norm,
                        .kind = switch (kd) {
                            .conv => 0,
                            .full_attn => 1,
                            .sliding_attn => 2,
                        },
                        .window = if (kd == .sliding_attn) C.sliding_window else 0,
                        .rope_angles = if (kd == .sliding_attn) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (kd == .sliding_attn) C.sliding_theta else C.full_theta,
                    };
                }
                const layers_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&m_layers), 256);
                const bctr_sl = try arena.alloc(2 * abi.HIX2_MEGA_SYNC_BYTES, 256);
                const bgen_sl = try arena.alloc(2 * abi.HIX2_MEGA_SYNC_BYTES, 256);
                try arena.zeroSlice(allocator, device, bctr_sl);
                try arena.zeroSlice(allocator, device, bgen_sl);
                const max_ctas_used = @max(ctas_b1, ctas_batch);
                const aval_sl = try arena.alloc(@as(usize, max_ctas_used) * @max(@as(usize, 1), max_batch) * 4, 256);
                const aidx_sl = try arena.alloc(@as(usize, max_ctas_used) * @max(@as(usize, 1), max_batch) * 4, 256);
                const io_buf = try device.allocMem(q.dev_idx, 4096, .host_pinned);
                errdefer device.freeMem(io_buf);

                const makeState = struct {
                    fn f(
                        rw: Weights,
                        rn: Runner,
                        layers_va: u64,
                        aval_va: u64,
                        aidx_va: u64,
                        out_tok_va: u64,
                        bctr_va: u64,
                        bgen_va: u64,
                        ctas: u32,
                        max_sp: u32,
                    ) abi.Hix2Lfm3MegaState {
                        return .{
                            .layers_va = layers_va,
                            .embed_va = rw.embed.va,
                            .embed_norm_va = rw.embed_norm,
                            .n_va = rn.n,
                            .t1_va = rn.t1,
                            .bcx_va = rn.bcx,
                            .qb_va = rn.qb,
                            .kb_va = rn.kb,
                            .vb_va = rn.vb,
                            .gate_va = rn.gate,
                            .qo_va = rn.qo,
                            .ao_va = rn.ao,
                            .ms_va = rn.ms,
                            .attn_partial_va = rn.attn_partial,
                            .argmax_val_va = aval_va,
                            .argmax_idx_va = aidx_va,
                            .logits_va = rn.logits,
                            .out_tok_va = out_tok_va,
                            .barrier_ctr_va = bctr_va,
                            .barrier_gen_va = bgen_va,
                            .mega_ctas = ctas,
                            .hidden = C.hidden,
                            .inter = C.inter,
                            .vocab_size = C.vocab_size,
                            .n_q = C.n_q,
                            .n_kv = C.n_kv,
                            .head_dim = C.head_dim,
                            .conv_k = C.conv_k,
                            .page_size = page_size,
                            .max_attn_splits = max_sp,
                            .eps = C.eps,
                            .pad = @intCast(SeqState.swa_ring_pages - 1),
                        };
                    }
                }.f;

                const st_b1 = makeState(w, r, layers_sl.va, aval_sl.va, aidx_sl.va, io_buf.va, bctr_sl.va, bgen_sl.va, ctas_b1, 96);
                const st_batch = makeState(w, r, layers_sl.va, aval_sl.va, aidx_sl.va, io_buf.va, bctr_sl.va, bgen_sl.va, ctas_batch, 48);
                r.mega_state_b1_va = (try arena.allocUpload(device, std.mem.asBytes(&st_b1), 256)).va;
                r.mega_state_batch_va = (try arena.allocUpload(device, std.mem.asBytes(&st_batch), 256)).va;
                r.mega_bgen_slice = bgen_sl;
                r.mega_io_buf = io_buf;
                r.mega_ctas_b1 = ctas_b1;
                r.mega_ctas_batch = ctas_batch;
                r.mega_enabled = true;
            }
        }
        if (w.has_hi4 and !w.has_hi2v7 and !w.has_fitq2 and device.vtable.gpuInfo != null and
            k.decode_mega_b1_hi4v2 != null and !a8SimEnabled())
        {
            const gpu = device.gpuInfo(q.dev_idx);
            r.is_rdna3 = hal.isRdna3PlusGfxTarget(gpu.gfx_target);
            const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
            const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
            const res_b1 = maxResidentCtasWithSgpr(gpu, 256, 0, k.decode_mega_b1_hi4v2.?);
            var ctas_b1 = @min(@min(cu_count * 2, res_b1), mega_max_ctas);
            if (ctas_b1 >= 4) ctas_b1 = (ctas_b1 / 4) * 4;
            const projEligible = struct {
                fn f(m: Mat) bool {
                    const hm = m.hi4 orelse return false;
                    return (hm.group == 32 or hm.group == 128) and
                        (hm.had_block == 32 or hm.had_block == 64 or hm.had_block == 128) and
                        hm.n_esc_cols <= hi4_dequant.max_esc_cols;
                }
            }.f;
            var all_ok = (ctas_b1 >= cu_count);
            for (0..C.layers) |li| {
                const lw = w.layers[li];
                if (!projEligible(lw.w1) or !projEligible(lw.w3) or !projEligible(lw.w2)) all_ok = false;
                switch (C.kinds[li]) {
                    .conv => {
                        if (!projEligible(lw.in_proj) or !projEligible(lw.out_proj)) all_ok = false;
                    },
                    .full_attn, .sliding_attn => {
                        if (!projEligible(lw.q_proj) or !projEligible(lw.k_proj) or
                            !projEligible(lw.v_proj) or !projEligible(lw.o_proj) or lw.gate_proj.f16 == 0)
                            all_ok = false;
                    },
                }
            }
            if (all_ok) {
                const packProj = struct {
                    fn f(m: Mat) abi.Hix2Lfm3Hi4ProjDesc {
                        const hm = m.hi4 orelse return std.mem.zeroes(abi.Hix2Lfm3Hi4ProjDesc);
                        const flags: u32 = abi.HIX2_LFM3_HI4_PROJ_IS_HI4 |
                            abi.HIX2_LFM3_HI4_PROJ_MIDRISE16 |
                            (if (hm.use_asym_zp) abi.HIX2_LFM3_HI4_PROJ_ASYM_ZP else 0);
                        return .{
                            .wq = hm.wq,
                            .s1 = hm.s1,
                            .s2 = hm.s2,
                            .sumq = if (hm.use_asym_zp) hm.sumq else 0,
                            .signs = hm.signs,
                            .esc_cols = if (hm.n_esc_cols != 0) hm.esc_cols else 0,
                            .esc_cw8 = if (hm.n_esc_cols != 0) hm.esc_col_w8 else 0,
                            .esc_cs = if (hm.n_esc_cols != 0) hm.esc_scale else 0,
                            .group = hm.group,
                            .had_block = hm.had_block,
                            .k_out = hm.n_esc_cols,
                            .flags = flags,
                        };
                    }
                }.f;
                var h_layers: [C.layers]abi.Hix2Lfm3Hi4LayerDesc = undefined;
                for (0..C.layers) |li| {
                    const lw = w.layers[li];
                    const kd = C.kinds[li];
                    h_layers[li] = .{
                        .op_norm = lw.op_norm,
                        .post_op_norm = lw.post_op_norm,
                        .ffn_norm = lw.ffn_norm,
                        .post_ffn_norm = lw.post_ffn_norm,
                        .conv_w = lw.conv_w,
                        .gate_proj = lw.gate_proj.f16,
                        .q_norm = lw.q_norm,
                        .k_norm = lw.k_norm,
                        .in_proj = packProj(lw.in_proj),
                        .out_proj = packProj(lw.out_proj),
                        .q_proj = packProj(lw.q_proj),
                        .k_proj = packProj(lw.k_proj),
                        .v_proj = packProj(lw.v_proj),
                        .o_proj = packProj(lw.o_proj),
                        .w1 = packProj(lw.w1),
                        .w3 = packProj(lw.w3),
                        .w2 = packProj(lw.w2),
                        .kind = switch (kd) {
                            .conv => 0,
                            .full_attn => 1,
                            .sliding_attn => 2,
                        },
                        .window = if (kd == .sliding_attn) C.sliding_window else 0,
                        .rope_angles = if (kd == .sliding_attn) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (kd == .sliding_attn) C.sliding_theta else C.full_theta,
                    };
                }
                const layers_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&h_layers), 256);
                const bctr_sl = try arena.alloc(2 * abi.HIX2_MEGA_SYNC_BYTES, 256);
                const bgen_sl = try arena.alloc(2 * abi.HIX2_MEGA_SYNC_BYTES, 256);
                try arena.zeroSlice(allocator, device, bctr_sl);
                try arena.zeroSlice(allocator, device, bgen_sl);
                const aval_sl = try arena.alloc(@as(usize, ctas_b1) * @max(@as(usize, 1), max_batch) * 4, 256);
                const aidx_sl = try arena.alloc(@as(usize, ctas_b1) * @max(@as(usize, 1), max_batch) * 4, 256);
                const io_buf = try device.allocMem(q.dev_idx, 4096, .host_pinned);
                errdefer device.freeMem(io_buf);
                const st_hi4 = abi.Hix2Lfm3Hi4MegaState{
                    .layers_va = layers_sl.va,
                    .embed_va = w.embed.va,
                    .embed_norm_va = w.embed_norm,
                    .lm_head_i8_va = 0,
                    .lm_head_i8_sc_va = 0,
                    .n_va = r.n,
                    .t1_va = r.t1,
                    .bcx_va = r.bcx,
                    .qb_va = r.qb,
                    .kb_va = r.kb,
                    .vb_va = r.vb,
                    .gate_va = r.gate,
                    .qo_va = r.qo,
                    .ao_va = r.ao,
                    .ma_va = r.ma,
                    .ms_va = r.ms,
                    .attn_partial_va = r.attn_partial,
                    .argmax_val_va = aval_sl.va,
                    .argmax_idx_va = aidx_sl.va,
                    .logits_va = r.logits,
                    .out_tok_va = io_buf.va,
                    .barrier_ctr_va = bctr_sl.va,
                    .barrier_gen_va = bgen_sl.va,
                    .mega_ctas = ctas_b1,
                    .hidden = C.hidden,
                    .inter = C.inter,
                    .vocab_size = C.vocab_size,
                    .n_q = C.n_q,
                    .n_kv = C.n_kv,
                    .head_dim = C.head_dim,
                    .conv_k = C.conv_k,
                    .page_size = page_size,
                    .max_attn_splits = 96,
                    .eps = C.eps,
                    .pad = @intCast(SeqState.swa_ring_pages - 1),
                };
                const st_sl = try arena.allocUpload(device, std.mem.asBytes(&st_hi4), 256);
                r.mega_hi4_state_va = st_sl.va;
                r.mega_hi4_state_off = @intCast(st_sl.va - arena.buf.va);
                r.mega_hi4_state_cpu = st_hi4;
                r.mega_hi4_bgen_slice = bgen_sl;
                r.mega_io_buf = io_buf;
                r.mega_hi4_ctas = ctas_b1;
                r.mega_hi4_available = true;
                r.mega_hi4_enabled = true;
            }
        }
        return r;
    }

    pub fn deinit(self: *Runner) void {
        const drained = if (self.sync()) |_| true else |_| false;
        if (self.a8_scratch.len > 0) {
            self.allocator.free(self.a8_scratch);
            self.a8_scratch = &.{};
        }
        if (drained) {
            if (self.steer) |*st| {
                st.deinit();
                self.steer = null;
            }
            if (self.mega_hi4_lm_i8_buf) |b| {
                self.device.freeMem(b);
                self.mega_hi4_lm_i8_buf = null;
            }
            if (self.mega_hi4_lm_sc_buf) |b| {
                self.device.freeMem(b);
                self.mega_hi4_lm_sc_buf = null;
            }
            if (self.mega_io_buf) |b| {
                self.device.freeMem(b);
                self.mega_io_buf = null;
            }
            self.graph_cache.deinit();
            self.sample_graph_cache.deinit();
        }
    }

    pub fn sync(self: *Runner) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn submit(self: *Runner, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, k, grid, block, 0, std.mem.asBytes(args), null, lfm3_pipe);
    }

    const Proj = struct { w: Mat, out: u64, n: u32 };

    /// Env-gated A8 activation simulation: round-trip `x` [m, k_cols] f16 through per-token
    /// symmetric int8 quantization in place so the existing matmul consumes dequantized values.
    fn a8SimAct(self: *Runner, x: u64, m: u32, k_cols: u32) !void {
        const elems: usize = @as(usize, m) * @as(usize, k_cols);
        if (elems == 0) return;
        if (x < self.buf.va) return error.InvalidActivation;
        const off_u64 = x - self.buf.va;
        const bytes_u64: u64 = @as(u64, @intCast(elems)) * 2;
        if (off_u64 > self.buf.size or bytes_u64 > self.buf.size - off_u64) return error.InvalidActivation;
        const off: usize = @intCast(off_u64);
        if (self.a8_scratch.len < elems) {
            const fresh = try self.allocator.alloc(f16, elems);
            if (self.a8_scratch.len > 0) self.allocator.free(self.a8_scratch);
            self.a8_scratch = fresh;
        }
        const host = self.a8_scratch[0..elems];
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(host), self.buf, off);
        a8_sim.quantizeDequantizeInPlace(f16, host, @as(usize, m), @as(usize, k_cols));
        try self.device.copyH2D(self.buf, off, std.mem.sliceAsBytes(host));
    }

    /// out_i = x * w_i^T for every projection sharing the input `x` [m, k_cols] (f16 out):
    /// partitions mixed FITQ 2.0 / HI2 v7 / HI4 / f16 projection groups so each representation runs
    /// through its matching path while preserving FWHT sharing among compatible projections.
    fn proj(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        if (ps.len == 0) return;
        if (a8SimEnabled()) try self.a8SimAct(x, m, k_cols);
        const max_segs: usize = @max(@as(usize, abi.HIX2_BATCHED_DENSE_MAX_SEGS), @as(usize, abi.HIX2_PREFILL_MAX_GEMM_SEG));
        if (ps.len > max_segs) return error.TooManyProjections;
        var fitq2_ps: [max_segs]Proj = undefined;
        var hi2v7_ps: [max_segs]Proj = undefined;
        var hi4_ps: [max_segs]Proj = undefined;
        var f16_ps: [max_segs]Proj = undefined;
        const parts = partitionProjs(ps, &fitq2_ps, &hi2v7_ps, &hi4_ps, &f16_ps);
        if (parts.n_fitq2 > 0) try self.projFitq2(x, m, k_cols, fitq2_ps[0..parts.n_fitq2]);
        if (parts.n_hi2v7 > 0) try self.projHi2V7(x, m, k_cols, hi2v7_ps[0..parts.n_hi2v7]);
        if (parts.n_hi4 > 0) try self.projHi4(x, m, k_cols, hi4_ps[0..parts.n_hi4]);
        if (parts.n_f16 > 0) try self.projF16(x, m, k_cols, f16_ps[0..parts.n_f16]);
    }

    const ProjCounts = struct {
        n_fitq2: usize = 0,
        n_hi2v7: usize = 0,
        n_hi4: usize = 0,
        n_f16: usize = 0,
    };

    fn partitionProjs(ps: []const Proj, fitq2_out: []Proj, hi2v7_out: []Proj, hi4_out: []Proj, f16_out: []Proj) ProjCounts {
        var c: ProjCounts = .{};
        for (ps) |p| {
            if (p.w.fitq2 != null) {
                fitq2_out[c.n_fitq2] = p;
                c.n_fitq2 += 1;
            } else if (p.w.hi2v7 != null) {
                hi2v7_out[c.n_hi2v7] = p;
                c.n_hi2v7 += 1;
            } else if (p.w.hi4 != null) {
                hi4_out[c.n_hi4] = p;
                c.n_hi4 += 1;
            } else {
                f16_out[c.n_f16] = p;
                c.n_f16 += 1;
            }
        }
        return c;
    }

    pub const fitqBpwX16 = fitq_loader_common.fitqBpwX16;

    pub fn fitq2SupportsBm64Bn128(code: u32) bool {
        if (code >= abi.HIX2_FITQ_CODE_FQ2P5 and code <= abi.HIX2_FITQ_CODE_V2_PLAIN8) return true;
        if (code < 32) {
            const bit = @as(u32, 1) << @intCast(code);
            return ((fitq_loader_common.FITQ2_V4_LO_CODE_MASK | fitq_loader_common.FITQ2_V4_HI_CODE_MASK) & bit) != 0;
        }
        return false;
    }

    pub fn canShareFitq2ActQuant(a: FitqMat, b: FitqMat) bool {
        return a.isFitq2() == b.isFitq2() and
            a.desc.k_cols == b.desc.k_cols and
            a.desc.rot_in == b.desc.rot_in and
            a.desc.sign_in_va == b.desc.sign_in_va;
    }

    pub fn canFuseFitq2SwigluDual(w1: Mat, w3: Mat, w2: Mat, inter_size: u32) bool {
        const g = w1.fitq2 orelse return false;
        const u = w3.fitq2 orelse return false;
        const d = w2.fitq2 orelse return false;
        return g.isFitq2() and u.isFitq2() and d.isFitq2() and
            canShareFitq2ActQuant(g, u) and
            g.desc.r_total == inter_size and
            u.desc.r_total == inter_size and
            d.desc.k_cols == inter_size and
            g.desc.rot_out <= 128 and
            u.desc.rot_out <= 128 and
            d.desc.rot_in <= fitq_loader_common.v2_codec_opts.max_rot_in and
            (inter_size & 127) == 0;
    }

    pub const Fitq2DispatchRoute = enum {
        gemv_sk4,
        gemv,
        gemv_m4,
        gemv_m4_sk4,
        gemv_m4_sk8,
        gemv_m8,
        gemm_bm16,
        gemm_bm32,
        gemm_bm64,
        gemm_bm64_bn128,
    };

    pub fn chooseFitq2Bm16SplitK(
        m_tokens: u32,
        r_total: u32,
        k_cols: u32,
        cu_count: u32,
        max_partial_elems: usize,
    ) u32 {
        return chooseFitq2Bm16SplitKForArch(m_tokens, r_total, k_cols, cu_count, max_partial_elems, false);
    }

    pub fn chooseFitq2Bm16SplitKForArch(
        m_tokens: u32,
        r_total: u32,
        k_cols: u32,
        cu_count: u32,
        max_partial_elems: usize,
        allow_bm16_sk16: bool,
    ) u32 {
        const blk_k: u32 = abi.HIX2_FITQ_A8_BLOCK_SIZE;
        const n_kb: u32 = k_cols / blk_k;
        if (n_kb < 4 or k_cols < 512) return 1;
        const gx: u32 = (m_tokens + 15) / 16;
        const gy: u32 = (r_total + 127) / 128;
        const ctas: u32 = gx * gy;
        const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
        if (ctas == 0 or ctas >= eff_cu) return 1;
        const target_ctas: u32 = if (allow_bm16_sk16 and m_tokens <= 4) eff_cu * 8 else eff_cu * 2;
        const sk_cap: u32 = if (allow_bm16_sk16 and m_tokens <= 4) 16 else 8;
        var max_sk: u32 = 1;
        while (max_sk * 2 <= sk_cap and ctas * max_sk * 2 <= target_ctas) {
            max_sk *= 2;
        }
        var sk: u32 = max_sk;
        while (sk > 1) : (sk /= 2) {
            const min_kb: u32 = if (allow_bm16_sk16 and m_tokens <= 4) sk else sk * 2;
            if (n_kb >= min_kb and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
                return sk;
            }
        }
        return 1;
    }

    pub fn selectFitq2DispatchRoute(fm: FitqMat, m_tokens: u32, cu_count: u32, has_m4_m8: bool, has_bm64_bn128: bool) Fitq2DispatchRoute {
        return selectFitq2DispatchRouteEx(fm, m_tokens, cu_count, has_m4_m8, false, has_bm64_bn128, false);
    }

    pub fn selectFitq2DispatchRouteEx(
        fm: FitqMat,
        m_tokens: u32,
        cu_count: u32,
        has_m4_m8: bool,
        has_m4_sk4: bool,
        has_bm64_bn128: bool,
        is_metal: bool,
    ) Fitq2DispatchRoute {
        return selectFitq2DispatchRouteForArch(fm, m_tokens, cu_count, has_m4_m8, has_m4_sk4, has_bm64_bn128, is_metal, false);
    }

    pub fn selectFitq2DispatchRouteForArch(
        fm: FitqMat,
        m_tokens: u32,
        cu_count: u32,
        has_m4_m8: bool,
        has_m4_sk4: bool,
        has_bm64_bn128: bool,
        is_metal: bool,
        allow_bm16_sk16: bool,
    ) Fitq2DispatchRoute {
        const fd = fm.desc;
        const g_r = (fd.r_total + 63) / 64;
        if (allow_bm16_sk16) {
            if (!is_metal and m_tokens >= 2 and m_tokens <= 4 and
                fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and g_r >= 32 and g_r <= 64 and
                (g_r < 64 or fd.code == abi.HIX2_FITQ_CODE_FQ5 or fd.code == abi.HIX2_FITQ_CODE_FQ5P5 or (fd.code == abi.HIX2_FITQ_CODE_FQ6 and m_tokens >= 3) or m_tokens == 4))
            {
                return .gemm_bm16;
            }
            if (!is_metal and m_tokens >= 2 and m_tokens <= 4 and has_m4_sk4 and fd.k_cols >= 512 and g_r >= 64) {
                return .gemv_m4_sk4;
            }
        } else {
            if (!is_metal and m_tokens >= 2 and m_tokens <= 4 and has_m4_sk4 and fd.k_cols >= 512 and g_r >= 64) {
                return .gemv_m4_sk4;
            }
            if (!is_metal and (m_tokens == 3 or m_tokens == 4) and
                fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and g_r >= 32 and g_r < 64)
            {
                return .gemm_bm16;
            }
        }
        const use_v2_multi = has_m4_m8 and cu_count > 0 and m_tokens > 1 and m_tokens <= 8 and (g_r >= cu_count * 4);
        if (m_tokens <= 4 or use_v2_multi) {
            if (use_v2_multi) return if (m_tokens <= 4) .gemv_m4 else .gemv_m8;
            const use_sk4 = (fd.r_total <= 32768 and (fd.r_total % 64) == 0);
            return if (use_sk4) .gemv_sk4 else .gemv;
        }
        if (m_tokens <= 16) return .gemm_bm16;
        if (m_tokens <= 32) return .gemm_bm32;
        if (has_bm64_bn128 and fitq2SupportsBm64Bn128(fd.code) and fd.r_total >= 128 and (fd.r_total & 127) == 0) {
            return .gemm_bm64_bn128;
        }
        return .gemm_bm64;
    }

    fn launchFitq2Quant(self: *Runner, x_va: u64, m_tokens: u32, k_cols: u32, fm: FitqMat) !void {
        if (!self.k.fitq2.loaded) return error.MissingKernelModule;
        if (!fm.isFitq2()) return error.UnsupportedFitqVersion;
        if (fm.desc.k_cols != k_cols) return error.InvalidFitqShape;
        const is_metal = (self.device.gfxTarget(self.q.dev_idx) == hal.METAL_GFX_TARGET);
        const qa = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_va,
            .sign_in_va = fm.desc.sign_in_va,
            .out_i8_va = self.fitq2_x_i8,
            .out_sc_va = self.fitq2_x_sc,
            .out_sum_va = self.fitq2_x_sum,
            .n_rows = m_tokens,
            .k_cols = fm.desc.k_cols,
            .rot_in = fm.desc.rot_in,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        };
        const lds_bytes: u32 = if (is_metal) 0 else fitq_loader_common.quantDynLdsBytes(fm.desc.rot_in);
        try self.device.submitKernelEx(self.q, self.k.fitq2.quant_a8_blk128, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, lds_bytes, std.mem.asBytes(&qa), null, lfm3_pipe);
    }

    fn launchFitq2MatPreQuanted(
        self: *Runner,
        fm: FitqMat,
        out_va: u64,
        m_tokens: u32,
        out_f32: bool,
        out_stride_override: u32,
        skip_unrot: bool,
    ) !void {
        if (!self.k.fitq2.loaded) return error.MissingKernelModule;
        if (!fm.isFitq2()) return error.UnsupportedFitqVersion;
        const fd = fm.desc;
        const g_r = (fd.r_total + 63) / 64;
        const out_stride: u32 = if (out_stride_override != 0) out_stride_override else fd.r_total;
        const dev_idx = self.q.dev_idx;
        const gfx_tgt = self.device.gfxTarget(dev_idx);
        const is_metal = (gfx_tgt == hal.METAL_GFX_TARGET);
        const arch = arch_spec.specForGfxTarget(gfx_tgt);
        const cu_count = prefill_heuristics.cuCount(self.device, dev_idx);
        const fk = self.k.fitq2.forCode(fd.code);
        const multi_fk = self.k.fitq2.forCodeM4Sk4(fd.code);
        const sk8_fk = self.k.fitq2.forCodeM4Sk8(fd.code);
        const bn_fk = self.k.fitq2.forCodeBm64Bn128(fd.code);
        const is_rdna1 = !is_metal and arch.family == .rdna1;
        const use_m4_sk8 = is_rdna1 and m_tokens >= 2 and m_tokens <= 4 and
            sk8_fk.has_m4_sk8 and fd.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd.k_cols >= 512 and
            (fd.r_total % 32) == 0 and g_r >= 8 and g_r <= 128 and (g_r >= 16 or m_tokens >= 3) and
            !(fd.code == abi.HIX2_FITQ_CODE_FQ3P5 and g_r == 32 and m_tokens == 4);
        const route: Fitq2DispatchRoute = if (use_m4_sk8)
            .gemv_m4_sk8
        else
            selectFitq2DispatchRouteForArch(fm, m_tokens, cu_count, fk.has_m4_m8, multi_fk.has_m4_sk4, bn_fk.has_bm64_bn128, is_metal, is_rdna1);
        var fused_unrot = false;

        switch (route) {
            .gemv_sk4, .gemv, .gemv_m4, .gemv_m4_sk4, .gemv_m4_sk8, .gemv_m8 => {
                const use_v2_multi = (route == .gemv_m4 or route == .gemv_m4_sk4 or route == .gemv_m4_sk8 or route == .gemv_m8);
                const use_sk4 = (route == .gemv_sk4 or route == .gemv_m4_sk4 or route == .gemv_m4_sk8);
                const bpw_x16 = fitqBpwX16(true, fd.code);
                const eff_tile_bm: u32 = if (route == .gemv_m8) 8 else 4;
                const use_slc: u32 = if (route == .gemv_m4_sk8 or route == .gemv_m4_sk4 or is_metal or arch.l3_infinity_cache_mb == 0)
                    0
                else if (arch_spec.useSlcForMatrix(arch, m_tokens, eff_tile_bm, fd.r_total, fd.k_cols, bpw_x16, m_tokens > 1))
                    1
                else
                    0;
                const dv = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = self.fitq2_x_i8,
                    .x_sc_va = self.fitq2_x_sc,
                    .x_sum_va = self.fitq2_x_sum,
                    .desc_va = fm.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = @intFromBool(out_f32),
                    .use_slc = use_slc,
                };
                const dv_kern = switch (route) {
                    .gemv_m4_sk8 => sk8_fk.gemv_a8_m4_cta_sk8,
                    .gemv_m4_sk4 => multi_fk.gemv_a8_m4_cta_sk4,
                    .gemv_m4 => fk.gemv_a8_m4,
                    .gemv_m8 => fk.gemv_a8_m8,
                    .gemv_sk4 => fk.gemv_a8_cta_sk4,
                    .gemv => fk.gemv_a8,
                    else => unreachable,
                };
                const dv_gx: u32 = if (route == .gemv_m4_sk8) (fd.r_total + 31) / 32 else g_r;
                const dv_gy: u32 = if (use_v2_multi) 1 else m_tokens;
                try self.submit(dv_kern, .{ dv_gx, dv_gy, 1 }, .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 }, &dv);
            },
            .gemm_bm16, .gemm_bm32, .gemm_bm64, .gemm_bm64_bn128 => {
                var did_twopass = false;
                if (self.k.fitq2.has_metal_nax_twopass and m_tokens >= fitq2_twopass.METAL_NAX_MIN_M) {
                    if (self.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                        if (fitq2_twopass.planMetalTwoPass(.{
                            .min_m = fitq2_twopass.METAL_NAX_MIN_M,
                            .min_code = abi.HIX2_FITQ_CODE_FQ0P5,
                            .m_tokens = m_tokens,
                            .r_total = fd.r_total,
                            .k_total = fd.k_cols,
                            .out_stride = out_stride,
                            .code = fd.code,
                            .rot_out = fd.rot_out,
                            .apply_unrot = !skip_unrot and fd.rot_out > 1,
                            .unit_bits = fd.pad[0],
                            .eff_scale_va = fd.eff_scale_va,
                            .out_signs_va = fd.out_signs_va,
                            .scratch_bytes = gemm_partial_bytes,
                        })) |tp| {
                            const da = abi.Hix2Fitq2DecodeToI8Args{
                                .desc_va = fm.desc_va,
                                .out_i8_va = self.gemm_partial,
                                .r0 = 0,
                                .ns = tp.r_total,
                                .n_kt = tp.n_kt,
                                ._pad = 0,
                            };
                            try self.submit(dec_kern, .{ fitq2_twopass.metalDecodeGridX(tp.n_kt), fitq2_twopass.metalDecodeGridY(tp.r_total), 1 }, .{ 128, 1, 1 }, &da);
                            const use_bm64 = fitq2_twopass.metalUseBm64(m_tokens);
                            const use_bm64_nounrot = use_bm64 and self.k.fitq2.pf_nax_i8_bm64_bn128_nounrot != null;
                            const p2_k = if (use_bm64_nounrot)
                                self.k.fitq2.pf_nax_i8_bm64_bn128_nounrot.?
                            else if (use_bm64)
                                self.k.fitq2.pf_nax_i8_bm64_bn128
                            else if (tp.fuse_unrot)
                                self.k.fitq2.pf_nax_i8_bm32_bn128_unrot
                            else
                                self.k.fitq2.pf_nax_i8_bm32_bn128;
                            const p2_nt: u32 = if (use_bm64) 256 else 128;
                            const fuse_p2_unrot = if (use_bm64_nounrot) false else tp.fuse_unrot;
                            const mm2 = abi.Hix2FitqGemmA8Args{
                                .x_i8_va = self.fitq2_x_i8,
                                .x_sc_va = self.fitq2_x_sc,
                                .x_sum_va = self.fitq2_x_sum,
                                .sorted_ids_va = self.gemm_partial,
                                .cta_info_va = 0,
                                .num_ctas_va = 0,
                                .descs_va = fm.desc_va,
                                .out_va = out_va,
                                .pairs = m_tokens,
                                .x_src_div = 1,
                                .out_stride = out_stride,
                                .expert_mod = 1,
                                .out_f32 = @intFromBool(out_f32),
                                .split_k = if (fuse_p2_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                            };
                            try self.submit(p2_k, .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(tp.r_total), 1 }, .{ p2_nt, 1, 1 }, &mm2);
                            fused_unrot = fuse_p2_unrot;
                            did_twopass = true;
                        }
                    }
                }
                if (!did_twopass and (route == .gemm_bm64 or route == .gemm_bm64_bn128) and self.k.fitq2.has_twopass) {
                    if (self.k.fitq2.forCodeDecodeToI8(fd.code)) |dec_kern| {
                        if (fitq2_twopass.planTwoPass(.{
                            .min_m = fitq2_twopass.DEFAULT_MIN_M,
                            .min_code = fitq2_twopass.minCodeForArch(arch.has_wmma_i8),
                            .m_tokens = m_tokens,
                            .r_total = fd.r_total,
                            .k_total = fd.k_cols,
                            .out_stride = out_stride,
                            .code = fd.code,
                            .rot_out = fd.rot_out,
                            .apply_unrot = !skip_unrot and fd.rot_out > 1,
                            .unit_bits = fd.pad[0],
                            .eff_scale_va = fd.eff_scale_va,
                            .out_signs_va = fd.out_signs_va,
                            .scratch_bytes = gemm_partial_bytes,
                        })) |tp| {
                            var r0: u32 = 0;
                            while (r0 < tp.r_total) : (r0 += tp.n_chunk) {
                                const ns = fitq2_twopass.chunkRowCount(tp, r0);
                                const sk = tp.split_k;
                                const fuse_u = tp.canFuseUnrot();
                                const da = abi.Hix2Fitq2DecodeToI8Args{
                                    .desc_va = fm.desc_va,
                                    .out_i8_va = self.gemm_partial,
                                    .r0 = r0,
                                    .ns = ns,
                                    .n_kt = tp.n_kt,
                                    ._pad = 0,
                                };
                                try self.submit(dec_kern, .{ fitq2_twopass.decodeGridX(ns, tp.n_kt), 1, 1 }, .{ 256, 1, 1 }, &da);
                                const mm2 = abi.Hix2Fitq2I8GemmA8Args{
                                    .x_i8_va = self.fitq2_x_i8,
                                    .x_sc_va = self.fitq2_x_sc,
                                    .x_sum_va = self.fitq2_x_sum,
                                    .w_i8_va = self.gemm_partial,
                                    .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                    .out_signs_va = if (fuse_u) fitq2_twopass.outSignsVa(fd.out_signs_va, r0) else 0,
                                    .out_va = if (sk > 1) self.gemm_partial + tp.partial_off_bytes else fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                    .M = m_tokens,
                                    .ns = ns,
                                    .K = tp.k_total,
                                    .out_stride = if (sk > 1) ns else out_stride,
                                    .shift_c = tp.shift_c,
                                    .unit = tp.unit,
                                    .flags = (if (out_f32) abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 else 0) |
                                        (if (fuse_u) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0),
                                    .split_k = sk,
                                };
                                const p2_k = if (sk > 1) self.k.fitq2.i8_gemm_a8_bm64_bn128_splitk else self.k.fitq2.i8_gemm_a8_bm64_bn128;
                                try self.submit(p2_k, .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(ns), sk }, .{ 256, 1, 1 }, &mm2);
                                if (sk > 1) {
                                    if (tp.fuse_unrot) {
                                        const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                            .partial_va = self.gemm_partial + tp.partial_off_bytes,
                                            .eff_scale_va = fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                            .out_signs_va = fitq2_twopass.outSignsVa(fd.out_signs_va, r0),
                                            .out_va = fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                            .m_tokens = m_tokens,
                                            .r_total = ns,
                                            .out_stride = out_stride,
                                            .split_k = sk,
                                            .rot_out = fd.rot_out,
                                            .out_f32 = @intFromBool(out_f32),
                                        };
                                        try self.submit(self.k.fitq2.splitk_reduce_unrot, .{ (ns + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur_args);
                                    } else {
                                        const red_args = dense_gemm.makeV5SplitKReduceArgs(
                                            self.gemm_partial + tp.partial_off_bytes,
                                            fitq2_twopass.effScaleVa(fd.eff_scale_va, r0),
                                            0,
                                            fitq2_twopass.outVaOffset(out_va, r0, out_f32),
                                            m_tokens,
                                            ns,
                                            out_stride,
                                            sk,
                                            out_f32,
                                        );
                                        try self.submit(self.k.fitq2.splitk_reduce, .{ (ns + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &red_args);
                                    }
                                }
                            }
                            fused_unrot = tp.fuse_unrot;
                            did_twopass = true;
                        }
                    }
                }
                if (!did_twopass) {
                    if (route == .gemm_bm16 and !is_metal) {
                        const sk = chooseFitq2Bm16SplitKForArch(m_tokens, fd.r_total, fd.k_cols, cu_count, gemm_partial_bytes / @sizeOf(f32), is_rdna1);
                        const can_fuse_unrot = !skip_unrot and fd.rot_out == 128 and (fd.r_total & 127) == 0 and (out_stride & 3) == 0;
                        const mm = abi.Hix2FitqGemmA8Args{
                            .x_i8_va = self.fitq2_x_i8,
                            .x_sc_va = self.fitq2_x_sc,
                            .x_sum_va = self.fitq2_x_sum,
                            .sorted_ids_va = 0,
                            .cta_info_va = 0,
                            .num_ctas_va = 0,
                            .descs_va = fm.desc_va,
                            .out_va = if (sk > 1) self.gemm_partial else out_va,
                            .pairs = m_tokens,
                            .x_src_div = 1,
                            .out_stride = if (sk > 1) fd.r_total else out_stride,
                            .expert_mod = 1,
                            .out_f32 = if (sk > 1) 1 else @intFromBool(out_f32),
                            .split_k = if (sk > 1) sk else 0,
                        };
                        const kern = if (sk > 1) fk.gemm_a8_bm16_splitk else fk.gemm_a8_bm16;
                        try self.submit(kern, .{ 1, (fd.r_total + 127) / 128, if (sk > 1) sk else 1 }, .{ 128, 1, 1 }, &mm);
                        if (sk > 1) {
                            if (can_fuse_unrot) {
                                const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                                    .partial_va = self.gemm_partial,
                                    .eff_scale_va = fd.eff_scale_va,
                                    .out_signs_va = fd.out_signs_va,
                                    .out_va = out_va,
                                    .m_tokens = m_tokens,
                                    .r_total = fd.r_total,
                                    .out_stride = out_stride,
                                    .split_k = sk,
                                    .rot_out = fd.rot_out,
                                    .out_f32 = @intFromBool(out_f32),
                                };
                                try self.submit(self.k.fitq2.splitk_reduce_unrot, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ur_args);
                                fused_unrot = true;
                            } else {
                                const red_args = dense_gemm.makeV5SplitKReduceArgs(
                                    self.gemm_partial,
                                    fd.eff_scale_va,
                                    0,
                                    out_va,
                                    m_tokens,
                                    fd.r_total,
                                    out_stride,
                                    sk,
                                    out_f32,
                                );
                                try self.submit(self.k.fitq2.splitk_reduce, .{ (fd.r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, &red_args);
                            }
                        }
                    } else {
                        fused_unrot = !skip_unrot and route == .gemm_bm64_bn128 and fd.rot_out == 128 and (fd.r_total & 127) == 0 and (out_stride & 3) == 0;
                        const mm = abi.Hix2FitqGemmA8Args{
                            .x_i8_va = self.fitq2_x_i8,
                            .x_sc_va = self.fitq2_x_sc,
                            .x_sum_va = self.fitq2_x_sum,
                            .sorted_ids_va = 0,
                            .cta_info_va = 0,
                            .num_ctas_va = 0,
                            .descs_va = fm.desc_va,
                            .out_va = out_va,
                            .pairs = m_tokens,
                            .x_src_div = 1,
                            .out_stride = out_stride,
                            .expert_mod = 1,
                            .out_f32 = @intFromBool(out_f32),
                            .split_k = if (fused_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                        };
                        switch (route) {
                            .gemm_bm16 => try self.submit(fk.gemm_a8_bm16, .{ 1, (fd.r_total + 127) / 128, 1 }, .{ 128, 1, 1 }, &mm),
                            .gemm_bm64_bn128 => try self.submit(bn_fk.gemm_a8_bm64_bn128, .{ (m_tokens + 63) / 64, (fd.r_total + 127) / 128, 1 }, .{ 256, 1, 1 }, &mm),
                            .gemm_bm64 => try self.submit(fk.gemm_a8_bm64, .{ (m_tokens + 63) / 64, g_r, 1 }, .{ 256, 1, 1 }, &mm),
                            .gemm_bm32 => try self.submit(fk.gemm_a8, .{ (m_tokens + 31) / 32, g_r, 1 }, .{ 128, 1, 1 }, &mm),
                            else => unreachable,
                        }
                    }
                }
            },
        }
        if (!skip_unrot and !fused_unrot and fd.rot_out > 1) {
            const ua = abi.Hix2FitqUnrotOutArgs{
                .y_va = out_va,
                .out_signs_va = fd.out_signs_va,
                .descs_va = fm.desc_va,
                .eids_va = 0,
                .n_rows = m_tokens,
                .n_cols = fd.r_total,
                .rot_out = fd.rot_out,
                .out_stride = out_stride,
                .expert_mod = 1,
                .is_f32 = @intFromBool(out_f32),
            };
            try self.submit(self.k.fitq2.unrot_out, .{ (fd.r_total + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, &ua);
        }
    }

    fn projFitq2(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        const max_segs: usize = @max(@as(usize, abi.HIX2_BATCHED_DENSE_MAX_SEGS), @as(usize, abi.HIX2_PREFILL_MAX_GEMM_SEG));
        var done: [max_segs]bool = @splat(false);
        for (ps, 0..) |first_p, i| {
            if (done[i]) continue;
            const first = first_p.w.fitq2.?;
            if (first.desc.k_cols != k_cols or first.desc.r_total != first_p.n) return error.InvalidFitqShape;
            try self.launchFitq2Quant(x, m, k_cols, first);
            for (ps[i..], i..) |p, j| {
                if (done[j]) continue;
                const fm = p.w.fitq2.?;
                if (!canShareFitq2ActQuant(first, fm)) continue;
                if (fm.desc.k_cols != k_cols or fm.desc.r_total != p.n) return error.InvalidFitqShape;
                try self.launchFitq2MatPreQuanted(fm, p.out, m, false, 0, false);
                done[j] = true;
            }
        }
    }

    fn projF16(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        if (m < gemm_min_m) {
            var segs: [abi.HIX2_BATCHED_DENSE_MAX_SEGS]abi.Hix2BatchedDenseSeg = undefined;
            for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w.f16, .w_scale_va = 0, .out_va = p.out, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
            return self.multi(m, k_cols, segs[0..ps.len]);
        }
        var segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
        for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w.f16, .out_va = p.out, .g_begin = 0, .g_end = 0, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
        _ = try dense_gemm.submitExWithSplitK(
            self.device,
            self.q,
            self.q.dev_idx,
            self.k.gemm,
            m,
            k_cols,
            segs[0..ps.len],
            false,
            .{ .va = self.gemm_partial, .bytes = gemm_partial_bytes },
            null,
            lfm3_pipe,
        );
    }

    fn projHi2V7(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        const kv7 = self.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
        const max_segs: usize = @max(@as(usize, abi.HIX2_BATCHED_DENSE_MAX_SEGS), @as(usize, abi.HIX2_PREFILL_MAX_GEMM_SEG));
        var done: [max_segs]bool = @splat(false);
        for (ps, 0..) |first_p, i| {
            if (done[i]) continue;
            const first = first_p.w.hi2v7.?;
            if (first.cols != k_cols or first.rows != first_p.n) return error.InvalidHi2V7Shape;
            try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
                self.device,
                self.q,
                kv7,
                first,
                x,
                self.hi2v7_x_clean,
                self.hi2v7_x_i8,
                self.hi2v7_x_sc,
                m,
                k_cols,
                k_cols,
                false,
                lfm3_pipe,
            );
            for (ps[i..], i..) |p, j| {
                if (done[j]) continue;
                const v7 = p.w.hi2v7.?;
                if (!hi2_v7_loader.canShareActQuant(first, v7)) continue;
                if (v7.cols != k_cols or v7.rows != p.n) return error.InvalidHi2V7Shape;
                try hi2_v7_loader.launchMatmulWithScratch(
                    self.device,
                    self.q,
                    kv7,
                    v7,
                    self.hi2v7_x_i8,
                    self.hi2v7_x_sc,
                    x,
                    p.out,
                    self.gemm_partial,
                    gemm_partial_bytes,
                    m,
                    p.n,
                    k_cols,
                    k_cols,
                    false,
                    false,
                    true,
                    lfm3_pipe,
                );
                done[j] = true;
            }
        }
    }

    pub const Hi4Selection = struct {
        kern: hal.KernelDesc,
        bm: u32,
        bn: u32 = 128,
        threads: u32,
        tag: []const u8 = "gemm",

        pub fn grid(self: Hi4Selection, n_rows: u32, m: u32) [3]u32 {
            return .{ (n_rows + self.bn - 1) / self.bn, (m + self.bm - 1) / self.bm, 1 };
        }
    };

    pub const hi4_gemv_max_m: u32 = 8;

    pub fn selectHi4GemmKernel(k: *const Kernels, h: Hi4Mat, m: u32, is_rdna3: bool) ?Hi4Selection {
        if (m <= hi4_gemv_max_m) {
            if (h.group == 32) {
                if (if (h.use_asym_zp) k.hi4_gemv_g32_asym else k.hi4_gemv_g32) |gk| {
                    return .{ .kern = gk, .bm = 4, .bn = 4, .threads = 128, .tag = if (h.use_asym_zp) "gemv_g32_asym" else "gemv_g32" };
                }
            } else if (h.group == 128) {
                if (if (h.use_asym_zp) k.hi4_gemv_g128_asym else k.hi4_gemv_g128) |gk| {
                    return .{ .kern = gk, .bm = 4, .bn = 4, .threads = 128, .tag = if (h.use_asym_zp) "gemv_g128_asym" else "gemv_g128" };
                }
            }
        }
        if (h.group == 32) {
            const kern = (if (h.use_asym_zp) k.hi4_gemm_g32_asym else k.hi4_gemm_g32) orelse return null;
            return .{ .kern = kern, .bm = 64, .bn = 128, .threads = 256, .tag = "g32_64x128" };
        }
        if (h.group == 128) {
            const bm: u32 = if (is_rdna3) 128 else 64;
            const threads: u32 = if (is_rdna3) 512 else 256;
            const kern = (if (h.use_asym_zp)
                k.hi4_gemm_g128_asym
            else if (is_rdna3 and m >= 128)
                k.hi4_gemm_g128_128x128 orelse k.hi4_gemm_g128
            else
                k.hi4_gemm_g128) orelse return null;
            return .{ .kern = kern, .bm = bm, .bn = 128, .threads = threads, .tag = if (is_rdna3) "g128_128x128" else "g128_64x128" };
        }
        return null;
    }

    pub fn canUseHi4Fused(k: *const Kernels, h: Hi4Mat, m: u32, k_cols: u32, is_rdna3: bool) bool {
        if (m == 0 or k_cols == 0 or (k_cols % 256) != 0) return false;
        if (h.had_block != 32 and h.had_block != 64 and h.had_block != 128) return false;
        if (h.n_esc_cols > hi4_dequant.max_esc_cols) return false;
        if (k.hi4_act_prep == null) return false;
        return selectHi4GemmKernel(k, h, m, is_rdna3) != null;
    }

    fn hi4IsRdna3(self: *const Runner) bool {
        const tgt = self.device.gfxTarget(0);
        return tgt != hal.METAL_GFX_TARGET and tgt != hal.CPU_GFX_TARGET and tgt >= 110000;
    }

    fn hi4ActPrep(self: *Runner, x: u64, m: u32, k_cols: u32, h: Hi4Mat, esc_x: u64) !void {
        const act = self.k.hi4_act_prep orelse return error.MissingHi4Kernels;
        if (m == 0 or k_cols == 0 or (k_cols % 256) != 0 or h.k != k_cols) return error.InvalidHi4Shape;
        if (h.n_esc_cols != 0 and esc_x == 0) return error.InvalidHi4Shape;
        const flags: u32 = HI4_FLAG_MIDRISE16 | (if (h.use_asym_zp) HI4_FLAG_ASYM_ZP else 0);
        const args = Hi4ActPrepArgs{
            .x_va = x,
            .rot_signs_va = h.signs,
            .esc_cols_va = if (h.n_esc_cols != 0) h.esc_cols else 0,
            .aq_va = self.hi4_aq,
            .sa_sum_va = self.hi4_sa,
            .zp_va = if (h.use_asym_zp) self.hi4_zp else 0,
            .x_out_va = esc_x,
            .M = m,
            .K = k_cols,
            .had_block = h.had_block,
            .group_size = h.group,
            .k_out = h.n_esc_cols,
            .flags = flags,
        };
        try self.submit(act, .{ (k_cols + 2047) / 2048, m, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn hi4Gemm(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32, esc_x: u64, is_rdna3: bool) !void {
        const sel = selectHi4GemmKernel(&self.k, h, m, is_rdna3) orelse return error.MissingHi4Kernels;
        if (h.rows != n_rows or h.k != k_cols) return error.InvalidHi4Shape;
        const flags: u32 = HI4_FLAG_MIDRISE16 | (if (h.use_asym_zp) HI4_FLAG_ASYM_ZP else 0);
        const args = Hi4GemmArgs{
            .aq_va = self.hi4_aq,
            .sa_sum_va = self.hi4_sa,
            .zp_va = if (h.use_asym_zp) self.hi4_zp else 0,
            .wq_va = h.wq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .sumq_va = if (h.use_asym_zp) h.sumq else 0,
            .x_out_va = esc_x,
            .esc_cw8_va = if (h.n_esc_cols != 0) h.esc_col_w8 else 0,
            .esc_cs_va = if (h.n_esc_cols != 0) h.esc_scale else 0,
            .out_va = out,
            .M = m,
            .N = n_rows,
            .K = k_cols,
            .out_stride = n_rows,
            .k_out = h.n_esc_cols,
            .flags = flags,
        };
        try self.submit(sel.kern, sel.grid(n_rows, m), .{ sel.threads, 1, 1 }, &args);
    }

    fn projHi4(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        const first = ps[0].w.hi4.?;
        const is_rdna3 = self.hi4IsRdna3();
        var shared = first.n_esc_cols == 0 and canUseHi4Fused(&self.k, first, m, k_cols, is_rdna3);
        for (ps) |p| {
            const h = p.w.hi4.?;
            if (h.k != k_cols or h.k != first.k or h.group != first.group or h.signs != first.signs or
                h.n_esc_cols != 0 or h.use_asym_zp != first.use_asym_zp or h.had_block != first.had_block or
                !canUseHi4Fused(&self.k, h, m, k_cols, is_rdna3))
            {
                shared = false;
            }
        }
        if (shared) {
            try self.hi4ActPrep(x, m, k_cols, first, 0);
            for (ps) |p| try self.hi4Gemm(p.w.hi4.?, p.out, m, p.n, k_cols, 0, is_rdna3);
            return;
        }
        for (ps) |p| {
            const h = p.w.hi4.?;
            if (h.k != k_cols or h.rows != p.n) return error.InvalidHi4Shape;
            if (!canUseHi4Fused(&self.k, h, m, k_cols, is_rdna3)) return error.UnsupportedHi4Config;
            const esc_x = if (h.n_esc_cols != 0) self.hi4_esc_x else 0;
            try self.hi4ActPrep(x, m, k_cols, h, esc_x);
            try self.hi4Gemm(h, p.out, m, p.n, k_cols, esc_x, is_rdna3);
        }
    }

    fn multi(self: *Runner, m: u32, k_cols: u32, segs: []const abi.Hix2BatchedDenseSeg) !void {
        try dense_gemm.submitBatchedMultiForArch(
            self.device,
            self.q,
            self.k.dense_multi,
            self.k.gemv_f16_multi,
            m,
            k_cols,
            segs,
            null,
            lfm3_pipe,
        );
    }

    /// out = (resid ? resid : 0) + rmsnorm(x) * w ; resid may equal out.
    pub fn attachSteer(
        self: *Runner,
        io: std.Io,
        hsaco_dir: []const u8,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
    ) !void {
        self.steer = try Lfm3SteerRuntime.init(
            self.allocator,
            io,
            self.device,
            self.q.dev_idx,
            hsaco_dir,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            self.max_m,
        );
        // Disable decode megakernel when GLP steering is active so per-layer
        // AQL graphs execute steering hooks cleanly under strict_zero_eager.
        self.mega_enabled = false;
    }

    fn submitSteerSite(
        self: *Runner,
        site: glp.HookPoint,
        li: usize,
        m: u32,
        x_va: u64,
    ) !void {
        const st = if (self.steer) |*s| s else return;
        try st.rt.submitSite(
            self.q,
            self.active_graph,
            self.active_graph != null,
            self.active_steer_ctx,
            site,
            @intCast(li),
            m,
            x_va,
            .f16,
            true,
        );
    }

    fn rms(self: *Runner, x: u64, w: u64, resid: u64, out: u64, m: u32) !void {
        const args = abi.Hix2Lfm3RmsNormArgs{ .x_va = x, .w_va = w, .resid_va = resid, .out_va = out, .hidden = C.hidden, .eps = C.eps };
        try self.submit(self.k.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    /// resid += rmsnorm(x) * w_post; out_next = rmsnorm(resid) * w_next.
    fn postAddRms(self: *Runner, x: u64, w_post: u64, resid: u64, w_next: u64, out_next: u64, m: u32) !void {
        const args = abi.Hix2Lfm3PostAddRmsNormArgs{
            .x_va = x,
            .w_post_va = w_post,
            .resid_va = resid,
            .w_next_va = w_next,
            .out_next_va = out_next,
            .hidden = C.hidden,
            .eps = C.eps,
        };
        try self.submit(self.k.post_add_rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    pub fn setConvSpecBcxStage(self: *Runner, stage_va: u64, stride_rows: u32) void {
        self.conv_spec_bcx_va = stage_va;
        self.conv_spec_bcx_stride_rows = if (stage_va != 0) stride_rows else 0;
    }

    /// Builds commit-only (`update_state = 2`) short-conv args to advance layer `li`'s ring in `conv_all`
    /// by `kept_rows` accepted tokens from a staged `bcx` buffer. Returns `null` for non-conv layers or `kept_rows == 0`.
    pub fn makeCommitConvArgs(
        bcx_stage_va: u64,
        stride_rows: u32,
        conv_all_va: u64,
        li: usize,
        kept_rows: u32,
    ) ?abi.Hix2Lfm3ShortConvArgs {
        if (kept_rows == 0 or kept_rows > stride_rows or conv_all_va == 0) return null;
        const bcx_va = SeqState.convLayerBcxVa(bcx_stage_va, stride_rows, li) orelse return null;
        const conv_off = SeqState.convLayerOffset(li) orelse return null;
        return .{
            .bcx_va = bcx_va,
            .w_va = 0,
            .state_va = conv_all_va + conv_off,
            .out_va = 0,
            .hidden = C.hidden,
            .m_tokens = kept_rows,
            .ksize = C.conv_k,
            .update_state = 2,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        };
    }

    /// Advances every `.conv` ring inside `st.conv_all` by `kept_rows` accepted tokens using staged `bcx`
    /// buffers written during a speculative/SoloSpec forward pass (`update_conv_state = false`).
    pub fn commitConvAllFromBcx(
        self: *Runner,
        st: *const SeqState,
        bcx_stage_va: u64,
        stride_rows: u32,
        kept_rows: u32,
    ) !void {
        if (kept_rows == 0) return;
        if (bcx_stage_va == 0 or kept_rows > stride_rows) return error.InvalidConvCommit;
        for (0..C.layers) |li| {
            const ca = makeCommitConvArgs(bcx_stage_va, stride_rows, st.conv_all.va, li, kept_rows) orelse continue;
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, &ca);
        }
    }

    fn convLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        const use_spec_bcx = (!self.bat_conv and refs.len == 1 and self.conv_spec_bcx_va != 0);
        if (use_spec_bcx and refs[0].rows > self.conv_spec_bcx_stride_rows) {
            return error.ConvSpecStageTooSmall;
        }
        const bcx_va: u64 = if (use_spec_bcx)
            SeqState.convLayerBcxVa(self.conv_spec_bcx_va, self.conv_spec_bcx_stride_rows, li) orelse self.bcx
        else
            self.bcx;
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{.{ .w = l.in_proj, .out = bcx_va, .n = 3 * C.hidden }});
        if (self.bat_conv) {
            const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = bcx_va, .w_va = l.conv_w, .state_va = 0, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 1, .desc_va = self.desc_va, .layer = @intCast(li), .pad = 0 };
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, self.batch_n, 1 }, .{ 128, 1, 1 }, &ca);
        }
        var row: u64 = 0;
        for (if (self.bat_conv) refs[0..0] else refs) |r| {
            const tile_y: u32 = if (r.rows > 1) (r.rows + 63) / 64 else 1;
            const do_update = r.update_conv_state;
            const split_commit = self.device.gfxTarget(0) == hal.METAL_GFX_TARGET and tile_y > 1;
            const ca = abi.Hix2Lfm3ShortConvArgs{
                .bcx_va = bcx_va + row * 3 * C.hidden * 2,
                .w_va = l.conv_w,
                .state_va = r.st.conv[li].va,
                .out_va = self.t1 + row * C.hidden * 2,
                .hidden = C.hidden,
                .m_tokens = r.rows,
                .ksize = C.conv_k,
                .update_state = if (!do_update or split_commit) 0 else 1,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, tile_y, 1 }, .{ 128, 1, 1 }, &ca);
            if (do_update and split_commit) {
                var ca_commit = ca;
                ca_commit.update_state = 2;
                try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, &ca_commit);
            }
            row += r.rows;
        }
        try self.proj(self.t1, m, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
        try self.submitSteerSite(.attn_out_pre_residual, li, m, self.ao);
        if (next_norm != 0) {
            try self.postAddRms(self.ao, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.ao, l.post_op_norm, h, h, m);
        }
    }

    fn attnLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        const sliding = C.kinds[li] == .sliding_attn;
        const qd: u32 = C.n_q * C.head_dim;
        const kd: u32 = C.n_kv * C.head_dim;
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.q_proj, .out = self.qb, .n = qd },
            .{ .w = l.k_proj, .out = self.kb, .n = kd },
            .{ .w = l.v_proj, .out = self.vb, .n = kd },
            .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
        });
        if (self.bat_attn) {
            const n = self.batch_n;
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb,
                .k_va = self.kb,
                .v_va = self.vb,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = if (sliding) @intCast(SeqState.swa_ring_pages - 1) else 0,
            };
            const span = if (sliding) @min(self.batch_max_ctx, C.sliding_window) else self.batch_max_ctx;
            const aa = abi.Hix2Lfm3AttnArgs{
                .q_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .gate_va = self.gate,
                .out_va = self.ao,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .window = if (sliding) C.sliding_window else 0,
                .m_tokens = n,
                .n_splits = 0,
                .partial_va = self.attn_partial,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = if (sliding) @intCast(SeqState.swa_ring_pages - 1) else 0,
            };
            if (self.isHi2KvEnabled()) {
                const prep_k = self.k.rkv_qk_prep orelse return error.MissingHi2KvKernels;
                const layer_side_va = self.bat_side_va + @as(u64, li) * abi.HIX2_LFM3_MEGA_MAX_B * 8;
                const pa_rkv = abi.Hix2Lfm3QkPrepRkvArgs{
                    .base = pa,
                    .side_slot_va = 0,
                    .batch_side_va = layer_side_va,
                    .side_sink_rows = rkvSinkRows(C.kinds[li]),
                    .side_win_cap = RKV_WIN_CAP,
                    .kv_mode = rkvKvModeAbi(self.kv_mode),
                    .pad = 0,
                };
                try self.submit(prep_k, .{ n, C.n_q + C.n_kv, 1 }, .{ 32, 1, 1 }, &pa_rkv);
                var aa_rkv = abi.Hix2Lfm3AttnRkvArgs{
                    .base = aa,
                    .side_slot_va = 0,
                    .batch_side_va = layer_side_va,
                    .side_sink_rows = rkvSinkRows(C.kinds[li]),
                    .side_win_cap = RKV_WIN_CAP,
                    .kv_mode = rkvKvModeAbi(self.kv_mode),
                    .pad = 0,
                };
                aa_rkv.base.n_splits = computeLfm3AttnSplitsForMode(self.device, self.q.dev_idx, n, span, 1, 1, self.kv_mode);
                if (aa_rkv.base.n_splits == 1) aa_rkv.base.partial_va = 0;
                const split_k = self.k.rkv_attn_split[rkvModeIdx(self.kv_mode)] orelse return error.MissingHi2KvKernels;
                try self.submit(split_k, .{ aa_rkv.base.n_splits, C.n_kv, n }, .{ 128, 1, 1 }, &aa_rkv);
                if (aa_rkv.base.n_splits > 1) {
                    try self.submit(self.k.attn_combine, .{ n, C.n_q, 1 }, .{ 32, 1, 1 }, &aa_rkv.base);
                }
            } else {
                try self.submit(self.k.qk_prep, .{ n, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
                var aa_fp16 = aa;
                aa_fp16.n_splits = computeLfm3AttnSplits(self.device, self.q.dev_idx, n, span, 1, 1);
                aa_fp16.partial_va = if (aa_fp16.n_splits == 1) 0 else self.attn_partial;
                const group = C.n_q / C.n_kv;
                try self.submit(self.k.attn_split, .{ aa_fp16.n_splits, C.n_kv, n }, .{ 32 * group, 1, 1 }, &aa_fp16);
                if (aa_fp16.n_splits > 1) {
                    try self.submit(self.k.attn_combine, .{ n, C.n_q, 1 }, .{ 32, 1, 1 }, &aa_fp16);
                }
            }
        }
        var row: u64 = 0;
        for (if (self.bat_attn) refs[0..0] else refs) |r| {
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb + row * qd * 2,
                .k_va = self.kb + row * kd * 2,
                .v_va = self.vb + row * kd * 2,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo + row * qd * 2,
                .k_cache_va = r.st.k_cache[li],
                .v_cache_va = r.st.v_cache[li],
                .block_table_va = r.st.block_table,
                .page_size = page_size,
                .start_pos = r.start_pos,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = 0,
                .layer = 0,
                .pad = if (sliding) r.st.swa_page_mask else 0,
            };
            if (self.isHi2KvEnabled()) {
                if (self.spotlight != null) return error.UnsupportedHi2KvSpotlight;
                if (!sliding and r.d1_mode != 0) return error.UnsupportedHi2KvD1;
                const prep_k = self.k.rkv_qk_prep orelse return error.MissingHi2KvKernels;
                const pa_rkv = abi.Hix2Lfm3QkPrepRkvArgs{
                    .base = pa,
                    .side_slot_va = r.st.rkv_side[li].va,
                    .batch_side_va = 0,
                    .side_sink_rows = rkvSinkRows(C.kinds[li]),
                    .side_win_cap = RKV_WIN_CAP,
                    .kv_mode = rkvKvModeAbi(self.kv_mode),
                    .pad = 0,
                };
                try self.submit(prep_k, .{ r.rows, C.n_q + C.n_kv, 1 }, .{ 32, 1, 1 }, &pa_rkv);
                if (self.active_graph) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3QkPrepArgs, "start_pos"), .pos_u32);
                const aa_rkv = abi.Hix2Lfm3AttnRkvArgs{
                    .base = .{
                        .q_va = self.qo + row * qd * 2,
                        .k_cache_va = r.st.k_cache[li],
                        .v_cache_va = r.st.v_cache[li],
                        .gate_va = self.gate + row * C.n_q * 2,
                        .out_va = self.ao + row * qd * 2,
                        .block_table_va = r.st.block_table,
                        .page_size = page_size,
                        .start_pos = r.start_pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .window = if (sliding) C.sliding_window else 0,
                        .m_tokens = r.rows,
                        .n_splits = 0,
                        .partial_va = self.attn_partial,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = if (sliding) r.st.swa_page_mask else 0,
                    },
                    .side_slot_va = r.st.rkv_side[li].va,
                    .batch_side_va = 0,
                    .side_sink_rows = rkvSinkRows(C.kinds[li]),
                    .side_win_cap = RKV_WIN_CAP,
                    .kv_mode = rkvKvModeAbi(self.kv_mode),
                    .pad = 0,
                };
                try launchAttnRkvImpl(self.device, self.q, self.k, self.kv_mode, aa_rkv, null, lfm3_pipe, self.active_graph);
                row += r.rows;
                continue;
            }
            try self.submit(self.k.qk_prep, .{ r.rows, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
            if (self.active_graph) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3QkPrepArgs, "start_pos"), .pos_u32);
            if (!sliding and r.d1_mode != 0) {
                const da = abi.Hix2Lfm3D1AttnArgs{
                    .q_va = self.qo + row * qd * 2,
                    .k_cache_va = r.st.k_cache[li],
                    .v_cache_va = r.st.v_cache[li],
                    .gate_va = self.gate + row * C.n_q * 2,
                    .out_va = self.ao + row * qd * 2,
                    .block_table_va = r.st.block_table,
                    .partial_va = self.attn_partial,
                    .page_size = page_size,
                    .start_pos = r.start_pos,
                    .n_q = C.n_q,
                    .n_kv = C.n_kv,
                    .head_dim = C.head_dim,
                    .window = 0,
                    .m_tokens = r.rows,
                    .n_splits = 0,
                    .desc_va = 0,
                    .layer = 0,
                    .pad = 0,
                    .groups_va = r.d1_groups_va,
                    .state_len = r.d1_state_len,
                    .mode = r.d1_mode,
                };
                try launchAttnD1Impl(self.device, self.q, self.k, da, null, lfm3_pipe);
            } else {
                const aa = abi.Hix2Lfm3AttnArgs{
                    .q_va = self.qo + row * qd * 2,
                    .k_cache_va = r.st.k_cache[li],
                    .v_cache_va = r.st.v_cache[li],
                    .gate_va = self.gate + row * C.n_q * 2,
                    .out_va = self.ao + row * qd * 2,
                    .block_table_va = r.st.block_table,
                    .page_size = page_size,
                    .start_pos = r.start_pos,
                    .n_q = C.n_q,
                    .n_kv = C.n_kv,
                    .head_dim = C.head_dim,
                    .window = if (sliding) C.sliding_window else 0,
                    .m_tokens = r.rows,
                    .n_splits = 0,
                    .partial_va = self.attn_partial,
                    .desc_va = 0,
                    .layer = 0,
                    .pad = if (sliding) r.st.swa_page_mask else 0,
                };
                try launchAttnImpl(self.device, self.q, self.k, aa, null, lfm3_pipe, self.active_graph);
                if (self.spotlight) |sp| {
                    if (C.kinds[li] == .full_attn and sp.layer_active[li]) {
                        const r_start = r.start_pos;
                        const r_end = r.start_pos + r.rows;
                        const ov_start = @max(r_start, sp.query_start);
                        const ov_end = @min(r_end, sp.query_end);
                        if (ov_end > ov_start) {
                            const lse_k = self.k.spotlight_lse orelse return error.SpotlightNotSupported;
                            const accum_k = self.k.spotlight_accum orelse return error.SpotlightNotSupported;
                            const q_m = ov_end - ov_start;
                            const q_local_row = row + (ov_start - r_start);
                            const hw_va = if (sp.per_head) 0 else sp.layer_head_w_va[li];
                            const inv_t_va = sp.layer_head_inv_temp_va[li];
                            const out_va = if (sp.per_head)
                                sp.out_scores_va + @as(u64, sp.layer_full_idx[li]) * C.n_q * sp.ctx_len * 4
                            else
                                sp.out_scores_va;
                            const sa = abi.Hix2Lfm3SpotlightArgs{
                                .q_va = self.qo + q_local_row * qd * 2,
                                .k_cache_va = r.st.k_cache[li],
                                .block_table_va = r.st.block_table,
                                .lse_va = sp.lse_va,
                                .head_weights_va = hw_va,
                                .head_inv_temps_va = inv_t_va,
                                .out_scores_va = out_va,
                                .page_size = page_size,
                                .n_q = C.n_q,
                                .n_kv = C.n_kv,
                                .head_dim = C.head_dim,
                                .q_m = q_m,
                                .q_pos_start = ov_start,
                                .ctx_start = sp.ctx_start,
                                .ctx_len = sp.ctx_len,
                                .inv_q_total = sp.inv_q_total,
                                .pad = 0,
                            };
                            try self.submit(lse_k, .{ q_m, C.n_q, 1 }, .{ 32, 1, 1 }, &sa);
                            const gx: u32 = (sp.ctx_len + 31) / 32;
                            const gy: u32 = if (hw_va != 0) 1 else C.n_q;
                            try self.submit(accum_k, .{ gx, gy, 1 }, .{ 32, 1, 1 }, &sa);
                        }
                    }
                }
            }
            row += r.rows;
        }
        try self.proj(self.ao, m, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
        try self.submitSteerSite(.attn_out_pre_residual, li, m, self.t1);
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_op_norm, h, h, m);
        }
    }

    fn mlp(self: *Runner, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        if (!normed_in) try self.rms(h, l.ffn_norm, 0, self.n, m);
        const gfx_tgt = self.device.gfxTarget(self.q.dev_idx);
        const is_rdna1 = gfx_tgt >= 100100 and gfx_tgt < 100300;
        const fuse_fitq2_dual = self.k.fitq2.loaded and canFuseFitq2SwigluDual(l.w1, l.w3, l.w2, C.inter) and !a8SimEnabled();
        if (fuse_fitq2_dual) {
            const g_fm = l.w1.fitq2.?;
            const u_fm = l.w3.fitq2.?;
            const d_fm = l.w2.fitq2.?;
            try self.launchFitq2Quant(self.n, m, C.hidden, g_fm);
            try self.launchFitq2MatPreQuanted(g_fm, self.ma, m, false, 2 * C.inter, true);
            try self.launchFitq2MatPreQuanted(u_fm, self.ma + @as(u64, C.inter) * 2, m, false, 2 * C.inter, true);
            const max_rot = @max(d_fm.desc.rot_in, @max(g_fm.desc.rot_out, u_fm.desc.rot_out));
            const sw_lds: u32 = if (gfx_tgt == hal.METAL_GFX_TARGET) 0 else fitq_loader_common.quantDynLdsBytes(max_rot);
            const dual_args = abi.Hix2FitqSwigluDualQuantA8Args{
                .gate_up_va = self.ma,
                .gate_desc_va = g_fm.desc_va,
                .up_desc_va = u_fm.desc_va,
                .w2_desc_va = d_fm.desc_va,
                .out_i8_va = self.fitq2_x_i8,
                .out_sc_va = self.fitq2_x_sc,
                .out_sum_va = self.fitq2_x_sum,
                .n_pairs = m,
                .k_cols = C.inter,
                .gate_up_stride = 2 * C.inter,
                ._pad = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.fitq2.swiglu_quant_a8_blk128_dual, .{ m, 1, 1 }, .{ 256, 1, 1 }, sw_lds, std.mem.asBytes(&dual_args), null, lfm3_pipe);
            try self.launchFitq2MatPreQuanted(d_fm, self.t1, m, false, 0, false);
        } else if (!self.w.has_hi4 and !self.w.has_hi2v7 and !self.w.has_fitq2 and !is_rdna1 and gfx_tgt != hal.METAL_GFX_TARGET and self.k.mlp_swiglu_gemm != null and m >= gemm_min_m and m <= 512 and !a8SimEnabled()) {
            const ntm = (m + 63) / 64;
            const ntn = (C.inter + 63) / 64;
            const ga = abi.Hix2Lfm3MlpSwigluGemmArgs{
                .x_va = self.n,
                .w1_va = l.w1.f16,
                .w3_va = l.w3.f16,
                .out_va = self.ms,
                .m_tokens = m,
                .n_rows = C.inter,
                .k_cols = C.hidden,
                .pad = 0,
            };
            try self.submit(self.k.mlp_swiglu_gemm.?, .{ ntm * ntn, 1, 1 }, .{ 128, 1, 1 }, &ga);
            try self.proj(self.ms, m, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
        } else {
            try self.proj(self.n, m, C.hidden, &.{
                .{ .w = l.w1, .out = self.ma, .n = C.inter },
                .{ .w = l.w3, .out = self.mb, .n = C.inter },
            });
            const total: u64 = @as(u64, m) * C.inter;
            const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = total };
            try self.submit(self.k.swiglu, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &sa);
            try self.proj(self.ms, m, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
        }
        try self.submitSteerSite(.ffn_out_pre_residual, li, m, self.t1);
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_ffn_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_ffn_norm, h, h, m);
        }
    }

    fn ensureSeqDescs(self: *Runner, refs: []const SeqRef) !void {
        var dirty = (self.cached_desc_n != refs.len);
        if (!dirty) {
            for (refs, 0..) |r, i| {
                if (self.cached_desc_conv[i] != r.st.conv_all.va or self.cached_desc_bt[i] != r.st.block_table) {
                    dirty = true;
                    break;
                }
            }
        }
        if (!dirty) return;
        var descs: [abi.HIX2_LFM3_MEGA_MAX_B]abi.Hix2Lfm3SeqDesc = undefined;
        for (refs, 0..) |r, i| {
            var d: abi.Hix2Lfm3SeqDesc = std.mem.zeroes(abi.Hix2Lfm3SeqDesc);
            for (0..C.layers) |li| {
                d.conv_state[li] = if (C.kinds[li] == .conv) r.st.conv[li].va else 0;
                d.k_cache[li] = r.st.k_cache[li];
                d.v_cache[li] = r.st.v_cache[li];
            }
            d.block_table = r.st.block_table;
            d.start_pos = r.start_pos;
            descs[i] = d;
            self.cached_desc_conv[i] = r.st.conv_all.va;
            self.cached_desc_bt[i] = r.st.block_table;
        }
        self.cached_desc_n = refs.len;
        try self.device.copyH2D(self.buf, @intCast(self.desc_va - self.buf.va), std.mem.sliceAsBytes(descs[0..refs.len]));
    }

    pub fn isHi2KvEnabled(self: *const Runner) bool {
        return kv_pager.isHi2Kv(self.kv_mode);
    }

    pub fn setKvMode(self: *Runner, mode: kv_pager.KvCacheMode) !void {
        if (kv_pager.isHi2Kv(mode)) {
            if (C.head_dim != 128 or C.n_q / C.n_kv != 4) return error.UnsupportedHi2KvGeometry;
            if (self.k.rkv_qk_prep == null or self.k.rkv_attn_split[rkvModeIdx(mode)] == null) {
                return error.MissingHi2KvKernels;
            }
            self.mega_enabled = false;
            self.mega_hi4_enabled = false;
        }
        self.kv_mode = mode;
    }

    pub fn canMegaDecode(self: *const Runner, n: usize) bool {
        if (self.isHi2KvEnabled()) return false;
        return (self.mega_enabled and n >= 1 and n <= abi.HIX2_LFM3_MEGA_MAX_B) or
            (self.mega_hi4_enabled and n == 1);
    }

    pub fn setMegaHi4Enabled(self: *Runner, enabled: bool) void {
        self.mega_hi4_enabled = enabled and self.mega_hi4_available;
    }

    /// Lazily creates or toggles a load-time per-row symmetric INT8 shadow copy of `lm_head`
    /// (`embed_tokens` stays FP16 for embedding gathers). Only active inside `decode_mega_b1_hi4v2`.
    pub fn setLmHeadI8(self: *Runner, enabled: bool) !void {
        if (!self.mega_hi4_available) return;
        if (enabled and self.mega_hi4_lm_i8_buf == null) {
            const qk = self.k.quant_rows_i8 orelse return error.MissingKernelModule;
            const i8_bytes: usize = @as(usize, C.vocab_size) * C.hidden;
            const sc_bytes: usize = @as(usize, C.vocab_size) * 2;
            const i8_buf = try self.device.allocMem(self.q.dev_idx, i8_bytes, .device_cached);
            errdefer self.device.freeMem(i8_buf);
            const sc_buf = try self.device.allocMem(self.q.dev_idx, sc_bytes, .device_cached);
            errdefer self.device.freeMem(sc_buf);
            const QuantArgs = extern struct {
                src_va: u64,
                dst_va: u64,
                sc_va: u64,
                rows: u32,
                cols: u32,
            };
            const qa = QuantArgs{
                .src_va = self.w.embed.va,
                .dst_va = i8_buf.va,
                .sc_va = sc_buf.va,
                .rows = C.vocab_size,
                .cols = C.hidden,
            };
            try self.submit(qk, .{ C.vocab_size, 1, 1 }, .{ 256, 1, 1 }, &qa);
            try self.sync();
            self.mega_hi4_lm_i8_buf = i8_buf;
            self.mega_hi4_lm_sc_buf = sc_buf;
        }
        self.mega_hi4_state_cpu.lm_head_i8_va = if (enabled) self.mega_hi4_lm_i8_buf.?.va else 0;
        self.mega_hi4_state_cpu.lm_head_i8_sc_va = if (enabled) self.mega_hi4_lm_sc_buf.?.va else 0;
        try self.device.copyH2D(self.buf, self.mega_hi4_state_off, std.mem.asBytes(&self.mega_hi4_state_cpu));
        self.lm_head_i8_active = enabled;
    }

    pub fn submitMegaDecode(
        self: *Runner,
        refs: []const SeqRef,
        h: u64,
        in_toks: []const u32,
        embed_mask: u32,
        do_head: u32,
        update_state: u32,
    ) !void {
        try self.ensureSeqDescs(refs);
        const slot = self.mega_step & 1;
        self.mega_step +%= 1;
        const use_hi4_mega = (refs.len == 1 and self.mega_hi4_enabled);
        var args = abi.Hix2Lfm3DecodeMegaArgs{
            .state_va = if (use_hi4_mega) self.mega_hi4_state_va else if (refs.len == 1) self.mega_state_b1_va else self.mega_state_batch_va,
            .seq_desc_va = self.desc_va,
            .h_va = h,
            .batch_n = @intCast(refs.len),
            .embed_mask = embed_mask,
            .do_head = do_head,
            .update_state = update_state,
            .barrier_slot = slot,
            .pad = 0,
            .in_tok = @splat(0),
            .start_pos = @splat(0),
        };
        for (refs, 0..) |r, i| {
            args.start_pos[i] = r.start_pos;
            if (i < in_toks.len) args.in_tok[i] = in_toks[i];
        }
        const kern = if (use_hi4_mega)
            self.k.decode_mega_b1_hi4v2.?
        else
            (if (refs.len == 1) self.k.decode_mega_b1 else if (refs.len <= 4) self.k.decode_mega_b4 else self.k.decode_mega_batch).?;
        const ctas = if (use_hi4_mega)
            self.mega_hi4_ctas
        else if (refs.len == 1)
            self.mega_ctas_b1
        else
            self.mega_ctas_batch;
        try self.submit(kern, .{ ctas, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    pub fn readBarrierAbortDiag(self: *const Runner, slot: u32, hi4: bool) ?mega_diag.MegaAbortDiag {
        const bgen = (if (hi4) self.mega_hi4_bgen_slice else self.mega_bgen_slice) orelse return null;
        const off: usize = @as(usize, slot & 1) * abi.HIX2_MEGA_SYNC_BYTES;
        if (bgen.size < off + abi.HIX2_MEGA_SYNC_BYTES) return null;
        var buf: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
        self.buf_arena_read_bgen(bgen.va + off, &buf) catch return null;
        return mega_diag.decode(&buf);
    }

    fn buf_arena_read_bgen(self: *const Runner, va: u64, dst: []u8) !void {
        if (va < self.buf.va) return error.InvalidArgs;
        const off: usize = @intCast(va - self.buf.va);
        try self.device.copyD2H(dst, self.buf, off);
    }

    const MegaSyncCheck = struct {
        t0: i128,
        slot: u32,
        hi4: bool,
    };

    fn syncMegaDecode(self: *Runner, mc: MegaSyncCheck) !void {
        self.sync() catch |err| {
            if (self.readBarrierAbortDiag(mc.slot, mc.hi4)) |d| {
                mega_diag.logAbort("lfm3 mega", self.q.dev_idx, d);
                return error.BarrierAborted;
            }
            std.log.err("lfm3 mega sync failed: dev={d} slot={d} hi4={} err={s} abort=false", .{
                self.q.dev_idx, mc.slot, mc.hi4, @errorName(err),
            });
            return err;
        };
        if (util.common.nowNs() - mc.t0 >= 1_000_000_000) {
            if (self.readBarrierAbortDiag(mc.slot, mc.hi4)) |d| {
                mega_diag.logAbort("lfm3 mega", self.q.dev_idx, d);
                return error.BarrierAborted;
            }
        }
    }

    /// Runs a complete decode step (optional embed + 24L + final_norm + lm_head + sampling) in the megakernel.
    pub fn decodeMegaStep(
        self: *Runner,
        refs: []const SeqRef,
        h: u64,
        in_toks: []const u32,
        embed_mask: u32,
        sps: []const util.sampling.SamplingParams,
        rand_u01: []const f32,
        out_toks: []u32,
    ) !void {
        const n = refs.len;
        std.debug.assert(self.canMegaDecode(n) and sps.len == n and rand_u01.len == n and out_toks.len == n);
        var all_greedy = true;
        for (sps) |sp| {
            if (sp.temperature > 0.0) {
                all_greedy = false;
                break;
            }
        }
        const do_head: u32 = if (all_greedy) 1 else 2;
        const used_slot = self.mega_step & 1;
        const used_hi4 = (n == 1 and self.mega_hi4_enabled);
        try self.submitMegaDecode(refs, h, in_toks, embed_mask, do_head, 1);
        const mc = MegaSyncCheck{ .t0 = util.common.nowNs(), .slot = used_slot, .hi4 = used_hi4 };
        if (all_greedy) {
            try self.syncMegaDecode(mc);
            const io_buf = self.mega_io_buf.?;
            if (io_buf.host_ptr) |hp| {
                if (@import("builtin").cpu.arch == .x86_64) {
                    asm volatile ("lfence" ::: .{ .memory = true });
                } else {
                    asm volatile ("dmb ishld" ::: .{ .memory = true });
                }
                @memcpy(std.mem.sliceAsBytes(out_toks), hp[0 .. n * 4]);
            } else {
                try self.device.copyD2H(std.mem.sliceAsBytes(out_toks), io_buf, 0);
            }
            return;
        }
        if (self.enforce_zero_eager_decode) {
            return self.sampleRowsGraph(h, false, sps, rand_u01, out_toks, mc);
        }
        const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = @intCast(n), .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
        try self.submit(self.k.argmax_rows, .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, &ba);
        for (sps, 0..) |sp, i| {
            if (sp.temperature <= 0.0) continue;
            const a = abi.Hix2SampleLogitsArgs{
                .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                .out_tok_va = self.out_tok + @as(u64, i) * 4,
                .vocab_size = C.vocab_size,
                .top_k = sp.top_k,
                .softcap = 0.0,
                .temperature = sp.temperature,
                .top_p = sp.top_p,
                .rand_u01 = rand_u01[i],
            };
            try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
        }
        try self.syncMegaDecode(mc);
        try self.device.copyD2H(std.mem.sliceAsBytes(out_toks), self.buf, @intCast(self.out_tok - self.buf.va));
    }

    /// Queues all layers over the rows of `h` without trailing sync (unless `obs != null`).
    /// Call `sync()` or `sampleRows()` afterward before reading results on host.
    pub fn forwardBatchAsync(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        var m: u32 = 0;
        var all_decode = refs.len >= 2 and refs.len <= @min(self.max_batch, 16);
        var all_rows_one = refs.len >= 1 and refs.len <= @min(self.max_batch, abi.HIX2_LFM3_MEGA_MAX_B);
        var all_update_conv = true;
        var has_decode_ref = false;
        var has_d1 = false;
        for (refs) |r| {
            m += r.rows;
            if ((!r.is_decode or r.rows > 1) and r.st.swa_page_mask != 0 and r.rows > maxSafeSwaChunk(r.start_pos)) {
                return error.Unsupported;
            }
            if (r.is_decode) has_decode_ref = true;
            if (r.d1_mode != 0) has_d1 = true;
            if (!r.update_conv_state) {
                all_update_conv = false;
                all_decode = false;
            }
            if (r.rows != 1 or r.d1_mode != 0) {
                all_decode = false;
                all_rows_one = false;
            }
        }
        std.debug.assert(m <= self.max_m);
        self.batched = all_decode;
        self.bat_conv = all_decode and all_update_conv;
        self.bat_attn = all_decode;

        const a8_on = a8SimEnabled();
        const steer_enabled = (self.steer != null);
        if (self.enforce_zero_eager_decode and obs == null and has_decode_ref) {
            if (a8_on) return error.EagerDecodeForbidden;
            if (refs.len == 1) {
                if (!all_rows_one) return error.EagerDecodeForbidden;
            } else if (!all_rows_one or steer_enabled or !self.canMegaDecode(refs.len)) {
                try validateZeroEagerMixedRefs(refs);
                var i: usize = 0;
                var h_cur = h;
                while (i < refs.len) {
                    const chunk = nextZeroEagerChunk(refs, i);
                    try self.forwardBatchAsync(refs[i..chunk.end], h_cur, null);
                    h_cur += @as(u64, chunk.rows) * C.hidden * 2;
                    i = chunk.end;
                    if (i < refs.len) try self.sync();
                }
                return;
            }
        }
        if (self.steer) |*st| {
            if (m > st.host_tok_alphas.len) {
                st.host_tok_alphas = try st.allocator.realloc(st.host_tok_alphas, m);
            }
            var tc: usize = 0;
            for (refs) |r| {
                const a_i = r.steer_alpha orelse st.default_alpha;
                @memset(st.host_tok_alphas[tc .. tc + r.rows], a_i);
                tc += r.rows;
            }
            self.active_steer_ctx = try st.rt.prepareStepSlices(st.host_tok_alphas[0..m], null);
        } else {
            self.active_steer_ctx = .{};
        }
        if (obs == null and !steer_enabled and self.canMegaDecode(refs.len) and all_rows_one and all_update_conv and self.conv_spec_bcx_va == 0 and !a8_on and self.spotlight == null) {
            if (self.enforce_zero_eager_decode) {
                const mega_sink = aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager);
                _ = try mega_sink.resolveServeDecodePath(0, abi.HIX2_LFM3_MEGA_MAX_B);
            }
            try self.submitMegaDecode(refs, h, &.{}, 0, 0, 1);
            return;
        }

        const is_decode_step = (obs == null) and all_rows_one and has_decode_ref and !has_d1;
        const use_graph = (obs == null) and !has_d1 and (refs.len == 1 and refs[0].rows == 1) and !a8_on and self.spotlight == null and self.conv_spec_bcx_va == 0;
        const sink_mode: aql_graph.GraphCaptureMode = if (self.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var graph_sink_opt: ?aql_graph.GraphCaptureSink = if (is_decode_step)
            try aql_graph.GraphCaptureSink.init(sink_mode, use_graph)
        else
            null;
        var graph_entry: ?*Lfm3GraphCache.Entry = null;
        var capturing = false;
        var first_capture_pos = [_]u32{0};
        if (use_graph) {
            const r0 = refs[0];
            first_capture_pos[0] = r0.start_pos;
            const ctx = r0.start_pos + 1;
            const full_splits = computeLfm3AttnSplits(self.device, self.q.dev_idx, 1, ctx, 1, 1);
            const sl_span = @min(ctx, C.sliding_window);
            const sliding_splits = computeLfm3AttnSplits(self.device, self.q.dev_idx, 1, sl_span, 1, 1);
            const gkey = Lfm3GraphKey{
                .block_table = r0.st.block_table,
                .conv_all_va = r0.st.conv_all.va,
                .h_va = h,
                .full_splits = full_splits,
                .sliding_splits = sliding_splits,
                .steer_enabled = steer_enabled,
                .update_conv_state = r0.update_conv_state,
            };
            var hit = false;
            const ent = try self.graph_cache.acquire(self.allocator, self.device, self.q.dev_idx, gkey, &hit);
            graph_entry = ent;
            if (hit) {
                const pos_arr = [_]u32{r0.start_pos};
                ent.graph.applyPatchContext(.{
                    .pos_per_seq = &pos_arr,
                    .rand_per_seq = &.{0.0},
                    .glp_alphas_va = self.active_steer_ctx.alphas_va,
                    .glp_masks_va = self.active_steer_ctx.masks_va,
                });
                if (graph_sink_opt) |*gs| try gs.validateBeforeReplay(&ent.graph);
                try self.device.replayGraph(self.q, &ent.graph, null);
                if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&ent.graph, false);
                return;
            }
            try self.device.beginGraphCapture(self.q, &ent.graph);
            if (graph_sink_opt) |*gs| gs.markCaptureStart(&ent.graph);
            capturing = true;
            self.active_graph = &ent.graph;
        }
        errdefer if (capturing) {
            self.active_graph = null;
            self.device.endGraphCapture(self.q) catch {};
            if (graph_entry) |ent| self.graph_cache.invalidate(ent);
        };

        if (self.batched) {
            var descs: [16]abi.Hix2Lfm3SeqDesc = undefined;
            var max_ctx: u32 = 0;
            for (refs, 0..) |r, i| {
                var d: abi.Hix2Lfm3SeqDesc = std.mem.zeroes(abi.Hix2Lfm3SeqDesc);
                for (0..C.layers) |li| {
                    d.conv_state[li] = if (C.kinds[li] == .conv) r.st.conv[li].va else 0;
                    d.k_cache[li] = r.st.k_cache[li];
                    d.v_cache[li] = r.st.v_cache[li];
                }
                d.block_table = r.st.block_table;
                d.start_pos = r.start_pos;
                descs[i] = d;
                max_ctx = @max(max_ctx, r.start_pos + 1);
            }
            self.batch_n = @intCast(refs.len);
            self.batch_max_ctx = max_ctx;
            try self.device.copyH2D(self.buf, @intCast(self.desc_va - self.buf.va), std.mem.sliceAsBytes(descs[0..refs.len]));
            if (self.isHi2KvEnabled()) {
                var side_ptrs: [C.layers][abi.HIX2_LFM3_MEGA_MAX_B]u64 = @splat(@splat(0));
                for (refs, 0..) |r, i| {
                    for (0..C.layers) |li| {
                        side_ptrs[li][i] = r.st.rkv_side[li].va;
                    }
                }
                try self.device.copyH2D(self.buf, @intCast(self.bat_side_va - self.buf.va), std.mem.sliceAsBytes(&side_ptrs));
            }
        }
        const fuse_norms = (obs == null);
        var prev_fused_op_norm = false;
        if (fuse_norms) {
            try self.rms(h, self.w.layers[0].op_norm, 0, self.n, m);
            prev_fused_op_norm = true;
        }
        for (0..C.layers) |li| {
            const ffn_w = if (fuse_norms) self.w.layers[li].ffn_norm else 0;
            const suppress_next = if (self.steer) |*st| st.rt.suppressesNextLayerNormFuse(@intCast(li)) else false;
            const next_op_w = if (fuse_norms and !suppress_next and li + 1 < C.layers) self.w.layers[li + 1].op_norm else 0;
            switch (C.kinds[li]) {
                .conv => try self.convLayer(refs, li, h, m, prev_fused_op_norm, ffn_w),
                .full_attn, .sliding_attn => try self.attnLayer(refs, li, h, m, prev_fused_op_norm, ffn_w),
            }
            try self.mlp(li, h, m, fuse_norms, next_op_w);
            prev_fused_op_norm = (next_op_w != 0);
            try self.submitSteerSite(.residual_stream_post_layer, li, m, h);
            if (obs) |o| {
                try self.sync();
                try o.on_layer(o.ctx, @intCast(li), h, m);
            }
        }
        if (capturing) {
            self.active_graph = null;
            try self.device.endGraphCapture(self.q);
            capturing = false;
            if (steer_enabled) {
                graph_entry.?.graph.applyPatchContext(.{
                    .pos_per_seq = &first_capture_pos,
                    .rand_per_seq = &.{0.0},
                    .glp_alphas_va = self.active_steer_ctx.alphas_va,
                    .glp_masks_va = self.active_steer_ctx.masks_va,
                });
            }
            if (graph_sink_opt) |*gs| try gs.validateBeforeReplay(&graph_entry.?.graph);
            try self.device.replayGraph(self.q, &graph_entry.?.graph, null);
            if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&graph_entry.?.graph, true);
        }
    }

    /// Runs all layers over the rows of `h` ([sum(rows), hidden] f16, updated in place). Row blocks follow `refs`
    /// in order: a prefill chunk of one sequence, or one decode row per sequence.
    pub fn forwardBatch(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        try self.forwardBatchAsync(refs, h, obs);
        if (obs == null) try self.sync();
    }

    pub fn layerWeightBytes() usize {
        var total: usize = 0;
        const h: usize = C.hidden;
        const it: usize = C.inter;
        const qd: usize = @as(usize, C.n_q) * C.head_dim;
        const kd: usize = @as(usize, C.n_kv) * C.head_dim;
        for (C.kinds) |kd_kind| {
            total += (3 * it * h + 4 * h) * 2;
            total += switch (kd_kind) {
                .conv => (3 * h * h + h * C.conv_k + h * h) * 2,
                .full_attn, .sliding_attn => (qd * h + 2 * kd * h + h * qd + @as(usize, C.n_q) * h + 2 * C.head_dim) * 2,
            };
        }
        return total;
    }

    /// Synced per-op breakdown of 1 decode step at `pos` + `lm_head` (`hix2 bench lfm3 --profile`).
    pub fn profileDecode(self: *Runner, st: *const SeqState, h: u64, pos: u32, out: *std.Io.Writer) !void {
        const ref = [_]SeqRef{.{ .st = st, .start_pos = pos, .rows = 1 }};
        const dt = struct {
            fn f(r: *Runner, t0: u64) !f64 {
                try r.sync();
                return @as(f64, @floatFromInt(nowNs() - t0)) / 1.0e6;
            }
        }.f;
        var rms_ms: f64 = 0;
        var op_gemv_ms: f64 = 0;
        var mlp_gemv_ms: f64 = 0;
        var conv_ms: f64 = 0;
        var qk_ms: f64 = 0;
        var attn_ms: f64 = 0;
        var swiglu_ms: f64 = 0;
        for (0..C.layers) |li| {
            const l = &self.w.layers[li];
            var t0 = nowNs();
            try self.rms(h, l.op_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            switch (C.kinds[li]) {
                .conv => {
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = st.conv[li].va, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 0, .desc_va = 0, .layer = 0, .pad = 0 };
                    try self.device.submitKernel(self.q, self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null);
                    conv_ms += try dt(self, t0);
                    t0 = nowNs();
                    try self.proj(self.t1, 1, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
                .full_attn, .sliding_attn => {
                    const sliding = C.kinds[li] == .sliding_attn;
                    const qd: u32 = C.n_q * C.head_dim;
                    const kd: u32 = C.n_kv * C.head_dim;
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{
                        .{ .w = l.q_proj, .out = self.qb, .n = qd },
                        .{ .w = l.k_proj, .out = self.kb, .n = kd },
                        .{ .w = l.v_proj, .out = self.vb, .n = kd },
                        .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
                    });
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const pa = abi.Hix2Lfm3QkPrepArgs{
                        .q_va = self.qb,
                        .k_va = self.kb,
                        .v_va = self.vb,
                        .q_norm_w_va = l.q_norm,
                        .k_norm_w_va = l.k_norm,
                        .q_out_va = self.qo,
                        .k_cache_va = st.k_cache[li],
                        .v_cache_va = st.v_cache[li],
                        .block_table_va = st.block_table,
                        .page_size = page_size,
                        .start_pos = pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                        .eps = C.eps,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = if (sliding) st.swa_page_mask else 0,
                    };
                    if (self.isHi2KvEnabled()) {
                        const prep_k = self.k.rkv_qk_prep orelse return error.MissingHi2KvKernels;
                        const pa_rkv = abi.Hix2Lfm3QkPrepRkvArgs{
                            .base = pa,
                            .side_slot_va = st.rkv_side[li].va,
                            .batch_side_va = 0,
                            .side_sink_rows = rkvSinkRows(C.kinds[li]),
                            .side_win_cap = RKV_WIN_CAP,
                            .kv_mode = rkvKvModeAbi(self.kv_mode),
                            .pad = 0,
                        };
                        try self.device.submitKernel(self.q, prep_k, .{ 1, C.n_q + C.n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pa_rkv), null);
                        qk_ms += try dt(self, t0);
                        t0 = nowNs();
                        const aa_rkv = abi.Hix2Lfm3AttnRkvArgs{
                            .base = .{
                                .q_va = self.qo,
                                .k_cache_va = st.k_cache[li],
                                .v_cache_va = st.v_cache[li],
                                .gate_va = self.gate,
                                .out_va = self.ao,
                                .block_table_va = st.block_table,
                                .page_size = page_size,
                                .start_pos = pos,
                                .n_q = C.n_q,
                                .n_kv = C.n_kv,
                                .head_dim = C.head_dim,
                                .window = if (sliding) C.sliding_window else 0,
                                .m_tokens = 1,
                                .n_splits = 0,
                                .partial_va = self.attn_partial,
                                .desc_va = 0,
                                .layer = 0,
                                .pad = if (sliding) st.swa_page_mask else 0,
                            },
                            .side_slot_va = st.rkv_side[li].va,
                            .batch_side_va = 0,
                            .side_sink_rows = rkvSinkRows(C.kinds[li]),
                            .side_win_cap = RKV_WIN_CAP,
                            .kv_mode = rkvKvModeAbi(self.kv_mode),
                            .pad = 0,
                        };
                        try launchAttnRkvImpl(self.device, self.q, self.k, self.kv_mode, aa_rkv, null, .{ .flush_doorbell = false }, null);
                        attn_ms += try dt(self, t0);
                        t0 = nowNs();
                    } else {
                        try self.device.submitKernel(self.q, self.k.qk_prep, .{ 1, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pa), null);
                        qk_ms += try dt(self, t0);
                        t0 = nowNs();
                        const aa = abi.Hix2Lfm3AttnArgs{
                            .q_va = self.qo,
                            .k_cache_va = st.k_cache[li],
                            .v_cache_va = st.v_cache[li],
                            .gate_va = self.gate,
                            .out_va = self.ao,
                            .block_table_va = st.block_table,
                            .page_size = page_size,
                            .start_pos = pos,
                            .n_q = C.n_q,
                            .n_kv = C.n_kv,
                            .head_dim = C.head_dim,
                            .window = if (sliding) C.sliding_window else 0,
                            .m_tokens = 1,
                            .n_splits = 0,
                            .partial_va = self.attn_partial,
                            .desc_va = 0,
                            .layer = 0,
                            .pad = if (sliding) st.swa_page_mask else 0,
                        };
                        try launchAttn(self.device, self.q, self.k, aa, null);
                        attn_ms += try dt(self, t0);
                        t0 = nowNs();
                    }
                    try self.proj(self.ao, 1, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
            }
            const op_out = if (C.kinds[li] == .conv) self.ao else self.t1;
            t0 = nowNs();
            try self.rms(op_out, l.post_op_norm, h, h, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(h, l.ffn_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.n, 1, C.hidden, &.{ .{ .w = l.w1, .out = self.ma, .n = C.inter }, .{ .w = l.w3, .out = self.mb, .n = C.inter } });
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = C.inter };
            try self.device.submitKernel(self.q, self.k.swiglu, .{ (C.inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null);
            swiglu_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.ms, 1, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(self.t1, l.post_ffn_norm, h, h, 1);
            rms_ms += try dt(self, t0);
        }
        const t_lm0 = nowNs();
        var sp_tok: [1]u32 = undefined;
        try self.sampleRows(h, &.{.{}}, &.{0.0}, &sp_tok);
        const lm_ms = @as(f64, @floatFromInt(nowNs() - t_lm0)) / 1.0e6;
        _ = ref;
        try out.print("  [prof ctx {d}] rms={d:.2}ms op_gemv={d:.2}ms conv={d:.2}ms qk={d:.2}ms attn={d:.2}ms mlp_gemv={d:.2}ms swiglu={d:.2}ms lm+argmax={d:.2}ms\n", .{ pos, rms_ms, op_gemv_ms, conv_ms, qk_ms, attn_ms, mlp_gemv_ms, swiglu_ms, lm_ms });
    }

    /// One sequence: tokens at `start_pos..start_pos+m`.
    pub fn forward(self: *Runner, st: *const SeqState, h: u64, m: u32, start_pos: u32, obs: ?Observer) !void {
        if (st.swa_page_mask != 0 and m > maxSafeSwaChunk(start_pos)) {
            var pos_cur = start_pos;
            var left = m;
            var h_cur = h;
            while (left > 0) {
                const step = @min(left, maxSafeSwaChunk(pos_cur));
                try self.forwardBatch(&.{.{ .st = st, .start_pos = pos_cur, .rows = step, .is_decode = false }}, h_cur, obs);
                h_cur += @as(u64, step) * C.hidden * 2;
                pos_cur += step;
                left -= step;
            }
            return;
        }
        try self.forwardBatch(&.{.{ .st = st, .start_pos = start_pos, .rows = m, .is_decode = (m == 1) }}, h, obs);
    }

    /// h[t,:] = embed[ids[t],:] for host token ids (device gather; `h` is [ids.len, hidden] f16).
    pub fn embed(self: *Runner, arena: *arena_mod.VramArena, ids: []const u32, h: u64) !void {
        std.debug.assert(ids.len <= self.max_m);
        try self.device.copyH2D(arena.buf, @intCast(self.ids - arena.buf.va), std.mem.sliceAsBytes(ids));
        const a = abi.Hix2Lfm3EmbedArgs{ .embed_va = self.w.embed.va, .ids_va = self.ids, .out_va = h, .hidden = C.hidden, .m_tokens = @intCast(ids.len) };
        try self.submit(self.k.embed_gather, .{ @intCast(ids.len), 1, 1 }, .{ 256, 1, 1 }, &a);
    }

    /// Gathers arbitrary `row_indices` from `[?, hidden]` `src_va` into `out_va` ([row_indices.len, hidden] f16).
    pub fn gatherRows(self: *Runner, arena: *arena_mod.VramArena, src_va: u64, row_indices: []const u32, out_va: u64) !void {
        if (row_indices.len == 0) return;
        std.debug.assert(row_indices.len <= self.max_m);
        try self.device.copyH2D(arena.buf, @intCast(self.ids - arena.buf.va), std.mem.sliceAsBytes(row_indices));
        const a = abi.Hix2Lfm3EmbedArgs{ .embed_va = src_va, .ids_va = self.ids, .out_va = out_va, .hidden = C.hidden, .m_tokens = @intCast(row_indices.len) };
        try self.submit(self.k.embed_gather, .{ @intCast(row_indices.len), 1, 1 }, .{ 256, 1, 1 }, &a);
    }

    /// Queued `out = embedding_norm(h)` without trailing sync.
    pub fn finalNormAsync(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.rms(h, self.w.embed_norm, 0, out, m);
    }

    /// `out = embedding_norm(h)` for [m, hidden] rows (HF reports the last hidden state in this form).
    pub fn finalNorm(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.finalNormAsync(h, out, m);
        try self.sync();
    }

    /// Final norm + tied or untied head for `n` rows starting at `rows_va`: f32 logits [n, vocab] into `out_f32_va` (queued).
    fn rowsLogits(self: *Runner, rows_va: u64, n: u32, out_f32_va: u64) !void {
        try self.rms(rows_va, self.w.embed_norm, 0, self.n, n);
        if (a8SimEnabled()) try self.a8SimAct(self.n, n, C.hidden);
        if (self.w.lm_head) |head| {
            if (head.fitq2) |fm| {
                try self.launchFitq2Quant(self.n, n, C.hidden, fm);
                try self.launchFitq2MatPreQuanted(fm, out_f32_va, n, true, C.vocab_size, false);
                return;
            }
            if (head.hi2v7 != null or head.hi4 != null) return error.UnsupportedLmHead;
            if (head.f16 != 0) {
                const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = self.n, .w_va = head.f16, .w_scale_va = 0, .out_va = out_f32_va, .n_rows = C.vocab_size, .ldx = C.hidden, .ldo = C.vocab_size, .out_f32 = 1 }};
                try self.multi(n, C.hidden, &seg);
                return;
            }
        }
        const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = self.n, .w_va = self.w.embed.va, .w_scale_va = 0, .out_va = out_f32_va, .n_rows = C.vocab_size, .ldx = C.hidden, .ldo = C.vocab_size, .out_f32 = 1 }};
        try self.multi(n, C.hidden, &seg);
    }
    pub fn allLogits(self: *Runner, rows_va: u64, n: u32, out_f32_va: u64) !void {
        try self.rowsLogits(rows_va, n, out_f32_va);
    }

    /// Logits of the last row, synced (golden test).
    pub fn logitsLast(self: *Runner, h: u64, m: u32, out_f32_va: u64) !void {
        try self.rowsLogits(h + @as(u64, m - 1) * C.hidden * 2, 1, out_f32_va);
        try self.sync();
    }

    fn sampleRowsGraph(
        self: *Runner,
        rows_va: u64,
        include_logits: bool,
        sps: []const util.sampling.SamplingParams,
        rand_u01: []const f32,
        out: []u32,
        mega_check: ?MegaSyncCheck,
    ) !void {
        const n = sps.len;
        std.debug.assert(n <= self.max_batch and out.len == n and rand_u01.len == n);
        if (n == 0) return;
        if (n > 32) return error.EagerDecodeForbidden;
        var sink = try aql_graph.GraphCaptureSink.init(.strict_zero_eager, true);

        var stoch_mask: u32 = 0;
        var temps: [32]f32 = @splat(0.0);
        var top_ps: [32]f32 = @splat(1.0);
        var top_ks: [32]u32 = @splat(0);
        for (sps, 0..) |sp, i| {
            if (sp.temperature > 0.0) {
                stoch_mask |= (@as(u32, 1) << @intCast(i));
                temps[i] = sp.temperature;
                top_ps[i] = sp.top_p;
                top_ks[i] = sp.top_k;
            }
        }
        const key = Lfm3SampleGraphKey{
            .rows_va = rows_va,
            .n = @intCast(n),
            .include_logits = include_logits,
            .stoch_mask = stoch_mask,
        };
        var hit = false;
        const ent = try self.sample_graph_cache.acquire(self.allocator, self.device, self.q.dev_idx, key, &hit);
        const patch_ctx = aql_graph.PatchContext{
            .rand_per_seq = rand_u01[0..n],
            .temp_per_seq = temps[0..n],
            .top_p_per_seq = top_ps[0..n],
            .top_k_per_seq = top_ks[0..n],
        };
        if (hit) {
            ent.graph.applyPatchContext(patch_ctx);
            try sink.validateBeforeReplay(&ent.graph);
            try self.device.replayGraph(self.q, &ent.graph, null);
            _ = try sink.markReplayed(&ent.graph, false);
        } else {
            var capturing = false;
            errdefer if (capturing) {
                self.device.endGraphCapture(self.q) catch {};
                self.sample_graph_cache.invalidate(ent);
            };
            try self.device.beginGraphCapture(self.q, &ent.graph);
            sink.markCaptureStart(&ent.graph);
            capturing = true;

            if (include_logits) {
                try self.rowsLogits(rows_va, @intCast(n), self.logits);
            }
            const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = @intCast(n), .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
            try self.submit(self.k.argmax_rows, .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, &ba);
            for (sps, 0..) |sp, i| {
                if (sp.temperature <= 0.0) continue;
                const a = abi.Hix2SampleLogitsArgs{
                    .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                    .out_tok_va = self.out_tok + @as(u64, i) * 4,
                    .vocab_size = C.vocab_size,
                    .top_k = sp.top_k,
                    .softcap = 0.0,
                    .temperature = sp.temperature,
                    .top_p = sp.top_p,
                    .rand_u01 = rand_u01[i],
                };
                try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
                try ent.graph.recordPatch(@intCast(i), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
                try ent.graph.recordPatch(@intCast(i), @offsetOf(abi.Hix2SampleLogitsArgs, "temperature"), .temp_f32);
                try ent.graph.recordPatch(@intCast(i), @offsetOf(abi.Hix2SampleLogitsArgs, "top_p"), .top_p_f32);
                try ent.graph.recordPatch(@intCast(i), @offsetOf(abi.Hix2SampleLogitsArgs, "top_k"), .top_k_u32);
            }
            try self.device.endGraphCapture(self.q);
            capturing = false;
            ent.graph.applyPatchContext(patch_ctx);
            try sink.validateBeforeReplay(&ent.graph);
            try self.device.replayGraph(self.q, &ent.graph, null);
            _ = try sink.markReplayed(&ent.graph, true);
        }
        if (mega_check) |mc| {
            try self.syncMegaDecode(mc);
        } else {
            try self.sync();
        }
        try self.device.copyD2H(std.mem.sliceAsBytes(out), self.buf, @intCast(self.out_tok - self.buf.va));
    }

    pub fn sampleDecodeRows(self: *Runner, rows_va: u64, sps: []const util.sampling.SamplingParams, rand_u01: []const f32, out: []u32) !void {
        if (self.enforce_zero_eager_decode) {
            if (a8SimEnabled()) return error.EagerDecodeForbidden;
            return self.sampleRowsGraph(rows_va, true, sps, rand_u01, out, null);
        }
        return self.sampleRows(rows_va, sps, rand_u01, out);
    }

    /// Next token for each of `n` rows at `rows_va` (n <= max_batch), sampled on the device: greedy rows by one
    /// batched argmax, temperature rows by the sampling kernel (`rand_u01[i]` is the per-step draw). Only 4 bytes
    /// per row cross PCIe.
    pub fn sampleRows(self: *Runner, rows_va: u64, sps: []const util.sampling.SamplingParams, rand_u01: []const f32, out: []u32) !void {
        const n: u32 = @intCast(sps.len);
        std.debug.assert(n <= self.max_batch and out.len == n and rand_u01.len == n);
        try self.rowsLogits(rows_va, n, self.logits);
        const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = n, .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
        try self.submit(self.k.argmax_rows, .{ n, 1, 1 }, .{ 256, 1, 1 }, &ba);
        for (sps, 0..) |sp, i| {
            if (sp.temperature <= 0.0) continue;
            const a = abi.Hix2SampleLogitsArgs{
                .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                .out_tok_va = self.out_tok + @as(u64, i) * 4,
                .vocab_size = C.vocab_size,
                .top_k = sp.top_k,
                .softcap = 0.0,
                .temperature = sp.temperature,
                .top_p = sp.top_p,
                .rand_u01 = rand_u01[i],
            };
            try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
        }
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(out), self.buf, @intCast(self.out_tok - self.buf.va));
    }
};

fn maxSafeSwaChunk(start_pos: u32) u32 {
    const swa_cap: u32 = @intCast(SeqState.swa_ring_pages * page_size);
    return swa_cap - @min(start_pos, C.sliding_window);
}

const ZeroEagerChunk = struct {
    end: usize,
    rows: u32,
};

fn validateZeroEagerMixedRefs(refs: []const SeqRef) !void {
    for (refs) |r| {
        if (r.is_decode and r.rows != 1) return error.EagerDecodeForbidden;
    }
}

fn nextZeroEagerChunk(refs: []const SeqRef, start: usize) ZeroEagerChunk {
    if (refs[start].is_decode) {
        return .{ .end = start + 1, .rows = refs[start].rows };
    }
    var j = start + 1;
    var rows: u32 = refs[start].rows;
    while (j < refs.len and !refs[j].is_decode) : (j += 1) {
        rows += refs[j].rows;
    }
    return .{ .end = j, .rows = rows };
}

test "Lfm3 zero-eager mixed batch splitter isolates 1-row decode graphs and coalesces prefill" {
    var dummy_st: SeqState = undefined;
    const mixed = [_]SeqRef{
        .{ .st = &dummy_st, .start_pos = 10, .rows = 1, .is_decode = true },
        .{ .st = &dummy_st, .start_pos = 20, .rows = 1, .is_decode = true },
        .{ .st = &dummy_st, .start_pos = 0, .rows = 5, .is_decode = false },
        .{ .st = &dummy_st, .start_pos = 5, .rows = 3, .is_decode = false },
    };
    try validateZeroEagerMixedRefs(&mixed);

    const c0 = nextZeroEagerChunk(&mixed, 0);
    try std.testing.expectEqual(@as(usize, 1), c0.end);
    try std.testing.expectEqual(@as(u32, 1), c0.rows);

    const c1 = nextZeroEagerChunk(&mixed, c0.end);
    try std.testing.expectEqual(@as(usize, 2), c1.end);
    try std.testing.expectEqual(@as(u32, 1), c1.rows);

    const c2 = nextZeroEagerChunk(&mixed, c1.end);
    try std.testing.expectEqual(@as(usize, 4), c2.end);
    try std.testing.expectEqual(@as(u32, 8), c2.rows);

    const bad = [_]SeqRef{
        .{ .st = &dummy_st, .start_pos = 10, .rows = 2, .is_decode = true },
        .{ .st = &dummy_st, .start_pos = 0, .rows = 4, .is_decode = false },
    };
    try std.testing.expectError(error.EagerDecodeForbidden, validateZeroEagerMixedRefs(&bad));
}

test "Lfm3 SeqState bounds sliding_attn KV allocations to the SWA ring window" {
    try std.testing.expectEqual(@as(usize, 16), SeqState.layerPages(4096, .sliding_attn));
    try std.testing.expectEqual(@as(usize, 16), SeqState.layerPages(262144, .sliding_attn));
    try std.testing.expectEqual(@as(usize, 1024), SeqState.layerPages(262144, .full_attn));
    try std.testing.expectEqual(@as(usize, 0), SeqState.layerPages(262144, .conv));

    const b_262k = SeqState.bytes(262144);
    // 6 full-attn layers (3072 MiB) + 5 sliding-attn layers (40 MiB) + conv/block_table << 3.5 GiB.
    try std.testing.expect(b_262k < 3200 * 1024 * 1024);
    try std.testing.expect(b_262k > 3072 * 1024 * 1024);
}

test "Lfm3 SeqState HI2-KV sizing and asymmetric K/V prefix bytes" {
    try std.testing.expectEqual(@as(usize, 18688), rkvSideKhStride(RKV_SINK_ROWS_FULL, RKV_WIN_CAP));
    try std.testing.expectEqual(@as(usize, 16640), rkvSideKhStride(0, RKV_WIN_CAP));
    try std.testing.expectEqual(@as(usize, 781312), rkvSideBytesTotal());
    try std.testing.expectEqual(@as(usize, 4 * 136), SeqState.kvPrefixBytesK(1, .hi2_8b));
    try std.testing.expectEqual(@as(usize, 4 * 136), SeqState.kvPrefixBytesV(1, .hi2_8b));
    try std.testing.expectEqual(@as(usize, 4 * 104), SeqState.kvPrefixBytesK(1, .hi2_6b));
    try std.testing.expectEqual(@as(usize, 4 * 104), SeqState.kvPrefixBytesK(1, .hi2_5b));
    try std.testing.expectEqual(@as(usize, 4 * 72), SeqState.kvPrefixBytesV(1, .hi2_5b));
    try std.testing.expectEqual(@as(usize, 4 * 72), SeqState.kvPrefixBytesK(1, .hi2_4b));
    try std.testing.expectEqual(@as(usize, 4 * 72), SeqState.kvPrefixBytesV(1, .hi4_kv));

    const b_fp16 = SeqState.bytesForMode(262144, .fp16);
    const b_8b = SeqState.bytesForMode(262144, .hi2_8b);
    const b_6b = SeqState.bytesForMode(262144, .hi2_6b);
    const b_5b = SeqState.bytesForMode(262144, .hi2_5b);
    const b_4b = SeqState.bytesForMode(262144, .hi2_4b);
    const b_hi4 = SeqState.bytesForMode(262144, .hi4_kv);
    try std.testing.expect(b_8b < b_fp16);
    try std.testing.expect(b_6b < b_8b);
    try std.testing.expect(b_5b < b_6b);
    try std.testing.expect(b_4b < b_5b);
    try std.testing.expectEqual(b_4b, b_hi4);
    try std.testing.expectEqual(SeqState.bytes(262144), b_fp16);
}

test "Lfm3 SWA chunking preserves prior sliding window across ring boundaries" {
    const swa_cap: u32 = @intCast(SeqState.swa_ring_pages * page_size);
    const mask: u32 = swa_cap - 1;
    try std.testing.expectEqual(swa_cap, maxSafeSwaChunk(0));
    try std.testing.expectEqual(swa_cap - C.sliding_window, maxSafeSwaChunk(4096));
    try std.testing.expectEqual(swa_cap - C.sliding_window, maxSafeSwaChunk(256));

    const cases = [_]struct { start_pos: u32, m: u32 }{
        .{ .start_pos = 0, .m = 16384 },
        .{ .start_pos = 4096, .m = 4096 },
        .{ .start_pos = 3900, .m = 3900 },
        .{ .start_pos = 256, .m = 4096 },
    };
    for (cases) |tc| {
        var pos_cur = tc.start_pos;
        var left = tc.m;
        var chunks: usize = 0;
        while (left > 0) {
            const step = @min(left, maxSafeSwaChunk(pos_cur));
            try std.testing.expect(step > 0);
            var used: [SeqState.swa_ring_pages * page_size]bool = @splat(false);
            const win_start = if (pos_cur > C.sliding_window) pos_cur - C.sliding_window else 0;
            // Every newly written slot [pos_cur, pos_cur+step) must be distinct and
            // must not overwrite any slot in the prior window [win_start, pos_cur).
            var wp = pos_cur;
            while (wp < pos_cur + step) : (wp += 1) {
                const slot = wp & mask;
                try std.testing.expect(!used[slot]);
                used[slot] = true;
            }
            var rp = win_start;
            while (rp < pos_cur) : (rp += 1) {
                try std.testing.expect(!used[rp & mask]);
            }
            pos_cur += step;
            left -= step;
            chunks += 1;
        }
        if (tc.start_pos > 0 and tc.m == 4096) try std.testing.expect(chunks >= 2);
    }
}

test "Lfm3 partitionProjs splits mixed FITQ 2.0, HI2 v7, HI4, and f16 groups cleanly" {
    const dummy_fitq2 = FitqMat{
        .desc = .{
            .qdata_va = 1,
            .eff_scale_va = 2,
            .sign_in_va = 3,
            .out_signs_va = 0,
            .r_total = 128,
            .k_cols = 128,
            .code = abi.HIX2_FITQ_CODE_FQ4,
            .rot_in = 128,
            .rot_out = 1,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR,
            .pad = .{ 0, 0 },
        },
        .desc_va = 4,
    };
    const dummy_v7 = hi2_v7_loader.Hi2V7Mat{
        .desc_va = 1,
        .codes_va = 2,
        .row_scale_va = 3,
        .rows = 128,
        .cols = 128,
        .n_words = 32,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .uniform_cid = 40,
        .col_seed = 0,
        .row_seed = 0,
    };
    const dummy_hi4 = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 0, .rows = 128, .k = 128, .group = 16 };
    const ps = [_]Runner.Proj{
        .{ .w = .{ .fitq2 = dummy_fitq2 }, .out = 5, .n = 128 },
        .{ .w = .{ .hi2v7 = dummy_v7 }, .out = 10, .n = 128 },
        .{ .w = .{ .f16 = 20 }, .out = 20, .n = 128 },
        .{ .w = .{ .hi2v7 = dummy_v7 }, .out = 30, .n = 128 },
        .{ .w = .{ .hi4 = dummy_hi4 }, .out = 40, .n = 128 },
        .{ .w = .{ .fitq2 = dummy_fitq2 }, .out = 50, .n = 128 },
    };
    var fq2_buf: [8]Runner.Proj = undefined;
    var v7_buf: [8]Runner.Proj = undefined;
    var hi4_buf: [8]Runner.Proj = undefined;
    var f16_buf: [8]Runner.Proj = undefined;
    const parts = Runner.partitionProjs(&ps, &fq2_buf, &v7_buf, &hi4_buf, &f16_buf);
    try std.testing.expectEqual(@as(usize, 2), parts.n_fitq2);
    try std.testing.expectEqual(@as(usize, 2), parts.n_hi2v7);
    try std.testing.expectEqual(@as(usize, 1), parts.n_hi4);
    try std.testing.expectEqual(@as(usize, 1), parts.n_f16);
    try std.testing.expectEqual(@as(u64, 5), fq2_buf[0].out);
    try std.testing.expectEqual(@as(u64, 50), fq2_buf[1].out);
    try std.testing.expectEqual(@as(u64, 10), v7_buf[0].out);
    try std.testing.expectEqual(@as(u64, 30), v7_buf[1].out);
    try std.testing.expectEqual(@as(u64, 40), hi4_buf[0].out);
    try std.testing.expectEqual(@as(u64, 20), f16_buf[0].out);
}

test "Lfm3 FITQ 2.0 dispatch routing, sharing, dual-SwiGLU eligibility, and scratch sizing" {
    const mkFitq2 = struct {
        fn f(r_total: u32, k_cols: u32, code: u32, rot_in: u32, rot_out: u32, sign_in_va: u64, desc_va: u64) FitqMat {
            return .{
                .desc = .{
                    .qdata_va = 1,
                    .eff_scale_va = 2,
                    .sign_in_va = sign_in_va,
                    .out_signs_va = if (rot_out > 1) 9 else 0,
                    .r_total = r_total,
                    .k_cols = k_cols,
                    .code = code,
                    .rot_in = rot_in,
                    .rot_out = rot_out,
                    .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_INPUT_MAJOR |
                        (if (rot_out > 1) abi.HIX2_FITQ_FLAG_OUT_ROT else 0),
                    .pad = .{ 0, 0 },
                },
                .desc_va = desc_va,
            };
        }
    }.f;

    const gate_proj = mkFitq2(16, 2048, abi.HIX2_FITQ_CODE_FQ4, 128, 16, 0x100, 1);
    const q_proj = mkFitq2(2048, 2048, abi.HIX2_FITQ_CODE_FQ4, 128, 128, 0x100, 2);
    const k_proj_diff_sig = mkFitq2(512, 2048, abi.HIX2_FITQ_CODE_FQ4, 128, 128, 0x200, 3);
    const lm_head = mkFitq2(C.vocab_size, C.hidden, abi.HIX2_FITQ_CODE_V2_PLAIN8, 1, 1, 0, 4);
    const fq2_w = mkFitq2(C.inter, C.hidden, abi.HIX2_FITQ_CODE_FQ2, 128, 128, 0x300, 5);
    const w1 = mkFitq2(C.inter, C.hidden, abi.HIX2_FITQ_CODE_FQ4, 128, 128, 0x300, 6);
    const w3 = mkFitq2(C.inter, C.hidden, abi.HIX2_FITQ_CODE_FQ2P5, 128, 128, 0x300, 7);
    const w2 = mkFitq2(C.hidden, C.inter, abi.HIX2_FITQ_CODE_FQ4, 128, 128, 0x400, 8);

    // Non-multiple-of-64 gate_proj (16x2048) avoids sk4 and bm64_bn128.
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv, Runner.selectFitq2DispatchRoute(gate_proj, 1, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm16, Runner.selectFitq2DispatchRoute(gate_proj, 16, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm64, Runner.selectFitq2DispatchRoute(gate_proj, 64, 36, true, true));

    // Standard hidden projection hits sk4 / bm16 / bm32 / bm64_bn128.
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv_sk4, Runner.selectFitq2DispatchRoute(q_proj, 1, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm16, Runner.selectFitq2DispatchRoute(q_proj, 12, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm32, Runner.selectFitq2DispatchRoute(q_proj, 24, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm64_bn128, Runner.selectFitq2DispatchRoute(q_proj, 64, 36, true, true));

    // Large lm_head (128000x2048) avoids sk4 at m=1 and uses m4/m8 for multi-token verify.
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv, Runner.selectFitq2DispatchRoute(lm_head, 1, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv_m4, Runner.selectFitq2DispatchRoute(lm_head, 4, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv_m8, Runner.selectFitq2DispatchRoute(lm_head, 8, 36, true, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm64_bn128, Runner.selectFitq2DispatchRoute(lm_head, 64, 36, true, true));

    // Codes with bm64_bn128 support (fq2p5..v2_plain8 + v4_lo/v4_hi).
    try std.testing.expect(Runner.fitq2SupportsBm64Bn128(abi.HIX2_FITQ_CODE_FQ4));
    try std.testing.expect(Runner.fitq2SupportsBm64Bn128(abi.HIX2_FITQ_CODE_FQ2));
    try std.testing.expect(Runner.fitq2SupportsBm64Bn128(abi.HIX2_FITQ_CODE_V2_PLAIN8));
    try std.testing.expect(!Runner.fitq2SupportsBm64Bn128(abi.HIX2_FITQ_CODE_FQ1));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm64, Runner.selectFitq2DispatchRoute(fq2_w, 64, 36, true, false));
    const big_q = mkFitq2(4096, 2048, abi.HIX2_FITQ_CODE_FQ4, 128, 128, 0x100, 9);
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv_m4_sk4, Runner.selectFitq2DispatchRouteEx(big_q, 4, 36, true, true, true, false));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm16, Runner.selectFitq2DispatchRouteForArch(big_q, 4, 36, true, true, true, false, true));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm16, Runner.selectFitq2DispatchRouteEx(q_proj, 4, 36, true, true, true, false));
    try std.testing.expectEqual(@as(u32, 4), Runner.chooseFitq2Bm16SplitK(4, 2048, 2048, 36, gemm_partial_bytes / @sizeOf(f32)));
    try std.testing.expectEqual(@as(u32, 8), Runner.chooseFitq2Bm16SplitK(4, 2048, 2048, 72, gemm_partial_bytes / @sizeOf(f32)));
    try std.testing.expectEqual(@as(u32, 16), Runner.chooseFitq2Bm16SplitKForArch(4, 2048, 2048, 36, gemm_partial_bytes / @sizeOf(f32), true));
    try std.testing.expectEqual(@as(u32, 16), Runner.chooseFitq2Bm16SplitKForArch(4, 2048, 2048, 72, gemm_partial_bytes / @sizeOf(f32), true));
    try std.testing.expectEqual(@as(u32, 1), Runner.chooseFitq2Bm16SplitK(4, 2048, 2048, 72, 4 * 2048));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemm_bm16, Runner.selectFitq2DispatchRouteEx(big_q, 5, 36, true, true, true, false));
    try std.testing.expectEqual(Runner.Fitq2DispatchRoute.gemv_sk4, Runner.selectFitq2DispatchRouteEx(big_q, 4, 36, true, true, true, true));

    // Activation quant sharing and dual SwiGLU fusion eligibility.
    try std.testing.expect(Runner.canShareFitq2ActQuant(gate_proj, q_proj));
    try std.testing.expect(!Runner.canShareFitq2ActQuant(q_proj, k_proj_diff_sig));
    try std.testing.expect(Runner.canFuseFitq2SwigluDual(.{ .fitq2 = w1 }, .{ .fitq2 = w3 }, .{ .fitq2 = w2 }, C.inter));
    try std.testing.expect(!Runner.canFuseFitq2SwigluDual(.{ .fitq2 = w1 }, .{ .fitq2 = k_proj_diff_sig }, .{ .fitq2 = w2 }, C.inter));
    try std.testing.expect(!Runner.canFuseFitq2SwigluDual(.{ .f16 = 1 }, .{ .fitq2 = w3 }, .{ .fitq2 = w2 }, C.inter));
    try std.testing.expect(quantScratchBytes(64) >= fitq2ScratchBytes(64));
    try std.testing.expect(quantScratchBytes(64) >= hi4ScratchBytes(64));
    try std.testing.expect(quantScratchBytes(64) >= hi2v7ScratchBytes(64));
}

test "Lfm3 SoloSpec conv_all hook indexing, stage sizing, and update_state=2 commit args" {
    try std.testing.expectEqual(@as(usize, 13), SeqState.conv_layer_count);
    try std.testing.expectEqual(@as(usize, SeqState.conv_layer_count * SeqState.conv_ring_bytes), SeqState.conv_bytes);

    var seen_conv: usize = 0;
    for (0..C.layers) |li| {
        const idx = SeqState.convLayerIndex(li);
        const off = SeqState.convLayerOffset(li);
        const args = Runner.makeCommitConvArgs(0x1000_0000, 8, 0x2000_0000, li, 3);
        if (C.kinds[li] == .conv) {
            try std.testing.expectEqual(@as(?usize, seen_conv), idx);
            try std.testing.expectEqual(@as(?usize, seen_conv * SeqState.conv_ring_bytes), off);
            try std.testing.expect(args != null);
            const ca = args.?;
            try std.testing.expectEqual(@as(u32, 2), ca.update_state);
            try std.testing.expectEqual(@as(u32, 3), ca.m_tokens);
            try std.testing.expectEqual(@as(u32, C.conv_k), ca.ksize);
            try std.testing.expectEqual(@as(u64, 0x2000_0000 + seen_conv * SeqState.conv_ring_bytes), ca.state_va);
            try std.testing.expectEqual(@as(u64, 0x1000_0000 + seen_conv * 8 * SeqState.conv_bcx_row_bytes), ca.bcx_va);
            seen_conv += 1;
        } else {
            try std.testing.expectEqual(@as(?usize, null), idx);
            try std.testing.expectEqual(@as(?usize, null), off);
            try std.testing.expectEqual(@as(?abi.Hix2Lfm3ShortConvArgs, null), args);
        }
    }
    try std.testing.expectEqual(SeqState.conv_layer_count, seen_conv);
    try std.testing.expectEqual(@as(usize, 13 * 8 * 3 * C.hidden * 2), SeqState.convBcxStageBytes(8));
    try std.testing.expectEqual(@as(?abi.Hix2Lfm3ShortConvArgs, null), Runner.makeCommitConvArgs(0x1000_0000, 8, 0x2000_0000, 0, 0));
    try std.testing.expectEqual(@as(?abi.Hix2Lfm3ShortConvArgs, null), Runner.makeCommitConvArgs(0x1000_0000, 8, 0x2000_0000, 0, 9));
    try std.testing.expectEqual(@as(?u64, null), SeqState.convLayerBcxVa(0, 8, 0));
}

test "Lfm3 Metal 4 FITQ 2.0 kernel loading, rot_in/rot_out, gate_proj 16x2048, and dual SwiGLU parity" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const io = std.testing.io;
    const metallib_dir = "zig-out/metallib";
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/fitq2_metal.metallib", .{}) catch return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, metallib_dir ++ "/lfm3_block.metallib", .{}) catch return error.SkipZigTest;

    const a = std.testing.allocator;
    const metal_hal = @import("../../hal/metal_hal.zig");
    const hi2_v6 = @import("../../loader/hi2_v6.zig");
    const mctx = try metal_hal.MetalHal.create(a);
    const dev = mctx.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const k = try loadKernels(a, io, dev, metallib_dir);
    try std.testing.expect(k.fitq2.loaded);
    try std.testing.expect(k.fitq2.has_v4_split);
    const fk = k.fitq2.forCode(abi.HIX2_FITQ_CODE_V2_PLAIN8);
    const bn_fk = k.fitq2.forCodeBm64Bn128(abi.HIX2_FITQ_CODE_V2_PLAIN8);

    var arena = try arena_mod.VramArena.init(dev, 0, 32 * 1024 * 1024, .device_cached);
    defer arena.deinit(dev);

    const launchM = struct {
        fn go(d: hal.DeviceHAL, qh: hal.QueueHandle, s: *hal.Signal, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
            try d.submitKernelEx(qh, kd, grid, block, 0, std.mem.asBytes(&args), s, .{});
            try d.waitSignal(qh, s, 5_000_000_000);
        }
    }.go;

    // 1. plain8 rot_in=128 + rot_out=128 (m=1 sk4 + unrot, m=64 bm64_bn128 fused unrot, out_f32=1)
    {
        const M: u32 = 64;
        const R: u32 = 128;
        const K: u32 = 256;
        const k_blk: u32 = K / 128;
        const x_h = try a.alloc(u16, M * K);
        defer a.free(x_h);
        const w_u8 = try a.alloc(u8, R * K);
        defer a.free(w_u8);
        const w_sc = try a.alloc(f32, R);
        defer a.free(w_sc);
        util.common.fillDetF16(x_h, 0xA101, 0.04);
        for (0..R * K) |i| w_u8[i] = @as(u8, @bitCast(@as(i8, @intCast(@as(i32, @intCast((i * 11 + 5) % 199)) - 99)))) ^ 0x80;
        for (0..R) |r| w_sc[r] = 0.01 + 0.0003 * @as(f32, @floatFromInt(r));
        var isig: [K / 32]u32 = @splat(0xA55A_3CC3);
        var osig: [R / 32]u32 = @splat(0x33CC_55AA);

        const x_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try arena.allocUpload(dev, w_u8, 256);
        const wsc_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(w_sc), 256);
        const isig_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(&isig), 256);
        const osig_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(&osig), 256);
        const xi8_d = try arena.alloc(M * K, 256);
        const xsc_d = try arena.alloc(M * k_blk * 4, 256);
        const xsum_d = try arena.alloc(M * k_blk * 4, 256);
        const out_d = try arena.alloc(M * R * 4, 256);
        const desc = abi.Hix2FitqDesc{
            .qdata_va = w_d.va,
            .eff_scale_va = wsc_d.va,
            .sign_in_va = isig_d.va,
            .out_signs_va = osig_d.va,
            .r_total = R,
            .k_cols = K,
            .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
            .rot_in = 128,
            .rot_out = 128,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_OUT_ROT,
            .pad = .{ 0, 0 },
        };
        const desc_d = try arena.allocUpload(dev, std.mem.asBytes(&desc), 64);

        try launchM(dev, q, &sig, k.fitq2.quant_a8_blk128, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_d.va,
            .sign_in_va = isig_d.va,
            .out_i8_va = xi8_d.va,
            .out_sc_va = xsc_d.va,
            .out_sum_va = xsum_d.va,
            .n_rows = M,
            .k_cols = K,
            .rot_in = 128,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        });
        const xi8_h = try a.alloc(i8, M * K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, M * k_blk);
        defer a.free(xsc_h);
        try arena.copyOut(dev, std.mem.sliceAsBytes(xi8_h), xi8_d);
        try arena.copyOut(dev, std.mem.sliceAsBytes(xsc_h), xsc_d);

        const ref_f32 = try a.alloc(f32, M * R);
        defer a.free(ref_f32);
        var tile_r: [128]f64 = undefined;
        for (0..M) |m| {
            for (0..R) |r| {
                var acc: f64 = 0.0;
                for (0..k_blk) |b| {
                    var dot: i64 = 0;
                    for (0..128) |ci| {
                        const col = b * 128 + ci;
                        dot += @as(i64, xi8_h[m * K + col]) * (@as(i64, w_u8[r * K + col]) - 128);
                    }
                    acc += @as(f64, @floatFromInt(dot)) * @as(f64, xsc_h[m * k_blk + b]);
                }
                tile_r[r] = acc * @as(f64, w_sc[r]);
            }
            hi2_v6.fwhtTileInplaceF64(&tile_r, 128);
            for (0..R) |r| {
                const bit = (osig[r >> 5] >> @intCast(r & 31)) & 1;
                ref_f32[m * R + r] = @floatCast(if (bit != 0) -tile_r[r] else tile_r[r]);
            }
        }

        const got_f32 = try a.alloc(f32, M * R);
        defer a.free(got_f32);
        try launchM(dev, q, &sig, fk.gemv_a8_cta_sk4, .{ R / 64, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .desc_va = desc_d.va,
            .router_ids_va = 0,
            .out_va = out_d.va,
            .m_tokens = 1,
            .out_stride = R,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
        try launchM(dev, q, &sig, k.fitq2.unrot_out, .{ 1, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqUnrotOutArgs{
            .y_va = out_d.va,
            .out_signs_va = osig_d.va,
            .descs_va = desc_d.va,
            .eids_va = 0,
            .n_rows = 1,
            .n_cols = R,
            .rot_out = 128,
            .out_stride = R,
            .expert_mod = 1,
            .is_f32 = 1,
        });
        try arena.copyOut(dev, std.mem.sliceAsBytes(got_f32[0..R]), out_d);
        try std.testing.expect(!util.common.compareF32(got_f32[0..R], ref_f32[0..R]).exceedsRel(1.0e-3));

        try launchM(dev, q, &sig, bn_fk.gemm_a8_bm64_bn128, .{ M / 64, R / 128, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqGemmA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_d.va,
            .out_va = out_d.va,
            .pairs = M,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 1,
            .out_f32 = 1,
            .split_k = abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT,
        });
        try arena.copyOut(dev, std.mem.sliceAsBytes(got_f32), out_d);
        try std.testing.expect(!util.common.compareF32(got_f32, ref_f32).exceedsRel(1.0e-3));

        // 2. Dual SwiGLU quant at LFM3 inter_size = 7680 with rot_out=128 and w2.rot_in=128.
        const gu_h = try a.alloc(u16, 2 * 2 * C.inter);
        defer a.free(gu_h);
        util.common.fillDetF16(gu_h, 0xB202, 0.05);
        const gu_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(gu_h), 256);
        const d_i8 = try arena.alloc(2 * C.inter, 256);
        const d_sc = try arena.alloc(2 * (C.inter / 128) * 4, 256);
        const d_sm = try arena.alloc(2 * (C.inter / 128) * 4, 256);
        var w2_desc = desc;
        w2_desc.k_cols = C.inter;
        w2_desc.rot_in = 128;
        w2_desc.sign_in_va = 0;
        const w2_desc_d = try arena.allocUpload(dev, std.mem.asBytes(&w2_desc), 64);
        try launchM(dev, q, &sig, k.fitq2.swiglu_quant_a8_blk128_dual, .{ 2, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqSwigluDualQuantA8Args{
            .gate_up_va = gu_d.va,
            .gate_desc_va = desc_d.va,
            .up_desc_va = desc_d.va,
            .w2_desc_va = w2_desc_d.va,
            .out_i8_va = d_i8.va,
            .out_sc_va = d_sc.va,
            .out_sum_va = d_sm.va,
            .n_pairs = 2,
            .k_cols = C.inter,
            .gate_up_stride = 2 * C.inter,
            ._pad = 0,
        });
        var sc_chk: [C.inter / 128]f32 = undefined;
        try arena.copyOut(dev, std.mem.sliceAsBytes(&sc_chk), d_sc);
        for (sc_chk) |sv| try std.testing.expect(std.math.isFinite(sv) and sv >= 0.0);
    }

    // 3. gate_proj (16x2048) with rot_out=16.
    {
        const R: u32 = 16;
        const K: u32 = C.hidden;
        const k_blk: u32 = K / 128;
        const x_h = try a.alloc(u16, K);
        defer a.free(x_h);
        const w_u8 = try a.alloc(u8, R * K);
        defer a.free(w_u8);
        const w_sc = try a.alloc(f32, R);
        defer a.free(w_sc);
        util.common.fillDetF16(x_h, 0xC303, 0.03);
        for (0..R * K) |i| w_u8[i] = @as(u8, @bitCast(@as(i8, @intCast(@as(i32, @intCast((i * 7 + 3) % 127)) - 63)))) ^ 0x80;
        for (0..R) |r| w_sc[r] = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
        var osig: [1]u32 = .{0x5A3C};
        const x_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try arena.allocUpload(dev, w_u8, 256);
        const wsc_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(w_sc), 256);
        const osig_d = try arena.allocUpload(dev, std.mem.sliceAsBytes(&osig), 256);
        const xi8_d = try arena.alloc(K, 256);
        const xsc_d = try arena.alloc(k_blk * 4, 256);
        const xsum_d = try arena.alloc(k_blk * 4, 256);
        const out_d = try arena.alloc(R * 4, 256);
        const desc = abi.Hix2FitqDesc{
            .qdata_va = w_d.va,
            .eff_scale_va = wsc_d.va,
            .sign_in_va = 0,
            .out_signs_va = osig_d.va,
            .r_total = R,
            .k_cols = K,
            .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
            .rot_in = 1,
            .rot_out = 16,
            .flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_OUT_ROT,
            .pad = .{ 0, 0 },
        };
        const desc_d = try arena.allocUpload(dev, std.mem.asBytes(&desc), 64);
        try launchM(dev, q, &sig, k.fitq2.quant_a8_blk128, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_d.va,
            .sign_in_va = 0,
            .out_i8_va = xi8_d.va,
            .out_sc_va = xsc_d.va,
            .out_sum_va = xsum_d.va,
            .n_rows = 1,
            .k_cols = K,
            .rot_in = 1,
            .x_stride = 0,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
            ._pad = 0,
        });
        try launchM(dev, q, &sig, fk.gemv_a8, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2FitqGemvA8Args{
            .x_i8_va = xi8_d.va,
            .x_sc_va = xsc_d.va,
            .x_sum_va = xsum_d.va,
            .desc_va = desc_d.va,
            .router_ids_va = 0,
            .out_va = out_d.va,
            .m_tokens = 1,
            .out_stride = R,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
        try launchM(dev, q, &sig, k.fitq2.unrot_out, .{ 1, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2FitqUnrotOutArgs{
            .y_va = out_d.va,
            .out_signs_va = osig_d.va,
            .descs_va = desc_d.va,
            .eids_va = 0,
            .n_rows = 1,
            .n_cols = R,
            .rot_out = 16,
            .out_stride = R,
            .expert_mod = 1,
            .is_f32 = 1,
        });
        const xi8_h = try a.alloc(i8, K);
        defer a.free(xi8_h);
        const xsc_h = try a.alloc(f32, k_blk);
        defer a.free(xsc_h);
        try arena.copyOut(dev, std.mem.sliceAsBytes(xi8_h), xi8_d);
        try arena.copyOut(dev, std.mem.sliceAsBytes(xsc_h), xsc_d);
        var tile16: [16]f64 = undefined;
        for (0..R) |r| {
            var acc: f64 = 0.0;
            for (0..k_blk) |b| {
                var dot: i64 = 0;
                for (0..128) |ci| {
                    const col = b * 128 + ci;
                    dot += @as(i64, xi8_h[col]) * (@as(i64, w_u8[r * K + col]) - 128);
                }
                acc += @as(f64, @floatFromInt(dot)) * @as(f64, xsc_h[b]);
            }
            tile16[r] = acc * @as(f64, w_sc[r]);
        }
        hi2_v6.fwhtTileInplaceF64(&tile16, 16);
        var ref16: [16]f32 = undefined;
        for (0..R) |r| {
            const bit = (osig[0] >> @intCast(r)) & 1;
            ref16[r] = @floatCast(if (bit != 0) -tile16[r] else tile16[r]);
        }
        var got16: [16]f32 = undefined;
        try arena.copyOut(dev, std.mem.sliceAsBytes(&got16), out_d);
        try std.testing.expect(!util.common.compareF32(&got16, &ref16).exceedsRel(1.0e-3));
    }
}

fn testKernelDesc(sym: u64) hal.KernelDesc {
    return .{
        .module_idx = 0,
        .symbol_ptr = sym,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
    };
}

test "lfm3 unified hi4 fused dispatch selects exact kernel and geometry" {
    var k: Kernels = undefined;
    k = std.mem.zeroes(Kernels);
    k.hi4_act_prep = testKernelDesc(1);
    k.hi4_gemm_g32 = testKernelDesc(2);
    k.hi4_gemm_g32_asym = testKernelDesc(3);
    k.hi4_gemm_g128 = testKernelDesc(4);
    k.hi4_gemm_g128_asym = testKernelDesc(5);
    k.hi4_gemm_g128_128x128 = testKernelDesc(6);

    var h = Hi4Mat{
        .wq = 1,
        .s1 = 2,
        .s2 = 3,
        .sumq = 4,
        .signs = 5,
        .rows = 128,
        .k = 512,
        .group = 128,
        .had_block = 128,
    };
    try std.testing.expect(Runner.canUseHi4Fused(&k, h, 128, 512, true));
    const sel_r3 = Runner.selectHi4GemmKernel(&k, h, 128, true).?;
    try std.testing.expectEqual(@as(u32, 128), sel_r3.bm);
    try std.testing.expectEqual(@as(u32, 512), sel_r3.threads);
    try std.testing.expectEqual(@as(u64, 6), sel_r3.kern.symbol_ptr);

    const sel_r2 = Runner.selectHi4GemmKernel(&k, h, 128, false).?;
    try std.testing.expectEqual(@as(u32, 64), sel_r2.bm);
    try std.testing.expectEqual(@as(u32, 256), sel_r2.threads);
    try std.testing.expectEqual(@as(u64, 4), sel_r2.kern.symbol_ptr);

    h.use_asym_zp = true;
    try std.testing.expectEqual(@as(u64, 5), Runner.selectHi4GemmKernel(&k, h, 128, true).?.kern.symbol_ptr);

    h.group = 32;
    h.use_asym_zp = false;
    const sel_g32 = Runner.selectHi4GemmKernel(&k, h, 64, true).?;
    try std.testing.expectEqual(@as(u32, 64), sel_g32.bm);
    try std.testing.expectEqual(@as(u32, 256), sel_g32.threads);
    try std.testing.expectEqual(@as(u64, 2), sel_g32.kern.symbol_ptr);

    h.use_asym_zp = true;
    try std.testing.expectEqual(@as(u64, 3), Runner.selectHi4GemmKernel(&k, h, 64, true).?.kern.symbol_ptr);

    k.hi4_gemv_g32 = testKernelDesc(12);
    k.hi4_gemv_g32_asym = testKernelDesc(13);
    k.hi4_gemv_g128 = testKernelDesc(14);
    k.hi4_gemv_g128_asym = testKernelDesc(15);
    h.use_asym_zp = false;
    const sel_gemv_g32 = Runner.selectHi4GemmKernel(&k, h, 4, true).?;
    try std.testing.expectEqual(@as(u32, 4), sel_gemv_g32.bm);
    try std.testing.expectEqual(@as(u32, 4), sel_gemv_g32.bn);
    try std.testing.expectEqual(@as(u32, 128), sel_gemv_g32.threads);
    try std.testing.expectEqual(@as(u64, 12), sel_gemv_g32.kern.symbol_ptr);
    h.use_asym_zp = true;
    try std.testing.expectEqual(@as(u64, 13), Runner.selectHi4GemmKernel(&k, h, 1, true).?.kern.symbol_ptr);
    h.group = 128;
    try std.testing.expectEqual(@as(u64, 15), Runner.selectHi4GemmKernel(&k, h, 8, true).?.kern.symbol_ptr);
    h.use_asym_zp = false;
    try std.testing.expectEqual(@as(u64, 14), Runner.selectHi4GemmKernel(&k, h, 1, false).?.kern.symbol_ptr);
    h.group = 32;

    // Unsupported K_out > 16, K % 256 != 0, group=16, or missing kernels fail closed.
    h.n_esc_cols = 17;
    try std.testing.expect(!Runner.canUseHi4Fused(&k, h, 64, 512, true));
    h.n_esc_cols = 16;
    try std.testing.expect(Runner.canUseHi4Fused(&k, h, 64, 512, true));
    try std.testing.expect(!Runner.canUseHi4Fused(&k, h, 64, 384, true));
    h.group = 16;
    try std.testing.expect(!Runner.canUseHi4Fused(&k, h, 64, 512, true));
    h.group = 32;
    var k_empty = std.mem.zeroes(Kernels);
    try std.testing.expect(!Runner.canUseHi4Fused(&k_empty, h, 64, 512, true));
}

test "loadHi4Meta loads canonical hi4_meta and read-only hi4_v2_meta alias" {
    var k: Kernels = undefined;
    k = std.mem.zeroes(Kernels);
    k.hi4_act_prep = testKernelDesc(1);
    k.hi4_gemm_g128 = testKernelDesc(4);
    k.hi4_gemm_g128_asym = testKernelDesc(5);
    k.hi4_gemm_g128_128x128 = testKernelDesc(6);
    k.hi4_gemm_g32 = testKernelDesc(2);
    k.hi4_gemm_g32_asym = testKernelDesc(3);

    const full_path = try std.fmt.allocPrint(std.testing.allocator, "/tmp/hix2_lfm3_hi4_meta_{d}.hix2pack", .{util.common.getPid()});
    defer std.testing.allocator.free(full_path);
    defer hix2pack.unlinkPath(std.testing.allocator, full_path);

    var meta_bytes: [16]u8 = undefined;
    std.mem.writeInt(u32, meta_bytes[0..4], 2, .little);
    std.mem.writeInt(u32, meta_bytes[4..8], HI4_FLAG_MIDRISE16 | HI4_FLAG_ASYM_ZP, .little);
    std.mem.writeInt(u32, meta_bytes[8..12], 64, .little);
    std.mem.writeInt(u32, meta_bytes[12..16], 128, .little);
    var meta_legacy_ver: [16]u8 = meta_bytes;
    std.mem.writeInt(u32, meta_legacy_ver[0..4], 0, .little);
    var meta_no_midrise: [16]u8 = meta_bytes;
    std.mem.writeInt(u32, meta_no_midrise[4..8], HI4_FLAG_ASYM_ZP, .little);
    const signs_bytes: [256]u8 = @splat(1);
    const items = [_]hix2pack.PackWriteItem{
        .{ .name = "canon.hi4_rot_signs", .dtype = .i8, .shape = &.{ 4, 64 }, .data = &signs_bytes },
        .{ .name = "canon.hi4_meta", .dtype = .u32, .shape = &.{4}, .data = &meta_bytes },
        .{ .name = "alias.hi4_rot_signs", .dtype = .i8, .shape = &.{ 4, 64 }, .data = &signs_bytes },
        .{ .name = "alias.hi4_v2_meta", .dtype = .u32, .shape = &.{4}, .data = &meta_bytes },
        .{ .name = "nometa.hi4_rot_signs", .dtype = .i8, .shape = &.{ 2, 128 }, .data = &signs_bytes },
    };
    _ = try hix2pack.writePackFile(std.testing.allocator, full_path, .{ .hidden_size = 256, .num_layers = 1, .vocab_size = 32 }, &items);

    var pack = try hix2pack.Hix2PackStream.open(std.testing.allocator, full_path, false, true);
    defer pack.deinit();

    // Canonical .hi4_meta loads.
    var h_canon = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 256, .group = 128 };
    try loadHi4Meta(std.testing.allocator, &pack, "canon", &h_canon);
    try std.testing.expect(h_canon.use_asym_zp);
    try std.testing.expectEqual(@as(u32, 64), h_canon.had_block);
    try std.testing.expect(Runner.canUseHi4Fused(&k, h_canon, 64, 256, true));
    try std.testing.expectEqual(@as(u64, 5), Runner.selectHi4GemmKernel(&k, h_canon, 64, true).?.kern.symbol_ptr);

    // Read-only alias .hi4_v2_meta also loads identically.
    var h_alias = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 256, .group = 128 };
    try loadHi4Meta(std.testing.allocator, &pack, "alias", &h_alias);
    try std.testing.expect(h_alias.use_asym_zp);
    try std.testing.expectEqual(@as(u32, 64), h_alias.had_block);
    try std.testing.expect(Runner.canUseHi4Fused(&k, h_alias, 64, 256, true));

    // Missing sidecar defaults to canonical midrise16 sym15 with had_block inferred from rot_signs.
    var h_nometa = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 256, .group = 32 };
    try loadHi4Meta(std.testing.allocator, &pack, "nometa", &h_nometa);
    try std.testing.expect(!h_nometa.use_asym_zp);
    try std.testing.expectEqual(@as(u32, 128), h_nometa.had_block);

    // Reject legacy version=0/1, missing midrise16 flag, mismatched group, invalid rot_signs, bad K.
    var bad_out = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 256, .group = 128 };
    try std.testing.expectError(error.UnsupportedHi4Version, parseHi4MetaBytes(&meta_legacy_ver, 128, 64, &bad_out));
    try std.testing.expectError(error.UnsupportedHi4Config, parseHi4MetaBytes(&meta_no_midrise, 128, 64, &bad_out));
    try std.testing.expectError(error.InvalidHi4Meta, parseHi4MetaBytes(&meta_bytes, 32, 64, &bad_out));
    try std.testing.expectError(error.InvalidHi4RotSignsShape, parseHi4MetaBytes(&meta_bytes, 128, 128, &bad_out));
    var bad_k = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 384, .group = 128 };
    try std.testing.expectError(error.InvalidHi4Shape, loadHi4Meta(std.testing.allocator, &pack, "canon", &bad_k));
    var bad_g = Hi4Mat{ .wq = 1, .s1 = 2, .s2 = 3, .sumq = 4, .signs = 5, .rows = 128, .k = 256, .group = 16 };
    try std.testing.expectError(error.UnsupportedHi4Group, loadHi4Meta(std.testing.allocator, &pack, "nometa", &bad_g));
}

/// Extends `hal.maxResidentCtasForKernel` with RDNA1/RDNA2 (gfx10xx) per-SIMD
/// SGPR file residency (800 SGPRs/SIMD, 16-SGPR allocation granule).
pub fn maxResidentCtasWithSgpr(
    gpu: hal.GpuInfo,
    block_threads: u32,
    lds_bytes: u32,
    kernel: hal.KernelDesc,
) u32 {
    const hal_res = hal.maxResidentCtasForKernel(gpu, block_threads, lds_bytes, kernel);
    if (hal.isRdna2GfxTarget(gpu.gfx_target) and kernel.sgpr_count > 0) {
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
        const wave_sz = @max(@as(u32, 1), if (kernel.wavefront_size > 0) kernel.wavefront_size else gpu.wave_size);
        const waves_per_cta = @max(@as(u32, 1), (block_threads + wave_sz - 1) / wave_sz);
        const aligned_sgprs = @max(@as(u32, 16), ((kernel.sgpr_count + 15) / 16) * 16);
        const waves_per_simd_sgpr = @min(@max(@as(u32, 1), gpu.max_waves_per_simd), 800 / aligned_sgprs);
        const ctas_per_cu = (simd_per_cu * waves_per_simd_sgpr) / waves_per_cta;
        return @min(hal_res, cu_count * ctas_per_cu);
    }
    return hal_res;
}

test "maxResidentCtasWithSgpr clamps gfx10xx megakernel residency by SGPRs" {
    const v620 = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 144,
        .simd_per_cu = 2,
        .wave_size = 32,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .gfx_target = 100300,
    };
    const rdna1 = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 72,
        .simd_per_cu = 2,
        .wave_size = 32,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .gfx_target = 100101,
    };
    const xtx = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 192,
        .simd_per_cu = 2,
        .wave_size = 32,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .gfx_target = 110000,
    };
    const k96 = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 1,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .sgpr_count = 96,
        .vgpr_count = 128,
        .wavefront_size = 32,
    };
    const k107 = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 1,
        .kernarg_size = 0,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .sgpr_count = 107,
        .vgpr_count = 128,
        .wavefront_size = 32,
    };

    try std.testing.expectEqual(@as(u32, 144), maxResidentCtasWithSgpr(v620, 256, 0, k96));
    try std.testing.expectEqual(@as(u32, 72), maxResidentCtasWithSgpr(v620, 256, 0, k107));
    try std.testing.expectEqual(@as(u32, 72), maxResidentCtasWithSgpr(rdna1, 256, 0, k96));
    try std.testing.expectEqual(@as(u32, 36), maxResidentCtasWithSgpr(rdna1, 256, 0, k107));
    try std.testing.expectEqual(@as(u32, 192), maxResidentCtasWithSgpr(xtx, 256, 0, k107));
}

test {
    _ = hi2_v7_loader;
}
