const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const solospec_adapter = @import("../../loader/solospec_adapter.zig");
const vocab_head = @import("../../loader/vocab_head.zig");
const ggml_quant = @import("../../loader/ggml_quant.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const qsa_ws = @import("qsa_ws.zig");
const dense_gemm = @import("../dense_gemm.zig");
const hi2_v6_twopass = @import("../hi2_v6_twopass.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const prof_mod = @import("../../sched/prof.zig");
const cpu_moe = @import("../../cpu/moe_expert.zig");
const cpu_tail = @import("../../cpu/cpu_tail.zig");
const step_pipeline = @import("../../sched/step_pipeline.zig");
const sparse_bypass = @import("../../sched/sparse_bypass.zig");
const pp_plan = @import("../../sched/pp_plan.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const moe_adaptive_skip = @import("../moe_adaptive_skip.zig");
const hi2_cache_hint = @import("../../gpu/hi2_cache_hint.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;
const q_sys = types.q_sys;
const SharedStage = types.SharedStage;
const Qwen4RankView = weights.Qwen4RankView;

const Hix2V6UnrotOut128Args = extern struct {
    in_va: u64,
    out_va: u64,
    row_scale_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    seed: u32,
    is_f32: u32,
    out_stride: u32,
};

pub const Hix2Qwen4MoeSwigluFwhtV6Args = abi.Hix2Qwen4MoeSwigluFwhtV6Args;

comptime {
    if (@sizeOf(Hix2V6UnrotOut128Args) != 48) @compileError("Hix2V6UnrotOut128Args size mismatch");
    if (@sizeOf(Hix2Qwen4MoeSwigluFwhtV6Args) != 112) @compileError("Hix2Qwen4MoeSwigluFwhtV6Args size mismatch");
}

fn v5InputQuantMatches(a: types.V5WeightHandle, b: types.V5WeightHandle) bool {
    if (a.version != b.version) return false;
    if (a.isV7()) {
        return a.v7_desc0.k_cols == b.v7_desc0.k_cols and
            a.v7_desc0.rot_in == b.v7_desc0.rot_in and
            a.desc0.col_off == b.desc0.col_off and
            a.desc0.inv_col_scale_va == b.desc0.inv_col_scale_va and
            a.v7_desc0.col_seed == b.v7_desc0.col_seed and
            a.v7_desc0.k_out == b.v7_desc0.k_out and
            (a.v7_desc0.k_out == 0 or a.v7_desc0.out_idx_va == b.v7_desc0.out_idx_va);
    }
    if (a.isGgml()) return a.kCols() == b.kCols();
    if (a.isFitq()) {
        return a.isFitq2() == b.isFitq2() and
            a.fitq_desc0.k_cols == b.fitq_desc0.k_cols and
            a.fitq_desc0.rot_in == b.fitq_desc0.rot_in and
            a.fitq_desc0.sign_in_va == b.fitq_desc0.sign_in_va;
    }
    return a.desc0.k_cols == b.desc0.k_cols and
        a.desc0.rot_in == b.desc0.rot_in and
        a.desc0.col_off == b.desc0.col_off and
        a.desc0.inv_col_scale_va == b.desc0.inv_col_scale_va and
        (!a.isV6() or a.v6_desc0.col_seed == b.v6_desc0.col_seed);
}

fn canUseGdnFwhtOut(out_vh: types.V5WeightHandle, lora_out: bool, vdim: u32, d_v: u32) bool {
    if (lora_out or vdim > 4096 or d_v != 128) return false;
    if (out_vh.isV7()) {
        return out_vh.v7_desc0.rot_in == 128 and out_vh.v7_desc0.k_cols == vdim;
    }
    if (out_vh.isFitq2()) {
        return out_vh.fitq_desc0.rot_in == 128 and out_vh.fitq_desc0.k_cols == vdim;
    }
    return !out_vh.isFitq() and out_vh.desc0.rot_in == 128 and out_vh.desc0.k_cols == vdim;
}

fn canUseV5CtaSk4(device: hal.DeviceHAL, dev_idx: u32, m_tokens: u32, r_total: u32, k_cols: u32) bool {
    const max_m: u32 = if (hal.isRdna3PlusGfxTarget(device.gfxTarget(@intCast(dev_idx)))) 8 else 4;
    return m_tokens > 0 and m_tokens <= max_m and k_cols >= 512 and r_total <= 16384 and ((r_total + 63) / 64) >= 8;
}

fn chooseV5GemvSplitK(m_tokens: u32, r_total: u32, k_cols: u32) u32 {
    if (m_tokens == 0 or m_tokens > 4 or k_cols < 1024) return 1;
    const g_r = (r_total + 63) / 64;
    var sk: u32 = if (g_r <= 32) 4 else if (g_r <= 64) 2 else 1;
    while (sk > 1 and @as(u64, sk) * m_tokens * r_total > hi2_v5.V5_SPLITK_MAX_ELEMS) {
        sk /= 2;
    }
    return sk;
}

fn deviceCuCount(device: hal.DeviceHAL, dev_idx: u32) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    return if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
}

const DenseGemmKind = enum { v5, v6 };

const DenseGemmCfg = struct {
    bm: u32,
    sk: u32,
};

fn archIdFromGfxTarget(gfx_target: u32) arch_spec.ArchId {
    return arch_spec.archIdFromGfxTarget(gfx_target);
}

var qwen4_dlc_bypass_mode_cached = std.atomic.Value(u8).init(0);

fn qwen4DlcBypassMode() hi2_cache_hint.DlcBypassMode {
    const cached = qwen4_dlc_bypass_mode_cached.load(.acquire);
    if (cached != 0) return @fromBackingInt(@intCast(cached - 1));
    const mode = hi2_cache_hint.parseDlcBypassMode(
        if (std.c.getenv("HIX2_KIR_DLC_BYPASS")) |raw| std.mem.sliceTo(raw, 0) else null,
    );
    qwen4_dlc_bypass_mode_cached.store(@as(u8, @backingInt(mode)) + 1, .release);
    return mode;
}

fn computeV6GemvUseSlcQuantWithMode(
    gfx_target: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    bpw_x16: u32,
    mode: hi2_cache_hint.DlcBypassMode,
) u32 {
    const spec = arch_spec.specForGfxTarget(gfx_target);
    return hi2_cache_hint.hi2V6CacheHintBitsWithMode(
        spec,
        m_tokens,
        arch_spec.useSlcForMatrix(spec, m_tokens, 16, r_total, k_cols, bpw_x16, false),
        mode,
    );
}

fn computeV6GemvUseSlcQuant(gfx_target: u32, m_tokens: u32, r_total: u32, k_cols: u32, bpw_x16: u32) u32 {
    return computeV6GemvUseSlcQuantWithMode(gfx_target, m_tokens, r_total, k_cols, bpw_x16, qwen4DlcBypassMode());
}

fn computeV6GemvUseSlc(gfx_target: u32, cu_count: u32, m_tokens: u32, r_total: u32, k_cols: u32) u32 {
    _ = cu_count;
    return computeV6GemvUseSlcQuant(gfx_target, m_tokens, r_total, k_cols, 128);
}

fn chooseDenseSplitKForBm(
    kind: DenseGemmKind,
    bm: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
    is_rdna2: bool,
) u32 {
    const nchunks: u32 = switch (kind) {
        .v5 => k_cols / 128,
        .v6 => k_cols / 16,
    };
    switch (kind) {
        .v5 => if (nchunks < 8) return 1,
        .v6 => if (nchunks < 16 or k_cols < 512) return 1,
    }
    const gx = (m_tokens + bm - 1) / bm;
    const g_r = (r_total + 63) / 64;
    const gy: u32 = switch (kind) {
        .v5 => if (is_rdna2 and bm == 64 and (k_cols & 127) == 0) (r_total + 127) / 128 else (g_r + 3) / 4,
        .v6 => g_r,
    };
    const ctas = gx * gy;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 2;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 8 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (nchunks >= sk * 4 and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

const Bn128KernelSel = struct { kern: hal.KernelDesc, nt: u32 };

fn selectV5Bn128Kernel(
    ks: *const types.Qwen4Kernels,
    d0: *const abi.Hix2Hi2V5Desc,
    bm: u32,
    sk: u32,
    is_rdna2: bool,
) ?Bn128KernelSel {
    if (!is_rdna2 or bm != 64) return null;
    if (d0.k_cols == 0 or (d0.k_cols & 127) != 0) return null;
    return .{
        .kern = if (sk > 1) ks.v5_gemm_a8_bm64_bn128_splitk else ks.v5_gemm_a8_bm64_bn128,
        .nt = 256,
    };
}

fn selectV6Bn128Kernel(
    ks: *const types.Qwen4Kernels,
    d0: *const abi.Hix2Hi2V6Desc,
    bm: u32,
    sk: u32,
) ?Bn128KernelSel {
    if (sk != 1) return null;
    if (bm != 64 and bm != 32) return null;
    const bk = d0.blk_k;
    if (!(bk == 0 or (bk >= 128 and (bk & 127) == 0))) return null;
    if (d0.r_total < 128 or (d0.r_total & 127) != 0) return null;
    const is_soa = (d0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
    const nt: u32 = if (bm == 64) 256 else 128;
    if (!is_soa) {
        return .{ .kern = if (bm == 64) ks.v6_gemm_a8_bm64_bn128 else ks.v6_gemm_a8_bm32_bn128, .nt = nt };
    }
    return switch (d0.uniform_cid) {
        23 => .{ .kern = if (bm == 64) ks.v6_gemm_a8_bm64_bn128_plain8 else ks.v6_gemm_a8_bm32_bn128_plain8, .nt = nt },
        9 => .{ .kern = if (bm == 64) ks.v6_gemm_a8_bm64_bn128_cid9 else ks.v6_gemm_a8_bm32_bn128_cid9, .nt = nt },
        else => null,
    };
}

fn chooseDenseGemmConfig(
    kind: DenseGemmKind,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
    is_rdna2: bool,
) DenseGemmCfg {
    if (m_tokens <= 16) {
        return .{
            .bm = 16,
            .sk = chooseDenseSplitKForBm(kind, 16, m_tokens, r_total, k_cols, cu_count, max_partial_elems, is_rdna2),
        };
    }
    const g_r = (r_total + 63) / 64;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (m_tokens >= 48) {
        const gx64 = (m_tokens + 63) / 64;
        const ctas64: u32 = switch (kind) {
            .v5 => if (is_rdna2 and (k_cols & 127) == 0) gx64 * ((r_total + 127) / 128) else gx64 * ((g_r + 3) / 4),
            .v6 => gx64 * g_r,
        };
        const sk64 = chooseDenseSplitKForBm(kind, 64, m_tokens, r_total, k_cols, cu_count, max_partial_elems, is_rdna2);
        const threshold: u32 = switch (kind) {
            .v5 => cu_count,
            .v6 => eff_cu,
        };
        if (ctas64 * sk64 >= threshold) {
            return .{ .bm = 64, .sk = sk64 };
        }
    }
    return .{
        .bm = 32,
        .sk = chooseDenseSplitKForBm(kind, 32, m_tokens, r_total, k_cols, cu_count, max_partial_elems, is_rdna2),
    };
}

fn v5DenseUsesSplitK(device: hal.DeviceHAL, dev_idx: u32, vh: types.V5WeightHandle, m_tokens: u32) bool {
    if (vh.isV6() or vh.isV7() or vh.isGgml() or vh.isFitq()) return false;
    const d0 = vh.desc0;
    if (canUseV5CtaSk4(device, dev_idx, m_tokens, d0.r_total, d0.k_cols)) return false;
    if (m_tokens <= 4) {
        return chooseV5GemvSplitK(m_tokens, d0.r_total, d0.k_cols) > 1;
    }
    const is_rdna2 = hal.isRdna2GfxTarget(device.gfxTarget(@intCast(dev_idx)));
    const cfg = chooseDenseGemmConfig(
        .v5,
        m_tokens,
        d0.r_total,
        d0.k_cols,
        deviceCuCount(device, dev_idx),
        hi2_v5.V5_SPLITK_MAX_ELEMS,
        is_rdna2,
    );
    return cfg.sk > 1;
}

fn submitDenseExWithMode(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    allow_tiled: bool,
    opts: hal.DispatchOpts,
) !void {
    const use_tiled_dense = allow_tiled and ((m_tokens > 32) or (m_tokens >= 12 and self.cfg.max_chunk > 32));
    if (use_tiled_dense and n_rows >= 32 and (k_cols & 7) == 0) {
        const seg = [_]abi.Hix2DenseGemmSeg{.{
            .x_va = x_va,
            .w_va = w_va,
            .out_va = out_va,
            .g_begin = 0,
            .g_end = 0,
            .n_rows = n_rows,
            .ldx = k_cols,
            .ldo = n_rows,
            .out_f32 = 0,
        }};
        _ = try submitDenseExSplitK(self, rk, m_tokens, k_cols, &seg, null, opts);
        return;
    }
    if (rk.k.is_metal and m_tokens >= 32 and n_rows >= 1 and n_rows <= 4 and
        rk.k.dense_gemm.smalln_f16 != null and (k_cols & 7) == 0 and ((x_va | w_va) & 15) == 0)
    {
        const ga_sn = abi.Hix2DenseGemvArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_f16_va = out_va,
            .out_f32_va = 0,
            .m_tokens = m_tokens,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .use_slc = 1,
        };
        try self.device.submitKernelEx(rk.q, rk.k.dense_gemm.smalln_f16.?, .{ (m_tokens + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ga_sn), null, opts);
        return;
    }
    if (rk.k.is_metal and m_tokens >= 2 and m_tokens <= 8 and n_rows >= 256 and
        rk.k.dense_gemv_m8_r2 != null and (n_rows & 7) == 0 and (k_cols & 7) == 0 and
        ((x_va | w_va) & 15) == 0)
    {
        const ga_r2 = abi.Hix2DenseGemvArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_f16_va = out_va,
            .out_f32_va = 0,
            .m_tokens = m_tokens,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .use_slc = 1,
        };
        try self.device.submitKernelEx(rk.q, rk.k.dense_gemv_m8_r2.?, .{ n_rows / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ga_r2), null, opts);
        return;
    }
    try dense_gemm.submitGemv(
        self.device,
        rk.q,
        @intCast(rk.dev_idx),
        .{
            .dense_gemv = rk.k.dense_gemv,
            // Intentionally keep dense_gemv_smalln unset on qwen4: TP=2 ABBA showed
            // dense_gemv_m8 outperforms smalln on Qwen4 GDN/MoE projections.
            .dense_gemv_m8 = rk.k.dense_gemv_m8,
        },
        x_va,
        w_va,
        out_va,
        m_tokens,
        n_rows,
        k_cols,
        false,
        opts,
    );
}

pub fn submitDenseEx(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitDenseExWithMode(self, rk, x_va, w_va, out_va, m_tokens, n_rows, k_cols, true, opts);
}

fn submitDenseExSplitK(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
    k_cols: u32,
    segs: []const abi.Hix2DenseGemmSeg,
    silu_scale: ?f32,
    opts: hal.DispatchOpts,
) !dense_gemm.LaunchResult {
    return dense_gemm.submitExWithSplitK(
        self.device,
        rk.q,
        rk.dev_idx,
        rk.k.dense_gemm,
        m_tokens,
        k_cols,
        segs,
        false,
        .{ .va = rk.scratch.dense_sk_partial.va, .bytes = rk.scratch.dense_sk_partial.size },
        silu_scale,
        opts,
    );
}

fn submitV5FwhtQuantArgs(
    self: anytype,
    rk: Qwen4RankView,
    fq_args: abi.Hix2FwhtQuantI8Args,
    opts: hal.DispatchOpts,
) !void {
    const tiles = fq_args.k_cols >> 7;
    if (!rk.k.is_metal and fq_args.n_rows > 1 and tiles > 0 and tiles <= 4) {
        const rows_per_cta = 8 / tiles;
        const grid_x = (fq_args.n_rows + rows_per_cta - 1) / rows_per_cta;
        try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant_multirow, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
        return;
    }
    try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ fq_args.n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
}

pub fn submitV5FwhtQuant(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    opts: hal.DispatchOpts,
) !void {
    _ = try submitV5FwhtQuantPad(self, rk, x_va, vh, out_i8_va, out_sc_va, m_tokens, false, opts);
}

pub fn submitV5FwhtQuantPad(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    allow_kcache_pad: bool,
    opts: hal.DispatchOpts,
) !u32 {
    if (vh.isV7()) {
        const kv7 = rk.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
        const m7 = vh.v7_mat0 orelse return error.MissingHi2V7Mat;
        if (m7.k_out > 0) return error.UnsupportedHi2V7OutlierStrip;
        const out_stride = if (allow_kcache_pad) hi2_v7_loader.paddedFwhtStrideIfEligible(kv7, m7, m_tokens) else m7.cols;
        try hi2_v7_loader.launchFwhtQuantI8WithColOffAndStride(
            self.device,
            rk.q,
            kv7,
            x_va,
            m7.inv_col_scale_va,
            out_i8_va,
            out_sc_va,
            m_tokens,
            m7.cols,
            out_stride,
            m7.rot_in,
            m7.col_off,
            m7.col_seed,
            opts,
        );
        return out_stride;
    }
    const d0 = vh.desc0;
    const fq_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_va,
        .inv_col_scale_va = d0.inv_col_scale_va,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = d0.k_cols,
        .rot_in = d0.rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = d0.col_off,
        .seed = if (vh.isV6()) vh.v6_desc0.col_seed else abi.HIX2_SEED_COL,
    };
    try submitV5FwhtQuantArgs(self, rk, fq_args, opts);
    return d0.k_cols;
}

fn canUseGgmlCtaSk4(m_tokens: u32, r_total: u32, k_cols: u32) bool {
    return m_tokens > 0 and m_tokens <= 4 and k_cols >= 512 and r_total <= 16384 and ((r_total + 63) / 64) >= 4;
}

fn fitqCodeBpwX16(code: u32) u32 {
    return switch (code) {
        abi.HIX2_FITQ_CODE_FQ0P5 => 8,
        abi.HIX2_FITQ_CODE_FQ0P75 => 12,
        abi.HIX2_FITQ_CODE_FQ1 => 16,
        abi.HIX2_FITQ_CODE_FQ1P25 => 20,
        abi.HIX2_FITQ_CODE_FQ1P5 => 24,
        abi.HIX2_FITQ_CODE_FQ1P75 => 28,
        abi.HIX2_FITQ_CODE_FQ2 => 32,
        abi.HIX2_FITQ_CODE_FQ2P5 => 40,
        abi.HIX2_FITQ_CODE_FQ3 => 48,
        abi.HIX2_FITQ_CODE_FQ3P5 => 56,
        abi.HIX2_FITQ_CODE_FQ4 => 64,
        abi.HIX2_FITQ_CODE_FQ4P5 => 72,
        abi.HIX2_FITQ_CODE_FQ5 => 80,
        abi.HIX2_FITQ_CODE_FQ5P5 => 88,
        abi.HIX2_FITQ_CODE_FQ6 => 96,
        abi.HIX2_FITQ_CODE_PLAIN8, abi.HIX2_FITQ_CODE_V2_PLAIN8 => 128,
        abi.HIX2_FITQ_CODE_T2 => 32,
        abi.HIX2_FITQ_CODE_T2P5 => 40,
        abi.HIX2_FITQ_CODE_T3 => 48,
        abi.HIX2_FITQ_CODE_T3P5 => 56,
        abi.HIX2_FITQ_CODE_T4 => 64,
        abi.HIX2_FITQ_CODE_T5 => 80,
        abi.HIX2_FITQ_CODE_T6 => 96,
        else => 64,
    };
}

fn fitq2MaskAllV4(vh: types.V5WeightHandle) bool {
    const mask: u32 = if (vh.fitq_code_mask != 0)
        vh.fitq_code_mask
    else if (vh.fitq_desc0.code < 32)
        (@as(u32, 1) << @intCast(vh.fitq_desc0.code))
    else
        0;
    return mask != 0 and (mask & ~(FITQ2_V4_LO_CODE_MASK | FITQ2_V4_HI_CODE_MASK)) == 0;
}

const FITQ2_V4_LO_CODE_MASK: u32 = ((@as(u32, 1) << 7) - 1) << abi.HIX2_FITQ_CODE_FQ1P75;
const FITQ2_V4_HI_CODE_MASK: u32 = ((@as(u32, 1) << 3) - 1) << abi.HIX2_FITQ_CODE_FQ5;

/// Returns dynamic LDS bytes for FITQ 2.0 blk128 activation quant kernels.
/// `fitq2_metal.metal` declares static `threadgroup float tg_buf[4096]`, so Metal passes 0.
fn fitq2QuantLdsBytes(is_metal: bool, max_rot: u32) u32 {
    return if (is_metal) 0 else fitq_loader_common.quantDynLdsBytes(max_rot);
}

fn fitqUseSlcForTarget(
    is_metal: bool,
    spec: arch_spec.ArchSpec,
    is_v2: bool,
    m_tokens: u32,
    tile_bm: u32,
    r_total: u32,
    k_cols: u32,
    code: u32,
    expert_mod: u32,
    is_moe: bool,
    model_vram_bytes: u64,
) u32 {
    // Metal lacks AMD Infinity Cache / MALL; `specForGfxTarget(METAL_GFX_TARGET)` falls back to gfx1200.
    if (is_metal) return 0;
    return fitqUseSlc(spec, is_v2, m_tokens, tile_bm, r_total, k_cols, code, expert_mod, is_moe, model_vram_bytes);
}

fn fitqUseSlc(
    spec: arch_spec.ArchSpec,
    is_v2: bool,
    m_tokens: u32,
    tile_bm: u32,
    r_total: u32,
    k_cols: u32,
    code: u32,
    expert_mod: u32,
    is_moe: bool,
    model_vram_bytes: u64,
) u32 {
    // RDNA1 (gfx1011) has no Infinity Cache / MALL; keep use_slc=0 on FITQ 2.0.
    if (is_v2 and spec.l3_infinity_cache_mb == 0) return 0;
    const bpw_x16 = if (is_v2) fitqCodeBpwX16(code) else 64;
    const stream = if (is_moe)
        arch_spec.useSlcForMoe(spec, m_tokens, expert_mod, r_total, k_cols, bpw_x16)
    else if (is_v2 and m_tokens <= 8)
        arch_spec.useSlcForMatrixInModel(spec, m_tokens, tile_bm, r_total, k_cols, bpw_x16, false, model_vram_bytes)
    else
        arch_spec.useSlcForMatrix(spec, m_tokens, tile_bm, r_total, k_cols, bpw_x16, m_tokens > 1);
    return if (stream) 1 else 0;
}

fn chooseFitq2Bm16SmallMSplitK(
    blk_k: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const n_kb: u32 = k_cols / blk_k;
    if (n_kb < 4 or k_cols < 512) return 1;
    const ctas: u32 = (r_total + 127) / 128;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 8;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 16 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (n_kb >= sk and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

fn chooseBlockedGemmSplitK(
    blk_k: u32,
    bm: u32,
    bn: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const n_kb: u32 = k_cols / blk_k;
    if (n_kb < 4 or k_cols < 512) return 1;
    const gx: u32 = (m_tokens + bm - 1) / bm;
    const g_r: u32 = (r_total + bn - 1) / bn;
    const ctas: u32 = gx * g_r;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 2;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 8 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (n_kb >= sk * 2 and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

fn chooseBlockedDenseSplitK(
    blk_k: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const bm: u32 = if (m_tokens <= 16) 16 else 32;
    const bn: u32 = if (m_tokens <= 16) 128 else 64;
    return chooseBlockedGemmSplitK(blk_k, bm, bn, m_tokens, r_total, k_cols, cu_count, max_partial_elems);
}

fn chooseGgmlDenseSplitK(
    kind: ggml_quant.GgmlKind,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    return chooseBlockedDenseSplitK(kind.blkElems(), m_tokens, r_total, k_cols, cu_count, max_partial_elems);
}

pub fn submitGgmlQuantA8(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    out_i8_va: u64,
    out_sc_va: u64,
    out_sum_va: u64,
    n_rows: u32,
    k_cols: u32,
    swiglu_mode: u32,
    x_stride: u32,
    opts: hal.DispatchOpts,
) !void {
    if (n_rows == 0 or k_cols == 0) return;
    if (!rk.k.ggml.loaded) return error.MissingKernelModule;
    const args = abi.Hix2GgmlQuantA8Args{
        .x_va = x_va,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .out_sum_va = out_sum_va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .swiglu_mode = swiglu_mode,
        .x_stride = x_stride,
    };
    const qx: u32 = (k_cols / 4 + 255) / 256;
    try self.device.submitKernelEx(rk.q, rk.k.ggml.quant_a8, .{ qx, n_rows, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

const GgmlMoeMatmulMode = enum { routed_gemv, grouped_gemv, sorted_gemm, sorted_gemm_bm16, sorted_gemm_bm64 };

fn submitGgmlMoeMatmul(
    self: anytype,
    rk: Qwen4RankView,
    vh: types.V5WeightHandle,
    mode: GgmlMoeMatmulMode,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    rids_va: u64,
    out_va: u64,
    pairs: u32,
    x_src_div: u32,
    out_stride: u32,
    expert_mod: u32,
    moe_grid_x: u32,
    opts: hal.DispatchOpts,
) !void {
    const kk = rk.k.ggml.forKind(vh.ggml_kind);
    const r_total = vh.rTotal();
    const k_cols = vh.kCols();
    const g_r: u32 = (r_total + 63) / 64;
    const use_sk4: bool = (k_cols >= 512 and r_total <= 16384);
    const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
    const ggml_slc: u32 = if (if (rids_va != 0)
        arch_spec.useSlcForMoe(spec, pairs / @max(@as(u32, 1), x_src_div), expert_mod, r_total, k_cols, 72)
    else
        arch_spec.useSlcForMatrix(spec, pairs, 4, r_total, k_cols, 72, pairs > 1)) 1 else 0;
    switch (mode) {
        .routed_gemv => {
            const args = abi.Hix2GgmlGemvA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_sum_va = x_sum_va,
                .desc_va = vh.descs.va,
                .router_ids_va = rids_va,
                .out_va = out_va,
                .m_tokens = pairs,
                .out_stride = out_stride,
                .expert_mod = expert_mod,
                .x_src_div = x_src_div,
                .out_f32 = 0,
                .use_slc = ggml_slc,
            };
            try self.device.submitKernelEx(
                rk.q,
                if (use_sk4) kk.gemv_a8_cta_sk4 else kk.gemv_a8,
                .{ g_r, pairs, 1 },
                .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                opts,
            );
        },
        .grouped_gemv => {
            const args = abi.Hix2GgmlGemvA8GroupedArgs{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_sum_va = x_sum_va,
                .desc_va = vh.descs.va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .out_va = out_va,
                .out_stride = out_stride,
                .out_f32 = 0,
                .use_slc = ggml_slc,
                .x_is_pid = if (x_src_div == 1) 1 else 0,
            };
            try self.device.submitKernelEx(
                rk.q,
                if (use_sk4) kk.gemv_a8_cta_sk4_grouped else kk.gemv_a8_grouped,
                .{ g_r, pairs, 1 },
                .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                opts,
            );
        },
        .sorted_gemm, .sorted_gemm_bm16, .sorted_gemm_bm64 => {
            const is_bm16 = (mode == .sorted_gemm_bm16);
            const is_bm64 = (mode == .sorted_gemm_bm64);
            const args = abi.Hix2GgmlGemmA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_sum_va = x_sum_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .descs_va = vh.descs.va,
                .out_va = out_va,
                .pairs = pairs,
                .x_src_div = x_src_div,
                .out_stride = out_stride,
                .expert_mod = expert_mod,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernelEx(
                rk.q,
                if (is_bm16) kk.gemm_a8_bm16 else if (is_bm64) kk.gemm_a8_bm64 else kk.gemm_a8,
                .{ moe_grid_x, if (is_bm16) (r_total + 127) / 128 else g_r, 1 },
                .{ if (is_bm64) @as(u32, 256) else 128, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                opts,
            );
        },
    }
}

pub fn submitFitqQuantA8(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_i8_va: u64,
    out_sc_va: u64,
    out_sum_va: u64,
    n_rows: u32,
    k_cols: u32,
    x_stride: u32,
    opts: hal.DispatchOpts,
) !void {
    if (n_rows == 0) return;
    if (vh.isFitq2()) {
        if (!rk.k.fitq2.loaded) return error.MissingKernelModule;
        const args = abi.Hix2FitqQuantA8Blk128Args{
            .x_va = x_va,
            .sign_in_va = vh.fitq_desc0.sign_in_va,
            .out_i8_va = out_i8_va,
            .out_sc_va = out_sc_va,
            .out_sum_va = out_sum_va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .rot_in = vh.fitq_desc0.rot_in,
            .x_stride = x_stride,
            .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        };
        const q_lds: u32 = fitq2QuantLdsBytes(rk.k.is_metal, vh.fitq_desc0.rot_in);
        try self.device.submitKernelEx(rk.q, rk.k.fitq2.quant_a8_blk128, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, q_lds, std.mem.asBytes(&args), null, opts);
        return;
    }
    if (!rk.k.fitq.loaded) return error.MissingKernelModule;
    const args = abi.Hix2FitqQuantA8Args{
        .x_va = x_va,
        .sign_in_va = vh.fitq_desc0.sign_in_va,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .out_sum_va = out_sum_va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .rot_in = vh.fitq_desc0.rot_in,
        .x_stride = x_stride,
    };
    try self.device.submitKernelEx(rk.q, rk.k.fitq.quant_a8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

fn submitFitqMoeMatmul(
    self: anytype,
    rk: Qwen4RankView,
    vh: types.V5WeightHandle,
    mode: GgmlMoeMatmulMode,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    rids_va: u64,
    out_va: u64,
    m_tokens: u32,
    pairs: u32,
    x_src_div: u32,
    out_stride: u32,
    expert_mod: u32,
    moe_grid_x: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitFitqMoeMatmulEx(self, rk, vh, mode, x_i8_va, x_sc_va, x_sum_va, rids_va, out_va, m_tokens, pairs, x_src_div, out_stride, expert_mod, moe_grid_x, opts, null);
}

fn submitFitqMoeMatmulEx(
    self: anytype,
    rk: Qwen4RankView,
    vh: types.V5WeightHandle,
    mode: GgmlMoeMatmulMode,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    rids_va: u64,
    out_va: u64,
    m_tokens: u32,
    pairs: u32,
    x_src_div: u32,
    out_stride: u32,
    expert_mod: u32,
    moe_grid_x: u32,
    opts: hal.DispatchOpts,
    out_fused_unrot: ?*bool,
) !void {
    if (out_fused_unrot) |p| p.* = false;
    if (pairs == 0) return;
    const is_v2 = vh.isFitq2();
    if (if (is_v2) !rk.k.fitq2.loaded else !rk.k.fitq.loaded) return error.MissingKernelModule;
    const fd0 = vh.fitq_desc0;
    const g_r = (fd0.r_total + 63) / 64;
    const use_sk4 = if (mode == .grouped_gemv)
        (fd0.k_cols >= 512 and fd0.r_total <= 16384 and g_r >= 4)
    else
        canUseGgmlCtaSk4(m_tokens, fd0.r_total, fd0.k_cols);
    const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
    const gemv_m_tok = if (rids_va != 0) pairs / @max(@as(u32, 1), x_src_div) else pairs;
    const routed_expert_mod = if (rk.w.sh.moe_ep and rk.w.sh.moe_ep_world > 1)
        fitqPackedExpertMod(rk, rk.w.mc.n_routed_experts)
    else
        expert_mod;
    var mask: u32 = if (vh.fitq_code_mask != 0) vh.fitq_code_mask else (@as(u32, 1) << @intCast(fd0.code));
    const can_fuse_bm64_unrot: bool = blk_fu: {
        if (out_fused_unrot == null) break :blk_fu false;
        if (!(mode == .sorted_gemm_bm64 and is_v2 and rk.k.is_metal and vh.fitq_has_out_rot and
            fd0.rot_out == 128 and (fd0.r_total & 127) == 0 and (out_stride & 3) == 0 and
            (fd0.k_cols & 127) == 0 and self.device.gpuInfo(@intCast(rk.dev_idx)).has_nax))
        {
            break :blk_fu false;
        }
        var chk_m = mask;
        while (chk_m != 0) {
            const c_bit: u32 = @intCast(@ctz(chk_m));
            chk_m &= chk_m - 1;
            const c_fk = rk.k.fitq2.forCode(c_bit);
            if (!c_fk.has_bm64_bn128) break :blk_fu false;
        }
        break :blk_fu true;
    };
    if (can_fuse_bm64_unrot) {
        if (out_fused_unrot) |p| p.* = true;
    }
    const use_bm32_bn64_v4 = mode == .sorted_gemm and is_v2 and !rk.k.is_metal and
        rk.k.fitq2.has_v4_split and rk.k.fitq2.v4_lo_bm32_bn64 != null and rk.k.fitq2.v4_hi_bm32_bn64 != null;
    const use_v4_for_mode = is_v2 and rk.k.fitq2.has_v4_split and
        (mode == .routed_gemv or mode == .grouped_gemv or use_bm32_bn64_v4);
    const use_bm16_wave32 = mode == .sorted_gemm_bm16 and is_v2 and rk.k.fitq2.has_v4_split and
        rk.k.fitq2.bm16_wave32 != null and types.Fitq2Kernels.canUseBm16Wave32(self.tp_world, x_i8_va, fd0.k_cols, fd0.r_total, out_stride);
    const v4_lo_mask: u32 = if (use_v4_for_mode or use_bm16_wave32) (mask & FITQ2_V4_LO_CODE_MASK) else 0;
    const v4_hi_mask: u32 = if (use_v4_for_mode) (mask & FITQ2_V4_HI_CODE_MASK) else 0;
    var dispatch_v4_lo = if (use_bm32_bn64_v4) (v4_lo_mask != 0) else (@popCount(v4_lo_mask) > 1);
    var dispatch_v4_hi = if (use_bm32_bn64_v4) (v4_hi_mask != 0) else (@popCount(v4_hi_mask) > 1);
    if (dispatch_v4_lo) mask &= ~v4_lo_mask;
    if (dispatch_v4_hi) mask &= ~v4_hi_mask;
    var first_launch = true;
    while (dispatch_v4_lo or dispatch_v4_hi or mask != 0) {
        var use_v4_lo = false;
        var use_v4_hi = false;
        const cid: u32 = if (dispatch_v4_lo) blk_c: {
            dispatch_v4_lo = false;
            use_v4_lo = true;
            break :blk_c @intCast(31 - @clz(v4_lo_mask));
        } else if (dispatch_v4_hi) blk_c: {
            dispatch_v4_hi = false;
            use_v4_hi = true;
            break :blk_c @intCast(31 - @clz(v4_hi_mask));
        } else blk_c: {
            const c: u32 = @ctz(mask);
            mask &= mask - 1;
            break :blk_c c;
        };
        const fk = if (use_v4_lo)
            rk.k.fitq2.v4_lo
        else if (use_v4_hi)
            rk.k.fitq2.v4_hi
        else if (is_v2)
            rk.k.fitq2.forCode(cid)
        else
            rk.k.fitq.forCode(cid);
        const fitq_slc = fitqUseSlcForTarget(rk.k.is_metal, spec, is_v2, gemv_m_tok, 4, fd0.r_total, fd0.k_cols, cid, expert_mod, rids_va != 0, 0);
        const launch_opts = if (first_launch) opts else q_par;
        first_launch = false;
        switch (mode) {
            .routed_gemv => {
                const args = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .x_sum_va = x_sum_va,
                    .desc_va = vh.descs.va,
                    .router_ids_va = rids_va,
                    .out_va = out_va,
                    .m_tokens = pairs,
                    .out_stride = out_stride,
                    .expert_mod = routed_expert_mod,
                    .x_src_div = x_src_div,
                    .out_f32 = 0,
                    .use_slc = fitq_slc,
                };
                const use_routed_t1_sk16 = rk.k.is_metal and is_v2 and use_v4_lo and use_sk4 and
                    fd0.r_total <= 1024 and (fd0.r_total & 15) == 0 and fd0.k_cols >= 2048 and
                    fk.gemv_a8_t1_sk16_routed != null;
                const use_routed_t2_sk8 = !use_routed_t1_sk16 and rk.k.is_metal and is_v2 and use_sk4 and fd0.r_total <= 16384 and fd0.k_cols >= 512 and fk.gemv_a8_cta_sk8_t2 != null;
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_routed_t1_sk16) fk.gemv_a8_t1_sk16_routed.? else if (use_routed_t2_sk8) fk.gemv_a8_cta_sk8_t2.? else if (use_sk4) fk.gemv_a8_cta_sk4 else fk.gemv_a8,
                    .{ if (use_routed_t1_sk16) fd0.r_total / 16 else if (use_routed_t2_sk8) (fd0.r_total + 31) / 32 else g_r, pairs, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&args),
                    null,
                    launch_opts,
                );
            },
            .grouped_gemv => {
                const args = abi.Hix2FitqGemvA8GroupedArgs{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .x_sum_va = x_sum_va,
                    .desc_va = vh.descs.va,
                    .groups_va = rk.scratch.cta.va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .out_va = out_va,
                    .out_stride = out_stride,
                    .out_f32 = 0,
                    .use_slc = fitq_slc,
                    .x_is_pid = if (x_src_div == 1) 1 else 0,
                };
                if (use_v4_lo and types.Fitq2Kernels.canUseGroupedWave32(@intCast(self.tp_world), m_tokens, pairs, fd0.k_cols, fd0.r_total, out_stride)) {
                    if (rk.k.fitq2.grouped_wave32) |kernel| {
                        try self.device.submitKernelEx(rk.q, kernel, .{ fd0.r_total / 32, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, launch_opts);
                        continue;
                    }
                }
                // On Metal FITQ 2.0, MChunk=4 (grouped_m4) halves register pressure & beats MMax=8 for M=4..8
                // (M=5 w13: sk8t2_m4 77.4us vs sk4_m8 85.4us, 1.10x; M=4 c=4 skips sk4_grouped_m4 2.7ms cliff).
                if (rk.k.is_metal and is_v2 and use_sk4 and m_tokens >= 4 and m_tokens <= 8 and fk.has_m4_m8) {
                    const use_sk8_t2_m4 = (fd0.r_total <= 1024 and (fd0.r_total & 31) == 0 and fk.gemv_a8_cta_sk8_t2_grouped_m4 != null);
                    const gk_m4 = if (use_sk8_t2_m4) fk.gemv_a8_cta_sk8_t2_grouped_m4.? else fk.gemv_a8_cta_sk4_grouped_m4;
                    try self.device.submitKernelEx(
                        rk.q,
                        gk_m4,
                        .{ if (use_sk8_t2_m4) fd0.r_total / 32 else g_r, pairs, 1 },
                        .{ 256, 1, 1 },
                        0,
                        std.mem.asBytes(&args),
                        null,
                        launch_opts,
                    );
                    continue;
                }
                const gk = fk.selectGroupedKernel(is_v2, use_sk4, m_tokens);
                std.debug.assert(gk.symbol_ptr != 0);
                try self.device.submitKernelEx(
                    rk.q,
                    gk,
                    .{ g_r, pairs, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&args),
                    null,
                    launch_opts,
                );
            },
            .sorted_gemm, .sorted_gemm_bm16, .sorted_gemm_bm64 => {
                const is_bm16 = (mode == .sorted_gemm_bm16);
                const is_bm64 = (mode == .sorted_gemm_bm64);
                const use_bn128 = is_v2 and is_bm64 and fk.has_bm64_bn128;
                const args = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .x_sum_va = x_sum_va,
                    .sorted_ids_va = rk.scratch.srt.va,
                    .cta_info_va = rk.scratch.cta.va,
                    .num_ctas_va = rk.scratch.ncta.va,
                    .descs_va = vh.descs.va,
                    .out_va = out_va,
                    .pairs = pairs,
                    .x_src_div = x_src_div,
                    .out_stride = out_stride,
                    .expert_mod = expert_mod,
                    .out_f32 = 0,
                    .split_k = if (can_fuse_bm64_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                };
                const use_v4_bm32_bn64_launch = use_bm32_bn64_v4 and (use_v4_lo or use_v4_hi);
                const kern = if (use_bm16_wave32 and use_v4_lo)
                    rk.k.fitq2.bm16_wave32.?
                else if (use_v4_bm32_bn64_launch)
                    (if (use_v4_lo) rk.k.fitq2.v4_lo_bm32_bn64.? else rk.k.fitq2.v4_hi_bm32_bn64.?)
                else if (is_bm16)
                    fk.gemm_a8_bm16
                else if (use_bn128)
                    (if (rk.k.is_metal and (fd0.k_cols & 127) == 0 and fk.gemm_a8_bm64_bn128_bk128 != null)
                        fk.gemm_a8_bm64_bn128_bk128.?
                    else
                        fk.gemm_a8_bm64_bn128)
                else if (is_bm64)
                    fk.gemm_a8_bm64
                else
                    fk.gemm_a8;
                try self.device.submitKernelEx(
                    rk.q,
                    kern,
                    .{ moe_grid_x, if (is_bm16 or use_bn128) (fd0.r_total + 127) / 128 else g_r, 1 },
                    .{ if (is_bm64 or use_v4_bm32_bn64_launch) @as(u32, 256) else 128, 1, 1 },
                    0,
                    std.mem.asBytes(&args),
                    null,
                    launch_opts,
                );
            },
        }
    }
}

pub const V5DenseMatmulOp = struct {
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64 = 0,
    x_raw_va: u64 = 0,
    vh: types.V5WeightHandle,
    out_va: u64,
    out_stride: u32,
    x_stride: u32 = 0,
    out_f32: bool = false,
    apply_unrot: bool = false,
};

fn makeV5GemvArgs(
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    use_slc: u32,
) abi.Hix2V5GemvA8Args {
    const slc_flags = arch_spec.v5GemvUseSlcFlags((use_slc & 1) != 0, (use_slc & 2) != 0, vh.isV6() and util.env.isKirPrefetchEnabled()) |
        (if (vh.isV6()) (use_slc & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL) else 0);
    return dense_gemm.makeV5GemvArgs(x_i8_va, x_sc_va, vh.descs.va, 0, out_va, m_tokens, out_stride, 1, 1, out_f32, slc_flags);
}

fn makeV5GemmArgs(
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    split_k: u32,
) abi.Hix2V5GemmA8Args {
    var mm = dense_gemm.makeV5GemmArgs(x_i8_va, x_sc_va, 0, 0, 0, vh.descs.va, out_va, m_tokens, 1, out_stride, 1, out_f32, split_k);
    mm.out_f32 = arch_spec.v5GemmOutF32Flags(out_f32, vh.isV6() and util.env.isKirPrefetchEnabled());
    return mm;
}

fn makeV5SplitKReduceArgs(
    partial_va: u64,
    row_scale_va: u64,
    x_sc_va: u64,
    out_va: u64,
    m_tokens: u32,
    r_total: u32,
    out_stride: u32,
    split_k: u32,
    out_f32: bool,
) abi.Hix2V5SplitKReduceArgs {
    return dense_gemm.makeV5SplitKReduceArgs(partial_va, row_scale_va, x_sc_va, out_va, m_tokens, r_total, out_stride, split_k, out_f32);
}

fn submitTwoPassDecodeChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: hi2_v6_twopass.TwoPassPlan,
    slot_va: u64,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const ns = hi2_v6_twopass.chunkRowCount(plan, r0);
    const dec_args: abi.Hix2V6DecodeToI8Args = .{
        .desc_va = op.vh.descs.va,
        .out_i8_va = slot_va,
        .r0 = r0,
        .ns = ns,
        .n_kt = plan.n_kt,
        ._pad = 0,
    };
    const dec_kern = if (plan.is_soa_decode) rk.k.v6_decode_to_i8_soa else rk.k.v6_decode_to_i8_nosoa;
    const gx = hi2_v6_twopass.decodeGridX(ns, plan.n_kt, plan.is_soa_decode);
    try self.device.submitKernelEx(rk.q, dec_kern, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, opts);
}

fn submitTwoPassGemmChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: hi2_v6_twopass.TwoPassPlan,
    slot_va: u64,
    m_tokens: u32,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const ns = hi2_v6_twopass.chunkRowCount(plan, r0);
    const d6 = op.vh.v6_desc0;
    const split_k = plan.split_k;
    const out_va = if (split_k > 1)
        slot_va + plan.partial_off_bytes
    else
        hi2_v6_twopass.outVaOffset(op.out_va, r0, op.out_f32);
    const flags: u32 = (if (plan.apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0) |
        (if (op.out_f32) abi.HIX2_V6_PF_FLAG_OUT_F32 else 0);
    const pf_args: abi.Hix2V6PfDot4Args = .{
        .x_q_va = op.x_i8_va,
        .x_sc_va = op.x_sc_va,
        .w_i8_va = slot_va,
        .blk_scale_va = hi2_v6_twopass.blkScaleVa(d6.blk_scale_va, r0, plan.n_blk, plan.has_blk_scale),
        .row_scale_va = hi2_v6_twopass.rowScaleVa(d6.row_scale_va, r0, plan.apply_rs),
        .out_va = out_va,
        .M = m_tokens,
        .ns = ns,
        .K = plan.k_total,
        .out_stride = if (split_k > 1) ns else op.out_stride,
        .blk_k = plan.blk_k,
        .n_blk = plan.n_blk,
        .flags = flags,
        .split_k = split_k,
    };
    const pf_kern = if (plan.has_blk_scale)
        (if (split_k > 1) rk.k.v6_pf_dot4_64x128x64_blk_splitk else rk.k.v6_pf_dot4_64x128x64_blk)
    else
        (if (split_k > 1) rk.k.v6_pf_dot4_64x128x64_splitk else rk.k.v6_pf_dot4_64x128x64);
    const gx = hi2_v6_twopass.gemmGridX(m_tokens, ns);
    try self.device.submitKernelEx(rk.q, pf_kern, .{ gx, 1, split_k }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pf_args), null, opts);
}

fn submitTwoPassReduceChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: hi2_v6_twopass.TwoPassPlan,
    slot_va: u64,
    m_tokens: u32,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const ns = hi2_v6_twopass.chunkRowCount(plan, r0);
    const red_args = makeV5SplitKReduceArgs(
        slot_va + plan.partial_off_bytes,
        hi2_v6_twopass.rowScaleVa(op.vh.v6_desc0.row_scale_va, r0, plan.apply_rs),
        op.x_sc_va,
        hi2_v6_twopass.outVaOffset(op.out_va, r0, op.out_f32),
        m_tokens,
        ns,
        op.out_stride,
        plan.split_k,
        op.out_f32,
    );
    try self.device.submitKernelEx(
        rk.q,
        rk.k.v6_splitk_reduce,
        .{ (ns + 255) / 256, m_tokens, 1 },
        .{ 256, 1, 1 },
        0,
        std.mem.asBytes(&red_args),
        null,
        opts,
    );
}

fn submitFitq2TwoPassDecodeChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: fitq2_twopass.TwoPassPlan,
    slot_va: u64,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const fd0 = op.vh.fitq_desc0;
    const dec_kern = rk.k.fitq2.forCodeDecodeToI8(fd0.code) orelse return error.MissingKernelModule;
    const ns = fitq2_twopass.chunkRowCount(plan, r0);
    const dec_args: abi.Hix2Fitq2DecodeToI8Args = .{
        .desc_va = op.vh.descs.va,
        .out_i8_va = slot_va,
        .r0 = r0,
        .ns = ns,
        .n_kt = plan.n_kt,
        ._pad = 0,
    };
    if (rk.k.fitq2.has_metal_nax_twopass) {
        const gx = fitq2_twopass.metalDecodeGridX(plan.n_kt);
        const gy = fitq2_twopass.metalDecodeGridY(ns);
        try self.device.submitKernelEx(rk.q, dec_kern, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, opts);
    } else {
        const gx = fitq2_twopass.decodeGridX(ns, plan.n_kt);
        try self.device.submitKernelEx(rk.q, dec_kern, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null, opts);
    }
}

fn submitFitq2TwoPassGemmChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: fitq2_twopass.TwoPassPlan,
    slot_va: u64,
    m_tokens: u32,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const fd0 = op.vh.fitq_desc0;
    const ns = fitq2_twopass.chunkRowCount(plan, r0);
    const sk = plan.split_k;
    const fuse_unrot = plan.canFuseUnrot();
    if (rk.k.fitq2.has_metal_nax_twopass) {
        const use_bm64 = fitq2_twopass.metalUseBm64(m_tokens);
        const nt: u32 = if (use_bm64) 256 else 128;
        const can_split_unrot = use_bm64 and fuse_unrot and rk.k.fitq2.unrot_out.symbol_ptr != 0;
        const u_fitq = abi.Hix2FitqUnrotOutArgs{
            .y_va = fitq2_twopass.outVaOffset(op.out_va, r0, op.out_f32),
            .out_signs_va = fitq2_twopass.outSignsVa(fd0.out_signs_va, r0),
            .descs_va = 0,
            .eids_va = 0,
            .n_rows = m_tokens,
            .n_cols = ns,
            .rot_out = 128,
            .out_stride = op.out_stride,
            .expert_mod = 0,
            .is_f32 = @intFromBool(op.out_f32),
        };
        if (plan.n_chunk < plan.r_total) {
            const use_chunk_nounrot = use_bm64 and rk.k.fitq2.pf_nax_i8_chunk_bm64_bn128_nounrot != null;
            const ckern_opt = if (use_chunk_nounrot)
                rk.k.fitq2.pf_nax_i8_chunk_bm64_bn128_nounrot
            else if (use_bm64)
                rk.k.fitq2.pf_nax_i8_chunk_bm64_bn128
            else
                rk.k.fitq2.pf_nax_i8_chunk_bm32_bn128;
            if (ckern_opt) |ckern| {
                const flags: u32 = (if (op.out_f32) abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 else 0) |
                    (if (fuse_unrot and !use_chunk_nounrot) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0);
                const cm_args: abi.Hix2Fitq2I8GemmA8Args = .{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .w_i8_va = slot_va,
                    .eff_scale_va = fitq2_twopass.effScaleVa(fd0.eff_scale_va, r0),
                    .out_signs_va = if (fuse_unrot and !use_chunk_nounrot) fitq2_twopass.outSignsVa(fd0.out_signs_va, r0) else 0,
                    .out_va = fitq2_twopass.outVaOffset(op.out_va, r0, op.out_f32),
                    .M = m_tokens,
                    .ns = ns,
                    .K = plan.k_total,
                    .out_stride = op.out_stride,
                    .shift_c = plan.shift_c,
                    .unit = plan.unit,
                    .flags = flags,
                    .split_k = 1,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    ckern,
                    .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(ns), 1 },
                    .{ nt, 1, 1 },
                    0,
                    std.mem.asBytes(&cm_args),
                    null,
                    opts,
                );
                if (use_chunk_nounrot and can_split_unrot) {
                    try self.device.submitKernelEx(rk.q, rk.k.fitq2.unrot_out, .{ (ns + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&u_fitq), null, q_pipe);
                }
                return;
            }
        }
        // Splitting bm64 nounrot + unrot_out avoids tg_unrot register spill (228 vs 398 us, 1.74x on M5U).
        const use_bm64_nounrot = use_bm64 and rk.k.fitq2.pf_nax_i8_bm64_bn128_nounrot != null and (!fuse_unrot or can_split_unrot);
        const kern = if (use_bm64_nounrot)
            rk.k.fitq2.pf_nax_i8_bm64_bn128_nounrot.?
        else if (use_bm64)
            rk.k.fitq2.pf_nax_i8_bm64_bn128
        else if (fuse_unrot)
            rk.k.fitq2.pf_nax_i8_bm32_bn128_unrot
        else
            rk.k.fitq2.pf_nax_i8_bm32_bn128;
        const mm_args = abi.Hix2FitqGemmA8Args{
            .x_i8_va = op.x_i8_va,
            .x_sc_va = op.x_sc_va,
            .x_sum_va = op.x_sum_va,
            .sorted_ids_va = slot_va,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = op.vh.descs.va,
            .out_va = op.out_va,
            .pairs = m_tokens,
            .x_src_div = 1,
            .out_stride = op.out_stride,
            .expert_mod = 1,
            .out_f32 = @intFromBool(op.out_f32),
            .split_k = if (fuse_unrot and !use_bm64_nounrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
        };
        try self.device.submitKernelEx(
            rk.q,
            kern,
            .{ fitq2_twopass.metalGemmGridX(m_tokens), fitq2_twopass.metalGemmGridY(ns), 1 },
            .{ nt, 1, 1 },
            0,
            std.mem.asBytes(&mm_args),
            null,
            opts,
        );
        if (use_bm64_nounrot and can_split_unrot) {
            try self.device.submitKernelEx(rk.q, rk.k.fitq2.unrot_out, .{ (ns + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&u_fitq), null, q_pipe);
        }
        return;
    }
    const out_va = if (sk > 1)
        slot_va + plan.partial_off_bytes
    else
        fitq2_twopass.outVaOffset(op.out_va, r0, op.out_f32);
    const flags: u32 = (if (op.out_f32) abi.HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 else 0) |
        (if (fuse_unrot) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0);
    const mm_args: abi.Hix2Fitq2I8GemmA8Args = .{
        .x_i8_va = op.x_i8_va,
        .x_sc_va = op.x_sc_va,
        .x_sum_va = op.x_sum_va,
        .w_i8_va = slot_va,
        .eff_scale_va = fitq2_twopass.effScaleVa(fd0.eff_scale_va, r0),
        .out_signs_va = if (fuse_unrot) fitq2_twopass.outSignsVa(fd0.out_signs_va, r0) else 0,
        .out_va = out_va,
        .M = m_tokens,
        .ns = ns,
        .K = plan.k_total,
        .out_stride = if (sk > 1) ns else op.out_stride,
        .shift_c = plan.shift_c,
        .unit = plan.unit,
        .flags = flags,
        .split_k = sk,
    };
    const kern = if (sk > 1) rk.k.fitq2.i8_gemm_a8_bm64_bn128_splitk else rk.k.fitq2.i8_gemm_a8_bm64_bn128;
    try self.device.submitKernelEx(
        rk.q,
        kern,
        .{ fitq2_twopass.gemmGridX(m_tokens), fitq2_twopass.gemmGridY(ns), sk },
        .{ 256, 1, 1 },
        0,
        std.mem.asBytes(&mm_args),
        null,
        opts,
    );
}

fn submitFitq2TwoPassReduceChunk(
    self: anytype,
    rk: Qwen4RankView,
    op: V5DenseMatmulOp,
    plan: fitq2_twopass.TwoPassPlan,
    slot_va: u64,
    m_tokens: u32,
    r0: u32,
    opts: hal.DispatchOpts,
) !void {
    const fd0 = op.vh.fitq_desc0;
    const ns = fitq2_twopass.chunkRowCount(plan, r0);
    const out_va = fitq2_twopass.outVaOffset(op.out_va, r0, op.out_f32);
    const eff_va = fitq2_twopass.effScaleVa(fd0.eff_scale_va, r0);
    if (plan.fuse_unrot) {
        const ur_args: abi.Hix2FitqSplitKReduceUnrotArgs = .{
            .partial_va = slot_va + plan.partial_off_bytes,
            .eff_scale_va = eff_va,
            .out_signs_va = fitq2_twopass.outSignsVa(fd0.out_signs_va, r0),
            .out_va = out_va,
            .m_tokens = m_tokens,
            .r_total = ns,
            .out_stride = op.out_stride,
            .split_k = plan.split_k,
            .rot_out = fd0.rot_out,
            .out_f32 = @intFromBool(op.out_f32),
        };
        try self.device.submitKernelEx(
            rk.q,
            rk.k.fitq2.splitk_reduce_unrot,
            .{ (ns + 511) / 512, m_tokens, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&ur_args),
            null,
            opts,
        );
    } else {
        const red_args = makeV5SplitKReduceArgs(
            slot_va + plan.partial_off_bytes,
            eff_va,
            0,
            out_va,
            m_tokens,
            ns,
            op.out_stride,
            plan.split_k,
            op.out_f32,
        );
        try self.device.submitKernelEx(
            rk.q,
            rk.k.fitq2.splitk_reduce,
            .{ (ns + 255) / 256, m_tokens, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&red_args),
            null,
            opts,
        );
    }
}

pub fn submitV5DenseMatmulGroup(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
    ops: []const V5DenseMatmulOp,
    first_opts: hal.DispatchOpts,
) !void {
    _ = try submitV5DenseMatmulGroupUnrot(self, rk, m_tokens, ops, first_opts);
}

pub fn submitV5DenseMatmulGroupUnrot(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
    ops: []const V5DenseMatmulOp,
    first_opts: hal.DispatchOpts,
) ![types.v5_splitk_slots]bool {
    std.debug.assert(ops.len <= types.v5_splitk_slots);
    var sks: [types.v5_splitk_slots]u32 = @splat(1);
    var sk_is_v6: [types.v5_splitk_slots]bool = @splat(false);
    var sk_is_ggml: [types.v5_splitk_slots]bool = @splat(false);
    var sk_is_fitq: [types.v5_splitk_slots]bool = @splat(false);
    var sk_is_fitq2: [types.v5_splitk_slots]bool = @splat(false);
    var sk_apply_unrot: [types.v5_splitk_slots]bool = @splat(false);
    var fused_unrot: [types.v5_splitk_slots]bool = @splat(false);
    var any_splitk = false;
    var tp_plans: [types.v5_splitk_slots]?hi2_v6_twopass.TwoPassPlan = @splat(null);
    var fq2_tp_plans: [types.v5_splitk_slots]?fitq2_twopass.TwoPassPlan = @splat(null);
    var any_twopass = false;
    var any_fq2_twopass = false;
    const cu_count = deviceCuCount(self.device, rk.dev_idx);
    const fq2_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
    const fq2_min_code = fitq2_twopass.minCodeForArch(fq2_spec.has_wmma_i8);
    const SelfT = std.meta.Child(@TypeOf(self));
    const tp_enabled = if (@hasField(SelfT, "twopass_pf_enabled")) self.twopass_pf_enabled else false;
    const tp_min_m: u32 = if (@hasField(SelfT, "twopass_pf_min_m")) self.twopass_pf_min_m else hi2_v6_twopass.DEFAULT_MIN_M;

    if (rk.k.fitq2.has_metal_nax_twopass and m_tokens >= fitq2_twopass.METAL_NAX_MIN_M) {
        const has_chunk_k = rk.k.fitq2.pf_nax_i8_chunk_bm64_bn128 != null and rk.k.fitq2.pf_nax_i8_chunk_bm32_bn128 != null;
        for (ops, 0..) |op, i| {
            if (op.vh.isFitq2() and op.vh.num_slices == 1) {
                const fd0 = op.vh.fitq_desc0;
                if (rk.k.fitq2.forCodeDecodeToI8(fd0.code) != null) {
                    const p_opt = fitq2_twopass.planMetalTwoPass(.{
                        .enabled = true,
                        .min_m = fitq2_twopass.METAL_NAX_MIN_M,
                        .min_code = abi.HIX2_FITQ_CODE_FQ0P5,
                        .m_tokens = m_tokens,
                        .r_total = fd0.r_total,
                        .k_total = fd0.k_cols,
                        .out_stride = op.out_stride,
                        .code = fd0.code,
                        .rot_out = fd0.rot_out,
                        .apply_unrot = op.apply_unrot,
                        .unit_bits = fd0.pad[0],
                        .eff_scale_va = fd0.eff_scale_va,
                        .out_signs_va = fd0.out_signs_va,
                        .scratch_bytes = rk.scratch.v5_splitk_partials[i].size,
                        .allow_chunk = has_chunk_k,
                    });
                    if (p_opt) |p| {
                        if (p.n_chunk == p.r_total or has_chunk_k) {
                            fq2_tp_plans[i] = p;
                            any_fq2_twopass = true;
                        }
                    }
                }
            }
        }
    } else if (m_tokens >= fitq2_twopass.DEFAULT_MIN_M and rk.k.fitq2.has_twopass) {
        for (ops, 0..) |op, i| {
            if (op.vh.isFitq2() and op.vh.num_slices == 1) {
                const fd0 = op.vh.fitq_desc0;
                if (rk.k.fitq2.forCodeDecodeToI8(fd0.code) != null) {
                    fq2_tp_plans[i] = fitq2_twopass.planTwoPass(.{
                        .enabled = true,
                        .min_m = fitq2_twopass.DEFAULT_MIN_M,
                        .min_code = fq2_min_code,
                        .m_tokens = m_tokens,
                        .r_total = fd0.r_total,
                        .k_total = fd0.k_cols,
                        .out_stride = op.out_stride,
                        .code = fd0.code,
                        .rot_out = fd0.rot_out,
                        .apply_unrot = op.apply_unrot,
                        .unit_bits = fd0.pad[0],
                        .eff_scale_va = fd0.eff_scale_va,
                        .out_signs_va = fd0.out_signs_va,
                        .scratch_bytes = rk.scratch.v5_splitk_partials[i].size,
                    });
                    if (fq2_tp_plans[i] != null) any_fq2_twopass = true;
                }
            }
        }
    }

    if (tp_enabled and m_tokens >= tp_min_m) {
        for (ops, 0..) |op, i| {
            if (op.vh.isV6() and op.vh.num_slices == 1) {
                const d6 = op.vh.v6_desc0;
                const n_kt = d6.k_cols / 16;
                const n_blk: u32 = if (d6.blk_k > 0) d6.k_cols / d6.blk_k else 0;
                const ucid: u8 = if (d6.uniform_cid >= 0 and d6.uniform_cid <= 255) @intCast(d6.uniform_cid) else 0xFF;
                tp_plans[i] = hi2_v6_twopass.planTwoPass(.{
                    .enabled = tp_enabled,
                    .min_m = tp_min_m,
                    .m_tokens = m_tokens,
                    .r_total = d6.r_total,
                    .k_total = d6.k_cols,
                    .n_kt = n_kt,
                    .is_soa = (d6.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0,
                    .apply_rs = (d6.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0,
                    .uniform_cid = ucid,
                    .blk_k = d6.blk_k,
                    .n_blk = n_blk,
                    .blk_scale_va = d6.blk_scale_va,
                    .row_scale_va = d6.row_scale_va,
                    .scratch_bytes = rk.scratch.v5_splitk_partials[i].size,
                });
                if (tp_plans[i] != null) any_twopass = true;
            }
        }
    }

    for (ops, 0..) |op, i| {
        const d0 = op.vh.desc0;
        const g_r = (d0.r_total + 63) / 64;
        const opts = if (i == 0) first_opts else q_par;
        if (op.vh.isV7()) {
            const kv7 = rk.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
            const m7 = op.vh.v7_mat0 orelse return error.MissingHi2V7Mat;
            const f32_sc = rk.scratch.v5_splitk_partials[i];
            try hi2_v7_loader.launchMatmulWithScratch(
                self.device,
                rk.q,
                kv7,
                m7,
                op.x_i8_va,
                op.x_sc_va,
                op.x_raw_va,
                op.out_va,
                f32_sc.va,
                f32_sc.size,
                m_tokens,
                op.out_stride,
                if (op.x_stride != 0) op.x_stride else m7.cols,
                m7.cols,
                op.out_f32,
                false,
                (m_tokens < 16) and (@as(u64, m7.rows) * @as(u64, m7.cols) >= 2 * 1024 * 1024),
                opts,
            );
            if (m7.rot_out == 128) fused_unrot[i] = true;
            continue;
        }
        if (op.vh.isGgml()) {
            if (!rk.k.ggml.loaded) return error.MissingKernelModule;
            const gd0 = op.vh.ggml_desc0;
            const kk = rk.k.ggml.forKind(op.vh.ggml_kind);
            if (m_tokens <= 4) {
                const use_sk4 = canUseGgmlCtaSk4(m_tokens, gd0.r_total, gd0.k_cols);
                const ggml_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
                const dv_args = abi.Hix2GgmlGemvA8Args{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .desc_va = op.vh.descs.va,
                    .router_ids_va = 0,
                    .out_va = op.out_va,
                    .m_tokens = m_tokens,
                    .out_stride = op.out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = @intFromBool(op.out_f32),
                    .use_slc = if (arch_spec.useSlcForMatrix(ggml_spec, m_tokens, 4, gd0.r_total, gd0.k_cols, 72, m_tokens > 1)) 1 else 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4) kk.gemv_a8_cta_sk4 else kk.gemv_a8,
                    .{ g_r, m_tokens, 1 },
                    .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&dv_args),
                    null,
                    opts,
                );
            } else {
                const sk = chooseGgmlDenseSplitK(op.vh.ggml_kind, m_tokens, gd0.r_total, gd0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS);
                sks[i] = sk;
                sk_is_ggml[i] = true;
                if (sk > 1) any_splitk = true;
                const is_bm16 = (m_tokens <= 16);
                const is_bm64 = (m_tokens > 32);
                const gx: u32 = if (is_bm16) 1 else if (is_bm64) (m_tokens + 63) / 64 else (m_tokens + 31) / 32;
                const gy: u32 = if (is_bm16) (gd0.r_total + 127) / 128 else g_r;
                const nt: u32 = if (is_bm64) 256 else 128;
                const kern = if (is_bm16)
                    (if (sk > 1) kk.gemm_a8_bm16_splitk else kk.gemm_a8_bm16)
                else if (is_bm64)
                    (if (sk > 1) kk.gemm_a8_bm64_splitk else kk.gemm_a8_bm64)
                else
                    (if (sk > 1) kk.gemm_a8_splitk else kk.gemm_a8);
                const mm_args = abi.Hix2GgmlGemmA8Args{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = op.vh.descs.va,
                    .out_va = if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = if (sk > 1) gd0.r_total else op.out_stride,
                    .expert_mod = 1,
                    .out_f32 = if (sk > 1) 1 else @intFromBool(op.out_f32),
                    .split_k = if (sk > 1) sk else 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    kern,
                    .{ gx, gy, if (sk > 1) sk else 1 },
                    .{ nt, 1, 1 },
                    0,
                    std.mem.asBytes(&mm_args),
                    null,
                    opts,
                );
            }
            continue;
        }
        if (op.vh.isFitq()) {
            const is_v2 = op.vh.isFitq2();
            if (if (is_v2) !rk.k.fitq2.loaded else !rk.k.fitq.loaded) return error.MissingKernelModule;
            if (fq2_tp_plans[i]) |plan| {
                if (plan.fuse_unrot) fused_unrot[i] = true;
                try submitFitq2TwoPassDecodeChunk(self, rk, op, plan, rk.scratch.v5_splitk_partials[i].va, 0, opts);
                continue;
            }
            const fd0 = op.vh.fitq_desc0;
            const fk = if (is_v2) rk.k.fitq2.forCode(fd0.code) else rk.k.fitq.forCode(fd0.code);
            // Only use multi-row GEMV (m4/m8, gy=1, no split-K) when N already saturates all CUs;
            // smaller-N projections need cta_sk4 (m<=4) or bm16_splitk (m=5..8) to saturate all CUs.
            // On Metal 4, t2_sk8 (32 rows/TG, 8-way split-K) keeps all 64 cores saturated for R<=16384
            // (and beats gemv_a8 on M=1 lm_head R=248320: 377.9us / 1,009 GB/s vs 406.9us / 937 GB/s).
            // For M=2..8 on fq6/fq5p5/fq5/fq4p5, nax8_gsk (BM=8, BN=32, BK=128) eliminates scalar char4->f32
            // FMA overhead (1.6-2.6x faster on M=4..8 dense & lm_head).
            // Silicon-tuned Metal 4 M=2..8 dense dispatch (M5U real fitq2_metal cold-DRAM sweep):
            // - Target ~512 TGs (8 TGs/core on 64-core M5U) with 128db (4-wave decode + double-buf, zero 2nd bar):
            //   - R=8192, K=2048 -> 128db sk=2 (fq6 25.29us/498GB/s vs gsk64 sk=8 30.11us, 1.19x; fq5p5 1.14x; 4x less partial_u).
            //   - R=4096, K=2048 -> 128db sk=4 (fq6 16.63us/378GB/s vs gsk64 sk=8 20.34us, 1.22x).
            //   - R<=2048, K>=2048 -> 128db sk=8 (2048x4096 unrot: 21.45us vs gsk64 26.52us, 1.24x).
            //   - K>=512 (incl. down_proj 2048x512) -> 128db sk=4.
            const nax8_sk: u32 = if (fd0.r_total >= 65536)
                1
            else if (fd0.r_total <= 8192 and fd0.k_cols >= 2048)
                (if (fd0.r_total >= 6144) @as(u32, 2) else if (fd0.r_total >= 3072) @as(u32, 4) else @as(u32, 8))
            else if (fd0.k_cols >= 512)
                4
            else
                1;
            const nax8_partial_bytes: u64 = @as(u64, nax8_sk) * m_tokens * fd0.r_total * 4;
            const nax8_b32: u32 = (fd0.r_total + 31) / 32;
            const nax8_b128: u32 = fd0.r_total / 128;
            const nax8_can_unrot: bool = nax8_sk > 1 and op.apply_unrot and fd0.rot_out == 128 and
                (fd0.r_total & 127) == 0 and (op.out_stride & 3) == 0 and
                (nax8_b32 + nax8_b128) <= 1024;
            const metal_use_nax8_gsk: bool = rk.k.is_metal and is_v2 and
                m_tokens >= 2 and m_tokens <= 8 and
                fk.gemv_a8_nax8_gsk != null and
                (fd0.k_cols & 127) == 0 and (fd0.r_total & 31) == 0 and
                (nax8_sk == 1 or (rk.scratch.v5_splitk_partials[i].size >= nax8_partial_bytes and nax8_b32 <= 1024));
            if (metal_use_nax8_gsk) {
                if (nax8_can_unrot) fused_unrot[i] = true;
                const use_nax8_128db = ((nax8_sk > 1 and fd0.r_total <= 8192 and rk.scratch.fitq2_unrot_ctr.size >= types.fitq2_unrot_ctr_bytes) or
                    (nax8_sk == 1 and fd0.r_total >= 65536)) and fk.gemv_a8_nax8_gsk_128db != null;
                const use_nax8_b16 = use_nax8_128db and nax8_sk > 1 and
                    (fd0.k_cols >= 2048 or nax8_can_unrot) and
                    fk.gemv_a8_nax8_gsk_128db_b16 != null;
                const nax8_af32_va: u64 = rk.scratch.fitq2_unrot_ctr.va + types.fitq2_af32_acc_offset + @as(u64, i) * types.fitq2_af32_acc_slot_bytes;
                const na = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .sorted_ids_va = if (nax8_sk > 1) (if (use_nax8_128db) nax8_af32_va else rk.scratch.v5_splitk_partials[i].va) else 0,
                    .cta_info_va = if (nax8_sk > 1) rk.scratch.fitq2_unrot_ctr.va + @as(u64, i) * 4096 else 0,
                    .num_ctas_va = 0,
                    .descs_va = op.vh.descs.va,
                    .out_va = op.out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = op.out_stride,
                    .expert_mod = 1,
                    .out_f32 = @intFromBool(op.out_f32),
                    .split_k = nax8_sk | (if (nax8_can_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0),
                };
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_nax8_b16) fk.gemv_a8_nax8_gsk_128db_b16.? else if (use_nax8_128db) fk.gemv_a8_nax8_gsk_128db.? else fk.gemv_a8_nax8_gsk.?,
                    .{ if (use_nax8_b16) nax8_b32 * 2 else nax8_b32, nax8_sk, 1 },
                    .{ if (use_nax8_b16) @as(u32, 64) else if (use_nax8_128db) @as(u32, 128) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&na),
                    null,
                    opts,
                );
                continue;
            }
            const metal_use_t2_sk8 = rk.k.is_metal and is_v2 and (fd0.r_total <= 16384 or (m_tokens == 1 and fd0.r_total >= 65536)) and fd0.k_cols >= 512;
            const can_metal_fused_unrot = metal_use_t2_sk8 and op.apply_unrot and fd0.rot_out == 128 and
                (fd0.r_total & 127) == 0 and (op.out_stride & 3) == 0 and m_tokens <= 8;
            // M=1 K>=2048 occupancy tiering on M5U (real fitq2_metal.metallib cold-DRAM sweep):
            // - Fused unrot128: cta_sk16_t2_unrot128 (512t, MOD=4, 1 k_blk/thread) beats t1_sk8_unrot128
            //   and cta_sk8_t2_unrot128 by 1.14x-1.64x across R=512..8192 (fq6/fq5p5/fq5).
            // - Non-unrot R>=65536 (lm_head): cta_sk16_t2 (1.043x vs cta_sk8_t2; avoids t1 0.36x cliff).
            // - Non-unrot 512<=R<=16384: t1_sk16 (256t, 1.42x-1.78x) beats t1_sk8/cta_sk8_t2.
            const metal_m1_hi_occ: u8 = if (metal_use_t2_sk8 and m_tokens == 1 and fd0.k_cols >= 2048) blk_occ: {
                if (can_metal_fused_unrot) {
                    if (fd0.r_total >= 512 and fd0.r_total <= 16384 and fk.gemv_a8_cta_sk16_t2_unrot128 != null) break :blk_occ 3;
                } else {
                    if (fd0.r_total >= 65536 and fk.gemv_a8_cta_sk16_t2 != null) break :blk_occ 3;
                    if (fd0.r_total >= 8192 and fd0.r_total <= 16384 and fk.gemv_a8_cta_sk16_t2 != null) break :blk_occ 3;
                    if (fd0.r_total >= 512 and fd0.r_total <= 16384 and fk.gemv_a8_t1_sk16 != null) break :blk_occ 2;
                    if (fd0.r_total >= 512 and fd0.r_total <= 16384 and fk.gemv_a8_cta_sk16_t2 != null) break :blk_occ 3;
                }
                break :blk_occ 0;
            } else 0;
            const metal_t2_unrot_kern: ?hal.KernelDesc = if (can_metal_fused_unrot) switch (metal_m1_hi_occ) {
                1 => fk.gemv_a8_t1_sk8_unrot128,
                2 => fk.gemv_a8_t1_sk16_unrot128,
                3 => fk.gemv_a8_cta_sk16_t2_unrot128,
                else => (if (m_tokens == 1) fk.gemv_a8_cta_sk8_t2_unrot128 else if (m_tokens <= 4) fk.gemv_a8_cta_sk8_t2_m4_unrot128 else fk.gemv_a8_cta_sk8_t2_m8_unrot128),
            } else null;
            const metal_t2_sk8_kern: ?hal.KernelDesc = metal_t2_unrot_kern orelse (if (metal_use_t2_sk8) switch (metal_m1_hi_occ) {
                1 => fk.gemv_a8_t1_sk8,
                2 => fk.gemv_a8_t1_sk16,
                3 => fk.gemv_a8_cta_sk16_t2,
                else => (if (m_tokens == 1) fk.gemv_a8_cta_sk8_t2 else if (m_tokens <= 4) fk.gemv_a8_cta_sk8_t2_m4 else if (m_tokens <= 8) fk.gemv_a8_cta_sk8_t2_m8 else null),
            } else null);
            const metal_sk4_multi_kern: ?hal.KernelDesc = if (metal_t2_sk8_kern != null and m_tokens > 1)
                metal_t2_sk8_kern
            else if (rk.k.is_metal and is_v2 and m_tokens > 1 and m_tokens <= 8 and fk.has_m4_m8)
                (if (m_tokens <= 4) fk.gemv_a8_cta_sk4_m4 else fk.gemv_a8_cta_sk4_m8)
            else
                null;
            const fitq_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
            const multi_fk = if (!rk.k.is_metal and is_v2) rk.k.fitq2.forCodeM4Sk4(fd0.code) else fk;
            const sk8_fk = if (!rk.k.is_metal and is_v2) rk.k.fitq2.forCodeM4Sk8(fd0.code) else fk;
            // Silicon-tuned HIP FITQ 2.0 M=2..8 dense dispatch:
            // - RDNA1 M=2..4 & 8 <= g_r <= 128 (g_r >= 16 or M >= 3, non-plain8): m4_cta_sk8 (32 rows/CTA, single launch, zero x_lds, static fq5/fq6)
            //   beats bm16_splitk(8/16)+reduce and m4_cta_sk4 across Qwen4/Mistral-5/LFM3 (1.05-1.70x).
            // - M=2..4 & g_r >= 64 (fallback / RDNA2/3): m4_cta_sk4 (gy=1, block=256, 1x weight read, use_slc=0).
            // - M=3..4 & 32 <= g_r < 64 (non-plain8, fallback / RDNA2/3): bm16_splitk+reduce.
            // - M>=5: bm16_splitk+reduce beats m8_cta_sk4/m8_cta_sk8 across all R.
            // - g_r < 16 & M=2 (or g_r < 8): gy=M cta_sk4 stays fastest (tiny weights stay L2-resident).
            const use_v2_m4_sk8 = !rk.k.is_metal and fitq_spec.family == .rdna1 and is_v2 and
                m_tokens >= 2 and m_tokens <= 4 and sk8_fk.has_m4_sk8 and
                fd0.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd0.k_cols >= 512 and
                (fd0.r_total % 32) == 0 and g_r >= 8 and g_r <= 128 and (g_r >= 16 or m_tokens >= 3);
            const bm16_small_m_sk: u32 = if (!rk.k.is_metal and !use_v2_m4_sk8 and is_v2 and m_tokens >= 2 and m_tokens <= 4 and
                fd0.code != abi.HIX2_FITQ_CODE_V2_PLAIN8 and fd0.k_cols >= 512 and g_r >= 32 and g_r <= 64 and
                (g_r < 64 or fd0.code != abi.HIX2_FITQ_CODE_FQ6 or m_tokens >= 3))
                chooseFitq2Bm16SmallMSplitK(128, m_tokens, fd0.r_total, fd0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS)
            else
                1;
            const use_v2_bm16_small_m = (bm16_small_m_sk > 1);
            const use_v2_m4_sk4 = !rk.k.is_metal and !use_v2_m4_sk8 and !use_v2_bm16_small_m and is_v2 and m_tokens >= 2 and m_tokens <= 4 and
                multi_fk.has_m4_sk4 and fd0.k_cols >= 512 and g_r >= 64;
            const use_v2_multi = (metal_sk4_multi_kern != null) or use_v2_m4_sk8 or use_v2_m4_sk4 or
                (is_v2 and m_tokens > 1 and m_tokens <= 8 and fk.has_m4_m8 and (g_r >= cu_count * 4));
            const use_plain8 = is_v2 and fd0.code == abi.HIX2_FITQ_CODE_V2_PLAIN8 and rk.k.fitq2.plain8_wave32 != null and
                types.Fitq2Kernels.canUsePlain8Wave32(self.tp_world, m_tokens, fd0.k_cols, fd0.r_total, op.out_stride);
            if ((!use_v2_bm16_small_m and m_tokens <= 4) or use_v2_multi or use_plain8) {
                const use_t2_sk8 = (metal_t2_sk8_kern != null);
                const use_fused_t2_unrot = (metal_t2_unrot_kern != null);
                if (use_fused_t2_unrot) fused_unrot[i] = true;
                const use_sk4 = use_t2_sk8 or (metal_sk4_multi_kern != null) or
                    (if (use_v2_multi) (use_v2_m4_sk8 or use_v2_m4_sk4) else canUseGgmlCtaSk4(m_tokens, fd0.r_total, fd0.k_cols));
                const model_vram_est: u64 = @as(u64, @max(@as(u32, 1), rk.w.mc.num_hidden_layers)) * 128 * 1024 * 1024;
                const eff_tile_bm: u32 = if (use_v2_multi and m_tokens > 4) 8 else 4;
                const dv_args = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .desc_va = op.vh.descs.va,
                    .router_ids_va = if (use_fused_t2_unrot) rk.scratch.fitq2_unrot_ctr.va + @as(u64, i) * 4096 else 0,
                    .out_va = op.out_va,
                    .m_tokens = m_tokens,
                    .out_stride = op.out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = @intFromBool(op.out_f32),
                    .use_slc = if (use_v2_m4_sk8 or use_v2_m4_sk4) 0 else fitqUseSlcForTarget(rk.k.is_metal, fitq_spec, is_v2, m_tokens, eff_tile_bm, fd0.r_total, fd0.k_cols, fd0.code, 1, false, model_vram_est),
                };
                const dv_kern = if (use_plain8) rk.k.fitq2.plain8_wave32.? else if (metal_t2_sk8_kern) |tk|
                    tk
                else if (metal_sk4_multi_kern) |mk|
                    mk
                else if (use_v2_m4_sk8)
                    sk8_fk.gemv_a8_m4_cta_sk8
                else if (use_v2_m4_sk4)
                    multi_fk.gemv_a8_m4_cta_sk4
                else if (use_v2_multi)
                    (if (m_tokens <= 4) fk.gemv_a8_m4 else fk.gemv_a8_m8)
                else if (use_sk4)
                    fk.gemv_a8_cta_sk4
                else
                    fk.gemv_a8;
                const is_t1_hi_occ = (metal_m1_hi_occ == 1 or metal_m1_hi_occ == 2);
                const dv_gx: u32 = if (use_plain8)
                    (fd0.r_total + 31) / 32
                else if (is_t1_hi_occ)
                    (fd0.r_total + 15) / 16
                else if (use_t2_sk8 or use_v2_m4_sk8)
                    (fd0.r_total + 31) / 32
                else
                    g_r;
                const dv_gy: u32 = if (use_plain8) (m_tokens + 3) / 4 else if (use_v2_multi) 1 else m_tokens;
                const dv_blk: u32 = if (use_plain8)
                    128
                else if (metal_m1_hi_occ == 1)
                    128
                else if (metal_m1_hi_occ == 2)
                    256
                else if (metal_m1_hi_occ == 3)
                    512
                else if (use_sk4)
                    256
                else
                    64;
                try self.device.submitKernelEx(
                    rk.q,
                    dv_kern,
                    .{ dv_gx, dv_gy, 1 },
                    .{ dv_blk, 1, 1 },
                    0,
                    std.mem.asBytes(&dv_args),
                    null,
                    opts,
                );
            } else {
                const is_bm16 = (m_tokens <= 16);
                const is_bm64 = (m_tokens > 32);
                const bm: u32 = if (is_bm16) 16 else if (is_bm64) 64 else 32;
                const cbit: u32 = if (fd0.code < 32) (@as(u32, 1) << @intCast(fd0.code)) else 0;
                const bn_fk = if (is_v2 and is_bm64) blk_bn: {
                    if (fk.has_bm64_bn128) break :blk_bn fk;
                    if (rk.k.fitq2.has_v4_split) {
                        if ((FITQ2_V4_LO_CODE_MASK & cbit) != 0 and rk.k.fitq2.v4_lo.has_bm64_bn128) break :blk_bn rk.k.fitq2.v4_lo;
                        if ((FITQ2_V4_HI_CODE_MASK & cbit) != 0 and rk.k.fitq2.v4_hi.has_bm64_bn128) break :blk_bn rk.k.fitq2.v4_hi;
                    }
                    break :blk_bn fk;
                } else fk;
                const use_bn128 = is_v2 and is_bm64 and bn_fk.has_bm64_bn128;
                const bn: u32 = if (is_bm16 or use_bn128) 128 else 64;
                const sk = if (use_v2_bm16_small_m)
                    chooseFitq2Bm16SmallMSplitK(128, m_tokens, fd0.r_total, fd0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS)
                else if (is_v2)
                    chooseBlockedGemmSplitK(128, bm, bn, m_tokens, fd0.r_total, fd0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS)
                else
                    chooseBlockedDenseSplitK(64, m_tokens, fd0.r_total, fd0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS);
                sks[i] = sk;
                sk_is_fitq[i] = true;
                sk_is_fitq2[i] = is_v2;
                const can_fuse_fitq2_unrot = op.apply_unrot and is_v2 and
                    fd0.rot_out == 128 and (fd0.r_total & 127) == 0 and (op.out_stride & 3) == 0;
                sk_apply_unrot[i] = can_fuse_fitq2_unrot;
                const fuse_bm64_bn128_unrot = (sk == 1) and !is_bm16 and use_bn128 and can_fuse_fitq2_unrot;
                if (fuse_bm64_bn128_unrot) fused_unrot[i] = true;
                if (sk > 1) any_splitk = true;
                const gx: u32 = (m_tokens + bm - 1) / bm;
                const gy: u32 = if (is_bm16 or use_bn128) (fd0.r_total + 127) / 128 else g_r;
                const nt: u32 = if (is_bm64) 256 else 128;
                const kern = if (is_bm16)
                    (if (sk > 1) fk.gemm_a8_bm16_splitk else fk.gemm_a8_bm16)
                else if (use_bn128)
                    (if (sk > 1)
                        bn_fk.gemm_a8_bm64_bn128_splitk
                    else if (rk.k.is_metal and (fd0.k_cols & 127) == 0 and bn_fk.gemm_a8_bm64_bn128_bk128 != null)
                        bn_fk.gemm_a8_bm64_bn128_bk128.?
                    else
                        bn_fk.gemm_a8_bm64_bn128)
                else if (is_bm64)
                    (if (sk > 1) fk.gemm_a8_bm64_splitk else fk.gemm_a8_bm64)
                else
                    (if (sk > 1) fk.gemm_a8_splitk else fk.gemm_a8);
                const mm_args = abi.Hix2FitqGemmA8Args{
                    .x_i8_va = op.x_i8_va,
                    .x_sc_va = op.x_sc_va,
                    .x_sum_va = op.x_sum_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = op.vh.descs.va,
                    .out_va = if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = if (sk > 1) fd0.r_total else op.out_stride,
                    .expert_mod = 1,
                    .out_f32 = if (sk > 1) 1 else @intFromBool(op.out_f32),
                    .split_k = if (sk > 1) sk else if (fuse_bm64_bn128_unrot) abi.HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT else 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    kern,
                    .{ gx, gy, if (sk > 1) sk else 1 },
                    .{ nt, 1, 1 },
                    0,
                    std.mem.asBytes(&mm_args),
                    null,
                    opts,
                );
            }
            continue;
        }
        if (op.vh.isV6()) {
            if (tp_plans[i]) |plan| {
                try submitTwoPassDecodeChunk(self, rk, op, plan, rk.scratch.v5_splitk_partials[i].va, 0, opts);
                continue;
            }
            if (m_tokens <= 8) {
                const n_rt: u32 = (d0.r_total + 15) / 16;
                const n_kt: u32 = d0.k_cols / 16;
                const bpw_x16: u32 = arch_spec.hi2V6BpwX16(op.vh.v6_desc0.n_words);
                const use_slc_v6: u32 = computeV6GemvUseSlcQuant(self.device.gfxTarget(@intCast(rk.dev_idx)), m_tokens, d0.r_total, d0.k_cols, bpw_x16);
                const dv_args = makeV5GemvArgs(op.x_i8_va, op.x_sc_va, op.vh, op.out_va, m_tokens, op.out_stride, op.out_f32, use_slc_v6);
                if (m_tokens >= 2) {
                    const v6_soa = (op.vh.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const m_blk: u32 = if (v6_soa) 128 else 256;
                    const m_kern = if (m_tokens <= 4)
                        rk.k.v6_gemv_a8_m4
                    else if (m_tokens <= 6)
                        rk.k.v6_gemv_a8_m6
                    else
                        rk.k.v6_gemv_a8_m8;
                    try self.device.submitKernelEx(rk.q, m_kern, .{ n_rt, 1, 1 }, .{ m_blk, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else if (n_kt <= 16) {
                    const gx_sk: u32 = if (n_kt <= 8) (n_rt + 3) / 4 else (n_rt + 1) / 2;
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_smallk, .{ gx_sk, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else if (d0.k_cols >= 512 and d0.r_total <= 16384) {
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_cta_sk4, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8, .{ n_rt, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                }
            } else {
                const is_rdna2 = hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
                const v6_cfg = chooseDenseGemmConfig(.v6, m_tokens, d0.r_total, d0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS, is_rdna2);
                const bm: u32 = v6_cfg.bm;
                const sk: u32 = v6_cfg.sk;
                sks[i] = sk;
                sk_is_v6[i] = true;
                if (sk > 1) any_splitk = true;
                const gx = (m_tokens + bm - 1) / bm;
                const mm_args = makeV5GemmArgs(
                    op.x_i8_va,
                    op.x_sc_va,
                    op.vh,
                    if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                    m_tokens,
                    if (sk > 1) d0.r_total else op.out_stride,
                    op.out_f32,
                    sk,
                );
                const bn128 = selectV6Bn128Kernel(rk.k, &op.vh.v6_desc0, bm, sk);
                const kern = if (bn128) |bn|
                    bn.kern
                else switch (bm) {
                    16 => if (sk > 1) rk.k.v6_gemm_a8_bm16_splitk else rk.k.v6_gemm_a8_bm16,
                    64 => if (sk > 1) rk.k.v6_gemm_a8_bm64_splitk else rk.k.v6_gemm_a8_bm64,
                    else => if (sk > 1) rk.k.v6_gemm_a8_splitk else rk.k.v6_gemm_a8,
                };
                const v6_nt: u32 = if (bn128) |bn| bn.nt else if (bm == 64 or !is_rdna2) 128 else 64;
                const mm_grid: [3]u32 = if (bn128 != null)
                    .{ (d0.r_total + 127) / 128, gx, 1 }
                else
                    .{ gx, g_r, sk };
                try self.device.submitKernelEx(rk.q, kern, mm_grid, .{ v6_nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
            }
            continue;
        }
        if (canUseV5CtaSk4(self.device, rk.dev_idx, m_tokens, d0.r_total, d0.k_cols)) {
            const dv_args = makeV5GemvArgs(op.x_i8_va, op.x_sc_va, op.vh, op.out_va, m_tokens, op.out_stride, op.out_f32, 1);
            const use_m8 = (m_tokens > 4);
            try self.device.submitKernelEx(
                rk.q,
                if (use_m8) rk.k.v5_gemv_a8_cta_sk4_m8 else rk.k.v5_gemv_a8_cta_sk4,
                .{ g_r, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&dv_args),
                null,
                opts,
            );
            continue;
        }
        const is_rdna2_v5 = hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
        const cfg: DenseGemmCfg = if (m_tokens <= 4)
            .{ .bm = 1, .sk = chooseV5GemvSplitK(m_tokens, d0.r_total, d0.k_cols) }
        else
            chooseDenseGemmConfig(.v5, m_tokens, d0.r_total, d0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS, is_rdna2_v5);
        const sk: u32 = cfg.sk;
        sks[i] = sk;
        if (sk > 1) any_splitk = true;

        if (m_tokens <= 4) {
            const dv_args = makeV5GemvArgs(
                op.x_i8_va,
                op.x_sc_va,
                op.vh,
                if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                m_tokens,
                if (sk > 1) d0.r_total else op.out_stride,
                if (sk > 1) false else op.out_f32,
                1,
            );
            const kern = if (sk > 1) rk.k.v5_gemv_a8_splitk else rk.k.v5_gemv_a8;
            try self.device.submitKernelEx(rk.q, kern, .{ g_r, (m_tokens + 3) / 4, sk }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
        } else {
            const bm: u32 = cfg.bm;
            const gx = (m_tokens + bm - 1) / bm;
            const gy = (g_r + 3) / 4;
            const mm_args = makeV5GemmArgs(
                op.x_i8_va,
                op.x_sc_va,
                op.vh,
                if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                m_tokens,
                if (sk > 1) d0.r_total else op.out_stride,
                op.out_f32,
                sk,
            );
            const is_rdna2 = hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
            const bn128 = selectV5Bn128Kernel(rk.k, &d0, bm, sk, is_rdna2);
            const kern = if (bn128) |bn|
                bn.kern
            else switch (bm) {
                16 => if (sk > 1) rk.k.v5_gemm_a8_bm16_splitk else rk.k.v5_gemm_a8_bm16,
                64 => if (sk > 1) rk.k.v5_gemm_a8_bm64_splitk else rk.k.v5_gemm_a8_bm64,
                else => if (sk > 1) rk.k.v5_gemm_a8_splitk else rk.k.v5_gemm_a8,
            };
            const v5_nt: u32 = if (bn128) |bn| bn.nt else 128;
            const mm_grid: [3]u32 = if (bn128 != null)
                .{ (d0.r_total + 127) / 128, gx, sk }
            else
                .{ gx, gy, sk };
            try self.device.submitKernelEx(rk.q, kern, mm_grid, .{ v5_nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
        }
    }

    if (any_twopass) {
        var any_tp_sk = false;
        var first_gemm = true;
        for (ops, 0..) |op, i| {
            const plan = tp_plans[i] orelse continue;
            if (plan.split_k > 1) any_tp_sk = true;
            try submitTwoPassGemmChunk(
                self,
                rk,
                op,
                plan,
                rk.scratch.v5_splitk_partials[i].va,
                m_tokens,
                0,
                if (first_gemm) q_pipe else q_par,
            );
            first_gemm = false;
        }
        if (any_tp_sk) {
            var first_tp_red = true;
            for (ops, 0..) |op, i| {
                const plan = tp_plans[i] orelse continue;
                if (plan.split_k <= 1) continue;
                try submitTwoPassReduceChunk(
                    self,
                    rk,
                    op,
                    plan,
                    rk.scratch.v5_splitk_partials[i].va,
                    m_tokens,
                    0,
                    if (first_tp_red) q_pipe else q_par,
                );
                first_tp_red = false;
            }
        }
        for (ops, 0..) |op, i| {
            const plan = tp_plans[i] orelse continue;
            var r0: u32 = plan.n_chunk;
            while (r0 < plan.r_total) : (r0 += plan.n_chunk) {
                const slot_va = rk.scratch.v5_splitk_partials[i].va;
                try submitTwoPassDecodeChunk(self, rk, op, plan, slot_va, r0, q_pipe);
                try submitTwoPassGemmChunk(self, rk, op, plan, slot_va, m_tokens, r0, q_pipe);
                if (plan.split_k > 1) {
                    try submitTwoPassReduceChunk(self, rk, op, plan, slot_va, m_tokens, r0, q_pipe);
                }
            }
        }
    }

    if (any_fq2_twopass) {
        var any_fq2_sk = false;
        var first_fq2_gemm = true;
        for (ops, 0..) |op, i| {
            const plan = fq2_tp_plans[i] orelse continue;
            if (plan.split_k > 1) any_fq2_sk = true;
            try submitFitq2TwoPassGemmChunk(
                self,
                rk,
                op,
                plan,
                rk.scratch.v5_splitk_partials[i].va,
                m_tokens,
                0,
                if (first_fq2_gemm) q_pipe else q_par,
            );
            first_fq2_gemm = false;
        }
        if (any_fq2_sk) {
            var first_fq2_red = true;
            for (ops, 0..) |op, i| {
                const plan = fq2_tp_plans[i] orelse continue;
                if (plan.split_k <= 1) continue;
                try submitFitq2TwoPassReduceChunk(
                    self,
                    rk,
                    op,
                    plan,
                    rk.scratch.v5_splitk_partials[i].va,
                    m_tokens,
                    0,
                    if (first_fq2_red) q_pipe else q_par,
                );
                first_fq2_red = false;
            }
        }
        for (ops, 0..) |op, i| {
            const plan = fq2_tp_plans[i] orelse continue;
            var r0: u32 = plan.n_chunk;
            while (r0 < plan.r_total) : (r0 += plan.n_chunk) {
                const slot_va = rk.scratch.v5_splitk_partials[i].va;
                try submitFitq2TwoPassDecodeChunk(self, rk, op, plan, slot_va, r0, q_pipe);
                try submitFitq2TwoPassGemmChunk(self, rk, op, plan, slot_va, m_tokens, r0, q_pipe);
                if (plan.split_k > 1) {
                    try submitFitq2TwoPassReduceChunk(self, rk, op, plan, slot_va, m_tokens, r0, q_pipe);
                }
            }
        }
    }

    if (!any_splitk) return fused_unrot;
    var first_red = true;
    for (ops, 0..) |op, i| {
        const sk = sks[i];
        if (sk <= 1) continue;
        if (sk_is_fitq2[i] and sk_apply_unrot[i]) {
            const fd0 = op.vh.fitq_desc0;
            const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                .partial_va = rk.scratch.v5_splitk_partials[i].va,
                .eff_scale_va = fd0.eff_scale_va,
                .out_signs_va = fd0.out_signs_va,
                .out_va = op.out_va,
                .m_tokens = m_tokens,
                .r_total = fd0.r_total,
                .out_stride = op.out_stride,
                .split_k = sk,
                .rot_out = fd0.rot_out,
                .out_f32 = @intFromBool(op.out_f32),
            };
            try self.device.submitKernelEx(
                rk.q,
                rk.k.fitq2.splitk_reduce_unrot,
                .{ (fd0.r_total + 511) / 512, m_tokens, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&ur_args),
                null,
                if (first_red) q_pipe else q_par,
            );
            fused_unrot[i] = true;
            first_red = false;
            continue;
        }
        const d0 = op.vh.desc0;
        const red_args = makeV5SplitKReduceArgs(
            rk.scratch.v5_splitk_partials[i].va,
            if ((sk_is_v6[i] and op.vh.needsPostUnrotRowScale()) or sk_is_ggml[i]) 0 else if (sk_is_fitq[i]) op.vh.fitq_desc0.eff_scale_va else d0.row_scale_va,
            if (sk_is_ggml[i] or sk_is_fitq2[i]) 0 else op.x_sc_va,
            op.out_va,
            m_tokens,
            d0.r_total,
            op.out_stride,
            sk,
            op.out_f32,
        );
        const red_kern = if (sk_is_fitq2[i])
            rk.k.fitq2.splitk_reduce
        else if (sk_is_fitq[i])
            rk.k.fitq.splitk_reduce
        else if (sk_is_ggml[i])
            rk.k.ggml.splitk_reduce
        else if (sk_is_v6[i])
            rk.k.v6_splitk_reduce
        else
            rk.k.v5_splitk_reduce;
        try self.device.submitKernelEx(
            rk.q,
            red_kern,
            .{ (d0.r_total + 255) / 256, m_tokens, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&red_args),
            null,
            if (first_red) q_pipe else q_par,
        );
        first_red = false;
    }
    return fused_unrot;
}

pub fn submitV5DenseMatmul(
    self: anytype,
    rk: Qwen4RankView,
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    try submitV5DenseMatmulGroup(self, rk, m_tokens, &.{.{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .vh = vh,
        .out_va = out_va,
        .out_stride = out_stride,
        .out_f32 = out_f32,
    }}, opts);
}

fn submitFitqDenseMatmulUnrot(
    self: anytype,
    rk: Qwen4RankView,
    x_i8_va: u64,
    x_sc_va: u64,
    x_sum_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    opts: hal.DispatchOpts,
) !bool {
    const fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tokens, &.{.{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .x_sum_va = x_sum_va,
        .vh = vh,
        .out_va = out_va,
        .out_stride = out_stride,
        .out_f32 = out_f32,
        .apply_unrot = true,
    }}, opts);
    return fused[0];
}

pub fn submitV5Unrot(
    self: anytype,
    rk: Qwen4RankView,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    // HI2 v7 `launchMatmulWithScratch` already fuses `unrot_out_128` (+ OUTER_SVH scaling).
    if (vh.isV7()) return;
    const d0 = vh.desc0;
    if (d0.rot_out <= 1) return;
    if (vh.isFitq()) {
        const is_v2 = vh.isFitq2();
        if (if (is_v2) !rk.k.fitq2.loaded else !rk.k.fitq.loaded) return error.MissingKernelModule;
        const n_cols = vh.fitq_desc0.r_total;
        const u_fitq = abi.Hix2FitqUnrotOutArgs{
            .y_va = out_va,
            .out_signs_va = vh.fitq_desc0.out_signs_va,
            .descs_va = 0,
            .eids_va = 0,
            .n_rows = m_tokens,
            .n_cols = n_cols,
            .rot_out = vh.fitq_desc0.rot_out,
            .out_stride = out_stride,
            .expert_mod = 0,
            .is_f32 = if (out_f32) 1 else 0,
        };
        const unrot_k = if (is_v2) rk.k.fitq2.unrot_out else rk.k.fitq.unrot_out;
        try self.device.submitKernelEx(rk.q, unrot_k, .{ (n_cols + 511) / 512, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&u_fitq), null, opts);
        return;
    }
    const eff_stride: u32 = if (out_stride == d0.r_total or m_tokens == 1) 0 else out_stride;
    const tiles_out = m_tokens * (d0.r_total >> 7);
    if (vh.isV6()) {
        const u6_args = Hix2V6UnrotOut128Args{
            .in_va = out_va,
            .out_va = out_va,
            .row_scale_va = if (vh.needsPostUnrotRowScale()) d0.row_scale_va else 0,
            .m_tokens = m_tokens,
            .n_cols = d0.r_total,
            .row_off = d0.row_off,
            .seed = vh.v6_desc0.row_seed,
            .is_f32 = if (out_f32) 1 else 0,
            .out_stride = eff_stride,
        };
        try self.device.submitKernelEx(rk.q, rk.k.v6_unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u6_args), null, opts);
        return;
    }
    const row_seed: u32 = abi.HIX2_SEED_ROW;
    const u_args = abi.Hix2UnrotOut128Args{
        .in_va = out_va,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .n_cols = d0.r_total,
        .row_off = d0.row_off,
        .seed = row_seed,
        .is_f32 = if (out_f32) 1 else 0,
        .out_stride = eff_stride,
    };
    try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
}

fn submitV5UnrotSubslice(
    self: anytype,
    rk: Qwen4RankView,
    buf_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    out_stride: u32,
    row_seed: u32,
    opts: hal.DispatchOpts,
) !void {
    const tiles_out = m_tokens * (n_cols >> 7);
    if (tiles_out == 0) return;
    const eff_stride: u32 = if (out_stride == n_cols and m_tokens == 1) 0 else out_stride;
    const u_args = abi.Hix2UnrotOut128Args{
        .in_va = buf_va,
        .out_va = buf_va,
        .m_tokens = m_tokens,
        .n_cols = n_cols,
        .row_off = row_off,
        .seed = row_seed,
        .is_f32 = 0,
        .out_stride = eff_stride,
    };
    try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
}

fn submitW13Unrot(
    self: anytype,
    rk: Qwen4RankView,
    w13: types.V5WeightHandle,
    inter_loc: u32,
    w13_part_off: u32,
    gu_va: u64,
    pairs: u32,
    opts: hal.DispatchOpts,
) !void {
    if (w13.desc0.rot_out <= 1) return;
    const row_seed: u32 = if (w13.isV6()) w13.v6_desc0.row_seed else abi.HIX2_SEED_ROW;
    if (self.tp_world == 1) {
        try submitV5UnrotSubslice(self, rk, gu_va, pairs, 2 * inter_loc, w13.desc0.row_off, 2 * inter_loc, row_seed, opts);
        return;
    }
    try submitV5UnrotSubslice(self, rk, gu_va, pairs, inter_loc, w13_part_off, 2 * inter_loc, row_seed, opts);
    try submitV5UnrotSubslice(self, rk, gu_va + @as(u64, inter_loc) * 2, pairs, inter_loc, rk.w.mc.intermediate_size + w13_part_off, 2 * inter_loc, row_seed, q_par);
}

pub fn submitV5Dense(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
) !void {
    if (vh.isFitq()) {
        const k_cols = vh.kCols();
        try submitFitqQuantA8(self, rk, x_va, vh, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tokens, k_cols, k_cols, q_pipe);
        const fused = try submitFitqDenseMatmulUnrot(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
        if (!fused) try submitV5Unrot(self, rk, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
        return;
    }
    if (vh.isGgml()) {
        const k_cols = vh.kCols();
        try submitGgmlQuantA8(self, rk, x_va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tokens, k_cols, abi.HIX2_ACT_SWIGLU_NONE, k_cols, q_pipe);
        try submitV5DenseMatmulGroup(self, rk, m_tokens, &.{.{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .x_sum_va = rk.scratch.x_sum.va,
            .vh = vh,
            .out_va = out_va,
            .out_stride = out_stride,
            .out_f32 = out_f32,
        }}, q_pipe);
        return;
    }
    if (vh.isV7()) {
        const xs = try submitV5FwhtQuantPad(self, rk, x_va, vh, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tokens, true, q_pipe);
        try submitV5DenseMatmulGroup(self, rk, m_tokens, &.{.{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .x_raw_va = x_va,
            .vh = vh,
            .out_va = out_va,
            .out_stride = out_stride,
            .x_stride = xs,
            .out_f32 = out_f32,
            .apply_unrot = true,
        }}, q_pipe);
        return;
    }
    try submitV5FwhtQuant(self, rk, x_va, vh, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tokens, q_pipe);
    try submitV5DenseMatmul(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
    try submitV5Unrot(self, rk, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
}

pub fn submitLmHead(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
) !void {
    if (m_tokens == 0) return;
    const vh_opt = rk.w.vocab_lm_head;
    if (vh_opt == null) {
        try submitV5Dense(self, rk, x_va, rk.w.lm_head, out_va, m_tokens, out_stride, out_f32);
        return;
    }
    const vh = vh_opt.?;
    const out_elem_bytes: u64 = if (out_f32) 4 else 2;

    if (rk.w.useVocabHead(rk.k)) {
        const n_kb: u32 = vh.k_cols >> 7;
        const n_rt_total: u32 = vh.total_padded >> 4;
        const gemm_gx: u32 = (n_rt_total + 3) / 4;
        const gather_gx: u32 = (vh.vocab_local + 255) / 256;
        const q_gx: u32 = (n_kb + 3) / 4;
        const quant_flags: u32 = if (vh.rot_in != 0) abi.HIX2_VOCAB_HEAD_FLAG_ROT_IN else 0;

        var tok_off: u32 = 0;
        while (tok_off < m_tokens) {
            const m_pass: u32 = @min(m_tokens - tok_off, vocab_head.PASS_MAX_M);
            const x_chunk_va = x_va + @as(u64, tok_off) * @as(u64, vh.k_cols) * 2;
            const out_chunk_va = out_va + @as(u64, tok_off) * @as(u64, out_stride) * out_elem_bytes;

            const q_args = abi.Hix2VocabHeadQuantArgs{
                .x_in_va = x_chunk_va,
                .x_hi_va = vh.x_hi.va,
                .x_lo_va = vh.x_lo.va,
                .x_scale_va = vh.x_scale.va,
                .m_tokens = m_pass,
                .k_cols = vh.k_cols,
                .x_stride = vh.k_cols,
                .flags = quant_flags,
                .col_off = vh.col_off,
                .col_seed = vh.col_seed,
            };
            try self.device.submitKernelEx(
                rk.q,
                rk.k.vocab_head.quant_a16,
                .{ q_gx, m_pass, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&q_args),
                null,
                q_pipe,
            );

            if (m_pass <= vocab_head.STAGE_MAX_M) {
                const gemm_k = if (m_pass <= 16) rk.k.vocab_head.nt1_stage else rk.k.vocab_head.nt2_stage;
                const gm_args = abi.Hix2VocabHeadGemmArgs{
                    .x_hi_va = vh.x_hi.va,
                    .x_lo_va = vh.x_lo.va,
                    .x_scale_va = vh.x_scale.va,
                    .classes_va = vh.classes_desc.va,
                    .row_map_va = vh.row_map.va,
                    .out_va = vh.stage.va,
                    .m_tokens = m_pass,
                    .k_cols = vh.k_cols,
                    .n_classes = vh.n_classes,
                    .total_padded = vh.total_padded,
                    .out_stride = vocab_head.STAGE_MAX_M,
                    .out_f32 = 1,
                    .row_gate_valid = vh.vocab_local,
                    ._pad = 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    gemm_k,
                    .{ gemm_gx, 1, 1 },
                    .{ 128, 1, 1 },
                    0,
                    std.mem.asBytes(&gm_args),
                    null,
                    q_pipe,
                );

                const ga_args = abi.Hix2VocabHeadGatherArgs{
                    .stage_va = vh.stage.va,
                    .vrow_to_stage_va = vh.vrow_to_stage.va,
                    .out_va = out_chunk_va,
                    .m_tokens = m_pass,
                    .vocab_valid = vh.vocab_local,
                    .stage_stride = vocab_head.STAGE_MAX_M,
                    .out_stride = out_stride,
                    .out_f32 = if (out_f32) 1 else 0,
                    .src_row_major = 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.vocab_head.gather,
                    .{ gather_gx, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&ga_args),
                    null,
                    q_pipe,
                );
            } else {
                const gemm_k = if (m_pass <= 48) rk.k.vocab_head.nt3_scatter else rk.k.vocab_head.nt4_scatter;
                const gm_args = abi.Hix2VocabHeadGemmArgs{
                    .x_hi_va = vh.x_hi.va,
                    .x_lo_va = vh.x_lo.va,
                    .x_scale_va = vh.x_scale.va,
                    .classes_va = vh.classes_desc.va,
                    .row_map_va = vh.row_map.va,
                    .out_va = out_chunk_va,
                    .m_tokens = m_pass,
                    .k_cols = vh.k_cols,
                    .n_classes = vh.n_classes,
                    .total_padded = vh.total_padded,
                    .out_stride = out_stride,
                    .out_f32 = if (out_f32) 1 else 0,
                    .row_gate_valid = vh.vocab_local,
                    ._pad = 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    gemm_k,
                    .{ gemm_gx, 1, 1 },
                    .{ 128, 1, 1 },
                    0,
                    std.mem.asBytes(&gm_args),
                    null,
                    q_pipe,
                );
            }

            tok_off += m_pass;
        }
        return;
    }

    // HIX2_VOCAB_HEAD=0 fallback: use dense lm_head if present in pack,
    // else run per-class 8-bit HI2v6 dense GEMV/GEMM into stage + gather.
    if (vh.has_dense_fallback) {
        try submitV5Dense(self, rk, x_va, rk.w.lm_head, out_va, m_tokens, out_stride, out_f32);
        return;
    }
    if (!rk.k.vocab_head.loaded) return error.MissingVocabHeadKernel;
    const gather_gx: u32 = (vh.vocab_local + 255) / 256;
    var tok_off: u32 = 0;
    while (tok_off < m_tokens) {
        const m_pass: u32 = @min(m_tokens - tok_off, vocab_head.STAGE_MAX_M);
        const x_chunk_va = x_va + @as(u64, tok_off) * @as(u64, vh.k_cols) * 2;
        const out_chunk_va = out_va + @as(u64, tok_off) * @as(u64, out_stride) * out_elem_bytes;
        try submitV5FwhtQuant(self, rk, x_chunk_va, vh.fallback_v6[0].?, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_pass, q_pipe);
        for (0..vh.n_classes) |ci| {
            try submitV5DenseMatmul(
                self,
                rk,
                rk.scratch.x_i8.va,
                rk.scratch.x_sc.va,
                vh.fallback_v6[ci].?,
                vh.stage.va + @as(u64, vh.fallback_stage_offs[ci]) * 4,
                m_pass,
                vh.total_padded,
                true,
                if (ci == 0) q_pipe else q_par,
            );
        }
        const ga_args = abi.Hix2VocabHeadGatherArgs{
            .stage_va = vh.stage.va,
            .vrow_to_stage_va = vh.vrow_to_stage.va,
            .out_va = out_chunk_va,
            .m_tokens = m_pass,
            .vocab_valid = vh.vocab_local,
            .stage_stride = vh.total_padded,
            .out_stride = out_stride,
            .out_f32 = if (out_f32) 1 else 0,
            .src_row_major = 1,
        };
        try self.device.submitKernelEx(
            rk.q,
            rk.k.vocab_head.gather,
            .{ gather_gx, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&ga_args),
            null,
            q_pipe,
        );
        tok_off += m_pass;
    }
}

pub fn advanceSharedExpert(
    self: anytype,
    rk: Qwen4RankView,
    state: *SharedStage,
    moe: types.LayerMoeWeights,
    m: u32,
    opts: hal.DispatchOpts,
) !void {
    return advanceSharedExpertEx(self, rk, state, moe, m, opts, false);
}

fn advanceSharedExpertEx(
    self: anytype,
    rk: Qwen4RankView,
    state: *SharedStage,
    moe: types.LayerMoeWeights,
    m: u32,
    opts: hal.DispatchOpts,
    reuse_main_x: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const sh_inter: u32 = moe.sh_inter_local;
    const up_matched = v5InputQuantMatches(moe.sh_gate, moe.sh_up);
    const sh_up_out_va = rk.scratch.sh_gu.va + @as(u64, sh_inter) * 2;
    const is_ggml = moe.sh_gate.isGgml();
    const is_fitq = moe.sh_gate.isFitq();
    const fuse_sh_gu_unrot = is_fitq and moe.sh_down.isFitq2() and
        moe.sh_gate.isFitq() and moe.sh_up.isFitq() and
        moe.sh_gate.fitq_desc0.rot_out <= 128 and moe.sh_up.fitq_desc0.rot_out <= 128 and
        (sh_inter & 3) == 0 and
        (moe.sh_gate.desc0.rot_out <= 1 or (sh_inter & (moe.sh_gate.desc0.rot_out - 1)) == 0) and
        (moe.sh_up.desc0.rot_out <= 1 or (sh_inter & (moe.sh_up.desc0.rot_out - 1)) == 0) and
        (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1);

    switch (state.*) {
        .fwht_in => {
            const dst_i8_va = if (reuse_main_x) rk.scratch.x_i8.va else rk.scratch.sh_x_i8.va;
            const dst_sc_va = if (reuse_main_x) rk.scratch.x_sc.va else rk.scratch.sh_x_sc.va;
            const dst_sum_va = if (reuse_main_x) rk.scratch.x_sum.va else rk.scratch.sh_x_sum.va;
            if (is_fitq) {
                try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, moe.sh_gate, dst_i8_va, dst_sc_va, dst_sum_va, m, H, H, opts);
                if (!up_matched) {
                    try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, moe.sh_up, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m, H, H, q_par);
                }
            } else if (is_ggml) {
                try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, dst_i8_va, dst_sc_va, dst_sum_va, m, H, abi.HIX2_ACT_SWIGLU_NONE, H, opts);
                if (!up_matched) {
                    try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
                }
            } else {
                _ = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, moe.sh_gate, dst_i8_va, dst_sc_va, m, !reuse_main_x, opts);
                if (!up_matched) {
                    _ = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, moe.sh_up, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m, true, q_par);
                }
            }
            state.* = if (reuse_main_x) .gate_up_mm_main else .gate_up_mm;
        },
        .gate_up_mm, .gate_up_mm_main => {
            const use_main = (state.* == .gate_up_mm_main);
            const g_i8_va = if (use_main) rk.scratch.x_i8.va else rk.scratch.sh_x_i8.va;
            const g_sc_va = if (use_main) rk.scratch.x_sc.va else rk.scratch.sh_x_sc.va;
            const g_sum_va = if (use_main) rk.scratch.x_sum.va else rk.scratch.sh_x_sum.va;
            const up_i8_va = if (up_matched) g_i8_va else rk.scratch.aux_x_i8_0.va;
            const up_sc_va = if (up_matched) g_sc_va else rk.scratch.aux_x_sc_0.va;
            const up_sum_va = if (up_matched) g_sum_va else rk.scratch.aux_x_sum_0.va;
            const sh_g_xs: u32 = if (!use_main and moe.sh_gate.isV7() and rk.k.hi2_v7 != null and moe.sh_gate.v7_mat0 != null)
                hi2_v7_loader.paddedFwhtStrideIfEligible(rk.k.hi2_v7.?, moe.sh_gate.v7_mat0.?, m)
            else
                0;
            const sh_u_xs: u32 = if (up_matched)
                sh_g_xs
            else if (moe.sh_up.isV7() and rk.k.hi2_v7 != null and moe.sh_up.v7_mat0 != null)
                hi2_v7_loader.paddedFwhtStrideIfEligible(rk.k.hi2_v7.?, moe.sh_up.v7_mat0.?, m)
            else
                0;
            try submitV5DenseMatmulGroup(self, rk, m, &.{
                .{ .x_i8_va = g_i8_va, .x_sc_va = g_sc_va, .x_sum_va = g_sum_va, .vh = moe.sh_gate, .out_va = rk.scratch.sh_gu.va, .out_stride = 2 * sh_inter, .x_stride = sh_g_xs },
                .{ .x_i8_va = up_i8_va, .x_sc_va = up_sc_va, .x_sum_va = up_sum_va, .vh = moe.sh_up, .out_va = sh_up_out_va, .out_stride = 2 * sh_inter, .x_stride = sh_u_xs },
            }, opts);
            state.* = if (!fuse_sh_gu_unrot and (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1)) .gate_up_unrot else .fwht_down;
        },
        .gate_up_unrot => {
            var used_first = false;
            if (moe.sh_gate.desc0.rot_out > 1) {
                try submitV5Unrot(self, rk, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                used_first = true;
            }
            if (moe.sh_up.desc0.rot_out > 1) {
                try submitV5Unrot(self, rk, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, if (used_first) q_par else opts);
            }
            state.* = .fwht_down;
        },
        .fwht_down => {
            if (moe.sh_down.isFitq()) {
                const is_v2 = moe.sh_down.isFitq2();
                if (if (is_v2) !rk.k.fitq2.loaded else !rk.k.fitq.loaded) return error.MissingKernelModule;
                const sw_lds: u32 = if (!rk.k.is_metal and is_v2 and (moe.sh_down.fitq_desc0.rot_in > 1024 or moe.sh_gate.desc0.rot_out > 128 or moe.sh_up.desc0.rot_out > 128)) 16384 else 0;
                if (fuse_sh_gu_unrot) {
                    const dual_args = abi.Hix2FitqSwigluDualQuantA8Args{
                        .gate_up_va = rk.scratch.sh_gu.va,
                        .gate_desc_va = moe.sh_gate.descs.va,
                        .up_desc_va = moe.sh_up.descs.va,
                        .w2_desc_va = moe.sh_down.descs.va,
                        .out_i8_va = rk.scratch.sh_x_i8.va,
                        .out_sc_va = rk.scratch.sh_x_sc.va,
                        .out_sum_va = rk.scratch.sh_x_sum.va,
                        .n_pairs = m,
                        .k_cols = sh_inter,
                        .gate_up_stride = 2 * sh_inter,
                        ._pad = 0,
                    };
                    const use_dual_128t = rk.k.is_metal and m >= 64 and moe.sh_down.fitq_desc0.rot_in <= 128 and rk.k.fitq2.swiglu_quant_a8_blk128_dual_128t != null;
                    try self.device.submitKernelEx(rk.q, if (use_dual_128t) rk.k.fitq2.swiglu_quant_a8_blk128_dual_128t.? else rk.k.fitq2.swiglu_quant_a8_blk128_dual, .{ m, 1, 1 }, .{ if (use_dual_128t) @as(u32, 128) else 256, 1, 1 }, sw_lds, std.mem.asBytes(&dual_args), null, opts);
                } else {
                    const sw_args = abi.Hix2FitqSwigluQuantA8Args{
                        .gate_up_va = rk.scratch.sh_gu.va,
                        .w13_descs_va = 0,
                        .w2_descs_va = moe.sh_down.descs.va,
                        .sorted_ids_va = 0,
                        .out_i8_va = rk.scratch.sh_x_i8.va,
                        .out_sc_va = rk.scratch.sh_x_sc.va,
                        .out_sum_va = rk.scratch.sh_x_sum.va,
                        .n_pairs = m,
                        .k_cols = sh_inter,
                        .expert_mod = 1,
                        .gate_up_stride = 2 * sh_inter,
                    };
                    const sw_k = if (is_v2) rk.k.fitq2.swiglu_quant_a8_blk128 else rk.k.fitq.swiglu_quant_a8;
                    try self.device.submitKernelEx(rk.q, sw_k, .{ m, 1, 1 }, .{ 256, 1, 1 }, sw_lds, std.mem.asBytes(&sw_args), null, opts);
                }
            } else if (moe.sh_down.isGgml()) {
                try submitGgmlQuantA8(self, rk, rk.scratch.sh_gu.va, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, rk.scratch.sh_x_sum.va, m, sh_inter, abi.HIX2_ACT_SWIGLU_PLAIN, 2 * sh_inter, opts);
            } else if (moe.sh_down.isV7()) {
                const kv7 = rk.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
                const m7 = moe.sh_down.v7_mat0 orelse return error.MissingHi2V7Mat;
                if (rk.k.is_metal) {
                    const can_fuse_sh_swiglu = (m == 1) and
                        (kv7.gemv_plain8_swiglu_f32 != null) and
                        (m7.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8) and
                        ((m7.flags & abi.HIX2_HI2V7_FLAG_SOA) == 0) and
                        (m7.blk_k == 0 and m7.k_out == 0 and m7.rot_in == 128 and m7.rot_out <= 1) and
                        (moe.sh_down.desc0.rot_out <= 1) and
                        (sh_inter >= 128 and sh_inter <= 1024 and (sh_inter & 127) == 0) and
                        ((m7.rows & 15) == 0) and
                        ((m7.codes_va & 15) == 0) and
                        ((rk.scratch.sh_gu.va & 7) == 0) and
                        ((m7.inv_col_scale_va & 7) == 0);
                    if (can_fuse_sh_swiglu) {
                        const mm_args = abi.Hix2Hi2V7MatmulArgs{
                            .x_i8_va = m7.inv_col_scale_va,
                            .x_sc_va = 0,
                            .x_raw_va = rk.scratch.sh_gu.va,
                            .desc_va = m7.desc_va,
                            .out_va = rk.scratch.sh_out.va,
                            .m_tokens = 1,
                            .out_stride = H,
                            .x_stride = sh_inter,
                            .x_raw_stride = 2 * sh_inter,
                            .flags = 0,
                            ._pad0 = m7.col_off,
                        };
                        try self.device.submitKernelEx(rk.q, kv7.gemv_plain8_swiglu_f32.?, .{ m7.rows / 16, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
                        state.* = .done;
                        return;
                    }
                    const fw_sh_v7 = abi.Hix2FwhtQuantI8Args{
                        .x_va = rk.scratch.sh_gu.va,
                        .inv_col_scale_va = m7.inv_col_scale_va,
                        .experts_desc_va = 0,
                        .router_ids_va = 0,
                        .out_i8_va = rk.scratch.sh_x_i8.va,
                        .out_sc_va = rk.scratch.sh_x_sc.va,
                        .n_rows = m,
                        .x_src_div = 1,
                        .expert_mod = 1,
                        .k_cols = sh_inter,
                        .rot_in = m7.rot_in,
                        .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                        .gate_cap = 0.0,
                        .up_cap = 0.0,
                        .col_off = m7.col_off,
                        .seed = m7.col_seed,
                    };
                    try self.device.submitKernelEx(rk.q, kv7.fwht_quant_i8, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_sh_v7), null, opts);
                } else if (m7.k_out == 0) {
                    const fw_sh = abi.Hix2FwhtQuantI8Args{
                        .x_va = rk.scratch.sh_gu.va,
                        .inv_col_scale_va = m7.inv_col_scale_va,
                        .experts_desc_va = 0,
                        .router_ids_va = 0,
                        .out_i8_va = rk.scratch.sh_x_i8.va,
                        .out_sc_va = rk.scratch.sh_x_sc.va,
                        .n_rows = m,
                        .x_src_div = 1,
                        .expert_mod = 1,
                        .k_cols = sh_inter,
                        .rot_in = m7.rot_in,
                        .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                        .gate_cap = 0.0,
                        .up_cap = 0.0,
                        .col_off = m7.col_off,
                        .seed = m7.col_seed,
                    };
                    try submitV5FwhtQuantArgs(self, rk, fw_sh, opts);
                } else {
                    const sw_vec_ok = ((sh_inter & 3) == 0) and ((rk.scratch.sh_gu.va & 7) == 0);
                    const sw_threads: u32 = if (sw_vec_ok) (sh_inter >> 2) else sh_inter;
                    for (0..m) |ti| {
                        const row_va = rk.scratch.sh_gu.va + @as(u64, ti) * @as(u64, 2 * sh_inter) * 2;
                        const dst_va = rk.scratch.sh_gu.va + @as(u64, ti) * @as(u64, sh_inter) * 2;
                        const sw_args = abi.Hix2Qwen4MtpSwigluArgs{
                            .gate_va = row_va,
                            .up_va = row_va + @as(u64, sh_inter) * 2,
                            .out_va = dst_va,
                            .n_elems = sh_inter,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.mtp_swiglu, .{ (sw_threads + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, opts);
                    }
                    try hi2_v7_loader.launchFwhtQuantI8WithColOff(
                        self.device,
                        rk.q,
                        kv7,
                        rk.scratch.sh_gu.va,
                        m7.inv_col_scale_va,
                        rk.scratch.sh_x_i8.va,
                        rk.scratch.sh_x_sc.va,
                        m,
                        sh_inter,
                        m7.rot_in,
                        m7.col_off,
                        m7.col_seed,
                        opts,
                    );
                }
            } else {
                const fw_sh = abi.Hix2FwhtQuantI8Args{
                    .x_va = rk.scratch.sh_gu.va,
                    .inv_col_scale_va = moe.sh_down.desc0.inv_col_scale_va,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = rk.scratch.sh_x_i8.va,
                    .out_sc_va = rk.scratch.sh_x_sc.va,
                    .n_rows = m,
                    .x_src_div = 1,
                    .expert_mod = 1,
                    .k_cols = sh_inter,
                    .rot_in = moe.sh_down.desc0.rot_in,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = moe.sh_down.desc0.col_off,
                    .seed = if (moe.sh_down.isV6()) moe.sh_down.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                };
                try submitV5FwhtQuantArgs(self, rk, fw_sh, opts);
            }
            state.* = .down_mm;
        },
        .down_mm => {
            const down_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m, &.{.{
                .x_i8_va = rk.scratch.sh_x_i8.va,
                .x_sc_va = rk.scratch.sh_x_sc.va,
                .x_sum_va = rk.scratch.sh_x_sum.va,
                .x_raw_va = if (moe.sh_down.isV7() and (if (moe.sh_down.v7_mat0) |m7| m7.k_out > 0 else false)) rk.scratch.sh_gu.va else 0,
                .vh = moe.sh_down,
                .out_va = rk.scratch.sh_out.va,
                .out_stride = H,
                .out_f32 = false,
                .apply_unrot = true,
            }}, opts);
            state.* = if (!down_fused[0] and moe.sh_down.desc0.rot_out > 1) .down_unrot else .done;
        },
        .down_unrot => {
            try submitV5Unrot(self, rk, moe.sh_down, rk.scratch.sh_out.va, m, H, false, opts);
            state.* = .done;
        },
        .done => {},
    }
}

fn maybeAdvanceShared(
    self: anytype,
    rk: Qwen4RankView,
    sh_state: ?*SharedStage,
    moe: types.LayerMoeWeights,
    m_shared: u32,
) !void {
    if (sh_state) |ss| {
        try advanceSharedExpert(self, rk, ss, moe, m_shared, q_par);
    }
}

fn submitMoeW13SwigluFwht(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    rids_va: u64,
    pairs: u32,
    m_tokens: u32,
    sh_state: ?*SharedStage,
    has_sorted_pairs: bool,
) !void {
    const inter: u32 = lw.moe.inter_local;
    const n_exp: u32 = rk.w.mc.n_routed_experts;
    const tiles: u32 = inter >> 7;
    const is_v6_moe = lw.moe.w13.isV6() or lw.moe.w2.isV6();
    if (lw.moe.w2.desc0.rot_in == 128 and (inter & 127) == 0 and tiles >= 1 and
        (lw.moe.w13.desc0.rot_out <= 1 or lw.moe.w13.desc0.rot_out == 128))
    {
        const row_off_gate: u32 = if (self.tp_world == 1) lw.moe.w13.desc0.row_off else lw.moe.w13_part_off;
        const row_off_up: u32 = if (self.tp_world == 1)
            (lw.moe.w13.desc0.row_off + inter)
        else
            (rk.w.mc.intermediate_size + lw.moe.w13_part_off);
        const gx: u32 = if (tiles <= 4) blk: {
            const rows_per_cta: u32 = switch (tiles) {
                4 => 2,
                2 => 4,
                1 => 8,
                else => 2,
            };
            break :blk (pairs + rows_per_cta - 1) / rows_per_cta;
        } else pairs;
        if (is_v6_moe) {
            const ep_bits: u32 = if (rk.w.sh.moe_ep)
                ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
            else
                0;
            const use_compact_v6 = has_sorted_pairs and tiles <= 5;
            const sf_v6_args = Hix2Qwen4MoeSwigluFwhtV6Args{
                .gu_va = rk.scratch.gu.va,
                .w13_descs_va = if (lw.moe.w13.isV6()) lw.moe.w13.descs.va else 0,
                .w2_descs_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .expert_mod = n_exp,
                .k_cols = inter,
                .row_off_gate = row_off_gate,
                .row_off_up = row_off_up,
                .col_off = lw.moe.w2.desc0.col_off,
                .rot_in = lw.moe.w2.desc0.rot_in,
                .rot_out = lw.moe.w13.desc0.rot_out,
                .col_seed = if (lw.moe.w2.isV6()) lw.moe.w2.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                .row_seed = if (lw.moe.w13.isV6()) lw.moe.w13.v6_desc0.row_seed else abi.HIX2_SEED_ROW,
                .flags = (if (lw.moe.w2.isV6()) @as(u32, 0) else 1) | ep_bits,
                .pad = 0,
                .sorted_ids_va = if (use_compact_v6) rk.scratch.srt.va else 0,
                .num_ctas_va = if (use_compact_v6) rk.scratch.ncta.va else 0,
            };
            if (use_compact_v6) {
                const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
                const gx_compact: u32 = @max(@as(u32, 1), @min(cu_count * 8, (pairs + 7) / 8));
                try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_v6_i8, .{ gx_compact, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_v6_args), null, q_pipe);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_v6_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_v6_args), null, q_pipe);
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            return;
        } else if (tiles <= 4) {
            const sf_args = abi.Hix2Qwen4MoeSwigluFwhtArgs{
                .gu_va = rk.scratch.gu.va,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .expert_mod = n_exp,
                .k_cols = inter,
                .row_off_gate = row_off_gate,
                .row_off_up = row_off_up,
                .col_off = lw.moe.w2.desc0.col_off,
                .rot_out = lw.moe.w13.desc0.rot_out,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_args), null, q_pipe);
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            return;
        }
    }

    if (lw.moe.w13.desc0.rot_out > 1) {
        try submitW13Unrot(self, rk, lw.moe.w13, inter, lw.moe.w13_part_off, rk.scratch.gu.va, pairs, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    const fw2 = abi.Hix2FwhtQuantI8Args{
        .x_va = rk.scratch.gu.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = if (is_v6_moe) 0 else lw.moe.w2.descs.va,
        .router_ids_va = if (is_v6_moe) 0 else rids_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .n_rows = pairs,
        .x_src_div = 1,
        .expert_mod = if (is_v6_moe) 1 else n_exp,
        .k_cols = inter,
        .rot_in = lw.moe.w2.desc0.rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = lw.moe.w2.desc0.col_off,
        .seed = if (lw.moe.w2.isV6()) lw.moe.w2.v6_desc0.col_seed else abi.HIX2_SEED_COL,
    };
    try submitV5FwhtQuantArgs(self, rk, fw2, q_pipe);
    try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
}

fn submitRoutedW2Unrot(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    rids_va: u64,
    r_out_va: u64,
    pairs: u32,
    H: u32,
    ep_bits: u32,
) !void {
    if (lw.moe.w2.desc0.rot_out <= 1) return;
    const n_exp: u32 = rk.w.mc.n_routed_experts;
    if (lw.moe.w2.isFitq()) {
        const k_ur = if (lw.moe.w2.isFitq2()) rk.k.fitq2.unrot_out else rk.k.fitq.unrot_out;
        const ur_f = abi.Hix2FitqUnrotOutArgs{
            .y_va = r_out_va,
            .out_signs_va = 0,
            .descs_va = lw.moe.w2.descs.va,
            .eids_va = rids_va,
            .n_rows = pairs,
            .n_cols = H,
            .rot_out = lw.moe.w2.desc0.rot_out,
            .out_stride = H,
            .expert_mod = fitqPackedExpertMod(rk, n_exp),
            .is_f32 = 0,
        };
        try self.device.submitKernelEx(rk.q, k_ur, .{ (H + 511) / 512, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_f), null, q_pipe);
    } else if (lw.moe.w2.isV6()) {
        const ur2_v6 = abi.Hix2V6MulRowScaleMoeArgs{
            .inout_va = r_out_va,
            .descs_va = lw.moe.w2.descs.va,
            .router_ids_va = rids_va,
            .pairs = pairs,
            .n_cols = H,
            .expert_mod = n_exp,
            ._pad = ep_bits,
        };
        try self.device.submitKernelEx(rk.q, rk.k.v6_unrot_out_128_moe, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2_v6), null, q_pipe);
    } else {
        const ur2 = abi.Hix2UnrotOut128Args{
            .in_va = r_out_va,
            .out_va = r_out_va,
            .m_tokens = pairs,
            .n_cols = H,
            .row_off = lw.moe.w2.desc0.row_off,
            .seed = abi.HIX2_SEED_ROW,
            .is_f32 = 0,
            .out_stride = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null, q_pipe);
    }
}

/// Returns whether W2 output unrotation must be deferred during each expert wave and
/// run once after all waves finish (true whenever multi-wave paging is active so
/// full-pair unrot never double-unrotates earlier waves' outputs).
fn shouldDeferWaveW2Unrot(rot_out: u32) bool {
    return rot_out > 1;
}

fn shouldDeferWaveW2UnrotHandle(w2: types.V5WeightHandle) bool {
    // HI2BLOB7 executes per-expert unrotation immediately inside `submitRoutedMoeHi2V7`.
    if (w2.isV7()) return false;
    // When FITQ out_signs live inside evictable VRAM slots, W2 unrotation must run per wave.
    // Once W2 out_signs are resident in permanent VRAM, deferral & moe_unrot_reduce are safe.
    if (w2.isFitq() and !w2.fitq_out_signs_resident) return false;
    return shouldDeferWaveW2Unrot(w2.desc0.rot_out);
}

fn fitqPackedExpertMod(rk: Qwen4RankView, n_exp: u32) u32 {
    return if (rk.w.sh.moe_ep and rk.w.sh.moe_ep_world > 1)
        n_exp | (@as(u32, rk.w.sh.moe_ep_world) << 16) | (@as(u32, rk.w.sh.moe_ep_rank) << 24)
    else
        n_exp;
}

fn canUseFitqUnrotReduce(
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    m_tot: u32,
    H: u32,
) bool {
    if (rk.k.is_metal) return false;
    return lw.moe.w2.isFitq() and
        lw.moe.w2.desc0.rot_out > 1 and
        lw.moe.w2.fitq_out_signs_resident and
        (H & 3) == 0 and
        rk.scratch.gu.size >= @as(usize, m_tot) * H * 2;
}

fn submitFitqMoeUnrotReduce(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    m_tot: u32,
    top_k: u32,
    H: u32,
) !void {
    const k_ur = if (lw.moe.w2.isFitq2()) rk.k.fitq2.moe_unrot_reduce else rk.k.fitq.moe_unrot_reduce;
    const args = abi.Hix2FitqMoeUnrotReduceArgs{
        .y_pairs_va = rk.scratch.r_out.va,
        .sorted_ids_va = 0,
        .eids_va = rk.scratch.rids.va,
        .weights_va = rk.scratch.rwts.va,
        .descs_va = lw.moe.w2.descs.va,
        .out_va = rk.scratch.gu.va,
        .n_tokens = m_tot,
        .top_k = top_k,
        .n_cols = H,
        .y_stride = H,
        .out_stride = H,
        .expert_mod = fitqPackedExpertMod(rk, rk.w.mc.n_routed_experts),
        .y_f32 = 0,
        .out_f32 = 0,
        .accum = 0,
    };
    try self.device.submitKernelEx(rk.q, k_ur, .{ (H + 511) / 512, m_tot, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn canDeferW2Unrot(
    w: usize,
    need_sub_batches: bool,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    H: u32,
    top_k: u32,
) bool {
    return w > 1 and !need_sub_batches and rk.w.sh.moe_ep and
        !lw.moe.w2.isFitq() and !lw.moe.w2.isGgml() and !lw.moe.w2.isV7() and
        lw.moe.w2.desc0.rot_out == 128 and
        (H & 127) == 0 and top_k <= 16;
}

pub fn submitRoutedMoe(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    m_tokens: u32,
    pairs: u32,
    sh_state: ?*SharedStage,
    early_fwht_w13: bool,
    defer_w2_unrot: bool,
) !void {
    return submitRoutedMoeEx(self, rk, lw, blk_in_va, rids_va, r_out_va, m_tokens, pairs, sh_state, early_fwht_w13, defer_w2_unrot, false);
}

pub fn submitRoutedMoeEx(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    m_tokens: u32,
    pairs: u32,
    sh_state: ?*SharedStage,
    early_fwht_w13: bool,
    defer_w2_unrot: bool,
    force_grouped: bool,
) !void {
    return submitRoutedMoeWave(self, rk, lw, blk_in_va, rids_va, r_out_va, m_tokens, pairs, pairs, mcExpertCountOrFallback(rk), sh_state, early_fwht_w13, defer_w2_unrot, force_grouped);
}

fn mcExpertCountOrFallback(rk: Qwen4RankView) u32 {
    return if (rk.w.sh.moe_ep) rk.w.sh.n_routed_experts_local else rk.w.mc.n_routed_experts;
}

fn findLayerIndex(rk: Qwen4RankView, lw: *const types.LayerWeights) ?usize {
    if (rk.w.layers.len == 0) return null;
    const base = @intFromPtr(rk.w.layers.ptr);
    const addr = @intFromPtr(lw);
    const stride = @sizeOf(types.LayerWeights);
    if (addr < base) return null;
    const diff = addr - base;
    if ((diff % stride) != 0) return null;
    const idx = diff / stride;
    return if (idx < rk.w.layers.len) idx else null;
}

fn resolveHi2V7ExpertMats(
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    eid: u32,
) !struct { e13: hi2_v7_loader.Hi2V7Mat, e2: hi2_v7_loader.Hi2V7Mat } {
    if (lw.moe.v7_w13) |e13_list| {
        const e2_list = lw.moe.v7_w2 orelse return error.MissingHi2V7Mat;
        if (eid >= e13_list.len or eid >= e2_list.len) return error.InvalidExpertId;
        return .{ .e13 = e13_list[eid], .e2 = e2_list[eid] };
    }
    const ep: *const expert_pager.MoeExpertPager = if (rk.w.expert_pager) |*p| p else return error.MissingHi2V7Mat;
    const layer_idx = findLayerIndex(rk, lw) orelse return error.InvalidLayerIndex;
    if (eid >= ep.core.num_experts) return error.InvalidExpertId;
    const slot_va = ep.getExpertActiveSlotVa(layer_idx, eid) orelse return error.ExpertNotResident;
    const meta = ep.getExpertMeta(layer_idx, eid);
    const d13_va = lw.moe.w13.descs.va + @as(u64, eid) * @sizeOf(abi.Hix2Hi2V7Desc);
    const d2_va = lw.moe.w2.descs.va + @as(u64, eid) * @sizeOf(abi.Hix2Hi2V7Desc);
    return .{
        .e13 = meta.makeHi2V7MatW13(slot_va, d13_va),
        .e2 = meta.makeHi2V7MatW2(slot_va, d2_va),
    };
}

fn validGroupedHi2V7RotIn(mat: hi2_v7_loader.Hi2V7Mat) bool {
    return (mat.rot_in == 128 or mat.rot_in == 256 or mat.rot_in == 512) and
        mat.cols > 0 and (mat.cols % mat.rot_in) == 0;
}

pub fn canUseGroupedHi2V7Moe(
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    pairs: u32,
    H: u32,
    inter: u32,
) bool {
    const kv7 = rk.k.hi2_v7 orelse return false;
    if (kv7.moe_fwht_i8 == null or kv7.moe_gemv_pair == null or kv7.moe_gemv_pair_unrot128 == null) return false;
    if (lw.moe.v7_w13_tbl.va == 0 or lw.moe.v7_w2_tbl.va == 0) return false;
    if (pairs == 0 or pairs > 65535) return false;
    if (H == 0 or (H % 128) != 0 or inter == 0 or (inter % 128) != 0) return false;

    const p_usize: usize = @intCast(pairs);
    if (p_usize * @as(usize, @max(H, inter)) > rk.scratch.x_i8.size) return false;
    if (p_usize * @sizeOf(f32) > rk.scratch.x_sc.size) return false;
    if (p_usize * @as(usize, 2 * inter) * @sizeOf(u16) > rk.scratch.gu.size) return false;
    if (p_usize * @as(usize, H) * @sizeOf(u16) > rk.scratch.r_out.size) return false;

    if (lw.moe.v7_w13 == null or lw.moe.v7_w2 == null) {
        const pg = lw.moe.v7_paged_grouped orelse return false;
        if (pg.has_w2_col_off and kv7.is_metal) return false; // Metal moe_fwht_i8 doesn't read entry->pad0 col_off yet
        return pg.n_exp > 0;
    }
    const e13_list = lw.moe.v7_w13.?;
    const e2_list = lw.moe.v7_w2.?;
    if (e13_list.len == 0 or e13_list.len != e2_list.len) return false;

    for (e13_list) |m13| {
        if (m13.desc_va == 0) continue; // non-local EP expert
        if (!hi2_v7_loader.isGpuDirectCodec(m13.uniform_cid)) return false;
        if ((m13.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0) return false;
        if (m13.rot_out != 1) return false;
        if (m13.col_off != 0) return false; // non-zero col_off W13 uses per-expert col_off FWHT fallback
        if (!validGroupedHi2V7RotIn(m13)) return false;
    }
    for (e2_list) |m2| {
        if (m2.desc_va == 0) continue; // non-local EP expert
        if (!hi2_v7_loader.isGpuDirectCodec(m2.uniform_cid)) return false;
        if ((m2.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0) return false;
        if (m2.k_out != 0) return false;
        if (m2.rot_out != 1 and m2.rot_out != 128) return false;
        if (m2.rot_out == 128 and (m2.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0 and m2.post_unrot_scale_va == 0) {
            return false;
        }
        if (m2.col_off != 0 and kv7.is_metal) return false; // Metal moe_fwht_i8 doesn't read entry->pad0 col_off yet
        if (!validGroupedHi2V7RotIn(m2)) return false;
    }
    return true;
}

fn moeSortedW13Flags(ep_bits: u32, w13_has_k_out: bool, top_k: u32) u32 {
    if (!w13_has_k_out or top_k <= 1) return ep_bits;
    std.debug.assert(top_k <= abi.HIX2_HI2V7_X_RAW_DIV_MASK);
    return ep_bits | (top_k << abi.HIX2_HI2V7_X_RAW_DIV_SHIFT);
}

fn canDedupHi2V7W13(
    is_metal: bool,
    top_k: u32,
    pairs: u32,
    n_exp: u32,
    v7_w13: ?[]const hi2_v7_loader.Hi2V7Mat,
) bool {
    if (!is_metal or top_k <= 1 or pairs % top_k != 0 or n_exp == 0) return false;
    const e13_list = v7_w13 orelse return false;
    const seed0 = e13_list[0].col_seed;
    const rot0 = e13_list[0].rot_in;
    for (e13_list) |m13| {
        if (m13.k_out > 0 or m13.col_seed != seed0 or m13.rot_in != rot0 or m13.inv_col_scale_va != 0) {
            return false;
        }
    }
    return true;
}

fn submitRoutedMoeHi2V7Grouped(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    m_tokens: u32,
    pairs: u32,
    top_k: u32,
    H: u32,
    inter: u32,
    sh_state: ?*SharedStage,
) !void {
    const kv7 = rk.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
    const k_fwht = kv7.moe_fwht_i8 orelse return error.MissingHi2V7Kernels;
    const k_gemv = kv7.moe_gemv_pair orelse return error.MissingHi2V7Kernels;
    const k_gemv_ur = kv7.moe_gemv_pair_unrot128 orelse return error.MissingHi2V7Kernels;
    const n_exp: u32 = if (lw.moe.v7_w13) |e13_l| @intCast(e13_l.len) else lw.moe.v7_paged_grouped.?.n_exp;

    // Token-sorted grouped prefill: RDNA3 uses WMMA_i8 (BM=32/64/128), RDNA2 uses Wave32 sdot4 (BM=32).
    // Reuses Hix2Qwen4Hi2V7MoeGemmArgs & qwen4_moe sort_hist/sort_scatter cleanly.
    const want_sorted_wmma = kv7.is_rdna3 and
        m_tokens >= 16 and pairs >= 64 and
        n_exp <= 512 and
        ((2 * inter) % 128) == 0 and (H % 128) == 0 and
        kv7.moe_gemm_sorted_wmma_bm32 != null and
        kv7.moe_gemm_sorted_wmma_bm64 != null and
        kv7.moe_gemm_sorted_wmma_bm32_unrot128 != null and
        kv7.moe_gemm_sorted_wmma_bm64_unrot128 != null;
    const want_sorted_sdot4 = !kv7.is_metal and
        m_tokens >= 16 and pairs >= 64 and
        n_exp <= 512 and
        ((2 * inter) % 128) == 0 and (H % 128) == 0 and
        kv7.moe_gemm_sorted_sdot4_bm32 != null and
        kv7.moe_gemm_sorted_sdot4_bm32_unrot128 != null;
    if (want_sorted_wmma or want_sorted_sdot4) {
        var sorted_ok = true;
        var bm128_codecs_ok = true;
        var p3tri_w13_ok = true;
        var p3tri_w2_ok = true;
        var uniform_w13_fwht = true;
        var ref_rot_in: u16 = 0;
        var ref_col_seed: u32 = 0;
        var ref_col_off: u32 = 0;
        var has_ref = false;
        var w13_has_k_out = false;
        if (lw.moe.v7_w13) |e13_list| {
            const e2_list = lw.moe.v7_w2.?;
            for (e13_list) |m13| {
                if (m13.desc_va == 0) continue;
                if (m13.k_out > 0) w13_has_k_out = true;
                if (m13.uniform_cid == hi2_v7_loader.hi2_v7.V7_DRAFT_U2_CODE_ID or (m13.blk_k != 0 and m13.exp_u4_va != 0)) {
                    sorted_ok = false;
                    break;
                }
                const c13 = m13.uniform_cid;
                if (!(c13 == 5 or c13 == 6 or c13 == 9 or c13 == 10 or c13 == 17 or c13 == 18 or c13 == 38 or c13 == abi.HIX2_HI2V7_CID_PLAIN8)) {
                    p3tri_w13_ok = false;
                    bm128_codecs_ok = false;
                }
                if (m13.inv_col_scale_va != 0) {
                    uniform_w13_fwht = false;
                } else if (!has_ref) {
                    ref_rot_in = m13.rot_in;
                    ref_col_seed = m13.col_seed;
                    ref_col_off = m13.col_off;
                    has_ref = true;
                } else if (m13.rot_in != ref_rot_in or m13.col_seed != ref_col_seed or m13.col_off != ref_col_off) {
                    uniform_w13_fwht = false;
                }
            }
            if (sorted_ok) {
                for (e2_list) |m2| {
                    if (m2.desc_va == 0) continue;
                    if (m2.uniform_cid == hi2_v7_loader.hi2_v7.V7_DRAFT_U2_CODE_ID or m2.rot_out != 128 or (m2.blk_k != 0 and m2.exp_u4_va != 0)) {
                        sorted_ok = false;
                        break;
                    }
                    const c2 = m2.uniform_cid;
                    if (!(c2 == 5 or c2 == 6 or c2 == 9 or c2 == 10 or c2 == 17 or c2 == 18 or c2 == 38 or c2 == abi.HIX2_HI2V7_CID_PLAIN8)) {
                        p3tri_w2_ok = false;
                        bm128_codecs_ok = false;
                    }
                }
            }
        } else {
            const pg = lw.moe.v7_paged_grouped.?;
            sorted_ok = pg.sorted_ok;
            bm128_codecs_ok = pg.bm128_codecs_ok;
            p3tri_w13_ok = pg.p3tri_w13_ok;
            p3tri_w2_ok = pg.p3tri_w2_ok;
            uniform_w13_fwht = pg.uniform_w13_fwht;
            ref_rot_in = pg.w13_rot_in;
            ref_col_seed = pg.w13_col_seed;
            ref_col_off = pg.w13_col_off;
            has_ref = (pg.w13_rot_in > 0);
            w13_has_k_out = pg.has_w13_k_out;
        }
        const sorted_k_out_ok = !w13_has_k_out or top_k <= abi.HIX2_HI2V7_X_RAW_DIV_MASK;
        if (sorted_ok and uniform_w13_fwht and has_ref and ref_rot_in > 0 and (H % ref_rot_in) == 0 and sorted_k_out_ok) {
            const can_bm128 = (want_sorted_wmma and bm128_codecs_ok and pairs >= 24576 and kv7.moe_gemm_sorted_wmma_bm128 != null and kv7.moe_gemm_sorted_wmma_bm128_unrot128 != null);
            const can_sdot4_bm64 = (!want_sorted_wmma and p3tri_w13_ok and p3tri_w2_ok and n_exp > 0 and
                @as(u64, pairs) >= @as(u64, n_exp) * 24 and
                kv7.moe_gemm_sorted_sdot4_bm64_p3tri != null and kv7.moe_gemm_sorted_sdot4_bm64_unrot128_p3tri != null);
            const tile_bm: u32 = if (want_sorted_wmma)
                (if (can_bm128) 128 else if (pairs >= 12288) 64 else 32)
            else if (can_sdot4_bm64)
                64
            else
                32;
            const is_ep = rk.w.sh.moe_ep;
            const ep_bits: u32 = if (is_ep)
                ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
            else
                0;
            const max_g_mem: u32 = if (n_exp > 0)
                @intCast(@min(@as(usize, 32), rk.scratch.gu.size / (@as(usize, n_exp) * 4)))
            else
                0;
            const pairs_ctas: u32 = (pairs + 255) / 256;
            const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
            const g_sort_par: u32 = @max(@as(u32, 1), @min(pairs_ctas, @min(cu_count, max_g_mem)));
            const spa = abi.Hix2Qwen4MoeSortParArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .cta_hist_va = rk.scratch.gu.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = tile_bm,
                .num_ctas_sort = g_sort_par,
                .pad = ep_bits,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_hist, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, q_pipe);
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_scatter, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, q_pipe);

            if (w13_has_k_out) {
                const fw13_sorted_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
                    .x_va = blk_in_va,
                    .expert_tbl_va = lw.moe.v7_w13_tbl.va,
                    .router_ids_va = rids_va,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .pairs = pairs,
                    .x_src_div = top_k,
                    .x_stride = H,
                    .k_cols = H,
                    .expert_mod = n_exp,
                    .swiglu_mode = 0,
                };
                try self.device.submitKernelEx(rk.q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13_sorted_args), null, q_par);
            } else {
                try hi2_v7_loader.launchFwhtQuantI8WithColOff(
                    self.device,
                    rk.q,
                    kv7,
                    blk_in_va,
                    0,
                    rk.scratch.x_i8.va,
                    rk.scratch.x_sc.va,
                    m_tokens,
                    H,
                    ref_rot_in,
                    ref_col_off,
                    ref_col_seed,
                    q_par,
                );
            }

            const eff_exp: u32 = if (is_ep) rk.w.sh.n_routed_experts_local else n_exp;
            const moe_grid_y: u32 = types.moeMaxCtas(pairs, eff_exp, tile_bm);
            const k_w13_sorted = if (want_sorted_wmma)
                (if (tile_bm == 128) kv7.moe_gemm_sorted_wmma_bm128.? else if (tile_bm == 64) kv7.moe_gemm_sorted_wmma_bm64.? else kv7.moe_gemm_sorted_wmma_bm32.?)
            else if (tile_bm == 64)
                kv7.moe_gemm_sorted_sdot4_bm64_p3tri.?
            else if (p3tri_w13_ok and kv7.moe_gemm_sorted_sdot4_bm32_p3tri != null)
                kv7.moe_gemm_sorted_sdot4_bm32_p3tri.?
            else
                kv7.moe_gemm_sorted_sdot4_bm32.?;
            const moe_block_t_w13: u32 = if (want_sorted_wmma and tile_bm >= 64) 512 else 256;
            const moe_block_t_w2: u32 = if (want_sorted_wmma and tile_bm >= 64) 512 else 256;
            const w13_mm = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeGemmArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_raw_va = blk_in_va,
                .expert_tbl_va = lw.moe.v7_w13_tbl.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .out_va = rk.scratch.gu.va,
                .pairs = pairs,
                .x_src_div = if (w13_has_k_out) 1 else top_k,
                .out_stride = 2 * inter,
                .x_stride = H,
                .x_raw_stride = H,
                .expert_mod = n_exp,
                .flags = moeSortedW13Flags(ep_bits, w13_has_k_out, top_k),
                .r_total = 2 * inter,
            };
            try self.device.submitKernelEx(rk.q, k_w13_sorted, .{ (2 * inter) / 128, moe_grid_y, 1 }, .{ moe_block_t_w13, 1, 1 }, 0, std.mem.asBytes(&w13_mm), null, q_pipe);

            const fw2_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
                .x_va = rk.scratch.gu.va,
                .expert_tbl_va = lw.moe.v7_w2_tbl.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .x_src_div = 1,
                .x_stride = 2 * inter,
                .k_cols = inter,
                .expert_mod = n_exp,
                .swiglu_mode = 1,
            };
            try self.device.submitKernelEx(rk.q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_args), null, q_pipe);

            const w2_mm = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeGemmArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_raw_va = 0,
                .expert_tbl_va = lw.moe.v7_w2_tbl.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .out_va = r_out_va,
                .pairs = pairs,
                .x_src_div = 1,
                .out_stride = H,
                .x_stride = inter,
                .x_raw_stride = 0,
                .expert_mod = n_exp,
                .flags = ep_bits,
                .r_total = H,
            };
            const k_w2_sorted = if (want_sorted_wmma)
                (if (tile_bm == 128) kv7.moe_gemm_sorted_wmma_bm128_unrot128.? else if (tile_bm == 64) kv7.moe_gemm_sorted_wmma_bm64_unrot128.? else kv7.moe_gemm_sorted_wmma_bm32_unrot128.?)
            else if (tile_bm == 64)
                kv7.moe_gemm_sorted_sdot4_bm64_unrot128_p3tri.?
            else if (p3tri_w2_ok and kv7.moe_gemm_sorted_sdot4_bm32_unrot128_p3tri != null)
                kv7.moe_gemm_sorted_sdot4_bm32_unrot128_p3tri.?
            else
                kv7.moe_gemm_sorted_sdot4_bm32_unrot128.?;
            try self.device.submitKernelEx(rk.q, k_w2_sorted, .{ H / 128, moe_grid_y, 1 }, .{ moe_block_t_w2, 1, 1 }, 0, std.mem.asBytes(&w2_mm), null, q_pipe);
            return;
        }
    }
    // Deduplicate w13 FWHT+int8 quant (8x less work & DRAM traffic!) on Metal when all routed
    // experts share the same col_seed and rot_in with no inv_col_scale and no per-expert outliers.
    const can_dedup_w13: bool = canDedupHi2V7W13(rk.k.is_metal, top_k, pairs, n_exp, lw.moe.v7_w13);
    const w13_dedup_flag: u32 = if (can_dedup_w13) abi.HIX2_HI2V7_X_DEDUP_BIT else 0;

    // 1. Batched w13 FWHT + int8 quantization across unique tokens (dedup) or active pairs.
    const fw13_rows: u32 = if (can_dedup_w13) (pairs / top_k) else pairs;
    const fw13_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
        .x_va = blk_in_va,
        .expert_tbl_va = lw.moe.v7_w13_tbl.va,
        .router_ids_va = rids_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .pairs = fw13_rows,
        .x_src_div = if (can_dedup_w13) 1 else top_k,
        .x_stride = H,
        .k_cols = H,
        .expert_mod = n_exp,
        .swiglu_mode = if (can_dedup_w13) 2 else 0,
    };
    // Deduped w13 FWHT reads only blk_in (shared across all experts, zero router_ids dep),
    // so run q_par alongside router/shared_expert on Metal.
    const fw13_opts: hal.DispatchOpts = if (can_dedup_w13) q_par else q_pipe;
    try self.device.submitKernelEx(rk.q, k_fwht, .{ fw13_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13_args), null, fw13_opts);
    // Only advance shared expert if fw13 issued a q_pipe barrier draining prior sh_gate/sh_up.
    if (fw13_opts.barrier) {
        if (sh_state) |ss| {
            if (ss.* != .done and ss.* != .gate_up_mm_main) {
                try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_par);
            }
        }
    }

    const use_bm64: bool = pairs >= @as(u32, n_exp) * 24 and
        kv7.moe_gemm_nax_w13_bm64 != null and
        kv7.moe_gemm_nax_w2_unrot128_bm64 != null and
        (inter & 127) == 0 and
        ((2 * inter) % 64 == 0);
    const nax_tile_bm: u32 = if (use_bm64) 64 else 16;
    const max_tiles: u32 = types.moeMaxCtas(pairs, n_exp, nax_tile_bm);
    const can_nax_prefill: bool = blk: {
        if (pairs < 64 or n_exp > 512 or top_k == 0) break :blk false;
        if (kv7.moe_gemm_nax_w13 == null or kv7.moe_gemm_nax_w2_unrot128 == null) break :blk false;
        if (rk.k.moe_sort_tiles_1cta.symbol_ptr == 0) break :blk false;
        if ((2 * inter) % 32 != 0 or H % 128 != 0 or inter % 32 != 0) break :blk false;
        if (rk.scratch.srt.size < @as(usize, pairs) * 4) break :blk false;
        if (rk.scratch.cta.size < @as(usize, max_tiles) * 16) break :blk false;
        if (rk.scratch.ncta.size < 8) break :blk false;
        break :blk true;
    };

    if (can_nax_prefill) {
        const m_tok_sort: u32 = pairs / top_k;
        if (m_tok_sort * top_k == pairs) {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .m_tokens = m_tok_sort,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = nax_tile_bm,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_tiles_1cta, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_pipe);

            // 2. Sorted NAX w13 GEMM (reads & decodes each hit expert weight ONCE per tile!).
            const w13_nax = hi2_v7_loader.Hix2Qwen4Hi2V7MoeSortedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_raw_va = blk_in_va,
                .expert_tbl_va = lw.moe.v7_w13_tbl.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .out_va = rk.scratch.gu.va,
                .pairs = pairs,
                .x_src_div = top_k,
                .out_stride = 2 * inter,
                .x_stride = H,
                .x_raw_stride = H,
                .expert_mod = n_exp,
                .flags = abi.HIX2_HI2V7_USE_SLC_BIT | w13_dedup_flag,
                .pad0 = 0,
            };
            if (use_bm64) {
                const use_bn128 = kv7.moe_gemm_nax_w13_bm64_bn128 != null and ((2 * inter) & 127) == 0 and (H & 127) == 0;
                if (use_bn128) {
                    try self.device.submitKernelEx(rk.q, kv7.moe_gemm_nax_w13_bm64_bn128.?, .{ (2 * inter) / 128, max_tiles, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, q_pipe);
                } else {
                    try self.device.submitKernelEx(rk.q, kv7.moe_gemm_nax_w13_bm64.?, .{ (2 * inter) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, q_pipe);
                }
            } else {
                try self.device.submitKernelEx(rk.q, kv7.moe_gemm_nax_w13.?, .{ (2 * inter) / 32, max_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, q_pipe);
            }

            // 3. Batched w2 fused SwiGLU + FWHT + int8 quantization.
            const fw2_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
                .x_va = rk.scratch.gu.va,
                .expert_tbl_va = lw.moe.v7_w2_tbl.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .x_src_div = 1,
                .x_stride = 2 * inter,
                .k_cols = inter,
                .expert_mod = n_exp,
                .swiglu_mode = 1,
            };
            // Restore block=256 (M5U microbench showed block=128 regressed 0.94x on K=512).
            try self.device.submitKernelEx(rk.q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_args), null, q_pipe);

            // 4. Sorted NAX w2 GEMM + fused in-register FWHT-128 unrotation.
            const w2_nax = hi2_v7_loader.Hix2Qwen4Hi2V7MoeSortedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_raw_va = 0,
                .expert_tbl_va = lw.moe.v7_w2_tbl.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .out_va = r_out_va,
                .pairs = pairs,
                .x_src_div = 1,
                .out_stride = H,
                .x_stride = inter,
                .x_raw_stride = 0,
                .expert_mod = n_exp,
                .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
                .pad0 = 0,
            };
            const w2_nax_kern = if (use_bm64) kv7.moe_gemm_nax_w2_unrot128_bm64.? else kv7.moe_gemm_nax_w2_unrot128.?;
            const w2_threads: u32 = if (use_bm64) 256 else 128;
            try self.device.submitKernelEx(rk.q, w2_nax_kern, .{ H / 128, max_tiles, 1 }, .{ w2_threads, 1, 1 }, 0, std.mem.asBytes(&w2_nax), null, q_pipe);
            return;
        }
    }

    // 2. Batched w13 GEMV across all active pairs and 16-row output tiles.
    const w13_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeGemvArgs{
        .x_i8_va = rk.scratch.x_i8.va,
        .x_sc_va = rk.scratch.x_sc.va,
        .x_raw_va = blk_in_va,
        .expert_tbl_va = lw.moe.v7_w13_tbl.va,
        .router_ids_va = rids_va,
        .out_va = rk.scratch.gu.va,
        .pairs = pairs,
        .x_src_div = top_k,
        .out_stride = 2 * inter,
        .x_stride = H,
        .x_raw_stride = H,
        .expert_mod = n_exp,
        .flags = abi.HIX2_HI2V7_USE_SLC_BIT | w13_dedup_flag,
        .pad0 = 0,
    };
    const p3tri_gemv_w13_ok: bool = blk_pw13: {
        if (rk.k.is_metal or kv7.moe_gemv_pair_sk4_p3tri == null) break :blk_pw13 false;
        const e13_list = lw.moe.v7_w13 orelse {
            const pg = lw.moe.v7_paged_grouped orelse break :blk_pw13 false;
            break :blk_pw13 pg.sorted_ok and pg.p3tri_w13_ok;
        };
        for (e13_list) |m13| {
            if (m13.desc_va == 0) continue;
            if (m13.blk_k != 0 and m13.exp_u4_va != 0) break :blk_pw13 false;
            const c = m13.uniform_cid;
            if (!(c == 5 or c == 6 or c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk_pw13 false;
        }
        break :blk_pw13 true;
    };
    const p3tri_gemv_w2_ok: bool = blk_pw2: {
        if (rk.k.is_metal or kv7.moe_gemv_pair_unrot128_p3tri == null) break :blk_pw2 false;
        const e2_list = lw.moe.v7_w2 orelse {
            const pg = lw.moe.v7_paged_grouped orelse break :blk_pw2 false;
            break :blk_pw2 pg.sorted_ok and pg.p3tri_w2_ok;
        };
        for (e2_list) |m2| {
            if (m2.desc_va == 0) continue;
            if (m2.rot_out != 128 or (m2.blk_k != 0 and m2.exp_u4_va != 0)) break :blk_pw2 false;
            const c = m2.uniform_cid;
            if (!(c == 5 or c == 6 or c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk_pw2 false;
        }
        break :blk_pw2 true;
    };
    if (rk.k.is_metal) {
        const w13_f32_ok: bool = blk_wf32: {
            if (kv7.moe_gemv_pair_f32 == null or (H & 7) != 0) break :blk_wf32 false;
            const e13_list = lw.moe.v7_w13 orelse break :blk_wf32 false;
            for (e13_list) |m13| {
                if (m13.desc_va == 0) continue;
                if ((m13.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0 or m13.blk_k != 0) break :blk_wf32 false;
                const c = m13.uniform_cid;
                if (!(c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk_wf32 false;
            }
            break :blk_wf32 true;
        };
        const k_w13 = if (w13_f32_ok) kv7.moe_gemv_pair_f32.? else k_gemv;
        try self.device.submitKernelEx(rk.q, k_w13, .{ (2 * inter) / 16, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, q_pipe);
    } else if (p3tri_gemv_w13_ok) {
        try self.device.submitKernelEx(rk.q, kv7.moe_gemv_pair_sk4_p3tri.?, .{ (2 * inter) / 16, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, q_pipe);
    } else if (kv7.moe_gemv_pair_sk4) |k_sk4| {
        try self.device.submitKernelEx(rk.q, k_sk4, .{ (2 * inter) / 16, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, q_pipe);
    } else {
        try self.device.submitKernelEx(rk.q, k_gemv, .{ (2 * inter) / 64, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_args), null, q_pipe);
    }

    // 3. Batched w2 fused SwiGLU + FWHT + int8 quantization (no separate mtp_swiglu launch).
    // On Metal with K=512, fuse SwiGLU+FWHT+quant directly into w2 unrot128 (zero launch + zero barrier + zero x_i8 DRAM round-trip).
    const w2_fwht_fused_ok: bool = blk_w2f: {
        if (!rk.k.is_metal or inter != 512 or (H & 127) != 0 or kv7.moe_gemv_pair_fwht_unrot128 == null) break :blk_w2f false;
        const e2_list = lw.moe.v7_w2 orelse break :blk_w2f false;
        for (e2_list) |m2| {
            if (m2.desc_va == 0) continue;
            if ((m2.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0 or m2.blk_k != 0 or m2.k_out != 0 or
                m2.rot_in > 128 or m2.rot_out != 128 or m2.inv_col_scale_va != 0) break :blk_w2f false;
            const c = m2.uniform_cid;
            if (!(c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk_w2f false;
        }
        break :blk_w2f true;
    };
    if (sh_state) |ss| {
        if (ss.* != .done and ss.* != .gate_up_mm_main) {
            try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_par);
        }
    }
    if (w2_fwht_fused_ok) {
        const w2f_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeGemvArgs{
            .x_i8_va = 0,
            .x_sc_va = 0,
            .x_raw_va = rk.scratch.gu.va,
            .expert_tbl_va = lw.moe.v7_w2_tbl.va,
            .router_ids_va = rids_va,
            .out_va = r_out_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = H,
            .x_stride = inter,
            .x_raw_stride = 2 * inter,
            .expert_mod = n_exp,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            .pad0 = 0,
        };
        try self.device.submitKernelEx(rk.q, kv7.moe_gemv_pair_fwht_unrot128.?, .{ H / 128, pairs, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&w2f_args), null, q_pipe);
        if (sh_state) |ss| {
            if (ss.* != .done and ss.* != .gate_up_mm_main) {
                try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_par);
            }
        }
        return;
    }
    const fw2_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
        .x_va = rk.scratch.gu.va,
        .expert_tbl_va = lw.moe.v7_w2_tbl.va,
        .router_ids_va = rids_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .pairs = pairs,
        .x_src_div = 1,
        .x_stride = 2 * inter,
        .k_cols = inter,
        .expert_mod = n_exp,
        .swiglu_mode = 1,
    };
    // Restore block=256 (M5U microbench showed block=128 regressed 0.94x on K=512).
    try self.device.submitKernelEx(rk.q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_args), null, q_pipe);
    if (sh_state) |ss| {
        if (ss.* != .done and ss.* != .gate_up_mm_main) {
            try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_par);
        }
    }

    // 4. Batched w2 GEMV + fused in-register FWHT-128 unrotation + OUTER_SVH post_unrot_scale.
    const w2_args = types.hi2v7_moe_abi.Hix2Qwen4Hi2V7MoeGemvArgs{
        .x_i8_va = rk.scratch.x_i8.va,
        .x_sc_va = rk.scratch.x_sc.va,
        .x_raw_va = 0,
        .expert_tbl_va = lw.moe.v7_w2_tbl.va,
        .router_ids_va = rids_va,
        .out_va = r_out_va,
        .pairs = pairs,
        .x_src_div = 1,
        .out_stride = H,
        .x_stride = inter,
        .x_raw_stride = 0,
        .expert_mod = n_exp,
        .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
        .pad0 = 0,
    };
    const k_w2_gemv = if (p3tri_gemv_w2_ok) kv7.moe_gemv_pair_unrot128_p3tri.? else k_gemv_ur;
    const w2_block_x: u32 = if (rk.k.is_metal) 512 else 1024;
    try self.device.submitKernelEx(rk.q, k_w2_gemv, .{ H / 128, pairs, 1 }, .{ w2_block_x, 1, 1 }, 0, std.mem.asBytes(&w2_args), null, q_pipe);
    if (sh_state) |ss| {
        if (ss.* != .done and ss.* != .gate_up_mm_main) {
            try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_par);
        }
    }
}

fn submitRoutedMoeHi2V7(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    pairs: u32,
    top_k: u32,
    H: u32,
    inter: u32,
) !void {
    const kv7 = rk.k.hi2_v7 orelse return error.MissingHi2V7Kernels;
    if (lw.moe.v7_w13 == null and (rk.w.expert_pager == null or !lw.moe.w13.isV7() or !lw.moe.w2.isV7())) {
        return error.MissingHi2V7Mat;
    }
    if (pairs == 0) return;

    // Drain queued router write before reading active expert IDs back to host.
    try self.device.submitBarrier(rk.q, &.{}, rk.drain_sig);
    try self.device.waitSignal(rk.q, rk.drain_sig, 10_000_000_000);

    var rids_stack: [128]u32 = undefined;
    const rids_host: []u32 = if (pairs <= rids_stack.len)
        rids_stack[0..pairs]
    else
        try self.allocator.alloc(u32, pairs);
    defer if (pairs > rids_stack.len) self.allocator.free(rids_host);

    const rids_off: usize = @intCast(rids_va - rk.scratch_arena.buf.va);
    try self.device.copyD2H(std.mem.sliceAsBytes(rids_host), rk.scratch_arena.buf, rids_off);

    const f32_sc = rk.scratch.v5_splitk_partials[0];
    const sw_vec_ok = ((inter & 3) == 0) and ((rk.scratch.gu.va & 7) == 0);
    const sw_threads: u32 = if (sw_vec_ok) (inter >> 2) else inter;
    const sw_args = abi.Hix2Qwen4MtpSwigluArgs{
        .gate_va = rk.scratch.gu.va,
        .up_va = rk.scratch.gu.va + @as(u64, inter) * 2,
        .out_va = rk.scratch.gu.va,
        .n_elems = inter,
        .pad = 0,
    };

    for (0..pairs) |p| {
        const raw_eid: u32 = rids_host[p];
        if (raw_eid == abi.HIX2_MOE_SKIP_EID) continue;
        const t: u32 = @intCast(p / top_k);
        const mats = try resolveHi2V7ExpertMats(rk, lw, raw_eid);
        const e13 = mats.e13;
        const e2 = mats.e2;
        if (e13.desc_va == 0 or e2.desc_va == 0) continue; // non-local EP expert
        const x_raw_va = blk_in_va + @as(u64, t) * @as(u64, H) * 2;
        const out_p_va = r_out_va + @as(u64, p) * @as(u64, H) * 2;

        try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
            self.device,
            rk.q,
            kv7,
            e13,
            x_raw_va,
            f32_sc.va,
            rk.scratch.x_i8.va,
            rk.scratch.x_sc.va,
            1,
            H,
            H,
            false,
            q_pipe,
        );
        try hi2_v7_loader.launchMatmulWithScratch(
            self.device,
            rk.q,
            kv7,
            e13,
            rk.scratch.x_i8.va,
            rk.scratch.x_sc.va,
            x_raw_va,
            rk.scratch.gu.va,
            f32_sc.va,
            f32_sc.size,
            1,
            2 * inter,
            H,
            H,
            false,
            false,
            true,
            q_pipe,
        );
        try self.device.submitKernelEx(rk.q, rk.k.mtp_swiglu, .{ (sw_threads + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
        try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
            self.device,
            rk.q,
            kv7,
            e2,
            rk.scratch.gu.va,
            f32_sc.va,
            rk.scratch.x_i8.va,
            rk.scratch.x_sc.va,
            1,
            inter,
            inter,
            false,
            q_pipe,
        );
        try hi2_v7_loader.launchMatmulWithScratch(
            self.device,
            rk.q,
            kv7,
            e2,
            rk.scratch.x_i8.va,
            rk.scratch.x_sc.va,
            rk.scratch.gu.va,
            out_p_va,
            f32_sc.va,
            f32_sc.size,
            1,
            H,
            inter,
            inter,
            false,
            false,
            true,
            q_pipe,
        );
    }
}

pub fn submitRoutedMoeWave(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    m_tokens: u32,
    pairs: u32,
    active_pairs_in: u32,
    wave_n_exp_in: u32,
    sh_state: ?*SharedStage,
    early_fwht_w13: bool,
    defer_w2_unrot: bool,
    force_grouped: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const top_k: u32 = mc.activeMoeTopk();
    const n_exp: u32 = mc.n_routed_experts;
    const inter: u32 = lw.moe.inter_local;
    if ((lw.moe.v7_w13 != null and lw.moe.v7_w2 != null) or (lw.moe.w13.isV7() and lw.moe.w2.isV7())) {
        if (canUseGroupedHi2V7Moe(rk, lw, pairs, H, inter)) {
            if (sh_state) |ss| {
                if (ss.* == .gate_up_mm_main) {
                    try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
                }
            }
            try submitRoutedMoeHi2V7Grouped(self, rk, lw, blk_in_va, rids_va, r_out_va, m_tokens, pairs, top_k, H, inter, sh_state);
            if (sh_state) |ss| {
                while (ss.* != .done) {
                    try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
                }
            }
        } else {
            if (sh_state) |ss| {
                while (ss.* != .done) {
                    try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
                }
            }
            try submitRoutedMoeHi2V7(self, rk, lw, blk_in_va, rids_va, r_out_va, pairs, top_k, H, inter);
        }
        return;
    }
    const gr13: u32 = (2 * inter + 63) / 64;
    const gr2: u32 = (H + 63) / 64;
    const pair_q = lw.moe.w13.needs_pair_quant;
    const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

    const is_ggml_moe = lw.moe.w13.isGgml();
    const is_fitq_moe = lw.moe.w13.isFitq();
    const is_fitq2_moe = lw.moe.w13.isFitq2() or lw.moe.w2.isFitq2();
    if (!early_fwht_w13) {
        if (is_fitq_moe) {
            try submitFitqQuantA8(self, rk, blk_in_va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tokens, H, H, q_pipe);
        } else if (is_ggml_moe) {
            try submitGgmlQuantA8(self, rk, blk_in_va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tokens, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_pipe);
        } else {
            const fw13 = abi.Hix2FwhtQuantI8Args{
                .x_va = blk_in_va,
                .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
                .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
                .router_ids_va = if (pair_q) rids_va else 0,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .n_rows = if (pair_q) pairs else m_tokens,
                .x_src_div = if (pair_q) top_k else 1,
                .expert_mod = if (pair_q) n_exp else 1,
                .k_cols = H,
                .rot_in = lw.moe.w13.desc0.rot_in,
                .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                .gate_cap = 0.0,
                .up_cap = 0.0,
                .col_off = lw.moe.w13.desc0.col_off,
                .seed = if (lw.moe.w13.isV6()) lw.moe.w13.v6_desc0.col_seed else abi.HIX2_SEED_COL,
            };
            try submitV5FwhtQuantArgs(self, rk, fw13, q_pipe);
        }
    }

    if (is_ggml_moe or is_fitq_moe) {
        var w2_did_fused_unrot = false;
        const is_ep_q = rk.w.sh.moe_ep;
        const ep_bits_q: u32 = if (is_ep_q)
            ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
        else
            0;
        const n_exp_local_q: u32 = if (is_ep_q) rk.w.sh.n_routed_experts_local else n_exp;
        const fitq_ep_mod: u32 = n_exp | (if (is_ep_q)
            ((@as(u32, rk.w.sh.moe_ep_world) << 16) | (@as(u32, rk.w.sh.moe_ep_rank) << 24))
        else
            0);
        const use_grouped = (if (is_fitq_moe) (m_tokens >= 2) else (m_tokens >= 2 or is_ep_q)) and
            pairs > 0 and pairs <= 128 and
            rk.scratch.cta.size >= pairs * @sizeOf(abi.Hix2MoeUniqueGroup);
        if (m_tokens <= 8 and (!is_ep_q or is_fitq_moe or use_grouped)) {
            if (!early_fwht_w13) {
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            }
            const mode: GgmlMoeMatmulMode = if (use_grouped) .grouped_gemv else .routed_gemv;
            if (use_grouped) {
                const grp_args = abi.Hix2Qwen4MoeGroupSmallMArgs{
                    .router_ids_va = rids_va,
                    .groups_va = rk.scratch.cta.va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .pairs = pairs,
                    .top_k = top_k,
                    .expert_mod = n_exp,
                    .pad = ep_bits_q,
                };
                try self.device.submitKernelEx(rk.q, rk.k.moe_group_small_m, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&grp_args), null, q_pipe);
            }
            if (is_fitq_moe) {
                try submitFitqMoeMatmul(self, rk, lw.moe.w13, mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, rk.scratch.gu.va, m_tokens, pairs, top_k, 2 * inter, n_exp_local_q, 0, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                const sw_args = abi.Hix2FitqSwigluQuantA8Args{
                    .gate_up_va = rk.scratch.gu.va,
                    .w13_descs_va = lw.moe.w13.descs.va,
                    .w2_descs_va = lw.moe.w2.descs.va,
                    .sorted_ids_va = rids_va,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .out_sum_va = rk.scratch.x_sum.va,
                    .n_pairs = pairs,
                    .k_cols = inter,
                    .expert_mod = fitq_ep_mod,
                    .gate_up_stride = 2 * inter,
                };
                const use_sw_128t = rk.k.is_metal and is_fitq2_moe and pairs >= 64 and lw.moe.w2.fitq_desc0.rot_in <= 128 and rk.k.fitq2.swiglu_quant_a8_blk128_128t != null;
                const sw_k = if (use_sw_128t) rk.k.fitq2.swiglu_quant_a8_blk128_128t.? else if (is_fitq2_moe) rk.k.fitq2.swiglu_quant_a8_blk128 else rk.k.fitq.swiglu_quant_a8;
                const sw_lds: u32 = if (!rk.k.is_metal and is_fitq2_moe and (lw.moe.w2.fitq_desc0.rot_in > 1024 or lw.moe.w13.desc0.rot_out > 128)) 16384 else 0;
                try self.device.submitKernelEx(rk.q, sw_k, .{ pairs, 1, 1 }, .{ if (use_sw_128t) @as(u32, 128) else 256, 1, 1 }, sw_lds, std.mem.asBytes(&sw_args), null, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                const w2_mask: u32 = if (lw.moe.w2.fitq_code_mask != 0) lw.moe.w2.fitq_code_mask else (@as(u32, 1) << @intCast(lw.moe.w2.fitq_desc0.code));
                const w2_sk4_k = if (is_fitq2_moe and rk.k.fitq2.has_v4_split) rk.k.fitq2.v4_lo.gemv_a8_cta_sk4_t2_unrot128 else null;
                const w2_noat128_k = if (is_fitq2_moe and rk.k.fitq2.has_v4_split) rk.k.fitq2.v4_lo.gemv_a8_noat128_grouped_m4_unrot128 else null;
                const w2_grp_unrot_k = if (is_fitq2_moe and rk.k.fitq2.has_v4_split) rk.k.fitq2.v4_lo.gemv_a8_cta_sk4_grouped_m4_unrot128 else null;
                const w2_ctr_off: usize = types.v5_splitk_slots * 4096;
                const w2_ctr_need: usize = @as(usize, pairs) * @as(usize, lw.moe.w2.fitq_desc0.r_total / 128) * 4;
                const w2_grp_ctr_need: usize = w2_ctr_need * 2;
                const can_w2_unrot_common = !defer_w2_unrot and rk.k.is_metal and is_fitq2_moe and
                    pairs >= 1 and
                    (w2_mask & ~FITQ2_V4_LO_CODE_MASK) == 0 and
                    lw.moe.w2.fitq_has_out_rot and lw.moe.w2.fitq_desc0.rot_out == 128 and
                    lw.moe.w2.fitq_out_signs_resident and
                    (lw.moe.w2.fitq_desc0.r_total & 127) == 0 and
                    (lw.moe.w2.fitq_desc0.k_cols & 127) == 0 and
                    lw.moe.w2.fitq_desc0.k_cols >= 512 and
                    lw.moe.w2.fitq_desc0.r_total >= 128 and (H & 3) == 0;
                const can_w2_noat128 = can_w2_unrot_common and use_grouped and m_tokens <= 8 and
                    w2_noat128_k != null and lw.moe.w2.fitq_desc0.k_cols <= 2048;
                const w2_ctr_cap: usize = @min(rk.scratch.fitq2_unrot_ctr.size, types.fitq2_af32_acc_offset);
                const can_w2_grp_unrot = can_w2_unrot_common and use_grouped and m_tokens <= 8 and
                    (can_w2_noat128 or (w2_grp_unrot_k != null and w2_ctr_cap >= w2_ctr_off + w2_grp_ctr_need));
                const can_w2_sk4_unrot = can_w2_unrot_common and !use_grouped and
                    w2_sk4_k != null and
                    w2_ctr_cap >= w2_ctr_off + w2_ctr_need;
                if (can_w2_grp_unrot) {
                    const FitqGemvA8GroupedUnrotArgs = extern struct {
                        base: abi.Hix2FitqGemvA8GroupedArgs,
                        ctr_va: u64,
                        pad0: u64,
                    };
                    const w2_g_args = FitqGemvA8GroupedUnrotArgs{
                        .base = .{
                            .x_i8_va = rk.scratch.x_i8.va,
                            .x_sc_va = rk.scratch.x_sc.va,
                            .x_sum_va = rk.scratch.x_sum.va,
                            .desc_va = lw.moe.w2.descs.va,
                            .groups_va = rk.scratch.cta.va,
                            .num_uniq_va = rk.scratch.ncta.va,
                            .out_va = r_out_va,
                            .out_stride = H,
                            .out_f32 = 0,
                            .use_slc = 0,
                            .x_is_pid = 1,
                        },
                        .ctr_va = if (can_w2_noat128) 0 else rk.scratch.fitq2_unrot_ctr.va + w2_ctr_off,
                        .pad0 = 0,
                    };
                    if (can_w2_noat128) {
                        try self.device.submitKernelEx(rk.q, w2_noat128_k.?, .{ lw.moe.w2.fitq_desc0.r_total / 128, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w2_g_args), null, q_pipe);
                    } else {
                        try self.device.submitKernelEx(rk.q, w2_grp_unrot_k.?, .{ (lw.moe.w2.fitq_desc0.r_total + 63) / 64, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w2_g_args), null, q_pipe);
                    }
                    w2_did_fused_unrot = true;
                } else if (can_w2_sk4_unrot) {
                    const FitqGemvA8MoeUnrotArgs = extern struct {
                        base: abi.Hix2FitqGemvA8Args,
                        ctr_va: u64,
                        pad0: u64,
                    };
                    const w2_args = FitqGemvA8MoeUnrotArgs{
                        .base = .{
                            .x_i8_va = rk.scratch.x_i8.va,
                            .x_sc_va = rk.scratch.x_sc.va,
                            .x_sum_va = rk.scratch.x_sum.va,
                            .desc_va = lw.moe.w2.descs.va,
                            .router_ids_va = rids_va,
                            .out_va = r_out_va,
                            .m_tokens = pairs,
                            .out_stride = H,
                            .expert_mod = if (rk.w.sh.moe_ep and rk.w.sh.moe_ep_world > 1) fitqPackedExpertMod(rk, rk.w.mc.n_routed_experts) else n_exp_local_q,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            .use_slc = 0,
                        },
                        .ctr_va = rk.scratch.fitq2_unrot_ctr.va + w2_ctr_off,
                        .pad0 = 0,
                    };
                    try self.device.submitKernelEx(rk.q, w2_sk4_k.?, .{ lw.moe.w2.fitq_desc0.r_total / 32, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w2_args), null, q_pipe);
                    w2_did_fused_unrot = true;
                } else {
                    try submitFitqMoeMatmul(self, rk, lw.moe.w2, mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, r_out_va, m_tokens, pairs, 1, H, n_exp_local_q, 0, q_pipe);
                }
            } else {
                try submitGgmlMoeMatmul(self, rk, lw.moe.w13, mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, rk.scratch.gu.va, pairs, top_k, 2 * inter, n_exp_local_q, 0, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                try submitGgmlQuantA8(self, rk, rk.scratch.gu.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, pairs, inter, abi.HIX2_ACT_SWIGLU_PLAIN, 2 * inter, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                try submitGgmlMoeMatmul(self, rk, lw.moe.w2, mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, r_out_va, pairs, 1, H, n_exp_local_q, 0, q_pipe);
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        } else {
            const is_rdna2_f = hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
            const has_v2_bm32_bn64 = is_fitq2_moe and is_rdna2_f and
                rk.k.fitq2.v4_lo_bm32_bn64 != null and rk.k.fitq2.v4_hi_bm32_bn64 != null and
                fitq2MaskAllV4(lw.moe.w13) and fitq2MaskAllV4(lw.moe.w2);
            const bm16_max_pairs: u32 = n_exp_local_q * (if (is_fitq2_moe and is_rdna2_f) @as(u32, 2) else 12);
            const tile_bm: u32 = if (pairs <= bm16_max_pairs)
                16
            else if (has_v2_bm32_bn64 and pairs <= n_exp_local_q * 32)
                32
            else if ((is_fitq2_moe or m_tokens >= 256) and (pairs > n_exp_local_q * 12 or (n_exp_local_q == 512 and m_tokens >= 256 and pairs >= n_exp_local_q * 8)))
                64
            else if (pairs <= n_exp_local_q * 32)
                32
            else
                64;
            const sa_opts = if (!early_fwht_w13 and sh_state != null) q_par else q_pipe;
            const max_g_mem: u32 = if (n_exp > 0 and n_exp <= 512)
                @intCast(@min(@as(usize, 32), rk.scratch.gu.size / (@as(usize, n_exp) * 4)))
            else
                0;
            const pairs_ctas: u32 = (pairs + 255) / 256;
            const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
            const g_sort: u32 = @min(pairs_ctas, @min(cu_count, max_g_mem));
            if (rk.k.is_metal and n_exp > 512) return error.UnsupportedMetalQwen4MoeExperts;
            if (rk.k.is_metal and is_ep_q) return error.UnsupportedMetalQwen4Ep;
            if (!rk.k.is_metal and n_exp <= 512 and (g_sort > 1 or is_ep_q)) {
                const g_sort_par: u32 = @max(@as(u32, 1), g_sort);
                const spa = abi.Hix2Qwen4MoeSortParArgs{
                    .router_ids_va = rids_va,
                    .sorted_ids_va = rk.scratch.srt.va,
                    .cta_info_va = rk.scratch.cta.va,
                    .num_ctas_va = rk.scratch.ncta.va,
                    .cta_hist_va = rk.scratch.gu.va,
                    .m_tokens = m_tokens,
                    .top_k = top_k,
                    .expert_mod = n_exp,
                    .tile_bm = tile_bm,
                    .num_ctas_sort = g_sort_par,
                    .pad = ep_bits_q,
                };
                try self.device.submitKernelEx(rk.q, rk.k.moe_sort_hist, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, sa_opts);
                try self.device.submitKernelEx(rk.q, rk.k.moe_sort_scatter, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, q_pipe);
            } else {
                const sa = abi.Hix2MoeSortTilesArgs{
                    .router_ids_va = rids_va,
                    .sorted_ids_va = rk.scratch.srt.va,
                    .cta_info_va = rk.scratch.cta.va,
                    .num_ctas_va = rk.scratch.ncta.va,
                    .m_tokens = m_tokens,
                    .top_k = top_k,
                    .expert_mod = n_exp,
                    .tile_bm = tile_bm,
                };
                const sort_kern = if (n_exp <= 512) rk.k.moe_sort_tiles_1cta else rk.k.moe_sort_tiles;
                try self.device.submitKernelEx(rk.q, sort_kern, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, sa_opts);
            }
            if (!early_fwht_w13 or m_tokens < 64) {
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            }
            const moe_grid_x: u32 = types.moeMaxCtas(pairs, n_exp_local_q, tile_bm);
            const sorted_mode: GgmlMoeMatmulMode = if (tile_bm == 16) .sorted_gemm_bm16 else if (tile_bm == 64) .sorted_gemm_bm64 else .sorted_gemm;
            if (is_fitq_moe) {
                try submitFitqMoeMatmul(self, rk, lw.moe.w13, sorted_mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, rk.scratch.gu.va, m_tokens, pairs, top_k, 2 * inter, n_exp_local_q, moe_grid_x, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                const sw_args = abi.Hix2FitqSwigluQuantA8Args{
                    .gate_up_va = rk.scratch.gu.va,
                    .w13_descs_va = lw.moe.w13.descs.va,
                    .w2_descs_va = lw.moe.w2.descs.va,
                    .sorted_ids_va = rids_va,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .out_sum_va = rk.scratch.x_sum.va,
                    .n_pairs = pairs,
                    .k_cols = inter,
                    .expert_mod = fitq_ep_mod,
                    .gate_up_stride = 2 * inter,
                };
                const use_sw_128t = rk.k.is_metal and is_fitq2_moe and pairs >= 64 and lw.moe.w2.fitq_desc0.rot_in <= 128 and rk.k.fitq2.swiglu_quant_a8_blk128_128t != null;
                const sw_k = if (use_sw_128t) rk.k.fitq2.swiglu_quant_a8_blk128_128t.? else if (is_fitq2_moe) rk.k.fitq2.swiglu_quant_a8_blk128 else rk.k.fitq.swiglu_quant_a8;
                const sw_lds: u32 = if (!rk.k.is_metal and is_fitq2_moe and (lw.moe.w2.fitq_desc0.rot_in > 1024 or lw.moe.w13.desc0.rot_out > 128)) 16384 else 0;
                try self.device.submitKernelEx(rk.q, sw_k, .{ pairs, 1, 1 }, .{ if (use_sw_128t) @as(u32, 128) else 256, 1, 1 }, sw_lds, std.mem.asBytes(&sw_args), null, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                try submitFitqMoeMatmulEx(self, rk, lw.moe.w2, sorted_mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, r_out_va, m_tokens, pairs, 1, H, n_exp_local_q, moe_grid_x, q_pipe, if (is_fitq2_moe and !defer_w2_unrot and !w2_did_fused_unrot) &w2_did_fused_unrot else null);
            } else {
                try submitGgmlMoeMatmul(self, rk, lw.moe.w13, sorted_mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, rk.scratch.gu.va, pairs, top_k, 2 * inter, n_exp_local_q, moe_grid_x, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                try submitGgmlQuantA8(self, rk, rk.scratch.gu.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, pairs, inter, abi.HIX2_ACT_SWIGLU_PLAIN, 2 * inter, q_pipe);
                try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
                try submitGgmlMoeMatmul(self, rk, lw.moe.w2, sorted_mode, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, rids_va, r_out_va, pairs, 1, H, n_exp_local_q, moe_grid_x, q_pipe);
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }
        if (!defer_w2_unrot and !w2_did_fused_unrot and is_fitq_moe and lw.moe.w2.fitq_has_out_rot) {
            const ur_fitq = abi.Hix2FitqUnrotOutArgs{
                .y_va = r_out_va,
                .out_signs_va = 0,
                .descs_va = lw.moe.w2.descs.va,
                .eids_va = rids_va,
                .n_rows = pairs,
                .n_cols = H,
                .rot_out = lw.moe.w2.fitq_desc0.rot_out,
                .out_stride = H,
                .expert_mod = fitq_ep_mod,
                .is_f32 = 0,
            };
            const unrot_k = if (is_fitq2_moe) rk.k.fitq2.unrot_out else rk.k.fitq.unrot_out;
            try self.device.submitKernelEx(rk.q, unrot_k, .{ (H + 511) / 512, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_fitq), null, q_pipe);
        }
        if (sh_state) |ss| {
            while (ss.* != .done) {
                try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
            }
        }
        return;
    }

    const is_v6_moe = lw.moe.w13.isV6();
    const is_ep = rk.w.sh.moe_ep;
    const ep_bits: u32 = if (is_ep)
        ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
    else
        0;
    const n_exp_local: u32 = if (is_ep) rk.w.sh.n_routed_experts_local else n_exp;
    const use_v6_grouped = ((m_tokens >= 2 or is_ep or force_grouped) and is_v6_moe and pairs > 0 and pairs <= 128 and
        rk.scratch.cta.size >= pairs * @sizeOf(abi.Hix2MoeUniqueGroup));
    const use_v5_grouped = ((m_tokens >= 5 or force_grouped) and !is_v6_moe and pairs > 0 and pairs <= 128 and
        rk.scratch.cta.size >= pairs * @sizeOf(abi.Hix2MoeUniqueGroup));
    const use_forced_grouped = force_grouped and (use_v6_grouped or use_v5_grouped);
    if ((m_tokens <= 8 or use_v6_grouped or use_forced_grouped) and (!is_ep or use_v6_grouped or use_forced_grouped)) {
        if (!early_fwht_w13) {
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }

        if (use_v6_grouped or use_v5_grouped) {
            const grp_args = abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = rids_va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .pairs = pairs,
                .top_k = top_k,
                .expert_mod = n_exp,
                .pad = (if (use_v6_grouped) @as(u32, 2) else 0) | ep_bits,
            };
            try self.device.submitKernelEx(
                rk.q,
                rk.k.moe_group_small_m,
                .{ 1, 1, 1 },
                .{ 32, 1, 1 },
                0,
                std.mem.asBytes(&grp_args),
                null,
                q_pipe,
            );

            const moe_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
            const w13_bpw_x16: u32 = if (use_v6_grouped) arch_spec.hi2V6BpwX16(lw.moe.w13.v6_desc0.n_words) else 64;
            const w13_slc: u32 = if (use_v6_grouped)
                hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                    moe_spec,
                    m_tokens,
                    arch_spec.useSlcForMoe(moe_spec, m_tokens, n_exp_local, 2 * inter, H, w13_bpw_x16),
                    qwen4DlcBypassMode(),
                )
            else if (arch_spec.useSlcForMoe(moe_spec, m_tokens, n_exp_local, 2 * inter, H, w13_bpw_x16))
                1
            else
                0;
            const g13_args = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .out_va = rk.scratch.gu.va,
                .out_stride = 2 * inter,
                .out_f32 = 0,
                .use_slc = arch_spec.v5GemvUseSlcFlags((w13_slc & 1) != 0, false, use_v6_grouped and util.env.isKirPrefetchEnabled()) |
                    (w13_slc & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                .x_is_pid = if (w13_x_src_div == 1) 1 else 0,
            };
            if (use_v6_grouped) {
                const w13_soa = (lw.moe.w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const w13_blk: u32 = if (w13_soa) 128 else 256;
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.v6_gemv_a8_grouped,
                    .{ (2 * inter + 15) / 16, pairs, 1 },
                    .{ w13_blk, 1, 1 },
                    0,
                    std.mem.asBytes(&g13_args),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_13 = (lw.moe.w13.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_13) rk.k.v5_gemv_a8_cta_sk4_grouped else rk.k.v5_gemv_a8_grouped,
                    .{ gr13, pairs, 1 },
                    .{ if (use_sk4_13) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&g13_args),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

            try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, false);

            const w2_bpw_x16: u32 = if (use_v6_grouped) arch_spec.hi2V6BpwX16(lw.moe.w2.v6_desc0.n_words) else 64;
            const w2_slc: u32 = if (use_v6_grouped)
                hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                    moe_spec,
                    m_tokens,
                    arch_spec.useSlcForMoe(moe_spec, m_tokens, n_exp_local, H, inter, w2_bpw_x16),
                    qwen4DlcBypassMode(),
                )
            else if (arch_spec.useSlcForMoe(moe_spec, m_tokens, n_exp_local, H, inter, w2_bpw_x16))
                1
            else
                0;
            const g2_args = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w2.descs.va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .out_va = r_out_va,
                .out_stride = H,
                .out_f32 = 0,
                .use_slc = arch_spec.v5GemvUseSlcFlags((w2_slc & 1) != 0, false, use_v6_grouped and util.env.isKirPrefetchEnabled()) |
                    (w2_slc & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                .x_is_pid = 1,
            };
            if (use_v6_grouped) {
                const w2_soa = (lw.moe.w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const w2_blk: u32 = if (w2_soa) 128 else 256;
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.v6_gemv_a8_grouped,
                    .{ (H + 15) / 16, pairs, 1 },
                    .{ w2_blk, 1, 1 },
                    0,
                    std.mem.asBytes(&g2_args),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_2 = (lw.moe.w2.desc0.k_cols >= 1024);
                const use_sk2_2 = (!use_sk4_2 and lw.moe.w2.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_2) rk.k.v5_gemv_a8_cta_sk4_grouped else if (use_sk2_2) rk.k.v5_gemv_a8_cta_sk2_grouped else rk.k.v5_gemv_a8_grouped,
                    .{ gr2, pairs, 1 },
                    .{ if (use_sk4_2) @as(u32, 256) else if (use_sk2_2) @as(u32, 128) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&g2_args),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        } else {
            const v6_hint: u32 = if (is_v6_moe)
                hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                    arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx))),
                    m_tokens,
                    m_tokens <= 1,
                    qwen4DlcBypassMode(),
                )
            else
                1;
            const v6_slc: u32 = arch_spec.v5GemvUseSlcFlags((v6_hint & 1) != 0, false, is_v6_moe and util.env.isKirPrefetchEnabled()) |
                (v6_hint & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL);
            const gv13 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .router_ids_va = rids_va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = pairs,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .x_src_div = w13_x_src_div,
                .out_f32 = 0,
                .use_slc = v6_slc,
            };
            if (is_v6_moe) {
                const n_rt13: u32 = (2 * inter + 15) / 16;
                const n_kt13: u32 = lw.moe.w13.desc0.k_cols / 16;
                const use_sk4_13_v6 = (lw.moe.w13.desc0.k_cols >= 512 and n_kt13 > 16);
                const kern13 = if (n_kt13 <= 16) rk.k.v6_gemv_a8_smallk else if (use_sk4_13_v6) rk.k.v6_gemv_a8_cta_sk4 else rk.k.v6_gemv_a8;
                const gx13: u32 = if (n_kt13 <= 8) (n_rt13 + 3) / 4 else if (n_kt13 <= 16) (n_rt13 + 1) / 2 else n_rt13;
                const nt13: u32 = if (use_sk4_13_v6) 128 else if (n_kt13 <= 16) 32 else 64;
                try self.device.submitKernelEx(
                    rk.q,
                    kern13,
                    .{ gx13, pairs, 1 },
                    .{ nt13, 1, 1 },
                    0,
                    std.mem.asBytes(&gv13),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_13 = (lw.moe.w13.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_13) rk.k.v5_gemv_a8_cta_sk4 else rk.k.v5_gemv_a8,
                    .{ gr13, pairs, 1 },
                    .{ if (use_sk4_13) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&gv13),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

            try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, false);

            const gv2 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_va = r_out_va,
                .m_tokens = pairs,
                .out_stride = H,
                .expert_mod = n_exp,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = v6_slc,
            };
            if (is_v6_moe) {
                const n_rt2: u32 = (H + 15) / 16;
                const n_kt2: u32 = lw.moe.w2.desc0.k_cols / 16;
                const use_sk4_2_v6 = (lw.moe.w2.desc0.k_cols >= 512 and n_kt2 > 16);
                const kern2 = if (n_kt2 <= 16) rk.k.v6_gemv_a8_smallk else if (use_sk4_2_v6) rk.k.v6_gemv_a8_cta_sk4 else rk.k.v6_gemv_a8;
                const gx2: u32 = if (n_kt2 <= 8) (n_rt2 + 3) / 4 else if (n_kt2 <= 16) (n_rt2 + 1) / 2 else n_rt2;
                const nt2: u32 = if (use_sk4_2_v6) 128 else if (n_kt2 <= 16) 32 else 64;
                try self.device.submitKernelEx(
                    rk.q,
                    kern2,
                    .{ gx2, pairs, 1 },
                    .{ nt2, 1, 1 },
                    0,
                    std.mem.asBytes(&gv2),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_2 = (lw.moe.w2.desc0.k_cols >= 1024);
                const use_sk2_2 = (!use_sk4_2 and lw.moe.w2.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_2) rk.k.v5_gemv_a8_cta_sk4 else if (use_sk2_2) rk.k.v5_gemv_a8_cta_sk2 else rk.k.v5_gemv_a8,
                    .{ gr2, pairs, 1 },
                    .{ if (use_sk4_2) @as(u32, 256) else if (use_sk2_2) @as(u32, 128) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&gv2),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }
    } else {
        const is_rdna2 = hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
        const eff_pairs: u32 = @min(pairs, @max(@as(u32, 1), active_pairs_in));
        const eff_exp: u32 = @max(@as(u32, 1), @min(n_exp_local, wave_n_exp_in));
        const bm16_max_pairs: u32 = eff_exp * (if (is_v6_moe and is_rdna2) @as(u32, 2) else 12);
        const tile_bm: u32 = if (eff_pairs <= bm16_max_pairs)
            16
        else if ((is_v6_moe or m_tokens >= 256) and (eff_pairs > eff_exp * 12 or (eff_exp == 512 and m_tokens >= 256 and eff_pairs >= eff_exp * 8)))
            64
        else
            32;
        const sa_opts = if (!early_fwht_w13 and sh_state != null) q_par else q_pipe;
        const max_g_mem: u32 = if (n_exp > 0 and n_exp <= 512)
            @intCast(@min(@as(usize, 32), rk.scratch.gu.size / (@as(usize, n_exp) * 4)))
        else
            0;
        const pairs_ctas: u32 = (pairs + 255) / 256;
        const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
        const g_sort: u32 = @min(pairs_ctas, @min(cu_count, max_g_mem));
        if (n_exp <= 512 and (g_sort > 1 or is_ep)) {
            const g_sort_par: u32 = @max(@as(u32, 1), g_sort);
            const spa = abi.Hix2Qwen4MoeSortParArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .cta_hist_va = rk.scratch.gu.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = tile_bm,
                .num_ctas_sort = g_sort_par,
                .pad = ep_bits,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_hist, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, sa_opts);
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_scatter, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, q_pipe);
        } else {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = tile_bm,
            };
            const sort_kern = if (n_exp <= 512) rk.k.moe_sort_tiles_1cta else rk.k.moe_sort_tiles;
            try self.device.submitKernelEx(rk.q, sort_kern, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, sa_opts);
        }
        if (!early_fwht_w13 or m_tokens < 64) {
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }
        const moe_grid_x: u32 = types.moeMaxCtas(eff_pairs, eff_exp, tile_bm);
        const bn13 = if (is_v6_moe)
            selectV6Bn128Kernel(rk.k, &lw.moe.w13.v6_desc0, tile_bm, 1)
        else
            selectV5Bn128Kernel(rk.k, &lw.moe.w13.desc0, tile_bm, 1, is_rdna2);
        const bn2 = if (is_v6_moe)
            selectV6Bn128Kernel(rk.k, &lw.moe.w2.v6_desc0, tile_bm, 1)
        else
            selectV5Bn128Kernel(rk.k, &lw.moe.w2.desc0, tile_bm, 1, is_rdna2);
        const moe_fallback_gemm = if (is_v6_moe) switch (tile_bm) {
            16 => rk.k.v6_gemm_a8_bm16,
            64 => rk.k.v6_gemm_a8_bm64,
            else => rk.k.v6_gemm_a8,
        } else switch (tile_bm) {
            16 => rk.k.v5_gemm_a8_bm16,
            64 => rk.k.v5_gemm_a8_bm64,
            else => rk.k.v5_gemm_a8,
        };
        const moe_fallback_nt: u32 = if (is_v6_moe)
            (if (tile_bm == 64 or !is_rdna2) @as(u32, 128) else 64)
        else
            128;
        const moe_gemm13 = if (bn13) |bn| bn.kern else moe_fallback_gemm;
        const moe_gemm2 = if (bn2) |bn| bn.kern else moe_fallback_gemm;
        const moe_nt13: u32 = if (bn13) |bn| bn.nt else moe_fallback_nt;
        const moe_nt2: u32 = if (bn2) |bn| bn.nt else moe_fallback_nt;
        const moe_gy13: u32 = if (bn13 != null) (2 * inter + 127) / 128 else if (is_v6_moe) gr13 else (gr13 + 3) / 4;
        const moe_gy2: u32 = if (bn2 != null) (H + 127) / 128 else if (is_v6_moe) gr2 else (gr2 + 3) / 4;

        const mm1 = abi.Hix2V5GemmA8Args{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .sorted_ids_va = rk.scratch.srt.va,
            .cta_info_va = rk.scratch.cta.va,
            .num_ctas_va = rk.scratch.ncta.va,
            .descs_va = lw.moe.w13.descs.va,
            .out_va = rk.scratch.gu.va,
            .pairs = pairs,
            .x_src_div = w13_x_src_div,
            .out_stride = 2 * inter,
            .expert_mod = n_exp_local,
            .out_f32 = arch_spec.v5GemmOutF32Flags(false, is_v6_moe and util.env.isKirPrefetchEnabled()),
            .split_k = 0,
        };
        const mm1_grid: [3]u32 = if (bn13 != null) .{ moe_gy13, moe_grid_x, 1 } else .{ moe_grid_x, moe_gy13, 1 };
        try self.device.submitKernelEx(rk.q, moe_gemm13, mm1_grid, .{ moe_nt13, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

        try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, n_exp <= 512);

        const mm2 = abi.Hix2V5GemmA8Args{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .sorted_ids_va = rk.scratch.srt.va,
            .cta_info_va = rk.scratch.cta.va,
            .num_ctas_va = rk.scratch.ncta.va,
            .descs_va = lw.moe.w2.descs.va,
            .out_va = r_out_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = H,
            .expert_mod = n_exp_local,
            .out_f32 = arch_spec.v5GemmOutF32Flags(false, is_v6_moe and util.env.isKirPrefetchEnabled()),
            .split_k = 0,
        };
        const mm2_grid: [3]u32 = if (bn2 != null) .{ moe_gy2, moe_grid_x, 1 } else .{ moe_grid_x, moe_gy2, 1 };
        try self.device.submitKernelEx(rk.q, moe_gemm2, mm2_grid, .{ moe_nt2, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    if (lw.moe.w2.desc0.rot_out > 1) {
        if (!defer_w2_unrot) {
            try submitRoutedW2Unrot(self, rk, lw, rids_va, r_out_va, pairs, H, ep_bits);
        }
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    if (sh_state) |ss| {
        while (ss.* != .done) {
            try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
        }
    }
}

pub fn submitQsaAttnReduce(
    self: anytype,
    rk: Qwen4RankView,
    tok_off: u64,
    m_tokens: u32,
    split_off: u32,
    n_splits: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitQsaAttnReducePatched(self, rk, tok_off, m_tokens, m_tokens, split_off, n_splits, opts, null, 0, false);
}

pub fn submitQsaAttnReducePatched(
    self: anytype,
    rk: Qwen4RankView,
    tok_off: u64,
    m_tokens: u32,
    grid_m_tokens: u32,
    split_off: u32,
    n_splits: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    record_tok_len_patch: bool,
) !void {
    const h_q: u32 = rk.w.sh.h_q_local;
    const D: u32 = rk.w.mc.head_dim;
    const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
    const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
    const qsa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
        .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
        .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .num_q_heads = h_q,
        .head_dim = D,
        .num_splits = n_splits,
    };
    try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_reduce, .{ grid_m_tokens, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, opts);
    if (graph_cap) |gc| {
        if (record_tok_len_patch) {
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnReduceArgs, "m_tokens"), .tok_len_u32);
        }
    }
}

/// Minimum token position at which all QSA indexer compression blocks
/// overlapping `mrope_pos` are complete and no kernel reads the mRoPE table.
pub fn mropeTableEndPos(mrope_pos_len: usize, compress_ratio: u32) usize {
    const mrope_len = mrope_pos_len / 3;
    if (mrope_len == 0) return 0;
    const r: usize = @max(@as(usize, 1), @as(usize, compress_ratio));
    return ((mrope_len + r - 1) / r) * r;
}

pub fn itemUsesMropeTable(it: types.BatchSeqItem, compress_ratio: u32) bool {
    return it.pos_start < mropeTableEndPos(it.sl.mrope_pos.len, compress_ratio);
}

pub fn itemHasVisInject(it: types.BatchSeqItem) bool {
    if (it.sl.vis_dst_pos.len == 0 or it.tokens.len == 0) return false;
    const lo = it.pos_start;
    const hi = it.pos_start + @as(u32, @intCast(it.tokens.len));
    for (it.sl.vis_dst_pos) |dp| {
        if (dp >= lo and dp < hi) return true;
    }
    return false;
}

pub fn canUseForwardGraph(
    enable_graphs: bool,
    has_qsa_ws: bool,
    qsa_stage_active: bool,
    items: []const types.BatchSeqItem,
    verify_opt: ?VerifyBatchOpts,
    compress_ratio: u32,
) bool {
    if (!enable_graphs or has_qsa_ws or qsa_stage_active) return false;
    if (items.len == 0 or items.len > types.GRAPH_MAX_BATCH) return false;
    if (verify_opt) |vo| {
        if (items.len > MAX_BANKED_VERIFY_BATCH and vo.num_banks != 0) return false;
    }
    const max_item_toks: usize = if (verify_opt != null) abi.HIX2_SOLOSPEC_MAX_BLOCK else 8;
    for (items) |it| {
        if (it.tokens.len < 1 or it.tokens.len > max_item_toks or it.sl.slot_idx >= 256) return false;
        if (itemUsesMropeTable(it, compress_ratio) or itemHasVisInject(it)) return false;
    }
    return true;
}

pub fn isForwardGraphRequired(
    has_qsa_ws: bool,
    qsa_stage_active: bool,
    items: []const types.BatchSeqItem,
    verify_opt: ?VerifyBatchOpts,
    compress_ratio: u32,
) bool {
    if (canUseForwardGraph(true, has_qsa_ws, qsa_stage_active, items, verify_opt, compress_ratio)) return true;
    var has_decode_item = false;
    for (items) |it| {
        if (it.is_decode) {
            has_decode_item = true;
            break;
        }
    }
    if (!has_decode_item and verify_opt == null) return false;
    // Structural exceptions where static AQL graph capture is physically impossible:
    // 1) dynamic qsa_kvstream host-to-VRAM staging active for this step,
    // 2) Vision embedding injection or Vision mRoPE tail (pos_start < mropeTableEndPos),
    // 3) mixed prefill+decode chunk where a prefill item exceeds graph token bound.
    if (qsa_stage_active) return false;
    const max_item_toks: usize = if (verify_opt != null) abi.HIX2_SOLOSPEC_MAX_BLOCK else 8;
    for (items) |it| {
        if (itemUsesMropeTable(it, compress_ratio) or itemHasVisInject(it)) return false;
        if (!it.is_decode and it.tokens.len > max_item_toks) return false;
    }
    return true;
}

pub fn computeQsaNumSplits(
    device: hal.DeviceHAL,
    dev_idx: u32,
    h_kv: u32,
    m_tokens: u32,
    span_i: u32,
    batch_n: u32,
) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
    const is_metal = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET);
    const spec = arch_spec.specForGfxTarget(device.gfxTarget(dev_idx));
    const is_rdna3 = (spec.family == .rdna3 or spec.family == .rdna4);
    const min_items_per_split: u32 = if (is_metal) 16 else if (is_rdna3) 32 else 16;
    const concurrent_heads: u32 = @max(@as(u32, 1), @max(batch_n, 1) * @max(m_tokens, 1) * @max(h_kv, 1));
    const cu_target_ctas: u32 = cu_count * 2;
    const cu_splits: u32 = @max(@as(u32, 2), (cu_target_ctas + concurrent_heads - 1) / concurrent_heads);
    const work_splits: u32 = @max(@as(u32, 2), span_i / min_items_per_split);
    const raw = @min(@as(u32, types.qsa_max_splits), @min(cu_splits, work_splits));
    const pow2: u32 = @as(u32, 1) << @intCast(std.math.log2_int(u32, @max(@as(u32, 2), raw)));
    return @min(@as(u32, types.qsa_max_splits), @max(@as(u32, 2), pow2));
}

/// Dispatches split-K or single-pass QSA attention for `m_tokens` starting at `pos_start`.
/// When `use_split` and `reduce_inline` are true, immediately dispatches `qsa_attn_reduce`;
/// otherwise returns `n_splits` (> 0) so batched callers can coalesce reductions across items.
pub fn computeQsaStageMode(
    qs: *const qsa_kvstream_mod.QsaKvStream,
    pos_starts: []const u32,
    tok_lens: []const u32,
) bool {
    if (pos_starts.len == 0) return false;
    var max_m: u32 = 0;
    var tot_rows: usize = 0;
    var tot_blks: usize = 0;
    const bs: usize = @max(@as(usize, qs.cfg.block_size), 1);
    for (pos_starts, tok_lens) |ps, tl| {
        if (tl > max_m) max_m = tl;
        tot_rows +|= @as(usize, tl);
        const end_pos: usize = @as(usize, ps) + @as(usize, tl);
        tot_blks +|= (end_pos + bs - 1) / bs;
    }
    if (tot_blks > qs.cfg.stage_cap_blocks) return false;
    if (max_m >= 12) return true;
    const over_ring = (tot_blks +| 32 > qs.cfg.n_ring_slots);
    if (over_ring and max_m > 8) return true;
    const sel_per_row: usize = @as(usize, qs.cfg.max_sel_blocks) + 4;
    return over_ring and (tot_rows *| sel_per_row +| 64 > qs.cfg.n_ring_slots);
}

pub const QsaSpotlightKvSource = struct {
    kv_pool_va: u64,
    kv_host_pool_va: u64,
    kv_res_va: u64,
    bt_va: u64,
};

pub fn resolveQsaSpotlightKvArgs(
    is_ws_rank0: bool,
    ws_ram_slot_va: u64,
    is_stage_layer: bool,
    stage_in_ring: bool,
    stage_bt_va: u64,
    stage_va: u64,
    slot_bt_va: u64,
    has_kvstream: bool,
    ring_layer_va: u64,
    host_layer_va: u64,
    res_va: u64,
    paged_kv_pool_va: u64,
) QsaSpotlightKvSource {
    if (is_ws_rank0) {
        return .{ .kv_pool_va = ws_ram_slot_va, .kv_host_pool_va = 0, .kv_res_va = 0, .bt_va = 0 };
    }
    if (is_stage_layer) {
        // buildAndUploadCompactedStage and tryBuildAndUploadInRingPrefill stage ALL blocks [0..n_lb)
        // for every item in the batch (sparse + tail, FP16 + INT8_PER32), so kv_res_va stays 0.
        return .{
            .kv_pool_va = if (!stage_in_ring) stage_va else ring_layer_va,
            .kv_host_pool_va = 0,
            .kv_res_va = 0,
            .bt_va = stage_bt_va,
        };
    }
    if (has_kvstream) {
        return .{
            .kv_pool_va = ring_layer_va,
            .kv_host_pool_va = host_layer_va,
            .kv_res_va = res_va,
            .bt_va = slot_bt_va,
        };
    }
    return .{
        .kv_pool_va = paged_kv_pool_va,
        .kv_host_pool_va = 0,
        .kv_res_va = 0,
        .bt_va = slot_bt_va,
    };
}

/// Exact context length ceiling where every query has `n_vis <= max_sel`, so
/// dense causal QSA attention is bit-identical to top-k sparse block selection.
pub fn qsaDenseExactLimit(eff_budget: u32, compress_ratio: u32) u32 {
    return sparse_bypass.qsaDenseExactLimit(eff_budget, compress_ratio);
}

/// Returns whether top-k block selection is required at `seq_len_total`.
/// When `shared_topk_enabled` (`HIX2_QSA_SHARED_TOPK=1`), dense exact fallback
/// extends up to `max_sel * compress_ratio + (compress_ratio - 1)` (e.g. 2051).
pub fn qsaUseSparseForSeqLen(
    seq_len_total: u32,
    eff_budget: u32,
    compress_ratio: u32,
    shared_topk_enabled: bool,
) bool {
    return sparse_bypass.qsaUseSparseForSeqLen(seq_len_total, eff_budget, compress_ratio, shared_topk_enabled);
}

pub fn qsaUseSparseFromEnv(seq_len_total: u32, eff_budget: u32, compress_ratio: u32) bool {
    return qsaUseSparseForSeqLen(seq_len_total, eff_budget, compress_ratio, util.env.getQsaSharedTopkEnabled());
}

/// Verified cross-layer QSA top-k selection invariance: when `n_vis <= max_sel`,
/// every layer's selection is the identical sequential range `[0, n_vis)` and no
/// layer-specific score ranking can change the selected set.
pub fn qsaSelectionIsLayerInvariant(seq_len_total: u32, eff_budget: u32, compress_ratio: u32) bool {
    return seq_len_total <= qsaDenseExactLimit(eff_budget, compress_ratio);
}

pub fn writeQsaLayerResolveItems(
    qs: *qsa_kvstream_mod.QsaKvStream,
    kp: *const KvPagerMod.KvPager,
    layer_idx: usize,
    scratch: *const types.Qwen4Scratch,
    batch_tok_offs: []const u32,
    eff_budget: u32,
    max_sel: u32,
    slot_idxs: []const usize,
    pos_starts: []const u32,
    tok_lens: []const u32,
) void {
    std.debug.assert(slot_idxs.len <= qs.cfg.max_items);
    const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(layer_idx);
    const bt_base = kp.block_table_slices[layer_idx].va;
    var items_buf: [256]abi.Hix2Qwen4QsaKvResolveItem = undefined;
    const n = slot_idxs.len;
    std.debug.assert(n <= items_buf.len);
    const qsa_shared = util.env.getQsaSharedTopkEnabled();
    for (0..n) |bi| {
        const toff: u64 = batch_tok_offs[bi];
        const len_i: u32 = tok_lens[bi];
        const pos_i: u32 = pos_starts[bi];
        const use_sparse_i: u32 = if (qsaUseSparseForSeqLen(pos_i + len_i, eff_budget, qs.cfg.compress_ratio, qsa_shared)) 1 else 0;
        items_buf[bi] = .{
            .block_table_va = bt_base + @as(u64, slot_idxs[bi]) * max_blks_per_seq * 4,
            .sel_blocks_va = if (use_sparse_i != 0) scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
            .sel_counts_va = if (use_sparse_i != 0) scratch.qsa_sel_counts.va + toff * 4 else 0,
            .pos_start = pos_i,
            .m_tokens = len_i,
            .use_sparse = use_sparse_i,
            .pad = 0,
        };
    }
    qs.writeLayerResolveItems(layer_idx, items_buf[0..n]);
    if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishst" ::: .{ .memory = true });
}

pub fn submitQsaRingResolveAndCopy(
    device: hal.DeviceHAL,
    rk: Qwen4RankView,
    qs: *const qsa_kvstream_mod.QsaKvStream,
    layer_idx: usize,
    n_items: u32,
) !void {
    if (n_items == 0) return;
    const ra = abi.Hix2Qwen4QsaKvResolveArgs{
        .items_va = qs.resolveItemsLayerVa(layer_idx),
        .res_va = qs.resVa(layer_idx),
        .slot_block_va = qs.slotBlockVa(layer_idx),
        .slot_state_va = qs.slotStateVa(layer_idx),
        .ctl_va = qs.ctlVa(layer_idx),
        .miss_block_va = qs.missBlockVa(layer_idx),
        .miss_slot_va = qs.missSlotVa(layer_idx),
        .n_items = n_items,
        .n_blocks = @intCast(qs.cfg.n_host_blocks),
        .n_slots = @intCast(qs.cfg.n_ring_slots),
        .compress_ratio = qs.cfg.compress_ratio,
        .block_size = qs.cfg.block_size,
        .max_sel_blocks = qs.cfg.max_sel_blocks,
    };
    try device.submitKernelEx(rk.q, rk.k.qsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_sys);
    const cu_count = deviceCuCount(device, rk.dev_idx);
    const ca = abi.Hix2Qwen4QsaKvCopyMissesArgs{
        .ctl_va = qs.ctlVa(layer_idx),
        .miss_block_va = qs.missBlockVa(layer_idx),
        .miss_slot_va = qs.missSlotVa(layer_idx),
        .host_mirror_va = qs.hostLayerVa(layer_idx),
        .vram_ring_va = qs.ringLayerVa(layer_idx),
        .block_bytes = @intCast(qs.cfg.block_bytes),
        .n_blocks = @intCast(qs.cfg.n_host_blocks),
        .n_slots = @intCast(qs.cfg.n_ring_slots),
    };
    try device.submitKernelEx(
        rk.q,
        rk.k.qsa_kv_copy_misses,
        .{ cu_count, 1, 1 },
        .{ 256, 1, 1 },
        0,
        std.mem.asBytes(&ca),
        null,
        .{ .barrier = true, .acquire = .system, .release = .agent },
    );
}

pub fn submitQsaAttn(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
) !u32 {
    return submitQsaAttnExRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        true,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        1,
    );
}

pub fn submitQsaAttnEx(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
) !u32 {
    return submitQsaAttnExRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
    );
}

pub fn submitQsaAttnExRes(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
) !u32 {
    return submitQsaAttnExResPatched(
        self,
        rk,
        kv_pool_va,
        kv_res_va,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
        .pos_u32,
    );
}

pub fn submitQsaAttnExResPatched(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
    pos_patch_kind: aql_graph.PatchKind,
) !u32 {
    return submitQsaAttnExResGridPatched(
        self,
        rk,
        kv_pool_va,
        kv_res_va,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
        pos_patch_kind,
        false,
    );
}

pub fn qsaRkv2TokKernel(k: *const types.Qwen4Kernels, mode: KvPagerMod.KvCacheMode) ?hal.KernelDesc {
    return switch (mode) {
        .hi2_8b => k.qsa_attn_2tok_rkv_8b,
        .hi2_6b => k.qsa_attn_2tok_rkv_6b,
        .hi2_5b => k.qsa_attn_2tok_rkv_5b,
        .hi2_4b, .hi4_kv => k.qsa_attn_2tok_rkv_4b,
        .fp16, .int8_per32, .fp8_e4m3, .fp8_e5m2 => null,
    };
}

pub fn qsaRkvPrefillKernelPair(k: *const types.Qwen4Kernels, mode: KvPagerMod.KvCacheMode) ?struct { attn: hal.KernelDesc, split: hal.KernelDesc } {
    return switch (mode) {
        .hi2_8b => .{ .attn = k.qsa_attn_prefill_rkv_8b orelse return null, .split = k.qsa_attn_prefill_split_rkv_8b orelse return null },
        .hi2_6b => .{ .attn = k.qsa_attn_prefill_rkv_6b orelse return null, .split = k.qsa_attn_prefill_split_rkv_6b orelse return null },
        .hi2_5b => .{ .attn = k.qsa_attn_prefill_rkv_5b orelse return null, .split = k.qsa_attn_prefill_split_rkv_5b orelse return null },
        .hi2_4b => .{ .attn = k.qsa_attn_prefill_rkv_4b orelse return null, .split = k.qsa_attn_prefill_split_rkv_4b orelse return null },
        .hi4_kv => .{ .attn = k.qsa_attn_prefill_rkv_hi4 orelse return null, .split = k.qsa_attn_prefill_split_rkv_hi4 orelse return null },
        .fp16, .int8_per32, .fp8_e4m3, .fp8_e5m2 => null,
    };
}

pub fn qsaRkvKernelPair(k: *const types.Qwen4Kernels, mode: KvPagerMod.KvCacheMode) !struct { attn: hal.KernelDesc, split: hal.KernelDesc } {
    return switch (mode) {
        .hi2_8b => .{ .attn = k.qsa_attn_rkv_8b orelse return error.MissingQsaRkvKernel, .split = k.qsa_attn_split_rkv_8b orelse return error.MissingQsaRkvKernel },
        .hi2_6b => .{ .attn = k.qsa_attn_rkv_6b orelse return error.MissingQsaRkvKernel, .split = k.qsa_attn_split_rkv_6b orelse return error.MissingQsaRkvKernel },
        .hi2_5b => .{ .attn = k.qsa_attn_rkv_5b orelse return error.MissingQsaRkvKernel, .split = k.qsa_attn_split_rkv_5b orelse return error.MissingQsaRkvKernel },
        .hi2_4b => .{ .attn = k.qsa_attn_rkv_4b orelse return error.MissingQsaRkvKernel, .split = k.qsa_attn_split_rkv_4b orelse return error.MissingQsaRkvKernel },
        .hi4_kv => .{ .attn = k.qsa_attn_rkv_hi4 orelse return error.MissingQsaRkvKernel, .split = k.qsa_attn_split_rkv_hi4 orelse return error.MissingQsaRkvKernel },
        .fp16, .int8_per32, .fp8_e4m3, .fp8_e5m2 => error.InvalidKvMode,
    };
}

pub fn submitQsaAttnExResGridPatched(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    grid_m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
    pos_patch_kind: aql_graph.PatchKind,
    record_tok_len_patch: bool,
) !u32 {
    return submitQsaAttnExResGridPatchedSide(
        self,
        rk,
        kv_pool_va,
        kv_res_va,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        0,
        tok_off,
        m_tokens,
        grid_m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
        pos_patch_kind,
        record_tok_len_patch,
    );
}

pub fn submitQsaAttnExResGridPatchedSide(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    side_slot_va: u64,
    tok_off: u64,
    m_tokens: u32,
    grid_m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
    pos_patch_kind: aql_graph.PatchKind,
    record_tok_len_patch: bool,
) !u32 {
    const mc = &rk.w.mc;
    const sh = rk.w.sh;
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const D: u32 = mc.head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));

    const is_bidir: bool = isSoloSpecBidirActive(self);
    const use_sparse_eff: u32 = (use_sparse_i & abi.HIX2_QSA_ATTN_SPARSE_BIT) |
        (if (is_bidir) abi.HIX2_QSA_ATTN_BIDIR_BIT else 0);
    if (KvPagerMod.isHi2Kv(self.cfg.kv_mode) and
        (D != 256 or h_kv == 0 or (h_q % h_kv) != 0 or (h_q / h_kv) == 0 or (h_q / h_kv) > 8))
    {
        return error.UnsupportedHi2KvGeometry;
    }

    if (use_split) {
        const n_splits: u32 = computeQsaNumSplits(self.device, @intCast(rk.dev_idx), h_kv, grid_m_tokens, span_i, batch_n);
        const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
        const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
        const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
            .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_eff,
            .num_splits = n_splits,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .pad = 0,
            .kv_res_va = kv_res_va,
        };
        if (KvPagerMod.isHi2Kv(self.cfg.kv_mode)) {
            const pair = try qsaRkvKernelPair(rk.k, self.cfg.kv_mode);
            const qsa_split_rkv = abi.Hix2Qwen4QsaAttnSplitRkvArgs{
                .base = qsa_split,
                .side_slot_va = side_slot_va,
                .side_sink_rows = if (side_slot_va != 0) types.QSA_RKV_SINK_ROWS else 0,
                .side_win_cap = if (side_slot_va != 0) types.QSA_RKV_WIN_CAP else 0,
            };
            try self.device.submitKernelEx(rk.q, pair.split, .{ grid_m_tokens, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split_rkv), null, opts);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_split, .{ grid_m_tokens, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, opts);
        }
        if (graph_cap) |gc| {
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "pos_start"), pos_patch_kind);
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "seq_len_total"), .seq_len_u32);
            if (record_tok_len_patch) {
                try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "m_tokens"), .tok_len_u32);
            }
        }
        if (reduce_inline) {
            try submitQsaAttnReducePatched(self, rk, tok_off, m_tokens, grid_m_tokens, split_off, n_splits, q_pipe, graph_cap, batch_item_idx, record_tok_len_patch);
        }
        return n_splits;
    }

    const qaa = abi.Hix2Qwen4QsaAttnArgs{
        .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .kv_pool_va = kv_pool_va,
        .block_table_va = block_table_va,
        .sel_blocks_va = sel_blocks_va,
        .sel_counts_va = sel_counts_va,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .pos_start = pos_start,
        .seq_len_total = seq_len_total,
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
        .head_dim = D,
        .block_size = 16,
        .compress_ratio = i_comp,
        .max_sel_blocks = max_sel,
        .use_sparse = use_sparse_eff,
        .attn_scale = attn_scale_qsa,
        .kv_mode = @backingInt(self.cfg.kv_mode),
        .kv_res_va = kv_res_va,
    };
    if (KvPagerMod.isHi2Kv(self.cfg.kv_mode)) {
        const pair = try qsaRkvKernelPair(rk.k, self.cfg.kv_mode);
        const qaa_rkv = abi.Hix2Qwen4QsaAttnRkvArgs{
            .base = qaa,
            .side_slot_va = side_slot_va,
            .side_sink_rows = if (side_slot_va != 0) types.QSA_RKV_SINK_ROWS else 0,
            .side_win_cap = if (side_slot_va != 0) types.QSA_RKV_WIN_CAP else 0,
        };
        try self.device.submitKernelEx(rk.q, pair.attn, .{ grid_m_tokens, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa_rkv), null, opts);
    } else {
        try self.device.submitKernelEx(rk.q, rk.k.qsa_attn, .{ grid_m_tokens, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
    }
    if (graph_cap) |gc| {
        try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "pos_start"), pos_patch_kind);
        try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "seq_len_total"), .seq_len_u32);
        if (record_tok_len_patch) {
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "m_tokens"), .tok_len_u32);
        }
    }
    return 0;
}

pub fn submitQsaAttnPrefill(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    n_splits: u32,
    split_off: u32,
    prefill_threads: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitQsaAttnPrefillRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        n_splits,
        split_off,
        prefill_threads,
        opts,
    );
}

pub fn submitQsaAttnPrefillRes(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    n_splits: u32,
    split_off: u32,
    prefill_threads: u32,
    opts: hal.DispatchOpts,
) !void {
    const mc = &rk.w.mc;
    const sh = rk.w.sh;
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const D: u32 = mc.head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
    const is_rdna3_sparse_i8: bool = (hal.isRdna3PlusGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx))) and
        (use_sparse_i & abi.HIX2_QSA_ATTN_SPARSE_BIT) != 0 and
        self.cfg.kv_mode == .int8_per32);
    const gqa: u32 = if (h_kv > 0) h_q / h_kv else 0;
    // On RDNA3 sparse int8_per32 (gqa=8, D=256, R=4, non-split, non-bidir, resident),
    // br1_wmma (tile_q=1) eliminates 4-row random top-512 union waste (1.42x faster than br4, 3.92x faster than bm16).
    if (is_rdna3_sparse_i8 and
        n_splits == 1 and
        kv_res_va == 0 and
        gqa == 8 and
        D == 256 and
        i_comp == 4 and
        (use_sparse_i & abi.HIX2_QSA_ATTN_BIDIR_BIT) == 0 and
        rk.k.qsa_attn_prefill_br1_wmma != null)
    {
        const qaa = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_i,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .kv_res_va = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_prefill_br1_wmma.?, .{ m_tokens, h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
        return;
    }

    // On RDNA1/2 sparse int8_per32 with gqa <= 4 (e.g., Qwen4-35B-A3B TP=4),
    // br4_128t uses 4 active waves (zero idle waves vs 50% idle in 256t 2x br4)
    // and <= 16 KiB LDS (8 CTAs/WGP = 32 active waves/WGP vs 16 today).
    const is_rdna12_p1_br4: bool = (hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx))) and
        (use_sparse_i & abi.HIX2_QSA_ATTN_SPARSE_BIT) != 0 and
        self.cfg.kv_mode == .int8_per32 and
        n_splits == 1 and
        kv_res_va == 0 and
        m_tokens >= 12 and
        gqa > 0 and gqa <= 4 and
        D == 256 and
        rk.k.qsa_attn_prefill_bm16_p1_br4_128t != null);
    if (is_rdna12_p1_br4) {
        const qaa = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_i,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .kv_res_va = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_prefill_bm16_p1_br4_128t.?, .{ (m_tokens + 3) / 4, h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
        return;
    }

    // On RDNA3 sparse int8_per32, bm16 (tile_q=16) unions 16 queries' random top-512 blocks
    // (2.76x slower than br4 tile_q=4 at seq=34K; contig is within 6%).
    const use_bm16: bool = (m_tokens >= 12) and (kv_res_va == 0) and !is_rdna3_sparse_i8;
    const is_rdna2_p1: bool = (hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx))) and gqa > 0 and gqa <= 8);
    const p1_chunk_br: u32 = if (gqa <= 4) 8 else 32 / gqa;
    const tile_q: u32 = if (use_bm16) (if (prefill_threads == 128) 16 else if (is_rdna2_p1) p1_chunk_br else 8) else 4;
    const gx: u32 = (m_tokens + tile_q - 1) / tile_q;
    const threads: u32 = if (use_bm16) (if (prefill_threads == 128) 512 else 256) else prefill_threads;

    if (n_splits > 1) {
        const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
        const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
        const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
            .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_i,
            .num_splits = n_splits,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .pad = 0,
            .kv_res_va = kv_res_va,
        };
        const skern = if (use_bm16)
            (if (is_rdna2_p1) rk.k.qsa_attn_prefill_bm16_p1_split else rk.k.qsa_attn_prefill_bm16_split)
        else
            rk.k.qsa_attn_prefill_split;
        try self.device.submitKernelEx(rk.q, skern, .{ gx, h_kv, n_splits }, .{ threads, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, opts);
        return;
    }

    const qaa = abi.Hix2Qwen4QsaAttnArgs{
        .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .kv_pool_va = kv_pool_va,
        .block_table_va = block_table_va,
        .sel_blocks_va = sel_blocks_va,
        .sel_counts_va = sel_counts_va,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .pos_start = pos_start,
        .seq_len_total = seq_len_total,
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
        .head_dim = D,
        .block_size = 16,
        .compress_ratio = i_comp,
        .max_sel_blocks = max_sel,
        .use_sparse = use_sparse_i,
        .attn_scale = attn_scale_qsa,
        .kv_mode = @backingInt(self.cfg.kv_mode),
        .kv_res_va = kv_res_va,
    };
    const pkern = if (use_bm16)
        (if (is_rdna2_p1) rk.k.qsa_attn_prefill_bm16_p1 else rk.k.qsa_attn_prefill_bm16)
    else
        rk.k.qsa_attn_prefill;
    try self.device.submitKernelEx(rk.q, pkern, .{ gx, h_kv, 1 }, .{ threads, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
}

pub fn submitHcDownUp(
    self: anytype,
    rk: Qwen4RankView,
    down_va: u64,
    inj_va: u64,
    up_va: u64,
    out_va: u64,
    m: u32,
) !void {
    return submitHcDownUpFrom(self, rk, rk.scratch.s_hat.va, down_va, inj_va, up_va, out_va, m);
}

fn canUseFusedHcCombineNormQuantInj(rk: Qwen4RankView, m: u32, hc: types.LayerHcWeights, sharded: bool) bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else mc.hc_lowrank;
    if (rk.k.is_metal) {
        return (m >= 64) and !sharded and (HC == 4) and (H == 2048) and ((R_loc & 127) == 0) and
            (rk.k.hc_combine_norm_quant_inj.symbol_ptr != 0) and (rk.k.hc_down_nax_64x128_i8 != null) and
            (hc.down_i8.va != 0) and (hc.down_sc.va != 0) and
            (rk.scratch.ple_key.size >= @as(usize, m) * HCH + @as(usize, m) * 4) and
            (((rk.scratch.s.va | rk.scratch.sub_out.va | rk.scratch.hc_inj.va | rk.scratch.s_hat.va |
                rk.scratch.ple_key.va | hc.norm.va | hc.inj.va) & 15) == 0);
    }
    const decode_ok = (m >= 1 and m <= 4) and !sharded and ((R_loc & 15) == 0) and (R_loc <= 512) and
        (rk.k.hc_down_silu_inj_gemv_i8.symbol_ptr != 0);
    return (m > 32 or decode_ok) and (HC <= 4) and (H <= 2560) and ((H & 15) == 0) and ((R_loc & 7) == 0) and
        (hc.down_i8.va != 0) and (hc.down_sc.va != 0) and
        (rk.scratch.r_out.size >= @as(usize, m) * HCH) and
        (rk.scratch.x_sc.size >= @as(usize, m) * 4);
}

fn canUseHcUpShatI8(rk: Qwen4RankView, m: u32, hc: types.LayerHcWeights, sharded_down: bool, sharded_up: bool) bool {
    if (rk.k.is_metal) return false;
    if (!canUseFusedHcCombineNormQuantInj(rk, m, hc, sharded_down)) return false;
    const mc = &rk.w.mc;
    const H_loc: u32 = if (sharded_up) rk.w.sh.hc_h_shard else mc.hidden_size;
    const R_hc: u32 = mc.hc_lowrank;
    const decode_ok = (m >= 1 and m <= 4) and !sharded_up and ((R_hc & 15) == 0) and (R_hc <= 512) and
        (rk.k.hc_up_gate_mix_gemv_i8.symbol_ptr != 0);
    return (m > 64 or decode_ok) and (hc.up_i8.va != 0) and (hc.up_sc.va != 0) and
        (H_loc & 7) == 0 and (R_hc & 3) == 0 and
        (rk.scratch.x_i8.size >= @as(usize, m) * R_hc) and
        (rk.scratch.aux_x_sc_0.size >= @as(usize, m) * 4);
}

fn canUseHcPerStreamSc(rk: Qwen4RankView, m: u32) bool {
    const mc = &rk.w.mc;
    return !rk.k.is_metal and (m >= 1 and m <= 4) and (mc.hc_count == 4) and
        (mc.hidden_size <= 2048) and ((mc.hidden_size & 7) == 0) and
        (rk.scratch.x_sc.size >= @as(usize, m) * 16);
}

fn submitHcCombineNormQuantInj(
    self: anytype,
    rk: Qwen4RankView,
    hc: *const types.LayerHcWeights,
    m_tokens: u32,
    skip_shat_f16: bool,
    precomp_inj: bool,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const use_4cta = !precomp_inj and skip_shat_f16 and canUseHcPerStreamSc(rk, m_tokens);
    const args = abi.Hix2Qwen4HcCombineNormQuantInjArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = hc.norm.va,
        .next_inj_w_va = hc.inj.va,
        .s_hat_out_va = if (skip_shat_f16) 0 else rk.scratch.s_hat.va,
        .s_hat_i8_out_va = if (rk.k.is_metal) rk.scratch.ple_key.va else rk.scratch.r_out.va,
        .s_hat_sc_out_va = if (rk.k.is_metal) rk.scratch.ple_key.va + @as(u64, m_tokens) * HC * mc.hidden_size else rk.scratch.x_sc.va,
        .next_hc_inj_out_va = if (precomp_inj) rk.scratch.hc_inj.va else 0,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
        .eps = mc.rms_norm_eps,
        .pad = if (use_4cta) 1 else 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine_norm_quant_inj, .{ m_tokens, if (use_4cta) HC else 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn canUseMetalHcCnDownFused(rk: Qwen4RankView, w: usize, m: u32, down_va: u64, inj_va: u64) bool {
    const mc = &rk.w.mc;
    const s_bytes: usize = @as(usize, mc.hc_count) * mc.hidden_size * 2;
    return rk.k.is_metal and w == 1 and m == 1 and mc.hc_count == 4 and mc.hidden_size == 2048 and mc.hc_lowrank == 256 and
        rk.k.hc_cn_down_fused != null and rk.k.hc_up_copy_s != null and
        rk.scratch.gu.size >= s_bytes + 16 and
        (((rk.scratch.s.va | rk.scratch.gu.va | rk.scratch.sub_out.va | rk.scratch.s_hat.va | rk.scratch.hc_inj.va | down_va | inj_va) & 15) == 0);
}

fn submitHcCombineNormDownSiluInj(
    self: anytype,
    rk: Qwen4RankView,
    norm_w_va: u64,
    down_w_va: u64,
    down_i8_va: u64,
    down_sc_va: u64,
    inj_w_va: u64,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const R: u32 = mc.hc_lowrank;
    const s_bytes: u64 = @as(u64, HC) * mc.hidden_size * 2;
    const n_inj_tgs: u32 = if (inj_w_va != 0) HC else 0;
    if (rk.k.hc_cn_down_i8_fused != null and down_i8_va != 0 and down_sc_va != 0 and ((down_i8_va | down_sc_va) & 15) == 0) {
        const ArgsI8 = extern struct {
            s_io_va: u64,
            s_io_out_va: u64,
            sublayer_out_va: u64,
            inj_logits_va: u64,
            norm_w_va: u64,
            s_hat_out_va: u64,
            down_i8_va: u64,
            down_sc_va: u64,
            inj_w_va: u64,
            hc_u_out_va: u64,
            hc_inj_out_va: u64,
            hidden_size: u32,
            r_hc: u32,
            hc_count: u32,
            inv_hc: f32,
            eps: f32,
            pad: u32,
        };
        const a8 = ArgsI8{
            .s_io_va = rk.scratch.s.va,
            .s_io_out_va = rk.scratch.gu.va,
            .sublayer_out_va = rk.scratch.sub_out.va,
            .inj_logits_va = rk.scratch.hc_inj.va,
            .norm_w_va = norm_w_va,
            .s_hat_out_va = rk.scratch.s_hat.va,
            .down_i8_va = down_i8_va,
            .down_sc_va = down_sc_va,
            .inj_w_va = inj_w_va,
            .hc_u_out_va = rk.scratch.hc_u.va,
            .hc_inj_out_va = if (inj_w_va != 0) rk.scratch.gu.va + s_bytes else 0,
            .hidden_size = mc.hidden_size,
            .r_hc = R,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
            .eps = mc.rms_norm_eps,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_cn_down_i8_fused.?, .{ R + n_inj_tgs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a8), null, q_pipe);
        return;
    }
    const Args = extern struct {
        s_io_va: u64,
        s_io_out_va: u64,
        sublayer_out_va: u64,
        inj_logits_va: u64,
        norm_w_va: u64,
        s_hat_out_va: u64,
        down_w_va: u64,
        inj_w_va: u64,
        hc_u_out_va: u64,
        hc_inj_out_va: u64,
        hidden_size: u32,
        r_hc: u32,
        hc_count: u32,
        inv_hc: f32,
        eps: f32,
        pad: u32,
    };
    const args = Args{
        .s_io_va = rk.scratch.s.va,
        .s_io_out_va = rk.scratch.gu.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = norm_w_va,
        .s_hat_out_va = rk.scratch.s_hat.va,
        .down_w_va = down_w_va,
        .inj_w_va = inj_w_va,
        .hc_u_out_va = rk.scratch.hc_u.va,
        .hc_inj_out_va = if (inj_w_va != 0) rk.scratch.gu.va + s_bytes else 0,
        .hidden_size = mc.hidden_size,
        .r_hc = R,
        .hc_count = HC,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        .eps = mc.rms_norm_eps,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_cn_down_fused.?, .{ R + n_inj_tgs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitMoeCombineHcCnDownSiluInj(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    routed_outs_va: u64,
    shared_out_va: u64,
    shared_gate_w_va: u64,
    router_wts_va: u64,
    top_k: u32,
    norm_w_va: u64,
    down_w_va: u64,
    down_i8_va: u64,
    down_sc_va: u64,
    inj_w_va: u64,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const R: u32 = mc.hc_lowrank;
    const s_bytes: u64 = @as(u64, HC) * mc.hidden_size * 2;
    const n_inj_tgs: u32 = if (inj_w_va != 0) HC else 0;
    if (rk.k.moe_combine_hc_cn_down_i8_fused != null and down_i8_va != 0 and down_sc_va != 0 and ((down_i8_va | down_sc_va) & 15) == 0) {
        const ArgsI8 = extern struct {
            s_io_va: u64,
            s_io_out_va: u64,
            x_va: u64,
            routed_outs_va: u64,
            shared_out_va: u64,
            shared_gate_w_va: u64,
            router_wts_va: u64,
            sublayer_out_va: u64,
            inj_logits_va: u64,
            norm_w_va: u64,
            s_hat_out_va: u64,
            down_i8_va: u64,
            down_sc_va: u64,
            inj_w_va: u64,
            hc_u_out_va: u64,
            hc_inj_out_va: u64,
            hidden_size: u32,
            top_k: u32,
            r_hc: u32,
            hc_count: u32,
            inv_hc: f32,
            eps: f32,
            pad0: u32,
            pad1: u32,
        };
        const a8 = ArgsI8{
            .s_io_va = rk.scratch.s.va,
            .s_io_out_va = rk.scratch.gu.va,
            .x_va = x_va,
            .routed_outs_va = routed_outs_va,
            .shared_out_va = shared_out_va,
            .shared_gate_w_va = shared_gate_w_va,
            .router_wts_va = router_wts_va,
            .sublayer_out_va = rk.scratch.sub_out.va,
            .inj_logits_va = rk.scratch.hc_inj.va,
            .norm_w_va = norm_w_va,
            .s_hat_out_va = rk.scratch.s_hat.va,
            .down_i8_va = down_i8_va,
            .down_sc_va = down_sc_va,
            .inj_w_va = inj_w_va,
            .hc_u_out_va = rk.scratch.hc_u.va,
            .hc_inj_out_va = if (inj_w_va != 0) rk.scratch.gu.va + s_bytes else 0,
            .hidden_size = mc.hidden_size,
            .top_k = top_k,
            .r_hc = R,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
            .eps = mc.rms_norm_eps,
            .pad0 = 0,
            .pad1 = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.moe_combine_hc_cn_down_i8_fused.?, .{ R + n_inj_tgs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a8), null, q_pipe);
        return;
    }
    const Args = extern struct {
        s_io_va: u64,
        s_io_out_va: u64,
        x_va: u64,
        routed_outs_va: u64,
        shared_out_va: u64,
        shared_gate_w_va: u64,
        router_wts_va: u64,
        sublayer_out_va: u64,
        inj_logits_va: u64,
        norm_w_va: u64,
        s_hat_out_va: u64,
        down_w_va: u64,
        inj_w_va: u64,
        hc_u_out_va: u64,
        hc_inj_out_va: u64,
        hidden_size: u32,
        top_k: u32,
        r_hc: u32,
        hc_count: u32,
        inv_hc: f32,
        eps: f32,
        pad0: u32,
        pad1: u32,
    };
    const args = Args{
        .s_io_va = rk.scratch.s.va,
        .s_io_out_va = rk.scratch.gu.va,
        .x_va = x_va,
        .routed_outs_va = routed_outs_va,
        .shared_out_va = shared_out_va,
        .shared_gate_w_va = shared_gate_w_va,
        .router_wts_va = router_wts_va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = norm_w_va,
        .s_hat_out_va = rk.scratch.s_hat.va,
        .down_w_va = down_w_va,
        .inj_w_va = inj_w_va,
        .hc_u_out_va = rk.scratch.hc_u.va,
        .hc_inj_out_va = if (inj_w_va != 0) rk.scratch.gu.va + s_bytes else 0,
        .hidden_size = mc.hidden_size,
        .top_k = top_k,
        .r_hc = R,
        .hc_count = HC,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        .eps = mc.rms_norm_eps,
        .pad0 = 0,
        .pad1 = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.moe_combine_hc_cn_down_fused.?, .{ R + n_inj_tgs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcUpCopyS(
    self: anytype,
    rk: Qwen4RankView,
    up_va: u64,
    out_va: u64,
    has_inj: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const R: u32 = mc.hc_lowrank;
    const s_bytes: u64 = @as(u64, HC) * H * 2;
    const CopyArgs = extern struct {
        hc_u_va: u64,
        up_w_va: u64,
        s_hat_va: u64,
        out_va: u64,
        s_dst_va: u64,
        s_src_va: u64,
        inj_dst_va: u64,
        inj_src_va: u64,
        hidden_size: u32,
        hc_count: u32,
        r_hc: u32,
        inv_hc: f32,
    };
    const args = CopyArgs{
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .s_hat_va = rk.scratch.s_hat.va,
        .out_va = out_va,
        .s_dst_va = rk.scratch.s.va,
        .s_src_va = rk.scratch.gu.va,
        .inj_dst_va = if (has_inj) rk.scratch.hc_inj.va else 0,
        .inj_src_va = if (has_inj) rk.scratch.gu.va + s_bytes else 0,
        .hidden_size = H,
        .hc_count = HC,
        .r_hc = R,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_copy_s.?, .{ (H + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn canUseMetalHcUpCopySQuantA8(rk: Qwen4RankView, vh: types.V5WeightHandle) bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const hc_ctr_off: usize = (types.v5_splitk_slots - 1) * 4096 + 3072;
    return rk.k.is_metal and rk.k.hc_up_copy_s_quant_a8 != null and
        mc.hc_count == 4 and mc.hc_lowrank == 256 and H == 2048 and
        vh.isFitq2() and vh.fitq_desc0.rot_in == 128 and
        rk.scratch.fitq2_unrot_ctr.size >= hc_ctr_off + 64 and
        (((rk.scratch.blk_in.va | rk.scratch.x_i8.va | rk.scratch.x_sc.va | rk.scratch.x_sum.va | rk.scratch.fitq2_unrot_ctr.va) & 15) == 0);
}

fn submitHcUpCopySQuantA8(
    self: anytype,
    rk: Qwen4RankView,
    up_va: u64,
    up_i8_va: u64,
    up_sc_va: u64,
    out_va: u64,
    has_inj: bool,
    vh: types.V5WeightHandle,
) !bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const R: u32 = mc.hc_lowrank;
    const s_bytes: u64 = @as(u64, HC) * H * 2;
    const hc_ctr_off: u64 = (types.v5_splitk_slots - 1) * 4096 + 3072;
    if (rk.k.hc_up_copy_s_i8_quant_a8 != null and
        up_i8_va != 0 and up_sc_va != 0 and HC == 4 and R == 256 and H >= 128 and (H & 127) == 0 and
        ((rk.scratch.hc_u.va | up_i8_va | up_sc_va | rk.scratch.s_hat.va | out_va | rk.scratch.s.va | rk.scratch.gu.va) & 15) == 0)
    {
        const CopyQuantI8Args = extern struct {
            hc_u_va: u64,
            up_i8_va: u64,
            up_sc_va: u64,
            s_hat_va: u64,
            out_va: u64,
            s_dst_va: u64,
            s_src_va: u64,
            inj_dst_va: u64,
            inj_src_va: u64,
            sign_in_va: u64,
            out_i8_va: u64,
            out_sc_va: u64,
            out_sum_va: u64,
            ctr_va: u64,
            hidden_size: u32,
            hc_count: u32,
            r_hc: u32,
            inv_hc: f32,
        };
        const a8 = CopyQuantI8Args{
            .hc_u_va = rk.scratch.hc_u.va,
            .up_i8_va = up_i8_va,
            .up_sc_va = up_sc_va,
            .s_hat_va = rk.scratch.s_hat.va,
            .out_va = out_va,
            .s_dst_va = rk.scratch.s.va,
            .s_src_va = rk.scratch.gu.va,
            .inj_dst_va = if (has_inj) rk.scratch.hc_inj.va else 0,
            .inj_src_va = if (has_inj) rk.scratch.gu.va + s_bytes else 0,
            .sign_in_va = vh.fitq_desc0.sign_in_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .out_sum_va = rk.scratch.x_sum.va,
            .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_copy_s_i8_quant_a8.?, .{ (H + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a8), null, q_pipe);
        return false;
    }
    if (rk.k.hc_up_i8_1cw_m != null and rk.k.fitq2_quant_a8_wave != null and
        up_i8_va != 0 and up_sc_va != 0 and HC == 4 and R == 256 and H >= 128 and (H & 127) == 0 and
        ((rk.scratch.hc_u.va | up_i8_va | up_sc_va | rk.scratch.s_hat.va | out_va | rk.scratch.s.va | rk.scratch.gu.va) & 15) == 0)
    {
        const UpI8Args = extern struct {
            hc_u_va: u64,
            up_i8_va: u64,
            up_sc_va: u64,
            s_hat_va: u64,
            out_va: u64,
            s_dst_va: u64,
            s_src_va: u64,
            inj_dst_va: u64,
            inj_src_va: u64,
            m_tokens: u32,
            hidden_size: u32,
            hc_count: u32,
            inv_hc: f32,
        };
        const u8a = UpI8Args{
            .hc_u_va = rk.scratch.hc_u.va,
            .up_i8_va = up_i8_va,
            .up_sc_va = up_sc_va,
            .s_hat_va = rk.scratch.s_hat.va,
            .out_va = out_va,
            .s_dst_va = rk.scratch.s.va,
            .s_src_va = rk.scratch.gu.va,
            .inj_dst_va = if (has_inj) rk.scratch.hc_inj.va else 0,
            .inj_src_va = if (has_inj) rk.scratch.gu.va + s_bytes else 0,
            .m_tokens = 1,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        };
        const QuantMArgs = extern struct {
            hc_u_va: u64,
            up_w_va: u64,
            s_hat_va: u64,
            out_va: u64,
            sign_in_va: u64,
            out_i8_va: u64,
            out_sc_va: u64,
            out_sum_va: u64,
            ctr_va: u64,
            m_tokens: u32,
            hidden_size: u32,
            hc_count: u32,
            inv_hc: f32,
        };
        const qa = QuantMArgs{
            .hc_u_va = rk.scratch.hc_u.va,
            .up_w_va = up_va,
            .s_hat_va = rk.scratch.s_hat.va,
            .out_va = out_va,
            .sign_in_va = vh.fitq_desc0.sign_in_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .out_sum_va = rk.scratch.x_sum.va,
            .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
            .m_tokens = 1,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_i8_1cw_m.?, .{ H >> 3, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&u8a), null, q_pipe);
        try self.device.submitKernelEx(rk.q, rk.k.fitq2_quant_a8_wave.?, .{ H >> 7, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&qa), null, q_pipe);
        return true;
    }
    const CopyQuantArgs = extern struct {
        hc_u_va: u64,
        up_w_va: u64,
        s_hat_va: u64,
        out_va: u64,
        s_dst_va: u64,
        s_src_va: u64,
        inj_dst_va: u64,
        inj_src_va: u64,
        sign_in_va: u64,
        out_i8_va: u64,
        out_sc_va: u64,
        out_sum_va: u64,
        ctr_va: u64,
        hidden_size: u32,
        hc_count: u32,
        r_hc: u32,
        inv_hc: f32,
    };
    const args = CopyQuantArgs{
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .s_hat_va = rk.scratch.s_hat.va,
        .out_va = out_va,
        .s_dst_va = rk.scratch.s.va,
        .s_src_va = rk.scratch.gu.va,
        .inj_dst_va = if (has_inj) rk.scratch.hc_inj.va else 0,
        .inj_src_va = if (has_inj) rk.scratch.gu.va + s_bytes else 0,
        .sign_in_va = vh.fitq_desc0.sign_in_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .out_sum_va = rk.scratch.x_sum.va,
        .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
        .hidden_size = H,
        .hc_count = HC,
        .r_hc = R,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_copy_s_quant_a8.?, .{ (H + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
    return false;
}

fn canUseMetalHcUpGateMixQuantA8M(rk: Qwen4RankView, m_tokens: u32, vh: types.V5WeightHandle) bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const k_blk: usize = H >> 7;
    const hc_ctr_off: usize = (types.v5_splitk_slots - 1) * 4096 + 3072;
    return rk.k.is_metal and rk.k.hc_up_gate_mix_quant_a8_m != null and
        m_tokens >= 2 and m_tokens <= 8 and
        mc.hc_count == 4 and mc.hc_lowrank == 256 and H >= 128 and (H & 127) == 0 and
        vh.isFitq2() and vh.fitq_desc0.rot_in == 128 and
        rk.scratch.x_i8.size >= @as(usize, m_tokens) * H and
        rk.scratch.x_sc.size >= @as(usize, m_tokens) * k_blk * 4 and
        rk.scratch.x_sum.size >= @as(usize, m_tokens) * k_blk * 4 and
        rk.scratch.fitq2_unrot_ctr.size >= hc_ctr_off + @as(usize, m_tokens) * k_blk * 4 and
        (((rk.scratch.s_hat.va | rk.scratch.hc_u.va | rk.scratch.blk_in.va | rk.scratch.x_i8.va | rk.scratch.x_sc.va | rk.scratch.x_sum.va | rk.scratch.fitq2_unrot_ctr.va) & 15) == 0);
}

fn submitHcUpGateMixQuantA8M(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    up_va: u64,
    up_i8_va: u64,
    up_sc_va: u64,
    out_va: u64,
    m_tokens: u32,
    vh: types.V5WeightHandle,
) !bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const hc_ctr_off: u64 = (types.v5_splitk_slots - 1) * 4096 + 3072;
    const QuantMArgs = extern struct {
        hc_u_va: u64,
        up_w_va: u64,
        s_hat_va: u64,
        out_va: u64,
        sign_in_va: u64,
        out_i8_va: u64,
        out_sc_va: u64,
        out_sum_va: u64,
        ctr_va: u64,
        m_tokens: u32,
        hidden_size: u32,
        hc_count: u32,
        inv_hc: f32,
    };
    const args = QuantMArgs{
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .s_hat_va = s_hat_va,
        .out_va = out_va,
        .sign_in_va = vh.fitq_desc0.sign_in_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .out_sum_va = rk.scratch.x_sum.va,
        .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
        .m_tokens = m_tokens,
        .hidden_size = H,
        .hc_count = HC,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
    };
    if (rk.k.hc_up_i8_32c_quant_a8_m != null and
        up_i8_va != 0 and up_sc_va != 0 and m_tokens >= 2 and m_tokens <= 8 and
        ((rk.scratch.hc_u.va | up_i8_va | up_sc_va | s_hat_va | out_va) & 15) == 0)
    {
        const FusedI8MArgs = extern struct {
            hc_u_va: u64,
            up_i8_va: u64,
            up_sc_va: u64,
            s_hat_va: u64,
            out_va: u64,
            sign_in_va: u64,
            out_i8_va: u64,
            out_sc_va: u64,
            out_sum_va: u64,
            ctr_va: u64,
            m_tokens: u32,
            hidden_size: u32,
            hc_count: u32,
            inv_hc: f32,
        };
        const fa = FusedI8MArgs{
            .hc_u_va = rk.scratch.hc_u.va,
            .up_i8_va = up_i8_va,
            .up_sc_va = up_sc_va,
            .s_hat_va = s_hat_va,
            .out_va = out_va,
            .sign_in_va = vh.fitq_desc0.sign_in_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .out_sum_va = rk.scratch.x_sum.va,
            .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_i8_32c_quant_a8_m.?, .{ H >> 5, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&fa), null, q_pipe);
        return false;
    }
    if (rk.k.hc_up_i8_1cw_m != null and rk.k.fitq2_quant_a8_wave != null and
        up_i8_va != 0 and up_sc_va != 0 and m_tokens >= 2 and m_tokens <= 8 and
        ((rk.scratch.hc_u.va | up_i8_va | up_sc_va | s_hat_va | out_va) & 15) == 0)
    {
        const UpI8Args = extern struct {
            hc_u_va: u64,
            up_i8_va: u64,
            up_sc_va: u64,
            s_hat_va: u64,
            out_va: u64,
            s_dst_va: u64,
            s_src_va: u64,
            inj_dst_va: u64,
            inj_src_va: u64,
            m_tokens: u32,
            hidden_size: u32,
            hc_count: u32,
            inv_hc: f32,
        };
        const u8a = UpI8Args{
            .hc_u_va = rk.scratch.hc_u.va,
            .up_i8_va = up_i8_va,
            .up_sc_va = up_sc_va,
            .s_hat_va = s_hat_va,
            .out_va = out_va,
            .s_dst_va = 0,
            .s_src_va = 0,
            .inj_dst_va = 0,
            .inj_src_va = 0,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_i8_1cw_m.?, .{ H >> 4, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&u8a), null, q_pipe);
        try self.device.submitKernelEx(rk.q, rk.k.fitq2_quant_a8_wave.?, .{ H >> 7, m_tokens, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
        return true;
    }
    if (rk.k.hc_up_gate_mix_1cw_m != null and rk.k.fitq2_quant_a8_wave != null and m_tokens >= 2 and m_tokens <= 8) {
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix_1cw_m.?, .{ H >> 3, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
        try self.device.submitKernelEx(rk.q, rk.k.fitq2_quant_a8_wave.?, .{ H >> 7, m_tokens, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
        return true;
    }
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix_quant_a8_m.?, .{ H >> 5, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
    return false;
}

fn canUseMetalHcUpGateMixQuantV5M(rk: Qwen4RankView, m_tokens: u32, vh: types.V5WeightHandle) bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const hc_ctr_off: usize = (types.v5_splitk_slots - 1) * 4096 + 3072;
    const m7 = vh.v7_mat0 orelse return false;
    return rk.k.is_metal and rk.k.hc_up_gate_mix_quant_v5_m != null and
        m_tokens >= 2 and m_tokens <= 8 and
        mc.hc_count == 4 and mc.hc_lowrank == 256 and
        H >= 128 and H <= 6144 and (H & 127) == 0 and
        vh.isV7() and m7.rot_in == 128 and m7.inv_col_scale_va == 0 and m7.cols == H and
        rk.scratch.x_i8.size >= @as(usize, m_tokens) * H and
        rk.scratch.x_sc.size >= @as(usize, m_tokens) * 4 and
        rk.scratch.fitq2_unrot_ctr.size >= hc_ctr_off + @as(usize, m_tokens) * 4 and
        (((rk.scratch.s_hat.va | rk.scratch.hc_u.va | rk.scratch.blk_in.va | rk.scratch.x_i8.va | rk.scratch.x_sc.va | rk.scratch.fitq2_unrot_ctr.va) & 15) == 0);
}

fn submitHcUpGateMixQuantV5M(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    up_va: u64,
    out_va: u64,
    m_tokens: u32,
    vh: types.V5WeightHandle,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const m7 = vh.v7_mat0.?;
    const hc_ctr_off: u64 = (types.v5_splitk_slots - 1) * 4096 + 3072;
    const QuantV5MArgs = extern struct {
        hc_u_va: u64,
        up_w_va: u64,
        s_hat_va: u64,
        out_va: u64,
        out_i8_va: u64,
        out_sc_va: u64,
        ctr_va: u64,
        m_tokens: u32,
        hidden_size: u32,
        hc_count: u32,
        col_off: u32,
        seed: u32,
        inv_hc: f32,
    };
    const args = QuantV5MArgs{
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .s_hat_va = s_hat_va,
        .out_va = out_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .ctr_va = rk.scratch.fitq2_unrot_ctr.va + hc_ctr_off,
        .m_tokens = m_tokens,
        .hidden_size = H,
        .hc_count = HC,
        .col_off = m7.col_off,
        .seed = m7.col_seed,
        .inv_hc = 1.0 / @as(f32, @floatFromInt(HC)),
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix_quant_v5_m.?, .{ H >> 5, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn canUseMetalRouterNaxSk32(rk: Qwen4RankView, m_tot: u32, H: u32, n_exp: u32, use_solospec_shared_router: bool) bool {
    return rk.k.is_metal and !use_solospec_shared_router and
        rk.k.router_logits_nax_sk32 != null and rk.k.router_select_batch_sk32 != null and
        m_tot >= 2 and m_tot <= 8 and n_exp <= 512 and
        H >= 64 and (H & 63) == 0 and
        @as(u64, m_tot) * n_exp * 32 * 4 <= rk.scratch.r_out.size;
}

fn submitHcCombineNorm(
    self: anytype,
    rk: Qwen4RankView,
    norm_w_va: u64,
    s_hat_out_va: u64,
    m_tokens: u32,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const args = abi.Hix2Qwen4HcCombineNormArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = norm_w_va,
        .s_hat_out_va = s_hat_out_va,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
        .eps = mc.rms_norm_eps,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine_norm, .{ m_tokens, if (m_tokens > 32 and !rk.k.is_metal) @as(u32, 1) else HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcCombine(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const args = abi.Hix2Qwen4HcCombineArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcDownPhase(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    down_va: u64,
    down_i8_va: u64,
    down_sc_va: u64,
    inj_va: u64,
    m: u32,
    sharded: bool,
    prequant_s_hat: bool,
    precomp_inj: bool,
    per_stream_sc: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_hc: u32 = mc.hc_lowrank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else R_hc;
    const u_out_va: u64 = if (sharded) rk.scratch.hc_u_shard.va else rk.scratch.hc_u.va;
    const down_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
        down_va + @as(u64, rk.w.sh.hc_r_shard_off) * HCH * 2
    else
        down_va;

    if (rk.k.is_metal) {
        if (sharded) return error.UnsupportedMetalQwen4Tp;
        if (m <= 8 and rk.k.hc_down_i8_m != null and down_i8_va != 0 and down_sc_va != 0 and
            HC == 4 and (HCH & 15) == 0 and ((s_hat_va | down_i8_va | down_sc_va | inj_va) & 15) == 0)
        {
            const DownI8Args = extern struct {
                s_hat_va: u64,
                down_i8_va: u64,
                down_sc_va: u64,
                inj_w_va: u64,
                hc_u_out_va: u64,
                hc_inj_out_va: u64,
                m_tokens: u32,
                r_hc: u32,
                hc_count: u32,
                hch_cols: u32,
                inv_hc: f32,
                pad: u32,
            };
            const d8a = DownI8Args{
                .s_hat_va = s_hat_va,
                .down_i8_va = down_i8_va,
                .down_sc_va = down_sc_va,
                .inj_w_va = inj_va,
                .hc_u_out_va = u_out_va,
                .hc_inj_out_va = if (inj_va != 0) rk.scratch.hc_inj.va else 0,
                .m_tokens = m,
                .r_hc = R_loc,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            const n_rows_tot: u32 = R_loc + (if (inj_va != 0) HC else 0);
            try self.device.submitKernelEx(rk.q, rk.k.hc_down_i8_m.?, .{ n_rows_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d8a), null, q_pipe);
            return;
        }
        if (m <= 32 and rk.k.hc_down_silu_inj.symbol_ptr != 0) {
            const dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
                .s_hat_va = s_hat_va,
                .down_w_va = down_slice_va,
                .inj_w_va = inj_va,
                .hc_u_out_va = u_out_va,
                .hc_inj_out_va = if (inj_va != 0) rk.scratch.hc_inj.va else 0,
                .m_tokens = m,
                .r_hc = R_loc,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            if ((HCH & 7) == 0 and ((s_hat_va | down_slice_va | inj_va) & 15) == 0) {
                if (m >= 2 and m <= 8 and rk.k.hc_down_silu_inj_m != null) {
                    const n_rows_tot: u32 = R_loc + (if (inj_va != 0) HC else 0);
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj_m.?, .{ n_rows_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);
                } else {
                    const n_dn_tgs: u32 = (R_loc + 1) / 2;
                    const n_inj_tgs: u32 = if (inj_va != 0) (HC + 1) / 2 else 0;
                    const blk: u32 = if (HCH >= 2048) 256 else 32;
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj, .{ n_dn_tgs + n_inj_tgs, m, 1 }, .{ blk, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);
                }
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj, .{ (R_loc + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);
            }
            return;
        }
        if (m >= 64 and (prequant_s_hat or rk.k.hc_quant_rows_i8_metal != null) and rk.k.hc_down_nax_64x128_i8 != null and
            down_i8_va != 0 and down_sc_va != 0 and (HCH & 127) == 0 and (R_loc & 127) == 0 and
            rk.scratch.ple_key.size >= @as(usize, m) * HCH + @as(usize, m) * 4 and
            ((s_hat_va | down_i8_va | down_sc_va | u_out_va | rk.scratch.ple_key.va) & 15) == 0)
        {
            const q_i8_va: u64 = rk.scratch.ple_key.va;
            const q_sc_va: u64 = q_i8_va + @as(u64, m) * HCH;
            const QuantRowsArgs = extern struct {
                x_va: u64,
                out_i8_va: u64,
                out_sc_va: u64,
                m_tokens: u32,
                k_cols: u32,
            };
            const qra = QuantRowsArgs{
                .x_va = s_hat_va,
                .out_i8_va = q_i8_va,
                .out_sc_va = q_sc_va,
                .m_tokens = m,
                .k_cols = HCH,
            };
            const NaxDownArgs = extern struct {
                x_i8_va: u64,
                x_sc_va: u64,
                w_i8_va: u64,
                w_sc_va: u64,
                out_va: u64,
                m_tokens: u32,
                k_cols: u32,
                n_rows: u32,
                inv_hc: f32,
            };
            const nda = NaxDownArgs{
                .x_i8_va = q_i8_va,
                .x_sc_va = q_sc_va,
                .w_i8_va = down_i8_va,
                .w_sc_va = down_sc_va,
                .out_va = u_out_va,
                .m_tokens = m,
                .k_cols = HCH,
                .n_rows = R_loc,
                .inv_hc = inv_hc,
            };
            if (!prequant_s_hat) {
                try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8_metal.?, .{ (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qra), null, q_pipe);
            }
            try self.device.submitKernelEx(rk.q, rk.k.hc_down_nax_64x128_i8.?, .{ (m + 63) / 64, (R_loc + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&nda), null, q_pipe);
            if (inj_va != 0 and !precomp_inj) {
                try submitDenseExWithMode(self, rk, s_hat_va, inj_va, rk.scratch.hc_inj.va, m, HC, HCH, true, q_par);
            }
            return;
        }
        try submitDenseExWithMode(self, rk, s_hat_va, down_slice_va, u_out_va, m, R_loc, HCH, true, q_pipe);
        const sda = abi.Hix2Qwen4HcSiluDivArgs{
            .x_io_va = u_out_va,
            .m_tokens = m,
            .dim = R_loc,
            .inv_scale = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_silu_div, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null, q_pipe);
        if (inj_va != 0) {
            try submitDenseExWithMode(self, rk, s_hat_va, inj_va, rk.scratch.hc_inj.va, m, HC, HCH, m > 32, q_par);
        }
        return;
    }

    // Synthetic qwen4-e2e (max_chunk=32) has 1-ULP FP16 argmax ties between GEMV and tiled GEMM; keep tiled GEMM at m > 32, or c = 12..32 when max_chunk > 32 (matching submitLayerPle).
    const use_tiled_hc = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (use_tiled_hc and (HCH & 7) == 0 and (R_loc & 7) == 0) {
        const use_i8_down = (m > 32) and down_i8_va != 0 and down_sc_va != 0 and
            (HCH & 15) == 0 and (R_loc & 7) == 0 and
            rk.scratch.r_out.size >= @as(usize, m) * HCH and rk.scratch.x_sc.size >= @as(usize, m) * 4;
        if (use_i8_down) {
            const down_i8_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
                down_i8_va + @as(u64, rk.w.sh.hc_r_shard_off) * HCH
            else
                down_i8_va;
            const down_sc_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
                down_sc_va + @as(u64, rk.w.sh.hc_r_shard_off) * 4
            else
                down_sc_va;

            if (!prequant_s_hat) {
                const q_shat = abi.Hix2Qwen4HcQuantRowsI8Args{
                    .x_va = s_hat_va,
                    .out_i8_va = rk.scratch.r_out.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .n_rows = m,
                    .k_cols = HCH,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8, .{ if (HCH > 512) m else (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_shat), null, q_pipe);
            }

            const cu_count = dense_gemm.cuCountForDevice(self.device, rk.dev_idx);
            const ntm = (m + 63) / 64;
            const ntn128 = (R_loc + 127) / 128;
            const use_sk_80 = (R_loc > 0) and ((R_loc % 80) == 0);
            const ntn_sk = if (use_sk_80) (R_loc / 80) else ntn128;
            const base_ctas = ntm * ntn_sk;
            const ctas_64x64 = ntm * ((R_loc + 63) / 64);
            const partial_elem_bytes: u64 = @as(u64, m) * R_loc * 4;
            const max_sk_mem: u32 = if (partial_elem_bytes > 0) @intCast(@min(@as(u64, 16), rk.scratch.dense_sk_partial.size / partial_elem_bytes)) else 1;
            const want_sk: u32 = if (R_loc <= 128) @as(u32, 9) else @as(u32, 4);
            const eff_sk: u32 = if (HCH >= 1024 and max_sk_mem >= 2 and base_ctas < cu_count * 4 and ctas_64x64 < cu_count * 2) @min(want_sk, @min(max_sk_mem, HCH / 256)) else 1;

            if (eff_sk >= 2) {
                const sk_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.r_out.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = down_i8_slice_va,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = rk.scratch.dense_sk_partial.va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = eff_sk,
                };
                if (use_sk_80) {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_64x80_i8, .{ ntm, ntn_sk, eff_sk }, .{ 160, 1, 1 }, 0, std.mem.asBytes(&sk_args), null, q_pipe);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_64x128_i8, .{ ntm, ntn128, eff_sk }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sk_args), null, q_pipe);
                }
                if (inj_va != 0 and !precomp_inj) {
                    const inj_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                        .s_hat_i8_va = rk.scratch.r_out.va,
                        .s_hat_sc_va = rk.scratch.x_sc.va,
                        .down_w_i8_va = 0,
                        .down_w_sc_va = 0,
                        .inj_w_va = inj_va,
                        .hc_u_out_va = 0,
                        .hc_inj_out_va = rk.scratch.hc_inj.va,
                        .m_tokens = m,
                        .r_hc = R_loc,
                        .hc_count = HC,
                        .hch_cols = HCH,
                        .inv_hc = inv_hc,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_inj_i8, .{ (m + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
                }
                const red_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.dense_sk_partial.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = 0,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = u_out_va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = eff_sk,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_reduce_f16, .{ ntn128, (m + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, q_pipe);
            } else {
                const d_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.r_out.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = down_i8_slice_va,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = u_out_va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = 0,
                };
                if (R_loc == 80) {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj_64x80_i8, .{ ntm, 1, 1 }, .{ 160, 1, 1 }, 0, std.mem.asBytes(&d_args), null, q_pipe);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj_64x64_4w_i8, .{ ntm, (R_loc + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), null, q_pipe);
                }
                if (inj_va != 0 and !precomp_inj) {
                    const inj_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                        .s_hat_i8_va = rk.scratch.r_out.va,
                        .s_hat_sc_va = rk.scratch.x_sc.va,
                        .down_w_i8_va = 0,
                        .down_w_sc_va = 0,
                        .inj_w_va = inj_va,
                        .hc_u_out_va = 0,
                        .hc_inj_out_va = rk.scratch.hc_inj.va,
                        .m_tokens = m,
                        .r_hc = R_loc,
                        .hc_count = HC,
                        .hch_cols = HCH,
                        .inv_hc = inv_hc,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_inj_i8, .{ (m + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
                }
            }
            return;
        }
        const down_seg = [_]abi.Hix2DenseGemmSeg{.{
            .x_va = s_hat_va,
            .w_va = down_slice_va,
            .out_va = u_out_va,
            .g_begin = 0,
            .g_end = 0,
            .n_rows = R_loc,
            .ldx = HCH,
            .ldo = R_loc,
            .out_f32 = 0,
        }};
        const down_res = try submitDenseExSplitK(self, rk, m, HCH, &down_seg, inv_hc, q_pipe);
        if (!down_res.applied_silu_scale) {
            const nv4: u32 = (m * R_loc) >> 3;
            const sda = abi.Hix2Qwen4HcSiluDivArgs{
                .x_io_va = u_out_va,
                .m_tokens = m,
                .dim = R_loc,
                .inv_scale = inv_hc,
                .pad = 1,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_silu_div, .{ (nv4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null, q_pipe);
        }
        if (inj_va != 0) {
            const inj_args = abi.Hix2Qwen4HcDownSiluInjArgs{
                .s_hat_va = s_hat_va,
                .down_w_va = 0,
                .inj_w_va = inj_va,
                .hc_u_out_va = 0,
                .hc_inj_out_va = rk.scratch.hc_inj.va,
                .m_tokens = m,
                .r_hc = R_hc,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_inj, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
        }
        return;
    }

    if (m >= 1 and m <= 4 and !sharded and down_i8_va != 0 and down_sc_va != 0 and
        (HCH & 15) == 0 and (R_loc & 15) == 0 and R_loc <= 512 and HC <= 4 and
        rk.k.hc_down_silu_inj_gemv_i8.symbol_ptr != 0 and
        ((down_i8_va | rk.scratch.r_out.va) & 15) == 0 and
        rk.scratch.r_out.size >= @as(usize, m) * HCH and rk.scratch.x_sc.size >= @as(usize, m) * 4)
    {
        if (!prequant_s_hat) {
            const q_shat = abi.Hix2Qwen4HcQuantRowsI8Args{
                .x_va = s_hat_va,
                .out_i8_va = rk.scratch.r_out.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .n_rows = m,
                .k_cols = HCH,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_shat), null, q_pipe);
        }
        const inj_rows: u32 = if (inj_va != 0 and !precomp_inj) HC else 0;
        const d_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
            .s_hat_i8_va = rk.scratch.r_out.va,
            .s_hat_sc_va = rk.scratch.x_sc.va,
            .down_w_i8_va = down_i8_va,
            .down_w_sc_va = down_sc_va,
            .inj_w_va = if (inj_rows != 0) inj_va else 0,
            .hc_u_out_va = u_out_va,
            .hc_inj_out_va = if (inj_rows != 0) rk.scratch.hc_inj.va else 0,
            .m_tokens = m,
            .r_hc = R_loc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = if (per_stream_sc) 1 else 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj_gemv_i8, .{ R_loc + inj_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_args), null, q_pipe);
        return;
    }

    const inj_rows: u32 = if (inj_va != 0) HC else 0;
    const dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
        .s_hat_va = s_hat_va,
        .down_w_va = down_va,
        .inj_w_va = inj_va,
        .hc_u_out_va = u_out_va,
        .hc_inj_out_va = if (inj_va != 0) rk.scratch.hc_inj.va else 0,
        .m_tokens = m,
        .r_hc = R_loc,
        .hc_count = HC,
        .hch_cols = HCH,
        .inv_hc = inv_hc,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj, .{ R_loc + inj_rows, (m + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);
}

fn submitHcUpPhase(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    up_va: u64,
    up_i8_va: u64,
    up_sc_va: u64,
    out_va: u64,
    m: u32,
    sharded: bool,
    shat_is_i8: bool,
    per_stream_sc: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_hc: u32 = mc.hc_lowrank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else R_hc;
    const H_loc: u32 = if (sharded) rk.w.sh.hc_h_shard else H;
    const h_off_loc: u32 = if (sharded) rk.w.sh.hc_h_shard_off else 0;
    const up_out_va: u64 = if (sharded) rk.scratch.hc_out_shard.va else out_va;
    const h_pad: u32 = if (sharded)
        (H & 0xFFFF) | (h_off_loc << 16) | (if (!rk.w.sh.hc_sharded) @as(u32, 0x80000000) else 0)
    else
        0;

    if (rk.k.is_metal) {
        if (sharded) return error.UnsupportedMetalQwen4Tp;
        if (m <= 32 and rk.k.hc_up_gate_mix.symbol_ptr != 0) {
            const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
                .s_hat_va = s_hat_va,
                .hc_u_va = rk.scratch.hc_u.va,
                .up_w_va = up_va,
                .out_va = out_va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            if (R_hc == 256 and (H & 3) == 0 and ((rk.scratch.hc_u.va | up_va | s_hat_va | out_va) & 15) == 0) {
                try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix, .{ (H + 7) / 8, m, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix, .{ (H + 31) / 32, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
            }
            return;
        }
        if (m >= 64 and rk.k.hc_quant_rows_i8_metal != null and rk.k.hc_up_nax_64x128_i8 != null and
            up_i8_va != 0 and up_sc_va != 0 and (R_hc & 127) == 0 and (H & 127) == 0 and HC <= 8 and
            rk.scratch.ple_key.size >= @as(usize, m) * R_hc + @as(usize, m) * 4 and
            ((rk.scratch.hc_u.va | up_i8_va | up_sc_va | s_hat_va | out_va | rk.scratch.ple_key.va) & 15) == 0)
        {
            const u_i8_va: u64 = rk.scratch.ple_key.va;
            const u_sc_va: u64 = u_i8_va + @as(u64, m) * R_hc;
            const QuantRowsArgs = extern struct {
                x_va: u64,
                out_i8_va: u64,
                out_sc_va: u64,
                m_tokens: u32,
                k_cols: u32,
            };
            const qra = QuantRowsArgs{
                .x_va = rk.scratch.hc_u.va,
                .out_i8_va = u_i8_va,
                .out_sc_va = u_sc_va,
                .m_tokens = m,
                .k_cols = R_hc,
            };
            const NaxUpArgs = extern struct {
                s_hat_va: u64,
                u_i8_va: u64,
                u_sc_va: u64,
                up_i8_va: u64,
                up_sc_va: u64,
                out_va: u64,
                m_tokens: u32,
                hidden_size: u32,
                hc_count: u32,
                r_hc: u32,
                inv_hc: f32,
                pad: u32,
            };
            const nua = NaxUpArgs{
                .s_hat_va = s_hat_va,
                .u_i8_va = u_i8_va,
                .u_sc_va = u_sc_va,
                .up_i8_va = up_i8_va,
                .up_sc_va = up_sc_va,
                .out_va = out_va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8_metal.?, .{ (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qra), null, q_pipe);
            try self.device.submitKernelEx(rk.q, rk.k.hc_up_nax_64x128_i8.?, .{ (m + 31) / 32, (H + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&nua), null, q_pipe);
            return;
        }
        try submitDenseExWithMode(self, rk, rk.scratch.hc_u.va, up_va, rk.scratch.ple_key.va, m, HCH, R_hc, true, q_pipe);
        const gma = abi.Hix2Qwen4HcGateMixArgs{
            .s_hat_va = s_hat_va,
            .g_logits_va = rk.scratch.ple_key.va,
            .out_va = out_va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
        };
        const gm_gx: u32 = if ((H & 7) == 0) (((H >> 3) + 255) / 256) else ((H + 255) / 256);
        try self.device.submitKernelEx(rk.q, rk.k.hc_gate_mix, .{ m, gm_gx, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null, q_pipe);
        return;
    }

    // Synthetic qwen4-e2e (max_chunk=32) has 1-ULP FP16 argmax ties between GEMV and tiled GEMM; keep tiled GEMM at m > 32, or c = 12..32 when max_chunk > 32 (matching submitLayerPle).
    const use_tiled_hc = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (use_tiled_hc and (HCH & 7) == 0 and (R_loc & 7) == 0) {
        const cu_count = dense_gemm.cuCountForDevice(self.device, rk.dev_idx);
        const use_i8_hc = (m > 32) and (up_i8_va != 0) and (up_sc_va != 0) and
            HC <= 8 and (H_loc & 7) == 0 and (R_hc & 3) == 0 and
            rk.scratch.x_i8.size >= @as(usize, m) * R_hc and rk.scratch.x_sc.size >= @as(usize, m) * 4;
        if (use_i8_hc) {
            const use_shat8 = shat_is_i8 and (m > 64) and (rk.scratch.aux_x_sc_0.size >= @as(usize, m) * 4);
            const u_sc_va: u64 = if (use_shat8) rk.scratch.aux_x_sc_0.va else rk.scratch.x_sc.va;
            const qr = abi.Hix2Qwen4HcQuantRowsI8Args{
                .x_va = rk.scratch.hc_u.va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = u_sc_va,
                .n_rows = m,
                .k_cols = R_hc,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8, .{ (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qr), null, q_pipe);
            const ntn_128 = (H_loc + 127) / 128;
            const ctas_128 = ((m + 63) / 64) * ntn_128;
            const bn_u: u32 = if (use_shat8 or ctas_128 >= cu_count or m > 64) 128 else 64;
            const ugm_i8 = abi.Hix2Qwen4HcUpGateMixI8Args{
                .s_hat_va = if (use_shat8) rk.scratch.r_out.va else s_hat_va,
                .hc_u_i8_va = rk.scratch.x_i8.va,
                .hc_u_sc_va = u_sc_va,
                .up_w_i8_va = up_i8_va,
                .up_w_sc_va = up_sc_va,
                .out_va = up_out_va,
                .s_hat_sc_va = if (use_shat8) rk.scratch.x_sc.va else 0,
                .m_tokens = m,
                .hidden_size = H_loc,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = h_pad,
            };
            const up_kern = if (use_shat8)
                rk.k.hc_up_gate_mix_64x128_i8_shat8
            else if (bn_u == 128)
                rk.k.hc_up_gate_mix_64x128_i8
            else
                rk.k.hc_up_gate_mix_64x64_i8;
            try self.device.submitKernelEx(
                rk.q,
                up_kern,
                .{ (m + 63) / 64, (H_loc + bn_u - 1) / bn_u, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&ugm_i8),
                null,
                q_pipe,
            );
        } else if (R_hc <= 512 and HC <= 8 and (H_loc & 7) == 0) {
            const ntn_64 = (H_loc + 63) / 64;
            const ctas_64 = ((m + 63) / 64) * ntn_64;
            const use_32 = (m <= 32) or (ctas_64 < 2 * cu_count);
            const bm_u: u32 = if (use_32) 32 else 64;
            const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
                .s_hat_va = s_hat_va,
                .hc_u_va = rk.scratch.hc_u.va,
                .up_w_va = up_va,
                .out_va = up_out_va,
                .m_tokens = m,
                .hidden_size = H_loc,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = h_pad,
            };
            try self.device.submitKernelEx(
                rk.q,
                if (use_32) rk.k.hc_up_gate_mix_32x64 else rk.k.hc_up_gate_mix_64x64,
                .{ (m + bm_u - 1) / bm_u, ntn_64, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&ugm),
                null,
                q_pipe,
            );
        } else {
            const up_seg = [_]abi.Hix2DenseGemmSeg{.{
                .x_va = rk.scratch.hc_u.va,
                .w_va = up_va,
                .out_va = rk.scratch.ple_key.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = HCH,
                .ldx = R_hc,
                .ldo = HCH,
                .out_f32 = 0,
            }};
            _ = try submitDenseExSplitK(self, rk, m, R_hc, &up_seg, null, q_pipe);

            const gma = abi.Hix2Qwen4HcGateMixArgs{
                .s_hat_va = s_hat_va,
                .g_logits_va = rk.scratch.ple_key.va,
                .out_va = out_va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_gate_mix, .{ m, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null, q_pipe);
        }
        return;
    }

    if (m >= 1 and m <= 4 and !sharded and up_i8_va != 0 and up_sc_va != 0 and
        HC <= 4 and (R_hc & 15) == 0 and R_hc <= 512 and
        rk.k.hc_up_gate_mix_gemv_i8.symbol_ptr != 0 and
        ((up_i8_va | rk.scratch.hc_u.va) & 15) == 0)
    {
        // hc_u_sc_va = 0 signals inline FP16->INT8 quant inside up_gemv_i8 (skips 1-CTA quant launch).
        const per_stream_bit: u32 = if (per_stream_sc) 0x8000 else 0;
        const ugm_i8 = abi.Hix2Qwen4HcUpGateMixI8Args{
            .s_hat_va = if (shat_is_i8) rk.scratch.r_out.va else s_hat_va,
            .hc_u_i8_va = rk.scratch.hc_u.va,
            .hc_u_sc_va = 0,
            .up_w_i8_va = up_i8_va,
            .up_w_sc_va = up_sc_va,
            .out_va = up_out_va,
            .s_hat_sc_va = if (shat_is_i8) rk.scratch.x_sc.va else 0,
            .m_tokens = m,
            .hidden_size = H_loc,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = h_pad | per_stream_bit,
        };
        const k_up_gemv = if (m == 1 and rk.k.hc_up_gate_mix_gemv_i8_m1.symbol_ptr != 0)
            rk.k.hc_up_gate_mix_gemv_i8_m1
        else if (m <= 4 and rk.k.hc_up_gate_mix_gemv_i8_m4.symbol_ptr != 0)
            rk.k.hc_up_gate_mix_gemv_i8_m4
        else
            rk.k.hc_up_gate_mix_gemv_i8;
        try self.device.submitKernelEx(rk.q, k_up_gemv, .{ (H_loc + 7) / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm_i8), null, q_pipe);
        return;
    }

    const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
        .s_hat_va = s_hat_va,
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .out_va = up_out_va,
        .m_tokens = m,
        .hidden_size = H_loc,
        .hc_count = HC,
        .r_hc = R_hc,
        .inv_hc = inv_hc,
        .pad = h_pad,
    };
    const grid_x: u32 = if (m <= 6 and HC == 4 and R_hc <= 512 and (R_hc & 7) == 0)
        @min((H_loc + 3) / 4, @as(u32, 320))
    else
        (H_loc + 3) / 4;
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix, .{ grid_x, (m + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
}

pub fn submitHcDownUpFrom(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    down_va: u64,
    inj_va: u64,
    up_va: u64,
    out_va: u64,
    m: u32,
) !void {
    try submitHcDownPhase(self, rk, s_hat_va, down_va, 0, 0, inj_va, m, false, false, false, false);
    try submitHcUpPhase(self, rk, s_hat_va, up_va, 0, 0, out_va, m, false, false, false);
}

pub fn submitHcDownUpAllRanks(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    out_vas: []const u64,
) !void {
    return submitHcDownUpAllRanksEx(self, w, m, s_hat_vas, down_vas, null, null, inj_vas, up_vas, null, null, out_vas);
}

pub fn submitHcDownUpAllRanksEx(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    down_i8_vas: ?[]const u64,
    down_sc_vas: ?[]const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    up_i8_vas: ?[]const u64,
    up_sc_vas: ?[]const u64,
    out_vas: []const u64,
) !void {
    return submitHcDownUpAllRanksOpt(self, w, m, s_hat_vas, down_vas, down_i8_vas, down_sc_vas, inj_vas, up_vas, up_i8_vas, up_sc_vas, out_vas, false, false, false);
}

pub fn submitHcDownUpAllRanksOpt(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    down_i8_vas: ?[]const u64,
    down_sc_vas: ?[]const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    up_i8_vas: ?[]const u64,
    up_sc_vas: ?[]const u64,
    out_vas: []const u64,
    prequant_s_hat: bool,
    precomp_inj: bool,
    shat_is_i8: bool,
) !void {
    const use_tiled_hc_hyb = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (w > 1 and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and use_tiled_hc_hyb))) {
        var u_shard_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var u_full_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_shard_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rk = self.rankAt(r);
            u_shard_vas[r] = rk.scratch.hc_u_shard.va;
            u_full_vas[r] = rk.scratch.hc_u.va;
            out_shard_vas[r] = rk.scratch.hc_out_shard.va;
            const d_i8_va = if (down_i8_vas) |vs| vs[r] else 0;
            const d_sc_va = if (down_sc_vas) |vs| vs[r] else 0;
            try submitHcDownPhase(self, rk, s_hat_vas[r], down_vas[r], d_i8_va, d_sc_va, inj_vas[r], m, true, prequant_s_hat, precomp_inj, false);
        }
        try self.tp_group.?.allGatherRowsF16Async(u_shard_vas[0..w], u_full_vas[0..w], m, self.w.sh.hc_r_shard, self.tp_queues[0..w]);
        const shard_up = self.w.sh.hc_sharded or self.hc_up_shard_enabled;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const i8_va = if (up_i8_vas) |vs| vs[r] else 0;
            const sc_va = if (up_sc_vas) |vs| vs[r] else 0;
            try submitHcUpPhase(self, rk, s_hat_vas[r], up_vas[r], i8_va, sc_va, out_vas[r], m, shard_up, shat_is_i8, false);
        }
        if (shard_up) {
            try self.tp_group.?.allGatherRowsF16Async(out_shard_vas[0..w], out_vas[0..w], m, self.w.sh.hc_h_shard, self.tp_queues[0..w]);
        }
        return;
    }
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const d_i8_va = if (down_i8_vas) |vs| vs[r] else 0;
        const d_sc_va = if (down_sc_vas) |vs| vs[r] else 0;
        const per_stream_sc = prequant_s_hat and shat_is_i8 and !precomp_inj and canUseHcPerStreamSc(rk, m);
        try submitHcDownPhase(self, rk, s_hat_vas[r], down_vas[r], d_i8_va, d_sc_va, inj_vas[r], m, false, prequant_s_hat, precomp_inj, per_stream_sc);
        const i8_va = if (up_i8_vas) |vs| vs[r] else 0;
        const sc_va = if (up_sc_vas) |vs| vs[r] else 0;
        try submitHcUpPhase(self, rk, s_hat_vas[r], up_vas[r], i8_va, sc_va, out_vas[r], m, false, shat_is_i8, per_stream_sc);
    }
}

pub fn submitHcSublayerIn(self: anytype, rk: Qwen4RankView, hc: types.LayerHcWeights, m: u32, s_hat_ready: bool) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;

    if (!s_hat_ready) {
        const na = abi.Hix2Qwen4HcNormArgs{
            .x_va = rk.scratch.s.va,
            .weight_va = hc.norm.va,
            .out_va = rk.scratch.s_hat.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, q_pipe);
    }
    try submitHcDownUp(self, rk, hc.down.va, hc.inj.va, hc.up.va, rk.scratch.blk_in.va, m);
}

fn submitGdnQkvUnrot(
    self: anytype,
    rk: Qwen4RankView,
    gw: types.LayerGdnWeights,
    qkv_va: u64,
    m_tokens: u32,
    opts: hal.DispatchOpts,
) !void {
    if (gw.qkv.desc0.rot_out <= 1) return;
    if (gw.qkv.isFitq()) {
        try submitV5Unrot(self, rk, gw.qkv, qkv_va, m_tokens, rk.w.sh.c_gdn_local, false, opts);
        return;
    }
    const sh = rk.w.sh;
    const row_seed: u32 = if (gw.qkv.isV6()) gw.qkv.v6_desc0.row_seed else abi.HIX2_SEED_ROW;
    if (self.tp_world == 1) {
        try submitV5Unrot(self, rk, gw.qkv, qkv_va, m_tokens, sh.c_gdn_local, false, opts);
        return;
    }
    const k_bytes: u64 = @as(u64, sh.k_dim_local) * 2;
    try submitV5UnrotSubslice(self, rk, qkv_va, m_tokens, sh.k_dim_local, sh.gdn_q_row_off, sh.c_gdn_local, row_seed, opts);
    try submitV5UnrotSubslice(self, rk, qkv_va + k_bytes, m_tokens, sh.k_dim_local, sh.gdn_k_row_off, sh.c_gdn_local, row_seed, q_par);
    try submitV5UnrotSubslice(self, rk, qkv_va + 2 * k_bytes, m_tokens, sh.v_dim_local, sh.gdn_v_row_off, sh.c_gdn_local, row_seed, q_par);
}

const GdnChunkScratch = struct {
    w_va: u64,
    uv_va: u64,
    kend_va: u64,
    qeff_va: u64,
    ointra_va: u64,
    decay_va: u64,
};

fn carveGdnChunkScratch(
    rk: Qwen4RankView,
    m_tot: u32,
    vdim: u32,
    h_v: u32,
    total_chunks: u32,
) ?GdnChunkScratch {
    const pool = [_]@TypeOf(rk.scratch.x_i8){
        rk.scratch.x_i8,
        rk.scratch.r_out,
        rk.scratch.gu,
        rk.scratch.qsa_q_gate,
        rk.scratch.qsa_attn_out,
        rk.scratch.qsa_q,
        rk.scratch.qsa_gate,
        rk.scratch.aux_x_i8_0,
        rk.scratch.aux_x_i8_1,
    };
    const elem_bytes: u64 = std.mem.alignForward(u64, @as(u64, m_tot) * vdim * 4, 256);
    const decay_bytes: u64 = std.mem.alignForward(u64, @as(u64, h_v) * total_chunks * 4, 256);
    const reqs = [6]u64{ elem_bytes, elem_bytes, elem_bytes, elem_bytes, elem_bytes, decay_bytes };
    var out_vas: [6]u64 = undefined;
    var p_idx: usize = 0;
    var p_off: u64 = 0;

    for (reqs, 0..) |sz, i| {
        while (p_idx < pool.len) {
            const aligned_off = std.mem.alignForward(u64, p_off, 256);
            if (aligned_off + sz <= pool[p_idx].size) {
                out_vas[i] = pool[p_idx].va + aligned_off;
                p_off = aligned_off + sz;
                break;
            }
            p_idx += 1;
            p_off = 0;
        } else {
            return null;
        }
    }

    return .{
        .w_va = out_vas[0],
        .uv_va = out_vas[1],
        .kend_va = out_vas[2],
        .qeff_va = out_vas[3],
        .ointra_va = out_vas[4],
        .decay_va = out_vas[5],
    };
}

fn submitGdnConvStateCommits(
    self: anytype,
    rk: Qwen4RankView,
    sub_idx: usize,
    items: []const types.BatchSeqItem,
    qkv_proj_va: u64,
    c_gdn: u32,
    kernel_size: u32,
    phase1_first: *bool,
) !void {
    const commit_gx: u32 = @max(@as(u32, 1), (c_gdn + 511) / 512);
    for (items, 0..) |it, bi| {
        const off_bytes: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2;
        const cca = abi.Hix2Qwen4GdnConvStateCommitArgs{
            .src_va = qkv_proj_va + off_bytes,
            .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[sub_idx].va,
            .m_tokens = @intCast(it.tokens.len),
            .channels = c_gdn,
            .kernel_size = kernel_size,
            .dilation = 1,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_state_commit, .{ commit_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cca), null, if (phase1_first.*) q_pipe else q_par);
        phase1_first.* = false;
    }
}

const BankStateGroup = enum { ple_conv, gdn_conv, gdn_rec, qsa_ring };

const VerifyBankInfo = struct {
    base_bank: u8,
    num_banks: u8,
};

fn verifyItemActiveLen(verify_opt: ?VerifyBatchOpts, bi: usize, fallback_len: u32) u32 {
    if (verify_opt) |vo| {
        if (bi < MAX_BANKED_VERIFY_BATCH and vo.item_active_lens[bi] > 0) {
            return @min(vo.item_active_lens[bi], fallback_len);
        }
    }
    return fallback_len;
}

fn resolveVerifyBankVas(
    rk: Qwen4RankView,
    slot_idx: usize,
    verify_opt: ?VerifyBatchOpts,
    batch_idx: usize,
    n_items: usize,
    group: BankStateGroup,
    idx: usize,
    out_vas: *[8]u64,
) ?VerifyBankInfo {
    out_vas.* = @splat(0);
    const vo = verify_opt orelse return null;
    if (vo.num_banks < 2 or vo.num_banks > 8) return null;
    if (n_items == 0 or n_items > MAX_BANKED_VERIFY_BATCH or batch_idx >= n_items) return null;
    const eff_base: u8 = if (n_items > 1) 0 else vo.base_bank;
    if (eff_base >= vo.num_banks) return null;
    const sl = &rk.slots[slot_idx];
    const ref_sl = &rk.slots[0];

    out_vas[0] = switch (group) {
        .ple_conv => sl.ple_conv_state[idx].va,
        .gdn_conv => sl.gdn_conv_state[idx].va,
        .gdn_rec => sl.gdn_rec_state[idx].va,
        .qsa_ring => sl.qsa_idx_k_ring[idx].va,
    };

    var off: usize = 0;
    if (group != .ple_conv) {
        for (ref_sl.ple_conv_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    if (group == .gdn_rec or group == .qsa_ring) {
        for (ref_sl.gdn_conv_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    if (group == .qsa_ring) {
        for (ref_sl.gdn_rec_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    const group_slices = switch (group) {
        .ple_conv => ref_sl.ple_conv_state,
        .gdn_conv => ref_sl.gdn_conv_state,
        .gdn_rec => ref_sl.gdn_rec_state,
        .qsa_ring => ref_sl.qsa_idx_k_ring,
    };
    for (group_slices[0..idx]) |s| off += std.mem.alignForward(usize, s.size, 256);

    for (1..vo.num_banks) |bi| {
        const pool_va = if (n_items > 1)
            vo.item_snap_pool_vas[rk.rank][batch_idx][bi - 1]
        else
            vo.snap_pool_vas[rk.rank][bi - 1];
        if (pool_va == 0) return null;
        out_vas[bi] = pool_va + off;
    }
    return .{ .base_bank = eff_base, .num_banks = vo.num_banks };
}

pub fn submitLayerPle(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    ple_async_active: bool,
    ple_buf_used: u8,
    ple_e_stride: usize,
    active_capture: bool,
    graph_cap: ?*aql_graph.AqlGraph,
    verify_opt: ?VerifyBatchOpts,
    ple_pre_staged: bool,
) !void {
    const pw = &(lw.ple orelse return);
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const ple_stage_base_va = if (ple_async_active) self.ple_worker.ple_stage_vas[rk.rank][ple_buf_used] else rk.scratch.ple_e.va;
    const ple_stage_va: u64 = ple_stage_base_va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
    const key_opts = q_pipe;
    const val_opts = q_par;
    if (ple_async_active and !ple_pre_staged) {
        const sig_p = self.ple_worker.pleSig(rk.rank, lw.ple_idx);
        const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
        if (active_capture or ready_val != 0) {
            try self.device.submitBarrierEx(rk.q, &.{sig_p}, null, .{
                .barrier = false,
                .acquire = .none,
                .release = .none,
                .flush_doorbell = false,
            });
        }
    }
    const simd_cnt = self.device.simdCount(rk.dev_idx);
    const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
    const ple_dim: u32 = mc.ple_embed_dim;
    const use_tiled_ple = (m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32);
    // Async PLE staging buffers live in host coherent (uncached) RAM; for small-M decode
    // (m_tot=1..11) dense_gemv_m8 launches thousands of waves across key_proj/value_proj that
    // would each re-read ple_e over PCIe unless staged once into VRAM first.
    const stage_ple_vram = (ple_async_active and HCH >= 64 and H >= 64 and (ple_dim & 7) == 0);
    const use_fused_gemm = (use_tiled_ple and HCH >= 64 and H >= 64 and (ple_dim & 7) == 0);
    const tile_reads: u32 = if (use_fused_gemm)
        ((HCH + 127) / 128) + ((H + 127) / 128)
    else
        ((HCH + 1) / 2) + ((H + 1) / 2);
    const stage_vram_va: u64 = rk.scratch.ple_e.va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
    const staged_to_vram = ple_pre_staged or (ple_async_active and stage_ple_vram and tile_reads > 2);
    const ple_e_va: u64 = if (ple_pre_staged)
        stage_vram_va
    else if (staged_to_vram) blk: {
        const ple_bytes: usize = @as(usize, m_tot) * @as(usize, ple_dim) * 2;
        const count_u32: u32 = @intCast(ple_bytes / 4);
        const n_vec: u32 = count_u32 >> 2;
        const copy_blocks: u32 = @min(@max((n_vec + 255) / 256, 1), 1024);
        const copy_args = abi.Hix2CopyBytesU32Args{
            .src_va = ple_stage_va,
            .dst_va = stage_vram_va,
            .count_u32 = count_u32,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ copy_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&copy_args), null, q_pipe);
        if (graph_cap) |gc| {
            try gc.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2CopyBytesU32Args, "src_va"), .ple_e_va_u64);
        }
        break :blk stage_vram_va;
    } else ple_stage_va;

    if (!rk.k.is_metal and m_tot <= 8 and (ple_dim & 7) == 0 and @as(u64, m_tot) * (ple_dim >> 3) <= 256) {
        const pkva = abi.Hix2Qwen4PleKvProjArgs{
            .x_va = ple_e_va,
            .key_w_va = pw.key_proj.va,
            .val_w_va = pw.value_proj.va,
            .key_out_va = rk.scratch.ple_key.va,
            .val_out_va = rk.scratch.ple_val.va,
            .m_tokens = m_tot,
            .key_rows = HCH,
            .val_rows = H,
            .k_cols = ple_dim,
        };
        const ple_grid_x: u32 = @min((HCH + H + 7) / 8, @as(u32, 128));
        try self.device.submitKernelEx(rk.q, rk.k.ple_kv_proj, .{ ple_grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pkva), null, q_pipe);
        if (graph_cap) |gc| {
            if (ple_async_active and !staged_to_vram and m_tot <= 32) {
                try gc.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2Qwen4PleKvProjArgs, "x_va"), .ple_e_va_u64);
            }
        }
    } else if (use_fused_gemm) {
        const segs = [_]abi.Hix2DenseGemmSeg{
            .{
                .x_va = ple_e_va,
                .w_va = pw.key_proj.va,
                .out_va = rk.scratch.ple_key.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = HCH,
                .ldx = ple_dim,
                .ldo = HCH,
                .out_f32 = 0,
            },
            .{
                .x_va = ple_e_va,
                .w_va = pw.value_proj.va,
                .out_va = rk.scratch.ple_val.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = H,
                .ldx = ple_dim,
                .ldo = H,
                .out_f32 = 0,
            },
        };
        _ = try submitDenseExSplitK(self, rk, m_tot, ple_dim, &segs, null, key_opts);
    } else {
        const need_gemv_patch = (graph_cap != null and ple_async_active and !staged_to_vram and m_tot <= 32);
        try submitDenseExWithMode(self, rk, ple_e_va, pw.key_proj.va, rk.scratch.ple_key.va, m_tot, HCH, ple_dim, !need_gemv_patch, key_opts);
        if (need_gemv_patch) {
            try graph_cap.?.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2DenseGemvArgs, "x_va"), .ple_e_va_u64);
        }
        try submitDenseExWithMode(self, rk, ple_e_va, pw.value_proj.va, rk.scratch.ple_val.va, m_tot, H, ple_dim, !need_gemv_patch, val_opts);
        if (need_gemv_patch) {
            try graph_cap.?.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2DenseGemvArgs, "x_va"), .ple_e_va_u64);
        }
    }

    const pga = abi.Hix2Qwen4PleGateArgs{
        .h_in_va = rk.scratch.s.va,
        .key_va = rk.scratch.ple_key.va,
        .value_va = rk.scratch.ple_val.va,
        .norm_key_w_va = pw.norm_key.va,
        .norm_query_w_va = pw.norm_query.va,
        .norm_conv_w_va = pw.norm_conv.va,
        .gated_out_va = rk.scratch.ple_gated.va,
        .conv_in_out_va = rk.scratch.ple_conv_in.va,
        .m_tokens = m_tot,
        .hidden_size = H,
        .hc_count = HC,
        .eps = mc.rms_norm_eps,
    };
    try self.device.submitKernelEx(rk.q, rk.k.ple_gate, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null, q_pipe);

    const conv_gx: u32 = (HCH + 255) / 256;
    const target_ctas: u32 = cu_count * 4;
    const target_gy: u32 = @max(@as(u32, 1), (target_ctas + conv_gx - 1) / conv_gx);
    const min_tokens_per_cta: u32 = 8;
    const conv_dil: u32 = @max(@as(u32, 1), mc.ngram_size);
    const state_len: u32 = (mc.ple_conv_kernel_size -| 1) * conv_dil;
    for (items, 0..) |it, bi| {
        const m_pad: u32 = @intCast(it.tokens.len);
        const m_i: u32 = verifyItemActiveLen(verify_opt, bi, m_pad);
        const max_gy: u32 = @max(@as(u32, 1), (m_i + min_tokens_per_cta - 1) / min_tokens_per_cta);
        const conv_gy: u32 = if (m_i > 16 and m_i > state_len and (!rk.k.is_metal or rk.k.ple_conv_update_state.symbol_ptr != 0)) @min(target_gy, max_gy) else 1;
        const row_off: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
        var ple_bank_vas: [8]u64 = @splat(0);
        if (rk.k.ple_conv_add_banked.symbol_ptr != 0 and items.len <= MAX_BANKED_VERIFY_BATCH and conv_gy == 1 and state_len <= 16) {
            if (resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .ple_conv, lw.ple_idx, &ple_bank_vas)) |vb| {
                const pca_b = abi.Hix2Qwen4PleConvAddBankedArgs{
                    .h_io_va = rk.scratch.s.va + row_off,
                    .gated_va = rk.scratch.ple_gated.va + row_off,
                    .conv_in_va = rk.scratch.ple_conv_in.va + row_off,
                    .conv_w_va = pw.conv1d.va,
                    .conv_state_bank_vas = ple_bank_vas,
                    .m_tokens = m_i,
                    .total_dim = HCH,
                    .kernel_size = mc.ple_conv_kernel_size,
                    .dilation = conv_dil,
                    .base_bank = vb.base_bank,
                    .num_banks = vb.num_banks,
                };
                try self.device.submitKernelEx(rk.q, rk.k.ple_conv_add_banked, .{ conv_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca_b), null, if (bi == 0) q_pipe else q_par);
                if (graph_cap) |gc| {
                    if (items.len == 1) {
                        try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4PleConvAddBankedArgs, "base_bank"), .base_bank_u32);
                    }
                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4PleConvAddBankedArgs, "m_tokens"), .tok_len_u32);
                }
                continue;
            }
        }
        const pca = abi.Hix2Qwen4PleConvAddArgs{
            .h_io_va = rk.scratch.s.va + row_off,
            .gated_va = rk.scratch.ple_gated.va + row_off,
            .conv_in_va = rk.scratch.ple_conv_in.va + row_off,
            .conv_w_va = pw.conv1d.va,
            .conv_state_io_va = rk.slots[it.sl.slot_idx].ple_conv_state[lw.ple_idx].va,
            .m_tokens = m_i,
            .total_dim = HCH,
            .kernel_size = mc.ple_conv_kernel_size,
            .dilation = conv_dil,
            .update_state = if (conv_gy > 1) 0 else 1,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.ple_conv_add, .{ conv_gx, conv_gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null, if (bi == 0) q_pipe else q_par);
        if (conv_gy > 1) {
            var pca_st = pca;
            pca_st.update_state = 1;
            try self.device.submitKernelEx(rk.q, rk.k.ple_conv_update_state, .{ conv_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca_st), null, q_pipe);
        }
    }
}

pub fn submitLayerGdn(
    self: anytype,
    rk: Qwen4RankView,
    layer_idx: usize,
    lw: *const types.LayerWeights,
    gw: *const types.LayerGdnWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    graph_cap: ?*aql_graph.AqlGraph,
    verify_opt: ?VerifyBatchOpts,
    early_q_quant_done: bool,
) !void {
    if (rk.k.is_metal and gw.qkv.isGgml()) return error.UnsupportedFormatOnMetal;
    if (rk.k.is_metal and self.w.mc.linear_value_head_dim != 128) return error.UnsupportedMetalQwen4GdnHeadDim;
    const mc = &self.w.mc;
    const sh = rk.w.sh;
    const H: u32 = mc.hidden_size;
    const h_k: u32 = sh.h_k_local;
    const h_v: u32 = sh.h_v_local;
    const c_gdn: u32 = sh.c_gdn_local;
    const vdim: u32 = sh.v_dim_local;
    const d_k: u32 = mc.linear_key_head_dim;
    const d_v: u32 = mc.linear_value_head_dim;
    const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d_k))));

    const z_matched = v5InputQuantMatches(gw.qkv, gw.z);
    const z_i8_va = if (z_matched) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
    const z_sc_va = if (z_matched) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;
    const z_sum_va = if (z_matched) rk.scratch.x_sum.va else rk.scratch.aux_x_sum_0.va;

    var qkv_x_stride: u32 = 0;
    var z_x_stride: u32 = 0;
    if (gw.qkv.isFitq()) {
        if (!early_q_quant_done) {
            try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, gw.qkv, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, H, q_pipe);
        }
        if (!z_matched) {
            try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, gw.z, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m_tot, H, H, if (early_q_quant_done) q_pipe else q_par);
        }
    } else if (gw.qkv.isGgml()) {
        try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_pipe);
        if (!z_matched) {
            try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
        }
    } else {
        if (!early_q_quant_done) {
            qkv_x_stride = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, gw.qkv, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, true, q_pipe);
        }
        if (!z_matched) {
            z_x_stride = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, gw.z, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, true, if (early_q_quant_done) q_pipe else q_par);
        } else {
            z_x_stride = qkv_x_stride;
        }
    }
    if (m_tot > 32 and h_v >= 32 and (H & 7) == 0) {
        const gdn_ab_segs = [_]abi.Hix2DenseGemmSeg{
            .{
                .x_va = rk.scratch.blk_in.va,
                .w_va = gw.in_proj_a.va,
                .out_va = rk.scratch.gdn_a.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = h_v,
                .ldx = H,
                .ldo = h_v,
                .out_f32 = 0,
            },
            .{
                .x_va = rk.scratch.blk_in.va,
                .w_va = gw.in_proj_b.va,
                .out_va = rk.scratch.gdn_b.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = h_v,
                .ldx = H,
                .ldo = h_v,
                .out_f32 = 0,
            },
        };
        _ = try submitDenseExSplitK(self, rk, m_tot, H, &gdn_ab_segs, null, q_par);
    } else if (rk.k.dense_gemv_pair != null and m_tot > 0 and m_tot <= 8 and (rk.k.is_metal or m_tot <= 32)) {
        const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
        const use_slc: u32 = if (arch_spec.useSlcForMatrix(spec, m_tot, 1, h_v, H, 256, m_tot > 1)) 1 else 0;
        const PairArgs = extern struct {
            x_va: u64,
            w_a_va: u64,
            w_b_va: u64,
            out_a_va: u64,
            out_b_va: u64,
            m_tokens: u32,
            n_a: u32,
            n_b: u32,
            k_cols: u32,
            use_slc: u32,
        };
        const pair_args = PairArgs{
            .x_va = rk.scratch.blk_in.va,
            .w_a_va = gw.in_proj_a.va,
            .w_b_va = gw.in_proj_b.va,
            .out_a_va = rk.scratch.gdn_a.va,
            .out_b_va = rk.scratch.gdn_b.va,
            .m_tokens = m_tot,
            .n_a = h_v,
            .n_b = h_v,
            .k_cols = H,
            .use_slc = use_slc,
        };
        if (rk.k.is_metal) {
            try self.device.submitKernelEx(rk.q, rk.k.dense_gemv_pair.?, .{ h_v + h_v, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pair_args), null, q_par);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.dense_gemv_pair.?, .{ (h_v + h_v + 1) / 2, m_tot, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&pair_args), null, q_par);
        }
    } else if (rk.k.dense_gemv_pair != null and !rk.k.is_metal and m_tot > 0 and m_tot <= 32) {
        const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
        const use_slc: u32 = if (arch_spec.useSlcForMatrix(spec, m_tot, 1, h_v, H, 256, m_tot > 1)) 1 else 0;
        const PairArgs = extern struct {
            x_va: u64,
            w_a_va: u64,
            w_b_va: u64,
            out_a_va: u64,
            out_b_va: u64,
            m_tokens: u32,
            n_a: u32,
            n_b: u32,
            k_cols: u32,
            use_slc: u32,
        };
        const pair_args = PairArgs{
            .x_va = rk.scratch.blk_in.va,
            .w_a_va = gw.in_proj_a.va,
            .w_b_va = gw.in_proj_b.va,
            .out_a_va = rk.scratch.gdn_a.va,
            .out_b_va = rk.scratch.gdn_b.va,
            .m_tokens = m_tot,
            .n_a = h_v,
            .n_b = h_v,
            .k_cols = H,
            .use_slc = use_slc,
        };
        try self.device.submitKernelEx(rk.q, rk.k.dense_gemv_pair.?, .{ (h_v + h_v + 1) / 2, m_tot, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&pair_args), null, q_par);
    } else {
        try submitDenseEx(self, rk, rk.scratch.blk_in.va, gw.in_proj_a.va, rk.scratch.gdn_a.va, m_tot, h_v, H, q_par);
        try submitDenseEx(self, rk, rk.scratch.blk_in.va, gw.in_proj_b.va, rk.scratch.gdn_b.va, m_tot, h_v, H, q_par);
    }

    const lora_active = self.solospec_draft_active and self.solospec != null;
    const ss_opt: ?*const @import("solospec.zig").SoloSpecRuntime = if (lora_active) &(self.solospec.?) else null;
    const lora_qkv = if (ss_opt) |ss| ss.layerHasLoraProj(layer_idx, .in_proj_qkv) else false;
    const lora_out = if (ss_opt) |ss| ss.layerHasLoraProj(layer_idx, .out_proj) else false;

    const cu_count: u32 = prefill_heuristics.cuCount(self.device, @intCast(rk.dev_idx));
    const qkv_sk = v5DenseUsesSplitK(self.device, rk.dev_idx, gw.qkv, m_tot);
    const z_sk = v5DenseUsesSplitK(self.device, rk.dev_idx, gw.z, m_tot);
    const can_fuse_qkv_conv = !rk.k.is_metal and
        !qkv_sk and
        !lora_qkv and
        !gw.qkv.isV6() and
        !gw.qkv.isV7() and
        !gw.qkv.isGgml() and
        !gw.qkv.isFitq() and
        (gw.qkv.desc0.rot_out <= 1) and
        (gw.qkv.desc0.r_total == c_gdn) and
        (mc.linear_conv_kernel_dim == 4) and
        (verify_opt == null or verify_opt.?.num_banks == 0 or m_tot <= 4) and
        canUseV5CtaSk4(self.device, rk.dev_idx, m_tot, gw.qkv.desc0.r_total, gw.qkv.desc0.k_cols) and
        (items.len == 1 or (items.len <= 4 and blk: {
            for (items) |it| {
                if (it.tokens.len != 1) break :blk false;
            }
            break :blk true;
        }));
    var any_conv2d_item = false;
    var any_chunk_wy_item = false;
    var total_chunks_upper: u32 = 0;
    for (items) |it| {
        const m_b: u32 = @intCast(it.tokens.len);
        if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
            any_conv2d_item = true;
            total_chunks_upper += (m_b + 15) / 16;
            if (prefill_heuristics.useGdnChunkWy(cu_count, h_v, m_b)) {
                any_chunk_wy_item = true;
            }
        }
    }
    const use_conv2d = (!rk.k.is_metal or (rk.k.gdn_conv_silu_2d.symbol_ptr != 0 and rk.k.gdn_conv_state_commit.symbol_ptr != 0)) and
        !can_fuse_qkv_conv and
        any_conv2d_item and
        (mc.linear_conv_kernel_dim == 4) and
        (rk.scratch.qsa_q_gate.size >= @as(u64, m_tot) * c_gdn * 2);
    const qkv_proj_va: u64 = if (use_conv2d) rk.scratch.qsa_q_gate.va else rk.scratch.gdn_qkv.va;

    if (can_fuse_qkv_conv) {
        var conv_bank_vas: [8]u64 = @splat(0);
        const conv_vb = if (items.len == 1 and m_tot <= 4)
            resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, 0, 1, .gdn_conv, lw.sub_idx, &conv_bank_vas)
        else
            null;
        var conv_vas: [4]u64 = @splat(0);
        var batched_slots: u32 = 0;
        if (conv_vb) |vb| {
            batched_slots = 2;
            for (0..m_tot) |ti| {
                const bi_dst = (@as(usize, vb.base_bank) + ti) % @as(usize, vb.num_banks);
                conv_vas[ti] = conv_bank_vas[bi_dst];
            }
        } else if (items.len > 1) {
            batched_slots = 1;
            for (items, 0..) |it, bi| {
                conv_vas[bi] = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va;
            }
        } else {
            conv_vas[0] = rk.slots[items[0].sl.slot_idx].gdn_conv_state[lw.sub_idx].va;
        }
        const qkv_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
        const qkv_bpw_x16: u32 = arch_spec.hi2V6BpwX16(gw.qkv.v6_desc0.n_words);
        const qkv_conv_args = abi.Hix2V5GemvA8ConvSiluArgs{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .desc_va = gw.qkv.descs.va,
            .out_va = rk.scratch.gdn_qkv.va,
            .conv_w_va = gw.conv1d.va,
            .conv_state_vas = conv_vas,
            .m_tokens = m_tot,
            .out_stride = c_gdn,
            .kernel_size = mc.linear_conv_kernel_dim,
            .update_state = 1,
            .use_slc = if (arch_spec.useSlcForMatrix(qkv_spec, m_tot, 4, gw.qkv.desc0.r_total, gw.qkv.desc0.k_cols, qkv_bpw_x16, m_tot > 1)) 1 else 0,
            .batched_slots = batched_slots,
        };
        const use_m8_conv = (m_tot > 4 and conv_vb == null and items.len == 1);
        const conv_kern = if (use_m8_conv) rk.k.v5_gemv_a8_cta_sk4_conv_silu_m8 else rk.k.v5_gemv_a8_cta_sk4_conv_silu;
        const g_r_qkv = (gw.qkv.desc0.r_total + 63) / 64;
        var z_fused = false;
        if (z_sk) {
            z_fused = try submitFitqDenseMatmulUnrot(self, rk, z_i8_va, z_sc_va, z_sum_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
            try self.device.submitKernelEx(rk.q, conv_kern, .{ g_r_qkv, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_conv_args), null, q_par);
            if (conv_vb) |vb| if (graph_cap) |gc| try gc.recordBankVaPatch(@offsetOf(abi.Hix2V5GemvA8ConvSiluArgs, "conv_state_vas"), @intCast(m_tot), vb.num_banks, conv_bank_vas);
        } else {
            try self.device.submitKernelEx(rk.q, conv_kern, .{ g_r_qkv, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_conv_args), null, q_pipe);
            if (conv_vb) |vb| if (graph_cap) |gc| try gc.recordBankVaPatch(@offsetOf(abi.Hix2V5GemvA8ConvSiluArgs, "conv_state_vas"), @intCast(m_tot), vb.num_banks, conv_bank_vas);
            z_fused = try submitFitqDenseMatmulUnrot(self, rk, z_i8_va, z_sc_va, z_sum_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
        }
        if (!z_fused and gw.z.desc0.rot_out > 1) {
            try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
        }
        if (ss_opt) |ss| {
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_a, rk.scratch.blk_in.va, H, rk.scratch.gdn_a.va, h_v, m_tot, self.device, q_pipe);
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_b, rk.scratch.blk_in.va, H, rk.scratch.gdn_b.va, h_v, m_tot, self.device, q_pipe);
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_z, rk.scratch.blk_in.va, H, rk.scratch.gdn_z.va, vdim, m_tot, self.device, q_pipe);
        }
    } else {
        const gdn_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tot, &.{
            .{ .x_i8_va = rk.scratch.x_i8.va, .x_sc_va = rk.scratch.x_sc.va, .x_sum_va = rk.scratch.x_sum.va, .vh = gw.qkv, .out_va = qkv_proj_va, .out_stride = c_gdn, .x_stride = qkv_x_stride, .apply_unrot = gw.qkv.isFitq() },
            .{ .x_i8_va = z_i8_va, .x_sc_va = z_sc_va, .x_sum_va = z_sum_va, .vh = gw.z, .out_va = rk.scratch.gdn_z.va, .out_stride = vdim, .x_stride = z_x_stride, .apply_unrot = true },
        }, q_pipe);

        const qkv_rot = gw.qkv.desc0.rot_out > 1 and !gdn_fused[0];
        const z_rot = gw.z.desc0.rot_out > 1 and !gdn_fused[1];
        if (qkv_rot) {
            try submitGdnQkvUnrot(self, rk, gw.*, qkv_proj_va, m_tot, q_pipe);
            if (z_rot) try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
        } else if (z_rot) {
            try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
        }
        if (ss_opt) |ss| {
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_a, rk.scratch.blk_in.va, H, rk.scratch.gdn_a.va, h_v, m_tot, self.device, q_pipe);
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_b, rk.scratch.blk_in.va, H, rk.scratch.gdn_b.va, h_v, m_tot, self.device, q_pipe);
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_qkv, rk.scratch.blk_in.va, H, qkv_proj_va, c_gdn, m_tot, self.device, q_pipe);
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .in_proj_z, rk.scratch.blk_in.va, H, rk.scratch.gdn_z.va, vdim, m_tot, self.device, q_pipe);
        }
        const gca0_opts = if (!qkv_rot and z_rot and !lora_active) q_par else q_pipe;
        if (use_conv2d) {
            const conv_gx: u32 = @max(@as(u32, 1), (c_gdn + 511) / 512);
            for (items, 0..) |it, bi| {
                const m_b: u32 = @intCast(it.tokens.len);
                const chunk_t: u32 = prefill_heuristics.computeGdnConvChunkT(cu_count, c_gdn, m_b);
                const conv_gy: u32 = (m_b + chunk_t - 1) / chunk_t;
                const off_bytes: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2;
                const gca2d = abi.Hix2Qwen4GdnConvSilu2dArgs{
                    .src_va = qkv_proj_va + off_bytes,
                    .dst_va = rk.scratch.gdn_qkv.va + off_bytes,
                    .conv_w_va = gw.conv1d.va,
                    .conv_state_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                    .m_tokens = m_b,
                    .channels = c_gdn,
                    .kernel_size = mc.linear_conv_kernel_dim,
                    .chunk_t = chunk_t,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu_2d, .{ conv_gx, conv_gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca2d), null, if (bi == 0) gca0_opts else q_par);
            }
        } else {
            var conv_bank_ok = (rk.k.gdn_conv_silu_banked.symbol_ptr != 0 and items.len <= MAX_BANKED_VERIFY_BATCH);
            if (conv_bank_ok) {
                var probe_vas: [8]u64 = @splat(0);
                conv_bank_ok = resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, 0, items.len, .gdn_conv, lw.sub_idx, &probe_vas) != null;
            }
            if (conv_bank_ok) {
                for (items, 0..) |it, bi| {
                    var gca_bank_vas: [8]u64 = @splat(0);
                    const vb = resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .gdn_conv, lw.sub_idx, &gca_bank_vas).?;
                    const m_i: u32 = verifyItemActiveLen(verify_opt, bi, @intCast(it.tokens.len));
                    const gca_b = abi.Hix2Qwen4GdnConvSiluBankedArgs{
                        .qkv_io_va = rk.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_bank_vas = gca_bank_vas,
                        .m_tokens = m_i,
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .base_bank = vb.base_bank,
                        .num_banks = vb.num_banks,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu_banked, .{ (c_gdn + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca_b), null, if (bi == 0) gca0_opts else q_par);
                    if (graph_cap) |gc| {
                        if (items.len == 1) {
                            try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnConvSiluBankedArgs, "base_bank"), .base_bank_u32);
                        }
                        if (verify_opt != null) {
                            try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4GdnConvSiluBankedArgs, "m_tokens"), .tok_len_u32);
                        }
                    }
                }
            } else if (rk.k.is_metal and verify_opt == null and items.len >= 2 and mc.linear_conv_kernel_dim == 4 and rk.k.gdn_conv_silu_batch.symbol_ptr != 0) {
                const MetalGdnConvSiluBatchArgs = extern struct {
                    qkv_io_va: u64,
                    conv_w_va: u64,
                    conv_state_vas: [4]u64,
                    tok_offs: [4]u32,
                    m_tokens: [4]u32,
                    batch_count: u32,
                    channels: u32,
                    kernel_size: u32,
                    update_state: u32,
                };
                var b0: usize = 0;
                while (b0 < items.len) : (b0 += 4) {
                    const b1 = @min(b0 + 4, items.len);
                    const bc: u32 = @intCast(b1 - b0);
                    var gcb = MetalGdnConvSiluBatchArgs{
                        .qkv_io_va = rk.scratch.gdn_qkv.va,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_vas = @splat(0),
                        .tok_offs = @splat(0),
                        .m_tokens = @splat(0),
                        .batch_count = bc,
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .update_state = 1,
                    };
                    for (items[b0..b1], 0..) |it, j| {
                        gcb.conv_state_vas[j] = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va;
                        gcb.tok_offs[j] = @intCast(self.batch_tok_offs[b0 + j]);
                        gcb.m_tokens[j] = @intCast(it.tokens.len);
                    }
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu_batch, .{ (c_gdn + 255) / 256, bc, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gcb), null, if (b0 == 0) gca0_opts else q_par);
                }
            } else {
                for (items, 0..) |it, bi| {
                    const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                        .qkv_io_va = rk.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                        .m_tokens = @intCast(it.tokens.len),
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .update_state = 1,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu, .{ (c_gdn + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null, if (bi == 0) gca0_opts else q_par);
                }
            }
        }
    }

    if (rk.k.is_metal) {
        if (mc.linear_conv_kernel_dim != 4) return error.UnsupportedMetalQwen4GdnConv;
        if (use_conv2d) {
            var commit_first = true;
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &commit_first);
        }
        const can_metal_gdn_hi2v7 = (rk.k.gdn_rec_reg.symbol_ptr != 0) and
            (rk.k.gdn_norm_gate_fwht.symbol_ptr != 0) and
            (d_v == 128 and h_v > 0 and h_v <= 32) and
            (rk.scratch.gdn_y_raw.size >= @as(usize, m_tot) * @as(usize, vdim) * 4) and
            gw.out.isV7() and gw.out.v7_mat0 != null and
            gw.out.v7_mat0.?.rot_in == 128 and
            gw.out.v7_mat0.?.k_out == 0;
        const can_metal_gdn_fitq2 = (rk.k.gdn_rec_reg.symbol_ptr != 0) and
            (rk.k.gdn_norm_gate_fwht.symbol_ptr != 0) and
            (d_v == 128 and h_v > 0 and h_v <= 32) and
            (rk.scratch.gdn_y_raw.size >= @as(usize, m_tot) * @as(usize, vdim) * 4) and
            (rk.scratch.x_i8.size >= @as(usize, m_tot) * @as(usize, vdim)) and
            (rk.scratch.x_sc.size >= @as(usize, m_tot) * @as(usize, h_v) * 4) and
            (rk.scratch.x_sum.size >= @as(usize, m_tot) * @as(usize, h_v) * 4) and
            gw.out.isFitq2() and
            gw.out.fitq_desc0.rot_in == 128;
        const can_metal_gdn_fwht = can_metal_gdn_hi2v7 or can_metal_gdn_fitq2;
        if (can_metal_gdn_fitq2 and verify_opt == null and items.len == 1 and m_tot == 1 and rk.k.gdn_rec_norm_gate_fwht.symbol_ptr != 0) {
            const MetalGdnRecNormFwhtM1Args = extern struct {
                qkv_va: u64,
                a_va: u64,
                b_va: u64,
                a_log_va: u64,
                dt_bias_va: u64,
                state_read_va: u64,
                state_write_va: u64,
                z_va: u64,
                norm_w_va: u64,
                fitq_sign_in_va: u64,
                out_i8_va: u64,
                out_sc_va: u64,
                out_sum_va: u64,
                num_k_heads: u32,
                num_v_heads: u32,
                output_gate_silu: u32,
                eps: f32,
                q_scale: f32,
                pad: [3]u32 = .{ 0, 0, 0 },
            };
            const st_va = rk.slots[items[0].sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
            const fa = MetalGdnRecNormFwhtM1Args{
                .qkv_va = rk.scratch.gdn_qkv.va,
                .a_va = rk.scratch.gdn_a.va,
                .b_va = rk.scratch.gdn_b.va,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .state_read_va = st_va,
                .state_write_va = st_va,
                .z_va = rk.scratch.gdn_z.va,
                .norm_w_va = gw.norm.va,
                .fitq_sign_in_va = gw.out.fitq_desc0.sign_in_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .out_sum_va = rk.scratch.x_sum.va,
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .output_gate_silu = @intFromBool(@backingInt(mc.output_gate_type) == abi.HIX2_QWEN4_OUTPUT_GATE_SILU),
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
            };
            try self.device.submitKernelEx(rk.q, rk.k.gdn_rec_norm_gate_fwht, .{ h_v, 1, 1 }, .{ 512, 1, 1 }, 0, std.mem.asBytes(&fa), null, q_pipe);
            try submitV5DenseMatmulGroup(self, rk, m_tot, &.{.{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_sum_va = rk.scratch.x_sum.va,
                .x_raw_va = 0,
                .vh = gw.out,
                .out_va = rk.scratch.sub_out.va,
                .out_stride = H,
                .out_f32 = false,
                .apply_unrot = true,
            }}, q_pipe);
            return;
        }
        var all_small_for_rec_batch = (verify_opt == null and items.len >= 2 and
            rk.k.gdn_recurrence_batched.symbol_ptr != 0 and
            d_v == 128 and
            rk.scratch.gdn_y_raw.size >= @as(usize, m_tot) * @as(usize, vdim) * 4);
        if (all_small_for_rec_batch) {
            for (items) |it| {
                if (it.tokens.len >= 64) {
                    all_small_for_rec_batch = false;
                    break;
                }
            }
        }
        if (all_small_for_rec_batch) {
            var b0: usize = 0;
            while (b0 < items.len) : (b0 += abi.HIX2_QWEN4_GDN_MAX_BATCH) {
                const b1 = @min(b0 + abi.HIX2_QWEN4_GDN_MAX_BATCH, items.len);
                const bc: u32 = @intCast(b1 - b0);
                var grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va,
                    .a_va = rk.scratch.gdn_a.va,
                    .b_va = rk.scratch.gdn_b.va,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va,
                    .state_io_vas = @splat(0),
                    .tok_offs = @splat(0),
                    .m_tokens = @splat(0),
                    .batch_count = bc,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = 1,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = 0,
                };
                for (items[b0..b1], 0..) |it, j| {
                    grba.state_io_vas[j] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
                    grba.tok_offs[j] = @intCast(self.batch_tok_offs[b0 + j]);
                    grba.m_tokens[j] = @intCast(it.tokens.len);
                }
                try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence_batched, .{ h_v, 16, bc }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null, if (b0 == 0) q_pipe else q_par);
            }
            if (!can_metal_gdn_fwht) {
                for (items, 0..) |it, bi| {
                    const toff: u64 = self.batch_tok_offs[bi];
                    const m_i: u32 = @intCast(it.tokens.len);
                    const gna = abi.Hix2Qwen4GdnNormGateArgs{
                        .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                        .z_va = rk.scratch.gdn_z.va + toff * @as(u64, vdim) * 2,
                        .norm_w_va = gw.norm.va,
                        .out_va = rk.scratch.gdn_out.va + toff * @as(u64, vdim) * 2,
                        .m_tokens = m_i,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .output_gate_type = @backingInt(mc.output_gate_type),
                        .eps = mc.rms_norm_eps,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate, .{ m_i, h_v, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
                }
            }
        } else for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const m_i: u32 = @intCast(it.tokens.len);
            const use_rec_reg = (rk.k.gdn_rec_reg.symbol_ptr != 0) and
                (d_v == 128) and
                (rk.scratch.gdn_y_raw.size >= @as(usize, m_i) * @as(usize, vdim) * 4);
            const use_chunk_nax = (m_i >= 64) and (d_k == 128 and d_v == 128) and
                (rk.k.gdn_chunk_prep_32.symbol_ptr != 0 and rk.k.gdn_chunk_scan_32.symbol_ptr != 0) and
                (rk.scratch.gdn_y_raw.size >= @as(usize, m_i) * @as(usize, vdim) * 4);
            var ran_chunk_nax = false;
            if (use_chunk_nax) {
                const n_chunks: u32 = (m_i + 31) / 32;
                if (carveGdnChunkScratch(rk, m_i, vdim, h_v, @max(@as(u32, 1), n_chunks))) |cs| {
                    const y_off_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4;
                    const cpa = abi.Hix2Qwen4GdnChunkPrepArgs{
                        .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                        .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                        .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                        .a_log_va = gw.a_log.va,
                        .dt_bias_va = gw.dt_bias.va,
                        .w_out_va = cs.w_va,
                        .uv_out_va = cs.uv_va,
                        .kend_out_va = cs.kend_va,
                        .qeff_out_va = cs.qeff_va,
                        .ointra_out_va = cs.ointra_va,
                        .decay_out_va = cs.decay_va,
                        .m_tokens = m_i,
                        .num_k_heads = h_k,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .eps = mc.rms_norm_eps,
                        .q_scale = q_scale_gdn,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_chunk_prep_32, .{ h_v, n_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cpa), null, q_pipe);
                    const csa = abi.Hix2Qwen4GdnChunkScanArgs{
                        .w_va = cs.w_va,
                        .uv_va = cs.uv_va,
                        .kend_va = cs.kend_va,
                        .qeff_va = cs.qeff_va,
                        .ointra_va = cs.ointra_va,
                        .decay_va = cs.decay_va,
                        .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                        .y_raw_va = y_off_va,
                        .m_tokens = m_i,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .update_state = 1,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_chunk_scan_32, .{ h_v, 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&csa), null, q_pipe);
                    ran_chunk_nax = true;
                }
            }
            if (ran_chunk_nax or use_rec_reg) {
                const y_off_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4;
                if (!ran_chunk_nax) {
                    var rec_bank_vas: [8]u64 = @splat(0);
                    const metal_rec_vb = if (rk.k.gdn_recurrence_banked.symbol_ptr != 0 and items.len <= MAX_BANKED_VERIFY_BATCH)
                        resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .gdn_rec, lw.sub_idx, &rec_bank_vas)
                    else
                        null;
                    if (metal_rec_vb) |vb| {
                        const active_m: u32 = verifyItemActiveLen(verify_opt, bi, m_i);
                        const gra_b = abi.Hix2Qwen4GdnRecurrenceBankedArgs{
                            .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                            .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                            .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                            .a_log_va = gw.a_log.va,
                            .dt_bias_va = gw.dt_bias.va,
                            .y_raw_va = y_off_va,
                            .state_bank_vas = rec_bank_vas,
                            .m_tokens = active_m,
                            .base_bank = vb.base_bank,
                            .num_banks = vb.num_banks,
                            .num_k_heads = h_k,
                            .num_v_heads = h_v,
                            .head_dim = d_v,
                            .eps = mc.rms_norm_eps,
                            .q_scale = q_scale_gdn,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence_banked, .{ h_v, 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_b), null, if (bi == 0) q_pipe else q_par);
                        if (graph_cap) |gc| {
                            if (items.len == 1) {
                                try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs, "base_bank"), .base_bank_u32);
                            }
                            if (verify_opt != null) {
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs, "m_tokens"), .tok_len_u32);
                            }
                        }
                    } else {
                        const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                            .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                            .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                            .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                            .a_log_va = gw.a_log.va,
                            .dt_bias_va = gw.dt_bias.va,
                            .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                            .y_raw_va = y_off_va,
                            .m_tokens = m_i,
                            .num_k_heads = h_k,
                            .num_v_heads = h_v,
                            .head_dim = d_v,
                            .update_state = 1,
                            .eps = mc.rms_norm_eps,
                            .q_scale = q_scale_gdn,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.gdn_rec_reg, .{ h_v, 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, if (bi == 0) q_pipe else q_par);
                    }
                }
                if (!can_metal_gdn_fwht) {
                    const gna = abi.Hix2Qwen4GdnNormGateArgs{
                        .y_raw_va = y_off_va,
                        .z_va = rk.scratch.gdn_z.va + toff * @as(u64, vdim) * 2,
                        .norm_w_va = gw.norm.va,
                        .out_va = rk.scratch.gdn_out.va + toff * @as(u64, vdim) * 2,
                        .m_tokens = m_i,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .output_gate_type = @backingInt(mc.output_gate_type),
                        .eps = mc.rms_norm_eps,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate, .{ m_i, h_v, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
                }
            } else {
                const gsa = abi.Hix2Qwen4GdnStepArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .z_va = rk.scratch.gdn_z.va + toff * @as(u64, vdim) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .norm_w_va = gw.norm.va,
                    .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                    .out_va = rk.scratch.gdn_out.va + toff * @as(u64, vdim) * 2,
                    .m_tokens = m_i,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = 1,
                    .output_gate_type = @backingInt(mc.output_gate_type),
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_step, .{ h_v, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gsa), null, if (bi == 0) q_pipe else q_par);
            }
        }
        if (can_metal_gdn_fwht) {
            const gnfa = abi.Hix2Qwen4GdnNormGateFwhtArgs{
                .y_raw_va = rk.scratch.gdn_y_raw.va,
                .z_va = rk.scratch.gdn_z.va,
                .norm_w_va = gw.norm.va,
                .inv_col_scale_va = if (can_metal_gdn_hi2v7) gw.out.v7_mat0.?.inv_col_scale_va else 0,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .m_tokens = m_tot,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .output_gate_type = @backingInt(mc.output_gate_type),
                .col_off = 0,
                .seed = if (can_metal_gdn_hi2v7) gw.out.v7_mat0.?.col_seed else 0,
                .eps = mc.rms_norm_eps,
                .pad = 0,
                .fitq_sign_in_va = if (can_metal_gdn_fitq2) gw.out.fitq_desc0.sign_in_va else 0,
                .out_sum_va = if (can_metal_gdn_fitq2) rk.scratch.x_sum.va else 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate_fwht, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gnfa), null, q_pipe);
            try submitV5DenseMatmulGroup(self, rk, m_tot, &.{.{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_sum_va = if (can_metal_gdn_fitq2) rk.scratch.x_sum.va else 0,
                .x_raw_va = 0,
                .vh = gw.out,
                .out_va = rk.scratch.sub_out.va,
                .out_stride = H,
                .out_f32 = false,
                .apply_unrot = true,
            }}, q_pipe);
            return;
        }
        try submitV5Dense(self, rk, rk.scratch.gdn_out.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false);
        return;
    }

    const gdn_nt_state = util.env.getGdnNtStateEnabled();
    const gdn_update_flags: u32 = abi.HIX2_QWEN4_GDN_UPDATE_BIT |
        (if (gdn_nt_state) abi.HIX2_QWEN4_GDN_NT_STATE_BIT else 0);
    const gdn_pad_flag: u32 = if (gdn_nt_state) 1 else 0;
    const is_fitq2_gdn = gw.out.isFitq2();
    const can_fwht_out = canUseGdnFwhtOut(gw.out, lora_out, vdim, d_v);
    if (can_fwht_out and items.len <= abi.HIX2_QWEN4_GDN_MAX_BATCH and m_tot <= 8 and h_v <= 32) {
        var fwht_bank_ok = (items.len <= MAX_BANKED_VERIFY_BATCH);
        if (fwht_bank_ok) {
            var probe_vas: [8]u64 = @splat(0);
            fwht_bank_ok = resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, 0, items.len, .gdn_rec, lw.sub_idx, &probe_vas) != null;
        }
        if (fwht_bank_ok) {
            for (items, 0..) |it, bi| {
                var rec_bank_vas: [8]u64 = @splat(0);
                const vb = resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .gdn_rec, lw.sub_idx, &rec_bank_vas).?;
                const toff: u64 = self.batch_tok_offs[bi];
                const pad_m: u32 = @intCast(it.tokens.len);
                const m_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_m);
                const rfwa_b = abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .z_va = rk.scratch.gdn_z.va + toff * @as(u64, vdim) * 2,
                    .norm_w_va = gw.norm.va,
                    .inv_col_scale_va = if (is_fitq2_gdn) 0 else gw.out.desc0.inv_col_scale_va,
                    .out_i8_va = rk.scratch.x_i8.va + toff * @as(u64, vdim),
                    .out_sc_va = rk.scratch.x_sc.va + toff * (if (is_fitq2_gdn) @as(u64, h_v) else 1) * 4,
                    .arrive_ctr_va = rk.scratch.gdn_arrive_ctr.va + @as(u64, bi) * 4,
                    .state_bank_vas = rec_bank_vas,
                    .m_tokens = m_i,
                    .base_bank = vb.base_bank,
                    .num_banks = vb.num_banks,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .output_gate_type = @backingInt(mc.output_gate_type),
                    .col_off = if (is_fitq2_gdn) 0 else gw.out.desc0.col_off,
                    .seed = if (is_fitq2_gdn) 0 else if (gw.out.isV6()) gw.out.v6_desc0.col_seed else if (gw.out.isV7()) gw.out.v7_desc0.col_seed else abi.HIX2_SEED_COL,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = if (verify_opt != null) pad_m else gdn_pad_flag,
                    .fitq_sign_in_va = if (is_fitq2_gdn) gw.out.fitq_desc0.sign_in_va else 0,
                    .out_sum_va = if (is_fitq2_gdn) (rk.scratch.x_sum.va + toff * @as(u64, h_v) * 4) else 0,
                };
                try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_rec_norm_gate_fwht_banked_nt else rk.k.gdn_rec_norm_gate_fwht_banked, .{ h_v, 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rfwa_b), null, if (bi == 0) q_pipe else q_par);
                if (graph_cap) |gc| {
                    if (items.len == 1) {
                        try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs, "base_bank"), .base_bank_u32);
                    }
                    if (verify_opt != null) {
                        try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs, "m_tokens"), .tok_len_u32);
                    }
                }
            }
            const gdn_out_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tot, &.{.{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .x_sum_va = if (is_fitq2_gdn) rk.scratch.x_sum.va else 0,
                .vh = gw.out,
                .out_va = rk.scratch.sub_out.va,
                .out_stride = H,
                .out_f32 = false,
                .apply_unrot = true,
            }}, q_pipe);
            if (!gdn_out_fused[0]) try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
            return;
        }
        var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
        var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
        var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
        for (items, 0..) |it, bi| {
            state_vas[bi] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
            tok_offs[bi] = self.batch_tok_offs[bi];
            m_toks[bi] = @intCast(it.tokens.len);
        }
        const rfwa = abi.Hix2Qwen4GdnRecNormGateFwhtArgs{
            .qkv_va = rk.scratch.gdn_qkv.va,
            .a_va = rk.scratch.gdn_a.va,
            .b_va = rk.scratch.gdn_b.va,
            .a_log_va = gw.a_log.va,
            .dt_bias_va = gw.dt_bias.va,
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .inv_col_scale_va = if (is_fitq2_gdn) 0 else gw.out.desc0.inv_col_scale_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .arrive_ctr_va = rk.scratch.gdn_arrive_ctr.va,
            .state_io_vas = state_vas,
            .tok_offs = tok_offs,
            .m_tokens = m_toks,
            .batch_count = @intCast(items.len),
            .num_k_heads = h_k,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .update_state = gdn_update_flags,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .col_off = if (is_fitq2_gdn) 0 else gw.out.desc0.col_off,
            .seed = if (is_fitq2_gdn) 0 else if (gw.out.isV6()) gw.out.v6_desc0.col_seed else if (gw.out.isV7()) gw.out.v7_desc0.col_seed else abi.HIX2_SEED_COL,
            .eps = mc.rms_norm_eps,
            .q_scale = q_scale_gdn,
            .fitq_sign_in_va = if (is_fitq2_gdn) gw.out.fitq_desc0.sign_in_va else 0,
            .out_sum_va = if (is_fitq2_gdn) rk.scratch.x_sum.va else 0,
        };
        try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_rec_norm_gate_fwht_nt else rk.k.gdn_rec_norm_gate_fwht, .{ h_v, 4, @intCast(items.len) }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rfwa), null, q_pipe);
        const gdn_out_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tot, &.{.{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .x_sum_va = if (is_fitq2_gdn) rk.scratch.x_sum.va else 0,
            .vh = gw.out,
            .out_va = rk.scratch.sub_out.va,
            .out_stride = H,
            .out_f32 = false,
            .apply_unrot = true,
        }}, q_pipe);
        if (!gdn_out_fused[0]) try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
        return;
    }

    const chunk_scratch_opt: ?GdnChunkScratch = if (any_chunk_wy_item and d_k == 128 and d_v == 128)
        carveGdnChunkScratch(rk, m_tot, vdim, h_v, @max(@as(u32, 1), total_chunks_upper))
    else
        null;

    if (chunk_scratch_opt) |cs| {
        var phase1_first = true;
        if (use_conv2d) {
            // Commit conv state from qsa_q_gate before gdn_chunk_prep reuses qsa_q_gate.
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
            phase1_first = true;
        }
        var chunk_off: u32 = 0;

        for (items, 0..) |it, bi| {
            const m_b: u32 = @intCast(it.tokens.len);
            if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
                const bt = prefill_heuristics.chooseGdnChunkBt(cu_count, h_v, m_b);
                const n_chunks = (m_b + bt - 1) / bt;
                const toff: u64 = self.batch_tok_offs[bi];
                const elem_off: u64 = toff * @as(u64, vdim) * 4;
                const decay_off: u64 = @as(u64, chunk_off) * @as(u64, h_v) * 4;
                const cpa = abi.Hix2Qwen4GdnChunkPrepArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .w_out_va = cs.w_va + elem_off,
                    .uv_out_va = cs.uv_va + elem_off,
                    .kend_out_va = cs.kend_va + elem_off,
                    .qeff_out_va = cs.qeff_va + elem_off,
                    .ointra_out_va = cs.ointra_va + elem_off,
                    .decay_out_va = cs.decay_va + decay_off,
                    .m_tokens = m_b,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                const prep_k = if (bt == 32) rk.k.gdn_chunk_prep_32 else rk.k.gdn_chunk_prep_16;
                try self.device.submitKernelEx(rk.q, prep_k, .{ h_v, n_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cpa), null, if (phase1_first) q_pipe else q_par);
                phase1_first = false;
                chunk_off += n_chunks;
            }
        }

        var small_pos: usize = 0;
        while (small_pos < items.len) {
            var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
            var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            var b_cnt: usize = 0;
            while (small_pos < items.len and b_cnt < abi.HIX2_QWEN4_GDN_MAX_BATCH) : (small_pos += 1) {
                const it = items[small_pos];
                const m_b: u32 = @intCast(it.tokens.len);
                if (m_b < prefill_heuristics.gdn_chunk_min_tokens) {
                    state_vas[b_cnt] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
                    tok_offs[b_cnt] = self.batch_tok_offs[small_pos];
                    m_toks[b_cnt] = m_b;
                    b_cnt += 1;
                }
            }
            if (b_cnt == 0) break;
            const grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
                .qkv_va = rk.scratch.gdn_qkv.va,
                .a_va = rk.scratch.gdn_a.va,
                .b_va = rk.scratch.gdn_b.va,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .y_raw_va = rk.scratch.gdn_y_raw.va,
                .state_io_vas = state_vas,
                .tok_offs = tok_offs,
                .m_tokens = m_toks,
                .batch_count = @intCast(b_cnt),
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .update_state = gdn_update_flags,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
                .pad = gdn_pad_flag,
            };
            const rec_b_y: u32 = if (cu_count > 0 and (h_v * @as(u32, @intCast(b_cnt)) * 12) % cu_count == 0 and (h_v * @as(u32, @intCast(b_cnt)) * 8) % cu_count != 0) 12 else 8;
            try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_batched_nt else rk.k.gdn_recurrence_batched, .{ h_v, rec_b_y, @intCast(b_cnt) }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null, if (phase1_first) q_pipe else q_par);
            phase1_first = false;
        }

        var scan_first = true;
        var scan_chunk_off: u32 = 0;
        for (items, 0..) |it, bi| {
            const m_b: u32 = @intCast(it.tokens.len);
            if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
                const bt = prefill_heuristics.chooseGdnChunkBt(cu_count, h_v, m_b);
                const n_chunks = (m_b + bt - 1) / bt;
                const toff: u64 = self.batch_tok_offs[bi];
                const elem_off: u64 = toff * @as(u64, vdim) * 4;
                const decay_off: u64 = @as(u64, scan_chunk_off) * @as(u64, h_v) * 4;
                const csa = abi.Hix2Qwen4GdnChunkScanArgs{
                    .w_va = cs.w_va + elem_off,
                    .uv_va = cs.uv_va + elem_off,
                    .kend_va = cs.kend_va + elem_off,
                    .qeff_va = cs.qeff_va + elem_off,
                    .ointra_va = cs.ointra_va + elem_off,
                    .decay_va = cs.decay_va + decay_off,
                    .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + elem_off,
                    .m_tokens = m_b,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = gdn_update_flags,
                };
                const scan_k = if (bt == 32)
                    (if (gdn_nt_state) rk.k.gdn_chunk_scan_32_nt else rk.k.gdn_chunk_scan_32)
                else
                    (if (gdn_nt_state) rk.k.gdn_chunk_scan_16_nt else rk.k.gdn_chunk_scan_16);
                const scan_y: u32 = if (cu_count > 0 and (h_v * 12) % cu_count == 0 and (h_v * 8) % cu_count != 0) 12 else 8;
                try self.device.submitKernelEx(rk.q, scan_k, .{ h_v, scan_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&csa), null, if (scan_first) q_pipe else q_par);
                scan_first = false;
                scan_chunk_off += n_chunks;
            }
        }
    } else if (items.len > 1) {
        var phase1_first = true;
        if (use_conv2d) {
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
        }
        var banked_rec_ok = (!use_conv2d and items.len <= MAX_BANKED_VERIFY_BATCH);
        if (banked_rec_ok) {
            var probe_vas: [8]u64 = @splat(0);
            banked_rec_ok = resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, 0, items.len, .gdn_rec, lw.sub_idx, &probe_vas) != null;
        }
        if (banked_rec_ok) {
            const rec_y: u32 = if (cu_count > 0 and (h_v * 12) % cu_count == 0 and (h_v * 8) % cu_count != 0) 12 else 8;
            for (items, 0..) |it, bi| {
                var rec_bank_vas: [8]u64 = @splat(0);
                const vb = resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .gdn_rec, lw.sub_idx, &rec_bank_vas).?;
                const toff: u64 = self.batch_tok_offs[bi];
                const pad_m: u32 = @intCast(it.tokens.len);
                const active_m: u32 = verifyItemActiveLen(verify_opt, bi, pad_m);
                const bank_flags: u32 = (@as(u32, vb.num_banks) | (@as(u32, pad_m & 0xFF) << 8)) |
                    (if (gdn_nt_state) abi.HIX2_QWEN4_GDN_BANK_NT_BIT else 0);
                const gra_b = abi.Hix2Qwen4GdnRecurrenceBankedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .state_bank_vas = rec_bank_vas,
                    .m_tokens = active_m,
                    .base_bank = vb.base_bank,
                    .num_banks = bank_flags,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_banked_nt else rk.k.gdn_recurrence_banked, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_b), null, if (bi == 0) q_pipe else q_par);
                if (graph_cap) |gc| {
                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs, "m_tokens"), .tok_len_u32);
                }
            }
        } else {
            var b_start: usize = 0;
            while (b_start < items.len) {
                const b_end = @min(b_start + abi.HIX2_QWEN4_GDN_MAX_BATCH, items.len);
                const b_cnt = b_end - b_start;
                var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
                var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
                var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
                for (items[b_start..b_end], 0..) |it, local_bi| {
                    state_vas[local_bi] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
                    tok_offs[local_bi] = self.batch_tok_offs[b_start + local_bi];
                    m_toks[local_bi] = @intCast(it.tokens.len);
                }
                const grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va,
                    .a_va = rk.scratch.gdn_a.va,
                    .b_va = rk.scratch.gdn_b.va,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va,
                    .state_io_vas = state_vas,
                    .tok_offs = tok_offs,
                    .m_tokens = m_toks,
                    .batch_count = @intCast(b_cnt),
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = gdn_update_flags,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = gdn_pad_flag,
                };
                const rec_b_y: u32 = if (cu_count > 0 and (h_v * @as(u32, @intCast(b_cnt)) * 12) % cu_count == 0 and (h_v * @as(u32, @intCast(b_cnt)) * 8) % cu_count != 0) 12 else 8;
                try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_batched_nt else rk.k.gdn_recurrence_batched, .{ h_v, rec_b_y, @intCast(b_cnt) }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null, if (phase1_first) q_pipe else q_par);
                phase1_first = false;
                b_start = b_end;
            }
        }
    } else {
        const it = items[0];
        const toff: u64 = self.batch_tok_offs[0];
        if (use_conv2d) {
            var phase1_first = true;
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
        }
        const rec_y: u32 = if (cu_count > 0 and (h_v * 12) % cu_count == 0 and (h_v * 8) % cu_count != 0) 12 else 8;
        var rec_bank_vas: [8]u64 = @splat(0);
        if (!use_conv2d) {
            if (resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, 0, 1, .gdn_rec, lw.sub_idx, &rec_bank_vas)) |vb| {
                const pad_m: u32 = @intCast(it.tokens.len);
                const active_m: u32 = verifyItemActiveLen(verify_opt, 0, pad_m);
                const bank_flags: u32 = (@as(u32, vb.num_banks) | (@as(u32, pad_m & 0xFF) << 8)) |
                    (if (gdn_nt_state) abi.HIX2_QWEN4_GDN_BANK_NT_BIT else 0);
                const gra_b = abi.Hix2Qwen4GdnRecurrenceBankedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .state_bank_vas = rec_bank_vas,
                    .m_tokens = active_m,
                    .base_bank = vb.base_bank,
                    .num_banks = bank_flags,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_banked_nt else rk.k.gdn_recurrence_banked, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_b), null, q_pipe);
                if (graph_cap) |gc| try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs, "base_bank"), .base_bank_u32);
            } else {
                const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .m_tokens = @intCast(it.tokens.len),
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = gdn_update_flags,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = gdn_pad_flag,
                };
                try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_nt else rk.k.gdn_recurrence, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, q_pipe);
            }
        } else {
            const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                .m_tokens = @intCast(it.tokens.len),
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .update_state = gdn_update_flags,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
                .pad = gdn_pad_flag,
            };
            try self.device.submitKernelEx(rk.q, if (gdn_nt_state) rk.k.gdn_recurrence_nt else rk.k.gdn_recurrence, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, q_par);
        }
    }

    if (can_fwht_out) {
        const gnfa = abi.Hix2Qwen4GdnNormGateFwhtArgs{
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .inv_col_scale_va = if (is_fitq2_gdn) 0 else gw.out.desc0.inv_col_scale_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .m_tokens = m_tot,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .col_off = if (is_fitq2_gdn) 0 else gw.out.desc0.col_off,
            .seed = if (is_fitq2_gdn) 0 else if (gw.out.isV6()) gw.out.v6_desc0.col_seed else if (gw.out.isV7()) gw.out.v7_desc0.col_seed else abi.HIX2_SEED_COL,
            .eps = mc.rms_norm_eps,
            .pad = 0,
            .fitq_sign_in_va = if (is_fitq2_gdn) gw.out.fitq_desc0.sign_in_va else 0,
            .out_sum_va = if (is_fitq2_gdn) rk.scratch.x_sum.va else 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate_fwht, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gnfa), null, q_pipe);
        const gdn_out_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tot, &.{.{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .x_sum_va = if (is_fitq2_gdn) rk.scratch.x_sum.va else 0,
            .vh = gw.out,
            .out_va = rk.scratch.sub_out.va,
            .out_stride = H,
            .out_f32 = false,
            .apply_unrot = true,
        }}, q_pipe);
        if (!gdn_out_fused[0]) try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
    } else {
        const gna = abi.Hix2Qwen4GdnNormGateArgs{
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .out_va = rk.scratch.gdn_out.va,
            .m_tokens = m_tot,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .eps = mc.rms_norm_eps,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate, .{ h_v, m_tot, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
        try submitV5Dense(self, rk, rk.scratch.gdn_out.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false);
        if (ss_opt) |ss| {
            _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .out_proj, rk.scratch.gdn_out.va, vdim, rk.scratch.sub_out.va, H, m_tot, self.device, q_pipe);
        }
    }
}

pub fn submitLayerQsa(
    self: anytype,
    rk: Qwen4RankView,
    layer_idx: usize,
    lw: *const types.LayerWeights,
    qw: *const types.LayerQsaWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    r: usize,
    graph_cap: ?*aql_graph.AqlGraph,
    verify_opt: ?VerifyBatchOpts,
    qsa_stage_counts: ?qsa_kvstream_mod.QsaKvStream.StageCounts,
    early_q_quant_done: bool,
) !void {
    if (rk.k.is_metal) {
        if (self.cfg.kv_mode != .fp16 and !KvPagerMod.isHi2Kv(self.cfg.kv_mode)) return error.UnsupportedMetalQwen4KvMode;
        if (self.w.mc.head_dim != 256) return error.UnsupportedMetalQwen4HeadDim;
        if (self.w.mc.indexer_head_dim != 128) return error.UnsupportedMetalQwen4IndexerDim;
        if (self.spotlight != null) return error.SpotlightNotSupported;
        if (r == 0 and self.qsa_ws != null) return error.UnsupportedMetalQwen4QsaWs;
        if (rk.qsa_kvstream.* != null) return error.UnsupportedMetalQwen4QsaStream;
        if (qw.q.isGgml()) return error.UnsupportedFormatOnMetal;
    }
    const mc = &self.w.mc;
    const sh = rk.w.sh;
    const H: u32 = mc.hidden_size;
    const D: u32 = mc.head_dim;
    const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const i_h: u32 = mc.indexer_n_heads;
    const i_d: u32 = mc.indexer_head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const eff_budget: u32 = self.effectiveIndexerBudget();
    const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
    const qsa_shared_topk = util.env.getQsaSharedTopkEnabled();
    const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
    const prefill_threads: u32 = if (hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)))) 256 else 128;
    const cu_count: u32 = prefill_heuristics.cuCount(self.device, @intCast(rk.dev_idx));

    const k_match_q = v5InputQuantMatches(qw.q, qw.k);
    const k_i8_va = if (k_match_q) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
    const k_sc_va = if (k_match_q) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;
    const k_sum_va = if (k_match_q) rk.scratch.x_sum.va else rk.scratch.aux_x_sum_0.va;
    const v_match_q = v5InputQuantMatches(qw.q, qw.v);
    const v_match_k = (!k_match_q) and v5InputQuantMatches(qw.k, qw.v);
    const v_i8_va = if (v_match_q) rk.scratch.x_i8.va else if (v_match_k) rk.scratch.aux_x_i8_0.va else rk.scratch.aux_x_i8_1.va;
    const v_sc_va = if (v_match_q) rk.scratch.x_sc.va else if (v_match_k) rk.scratch.aux_x_sc_0.va else rk.scratch.aux_x_sc_1.va;
    const v_sum_va = if (v_match_q) rk.scratch.x_sum.va else if (v_match_k) rk.scratch.aux_x_sum_0.va else rk.scratch.aux_x_sum_1.va;

    var q_x_stride: u32 = 0;
    var k_x_stride: u32 = 0;
    var v_x_stride: u32 = 0;
    if (qw.q.isFitq()) {
        if (!early_q_quant_done) {
            try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, qw.q, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, H, q_pipe);
        }
        if (!k_match_q) {
            try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, qw.k, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m_tot, H, H, if (early_q_quant_done) q_pipe else q_par);
        }
        if (!v_match_q and !v_match_k) {
            try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, qw.v, rk.scratch.aux_x_i8_1.va, rk.scratch.aux_x_sc_1.va, rk.scratch.aux_x_sum_1.va, m_tot, H, H, q_par);
        }
    } else if (qw.q.isGgml()) {
        try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_pipe);
        if (!k_match_q) {
            try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, rk.scratch.aux_x_sum_0.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
        }
        if (!v_match_q and !v_match_k) {
            try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.aux_x_i8_1.va, rk.scratch.aux_x_sc_1.va, rk.scratch.aux_x_sum_1.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
        }
    } else {
        if (!early_q_quant_done) {
            q_x_stride = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, qw.q, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, true, q_pipe);
        }
        if (!k_match_q) {
            k_x_stride = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, qw.k, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, true, if (early_q_quant_done) q_pipe else q_par);
        } else {
            k_x_stride = q_x_stride;
        }
        if (!v_match_q and !v_match_k) {
            v_x_stride = try submitV5FwhtQuantPad(self, rk, rk.scratch.blk_in.va, qw.v, rk.scratch.aux_x_i8_1.va, rk.scratch.aux_x_sc_1.va, m_tot, true, q_par);
        } else {
            v_x_stride = if (v_match_q) q_x_stride else k_x_stride;
        }
    }
    try submitDenseEx(self, rk, rk.scratch.blk_in.va, qw.idx_qk.va, rk.scratch.qsa_idx_qk.va, m_tot, (i_h + 1) * i_d, H, q_par);

    const qsa_fused = try submitV5DenseMatmulGroupUnrot(self, rk, m_tot, &.{
        .{ .x_i8_va = rk.scratch.x_i8.va, .x_sc_va = rk.scratch.x_sc.va, .x_sum_va = rk.scratch.x_sum.va, .vh = qw.q, .out_va = rk.scratch.qsa_q_gate.va, .out_stride = h_q * 2 * D, .x_stride = q_x_stride, .apply_unrot = true },
        .{ .x_i8_va = k_i8_va, .x_sc_va = k_sc_va, .x_sum_va = k_sum_va, .vh = qw.k, .out_va = rk.scratch.qsa_k.va, .out_stride = h_kv * D, .x_stride = k_x_stride, .apply_unrot = true },
        .{ .x_i8_va = v_i8_va, .x_sc_va = v_sc_va, .x_sum_va = v_sum_va, .vh = qw.v, .out_va = rk.scratch.qsa_v.va, .out_stride = h_kv * D, .x_stride = v_x_stride, .apply_unrot = true },
    }, q_pipe);

    const can_qsa_ring_banked = (rk.k.qsa_idx_ring_commit_banked.symbol_ptr != 0 and items.len <= MAX_BANKED_VERIFY_BATCH and i_comp <= 16);

    var fused_single_rc = false;
    for (items, 0..) |it, bi| {
        const toff: u64 = self.batch_tok_offs[bi];
        const pad_len_i: u32 = @intCast(it.tokens.len);
        const len_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_len_i);
        const r_sl = &rk.slots[it.sl.slot_idx];
        var qsa_ring_banks: [8]u64 = @splat(0);
        const qsa_ring_vb = if (can_qsa_ring_banked)
            resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .qsa_ring, lw.sub_idx, &qsa_ring_banks)
        else
            null;
        const ring_read_va = if (qsa_ring_vb) |vb| qsa_ring_banks[vb.base_bank] else r_sl.qsa_idx_k_ring[lw.sub_idx].va;
        const use_mrope_tbl = itemUsesMropeTable(it, i_comp);
        const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
            .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
            .q_ln_w_va = qw.idx_q_ln.va,
            .k_ln_w_va = qw.idx_k_ln.va,
            .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_raw_ring_va = ring_read_va,
            .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
            .m_tokens = len_i,
            .pos_start = it.pos_start,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .rotary_dim = rot_dim,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .mrope_pos_va = if (use_mrope_tbl) rk.scratch.mrope_pos.va else 0,
            .mrope_len = if (use_mrope_tbl) @intCast(it.sl.mrope_pos.len / 3) else 0,
            .rope_delta = it.sl.rope_delta,
        };
        if (!rk.k.is_metal and len_i > 4 and graph_cap == null and i_h == 4 and i_d == 128) {
            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep_prefill, .{ len_i, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
        } else {
            const can_fuse_rc = (verify_opt == null and items.len == 1 and pad_len_i == 1 and len_i == 1 and rk.k.qsa_idx_prep_commit != null);
            const idx_prep_kd = if (can_fuse_rc) rk.k.qsa_idx_prep_commit.? else rk.k.qsa_idx_prep;
            if (can_fuse_rc) fused_single_rc = true;
            try self.device.submitKernelEx(rk.q, idx_prep_kd, .{ pad_len_i, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
            if (graph_cap) |gc| {
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "rope_delta"), .rope_delta_i32);
                if (verify_opt != null) {
                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "m_tokens"), .tok_len_u32);
                }
                if (qsa_ring_vb) |vb| {
                    if (items.len == 1) {
                        try gc.recordBankVaPatch(@offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "k_raw_ring_va"), 1, vb.num_banks, qsa_ring_banks);
                    }
                }
            }
        }
    }

    var q3_first = true;
    const solospec_lora_qsa: ?*const @import("solospec.zig").SoloSpecRuntime = if (self.solospec_draft_active and self.solospec != null) &(self.solospec.?) else null;
    if (qw.q.desc0.rot_out > 1 and !qsa_fused[0]) {
        try submitV5Unrot(self, rk, qw.q, rk.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
        q3_first = false;
    }
    if (qw.k.desc0.rot_out > 1 and !qsa_fused[1]) {
        try submitV5Unrot(self, rk, qw.k, rk.scratch.qsa_k.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
        q3_first = false;
    }
    if (qw.v.desc0.rot_out > 1 and !qsa_fused[2]) {
        try submitV5Unrot(self, rk, qw.v, rk.scratch.qsa_v.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
        q3_first = false;
    }
    if (solospec_lora_qsa) |ss| {
        if (try ss.submitLoraForProj(rk, rk.rank, layer_idx, .q_proj, rk.scratch.blk_in.va, H, rk.scratch.qsa_q_gate.va, h_q * 2 * D, m_tot, self.device, if (q3_first) q_pipe else q_par)) q3_first = false;
        if (try ss.submitLoraForProj(rk, rk.rank, layer_idx, .k_proj, rk.scratch.blk_in.va, H, rk.scratch.qsa_k.va, h_kv * D, m_tot, self.device, if (q3_first) q_pipe else q_par)) q3_first = false;
        if (try ss.submitLoraForProj(rk, rk.rank, layer_idx, .v_proj, rk.scratch.blk_in.va, H, rk.scratch.qsa_v.va, h_kv * D, m_tot, self.device, if (q3_first) q_pipe else q_par)) q3_first = false;
    }
    var first_rc = true;
    for (items, 0..) |it, bi| {
        if (fused_single_rc) break;
        const toff: u64 = self.batch_tok_offs[bi];
        const pad_len_i: u32 = @intCast(it.tokens.len);
        const len_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_len_i);
        const r_sl = &rk.slots[it.sl.slot_idx];
        var qsa_ring_banks: [8]u64 = @splat(0);
        const qsa_ring_vb = if (can_qsa_ring_banked)
            resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, bi, items.len, .qsa_ring, lw.sub_idx, &qsa_ring_banks)
        else
            null;
        if (qsa_ring_vb) |vb| {
            const rc_b = abi.Hix2Qwen4QsaIdxRingCommitBankedArgs{
                .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                .ring_vas = qsa_ring_banks,
                .m_tokens = len_i,
                .pos_start = it.pos_start,
                .idx_n_heads = i_h,
                .idx_head_dim = i_d,
                .compress_ratio = i_comp,
                .base_bank = vb.base_bank,
                .num_banks = vb.num_banks,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit_banked, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_b), null, if (q3_first and first_rc) q_pipe else q_par);
            first_rc = false;
            if (graph_cap) |gc| {
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs, "pos_start"), .pos_u32);
                if (items.len == 1) {
                    try gc.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs, "base_bank"), .base_bank_u32);
                }
                if (verify_opt != null) {
                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs, "m_tokens"), .tok_len_u32);
                }
            }
            continue;
        }
        if (!rk.k.is_metal and len_i > 4 and graph_cap == null and ((it.pos_start + len_i) % i_comp) == 0) {
            continue;
        }
        const use_mrope_tbl_rc = itemUsesMropeTable(it, i_comp);
        const rc_ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
            .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
            .q_ln_w_va = qw.idx_q_ln.va,
            .k_ln_w_va = qw.idx_k_ln.va,
            .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_raw_ring_va = r_sl.qsa_idx_k_ring[lw.sub_idx].va,
            .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
            .m_tokens = len_i,
            .pos_start = it.pos_start,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .rotary_dim = rot_dim,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .mrope_pos_va = if (use_mrope_tbl_rc) rk.scratch.mrope_pos.va else 0,
            .mrope_len = if (use_mrope_tbl_rc) @intCast(it.sl.mrope_pos.len / 3) else 0,
            .rope_delta = it.sl.rope_delta,
        };
        try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_ipa), null, if (q3_first and first_rc) q_pipe else q_par);
        first_rc = false;
        if (graph_cap) |gc| {
            try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
            try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "rope_delta"), .rope_delta_i32);
            if (verify_opt != null) {
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "m_tokens"), .tok_len_u32);
            }
        }
    }

    const is_ws_rank0 = (r == 0 and self.qsa_ws != null);
    const is_stream_layer = !is_ws_rank0 and (rk.qsa_kvstream.* != null);
    const is_stage_layer = is_stream_layer and (qsa_stage_counts != null);
    const stage_n_copy_layer: u32 = if (qsa_stage_counts) |sc| sc.n_copy else 0;

    if (is_ws_rank0) {
        try qsa_ws.runQsaLayerWorkingSet(self, &self.qsa_ws.?, lw.*, qw.*, items);
    } else {
        const kp = &(rk.kv_pager.*.?);
        const is_stream = is_stream_layer;
        const is_stage = is_stage_layer;
        const stage_n_active: u32 = if (qsa_stage_counts) |sc| sc.n_active else 0;
        const stage_n_copy: u32 = stage_n_copy_layer;
        const stage_in_ring: bool = if (qsa_stage_counts) |sc| sc.in_ring else false;
        const qsa_kv_va: u64 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage and !stage_in_ring) qs.stageVa() else qs.ringLayerVa(lw.sub_idx))
        else
            kp.kv_pool_slices[lw.sub_idx].va;
        const qsa_kv_res_va: u64 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage) qs.stageMapVa() else qs.resVa(lw.sub_idx))
        else
            0;
        const qsa_host_kv_va: u64 = if (rk.qsa_kvstream.*) |*qs| qs.hostLayerVa(lw.sub_idx) else 0;
        const qsa_stream_blocks: u32 = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_host_blocks) else 0;
        const qsa_stream_slots: u32 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage) stage_n_active else @intCast(qs.cfg.n_ring_slots))
        else
            0;
        const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);

        if (is_stage and stage_n_copy > 0) {
            const qs = &(rk.qsa_kvstream.*.?);
            try self.device.submitBarrierEx(
                rk.q,
                &.{qs.stage_done_sigs[lw.sub_idx]},
                null,
                .{ .barrier = true, .acquire = .system, .release = .agent },
            );
        }

        var used_base_scores = false;
        for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const pad_len_i: u32 = @intCast(it.tokens.len);
            const len_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_len_i);
            const r_sl = &rk.slots[it.sl.slot_idx];
            const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
            const use_mrope_tbl_q = itemUsesMropeTable(it, i_comp);
            const qpa = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = rk.scratch.qsa_q_gate.va + toff * @as(u64, h_q * 2 * D) * 2,
                .k_va = rk.scratch.qsa_k.va + toff * @as(u64, h_kv * D) * 2,
                .v_va = rk.scratch.qsa_v.va + toff * @as(u64, h_kv * D) * 2,
                .q_norm_w_va = qw.q_norm.va,
                .k_norm_w_va = qw.k_norm.va,
                .q_out_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                .gate_out_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                .kv_pool_va = qsa_kv_va,
                .block_table_va = qsa_bt_va,
                .m_tokens = len_i,
                .pos_start = it.pos_start,
                .num_q_heads = h_q,
                .num_kv_heads = h_kv,
                .head_dim = D,
                .rotary_dim = rot_dim,
                .block_size = 16,
                .rope_theta = mc.rope_theta,
                .eps = mc.rms_norm_eps,
                .kv_mode = @backingInt(self.cfg.kv_mode),
                .mrope_pos_va = if (use_mrope_tbl_q) rk.scratch.mrope_pos.va else 0,
                .mrope_len = if (use_mrope_tbl_q) @intCast(it.sl.mrope_pos.len / 3) else 0,
                .rope_delta = it.sl.rope_delta,
                .kv_host_pool_va = qsa_host_kv_va,
                .kv_res_va = qsa_kv_res_va,
                .kv_stream_blocks = qsa_stream_blocks,
                .kv_stream_slots = qsa_stream_slots,
            };
            if (KvPagerMod.isHi2Kv(self.cfg.kv_mode)) {
                const pk = rk.k.qsa_prep_rkv orelse return error.MissingQsaRkvKernel;
                const side_arr = if (it.sl.slot_idx < rk.slots.len) rk.slots[it.sl.slot_idx].qsa_rkv_side_slot else &.{};
                const side_va: u64 = if (side_arr.len > lw.sub_idx) side_arr[lw.sub_idx].va else 0;
                const qpr = abi.Hix2Qwen4QsaPrepRkvArgs{
                    .base = qpa,
                    .side_slot_va = side_va,
                    .side_sink_rows = if (side_va != 0) types.QSA_RKV_SINK_ROWS else 0,
                    .side_win_cap = if (side_va != 0) types.QSA_RKV_WIN_CAP else 0,
                };
                try self.device.submitKernelEx(rk.q, pk, .{ pad_len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpr), null, if (bi == 0) q_pipe else q_par);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.qsa_prep, .{ pad_len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, if (bi == 0) q_pipe else q_par);
            }
            if (graph_cap) |gc| {
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);
                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "rope_delta"), .rope_delta_i32);
                if (verify_opt != null) {
                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "m_tokens"), .tok_len_u32);
                }
            }

            const seq_len_total_i: u32 = it.pos_start + len_i;
            if (qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk)) {
                const use_metal_split_idx = rk.k.is_metal and graph_cap == null and i_d == 128 and i_h <= 8 and
                    rk.k.qsa_idx_score_gemm.symbol_ptr != 0 and rk.k.qsa_idx_topk_select.symbol_ptr != 0;
                const use_tiled_score_gemm = (!rk.k.is_metal and len_i > 4 and graph_cap == null and i_d == 128 and i_h <= 8) or use_metal_split_idx;
                if (!use_tiled_score_gemm) {
                    const q_tile_cap: u32 = @intCast(types.qsa_score_tile_rows);
                    if (graph_cap == null and pad_len_i > q_tile_cap) {
                        used_base_scores = true;
                        var q_off: u32 = 0;
                        while (q_off < pad_len_i) : (q_off += q_tile_cap) {
                            const tile_m: u32 = @min(q_tile_cap, pad_len_i - q_off);
                            const tile_len: u32 = @min(q_tile_cap, len_i -| q_off);
                            const t_row: u64 = toff + q_off;
                            const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                                .q_idx_va = rk.scratch.qsa_idx_q.va + t_row * @as(u64, i_h * i_d) * 2,
                                .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                                .scores_scratch_va = rk.scratch.qsa_scores.va,
                                .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + t_row * @as(u64, max_sel) * 4,
                                .sel_counts_va = rk.scratch.qsa_sel_counts.va + t_row * 4,
                                .m_tokens = tile_len,
                                .pos_start = it.pos_start + q_off,
                                .seq_len_total = seq_len_total_i,
                                .idx_n_heads = i_h,
                                .idx_head_dim = i_d,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = if (isSoloSpecBidirActive(self)) (max_sel | abi.HIX2_QSA_IDX_TOPK_BIDIR_BIT) else max_sel,
                                .idx_scale = idx_scale_qsa,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ tile_m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_pipe);
                        }
                    } else {
                        const sd = types.planQsaScoresDispatch(
                            rk.scratch.qsa_scores.va,
                            rk.scratch.qsa_scores.size,
                            self.cfg.max_seq_len,
                            i_comp,
                            toff,
                            pad_len_i,
                            false,
                            used_base_scores,
                        );
                        used_base_scores = used_base_scores or sd.used_base;
                        const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                            .q_idx_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                            .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                            .scores_scratch_va = sd.scores_va,
                            .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                            .sel_counts_va = rk.scratch.qsa_sel_counts.va + toff * 4,
                            .m_tokens = len_i,
                            .pos_start = it.pos_start,
                            .seq_len_total = seq_len_total_i,
                            .idx_n_heads = i_h,
                            .idx_head_dim = i_d,
                            .compress_ratio = i_comp,
                            .max_sel_blocks = if (isSoloSpecBidirActive(self)) (max_sel | abi.HIX2_QSA_IDX_TOPK_BIDIR_BIT) else max_sel,
                            .idx_scale = idx_scale_qsa,
                        };
                        const use_split_decode_idx = (i_d == 128 and i_h <= 8 and
                            (!rk.k.is_metal or (pad_len_i <= 8 and len_i <= 8)) and
                            rk.k.qsa_idx_topk_select.symbol_ptr != 0 and
                            (if (rk.k.is_metal) rk.k.qsa_idx_score_gemm.symbol_ptr != 0 else rk.k.qsa_idx_score_decode != null));
                        if (use_split_decode_idx) {
                            const score_k = if (rk.k.is_metal) rk.k.qsa_idx_score_gemm else rk.k.qsa_idx_score_decode.?;
                            const score_ctas: u32 = if (rk.k.is_metal)
                                (if (i_h == 4) @as(u32, 256) else @max(@as(u32, 1), @as(u32, 256) / @max(pad_len_i, 1)))
                            else
                                @max(@as(u32, 1), cu_count * 4);
                            const score_grid_y: u32 = if (rk.k.is_metal) (if (i_h == 4) @as(u32, 1) else pad_len_i) else 1;
                            try self.device.submitKernelEx(rk.q, score_k, .{ score_ctas, score_grid_y, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, if (sd.use_pipe) q_pipe else q_par);
                            if (graph_cap) |gc| {
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                                if (verify_opt != null) {
                                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "m_tokens"), .tok_len_u32);
                                }
                            }
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk_select, .{ pad_len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_pipe);
                            if (graph_cap) |gc| {
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                                if (verify_opt != null) {
                                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "m_tokens"), .tok_len_u32);
                                }
                            }
                        } else {
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ pad_len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, if (sd.use_pipe) q_pipe else q_par);
                            if (graph_cap) |gc| {
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                                try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                                if (verify_opt != null) {
                                    try gc.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "m_tokens"), .tok_len_u32);
                                }
                            }
                        }
                    }
                }
            }
        }

        const run_split_idx = graph_cap == null and i_d == 128 and i_h <= 8 and
            (!rk.k.is_metal or (rk.k.qsa_idx_score_gemm.symbol_ptr != 0 and rk.k.qsa_idx_topk_select.symbol_ptr != 0));
        if (run_split_idx) {
            const idx_rdna2 = !rk.k.is_metal and hal.isRdna2GfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
            const idx_bm: u32 = if (idx_rdna2) 128 else 32;
            const idx_bn: u32 = if (idx_rdna2) 128 else 64;
            // Metal qsa_idx_score_gemm_f16 writes uint32_t (4 B); keep 128-row cap there.
            const q_tile_cap: u32 = @intCast(if (rk.k.is_metal) types.qsa_score_tile_rows else types.qsa_u16_score_tile_rows);
            for (items, 0..) |it, bi| {
                const toff: u64 = self.batch_tok_offs[bi];
                const len_i: u32 = @intCast(it.tokens.len);
                const seq_len_total_i: u32 = it.pos_start + len_i;
                if (!qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk)) continue;
                if (!rk.k.is_metal and len_i <= 4) continue;
                const r_sl = &rk.slots[it.sl.slot_idx];
                var q_off: u32 = 0;
                while (q_off < len_i) : (q_off += q_tile_cap) {
                    const tile_m: u32 = @min(q_tile_cap, len_i - q_off);
                    const tile_pos: u32 = it.pos_start + q_off;
                    const t_row: u64 = toff + q_off;
                    const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                        .q_idx_va = rk.scratch.qsa_idx_q.va + t_row * @as(u64, i_h * i_d) * 2,
                        .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                        .scores_scratch_va = rk.scratch.qsa_scores.va,
                        .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + t_row * @as(u64, max_sel) * 4,
                        .sel_counts_va = rk.scratch.qsa_sel_counts.va + t_row * 4,
                        .m_tokens = tile_m,
                        .pos_start = tile_pos,
                        .seq_len_total = seq_len_total_i,
                        .idx_n_heads = i_h,
                        .idx_head_dim = i_d,
                        .compress_ratio = i_comp,
                        .max_sel_blocks = if (isSoloSpecBidirActive(self)) (max_sel | abi.HIX2_QSA_IDX_TOPK_BIDIR_BIT) else max_sel,
                        .idx_scale = idx_scale_qsa,
                    };
                    const n_vis_max: u32 = if (isSoloSpecBidirActive(self))
                        seq_len_total_i / i_comp
                    else
                        @min(seq_len_total_i / i_comp, (tile_pos + tile_m) / i_comp);
                    if (n_vis_max > max_sel) {
                        const is_metal_decode = rk.k.is_metal and (tile_m <= 8 or i_h != 4);
                        const score_grid: [3]u32 = if (is_metal_decode)
                            .{ if (i_h == 4) @as(u32, 256) else (n_vis_max + 255) / 256, if (i_h == 4) @as(u32, 1) else tile_m, 1 }
                        else
                            .{ (n_vis_max + idx_bn - 1) / idx_bn, (tile_m + idx_bm - 1) / idx_bm, 1 };
                        const score_blk: u32 = if (rk.k.is_metal) 256 else prefill_threads;
                        try self.device.submitKernelEx(
                            rk.q,
                            rk.k.qsa_idx_score_gemm,
                            score_grid,
                            .{ score_blk, 1, 1 },
                            0,
                            std.mem.asBytes(&tka),
                            null,
                            q_pipe,
                        );
                    }
                    try self.device.submitKernelEx(
                        rk.q,
                        rk.k.qsa_idx_topk_select,
                        .{ tile_m, 1, 1 },
                        .{ 256, 1, 1 },
                        0,
                        std.mem.asBytes(&tka),
                        null,
                        q_pipe,
                    );
                }
            }
        }

        if (is_stream and !is_stage) {
            const qs = &(rk.qsa_kvstream.*.?);
            var s_idxs: [256]usize = undefined;
            var s_pos: [256]u32 = undefined;
            var s_len: [256]u32 = undefined;
            std.debug.assert(items.len <= s_idxs.len);
            for (items, 0..) |it, bi| {
                s_idxs[bi] = it.sl.slot_idx;
                s_pos[bi] = it.pos_start;
                s_len[bi] = @intCast(it.tokens.len);
            }
            writeQsaLayerResolveItems(
                qs,
                kp,
                lw.sub_idx,
                rk.scratch,
                self.batch_tok_offs[0..items.len],
                eff_budget,
                max_sel,
                s_idxs[0..items.len],
                s_pos[0..items.len],
                s_len[0..items.len],
            );
            try submitQsaRingResolveAndCopy(self.device, rk, qs, lw.sub_idx, @intCast(items.len));
        }

        var split_offs: [128]u32 = undefined;
        var split_cnts: [128]u32 = undefined;
        var split_tok_cursor: u32 = 0;
        var any_split = false;
        var first_attn = true;

        var can_batch_qsa = (rk.k.is_metal and verify_opt == null and items.len >= 2 and
            self.cfg.kv_mode == .fp16 and !isSoloSpecBidirActive(self) and
            D == 256 and rk.k.qsa_attn_batch.symbol_ptr != 0);
        if (can_batch_qsa) {
            for (items, 0..) |it, bi| {
                const len_i: u32 = @intCast(it.tokens.len);
                const seq_len_total_i: u32 = it.pos_start + len_i;
                const use_sparse_i: u32 = if (qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk)) 1 else 0;
                const span_i: u32 = if (use_sparse_i != 0) @min(seq_len_total_i, eff_budget) else seq_len_total_i;
                const would_split = (!rk.k.is_metal or (rk.k.qsa_attn_split.symbol_ptr != 0 and rk.k.qsa_attn_reduce.symbol_ptr != 0)) and
                    (bi < split_offs.len and len_i <= self.max_split_toks) and span_i >= 128;
                if (len_i != 1 or would_split) {
                    can_batch_qsa = false;
                    break;
                }
            }
        }
        if (can_batch_qsa) {
            const MetalQsaAttnBatchArgs = extern struct {
                q_va: u64,
                gate_va: u64,
                kv_pool_va: u64,
                out_va: u64,
                kv_res_va: u64,
                block_table_vas: [4]u64,
                sel_blocks_vas: [4]u64,
                sel_counts_vas: [4]u64,
                tok_offs: [4]u32,
                pos_start: [4]u32,
                seq_len_total: [4]u32,
                use_sparse: [4]u32,
                batch_count: u32,
                num_q_heads: u32,
                num_kv_heads: u32,
                block_size: u32,
                compress_ratio: u32,
                max_sel_blocks: u32,
                attn_scale: f32,
                kv_mode: u32,
            };
            const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
            var b0: usize = 0;
            while (b0 < items.len) : (b0 += 4) {
                const b1 = @min(b0 + 4, items.len);
                const bc: u32 = @intCast(b1 - b0);
                var qba = MetalQsaAttnBatchArgs{
                    .q_va = rk.scratch.qsa_q.va,
                    .gate_va = rk.scratch.qsa_gate.va,
                    .kv_pool_va = qsa_kv_va,
                    .out_va = rk.scratch.qsa_attn_out.va,
                    .kv_res_va = if (is_stage) 0 else qsa_kv_res_va,
                    .block_table_vas = @splat(0),
                    .sel_blocks_vas = @splat(0),
                    .sel_counts_vas = @splat(0),
                    .tok_offs = @splat(0),
                    .pos_start = @splat(0),
                    .seq_len_total = @splat(0),
                    .use_sparse = @splat(0),
                    .batch_count = bc,
                    .num_q_heads = h_q,
                    .num_kv_heads = h_kv,
                    .block_size = 16,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .attn_scale = attn_scale_qsa,
                    .kv_mode = @backingInt(self.cfg.kv_mode),
                };
                for (items[b0..b1], 0..) |it, j| {
                    const bi = b0 + j;
                    const toff: u64 = self.batch_tok_offs[bi];
                    const seq_len_total_i: u32 = it.pos_start + 1;
                    const use_sparse_i: u32 = if (qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk)) 1 else 0;
                    const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                        @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
                    qba.block_table_vas[j] = if (is_stage) rk.qsa_kvstream.*.?.stageBtVa(lw.sub_idx, bi) else qsa_bt_va;
                    qba.sel_blocks_vas[j] = if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0;
                    qba.sel_counts_vas[j] = if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0;
                    qba.tok_offs[j] = @intCast(toff);
                    qba.pos_start[j] = it.pos_start;
                    qba.seq_len_total[j] = seq_len_total_i;
                    qba.use_sparse[j] = use_sparse_i & abi.HIX2_QSA_ATTN_SPARSE_BIT;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                }
                try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_batch, .{ h_kv, bc, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qba), null, if (first_attn) q_pipe else q_par);
                if (graph_cap) |gc| {
                    for (0..bc) |j| {
                        const bi = b0 + j;
                        try gc.recordPatch(@intCast(bi), @offsetOf(MetalQsaAttnBatchArgs, "pos_start") + @as(u32, @intCast(j * 4)), .pos_u32);
                        try gc.recordPatch(@intCast(bi), @offsetOf(MetalQsaAttnBatchArgs, "seq_len_total") + @as(u32, @intCast(j * 4)), .seq_len_u32);
                    }
                }
                first_attn = false;
            }
        } else for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const pad_len_i: u32 = @intCast(it.tokens.len);
            const len_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_len_i);
            const seq_len_total_i: u32 = it.pos_start + len_i;
            const use_sparse_i: u32 = if (qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk)) 1 else 0;
            const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
            const attn_bt_va: u64 = if (is_stage) rk.qsa_kvstream.*.?.stageBtVa(lw.sub_idx, bi) else qsa_bt_va;
            const attn_res_va: u64 = if (is_stage) 0 else qsa_kv_res_va;
            const span_i: u32 = if (use_sparse_i != 0) @min(seq_len_total_i, eff_budget) else seq_len_total_i;

            const use_sparse_eff_pf: u32 = (use_sparse_i & abi.HIX2_QSA_ATTN_SPARSE_BIT) |
                (if (isSoloSpecBidirActive(self)) abi.HIX2_QSA_ATTN_BIDIR_BIT else 0);
            const q2_k_opt: ?hal.KernelDesc = if (self.cfg.kv_mode == .fp16)
                (if (rk.k.qsa_attn_2tok.symbol_ptr != 0) rk.k.qsa_attn_2tok else null)
            else
                qsaRkv2TokKernel(rk.k, self.cfg.kv_mode);
            if (rk.k.is_metal and use_sparse_i != 0 and !isSoloSpecBidirActive(self) and
                items.len == 1 and len_i >= 8 and graph_cap == null and
                h_kv > 0 and h_q == h_kv * 8 and D == 256 and i_comp > 0 and max_sel > 0 and max_sel <= 512 and
                q2_k_opt != null and
                self.device.gpuInfo(@intCast(rk.dev_idx)).has_nax and
                rk.k.qsa_union_2tok.symbol_ptr != 0)
            {
                const n_grp: u32 = (len_i + 1) / 2;
                const max_u: u32 = max_sel * 2;
                const u_stride_bytes: usize = @as(usize, max_u) * 4 + 4;
                const grp_cap: u32 = if (rk.scratch.qsa_scores.size > 512)
                    @intCast(@min(@as(usize, n_grp), (rk.scratch.qsa_scores.size - 512) / u_stride_bytes))
                else
                    0;
                if (grp_cap > 0) {
                    const union_out_va: u64 = rk.scratch.qsa_scores.va;
                    var g_off: u32 = 0;
                    while (g_off < n_grp) {
                        const g_take: u32 = @min(grp_cap, n_grp - g_off);
                        const t_off_g: u64 = toff + @as(u64, g_off) * 2;
                        const t_take: u32 = @min(len_i - g_off * 2, g_take * 2);
                        const u_tbl_bytes: usize = @as(usize, g_take) * max_u * 4;
                        const u_cnt_off: usize = (u_tbl_bytes + 255) & ~@as(usize, 255);
                        const union_cnt_va: u64 = rk.scratch.qsa_scores.va + u_cnt_off;
                        const u_args = abi.Hix2Qwen4QsaAttnArgs{
                            .q_va = 0,
                            .gate_va = union_cnt_va,
                            .kv_pool_va = 0,
                            .block_table_va = 0,
                            .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + t_off_g * @as(u64, max_sel) * 4,
                            .sel_counts_va = rk.scratch.qsa_sel_counts.va + t_off_g * 4,
                            .out_va = union_out_va,
                            .m_tokens = t_take,
                            .pos_start = it.pos_start + g_off * 2,
                            .seq_len_total = seq_len_total_i,
                            .num_q_heads = h_q,
                            .num_kv_heads = h_kv,
                            .head_dim = D,
                            .block_size = 16,
                            .compress_ratio = i_comp,
                            .max_sel_blocks = max_sel,
                            .use_sparse = use_sparse_eff_pf,
                            .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D)))),
                            .kv_mode = @backingInt(self.cfg.kv_mode),
                            .kv_res_va = @as(u64, max_u),
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.qsa_union_2tok, .{ g_take, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&u_args), null, q_pipe);
                        const q2_args = abi.Hix2Qwen4QsaAttnArgs{
                            .q_va = rk.scratch.qsa_q.va + t_off_g * @as(u64, h_q * D) * 2,
                            .gate_va = rk.scratch.qsa_gate.va + t_off_g * @as(u64, h_q * D) * 2,
                            .kv_pool_va = qsa_kv_va,
                            .block_table_va = attn_bt_va,
                            .sel_blocks_va = union_out_va,
                            .sel_counts_va = union_cnt_va,
                            .out_va = rk.scratch.qsa_attn_out.va + t_off_g * @as(u64, h_q * D) * 2,
                            .m_tokens = t_take,
                            .pos_start = it.pos_start + g_off * 2,
                            .seq_len_total = seq_len_total_i,
                            .num_q_heads = h_q,
                            .num_kv_heads = h_kv,
                            .head_dim = D,
                            .block_size = 16,
                            .compress_ratio = i_comp,
                            .max_sel_blocks = max_u,
                            .use_sparse = use_sparse_eff_pf,
                            .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D)))),
                            .kv_mode = @backingInt(self.cfg.kv_mode),
                            .kv_res_va = attn_res_va,
                        };
                        try self.device.submitKernelEx(rk.q, q2_k_opt.?, .{ g_take, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q2_args), null, q_pipe);
                        g_off += g_take;
                    }
                    first_attn = false;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                    continue;
                }
            }
            if (rk.k.is_metal and use_sparse_i == 0 and !isSoloSpecBidirActive(self) and
                len_i >= 8 and graph_cap == null and h_kv > 0 and h_q == h_kv * 8 and D == 256 and
                self.cfg.kv_mode == .fp16 and rk.k.qsa_attn_prefill.symbol_ptr != 0)
            {
                const qpa_pf = abi.Hix2Qwen4QsaAttnArgs{
                    .q_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                    .gate_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                    .kv_pool_va = qsa_kv_va,
                    .block_table_va = attn_bt_va,
                    .sel_blocks_va = 0,
                    .sel_counts_va = 0,
                    .out_va = rk.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                    .m_tokens = len_i,
                    .pos_start = it.pos_start,
                    .seq_len_total = seq_len_total_i,
                    .num_q_heads = h_q,
                    .num_kv_heads = h_kv,
                    .head_dim = D,
                    .block_size = 16,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .use_sparse = 0,
                    .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D)))),
                    .kv_mode = @backingInt(self.cfg.kv_mode),
                    .kv_res_va = attn_res_va,
                };
                try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_prefill, .{ (len_i + 3) / 4, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qpa_pf), null, if (first_attn) q_pipe else q_par);
                first_attn = false;
                if (bi < split_cnts.len) split_cnts[bi] = 0;
                continue;
            }
            if (KvPagerMod.isHi2Kv(self.cfg.kv_mode) and attn_res_va == 0 and len_i > 8 and graph_cap == null and h_kv > 0 and (h_q % h_kv) == 0 and (h_q / h_kv) <= 8 and D == 256) {
                if (qsaRkvPrefillKernelPair(rk.k, self.cfg.kv_mode)) |rkv_pf_pair| {
                    const gqa_i: u32 = h_q / h_kv;
                    const tile_q_i: u32 = if (gqa_i <= 4) 8 else (32 / gqa_i);
                    const gx_i: u32 = (len_i + tile_q_i - 1) / tile_q_i;
                    const min_blks_per_split: u32 = if (use_sparse_i != 0) 8 else 4;
                    const target_waves: u32 = if (span_i >= 512 and len_i <= self.max_split_toks) 2 else 1;
                    const qsa_rec_bytes: u64 = @intCast(KvPagerMod.headRecordBytes(self.cfg.kv_mode, D));
                    const kv_bytes_per_key: u64 = if (use_sparse_i == 0) 2 * @as(u64, h_kv) * qsa_rec_bytes else 0;
                    const qsa_arch = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
                    const n_splits_pf = prefill_heuristics.computeAttnSplitsL3(
                        cu_count,
                        len_i,
                        tile_q_i,
                        h_kv,
                        span_i,
                        16,
                        min_blks_per_split,
                        @intCast(types.qsa_max_splits),
                        target_waves,
                        kv_bytes_per_key,
                        if (use_sparse_i == 0) qsa_arch.l3StripeBytes() else 0,
                    );
                    const attn_scale_pf: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
                    const use_split_pf = (n_splits_pf > 1 and len_i <= self.max_split_toks and bi < split_offs.len);
                    if (use_split_pf) {
                        if (any_split and split_tok_cursor + len_i > self.max_split_toks) {
                            var first_red = true;
                            for (items[0..bi], 0..) |it_r, bi_r| {
                                if (bi_r >= split_cnts.len or split_cnts[bi_r] == 0) continue;
                                try submitQsaAttnReduce(
                                    self,
                                    rk,
                                    self.batch_tok_offs[bi_r],
                                    @intCast(it_r.tokens.len),
                                    split_offs[bi_r],
                                    split_cnts[bi_r],
                                    if (first_red) q_pipe else q_par,
                                );
                                split_cnts[bi_r] = 0;
                                first_red = false;
                            }
                            split_tok_cursor = 0;
                            any_split = false;
                            first_attn = true;
                        }
                        const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
                        const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
                        const qsa_split_rkv = abi.Hix2Qwen4QsaAttnSplitRkvArgs{
                            .base = .{
                                .q_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                .kv_pool_va = qsa_kv_va,
                                .block_table_va = attn_bt_va,
                                .sel_blocks_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                .sel_counts_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_tok_cursor) * split_ml_tok_bytes,
                                .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_tok_cursor) * split_acc_tok_bytes,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .seq_len_total = seq_len_total_i,
                                .num_q_heads = h_q,
                                .num_kv_heads = h_kv,
                                .head_dim = D,
                                .block_size = 16,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = max_sel,
                                .use_sparse = use_sparse_eff_pf,
                                .num_splits = n_splits_pf,
                                .attn_scale = attn_scale_pf,
                                .kv_mode = @backingInt(self.cfg.kv_mode),
                                .pad = 0,
                                .kv_res_va = 0,
                            },
                            // Tiled prefill reads rotated quantized KV rows directly (S4+W32 FP16 side-slot is decode-only).
                            .side_slot_va = 0,
                            .side_sink_rows = 0,
                            .side_win_cap = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rkv_pf_pair.split, .{ gx_i, h_kv, n_splits_pf }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split_rkv), null, if (first_attn) q_pipe else q_par);
                        first_attn = false;
                        split_offs[bi] = split_tok_cursor;
                        split_cnts[bi] = n_splits_pf;
                        split_tok_cursor += len_i;
                        any_split = true;
                    } else {
                        const qaa_rkv = abi.Hix2Qwen4QsaAttnRkvArgs{
                            .base = .{
                                .q_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                .gate_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                                .kv_pool_va = qsa_kv_va,
                                .block_table_va = attn_bt_va,
                                .sel_blocks_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                .sel_counts_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                .out_va = rk.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .seq_len_total = seq_len_total_i,
                                .num_q_heads = h_q,
                                .num_kv_heads = h_kv,
                                .head_dim = D,
                                .block_size = 16,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = max_sel,
                                .use_sparse = use_sparse_eff_pf,
                                .attn_scale = attn_scale_pf,
                                .kv_mode = @backingInt(self.cfg.kv_mode),
                                .kv_res_va = 0,
                            },
                            // Tiled prefill reads rotated quantized KV rows directly (S4+W32 FP16 side-slot is decode-only).
                            .side_slot_va = 0,
                            .side_sink_rows = 0,
                            .side_win_cap = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rkv_pf_pair.attn, .{ gx_i, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa_rkv), null, if (first_attn) q_pipe else q_par);
                        first_attn = false;
                        if (bi < split_cnts.len) split_cnts[bi] = 0;
                    }
                    continue;
                }
            }
            if (!rk.k.is_metal and !KvPagerMod.isHi2Kv(self.cfg.kv_mode) and len_i > 8 and graph_cap == null and h_kv > 0 and (h_q % h_kv) == 0 and (h_q / h_kv) <= 8 and D == 256) {
                const tile_q_i: u32 = if (len_i >= 12) (if (prefill_threads == 128) 16 else 8) else 4;
                const min_blks_per_split: u32 = if (use_sparse_i != 0) 8 else 4;
                const target_waves: u32 = if (span_i >= 512 and len_i <= self.max_split_toks) 2 else 1;
                const qsa_rec_bytes: u64 = @intCast(KvPagerMod.headRecordBytes(self.cfg.kv_mode, D));
                const kv_bytes_per_key: u64 = if (use_sparse_i == 0) 2 * @as(u64, h_kv) * qsa_rec_bytes else 0;
                const qsa_arch = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
                const l3_stripe_bytes: u64 = if (use_sparse_i == 0) qsa_arch.l3StripeBytes() else 0;
                const n_splits = prefill_heuristics.computeAttnSplitsL3(
                    cu_count,
                    len_i,
                    tile_q_i,
                    h_kv,
                    span_i,
                    16,
                    min_blks_per_split,
                    @intCast(types.qsa_max_splits),
                    target_waves,
                    kv_bytes_per_key,
                    l3_stripe_bytes,
                );
                if (n_splits <= 1) {
                    try submitQsaAttnPrefillRes(
                        self,
                        rk,
                        qsa_kv_va,
                        attn_res_va,
                        attn_bt_va,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                        toff,
                        len_i,
                        it.pos_start,
                        seq_len_total_i,
                        use_sparse_eff_pf,
                        max_sel,
                        1,
                        0,
                        prefill_threads,
                        if (first_attn) q_pipe else q_par,
                    );
                    first_attn = false;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                } else if (len_i <= self.max_split_toks and bi < split_offs.len) {
                    if (any_split and split_tok_cursor + len_i > self.max_split_toks) {
                        var first_red = true;
                        for (items[0..bi], 0..) |it_r, bi_r| {
                            if (bi_r >= split_cnts.len or split_cnts[bi_r] == 0) continue;
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                self.batch_tok_offs[bi_r],
                                @intCast(it_r.tokens.len),
                                split_offs[bi_r],
                                split_cnts[bi_r],
                                if (first_red) q_pipe else q_par,
                            );
                            split_cnts[bi_r] = 0;
                            first_red = false;
                        }
                        split_tok_cursor = 0;
                        any_split = false;
                        first_attn = true;
                    }
                    try submitQsaAttnPrefillRes(
                        self,
                        rk,
                        qsa_kv_va,
                        attn_res_va,
                        attn_bt_va,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                        toff,
                        len_i,
                        it.pos_start,
                        seq_len_total_i,
                        use_sparse_eff_pf,
                        max_sel,
                        n_splits,
                        split_tok_cursor,
                        prefill_threads,
                        if (first_attn) q_pipe else q_par,
                    );
                    first_attn = false;
                    split_offs[bi] = split_tok_cursor;
                    split_cnts[bi] = n_splits;
                    split_tok_cursor += len_i;
                    any_split = true;
                } else {
                    if (any_split) {
                        var first_red = true;
                        for (items[0..bi], 0..) |it_r, bi_r| {
                            if (bi_r >= split_cnts.len or split_cnts[bi_r] == 0) continue;
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                self.batch_tok_offs[bi_r],
                                @intCast(it_r.tokens.len),
                                split_offs[bi_r],
                                split_cnts[bi_r],
                                if (first_red) q_pipe else q_par,
                            );
                            split_cnts[bi_r] = 0;
                            first_red = false;
                        }
                        split_tok_cursor = 0;
                        any_split = false;
                    }
                    var sub_off: u32 = 0;
                    while (sub_off < len_i) {
                        const sub_m: u32 = @min(len_i - sub_off, self.max_split_toks);
                        const sub_tile_q: u32 = if (sub_m >= 12) (if (prefill_threads == 128) 16 else 8) else 4;
                        const sub_splits = prefill_heuristics.computeAttnSplitsL3(
                            cu_count,
                            sub_m,
                            sub_tile_q,
                            h_kv,
                            span_i,
                            16,
                            min_blks_per_split,
                            @intCast(types.qsa_max_splits),
                            target_waves,
                            kv_bytes_per_key,
                            l3_stripe_bytes,
                        );
                        try submitQsaAttnPrefillRes(
                            self,
                            rk,
                            qsa_kv_va,
                            attn_res_va,
                            attn_bt_va,
                            if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + (toff + sub_off) * @as(u64, max_sel) * 4 else 0,
                            if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + (toff + sub_off) * 4 else 0,
                            toff + sub_off,
                            sub_m,
                            it.pos_start + sub_off,
                            seq_len_total_i,
                            use_sparse_eff_pf,
                            max_sel,
                            sub_splits,
                            0,
                            prefill_threads,
                            q_pipe,
                        );
                        if (sub_splits > 1) {
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                toff + sub_off,
                                sub_m,
                                0,
                                sub_splits,
                                q_pipe,
                            );
                        }
                        sub_off += sub_m;
                    }
                    first_attn = true;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                }
                continue;
            }

            const can_split = (!rk.k.is_metal or (rk.k.qsa_attn_split.symbol_ptr != 0 and rk.k.qsa_attn_reduce.symbol_ptr != 0)) and
                (bi < split_offs.len and split_tok_cursor + pad_len_i <= self.max_split_toks) and
                ((pad_len_i <= (if (rk.k.is_metal) @as(u32, 8) else @as(u32, 4)) and span_i >= 128) or
                    (len_i > 4 and graph_cap == null and prefill_heuristics.computeAttnSplits(
                        cu_count,
                        len_i,
                        1,
                        h_kv,
                        span_i,
                        16,
                        4,
                        @intCast(types.qsa_max_splits),
                    ) > 1));
            const side_arr_i = if (it.sl.slot_idx < rk.slots.len) rk.slots[it.sl.slot_idx].qsa_rkv_side_slot else &.{};
            const side_va_i: u64 = if (side_arr_i.len > lw.sub_idx) side_arr_i[lw.sub_idx].va else 0;
            const n_splits = try submitQsaAttnExResGridPatchedSide(
                self,
                rk,
                qsa_kv_va,
                attn_res_va,
                attn_bt_va,
                if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                side_va_i,
                toff,
                len_i,
                pad_len_i,
                it.pos_start,
                seq_len_total_i,
                use_sparse_i,
                max_sel,
                span_i,
                can_split,
                false,
                split_tok_cursor,
                if (first_attn) q_pipe else q_par,
                graph_cap,
                bi,
                @intCast(items.len),
                .pos_u32,
                verify_opt != null,
            );
            first_attn = false;
            if (can_split) {
                split_offs[bi] = split_tok_cursor;
                split_cnts[bi] = n_splits;
                split_tok_cursor += pad_len_i;
                any_split = true;
            } else if (bi < split_cnts.len) {
                split_cnts[bi] = 0;
            }
        }
        if (any_split) {
            var first_red = true;
            for (items, 0..) |it, bi| {
                if (bi >= split_cnts.len or split_cnts[bi] == 0) continue;
                const pad_len_i: u32 = @intCast(it.tokens.len);
                const len_i: u32 = verifyItemActiveLen(verify_opt, bi, pad_len_i);
                try submitQsaAttnReducePatched(
                    self,
                    rk,
                    self.batch_tok_offs[bi],
                    len_i,
                    pad_len_i,
                    split_offs[bi],
                    split_cnts[bi],
                    if (first_red) q_pipe else q_par,
                    graph_cap,
                    bi,
                    verify_opt != null,
                );
                first_red = false;
            }
        }
    }
    if (self.spotlight) |sp| {
        const active_idx = r * sp.num_qsa_layers + lw.sub_idx;
        if (active_idx < sp.sub_active.len and sp.sub_active[active_idx]) {
            const lse_k = rk.k.qsa_spotlight_lse orelse return error.SpotlightNotSupported;
            const accum_k = rk.k.qsa_spotlight_accum orelse return error.SpotlightNotSupported;
            const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));

            var toff_sp: u64 = 0;
            for (items, 0..) |it, bi| {
                const len_i: u32 = @intCast(it.tokens.len);
                if (sp.target_slot_idx) |tslot| {
                    if (it.sl.slot_idx != tslot) {
                        toff_sp += len_i;
                        continue;
                    }
                }
                const r_start = it.pos_start;
                const r_end = it.pos_start + len_i;
                const ov_start = @max(r_start, sp.query_start);
                const ov_end = @min(r_end, sp.query_end);
                if (ov_end > ov_start) {
                    const q_m = ov_end - ov_start;
                    const q_off = toff_sp + (ov_start - r_start);
                    const q_va = rk.scratch.qsa_q.va + q_off * @as(u64, h_q * D) * 2;
                    const ws_ram_va: u64 = if (is_ws_rank0) blk_ws_va: {
                        const ws = &(self.qsa_ws.?);
                        const base_slot = try ws.pool.ramBaseSlot(@intCast(it.sl.slot_idx), @intCast(lw.sub_idx));
                        break :blk_ws_va ws.pool.ramSlotVa(base_slot);
                    } else 0;
                    const slot_bt_va: u64 = if (!is_ws_rank0) blk_bt: {
                        const kp = &(rk.kv_pager.*.?);
                        const max_blks = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                        break :blk_bt kp.block_table_slices[lw.sub_idx].va + @as(u64, it.sl.slot_idx) * max_blks * 4;
                    } else 0;
                    const paged_kv_va: u64 = if (!is_ws_rank0) rk.kv_pager.*.?.kv_pool_slices[lw.sub_idx].va else 0;
                    const kv_src = resolveQsaSpotlightKvArgs(
                        is_ws_rank0,
                        ws_ram_va,
                        is_stage_layer,
                        if (is_stage_layer) qsa_stage_counts.?.in_ring else false,
                        if (is_stage_layer) rk.qsa_kvstream.*.?.stageBtVa(lw.sub_idx, bi) else 0,
                        if (is_stage_layer) rk.qsa_kvstream.*.?.stageVa() else 0,
                        slot_bt_va,
                        !is_ws_rank0 and (rk.qsa_kvstream.* != null),
                        if (!is_ws_rank0 and rk.qsa_kvstream.* != null) rk.qsa_kvstream.*.?.ringLayerVa(lw.sub_idx) else 0,
                        if (!is_ws_rank0 and rk.qsa_kvstream.* != null) rk.qsa_kvstream.*.?.hostLayerVa(lw.sub_idx) else 0,
                        if (!is_ws_rank0 and rk.qsa_kvstream.* != null) rk.qsa_kvstream.*.?.resVa(lw.sub_idx) else 0,
                        paged_kv_va,
                    );
                    const kv_pool_va = kv_src.kv_pool_va;
                    const kv_host_pool_va = kv_src.kv_host_pool_va;
                    const kv_res_va = kv_src.kv_res_va;
                    const bt_va = kv_src.bt_va;
                    const seq_len_total_i: u32 = it.pos_start + len_i;
                    const ws_num_blks_sp: u32 = (seq_len_total_i + 15) / 16;
                    const sp_ws_sparse: bool = is_ws_rank0 and blk_ws: {
                        const ws = &(self.qsa_ws.?);
                        break :blk_ws qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk) or
                            (ws_num_blks_sp > ws.pool.cfg.num_vram_slots) or
                            (ws_num_blks_sp > ws.host_all_lbs.len);
                    };
                    const sp_non_ws_sparse: bool = !is_ws_rank0 and
                        qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, i_comp, qsa_shared_topk);
                    const sp_use_sparse: u32 = if (i_d == 128 and i_h <= 8 and
                        (sp_ws_sparse or sp_non_ws_sparse)) 1 else 0;
                    const sp_sel_blocks_va: u64 = if (sp_use_sparse != 0)
                        (if (is_ws_rank0) self.qsa_ws.?.sel_blocks_pin.va else rk.scratch.qsa_sel_blocks.va) + q_off * @as(u64, max_sel) * 4
                    else
                        0;
                    const sp_sel_counts_va: u64 = if (sp_use_sparse != 0)
                        (if (is_ws_rank0) self.qsa_ws.?.sel_counts_pin.va else rk.scratch.qsa_sel_counts.va) + q_off * 4
                    else
                        0;
                    const hw_va = if (sp.per_head) 0 else sp.head_w_vas[active_idx];
                    const it_va = if (active_idx < sp.head_inv_temp_vas.len) sp.head_inv_temp_vas[active_idx] else 0;
                    const out_va = if (sp.per_head)
                        sp.rank_out_va[r] + @as(u64, lw.sub_idx) * h_q * sp.ctx_len * 4
                    else
                        sp.rank_out_va[r];
                    const sa = abi.Hix2Qwen4SpotlightArgs{
                        .q_va = q_va,
                        .kv_pool_va = kv_pool_va,
                        .kv_host_pool_va = kv_host_pool_va,
                        .kv_res_va = kv_res_va,
                        .block_table_va = bt_va,
                        .lse_l2_va = sp.rank_lse_va[r],
                        .head_weights_va = hw_va,
                        .head_inv_temps_va = it_va,
                        .out_scores_va = out_va,
                        .sel_blocks_va = sp_sel_blocks_va,
                        .sel_counts_va = sp_sel_counts_va,
                        .num_q_heads = h_q,
                        .num_kv_heads = h_kv,
                        .head_dim = D,
                        .block_size = 16,
                        .kv_mode = @backingInt(self.cfg.kv_mode),
                        .q_m = q_m,
                        .q_pos_start = ov_start,
                        .ctx_start = sp.ctx_start,
                        .ctx_len = sp.ctx_len,
                        .use_sparse = sp_use_sparse,
                        .compress_ratio = i_comp,
                        .max_sel_blocks = max_sel,
                        .seq_len_total = seq_len_total_i,
                        .attn_scale = attn_scale,
                        .inv_q_total = sp.inv_q_total,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, lse_k, .{ q_m, h_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_pipe);
                    const accum_gx: u32 = if (sp_use_sparse != 0) q_m else sp.ctx_len;
                    const accum_gy: u32 = if (sp_use_sparse != 0 or hw_va == 0) h_q else 1;
                    try self.device.submitKernelEx(rk.q, accum_k, .{ accum_gx, accum_gy, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_pipe);
                }
                toff_sp += len_i;
            }
        }
    }
    if (is_stage_layer and stage_n_copy_layer > 0) {
        const qs = &(rk.qsa_kvstream.*.?);
        try self.device.submitBarrierEx(
            rk.q,
            &.{},
            &qs.attn_done_sigs[lw.sub_idx],
            .{ .barrier = true, .acquire = .agent, .release = .system },
        );
        if (lw.sub_idx + 1 < qs.cfg.num_qsa_layers) {
            try qs.submitLayerStageCopy(
                self.device,
                rk.k.qsa_kv_stage_copy,
                lw.sub_idx + 1,
                stage_n_copy_layer,
                &.{qs.attn_done_sigs[lw.sub_idx]},
                &qs.stage_done_sigs[lw.sub_idx + 1],
            );
        }
    }
    try submitV5Dense(self, rk, rk.scratch.qsa_attn_out.va, qw.o, rk.scratch.sub_out.va, m_tot, H, false);
    if (solospec_lora_qsa) |ss| {
        _ = try ss.submitLoraForProj(rk, rk.rank, layer_idx, .o_proj, rk.scratch.qsa_attn_out.va, h_q * D, rk.scratch.sub_out.va, H, m_tot, self.device, q_pipe);
    }
}

fn submitQwen4ExpertWave(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    l: usize,
    m_tot: u32,
    pairs: u32,
    active_pairs: u32,
    wave_eids: []const u32,
    wave_rids: []const u32,
    sh_state: ?*SharedStage,
    use_early_fwht: bool,
    wait_after: bool,
) !void {
    var ep_r = &(rk.w.expert_pager.?);
    try ep_r.prepareLayerExpertsEx(l, wave_eids, rk.q, true);
    try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(wave_rids));
    try submitRoutedMoeWave(self, rk, lw, rk.scratch.blk_in.va, rk.scratch.rids.va, rk.scratch.r_out.va, m_tot, pairs, active_pairs, @intCast(wave_eids.len), sh_state, use_early_fwht, shouldDeferWaveW2UnrotHandle(lw.moe.w2), false);
    if (wait_after) {
        try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
    }
}

fn markRank0Phase(
    self: anytype,
    phase: prof_mod.PhaseId,
    emit_phase: bool,
    graph0: ?*aql_graph.AqlGraph,
) !void {
    if (emit_phase) {
        if (self.prof) |p| {
            if (p.allocPhaseSignal(phase)) |ps| {
                try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
            }
        }
    } else if (graph0) |g| {
        try g.markPhase(@backingInt(phase));
    }
}

pub const NextHcReady = struct {
    s_hat: bool = false,
    s_hat_i8: bool = false,
    inj: bool = false,
    s_hat_skip_f16: bool = false,
    down_done: bool = false,
};

const glp_runtime = @import("../glp_runtime.zig");

pub const SteerStepCtx = struct {
    active: bool = false,
    step_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{}),
    active_graphs_ptr: ?*const [abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph = null,
    capturing_ptr: ?*const bool = null,
};

fn submitSteerSite(
    self: anytype,
    steer_ctx: SteerStepCtx,
    l: usize,
    m_tot: u32,
    w: usize,
    is_sub_out: bool,
    io_slot: u8,
) !void {
    _ = io_slot;
    if (!steer_ctx.active) return;
    const st = &(self.steer.?);
    if (!st.ranks[0].isLayerActive(@intCast(l))) return;

    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const site: @import("../../loader/glp.zig").HookPoint = if (is_sub_out)
        st.plan.hook_point
    else if (st.plan.hook_point == .hc_fold_pre_engram)
        .hc_fold_pre_engram
    else
        .residual_stream_post_layer;

    // For hc_fold_pre_engram, when hook fires on sub_out (companion o_proj / wo_b),
    // treat tensor width as H (hc_count=1 single-row sub_out); on residual stream s, pass HC streams.
    _ = H;
    _ = HC;
    const cur_capturing = if (steer_ctx.capturing_ptr) |p| p.* else false;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const x_va = if (is_sub_out) rk.scratch.sub_out.va else rk.scratch.s.va;
        const cur_graph = if (steer_ctx.active_graphs_ptr) |gp| gp[r] else null;
        try st.ranks[r].submitSiteEx(
            rk.q,
            cur_graph,
            cur_capturing,
            steer_ctx.step_ctxs[r],
            site,
            @intCast(l),
            m_tot,
            x_va,
            .f16,
            true,
            is_sub_out,
        );
    }
}

const MoePreRouterState = struct {
    sh_states: [abi.HIX2_TP_MAX_WORLD]SharedStage = @splat(.fwht_in),
    early_fwht_w13: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
    early_fwht_blk_in_ready: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
};

fn dedupActiveLocalEids(
    src: []const u32,
    expert_mod: u32,
    ep_world: u32,
    ep_rank: u32,
    dst: []u32,
) usize {
    var bits: [16]u64 = @splat(0);
    var n: usize = 0;
    for (src) |raw| {
        if (raw == abi.HIX2_MOE_SKIP_EID) continue;
        const geid = raw % expert_mod;
        if (ep_world > 1 and (geid % ep_world) != ep_rank) continue;
        const eid = if (ep_world > 1) (geid / ep_world) else geid;
        if (n >= dst.len) break;
        if (eid < 1024) {
            const w = eid >> 6;
            const mask = @as(u64, 1) << @as(u6, @intCast(eid & 63));
            if ((bits[w] & mask) != 0) continue;
            bits[w] |= mask;
        } else {
            var seen = false;
            for (dst[0..n]) |ex| {
                if (ex == eid) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
        }
        dst[n] = eid;
        n += 1;
    }
    return n;
}

fn trySubmitHybridCpuTailLayer(
    self: anytype,
    l: usize,
    m_tot: u32,
    pairs: u32,
    want_lookahead: bool,
    sh_states: []SharedStage,
    early_fwht_w13: *[abi.HIX2_TP_MAX_WORLD]bool,
) !bool {
    const ct = if (self.cpu_tail) |*ct| ct else return false;
    const w: usize = @intCast(self.tp_world);
    for (0..w) |r| {
        _ = ct.watchdog.observeRankMailbox(r, &ct.mailboxes[r]);
    }
    if (ct.watchdog.isDisabled() or ct.pool.isBusy()) return false;
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const top_k: u32 = mc.activeMoeTopk();
    const n_exp: u32 = mc.n_routed_experts;

    if (m_tot == 0 or m_tot > ct.config.max_m or pairs == 0 or pairs > 128 or pairs > ct.max_pairs) return false;
    if (self.w.layers[l].moe.w13.isGgml() or self.w.layers[l].moe.w2.isGgml() or
        self.w.layers[l].moe.w13.isFitq() or self.w.layers[l].moe.w2.isFitq() or
        self.w.layers[l].moe.w13.isV7() or self.w.layers[l].moe.w2.isV7()) return false;

    const is_ep = self.w.sh.moe_ep;
    const ep_w: u32 = if (is_ep) self.w.sh.moe_ep_world else 1;
    const is_v6_moe = self.w.layers[l].moe.w13.isV6() or self.w.layers[l].moe.w2.isV6();

    const PagerProbe = struct {
        ep: *@TypeOf(self.w.expert_pager.?),
        layer_idx: usize,
        fn inVram(p: @This(), eid: u32) bool {
            return p.ep.isExpertResidentInVram(p.layer_idx, eid);
        }
        fn inHost(p: @This(), eid: u32) bool {
            return p.ep.hasExpertHostRamSlab(p.layer_idx, eid);
        }
    };

    // Dry-run partition across all TP ranks before acquiring any ring slots or submitting async work.
    var probe_gpu_rids: [256]u32 = undefined;
    var probe_cold_rids: [256]u32 = undefined;
    var probe_cold_items: [256]cpu_tail.PartitionItem = undefined;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.scratch.cta.size < pairs * @sizeOf(abi.Hix2MoeUniqueGroup)) return false;
        var ep_r = &(rk.w.expert_pager.?);
        ep_r.pollLayerCompletions(l);
        const ep_rank: u32 = if (is_ep) rk.w.sh.moe_ep_rank else 0;
        const part = cpu_tail.partitionMoEPairs(
            self.host_rids[0..pairs],
            top_k,
            n_exp,
            ep_w,
            ep_rank,
            PagerProbe{ .ep = ep_r, .layer_idx = l },
            PagerProbe.inVram,
            PagerProbe.inHost,
            probe_gpu_rids[0..pairs],
            probe_cold_rids[0..pairs],
            probe_cold_items[0..pairs],
        );
        if (part.need_paging_fallback) return false;
        const uniq_vram = dedupActiveLocalEids(probe_gpu_rids[0..pairs], n_exp, ep_w, ep_rank, self.host_uniq_eids);
        if (uniq_vram > ep_r.layerVramSlots(l)) return false;
    }

    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];
        const inter: u32 = lw.moe.inter_local;
        var ep_r = &(rk.w.expert_pager.?);
        const ep_rank: u32 = if (is_ep) rk.w.sh.moe_ep_rank else 0;

        // Ensure ring slot has finished any prior GPU merge/fallback before reuse.
        const peek_slot_idx = ct.mailboxes[r].next_seq % cpu_tail.RING_SLOTS;
        if (ct.ring_armed[r][peek_slot_idx]) {
            try self.device.waitSignal(rk.q, &ct.ring_sigs[r][peek_slot_idx], 10_000_000_000);
            ct.ring_armed[r][peek_slot_idx] = false;
            _ = ct.watchdog.observeRankMailbox(r, &ct.mailboxes[r]);
        }

        const acq = ct.mailboxes[r].acquireNextSlot();
        const slot_idx = acq.seq % cpu_tail.RING_SLOTS;
        const slot_gpu_rids = ct.gpu_rids_host[r][slot_idx * ct.max_pairs ..][0..pairs];
        const slot_gpu_rids_va = ct.gpu_rids_mem[r].va + @as(u64, slot_idx * ct.max_pairs * @sizeOf(u32));

        const part = cpu_tail.partitionMoEPairs(
            self.host_rids[0..pairs],
            top_k,
            n_exp,
            ep_w,
            ep_rank,
            PagerProbe{ .ep = ep_r, .layer_idx = l },
            PagerProbe.inVram,
            PagerProbe.inHost,
            slot_gpu_rids,
            acq.slot.cold_rids[0..pairs],
            ct.host_cold_items[0..pairs],
        );

        const row_off_gate: u32 = if (w == 1) lw.moe.w13.desc0.row_off else lw.moe.w13_part_off;
        const row_off_up: u32 = if (w == 1)
            (lw.moe.w13.desc0.row_off + inter)
        else
            (mc.intermediate_size + lw.moe.w13_part_off);

        if (part.cold_pairs > 0) {
            try self.device.copyD2H(
                std.mem.sliceAsBytes(acq.slot.x_f16[0 .. @as(usize, m_tot) * H]),
                rk.scratch_arena.buf,
                rk.scratch.blk_in.offset,
            );
            acq.slot.hdr.is_v6 = if (is_v6_moe) 1 else 0;
            acq.slot.hdr.top_k = top_k;
            acq.slot.hdr.expert_mod = n_exp;

            const cold_n = part.cold_pairs;
            if (is_v6_moe) {
                const d6_stride = @sizeOf(abi.Hix2Hi2V6Desc);
                for (ct.host_cold_items[0..cold_n], 0..) |item, c| {
                    acq.slot.cold_pids[c] = item.orig_pid;
                    const slab = ep_r.getExpertRamSlabSlice(l, item.eid) orelse return error.InvalidArgs;
                    const ram_va = ep_r.getExpertRamSlabGpuVa(l, item.eid);
                    const meta = ep_r.getExpertMeta(l, item.eid);
                    const d13 = meta.makeDescV6W13(ram_va);
                    const d2 = meta.makeDescV6W2(ram_va);
                    @memcpy(acq.slot.descs_w13_bytes[c * d6_stride ..][0..d6_stride], std.mem.asBytes(&d13));
                    @memcpy(acq.slot.descs_w2_bytes[c * d6_stride ..][0..d6_stride], std.mem.asBytes(&d2));

                    const m13 = &meta.w13;
                    const m2 = &meta.w2;
                    ct.v6_jobs_scratch[c] = .{
                        .w13_codes = @ptrCast(@alignCast(slab.ptr + m13.codes_rel)),
                        .w13_tile_off = if (m13.block_off_copy_len > 0) @ptrCast(@alignCast(slab.ptr + m13.block_off_rel)) else null,
                        .w13_tile_cid = if (m13.block_nbits_copy_len > 0) slab.ptr + m13.block_nbits_rel else null,
                        .w13_row_scale = @ptrCast(@alignCast(slab.ptr + m13.row_scale_rel)),
                        .w13_blk_scale = if (m13.blk_scale_copy_len > 0) @ptrCast(@alignCast(slab.ptr + m13.blk_scale_rel)) else null,
                        .w13_cb3_a_words = .{ m13.cb4_i8[0], m13.cb4_i8[1] },
                        .w13_cb3_b_words = .{ m13.cb4_i8[2], m13.cb4_i8[3] },
                        .w13_uniform_cid = m13.uniform_cid,
                        .w13_n_words = m13.n_words,
                        .w13_rot_in = m13.rot_in,
                        .w13_rot_out = m13.rot_out,
                        .w13_flags = m13.flags,
                        .w13_col_off = m13.col_off,
                        .w13_row_off = m13.row_off,
                        .w13_col_seed = m13.col_seed,
                        .w13_row_seed = m13.row_seed,
                        .w13_blk_k = m13.blk_k,
                        .w2_codes = @ptrCast(@alignCast(slab.ptr + m2.codes_rel)),
                        .w2_tile_off = if (m2.block_off_copy_len > 0) @ptrCast(@alignCast(slab.ptr + m2.block_off_rel)) else null,
                        .w2_tile_cid = if (m2.block_nbits_copy_len > 0) slab.ptr + m2.block_nbits_rel else null,
                        .w2_row_scale = @ptrCast(@alignCast(slab.ptr + m2.row_scale_rel)),
                        .w2_blk_scale = if (m2.blk_scale_copy_len > 0) @ptrCast(@alignCast(slab.ptr + m2.blk_scale_rel)) else null,
                        .w2_cb3_a_words = .{ m2.cb4_i8[0], m2.cb4_i8[1] },
                        .w2_cb3_b_words = .{ m2.cb4_i8[2], m2.cb4_i8[3] },
                        .w2_uniform_cid = m2.uniform_cid,
                        .w2_n_words = m2.n_words,
                        .w2_rot_in = m2.rot_in,
                        .w2_rot_out = m2.rot_out,
                        .w2_flags = m2.flags,
                        .w2_col_off = m2.col_off,
                        .w2_row_off = m2.row_off,
                        .w2_col_seed = m2.col_seed,
                        .w2_row_seed = m2.row_seed,
                        .w2_blk_k = m2.blk_k,
                        .row_off_gate = row_off_gate,
                        .row_off_up = row_off_up,
                        .token_idx = item.token_idx,
                    };
                }
                if (!ct.pool.trySubmitAsync(.{
                    .slot = acq.slot,
                    .seq = acq.seq,
                    .layer_idx = @intCast(l),
                    .m_tokens = m_tot,
                    .cold_pairs = @intCast(cold_n),
                    .hidden = H,
                    .inter = inter,
                    .kind = .{ .v6 = ct.v6_jobs_scratch[0..cold_n] },
                })) return error.InvalidState;
            } else {
                const d5_stride = @sizeOf(abi.Hix2Hi2V5Desc);
                for (ct.host_cold_items[0..cold_n], 0..) |item, c| {
                    acq.slot.cold_pids[c] = item.orig_pid;
                    const slab = ep_r.getExpertRamSlabSlice(l, item.eid) orelse return error.InvalidArgs;
                    const ram_va = ep_r.getExpertRamSlabGpuVa(l, item.eid);
                    const meta = ep_r.getExpertMeta(l, item.eid);
                    const d13 = meta.makeDescW13(ram_va);
                    const d2 = meta.makeDescW2(ram_va);
                    @memcpy(acq.slot.descs_w13_bytes[c * d5_stride ..][0..d5_stride], std.mem.asBytes(&d13));
                    @memcpy(acq.slot.descs_w2_bytes[c * d5_stride ..][0..d5_stride], std.mem.asBytes(&d2));

                    const m13 = &meta.w13;
                    const m2 = &meta.w2;
                    ct.v5_jobs_scratch[c] = .{
                        .w13_codes = @ptrCast(@alignCast(slab.ptr + m13.codes_rel)),
                        .w13_block_off = @ptrCast(@alignCast(slab.ptr + m13.block_off_rel)),
                        .w13_block_nbits = slab.ptr + m13.block_nbits_rel,
                        .w13_row_scale = @ptrCast(@alignCast(slab.ptr + m13.row_scale_rel)),
                        .w13_inv_col_scale = if (m13.has_inv_col_scale) @ptrCast(@alignCast(slab.ptr + m13.inv_col_scale_rel)) else null,
                        .w13_cb2_i8 = m13.cb2_i8,
                        .w13_cb3_pos_i8 = m13.cb3_i8_pos,
                        .w13_cb3_neg_i8 = m13.cb3_i8_neg,
                        .w13_cb4_i8 = m13.cb4_i8,
                        .w13_rot_in = m13.rot_in,
                        .w13_rot_out = m13.rot_out,
                        .w13_col_off = m13.col_off,
                        .w13_row_off = m13.row_off,
                        .w2_codes = @ptrCast(@alignCast(slab.ptr + m2.codes_rel)),
                        .w2_block_off = @ptrCast(@alignCast(slab.ptr + m2.block_off_rel)),
                        .w2_block_nbits = slab.ptr + m2.block_nbits_rel,
                        .w2_row_scale = @ptrCast(@alignCast(slab.ptr + m2.row_scale_rel)),
                        .w2_inv_col_scale = if (m2.has_inv_col_scale) @ptrCast(@alignCast(slab.ptr + m2.inv_col_scale_rel)) else null,
                        .w2_cb2_i8 = m2.cb2_i8,
                        .w2_cb3_pos_i8 = m2.cb3_i8_pos,
                        .w2_cb3_neg_i8 = m2.cb3_i8_neg,
                        .w2_cb4_i8 = m2.cb4_i8,
                        .w2_rot_in = m2.rot_in,
                        .w2_rot_out = m2.rot_out,
                        .w2_col_off = m2.col_off,
                        .w2_row_off = m2.row_off,
                        .row_off_gate = row_off_gate,
                        .row_off_up = row_off_up,
                        .token_idx = item.token_idx,
                    };
                }
                if (!ct.pool.trySubmitAsync(.{
                    .slot = acq.slot,
                    .seq = acq.seq,
                    .layer_idx = @intCast(l),
                    .m_tokens = m_tot,
                    .cold_pairs = @intCast(cold_n),
                    .hidden = H,
                    .inter = inter,
                    .kind = .{ .v5_kfirst = ct.v5_jobs_scratch[0..cold_n] },
                })) return error.InvalidState;
            }
        }

        const uniq_vram = dedupActiveLocalEids(slot_gpu_rids, n_exp, ep_w, ep_rank, self.host_uniq_eids);
        try ep_r.prepareLayerExpertsEx(l, self.host_uniq_eids[0..uniq_vram], rk.q, m_tot > 12);
        if (want_lookahead) {
            try ep_r.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
        }

        // Ensure host_pinned routing IDs, cold descriptors, and mailbox header writes are flushed
        // and visible to GPU L2 (system acquire) even when resident expert descriptors were cached.
        if (comptime @import("builtin").cpu.arch == .x86_64) {
            asm volatile ("sfence" ::: .{ .memory = true });
        } else if (comptime @import("builtin").cpu.arch == .aarch64) {
            asm volatile ("dmb ish" ::: .{ .memory = true });
        } else {
            asm volatile ("" ::: .{ .memory = true });
        }
        try self.device.submitBarrierEx(rk.q, &.{}, null, .{
            .barrier = false,
            .acquire = .system,
            .release = .none,
            .suppress_doorbell = true,
        });

        try submitRoutedMoeEx(
            self,
            rk,
            lw,
            rk.scratch.blk_in.va,
            slot_gpu_rids_va,
            rk.scratch.r_out.va,
            m_tot,
            pairs,
            &sh_states[r],
            early_fwht_w13[r],
            false,
            true,
        );

        if (part.cold_pairs > 0) {
            const cold_n: u32 = @intCast(part.cold_pairs);
            const wd_ticks: u64 = @as(u64, ct.config.watchdog_ms) * 100_000;
            const has_fallback = (ct.config.watchdog_ms > 0);
            const pair_quant_13 = !is_v6_moe and lw.moe.w13.needs_pair_quant;

            const m_args = abi.Hix2Qwen4CpuTailMergeArgs{
                .slot_hdr_va = acq.slot.hdr_va,
                .r_out_va = rk.scratch.r_out.va,
                .groups_va = if (has_fallback) rk.scratch.cta.va else 0,
                .num_uniq_va = if (has_fallback) rk.scratch.ncta.va else 0,
                .expected_seq = acq.seq,
                .watchdog_ticks = wd_ticks,
                .cold_pairs = cold_n,
                .hidden_size = H,
                .total_pairs = pairs,
                .top_k = top_k,
            };
            try self.device.submitKernelEx(rk.q, rk.k.cpu_tail_merge, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&m_args), null, q_pipe);

            if (has_fallback) {
                const fq_args = abi.Hix2Qwen4CpuTailFallbackQuantArgs{
                    .slot_hdr_va = acq.slot.hdr_va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .x_i8_va = rk.scratch.x_i8.va,
                    .x_sc_va = rk.scratch.x_sc.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .rot_in = lw.moe.w13.desc0.rot_in,
                    .col_off = lw.moe.w13.desc0.col_off,
                    .col_seed = if (is_v6_moe) lw.moe.w13.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                    .is_v6 = if (is_v6_moe) 1 else 0,
                    .quant_block_size = 128,
                    .pair_quant = if (pair_quant_13) 1 else 0,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.cpu_tail_fallback_quant,
                    .{ if (pair_quant_13) cold_n else m_tot, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&fq_args),
                    null,
                    q_pipe,
                );

                const cpu_spec = arch_spec.specForGfxTarget(self.device.gfxTarget(@intCast(rk.dev_idx)));
                const cpu_w13_bpw: u32 = if (is_v6_moe) arch_spec.hi2V6BpwX16(lw.moe.w13.v6_desc0.n_words) else 64;
                const cpu_w13_hint: u32 = if (is_v6_moe)
                    hi2_cache_hint.hi2V6CacheHintBitsWithMode(cpu_spec, m_tot, arch_spec.useSlcForMoe(cpu_spec, m_tot, cold_n, 2 * inter, H, cpu_w13_bpw), qwen4DlcBypassMode())
                else if (arch_spec.useSlcForMoe(cpu_spec, m_tot, cold_n, 2 * inter, H, cpu_w13_bpw))
                    1
                else
                    0;
                const g13_args = abi.Hix2V5GemvA8GroupedArgs{
                    .x_i8_va = rk.scratch.x_i8.va,
                    .x_sc_va = rk.scratch.x_sc.va,
                    .desc_va = acq.slot.descs_w13_va,
                    .groups_va = rk.scratch.cta.va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .out_va = rk.scratch.gu.va,
                    .out_stride = 2 * inter,
                    .out_f32 = 0,
                    .use_slc = arch_spec.v5GemvUseSlcFlags((cpu_w13_hint & 1) != 0, false, is_v6_moe and util.env.isKirPrefetchEnabled()) |
                        (cpu_w13_hint & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                    .x_is_pid = if (pair_quant_13) 1 else 0,
                };
                if (is_v6_moe) {
                    const w13_soa = (lw.moe.w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const w13_blk: u32 = if (w13_soa) 128 else 256;
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_grouped, .{ (2 * inter + 15) / 16, cold_n, 1 }, .{ w13_blk, 1, 1 }, 0, std.mem.asBytes(&g13_args), null, q_pipe);
                } else {
                    const gr13: u32 = (2 * inter + 63) / 64;
                    const use_sk4_13 = (lw.moe.w13.desc0.k_cols >= 512);
                    try self.device.submitKernelEx(
                        rk.q,
                        if (use_sk4_13) rk.k.v5_gemv_a8_cta_sk4_grouped else rk.k.v5_gemv_a8_grouped,
                        .{ gr13, cold_n, 1 },
                        .{ if (use_sk4_13) @as(u32, 256) else 64, 1, 1 },
                        0,
                        std.mem.asBytes(&g13_args),
                        null,
                        q_pipe,
                    );
                }

                const fsw_args = abi.Hix2Qwen4CpuTailFallbackSwigluArgs{
                    .slot_hdr_va = acq.slot.hdr_va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .gu_va = rk.scratch.gu.va,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .k_cols = inter,
                    .row_off_gate = row_off_gate,
                    .row_off_up = row_off_up,
                    .col_off = lw.moe.w2.desc0.col_off,
                    .rot_in = lw.moe.w2.desc0.rot_in,
                    .rot_out = lw.moe.w13.desc0.rot_out,
                    .col_seed = if (is_v6_moe) lw.moe.w2.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                    .row_seed = if (is_v6_moe) lw.moe.w13.v6_desc0.row_seed else abi.HIX2_SEED_ROW,
                };
                try self.device.submitKernelEx(rk.q, rk.k.cpu_tail_fallback_swiglu, .{ cold_n, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fsw_args), null, q_pipe);

                const cpu_w2_bpw: u32 = if (is_v6_moe) arch_spec.hi2V6BpwX16(lw.moe.w2.v6_desc0.n_words) else 64;
                const cpu_w2_hint: u32 = if (is_v6_moe)
                    hi2_cache_hint.hi2V6CacheHintBitsWithMode(cpu_spec, m_tot, arch_spec.useSlcForMoe(cpu_spec, m_tot, cold_n, H, inter, cpu_w2_bpw), qwen4DlcBypassMode())
                else if (arch_spec.useSlcForMoe(cpu_spec, m_tot, cold_n, H, inter, cpu_w2_bpw))
                    1
                else
                    0;
                const g2_args = abi.Hix2V5GemvA8GroupedArgs{
                    .x_i8_va = rk.scratch.x_i8.va,
                    .x_sc_va = rk.scratch.x_sc.va,
                    .desc_va = acq.slot.descs_w2_va,
                    .groups_va = rk.scratch.cta.va,
                    .num_uniq_va = rk.scratch.ncta.va,
                    .out_va = rk.scratch.r_out.va,
                    .out_stride = H,
                    .out_f32 = 0,
                    .use_slc = arch_spec.v5GemvUseSlcFlags((cpu_w2_hint & 1) != 0, false, is_v6_moe and util.env.isKirPrefetchEnabled()) |
                        (cpu_w2_hint & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                    .x_is_pid = 1,
                };
                if (is_v6_moe) {
                    const w2_soa = (lw.moe.w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const w2_blk: u32 = if (w2_soa) 128 else 256;
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_grouped, .{ (H + 15) / 16, cold_n, 1 }, .{ w2_blk, 1, 1 }, 0, std.mem.asBytes(&g2_args), null, q_pipe);
                } else {
                    const gr2: u32 = (H + 63) / 64;
                    const use_sk4_2 = (lw.moe.w2.desc0.k_cols >= 1024);
                    const use_sk2_2 = (!use_sk4_2 and lw.moe.w2.desc0.k_cols >= 512);
                    try self.device.submitKernelEx(
                        rk.q,
                        if (use_sk4_2) rk.k.v5_gemv_a8_cta_sk4_grouped else if (use_sk2_2) rk.k.v5_gemv_a8_cta_sk2_grouped else rk.k.v5_gemv_a8_grouped,
                        .{ gr2, cold_n, 1 },
                        .{ if (use_sk4_2) @as(u32, 256) else if (use_sk2_2) @as(u32, 128) else 64, 1, 1 },
                        0,
                        std.mem.asBytes(&g2_args),
                        null,
                        q_pipe,
                    );
                }

                const need_w2_unrot = (lw.moe.w2.desc0.rot_out > 1);
                const need_w2_rs = is_v6_moe and ((lw.moe.w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) == 0);
                if (need_w2_unrot or need_w2_rs) {
                    const fp_args = abi.Hix2Qwen4CpuTailFallbackPostArgs{
                        .slot_hdr_va = acq.slot.hdr_va,
                        .num_uniq_va = rk.scratch.ncta.va,
                        .r_out_va = rk.scratch.r_out.va,
                        .hidden_size = H,
                        .rot_out = lw.moe.w2.desc0.rot_out,
                        .row_off = lw.moe.w2.desc0.row_off,
                        .flags = (if (need_w2_unrot) @as(u32, 1) else 0) | (if (need_w2_rs) @as(u32, 2) else 0),
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.cpu_tail_fallback_post, .{ H / 128, cold_n, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&fp_args), null, q_pipe);
                }
            }

            try self.device.submitBarrier(rk.q, &.{}, &ct.ring_sigs[r][slot_idx]);
            ct.ring_armed[r][slot_idx] = true;
        }
    }
    return true;
}

fn computeLayerMoeNextHcReady(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    is_last_layer: bool,
    next_has_ple: bool,
    next_attn_norm_va: u64,
    steer_ctx: SteerStepCtx,
) NextHcReady {
    _ = is_last_layer;
    const num_layers = self.w.layers.len;
    const steer_ffn_here = steer_ctx.active and self.steer.?.plan.hook_point == .ffn_out_pre_residual and self.steer.?.ranks[0].isLayerActive(@intCast(l));
    if (w == 1 and !steer_ffn_here and !self.k.is_metal) {
        const next_norm: u64 = if (!next_has_ple) next_attn_norm_va else 0;
        return .{ .s_hat = (next_norm != 0) };
    }
    const use_hc_sharded = (w > 1) and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and ((m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32))));
    const use_hc_shard_up = use_hc_sharded and (self.w.sh.hc_sharded or self.hc_up_shard_enabled);
    const fuse_next_norm = if (w == 1)
        (!next_has_ple and next_attn_norm_va != 0)
    else
        ((l + 1 < num_layers) and !next_has_ple and (next_attn_norm_va != 0));
    var next_prequant = fuse_next_norm and (l + 1 < num_layers);
    var next_skip_shat_f16 = next_prequant;
    if (next_prequant) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const next_hc = rk.w.layers[l + 1].attn_hc;
            if (!canUseFusedHcCombineNormQuantInj(rk, m_tot, next_hc, use_hc_sharded)) {
                next_prequant = false;
                next_skip_shat_f16 = false;
                break;
            }
            if (!canUseHcUpShatI8(rk, m_tot, next_hc, use_hc_sharded, use_hc_shard_up)) {
                next_skip_shat_f16 = false;
            }
        }
    }
    const next_precomp_inj = next_prequant and (m_tot > 4) and (self.rankAt(0).w.layers[l + 1].attn_hc.inj.va != 0);
    return .{ .s_hat = fuse_next_norm, .s_hat_i8 = next_prequant, .inj = next_precomp_inj, .s_hat_skip_f16 = next_skip_shat_f16 };
}

fn isSoloSpecBidirActive(self: anytype) bool {
    if (comptime !@hasField(@TypeOf(self.*), "solospec_draft_active")) return false;
    if (!self.solospec_draft_active) return false;
    if (comptime @hasField(@TypeOf(self.*), "solospec")) {
        if (self.solospec) |*ss| {
            return solospec_adapter.isQsaBidirDraftActive(true, ss.cfg.qsa_draft_attention);
        }
    }
    return true;
}

fn effectiveMoeTopk(self: anytype) u32 {
    const full = self.w.mc.activeMoeTopk();
    if (comptime @hasField(@TypeOf(self.*), "solospec_draft_active") and @hasField(@TypeOf(self.cfg), "solospec_lossy_topk")) {
        if (self.solospec_draft_active) {
            const adapter_topk: ?u32 = if (comptime @hasField(@TypeOf(self.*), "solospec"))
                (if (self.solospec) |*ss| ss.cfg.moe_top_k else null)
            else
                null;
            return solospec_adapter.effectiveDraftMoeTopkWithAdapter(full, self.cfg.solospec_lossy_topk, adapter_topk);
        }
    }
    return full;
}

fn submitLayerMoePreRouter(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    emit_phase: bool,
    graph0: ?*aql_graph.AqlGraph,
    defer_shared_and_drain: bool,
    is_verify: bool,
    n_seqs: usize,
) !MoePreRouterState {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const top_k: u32 = effectiveMoeTopk(self);
    const router_norm_flags: u32 = types.packQwen4RouterNormFlags(mc.norm_topk_prob, mc.moeRouterAlphaTrainedTopk());
    const n_exp: u32 = mc.n_routed_experts;

    var state = MoePreRouterState{};
    const want_lookahead = shouldUseMoeLookahead(self, l, m_tot, is_verify, n_seqs);
    var mlp_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    const use_hc_sharded = (w > 1) and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and ((m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32))));
    const use_hc_shard_up = use_hc_sharded and (self.w.sh.hc_sharded or self.hc_up_shard_enabled);
    var mlp_prequant = true;
    var mlp_skip_shat_f16 = true;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];
        if (!canUseFusedHcCombineNormQuantInj(rk, m_tot, lw.mlp_hc, use_hc_sharded)) {
            mlp_prequant = false;
            mlp_skip_shat_f16 = false;
            break;
        }
        if (!canUseHcUpShatI8(rk, m_tot, lw.mlp_hc, use_hc_sharded, use_hc_shard_up)) {
            mlp_skip_shat_f16 = false;
        }
    }
    const mlp_precomp_inj = mlp_prequant and (m_tot > 4) and (self.rankAt(0).w.layers[l].mlp_hc.inj.va != 0);
    var mlp_down_done = false;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];
        mlp_s_hat_vas[r] = rk.scratch.s_hat.va;
        mlp_down_vas[r] = lw.mlp_hc.down.va;
        mlp_down_i8_vas[r] = lw.mlp_hc.down_i8.va;
        mlp_down_sc_vas[r] = lw.mlp_hc.down_sc.va;
        mlp_inj_vas[r] = lw.mlp_hc.inj.va;
        mlp_up_vas[r] = lw.mlp_hc.up.va;
        mlp_up_i8_vas[r] = lw.mlp_hc.up_i8.va;
        mlp_up_sc_vas[r] = lw.mlp_hc.up_sc.va;
        mlp_out_vas[r] = rk.scratch.blk_in.va;
        if (mlp_prequant) {
            try submitHcCombineNormQuantInj(self, rk, &lw.mlp_hc, m_tot, mlp_skip_shat_f16, mlp_precomp_inj);
        } else if (canUseMetalHcCnDownFused(rk, w, m_tot, lw.mlp_hc.down.va, lw.mlp_hc.inj.va)) {
            try submitHcCombineNormDownSiluInj(self, rk, lw.mlp_hc.norm.va, lw.mlp_hc.down.va, lw.mlp_hc.down_i8.va, lw.mlp_hc.down_sc.va, lw.mlp_hc.inj.va);
            mlp_down_done = true;
        } else {
            try submitHcCombineNorm(self, rk, lw.mlp_hc.norm.va, rk.scratch.s_hat.va, m_tot);
        }
    }
    if (mlp_down_done) {
        const rk0 = self.rankAt(0);
        const lw0 = &rk0.w.layers[l];
        if (!lw0.moe.w13.needs_pair_quant and canUseMetalHcUpCopySQuantA8(rk0, lw0.moe.w13)) {
            state.early_fwht_blk_in_ready[0] = try submitHcUpCopySQuantA8(self, rk0, mlp_up_vas[0], mlp_up_i8_vas[0], mlp_up_sc_vas[0], mlp_out_vas[0], mlp_inj_vas[0] != 0, lw0.moe.w13);
            state.early_fwht_w13[0] = true;
        } else {
            try submitHcUpCopyS(self, rk0, mlp_up_vas[0], mlp_out_vas[0], mlp_inj_vas[0] != 0);
        }
    } else {
        const rk0 = self.rankAt(0);
        const lw0 = &rk0.w.layers[l];
        if (w == 1 and !mlp_prequant and !mlp_precomp_inj and !mlp_skip_shat_f16 and
            !lw0.moe.w13.needs_pair_quant and canUseMetalHcUpGateMixQuantA8M(rk0, m_tot, lw0.moe.w13))
        {
            try submitHcDownPhase(self, rk0, mlp_s_hat_vas[0], mlp_down_vas[0], mlp_down_i8_vas[0], mlp_down_sc_vas[0], mlp_inj_vas[0], m_tot, false, false, false, false);
            state.early_fwht_blk_in_ready[0] = try submitHcUpGateMixQuantA8M(self, rk0, mlp_s_hat_vas[0], mlp_up_vas[0], mlp_up_i8_vas[0], mlp_up_sc_vas[0], mlp_out_vas[0], m_tot, lw0.moe.w13);
            state.early_fwht_w13[0] = true;
        } else if (w == 1 and !mlp_prequant and !mlp_precomp_inj and !mlp_skip_shat_f16 and
            lw0.moe.w13.isV7() and v5InputQuantMatches(lw0.moe.sh_gate, lw0.moe.sh_up) and
            canUseMetalHcUpGateMixQuantV5M(rk0, m_tot, lw0.moe.sh_gate))
        {
            try submitHcDownPhase(self, rk0, mlp_s_hat_vas[0], mlp_down_vas[0], mlp_down_i8_vas[0], mlp_down_sc_vas[0], mlp_inj_vas[0], m_tot, false, false, false, false);
            try submitHcUpGateMixQuantV5M(self, rk0, mlp_s_hat_vas[0], mlp_up_vas[0], mlp_out_vas[0], m_tot, lw0.moe.sh_gate);
            state.sh_states[0] = .gate_up_mm_main;
        } else {
            try submitHcDownUpAllRanksOpt(self, w, m_tot, mlp_s_hat_vas[0..w], mlp_down_vas[0..w], mlp_down_i8_vas[0..w], mlp_down_sc_vas[0..w], mlp_inj_vas[0..w], mlp_up_vas[0..w], mlp_up_i8_vas[0..w], mlp_up_sc_vas[0..w], mlp_out_vas[0..w], mlp_prequant, mlp_precomp_inj, mlp_skip_shat_f16);
        }
    }
    try markRank0Phase(self, .hc_in, emit_phase, graph0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];

        const use_solospec_shared_router: bool =
            self.solospec_draft_active and
            self.solospec != null and
            self.solospec.?.cfg.moe_routing == .shared and
            n_exp <= abi.HIX2_SOLOSPEC_MAX_ROUTER_EXPERTS and
            m_tot <= abi.HIX2_SOLOSPEC_MAX_BLOCK and
            top_k <= 16 and
            (mc.moeRouterAlphaTrainedTopk() orelse 0) <= 64 and
            @as(u64, m_tot) * n_exp * 4 <= rk.scratch.r_out.size;

        if (self.w.expert_pager != null) {
            if (n_exp <= 512 and @as(u64, m_tot) * n_exp * 4 <= rk.scratch.r_out.size and (m_tot <= 16 or (H & 7) == 0)) {
                const use_rtr_sk32 = canUseMetalRouterNaxSk32(rk, m_tot, H, n_exp, use_solospec_shared_router);
                if (use_rtr_sk32) {
                    const rl = abi.Hix2Qwen4RouterLogitsArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .gate_w_va = lw.moe.gate.va,
                        .out_logits_va = rk.scratch.r_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .num_experts = n_exp,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.router_logits_nax_sk32.?, .{ (n_exp + 31) / 32, 32, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&rl), null, q_pipe);
                } else if (m_tot <= 32 or (H & 7) != 0) {
                    const rl = abi.Hix2Qwen4RouterLogitsArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .gate_w_va = lw.moe.gate.va,
                        .out_logits_va = rk.scratch.r_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .num_experts = n_exp,
                        .pad = 0,
                    };
                    if (rk.k.is_metal and m_tot >= 2 and m_tot <= 8 and rk.k.router_logits_m8 != null) {
                        try self.device.submitKernelEx(rk.q, rk.k.router_logits_m8.?, .{ (n_exp + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rl), null, q_pipe);
                    } else {
                        try self.device.submitKernelEx(rk.q, rk.k.router_logits, .{ (n_exp + 7) / 8, (m_tot + 3) / 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rl), null, q_pipe);
                    }
                } else {
                    const rtr_seg = [_]abi.Hix2DenseGemmSeg{.{
                        .x_va = rk.scratch.blk_in.va,
                        .w_va = lw.moe.gate.va,
                        .out_va = rk.scratch.r_out.va,
                        .g_begin = 0,
                        .g_end = 0,
                        .n_rows = n_exp,
                        .ldx = H,
                        .ldo = n_exp,
                        .out_f32 = 1,
                    }};
                    _ = try submitDenseExSplitK(self, rk, m_tot, H, &rtr_seg, null, q_pipe);
                }
                if (use_solospec_shared_router) {
                    const sr = abi.Hix2SoloSpecSharedRouterArgs{
                        .logits_va = rk.scratch.r_out.va,
                        .row_weights_va = self.solospec.?.ranks[r].row_weights_dev.va,
                        .out_ids_va = rk.scratch.rids.va,
                        .out_weights_va = rk.scratch.rwts.va,
                        .m_tokens = m_tot,
                        .num_experts = n_exp,
                        .top_k = top_k,
                        .norm_topk_prob = router_norm_flags,
                        .pad0 = 0,
                        .pad1 = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.solospec.router_shared_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sr), null, q_pipe);
                } else {
                    const rs = abi.Hix2Qwen4RouterSelectArgs{
                        .logits_va = rk.scratch.r_out.va,
                        .out_ids_va = rk.scratch.rids.va,
                        .out_weights_va = rk.scratch.rwts.va,
                        .m_tokens = m_tot,
                        .num_experts = n_exp,
                        .top_k = top_k,
                        .norm_topk_prob = router_norm_flags,
                        .pad = 0,
                        .pad2 = 0,
                    };
                    if (use_rtr_sk32) {
                        try self.device.submitKernelEx(rk.q, rk.k.router_select_batch_sk32.?, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
                    } else if (m_tot > 4) {
                        try self.device.submitKernelEx(rk.q, rk.k.router_select_batch, .{ (m_tot + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
                    } else {
                        try self.device.submitKernelEx(rk.q, rk.k.router_select, .{ m_tot, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
                    }
                }
            } else {
                const ra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = lw.moe.gate.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = router_norm_flags,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, chainOpts(q_pipe, rk.k.router_topk8_chain, m_tot));
            }
            try submitMoeAdaptiveSkipIfEnabled(self, rk, m_tot, top_k, q_pipe);
            if (want_lookahead) {
                const pra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = rk.w.layers[l + 1].moe.gate.va,
                    .out_ids_va = rk.scratch.pred_rids.va,
                    .out_weights_va = rk.scratch.pred_rwts.va,
                    .m_tokens = 1,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = router_norm_flags,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pra), null, chainOpts(q_par, rk.k.router_topk8_chain, 1));
            }
            const sh_matches_w13 = !lw.moe.w13.needs_pair_quant and lw.moe.w13.isFitq() and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.w13);
            if (!defer_shared_and_drain) {
                if (sh_matches_w13 and state.early_fwht_w13[r] and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.sh_up)) {
                    state.sh_states[r] = .gate_up_mm_main;
                } else {
                    try advanceSharedExpertEx(self, rk, &state.sh_states[r], lw.moe, m_tot, q_par, sh_matches_w13);
                }
                if (state.early_fwht_w13[r]) {
                    // Already fused into hc_up_copy_s_quant_a8 (rk.scratch.{x_i8,x_sc,x_sum}).
                } else if (sh_matches_w13) {
                    state.early_fwht_w13[r] = true;
                } else if (shouldRunPreRouterW13Quant(lw.moe.w13)) {
                    if (lw.moe.w13.isFitq()) {
                        try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, H, q_par);
                    } else if (lw.moe.w13.isGgml()) {
                        try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
                    } else {
                        try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_par);
                    }
                    state.early_fwht_w13[r] = true;
                }
                try self.device.submitBarrier(rk.q, &.{}, rk.drain_sig);
                while (state.sh_states[r] != .done) {
                    try advanceSharedExpert(self, rk, &state.sh_states[r], lw.moe, m_tot, q_pipe);
                }
                self.device.flushQueue(rk.q);
            }
        } else if (n_exp <= 512 and @as(u64, m_tot) * n_exp * 4 <= rk.scratch.r_out.size and (m_tot <= 16 or (H & 7) == 0) and (!rk.k.is_metal or rk.k.router_logits.symbol_ptr != 0)) {
            const use_rtr_sk32 = canUseMetalRouterNaxSk32(rk, m_tot, H, n_exp, use_solospec_shared_router);
            const rtr_opts = if (rk.k.is_metal and state.early_fwht_blk_in_ready[r]) q_par else q_pipe;
            if (use_rtr_sk32) {
                const rl = abi.Hix2Qwen4RouterLogitsArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = lw.moe.gate.va,
                    .out_logits_va = rk.scratch.r_out.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.router_logits_nax_sk32.?, .{ (n_exp + 31) / 32, 32, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&rl), null, rtr_opts);
            } else if (m_tot <= 32 or (H & 7) != 0) {
                const rl = abi.Hix2Qwen4RouterLogitsArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = lw.moe.gate.va,
                    .out_logits_va = rk.scratch.r_out.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .pad = 0,
                };
                if (rk.k.is_metal and m_tot >= 2 and m_tot <= 8 and rk.k.router_logits_m8 != null) {
                    try self.device.submitKernelEx(rk.q, rk.k.router_logits_m8.?, .{ (n_exp + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rl), null, rtr_opts);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.router_logits, .{ (n_exp + 7) / 8, (m_tot + 3) / 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rl), null, rtr_opts);
                }
            } else {
                const rtr_seg = [_]abi.Hix2DenseGemmSeg{.{
                    .x_va = rk.scratch.blk_in.va,
                    .w_va = lw.moe.gate.va,
                    .out_va = rk.scratch.r_out.va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = n_exp,
                    .ldx = H,
                    .ldo = n_exp,
                    .out_f32 = 1,
                }};
                _ = try submitDenseExSplitK(self, rk, m_tot, H, &rtr_seg, null, q_pipe);
            }
            const sh_matches_w13 = !lw.moe.w13.needs_pair_quant and lw.moe.w13.isFitq() and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.w13);
            if (sh_matches_w13 and state.early_fwht_w13[r] and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.sh_up)) {
                state.sh_states[r] = .gate_up_mm_main;
            } else {
                try advanceSharedExpertEx(self, rk, &state.sh_states[r], lw.moe, m_tot, q_par, sh_matches_w13);
            }
            if (state.early_fwht_w13[r]) {
                // Already fused into hc_up_copy_s_quant_a8 (rk.scratch.{x_i8,x_sc,x_sum}).
            } else if (sh_matches_w13) {
                state.early_fwht_w13[r] = true;
            } else if (shouldRunPreRouterW13Quant(lw.moe.w13)) {
                if (lw.moe.w13.isFitq()) {
                    try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, H, q_par);
                } else if (lw.moe.w13.isGgml()) {
                    try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
                } else {
                    try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_par);
                }
                state.early_fwht_w13[r] = true;
            }
            const rs = abi.Hix2Qwen4RouterSelectArgs{
                .logits_va = rk.scratch.r_out.va,
                .out_ids_va = rk.scratch.rids.va,
                .out_weights_va = rk.scratch.rwts.va,
                .m_tokens = m_tot,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = router_norm_flags,
                .pad = 0,
                .pad2 = 0,
            };
            if (use_solospec_shared_router) {
                const sr = abi.Hix2SoloSpecSharedRouterArgs{
                    .logits_va = rk.scratch.r_out.va,
                    .row_weights_va = self.solospec.?.ranks[r].row_weights_dev.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_tot,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = router_norm_flags,
                    .pad0 = 0,
                    .pad1 = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.solospec.router_shared_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sr), null, q_pipe);
            } else if (use_rtr_sk32) {
                try self.device.submitKernelEx(rk.q, rk.k.router_select_batch_sk32.?, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            } else if (m_tot > 4) {
                try self.device.submitKernelEx(rk.q, rk.k.router_select_batch, .{ (m_tot + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.router_select, .{ m_tot, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            }
            try submitMoeAdaptiveSkipIfEnabled(self, rk, m_tot, top_k, q_pipe);
            try advanceSharedExpert(self, rk, &state.sh_states[r], lw.moe, m_tot, q_par);
        } else {
            const ra = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = rk.scratch.blk_in.va,
                .gate_w_va = lw.moe.gate.va,
                .out_ids_va = rk.scratch.rids.va,
                .out_weights_va = rk.scratch.rwts.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = router_norm_flags,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, chainOpts(q_pipe, rk.k.router_topk8_chain, m_tot));
            try submitMoeAdaptiveSkipIfEnabled(self, rk, m_tot, top_k, q_pipe);
            const sh_matches_w13 = !lw.moe.w13.needs_pair_quant and lw.moe.w13.isFitq() and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.w13);
            if (sh_matches_w13 and state.early_fwht_w13[r] and v5InputQuantMatches(lw.moe.sh_gate, lw.moe.sh_up)) {
                state.sh_states[r] = .gate_up_mm_main;
            } else {
                try advanceSharedExpertEx(self, rk, &state.sh_states[r], lw.moe, m_tot, q_par, sh_matches_w13);
            }
            if (state.early_fwht_w13[r]) {
                // Already fused into hc_up_copy_s_quant_a8 (rk.scratch.{x_i8,x_sc,x_sum}).
            } else if (sh_matches_w13) {
                state.early_fwht_w13[r] = true;
            } else if (shouldRunPreRouterW13Quant(lw.moe.w13)) {
                if (lw.moe.w13.isFitq()) {
                    try submitFitqQuantA8(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, H, q_par);
                } else if (lw.moe.w13.isGgml()) {
                    try submitGgmlQuantA8(self, rk, rk.scratch.blk_in.va, rk.scratch.x_i8.va, rk.scratch.x_sc.va, rk.scratch.x_sum.va, m_tot, H, abi.HIX2_ACT_SWIGLU_NONE, H, q_par);
                } else {
                    try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_par);
                }
                state.early_fwht_w13[r] = true;
            }
        }
    }
    return state;
}

fn shouldRunPreRouterW13Quant(w13: types.V5WeightHandle) bool {
    return !w13.needs_pair_quant and !w13.isV7();
}

pub fn shouldUseMoeLookaheadForStep(
    enabled: bool,
    is_verify: bool,
    n_seqs: usize,
    m_tot: u32,
    l: usize,
    num_layers: usize,
) bool {
    if (!enabled or l + 1 >= num_layers) return false;
    return (m_tot == 1) or (is_verify and n_seqs == 1 and m_tot >= 1 and m_tot <= abi.HIX2_QWEN4_VERIFY_MAX_M);
}

fn shouldUseMoeLookahead(self: anytype, l: usize, m_tot: u32, is_verify: bool, n_seqs: usize) bool {
    if (!shouldUseMoeLookaheadForStep(self.cfg.moe_lookahead, is_verify, n_seqs, m_tot, l, self.w.layers.len)) return false;
    if (self.w.expert_pager) |*ep| {
        const n_exp: usize = @intCast(self.w.mc.n_routed_experts);
        if (ep.layerVramSlots(l + 1) * 4 < n_exp * 3) return false;
    }
    return true;
}

const PagedExpertsResult = enum {
    all_resident,
    need_sub_batches,
    hybrid_handled,
};

fn submitMoeAdaptiveSkipIfEnabled(
    self: anytype,
    rk: Qwen4RankView,
    m_tot: u32,
    top_k: u32,
    opts: hal.DispatchOpts,
) !void {
    if (rk.k.is_metal) return;
    if (self.cfg.moe_adaptive_skip != .auto) return;
    if (m_tot == 0 or top_k == 0 or top_k > moe_adaptive_skip.MAX_STATIC_TOPK) return;
    const kern = rk.k.moe_adaptive_skip orelse return error.MissingKernel;
    const args = moe_adaptive_skip.buildKernelArgs(
        .{ .mode = .auto },
        rk.scratch.rids.va,
        rk.scratch.rwts.va,
        0,
        m_tot,
        top_k,
    );
    try self.device.submitKernelEx(rk.q, kern, .{ (m_tot + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

fn preparePagedLayerExperts(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    is_verify: bool,
    n_seqs: usize,
    state: *MoePreRouterState,
) !PagedExpertsResult {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const top_k: u32 = effectiveMoeTopk(self);
    const pairs: u32 = m_tot * top_k;
    const want_lookahead = shouldUseMoeLookahead(self, l, m_tot, is_verify, n_seqs);
    const ep0 = &(self.w.expert_pager.?);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        try self.device.waitSignal(rk.q, rk.drain_sig, 10_000_000_000);
    }
    try self.device.copyD2H(std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.scratch_arena.buf, self.scratch.rids.offset);
    if (want_lookahead) {
        try self.device.copyD2H(std.mem.sliceAsBytes(self.host_pred_rids[0..top_k]), self.scratch_arena.buf, self.scratch.pred_rids.offset);
    }

    if (!self.cfg.enforce_zero_eager_decode) {
        if (try trySubmitHybridCpuTailLayer(self, l, m_tot, pairs, want_lookahead, state.sh_states[0..w], &state.early_fwht_w13)) {
            return .hybrid_handled;
        }
    }

    const try_hybrid = (!self.cfg.enforce_zero_eager_decode) and (self.cpu_tail == null) and (w == 1) and (m_tot == 1) and (top_k <= 16) and
        (self.moe_cpu_pool != null) and (self.moe_cpu_vt != null) and
        (self.moe_cold_ws != null) and (self.moe_hybrid_host_buf != null) and
        (!self.rankAt(0).w.layers[l].moe.w13.isV6()) and (!self.rankAt(0).w.layers[l].moe.w13.isV7()) and (!self.rankAt(0).w.layers[l].moe.w13.isGgml()) and (!self.rankAt(0).w.layers[l].moe.w13.isFitq());

    if (try_hybrid) {
        const rk = self.rankAt(0);
        const lw = &rk.w.layers[l];
        ep0.pollLayerCompletions(l);

        const route = ep0.partitionHybridRoute(l, self.host_rids[0..top_k]);
        const n_gpu = route.n_gpu;
        const n_cold = route.n_cold;

        // Disk staging for GPU misses can reclaim clean unpinned RAM slabs, so use the
        // ordinary batched GPU path whenever any routed expert needs disk staging.
        if (n_cold > 0 and !route.has_disk_miss) {
            const hyb_buf = self.moe_hybrid_host_buf.?;
            const hp = hyb_buf.host_ptr.?;
            const h_bytes: usize = @as(usize, H) * 2;
            const blk_host_bytes = hp[0..h_bytes];
            const cold_out_off = std.mem.alignForward(usize, h_bytes + 64, 64);
            const cold_out_u16: [*]u16 = @ptrCast(@alignCast(hp + cold_out_off));

            var orig_rwts: [16]f32 = undefined;
            try self.device.copyD2H(blk_host_bytes, rk.scratch_arena.buf, rk.scratch.blk_in.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(orig_rwts[0..top_k]), rk.scratch_arena.buf, rk.scratch.rwts.offset);

            if (n_gpu > 0) {
                const gpu_uniq_n = types.dedupU32Into(route.gpu_eids[0..n_gpu], self.host_uniq_eids);
                try ep0.prepareLayerExpertsEx(l, self.host_uniq_eids[0..gpu_uniq_n], rk.q, false);

                var re_rids: [16]u32 = undefined;
                var re_rwts: [16]f32 = undefined;
                for (0..n_gpu) |gi| {
                    re_rids[gi] = route.gpu_eids[gi];
                    re_rwts[gi] = orig_rwts[route.gpu_orig_k[gi]];
                }
                for (0..n_cold) |ci| {
                    re_rids[n_gpu + ci] = route.cold_eids[ci];
                    re_rwts[n_gpu + ci] = orig_rwts[route.cold_orig_k[ci]];
                }
                const pairs_bytes: usize = @as(usize, top_k) * 4;
                const rwts_rel = rk.scratch.rwts.offset -| rk.scratch.rids.offset;
                const pack_span = rwts_rel + pairs_bytes;
                const can_pack_rr = (rk.scratch.rwts.offset > rk.scratch.rids.offset) and
                    (rk.scratch.rwts.offset == std.mem.alignForward(usize, rk.scratch.rids.offset + rk.scratch.rids.size, 256)) and
                    (pack_span <= 4096) and (cold_out_off + pack_span <= hyb_buf.size);
                if (can_pack_rr) {
                    const pack_slice = hp[cold_out_off .. cold_out_off + pack_span];
                    @memset(pack_slice, 0);
                    @memcpy(pack_slice[0..pairs_bytes], std.mem.sliceAsBytes(re_rids[0..top_k]));
                    @memcpy(pack_slice[rwts_rel .. rwts_rel + pairs_bytes], std.mem.sliceAsBytes(re_rwts[0..top_k]));
                    try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, pack_slice);
                } else {
                    try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(re_rids[0..top_k]));
                    try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rwts.offset, std.mem.sliceAsBytes(re_rwts[0..top_k]));
                }
                try submitRoutedMoe(
                    self,
                    rk,
                    lw,
                    rk.scratch.blk_in.va,
                    rk.scratch.rids.va,
                    rk.scratch.r_out.va,
                    1,
                    @intCast(n_gpu),
                    &state.sh_states[0],
                    state.early_fwht_w13[0],
                    false,
                );
                self.device.flushQueue(rk.q);
            } else {
                ep0.unpinLayer(l);
                var re_rwts: [16]f32 = undefined;
                for (0..n_cold) |ci| {
                    re_rwts[ci] = orig_rwts[route.cold_orig_k[ci]];
                }
                try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rwts.offset, std.mem.sliceAsBytes(re_rwts[0..top_k]));
                while (state.sh_states[0] != .done) {
                    try advanceSharedExpert(self, rk, &state.sh_states[0], lw.moe, 1, q_pipe);
                }
                self.device.flushQueue(rk.q);
            }

            if (want_lookahead) {
                try ep0.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
            }

            var specs: [16]cpu_moe.ColdKFirstExpertSpec = undefined;
            for (0..n_cold) |ci| {
                const meta = ep0.getExpertMeta(l, route.cold_eids[ci]);
                const slab_va: u64 = @intFromPtr(route.cold_slabs[ci].ptr);
                specs[ci] = .{
                    .d13 = meta.makeDescW13(slab_va),
                    .d2 = meta.makeDescW2(slab_va),
                };
            }
            const blk_host_u16: [*]const u16 = @ptrCast(@alignCast(hp));
            cpu_moe.computeColdExpertsHi2V5KFirst(
                self.moe_cpu_pool.?,
                self.moe_cpu_vt.?,
                blk_host_u16,
                specs[0..n_cold],
                &(self.moe_cold_ws.?),
                cold_out_u16,
            );

            const cold_bytes = @as(usize, n_cold) * h_bytes;
            const r_out_off = rk.scratch.r_out.offset + @as(usize, n_gpu) * h_bytes;
            try self.device.copyH2D(rk.scratch_arena.buf, r_out_off, hp[cold_out_off .. cold_out_off + cold_bytes]);

            for (0..n_cold) |ci| {
                _ = try ep0.recordColdMissAndMaybePromote(l, route.cold_eids[ci], self.cfg.moe_cpu_promote_hits);
            }
            return .hybrid_handled;
        }
    }

    const uniq_n = types.dedupU32Into(self.host_rids[0..pairs], self.host_uniq_eids);
    const slot_budget = ep0.layerVramSlots(l);
    if (uniq_n <= slot_budget) {
        const is_scan = (m_tot > 12) and !is_verify;
        var handles: [abi.HIX2_TP_MAX_WORLD]expert_pager.PrepareHandle = undefined;
        var started: usize = 0;
        errdefer for (0..started) |ri| self.rankAt(ri).w.expert_pager.?.unpinLayer(l);
        for (0..w) |r| {
            var ep_r = &(self.rankAt(r).w.expert_pager.?);
            handles[r] = try ep_r.beginPrepareLayerExpertsEx(l, self.host_uniq_eids[0..uniq_n], is_scan);
            started += 1;
        }
        started = 0;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            var ep_r = &(rk.w.expert_pager.?);
            try ep_r.finishPrepareLayerExperts(handles[r], rk.q);
        }
        // Kick L+1 lookahead only after all ranks have queued their layer-L waits.
        if (want_lookahead) {
            for (0..w) |r| {
                var ep_r = &(self.rankAt(r).w.expert_pager.?);
                try ep_r.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
            }
        }
        return .all_resident;
    }
    if (self.solospec_draft_active and slot_budget > 0) {
        const n_exp: u32 = mc.n_routed_experts;
        const ne: usize = @intCast(n_exp);
        const draft_rwts = try self.allocator.alloc(f32, pairs);
        defer self.allocator.free(draft_rwts);
        try self.device.copyD2H(std.mem.sliceAsBytes(draft_rwts), self.scratch_arena.buf, self.scratch.rwts.offset);
        const res_mask = try self.allocator.alloc(bool, ne);
        defer self.allocator.free(res_mask);
        for (0..ne) |ei| res_mask[ei] = ep0.isExpertResidentInVram(l, @intCast(ei));
        const kept_n = try solospec_adapter.buildLossyBlockExpertUnion(
            self.allocator,
            self.host_rids[0..pairs],
            draft_rwts,
            m_tot,
            top_k,
            n_exp,
            slot_budget,
            res_mask,
            self.host_uniq_eids,
        );
        if (kept_n > 0) {
            var handles: [abi.HIX2_TP_MAX_WORLD]expert_pager.PrepareHandle = undefined;
            var started: usize = 0;
            errdefer for (0..started) |ri| self.rankAt(ri).w.expert_pager.?.unpinLayer(l);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(self.host_rids[0..pairs]));
                try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rwts.offset, std.mem.sliceAsBytes(draft_rwts));
                handles[r] = try rk.w.expert_pager.?.beginPrepareLayerExpertsEx(l, self.host_uniq_eids[0..kept_n], false);
                started += 1;
            }
            started = 0;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try rk.w.expert_pager.?.finishPrepareLayerExperts(handles[r], rk.q);
            }
            return .all_resident;
        }
    }
    return .need_sub_batches;
}

fn finishLayerMoePostRouter(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    sub_out_vas: *const [abi.HIX2_TP_MAX_WORLD]u64,
    is_last_layer: bool,
    next_has_ple: bool,
    next_attn_norm_va: u64,
    emit_phase: bool,
    graph0: ?*aql_graph.AqlGraph,
    steer_ctx: SteerStepCtx,
    io_slot: u8,
    state: *MoePreRouterState,
    paged_res: PagedExpertsResult,
) !NextHcReady {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const top_k: u32 = effectiveMoeTopk(self);
    const n_exp: u32 = mc.n_routed_experts;
    const num_layers = self.w.layers.len;
    const pairs: u32 = m_tot * top_k;
    const use_hc_sharded = (w > 1) and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and ((m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32))));
    const use_hc_shard_up = use_hc_sharded and (self.w.sh.hc_sharded or self.hc_up_shard_enabled);

    switch (paged_res) {
        .hybrid_handled => {
            // Hybrid step already launched GPU resident experts and staged CPU cold outputs into r_out.
        },
        .need_sub_batches => {
            const pairs_usize: usize = @intCast(pairs);
            const is_ep_q = self.rankAt(0).w.sh.moe_ep;
            if (is_ep_q and w > 1) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const lw = &rk.w.layers[l];
                    const ep_r = &(rk.w.expert_pager.?);
                    const slot_budget = ep_r.layerVramSlots(l);
                    const plan = expert_pager.planResidentFirstWaves(
                        ep_r,
                        l,
                        self.host_rids[0..pairs_usize],
                        n_exp,
                        rk.w.sh.moe_ep_world,
                        rk.w.sh.moe_ep_rank,
                        self.host_uniq_eids,
                    );
                    var w_start: usize = 0;
                    var wave_idx: usize = 0;
                    while (w_start < plan.uniq_n) {
                        const w_end = @min(plan.uniq_n, w_start + slot_budget);
                        const active_n = expert_pager.buildWaveRids(
                            self.host_rids[0..pairs_usize],
                            self.host_wave_rids[0..pairs_usize],
                            self.host_uniq_eids[w_start..w_end],
                            n_exp,
                            rk.w.sh.moe_ep_world,
                            rk.w.sh.moe_ep_rank,
                        );
                        if (active_n > 0) {
                            const more_waves = (w_end < plan.uniq_n);
                            try submitQwen4ExpertWave(
                                self,
                                rk,
                                lw,
                                l,
                                m_tot,
                                pairs,
                                @intCast(active_n),
                                self.host_uniq_eids[w_start..w_end],
                                self.host_wave_rids[0..pairs_usize],
                                if (wave_idx == 0) &state.sh_states[r] else null,
                                (wave_idx == 0) and state.early_fwht_w13[r],
                                true,
                            );
                            _ = more_waves;
                            wave_idx += 1;
                        }
                        w_start = w_end;
                    }
                    // Restore unmasked router IDs on EP ranks so moe_combine_ep and deferred W2 unrot see all local experts.
                    try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(self.host_rids[0..pairs_usize]));
                    if (shouldDeferWaveW2UnrotHandle(lw.moe.w2) and !canUseFitqUnrotReduce(rk, lw, m_tot, H)) {
                        const ep_bits: u32 = (@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16);
                        try submitRoutedW2Unrot(self, rk, lw, rk.scratch.rids.va, rk.scratch.r_out.va, pairs, H, ep_bits);
                    }
                }
            } else {
                const ep0 = &(self.w.expert_pager.?);
                const slot_budget = ep0.layerVramSlots(l);
                const plan = expert_pager.planResidentFirstWaves(
                    ep0,
                    l,
                    self.host_rids[0..pairs_usize],
                    n_exp,
                    1,
                    0,
                    self.host_uniq_eids,
                );
                // Preserve the full `slot_budget` per wave (never halve capacity, which doubles
                // waves and evicts warm slots across waves/chunks on PCIe-bound MoE layers).
                const n_waves: usize = if (slot_budget > 0) (plan.uniq_n + slot_budget - 1) / slot_budget else 0;
                const use_batched_rids = (n_waves >= 2) and (n_waves <= 64) and (pairs_usize > 0) and
                    (n_waves * pairs_usize <= self.host_wave_rids.len) and
                    (n_waves * pairs_usize * 4 <= self.rankAt(0).scratch.rids.size);
                var batched_active_n: [64]usize = @splat(0);
                if (use_batched_rids) {
                    var b_start: usize = 0;
                    var b_idx: usize = 0;
                    while (b_start < plan.uniq_n) : (b_idx += 1) {
                        const b_end = @min(plan.uniq_n, b_start + slot_budget);
                        batched_active_n[b_idx] = expert_pager.buildWaveRids(
                            self.host_rids[0..pairs_usize],
                            self.host_wave_rids[b_idx * pairs_usize ..][0..pairs_usize],
                            self.host_uniq_eids[b_start..b_end],
                            n_exp,
                            1,
                            0,
                        );
                        b_start = b_end;
                    }
                    const total_bytes = n_waves * pairs_usize * 4;
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(self.host_wave_rids[0 .. n_waves * pairs_usize])[0..total_bytes]);
                    }
                }
                var w_start: usize = 0;
                var raw_wave_idx: usize = 0;
                var wave_idx: usize = 0;
                while (w_start < plan.uniq_n) : (raw_wave_idx += 1) {
                    const w_end = @min(plan.uniq_n, w_start + slot_budget);
                    const active_n = if (use_batched_rids)
                        batched_active_n[raw_wave_idx]
                    else
                        expert_pager.buildWaveRids(
                            self.host_rids[0..pairs_usize],
                            self.host_wave_rids[0..pairs_usize],
                            self.host_uniq_eids[w_start..w_end],
                            n_exp,
                            1,
                            0,
                        );
                    if (active_n > 0) {
                        const more_waves = (w_end < plan.uniq_n);
                        var handles: [abi.HIX2_TP_MAX_WORLD]expert_pager.PrepareHandle = undefined;
                        var started: usize = 0;
                        errdefer for (0..started) |ri| self.rankAt(ri).w.expert_pager.?.unpinLayer(l);
                        for (0..w) |r| {
                            var ep_r = &(self.rankAt(r).w.expert_pager.?);
                            handles[r] = try ep_r.beginPrepareLayerExpertsEx(l, self.host_uniq_eids[w_start..w_end], true);
                            started += 1;
                        }
                        started = 0;
                        for (0..w) |r| {
                            const rk = self.rankAt(r);
                            const lw = &rk.w.layers[l];
                            var ep_r = &(rk.w.expert_pager.?);
                            try ep_r.finishPrepareLayerExperts(handles[r], rk.q);
                            const wave_rids_va: u64 = if (use_batched_rids)
                                (rk.scratch.rids.va + @as(u64, raw_wave_idx * pairs_usize * 4))
                            else blk_u: {
                                try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(self.host_wave_rids[0..pairs_usize]));
                                break :blk_u rk.scratch.rids.va;
                            };
                            try submitRoutedMoeWave(
                                self,
                                rk,
                                lw,
                                rk.scratch.blk_in.va,
                                wave_rids_va,
                                rk.scratch.r_out.va,
                                m_tot,
                                pairs,
                                @intCast(active_n),
                                @intCast(w_end - w_start),
                                if (wave_idx == 0) &state.sh_states[r] else null,
                                (wave_idx == 0) and state.early_fwht_w13[r],
                                shouldDeferWaveW2UnrotHandle(lw.moe.w2),
                                false,
                            );
                            if (more_waves) {
                                try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                                self.device.flushQueue(rk.q);
                            }
                        }
                        if (more_waves) {
                            for (0..w) |r| {
                                const rk = self.rankAt(r);
                                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                            }
                        }
                        wave_idx += 1;
                    }
                    w_start = w_end;
                }
                if (wave_idx > 0) {
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        const lw = &rk.w.layers[l];
                        if (shouldDeferWaveW2UnrotHandle(lw.moe.w2)) {
                            if (lw.moe.w2.isV6() or lw.moe.w2.isFitq() or use_batched_rids) {
                                if (!use_batched_rids) {
                                    // Unbatched waves reuse scratch.rids; wait for the last wave before restoring host_rids.
                                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                                    try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                                }
                                try self.device.copyH2D(rk.scratch_arena.buf, rk.scratch.rids.offset, std.mem.sliceAsBytes(self.host_rids[0..pairs_usize]));
                            }
                            if (!canUseFitqUnrotReduce(rk, lw, m_tot, H)) {
                                try submitRoutedW2Unrot(self, rk, lw, rk.scratch.rids.va, rk.scratch.r_out.va, pairs, H, 0);
                            }
                        }
                    }
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                while (state.sh_states[r] != .done) {
                    try advanceSharedExpert(self, rk, &state.sh_states[r], lw.moe, m_tot, q_pipe);
                }
            }
        },
        .all_resident => {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                const defer_w2_unrot = canDeferW2Unrot(w, false, rk, lw, H, top_k) or canUseFitqUnrotReduce(rk, lw, m_tot, H);
                try submitRoutedMoe(self, rk, lw, rk.scratch.blk_in.va, rk.scratch.rids.va, rk.scratch.r_out.va, m_tot, pairs, &state.sh_states[r], state.early_fwht_w13[r], defer_w2_unrot);
            }
        },
    }

    const steer_ffn_here = steer_ctx.active and self.steer.?.plan.hook_point == .ffn_out_pre_residual and self.steer.?.ranks[0].isLayerActive(@intCast(l));
    if (w == 1 and !steer_ffn_here and !self.k.is_metal) {
        const rk = self.rankAt(0);
        const lw = &rk.w.layers[l];
        const use_fitq_ur = (paged_res != .hybrid_handled) and canUseFitqUnrotReduce(rk, lw, m_tot, H);
        if (use_fitq_ur) {
            try submitFitqMoeUnrotReduce(self, rk, lw, m_tot, top_k, H);
        }
        const next_norm: u64 = if (!next_has_ple) next_attn_norm_va else 0;
        const mhcna = abi.Hix2Qwen4MoeHcCombineNormArgs{
            .x_va = rk.scratch.blk_in.va,
            .routed_outs_va = if (use_fitq_ur) rk.scratch.gu.va else rk.scratch.r_out.va,
            .shared_out_va = rk.scratch.sh_out.va,
            .shared_gate_w_va = lw.moe.sh_gate_w.va,
            .router_wts_va = if (use_fitq_ur) 0 else rk.scratch.rwts.va,
            .inj_logits_va = rk.scratch.hc_inj.va,
            .s_io_va = rk.scratch.s.va,
            .next_norm_w_va = next_norm,
            .s_hat_out_va = rk.scratch.s_hat.va,
            .m_tokens = m_tot,
            .hidden_size = H,
            .top_k = if (use_fitq_ur) 1 else top_k,
            .hc_count = HC,
            .inv_hc = inv_hc,
            .eps = mc.rms_norm_eps,
        };
        const simd_cnt = self.device.simdCount(rk.dev_idx);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        const waves_per_cta: u32 = 8;
        const min_waves: u32 = 3;
        const tiles: u32 = 1;
        const use_prefill_combine = (m_tot > 32) and
            (H <= 4096 and (H & 7) == 0 and top_k <= 16 and HC <= 4) and
            (@as(u64, m_tot) * tiles * waves_per_cta >= @as(u64, cu_count) * min_waves);
        if (use_prefill_combine) {
            try self.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm_prefill, .{ m_tot * tiles, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
        }
        return computeLayerMoeNextHcReady(self, l, m_tot, w, is_last_layer, next_has_ple, next_attn_norm_va, steer_ctx);
    } else {
        const fuse_next_norm_pre = if (w == 1)
            (!next_has_ple and next_attn_norm_va != 0)
        else
            ((l + 1 < num_layers) and !next_has_ple and (next_attn_norm_va != 0));
        if (w == 1 and !steer_ffn_here and fuse_next_norm_pre and (l + 1 < self.rankAt(0).w.layers.len)) {
            const rk = self.rankAt(0);
            const lw = &rk.w.layers[l];
            const use_fitq_ur = (paged_res != .hybrid_handled) and canUseFitqUnrotReduce(rk, lw, m_tot, H);
            const next_hc = &rk.w.layers[l + 1].attn_hc;
            const routed_va = if (use_fitq_ur) rk.scratch.gu.va else rk.scratch.r_out.va;
            const can_fuse_mc_hc = !use_fitq_ur and !rk.w.sh.moe_ep and
                rk.k.moe_combine_hc_cn_down_fused != null and
                top_k > 0 and top_k <= 16 and
                canUseMetalHcCnDownFused(rk, w, m_tot, next_hc.down.va, next_hc.inj.va) and
                (((rk.scratch.blk_in.va | routed_va | rk.scratch.sh_out.va | lw.moe.sh_gate_w.va) & 15) == 0);
            if (can_fuse_mc_hc) {
                try submitMoeCombineHcCnDownSiluInj(
                    self,
                    rk,
                    rk.scratch.blk_in.va,
                    routed_va,
                    rk.scratch.sh_out.va,
                    lw.moe.sh_gate_w.va,
                    rk.scratch.rwts.va,
                    top_k,
                    next_attn_norm_va,
                    next_hc.down.va,
                    next_hc.down_i8.va,
                    next_hc.down_sc.va,
                    next_hc.inj.va,
                );
                try markRank0Phase(self, .moe, emit_phase, graph0);
                return .{ .s_hat = true, .s_hat_i8 = false, .inj = false, .s_hat_skip_f16 = false, .down_done = true };
            }
        }
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lw = &rk.w.layers[l];
            const use_fitq_ur = (paged_res != .hybrid_handled) and canUseFitqUnrotReduce(rk, lw, m_tot, H);
            if (use_fitq_ur) {
                try submitFitqMoeUnrotReduce(self, rk, lw, m_tot, top_k, H);
            }
            if (rk.w.sh.moe_ep) {
                if (canDeferW2Unrot(w, paged_res == .need_sub_batches, rk, lw, H, top_k)) {
                    const is_v6_w2 = lw.moe.w2.isV6();
                    const mcu_ep = abi.Hix2Qwen4MoeUnrotCombineEpArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .routed_outs_va = rk.scratch.r_out.va,
                        .shared_out_va = rk.scratch.sh_out.va,
                        .shared_gate_w_va = lw.moe.sh_gate_w.va,
                        .router_wts_va = rk.scratch.rwts.va,
                        .router_ids_va = rk.scratch.rids.va,
                        .w2_descs_va = if (is_v6_w2) lw.moe.w2.descs.va else lw.moe.w2.desc0.row_off,
                        .out_va = rk.scratch.sub_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .ep_world = rk.w.sh.moe_ep_world,
                        .ep_rank = rk.w.sh.moe_ep_rank,
                    };
                    try self.device.submitKernelEx(rk.q, if (is_v6_w2) rk.k.moe_unrot_combine_ep else rk.k.moe_unrot_combine_ep_v5, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mcu_ep), null, q_pipe);
                } else {
                    const mca_ep = abi.Hix2Qwen4MoeCombineEpArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .routed_outs_va = if (use_fitq_ur) rk.scratch.gu.va else rk.scratch.r_out.va,
                        .shared_out_va = rk.scratch.sh_out.va,
                        .shared_gate_w_va = lw.moe.sh_gate_w.va,
                        .router_wts_va = if (use_fitq_ur) 0 else rk.scratch.rwts.va,
                        .router_ids_va = if (use_fitq_ur) 0 else rk.scratch.rids.va,
                        .out_va = rk.scratch.sub_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .top_k = if (use_fitq_ur) 1 else top_k,
                        .expert_mod = n_exp,
                        .ep_world = rk.w.sh.moe_ep_world,
                        .ep_rank = rk.w.sh.moe_ep_rank,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.moe_combine_ep, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca_ep), null, chainOpts(q_pipe, rk.k.moe_combine_ep_chain, m_tot));
                }
            } else {
                const mca = abi.Hix2Qwen4MoeCombineArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = if (use_fitq_ur) rk.scratch.gu.va else rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = lw.moe.sh_gate_w.va,
                    .router_wts_va = if (use_fitq_ur) 0 else rk.scratch.rwts.va,
                    .out_va = rk.scratch.sub_out.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .top_k = if (use_fitq_ur) 1 else top_k,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.moe_combine, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null, chainOpts(q_pipe, rk.k.moe_combine_chain, m_tot));
            }
        }
        try markRank0Phase(self, .moe, emit_phase, graph0);
        if (w > 1) {
            try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
            try markRank0Phase(self, .all_reduce, emit_phase, graph0);
        }
        if (steer_ffn_here) {
            try submitSteerSite(self, steer_ctx, l, m_tot, w, true, io_slot);
        }
        const fuse_next_norm = if (w == 1)
            (!next_has_ple and next_attn_norm_va != 0)
        else
            ((l + 1 < num_layers) and !next_has_ple and (next_attn_norm_va != 0));
        var next_prequant = fuse_next_norm and (l + 1 < num_layers);
        var next_skip_shat_f16 = next_prequant;
        if (next_prequant) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const next_hc = rk.w.layers[l + 1].attn_hc;
                if (!canUseFusedHcCombineNormQuantInj(rk, m_tot, next_hc, use_hc_sharded)) {
                    next_prequant = false;
                    next_skip_shat_f16 = false;
                    break;
                }
                if (!canUseHcUpShatI8(rk, m_tot, next_hc, use_hc_sharded, use_hc_shard_up)) {
                    next_skip_shat_f16 = false;
                }
            }
        }
        const next_precomp_inj = next_prequant and (m_tot > 4) and (self.rankAt(0).w.layers[l + 1].attn_hc.inj.va != 0);
        var next_down_done = false;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (next_prequant) {
                const next_hc = &rk.w.layers[l + 1].attn_hc;
                try submitHcCombineNormQuantInj(self, rk, next_hc, m_tot, next_skip_shat_f16, next_precomp_inj);
            } else if (fuse_next_norm) {
                const norm_w_va = if (w == 1) next_attn_norm_va else rk.w.layers[l + 1].attn_hc.norm.va;
                if (!next_has_ple and l + 1 < rk.w.layers.len and canUseMetalHcCnDownFused(rk, w, m_tot, rk.w.layers[l + 1].attn_hc.down.va, rk.w.layers[l + 1].attn_hc.inj.va)) {
                    const next_hc = &rk.w.layers[l + 1].attn_hc;
                    try submitHcCombineNormDownSiluInj(self, rk, norm_w_va, next_hc.down.va, next_hc.down_i8.va, next_hc.down_sc.va, next_hc.inj.va);
                    next_down_done = true;
                } else {
                    try submitHcCombineNorm(self, rk, norm_w_va, rk.scratch.s_hat.va, m_tot);
                }
            } else {
                try submitHcCombine(self, rk, m_tot);
            }
        }
        return .{ .s_hat = fuse_next_norm, .s_hat_i8 = next_prequant, .inj = next_precomp_inj, .s_hat_skip_f16 = next_skip_shat_f16, .down_done = next_down_done };
    }
}

fn checkMetalMoeGuards(self: anytype, w: usize) !void {
    if (!self.k.is_metal) return;
    if (w != 1 or self.tp_world != 1) return error.UnsupportedMetalQwen4Tp;
    if (self.w.expert_pager != null) return error.UnsupportedMetalQwen4ExpertPager;
    if (self.w.mc.n_routed_experts > 512) return error.UnsupportedMetalQwen4MoeExperts;
    if (self.w.mc.moeRouterAlphaTrainedTopk() != null) return error.UnsupportedMetalQwen4RouterAlphaK;
}

pub fn submitLayerMoe(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    sub_out_vas: *const [abi.HIX2_TP_MAX_WORLD]u64,
    is_last_layer: bool,
    next_has_ple: bool,
    next_attn_norm_va: u64,
    emit_phase: bool,
    graph0: ?*aql_graph.AqlGraph,
    steer_ctx: SteerStepCtx,
    io_slot: u8,
    is_verify: bool,
    n_seqs: usize,
) !NextHcReady {
    try checkMetalMoeGuards(self, w);
    var state = try submitLayerMoePreRouter(self, l, m_tot, w, emit_phase, graph0, false, is_verify, n_seqs);
    const paged_res: PagedExpertsResult = if (self.w.expert_pager != null)
        try preparePagedLayerExperts(self, l, m_tot, w, is_verify, n_seqs, &state)
    else
        .all_resident;
    return finishLayerMoePostRouter(self, l, m_tot, w, sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, emit_phase, graph0, steer_ctx, io_slot, &state, paged_res);
}

pub fn waitPleTimed(self: anytype, ple_async_active: *bool) !u64 {
    if (!ple_async_active.*) return 0;
    ple_async_active.* = false;
    self.ple_job_pending = false;
    const pw0: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
    try self.ple_worker.waitDone();
    return if (self.prof != null) (prof_mod.nowMonotonicNs() -| pw0) else 0;
}

fn finishProfBatchStep(
    p: *prof_mod.ProfSession,
    self: anytype,
    items: []const types.BatchSeqItem,
    t0_ns: u64,
    gpu_dt: u64,
    graph_replayed: bool,
    ple_ns: u64,
) void {
    var n_dec: usize = 0;
    var n_pf: usize = 0;
    var pf_toks: usize = 0;
    for (items) |it| {
        if (it.tokens.len == 1 and it.do_sample) {
            n_dec += 1;
        } else {
            n_pf += 1;
            pf_toks += it.tokens.len;
        }
    }
    _ = self;
    p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, gpu_dt, n_dec, n_pf, pf_toks, false, graph_replayed, false, ple_ns);
}

const ReplaySigMode = enum { none, step_sig, drain_sig };

pub const CapturePatchData = struct {
    pos: []const u32,
    tok_len: []const u32,
    rand: []const f32,
    temp: []const f32,
    top_p: []const f32,
    top_k: []const u32,
    rope_delta: []const i32,
    ple_async_active: bool,
    ple_buf_used: u8,
    ple_e_stride: usize,
    base_bank: u32 = 0,
    glp_alphas_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    glp_masks_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    pp_seq: u32 = 0,
    pp_slot: u32 = 0,
    pp_in_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    pp_in_flag_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    pp_out_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    pp_out_flag_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
};

inline fn recordPpHandoffPatches(g: *aql_graph.AqlGraph, is_out: bool, is_wait: bool) !void {
    const dir_idx: u16 = if (is_out) 1 else 0;
    try g.recordPatch(0, @offsetOf(abi.Hix2PpHandoffArgs, "seq"), .pp_seq_u32);
    try g.recordPatch(0, @offsetOf(abi.Hix2PpHandoffArgs, "slot"), .pp_slot_u32);
    const stage_off: usize = if (is_wait)
        @offsetOf(abi.Hix2PpHandoffArgs, "src_va")
    else
        @offsetOf(abi.Hix2PpHandoffArgs, "dst_stage_va");
    const flag_off: usize = if (is_wait)
        @offsetOf(abi.Hix2PpHandoffArgs, "local_flag_va")
    else
        @offsetOf(abi.Hix2PpHandoffArgs, "dst_flag_va");
    try g.recordPatch(dir_idx, stage_off, .pp_stage_va_u64);
    try g.recordPatch(dir_idx, flag_off, .pp_flag_va_u64);
}

inline fn hasPeerMappedPpOut0(self: anytype) bool {
    if (comptime !@hasField(@TypeOf(self.*), "pp_out")) return false;
    if (self.pp_out[0]) |pp_ret| return pp_ret.peer_mapped;
    return false;
}

fn submitPpTokenWritebackIfConfigured(
    self: anytype,
    rk0_q: hal.QueueHandle,
    out_tok_base_va: u64,
    n_sample: u32,
    opts: hal.DispatchOpts,
    active_capture: bool,
    active_graph0: ?*aql_graph.AqlGraph,
) !bool {
    if (comptime !@hasField(@TypeOf(self.*), "pp_out")) return false;
    if (self.pp_out[0]) |pp_ret| {
        if (!pp_ret.peer_mapped) return error.Unsupported;
        const pp_seq_wb: u32 = if (comptime @hasField(@TypeOf(self.*), "pp_seq"))
            (if (self.pp_seq == 0) 1 else self.pp_seq)
        else
            1;
        if (comptime @hasField(@TypeOf(self.*), "device")) {
            try pp_ret.submitTokenWritebackOn(self.device, rk0_q, pp_seq_wb, out_tok_base_va, n_sample, opts);
        } else {
            try pp_ret.submitTokenWriteback(rk0_q, pp_seq_wb, out_tok_base_va, n_sample, opts);
        }
        if (active_capture) {
            if (active_graph0) |g| try recordPpHandoffPatches(g, true, false);
        }
        return true;
    }
    return false;
}

inline fn splitPreSegIndex(l: usize, layer_start: usize) usize {
    return 2 * (l - layer_start);
}

const PpChannelPresence = struct {
    has_in: bool,
    has_out: bool,
};

fn validatePpStageChannels(
    self: anytype,
    w: usize,
    pp_stage: pp_plan.StageSlice,
) !PpChannelPresence {
    var has_in = false;
    if (comptime @hasField(@TypeOf(self.*), "pp_in")) {
        for (0..w) |r| {
            if (self.pp_in[r] != null) has_in = true;
        }
        if (!pp_stage.has_embed) {
            for (0..w) |r| {
                if (self.pp_in[r] == null) return error.InvalidTpWorld;
            }
            has_in = w > 0;
        }
    } else if (!pp_stage.has_embed) {
        return error.InvalidTpWorld;
    }

    var has_out = false;
    if (comptime @hasField(@TypeOf(self.*), "pp_out")) {
        for (0..w) |r| {
            if (self.pp_out[r] != null) has_out = true;
        }
        if (!pp_stage.has_head) {
            for (0..w) |r| {
                if (self.pp_out[r] == null) return error.InvalidTpWorld;
            }
            has_out = w > 0;
        }
    } else if (!pp_stage.has_head) {
        return error.InvalidTpWorld;
    }

    return .{ .has_in = has_in, .has_out = has_out };
}

fn validatePpTokenReturnMode(
    self: anytype,
    w: usize,
    pp_stage: pp_plan.StageSlice,
    n_sample: u32,
    any_stochastic: bool,
) !void {
    if (comptime !@hasField(@TypeOf(self.*), "pp_out")) return;
    if (!pp_stage.has_head) return;
    if (self.pp_out[0]) |pp_ret| {
        if (!pp_ret.peer_mapped) return error.Unsupported;
        if (w > 1 and n_sample > 0 and any_stochastic) return error.Unsupported;
    }
}

fn checkPpRecvTimeouts(
    self: anytype,
    w: usize,
    pp_stage: pp_plan.StageSlice,
    pp_has_in: bool,
    pp_seq_cur: u32,
) !void {
    if (comptime !@hasField(@TypeOf(self.*), "pp_in")) return;
    if (pp_stage.has_embed or !pp_has_in) return;
    for (0..w) |r| {
        if (self.pp_in[r]) |ch_in| {
            try ch_in.checkWaitTimeout(pp_seq_cur);
        }
    }
}

fn buildRankPatchCtx(self: anytype, r: usize, pd: CapturePatchData) aql_graph.PatchContext {
    const ple_base: u64 = if (pd.ple_async_active) self.ple_worker.ple_stage_vas[r][pd.ple_buf_used] else 0;
    return .{
        .pos_per_seq = pd.pos,
        .tok_len_per_seq = pd.tok_len,
        .rand_per_seq = pd.rand,
        .temp_per_seq = pd.temp,
        .top_p_per_seq = pd.top_p,
        .top_k_per_seq = pd.top_k,
        .rope_delta_per_seq = pd.rope_delta,
        .ple_base_va = ple_base,
        .ple_stride_bytes = pd.ple_e_stride,
        .base_bank = pd.base_bank,
        .glp_alphas_va = pd.glp_alphas_vas[r],
        .glp_masks_va = pd.glp_masks_vas[r],
        .pp_seq = pd.pp_seq,
        .pp_slot = pd.pp_slot,
        .pp_in_stage_va = pd.pp_in_stage_vas[r],
        .pp_in_flag_va = pd.pp_in_flag_vas[r],
        .pp_out_stage_va = pd.pp_out_stage_vas[r],
        .pp_out_flag_va = pd.pp_out_flag_vas[r],
    };
}

fn qwen4RankTargets(
    self: anytype,
    w: usize,
    buf: *[abi.HIX2_TP_MAX_WORLD]aql_graph.RankCaptureTarget,
) []const aql_graph.RankCaptureTarget {
    for (0..w) |r| {
        buf[r] = .{
            .allocator = self.allocator,
            .device = self.device,
            .queue = self.rankAt(r).q,
        };
    }
    return buf[0..w];
}

fn replayCapturedGraphsWithSigs(
    self: anytype,
    w: usize,
    graphs: []const ?*aql_graph.AqlGraph,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    pd: CapturePatchData,
    sig_mode: ReplaySigMode,
    custom_sigs: ?*const [abi.HIX2_TP_MAX_WORLD]*hal.Signal,
    count_capture: bool,
) !void {
    try aql_graph.validateMultiRankGraphsNonEmpty(graphs[0..w], self.cfg.enforce_zero_eager_decode);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const g = graphs[r].?;
        g.applyPatchContext(buildRankPatchCtx(self, r, pd));
        const sig_r: ?*hal.Signal = switch (sig_mode) {
            .none => null,
            .step_sig => if (custom_sigs) |cs| cs[r] else rk.sig,
            .drain_sig => rk.drain_sig,
        };
        submitted_work[r] = true;
        try replayGraphRank(self, r, rk.q, g, sig_r, count_capture);
    }
    if (count_capture) self.graph_captures += 1;
}

fn replayCapturedGraphs(
    self: anytype,
    w: usize,
    graphs: []const ?*aql_graph.AqlGraph,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    pd: CapturePatchData,
    sig_mode: ReplaySigMode,
    count_capture: bool,
) !void {
    return replayCapturedGraphsWithSigs(self, w, graphs, submitted_work, pd, sig_mode, null, count_capture);
}

fn finishCapturedGraphsWithSigs(
    self: anytype,
    w: usize,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    active_graphs: *const [abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph,
    pd: CapturePatchData,
    sig_mode: ReplaySigMode,
    custom_sigs: ?*const [abi.HIX2_TP_MAX_WORLD]*hal.Signal,
    count_capture: bool,
) !void {
    var targets_buf: [abi.HIX2_TP_MAX_WORLD]aql_graph.RankCaptureTarget = undefined;
    try aql_graph.endMultiRankCapture(qwen4RankTargets(self, w, &targets_buf), tp_capturing[0..w]);
    active_capture.* = false;
    try replayCapturedGraphsWithSigs(self, w, active_graphs[0..w], submitted_work, pd, sig_mode, custom_sigs, count_capture);
}

fn finishCapturedGraphs(
    self: anytype,
    w: usize,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    active_graphs: *const [abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph,
    pd: CapturePatchData,
    sig_mode: ReplaySigMode,
    count_capture: bool,
) !void {
    return finishCapturedGraphsWithSigs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, pd, sig_mode, null, count_capture);
}

fn beginSplitSegmentCapture(
    self: anytype,
    w: usize,
    split_plans: *const [abi.HIX2_TP_MAX_WORLD]?*types.Qwen4SplitGraphCache.Plan,
    seg_idx: usize,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    active_graphs: *[abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph,
) !void {
    var targets_buf: [abi.HIX2_TP_MAX_WORLD]aql_graph.RankCaptureTarget = undefined;
    active_capture.* = true;
    try types.Qwen4SplitGraphCache.beginSegmentCapture(
        split_plans[0..w],
        seg_idx,
        qwen4RankTargets(self, w, &targets_buf),
        tp_capturing[0..w],
        active_graphs[0..w],
    );
}

fn replaySplitSegment(
    self: anytype,
    w: usize,
    split_plans: *const [abi.HIX2_TP_MAX_WORLD]?*types.Qwen4SplitGraphCache.Plan,
    seg_idx: usize,
    pd: CapturePatchData,
    sig_mode: ReplaySigMode,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
) !void {
    var graphs: [abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph = undefined;
    for (0..w) |r| graphs[r] = split_plans[r].?.segGraph(seg_idx).?;
    try replayCapturedGraphs(self, w, graphs[0..w], submitted_work, pd, sig_mode, false);
}

fn finishSplitGraphStep(
    self: anytype,
    rep_plan: ?*const types.Qwen4SplitGraphCache.Plan,
    graph_sink_opt: *?aql_graph.GraphCaptureSink,
    split_any_cap: bool,
    split_any_hit: bool,
    graph_replayed: *bool,
) !void {
    if (split_any_cap) {
        self.graph_captures += 1;
    } else if (split_any_hit) {
        self.graph_hits += 1;
        graph_replayed.* = true;
    }
    try types.Qwen4SplitGraphCache.finishStepSink(rep_plan, graph_sink_opt, split_any_cap);
}

fn writeAllQsaLayerResolveItems(
    self: anytype,
    w: usize,
    n_items: usize,
    eff_budget: u32,
    max_sel: u32,
    slot_step: []const usize,
    pos_step: []const u32,
    len_step: []const u32,
) void {
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.qsa_kvstream.*) |*qs| {
            const kp_r = &(rk.kv_pager.*.?);
            for (0..qs.cfg.num_qsa_layers) |ql| {
                writeQsaLayerResolveItems(
                    qs,
                    kp_r,
                    ql,
                    rk.scratch,
                    self.batch_tok_offs[0..n_items],
                    eff_budget,
                    max_sel,
                    slot_step,
                    pos_step,
                    len_step,
                );
            }
        }
    }
}

fn allTpLogitsStaged(self: anytype, w: usize, n_sample: u32) bool {
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: usize = rk.w.sh.vocab_local;
        const stage_bytes = @as(usize, n_sample) * v_loc * 4;
        const stage = rk.tp_logits_stage orelse return false;
        if (stage.host_ptr == null or stage_bytes > stage.size / 2) return false;
    }
    return true;
}

fn submitLayerPostMoeHooks(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    is_last_layer: bool,
    emit_phase: bool,
    graph0: ?*aql_graph.AqlGraph,
    steer_ctx: SteerStepCtx,
    io_slot: u8,
) !void {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    if (steer_ctx.active and (self.steer.?.plan.hook_point == .residual_stream_post_layer or
        (is_last_layer and self.steer.?.plan.hook_point == .hc_fold_pre_engram)))
    {
        try submitSteerSite(self, steer_ctx, l, m_tot, w, false, io_slot);
    }
    if (self.dflash2_capture_active) {
        for (0..self.dflash2_num_aux) |ai| {
            if (l == self.dflash2_target_layers[ai]) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const hm_args = abi.Hix2Dflash2HcMeanArgs{
                        .s_va = rk.scratch.s.va,
                        .out_va = self.dflash2_aux_vas[r],
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .hc_count = HC,
                        .num_aux = self.dflash2_num_aux,
                        .aux_slot = @intCast(ai),
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.dflash2.hc_mean, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hm_args), null, q_pipe);
                }
            }
        }
    }
    const end_moe_phase: prof_mod.PhaseId = if (w > 1) .hc_in else .moe;
    try markRank0Phase(self, end_moe_phase, emit_phase, graph0);
}

fn chainOpts(base: hal.DispatchOpts, chain_k: ?hal.KernelDesc, m_tokens: u32) hal.DispatchOpts {
    var out = base;
    out.aql_chain = .{ .chain_kernel = chain_k, .m_tokens = m_tokens };
    return out;
}

fn replayGraphRank(
    self: anytype,
    r: usize,
    q: hal.QueueHandle,
    graph: *hal.AqlGraph,
    sig: ?*hal.Signal,
    reset_trace: bool,
) hal.Error!void {
    if (self.cfg.enforce_zero_eager_decode and !graph.hasRecordedOps()) {
        return error.EagerDecodeForbidden;
    }
    graph.prepareChainReplay();
    if (r == 0) {
        if (self.prof) |p| {
            if (reset_trace) p.beginKernelTraceStep();
            var patch_buf: [prof_mod.MAX_PHASE_SIGNALS]hal.PhaseSignalPatch = undefined;
            const patches = p.buildGraphPhasePatches(graph.phase_marks.items, &patch_buf);
            if (patches.len > 0) {
                return self.device.replayGraphPhases(q, graph, sig, patches);
            }
        }
    }
    return self.device.replayGraph(q, graph, sig);
}

fn tpLogitsStageSlot(stage: hal.GpuBuf, io_slot: u8) struct { va: u64, host_ptr: [*]u8, cap: usize } {
    const half = stage.size / 2;
    const off: usize = @as(usize, io_slot) * half;
    return .{
        .va = stage.va + off,
        .host_ptr = stage.host_ptr.? + off,
        .cap = half,
    };
}

/// Runs `final_hc_norm` + `hc_down/up` + `lm_head` for a contiguous slice `[tok_start .. tok_start + n_toks)`
/// of hidden states already stored in `rk.scratch.s`, writing FP32 logits rows `0..n_toks` into `rk.scratch.logits`.
/// Caller must ensure `n_toks <= max_active_seqs` and that the prior `forwardBatch` has drained.
pub fn submitRangeLmHead(self: anytype, tok_start: u32, n_toks: u32, w: usize) !void {
    if (n_toks == 0) return;
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;

    var f_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);

    for (0..w) |r| {
        const rk = self.rankAt(r);
        f_s_hat_vas[r] = rk.scratch.s_hat.va;
        f_down_vas[r] = rk.w.final_hc_down.va;
        f_up_vas[r] = rk.w.final_hc_up.va;
        f_out_vas[r] = rk.scratch.final_h.va;

        const f_na = abi.Hix2Qwen4HcNormArgs{
            .x_va = rk.scratch.s.va + @as(u64, tok_start) * @as(u64, HCH) * 2,
            .weight_va = rk.w.final_hc_norm.va,
            .out_va = rk.scratch.s_hat.va,
            .m_tokens = n_toks,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ n_toks, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, q_pipe);
    }
    try submitHcDownUpAllRanks(self, w, n_toks, f_s_hat_vas[0..w], f_down_vas[0..w], f_inj_vas[0..w], f_up_vas[0..w], f_out_vas[0..w]);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: u32 = rk.w.sh.vocab_local;
        try submitLmHead(self, rk, rk.scratch.final_h.va, rk.scratch.logits.va, n_toks, v_loc, true);
        try self.device.submitBarrier(rk.q, &.{}, rk.sig);
    }
    for (0..w) |r| {
        const rk = self.rankAt(r);
        try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
    }
}

fn submitFinalLmHeadAndSample(
    self: anytype,
    items: []const types.BatchSeqItem,
    n_sample: u32,
    w: usize,
    any_stochastic: bool,
    io_slot: u8,
    sig_arr: *const [abi.HIX2_TP_MAX_WORLD]*hal.Signal,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    active_graphs: *[abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph,
    split_plans: *const [abi.HIX2_TP_MAX_WORLD]?*types.Qwen4SplitGraphCache.Plan,
    patch_data: CapturePatchData,
    split_any_hit: *bool,
    split_any_cap: *bool,
) !void {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const vocab_size: u32 = mc.vocab_size;
    const use_split_head = (split_plans[0] != null);
    const all_staged = if (w > 1 and any_stochastic) allTpLogitsStaged(self, w, n_sample) else false;
    if (use_split_head) {
        const seg_head = 2 * self.w.layers.len;
        if (types.Qwen4SplitGraphCache.allHavePackets(split_plans[0..w], seg_head)) {
            const sig_mode: ReplaySigMode = if (w > 1 and any_stochastic and !all_staged) .none else .step_sig;
            try replaySplitSegment(self, w, split_plans, seg_head, patch_data, sig_mode, submitted_work);
            split_any_hit.* = true;
            return;
        }
        try beginSplitSegmentCapture(self, w, split_plans, seg_head, active_capture, tp_capturing, active_graphs);
        split_any_cap.* = true;
    }
    if (!active_capture.*) {
        for (0..w) |r| submitted_work[r] = true;
    }

    var f_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        f_s_hat_vas[r] = rk.scratch.s_hat.va;
        f_down_vas[r] = rk.w.final_hc_down.va;
        f_up_vas[r] = rk.w.final_hc_up.va;
        f_out_vas[r] = rk.scratch.final_h.va;

        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const last_tok: u64 = @as(u64, self.batch_tok_offs[bi]) + @as(u64, items[bi].tokens.len - 1);
            const last_s_va: u64 = rk.scratch.s.va + last_tok * @as(u64, HCH) * 2;
            const out_hat_va: u64 = rk.scratch.s_hat.va + @as(u64, s_idx) * @as(u64, HCH) * 2;
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = last_s_va,
                .weight_va = rk.w.final_hc_norm.va,
                .out_va = out_hat_va,
                .m_tokens = 1,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ 1, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, chainOpts(if (s_idx == 0) q_pipe else q_par, rk.k.hc_norm_chain, n_sample));
        }
    }
    try submitHcDownUpAllRanks(self, w, n_sample, f_s_hat_vas[0..w], f_down_vas[0..w], f_inj_vas[0..w], f_up_vas[0..w], f_out_vas[0..w]);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: u32 = rk.w.sh.vocab_local;
        try submitLmHead(self, rk, rk.scratch.final_h.va, rk.scratch.logits.va, n_sample, v_loc, true);
    }

    if (w == 1) {
        const rk = self.rankAt(0);
        const use_two_stage = (vocab_size >= 4096);
        const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
        var any_two_stage = false;
        const out_tok_base_va = self.stepOutTokVaForSlot(0, io_slot, rk);

        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const it = items[bi];
            const logits_va_i: u64 = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, vocab_size) * 4;
            const out_tok_va_i: u64 = out_tok_base_va + @as(u64, s_idx) * 4;
            const s1_opts = if (s_idx == 0) q_pipe else q_par;

            if (it.sampling.temperature > 0.0) {
                const sm_args = abi.Hix2SampleLogitsArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .top_k = it.sampling.top_k,
                    .softcap = mc.final_logit_softcapping,
                    .temperature = it.sampling.temperature,
                    .top_p = it.sampling.top_p,
                    .rand_u01 = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count),
                };
                try self.device.submitKernelEx(rk.q, rk.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm_args), null, chainOpts(s1_opts, rk.k.sample_logits_chain, n_sample));
                if (active_capture.*) {
                    try active_graphs[0].?.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
                    try active_graphs[0].?.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "temperature"), .temp_f32);
                    try active_graphs[0].?.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "top_p"), .top_p_f32);
                    try active_graphs[0].?.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "top_k"), .top_k_u32);
                }
            } else if (use_two_stage) {
                any_two_stage = true;
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = logits_va_i,
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, chainOpts(s1_opts, rk.k.softcap_argmax_part_chain, n_sample));
            } else {
                const am_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, chainOpts(s1_opts, rk.k.softcap_argmax_chain, n_sample));
            }
        }
        if (any_two_stage) {
            var first_s2 = true;
            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                if (items[bi].sampling.temperature > 0.0) continue;
                const out_tok_va_i: u64 = out_tok_base_va + @as(u64, s_idx) * 4;
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .out_tok_va = out_tok_va_i,
                    .out_val_va = 0,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, chainOpts(if (first_s2) q_pipe else q_par, rk.k.softcap_argmax_final_chain, n_sample));
                first_s2 = false;
            }
        }
        _ = try submitPpTokenWritebackIfConfigured(self, rk.q, out_tok_base_va, n_sample, q_pipe, active_capture.*, active_graphs[0]);
        if (active_capture.*) {
            try finishCapturedGraphsWithSigs(self, 1, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, sig_arr, !use_split_head);
        } else {
            try self.device.submitBarrier(rk.q, &.{}, sig_arr[0]);
        }
    } else if (!any_stochastic) {
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;
            val_vas[r] = rk.scratch.argmax_tp_val.va;
            idx_vas[r] = rk.scratch.argmax_tp_idx.va;
            out_tok_vas[r] = self.stepOutTokVaForSlot(r, io_slot, rk);
            vocab_offs[r] = rk.w.sh.vocab_start;
            if (v_loc >= 4096) {
                const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                for (0..n_sample) |s_idx| {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, chainOpts(if (s_idx == 0) q_pipe else q_par, rk.k.softcap_argmax_part_chain, n_sample));
                }
                for (0..n_sample) |s_idx| {
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .out_tok_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                        .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                        .num_parts = n_parts_tp,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, chainOpts(if (s_idx == 0) q_pipe else q_par, rk.k.softcap_argmax_final_chain, n_sample));
                }
            } else {
                for (0..n_sample) |s_idx| {
                    const sav = abi.Hix2SoftcapArgmaxValArgs{
                        .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                        .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                        .out_idx_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (s_idx == 0) q_pipe else q_par);
                }
            }
        }
        if (active_capture.*) {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], null);
            _ = try submitPpTokenWritebackIfConfigured(self, self.rankAt(0).q, out_tok_vas[0], n_sample, q_pipe, true, active_graphs[0]);
            try finishCapturedGraphsWithSigs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, sig_arr, !use_split_head);
        } else if (hasPeerMappedPpOut0(self)) {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], null);
            _ = try submitPpTokenWritebackIfConfigured(self, self.rankAt(0).q, out_tok_vas[0], n_sample, q_pipe, false, null);
            for (0..w) |r| {
                try self.device.submitBarrier(self.rankAt(r).q, &.{}, sig_arr[r]);
            }
        } else {
            var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
            for (0..w) |r| tp_sigs_val[r] = sig_arr[r].*;
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], tp_sigs_val[0..w]);
        }
    } else {
        if (hasPeerMappedPpOut0(self)) return error.Unsupported;
        if (all_staged) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const v_loc: usize = rk.w.sh.vocab_local;
                const stage_bytes = @as(usize, n_sample) * v_loc * 4;
                const stage = rk.tp_logits_stage.?;
                const slot = tpLogitsStageSlot(stage, io_slot);
                try self.device.submitCopyAsync(rk.q, slot.va, rk.scratch.logits.va, stage_bytes, if (active_capture.*) null else sig_arr[r]);
            }
        }
        if (active_capture.*) {
            try finishCapturedGraphsWithSigs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, if (all_staged) .step_sig else .none, sig_arr, !use_split_head);
        }
    }
}

fn ensureTpStochasticLogitsSignaledAsync(
    self: anytype,
    n_sample: u32,
    w: usize,
    sig_arr: *const [abi.HIX2_TP_MAX_WORLD]*hal.Signal,
) !bool {
    const all_staged = allTpLogitsStaged(self, w, n_sample);
    if (!all_staged) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.submitBarrier(rk.q, &.{}, sig_arr[r]);
        }
    }
    return all_staged;
}

fn readBatchTokensPostWait(
    self: anytype,
    items: []const types.BatchSeqItem,
    cands_meta: ?[]const step_pipeline.StepCandidateMeta,
    sample_idx_slice: []const u32,
    out_tokens: []u32,
    n_sample: u32,
    w: usize,
    io_slot: u8,
    any_stochastic: bool,
    all_staged: bool,
) !void {
    const mc = &self.w.mc;
    const vocab_size: u32 = mc.vocab_size;
    if (n_sample == 0) return;

    if (w == 1 or !any_stochastic) {
        if (self.step_io_bufs[0]) |io_buf| {
            if (io_buf.host_ptr) |hp| {
                if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
                const out_ptr: [*]const u32 = @ptrCast(@alignCast(hp + self.step_io_out_off + @as(usize, io_slot) * self.step_io_out_stride));
                for (0..n_sample) |s_idx| {
                    out_tokens[sample_idx_slice[s_idx]] = out_ptr[s_idx];
                }
                return;
            }
        }
        const rk0 = self.rankAt(0);
        try self.device.copyD2H(
            std.mem.sliceAsBytes(self.host_batch_out_toks[0..n_sample]),
            rk0.scratch_arena.buf,
            rk0.scratch.out_tok.offset,
        );
        for (0..n_sample) |s_idx| {
            out_tokens[sample_idx_slice[s_idx]] = self.host_batch_out_toks[s_idx];
        }
        return;
    }

    if (all_staged) {
        if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("lfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishld" ::: .{ .memory = true });
    }
    for (0..n_sample) |s_idx| {
        const bi = sample_idx_slice[s_idx];
        const sp = if (cands_meta) |cm| cm[bi].sampling else blk_it: {
            const it = items[bi];
            break :blk_it step_pipeline.StepSamplingMeta{
                .max_tokens = it.sampling.max_tokens,
                .temperature = it.sampling.temperature,
                .top_p = it.sampling.top_p,
                .top_k = it.sampling.top_k,
                .seed = it.sampling.seed,
                .generated_count = it.sl.generated_count,
            };
        };
        if (all_staged) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const v_start: usize = rk.w.sh.vocab_start;
                const v_loc: usize = rk.w.sh.vocab_local;
                const slot = tpLogitsStageSlot(rk.tp_logits_stage.?, io_slot);
                const src_ptr: [*]const f32 = @ptrCast(@alignCast(slot.host_ptr + s_idx * v_loc * 4));
                @memcpy(self.host_tp_logits[v_start .. v_start + v_loc], src_ptr[0..v_loc]);
            }
        } else {
            try self.copyOutFullLogits(self.host_tp_logits, s_idx);
        }
        const sp_u = util.sampling.SamplingParams{
            .max_tokens = sp.max_tokens,
            .temperature = sp.temperature,
            .top_p = sp.top_p,
            .top_k = sp.top_k,
            .seed = sp.seed,
        };
        const rand_u: f64 = util.sampling.randU01FromSeed(sp.seed, sp.generated_count);
        out_tokens[bi] = util.sampling.sampleFromLogits(self.host_tp_logits[0..vocab_size], sp_u, mc.final_logit_softcapping, rand_u);
    }
}

pub fn waitAndReadBatchTokens(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
    n_sample: u32,
    w: usize,
    io_slot: u8,
    any_stochastic: bool,
    ple_async_active: *bool,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
) !void {
    var sig_arr: [abi.HIX2_TP_MAX_WORLD]*hal.Signal = undefined;
    for (0..w) |r| sig_arr[r] = self.rankAt(r).sig;
    const all_staged = if (w > 1 and any_stochastic)
        try ensureTpStochasticLogitsSignaledAsync(self, n_sample, w, &sig_arr)
    else
        false;
    const timeout_ns: u64 = if (w == 1) 10_000_000_000 else 65_000_000_000;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        try self.device.waitSignal(rk.q, sig_arr[r], timeout_ns);
        submitted_work[r] = false;
        if (rk.w.expert_pager) |*ep| {
            ep.unpinAllLayers();
            try ep.maybeRebalance();
        }
    }
    self.chunk_inflight = .{ false, false };
    if (w > 1 and !any_stochastic) {
        try self.tp_group.?.checkAbort();
    }
    if (ple_async_active.*) {
        ple_async_active.* = false;
        self.ple_job_pending = false;
        try self.ple_worker.waitDone();
    }
    try readBatchTokensPostWait(self, items, null, self.batch_sample_idx[0..n_sample], out_tokens, n_sample, w, io_slot, any_stochastic, all_staged);
}

pub const MegaSubmitOut = struct {
    ple_async_active: bool = false,
    sliced_m1: bool = false,
    mega_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    t0_ns: u64 = 0,
    pos_start: u32 = 0,
};

pub fn forwardMegakernelSubmitAsync(self: anytype, it: types.BatchSeqItem) !MegaSubmitOut {
    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    const t0_ns: u64 = if (prof_opt != null) prof_mod.nowMonotonicNs() else 0;
    const mc = &self.w.mc;
    const w: usize = @intCast(self.tp_world);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.kv_pager.*) |*kp| {
            try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, 1);
            try kp.syncTablesToDevice(self.device, rk.state_arena);
        }
    }

    const ng_eos: u32 = mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;
    const ple_dim: usize = mc.ple_embed_dim;
    const ple_e_stride: usize = types.pleEStrideBytes(1, ple_dim);
    var ple_buf_idx: u32 = 0;
    var ple_async_active = false;
    errdefer if (ple_async_active) {
        self.ple_worker.waitDone() catch {};
        self.ple_job_pending = false;
    };

    if (self.w.num_ple_layers > 0) {
        if (self.ple_worker.use_async) {
            if (self.ple_job_pending) {
                self.ple_job_pending = false;
                try self.ple_worker.waitDone();
            }
            const buf_idx = self.ple_buf_idx;
            self.ple_buf_idx ^= 1;
            ple_buf_idx = buf_idx;
            self.batch_ple_slices[0] = .{
                .history_ptr = it.sl.history.items.ptr,
                .history_len = it.sl.history.items.len,
                .pos_start = it.pos_start,
                .tok_off = 0,
                .len = 1,
            };
            try self.ple_worker.startJob(buf_idx, 1, ple_e_stride, ng_eos, self.batch_ple_slices[0..1]);
            ple_async_active = true;
        } else {
            const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            var n_disk: usize = 0;
            for (self.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0..n_ng_heads];
                const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0..ple_dim];
                try ngram.computeNgramRowIdsFromHistory(
                    it.sl.history.items,
                    it.pos_start,
                    1,
                    ng_eos,
                    mc.ngram_size,
                    mc.heads_per_ngram,
                    pw.layer_multipliers,
                    pw.ngram_vocab_sizes,
                    pw.ngram_offsets,
                    rids_slice,
                );
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => |descs| {
                        self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                        n_disk += 1;
                    },
                }
            }
            if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
            const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + ple_dim * 2;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try rk.scratch_arena.copyIn(self.device, rk.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }
    }

    self.stopVerifyMegaWorker();
    try self.ensureRingCleanBeforeMegakernel();
    if (self.mtp) |*mt| {
        try mt.syncSlotBankToLive(self, it.sl.slot_idx);
    }
    if (self.dflash2) |*df| {
        try df.syncSlotBankToLive(self, it.sl.slot_idx);
    }
    if (self.solospec) |*ss| {
        try ss.syncSlotBankToLive(self, it.sl.slot_idx);
    }
    const sp = it.sampling;
    const do_gpu_sample = (sp.temperature > 0.0 and sp.top_k != 1);
    const use_sliced_m1 = false;
    const seq_len_total: u32 = it.pos_start + 1;
    const use_sparse: bool = qsaUseSparseForSeqLen(seq_len_total, mc.indexer_budget, mc.indexer_compress_ratio, util.env.getQsaSharedTopkEnabled());
    var step_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    if (use_sliced_m1) {
        var toks: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32 = @splat(0);
        toks[0] = it.tokens[0];
        for (0..w) |r| {
            step_seqs[r] = try self.verifyMegaWorkerAt(r).launchRunOnceStep(
                1,
                @intCast(it.sl.slot_idx),
                it.pos_start,
                0,
                use_sparse,
                false,
                @backingInt(self.cfg.kv_mode),
                ple_buf_idx,
                mc.final_logit_softcapping,
                toks,
            );
        }
    } else {
        for (0..w) |r| {
            const mw = self.megaWorkerAt(r);
            if (!mw.worker_active) {
                try mw.startWorker();
            }
        }
        const rand_u01: f32 = if (do_gpu_sample) @floatCast(util.sampling.randU01FromSeed(sp.seed, it.sl.generated_count)) else 0.0;
        for (0..w) |r| {
            step_seqs[r] = try self.megaWorkerAt(r).submitStep(
                it.tokens[0],
                it.pos_start,
                ple_buf_idx,
                @intCast(it.sl.slot_idx),
                use_sparse,
                mc.final_logit_softcapping,
                it.sl.rope_delta,
                @backingInt(self.cfg.kv_mode),
                if (do_gpu_sample) sp.temperature else 0.0,
                sp.top_p,
                sp.top_k,
                rand_u01,
            );
        }
    }
    self.ple_job_pending = ple_async_active;
    return .{
        .ple_async_active = ple_async_active,
        .sliced_m1 = use_sliced_m1,
        .mega_seqs = step_seqs,
        .t0_ns = t0_ns,
        .pos_start = it.pos_start,
    };
}

pub fn waitMegakernelStepAsync(self: anytype, sub: MegaSubmitOut, out_tok: *u32) !void {
    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    var ple_async = sub.ple_async_active;
    defer if (ple_async) {
        self.ple_worker.waitDone() catch {};
        self.ple_job_pending = false;
    };
    const w: usize = @intCast(self.tp_world);
    var tok_id: u32 = 0;
    var cycles: u64 = 0;
    if (sub.sliced_m1) {
        for (0..w) |r| {
            const r_out = try self.verifyMegaWorkerAt(r).finishRunOnceStep(sub.mega_seqs[r]);
            if (r == 0) {
                tok_id = r_out.preds[0];
                cycles = r_out.cycles;
            }
        }
    } else {
        for (0..w) |r| {
            const r_out = try self.megaWorkerAt(r).waitStep(sub.mega_seqs[r]);
            if (r == 0) {
                tok_id = r_out.token_id;
                cycles = r_out.cycles;
            }
        }
    }
    const ple_wait_ns = try waitPleTimed(self, &ple_async);
    out_tok.* = tok_id;
    self.total_megakernel_steps += 1;
    prof_mod.usdtProbe2("hix2", "step_mega", sub.pos_start, cycles);
    if (prof_opt) |p| {
        p.recordStep(prof_mod.nowMonotonicNs() -| sub.t0_ns, cycles, 1, 0, true, false, ple_wait_ns);
    }
}

pub fn forwardMegakernelStep(self: anytype, it: types.BatchSeqItem, out_tok: *u32) !void {
    const sub = try forwardMegakernelSubmitAsync(self, it);
    try waitMegakernelStepAsync(self, sub, out_tok);
}

pub const BatchSubmitOut = struct {
    mode: step_pipeline.PipelineMode = .none,
    io_slot: u8 = 0,
    ple_async_active: bool = false,
    n_sample: u32 = 0,
    any_stochastic: bool = false,
    all_logits_staged: bool = false,
    graph_replayed: bool = false,
    m_tot: u32 = 0,
    t0_ns: u64 = 0,
    sliced_m1: bool = false,
    mega_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
};

pub fn forwardBatchSubmitAsync(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
) !BatchSubmitOut {
    if (self.k.is_metal) return error.UnsupportedMetalQwen4Forward;
    var out = BatchSubmitOut{};
    try forwardBatchImpl(self, items, out_tokens, null, &out);
    return out;
}

pub fn waitAndRetireBatchAsync(
    self: anytype,
    inf: *const step_pipeline.InflightStep,
    out_tokens: []u32,
) !void {
    if (inf.mode == .megakernel) {
        var mega_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        const w_copy = @min(mega_seqs.len, inf.mega_seqs.len);
        @memcpy(mega_seqs[0..w_copy], inf.mega_seqs[0..w_copy]);
        try waitMegakernelStepAsync(self, .{
            .ple_async_active = inf.ple_async_active,
            .sliced_m1 = inf.sliced_m1,
            .mega_seqs = mega_seqs,
            .t0_ns = inf.t0_ns,
            .pos_start = if (inf.n_cands > 0) inf.cands[0].pos_start else 0,
        }, &out_tokens[0]);
        return;
    }

    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    const w: usize = @intCast(self.tp_world);
    const timeout_ns: u64 = if (w == 1) 10_000_000_000 else 65_000_000_000;
    var ple_async = inf.ple_async_active;
    defer if (ple_async) {
        self.ple_worker.waitDone() catch {};
        self.ple_job_pending = false;
    };

    for (0..w) |r| {
        const rk = self.rankAt(r);
        try self.device.waitSignal(rk.q, &self.chunk_sigs[r][inf.io_slot], timeout_ns);
        if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
    }
    self.chunk_inflight[inf.io_slot] = false;
    if (w > 1 and !inf.any_stochastic) {
        try self.tp_group.?.checkAbort();
    }
    const ple_ns = try waitPleTimed(self, &ple_async);
    try readBatchTokensPostWait(
        self,
        &.{},
        inf.candsSlice(),
        inf.sampleIdxSlice(),
        out_tokens,
        inf.n_sample,
        w,
        inf.io_slot,
        inf.any_stochastic,
        inf.all_logits_staged,
    );
    prof_mod.usdtProbe2("hix2", "step_batch", inf.n_cands, inf.m_tot);
    if (prof_opt) |p| {
        const sig_ts = self.device.readSignalTs(&self.chunk_sigs[0][inf.io_slot]);
        const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
        const gpu_dt = p.harvestPhaseSignals(step_end_ts);
        p.endKernelTraceStep(0, true);
        p.recordStepEx(prof_mod.nowMonotonicNs() -| inf.t0_ns, gpu_dt, inf.n_decode, if (inf.pf_toks_this_step > 0) 1 else 0, inf.pf_toks_this_step, false, inf.graph_replayed, false, ple_ns);
    }
}

pub const MAX_BANKED_VERIFY_BATCH: usize = 8;

pub const VerifyBatchOpts = struct {
    final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    logits_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    preds_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    argmax_part_val_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    argmax_part_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    need_full_logits: bool = false,
    base_bank: u8 = 0,
    num_banks: u8 = 0,
    snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0)),
    item_snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][MAX_BANKED_VERIFY_BATCH][7]u64 = @splat(@splat(@splat(0))),
    item_active_lens: [MAX_BANKED_VERIFY_BATCH]u32 = @splat(0),
    solospec_bidir: bool = false,
    solospec_mask_token_id: u32 = std.math.maxInt(u32),
    solospec_carry_topk: u32 = 8,
    solospec_carry_part_vals_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    solospec_carry_part_ids_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    solospec_carry_ids_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    solospec_carry_wts_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
};

pub fn forwardBatch(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
) !void {
    if (self.k.is_metal and self.tp_world != 1) return error.UnsupportedMetalQwen4Tp;
    return forwardBatchImpl(self, items, out_tokens, null, null);
}

pub fn forwardBatchVerify(
    self: anytype,
    items: []const types.BatchSeqItem,
    verify: VerifyBatchOpts,
) !void {
    return forwardBatchImpl(self, items, &.{}, verify, null);
}

fn submitVerifyHeadAndFinish(
    self: anytype,
    m_tot: u32,
    w: usize,
    s_hat_ready: bool,
    verify: VerifyBatchOpts,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    submitted_work: *[abi.HIX2_TP_MAX_WORLD]bool,
    active_graphs: *[abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph,
    split_plans: *const [abi.HIX2_TP_MAX_WORLD]?*types.Qwen4SplitGraphCache.Plan,
    patch_data: CapturePatchData,
    split_any_hit: *bool,
    split_any_cap: *bool,
) !void {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const vocab_size: u32 = mc.vocab_size;
    const use_split_head = (split_plans[0] != null);
    if (use_split_head) {
        const seg_head = 2 * self.w.layers.len;
        if (types.Qwen4SplitGraphCache.allHavePackets(split_plans[0..w], seg_head)) {
            try replaySplitSegment(self, w, split_plans, seg_head, patch_data, .step_sig, submitted_work);
            split_any_hit.* = true;
            return;
        }
        try beginSplitSegmentCapture(self, w, split_plans, seg_head, active_capture, tp_capturing, active_graphs);
        split_any_cap.* = true;
    }
    if (!active_capture.*) {
        for (0..w) |r| submitted_work[r] = true;
    }

    var v_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        v_s_hat_vas[r] = rk.scratch.s_hat.va;
        v_down_vas[r] = rk.w.final_hc_down.va;
        v_up_vas[r] = rk.w.final_hc_up.va;
        if (!s_hat_ready) {
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = rk.scratch.s.va,
                .weight_va = rk.w.final_hc_norm.va,
                .out_va = rk.scratch.s_hat.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, chainOpts(q_pipe, rk.k.hc_norm_chain, m_tot));
        }
    }
    try submitHcDownUpAllRanks(self, w, m_tot, v_s_hat_vas[0..w], v_down_vas[0..w], v_inj_vas[0..w], v_up_vas[0..w], verify.final_h_vas[0..w]);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: u32 = rk.w.sh.vocab_local;
        try submitLmHead(self, rk, verify.final_h_vas[r], verify.logits_vas[r], m_tot, v_loc, true);
    }

    if (verify.need_full_logits) {
        if (active_capture.*) {
            try finishCapturedGraphs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, !use_split_head);
        } else {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
        }
        return;
    }

    if (verify.solospec_carry_part_vals_vas[0] != 0) {
        const n_parts: u32 = abi.HIX2_SOLOSPEC_CARRY_PARTS;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;
            const local_mask_tok: u32 = if (verify.solospec_mask_token_id >= rk.w.sh.vocab_start and
                verify.solospec_mask_token_id < rk.w.sh.vocab_start + v_loc)
                verify.solospec_mask_token_id - rk.w.sh.vocab_start
            else
                std.math.maxInt(u32);
            const cp_args = abi.Hix2SoloSpecCarryPartArgs{
                .logits_va = verify.logits_vas[r],
                .part_vals_va = verify.solospec_carry_part_vals_vas[r],
                .part_ids_va = verify.solospec_carry_part_ids_vas[r],
                .m_tokens = m_tot,
                .vocab_size = v_loc,
                .num_parts = n_parts,
                .topk = verify.solospec_carry_topk,
                .mask_token_id = local_mask_tok,
                .softcap = mc.final_logit_softcapping,
            };
            try self.device.submitKernelEx(rk.q, rk.k.solospec.carry_part, .{ n_parts, m_tot, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_args), null, q_pipe);
        }
        if (w == 1) {
            const rk0 = self.rankAt(0);
            const cf_args = abi.Hix2SoloSpecCarryFinalArgs{
                .part_vals_va = verify.solospec_carry_part_vals_vas[0],
                .part_ids_va = verify.solospec_carry_part_ids_vas[0],
                .out_argmax_va = if (self.solospec_draft_active) verify.preds_vas[0] else 0,
                .out_ids_va = verify.solospec_carry_ids_vas[0],
                .out_wts_va = verify.solospec_carry_wts_vas[0],
                .m_tokens = m_tot,
                .num_parts = n_parts,
                .topk = verify.solospec_carry_topk,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk0.q, rk0.k.solospec.carry_final, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cf_args), null, q_pipe);
        } else if (self.tp_group) |*tpg| {
            const need_p2p_bytes = @as(usize, m_tot) * @as(usize, n_parts) * @as(usize, verify.solospec_carry_topk) * 8;
            if (need_p2p_bytes <= tpg.max_bytes) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const tm_args = abi.Hix2SoloSpecCarryTpMergeArgs{
                        .p2p_state_va = tpg.state_vas[r],
                        .part_vals_va = verify.solospec_carry_part_vals_vas[r],
                        .part_ids_va = verify.solospec_carry_part_ids_vas[r],
                        .out_argmax_va = if (self.solospec_draft_active) verify.preds_vas[r] else 0,
                        .out_ids_va = verify.solospec_carry_ids_vas[r],
                        .out_wts_va = verify.solospec_carry_wts_vas[r],
                        .m_tokens = m_tot,
                        .num_parts = n_parts,
                        .topk = verify.solospec_carry_topk,
                        .vocab_offset = rk.w.sh.vocab_start,
                        .n_blocks = 1,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.solospec.carry_tp_merge, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tm_args), null, q_pipe);
                }
            }
        }
        if (self.solospec_draft_active) {
            if (active_capture.*) {
                try finishCapturedGraphs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, !use_split_head);
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            return;
        }
    }

    if (w == 1) {
        const rk = self.rankAt(0);
        const use_two_stage = (vocab_size >= 4096);
        const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
        for (0..m_tot) |row| {
            const lg_va = verify.logits_vas[0] + @as(u64, row) * @as(u64, vocab_size) * 4;
            const opts = if (row == 0) q_pipe else q_par;
            if (use_two_stage) {
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = lg_va,
                    .part_val_va = verify.argmax_part_val_vas[0] + @as(u64, row) * 64 * 4,
                    .part_idx_va = verify.argmax_part_idx_vas[0] + @as(u64, row) * 64 * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, chainOpts(opts, rk.k.softcap_argmax_part_chain, m_tot));
            } else {
                const am_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = lg_va,
                    .out_tok_va = verify.preds_vas[0] + @as(u64, row) * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, chainOpts(opts, rk.k.softcap_argmax_chain, m_tot));
            }
        }
        if (use_two_stage) {
            for (0..m_tot) |row| {
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = verify.argmax_part_val_vas[0] + @as(u64, row) * 64 * 4,
                    .part_idx_va = verify.argmax_part_idx_vas[0] + @as(u64, row) * 64 * 4,
                    .out_tok_va = verify.preds_vas[0] + @as(u64, row) * 4,
                    .out_val_va = 0,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, chainOpts(if (row == 0) q_pipe else q_par, rk.k.softcap_argmax_final_chain, m_tot));
            }
        }
        if (active_capture.*) {
            try finishCapturedGraphs(self, 1, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, !use_split_head);
        } else {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
    } else {
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
        var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;
            val_vas[r] = verify.tp_val_vas[r];
            idx_vas[r] = verify.tp_idx_vas[r];
            out_tok_vas[r] = verify.preds_vas[r];
            vocab_offs[r] = rk.w.sh.vocab_start;
            tp_sigs_val[r] = rk.sig.*;
            if (v_loc >= 4096) {
                const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                for (0..m_tot) |row| {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = verify.logits_vas[r] + @as(u64, row) * @as(u64, v_loc) * 4,
                        .part_val_va = verify.argmax_part_val_vas[r] + @as(u64, row) * 64 * 4,
                        .part_idx_va = verify.argmax_part_idx_vas[r] + @as(u64, row) * 64 * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (row == 0) q_pipe else q_par);
                }
                for (0..m_tot) |row| {
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = verify.argmax_part_val_vas[r] + @as(u64, row) * 64 * 4,
                        .part_idx_va = verify.argmax_part_idx_vas[r] + @as(u64, row) * 64 * 4,
                        .out_tok_va = verify.tp_idx_vas[r] + @as(u64, row) * 4,
                        .out_val_va = verify.tp_val_vas[r] + @as(u64, row) * 4,
                        .num_parts = n_parts_tp,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (row == 0) q_pipe else q_par);
                }
            } else {
                for (0..m_tot) |row| {
                    const sav = abi.Hix2SoftcapArgmaxValArgs{
                        .logits_va = verify.logits_vas[r] + @as(u64, row) * @as(u64, v_loc) * 4,
                        .out_val_va = verify.tp_val_vas[r] + @as(u64, row) * 4,
                        .out_idx_va = verify.tp_idx_vas[r] + @as(u64, row) * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (row == 0) q_pipe else q_par);
                }
            }
        }
        if (active_capture.*) {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], m_tot, self.tp_queues[0..w], null);
            try finishCapturedGraphs(self, w, active_capture, tp_capturing, submitted_work, active_graphs, patch_data, .step_sig, !use_split_head);
        } else {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], m_tot, self.tp_queues[0..w], tp_sigs_val[0..w]);
        }
    }
}

fn checkMetalBatchGuards(
    self: anytype,
    items: []const types.BatchSeqItem,
    is_verify: bool,
    is_async: bool,
) !void {
    if (!self.k.is_metal) return;
    if (self.tp_world != 1) return error.UnsupportedMetalQwen4Tp;
    _ = is_verify;
    if (is_async) return error.UnsupportedMetalQwen4Forward;
    if (self.cfg.kv_mode != .fp16 and !KvPagerMod.isHi2Kv(self.cfg.kv_mode)) return error.UnsupportedMetalQwen4KvMode;
    if (self.w.expert_pager != null) return error.UnsupportedMetalQwen4ExpertPager;
    if (self.cpu_tail != null) return error.UnsupportedMetalQwen4CpuTail;
    if (self.spotlight != null) return error.SpotlightNotSupported;
    if (self.solospec_draft_active or self.dflash2_capture_active) return error.UnsupportedSpeculatorOnMetal;
    for (items) |it| {
        if (it.sl.vis_dst_pos.len > 0) return error.UnsupportedMetalQwen4Vision;
    }
}

fn forwardBatchImpl(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
    verify_opt: ?VerifyBatchOpts,
    pipeline_out: ?*BatchSubmitOut,
) !void {
    if (items.len == 0 or items.len > self.cfg.max_active_seqs or (verify_opt == null and out_tokens.len < items.len)) {
        return error.InvalidBatchSize;
    }
    try checkMetalBatchGuards(self, items, verify_opt != null, pipeline_out != null);
    if (verify_opt == null) {
        @memset(out_tokens[0..items.len], 0);
    }

    var is_pure_decode_batch = (items.len > 0);
    for (items) |it| {
        if (!it.is_decode) {
            is_pure_decode_batch = false;
            break;
        }
    }

    if (!self.k.is_metal and
        verify_opt == null and
        !self.mtp_capture_sync and
        !self.dflash2_capture_active and
        self.supportsDecodeMegakernel() and
        items.len == 1 and
        items[0].tokens.len == 1 and
        items[0].do_sample and
        !items[0].sampling.logprobs)
    {
        if (self.cfg.enforce_zero_eager_decode) {
            const mega_sink = aql_graph.GraphCaptureSink.forMegakernel(.strict_zero_eager);
            _ = try mega_sink.resolveServeDecodePath(0, 1);
        }
        try self.drainInflightPrefill();
        if (is_pure_decode_batch) {
            if (pipeline_out) |pout| {
                const sub = try forwardMegakernelSubmitAsync(self, items[0]);
                var seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                @memcpy(seqs[0..sub.mega_seqs.len], &sub.mega_seqs);
                pout.* = .{
                    .mode = .megakernel,
                    .ple_async_active = sub.ple_async_active,
                    .n_sample = 1,
                    .m_tot = 1,
                    .t0_ns = sub.t0_ns,
                    .sliced_m1 = sub.sliced_m1,
                    .mega_seqs = seqs,
                };
                return;
            }
        }
        try forwardMegakernelStep(self, items[0], &out_tokens[0]);
        return;
    }
    self.stopMegaWorker();
    if (verify_opt == null) {
        self.stopVerifyMegaWorker();
        if (self.mtp) |*mt| {
            try mt.syncAllDirtyBankToLive(self);
        }
        if (self.dflash2) |*df| {
            try df.syncAllDirtyBankToLive(self);
        }
        if (self.solospec) |*ss| {
            try ss.syncAllDirtyBankToLive(self);
        }
    }

    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    const t0_ns: u64 = if (prof_opt != null) prof_mod.nowMonotonicNs() else 0;
    const w: usize = @intCast(self.tp_world);
    const want_async_submit: bool = (pipeline_out != null) and
        (verify_opt == null) and
        is_pure_decode_batch and
        self.step_pipeline.enabled and
        self.chunk_sigs_inited and
        (self.step_io_bufs[0] != null) and
        (self.w.expert_pager == null) and
        (self.cpu_tail == null) and
        (self.w.num_ple_layers == 0 or self.ple_worker.use_async) and
        (prof_opt == null or !prof_opt.?.wantPhases());
    const mc = &self.w.mc;
    var m_tot: u32 = 0;
    var n_sample: u32 = 0;
    var any_stochastic = false;
    var pos_step_arr: [256]u32 = undefined;
    var len_step_arr: [256]u32 = undefined;
    var slot_step_arr: [256]usize = undefined;
    var end_step_arr: [256]usize = undefined;
    std.debug.assert(items.len <= pos_step_arr.len);
    for (items, 0..) |it, bi| {
        const len_i: u32 = @intCast(it.tokens.len);
        const active_len_i: u32 = verifyItemActiveLen(verify_opt, bi, len_i);
        if (len_i == 0 or m_tot + len_i > self.cfg.max_chunk) return error.InvalidChunkSize;
        self.batch_tok_offs[bi] = m_tot;
        @memcpy(self.host_batch_toks[m_tot .. m_tot + len_i], it.tokens);
        m_tot += len_i;
        pos_step_arr[bi] = it.pos_start;
        len_step_arr[bi] = active_len_i;
        slot_step_arr[bi] = it.sl.slot_idx;
        end_step_arr[bi] = it.pos_start + active_len_i;
        if (verify_opt == null and it.do_sample) {
            self.batch_sample_idx[n_sample] = @intCast(bi);
            n_sample += 1;
            if (it.sampling.temperature > 0.0) any_stochastic = true;
        }
    }

    const qsa_stage_active: bool = blk_stg: {
        const rk0_st = self.rankAt(0);
        const qs0 = if (rk0_st.qsa_kvstream.*) |*q| q else break :blk_stg false;
        break :blk_stg computeQsaStageMode(qs0, pos_step_arr[0..items.len], len_step_arr[0..items.len]);
    };

    var steer_ctx = SteerStepCtx{};
    var glp_alphas_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var glp_masks_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    if (self.steer) |*st| {
        if (self.chunk_inflight[0]) try self.drainChunkSlot(0);
        if (self.chunk_inflight[1]) try self.drainChunkSlot(1);
        var tok_cursor: usize = 0;
        for (items) |it| {
            const a_i = it.sampling.steer_alpha orelse st.default_alpha;
            const len_i = it.tokens.len;
            @memset(st.host_tok_alphas[tok_cursor .. tok_cursor + len_i], a_i);
            tok_cursor += len_i;
        }
        steer_ctx.active = true;
        for (0..w) |r| {
            steer_ctx.step_ctxs[r] = try st.ranks[r].prepareStepSlices(st.host_tok_alphas[0..m_tot], null);
            glp_alphas_vas[r] = steer_ctx.step_ctxs[r].alphas_va;
            glp_masks_vas[r] = steer_ctx.step_ctxs[r].masks_va;
        }
    }

    var has_ungrouped_hi2v7 = false;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        for (rk.w.layers) |*lw| {
            if (lw.moe.w13.isV7() and lw.moe.w2.isV7() and !canUseGroupedHi2V7Moe(rk, lw, m_tot * mc.activeMoeTopk(), mc.hidden_size, lw.moe.inter_local)) {
                has_ungrouped_hi2v7 = true;
                break;
            }
        }
        if (has_ungrouped_hi2v7) break;
    }
    const metal_async_ple = self.k.is_metal and self.w.num_ple_layers > 0 and self.ple_worker.use_async;
    const can_use_graph = (!metal_async_ple) and (!has_ungrouped_hi2v7) and (self.spotlight == null) and canUseForwardGraph(self.cfg.enable_graphs, self.qsa_ws != null, qsa_stage_active, items, verify_opt, mc.indexer_compress_ratio);
    const use_split_graph = can_use_graph and (self.w.expert_pager != null);
    const graph_eligible = (!self.k.is_metal) and (!has_ungrouped_hi2v7) and (self.spotlight == null) and isForwardGraphRequired(self.qsa_ws != null, qsa_stage_active, items, verify_opt, mc.indexer_compress_ratio);
    const sink_mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
        .strict_zero_eager
    else
        .allow_eager_fallback;
    var graph_sink_opt: ?aql_graph.GraphCaptureSink = if (graph_eligible)
        try aql_graph.GraphCaptureSink.init(sink_mode, can_use_graph)
    else
        null;
    const io_slot: u8 = if (want_async_submit or !can_use_graph) self.step_pipeline.acquireIoSlot() else 0;
    if (self.chunk_inflight[io_slot]) {
        try self.drainChunkSlot(io_slot);
    }
    var async_sig_arr: [abi.HIX2_TP_MAX_WORLD]*hal.Signal = undefined;
    for (0..w) |r| {
        async_sig_arr[r] = if (want_async_submit) &self.chunk_sigs[r][io_slot] else self.rankAt(r).sig;
    }

    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const eff_budget: u32 = self.effectiveIndexerBudget();
    const vocab_size: u32 = mc.vocab_size;
    const ng_eos: u32 = self.w.mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;

    var used_pinned_tok = true;
    var rank_stage_counts: [abi.HIX2_TP_MAX_WORLD]?qsa_kvstream_mod.QsaKvStream.StageCounts = @splat(null);
    var need_stream_drain = qsa_stage_active;
    if (!qsa_stage_active) {
        for (0..w) |r| {
            if (self.rankAt(r).qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    need_stream_drain = true;
                    break;
                }
            }
        }
    }
    if (need_stream_drain) {
        try self.drainInflightPrefill();
    }
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.kv_pager.*) |*kp| {
            for (items, 0..) |it, bi| {
                try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, len_step_arr[bi]);
            }
            try kp.syncTablesToDevice(self.device, rk.state_arena);
        }
        if (rk.qsa_kvstream.*) |*qs| {
            if (qsa_stage_active) {
                const kp_s = &(rk.kv_pager.*.?);
                const sc = (if (items.len == 1)
                    try qs.tryBuildAndUploadInRingPrefill(kp_s, slot_step_arr[0], pos_step_arr[0], end_step_arr[0])
                else
                    null) orelse try qs.buildAndUploadCompactedStage(kp_s, slot_step_arr[0..items.len], pos_step_arr[0..items.len], end_step_arr[0..items.len]);
                qs.ring_dirty = true;
                rank_stage_counts[r] = sc;
            } else if (qs.ring_dirty) {
                const kp_s = &(rk.kv_pager.*.?);
                if (!try qs.seedRingMapsFromInRingPrefill(self.device, kp_s)) {
                    try qs.submitResetRingAllLayers(self.device, rk.q, rk.k.qsa_kv_reset_ring, q_pipe);
                }
            }
        }
        if (self.step_io_bufs[r]) |io_buf| {
            if (io_buf.host_ptr) |hp| {
                const dst: [*]u32 = @ptrCast(@alignCast(hp + @as(usize, io_slot) * self.step_io_tok_stride));
                @memcpy(dst[0..m_tot], self.host_batch_toks[0..m_tot]);
                continue;
            }
        }
        used_pinned_tok = false;
        try rk.scratch_arena.copyIn(self.device, rk.scratch.tok_ids, std.mem.sliceAsBytes(self.host_batch_toks[0..m_tot]));
    }
    if (qsa_stage_active) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (rank_stage_counts[r]) |sc| {
                    if (sc.n_copy > 0) {
                        try qs.submitLayerStageCopy(self.device, rk.k.qsa_kv_stage_copy, 0, sc.n_copy, &.{}, &qs.stage_done_sigs[0]);
                    }
                }
            }
        }
    }
    if (used_pinned_tok or steer_ctx.active) {
        if (comptime @import("builtin").cpu.arch == .x86_64) asm volatile ("sfence" ::: .{ .memory = true }) else if (comptime @import("builtin").cpu.arch == .aarch64) asm volatile ("dmb ishst" ::: .{ .memory = true });
    }

    const ple_dim: usize = mc.ple_embed_dim;
    const ple_e_stride: usize = types.pleEStrideBytes(m_tot, ple_dim);
    var ple_buf_used: u8 = io_slot;
    var ple_async_active = false;
    defer if (ple_async_active) {
        self.ple_worker.waitDone() catch {};
        self.ple_job_pending = false;
    };
    const ple_mode: u8 = if (self.w.num_ple_layers == 0)
        0
    else if (self.ple_worker.use_async)
        1
    else
        3;

    if (self.w.num_ple_layers > 0) {
        if (self.ple_worker.use_async) {
            if (self.ple_job_pending) {
                self.ple_job_pending = false;
                try self.ple_worker.waitDone();
            }
            ple_buf_used = io_slot;
            self.ple_buf_idx = io_slot ^ 1;
            for (items, 0..) |it, bi| {
                self.batch_ple_slices[bi] = .{
                    .history_ptr = it.sl.history.items.ptr,
                    .history_len = it.sl.history.items.len,
                    .pos_start = it.pos_start,
                    .tok_off = self.batch_tok_offs[bi],
                    .len = @intCast(it.tokens.len),
                };
            }
            try self.ple_worker.startJob(io_slot, m_tot, ple_e_stride, ng_eos, self.batch_ple_slices[0..items.len]);
            ple_async_active = true;
        } else {
            const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            var n_disk: usize = 0;
            for (self.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
                const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. @as(usize, m_tot) * ple_dim];
                for (items, 0..) |it, bi| {
                    const it_rids = rids_slice[@as(usize, self.batch_tok_offs[bi]) * n_ng_heads ..][0 .. it.tokens.len * n_ng_heads];
                    try ngram.computeNgramRowIdsFromHistory(
                        it.sl.history.items,
                        it.pos_start,
                        it.tokens.len,
                        ng_eos,
                        mc.ngram_size,
                        mc.heads_per_ngram,
                        pw.layer_multipliers,
                        pw.ngram_vocab_sizes,
                        pw.ngram_offsets,
                        it_rids,
                    );
                }
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => |descs| {
                        self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                        n_disk += 1;
                    },
                }
            }
            if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
            const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + @as(usize, m_tot) * ple_dim * 2;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try rk.scratch_arena.copyIn(self.device, rk.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }
    }

    var pos_arr: [types.GRAPH_MAX_BATCH]u32 = @splat(0);
    var tok_len_arr: [types.GRAPH_MAX_BATCH]u32 = @splat(1);
    var rand_arr: [types.GRAPH_MAX_BATCH]f32 = @splat(0);
    var temp_arr: [types.GRAPH_MAX_BATCH]f32 = @splat(1.0);
    var top_p_arr: [types.GRAPH_MAX_BATCH]f32 = @splat(1.0);
    var top_k_arr: [types.GRAPH_MAX_BATCH]u32 = @splat(0);
    var rope_delta_arr: [types.GRAPH_MAX_BATCH]i32 = @splat(0);
    var graph_replayed = false;
    var active_capture = false;
    var active_graphs: [abi.HIX2_TP_MAX_WORLD]?*aql_graph.AqlGraph = @splat(null);
    var captured_this_call = false;
    var tp_entries: [abi.HIX2_TP_MAX_WORLD]*types.Qwen4GraphEntry = undefined;
    var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
    var submitted_work: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
    var drain_ok: bool = true;
    var split_plans: [abi.HIX2_TP_MAX_WORLD]?*types.Qwen4SplitGraphCache.Plan = @splat(null);
    var split_any_hit = false;
    var split_any_cap = false;
    var use_dual_stage = false;
    errdefer {
        for (0..w) |r| {
            if (tp_capturing[r]) {
                self.device.endGraphCapture(self.rankAt(r).q) catch {
                    drain_ok = false;
                };
                tp_capturing[r] = false;
            }
        }
        for (0..w) |r| {
            if (submitted_work[r]) {
                const rk = self.rankAt(r);
                const barrier_ok = blk_b: {
                    self.device.submitBarrier(rk.q, &.{}, rk.sig) catch break :blk_b false;
                    self.device.waitSignal(rk.q, rk.sig, 10_000_000_000) catch break :blk_b false;
                    submitted_work[r] = false;
                    break :blk_b true;
                };
                if (!barrier_ok) drain_ok = false;
            }
        }
        if (drain_ok) {
            for (0..w) |r| {
                if (use_split_graph) {
                    if (split_any_cap or active_capture) {
                        if (split_plans[r]) |sp| self.rankSplitGraphCache(r).invalidate(sp);
                    }
                } else if (active_capture) {
                    self.rankGraphCache(r).invalidate(tp_entries[r]);
                }
                if (self.rankAt(r).w.expert_pager) |*ep| {
                    if (use_dual_stage) ep.drainPrefillColdStage(self.rankAt(r).q) catch {};
                    ep.unpinAllLayers();
                }
            }
        }
    }

    const pp_stage: pp_plan.StageSlice = if (comptime @hasField(@TypeOf(self.*), "pp_stage"))
        (self.pp_stage orelse pp_plan.StageSlice.fullModel(@intCast(self.w.layers.len)))
    else
        pp_plan.StageSlice.fullModel(@intCast(self.w.layers.len));
    const pp_ch = try validatePpStageChannels(self, w, pp_stage);
    try validatePpTokenReturnMode(self, w, pp_stage, n_sample, any_stochastic);
    const pp_has_in = pp_ch.has_in;
    const pp_has_out = pp_ch.has_out;
    const pp_seq_cur: u32 = if (comptime @hasField(@TypeOf(self.*), "pp_seq"))
        (if (self.pp_seq == 0) 1 else self.pp_seq)
    else
        1;
    var pp_seq_used = false;
    defer if (pp_seq_used) {
        if (comptime @hasField(@TypeOf(self.*), "pp_seq")) {
            _ = self.advancePpSeq();
        }
    };
    var pp_in_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var pp_in_flag_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var pp_out_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var pp_out_flag_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    if (comptime @hasField(@TypeOf(self.*), "pp_in")) {
        for (0..w) |r| {
            if (self.pp_in[r]) |ch| {
                pp_in_stage_vas[r] = ch.stageSlotVaLocal(pp_seq_cur);
                pp_in_flag_vas[r] = ch.flagVaLocal(pp_seq_cur);
            }
        }
    }
    if (comptime @hasField(@TypeOf(self.*), "pp_out")) {
        for (0..w) |r| {
            if (self.pp_out[r]) |ch| {
                pp_out_stage_vas[r] = ch.stageSlotVaRemote(pp_seq_cur);
                pp_out_flag_vas[r] = ch.flagVaRemote(pp_seq_cur);
            }
        }
    }
    const pp_slot_cur: u32 = pp_seq_cur % abi.HIX2_PP_MAX_SLOTS;

    const patch_len: usize = if (can_use_graph) items.len else 0;
    const patch_data = CapturePatchData{
        .pos = pos_arr[0..patch_len],
        .tok_len = tok_len_arr[0..patch_len],
        .rand = rand_arr[0..patch_len],
        .temp = temp_arr[0..patch_len],
        .top_p = top_p_arr[0..patch_len],
        .pp_seq = if (pp_has_in or pp_has_out) pp_seq_cur else 0,
        .pp_slot = pp_slot_cur,
        .pp_in_stage_vas = pp_in_stage_vas,
        .pp_in_flag_vas = pp_in_flag_vas,
        .pp_out_stage_vas = pp_out_stage_vas,
        .pp_out_flag_vas = pp_out_flag_vas,
        .top_k = top_k_arr[0..patch_len],
        .rope_delta = rope_delta_arr[0..patch_len],
        .ple_async_active = ple_async_active,
        .ple_buf_used = ple_buf_used,
        .ple_e_stride = ple_e_stride,
        .base_bank = if (verify_opt) |vo| vo.base_bank else 0,
        .glp_alphas_vas = glp_alphas_vas,
        .glp_masks_vas = glp_masks_vas,
    };

    if (can_use_graph) {
        var g_key: types.Qwen4GraphKey = .{
            .n_seqs = @intCast(items.len),
            .m_tokens = @intCast(m_tot),
            .is_verify = if (verify_opt != null)
                (if (self.solospec_draft_active)
                    @as(u8, 5)
                else if (verify_opt.?.solospec_carry_part_vals_vas[0] != 0)
                    @as(u8, 6)
                else if (self.dflash2_capture_active)
                    @as(u8, 2)
                else
                    @as(u8, 1))
            else if (self.dflash2_capture_active)
                (if (n_sample == 0) @as(u8, 3) else @as(u8, 4))
            else
                0,
            .ple_mode = ple_mode,
            .need_full_logits = if (verify_opt != null and verify_opt.?.need_full_logits) 1 else 0,
            .verify_num_banks = if (verify_opt) |vo| vo.num_banks else 0,
            .io_slot = if (want_async_submit) io_slot else 0,
            .steer_enabled = steer_ctx.active,
        };
        const rk0_g = self.rankAt(0);
        const h_kv0_g: u32 = rk0_g.w.sh.h_kv_local;
        const batch_n_g: u32 = @intCast(items.len);
        var split_tok_cursor_g: u32 = 0;
        for (items, 0..) |it, bi| {
            const active_len_i: u32 = len_step_arr[bi];
            const pad_len_i: u32 = @intCast(it.tokens.len);
            pos_arr[bi] = it.pos_start;
            tok_len_arr[bi] = active_len_i;
            rope_delta_arr[bi] = it.sl.rope_delta;
            g_key.slots[bi] = @intCast(it.sl.slot_idx);
            g_key.tok_lens[bi] = @intCast(pad_len_i);
            if (verify_opt == null and it.do_sample) {
                g_key.sample_mask |= @as(u32, 1) << @intCast(bi);
                if (it.sampling.temperature > 0.0) {
                    g_key.sampling_mask |= @as(u32, 1) << @intCast(bi);
                    rand_arr[bi] = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count);
                    temp_arr[bi] = it.sampling.temperature;
                    top_p_arr[bi] = it.sampling.top_p;
                    top_k_arr[bi] = it.sampling.top_k;
                }
            }
            const seq_len_total_i: u32 = it.pos_start + active_len_i;
            const use_sparse_i = qsaUseSparseForSeqLen(seq_len_total_i, eff_budget, mc.indexer_compress_ratio, util.env.getQsaSharedTopkEnabled());
            if (use_sparse_i) g_key.sparse_mask |= @as(u32, 1) << @intCast(bi);
            const span_i: u32 = if (use_sparse_i) @min(seq_len_total_i, eff_budget) else seq_len_total_i;
            if (pad_len_i <= (if (rk0_g.k.is_metal) @as(u32, 8) else @as(u32, 4)) and span_i >= 128 and split_tok_cursor_g + pad_len_i <= self.max_split_toks) {
                g_key.split_cnts[bi] = @intCast(computeQsaNumSplits(self.device, @intCast(rk0_g.dev_idx), h_kv0_g, pad_len_i, span_i, batch_n_g));
                split_tok_cursor_g += pad_len_i;
            }
        }
        if (use_split_graph) {
            const num_segs = 2 * self.w.layers.len + 1;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                var hit_sp = false;
                split_plans[r] = try self.rankSplitGraphCache(r).acquirePlan(self.allocator, rk.dev_idx, g_key, num_segs, &hit_sp);
            }
            const max_sel_sp: u32 = @max(@as(u32, 1), eff_budget / @max(@as(u32, 1), mc.indexer_compress_ratio));
            writeAllQsaLayerResolveItems(self, w, items.len, eff_budget, max_sel_sp, slot_step_arr[0..items.len], pos_step_arr[0..items.len], len_step_arr[0..items.len]);
        } else {
            var caches_g: [abi.HIX2_TP_MAX_WORLD]*types.Qwen4GraphCache = undefined;
            var dev_idxs_g: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (0..w) |r| {
                caches_g[r] = self.rankGraphCache(r);
                dev_idxs_g[r] = self.rankAt(r).dev_idx;
            }
            var mrc: aql_graph.MultiRankCapture(abi.HIX2_TP_MAX_WORLD, types.Qwen4GraphCache) = .{};
            if (try mrc.prepare(self.allocator, self.device, caches_g[0..w], self.tp_queues[0..w], dev_idxs_g[0..w], g_key)) {
                if (prof_opt) |p| {
                    p.resetStepPhaseMarks();
                    if (!p.wantPhases() or mrc.entries[0].graph.phase_marks.items.len == 0) {
                        if (p.allocPhaseSignal(.step_total)) |ssig| {
                            try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ssig, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                        }
                    }
                }
                const max_sel_replay: u32 = @max(@as(u32, 1), eff_budget / @max(@as(u32, 1), mc.indexer_compress_ratio));
                writeAllQsaLayerResolveItems(self, w, items.len, eff_budget, max_sel_replay, slot_step_arr[0..items.len], pos_step_arr[0..items.len], len_step_arr[0..items.len]);
                const need_sig = !(verify_opt == null and n_sample > 0 and w > 1 and any_stochastic and !allTpLogitsStaged(self, w, n_sample));
                if (graph_sink_opt) |*gs| {
                    for (0..w) |r| try gs.validateBeforeReplay(&mrc.entries[r].graph);
                }
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    mrc.entries[r].graph.applyPatchContext(buildRankPatchCtx(self, r, patch_data));
                    submitted_work[r] = true;
                    const step_sig_r: ?*hal.Signal = if (need_sig) (if (want_async_submit) async_sig_arr[r] else rk.sig) else null;
                    try replayGraphRank(self, r, rk.q, &mrc.entries[r].graph, step_sig_r, true);
                }
                self.graph_hits += 1;
                graph_replayed = true;
                if (pp_has_in or pp_has_out) pp_seq_used = true;
                if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&mrc.entries[0].graph, false);
            } else {
                const use_chain_for_m = util.env.getAqlChainEnabled() and m_tot >= 1 and m_tot <= hal.MAX_AQL_CHAIN_M;
                for (0..w) |r| {
                    tp_entries[r] = mrc.entries[r];
                    active_graphs[r] = &tp_entries[r].graph;
                    tp_capturing[r] = true;
                    if (use_chain_for_m) {
                        const rk = self.rankAt(r);
                        try tp_entries[r].graph.enableChain(self.device.gpuInfo(rk.dev_idx));
                    }
                }
                if (graph_sink_opt) |*gs| gs.markCaptureStart(&tp_entries[0].graph);
                active_capture = true;
                captured_this_call = true;
            }
        }
    }
    steer_ctx.active_graphs_ptr = &active_graphs;
    steer_ctx.capturing_ptr = &active_capture;

    var can_async_commit = want_async_submit and (pp_stage.has_embed or !pp_has_in);
    if (!graph_replayed) {
        var mrope_src: ?[]const u32 = null;
        var vis_cnt: usize = 0;
        for (items) |it| {
            if (itemUsesMropeTable(it, mc.indexer_compress_ratio)) mrope_src = it.sl.mrope_pos;
            if (it.sl.vis_dst_pos.len > 0 and it.tokens.len > 0) {
                const lo = it.pos_start;
                const hi = it.pos_start + @as(u32, @intCast(it.tokens.len));
                for (it.sl.vis_dst_pos) |dp| {
                    if (dp >= lo and dp < hi) vis_cnt += 1;
                }
            }
        }
        if (vis_cnt > 0 or mrope_src != null) {
            can_async_commit = false;
        }
        var vis_emb_tmp: []u16 = &.{};
        var vis_dst_tmp: []u32 = &.{};
        defer {
            if (vis_emb_tmp.len > 0) self.allocator.free(vis_emb_tmp);
            if (vis_dst_tmp.len > 0) self.allocator.free(vis_dst_tmp);
        }
        if (vis_cnt > 0) {
            vis_emb_tmp = try self.allocator.alloc(u16, vis_cnt * H);
            vis_dst_tmp = try self.allocator.alloc(u32, vis_cnt);
            var out_i: usize = 0;
            for (items, 0..) |it, bi| {
                if (it.sl.vis_dst_pos.len == 0 or it.tokens.len == 0) continue;
                const lo = it.pos_start;
                const hi = it.pos_start + @as(u32, @intCast(it.tokens.len));
                const toff = self.batch_tok_offs[bi];
                for (it.sl.vis_dst_pos, 0..) |dp, vi| {
                    if (dp >= lo and dp < hi) {
                        vis_dst_tmp[out_i] = toff + (dp - lo);
                        @memcpy(vis_emb_tmp[out_i * H ..][0..H], it.sl.vis_emb[vi * H ..][0..H]);
                        out_i += 1;
                    }
                }
            }
        }

        if (prof_opt) |p| {
            p.resetStepPhaseMarks();
            if (!active_capture) {
                p.beginKernelTraceStep();
                if (p.allocPhaseSignal(.step_total)) |ssig| {
                    try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ssig, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                }
            }
        }
        const seg0_split_hit = use_split_graph and types.Qwen4SplitGraphCache.allHavePackets(split_plans[0..w], 0);
        if (use_split_graph and !seg0_split_hit) {
            try beginSplitSegmentCapture(self, w, &split_plans, 0, &active_capture, &tp_capturing, &active_graphs);
            split_any_cap = true;
        }
        const act_bytes: u32 = @intCast(@as(usize, m_tot) * @as(usize, HC * H) * 2);

        if (!seg0_split_hit) {
            for (0..w) |r| {
                if (!tp_capturing[r]) submitted_work[r] = true;
                const rk = self.rankAt(r);
                if (!pp_stage.has_embed) {
                    if (pp_has_in) {
                        if (self.pp_in[r]) |ch_in| {
                            try ch_in.submitWaitRecvOn(self.device, rk.q, pp_seq_cur, rk.scratch.s.va, act_bytes, q_pipe);
                            pp_seq_used = true;
                            if (active_capture) {
                                if (active_graphs[r]) |g| try recordPpHandoffPatches(g, false, true);
                            }
                        }
                    }
                    continue;
                }
                if (mrope_src) |mp| {
                    const bytes = std.mem.sliceAsBytes(mp);
                    if (bytes.len > rk.scratch.mrope_pos.size) return error.InvalidPromptLength;
                    try rk.scratch_arena.copyIn(self.device, rk.scratch.mrope_pos, bytes);
                }
                if (self.solospec_draft_active and self.solospec != null) {
                    const ss = &(self.solospec.?);
                    const ss_rr = &ss.ranks[r];
                    const se_args = abi.Hix2SoloSpecSoftEmbedArgs{
                        .ids_va = ss_rr.draft_in_ids_dev.va,
                        .wts_va = ss_rr.draft_in_wts_dev.va,
                        .row_data_va = rk.w.embed_row_i8.va,
                        .row_scale_va = rk.w.embed_row_scale.va,
                        .out_f16_va = rk.scratch.x.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .vocab_size = vocab_size,
                        .topk = ss.cfg.carry_topk,
                        .embed_is_f16 = 0,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.solospec.soft_embed, .{ m_tot, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&se_args), null, q_pipe);
                } else {
                    const em_args = abi.Hix2Qwen4EmbedInt8Args{
                        .tok_ids_va = self.stepTokIdsVa(r, io_slot, rk),
                        .row_i8_va = rk.w.embed_row_i8.va,
                        .row_scale_va = rk.w.embed_row_scale.va,
                        .out_f16_va = rk.scratch.x.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .vocab_size = vocab_size,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.embed_int8, .{ m_tot, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);
                }

                if (vis_cnt > 0) {
                    try rk.scratch_arena.copyIn(self.device, rk.scratch.vis_emb, std.mem.sliceAsBytes(vis_emb_tmp));
                    try rk.scratch_arena.copyIn(self.device, rk.scratch.vis_dst_pos, std.mem.sliceAsBytes(vis_dst_tmp));
                    const inj_args = abi.Hix2Qwen4EmbedInjectArgs{
                        .x_io_va = rk.scratch.x.va,
                        .vis_emb_va = rk.scratch.vis_emb.va,
                        .dst_pos_va = rk.scratch.vis_dst_pos.va,
                        .n_vis = @intCast(vis_cnt),
                        .hidden_size = H,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.embed_inject, .{ @intCast(vis_cnt), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_pipe);
                }

                const exp_args = abi.Hix2Qwen4HcExpandArgs{
                    .x_va = rk.scratch.x.va,
                    .out_va = rk.scratch.s.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .hc_count = HC,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_expand, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_args), null, chainOpts(q_pipe, rk.k.hc_expand_chain, m_tot));
            }
        }

        var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            sub_out_vas[r] = self.rankAt(r).scratch.sub_out.va;
        }

        var next_hc_ready: NextHcReady = .{};
        const emit_phase = (prof_opt != null and prof_opt.?.wantPhases() and !active_capture and !use_split_graph);
        if (!seg0_split_hit) {
            if (emit_phase) {
                if (prof_opt.?.allocPhaseSignal(.embed_hc)) |ps| {
                    try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                }
            } else if (active_capture) {
                try active_graphs[0].?.markPhase(@backingInt(prof_mod.PhaseId.embed_hc));
            }
        }
        const layer_start: usize = @intCast(pp_stage.layer_start);
        const layer_end: usize = @intCast(pp_stage.layer_end);
        const num_layers = layer_end;
        use_dual_stage = (self.w.expert_pager != null) and !use_split_graph and !active_capture and
            (verify_opt == null) and (m_tot >= 128) and !self.rankAt(0).w.sh.moe_ep;
        if (use_dual_stage) {
            for (0..w) |r| {
                if (self.rankAt(r).w.expert_pager) |*ep_r| {
                    if (!ep_r.canUsePrefillDualStage()) {
                        use_dual_stage = false;
                        break;
                    }
                } else {
                    use_dual_stage = false;
                    break;
                }
            }
        }
        if (use_dual_stage) {
            can_async_commit = false;
            for (0..w) |r| {
                try self.rankAt(r).w.expert_pager.?.drainAllPoolsAndUnpin();
            }
            for (0..w) |r| {
                try self.rankAt(r).w.expert_pager.?.beginPrefillColdStage(layer_start);
            }
        }
        if (m_tot >= 128 and self.w.expert_pager != null) {
            const ds_cap = if (self.rankAt(0).w.expert_pager) |ep| ep.core.dual_stage_cap else 0;
            const S = struct {
                var logged: bool = false;
            };
            if (!S.logged) {
                S.logged = true;
                std.log.info("qwen4 prefill pager: m_tot={d} use_dual_stage={} dual_stage_cap={d} use_split_graph={}", .{
                    m_tot, use_dual_stage, ds_cap, use_split_graph,
                });
            }
        }
        for (layer_start..layer_end) |l| {
            if (use_dual_stage and l + 1 < num_layers) {
                for (0..w) |r| {
                    try self.rankAt(r).w.expert_pager.?.beginPrefillColdStage(l + 1);
                }
            }
            const seg_pre = splitPreSegIndex(l, layer_start);
            const skip_pre = use_split_graph and ((l == layer_start and seg0_split_hit) or (l > layer_start and types.Qwen4SplitGraphCache.allHavePackets(split_plans[0..w], seg_pre)));
            if (skip_pre) {
                try replaySplitSegment(self, w, &split_plans, seg_pre, patch_data, .drain_sig, &submitted_work);
                if (l == layer_start and pp_has_in) pp_seq_used = true;
                split_any_hit = true;
            } else {
                if (use_split_graph and l > layer_start) {
                    try beginSplitSegmentCapture(self, w, &split_plans, seg_pre, &active_capture, &tp_capturing, &active_graphs);
                    split_any_cap = true;
                }
                if (!active_capture) {
                    for (0..w) |r| submitted_work[r] = true;
                }
                if (l > layer_start and steer_ctx.active and self.steer.?.plan.hook_point == .hc_fold_pre_engram) {
                    try submitSteerSite(self, steer_ctx, l - 1, m_tot, w, false, io_slot);
                }
                const no_ple = (self.w.layers[l].ple == null);
                const cur_s_hat_ready = next_hc_ready.s_hat and no_ple;
                const cur_s_hat_i8 = next_hc_ready.s_hat_i8 and no_ple;
                const cur_inj_ready = next_hc_ready.inj and no_ple;
                const cur_s_hat_skip_f16 = next_hc_ready.s_hat_skip_f16 and no_ple;
                var attn_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_down_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_down_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_up_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_up_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var attn_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                // For large TP prefill chunks, avoid w× redundant GPU PCIe reads of host-pinned
                // ple_stage_bufs: each rank pulls only its 1/w slice into scratch.ple_key and
                // exchanges via P2P allGatherF16Async into scratch.ple_e (bit-exact, zero aliasing).
                const ple_pre_staged: bool = blk_ple_ag: {
                    if (no_ple or w <= 1 or !ple_async_active or active_capture or m_tot < 64) break :blk_ple_ag false;
                    const HCH_loc: u32 = HC * H;
                    if (HCH_loc < 64 or H < 64 or (ple_dim & 7) != 0) break :blk_ple_ag false;
                    const ple_elems: usize = @as(usize, m_tot) * ple_dim;
                    if ((ple_elems % w) != 0) break :blk_ple_ag false;
                    const slice_elems: usize = ple_elems / w;
                    if ((slice_elems & 7) != 0) break :blk_ple_ag false;
                    const slice_bytes: usize = slice_elems * 2;
                    if (slice_bytes > self.rankAt(0).scratch.ple_key.size) break :blk_ple_ag false;
                    if (self.tp_group == null) break :blk_ple_ag false;
                    const ple_idx = self.w.layers[l].ple_idx;
                    var ag_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var ag_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    const count_u32: u32 = @intCast(slice_bytes / 4);
                    const n_vec: u32 = count_u32 >> 2;
                    const copy_blocks: u32 = @min(@max((n_vec + 255) / 256, 1), 1024);
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        const sig_p = self.ple_worker.pleSig(r, ple_idx);
                        const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
                        if (ready_val != 0) {
                            try self.device.submitBarrierEx(rk.q, &.{sig_p}, null, .{
                                .barrier = false,
                                .acquire = .none,
                                .release = .none,
                                .flush_doorbell = false,
                            });
                        }
                        const src_va = self.ple_worker.ple_stage_vas[r][ple_buf_used] + @as(u64, ple_idx) * @as(u64, ple_e_stride) + @as(u64, r) * @as(u64, slice_bytes);
                        const dst_va = rk.scratch.ple_key.va;
                        const copy_args = abi.Hix2CopyBytesU32Args{
                            .src_va = src_va,
                            .dst_va = dst_va,
                            .count_u32 = count_u32,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ copy_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&copy_args), null, q_pipe);
                        ag_in_vas[r] = dst_va;
                        ag_out_vas[r] = rk.scratch.ple_e.va + @as(u64, ple_idx) * @as(u64, ple_e_stride);
                    }
                    try self.tp_group.?.allGatherF16Async(ag_in_vas[0..w], ag_out_vas[0..w], slice_elems, self.tp_queues[0..w]);
                    break :blk_ple_ag true;
                };
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const lw = &rk.w.layers[l];
                    attn_s_hat_vas[r] = rk.scratch.s_hat.va;
                    attn_down_vas[r] = lw.attn_hc.down.va;
                    attn_down_i8_vas[r] = lw.attn_hc.down_i8.va;
                    attn_down_sc_vas[r] = lw.attn_hc.down_sc.va;
                    attn_inj_vas[r] = lw.attn_hc.inj.va;
                    attn_up_vas[r] = lw.attn_hc.up.va;
                    attn_up_i8_vas[r] = lw.attn_hc.up_i8.va;
                    attn_up_sc_vas[r] = lw.attn_hc.up_sc.va;
                    attn_out_vas[r] = rk.scratch.blk_in.va;
                    try submitLayerPle(self, rk, lw, items, m_tot, ple_async_active, ple_buf_used, ple_e_stride, active_capture, if (active_capture) active_graphs[r] else null, verify_opt, ple_pre_staged);
                    if (!cur_s_hat_ready) {
                        const na = abi.Hix2Qwen4HcNormArgs{
                            .x_va = rk.scratch.s.va,
                            .weight_va = lw.attn_hc.norm.va,
                            .out_va = rk.scratch.s_hat.va,
                            .m_tokens = m_tot,
                            .hidden_size = H,
                            .hc_count = HC,
                            .eps = mc.rms_norm_eps,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, chainOpts(q_pipe, rk.k.hc_norm_chain, m_tot));
                    }
                }
                var attn_early_q_quant_done = false;
                if (next_hc_ready.down_done and no_ple and w == 1) {
                    const rk0 = self.rankAt(0);
                    const attn_q_vh = switch (rk0.w.layers[l].attn) {
                        .gdn => |*gw| gw.qkv,
                        .qsa => |*qw| qw.q,
                    };
                    if (canUseMetalHcUpCopySQuantA8(rk0, attn_q_vh)) {
                        _ = try submitHcUpCopySQuantA8(self, rk0, attn_up_vas[0], attn_up_i8_vas[0], attn_up_sc_vas[0], attn_out_vas[0], attn_inj_vas[0] != 0, attn_q_vh);
                        attn_early_q_quant_done = true;
                    } else {
                        try submitHcUpCopyS(self, rk0, attn_up_vas[0], attn_out_vas[0], attn_inj_vas[0] != 0);
                    }
                } else {
                    const rk0 = self.rankAt(0);
                    const attn_q_vh = switch (rk0.w.layers[l].attn) {
                        .gdn => |*gw| gw.qkv,
                        .qsa => |*qw| qw.q,
                    };
                    if (w == 1 and !cur_s_hat_i8 and !cur_inj_ready and !cur_s_hat_skip_f16 and
                        canUseMetalHcUpGateMixQuantA8M(rk0, m_tot, attn_q_vh))
                    {
                        try submitHcDownPhase(self, rk0, attn_s_hat_vas[0], attn_down_vas[0], attn_down_i8_vas[0], attn_down_sc_vas[0], attn_inj_vas[0], m_tot, false, false, false, false);
                        _ = try submitHcUpGateMixQuantA8M(self, rk0, attn_s_hat_vas[0], attn_up_vas[0], attn_up_i8_vas[0], attn_up_sc_vas[0], attn_out_vas[0], m_tot, attn_q_vh);
                        attn_early_q_quant_done = true;
                    } else if (w == 1 and !cur_s_hat_i8 and !cur_inj_ready and !cur_s_hat_skip_f16 and
                        canUseMetalHcUpGateMixQuantV5M(rk0, m_tot, attn_q_vh))
                    {
                        try submitHcDownPhase(self, rk0, attn_s_hat_vas[0], attn_down_vas[0], attn_down_i8_vas[0], attn_down_sc_vas[0], attn_inj_vas[0], m_tot, false, false, false, false);
                        try submitHcUpGateMixQuantV5M(self, rk0, attn_s_hat_vas[0], attn_up_vas[0], attn_out_vas[0], m_tot, attn_q_vh);
                        attn_early_q_quant_done = true;
                    } else {
                        try submitHcDownUpAllRanksOpt(self, w, m_tot, attn_s_hat_vas[0..w], attn_down_vas[0..w], attn_down_i8_vas[0..w], attn_down_sc_vas[0..w], attn_inj_vas[0..w], attn_up_vas[0..w], attn_up_i8_vas[0..w], attn_up_sc_vas[0..w], attn_out_vas[0..w], cur_s_hat_i8, cur_inj_ready, cur_s_hat_skip_f16);
                    }
                }
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const lw = &rk.w.layers[l];
                    if (r == 0) {
                        if (emit_phase) {
                            if (prof_opt.?.allocPhaseSignal(.hc_in)) |ps| {
                                try self.device.submitBarrierEx(rk.q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                            }
                        } else if (active_capture) {
                            try active_graphs[0].?.markPhase(@backingInt(prof_mod.PhaseId.hc_in));
                        }
                    }
                    switch (lw.attn) {
                        .gdn => |*gw| try submitLayerGdn(self, rk, l, lw, gw, items, m_tot, if (active_capture) active_graphs[r] else null, verify_opt, r == 0 and attn_early_q_quant_done),
                        .qsa => |*qw| try submitLayerQsa(self, rk, l, lw, qw, items, m_tot, r, if (active_capture) active_graphs[r] else null, verify_opt, rank_stage_counts[r], r == 0 and attn_early_q_quant_done),
                    }
                    if (r == 0) {
                        const p_id: prof_mod.PhaseId = if (lw.attn == .gdn) .gdn else .qsa;
                        if (emit_phase) {
                            if (prof_opt.?.allocPhaseSignal(p_id)) |ps| {
                                try self.device.submitBarrierEx(rk.q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                            }
                        } else if (active_capture) {
                            try active_graphs[0].?.markPhase(@backingInt(p_id));
                        }
                    }
                }

                if (w > 1) {
                    try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
                    try markRank0Phase(self, .all_reduce, emit_phase, if (active_capture) active_graphs[0] else null);
                }
                if (steer_ctx.active and (self.steer.?.plan.hook_point == .hc_fold_pre_engram or self.steer.?.plan.hook_point == .attn_out_pre_residual)) {
                    try submitSteerSite(self, steer_ctx, l, m_tot, w, true, io_slot);
                }
            }

            const is_last_layer = (l + 1 == num_layers);
            const next_has_ple = if (!is_last_layer) (self.w.layers[l + 1].ple != null) else false;
            const suppress_next_norm_fuse = if (steer_ctx.active) blk: {
                const st = &(self.steer.?);
                break :blk switch (st.plan.hook_point) {
                    .residual_stream_post_layer, .hc_fold_pre_engram => st.ranks[0].isLayerActive(@intCast(l)),
                    else => false,
                };
            } else false;
            const next_attn_norm_va: u64 = if (suppress_next_norm_fuse)
                0
            else if (!is_last_layer and !next_has_ple)
                self.rankAt(0).w.layers[l + 1].attn_hc.norm.va
            else if (is_last_layer and pp_stage.has_head and verify_opt != null and w == 1)
                self.rankAt(0).w.final_hc_norm.va
            else
                0;
            if (use_split_graph) {
                if (!skip_pre) {
                    _ = try submitLayerMoePreRouter(self, l, m_tot, w, false, active_graphs[0], true, verify_opt != null, items.len);
                    try finishCapturedGraphs(self, w, &active_capture, &tp_capturing, &submitted_work, &active_graphs, patch_data, .drain_sig, false);
                }
                var post_state = MoePreRouterState{};
                const paged_res = try preparePagedLayerExperts(self, l, m_tot, w, verify_opt != null, items.len, &post_state);
                const seg_post = splitPreSegIndex(l, layer_start) + 1;
                if (paged_res == .all_resident and types.Qwen4SplitGraphCache.allHavePackets(split_plans[0..w], seg_post)) {
                    try replaySplitSegment(self, w, &split_plans, seg_post, patch_data, .none, &submitted_work);
                    split_any_hit = true;
                    next_hc_ready = computeLayerMoeNextHcReady(self, l, m_tot, w, is_last_layer, next_has_ple, next_attn_norm_va, steer_ctx);
                } else if (paged_res == .all_resident) {
                    try beginSplitSegmentCapture(self, w, &split_plans, seg_post, &active_capture, &tp_capturing, &active_graphs);
                    split_any_cap = true;
                    next_hc_ready = try finishLayerMoePostRouter(self, l, m_tot, w, &sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, false, active_graphs[0], steer_ctx, io_slot, &post_state, .all_resident);
                    try submitLayerPostMoeHooks(self, l, m_tot, w, is_last_layer, false, active_graphs[0], steer_ctx, io_slot);
                    try finishCapturedGraphs(self, w, &active_capture, &tp_capturing, &submitted_work, &active_graphs, patch_data, .none, false);
                } else {
                    if (sink_mode == .strict_zero_eager and paged_res != .need_sub_batches) return error.EagerDecodeForbidden;
                    for (0..w) |r| submitted_work[r] = true;
                    next_hc_ready = try finishLayerMoePostRouter(self, l, m_tot, w, &sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, false, null, steer_ctx, io_slot, &post_state, paged_res);
                    try submitLayerPostMoeHooks(self, l, m_tot, w, is_last_layer, false, null, steer_ctx, io_slot);
                }
            } else if (use_dual_stage) {
                var pre_state = try submitLayerMoePreRouter(self, l, m_tot, w, emit_phase, null, true, verify_opt != null, items.len);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try rk.w.expert_pager.?.waitPrefillColdStage(l, rk.q);
                }
                next_hc_ready = try finishLayerMoePostRouter(self, l, m_tot, w, &sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, emit_phase, null, steer_ctx, io_slot, &pre_state, .all_resident);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try rk.w.expert_pager.?.releasePrefillColdStage(l, rk.q);
                }
                try submitLayerPostMoeHooks(self, l, m_tot, w, is_last_layer, emit_phase, null, steer_ctx, io_slot);
            } else {
                next_hc_ready = try submitLayerMoe(self, l, m_tot, w, &sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, emit_phase, if (active_capture) active_graphs[0] else null, steer_ctx, io_slot, verify_opt != null, items.len);
                try submitLayerPostMoeHooks(self, l, m_tot, w, is_last_layer, emit_phase, if (active_capture) active_graphs[0] else null, steer_ctx, io_slot);
            }
        }

        if (!pp_stage.has_head) {
            var any_host_bounce = false;
            if (pp_has_out) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    if (self.pp_out[r]) |ch_out| {
                        pp_seq_used = true;
                        if (ch_out.peer_mapped) {
                            try ch_out.submitPushActOn(self.device, rk.q, pp_seq_cur, rk.scratch.s.va, act_bytes, q_pipe);
                            if (active_capture) {
                                if (active_graphs[r]) |g| try recordPpHandoffPatches(g, true, false);
                            }
                        } else {
                            any_host_bounce = true;
                        }
                    }
                }
            }
            if (active_capture) {
                try finishCapturedGraphs(self, w, &active_capture, &tp_capturing, &submitted_work, &active_graphs, patch_data, .step_sig, true);
                if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&tp_entries[0].graph, true);
            } else {
                for (0..w) |r| {
                    submitted_work[r] = true;
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                submitted_work[r] = false;
                if (!pp_stage.has_embed and pp_has_in) {
                    if (self.pp_in[r]) |ch_in| {
                        try ch_in.checkWaitTimeout(pp_seq_cur);
                    }
                }
                if (any_host_bounce) {
                    if (self.pp_out[r]) |ch_out| {
                        if (!ch_out.peer_mapped) {
                            try ch_out.copyViaHostStagingOn(self.device, pp_seq_cur, rk.scratch_arena.buf, rk.scratch.s.offset, act_bytes);
                        }
                    }
                }
                if (rk.w.expert_pager) |*ep| {
                    if (use_dual_stage) try ep.drainPrefillColdStage(rk.q);
                    ep.unpinAllLayers();
                    try ep.maybeRebalance();
                }
            }
            self.chunk_inflight = .{ false, false };
            _ = try waitPleTimed(self, &ple_async_active);
            if (use_split_graph) {
                try finishSplitGraphStep(self, split_plans[0], &graph_sink_opt, split_any_cap, split_any_hit, &graph_replayed);
            }
            return;
        }
        if (verify_opt) |vo| {
            try submitVerifyHeadAndFinish(
                self,
                m_tot,
                w,
                next_hc_ready.s_hat,
                vo,
                &active_capture,
                &tp_capturing,
                &submitted_work,
                &active_graphs,
                &split_plans,
                patch_data,
                &split_any_hit,
                &split_any_cap,
            );
        } else if (n_sample == 0) {
            const can_defer_wait = (!active_capture) and (!self.mtp_capture_sync or self.prefill_mtp_handoff) and (!self.dflash2_capture_active) and
                (pp_stage.has_embed or !pp_has_in) and
                (prof_opt == null or !prof_opt.?.wantPhases()) and
                (self.w.expert_pager == null) and
                (self.cpu_tail == null) and
                (vis_cnt == 0) and
                (mrope_src == null) and
                (self.w.num_ple_layers == 0 or self.ple_worker.use_async) and
                self.chunk_sigs_inited and
                (self.step_io_bufs[0] != null);
            if (can_defer_wait) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, &self.chunk_sigs[r][io_slot]);
                }
                self.chunk_inflight[io_slot] = true;
                self.ple_job_pending = ple_async_active;
                ple_async_active = false;
                if (prof_opt) |p| finishProfBatchStep(p, self, items, t0_ns, 0, graph_replayed, 0);
                return;
            }
            if (active_capture) {
                try finishCapturedGraphs(self, w, &active_capture, &tp_capturing, &submitted_work, &active_graphs, patch_data, .step_sig, true);
                if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&tp_entries[0].graph, true);
            } else {
                for (0..w) |r| {
                    submitted_work[r] = true;
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                submitted_work[r] = false;
                if (rk.w.expert_pager) |*ep| {
                    if (use_dual_stage) try ep.drainPrefillColdStage(rk.q);
                    ep.unpinAllLayers();
                    try ep.maybeRebalance();
                }
            }
            try checkPpRecvTimeouts(self, w, pp_stage, pp_has_in, pp_seq_cur);
            self.chunk_inflight = .{ false, false };
            const ple_ns_chunk = try waitPleTimed(self, &ple_async_active);
            if (use_split_graph) {
                try finishSplitGraphStep(self, split_plans[0], &graph_sink_opt, split_any_cap, split_any_hit, &graph_replayed);
            }
            if (prof_opt) |p| {
                const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
                const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
                const gpu_dt = p.harvestPhaseSignals(step_end_ts);
                p.endKernelTraceStep(0, true);
                finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, ple_ns_chunk);
            }
            return;
        } else {
            var sync_sig_arr: [abi.HIX2_TP_MAX_WORLD]*hal.Signal = undefined;
            for (0..w) |r| sync_sig_arr[r] = self.rankAt(r).sig;
            const head_sigs = if (can_async_commit) &async_sig_arr else &sync_sig_arr;
            try submitFinalLmHeadAndSample(self, items, n_sample, w, any_stochastic, io_slot, head_sigs, &active_capture, &tp_capturing, &submitted_work, &active_graphs, &split_plans, patch_data, &split_any_hit, &split_any_cap);
            if (pp_has_out and (w == 1 or !any_stochastic)) pp_seq_used = true;
        }
        if (use_split_graph) {
            try finishSplitGraphStep(self, split_plans[0], &graph_sink_opt, split_any_cap, split_any_hit, &graph_replayed);
        } else if (captured_this_call and !active_capture) {
            if (graph_sink_opt) |*gs| _ = try gs.markReplayed(&tp_entries[0].graph, true);
        }
    }

    if (verify_opt != null) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
            submitted_work[r] = false;
        }
        try checkPpRecvTimeouts(self, w, pp_stage, pp_has_in, pp_seq_cur);
        self.chunk_inflight = .{ false, false };
        if (ple_async_active) {
            ple_async_active = false;
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
        prof_mod.usdtProbe2("hix2", "step_batch", items.len, m_tot);
        if (prof_opt) |p| {
            const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
            const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
            const gpu_dt = p.harvestPhaseSignals(step_end_ts);
            p.endKernelTraceStep(0, true);
            finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, 0);
        }
        return;
    }

    if (can_async_commit) {
        const all_staged = if (w > 1 and any_stochastic)
            try ensureTpStochasticLogitsSignaledAsync(self, n_sample, w, &async_sig_arr)
        else
            false;
        self.chunk_inflight[io_slot] = true;
        self.ple_job_pending = ple_async_active;
        ple_async_active = false;
        pipeline_out.?.* = .{
            .mode = if (can_use_graph) .batch_graph else .batch_eager,
            .io_slot = io_slot,
            .ple_async_active = self.ple_job_pending,
            .n_sample = n_sample,
            .any_stochastic = any_stochastic,
            .all_logits_staged = all_staged,
            .graph_replayed = graph_replayed,
            .m_tot = m_tot,
            .t0_ns = t0_ns,
        };
        return;
    }

    try waitAndReadBatchTokens(self, items, out_tokens, n_sample, w, io_slot, any_stochastic, &ple_async_active, &submitted_work);
    try checkPpRecvTimeouts(self, w, pp_stage, pp_has_in, pp_seq_cur);
    if (use_dual_stage) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (rk.w.expert_pager) |*ep| {
                try ep.drainPrefillColdStage(rk.q);
            }
        }
    }
    prof_mod.usdtProbe2("hix2", "step_batch", items.len, m_tot);
    if (prof_opt) |p| {
        const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
        const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
        const gpu_dt = p.harvestPhaseSignals(step_end_ts);
        p.endKernelTraceStep(0, true);
        if (w > 1) {
            var min_ts: u64 = std.math.maxInt(u64);
            var max_ts: u64 = 0;
            for (0..w) |r| {
                const rts = self.device.readSignalTs(self.rankAt(r).sig);
                const end_r = if (rts.end_ts != 0) rts.end_ts else rts.start_ts;
                if (end_r != 0) {
                    if (end_r < min_ts) min_ts = end_r;
                    if (end_r > max_ts) max_ts = end_r;
                }
            }
            if (max_ts >= min_ts and min_ts != std.math.maxInt(u64)) {
                p.onTpSkew((max_ts - min_ts) * 10);
            }
        }
        finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, 0);
    }
}

test {
    _ = prefill_heuristics;
}

test "canUseForwardGraph allows stochastic, c>=2, k=0 verify, mixed decode, and multimodal decode" {
    var mrope_buf: [12]u32 = @splat(1); // 4 tokens worth of mRoPE positions (len/3 = 4)
    var vis_dst_buf = [_]u32{ 1, 2 };
    const sl_text = types.Qwen4SeqSlot{
        .slot_idx = 0,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    const sl_mm = types.Qwen4SeqSlot{
        .slot_idx = 1,
        .prompt_len = 4,
        .processed_pos = 4,
        .rope_delta = -3,
        .mrope_pos = &mrope_buf,
        .vis_dst_pos = &vis_dst_buf,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };

    const tok1 = [_]u32{42};
    const tok3 = [_]u32{ 42, 43, 44 };
    const tok9 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };

    // Batched c=2 mixed stochastic decode + cooldown/sync item (len=3, do_sample=false)
    const mixed_items = [_]types.BatchSeqItem{
        .{ .sl = &sl_text, .tokens = &tok1, .pos_start = 10, .do_sample = true, .sampling = .{ .temperature = 0.7 } },
        .{ .sl = &sl_mm, .tokens = &tok3, .pos_start = 4, .do_sample = false },
    };
    try std.testing.expect(canUseForwardGraph(true, false, false, &mixed_items, null, 4));
    try std.testing.expect(!itemUsesMropeTable(mixed_items[1], 4));
    try std.testing.expect(!itemHasVisInject(mixed_items[1]));

    // Multimodal prompt position inside mrope table/vis inject falls back cleanly
    const mm_prefill = [_]types.BatchSeqItem{
        .{ .sl = &sl_mm, .tokens = &tok1, .pos_start = 2, .do_sample = false },
    };
    try std.testing.expect(itemUsesMropeTable(mm_prefill[0], 4));
    try std.testing.expect(itemHasVisInject(mm_prefill[0]));
    try std.testing.expect(!canUseForwardGraph(true, false, false, &mm_prefill, null, 4));

    // Overlapping QSA compression block (mrope_len=5, compress_ratio=4) keeps table until pos=8
    var mrope_unaligned: [15]u32 = @splat(1); // 5 tokens -> aligned block end = 8
    var sl_mm_unaligned = sl_mm;
    sl_mm_unaligned.mrope_pos = &mrope_unaligned;
    const mm_overlap5 = [_]types.BatchSeqItem{.{ .sl = &sl_mm_unaligned, .tokens = &tok1, .pos_start = 5, .do_sample = false }};
    const mm_overlap7 = [_]types.BatchSeqItem{.{ .sl = &sl_mm_unaligned, .tokens = &tok1, .pos_start = 7, .do_sample = false }};
    const mm_past8 = [_]types.BatchSeqItem{.{ .sl = &sl_mm_unaligned, .tokens = &tok1, .pos_start = 8, .do_sample = false }};
    try std.testing.expect(itemUsesMropeTable(mm_overlap5[0], 4));
    try std.testing.expect(!canUseForwardGraph(true, false, false, &mm_overlap5, null, 4));
    try std.testing.expect(itemUsesMropeTable(mm_overlap7[0], 4));
    try std.testing.expect(!canUseForwardGraph(true, false, false, &mm_overlap7, null, 4));
    try std.testing.expect(!itemUsesMropeTable(mm_past8[0], 4));
    try std.testing.expect(canUseForwardGraph(true, false, false, &mm_past8, null, 4));

    // Verify k=0 (len=1) and need_full_logits=true (T>0) both remain graphable
    const k0_verify = [_]types.BatchSeqItem{
        .{ .sl = &sl_mm, .tokens = &tok1, .pos_start = 4, .do_sample = false },
    };
    const vo_full = VerifyBatchOpts{
        .final_h_vas = @splat(0),
        .logits_vas = @splat(0),
        .preds_vas = @splat(0),
        .argmax_part_val_vas = @splat(0),
        .argmax_part_idx_vas = @splat(0),
        .tp_val_vas = @splat(0),
        .tp_idx_vas = @splat(0),
        .need_full_logits = true,
        .base_bank = 2,
        .num_banks = 8,
    };
    try std.testing.expect(canUseForwardGraph(true, false, false, &k0_verify, vo_full, 4));

    // Banked verify graphs for c <= MAX_BANKED_VERIFY_BATCH (8), rejects c > 8 unless unbanked
    const c2_verify = [_]types.BatchSeqItem{
        .{ .sl = &sl_text, .tokens = &tok3, .pos_start = 10, .do_sample = false },
        .{ .sl = &sl_mm, .tokens = &tok3, .pos_start = 4, .do_sample = false },
    };
    try std.testing.expect(canUseForwardGraph(true, false, false, &c2_verify, vo_full, 4));
    var c8_verify: [8]types.BatchSeqItem = undefined;
    for (0..8) |i| {
        c8_verify[i] = .{ .sl = if ((i & 1) == 0) &sl_text else &sl_mm, .tokens = &tok3, .pos_start = 10 + @as(u32, @intCast(i)), .do_sample = false };
    }
    try std.testing.expect(canUseForwardGraph(true, false, false, &c8_verify, vo_full, 4));
    var c9_verify: [9]types.BatchSeqItem = undefined;
    for (0..9) |i| {
        c9_verify[i] = .{ .sl = if ((i & 1) == 0) &sl_text else &sl_mm, .tokens = &tok3, .pos_start = 10 + @as(u32, @intCast(i)), .do_sample = false };
    }
    try std.testing.expect(!canUseForwardGraph(true, false, false, &c9_verify, vo_full, 4));
    var vo_unbanked = vo_full;
    vo_unbanked.num_banks = 0;
    try std.testing.expect(canUseForwardGraph(true, false, false, &c2_verify, vo_unbanked, 4));
    try std.testing.expect(canUseForwardGraph(true, false, false, &c9_verify, vo_unbanked, 4));

    // SoloSpec verify/draft (verify_opt != null) allows S <= HIX2_SOLOSPEC_MAX_BLOCK (32) in AQL graphs;
    // S > 32 and non-verify chunks > 8 remain ungraphed.
    var tok16: [16]u32 = @splat(1);
    var tok32: [32]u32 = @splat(1);
    var tok33: [33]u32 = @splat(1);
    const ss16 = [_]types.BatchSeqItem{.{ .sl = &sl_text, .tokens = &tok16, .pos_start = 10, .do_sample = false }};
    const ss32 = [_]types.BatchSeqItem{.{ .sl = &sl_text, .tokens = &tok32, .pos_start = 10, .do_sample = false }};
    const ss33 = [_]types.BatchSeqItem{.{ .sl = &sl_text, .tokens = &tok33, .pos_start = 10, .do_sample = false }};
    try std.testing.expect(canUseForwardGraph(true, false, false, &ss16, vo_unbanked, 4));
    try std.testing.expect(canUseForwardGraph(true, false, false, &ss32, vo_unbanked, 4));
    try std.testing.expect(!canUseForwardGraph(true, false, false, &ss33, vo_unbanked, 4));

    // Chunk >8 tokens, qsa_ws, qsa_stage_active, or enable_graphs=false stay ungraphed
    const big_chunk = [_]types.BatchSeqItem{.{ .sl = &sl_text, .tokens = &tok9, .pos_start = 0, .do_sample = false }};
    try std.testing.expect(!canUseForwardGraph(true, false, false, &big_chunk, null, 4));
    try std.testing.expect(!canUseForwardGraph(false, false, false, &mixed_items, null, 4));
    try std.testing.expect(!canUseForwardGraph(true, true, false, &mixed_items, null, 4));
    try std.testing.expect(!canUseForwardGraph(true, false, true, &mixed_items, null, 4));

    // Verify GRAPH_MAX_BATCH=32 key distinguishes high-bit sample/sampling/sparse masks, need_full_logits, and verify_num_banks
    const k_a = types.Qwen4GraphKey{ .n_seqs = 20, .need_full_logits = 0, .sample_mask = @as(u32, 1) << 19 };
    var k_b = k_a;
    k_b.need_full_logits = 1;
    try std.testing.expect(!std.meta.eql(k_a, k_b));

    var k_c = k_a;
    k_c.is_verify = 1;
    var k_d = k_c;
    k_d.verify_num_banks = 8;
    try std.testing.expect(!std.meta.eql(k_c, k_d));
}

test "isForwardGraphRequired exempts vision tail, mixed large prefill, vision inject, and qsa stage while keeping decode strict" {
    var mrope_85: [85 * 3]u32 = @splat(1); // mropeTableEndPos(255, 4) == 88
    var vis_dst_buf = [_]u32{ 1, 2 };
    const sl_text = types.Qwen4SeqSlot{
        .slot_idx = 0,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    const sl_slot256 = types.Qwen4SeqSlot{
        .slot_idx = 256,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    const sl_mm_85 = types.Qwen4SeqSlot{
        .slot_idx = 1,
        .prompt_len = 85,
        .processed_pos = 85,
        .rope_delta = -3,
        .mrope_pos = &mrope_85,
        .vis_dst_pos = &vis_dst_buf,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    const tok1 = [_]u32{42};
    const tok19: [19]u32 = @splat(7);

    // Normal text decode & verify remain required (so enable_graphs=false still fails strict_zero_eager).
    const text_dec = [_]types.BatchSeqItem{.{ .sl = &sl_text, .tokens = &tok1, .pos_start = 10, .do_sample = true, .is_decode = true }};
    try std.testing.expect(isForwardGraphRequired(false, false, &text_dec, null, 4));
    const vo_full = VerifyBatchOpts{
        .final_h_vas = @splat(0),
        .logits_vas = @splat(0),
        .preds_vas = @splat(0),
        .argmax_part_val_vas = @splat(0),
        .argmax_part_idx_vas = @splat(0),
        .tp_val_vas = @splat(0),
        .tp_idx_vas = @splat(0),
        .need_full_logits = true,
        .base_bank = 2,
        .num_banks = 8,
    };
    try std.testing.expect(isForwardGraphRequired(false, false, &text_dec, vo_full, 4));

    // Vision decode in mRoPE tail (85..87 < 88) is exempt; pos_start >= 88 requires graph again.
    for ([_]u32{ 85, 86, 87 }) |pos| {
        const mm_tail = [_]types.BatchSeqItem{.{ .sl = &sl_mm_85, .tokens = &tok1, .pos_start = pos, .do_sample = true, .is_decode = true }};
        try std.testing.expect(!isForwardGraphRequired(false, false, &mm_tail, null, 4));
    }
    const mm_past = [_]types.BatchSeqItem{.{ .sl = &sl_mm_85, .tokens = &tok1, .pos_start = 88, .do_sample = true, .is_decode = true }};
    try std.testing.expect(isForwardGraphRequired(false, false, &mm_past, null, 4));

    // Mixed prefill (tokens.len=19) + decode (tokens.len=1), and Vision inject + decode, are exempt.
    const mixed_big_pf = [_]types.BatchSeqItem{
        .{ .sl = &sl_text, .tokens = &tok19, .pos_start = 0, .do_sample = false, .is_decode = false },
        .{ .sl = &sl_text, .tokens = &tok1, .pos_start = 10, .do_sample = true, .is_decode = true },
    };
    try std.testing.expect(!isForwardGraphRequired(false, false, &mixed_big_pf, null, 4));
    const vis_inject_and_dec = [_]types.BatchSeqItem{
        .{ .sl = &sl_mm_85, .tokens = &tok1, .pos_start = 1, .do_sample = false, .is_decode = false },
        .{ .sl = &sl_text, .tokens = &tok1, .pos_start = 10, .do_sample = true, .is_decode = true },
    };
    try std.testing.expect(!isForwardGraphRequired(false, false, &vis_inject_and_dec, null, 4));

    // qsa_stage_active == true with a decode item is exempt.
    try std.testing.expect(!isForwardGraphRequired(false, true, &text_dec, null, 4));

    // Pure decode with has_qsa_ws == true or slot_idx >= 256 remains required.
    try std.testing.expect(isForwardGraphRequired(true, false, &text_dec, null, 4));
    const high_slot_dec = [_]types.BatchSeqItem{.{ .sl = &sl_slot256, .tokens = &tok1, .pos_start = 10, .do_sample = true, .is_decode = true }};
    try std.testing.expect(isForwardGraphRequired(false, false, &high_slot_dec, null, 4));
}

test "computeQsaStageMode stages multi-row tails that exceed a shrunk non-spec ring" {
    var qs_small: qsa_kvstream_mod.QsaKvStream = undefined;
    qs_small.cfg = .{
        .num_qsa_layers = 10,
        .n_host_blocks = 16_386,
        .n_ring_slots = 580,
        .stage_cap_blocks = 16_386,
        .block_bytes = 9 * 1024,
        .max_items = 4,
        .block_size = 16,
        .compress_ratio = 4,
        .max_sel_blocks = 512,
    };
    // Single decode row stays on ring even past resident slots.
    try std.testing.expect(!computeQsaStageMode(&qs_small, &.{10_000}, &.{1}));
    // 2-token tail within ring capacity stays on ring (cannot exceed tot_blks).
    try std.testing.expect(!computeQsaStageMode(&qs_small, &.{6_400}, &.{2}));
    // 2-token tail past ring capacity redirects to staging instead of overflowing 580 slots.
    try std.testing.expect(computeQsaStageMode(&qs_small, &.{10_000}, &.{2}));

    var qs_mtp = qs_small;
    qs_mtp.cfg.n_ring_slots = 3_160;
    // Standard 6-row MTP verify fits inside the 3160-slot verifier ring.
    try std.testing.expect(!computeQsaStageMode(&qs_mtp, &.{100_000}, &.{6}));
}

test "QSA exact dense limit and verified layer invariance" {
    try std.testing.expectEqual(@as(u32, 2051), qsaDenseExactLimit(2048, 4));
    try std.testing.expectEqual(@as(u32, 2051), qsaDenseExactLimit(2049, 4));
    try std.testing.expectEqual(@as(u32, 2048), qsaDenseExactLimit(2048, 1));

    // At 2049..2051, n_vis = seq_len / 4 == 512 <= max_sel (512), so dense is bit-exact.
    for ([_]u32{ 1, 1024, 2048, 2049, 2050, 2051 }) |len_ok| {
        try std.testing.expect(!qsaUseSparseForSeqLen(len_ok, 2048, 4, true));
        try std.testing.expect(qsaSelectionIsLayerInvariant(len_ok, 2048, 4));
    }
    try std.testing.expect(qsaUseSparseForSeqLen(2052, 2048, 4, true));
    try std.testing.expect(!qsaSelectionIsLayerInvariant(2052, 2048, 4));

    // Baseline toggle (HIX2_QSA_SHARED_TOPK=0) uses strict eff_budget cutoff.
    try std.testing.expect(!qsaUseSparseForSeqLen(2048, 2048, 4, false));
    try std.testing.expect(qsaUseSparseForSeqLen(2049, 2048, 4, false));
}

test "GDN NT state ABI flag masks are disjoint" {
    try std.testing.expectEqual(@as(u32, 0), abi.HIX2_QWEN4_GDN_UPDATE_BIT & abi.HIX2_QWEN4_GDN_NT_STATE_BIT);
    try std.testing.expect((abi.HIX2_QWEN4_GDN_BANK_NT_BIT & 0xFFFF) == 0);
}

test "computeV6GemvUseSlc streams cold >96 MiB weights and preserves L3-resident m=2..8" {
    const gfx1030_target = hal.parseGfxTarget("gfx1030");
    const gfx1011_target = hal.parseGfxTarget("gfx1011");
    try std.testing.expectEqual(@as(u32, 0), computeV6GemvUseSlc(gfx1030_target, 72, 4, 4096, 4096));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_SLC, computeV6GemvUseSlc(gfx1030_target, 72, 4, 248320, 4096));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL, computeV6GemvUseSlc(gfx1030_target, 72, 1, 24576, 4096));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_SLC, computeV6GemvUseSlc(gfx1011_target, 36, 1, 24576, 4096));
    try std.testing.expectEqual(@as(u32, 0), computeV6GemvUseSlcQuant(gfx1030_target, 4, 4096, 4096, 42));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_SLC, computeV6GemvUseSlcQuant(gfx1030_target, 4, 248320, 4096, 64));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_SLC, computeV6GemvUseSlcQuantWithMode(gfx1030_target, 1, 24576, 4096, 128, .off));
    try std.testing.expectEqual(hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL, computeV6GemvUseSlcQuantWithMode(gfx1030_target, 4, 248320, 4096, 64, .on));
}

test "shouldDeferWaveW2Unrot defers unrotation whenever W2 rot_out > 1 except FITQ" {
    try std.testing.expect(!shouldDeferWaveW2Unrot(0));
    try std.testing.expect(!shouldDeferWaveW2Unrot(1));
    try std.testing.expect(shouldDeferWaveW2Unrot(128));

    var h_v5 = std.mem.zeroes(types.V5WeightHandle);
    h_v5.desc0.rot_out = 128;
    try std.testing.expect(shouldDeferWaveW2UnrotHandle(h_v5));

    var h_fitq2 = std.mem.zeroes(types.V5WeightHandle);
    h_fitq2.version = .fitq;
    h_fitq2.desc0.rot_out = 128;
    h_fitq2.fitq_desc0.rot_out = 128;
    h_fitq2.fitq_desc0.flags = abi.HIX2_FITQ_FLAG_V2 | abi.HIX2_FITQ_FLAG_OUT_ROT;
    h_fitq2.fitq_has_out_rot = true;
    try std.testing.expect(!shouldDeferWaveW2UnrotHandle(h_fitq2));

    h_fitq2.fitq_out_signs_resident = true;
    try std.testing.expect(shouldDeferWaveW2UnrotHandle(h_fitq2));

    var h_v7 = std.mem.zeroes(types.V5WeightHandle);
    h_v7.version = .v7;
    h_v7.desc0.rot_out = 128;
    h_v7.v7_desc0.rot_out = 128;
    try std.testing.expect(!shouldDeferWaveW2UnrotHandle(h_v7));

    var mock_w: weights.Qwen4Weights = undefined;
    mock_w.sh = std.mem.zeroes(types.Qwen4ShardingPlan);
    mock_w.sh.moe_ep = true;
    var mock_lw: types.LayerWeights = undefined;
    mock_lw.moe.w2 = h_v7;
    var mock_rk: Qwen4RankView = undefined;
    mock_rk.w = &mock_w;
    try std.testing.expect(!canDeferW2Unrot(2, false, mock_rk, &mock_lw, 2048, 8));
}

test "shouldRunPreRouterW13Quant skips V7 for both resident and paged handles" {
    var h_v5 = std.mem.zeroes(types.V5WeightHandle);
    h_v5.version = .v5;
    h_v5.needs_pair_quant = false;
    try std.testing.expect(shouldRunPreRouterW13Quant(h_v5));

    h_v5.needs_pair_quant = true;
    try std.testing.expect(!shouldRunPreRouterW13Quant(h_v5));

    var h_v7_paged = std.mem.zeroes(types.V5WeightHandle);
    h_v7_paged.version = .v7;
    h_v7_paged.needs_pair_quant = false;
    h_v7_paged.v7_mat0 = null;
    try std.testing.expect(!shouldRunPreRouterW13Quant(h_v7_paged));

    var h_v7_res = h_v7_paged;
    h_v7_res.v7_mat0 = std.mem.zeroes(hi2_v7_loader.Hi2V7Mat);
    try std.testing.expect(!shouldRunPreRouterW13Quant(h_v7_res));
}

test "fitq2MaskAllV4 gates bm32_bn64 promotion to V4-only weight masks" {
    var h = std.mem.zeroes(types.V5WeightHandle);
    h.fitq_code_mask = FITQ2_V4_LO_CODE_MASK | FITQ2_V4_HI_CODE_MASK;
    try std.testing.expect(fitq2MaskAllV4(h));
    h.fitq_code_mask = (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ3P5) | (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4);
    try std.testing.expect(fitq2MaskAllV4(h));
    h.fitq_code_mask |= (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ1P5);
    try std.testing.expect(!fitq2MaskAllV4(h));
    h.fitq_code_mask = 0;
    h.fitq_desc0.code = abi.HIX2_FITQ_CODE_FQ6;
    try std.testing.expect(fitq2MaskAllV4(h));
    h.fitq_desc0.code = abi.HIX2_FITQ_CODE_V2_PLAIN8;
    try std.testing.expect(!fitq2MaskAllV4(h));
}

test "fitqUseSlc keeps RDNA1 use_slc=0 and enables L3/MALL streaming on RDNA2/RDNA3" {
    const rdna1 = arch_spec.specFor(.gfx1011);
    const rdna2 = arch_spec.specFor(.gfx1030);
    const rdna3 = arch_spec.specFor(.gfx1100);
    const big_model_bytes: u64 = 16 * 1024 * 1024 * 1024;

    try std.testing.expectEqual(@as(u32, 0), fitqUseSlc(rdna1, true, 1, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ4, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 0), fitqUseSlc(rdna1, true, 1, 4, 1024, 2048, abi.HIX2_FITQ_CODE_FQ4, 256, true, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna2, true, 1, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ4, 1, false, 0));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna3, true, 1, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ4, 1, false, 0));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna2, true, 1, 4, 2048, 2048, abi.HIX2_FITQ_CODE_FQ5P5, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna3, true, 1, 4, 2048, 2048, abi.HIX2_FITQ_CODE_FQ5P5, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna2, true, 1, 4, 1024, 2048, abi.HIX2_FITQ_CODE_FQ4, 256, true, 0));
    try std.testing.expectEqual(@as(u32, 0), fitqUseSlc(rdna2, true, 4, 4, 4096, 4096, abi.HIX2_FITQ_CODE_FQ2P5, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna3, true, 4, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ6, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna2, true, 8, 8, 248320, 4096, abi.HIX2_FITQ_CODE_FQ6, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlc(rdna3, true, 8, 8, 248320, 4096, abi.HIX2_FITQ_CODE_FQ6, 1, false, big_model_bytes));

    // Metal 4 has no AMD Infinity Cache / MALL; must stay 0 even though specForGfxTarget falls back to gfx1200.
    const metal_fallback = arch_spec.specForGfxTarget(hal.METAL_GFX_TARGET);
    try std.testing.expectEqual(@as(u32, 0), fitqUseSlcForTarget(true, metal_fallback, true, 1, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ6, 1, false, big_model_bytes));
    try std.testing.expectEqual(@as(u32, 0), fitqUseSlcForTarget(true, metal_fallback, true, 1, 4, 1024, 2048, abi.HIX2_FITQ_CODE_FQ4, 256, true, 0));
    try std.testing.expectEqual(@as(u32, 1), fitqUseSlcForTarget(false, rdna2, true, 1, 4, 248320, 4096, abi.HIX2_FITQ_CODE_FQ4, 1, false, 0));

    // Metal 4 fitq2_metal.metal declares static threadgroup tg_buf[4096], so dynamic LDS must be 0.
    try std.testing.expectEqual(@as(u32, 0), fitq2QuantLdsBytes(true, 128));
    try std.testing.expectEqual(@as(u32, 0), fitq2QuantLdsBytes(true, 2048));
    try std.testing.expectEqual(@as(u32, 0), fitq2QuantLdsBytes(false, 1024));
    try std.testing.expectEqual(@as(u32, 16384), fitq2QuantLdsBytes(false, 2048));
}

test "canUseGgmlCtaSk4 allows g_r >= 4 and V4 split masks partition fq1p75..fq6" {
    try std.testing.expect(canUseGgmlCtaSk4(1, 256, 2048));
    try std.testing.expect(!canUseGgmlCtaSk4(1, 192, 2048));
    try std.testing.expectEqual(@as(u32, 7), @popCount(FITQ2_V4_LO_CODE_MASK));
    try std.testing.expectEqual(@as(u32, 3), @popCount(FITQ2_V4_HI_CODE_MASK));
    try std.testing.expectEqual(@as(u32, 0), FITQ2_V4_LO_CODE_MASK & FITQ2_V4_HI_CODE_MASK);
    const v4_all = FITQ2_V4_LO_CODE_MASK | FITQ2_V4_HI_CODE_MASK;
    try std.testing.expect((v4_all & (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ1P75)) != 0);
    try std.testing.expect((v4_all & (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4P5)) != 0);
    try std.testing.expect((FITQ2_V4_HI_CODE_MASK & (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ5)) != 0);
    try std.testing.expect((FITQ2_V4_HI_CODE_MASK & (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ6)) != 0);
    try std.testing.expect((v4_all & (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ1P5)) == 0);
    try std.testing.expect((v4_all & (@as(u32, 1) << abi.HIX2_FITQ_CODE_V2_PLAIN8)) == 0);
}

test "canUseGdnFwhtOut enables FITQ2 blk128 fusion while keeping FITQ1 disabled" {
    var h_fitq2 = std.mem.zeroes(types.V5WeightHandle);
    h_fitq2.version = .fitq;
    h_fitq2.fitq_desc0.flags = abi.HIX2_FITQ_FLAG_V2;
    h_fitq2.fitq_desc0.rot_in = 128;
    h_fitq2.fitq_desc0.k_cols = 2048;
    try std.testing.expect(canUseGdnFwhtOut(h_fitq2, false, 2048, 128));
    try std.testing.expect(!canUseGdnFwhtOut(h_fitq2, true, 2048, 128));
    try std.testing.expect(!canUseGdnFwhtOut(h_fitq2, false, 1024, 128));

    var h_fitq1 = h_fitq2;
    h_fitq1.fitq_desc0.flags = 0;
    try std.testing.expect(!canUseGdnFwhtOut(h_fitq1, false, 2048, 128));
}

test "resolveQsaSpotlightKvArgs routes ws, compacted stage, in-ring stage, ring stream, and paged KV cleanly" {
    const ws = resolveQsaSpotlightKvArgs(true, 0x1000, false, false, 0x2000, 0x3000, 0x4000, true, 0x5000, 0x6000, 0x7000, 0x8000);
    try std.testing.expectEqual(@as(u64, 0x1000), ws.kv_pool_va);
    try std.testing.expectEqual(@as(u64, 0), ws.kv_res_va);
    try std.testing.expectEqual(@as(u64, 0), ws.bt_va);

    const stg = resolveQsaSpotlightKvArgs(false, 0, true, false, 0x2000, 0x3000, 0x4000, true, 0x5000, 0x6000, 0x7000, 0x8000);
    try std.testing.expectEqual(@as(u64, 0x3000), stg.kv_pool_va);
    try std.testing.expectEqual(@as(u64, 0), stg.kv_host_pool_va);
    try std.testing.expectEqual(@as(u64, 0), stg.kv_res_va);
    try std.testing.expectEqual(@as(u64, 0x2000), stg.bt_va);

    const inr = resolveQsaSpotlightKvArgs(false, 0, true, true, 0x2000, 0x3000, 0x4000, true, 0x5000, 0x6000, 0x7000, 0x8000);
    try std.testing.expectEqual(@as(u64, 0x5000), inr.kv_pool_va);
    try std.testing.expectEqual(@as(u64, 0), inr.kv_res_va);
    try std.testing.expectEqual(@as(u64, 0x2000), inr.bt_va);

    const ring = resolveQsaSpotlightKvArgs(false, 0, false, false, 0x2000, 0x3000, 0x4000, true, 0x5000, 0x6000, 0x7000, 0x8000);
    try std.testing.expectEqual(@as(u64, 0x5000), ring.kv_pool_va);
    try std.testing.expectEqual(@as(u64, 0x6000), ring.kv_host_pool_va);
    try std.testing.expectEqual(@as(u64, 0x7000), ring.kv_res_va);
    try std.testing.expectEqual(@as(u64, 0x4000), ring.bt_va);

    const paged = resolveQsaSpotlightKvArgs(false, 0, false, false, 0, 0, 0x4000, false, 0, 0, 0, 0x8000);
    try std.testing.expectEqual(@as(u64, 0x8000), paged.kv_pool_va);
    try std.testing.expectEqual(@as(u64, 0), paged.kv_host_pool_va);
    try std.testing.expectEqual(@as(u64, 0), paged.kv_res_va);
    try std.testing.expectEqual(@as(u64, 0x4000), paged.bt_va);
}

test "splitPreSegIndex maps each PP stage's first layer to segment 0 so seg0_split_hit replays PP receive" {
    const plan = try pp_plan.planStages(40, 1, 3, 3, .{}, null);
    for (plan.slice()) |st| {
        try std.testing.expectEqual(@as(usize, 0), splitPreSegIndex(st.layer_start, st.layer_start));
        var l: usize = st.layer_start;
        var expect_pre: usize = 0;
        while (l < st.layer_end) : (l += 1) {
            const pre = splitPreSegIndex(l, st.layer_start);
            try std.testing.expectEqual(expect_pre, pre);
            try std.testing.expectEqual(expect_pre + 1, pre + 1);
            expect_pre += 2;
        }
    }
}

test "buildRankPatchCtx isolates per-rank PP channel VAs across TP ranks" {
    var pd = CapturePatchData{
        .pos = &.{},
        .tok_len = &.{},
        .rand = &.{},
        .temp = &.{},
        .top_p = &.{},
        .top_k = &.{},
        .rope_delta = &.{},
        .ple_async_active = false,
        .ple_buf_used = 0,
        .ple_e_stride = 0,
        .pp_seq = 5,
        .pp_slot = 1,
    };
    pd.pp_in_stage_vas[0] = 0x1000_0000;
    pd.pp_in_stage_vas[1] = 0x1100_0000;
    pd.pp_in_flag_vas[0] = 0x2000_0040;
    pd.pp_in_flag_vas[1] = 0x2100_0040;
    pd.pp_out_stage_vas[0] = 0x3000_0000;
    pd.pp_out_stage_vas[1] = 0x3100_0000;
    pd.pp_out_flag_vas[0] = 0x4000_0040;
    pd.pp_out_flag_vas[1] = 0x4100_0040;

    const Dummy = struct {
        ple_worker: struct { ple_stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(@splat(0)) } = .{},
    };
    var dummy = Dummy{};
    const ctx0 = buildRankPatchCtx(&dummy, 0, pd);
    const ctx1 = buildRankPatchCtx(&dummy, 1, pd);
    try std.testing.expectEqual(@as(u64, 0x1000_0000), ctx0.pp_in_stage_va);
    try std.testing.expectEqual(@as(u64, 0x1100_0000), ctx1.pp_in_stage_va);
    try std.testing.expectEqual(@as(u64, 0x2000_0040), ctx0.pp_in_flag_va);
    try std.testing.expectEqual(@as(u64, 0x2100_0040), ctx1.pp_in_flag_va);
    try std.testing.expectEqual(@as(u64, 0x3000_0000), ctx0.pp_out_stage_va);
    try std.testing.expectEqual(@as(u64, 0x3100_0000), ctx1.pp_out_stage_va);
    try std.testing.expectEqual(@as(u64, 0x4000_0040), ctx0.pp_out_flag_va);
    try std.testing.expectEqual(@as(u64, 0x4100_0040), ctx1.pp_out_flag_va);
    try std.testing.expect(ctx0.pp_out_stage_va != ctx1.pp_out_stage_va);
    try std.testing.expect(ctx0.pp_out_flag_va != ctx1.pp_out_flag_va);
}

test "checkPpRecvTimeouts checks final head stage and skips embed stage" {
    const FakeChan = struct {
        fail_seq: u32,
        checked: bool = false,
        fn checkWaitTimeout(self: *@This(), seq: u32) !void {
            self.checked = true;
            if (seq == self.fail_seq) return error.Timeout;
        }
    };
    const Dummy = struct {
        pp_in: [abi.HIX2_TP_MAX_WORLD]?*FakeChan = @splat(null),
    };
    var ch = FakeChan{ .fail_seq = 7 };
    var dummy = Dummy{};
    dummy.pp_in[0] = &ch;

    const embed_stage = pp_plan.StageSlice{
        .stage_idx = 0,
        .pp_world = 2,
        .layer_start = 0,
        .layer_end = 1,
        .has_embed = true,
        .has_head = false,
    };
    const head_stage = pp_plan.StageSlice{
        .stage_idx = 1,
        .pp_world = 2,
        .layer_start = 1,
        .layer_end = 2,
        .has_embed = false,
        .has_head = true,
    };

    try checkPpRecvTimeouts(&dummy, 1, embed_stage, true, 7);
    try std.testing.expect(!ch.checked);
    try checkPpRecvTimeouts(&dummy, 1, head_stage, false, 7);
    try std.testing.expect(!ch.checked);
    try checkPpRecvTimeouts(&dummy, 1, head_stage, true, 6);
    try std.testing.expect(ch.checked);
    try std.testing.expectError(error.Timeout, checkPpRecvTimeouts(&dummy, 1, head_stage, true, 7));
}

test "validatePpStageChannels requires pp_in on non-embed and pp_out on non-head stages" {
    const FakeChan = struct {};
    const Dummy = struct {
        pp_in: [abi.HIX2_TP_MAX_WORLD]?*FakeChan = @splat(null),
        pp_out: [abi.HIX2_TP_MAX_WORLD]?*FakeChan = @splat(null),
    };
    var ch = FakeChan{};

    const full = pp_plan.StageSlice.fullModel(4);
    const stage0 = pp_plan.StageSlice{ .stage_idx = 0, .pp_world = 3, .layer_start = 0, .layer_end = 1, .has_embed = true, .has_head = false };
    const mid = pp_plan.StageSlice{ .stage_idx = 1, .pp_world = 3, .layer_start = 1, .layer_end = 2, .has_embed = false, .has_head = false };
    const last = pp_plan.StageSlice{ .stage_idx = 2, .pp_world = 3, .layer_start = 2, .layer_end = 4, .has_embed = false, .has_head = true };

    var d = Dummy{};
    const full_res = try validatePpStageChannels(&d, 2, full);
    try std.testing.expect(!full_res.has_in and !full_res.has_out);

    // All-null must fail closed for partial stages.
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 1, stage0));
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 1, mid));
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 1, last));

    // Stage 0 with only rank 0 wired fails closed when TP=2.
    d.pp_out[0] = &ch;
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 2, stage0));
    const s0_ok = try validatePpStageChannels(&d, 1, stage0);
    try std.testing.expect(!s0_ok.has_in and s0_ok.has_out);

    // Middle stage needs both pp_in and pp_out across all TP ranks.
    d.pp_in[0] = &ch;
    const mid_ok = try validatePpStageChannels(&d, 1, mid);
    try std.testing.expect(mid_ok.has_in and mid_ok.has_out);
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 2, mid));
    d.pp_in[1] = &ch;
    try std.testing.expectError(error.InvalidTpWorld, validatePpStageChannels(&d, 2, mid));
    d.pp_out[1] = &ch;
    const mid_tp2_ok = try validatePpStageChannels(&d, 2, mid);
    try std.testing.expect(mid_tp2_ok.has_in and mid_tp2_ok.has_out);

    // Last stage requires pp_in across all TP ranks, pp_out optional.
    d.pp_out = @splat(null);
    const last_ok = try validatePpStageChannels(&d, 2, last);
    try std.testing.expect(last_ok.has_in and !last_ok.has_out);
}

test "submitPpTokenWritebackIfConfigured writes back on pp_out[0] for TP>1 head stage" {
    const FakeOut = struct {
        peer_mapped: bool,
        called: bool = false,
        last_seq: u32 = 0,
        last_va: u64 = 0,
        last_n: u32 = 0,
        fn submitTokenWriteback(
            self: *@This(),
            _: hal.QueueHandle,
            seq: u32,
            va: u64,
            n: u32,
            _: hal.DispatchOpts,
        ) !void {
            self.called = true;
            self.last_seq = seq;
            self.last_va = va;
            self.last_n = n;
        }
    };
    const Dummy = struct {
        pp_out: [abi.HIX2_TP_MAX_WORLD]?*FakeOut = @splat(null),
        pp_seq: u32 = 9,
    };
    var out = FakeOut{ .peer_mapped = true };
    var d = Dummy{};
    const q = hal.QueueHandle{ .dev_idx = 0, .idx = 1 };
    const opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };

    try std.testing.expect(!hasPeerMappedPpOut0(&d));
    try std.testing.expect(!(try submitPpTokenWritebackIfConfigured(&d, q, 0x5000_0000, 2, opts, false, null)));

    d.pp_out[0] = &out;
    out.peer_mapped = false;
    try std.testing.expect(!hasPeerMappedPpOut0(&d));
    try std.testing.expectError(error.Unsupported, submitPpTokenWritebackIfConfigured(&d, q, 0x5000_0000, 2, opts, false, null));
    try std.testing.expect(!out.called);

    out.peer_mapped = true;
    try std.testing.expect(hasPeerMappedPpOut0(&d));
    try std.testing.expect(try submitPpTokenWritebackIfConfigured(&d, q, 0x5000_0000, 2, opts, false, null));
    try std.testing.expect(out.called);
    try std.testing.expectEqual(@as(u32, 9), out.last_seq);
    try std.testing.expectEqual(@as(u64, 0x5000_0000), out.last_va);
    try std.testing.expectEqual(@as(u32, 2), out.last_n);
}

test "validatePpTokenReturnMode rejects TP>1 stochastic sampling with peer-mapped pp_out[0]" {
    const FakeOut = struct { peer_mapped: bool };
    const Dummy = struct {
        pp_out: [abi.HIX2_TP_MAX_WORLD]?*FakeOut = @splat(null),
    };
    var out = FakeOut{ .peer_mapped = true };
    var d = Dummy{};
    const head_stage = pp_plan.StageSlice{
        .stage_idx = 1,
        .pp_world = 2,
        .layer_start = 4,
        .layer_end = 8,
        .has_embed = false,
        .has_head = true,
    };
    const mid_stage = pp_plan.StageSlice{
        .stage_idx = 1,
        .pp_world = 3,
        .layer_start = 4,
        .layer_end = 8,
        .has_embed = false,
        .has_head = false,
    };

    try validatePpTokenReturnMode(&d, 2, head_stage, 1, true);
    d.pp_out[0] = &out;
    try std.testing.expectError(error.Unsupported, validatePpTokenReturnMode(&d, 2, head_stage, 1, true));
    try validatePpTokenReturnMode(&d, 2, head_stage, 1, false);
    try validatePpTokenReturnMode(&d, 2, head_stage, 0, true);
    try validatePpTokenReturnMode(&d, 1, head_stage, 1, true);
    try validatePpTokenReturnMode(&d, 2, mid_stage, 1, true);
    out.peer_mapped = false;
    try std.testing.expectError(error.Unsupported, validatePpTokenReturnMode(&d, 2, head_stage, 1, false));
    try std.testing.expectError(error.Unsupported, validatePpTokenReturnMode(&d, 1, head_stage, 1, false));
    try std.testing.expectError(error.Unsupported, validatePpTokenReturnMode(&d, 2, head_stage, 1, true));
    // Non-head stages bounce activations via copyViaHostStaging and remain allowed.
    try validatePpTokenReturnMode(&d, 2, mid_stage, 1, true);
}

test "Metal Qwen4 forward fail-closed guards reject unsupported TP, async, verify, kv_mode, pager, and vision" {
    const Dummy = struct {
        k: types.Qwen4Kernels,
        tp_world: u32 = 1,
        cfg: types.Qwen4EngineConfig = .{},
        w: struct {
            expert_pager: ?u8 = null,
            mc: struct {
                n_routed_experts: u32 = 256,
                alpha_k: ?u32 = null,
                pub fn moeRouterAlphaTrainedTopk(mc: *const @This()) ?u32 {
                    return mc.alpha_k;
                }
            } = .{},
        } = .{},
        cpu_tail: ?u8 = null,
        spotlight: ?u8 = null,
        solospec_draft_active: bool = false,
        dflash2_capture_active: bool = false,
    };
    var s: Dummy = .{ .k = std.mem.zeroes(types.Qwen4Kernels) };
    s.k.is_metal = true;

    var sl = std.mem.zeroes(types.Qwen4SeqSlot);
    const items = [_]types.BatchSeqItem{.{
        .sl = &sl,
        .tokens = &.{1},
        .pos_start = 0,
        .do_sample = false,
    }};

    // TP > 1 rejected on both checkMetalBatchGuards and checkMetalMoeGuards.
    s.tp_world = 2;
    try std.testing.expectError(error.UnsupportedMetalQwen4Tp, checkMetalBatchGuards(&s, &items, false, false));
    try std.testing.expectError(error.UnsupportedMetalQwen4Tp, checkMetalMoeGuards(&s, 2));
    s.tp_world = 1;

    // Unsupported engine modes fail closed before touching GPU queues.
    try checkMetalBatchGuards(&s, &items, true, false);
    try std.testing.expectError(error.UnsupportedMetalQwen4Forward, checkMetalBatchGuards(&s, &items, false, true));

    s.w.expert_pager = 1;
    try std.testing.expectError(error.UnsupportedMetalQwen4ExpertPager, checkMetalMoeGuards(&s, 1));
    try std.testing.expectError(error.UnsupportedMetalQwen4ExpertPager, checkMetalBatchGuards(&s, &items, false, false));
    s.w.expert_pager = null;

    s.w.mc.n_routed_experts = 513;
    try std.testing.expectError(error.UnsupportedMetalQwen4MoeExperts, checkMetalMoeGuards(&s, 1));
    s.w.mc.n_routed_experts = 256;
    s.w.mc.alpha_k = 8;
    try std.testing.expectError(error.UnsupportedMetalQwen4RouterAlphaK, checkMetalMoeGuards(&s, 1));
    s.w.mc.alpha_k = null;
    try checkMetalMoeGuards(&s, 1);

    s.cfg.kv_mode = .int8_per32;
    try std.testing.expectError(error.UnsupportedMetalQwen4KvMode, checkMetalBatchGuards(&s, &items, false, false));
    s.cfg.kv_mode = .hi2_8b;
    try checkMetalBatchGuards(&s, &items, false, false);
    s.cfg.kv_mode = .fp16;

    s.cpu_tail = 1;
    try std.testing.expectError(error.UnsupportedMetalQwen4CpuTail, checkMetalBatchGuards(&s, &items, false, false));
    s.cpu_tail = null;

    s.spotlight = 1;
    try std.testing.expectError(error.SpotlightNotSupported, checkMetalBatchGuards(&s, &items, false, false));
    s.spotlight = null;

    s.solospec_draft_active = true;
    try std.testing.expectError(error.UnsupportedSpeculatorOnMetal, checkMetalBatchGuards(&s, &items, false, false));
    s.solospec_draft_active = false;

    var vis_pos = [_]u32{0};
    sl.vis_dst_pos = &vis_pos;
    try std.testing.expectError(error.UnsupportedMetalQwen4Vision, checkMetalBatchGuards(&s, &items, false, false));

    // Plain TP=1 FP16 text decode/prefill passes all Metal guards.
    sl.vis_dst_pos = &.{};
    try checkMetalBatchGuards(&s, &items, false, false);
}

test "canUseGroupedHi2V7Moe gates shapes, descriptors, tables, and fallback cleanly" {
    const k_stub = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 1,
        .kernarg_size = 64,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
    };
    var kv7 = std.mem.zeroes(hi2_v7_loader.Hi2V7Kernels);
    kv7.is_metal = true;
    kv7.moe_fwht_i8 = k_stub;
    kv7.moe_gemv_pair = k_stub;
    kv7.moe_gemv_pair_unrot128 = k_stub;

    var qk = std.mem.zeroes(types.Qwen4Kernels);
    qk.is_metal = true;
    qk.hi2_v7 = kv7;

    var sc = std.mem.zeroes(types.Qwen4Scratch);
    sc.x_i8 = .{ .va = 0x1000, .offset = 0, .size = 64 * 2048 };
    sc.x_sc = .{ .va = 0x2000, .offset = 0, .size = 64 * 4 };
    sc.gu = .{ .va = 0x3000, .offset = 0, .size = 64 * 2 * 512 * 2 };
    sc.r_out = .{ .va = 0x4000, .offset = 0, .size = 64 * 2048 * 2 };

    var m13 = [_]hi2_v7_loader.Hi2V7Mat{.{
        .desc_va = 0x100,
        .codes_va = 0x200,
        .row_scale_va = 0x300,
        .rows = 1024,
        .cols = 2048,
        .n_words = 28,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 4,
        .uniform_cid = 38,
        .col_seed = 0x12345678,
        .row_seed = 0x9E3779B9,
    }};
    var m2 = [_]hi2_v7_loader.Hi2V7Mat{.{
        .desc_va = 0x400,
        .codes_va = 0x500,
        .row_scale_va = 0x600,
        .post_unrot_scale_va = 0x700,
        .rows = 2048,
        .cols = 512,
        .n_words = 34,
        .flags = abi.HIX2_HI2V7_FLAG_OUTER_SVH,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .uniform_cid = 10,
        .col_seed = 0x12345678,
        .row_seed = 0x9E3779B9,
    }};

    var lw: types.LayerWeights = undefined;
    lw.moe = std.mem.zeroes(types.LayerMoeWeights);
    lw.moe.v7_w13 = &m13;
    lw.moe.v7_w2 = &m2;
    lw.moe.v7_w13_tbl = .{ .va = 0x8000, .offset = 0, .size = 32 };
    lw.moe.v7_w2_tbl = .{ .va = 0x9000, .offset = 0, .size = 32 };

    const base_rk = Qwen4RankView{
        .rank = 0,
        .dev_idx = 0,
        .q = undefined,
        .sig = undefined,
        .drain_sig = undefined,
        .k = &qk,
        .w = undefined,
        .state_arena = undefined,
        .scratch_arena = undefined,
        .kv_pager = undefined,
        .qsa_kvstream = undefined,
        .radix = undefined,
        .kv_offload = undefined,
        .vram_snap = undefined,
        .tp_logits_stage = null,
        .scratch = &sc,
        .slots = undefined,
        .zero_descs_buf = undefined,
    };

    try std.testing.expect(canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));

    // Non-Metal (HIP/RDNA) also uses the grouped path when all 3 kernels are loaded.
    qk.is_metal = false;
    try std.testing.expect(canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    qk.is_metal = true;

    // Missing optional grouped kernel falls back cleanly.
    qk.hi2_v7.?.moe_gemv_pair_unrot128 = null;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    qk.hi2_v7.?.moe_gemv_pair_unrot128 = k_stub;

    // Missing expert table (e.g., paged mode) falls back cleanly.
    lw.moe.v7_w13_tbl.va = 0;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    lw.moe.v7_w13_tbl.va = 0x8000;

    // Unsupported shapes fall back cleanly.
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 0, 2048, 512));
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 65536, 2048, 512));
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2000, 512));
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 500));

    // Undersized scratch falls back cleanly.
    sc.x_i8.size = 1024;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    sc.x_i8.size = 64 * 2048;

    // w2 outlier strip or missing OUTER_SVH post_unrot_scale_va falls back cleanly.
    m2[0].k_out = 4;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    m2[0].k_out = 0;
    m2[0].post_unrot_scale_va = 0;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    m2[0].post_unrot_scale_va = 0x700;

    // w13 rot_out != 1 or unsupported rot_in falls back cleanly.
    m13[0].rot_out = 128;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    m13[0].rot_out = 1;
    m13[0].rot_in = 64;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    m13[0].rot_in = 128;

    // HAS_CB3 falls back cleanly.
    m13[0].flags = abi.HIX2_HI2V7_FLAG_HAS_CB3;
    try std.testing.expect(!canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
    m13[0].flags = 0;

    try std.testing.expect(canUseGroupedHi2V7Moe(base_rk, &lw, 8, 2048, 512));
}

test "Qwen4 shouldUseMoeLookaheadForStep allows single-seq decode and MTP verify only" {
    try std.testing.expect(shouldUseMoeLookaheadForStep(true, false, 1, 1, 0, 40));
    try std.testing.expect(shouldUseMoeLookaheadForStep(true, true, 1, 2, 0, 40));
    try std.testing.expect(shouldUseMoeLookaheadForStep(true, true, 1, abi.HIX2_QWEN4_VERIFY_MAX_M, 0, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(true, true, 1, abi.HIX2_QWEN4_VERIFY_MAX_M + 1, 0, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(true, true, 2, 4, 0, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(true, false, 4, 4, 0, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(true, false, 1, 64, 0, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(true, false, 1, 1, 39, 40));
    try std.testing.expect(!shouldUseMoeLookaheadForStep(false, true, 1, 2, 0, 40));
}

test "Qwen4 HI2 v7 w13 outlier strip disables Metal dedup and packs x_raw_div cleanly" {
    var m13 = [_]hi2_v7_loader.Hi2V7Mat{
        .{
            .desc_va = 0x100,
            .codes_va = 0x200,
            .row_scale_va = 0x300,
            .rows = 1024,
            .cols = 2048,
            .n_words = 28,
            .flags = 0,
            .blk_k = 0,
            .rot_in = 128,
            .rot_out = 1,
            .k_out = 0,
            .uniform_cid = 38,
            .col_seed = 0x12345678,
            .row_seed = 0x9E3779B9,
        },
        .{
            .desc_va = 0x400,
            .codes_va = 0x500,
            .row_scale_va = 0x600,
            .rows = 1024,
            .cols = 2048,
            .n_words = 28,
            .flags = 0,
            .blk_k = 0,
            .rot_in = 128,
            .rot_out = 1,
            .k_out = 0,
            .uniform_cid = 38,
            .col_seed = 0x12345678,
            .row_seed = 0x9E3779B9,
        },
    };
    try std.testing.expect(canDedupHi2V7W13(true, 8, 64, 2, &m13));
    try std.testing.expect(!canDedupHi2V7W13(false, 8, 64, 2, &m13));

    m13[1].k_out = 4;
    try std.testing.expect(!canDedupHi2V7W13(true, 8, 64, 2, &m13));

    const ep_bits: u32 = (4 << 8) | (2 << 16);
    try std.testing.expectEqual(ep_bits, moeSortedW13Flags(ep_bits, false, 8));
    const packed_flags = moeSortedW13Flags(ep_bits, true, 8);
    try std.testing.expectEqual(@as(u32, 4), (packed_flags >> 8) & 0xFF);
    try std.testing.expectEqual(@as(u32, 2), (packed_flags >> 16) & 0xFF);
    try std.testing.expectEqual(@as(u32, 8), (packed_flags >> abi.HIX2_HI2V7_X_RAW_DIV_SHIFT) & abi.HIX2_HI2V7_X_RAW_DIV_MASK);
}
