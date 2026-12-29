//! HIX2-KIR Stream-K LeanAttention scheduler, ABI descriptors, zero-eager graph sizing,
//! zero-env auto-selection helper, and standalone GPU parity harness.
//!
//! Matches:
//!   - `kernels/hip/common/hix2_kir_lean_attn.h`
//!   - `kernels/hip/common/lean_attn_emit.hip`
//!   - `kernels/metal/common/lean_attn_metal.metal`
const std = @import("std");
const arch_spec = @import("arch_spec.zig");
const metal_arch = @import("metal_arch.zig");

const WAIT_TIMEOUT_NS: u64 = 10_000_000_000;

pub const BLOCK_THREADS: u32 = 128;
pub const WAVE_SIZE: u32 = 32;
pub const NUM_WAVES: u32 = BLOCK_THREADS / WAVE_SIZE;
pub const INT8_GROUP_SIZE: u32 = 32;

pub const LeanAttnOutDesc = extern struct {
    batch_idx: u32 = 0,
    q_head_idx: u32 = 0,
    kv_head_idx: u32 = 0,
    seq_len: u32 = 0,
    tile_base: u32 = 0,
    tile_end: u32 = 0,
    partial_slot_base: u32 = 0,
    split_count: u32 = 0,
};

pub const LeanAttnCtaDesc = extern struct {
    out_begin: u32 = 0,
    out_count: u32 = 0,
    first_kv_start: u32 = 0,
    last_kv_end: u32 = 0,
    first_split_idx: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const LeanAttnArgs = extern struct {
    q_va: u64 = 0,
    k_va: u64 = 0,
    k_scale_va: u64 = 0,
    v_va: u64 = 0,
    v_scale_va: u64 = 0,
    out_va: u64 = 0,
    out_desc_va: u64 = 0,
    cta_desc_va: u64 = 0,
    partial_va: u64 = 0,
    arrive_va: u64 = 0,
    kv_seq_stride: u64 = 0,
    kv_head_stride: u64 = 0,
    kv_tok_stride: u64 = 0,
    sc_seq_stride: u64 = 0,
    sc_head_stride: u64 = 0,
    sc_tok_stride: u64 = 0,
    q_stride_elems: u32 = 0,
    out_stride_elems: u32 = 0,
    active_ctas: u32 = 0,
    num_outputs: u32 = 0,
    tile_k: u32 = 32,
    n_q_heads: u32 = 1,
    attn_scale: f32 = 1.0,
    out_is_f32: u32 = 0,
};

comptime {
    if (@sizeOf(LeanAttnOutDesc) != 32) @compileError("LeanAttnOutDesc size mismatch");
    if (@sizeOf(LeanAttnCtaDesc) != 32) @compileError("LeanAttnCtaDesc size mismatch");
    if (@sizeOf(LeanAttnArgs) != 160) @compileError("LeanAttnArgs size mismatch");
    if (@offsetOf(LeanAttnArgs, "q_stride_elems") != 128) @compileError("LeanAttnArgs q_stride_elems offset mismatch");
    if (@offsetOf(LeanAttnArgs, "attn_scale") != 152) @compileError("LeanAttnArgs attn_scale offset mismatch");
}

pub const KvDtype = enum {
    fp16,
    int8_per32,
};

pub const AttnShape = struct {
    head_dim_qk: u32,
    head_dim_v: u32,
    is_mla: bool,
    n_q_heads: u32,
    n_kv_heads: u32,
    tile_k: u32 = 32,

    pub fn gqa128(n_q_heads: u32, n_kv_heads: u32, tile_k: u32) AttnShape {
        return .{
            .head_dim_qk = 128,
            .head_dim_v = 128,
            .is_mla = false,
            .n_q_heads = n_q_heads,
            .n_kv_heads = n_kv_heads,
            .tile_k = tile_k,
        };
    }

    pub fn gqa256(n_q_heads: u32, n_kv_heads: u32, tile_k: u32) AttnShape {
        return .{
            .head_dim_qk = 256,
            .head_dim_v = 256,
            .is_mla = false,
            .n_q_heads = n_q_heads,
            .n_kv_heads = n_kv_heads,
            .tile_k = tile_k,
        };
    }

    pub fn mla576(n_q_heads: u32, tile_k: u32) AttnShape {
        return .{
            .head_dim_qk = 576,
            .head_dim_v = 512,
            .is_mla = true,
            .n_q_heads = n_q_heads,
            .n_kv_heads = 1,
            .tile_k = tile_k,
        };
    }

    pub fn ldsBytes(self: AttnShape) u32 {
        // Matches hix2_kir_lean_attn.h: s_o[4][Dv] + s_m[4] + s_l[4] + s_red[4] + ctrl(16B).
        return NUM_WAVES * self.head_dim_v * @sizeOf(f32) + 64;
    }

    pub fn estVgprs(self: AttnShape, kv_dtype: KvDtype) u32 {
        return switch (self.head_dim_v) {
            128 => if (kv_dtype == .fp16) 44 else 48,
            256 => if (kv_dtype == .fp16) 56 else 60,
            512 => if (kv_dtype == .fp16) 80 else 80,
            else => 96,
        };
    }

    pub fn validate(self: AttnShape) !void {
        const supported = (self.head_dim_qk == 128 and self.head_dim_v == 128 and !self.is_mla) or
            (self.head_dim_qk == 256 and self.head_dim_v == 256 and !self.is_mla) or
            (self.head_dim_qk == 576 and self.head_dim_v == 512 and self.is_mla);
        if (!supported) return error.UnsupportedAttnShape;
        if (self.n_q_heads == 0 or self.n_kv_heads == 0 or (self.n_q_heads % self.n_kv_heads) != 0) {
            return error.InvalidHeadConfig;
        }
        if (self.is_mla and self.n_kv_heads != 1) return error.InvalidHeadConfig;
        if (self.tile_k == 0) return error.InvalidTileK;
    }
};

/// Zero-env automatic Stream-K eligibility heuristic based on sequence length,
/// ragged batch imbalance, and target GPU persistent CTA capacity.
/// Intended for follow-up model decode dispatch after GPU parity & ABBA validation
/// (no runtime `HIX2_*` knob required for users).
pub fn selectLeanAttnAuto(
    spec: arch_spec.ArchSpec,
    live_num_cus: u32,
    shape: AttnShape,
    seq_lens: []const u32,
    kv_dtype: KvDtype,
) bool {
    shape.validate() catch return false;
    if (seq_lens.len == 0) return false;
    const max_ctas = maxPersistentCtasForArch(spec, live_num_cus, shape, kv_dtype);
    if (max_ctas == 0) return false;

    var total_tiles: u64 = 0;
    var min_nz: u32 = std.math.maxInt(u32);
    var max_seq: u32 = 0;
    for (seq_lens) |sl| {
        total_tiles += @as(u64, tileCountForSeq(sl, shape.tile_k)) * shape.n_q_heads;
        if (sl > 0 and sl < min_nz) min_nz = sl;
        if (sl > max_seq) max_seq = sl;
    }
    if (max_seq == 0 or total_tiles < max_ctas) return false;
    const is_ragged = (min_nz < std.math.maxInt(u32)) and (max_seq >= min_nz *| 2);
    return is_ragged or (max_seq >= 16384);
}

pub fn kernelSymbol(shape: AttnShape, kv_dtype: KvDtype) ![:0]const u8 {
    try shape.validate();
    return switch (shape.head_dim_v) {
        128 => if (kv_dtype == .fp16) "hix2_lean_attn_gqa128_fp16" else "hix2_lean_attn_gqa128_i8",
        256 => if (kv_dtype == .fp16) "hix2_lean_attn_gqa256_fp16" else "hix2_lean_attn_gqa256_i8",
        512 => if (kv_dtype == .fp16) "hix2_lean_attn_mla576_fp16" else "hix2_lean_attn_mla576_i8",
        else => error.UnsupportedAttnShape,
    };
}

/// Derives fixed persistent CTA grid capacity from RDNA `ArchSpec`, live CU count,
/// VGPR granule occupancy, and LDS allocation granule (zero hardcoded CU counts).
pub fn maxPersistentCtasForArch(
    spec: arch_spec.ArchSpec,
    live_num_cus: u32,
    shape: AttnShape,
    kv_dtype: KvDtype,
) u32 {
    const cus = if (live_num_cus > 0) live_num_cus else @max(@as(u32, 1), spec.default_cus);
    const gran = @max(@as(u32, 1), spec.vgpr_granule);
    const est_v = @max(gran, shape.estVgprs(kv_dtype));
    const vgpr_alloc = ((est_v + gran - 1) / gran) * gran;
    const waves_per_simd = @min(spec.max_waves_per_simd, spec.vgprs_per_simd / vgpr_alloc);
    const waves_per_cu = @max(@as(u32, 1), waves_per_simd * spec.simds_per_cu);
    const block_waves = @max(@as(u32, 1), BLOCK_THREADS / @max(@as(u32, 1), spec.wave_size));
    const ctas_by_waves = @max(@as(u32, 1), waves_per_cu / block_waves);

    const lds_gran = @max(@as(u32, 1), spec.lds_alloc_granule);
    const alloc_lds = ((shape.ldsBytes() + lds_gran - 1) / lds_gran) * lds_gran;
    const ctas_by_lds = if (alloc_lds == 0) ctas_by_waves else @max(@as(u32, 1), spec.lds_per_cu_bytes / alloc_lds);

    // Cap at 2 CTAs/CU to preserve memory-latency hiding without excessive Stream-K split overhead.
    const ctas_per_cu = @min(@as(u32, 2), @min(ctas_by_waves, ctas_by_lds));
    return @max(@as(u32, 1), cus * @max(@as(u32, 1), ctas_per_cu));
}

/// Derives fixed persistent threadgroup grid capacity from Apple Silicon `MetalCapabilities`.
pub fn maxPersistentCtasForMetal(
    caps: metal_arch.MetalCapabilities,
    shape: AttnShape,
) u32 {
    const cores = @max(@as(u32, 1), caps.gpu_cores);
    const lds_need = shape.ldsBytes();
    if (lds_need > caps.max_tg_mem_bytes) return 0;
    const tg_per_core: u32 = @min(@as(u32, 2), @max(@as(u32, 1), caps.max_tg_mem_bytes / @max(@as(u32, 1), lds_need)));
    return cores * tg_per_core;
}

/// Exact tight upper bound on Stream-K partial scratch slots for ANY ragged batch
/// with up to `max_outputs` outputs and `max_ctas` persistent CTAs.
pub fn maxPartialSlots(max_ctas: u32, max_outputs: u32) u32 {
    if (max_ctas <= 1 or max_outputs == 0) return 0;
    const b1 = 2 * (max_ctas - 1);
    const b2 = max_outputs + (max_ctas - 1);
    return @min(b1, b2);
}

pub fn partialSlotStrideF32(head_dim_v: u32) u32 {
    return head_dim_v + 4;
}

pub fn partialScratchBytes(max_ctas: u32, max_outputs: u32, head_dim_v: u32) usize {
    return @as(usize, maxPartialSlots(max_ctas, max_outputs)) *
        @as(usize, partialSlotStrideF32(head_dim_v)) *
        @sizeOf(f32);
}

pub const LeanAttnPlan = struct {
    fixed_grid_ctas: u32,
    active_ctas: u32,
    num_outputs: u32,
    total_tiles: u64,
    split_outputs: u32,
    partial_slots_used: u32,
    max_partial_slots: u32,
    min_tiles_per_cta: u64,
    max_tiles_per_cta: u64,
};

/// Live model-decode dispatch bundle produced by `maybePlanLeanAttnDecode`.
/// Zero heap allocation; callers supply `out_descs` / `cta_descs` from their scratch arena.
pub const LeanAttnDecodeDispatch = struct {
    kernel_symbol: [:0]const u8,
    plan: LeanAttnPlan,
    tile_k: u32,
    n_q_heads: u32,
    head_dim_qk: u32,
    partial_scratch_bytes: usize,

    pub fn buildArgs(
        self: LeanAttnDecodeDispatch,
        buffers: struct {
            q_va: u64,
            k_va: u64,
            k_scale_va: u64 = 0,
            v_va: u64,
            v_scale_va: u64 = 0,
            out_va: u64,
            out_desc_va: u64,
            cta_desc_va: u64,
            partial_va: u64,
            arrive_va: u64,
            kv_seq_stride: u64,
            kv_head_stride: u64,
            kv_tok_stride: u64,
            sc_seq_stride: u64 = 0,
            sc_head_stride: u64 = 0,
            sc_tok_stride: u64 = 0,
            q_stride_elems: u32,
            out_stride_elems: u32,
            out_is_f32: bool = false,
        },
    ) LeanAttnArgs {
        return .{
            .q_va = buffers.q_va,
            .k_va = buffers.k_va,
            .k_scale_va = buffers.k_scale_va,
            .v_va = buffers.v_va,
            .v_scale_va = buffers.v_scale_va,
            .out_va = buffers.out_va,
            .out_desc_va = buffers.out_desc_va,
            .cta_desc_va = buffers.cta_desc_va,
            .partial_va = buffers.partial_va,
            .arrive_va = buffers.arrive_va,
            .kv_seq_stride = buffers.kv_seq_stride,
            .kv_head_stride = buffers.kv_head_stride,
            .kv_tok_stride = buffers.kv_tok_stride,
            .sc_seq_stride = buffers.sc_seq_stride,
            .sc_head_stride = buffers.sc_head_stride,
            .sc_tok_stride = buffers.sc_tok_stride,
            .q_stride_elems = buffers.q_stride_elems,
            .out_stride_elems = buffers.out_stride_elems,
            .active_ctas = self.plan.active_ctas,
            .num_outputs = self.plan.num_outputs,
            .tile_k = self.tile_k,
            .n_q_heads = self.n_q_heads,
            .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(self.head_dim_qk)))),
            .out_is_f32 = if (buffers.out_is_f32) 1 else 0,
        };
    }
};

/// Derive effective active CU count strictly from `ArchSpec.default_cus` (or `full_cu_count`)
/// and an optional dynamic `SET_CU_MASK` active CU override (`0` stays `0`).
pub fn resolveEffectiveActiveCus(
    spec: arch_spec.ArchSpec,
    full_cu_count: u32,
    active_cu_override: ?u32,
) u32 {
    const full_cus = if (full_cu_count > 0) full_cu_count else spec.default_cus;
    if (active_cu_override) |active| return @min(full_cus, active);
    return full_cus;
}

/// Persistent CTA capacity for a dynamic `SET_CU_MASK` active CU count.
/// Returns `0` when `active_cu_count == 0` (never silently widens back to full CUs).
pub fn maxPersistentCtasForActiveCus(
    spec: arch_spec.ArchSpec,
    active_cu_count: u32,
    shape: AttnShape,
    kv_dtype: KvDtype,
) u32 {
    if (active_cu_count == 0) return 0;
    return maxPersistentCtasForArch(spec, active_cu_count, shape, kv_dtype);
}

/// Token-level load-balance diagnostics across active CTAs (accounting for ragged
/// tail tiles where `seq_len % tile_k != 0` and synthetic `seq_len == 0` slots).
pub const LeanAttnLoadStats = struct {
    active_ctas: u32,
    total_tokens: u64,
    min_tokens_per_cta: u64,
    max_tokens_per_cta: u64,
    avg_tokens_per_cta: f64,
    imbalance_ratio: f64,
};

pub fn computeLoadStats(
    plan: LeanAttnPlan,
    out_descs: []const LeanAttnOutDesc,
    cta_descs: []const LeanAttnCtaDesc,
    tile_k: u32,
) LeanAttnLoadStats {
    if (plan.active_ctas == 0 or tile_k == 0) {
        return .{
            .active_ctas = 0,
            .total_tokens = 0,
            .min_tokens_per_cta = 0,
            .max_tokens_per_cta = 0,
            .avg_tokens_per_cta = 0.0,
            .imbalance_ratio = 1.0,
        };
    }
    var total_tokens: u64 = 0;
    var min_tok: u64 = std.math.maxInt(u64);
    var max_tok: u64 = 0;
    for (cta_descs[0..plan.active_ctas]) |cd| {
        var cta_tok: u64 = 0;
        var oi: u32 = 0;
        while (oi < cd.out_count) : (oi += 1) {
            const od = out_descs[cd.out_begin + oi];
            if (od.seq_len == 0) continue;
            const local_t0: u32 = if (oi == 0) cd.first_kv_start else 0;
            const local_t1: u32 = if (oi + 1 == cd.out_count) cd.last_kv_end else (od.tile_end - od.tile_base);
            const p0: u64 = @as(u64, local_t0) * @as(u64, tile_k);
            const p1: u64 = @min(@as(u64, local_t1) * @as(u64, tile_k), @as(u64, od.seq_len));
            if (p1 > p0) cta_tok += p1 - p0;
        }
        total_tokens += cta_tok;
        if (cta_tok < min_tok) min_tok = cta_tok;
        if (cta_tok > max_tok) max_tok = cta_tok;
    }
    const avg = @as(f64, @floatFromInt(total_tokens)) / @as(f64, @floatFromInt(plan.active_ctas));
    const ratio = if (avg > 0.0) @as(f64, @floatFromInt(max_tok)) / avg else 1.0;
    return .{
        .active_ctas = plan.active_ctas,
        .total_tokens = total_tokens,
        .min_tokens_per_cta = if (min_tok == std.math.maxInt(u64)) 0 else min_tok,
        .max_tokens_per_cta = max_tok,
        .avg_tokens_per_cta = avg,
        .imbalance_ratio = ratio,
    };
}

/// Build a Stream-K schedule sized strictly for `active_cu_override` (e.g. `SET_CU_MASK` popcount).
pub fn buildScheduleForActiveCus(
    spec: arch_spec.ArchSpec,
    full_cu_count: u32,
    active_cu_override: ?u32,
    shape: AttnShape,
    kv_dtype: KvDtype,
    seq_lens: []const u32,
    out_descs: []LeanAttnOutDesc,
    cta_descs: []LeanAttnCtaDesc,
) !LeanAttnPlan {
    const active_cus = resolveEffectiveActiveCus(spec, full_cu_count, active_cu_override);
    if (active_cus == 0) return error.NoActiveCus;
    const max_ctas = maxPersistentCtasForActiveCus(spec, active_cus, shape, kv_dtype);
    return buildSchedule(max_ctas, shape, seq_lens, out_descs, cta_descs);
}

/// Standalone Stream-K decode planner + schedule builder hook for model engines
/// (`qwen4`, `mistral5`, `deepseek41`, `inkling2`). Live serving decode dispatch
/// wiring lands in a follow-up GPU-validated wave; returns `null` when
/// `selectLeanAttnAuto` declines (short uniform / empty batches).
pub fn maybePlanLeanAttnDecode(
    spec: arch_spec.ArchSpec,
    live_num_cus: u32,
    shape: AttnShape,
    seq_lens: []const u32,
    kv_dtype: KvDtype,
    out_descs: []LeanAttnOutDesc,
    cta_descs: []LeanAttnCtaDesc,
) !?LeanAttnDecodeDispatch {
    if (!selectLeanAttnAuto(spec, live_num_cus, shape, seq_lens, kv_dtype)) return null;
    const max_ctas = maxPersistentCtasForArch(spec, live_num_cus, shape, kv_dtype);
    const plan = try buildSchedule(max_ctas, shape, seq_lens, out_descs, cta_descs);
    const sym = try kernelSymbol(shape, kv_dtype);
    return .{
        .kernel_symbol = sym,
        .plan = plan,
        .tile_k = shape.tile_k,
        .n_q_heads = shape.n_q_heads,
        .head_dim_qk = shape.head_dim_qk,
        .partial_scratch_bytes = partialScratchBytes(max_ctas, plan.num_outputs, shape.head_dim_v),
    };
}

/// `SET_CU_MASK`-aware variant of `maybePlanLeanAttnDecode`.
pub fn maybePlanLeanAttnDecodeForActiveCus(
    spec: arch_spec.ArchSpec,
    full_cu_count: u32,
    active_cu_override: ?u32,
    shape: AttnShape,
    seq_lens: []const u32,
    kv_dtype: KvDtype,
    out_descs: []LeanAttnOutDesc,
    cta_descs: []LeanAttnCtaDesc,
) !?LeanAttnDecodeDispatch {
    const active_cus = resolveEffectiveActiveCus(spec, full_cu_count, active_cu_override);
    if (active_cus == 0) return null;
    return maybePlanLeanAttnDecode(spec, active_cus, shape, seq_lens, kv_dtype, out_descs, cta_descs);
}

/// Host reference executor for a concrete `buildSchedule` output.
/// Walks every active CTA fragment, streams online-softmax partials in O(head_dim_v)
/// scratch memory, and merges split outputs using `mergeSoftmaxPartialsF64` (exact parity oracle).
pub fn evalScheduledStreamKF64(
    allocator: std.mem.Allocator,
    plan: LeanAttnPlan,
    out_descs: []const LeanAttnOutDesc,
    cta_descs: []const LeanAttnCtaDesc,
    tile_k: u32,
    head_dim_qk: u32,
    head_dim_v: u32,
    n_kv_heads: u32,
    max_seq: u32,
    q: []const f64,
    k: []const f64,
    v: []const f64,
    out: []f64,
) !void {
    if (plan.num_outputs == 0) return;
    const dk: usize = head_dim_qk;
    const dv: usize = head_dim_v;
    const scale_log2 = (1.0 / @sqrt(@as(f64, @floatFromInt(head_dim_qk)))) * std.math.log2e;
    const kv_head_stride: usize = @as(usize, max_seq) * dk;
    const kv_seq_stride: usize = @as(usize, n_kv_heads) * kv_head_stride;
    const v_head_stride: usize = @as(usize, max_seq) * dv;
    const v_seq_stride: usize = @as(usize, n_kv_heads) * v_head_stride;

    const frag_offsets = try allocator.alloc(usize, plan.num_outputs + 1);
    defer allocator.free(frag_offsets);
    frag_offsets[0] = 0;
    for (0..plan.num_outputs) |oi| {
        frag_offsets[oi + 1] = frag_offsets[oi] + @as(usize, out_descs[oi].split_count);
    }
    const total_frags = frag_offsets[plan.num_outputs];

    const partials = try allocator.alloc(SoftmaxPartial, total_frags);
    defer allocator.free(partials);
    const partial_vecs = try allocator.alloc(f64, total_frags * dv);
    defer allocator.free(partial_vecs);
    const counts = try allocator.alloc(usize, plan.num_outputs);
    defer allocator.free(counts);
    @memset(counts, 0);

    var ci: u32 = 0;
    while (ci < plan.active_ctas) : (ci += 1) {
        const cd = cta_descs[ci];
        var j: u32 = 0;
        while (j < cd.out_count) : (j += 1) {
            const out_idx: usize = cd.out_begin + j;
            const od = out_descs[out_idx];
            if (od.seq_len == 0) {
                @memset(out[out_idx * dv .. (out_idx + 1) * dv], 0.0);
                continue;
            }
            const tile_start: u32 = if (j == 0) cd.first_kv_start else 0;
            const tile_end: u32 = if (j + 1 == cd.out_count) cd.last_kv_end else (od.tile_end - od.tile_base);
            const kv_start: u32 = tile_start * tile_k;
            const clamped_end: u32 = @min(tile_end * tile_k, od.seq_len);
            if (kv_start >= clamped_end) continue;

            const q_row = q[out_idx * dk .. (out_idx + 1) * dk];
            const k_base = @as(usize, od.batch_idx) * kv_seq_stride + @as(usize, od.kv_head_idx) * kv_head_stride;
            const v_base = @as(usize, od.batch_idx) * v_seq_stride + @as(usize, od.kv_head_idx) * v_head_stride;
            const p_idx = frag_offsets[out_idx] + counts[out_idx];
            const p_out = partial_vecs[p_idx * dv .. (p_idx + 1) * dv];
            @memset(p_out, 0.0);

            var m: f64 = -std.math.inf(f64);
            var l: f64 = 0.0;
            var pos: usize = kv_start;
            while (pos < clamped_end) : (pos += 1) {
                const k_row = k[k_base + pos * dk .. k_base + (pos + 1) * dk];
                var dot: f64 = 0.0;
                for (q_row, k_row) |qv, kv| dot += qv * kv;
                const s = dot * scale_log2;
                if (!std.math.isFinite(s) and s < 0.0) continue;
                const v_row = v[v_base + pos * dv .. v_base + (pos + 1) * dv];
                if (s > m) {
                    const alpha: f64 = if (m == -std.math.inf(f64)) 0.0 else std.math.exp2(m - s);
                    m = s;
                    l = l * alpha + 1.0;
                    for (p_out, v_row) |*o, vv| o.* = o.* * alpha + vv;
                } else {
                    const p = std.math.exp2(s - m);
                    l += p;
                    for (p_out, v_row) |*o, vv| o.* += p * vv;
                }
            }
            partials[p_idx] = .{ .m_log2 = m, .l_sum = l, .o_unnorm = p_out };
            counts[out_idx] += 1;
        }
    }

    for (0..plan.num_outputs) |oi| {
        if (out_descs[oi].seq_len == 0) continue;
        const base = frag_offsets[oi];
        mergeSoftmaxPartialsF64(partials[base .. base + counts[oi]], out[oi * dv .. (oi + 1) * dv]);
    }
}

/// Host FP32 streaming executor matching the exact associative log2-domain online-softmax
/// state machine in `kernels/hip/common/hix2_kir_lean_attn.h`.
pub fn evalScheduledStreamKF32(
    allocator: std.mem.Allocator,
    plan: LeanAttnPlan,
    out_descs: []const LeanAttnOutDesc,
    cta_descs: []const LeanAttnCtaDesc,
    tile_k: u32,
    head_dim_qk: u32,
    head_dim_v: u32,
    n_kv_heads: u32,
    max_seq: u32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
) !void {
    if (plan.num_outputs == 0) return;
    const dk: usize = head_dim_qk;
    const dv: usize = head_dim_v;
    const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim_qk))));
    const scale_log2: f32 = attn_scale * @as(f32, std.math.log2e);
    const kv_head_stride: usize = @as(usize, max_seq) * dk;
    const kv_seq_stride: usize = @as(usize, n_kv_heads) * kv_head_stride;
    const v_head_stride: usize = @as(usize, max_seq) * dv;
    const v_seq_stride: usize = @as(usize, n_kv_heads) * v_head_stride;

    const frag_offsets = try allocator.alloc(usize, plan.num_outputs + 1);
    defer allocator.free(frag_offsets);
    frag_offsets[0] = 0;
    for (0..plan.num_outputs) |oi| {
        frag_offsets[oi + 1] = frag_offsets[oi] + @as(usize, out_descs[oi].split_count);
    }
    const total_frags = frag_offsets[plan.num_outputs];

    const partials = try allocator.alloc(SoftmaxPartialF32, total_frags);
    defer allocator.free(partials);
    const partial_vecs = try allocator.alloc(f32, total_frags * dv);
    defer allocator.free(partial_vecs);
    const counts = try allocator.alloc(usize, plan.num_outputs);
    defer allocator.free(counts);
    @memset(counts, 0);

    var ci: u32 = 0;
    while (ci < plan.active_ctas) : (ci += 1) {
        const cd = cta_descs[ci];
        var j: u32 = 0;
        while (j < cd.out_count) : (j += 1) {
            const out_idx: usize = cd.out_begin + j;
            const od = out_descs[out_idx];
            if (od.seq_len == 0) {
                @memset(out[out_idx * dv .. (out_idx + 1) * dv], 0.0);
                continue;
            }
            const tile_start: u32 = if (j == 0) cd.first_kv_start else 0;
            const tile_end: u32 = if (j + 1 == cd.out_count) cd.last_kv_end else (od.tile_end - od.tile_base);
            const kv_start: u32 = tile_start * tile_k;
            const clamped_end: u32 = @min(tile_end * tile_k, od.seq_len);
            if (kv_start >= clamped_end) continue;

            const q_row = q[out_idx * dk .. (out_idx + 1) * dk];
            const k_base = @as(usize, od.batch_idx) * kv_seq_stride + @as(usize, od.kv_head_idx) * kv_head_stride;
            const v_base = @as(usize, od.batch_idx) * v_seq_stride + @as(usize, od.kv_head_idx) * v_head_stride;
            const p_idx = frag_offsets[out_idx] + counts[out_idx];
            const p_out = partial_vecs[p_idx * dv .. (p_idx + 1) * dv];
            @memset(p_out, 0.0);

            var m_cur: f32 = -std.math.inf(f32);
            var l_cur: f32 = 0.0;
            var pos: usize = kv_start;
            while (pos < clamped_end) : (pos += 1) {
                const k_row = k[k_base + pos * dk .. k_base + (pos + 1) * dk];
                var dot: f32 = 0.0;
                for (q_row, k_row) |qv, kv| dot = @mulAdd(f32, qv, kv, dot);
                const v_row = v[v_base + pos * dv .. v_base + (pos + 1) * dv];
                updateOnlineSoftmaxF32(dot * scale_log2, v_row, &m_cur, &l_cur, p_out);
            }
            partials[p_idx] = .{ .m_log2 = m_cur, .l_sum = l_cur, .o_unnorm = p_out };
            counts[out_idx] += 1;
        }
    }

    for (0..plan.num_outputs) |oi| {
        if (out_descs[oi].seq_len == 0) continue;
        const base = frag_offsets[oi];
        mergeSoftmaxPartialsF32(partials[base .. base + counts[oi]], out[oi * dv .. (oi + 1) * dv]);
    }
}

fn tileCountForSeq(seq_len: u32, tile_k: u32) u32 {
    if (seq_len == 0) return 1; // Synthetic zero-write tile guarantees deterministic zero output.
    return (seq_len + tile_k - 1) / tile_k;
}

/// Builds a balanced, zero-gap, zero-duplicate Stream-K descriptor schedule for a
/// ragged batch while keeping `fixed_grid_ctas = max_ctas` invariant for zero-eager graphs.
pub fn buildSchedule(
    max_ctas: u32,
    shape: AttnShape,
    seq_lens: []const u32,
    out_descs: []LeanAttnOutDesc,
    cta_descs: []LeanAttnCtaDesc,
) !LeanAttnPlan {
    try shape.validate();
    if (max_ctas == 0) return error.InvalidGridSize;
    if (cta_descs.len < max_ctas) return error.CtaDescBufferTooSmall;

    const batch_size = seq_lens.len;
    const num_outputs_u64 = @as(u64, batch_size) * @as(u64, shape.n_q_heads);
    if (num_outputs_u64 > std.math.maxInt(u32)) return error.TooManyOutputs;
    const num_outputs: u32 = @intCast(num_outputs_u64);
    if (out_descs.len < num_outputs) return error.OutDescBufferTooSmall;

    // Zero all CTA descriptors so unused tail CTAs exit immediately under fixed grid.
    for (cta_descs[0..max_ctas]) |*cd| cd.* = .{};

    if (num_outputs == 0) {
        return .{
            .fixed_grid_ctas = max_ctas,
            .active_ctas = 0,
            .num_outputs = 0,
            .total_tiles = 0,
            .split_outputs = 0,
            .partial_slots_used = 0,
            .max_partial_slots = 0,
            .min_tiles_per_cta = 0,
            .max_tiles_per_cta = 0,
        };
    }

    const gqa_group = shape.n_q_heads / shape.n_kv_heads;
    var cursor_tile: u64 = 0;
    var out_idx: usize = 0;
    for (seq_lens, 0..) |sl, bi| {
        const n_tiles = tileCountForSeq(sl, shape.tile_k);
        var qh: u32 = 0;
        while (qh < shape.n_q_heads) : (qh += 1) {
            if (cursor_tile + n_tiles > std.math.maxInt(u32)) return error.TileSpaceOverflow;
            out_descs[out_idx] = .{
                .batch_idx = @intCast(bi),
                .q_head_idx = qh,
                .kv_head_idx = if (shape.is_mla) 0 else (qh / gqa_group),
                .seq_len = sl,
                .tile_base = @intCast(cursor_tile),
                .tile_end = @intCast(cursor_tile + n_tiles),
                .partial_slot_base = 0,
                .split_count = 0,
            };
            cursor_tile += n_tiles;
            out_idx += 1;
        }
    }

    const total_tiles = cursor_tile;
    const active_ctas: u32 = @intCast(@min(@as(u64, max_ctas), total_tiles));
    const max_slots = maxPartialSlots(max_ctas, num_outputs);

    // First pass: assign contiguous global tile ranges [g_start, g_end) to each active CTA.
    var cur_out: usize = 0;
    var min_t: u64 = std.math.maxInt(u64);
    var max_t: u64 = 0;
    var c: u32 = 0;
    while (c < active_ctas) : (c += 1) {
        const g_start: u64 = (@as(u64, c) * total_tiles) / @as(u64, active_ctas);
        const g_end: u64 = (@as(u64, c + 1) * total_tiles) / @as(u64, active_ctas);
        const span = g_end - g_start;
        if (span < min_t) min_t = span;
        if (span > max_t) max_t = span;

        while (cur_out < num_outputs and out_descs[cur_out].tile_end <= g_start) {
            cur_out += 1;
        }
        const out_begin = cur_out;
        const first_split_idx = out_descs[out_begin].split_count;
        const first_kv_start: u32 = @intCast(g_start - out_descs[out_begin].tile_base);

        var scan = out_begin;
        var last_kv_end: u32 = 0;
        while (scan < num_outputs and out_descs[scan].tile_base < g_end) : (scan += 1) {
            out_descs[scan].split_count += 1;
            const local_end: u64 = @min(@as(u64, out_descs[scan].tile_end), g_end) - out_descs[scan].tile_base;
            last_kv_end = @intCast(local_end);
        }
        cta_descs[c] = .{
            .out_begin = @intCast(out_begin),
            .out_count = @intCast(scan - out_begin),
            .first_kv_start = first_kv_start,
            .last_kv_end = last_kv_end,
            .first_split_idx = first_split_idx,
            .pad0 = 0,
            .pad1 = 0,
            .pad2 = 0,
        };
        // Keep cur_out at the last output touched in case the next CTA continues it.
        cur_out = if (scan > 0) scan - 1 else 0;
    }

    // Second pass: allocate bounded partial scratch slots strictly for outputs with split_count >= 2.
    var slot_cursor: u32 = 0;
    var split_outputs: u32 = 0;
    for (out_descs[0..num_outputs]) |*od| {
        if (od.split_count >= 2) {
            od.partial_slot_base = slot_cursor;
            slot_cursor += od.split_count;
            split_outputs += 1;
        } else {
            od.partial_slot_base = 0;
        }
    }
    if (slot_cursor > max_slots) return error.ScratchBoundExceeded;

    return .{
        .fixed_grid_ctas = max_ctas,
        .active_ctas = active_ctas,
        .num_outputs = num_outputs,
        .total_tiles = total_tiles,
        .split_outputs = split_outputs,
        .partial_slots_used = slot_cursor,
        .max_partial_slots = max_slots,
        .min_tiles_per_cta = if (active_ctas > 0) min_t else 0,
        .max_tiles_per_cta = max_t,
    };
}

/// Computes worst-case per-CTA tile load under classic fixed split-K across ragged seq lengths
/// (each output gets `max(1, fixed_splits_per_out)` equal slices; CTAs round-robin outputs).
pub fn classicFixedSplitMaxTilesPerCta(
    max_ctas: u32,
    shape: AttnShape,
    seq_lens: []const u32,
    splits_per_output: u32,
) u64 {
    const sp = @max(@as(u32, 1), splits_per_output);
    const total_work_items = seq_lens.len * @as(usize, shape.n_q_heads) * @as(usize, sp);
    if (total_work_items == 0 or max_ctas == 0) return 0;

    var max_load: u64 = 0;
    var c: u32 = 0;
    while (c < max_ctas) : (c += 1) {
        var load: u64 = 0;
        var item: usize = c;
        while (item < total_work_items) : (item += max_ctas) {
            const out_id = item / sp;
            const split_id: u32 = @intCast(item % sp);
            const batch_idx = out_id / shape.n_q_heads;
            const nt = tileCountForSeq(seq_lens[batch_idx], shape.tile_k);
            const t0 = (@as(u64, split_id) * nt) / sp;
            const t1 = (@as(u64, split_id + 1) * nt) / sp;
            load += t1 - t0;
        }
        if (load > max_load) max_load = load;
    }
    return max_load;
}

/// Associative online-softmax partial state in natural log2 domain matching GPU kernels.
pub const SoftmaxPartial = struct {
    m_log2: f64,
    l_sum: f64,
    o_unnorm: []const f64,
};

pub fn computeOnlineSoftmaxPartialF64(
    scores_nat: []const f64,
    values: []const f64, // [n_tokens, head_dim_v]
    head_dim_v: usize,
    dst_o_unnorm: []f64,
) SoftmaxPartial {
    const log2e: f64 = std.math.log2e;
    var m: f64 = -std.math.inf(f64);
    var l: f64 = 0.0;
    @memset(dst_o_unnorm, 0.0);
    for (scores_nat, 0..) |s_nat, t| {
        if (!std.math.isFinite(s_nat) and s_nat < 0.0) continue;
        const s = s_nat * log2e;
        if (s > m) {
            const alpha: f64 = if (m == -std.math.inf(f64)) 0.0 else std.math.exp2(m - s);
            m = s;
            l = l * alpha + 1.0;
            for (0..head_dim_v) |d| {
                dst_o_unnorm[d] = dst_o_unnorm[d] * alpha + values[t * head_dim_v + d];
            }
        } else {
            const p = std.math.exp2(s - m);
            l += p;
            for (0..head_dim_v) |d| {
                dst_o_unnorm[d] += p * values[t * head_dim_v + d];
            }
        }
    }
    return .{ .m_log2 = m, .l_sum = l, .o_unnorm = dst_o_unnorm };
}

pub fn mergeSoftmaxPartialsF64(partials: []const SoftmaxPartial, dst_out: []f64) void {
    var m_all: f64 = -std.math.inf(f64);
    for (partials) |pt| {
        if (pt.m_log2 > m_all) m_all = pt.m_log2;
    }
    if (!(m_all > -std.math.inf(f64))) {
        @memset(dst_out, 0.0);
        return;
    }
    var l_all: f64 = 0.0;
    @memset(dst_out, 0.0);
    for (partials) |pt| {
        if (!(pt.m_log2 > -std.math.inf(f64))) continue;
        const w = std.math.exp2(pt.m_log2 - m_all);
        l_all += w * pt.l_sum;
        for (dst_out, 0..) |*o, d| {
            o.* += w * pt.o_unnorm[d];
        }
    }
    if (!(l_all > 0.0)) {
        @memset(dst_out, 0.0);
        return;
    }
    const inv_l = 1.0 / l_all;
    for (dst_out) |*o| o.* *= inv_l;
}

/// Associative FP32 online-softmax partial state in log2 domain matching
/// `kernels/hip/common/hix2_kir_lean_attn.h` and `lean_attn_metal.metal`.
pub const SoftmaxPartialF32 = struct {
    m_log2: f32,
    l_sum: f32,
    o_unnorm: []const f32,
};

pub fn updateOnlineSoftmaxF32(
    score_log2: f32,
    v_row: []const f32,
    m_cur: *f32,
    l_cur: *f32,
    o_unnorm: []f32,
) void {
    if (!(score_log2 > -std.math.inf(f32))) return;
    if (score_log2 > m_cur.*) {
        const alpha: f32 = if (m_cur.* > -std.math.inf(f32)) std.math.exp2(m_cur.* - score_log2) else 0.0;
        m_cur.* = score_log2;
        l_cur.* = @mulAdd(f32, l_cur.*, alpha, 1.0);
        for (o_unnorm, v_row) |*o, vv| {
            o.* = @mulAdd(f32, o.*, alpha, vv);
        }
    } else {
        const p: f32 = std.math.exp2(score_log2 - m_cur.*);
        l_cur.* += p;
        for (o_unnorm, v_row) |*o, vv| {
            o.* = @mulAdd(f32, p, vv, o.*);
        }
    }
}

pub fn computeOnlineSoftmaxPartialF32(
    scores_nat: []const f32,
    values: []const f32,
    head_dim_v: usize,
    dst_o_unnorm: []f32,
) SoftmaxPartialF32 {
    const log2e: f32 = std.math.log2e;
    var m_cur: f32 = -std.math.inf(f32);
    var l_cur: f32 = 0.0;
    @memset(dst_o_unnorm, 0.0);
    for (scores_nat, 0..) |s_nat, t| {
        updateOnlineSoftmaxF32(
            s_nat * log2e,
            values[t * head_dim_v .. (t + 1) * head_dim_v],
            &m_cur,
            &l_cur,
            dst_o_unnorm,
        );
    }
    return .{ .m_log2 = m_cur, .l_sum = l_cur, .o_unnorm = dst_o_unnorm };
}

pub fn mergeSoftmaxPartialsF32(partials: []const SoftmaxPartialF32, dst_out: []f32) void {
    var m_all: f32 = -std.math.inf(f32);
    for (partials) |pt| {
        if (pt.m_log2 > m_all) m_all = pt.m_log2;
    }
    if (!(m_all > -std.math.inf(f32))) {
        @memset(dst_out, 0.0);
        return;
    }
    var l_all: f32 = 0.0;
    @memset(dst_out, 0.0);
    for (partials) |pt| {
        if (!(pt.m_log2 > -std.math.inf(f32))) continue;
        const w: f32 = std.math.exp2(pt.m_log2 - m_all);
        l_all = @mulAdd(f32, w, pt.l_sum, l_all);
        for (dst_out, 0..) |*o, d| {
            o.* = @mulAdd(f32, w, pt.o_unnorm[d], o.*);
        }
    }
    if (!(l_all > 0.0)) {
        @memset(dst_out, 0.0);
        return;
    }
    const inv_l: f32 = 1.0 / l_all;
    for (dst_out) |*o| o.* *= inv_l;
}

// ---------------------------------------------------------------------------
// Standalone GPU Parity Harness (`hix2 test lean-attn`)
// ---------------------------------------------------------------------------
fn genF16(seed: u64) u16 {
    const x: f64 = @sin(@as(f64, @floatFromInt(seed)) * 0.1731) * 0.65 +
        @cos(@as(f64, @floatFromInt(seed)) * 0.0419) * 0.35;
    return @bitCast(@as(f16, @floatCast(x)));
}

fn f16ToF64(bits: u16) f64 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

fn runOneParityCase(
    allocator: std.mem.Allocator,
    device: anytype,
    q: anytype,
    sig: anytype,
    mod: anytype,
    mem_kind: anytype,
    max_ctas: u32,
    shape: AttnShape,
    kv_dtype: KvDtype,
    seq_lens: []const u32,
    out_w: anytype,
) !void {
    const sym = try kernelSymbol(shape, kv_dtype);
    const kern = try device.getKernel(mod, sym);
    const dk = shape.head_dim_qk;
    const dv = shape.head_dim_v;
    const bsz = seq_lens.len;
    const num_outputs: u32 = @intCast(bsz * shape.n_q_heads);
    const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(dk))));

    var max_seq: u32 = 0;
    for (seq_lens) |sl| {
        if (sl > max_seq) max_seq = sl;
    }
    const max_seq_alloc = @max(@as(u32, 1), max_seq);

    const out_descs = try allocator.alloc(LeanAttnOutDesc, num_outputs);
    defer allocator.free(out_descs);
    const cta_descs = try allocator.alloc(LeanAttnCtaDesc, max_ctas);
    defer allocator.free(cta_descs);
    const plan = try buildSchedule(max_ctas, shape, seq_lens, out_descs, cta_descs);

    const q_host = try allocator.alloc(u16, @as(usize, num_outputs) * dk);
    defer allocator.free(q_host);
    for (q_host, 0..) |*qh, i| qh.* = genF16(1000 + i);

    const kv_tok_stride: u64 = dk;
    const kv_head_stride: u64 = @as(u64, max_seq_alloc) * kv_tok_stride;
    const kv_seq_stride: u64 = @as(u64, shape.n_kv_heads) * kv_head_stride;
    const total_kv_elems: usize = @intCast(@as(u64, bsz) * kv_seq_stride);

    const n_groups: u64 = dk / INT8_GROUP_SIZE;
    const sc_tok_stride: u64 = n_groups;
    const sc_head_stride: u64 = @as(u64, max_seq_alloc) * sc_tok_stride;
    const sc_seq_stride: u64 = @as(u64, shape.n_kv_heads) * sc_head_stride;
    const total_sc_elems: usize = @intCast(@as(u64, bsz) * sc_seq_stride);

    const q_dev = try device.allocMem(0, q_host.len * @sizeOf(u16), mem_kind);
    defer device.freeMem(q_dev);
    try device.copyH2D(q_dev, 0, std.mem.sliceAsBytes(q_host));

    var k_fp16_host: []u16 = &.{};
    var v_fp16_host: []u16 = &.{};
    var k_i8_host: []i8 = &.{};
    var v_i8_host: []i8 = &.{};
    var k_sc_host: []u16 = &.{};
    var v_sc_host: []u16 = &.{};
    defer if (k_fp16_host.len > 0) allocator.free(k_fp16_host);
    defer if (v_fp16_host.len > 0) allocator.free(v_fp16_host);
    defer if (k_i8_host.len > 0) allocator.free(k_i8_host);
    defer if (v_i8_host.len > 0) allocator.free(v_i8_host);
    defer if (k_sc_host.len > 0) allocator.free(k_sc_host);
    defer if (v_sc_host.len > 0) allocator.free(v_sc_host);

    const elem_bytes: usize = if (kv_dtype == .fp16) 2 else 1;
    const k_dev = try device.allocMem(0, total_kv_elems * elem_bytes, mem_kind);
    defer device.freeMem(k_dev);
    const v_dev = if (shape.is_mla) k_dev else try device.allocMem(0, total_kv_elems * elem_bytes, mem_kind);
    defer if (!shape.is_mla) device.freeMem(v_dev);

    var k_sc_dev_opt: ?@TypeOf(k_dev) = null;
    var v_sc_dev_opt: ?@TypeOf(k_dev) = null;
    defer if (k_sc_dev_opt) |b| device.freeMem(b);
    defer if (!shape.is_mla) if (v_sc_dev_opt) |b| device.freeMem(b);

    if (kv_dtype == .fp16) {
        k_fp16_host = try allocator.alloc(u16, total_kv_elems);
        for (k_fp16_host, 0..) |*kh, i| kh.* = genF16(50000 + i);
        try device.copyH2D(k_dev, 0, std.mem.sliceAsBytes(k_fp16_host));
        if (!shape.is_mla) {
            v_fp16_host = try allocator.alloc(u16, total_kv_elems);
            for (v_fp16_host, 0..) |*vh, i| vh.* = genF16(150000 + i);
            try device.copyH2D(v_dev, 0, std.mem.sliceAsBytes(v_fp16_host));
        }
    } else {
        k_i8_host = try allocator.alloc(i8, total_kv_elems);
        k_sc_host = try allocator.alloc(u16, total_sc_elems);
        for (k_i8_host, 0..) |*ki, i| ki.* = @intCast((@as(i32, @intCast(i * 17 % 201))) - 100);
        for (k_sc_host, 0..) |*sc, i| {
            const sf: f32 = 0.004 + @as(f32, @floatFromInt(i % 7)) * 0.0015;
            sc.* = @bitCast(@as(f16, @floatCast(sf)));
        }
        try device.copyH2D(k_dev, 0, std.mem.sliceAsBytes(k_i8_host));
        const k_sc_dev = try device.allocMem(0, k_sc_host.len * @sizeOf(u16), mem_kind);
        k_sc_dev_opt = k_sc_dev;
        try device.copyH2D(k_sc_dev, 0, std.mem.sliceAsBytes(k_sc_host));

        if (!shape.is_mla) {
            v_i8_host = try allocator.alloc(i8, total_kv_elems);
            v_sc_host = try allocator.alloc(u16, total_sc_elems);
            for (v_i8_host, 0..) |*vi, i| vi.* = @intCast((@as(i32, @intCast((i * 29 + 13) % 201))) - 100);
            for (v_sc_host, 0..) |*sc, i| {
                const sf: f32 = 0.003 + @as(f32, @floatFromInt((i + 3) % 7)) * 0.0015;
                sc.* = @bitCast(@as(f16, @floatCast(sf)));
            }
            try device.copyH2D(v_dev, 0, std.mem.sliceAsBytes(v_i8_host));
            const v_sc_dev = try device.allocMem(0, v_sc_host.len * @sizeOf(u16), mem_kind);
            v_sc_dev_opt = v_sc_dev;
            try device.copyH2D(v_sc_dev, 0, std.mem.sliceAsBytes(v_sc_host));
        } else {
            v_sc_dev_opt = k_sc_dev;
        }
    }

    const out_elems = @as(usize, num_outputs) * dv;
    const out_dev = try device.allocMem(0, out_elems * @sizeOf(f32), mem_kind);
    defer device.freeMem(out_dev);
    const out_desc_dev = try device.allocMem(0, out_descs.len * @sizeOf(LeanAttnOutDesc), mem_kind);
    defer device.freeMem(out_desc_dev);
    const cta_desc_dev = try device.allocMem(0, cta_descs.len * @sizeOf(LeanAttnCtaDesc), mem_kind);
    defer device.freeMem(cta_desc_dev);
    const scratch_bytes = @max(@as(usize, 256), partialScratchBytes(max_ctas, num_outputs, dv));
    const partial_dev = try device.allocMem(0, scratch_bytes, mem_kind);
    defer device.freeMem(partial_dev);
    const arrive_zero = try allocator.alloc(u32, num_outputs);
    defer allocator.free(arrive_zero);
    @memset(arrive_zero, 0);
    const arrive_dev = try device.allocMem(0, arrive_zero.len * @sizeOf(u32), mem_kind);
    defer device.freeMem(arrive_dev);

    try device.copyH2D(out_desc_dev, 0, std.mem.sliceAsBytes(out_descs));
    try device.copyH2D(cta_desc_dev, 0, std.mem.sliceAsBytes(cta_descs));
    try device.copyH2D(arrive_dev, 0, std.mem.sliceAsBytes(arrive_zero));

    const args = LeanAttnArgs{
        .q_va = q_dev.va,
        .k_va = k_dev.va,
        .k_scale_va = if (k_sc_dev_opt) |b| b.va else 0,
        .v_va = v_dev.va,
        .v_scale_va = if (v_sc_dev_opt) |b| b.va else 0,
        .out_va = out_dev.va,
        .out_desc_va = out_desc_dev.va,
        .cta_desc_va = cta_desc_dev.va,
        .partial_va = partial_dev.va,
        .arrive_va = arrive_dev.va,
        .kv_seq_stride = kv_seq_stride,
        .kv_head_stride = kv_head_stride,
        .kv_tok_stride = kv_tok_stride,
        .sc_seq_stride = sc_seq_stride,
        .sc_head_stride = sc_head_stride,
        .sc_tok_stride = sc_tok_stride,
        .q_stride_elems = dk,
        .out_stride_elems = dv,
        .active_ctas = plan.active_ctas,
        .num_outputs = num_outputs,
        .tile_k = shape.tile_k,
        .n_q_heads = shape.n_q_heads,
        .attn_scale = attn_scale,
        .out_is_f32 = 1,
    };

    const run1 = try allocator.alloc(f32, out_elems);
    defer allocator.free(run1);
    const run2 = try allocator.alloc(f32, out_elems);
    defer allocator.free(run2);

    // Run twice with NO memset between runs to verify self-resetting arrive counters.
    try device.submitKernel(q, kern, .{ plan.fixed_grid_ctas, 1, 1 }, .{ BLOCK_THREADS, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try device.waitSignal(q, sig, WAIT_TIMEOUT_NS);
    try device.copyD2H(std.mem.sliceAsBytes(run1), out_dev, 0);

    try device.submitKernel(q, kern, .{ plan.fixed_grid_ctas, 1, 1 }, .{ BLOCK_THREADS, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try device.waitSignal(q, sig, WAIT_TIMEOUT_NS);
    try device.copyD2H(std.mem.sliceAsBytes(run2), out_dev, 0);

    for (run1, run2) |a, b| {
        if (a != b) return error.NonDeterministicReplay;
    }

    // FP64 reference verification.
    const ref_o = try allocator.alloc(f64, dv);
    defer allocator.free(ref_o);
    const scale_f64: f64 = @floatCast(attn_scale);
    var max_err: f64 = 0.0;
    for (out_descs) |od| {
        const row_idx = od.batch_idx * shape.n_q_heads + od.q_head_idx;
        if (od.seq_len == 0) {
            for (0..dv) |d| {
                const err = @abs(@as(f64, run1[@as(usize, row_idx) * dv + d]));
                if (err > max_err) max_err = err;
            }
            continue;
        }
        const kv_base: usize = @intCast(@as(u64, od.batch_idx) * kv_seq_stride + @as(u64, od.kv_head_idx) * kv_head_stride);
        const sc_base: usize = @intCast(@as(u64, od.batch_idx) * sc_seq_stride + @as(u64, od.kv_head_idx) * sc_head_stride);
        var m: f64 = -std.math.inf(f64);
        var l: f64 = 0.0;
        @memset(ref_o, 0.0);
        for (0..od.seq_len) |t| {
            const tok_off = kv_base + t * dk;
            const sc_off = sc_base + t * @as(usize, @intCast(n_groups));
            var dot: f64 = 0.0;
            for (0..dk) |d| {
                const qv = f16ToF64(q_host[@as(usize, row_idx) * dk + d]);
                const kv = if (kv_dtype == .fp16)
                    f16ToF64(k_fp16_host[tok_off + d])
                else
                    @as(f64, @floatFromInt(k_i8_host[tok_off + d])) * f16ToF64(k_sc_host[sc_off + (d / INT8_GROUP_SIZE)]);
                dot += qv * kv;
            }
            const s = dot * scale_f64;
            const alpha: f64 = if (s > m) (if (m == -std.math.inf(f64)) 0.0 else @exp(m - s)) else 1.0;
            const p: f64 = if (s > m) 1.0 else @exp(s - m);
            if (s > m) m = s;
            l = l * alpha + p;
            for (0..dv) |d| {
                const vv = if (kv_dtype == .fp16)
                    (if (shape.is_mla) f16ToF64(k_fp16_host[tok_off + d]) else f16ToF64(v_fp16_host[tok_off + d]))
                else if (shape.is_mla)
                    @as(f64, @floatFromInt(k_i8_host[tok_off + d])) * f16ToF64(k_sc_host[sc_off + (d / INT8_GROUP_SIZE)])
                else
                    @as(f64, @floatFromInt(v_i8_host[tok_off + d])) * f16ToF64(v_sc_host[sc_off + (d / INT8_GROUP_SIZE)]);
                ref_o[d] = ref_o[d] * alpha + p * vv;
            }
        }
        const inv_l = 1.0 / l;
        for (0..dv) |d| {
            const got: f64 = run1[@as(usize, row_idx) * dv + d];
            const err = @abs(got - ref_o[d] * inv_l);
            if (err > max_err) max_err = err;
        }
    }

    try out_w.print("[PASS] {s}: grid={d} active={d} splits={d} slots={d}/{d} max_abs_err_vs_f64={e:.3}\n", .{
        sym,
        plan.fixed_grid_ctas,
        plan.active_ctas,
        plan.split_outputs,
        plan.partial_slots_used,
        plan.max_partial_slots,
        max_err,
    });
    if (max_err > 1.5e-3) return error.VerificationFailed;
}

pub fn runLeanAttnParitySuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: anytype,
    q: anytype,
    sig: anytype,
    hsaco_dir: []const u8,
    mem_kind: anytype,
    backend_kind: anytype,
    out_w: anytype,
) !void {
    const mod_name = if (backend_kind == .metal) "lean_attn_metal.hsaco" else "lean_attn_emit.hsaco";
    const mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, mod_name);

    const spec = arch_spec.specForGfxTarget(device.gfxTarget(0));
    const simds_per_cu: u32 = if (backend_kind == .metal) 2 else @max(@as(u32, 1), spec.simds_per_cu);
    const live_cus: u32 = @max(@as(u32, 1), device.simdCount(0) / simds_per_cu);

    // Ragged batch covering seq=0, seq=1, tile boundary, and multi-CTA Stream-K splits.
    const ragged_seqs = [_]u32{ 0, 1, 31, 32, 193, 513 };
    const shapes = [_]AttnShape{
        AttnShape.gqa128(4, 2, 32),
        AttnShape.gqa256(4, 2, 32),
        AttnShape.mla576(4, 32),
    };
    const dtypes = [_]KvDtype{ .fp16, .int8_per32 };

    for (shapes) |sh| {
        for (dtypes) |dt| {
            const max_ctas = if (backend_kind == .metal)
                maxPersistentCtasForMetal(.{ .gpu_cores = live_cus }, sh)
            else
                maxPersistentCtasForArch(spec, live_cus, sh, dt);
            try runOneParityCase(allocator, device, q, sig, mod, mem_kind, max_ctas, sh, dt, &ragged_seqs, out_w);
        }
    }
    try out_w.print("[PASS] lean-attn standalone parity suite complete (6/6 kernels)\n", .{});
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------
fn verifyExactTileCoverage(
    allocator: std.mem.Allocator,
    max_ctas: u32,
    shape: AttnShape,
    seq_lens: []const u32,
) !LeanAttnPlan {
    const num_outputs = seq_lens.len * shape.n_q_heads;
    const out_descs = try allocator.alloc(LeanAttnOutDesc, num_outputs);
    defer allocator.free(out_descs);
    const cta_descs = try allocator.alloc(LeanAttnCtaDesc, max_ctas);
    defer allocator.free(cta_descs);

    const plan = try buildSchedule(max_ctas, shape, seq_lens, out_descs, cta_descs);
    try std.testing.expectEqual(max_ctas, plan.fixed_grid_ctas);
    try std.testing.expect(plan.active_ctas <= max_ctas);
    try std.testing.expect(plan.partial_slots_used <= maxPartialSlots(max_ctas, @intCast(num_outputs)));

    const total_tiles: usize = @intCast(plan.total_tiles);
    const hits = try allocator.alloc(u32, total_tiles);
    defer allocator.free(hits);
    @memset(hits, 0);

    var split_seen = try allocator.alloc(u32, num_outputs);
    defer allocator.free(split_seen);
    @memset(split_seen, 0);

    var slot_hits = try allocator.alloc(u32, plan.partial_slots_used);
    defer allocator.free(slot_hits);
    @memset(slot_hits, 0);

    for (cta_descs[0..plan.active_ctas]) |cd| {
        try std.testing.expect(cd.out_count > 0);
        for (0..cd.out_count) |oi| {
            const out_idx = cd.out_begin + oi;
            const od = out_descs[out_idx];
            const local_t0: u32 = if (oi == 0) cd.first_kv_start else 0;
            const local_t1: u32 = if (oi + 1 == cd.out_count) cd.last_kv_end else (od.tile_end - od.tile_base);
            try std.testing.expect(local_t0 < local_t1);
            try std.testing.expect(local_t1 <= (od.tile_end - od.tile_base));
            if (od.seq_len == 0) try std.testing.expectEqual(@as(u32, 1), od.split_count);

            const split_idx: u32 = if (oi == 0) cd.first_split_idx else 0;
            try std.testing.expect(split_idx < od.split_count);
            split_seen[out_idx] += 1;

            if (od.split_count >= 2) {
                const slot = od.partial_slot_base + split_idx;
                try std.testing.expect(slot < plan.partial_slots_used);
                slot_hits[slot] += 1;
            }
            for (od.tile_base + local_t0..od.tile_base + local_t1) |gt| {
                hits[gt] += 1;
            }
        }
    }
    for (cta_descs[plan.active_ctas..max_ctas]) |cd| {
        try std.testing.expectEqual(@as(u32, 0), cd.out_count);
    }
    for (hits) |h| try std.testing.expectEqual(@as(u32, 1), h);
    for (out_descs, 0..) |od, i| try std.testing.expectEqual(od.split_count, split_seen[i]);
    for (slot_hits) |sh| try std.testing.expectEqual(@as(u32, 1), sh);

    // Stream-K balance guarantee: max_tiles_per_cta - min_tiles_per_cta <= 1 always.
    try std.testing.expect(plan.max_tiles_per_cta - plan.min_tiles_per_cta <= 1);
    return plan;
}

/// CTA role assignment inside a fused POD-Attention mixed prefill+decode grid.
pub const PodCtaRole = enum(u8) {
    idle,
    decode,
    prefill,
};

/// Pure Wave32 mixed prefill+decode CTA-partitioning plan (POD-Attention, S2 P1).
///
/// CTA ranges are contiguous and disjoint so one fused grid dispatches both phases
/// without inter-kernel barrier drains:
///   - `[0 .. decode_ctas)`          -> `.decode`  (memory-bound split-KV decode)
///   - `[decode_ctas .. total_ctas)` -> `.prefill` (compute-bound tiled prefill)
///   - `[total_ctas ..)`             -> `.idle`
pub const PodAttentionPlan = struct {
    prefill_ctas: u32,
    decode_ctas: u32,
    total_ctas: u32,
    /// Active CU budget honored by this plan (e.g. `SET_CU_MASK` popcount).
    active_cus: u32,
    /// Split-KV splits per decode sequence (>= 1 when `decode_ctas > 0`).
    decode_kv_splits: u32,
    /// Tokens per KV split, always aligned to `WAVE_SIZE` (0 when `max_ctx_len == 0`).
    kv_split_tokens: u32,
    /// Effective prefill row tile height (`block_size`, defaulted to `WAVE_SIZE` if 0).
    prefill_block_size: u32,
    /// True when both decode and prefill CTAs are co-scheduled in the grid.
    is_mixed: bool,

    pub fn validate(self: PodAttentionPlan) bool {
        const sum = @as(u64, self.prefill_ctas) + @as(u64, self.decode_ctas);
        if (sum != @as(u64, self.total_ctas)) return false;
        if (self.is_mixed != (self.prefill_ctas > 0 and self.decode_ctas > 0)) return false;
        if (self.decode_ctas == 0) {
            if (self.decode_kv_splits != 0 or self.kv_split_tokens != 0) return false;
        } else {
            if (self.decode_kv_splits == 0) return false;
            if ((self.kv_split_tokens % WAVE_SIZE) != 0) return false;
        }
        return true;
    }
};

/// Deterministic O(1) CTA-id to phase-role mapping for a `PodAttentionPlan`.
pub fn classifyPodCta(plan: PodAttentionPlan, cta_id: u32) PodCtaRole {
    if (cta_id < plan.decode_ctas) return .decode;
    if (cta_id < plan.total_ctas) return .prefill;
    return .idle;
}

/// Computes a zero-alloc, balanced Wave32 mixed prefill+decode CTA partition respecting
/// `active_cus` (including restricted `SET_CU_MASK` budgets on `gfx1011`/`gfx1030`/`gfx1100`).
///
/// Guarantees:
///   - `prefill_ctas + decode_ctas == total_ctas`
///   - Zero starvation: `decode_ctas >= 1` when `decode_seqs > 0` and `active_cus > 0`;
///     `prefill_ctas >= 1` when `prefill_rows > 0` and `active_cus > 0` (note: when
///     `active_cus == 1` and both phases are active, `total_ctas == 2` so neither starves)
///   - When `active_cus >= 2`, `total_ctas <= active_cus` and idle CTAs from a capped
///     phase are redistributed to the other phase up to its work ceiling
///   - `kv_split_tokens` is always aligned to `WAVE_SIZE` (32 tokens)
pub fn planPodAttention(
    prefill_rows: u32,
    decode_seqs: u32,
    active_cus: u32,
    block_size: u32,
    max_ctx_len: u32,
) PodAttentionPlan {
    const eff_bs: u32 = if (block_size == 0) WAVE_SIZE else block_size;
    if (active_cus == 0 or (prefill_rows == 0 and decode_seqs == 0)) {
        return .{
            .prefill_ctas = 0,
            .decode_ctas = 0,
            .total_ctas = 0,
            .active_cus = active_cus,
            .decode_kv_splits = 0,
            .kv_split_tokens = 0,
            .prefill_block_size = eff_bs,
            .is_mixed = false,
        };
    }

    const prefill_max_ctas: u64 = if (prefill_rows == 0)
        0
    else
        (@as(u64, prefill_rows) + @as(u64, eff_bs) - 1) / @as(u64, eff_bs);
    const max_wave_tiles: u64 = if (max_ctx_len == 0)
        0
    else
        (@as(u64, max_ctx_len) + @as(u64, WAVE_SIZE) - 1) / @as(u64, WAVE_SIZE);
    const decode_max_ctas: u64 = if (decode_seqs == 0)
        0
    else if (max_wave_tiles == 0)
        @as(u64, decode_seqs)
    else
        @as(u64, decode_seqs) *| max_wave_tiles;

    var dec_ctas: u64 = 0;
    var pf_ctas: u64 = 0;

    if (prefill_rows == 0) {
        dec_ctas = @min(@as(u64, active_cus), decode_max_ctas);
    } else if (decode_seqs == 0) {
        pf_ctas = @min(@as(u64, active_cus), prefill_max_ctas);
    } else if (active_cus == 1) {
        // Single-CU mixed step: emit 1 CTA per phase in the fused grid so neither starves.
        dec_ctas = 1;
        pf_ctas = 1;
    } else {
        // Weight decode higher at long context (>= 128K) so decode ITL does not stretch.
        const ctx_weight: u128 = if (max_ctx_len >= 131_072) 2 else 1;
        const decode_weight: u128 = @as(u128, decode_seqs) * ctx_weight;
        const prefill_weight: u128 = @max(@as(u128, 1), @as(u128, prefill_max_ctas));
        const total_weight: u128 = decode_weight + prefill_weight;
        const raw_dec: u128 = (@as(u128, active_cus) * decode_weight + (total_weight / 2)) / total_weight;
        const max_dec_for_mix: u64 = @as(u64, active_cus - 1);
        dec_ctas = @intCast(@min(@max(raw_dec, @as(u128, 1)), @as(u128, max_dec_for_mix)));
        pf_ctas = @as(u64, active_cus) - dec_ctas;

        // Rebalance excess CTAs if one phase has fewer work units than its initial share.
        if (pf_ctas > prefill_max_ctas) {
            const excess = pf_ctas - prefill_max_ctas;
            pf_ctas = prefill_max_ctas;
            dec_ctas = @min(decode_max_ctas, dec_ctas + excess);
        }
        if (dec_ctas > decode_max_ctas) {
            const excess = dec_ctas - decode_max_ctas;
            dec_ctas = decode_max_ctas;
            pf_ctas = @min(prefill_max_ctas, pf_ctas + excess);
        }
    }

    const decode_ctas: u32 = @intCast(dec_ctas);
    const prefill_ctas: u32 = @intCast(pf_ctas);
    const total_ctas: u32 = @intCast(dec_ctas + pf_ctas);

    var decode_kv_splits: u32 = 0;
    var kv_split_tokens: u32 = 0;
    if (decode_ctas > 0) {
        if (max_ctx_len == 0) {
            decode_kv_splits = 1;
            kv_split_tokens = 0;
        } else {
            const per_seq_budget: u64 = @max(@as(u64, 1), @as(u64, decode_ctas) / @as(u64, decode_seqs));
            const splits_u64: u64 = @min(per_seq_budget, max_wave_tiles);
            decode_kv_splits = @intCast(@max(@as(u64, 1), splits_u64));
            const tiles_per_split: u64 = (max_wave_tiles + decode_kv_splits - 1) / decode_kv_splits;
            const max_aligned_u32: u64 = @as(u64, std.math.maxInt(u32) & ~(@as(u32, WAVE_SIZE - 1)));
            kv_split_tokens = @intCast(@min(tiles_per_split * @as(u64, WAVE_SIZE), max_aligned_u32));
        }
    }

    return .{
        .prefill_ctas = prefill_ctas,
        .decode_ctas = decode_ctas,
        .total_ctas = total_ctas,
        .active_cus = active_cus,
        .decode_kv_splits = decode_kv_splits,
        .kv_split_tokens = kv_split_tokens,
        .prefill_block_size = eff_bs,
        .is_mixed = prefill_ctas > 0 and decode_ctas > 0,
    };
}

test "selectLeanAttnAuto picks Stream-K for long/ragged decode without env knobs" {
    const v620 = arch_spec.specFor(.gfx1030);
    const g1 = arch_spec.specFor(.gfx1011);
    const xtx = arch_spec.specFor(.gfx1100);
    const sh = AttnShape.mla576(8, 64);

    // Tiny short uniform batch stays off Stream-K.
    const short_u = [_]u32{ 128, 128 };
    try std.testing.expect(!selectLeanAttnAuto(v620, v620.default_cus, sh, &short_u, .fp16));
    // All-empty batch stays off Stream-K.
    const empty_b = [_]u32{ 0, 0 };
    try std.testing.expect(!selectLeanAttnAuto(v620, v620.default_cus, sh, &empty_b, .fp16));
    // Ragged long-context batch activates Stream-K across RDNA1/2/3.
    const ragged = [_]u32{ 64, 65536, 262144 };
    try std.testing.expect(selectLeanAttnAuto(g1, g1.default_cus, sh, &ragged, .int8_per32));
    try std.testing.expect(selectLeanAttnAuto(v620, v620.default_cus, sh, &ragged, .int8_per32));
    try std.testing.expect(selectLeanAttnAuto(xtx, xtx.default_cus, sh, &ragged, .fp16));
    // Uniform 64K long-context decode activates Stream-K.
    const long_u = [_]u32{65536};
    try std.testing.expect(selectLeanAttnAuto(v620, v620.default_cus, sh, &long_u, .fp16));
}

test "exact tile coverage, zero gaps/duplicates, and bounded scratch across gfx1011/gfx1030/gfx1100/Metal" {
    const ragged = [_]u32{ 0, 1, 31, 32, 65536, 131072, 200000, 262144 };
    const shapes = [_]AttnShape{
        AttnShape.gqa128(4, 2, 64),
        AttnShape.gqa256(4, 1, 64),
        AttnShape.mla576(4, 64),
    };
    const arches = [_]arch_spec.ArchId{ .gfx1011, .gfx1030, .gfx1100 };

    for (arches) |aid| {
        const sp = arch_spec.specFor(aid);
        for (shapes) |sh| {
            for ([_]KvDtype{ .fp16, .int8_per32 }) |dt| {
                const max_ctas = maxPersistentCtasForArch(sp, sp.default_cus, sh, dt);
                try std.testing.expect(max_ctas > 0);
                _ = try verifyExactTileCoverage(std.testing.allocator, max_ctas, sh, &ragged);
            }
        }
    }

    const m4pro = metal_arch.MetalCapabilities{ .gpu_cores = 20 };
    const m5ultra = metal_arch.MetalCapabilities{ .gpu_cores = 64, .family = .apple10, .has_metal4 = true, .has_tensor_ops = true, .has_nax = true };
    for ([_]metal_arch.MetalCapabilities{ m4pro, m5ultra }) |caps| {
        for (shapes) |sh| {
            const max_ctas = maxPersistentCtasForMetal(caps, sh);
            try std.testing.expect(max_ctas > 0);
            _ = try verifyExactTileCoverage(std.testing.allocator, max_ctas, sh, &ragged);
        }
    }

    // Extreme single-output split (all CTAs hit one 262K sequence) and tiny batch (more CTAs than tiles).
    const single_262k = [_]u32{262144};
    const p_split = try verifyExactTileCoverage(std.testing.allocator, 144, AttnShape.mla576(1, 64), &single_262k);
    try std.testing.expectEqual(@as(u32, 1), p_split.split_outputs);
    try std.testing.expectEqual(@as(u32, 144), p_split.partial_slots_used);

    const tiny = [_]u32{ 1, 2 };
    const p_tiny = try verifyExactTileCoverage(std.testing.allocator, 192, AttnShape.gqa128(2, 1, 64), &tiny);
    try std.testing.expectEqual(@as(u32, 4), p_tiny.active_ctas);
    try std.testing.expectEqual(@as(u32, 0), p_tiny.partial_slots_used);
}

test "Stream-K balances extreme ragged 64K-262K batch strictly better than classic fixed split" {
    const ragged = [_]u32{ 64, 128, 65536, 262144 };
    const sh = AttnShape.mla576(8, 64);
    const sp = arch_spec.specFor(.gfx1030);
    const max_ctas = maxPersistentCtasForArch(sp, sp.default_cus, sh, .int8_per32);

    const plan = try verifyExactTileCoverage(std.testing.allocator, max_ctas, sh, &ragged);
    const classic_max = classicFixedSplitMaxTilesPerCta(max_ctas, sh, &ragged, 4);
    try std.testing.expect(plan.max_tiles_per_cta < classic_max);
    try std.testing.expect(plan.max_tiles_per_cta - plan.min_tiles_per_cta <= 1);
}

test "associative online-softmax merge parity vs FP64 reference including extreme logits and -inf masks" {
    const inf_neg = -std.math.inf(f64);
    const dim: usize = 8;

    // 1. Extreme logit range (+1000 vs -1000) and interleaved -inf masks across 3 uneven splits.
    const scores = [_]f64{
        inf_neg, -1000.0, 999.5,   -500.0,
        1000.0,  inf_neg, 998.0,   1000.25,
        -1000.0, 999.0,   inf_neg, inf_neg,
    };
    var vals: [scores.len * dim]f64 = undefined;
    for (0..scores.len) |t| {
        for (0..dim) |d| {
            vals[t * dim + d] = @sin(@as(f64, @floatFromInt(t * 11 + d * 3)) * 0.27);
        }
    }

    var full_o: [dim]f64 = undefined;
    const full_p = computeOnlineSoftmaxPartialF64(&scores, &vals, dim, &full_o);
    var ref_out: [dim]f64 = undefined;
    mergeSoftmaxPartialsF64(&.{full_p}, &ref_out);

    var o0: [dim]f64 = undefined;
    var o1: [dim]f64 = undefined;
    var o2: [dim]f64 = undefined;
    const p0 = computeOnlineSoftmaxPartialF64(scores[0..4], vals[0 .. 4 * dim], dim, &o0);
    const p1 = computeOnlineSoftmaxPartialF64(scores[4..8], vals[4 * dim .. 8 * dim], dim, &o1);
    const p2 = computeOnlineSoftmaxPartialF64(scores[8..12], vals[8 * dim .. 12 * dim], dim, &o2);

    var merged: [dim]f64 = undefined;
    mergeSoftmaxPartialsF64(&.{ p0, p1, p2 }, &merged);
    for (ref_out, merged) |r, m| {
        try std.testing.expect(@abs(r - m) < 1e-14);
    }

    // Associativity / commutativity under reversed split order.
    var merged_rev: [dim]f64 = undefined;
    mergeSoftmaxPartialsF64(&.{ p2, p0, p1 }, &merged_rev);
    for (ref_out, merged_rev) |r, m| {
        try std.testing.expect(@abs(r - m) < 1e-14);
    }

    // 2. All -inf masked sequence produces exact zeros (no NaN).
    const all_inf = [_]f64{ inf_neg, inf_neg, inf_neg, inf_neg };
    var o_inf: [dim]f64 = undefined;
    const p_inf = computeOnlineSoftmaxPartialF64(&all_inf, vals[0 .. 4 * dim], dim, &o_inf);
    var out_inf: [dim]f64 = undefined;
    mergeSoftmaxPartialsF64(&.{ p_inf, p_inf }, &out_inf);
    for (out_inf) |v| {
        try std.testing.expect(!std.math.isNan(v));
        try std.testing.expectEqual(@as(f64, 0.0), v);
    }
}

test "maybePlanLeanAttnDecode dispatch hook and exact schedule parity vs unsplit FP64 attention" {
    const allocator = std.testing.allocator;
    const sp = arch_spec.specFor(.gfx1030);
    const sh = AttnShape.gqa128(4, 2, 16);

    var out_descs: [16]LeanAttnOutDesc = undefined;
    var cta_descs: [256]LeanAttnCtaDesc = undefined;

    // Short uniform batch declines Stream-K cleanly (returns null).
    const short_u = [_]u32{ 32, 32, 32, 32 };
    try std.testing.expect((try maybePlanLeanAttnDecode(sp, sp.default_cus, sh, &short_u, .fp16, &out_descs, &cta_descs)) == null);

    // Ragged multi-batch triggers Stream-K and builds valid 160B args.
    const ragged_big = [_]u32{ 64, 2048, 8192, 32768 };
    const disp_opt = try maybePlanLeanAttnDecode(sp, sp.default_cus, sh, &ragged_big, .int8_per32, &out_descs, &cta_descs);
    try std.testing.expect(disp_opt != null);
    const disp = disp_opt.?;
    try std.testing.expectEqualStrings("hix2_lean_attn_gqa128_i8", disp.kernel_symbol);
    const args = disp.buildArgs(.{
        .q_va = 0x1000,
        .k_va = 0x2000,
        .v_va = 0x3000,
        .out_va = 0x4000,
        .out_desc_va = 0x5000,
        .cta_desc_va = 0x6000,
        .partial_va = 0x7000,
        .arrive_va = 0x8000,
        .kv_seq_stride = 1024,
        .kv_head_stride = 512,
        .kv_tok_stride = 128,
        .q_stride_elems = 128,
        .out_stride_elems = 128,
    });
    try std.testing.expectEqual(disp.plan.active_ctas, args.active_ctas);
    try std.testing.expectEqual(disp.plan.num_outputs, args.num_outputs);

    // End-to-end host schedule execution parity vs naive unsplit FP64 attention
    // across empty slot (0), short slot (5), and multi-CTA split slot (260).
    const test_sh = sh;
    const seqs = [_]u32{ 0, 5, 260, 33 };
    const max_ctas: u32 = 16;
    const max_seq: u32 = 260;
    const n_out: usize = seqs.len * test_sh.n_q_heads;
    const plan = try buildSchedule(max_ctas, test_sh, &seqs, out_descs[0..n_out], cta_descs[0..max_ctas]);

    const dk: usize = test_sh.head_dim_qk;
    const dv: usize = test_sh.head_dim_v;
    const kv_total: usize = seqs.len * test_sh.n_kv_heads * max_seq * dk;
    const q = try allocator.alloc(f64, n_out * dk);
    defer allocator.free(q);
    const k = try allocator.alloc(f64, kv_total);
    defer allocator.free(k);
    const v = try allocator.alloc(f64, kv_total);
    defer allocator.free(v);
    for (q, 0..) |*x, i| x.* = @sin(@as(f64, @floatFromInt(i + 1)) * 0.13);
    for (k, 0..) |*x, i| x.* = @cos(@as(f64, @floatFromInt(i + 3)) * 0.07);
    for (v, 0..) |*x, i| x.* = @sin(@as(f64, @floatFromInt(i + 5)) * 0.19);

    const got = try allocator.alloc(f64, n_out * dv);
    defer allocator.free(got);
    @memset(got, -999.0);
    try evalScheduledStreamKF64(allocator, plan, out_descs[0..n_out], cta_descs[0..max_ctas], test_sh.tile_k, test_sh.head_dim_qk, test_sh.head_dim_v, test_sh.n_kv_heads, max_seq, q, k, v, got);

    // Compare every output row against naive unsplit FP64 softmax reference.
    const kv_h_stride: usize = max_seq * dk;
    const kv_s_stride: usize = test_sh.n_kv_heads * kv_h_stride;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dk)));
    const scores_ref = try allocator.alloc(f64, max_seq);
    defer allocator.free(scores_ref);
    const ref_o = try allocator.alloc(f64, dv);
    defer allocator.free(ref_o);
    const ref_norm = try allocator.alloc(f64, dv);
    defer allocator.free(ref_norm);

    for (0..n_out) |oi| {
        const od = out_descs[oi];
        if (od.seq_len == 0) {
            for (got[oi * dv .. (oi + 1) * dv]) |gv| try std.testing.expectEqual(@as(f64, 0.0), gv);
            continue;
        }
        const base = @as(usize, od.batch_idx) * kv_s_stride + @as(usize, od.kv_head_idx) * kv_h_stride;
        for (0..od.seq_len) |t| {
            var dot: f64 = 0.0;
            for (0..dk) |d| dot += q[oi * dk + d] * k[base + t * dk + d];
            scores_ref[t] = dot * scale;
        }
        const p = computeOnlineSoftmaxPartialF64(scores_ref[0..od.seq_len], v[base .. base + @as(usize, od.seq_len) * dv], dv, ref_o);
        mergeSoftmaxPartialsF64(&.{p}, ref_norm);
        for (ref_norm, got[oi * dv .. (oi + 1) * dv]) |rv, gv| {
            try std.testing.expect(@abs(rv - gv) < 1e-12);
        }
    }

    // FP32 streaming executor matches unsplit reference and multi-CTA split-KV.
    const q32 = try allocator.alloc(f32, q.len);
    defer allocator.free(q32);
    const k32 = try allocator.alloc(f32, k.len);
    defer allocator.free(k32);
    const v32 = try allocator.alloc(f32, v.len);
    defer allocator.free(v32);
    const got32_split = try allocator.alloc(f32, n_out * dv);
    defer allocator.free(got32_split);
    const got32_one = try allocator.alloc(f32, n_out * dv);
    defer allocator.free(got32_one);
    for (q, q32) |a, *b| b.* = @floatCast(a);
    for (k, k32) |a, *b| b.* = @floatCast(a);
    for (v, v32) |a, *b| b.* = @floatCast(a);

    try evalScheduledStreamKF32(allocator, plan, out_descs[0..n_out], cta_descs[0..max_ctas], test_sh.tile_k, test_sh.head_dim_qk, test_sh.head_dim_v, test_sh.n_kv_heads, max_seq, q32, k32, v32, got32_split);

    // Regression: max_ctas == 1 (max_partial_slots == 0) must succeed for both F64 and F32 executors.
    const plan_one = try buildSchedule(1, test_sh, &seqs, out_descs[0..n_out], cta_descs[0..1]);
    try std.testing.expectEqual(@as(u32, 0), plan_one.max_partial_slots);
    try evalScheduledStreamKF64(allocator, plan_one, out_descs[0..n_out], cta_descs[0..1], test_sh.tile_k, test_sh.head_dim_qk, test_sh.head_dim_v, test_sh.n_kv_heads, max_seq, q, k, v, got);
    try evalScheduledStreamKF32(allocator, plan_one, out_descs[0..n_out], cta_descs[0..1], test_sh.tile_k, test_sh.head_dim_qk, test_sh.head_dim_v, test_sh.n_kv_heads, max_seq, q32, k32, v32, got32_one);
    for (got32_one, got32_split) |u, s| {
        try std.testing.expect(@abs(u - s) < 1e-5);
    }
}

test "active_cu_count SET_CU_MASK scheduling balances 64K-262K+ ragged batches without widening" {
    const allocator = std.testing.allocator;
    const ragged = [_]u32{ 0, 1, 31, 65536, 131072, 200000, 262144 };
    const sh = AttnShape.mla576(4, 64);
    const cases = [_]struct { aid: arch_spec.ArchId, active_cus: u32 }{
        .{ .aid = .gfx1011, .active_cus = 18 },
        .{ .aid = .gfx1030, .active_cus = 24 },
        .{ .aid = .gfx1100, .active_cus = 48 },
    };

    for (cases) |tc| {
        const sp = arch_spec.specFor(tc.aid);
        const full_ctas = maxPersistentCtasForArch(sp, sp.default_cus, sh, .int8_per32);
        const masked_ctas = maxPersistentCtasForActiveCus(sp, tc.active_cus, sh, .int8_per32);
        try std.testing.expect(masked_ctas < full_ctas);
        try std.testing.expect(masked_ctas > 0);

        const out_descs = try allocator.alloc(LeanAttnOutDesc, ragged.len * sh.n_q_heads);
        defer allocator.free(out_descs);
        const cta_descs = try allocator.alloc(LeanAttnCtaDesc, masked_ctas);
        defer allocator.free(cta_descs);

        const plan = try buildScheduleForActiveCus(sp, sp.default_cus, tc.active_cus, sh, .int8_per32, &ragged, out_descs, cta_descs);
        try std.testing.expectEqual(masked_ctas, plan.fixed_grid_ctas);
        try std.testing.expect(plan.max_tiles_per_cta - plan.min_tiles_per_cta <= 1);
        const stats = computeLoadStats(plan, out_descs, cta_descs, sh.tile_k);
        try std.testing.expectEqual(plan.active_ctas, stats.active_ctas);
        try std.testing.expect(stats.total_tokens > 0);
        try std.testing.expect(stats.imbalance_ratio < 1.05);

        const disp_opt = try maybePlanLeanAttnDecodeForActiveCus(sp, sp.default_cus, tc.active_cus, sh, &ragged, .int8_per32, out_descs, cta_descs);
        try std.testing.expect(disp_opt != null);
        try std.testing.expectEqual(masked_ctas, disp_opt.?.plan.fixed_grid_ctas);

        // Zero active CUs returns explicit error instead of widening to full_cu_count.
        try std.testing.expectError(
            error.NoActiveCus,
            buildScheduleForActiveCus(sp, sp.default_cus, 0, sh, .int8_per32, &ragged, out_descs, cta_descs),
        );
        try std.testing.expect(
            (try maybePlanLeanAttnDecodeForActiveCus(sp, sp.default_cus, 0, sh, &ragged, .int8_per32, out_descs, cta_descs)) == null,
        );
    }
}

fn syntheticScoreAt(pos: u32, seq_len: u32, seed: u32) f32 {
    // Smooth bounded scores with extreme outlier spikes at start, middle, split boundaries, and tail.
    const base = @sin(@as(f32, @floatFromInt(pos +% seed *% 17)) * 0.0137) * 3.0 +
        @cos(@as(f32, @floatFromInt(pos *% 3 +% seed)) * 0.0041) * 1.5;
    if (pos == 0) return -80.0;
    if (pos == seq_len / 2) return 42.5;
    if (pos == seq_len - 1) return 42.25;
    if (pos % 16384 == 63) return -std.math.inf(f32);
    if (pos % 32768 == 1024) return 41.75;
    return base;
}

fn syntheticValueElem(pos: u32, d: usize, seed: u32) f32 {
    const x: u32 = pos *% 2654435761 +% @as(u32, @intCast(d)) *% 40503 +% seed;
    return (@as(f32, @floatFromInt(x & 1023)) / 512.0) - 1.0;
}

test "associative f32 online-softmax Stream-K parity across 64K-262K+ with outliers and varying splits" {
    const allocator = std.testing.allocator;
    const dv: usize = 16;
    const tile_k: u32 = 64;
    const sh = AttnShape.gqa128(1, 1, tile_k);
    const seq_lengths = [_]u32{ 65536, 131072, 200000, 262144 };
    const split_grids = [_]u32{ 1, 2, 7, 18, 24, 36, 48, 72, 96, 144, 192 };
    const log2e_f32: f32 = std.math.log2e;
    const log2e_f64: f64 = std.math.log2e;

    for (seq_lengths, 0..) |sl, s_idx| {
        const seed: u32 = @intCast(s_idx + 1);
        // Full-sequence unsplit reference in both FP64 and FP32.
        var ref64_o: [dv]f64 = @splat(0.0);
        var ref64_m: f64 = -std.math.inf(f64);
        var ref64_l: f64 = 0.0;
        var ref32_o: [dv]f32 = @splat(0.0);
        var ref32_m: f32 = -std.math.inf(f32);
        var ref32_l: f32 = 0.0;
        var v_row: [dv]f32 = undefined;

        var pos: u32 = 0;
        while (pos < sl) : (pos += 1) {
            const sc32 = syntheticScoreAt(pos, sl, seed);
            for (0..dv) |d| v_row[d] = syntheticValueElem(pos, d, seed);
            updateOnlineSoftmaxF32(sc32 * log2e_f32, &v_row, &ref32_m, &ref32_l, &ref32_o);

            const sc64 = @as(f64, sc32) * log2e_f64;
            if (sc64 > -std.math.inf(f64)) {
                if (sc64 > ref64_m) {
                    const alpha: f64 = if (ref64_m > -std.math.inf(f64)) std.math.exp2(ref64_m - sc64) else 0.0;
                    ref64_m = sc64;
                    ref64_l = ref64_l * alpha + 1.0;
                    for (0..dv) |d| ref64_o[d] = ref64_o[d] * alpha + @as(f64, v_row[d]);
                } else {
                    const p: f64 = std.math.exp2(sc64 - ref64_m);
                    ref64_l += p;
                    for (0..dv) |d| ref64_o[d] += p * @as(f64, v_row[d]);
                }
            }
        }
        var ref32_out: [dv]f32 = undefined;
        var ref64_out: [dv]f64 = undefined;
        mergeSoftmaxPartialsF32(&.{.{ .m_log2 = ref32_m, .l_sum = ref32_l, .o_unnorm = &ref32_o }}, &ref32_out);
        mergeSoftmaxPartialsF64(&.{.{ .m_log2 = ref64_m, .l_sum = ref64_l, .o_unnorm = &ref64_o }}, &ref64_out);

        for (split_grids) |max_ctas| {
            var out_descs: [1]LeanAttnOutDesc = undefined;
            const cta_descs = try allocator.alloc(LeanAttnCtaDesc, max_ctas);
            defer allocator.free(cta_descs);
            const plan = try buildSchedule(max_ctas, sh, &.{sl}, &out_descs, cta_descs);
            try std.testing.expect(plan.max_tiles_per_cta - plan.min_tiles_per_cta <= 1);

            const partials = try allocator.alloc(SoftmaxPartialF32, plan.active_ctas);
            defer allocator.free(partials);
            const p_vecs = try allocator.alloc(f32, @as(usize, plan.active_ctas) * dv);
            defer allocator.free(p_vecs);

            for (0..plan.active_ctas) |ci| {
                const cd = cta_descs[ci];
                const p_begin = cd.first_kv_start * tile_k;
                const p_end = @min(cd.last_kv_end * tile_k, sl);
                const po = p_vecs[ci * dv .. (ci + 1) * dv];
                @memset(po, 0.0);
                var pm: f32 = -std.math.inf(f32);
                var pl: f32 = 0.0;
                var p: u32 = p_begin;
                while (p < p_end) : (p += 1) {
                    const sc32 = syntheticScoreAt(p, sl, seed);
                    for (0..dv) |d| v_row[d] = syntheticValueElem(p, d, seed);
                    updateOnlineSoftmaxF32(sc32 * log2e_f32, &v_row, &pm, &pl, po);
                }
                partials[ci] = .{ .m_log2 = pm, .l_sum = pl, .o_unnorm = po };
            }

            var got_fwd: [dv]f32 = undefined;
            mergeSoftmaxPartialsF32(partials, &got_fwd);

            // Reverse order verifies commutativity/associativity under arbitrary atomic arrival order.
            const partials_rev = try allocator.alloc(SoftmaxPartialF32, plan.active_ctas);
            defer allocator.free(partials_rev);
            for (0..plan.active_ctas) |ci| partials_rev[ci] = partials[plan.active_ctas - 1 - ci];
            var got_rev: [dv]f32 = undefined;
            mergeSoftmaxPartialsF32(partials_rev, &got_rev);

            for (0..dv) |d| {
                try std.testing.expect(@abs(got_fwd[d] - ref32_out[d]) < 1e-5);
                try std.testing.expect(@abs(@as(f64, got_fwd[d]) - ref64_out[d]) < 1e-5);
                try std.testing.expect(@abs(got_rev[d] - got_fwd[d]) < 1e-6);
            }
        }
    }
}

test "PodAttentionPlan partitions gfx1011/gfx1030/gfx1100 and SET_CU_MASK budgets without starvation" {
    const arches = [_]arch_spec.ArchId{ .gfx1011, .gfx1030, .gfx1100 };
    const ctx_lens = [_]u32{ 65_536, 131_072, 200_000, 262_144 };
    const dec_batches = [_]u32{ 1, 2, 4, 8, 16 };
    const pf_rows_list = [_]u32{ 64, 512, 2048, 4096 };
    const block_sizes = [_]u32{ 32, 64 };

    for (arches) |id| {
        const sp = arch_spec.specFor(id);
        const cu_budgets = [_]u32{
            sp.default_cus,
            @max(@as(u32, 2), (sp.default_cus * 3) / 4),
            @max(@as(u32, 2), sp.default_cus / 2),
            @max(@as(u32, 2), sp.default_cus / 4),
        };
        for (cu_budgets) |active_cus| {
            for (ctx_lens) |ctx_len| {
                for (dec_batches) |n_dec| {
                    for (pf_rows_list) |pf_rows| {
                        for (block_sizes) |bs| {
                            const p = planPodAttention(pf_rows, n_dec, active_cus, bs, ctx_len);
                            try std.testing.expect(p.validate());
                            try std.testing.expect(p.is_mixed);
                            try std.testing.expectEqual(active_cus, p.active_cus);
                            try std.testing.expectEqual(p.total_ctas, p.prefill_ctas + p.decode_ctas);
                            try std.testing.expect(p.total_ctas <= active_cus);
                            try std.testing.expect(p.decode_ctas >= 1);
                            try std.testing.expect(p.prefill_ctas >= 1);
                            try std.testing.expect(p.decode_kv_splits >= 1);
                            try std.testing.expectEqual(@as(u32, 0), p.kv_split_tokens % WAVE_SIZE);
                            try std.testing.expect(
                                @as(u64, p.decode_kv_splits) * @as(u64, p.kv_split_tokens) >= @as(u64, ctx_len),
                            );

                            // Exhaustive role-mapping check: exact counts, contiguous ranges, idle past total.
                            var dec_seen: u32 = 0;
                            var pf_seen: u32 = 0;
                            var cta_id: u32 = 0;
                            while (cta_id < p.total_ctas) : (cta_id += 1) {
                                switch (classifyPodCta(p, cta_id)) {
                                    .decode => {
                                        try std.testing.expect(cta_id < p.decode_ctas);
                                        dec_seen += 1;
                                    },
                                    .prefill => {
                                        try std.testing.expect(cta_id >= p.decode_ctas);
                                        pf_seen += 1;
                                    },
                                    .idle => return error.TestUnexpectedResult,
                                }
                            }
                            try std.testing.expectEqual(p.decode_ctas, dec_seen);
                            try std.testing.expectEqual(p.prefill_ctas, pf_seen);
                            try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(p, p.total_ctas));
                            try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(p, p.total_ctas + 17));
                        }
                    }
                }
            }
        }
    }

    // Long context (>= 128K) must allocate strictly more decode CTAs than shorter context
    // when prefill work exceeds active_cus (not masked by the prefill work ceiling).
    const short_ctx = planPodAttention(4096, 4, 72, 32, 65_536);
    const long_ctx = planPodAttention(4096, 4, 72, 32, 131_072);
    try std.testing.expect(long_ctx.decode_ctas > short_ctx.decode_ctas);
    try std.testing.expectEqual(@as(u32, 72), short_ctx.total_ctas);
    try std.testing.expectEqual(@as(u32, 72), long_ctx.total_ctas);

    // Higher decode concurrency shifts budget toward decode without starving prefill.
    const low_c = planPodAttention(4096, 2, 96, 32, 65_536);
    const high_c = planPodAttention(4096, 16, 96, 32, 65_536);
    try std.testing.expect(high_c.decode_ctas > low_c.decode_ctas);
    try std.testing.expect(high_c.prefill_ctas >= 1);
}

test "PodAttentionPlan edge cases: empty phases, active_cus=0/1, single CTA, block_size=0, overflow" {
    // Both phases empty.
    const empty = planPodAttention(0, 0, 72, 64, 65_536);
    try std.testing.expect(empty.validate());
    try std.testing.expectEqual(@as(u32, 0), empty.total_ctas);
    try std.testing.expect(!empty.is_mixed);
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(empty, 0));

    // active_cus == 0 always produces an empty grid.
    const no_cu = planPodAttention(512, 4, 0, 64, 65_536);
    try std.testing.expect(no_cu.validate());
    try std.testing.expectEqual(@as(u32, 0), no_cu.total_ctas);
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(no_cu, 0));

    // Prefill-only: zero decode CTAs, capped to real work blocks.
    const pf_only = planPodAttention(200, 0, 72, 64, 65_536);
    try std.testing.expect(pf_only.validate());
    try std.testing.expect(!pf_only.is_mixed);
    try std.testing.expectEqual(@as(u32, 0), pf_only.decode_ctas);
    try std.testing.expectEqual(@as(u32, 4), pf_only.prefill_ctas); // ceil(200 / 64)
    try std.testing.expectEqual(@as(u32, 4), pf_only.total_ctas);
    try std.testing.expectEqual(@as(u32, 0), pf_only.decode_kv_splits);
    try std.testing.expectEqual(PodCtaRole.prefill, classifyPodCta(pf_only, 0));
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(pf_only, 4));

    // Decode-only at long context fills all active CUs with Wave32-aligned splits.
    const dec_only = planPodAttention(0, 2, 36, 64, 65_536);
    try std.testing.expect(dec_only.validate());
    try std.testing.expect(!dec_only.is_mixed);
    try std.testing.expectEqual(@as(u32, 36), dec_only.decode_ctas);
    try std.testing.expectEqual(@as(u32, 0), dec_only.prefill_ctas);
    try std.testing.expectEqual(@as(u32, 36), dec_only.total_ctas);
    try std.testing.expectEqual(@as(u32, 18), dec_only.decode_kv_splits);
    try std.testing.expectEqual(@as(u32, 0), dec_only.kv_split_tokens % WAVE_SIZE);
    try std.testing.expectEqual(PodCtaRole.decode, classifyPodCta(dec_only, 35));
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(dec_only, 36));

    // Single CTA decode-only and prefill-only (active_cus == 1).
    const single_dec = planPodAttention(0, 1, 1, 64, 65_536);
    try std.testing.expect(single_dec.validate());
    try std.testing.expectEqual(@as(u32, 1), single_dec.total_ctas);
    try std.testing.expectEqual(@as(u32, 1), single_dec.decode_ctas);
    try std.testing.expectEqual(@as(u32, 1), single_dec.decode_kv_splits);
    try std.testing.expectEqual(PodCtaRole.decode, classifyPodCta(single_dec, 0));
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(single_dec, 1));

    const single_pf = planPodAttention(512, 0, 1, 64, 65_536);
    try std.testing.expect(single_pf.validate());
    try std.testing.expectEqual(@as(u32, 1), single_pf.total_ctas);
    try std.testing.expectEqual(@as(u32, 1), single_pf.prefill_ctas);
    try std.testing.expectEqual(PodCtaRole.prefill, classifyPodCta(single_pf, 0));
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(single_pf, 1));

    // Single-CU mixed step guarantees zero starvation (1 CTA per phase).
    const single_cu_mix = planPodAttention(512, 4, 1, 64, 65_536);
    try std.testing.expect(single_cu_mix.validate());
    try std.testing.expect(single_cu_mix.is_mixed);
    try std.testing.expectEqual(@as(u32, 1), single_cu_mix.decode_ctas);
    try std.testing.expectEqual(@as(u32, 1), single_cu_mix.prefill_ctas);
    try std.testing.expectEqual(@as(u32, 2), single_cu_mix.total_ctas);
    try std.testing.expectEqual(@as(u32, 1), single_cu_mix.decode_kv_splits);
    try std.testing.expectEqual(PodCtaRole.decode, classifyPodCta(single_cu_mix, 0));
    try std.testing.expectEqual(PodCtaRole.prefill, classifyPodCta(single_cu_mix, 1));
    try std.testing.expectEqual(PodCtaRole.idle, classifyPodCta(single_cu_mix, 2));

    // Tiny mixed work does not spawn empty CTAs beyond real work units.
    const tiny_mix = planPodAttention(32, 1, 72, 64, 16);
    try std.testing.expect(tiny_mix.validate());
    try std.testing.expect(tiny_mix.is_mixed);
    try std.testing.expectEqual(@as(u32, 1), tiny_mix.decode_ctas);
    try std.testing.expectEqual(@as(u32, 1), tiny_mix.prefill_ctas);
    try std.testing.expectEqual(@as(u32, 2), tiny_mix.total_ctas);
    try std.testing.expectEqual(@as(u32, 1), tiny_mix.decode_kv_splits);
    try std.testing.expectEqual(WAVE_SIZE, tiny_mix.kv_split_tokens);

    // block_size == 0 defaults to WAVE_SIZE; max_ctx_len == 0 yields kv_split_tokens == 0.
    const zero_bs_ctx = planPodAttention(64, 2, 72, 0, 0);
    try std.testing.expect(zero_bs_ctx.validate());
    try std.testing.expectEqual(WAVE_SIZE, zero_bs_ctx.prefill_block_size);
    try std.testing.expectEqual(@as(u32, 2), zero_bs_ctx.prefill_ctas);
    try std.testing.expectEqual(@as(u32, 2), zero_bs_ctx.decode_ctas);
    try std.testing.expectEqual(@as(u32, 4), zero_bs_ctx.total_ctas);
    try std.testing.expectEqual(@as(u32, 1), zero_bs_ctx.decode_kv_splits);
    try std.testing.expectEqual(@as(u32, 0), zero_bs_ctx.kv_split_tokens);

    // Extreme maxInt(u32) inputs never overflow or violate Wave32 alignment.
    const huge = planPodAttention(
        std.math.maxInt(u32),
        std.math.maxInt(u32),
        72,
        std.math.maxInt(u32),
        std.math.maxInt(u32),
    );
    try std.testing.expect(huge.validate());
    try std.testing.expectEqual(@as(u32, 72), huge.total_ctas);
    try std.testing.expectEqual(@as(u32, 0), huge.kv_split_tokens % WAVE_SIZE);

    // Validate rejects corrupted invariants.
    var bad_sum = pf_only;
    bad_sum.total_ctas = 99;
    try std.testing.expect(!bad_sum.validate());

    var bad_align = dec_only;
    bad_align.kv_split_tokens = 33;
    try std.testing.expect(!bad_align.validate());

    var bad_splits = pf_only;
    bad_splits.decode_kv_splits = 1;
    try std.testing.expect(!bad_splits.validate());
}
