//! VGPR, LDS, occupancy, MMA, L1/L2/L3 cache, and Pareto tile/occupancy solver for HIX2-KIR.

const std = @import("std");
const targets = @import("targets.zig");

pub const TargetSpec = targets.TargetSpec;

pub const DEFAULT_FORBID_INSNS = [_][]const u8{
    "\\bs_atomic_",
    "\\bbuffer_wbinvl1\\b",
    "\\bv_movrel",
    "flat_load_|flat_store_",
};

pub const Dtype = enum {
    f16,
    bf16,
    i8,
    i4,
    f32,

    pub fn name(self: Dtype) []const u8 {
        return @tagName(self);
    }

    pub fn elemBytes(self: Dtype) u32 {
        return switch (self) {
            .f16, .bf16 => 2,
            .f32 => 4,
            .i8, .i4 => 1,
        };
    }
};

pub const MmaOp = enum {
    wmma_f16,
    wmma_bf16,
    wmma_i8,
    wmma_i4,
    dot2_f16,
    dot4_i8,

    pub fn name(self: MmaOp) []const u8 {
        return @tagName(self);
    }

    pub fn isWmma(self: MmaOp) bool {
        return switch (self) {
            .wmma_f16, .wmma_bf16, .wmma_i8, .wmma_i4 => true,
            .dot2_f16, .dot4_i8 => false,
        };
    }
};

pub const TileProblem = struct {
    name: []const u8,
    bm: u32,
    bn: u32,
    bk: u32,
    tm: u32,
    tn: u32,
    nbuf: u32 = 2,
    pad: u32 = 0,
    swizzle: bool = true,
    b_rot: u32 = 0,
    srp_override: u32 = 0,
    rast_m: ?u32 = null,
    split_k: bool = false,
    k_tailed: bool = true,
    dtype_a: Dtype = .f16,
    dtype_b: Dtype = .f16,
    dtype_acc: Dtype = .f32,
    dtype_out: Dtype = .f16,
};

pub const QuantScheme = enum {
    none,
    hi2_v4,
    hi2_v5,
    hi2_v6,
    hi2_v7,
    fitq,
    i8,
    i4,
    mxfp4,
    mxfp8,
};

pub const QuantOp = enum {
    dense_gemm,
    hi2_v4,
    hi2_v5,
    hi2_v6,
    hi2_v7,
    fitq,
    hi4,
    mxfp4,
    mxfp8,

    pub fn name(self: QuantOp) []const u8 {
        return @tagName(self);
    }
};

pub fn parseQuantOp(raw: []const u8) ?QuantOp {
    if (std.mem.eql(u8, raw, "dense_gemm")) return .dense_gemm;
    if (std.mem.eql(u8, raw, "hi2_v4")) return .hi2_v4;
    if (std.mem.eql(u8, raw, "hi2_v5")) return .hi2_v5;
    if (std.mem.eql(u8, raw, "hi2_v6")) return .hi2_v6;
    if (std.mem.eql(u8, raw, "hi2_v7")) return .hi2_v7;
    if (std.mem.eql(u8, raw, "fitq")) return .fitq;
    if (std.mem.eql(u8, raw, "hi4")) return .hi4;
    if (std.mem.eql(u8, raw, "mxfp4")) return .mxfp4;
    if (std.mem.eql(u8, raw, "mxfp8")) return .mxfp8;
    return null;
}

pub const QuantDecoderSpec = struct {
    scheme: QuantScheme = .none,
    bits: u32 = 16,
    group_size: u32 = 0,
    hadamard_len: u32 = 0,
    use_sdot4: bool = false,
    use_lut: bool = false,
    /// Uniform HI2 v6 fast-path codec id (0 = mixed/generic, 20 = cid20, 18 = cid18).
    uniform_cid: u32 = 0,

    pub fn extraVgprs(self: QuantDecoderSpec) u32 {
        if (self.scheme == .none) return 0;
        const base: u32 = if (self.bits <= 4) 8 else 4;
        return base +
            (if (self.hadamard_len > 0) @as(u32, 4) else 0) +
            (if (self.use_lut) @as(u32, 2) else 0);
    }
};

pub const EpilogueOpKind = enum {
    store_f16,
    store_f32,
    bias,
    residual,
    gelu_erf,
    gelu_tanh,
    silu,
    scale,
    swiglu,
};

pub const EpilogueOp = struct {
    kind: EpilogueOpKind,
    dtype: Dtype = .f16,
};

pub const EpilogueDAG = struct {
    ops: []const EpilogueOp = &.{.{ .kind = .store_f16, .dtype = .f16 }},

    pub fn extraVgprs(self: EpilogueDAG) u32 {
        var extra: u32 = 0;
        for (self.ops) |op| {
            switch (op.kind) {
                .bias, .residual, .scale, .gelu_erf, .gelu_tanh, .silu, .swiglu => extra += 2,
                .store_f16, .store_f32 => {},
            }
        }
        return extra;
    }
};

pub const CachePolicy = struct {
    rast_m: u32,
    use_slc: bool,
    use_glc: bool,
    use_dlc: bool,
    recommended_split_k: u32,
    working_set_bytes: u64,
    fits_l1: bool,
    fits_l2: bool,
    fits_l3: bool,
};

pub const IsaConstraint = struct {
    kernel_name: []const u8,
    max_vgprs: u32,
    require_insns: []const []const u8,
    forbid_insns: []const []const u8,
    min_waves_per_simd: u32,
    lds_bytes: u32,
};

pub const KernelSchedule = struct {
    problem: TileProblem,
    target: TargetSpec,
    mma_op: MmaOp,
    threads: u32,
    waves: u32,
    mwaves: u32,
    nwaves: u32,
    wm: u32,
    wn: u32,
    srp: u32,
    lds_stride_elems: u32,
    stage_bytes: u32,
    lds_bytes: u32,
    bank_conflict_free: bool,
    vgpr_estimate: u32,
    vgpr_alloc: u32,
    max_vgprs_bound: u32,
    waves_per_simd: u32,
    min_blocks_per_cu: u32,
    max_blocks_per_cu: u32,
    cache_policy: CachePolicy,
    isa_manifest: IsaConstraint,
    quant: QuantDecoderSpec,
    epilogue: EpilogueDAG,
};

pub const Wave32Occupancy = struct {
    vgpr_alloc: u32,
    waves_per_simd: u32,
};

pub fn calcWave32OccupancyFromFile(
    vgprs_per_simd: u32,
    gran: u32,
    max_waves_per_simd: u32,
    vgprs: u32,
) Wave32Occupancy {
    const clamped_vgprs = @max(@as(u32, 1), vgprs);
    const vgpr_alloc = @max(gran, ((clamped_vgprs + gran - 1) / gran) * gran);
    const waves_per_simd = @min(max_waves_per_simd, vgprs_per_simd / vgpr_alloc);
    return .{
        .vgpr_alloc = vgpr_alloc,
        .waves_per_simd = waves_per_simd,
    };
}

pub fn calcWave32Occupancy(target: TargetSpec, vgprs: u32) Wave32Occupancy {
    return calcWave32OccupancyFromFile(
        target.vgprs_per_simd,
        target.vgpr_granule,
        target.max_waves_per_simd,
        vgprs,
    );
}

pub fn calcWave32OccupancyForMcpu(mcpu: []const u8, vgprs: u32) Wave32Occupancy {
    const file = targets.vgprFileSpec(mcpu);
    const lds_spec = targets.ldsCuSpec(mcpu);
    return calcWave32OccupancyFromFile(
        file.vgprs_per_simd,
        file.granule,
        lds_spec.max_waves_per_simd,
        vgprs,
    );
}

pub fn calcLdsOccupancyFromSpec(
    lds_per_cu_bytes: u32,
    lds_alloc_granule: u32,
    simds_per_cu: u32,
    max_waves_per_simd: u32,
    lds_bytes: u32,
    threads_per_wg: u32,
) error{InvalidThreadCount}!u32 {
    if (threads_per_wg == 0) return error.InvalidThreadCount;
    if (lds_bytes == 0) return max_waves_per_simd;
    const gran = @max(@as(u32, 1), lds_alloc_granule);
    const alloc_lds = ((lds_bytes + gran - 1) / gran) * gran;
    const blocks_per_cu = lds_per_cu_bytes / alloc_lds;
    if (blocks_per_cu == 0) return 0;
    const waves_per_wg = (threads_per_wg + 31) / 32;
    const waves_per_simd = (blocks_per_cu * waves_per_wg + simds_per_cu - 1) / simds_per_cu;
    return @min(max_waves_per_simd, waves_per_simd);
}

pub fn calcLdsOccupancy(target: TargetSpec, lds_bytes: u32, threads_per_wg: u32) error{InvalidThreadCount}!u32 {
    return calcLdsOccupancyFromSpec(
        target.lds_per_cu_bytes,
        target.lds_alloc_granule,
        target.simds_per_cu,
        target.max_waves_per_simd,
        lds_bytes,
        threads_per_wg,
    );
}

pub fn calcLdsOccupancyForMcpu(mcpu: []const u8, lds_bytes: u32, threads_per_wg: u32) error{InvalidThreadCount}!u32 {
    const spec = targets.ldsCuSpec(mcpu);
    return calcLdsOccupancyFromSpec(
        spec.lds_per_cu_bytes,
        spec.lds_alloc_granule,
        spec.simds_per_cu,
        spec.max_waves_per_simd,
        lds_bytes,
        threads_per_wg,
    );
}

pub fn calcVgprHeadroomToCliffFromFile(
    vgprs_per_simd: u32,
    gran: u32,
    max_waves_per_simd: u32,
    vgprs: u32,
) u32 {
    const occ = calcWave32OccupancyFromFile(vgprs_per_simd, gran, max_waves_per_simd, vgprs);
    const cliff_vgprs = @min(@as(u32, 256), ((vgprs_per_simd / @max(@as(u32, 1), occ.waves_per_simd)) / gran) * gran);
    const clamped = @max(@as(u32, 1), vgprs);
    return if (cliff_vgprs > clamped) cliff_vgprs - clamped else 0;
}

pub fn calcVgprHeadroomToCliff(target: TargetSpec, vgprs: u32) u32 {
    return calcVgprHeadroomToCliffFromFile(
        target.vgprs_per_simd,
        target.vgpr_granule,
        target.max_waves_per_simd,
        vgprs,
    );
}

pub fn calcVgprHeadroomToCliffForMcpu(mcpu: []const u8, vgprs: u32) u32 {
    const file = targets.vgprFileSpec(mcpu);
    const lds_spec = targets.ldsCuSpec(mcpu);
    return calcVgprHeadroomToCliffFromFile(
        file.vgprs_per_simd,
        file.granule,
        lds_spec.max_waves_per_simd,
        vgprs,
    );
}

pub const LdsLayout = struct {
    srp: u32,
    lds_stride_elems: u32,
    stage_bytes: u32,
    lds_bytes: u32,
    bank_conflict_free: bool,
};

pub fn selectMmaOp(problem: TileProblem, target: TargetSpec) error{UnsupportedMmaDtype}!MmaOp {
    switch (problem.dtype_a) {
        .f16 => {
            if (target.has_wmma_f16 and problem.bm >= 32 and problem.bn >= 32 and problem.bk >= 16) {
                return .wmma_f16;
            }
            if (target.has_dot2_f16) return .dot2_f16;
        },
        .bf16 => {
            if (target.has_wmma_bf16 and problem.bm >= 32 and problem.bn >= 32) {
                return .wmma_bf16;
            }
        },
        .i8 => {
            if (target.has_wmma_i8 and problem.bm >= 32 and problem.bn >= 32 and problem.bk >= 16) {
                return .wmma_i8;
            }
            if (target.has_dot4_i8) return .dot4_i8;
        },
        .i4 => {
            if (target.has_wmma_i4 and problem.bm >= 32 and problem.bn >= 32) {
                return .wmma_i4;
            }
        },
        .f32 => {},
    }
    return error.UnsupportedMmaDtype;
}

pub fn verifyLdsLayout(
    problem: TileProblem,
    target: TargetSpec,
    elem_bytes: u32,
) error{ LdsExceedsCuLimit, InvalidTileGeometry }!LdsLayout {
    if (problem.tm == 0 or problem.tn == 0 or problem.bk < 8) return error.InvalidTileGeometry;
    const tx = problem.bn / problem.tn;
    const ty = problem.bm / problem.tm;
    const cpr = problem.bk / 8;
    const srp: u32 = if (problem.srp_override > 0)
        problem.srp_override
    else if (cpr <= 8)
        @max(@as(u32, 1), 8 / cpr)
    else
        1;
    const ld = problem.bk + problem.pad;
    const stage_bytes = (problem.bm * ld + problem.bn * ld) * elem_bytes;
    const lds_bytes = problem.nbuf * stage_bytes;

    const bank_free = if (problem.swizzle)
        problem.pad == 0 and
            (cpr == 2 or cpr == 4 or cpr == 8) and
            (tx % 8 == 0) and
            (ty % 8 == 0) and
            (ld % 8 == 0)
    else blk: {
        const stride_banks = (ld * elem_bytes) / 4;
        break :blk problem.pad > 0 and (stride_banks % target.lds_banks != 0);
    };

    if (lds_bytes > target.lds_per_cu_bytes) return error.LdsExceedsCuLimit;
    return .{
        .srp = srp,
        .lds_stride_elems = ld,
        .stage_bytes = stage_bytes,
        .lds_bytes = lds_bytes,
        .bank_conflict_free = bank_free,
    };
}

pub fn estimateVgprs(
    problem: TileProblem,
    target: TargetSpec,
    mma_op: MmaOp,
    srp: u32,
    epilogue: EpilogueDAG,
    quant: QuantDecoderSpec,
) u32 {
    _ = srp;
    const tx = problem.bn / problem.tn;
    const ty = problem.bm / problem.tm;
    const threads = tx * ty;
    const waves = threads / target.wave_size;
    const mwaves: u32 = if (waves == 8 and problem.bm >= problem.bn) 4 else 2;
    const nwaves = waves / mwaves;
    const wm = (problem.bm / mwaves) / 16;
    const wn = (problem.bn / nwaves) / 16;

    const cpr = problem.bk / 8;
    const a_per_t = (problem.bm * cpr + threads - 1) / threads;
    const b_per_t = (problem.bn * cpr + threads - 1) / threads;
    const prefetch_vgprs = (a_per_t + b_per_t) * 4;
    const addr_vgprs = a_per_t + b_per_t + 12;

    var acc_vgprs: u32 = 0;
    var frag_vgprs: u32 = 0;
    if (mma_op.isWmma()) {
        acc_vgprs = wm * wn * 8;
        frag_vgprs = wm * 8 + 8;
    } else {
        const kstep: u32 = if (problem.srp_override > 0) 8 else 4;
        const nd = kstep / 2;
        acc_vgprs = problem.tm * problem.tn;
        frag_vgprs = (problem.tm + problem.tn) * nd;
    }

    const live_pipe = @max(prefetch_vgprs, frag_vgprs) + @min(prefetch_vgprs, frag_vgprs) / 2;
    return acc_vgprs + live_pipe + addr_vgprs + epilogue.extraVgprs() + quant.extraVgprs();
}

pub fn planCachePolicy(
    target: TargetSpec,
    problem: TileProblem,
    m: u32,
    n: u32,
    k: u32,
    num_cus: ?u32,
    elem_bytes: u32,
) CachePolicy {
    const eb = @max(@as(u32, 1), elem_bytes);
    return planCachePolicyQuant(target, problem, m, n, k, num_cus, eb, eb * 128);
}

pub fn planCachePolicyQuant(
    target: TargetSpec,
    problem: TileProblem,
    m: u32,
    n: u32,
    k: u32,
    num_cus: ?u32,
    act_elem_bytes: u32,
    weight_bpw_x16: u32,
) CachePolicy {
    const cus = @max(@as(u32, 1), num_cus orelse target.default_cus);
    const aeb: u64 = @max(@as(u32, 1), act_elem_bytes);
    const bpw: u32 = @max(@as(u32, 1), weight_bpw_x16);
    const ntm = @max(@as(u32, 1), (m + problem.bm - 1) / problem.bm);
    const ntn = @max(@as(u32, 1), (n + problem.bn - 1) / problem.bn);
    const nk = @max(@as(u32, 1), (k + problem.bk - 1) / problem.bk);

    const l1_bytes = target.l1Bytes();
    const l2_bytes = target.l2Bytes();
    const l3_bytes = target.l3Bytes();

    var rast_m: u32 = 0;
    if (problem.rast_m) |rm| {
        rast_m = rm;
    } else if (ntm <= 1) {
        rast_m = 0;
    } else {
        var cand: u32 = if (problem.bm >= 64) 8 else 4;
        const eff_llc: u64 = if (l3_bytes > 0) l3_bytes else l2_bytes;
        while (cand > 2) {
            const act_m: u64 = @as(u64, @min(cand, ntm)) * problem.bm;
            const act_n: u32 = @min(ntn, 8) * problem.bn;
            const grp_ws = act_m * @as(u64, k) * aeb + TargetSpec.packedMatrixBytes(act_n, k, bpw);
            if (grp_ws <= eff_llc) break;
            cand /= 2;
        }
        rast_m = cand;
    }

    const grp_rows: u64 = @as(u64, @min(ntm, @max(@as(u32, 1), rast_m))) * problem.bm;
    const ws_a: u64 = grp_rows * @as(u64, k) * aeb;
    const active_cols: u32 = @intCast(@min(@as(u64, n), @max(@as(u64, problem.bn), (@as(u64, cus) * problem.bn) / @max(@as(u32, 1), ntm))));
    const ws_b: u64 = TargetSpec.packedMatrixBytes(active_cols, k, bpw);
    const working_set_bytes = ws_a + ws_b;

    const l1_tile_bytes: u64 = @as(u64, problem.bm) * problem.bk * aeb + TargetSpec.packedMatrixBytes(problem.bn, problem.bk, bpw);
    const fits_l1 = l1_tile_bytes <= l1_bytes;
    const fits_l2 = working_set_bytes <= l2_bytes;
    const fits_l3 = (l3_bytes > 0 and working_set_bytes <= l3_bytes) or (l3_bytes == 0 and fits_l2);

    const total_weight_bytes: u64 = TargetSpec.packedMatrixBytes(n, k, bpw);
    const llc_threshold: u64 = target.llcThresholdBytes();
    const use_slc = total_weight_bytes > llc_threshold and m <= problem.bm;

    const spatial = ntm * ntn;
    var rec_sk: u32 = 1;
    if (problem.split_k and spatial < 2 * cus and nk >= 4) {
        const target_ctas = @max(spatial, cus * 2);
        rec_sk = @max(@as(u32, 1), @min(@as(u32, 16), @min(nk / 4, (target_ctas + spatial - 1) / spatial)));
        const a_bytes: u64 = @as(u64, m) * @as(u64, k) * aeb;
        while (rec_sk > 1 and a_bytes > l2_bytes) {
            const split_bytes: u64 = (@as(u64, k) * aeb) / rec_sk;
            if (split_bytes >= 4096 and (split_bytes & 4095) == 0) {
                rec_sk -= 1;
            } else {
                break;
            }
        }
    }

    return .{
        .rast_m = rast_m,
        .use_slc = use_slc,
        .use_glc = false,
        .use_dlc = (target.family == .rdna3 or target.family == .rdna4) and use_slc,
        .recommended_split_k = rec_sk,
        .working_set_bytes = working_set_bytes,
        .fits_l1 = fits_l1,
        .fits_l2 = fits_l2,
        .fits_l3 = fits_l3,
    };
}

const REQ_WMMA_F16 = [_][]const u8{"v_wmma_f32_16x16x16_f16"};
const REQ_WMMA_I8 = [_][]const u8{"v_wmma_i32_16x16x16_iu8"};
const REQ_DOT4_I8 = [_][]const u8{"v_dot4c_i32_i8|v_dot4_i32_i8|v_dot4_i32_iu8"};
const REQ_DOT2_F16 = [_][]const u8{"v_dot2c_f32_f16|v_dot2_f32_f16|v_dot2acc_f32_f16"};

pub fn requireInsnsForMma(mma_op: MmaOp) []const []const u8 {
    return switch (mma_op) {
        .wmma_f16 => &REQ_WMMA_F16,
        .wmma_i8 => &REQ_WMMA_I8,
        .dot4_i8 => &REQ_DOT4_I8,
        .dot2_f16, .wmma_bf16, .wmma_i4 => &REQ_DOT2_F16,
    };
}

pub const SolveError = error{
    TileNotDivisible,
    InvalidBlockSize,
    InvalidWaveCount,
    LdsExceedsCuLimit,
    InvalidTileGeometry,
    LdsBankConflict,
    UnsupportedMmaDtype,
    VgprExceedsWaveLimit,
    LdsExceedsBlockBudget,
};

pub const SolveOptions = struct {
    epilogue: EpilogueDAG = .{},
    quant: QuantDecoderSpec = .{},
    m: u32 = 512,
    n: u32 = 2048,
    k: u32 = 4096,
    num_cus: ?u32 = null,
    min_blocks_hint: ?u32 = null,
};

pub fn solveSchedule(
    problem: TileProblem,
    target: TargetSpec,
    opts: SolveOptions,
) SolveError!KernelSchedule {
    if (problem.tm == 0 or problem.tn == 0) return error.TileNotDivisible;
    if (problem.bm % problem.tm != 0 or problem.bn % problem.tn != 0) {
        return error.TileNotDivisible;
    }
    const tx = problem.bn / problem.tn;
    const ty = problem.bm / problem.tm;
    const threads = tx * ty;
    if (threads < target.wave_size or threads > 1024 or threads % target.wave_size != 0) {
        return error.InvalidBlockSize;
    }
    const waves = threads / target.wave_size;
    if (waves != 4 and waves != 8) {
        return error.InvalidWaveCount;
    }

    const mwaves: u32 = if (waves == 8 and problem.bm >= problem.bn) 4 else 2;
    const nwaves = waves / mwaves;
    const wm = (problem.bm / mwaves) / 16;
    const wn = (problem.bn / nwaves) / 16;

    const elem_bytes: u32 = problem.dtype_a.elemBytes();
    const lds = try verifyLdsLayout(problem, target, elem_bytes);
    if (!lds.bank_conflict_free) return error.LdsBankConflict;
    if (lds.lds_bytes == 0) return error.InvalidTileGeometry;

    const mma_op = try selectMmaOp(problem, target);
    const vgpr_est = estimateVgprs(problem, target, mma_op, lds.srp, opts.epilogue, opts.quant);
    const occ = calcWave32Occupancy(target, vgpr_est);
    if (vgpr_est > target.maxVgprsPerWave()) {
        return error.VgprExceedsWaveLimit;
    }

    const waves_per_block = threads / target.wave_size;
    const waves_per_cu_cap = occ.waves_per_simd * target.simds_per_cu;
    const max_blocks_by_waves = @max(@as(u32, 1), waves_per_cu_cap / waves_per_block);
    const lds_gran = @max(@as(u32, 1), target.lds_alloc_granule);
    const alloc_lds = ((lds.lds_bytes + lds_gran - 1) / lds_gran) * lds_gran;
    const max_blocks_by_lds = @max(@as(u32, 1), target.lds_per_cu_bytes / alloc_lds);
    const max_blocks_per_cu = @min(max_blocks_by_waves, max_blocks_by_lds);

    const min_blocks: u32 = if (opts.min_blocks_hint) |h|
        @min(h, max_blocks_per_cu)
    else if (max_blocks_per_cu >= 2 and occ.vgpr_alloc <= 128 and lds.lds_bytes <= 32768)
        2
    else
        1;

    if (problem.nbuf == 2 and (2 * lds.stage_bytes > target.lds_per_cu_bytes / min_blocks)) {
        return error.LdsExceedsBlockBudget;
    }

    const waves_needed_per_simd = @max(@as(u32, 1), (min_blocks * waves_per_block + target.simds_per_cu - 1) / target.simds_per_cu);
    const max_vgprs_bound = @min(@as(u32, 256), target.vgprs_per_simd / waves_needed_per_simd);

    const cache_policy = planCachePolicy(target, problem, opts.m, opts.n, opts.k, opts.num_cus, elem_bytes);

    return .{
        .problem = problem,
        .target = target,
        .mma_op = mma_op,
        .threads = threads,
        .waves = waves,
        .mwaves = mwaves,
        .nwaves = nwaves,
        .wm = wm,
        .wn = wn,
        .srp = lds.srp,
        .lds_stride_elems = lds.lds_stride_elems,
        .stage_bytes = lds.stage_bytes,
        .lds_bytes = lds.lds_bytes,
        .bank_conflict_free = lds.bank_conflict_free,
        .vgpr_estimate = vgpr_est,
        .vgpr_alloc = occ.vgpr_alloc,
        .max_vgprs_bound = max_vgprs_bound,
        .waves_per_simd = occ.waves_per_simd,
        .min_blocks_per_cu = min_blocks,
        .max_blocks_per_cu = max_blocks_per_cu,
        .cache_policy = cache_policy,
        .isa_manifest = .{
            .kernel_name = problem.name,
            .max_vgprs = max_vgprs_bound,
            .require_insns = requireInsnsForMma(mma_op),
            .forbid_insns = &DEFAULT_FORBID_INSNS,
            .min_waves_per_simd = occ.waves_per_simd,
            .lds_bytes = lds.lds_bytes,
        },
        .quant = opts.quant,
        .epilogue = opts.epilogue,
    };
}

// ---------------------------------------------------------------------------
// Analytical roofline model & Pareto frontier pruning (`kir pareto`)
// ---------------------------------------------------------------------------

pub const AnalyticalMetrics = struct {
    mma_op: MmaOp,
    threads: u32,
    waves: u32,
    kstep: u32,
    vgpr_estimate: u32,
    vgpr_alloc: u32,
    max_vgprs_bound: u32,
    lds_bytes: u32,
    vgpr_waves_per_simd: u32,
    lds_waves_per_simd: u32,
    effective_waves_per_simd: u32,
    vgpr_headroom_to_cliff: u32,
    max_blocks_per_cu: u32,
    bank_conflict_free: bool,
    split_k_factor: u32,
    rast_m: u32,
    tile_ai: f64,
    cu_efficiency: f64,
    working_set_bytes: u64,
    fits_l1: bool,
    fits_l2: bool,
    fits_l3: bool,
    use_slc: bool,
    est_score: f64,
};

pub const ParetoCandidate = struct {
    schedule: KernelSchedule,
    metrics: AnalyticalMetrics,
    rank: u32 = 0,
};

fn roundTo(val: f64, decimals: f64) f64 {
    return @round(val * decimals) / decimals;
}

pub fn computeAnalyticalMetrics(
    sc: KernelSchedule,
    m: u32,
    n: u32,
    k: u32,
    num_cus: ?u32,
    peak_bw_override: ?f64,
    peak_tflops_override: ?f64,
) AnalyticalMetrics {
    const p = sc.problem;
    const t = sc.target;
    const cus: u32 = @max(@as(u32, 1), num_cus orelse t.default_cus);
    const elem_bytes: u64 = p.dtype_a.elemBytes();
    const out_bytes: u64 = p.dtype_out.elemBytes();

    const vgpr_waves_per_simd = sc.waves_per_simd;
    const lds_waves_per_simd = calcLdsOccupancy(t, sc.lds_bytes, sc.threads) catch 0;
    const effective_waves_per_simd = @min(vgpr_waves_per_simd, lds_waves_per_simd);
    const cliff_headroom = calcVgprHeadroomToCliff(t, sc.vgpr_alloc);
    const kstep: u32 = if (p.srp_override > 0) 8 else 4;

    const ntm = @max(@as(u32, 1), (m + p.bm - 1) / p.bm);
    const ntn = @max(@as(u32, 1), (n + p.bn - 1) / p.bn);
    const split_k_factor: u32 = if (p.split_k) sc.cache_policy.recommended_split_k else 1;
    const total_ctas: u64 = @as(u64, ntm) * @as(u64, ntn) * @as(u64, split_k_factor);

    const tile_active_ratio: f64 = @as(f64, @floatFromInt(@as(u64, m) * n)) /
        @as(f64, @floatFromInt(@as(u64, ntm) * p.bm * @as(u64, ntn) * p.bn));
    const blocks_per_cu_cap: u32 = @max(
        @as(u32, 1),
        @min((effective_waves_per_simd * t.simds_per_cu) / @max(@as(u32, 1), sc.waves), sc.max_blocks_per_cu),
    );
    const cu_cap: u64 = @as(u64, cus) * @as(u64, blocks_per_cu_cap);
    const wave_rounds: u64 = @max(@as(u64, 1), (total_ctas + cu_cap - 1) / cu_cap);
    const cu_fill_ratio: f64 = @as(f64, @floatFromInt(total_ctas)) / @as(f64, @floatFromInt(wave_rounds * cu_cap));
    const cu_sat_ratio: f64 = @min(1.0, @as(f64, @floatFromInt(total_ctas)) / @as(f64, @floatFromInt(cus)));
    const split_k_penalty: f64 = if (split_k_factor <= 1) 1.0 else (1.0 / (1.0 + 0.04 * @as(f64, @floatFromInt(split_k_factor - 1))));
    const cu_efficiency = roundTo(tile_active_ratio * cu_fill_ratio * cu_sat_ratio * split_k_penalty, 1_000_000.0);

    const tile_ai = roundTo(
        (2.0 * @as(f64, @floatFromInt(@as(u64, p.bm) * p.bn * p.bk))) /
            @as(f64, @floatFromInt((@as(u64, p.bm) + p.bn) * p.bk * elem_bytes)),
        10_000.0,
    );

    const a_bytes: f64 = @floatFromInt(@as(u64, m) * k * elem_bytes);
    const b_bytes: f64 = @floatFromInt(@as(u64, n) * k * elem_bytes);
    const c_bytes: f64 = @floatFromInt(@as(u64, m) * n * out_bytes);
    const sk_extra: f64 = if (split_k_factor > 1)
        @floatFromInt(@as(u64, 2) * (split_k_factor - 1) * @as(u64, m) * n * 4)
    else
        0.0;
    const eff_traffic =
        a_bytes * (1.0 + 0.15 * @as(f64, @floatFromInt(if (ntn > 1) ntn - 1 else 0))) +
        b_bytes * (1.0 + 0.25 * @as(f64, @floatFromInt(if (ntm > 1) ntm - 1 else 0))) +
        c_bytes +
        sk_extra;
    const eff_ai = (2.0 * @as(f64, @floatFromInt(@as(u64, m) * n * k))) / @max(1.0, eff_traffic);

    const peaks = targets.peakSpecFor(t.id);
    const peak_hbm = peak_bw_override orelse peaks.peak_hbm_gbs;
    const eff_bw_gbs = if (sc.cache_policy.fits_l3) peaks.peak_l3_gbs else peak_hbm;
    const peak_tflops = peak_tflops_override orelse peaks.peak_fp16_tflops;

    const eff_w_f: f64 = @floatFromInt(effective_waves_per_simd);
    const latency_hide = (eff_w_f / (eff_w_f + 2.0)) * (if (p.nbuf == 2) @as(f64, 1.0) else 0.88);
    const bk_f: f64 = @floatFromInt(p.bk);
    const bk_barrier_eff = bk_f / (bk_f + 12.0);
    const cpr = @max(@as(u32, 1), p.bk / 8);
    const load_util = @min(1.0, @as(f64, @floatFromInt((p.bm + p.bn) * cpr)) / @as(f64, @floatFromInt(@max(@as(u32, 1), 2 * sc.threads))));
    const pipe_eff = bk_barrier_eff * (0.7 + 0.3 * load_util);

    const compute_bound = peak_tflops * cu_efficiency * latency_hide * pipe_eff;
    const bw_bound = (eff_ai * (eff_bw_gbs / 1000.0)) * cu_efficiency * pipe_eff * (if (p.nbuf == 2) @as(f64, 1.0) else 0.92);
    const est_score = roundTo(@min(compute_bound, bw_bound), 10_000.0);

    return .{
        .mma_op = sc.mma_op,
        .threads = sc.threads,
        .waves = sc.waves,
        .kstep = kstep,
        .vgpr_estimate = sc.vgpr_estimate,
        .vgpr_alloc = sc.vgpr_alloc,
        .max_vgprs_bound = sc.max_vgprs_bound,
        .lds_bytes = sc.lds_bytes,
        .vgpr_waves_per_simd = vgpr_waves_per_simd,
        .lds_waves_per_simd = lds_waves_per_simd,
        .effective_waves_per_simd = effective_waves_per_simd,
        .vgpr_headroom_to_cliff = cliff_headroom,
        .max_blocks_per_cu = sc.max_blocks_per_cu,
        .bank_conflict_free = sc.bank_conflict_free,
        .split_k_factor = split_k_factor,
        .rast_m = sc.cache_policy.rast_m,
        .tile_ai = tile_ai,
        .cu_efficiency = cu_efficiency,
        .working_set_bytes = sc.cache_policy.working_set_bytes,
        .fits_l1 = sc.cache_policy.fits_l1,
        .fits_l2 = sc.cache_policy.fits_l2,
        .fits_l3 = sc.cache_policy.fits_l3,
        .use_slc = sc.cache_policy.use_slc,
        .est_score = est_score,
    };
}

pub fn dominates(a: ParetoCandidate, b: ParetoCandidate) bool {
    const ma = a.metrics;
    const mb = b.metrics;
    if (!(ma.effective_waves_per_simd >= mb.effective_waves_per_simd and
        ma.tile_ai >= mb.tile_ai and
        ma.cu_efficiency >= mb.cu_efficiency and
        ma.kstep >= mb.kstep and
        ma.lds_bytes <= mb.lds_bytes and
        a.schedule.problem.nbuf >= b.schedule.problem.nbuf))
    {
        return false;
    }
    return ma.effective_waves_per_simd > mb.effective_waves_per_simd or
        ma.tile_ai > mb.tile_ai or
        ma.cu_efficiency > mb.cu_efficiency or
        ma.kstep > mb.kstep or
        ma.lds_bytes < mb.lds_bytes or
        a.schedule.problem.nbuf > b.schedule.problem.nbuf;
}

fn isValidWmmaTile(sc: KernelSchedule) bool {
    if (!sc.mma_op.isWmma()) return true;
    if (sc.wm < 1 or sc.wn < 1) return false;
    return (sc.problem.bm % (sc.mwaves * 16) == 0) and (sc.problem.bn % (sc.nwaves * 16) == 0);
}

pub const EnumeratedPool = struct {
    schedules: []KernelSchedule,
    names: [][]u8,
    enumerated: usize,

    pub fn deinit(self: *EnumeratedPool, allocator: std.mem.Allocator) void {
        for (self.names) |nm| allocator.free(nm);
        allocator.free(self.names);
        allocator.free(self.schedules);
    }
};

pub fn enumerateDenseGemmCandidates(
    allocator: std.mem.Allocator,
    target: TargetSpec,
    m: u32,
    n: u32,
    k: u32,
    num_cus: ?u32,
) !EnumeratedPool {
    var scheds: std.ArrayList(KernelSchedule) = .empty;
    errdefer scheds.deinit(allocator);
    var names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (names.items) |nm| allocator.free(nm);
        names.deinit(allocator);
    }

    var enumerated: usize = 0;
    const b_rots: []const u32 = if (target.family == .rdna3 or target.family == .rdna4) &.{0} else &.{ 0, 1 };
    const dims = [_]u32{ 32, 64, 128 };
    const bks = [_]u32{ 16, 32, 64 };
    const thread_tiles = [_][2]u32{ .{ 4, 4 }, .{ 4, 8 }, .{ 8, 4 }, .{ 8, 8 }, .{ 8, 16 }, .{ 16, 8 } };

    for (dims) |bm| {
        for (dims) |bn| {
            for (bks) |bk| {
                const cpr = bk / 8;
                const nat_srp = @max(@as(u32, 1), 8 / cpr);
                const srp_opts: []const u32 = if (nat_srp == 0) &.{0} else &.{ 0, nat_srp };
                for (thread_tiles) |tt| {
                    const tm = tt[0];
                    const tn = tt[1];
                    if (bm % tm != 0 or bn % tn != 0) continue;
                    const tx = bn / tn;
                    const ty = bm / tm;
                    if (tx % 8 != 0 or ty % 8 != 0) continue;
                    const threads = tx * ty;
                    const waves = threads / target.wave_size;
                    if (waves != 4 and waves != 8) continue;
                    for ([_]u32{ 1, 2 }) |nbuf| {
                        for (srp_opts) |srp_ov| {
                            for (b_rots) |b_rot| {
                                for ([_]bool{ false, true }) |split_k| {
                                    enumerated += 1;
                                    const name = try std.fmt.allocPrint(
                                        allocator,
                                        "hix2_dense_gemm_t{d}x{d}x{d}_{d}x{d}_nb{d}_srp{d}_br{d}_sk{d}",
                                        .{ bm, bn, bk, tm, tn, nbuf, srp_ov, b_rot, @intFromBool(split_k) },
                                    );
                                    const prob = TileProblem{
                                        .name = name,
                                        .bm = bm,
                                        .bn = bn,
                                        .bk = bk,
                                        .tm = tm,
                                        .tn = tn,
                                        .nbuf = nbuf,
                                        .pad = 0,
                                        .swizzle = true,
                                        .b_rot = b_rot,
                                        .srp_override = srp_ov,
                                        .rast_m = null,
                                        .split_k = split_k,
                                        .k_tailed = true,
                                        .dtype_a = .f16,
                                        .dtype_b = .f16,
                                        .dtype_acc = .f32,
                                        .dtype_out = .f16,
                                    };
                                    const sc = solveSchedule(prob, target, .{
                                        .m = m,
                                        .n = n,
                                        .k = k,
                                        .num_cus = num_cus,
                                    }) catch {
                                        allocator.free(name);
                                        continue;
                                    };
                                    if (!isValidWmmaTile(sc) or (split_k and sc.cache_policy.recommended_split_k <= 1)) {
                                        allocator.free(name);
                                        continue;
                                    }
                                    try names.append(allocator, name);
                                    try scheds.append(allocator, sc);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return .{
        .schedules = try scheds.toOwnedSlice(allocator),
        .names = try names.toOwnedSlice(allocator),
        .enumerated = enumerated,
    };
}

const QuantKernelKind = enum { gemv, gemm };

const QuantKernelDef = struct {
    name: []const u8,
    kind: QuantKernelKind,
    threads: u32,
    threads_rdna3: u32 = 0,
    bm: u32,
    bn: u32,
    bk: u32,
    tm: u32,
    tn: u32,
    nbuf: u32 = 1,
    split_k: bool = false,
    lds_bytes: u32 = 0,
    lds_rdna3_bytes: u32 = 0,
    base_vgprs: u32,
    decoder: QuantDecoderSpec,
    srp_override: u32 = 0,
};

const V4_A8_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v4,
    .bits = 3,
    .group_size = 0,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
};

const V4_A16_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v4,
    .bits = 3,
    .group_size = 0,
    .hadamard_len = 128,
    .use_sdot4 = false,
    .use_lut = true,
};

const HI2_V4_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_hi2_gemv_f16", .kind = .gemv, .threads = 64, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 4, .lds_bytes = 2048, .base_vgprs = 56, .decoder = V4_A16_DECODER },
    .{ .name = "hix2_moe_prefill_a8_v8", .kind = .gemm, .threads = 128, .bm = 32, .bn = 512, .bk = 128, .tm = 4, .tn = 32, .lds_bytes = 9472, .base_vgprs = 200, .decoder = V4_A8_DECODER },
    .{ .name = "hix2_moe_prefill_a8_bm16", .kind = .gemm, .threads = 128, .bm = 16, .bn = 512, .bk = 128, .tm = 2, .tn = 32, .lds_bytes = 5248, .base_vgprs = 112, .decoder = V4_A8_DECODER },
    .{ .name = "hix2_moe_prefill_a16", .kind = .gemm, .threads = 128, .bm = 32, .bn = 256, .bk = 128, .tm = 4, .tn = 16, .nbuf = 1, .lds_bytes = 10880, .base_vgprs = 112, .decoder = V4_A16_DECODER },
};

const V5_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v5,
    .bits = 8,
    .group_size = 0,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = false,
};

const V6_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v6,
    .bits = 4,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
};

const V6_CID20_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v6,
    .bits = 4,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
    .uniform_cid = 20,
};

const V6_CID18_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v6,
    .bits = 4,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
    .uniform_cid = 18,
};

const V6_PLAIN8_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v6,
    .bits = 8,
    .group_size = 0,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = false,
};

const V7_W4NL_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v7,
    .bits = 4,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
    .uniform_cid = 40,
};

const V7_E2M1_K2_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v7,
    .bits = 2,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
    .uniform_cid = 41,
};

const V7_E2M1_K3_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v7,
    .bits = 3,
    .group_size = 16,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = true,
    .uniform_cid = 42,
};

const V7_DRAFT_U2_DECODER = QuantDecoderSpec{
    .scheme = .hi2_v7,
    .bits = 2,
    .group_size = 128,
    .hadamard_len = 128,
    .use_sdot4 = true,
    .use_lut = false,
    .uniform_cid = 43,
};

const HI2_V7_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_v7_gemv_w4nl_perm", .kind = .gemv, .threads = 32, .bm = 1, .bn = 16, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = V7_W4NL_DECODER },
    .{ .name = "hix2_v7_gemv_mxfp_e2m1_k2", .kind = .gemv, .threads = 32, .bm = 1, .bn = 16, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = V7_E2M1_K2_DECODER },
    .{ .name = "hix2_v7_gemv_mxfp_e2m1_k3", .kind = .gemv, .threads = 32, .bm = 1, .bn = 16, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = V7_E2M1_K3_DECODER },
    .{ .name = "hix2_v7_gemv_draft_u2", .kind = .gemv, .threads = 32, .bm = 1, .bn = 16, .bk = 128, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = V7_DRAFT_U2_DECODER },
    .{ .name = "hix2_v7_gemm_w4nl_perm", .kind = .gemm, .threads = 32, .bm = 4, .bn = 16, .bk = 16, .tm = 4, .tn = 1, .base_vgprs = 64, .decoder = V7_W4NL_DECODER },
    .{ .name = "hix2_v7_gemm_mxfp_e2m1_k2", .kind = .gemm, .threads = 32, .bm = 4, .bn = 16, .bk = 16, .tm = 4, .tn = 1, .base_vgprs = 64, .decoder = V7_E2M1_K2_DECODER },
    .{ .name = "hix2_v7_gemm_mxfp_e2m1_k3", .kind = .gemm, .threads = 32, .bm = 4, .bn = 16, .bk = 16, .tm = 4, .tn = 1, .base_vgprs = 64, .decoder = V7_E2M1_K3_DECODER },
};

const HI4_DECODER = QuantDecoderSpec{
    .scheme = .i4,
    .bits = 4,
    .group_size = 32,
    .hadamard_len = 128,
    .use_sdot4 = false,
    .use_lut = false,
};

const HI2_V5_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_v5_gemv_a8", .kind = .gemv, .threads = 64, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 4, .base_vgprs = 72, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_splitk", .kind = .gemv, .threads = 64, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 4, .split_k = true, .base_vgprs = 72, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk2", .kind = .gemv, .threads = 128, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 2, .split_k = true, .lds_bytes = 2048, .base_vgprs = 72, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk4", .kind = .gemv, .threads = 256, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 1, .split_k = true, .lds_bytes = 4096, .base_vgprs = 72, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu", .kind = .gemv, .threads = 256, .bm = 4, .bn = 64, .bk = 128, .tm = 1, .tn = 1, .split_k = true, .lds_bytes = 4096, .base_vgprs = 72, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_grouped", .kind = .gemv, .threads = 64, .bm = 8, .bn = 64, .bk = 128, .tm = 1, .tn = 8, .base_vgprs = 88, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk2_grouped", .kind = .gemv, .threads = 128, .bm = 8, .bn = 64, .bk = 128, .tm = 1, .tn = 4, .split_k = true, .lds_bytes = 4096, .base_vgprs = 88, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk4_grouped", .kind = .gemv, .threads = 256, .bm = 8, .bn = 64, .bk = 128, .tm = 1, .tn = 2, .split_k = true, .lds_bytes = 8192, .base_vgprs = 88, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk4_m8", .kind = .gemv, .threads = 256, .bm = 8, .bn = 64, .bk = 128, .tm = 1, .tn = 2, .split_k = true, .lds_bytes = 8192, .base_vgprs = 88, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu_m8", .kind = .gemv, .threads = 256, .bm = 8, .bn = 64, .bk = 128, .tm = 1, .tn = 2, .split_k = true, .lds_bytes = 8192, .base_vgprs = 88, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8", .kind = .gemm, .threads = 128, .bm = 32, .bn = 256, .bk = 128, .tm = 4, .tn = 16, .lds_bytes = 8576, .base_vgprs = 184, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8_splitk", .kind = .gemm, .threads = 128, .bm = 32, .bn = 256, .bk = 128, .tm = 4, .tn = 16, .split_k = true, .lds_bytes = 8576, .base_vgprs = 184, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8_bm16", .kind = .gemm, .threads = 128, .bm = 16, .bn = 256, .bk = 128, .tm = 2, .tn = 16, .lds_bytes = 4288, .base_vgprs = 120, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8_bm16_splitk", .kind = .gemm, .threads = 128, .bm = 16, .bn = 256, .bk = 128, .tm = 2, .tn = 16, .split_k = true, .lds_bytes = 4288, .base_vgprs = 120, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8_bm64", .kind = .gemm, .threads = 128, .bm = 64, .bn = 256, .bk = 128, .tm = 4, .tn = 32, .lds_bytes = 17152, .base_vgprs = 200, .decoder = V5_DECODER },
    .{ .name = "hix2_v5_gemm_a8_bm64_splitk", .kind = .gemm, .threads = 128, .bm = 64, .bn = 256, .bk = 128, .tm = 4, .tn = 32, .split_k = true, .lds_bytes = 17152, .base_vgprs = 200, .decoder = V5_DECODER },
};

const HI2_V6_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_v6_gemv_a8", .kind = .gemv, .threads = 64, .bm = 1, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_cta_sk4", .kind = .gemv, .threads = 128, .bm = 1, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .split_k = true, .lds_bytes = 128, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_smallk", .kind = .gemv, .threads = 32, .bm = 1, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_m4", .kind = .gemv, .threads = 512, .bm = 4, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_m6", .kind = .gemv, .threads = 512, .bm = 6, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_m8", .kind = .gemv, .threads = 512, .bm = 8, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 98, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemv_a8_grouped", .kind = .gemv, .threads = 512, .bm = 6, .bn = 16, .bk = 64, .tm = 1, .tn = 1, .base_vgprs = 82, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 32, .bn = 64, .bk = 64, .tm = 2, .tn = 16, .lds_bytes = 13824, .lds_rdna3_bytes = 27648, .base_vgprs = 146, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_splitk", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 32, .bn = 64, .bk = 64, .tm = 2, .tn = 16, .split_k = true, .lds_bytes = 13824, .lds_rdna3_bytes = 27648, .base_vgprs = 146, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16_splitk", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .split_k = true, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16_cid20", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_CID20_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16_cid18", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_CID18_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16_splitk_cid20", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .split_k = true, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_CID20_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm16_splitk_cid18", .kind = .gemm, .threads = 64, .threads_rdna3 = 128, .bm = 16, .bn = 64, .bk = 64, .tm = 2, .tn = 8, .split_k = true, .lds_bytes = 11520, .lds_rdna3_bytes = 23040, .base_vgprs = 114, .decoder = V6_CID18_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64", .kind = .gemm, .threads = 128, .threads_rdna3 = 128, .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4, .lds_bytes = 18432, .lds_rdna3_bytes = 36864, .base_vgprs = 194, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64_splitk", .kind = .gemm, .threads = 128, .threads_rdna3 = 128, .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4, .split_k = true, .lds_bytes = 18432, .lds_rdna3_bytes = 36864, .base_vgprs = 194, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64_bn128", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 27392, .base_vgprs = 114, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64_bn128_cid20", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 27392, .base_vgprs = 114, .decoder = V6_CID20_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64_bn128_cid18", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 27392, .base_vgprs = 114, .decoder = V6_CID18_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm64_bn128_plain8", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 27392, .base_vgprs = 120, .decoder = V6_PLAIN8_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm32_bn128", .kind = .gemm, .threads = 128, .bm = 32, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 114, .decoder = V6_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm32_bn128_cid20", .kind = .gemm, .threads = 128, .bm = 32, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 114, .decoder = V6_CID20_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm32_bn128_cid18", .kind = .gemm, .threads = 128, .bm = 32, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 114, .decoder = V6_CID18_DECODER },
    .{ .name = "hix2_v6_gemm_a8_bm32_bn128_plain8", .kind = .gemm, .threads = 128, .bm = 32, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 120, .decoder = V6_PLAIN8_DECODER },
    .{ .name = "hix2_v6_pf_dot4_64x128x64", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 88, .decoder = V6_PLAIN8_DECODER },
    .{ .name = "hix2_v6_pf_dot4_64x128x64_blk", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 64, .tm = 4, .tn = 8, .lds_bytes = 12288, .base_vgprs = 112, .decoder = V6_PLAIN8_DECODER },
};

const HI4_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_hi4_gemm_g32_fused_epilogue", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 128, .tm = 4, .tn = 8, .lds_bytes = 24576, .base_vgprs = 128, .decoder = HI4_DECODER },
    .{ .name = "hix2_hi4_gemm_g32_asym_fused_epilogue", .kind = .gemm, .threads = 256, .bm = 64, .bn = 128, .bk = 128, .tm = 4, .tn = 8, .lds_bytes = 26624, .base_vgprs = 128, .decoder = HI4_DECODER },
    .{ .name = "hix2_hi4_gemm_g128_fused_epilogue", .kind = .gemm, .threads = 256, .threads_rdna3 = 512, .bm = 64, .bn = 128, .bk = 128, .tm = 4, .tn = 8, .lds_bytes = 24576, .lds_rdna3_bytes = 44032, .base_vgprs = 128, .decoder = HI4_DECODER },
    .{ .name = "hix2_hi4_gemm_g128_asym_fused_epilogue", .kind = .gemm, .threads = 256, .threads_rdna3 = 512, .bm = 64, .bn = 128, .bk = 128, .tm = 4, .tn = 8, .lds_bytes = 26624, .lds_rdna3_bytes = 44032, .base_vgprs = 128, .decoder = HI4_DECODER },
    .{ .name = "hix2_hi4_gemm_g128_128x128_fused_epilogue", .kind = .gemm, .threads = 256, .threads_rdna3 = 512, .bm = 128, .bn = 128, .bk = 128, .tm = 4, .tn = 8, .lds_bytes = 24576, .lds_rdna3_bytes = 44032, .base_vgprs = 128, .decoder = HI4_DECODER },
};

const FITQ_KERNELS = blk: {
    const codecs = [_]struct { name: []const u8, bits: u32, cid: u32 }{
        .{ .name = "t2", .bits = 2, .cid = 0 },
        .{ .name = "t2p5", .bits = 3, .cid = 1 },
        .{ .name = "t3", .bits = 3, .cid = 2 },
        .{ .name = "t3p5", .bits = 4, .cid = 3 },
        .{ .name = "t4", .bits = 4, .cid = 4 },
        .{ .name = "t5", .bits = 5, .cid = 5 },
        .{ .name = "t6", .bits = 6, .cid = 6 },
        .{ .name = "plain8", .bits = 8, .cid = 7 },
    };
    var defs: [codecs.len * 6]QuantKernelDef = undefined;
    for (codecs, 0..) |c, i| {
        const dec = QuantDecoderSpec{
            .scheme = .fitq,
            .bits = c.bits,
            .group_size = 0,
            .hadamard_len = 128,
            .use_sdot4 = true,
            .use_lut = false,
            .uniform_cid = c.cid,
        };
        const base = i * 6;
        defs[base + 0] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemv_a8", .kind = .gemv, .threads = 64, .bm = 1, .bn = 64, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = dec };
        defs[base + 1] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemv_a8_cta_sk4", .kind = .gemv, .threads = 128, .bm = 1, .bn = 64, .bk = 16, .tm = 1, .tn = 1, .lds_bytes = 256, .base_vgprs = 56, .decoder = dec };
        defs[base + 2] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemv_a8_grouped", .kind = .gemv, .threads = 64, .bm = 8, .bn = 64, .bk = 16, .tm = 1, .tn = 8, .base_vgprs = 72, .decoder = dec };
        defs[base + 3] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemv_a8_cta_sk4_grouped", .kind = .gemv, .threads = 128, .bm = 8, .bn = 64, .bk = 16, .tm = 1, .tn = 8, .lds_bytes = 2048, .base_vgprs = 72, .decoder = dec };
        defs[base + 4] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemm_a8", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 64, .tm = 2, .tn = 16, .lds_bytes = 3072, .base_vgprs = 64, .decoder = dec };
        defs[base + 5] = .{ .name = "hix2_fitq_" ++ c.name ++ "_gemm_a8_splitk", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 64, .tm = 2, .tn = 16, .split_k = true, .lds_bytes = 3072, .base_vgprs = 64, .decoder = dec };
    }
    break :blk defs;
};

const MXFP4_F16_DECODER = QuantDecoderSpec{
    .scheme = .mxfp4,
    .bits = 4,
    .group_size = 32,
    .hadamard_len = 0,
    .use_sdot4 = false,
    .use_lut = false,
};

const MXFP4_W4A8_DECODER = QuantDecoderSpec{
    .scheme = .mxfp4,
    .bits = 4,
    .group_size = 32,
    .hadamard_len = 0,
    .use_sdot4 = true,
    .use_lut = false,
};

const MXFP8_DECODER = QuantDecoderSpec{
    .scheme = .mxfp8,
    .bits = 8,
    .group_size = 32,
    .hadamard_len = 0,
    .use_sdot4 = false,
    .use_lut = false,
};

const MXFP8_E4M3_16_DECODER = QuantDecoderSpec{
    .scheme = .mxfp8,
    .bits = 8,
    .group_size = 16,
    .hadamard_len = 0,
    .use_sdot4 = false,
    .use_lut = false,
};

const MXFP4_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_mxfp4_gemv_f16", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 32, .tm = 1, .tn = 1, .base_vgprs = 40, .decoder = MXFP4_F16_DECODER },
    .{ .name = "hix2_mxfp4_gemv_cta_sk4_f16", .kind = .gemv, .threads = 256, .bm = 4, .bn = 2, .bk = 32, .tm = 1, .tn = 1, .split_k = true, .lds_bytes = 128, .base_vgprs = 44, .decoder = MXFP4_F16_DECODER },
    .{ .name = "hix2_mxfp4_w4a8_gemv", .kind = .gemv, .threads = 256, .bm = 4, .bn = 8, .bk = 32, .tm = 1, .tn = 1, .base_vgprs = 48, .decoder = MXFP4_W4A8_DECODER },
    .{ .name = "hix2_mxfp4_gemm_f16", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .lds_bytes = 8064, .base_vgprs = 88, .decoder = MXFP4_F16_DECODER },
    .{ .name = "hix2_mxfp4_w4a8_gemm", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .lds_bytes = 4224, .base_vgprs = 72, .decoder = MXFP4_W4A8_DECODER },
    .{ .name = "hix2_mxfp4_moe_gemv_f16", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 32, .tm = 1, .tn = 1, .base_vgprs = 48, .decoder = MXFP4_F16_DECODER },
    .{ .name = "hix2_mxfp4_moe_w4a8_gemv", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 32, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = MXFP4_W4A8_DECODER },
    .{ .name = "hix2_mxfp4_moe_gemm_f16", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .lds_bytes = 8192, .base_vgprs = 96, .decoder = MXFP4_F16_DECODER },
};

const MXFP8_KERNELS = [_]QuantKernelDef{
    .{ .name = "hix2_mxfp8_w8a16_gemv", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 44, .decoder = MXFP8_E4M3_16_DECODER },
    .{ .name = "hix2_mxfp8_w8a8_gemv", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 52, .decoder = MXFP8_DECODER },
    .{ .name = "hix2_mxfp8_w8a16_gemm", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .lds_bytes = 5056, .base_vgprs = 88, .decoder = MXFP8_E4M3_16_DECODER },
    .{ .name = "hix2_mxfp8_w8a8_gemm", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .lds_bytes = 5184, .base_vgprs = 96, .decoder = MXFP8_DECODER },
    .{ .name = "hix2_mxfp8_moe_w8a16_gemv", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 48, .decoder = MXFP8_E4M3_16_DECODER },
    .{ .name = "hix2_mxfp8_moe_w8a8_gemv", .kind = .gemv, .threads = 64, .bm = 4, .bn = 2, .bk = 16, .tm = 1, .tn = 1, .base_vgprs = 56, .decoder = MXFP8_DECODER },
    .{ .name = "hix2_mxfp8_moe_w8a16_gemm", .kind = .gemm, .threads = 128, .bm = 32, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .lds_bytes = 5184, .base_vgprs = 96, .decoder = MXFP8_E4M3_16_DECODER },
};

pub fn enumerateQuantCandidates(
    allocator: std.mem.Allocator,
    target: TargetSpec,
    op: QuantOp,
    m: u32,
    n: u32,
    k: u32,
    num_cus: ?u32,
) !EnumeratedPool {
    const defs: []const QuantKernelDef = switch (op) {
        .hi2_v4 => &HI2_V4_KERNELS,
        .hi2_v5 => &HI2_V5_KERNELS,
        .hi2_v6 => &HI2_V6_KERNELS,
        .hi2_v7 => &HI2_V7_KERNELS,
        .fitq => &FITQ_KERNELS,
        .hi4 => &HI4_KERNELS,
        .mxfp4 => &MXFP4_KERNELS,
        .mxfp8 => &MXFP8_KERNELS,
        .dense_gemm => return error.InvalidQuantOp,
    };

    var scheds: std.ArrayList(KernelSchedule) = .empty;
    errdefer scheds.deinit(allocator);
    var enumerated: usize = 0;

    for (defs) |def| {
        enumerated += 1;
        if (op == .hi4 and !target.has_dot8_i4 and !target.has_wmma_i4) continue;

        const is_rdna34 = (target.family == .rdna3 or target.family == .rdna4);
        const threads = if (is_rdna34 and def.threads_rdna3 != 0) def.threads_rdna3 else def.threads;
        const lds_bytes = if (is_rdna34 and def.lds_rdna3_bytes != 0) def.lds_rdna3_bytes else def.lds_bytes;
        const dtype: Dtype = if (def.decoder.scheme == .i4 or def.decoder.scheme == .mxfp4)
            .i4
        else if ((def.decoder.scheme == .hi2_v4 or def.decoder.scheme == .mxfp8) and !def.decoder.use_sdot4)
            .f16
        else
            .i8;
        const prob = TileProblem{
            .name = def.name,
            .bm = def.bm,
            .bn = def.bn,
            .bk = def.bk,
            .tm = def.tm,
            .tn = def.tn,
            .nbuf = def.nbuf,
            .pad = 0,
            .swizzle = true,
            .b_rot = 0,
            .srp_override = def.srp_override,
            .rast_m = null,
            .split_k = def.split_k,
            .k_tailed = true,
            .dtype_a = dtype,
            .dtype_b = dtype,
            .dtype_acc = .f32,
            .dtype_out = .f16,
        };

        const vgpr_estimate = @max(@as(u32, 1), def.base_vgprs + def.decoder.extraVgprs());
        const occ = calcWave32Occupancy(target, vgpr_estimate);
        const waves = @max(@as(u32, 1), threads / target.wave_size);
        const mma_op: MmaOp = switch (def.kind) {
            .gemv => if (dtype == .f16 or (def.decoder.scheme == .mxfp4 and !def.decoder.use_sdot4)) .dot2_f16 else .dot4_i8,
            .gemm => if (dtype == .i4)
                (if (def.decoder.scheme == .mxfp4 and !def.decoder.use_sdot4)
                    (if (target.has_wmma_f16 and prob.bm >= 32 and prob.bn >= 32 and prob.bk >= 16) .wmma_f16 else .dot2_f16)
                else
                    (if (target.has_wmma_i8 and prob.bm >= 32 and prob.bn >= 32 and prob.bk >= 16) .wmma_i8 else .dot4_i8))
            else
                selectMmaOp(prob, target) catch .dot4_i8,
        };

        const waves_per_cu_cap = occ.waves_per_simd * target.simds_per_cu;
        const max_blocks_by_waves = @max(@as(u32, 1), waves_per_cu_cap / waves);
        const lds_gran = @max(@as(u32, 1), target.lds_alloc_granule);
        const alloc_lds = if (lds_bytes == 0) 0 else ((lds_bytes + lds_gran - 1) / lds_gran) * lds_gran;
        const max_blocks_by_lds = if (alloc_lds == 0)
            max_blocks_by_waves
        else
            @max(@as(u32, 1), target.lds_per_cu_bytes / alloc_lds);
        const max_blocks_per_cu = @min(max_blocks_by_waves, max_blocks_by_lds);
        const min_blocks_per_cu: u32 = if (max_blocks_per_cu >= 2 and occ.vgpr_alloc <= 128 and lds_bytes <= 32768) 2 else 1;
        const waves_needed_per_simd = @max(@as(u32, 1), (min_blocks_per_cu * waves + target.simds_per_cu - 1) / target.simds_per_cu);
        const max_vgprs_bound = @min(@as(u32, 256), target.vgprs_per_simd / waves_needed_per_simd);
        const cache_policy = planCachePolicy(target, prob, m, n, k, num_cus, dtype.elemBytes());

        const mwaves: u32 = @min(@as(u32, 2), waves);
        const nwaves: u32 = @max(@as(u32, 1), waves / mwaves);
        const wm: u32 = @max(@as(u32, 1), (prob.bm / mwaves) / 16);
        const wn: u32 = @max(@as(u32, 1), (prob.bn / nwaves) / 16);

        try scheds.append(allocator, .{
            .problem = prob,
            .target = target,
            .mma_op = mma_op,
            .threads = threads,
            .waves = waves,
            .mwaves = mwaves,
            .nwaves = nwaves,
            .wm = wm,
            .wn = wn,
            .srp = @max(@as(u32, 1), def.srp_override),
            .lds_stride_elems = def.bk,
            .stage_bytes = lds_bytes / @max(@as(u32, 1), def.nbuf),
            .lds_bytes = lds_bytes,
            .bank_conflict_free = true,
            .vgpr_estimate = vgpr_estimate,
            .vgpr_alloc = occ.vgpr_alloc,
            .max_vgprs_bound = max_vgprs_bound,
            .waves_per_simd = occ.waves_per_simd,
            .min_blocks_per_cu = min_blocks_per_cu,
            .max_blocks_per_cu = max_blocks_per_cu,
            .cache_policy = cache_policy,
            .isa_manifest = .{
                .kernel_name = def.name,
                .max_vgprs = max_vgprs_bound,
                .require_insns = requireInsnsForMma(mma_op),
                .forbid_insns = &DEFAULT_FORBID_INSNS,
                .min_waves_per_simd = occ.waves_per_simd,
                .lds_bytes = lds_bytes,
            },
            .quant = def.decoder,
            .epilogue = .{},
        });
    }

    return .{
        .schedules = try scheds.toOwnedSlice(allocator),
        .names = try allocator.alloc([]u8, 0),
        .enumerated = enumerated,
    };
}

fn candidateLessThan(_: void, a: ParetoCandidate, b: ParetoCandidate) bool {
    if (a.metrics.est_score != b.metrics.est_score) {
        return a.metrics.est_score > b.metrics.est_score;
    }
    if (a.metrics.effective_waves_per_simd != b.metrics.effective_waves_per_simd) {
        return a.metrics.effective_waves_per_simd > b.metrics.effective_waves_per_simd;
    }
    if (a.metrics.vgpr_headroom_to_cliff != b.metrics.vgpr_headroom_to_cliff) {
        return a.metrics.vgpr_headroom_to_cliff > b.metrics.vgpr_headroom_to_cliff;
    }
    if (a.metrics.lds_bytes != b.metrics.lds_bytes) {
        return a.metrics.lds_bytes < b.metrics.lds_bytes;
    }
    if (a.schedule.quant.uniform_cid != b.schedule.quant.uniform_cid) {
        return a.schedule.quant.uniform_cid > b.schedule.quant.uniform_cid;
    }
    return std.mem.lessThan(u8, a.schedule.problem.name, b.schedule.problem.name);
}

pub fn paretoPrune(allocator: std.mem.Allocator, candidates: []const ParetoCandidate) ![]ParetoCandidate {
    var frontier: std.ArrayList(ParetoCandidate) = .empty;
    errdefer frontier.deinit(allocator);

    for (candidates, 0..) |cand, i| {
        var is_dom = false;
        for (candidates, 0..) |other, j| {
            if (i != j and dominates(other, cand)) {
                is_dom = true;
                break;
            }
        }
        if (!is_dom) {
            try frontier.append(allocator, cand);
        }
    }

    std.mem.sort(ParetoCandidate, frontier.items, {}, candidateLessThan);
    for (frontier.items, 0..) |*item, idx| {
        item.rank = @intCast(idx + 1);
    }
    return frontier.toOwnedSlice(allocator);
}

pub const MAX_AQL_CHAIN_M: u32 = 64;
pub const AQL_CHAIN_MAX_WINDOW_BP: u32 = 10_000;

pub const AqlChainStageSpec = struct {
    grid_ctas: u32,
    block_threads: u32,
    lds_bytes: u32 = 0,
    vgprs: u32 = 64,
    m_tokens: u32 = 1,
    has_chain_variant: bool = true,
    is_parallel: bool = false,
};

pub const AqlChainStepDecision = struct {
    use_chain: bool,
    clear_barrier: bool,
    resident_ctas_cap: u32,
    stage_load_bp: u32,
    window_load_bp: u32,
    reason: []const u8,
};

/// Maximum simultaneously resident CTAs across all CUs of `target`.
/// Mirrors `hal.maxResidentCtasForKernel` for compile-time KIR occupancy proofs.
pub fn maxResidentCtasForStage(
    target: TargetSpec,
    cu_count_opt: ?u32,
    block_threads: u32,
    lds_bytes: u32,
    vgprs: u32,
) u32 {
    if (block_threads == 0) return 0;
    const cus = cu_count_opt orelse target.default_cus;
    if (cus == 0) return 0;
    const wave_sz = @max(@as(u32, 1), target.wave_size);
    const block_waves = (block_threads + wave_sz - 1) / wave_sz;
    const occ = calcWave32Occupancy(target, vgprs);
    const waves_per_cu = occ.waves_per_simd * target.simds_per_cu;
    const ctas_by_waves = waves_per_cu / @max(@as(u32, 1), block_waves);
    const lds_gran = @max(@as(u32, 1), target.lds_alloc_granule);
    const alloc_lds = if (lds_bytes == 0) 0 else ((lds_bytes + lds_gran - 1) / lds_gran) * lds_gran;
    const ctas_by_lds = if (alloc_lds == 0)
        ctas_by_waves
    else
        target.lds_per_cu_bytes / alloc_lds;
    const ctas_per_cu = @min(ctas_by_waves, ctas_by_lds);
    return ctas_per_cu * cus;
}

/// Evaluates whether a kernel dispatch can participate in barrier-free AQL
/// chaining (`hix2_aql_chain`) without risking CU residency deadlock.
pub fn planAqlChainWindowStep(
    target: TargetSpec,
    cu_count_opt: ?u32,
    enabled: bool,
    cur_window_load_bp: u32,
    has_open_window: bool,
    stage: AqlChainStageSpec,
) AqlChainStepDecision {
    const cap = maxResidentCtasForStage(
        target,
        cu_count_opt,
        stage.block_threads,
        stage.lds_bytes,
        stage.vgprs,
    );
    if (!enabled) {
        return .{
            .use_chain = false,
            .clear_barrier = stage.is_parallel,
            .resident_ctas_cap = cap,
            .stage_load_bp = 0,
            .window_load_bp = 0,
            .reason = "disabled",
        };
    }
    if (!stage.has_chain_variant) {
        return .{
            .use_chain = false,
            .clear_barrier = stage.is_parallel,
            .resident_ctas_cap = cap,
            .stage_load_bp = 0,
            .window_load_bp = 0,
            .reason = "no_chain_variant",
        };
    }
    if (stage.m_tokens == 0 or stage.m_tokens > MAX_AQL_CHAIN_M) {
        return .{
            .use_chain = false,
            .clear_barrier = stage.is_parallel,
            .resident_ctas_cap = cap,
            .stage_load_bp = 0,
            .window_load_bp = 0,
            .reason = "m_out_of_range",
        };
    }
    if (stage.grid_ctas == 0 or cap == 0 or stage.grid_ctas > cap) {
        return .{
            .use_chain = false,
            .clear_barrier = stage.is_parallel,
            .resident_ctas_cap = cap,
            .stage_load_bp = 0,
            .window_load_bp = 0,
            .reason = "grid_exceeds_resident_cap",
        };
    }
    const stage_bp = ((stage.grid_ctas * AQL_CHAIN_MAX_WINDOW_BP) + cap - 1) / cap;
    if (has_open_window and (cur_window_load_bp + stage_bp <= AQL_CHAIN_MAX_WINDOW_BP)) {
        return .{
            .use_chain = true,
            .clear_barrier = true,
            .resident_ctas_cap = cap,
            .stage_load_bp = stage_bp,
            .window_load_bp = cur_window_load_bp + stage_bp,
            .reason = "chained_in_window",
        };
    }
    return .{
        .use_chain = true,
        .clear_barrier = false,
        .resident_ctas_cap = cap,
        .stage_load_bp = stage_bp,
        .window_load_bp = stage_bp,
        .reason = if (has_open_window) "window_overflow_barrier_split" else "window_head_barrier",
    };
}

// ---------------------------------------------------------------------------
// Work-centric Stream-K GEMM decomposition planner (K2 P1)
// ---------------------------------------------------------------------------

pub const StreamKEpilogueMode = enum {
    /// Full output tiles only; zero cross-CTA reduction or spin-wait barriers.
    data_parallel,
    /// Non-spinning, wait-free atomic-epilogue partial reduction.
    /// Safe under arbitrary scheduling order and dynamic `SET_CU_MASK`.
    split_k_atomic,
    /// Cooperative Stream-K barrier reduction.
    /// Only emitted when `!cu_mask_restricted` and `max_concurrent_wgs >= stream_k_ctas`.
    stream_k_barrier,
};

pub const StreamKGemmPlan = struct {
    mode: StreamKEpilogueMode,
    full_cu_count: u32,
    active_cu_count: u32,
    max_concurrent_wgs: u32,
    m_tiles: u32,
    n_tiles: u32,
    k_tiles: u32,
    total_output_tiles: u64,
    total_k_iters: u64,
    full_output_tiles: u64,
    split_output_tiles: u64,
    dp_tiles: u64,
    sk_tiles: u64,
    stream_k_ctas: u32,
    data_parallel_ctas: u32,
    total_ctas: u32,
    iters_per_sk_cta_min: u64,
    iters_per_sk_cta_max: u64,
    data_parallel_waves: u32,
    tail_wave_tiles: u64,
    cu_mask_restricted: bool,
    barrier_safe: bool,
    deadlock_guard_triggered: bool,
    split_k_factor: u32,
    cu_fill_dp: f64,
    cu_fill_sk: f64,
};

pub const StreamKGemmRange = struct {
    cta_id: u32,
    tile_begin: u64,
    tile_end: u64,
    iter_begin: u64,
    iter_end: u64,
    is_split: bool,
};

/// Deterministic work-centric Stream-K GEMM decomposition derived strictly from
/// `TargetSpec.default_cus` (or `full_cu_opt`) and live `SET_CU_MASK` `active_cu_opt`.
/// Never emits `.stream_k_barrier` when `active_cu_count < full_cu_count` or
/// `max_concurrent_wgs < stream_k_ctas`.
pub fn planStreamKGemm(
    target: TargetSpec,
    m_tiles: u32,
    n_tiles: u32,
    k_tiles: u32,
    full_cu_opt: ?u32,
    active_cu_opt: ?u32,
    max_concurrent_wgs_opt: ?u32,
    allow_barrier: bool,
) StreamKGemmPlan {
    const full_cus = full_cu_opt orelse target.default_cus;
    const active_cus = if (active_cu_opt) |a| @min(full_cus, a) else full_cus;
    const cu_mask_restricted = active_cus < full_cus;
    const max_wgs: u32 = max_concurrent_wgs_opt orelse active_cus;

    const total_tiles: u64 = @as(u64, m_tiles) * @as(u64, n_tiles);
    const total_iters: u64 = total_tiles * @as(u64, k_tiles);

    if (full_cus == 0 or active_cus == 0 or m_tiles == 0 or n_tiles == 0 or k_tiles == 0) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = max_wgs,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = 0,
            .split_output_tiles = 0,
            .dp_tiles = 0,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = 0,
            .total_ctas = 0,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = 0,
            .tail_wave_tiles = 0,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = false,
            .deadlock_guard_triggered = false,
            .split_k_factor = 1,
            .cu_fill_dp = 0.0,
            .cu_fill_sk = 0.0,
        };
    }

    const active_cus_u64: u64 = active_cus;
    const dp_waves_u64: u64 = (total_tiles + active_cus_u64 - 1) / active_cus_u64;
    const dp_waves: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), dp_waves_u64));
    const tail_rem: u64 = total_tiles % active_cus_u64;
    const cu_fill_dp = roundTo(
        @as(f64, @floatFromInt(total_tiles)) / @as(f64, @floatFromInt(dp_waves_u64 * active_cus_u64)),
        1_000_000.0,
    );
    const dp_ctas: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), total_tiles));

    if ((tail_rem == 0 and total_tiles >= active_cus_u64) or k_tiles == 1) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = max_wgs,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = total_tiles,
            .split_output_tiles = 0,
            .dp_tiles = total_tiles,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = dp_ctas,
            .total_ctas = dp_ctas,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = dp_waves,
            .tail_wave_tiles = tail_rem,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = !cu_mask_restricted and max_wgs >= active_cus,
            .deadlock_guard_triggered = false,
            .split_k_factor = 1,
            .cu_fill_dp = cu_fill_dp,
            .cu_fill_sk = cu_fill_dp,
        };
    }

    if (max_wgs == 0) {
        return .{
            .mode = .data_parallel,
            .full_cu_count = full_cus,
            .active_cu_count = active_cus,
            .max_concurrent_wgs = 0,
            .m_tiles = m_tiles,
            .n_tiles = n_tiles,
            .k_tiles = k_tiles,
            .total_output_tiles = total_tiles,
            .total_k_iters = total_iters,
            .full_output_tiles = total_tiles,
            .split_output_tiles = 0,
            .dp_tiles = total_tiles,
            .sk_tiles = 0,
            .stream_k_ctas = 0,
            .data_parallel_ctas = dp_ctas,
            .total_ctas = dp_ctas,
            .iters_per_sk_cta_min = 0,
            .iters_per_sk_cta_max = 0,
            .data_parallel_waves = dp_waves,
            .tail_wave_tiles = tail_rem,
            .cu_mask_restricted = cu_mask_restricted,
            .barrier_safe = false,
            .deadlock_guard_triggered = allow_barrier,
            .split_k_factor = 1,
            .cu_fill_dp = cu_fill_dp,
            .cu_fill_sk = cu_fill_dp,
        };
    }

    const full_dp_waves: u64 = total_tiles / active_cus_u64;
    const dp_tiles: u64 = if (full_dp_waves >= 2) (full_dp_waves - 1) * active_cus_u64 else 0;
    const sk_tiles: u64 = total_tiles - dp_tiles;
    const k_u64: u64 = k_tiles;
    const sk_iters: u64 = sk_tiles * k_u64;
    const sk_ctas: u32 = @intCast(@min(active_cus_u64, sk_iters));
    const sk_ctas_u64: u64 = sk_ctas;

    const iters_min: u64 = sk_iters / sk_ctas_u64;
    const iters_max: u64 = (sk_iters + sk_ctas_u64 - 1) / sk_ctas_u64;

    var split_sk_tiles: u64 = 0;
    var has_last_split = false;
    var last_split_tile: u64 = 0;
    var cur_tile_splits: u32 = 1;
    var max_splits_per_tile: u32 = 1;

    var c: u64 = 1;
    while (c < sk_ctas_u64) : (c += 1) {
        const b: u64 = @intCast((@as(u128, c) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
        if (b % k_u64 != 0) {
            const t_idx = b / k_u64;
            if (!has_last_split or t_idx != last_split_tile) {
                split_sk_tiles += 1;
                has_last_split = true;
                last_split_tile = t_idx;
                cur_tile_splits = 2;
            } else {
                cur_tile_splits += 1;
            }
            if (cur_tile_splits > max_splits_per_tile) max_splits_per_tile = cur_tile_splits;
        }
    }

    const full_output_tiles = dp_tiles + (sk_tiles - split_sk_tiles);
    const needs_cross_cta_sync = split_sk_tiles > 0;
    const barrier_safe = !cu_mask_restricted and (max_wgs >= sk_ctas);

    const mode: StreamKEpilogueMode = if (!needs_cross_cta_sync)
        .data_parallel
    else if (allow_barrier and barrier_safe)
        .stream_k_barrier
    else
        .split_k_atomic;

    const deadlock_guard_triggered = allow_barrier and needs_cross_cta_sync and !barrier_safe;
    const dp_ctas_out: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), dp_tiles));
    const total_ctas_out: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), @as(u64, dp_ctas_out) + @as(u64, sk_ctas)));

    const sk_rounds: u64 = (dp_tiles / active_cus_u64) + 1;
    const ideal_sk_iters: u64 = dp_tiles * k_u64 + sk_ctas_u64 * iters_max;
    const cu_fill_sk = roundTo(
        @as(f64, @floatFromInt(total_iters)) / @as(f64, @floatFromInt(@max(ideal_sk_iters, sk_rounds * active_cus_u64 * iters_min))),
        1_000_000.0,
    );

    return .{
        .mode = mode,
        .full_cu_count = full_cus,
        .active_cu_count = active_cus,
        .max_concurrent_wgs = max_wgs,
        .m_tiles = m_tiles,
        .n_tiles = n_tiles,
        .k_tiles = k_tiles,
        .total_output_tiles = total_tiles,
        .total_k_iters = total_iters,
        .full_output_tiles = full_output_tiles,
        .split_output_tiles = split_sk_tiles,
        .dp_tiles = dp_tiles,
        .sk_tiles = sk_tiles,
        .stream_k_ctas = if (needs_cross_cta_sync) sk_ctas else 0,
        .data_parallel_ctas = if (needs_cross_cta_sync) dp_ctas_out else total_ctas_out,
        .total_ctas = total_ctas_out,
        .iters_per_sk_cta_min = iters_min,
        .iters_per_sk_cta_max = iters_max,
        .data_parallel_waves = dp_waves,
        .tail_wave_tiles = tail_rem,
        .cu_mask_restricted = cu_mask_restricted,
        .barrier_safe = barrier_safe,
        .deadlock_guard_triggered = deadlock_guard_triggered,
        .split_k_factor = if (needs_cross_cta_sync) max_splits_per_tile else 1,
        .cu_fill_dp = cu_fill_dp,
        .cu_fill_sk = cu_fill_sk,
    };
}

/// Derive a Stream-K decomposition directly from `(m, n, k)` and `TileProblem` tile sizes.
pub fn planStreamKGemmForProblem(
    target: TargetSpec,
    problem: TileProblem,
    m: u32,
    n: u32,
    k: u32,
    full_cu_opt: ?u32,
    active_cu_opt: ?u32,
    max_concurrent_wgs_opt: ?u32,
    allow_barrier: bool,
) StreamKGemmPlan {
    const m_tiles: u32 = if (m == 0 or problem.bm == 0) 0 else (m + problem.bm - 1) / problem.bm;
    const n_tiles: u32 = if (n == 0 or problem.bn == 0) 0 else (n + problem.bn - 1) / problem.bn;
    const k_tiles: u32 = if (k == 0 or problem.bk == 0) 0 else (k + problem.bk - 1) / problem.bk;
    return planStreamKGemm(target, m_tiles, n_tiles, k_tiles, full_cu_opt, active_cu_opt, max_concurrent_wgs_opt, allow_barrier);
}

/// Derive a Stream-K decomposition using solved `KernelSchedule` VGPR/LDS occupancy
/// to bound `max_concurrent_wgs = active_cu_count * sc.max_blocks_per_cu`.
pub fn planStreamKGemmFromSchedule(
    sc: KernelSchedule,
    m: u32,
    n: u32,
    k: u32,
    full_cu_opt: ?u32,
    active_cu_opt: ?u32,
    allow_barrier: bool,
) StreamKGemmPlan {
    const full_cus = full_cu_opt orelse sc.target.default_cus;
    const active_cus = if (active_cu_opt) |a| @min(full_cus, a) else full_cus;
    const max_wgs: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), @as(u64, active_cus) * @as(u64, sc.max_blocks_per_cu)));
    return planStreamKGemmForProblem(sc.target, sc.problem, m, n, k, full_cus, active_cus, max_wgs, allow_barrier);
}

/// Return the exact deterministic `(tile_begin..tile_end, iter_begin..iter_end)` range
/// assigned to Stream-K CTA `sk_cta_idx`.
pub fn streamKGemmRange(plan: StreamKGemmPlan, sk_cta_idx: u32) ?StreamKGemmRange {
    if (plan.stream_k_ctas == 0 or sk_cta_idx >= plan.stream_k_ctas) return null;
    const k_u64: u64 = plan.k_tiles;
    const sk_iters: u64 = plan.sk_tiles * k_u64;
    const sk_ctas_u64: u64 = plan.stream_k_ctas;
    const idx: u64 = sk_cta_idx;
    const iter_begin: u64 = @intCast((@as(u128, idx) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
    const iter_end: u64 = @intCast((@as(u128, idx + 1) * @as(u128, sk_iters)) / @as(u128, sk_ctas_u64));
    const tile_begin: u64 = plan.dp_tiles + iter_begin / k_u64;
    const tile_end: u64 = plan.dp_tiles + (iter_end + k_u64 - 1) / k_u64;
    return .{
        .cta_id = sk_cta_idx,
        .tile_begin = tile_begin,
        .tile_end = tile_end,
        .iter_begin = plan.dp_tiles * k_u64 + iter_begin,
        .iter_end = plan.dp_tiles * k_u64 + iter_end,
        .is_split = (iter_begin % k_u64 != 0) or (iter_end % k_u64 != 0),
    };
}

// ---------------------------------------------------------------------------
// Stream-K GEMM planner unit tests
// ---------------------------------------------------------------------------

fn verifyStreamKGemmCoverage(plan: StreamKGemmPlan) !void {
    if (plan.total_ctas == 0) {
        try std.testing.expectEqual(@as(u64, 0), plan.full_output_tiles);
        try std.testing.expectEqual(@as(u64, 0), plan.split_output_tiles);
        try std.testing.expectEqual(@as(u32, 0), plan.stream_k_ctas);
        return;
    }
    try std.testing.expectEqual(plan.total_output_tiles, plan.full_output_tiles + plan.split_output_tiles);
    try std.testing.expectEqual(plan.total_output_tiles, plan.dp_tiles + plan.sk_tiles);
    try std.testing.expect(plan.iters_per_sk_cta_max - plan.iters_per_sk_cta_min <= 1);
    if (plan.cu_mask_restricted or plan.max_concurrent_wgs < plan.stream_k_ctas) {
        try std.testing.expect(plan.mode != .stream_k_barrier);
    }
    if (plan.stream_k_ctas == 0) return;

    const k_u64: u64 = plan.k_tiles;
    var cursor: u64 = plan.dp_tiles * k_u64;
    for (0..plan.stream_k_ctas) |ci| {
        const r = streamKGemmRange(plan, @intCast(ci)).?;
        try std.testing.expectEqual(cursor, r.iter_begin);
        try std.testing.expect(r.iter_end > r.iter_begin);
        const span = r.iter_end - r.iter_begin;
        try std.testing.expect(span >= plan.iters_per_sk_cta_min);
        try std.testing.expect(span <= plan.iters_per_sk_cta_max);
        cursor = r.iter_end;
    }
    try std.testing.expectEqual(plan.total_k_iters, cursor);
    try std.testing.expect(streamKGemmRange(plan, plan.stream_k_ctas) == null);
}

test "planStreamKGemm partitions across 36/72/96 and odd CU counts eliminating tail waves" {
    const t36 = targets.specFor(.gfx1011);
    const t72 = targets.specFor(.gfx1030);
    const t96 = targets.specFor(.gfx1100);

    for ([_]TargetSpec{ t36, t72, t96 }) |t| {
        const cus = t.default_cus;
        // Exact multiple of CU count -> pure data-parallel, zero split overhead.
        const exact = planStreamKGemm(t, 2, cus, 64, null, null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, exact.mode);
        try std.testing.expectEqual(@as(u64, 0), exact.split_output_tiles);
        try std.testing.expectEqual(@as(u32, 0), exact.stream_k_ctas);
        try std.testing.expectEqual(@as(u32, 1), exact.split_k_factor);
        try verifyStreamKGemmCoverage(exact);

        // One-tile tail wave (cus + 1 tiles) -> hybrid Stream-K beats DP fill drastically.
        const tail1 = planStreamKGemm(t, 1, cus + 1, 64, null, null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.stream_k_barrier, tail1.mode);
        try std.testing.expect(!tail1.deadlock_guard_triggered);
        try std.testing.expectEqual(cus, tail1.stream_k_ctas);
        try std.testing.expect(tail1.cu_fill_sk > tail1.cu_fill_dp + 0.35);
        try verifyStreamKGemmCoverage(tail1);

        // Two waves + 1 tail tile peels exactly 1 full DP wave.
        const wave2_tail = planStreamKGemm(t, 1, 2 * cus + 1, 64, null, null, null, true);
        try std.testing.expectEqual(@as(u64, cus), wave2_tail.dp_tiles);
        try std.testing.expectEqual(@as(u64, cus + 1), wave2_tail.sk_tiles);
        try std.testing.expect(wave2_tail.cu_fill_sk > wave2_tail.cu_fill_dp);
        try verifyStreamKGemmCoverage(wave2_tail);
    }

    // Odd / non-multiple CU counts and odd (M, N, K) tile shapes.
    for ([_]u32{ 13, 37, 53, 60 }) |odd_cus| {
        const p = planStreamKGemm(t72, 7, 11, 19, odd_cus, null, null, false);
        try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, p.mode);
        try std.testing.expectEqual(odd_cus, p.active_cu_count);
        try std.testing.expect(!p.deadlock_guard_triggered);
        try verifyStreamKGemmCoverage(p);
    }
}

test "planStreamKGemm enforces deadlock-safety guard under SET_CU_MASK and low residency" {
    const cases = [_]struct { target: TargetSpec, active_cus: u32, m: u32, n: u32, k: u32 }{
        .{ .target = targets.specFor(.gfx1011), .active_cus = 18, .m = 1, .n = 19, .k = 64 },
        .{ .target = targets.specFor(.gfx1030), .active_cus = 24, .m = 1, .n = 25, .k = 64 },
        .{ .target = targets.specFor(.gfx1100), .active_cus = 48, .m = 1, .n = 49, .k = 64 },
    };

    for (cases) |tc| {
        const p = planStreamKGemm(tc.target, tc.m, tc.n, tc.k, null, tc.active_cus, tc.active_cus, true);
        try std.testing.expect(p.cu_mask_restricted);
        try std.testing.expect(!p.barrier_safe);
        try std.testing.expect(p.deadlock_guard_triggered);
        try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, p.mode);
        try std.testing.expectEqual(tc.active_cus, p.stream_k_ctas);
        try verifyStreamKGemmCoverage(p);
    }

    // Unrestricted CU mask, but max_concurrent_wgs < stream_k_ctas -> guard triggers.
    const low_res = planStreamKGemm(targets.specFor(.gfx1030), 1, 73, 64, null, null, 36, true);
    try std.testing.expect(!low_res.cu_mask_restricted);
    try std.testing.expect(!low_res.barrier_safe);
    try std.testing.expect(low_res.deadlock_guard_triggered);
    try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, low_res.mode);
    try verifyStreamKGemmCoverage(low_res);

    // Zero resident WG cap -> deterministic fallback to data_parallel.
    const zero_res = planStreamKGemm(targets.specFor(.gfx1030), 1, 73, 64, null, null, 0, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, zero_res.mode);
    try std.testing.expect(zero_res.deadlock_guard_triggered);
    try std.testing.expectEqual(@as(u32, 0), zero_res.stream_k_ctas);
}

test "planStreamKGemm handles zero tiles, k_tiles=1, active_cus=0, and schedule integration" {
    const t72 = targets.specFor(.gfx1030);
    for ([_][3]u32{ .{ 0, 8, 64 }, .{ 8, 0, 64 }, .{ 8, 8, 0 } }) |dims| {
        const z = planStreamKGemm(t72, dims[0], dims[1], dims[2], null, null, null, true);
        try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, z.mode);
        try std.testing.expectEqual(@as(u32, 0), z.total_ctas);
        try verifyStreamKGemmCoverage(z);
    }

    const no_cus = planStreamKGemm(t72, 4, 4, 64, null, 0, null, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, no_cus.mode);
    try std.testing.expectEqual(@as(u32, 0), no_cus.total_ctas);
    try std.testing.expect(no_cus.cu_mask_restricted);

    const k1 = planStreamKGemm(t72, 1, 73, 1, null, null, null, true);
    try std.testing.expectEqual(StreamKEpilogueMode.data_parallel, k1.mode);
    try std.testing.expectEqual(@as(u32, 0), k1.stream_k_ctas);
    try std.testing.expectEqual(@as(u32, 73), k1.data_parallel_ctas);
    try verifyStreamKGemmCoverage(k1);

    const prob = TileProblem{ .name = "sk_sched", .bm = 64, .bn = 64, .bk = 64, .tm = 8, .tn = 4 };
    const sc = try solveSchedule(prob, t72, .{});
    const sp = planStreamKGemmFromSchedule(sc, 64, 64 * 73, 64 * 64, null, null, true);
    try std.testing.expectEqual(StreamKEpilogueMode.stream_k_barrier, sp.mode);
    try std.testing.expectEqual(@as(u32, 72) * sc.max_blocks_per_cu, sp.max_concurrent_wgs);
    try verifyStreamKGemmCoverage(sp);

    const sp_masked = planStreamKGemmFromSchedule(sc, 64, 64 * 25, 64 * 64, null, 24, true);
    try std.testing.expectEqual(StreamKEpilogueMode.split_k_atomic, sp_masked.mode);
    try std.testing.expect(sp_masked.deadlock_guard_triggered);
    try verifyStreamKGemmCoverage(sp_masked);
}
