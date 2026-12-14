"""VGPR, LDS, occupancy, MMA, and L1/L2/L3 cache solver for HIX2-KIR."""

from __future__ import annotations

import json
from pathlib import Path

from ir import (
    CachePolicy,
    EpilogueDAG,
    IsaConstraint,
    KernelSchedule,
    QuantDecoderSpec,
    TargetSpec,
    TileProblem,
)

DEFAULT_TARGETS_PATH = Path(__file__).with_name("targets.json")
DEFAULT_FORBID_INSNS = (
    r"\bs_atomic_",
    r"\bbuffer_wbinvl1\b",
    r"\bv_movrel",
    r"flat_load_|flat_store_",
)


def load_targets(path: Path = DEFAULT_TARGETS_PATH) -> dict[str, TargetSpec]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, TargetSpec] = {}
    for row in raw["targets"]:
        spec = TargetSpec(
            name=row["name"],
            family=row["family"],
            default_cus=int(row["default_cus"]),
            wave_size=int(row["wave_size"]),
            simds_per_cu=int(row["simds_per_cu"]),
            vgprs_per_simd=int(row["vgprs_per_simd"]),
            vgpr_granule=int(row["vgpr_granule"]),
            max_waves_per_simd=int(row["max_waves_per_simd"]),
            lds_per_cu_bytes=int(row["lds_per_cu_bytes"]),
            lds_banks=int(row["lds_banks"]),
            l0_kb=int(row["l0_kb"]),
            l1_kb=int(row["l1_kb"]),
            l2_mb=int(row["l2_mb"]),
            l3_infinity_cache_mb=int(row["l3_infinity_cache_mb"]),
            cache_line_bytes=int(row["cache_line_bytes"]),
            has_dot4_i8=bool(row["has_dot4_i8"]),
            has_dot8_i4=bool(row.get("has_dot8_i4", False)),
            has_dot2_f16=bool(row["has_dot2_f16"]),
            has_wmma_f16=bool(row["has_wmma_f16"]),
            has_wmma_bf16=bool(row["has_wmma_bf16"]),
            has_wmma_i8=bool(row["has_wmma_i8"]),
            has_wmma_i4=bool(row["has_wmma_i4"]),
            wmma_mnk=tuple(int(x) for x in row["wmma_mnk"]),
        )
        out[spec.name] = spec
    return out


def calc_wave32_occupancy(target: TargetSpec, vgprs: int) -> tuple[int, int]:
    gran = target.vgpr_granule
    vgpr_alloc = max(gran, ((max(1, vgprs) + gran - 1) // gran) * gran)
    waves_per_simd = min(target.max_waves_per_simd, target.vgprs_per_simd // vgpr_alloc)
    return vgpr_alloc, waves_per_simd


def select_mma_op(problem: TileProblem, target: TargetSpec) -> str:
    da = problem.dtype_a
    if da == "f16":
        if target.has_wmma_f16 and problem.bm >= 32 and problem.bn >= 32 and problem.bk >= 16:
            return "wmma_f16"
        if target.has_dot2_f16:
            return "dot2_f16"
    elif da == "bf16" and target.has_wmma_bf16 and problem.bm >= 32 and problem.bn >= 32:
        return "wmma_bf16"
    elif da == "i8":
        if target.has_wmma_i8 and problem.bm >= 32 and problem.bn >= 32 and problem.bk >= 16:
            return "wmma_i8"
        if target.has_dot4_i8:
            return "dot4_i8"
    elif da == "i4":
        if target.has_wmma_i4 and problem.bm >= 32 and problem.bn >= 32:
            return "wmma_i4"
        if target.has_dot8_i4:
            return "dot8_i4"
    raise ValueError(f"Unsupported MMA dtype={da!r} for target={target.name}")


def verify_lds_layout(
    problem: TileProblem,
    target: TargetSpec,
    elem_bytes: int = 2,
) -> tuple[int, int, int, int, bool]:
    """Return (srp, lds_stride_elems, stage_bytes, lds_bytes, bank_conflict_free)."""
    tx = problem.bn // problem.tn
    ty = problem.bm // problem.tm
    cpr = problem.bk // 8
    srp = problem.srp_override if problem.srp_override > 0 else (max(1, 8 // cpr) if cpr <= 8 else 1)
    ld = problem.bk + problem.pad
    stage_bytes = (problem.bm * ld + problem.bn * ld) * elem_bytes
    lds_bytes = problem.nbuf * stage_bytes

    if problem.swizzle:
        bank_free = (
            problem.pad == 0
            and cpr in (2, 4, 8)
            and (tx % 8 == 0)
            and (ty % 8 == 0)
            and (ld % 8 == 0)
        )
    else:
        stride_banks = (ld * elem_bytes) // 4
        bank_free = problem.pad > 0 and (stride_banks % target.lds_banks != 0)

    if lds_bytes > target.lds_per_cu_bytes:
        raise ValueError(
            f"{problem.name}: LDS {lds_bytes}B exceeds {target.name} {target.lds_per_cu_bytes}B/CU"
        )
    return srp, ld, stage_bytes, lds_bytes, bank_free


def estimate_vgprs(
    problem: TileProblem,
    target: TargetSpec,
    mma_op: str,
    srp: int,
    epilogue: EpilogueDAG,
    quant: QuantDecoderSpec,
) -> int:
    tx = problem.bn // problem.tn
    ty = problem.bm // problem.tm
    threads = tx * ty
    waves = threads // target.wave_size
    mwaves = 4 if (waves == 8 and problem.bm >= problem.bn) else 2
    nwaves = waves // mwaves
    wm = (problem.bm // mwaves) // 16
    wn = (problem.bn // nwaves) // 16

    cpr = problem.bk // 8
    a_per_t = (problem.bm * cpr + threads - 1) // threads
    b_per_t = (problem.bn * cpr + threads - 1) // threads
    prefetch_vgprs = (a_per_t + b_per_t) * 4
    addr_vgprs = a_per_t + b_per_t + 12

    if mma_op.startswith("wmma_"):
        acc_vgprs = wm * wn * 8
        frag_vgprs = wm * 8 + 8
    else:
        kstep = 8 if problem.srp_override > 0 else 4
        nd = kstep // 2
        acc_vgprs = problem.tm * problem.tn
        frag_vgprs = (problem.tm + problem.tn) * nd

    # Double-buffered K-loop overlaps prefetch vector registers with LDS fragments.
    live_pipe = max(prefetch_vgprs, frag_vgprs) + min(prefetch_vgprs, frag_vgprs) // 2
    est = acc_vgprs + live_pipe + addr_vgprs + epilogue.extra_vgprs + quant.extra_vgprs
    return est


def plan_cache_policy(
    target: TargetSpec,
    problem: TileProblem,
    m: int = 512,
    n: int = 2048,
    k: int = 4096,
    num_cus: int | None = None,
    elem_bytes: int = 2,
) -> CachePolicy:
    cus = max(1, num_cus if num_cus is not None else target.default_cus)
    ntm = max(1, (m + problem.bm - 1) // problem.bm)
    ntn = max(1, (n + problem.bn - 1) // problem.bn)
    nk = max(1, (k + problem.bk - 1) // problem.bk)

    l1_bytes = target.l1_kb * 1024
    l2_bytes = target.l2_mb * 1024 * 1024
    l3_bytes = target.l3_infinity_cache_mb * 1024 * 1024

    # Choose rasterization group height from problem + LLC budget.
    if problem.rast_m is not None:
        rast_m = problem.rast_m
    elif ntm <= 1:
        rast_m = 0
    else:
        cand = 8 if problem.bm >= 64 else 4
        eff_llc = l3_bytes if l3_bytes > 0 else l2_bytes
        while cand > 2:
            grp_ws = (min(cand, ntm) * problem.bm * k + min(ntn, 8) * problem.bn * k) * elem_bytes
            if grp_ws <= eff_llc:
                break
            cand //= 2
        rast_m = cand

    grp_rows = min(ntm, max(1, rast_m)) * problem.bm
    ws_a = grp_rows * k * elem_bytes
    ws_b = min(n, max(problem.bn, cus * problem.bn // max(1, ntm))) * k * elem_bytes
    working_set_bytes = ws_a + ws_b

    fits_l1 = (problem.bm * problem.bk + problem.bn * problem.bk) * elem_bytes <= l1_bytes
    fits_l2 = working_set_bytes <= l2_bytes
    fits_l3 = (l3_bytes > 0 and working_set_bytes <= l3_bytes) or (l3_bytes == 0 and fits_l2)

    total_weight_bytes = n * k * elem_bytes
    llc_threshold = int((l3_bytes if l3_bytes > 0 else l2_bytes * 2) * 0.75)
    use_slc = total_weight_bytes > llc_threshold and m <= problem.bm

    spatial = ntm * ntn
    rec_sk = 1
    if problem.split_k and spatial < 2 * cus and nk >= 4:
        target_ctas = max(spatial, cus * 2)
        rec_sk = max(1, min(16, nk // 4, (target_ctas + spatial - 1) // spatial))
        # Avoid 4 KiB-aligned K-split channel aliasing on large A footprints.
        while rec_sk > 1 and (m * k * elem_bytes > 4 * 1024 * 1024):
            split_bytes = (k * elem_bytes) // rec_sk
            if split_bytes >= 4096 and (split_bytes & 4095) == 0:
                rec_sk -= 1
            else:
                break

    return CachePolicy(
        rast_m=rast_m,
        use_slc=use_slc,
        use_glc=False,
        use_dlc=(target.family in ("rdna3", "rdna4") and use_slc),
        recommended_split_k=rec_sk,
        working_set_bytes=working_set_bytes,
        fits_l1=fits_l1,
        fits_l2=fits_l2,
        fits_l3=fits_l3,
    )


def solve_schedule(
    problem: TileProblem,
    target: TargetSpec,
    epilogue: EpilogueDAG | None = None,
    quant: QuantDecoderSpec | None = None,
    m: int = 512,
    n: int = 2048,
    k: int = 4096,
    num_cus: int | None = None,
    min_blocks_hint: int | None = None,
) -> KernelSchedule:
    ep = epilogue or EpilogueDAG()
    qd = quant or QuantDecoderSpec()

    if problem.bm % problem.tm != 0 or problem.bn % problem.tn != 0:
        raise ValueError(f"{problem.name}: tile not divisible by thread tile")
    tx = problem.bn // problem.tn
    ty = problem.bm // problem.tm
    threads = tx * ty
    if threads < target.wave_size or threads > 1024 or threads % target.wave_size != 0:
        raise ValueError(f"{problem.name}: invalid block size {threads}")
    waves = threads // target.wave_size
    if waves not in (4, 8):
        raise ValueError(f"{problem.name}: waves={waves} must be 4 or 8")

    mwaves = 4 if (waves == 8 and problem.bm >= problem.bn) else 2
    nwaves = waves // mwaves
    wm = (problem.bm // mwaves) // 16
    wn = (problem.bn // nwaves) // 16

    elem_bytes = 2 if problem.dtype_a in ("f16", "bf16") else 1
    srp, ld, stage_bytes, lds_bytes, bank_free = verify_lds_layout(problem, target, elem_bytes=elem_bytes)
    if not bank_free:
        raise ValueError(f"{problem.name}: LDS layout is not bank-conflict-free")

    mma_op = select_mma_op(problem, target)
    vgpr_est = estimate_vgprs(problem, target, mma_op, srp, ep, qd)
    vgpr_alloc, waves_per_simd = calc_wave32_occupancy(target, vgpr_est)
    if vgpr_est > target.max_vgprs_per_wave:
        raise ValueError(
            f"{problem.name} on {target.name}: vgpr_estimate={vgpr_est} exceeds wave limit {target.max_vgprs_per_wave}"
        )

    waves_per_block = threads // target.wave_size
    waves_per_cu_cap = waves_per_simd * target.simds_per_cu
    max_blocks_by_waves = max(1, waves_per_cu_cap // waves_per_block)
    max_blocks_by_lds = max(1, target.lds_per_cu_bytes // lds_bytes)
    max_blocks_per_cu = min(max_blocks_by_waves, max_blocks_by_lds)

    if min_blocks_hint is not None:
        min_blocks = min(min_blocks_hint, max_blocks_per_cu)
    else:
        min_blocks = 2 if (max_blocks_per_cu >= 2 and vgpr_alloc <= 128 and lds_bytes <= 32768) else 1

    if problem.nbuf == 2 and (2 * stage_bytes > target.lds_per_cu_bytes // min_blocks):
        raise ValueError(
            f"{problem.name} on {target.name}: 2*stage_lds={2*stage_bytes} exceeds lds_per_cu/min_blocks={target.lds_per_cu_bytes // min_blocks}"
        )

    # Max VGPR bound compatible with min_blocks_per_cu without inducing spills.
    waves_needed_per_simd = max(1, (min_blocks * waves_per_block + target.simds_per_cu - 1) // target.simds_per_cu)
    max_vgprs_bound = min(256, target.vgprs_per_simd // waves_needed_per_simd)

    cache_policy = plan_cache_policy(target, problem, m=m, n=n, k=k, num_cus=num_cus, elem_bytes=elem_bytes)

    if mma_op == "wmma_f16":
        req = (r"v_wmma_f32_16x16x16_f16",)
    elif mma_op == "wmma_i8":
        req = (r"v_wmma_i32_16x16x16_iu8",)
    elif mma_op == "dot4_i8":
        req = (r"v_dot4c_i32_i8|v_dot4_i32_i8|v_dot4_i32_iu8",)
    elif mma_op == "dot8_i4":
        req = (r"v_dot8_i32_i4",)
    else:
        req = (r"v_dot2c_f32_f16|v_dot2_f32_f16|v_dot2acc_f32_f16",)

    isa = IsaConstraint(
        kernel_name=problem.name,
        max_vgprs=max_vgprs_bound,
        require_insns=req,
        forbid_insns=DEFAULT_FORBID_INSNS,
        min_waves_per_simd=waves_per_simd,
        lds_bytes=lds_bytes,
    )

    return KernelSchedule(
        problem=problem,
        target=target,
        mma_op=mma_op,
        threads=threads,
        waves=waves,
        mwaves=mwaves,
        nwaves=nwaves,
        wm=wm,
        wn=wn,
        srp=srp,
        lds_stride_elems=ld,
        stage_bytes=stage_bytes,
        lds_bytes=lds_bytes,
        bank_conflict_free=bank_free,
        vgpr_estimate=vgpr_est,
        vgpr_alloc=vgpr_alloc,
        max_vgprs_bound=max_vgprs_bound,
        waves_per_simd=waves_per_simd,
        min_blocks_per_cu=min_blocks,
        max_blocks_per_cu=max_blocks_per_cu,
        cache_policy=cache_policy,
        isa_manifest=isa,
        quant=qd,
        epilogue=ep,
    )
