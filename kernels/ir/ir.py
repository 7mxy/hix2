"""Typed Micro-IR dataclasses for HIX2-KIR (zero external dependencies)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TargetSpec:
    name: str
    family: str
    default_cus: int
    wave_size: int
    simds_per_cu: int
    vgprs_per_simd: int
    vgpr_granule: int
    max_waves_per_simd: int
    lds_per_cu_bytes: int
    lds_banks: int
    l0_kb: int
    l1_kb: int
    l2_mb: int
    l3_infinity_cache_mb: int
    cache_line_bytes: int
    has_dot4_i8: bool
    has_dot8_i4: bool
    has_dot2_f16: bool
    has_wmma_f16: bool
    has_wmma_bf16: bool
    has_wmma_i8: bool
    has_wmma_i4: bool
    wmma_mnk: tuple[int, int, int]

    @property
    def max_vgprs_per_wave(self) -> int:
        return min(256, self.vgprs_per_simd // self.simds_per_cu)


@dataclass(frozen=True)
class TileProblem:
    name: str
    bm: int
    bn: int
    bk: int
    tm: int
    tn: int
    nbuf: int = 2
    pad: int = 0
    swizzle: bool = True
    b_rot: int = 0
    srp_override: int = 0
    rast_m: int | None = None
    split_k: bool = False
    k_tailed: bool = True
    dtype_a: str = "f16"
    dtype_b: str = "f16"
    dtype_acc: str = "f32"
    dtype_out: str = "f16"


@dataclass(frozen=True)
class QuantDecoderSpec:
    scheme: str = "none"  # none | hi2_v5 | hi2_v6 | hi4 | i8 | i4
    bits: int = 16
    group_size: int = 0
    hadamard_len: int = 0
    use_sdot4: bool = False
    use_lut: bool = False
    use_dot8_i4: bool = False
    use_zp: bool = False

    @property
    def extra_vgprs(self) -> int:
        if self.scheme == "none":
            return 0
        if self.scheme == "hi4":
            # 4 codeword regs + 4 E4M3 scale regs + zp/sum regs + 128-FWHT scratch
            return 4 + 4 + 2 + (4 if self.hadamard_len > 0 else 0)
        base = 8 if self.bits <= 4 else 4
        return base + (4 if self.hadamard_len > 0 else 0) + (2 if self.use_lut else 0)


@dataclass(frozen=True)
class CachePolicy:
    rast_m: int
    use_slc: bool
    use_glc: bool
    use_dlc: bool
    recommended_split_k: int
    working_set_bytes: int
    fits_l1: bool
    fits_l2: bool
    fits_l3: bool


@dataclass(frozen=True)
class EpilogueOp:
    kind: str  # store_f16 | store_f32 | bias | residual | gelu_erf | gelu_tanh | silu | scale | swiglu
    dtype: str = "f16"


@dataclass(frozen=True)
class EpilogueDAG:
    ops: tuple[EpilogueOp, ...] = (EpilogueOp("store_f16", "f16"),)

    @property
    def extra_vgprs(self) -> int:
        extra = 0
        for op in self.ops:
            if op.kind in ("bias", "residual", "scale"):
                extra += 2
            elif op.kind in ("gelu_erf", "gelu_tanh", "silu", "swiglu"):
                extra += 2
        return extra

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(op.kind for op in self.ops)


@dataclass(frozen=True)
class IsaConstraint:
    kernel_name: str
    max_vgprs: int
    require_insns: tuple[str, ...]
    forbid_insns: tuple[str, ...]
    min_waves_per_simd: int
    lds_bytes: int


@dataclass(frozen=True)
class KernelSchedule:
    problem: TileProblem
    target: TargetSpec
    mma_op: str
    threads: int
    waves: int
    mwaves: int
    nwaves: int
    wm: int
    wn: int
    srp: int
    lds_stride_elems: int
    stage_bytes: int
    lds_bytes: int
    bank_conflict_free: bool
    vgpr_estimate: int
    vgpr_alloc: int
    max_vgprs_bound: int
    waves_per_simd: int
    min_blocks_per_cu: int
    max_blocks_per_cu: int
    cache_policy: CachePolicy
    isa_manifest: IsaConstraint
    quant: QuantDecoderSpec = field(default_factory=QuantDecoderSpec)
    epilogue: EpilogueDAG = field(default_factory=EpilogueDAG)
