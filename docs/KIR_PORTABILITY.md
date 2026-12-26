# HIX2-KIR Write-Once Portability Guide (RDNA1 / RDNA2 / RDNA3)

Write a kernel once against RDNA2 (`gfx1030`) Wave32 assumptions and compile cleanly across **RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, and **RDNA3 (`gfx1100`, `gfx1102`, `gfx1103`)** — with or without WMMA — with zero arch-name `#ifdef`s inside kernel bodies.

## 5-Rule Checklist

1. **Query capabilities from `kTargetArch`, never GPU names.**
   - Single source of truth: [`tools/kir/targets.zig`](../tools/kir/targets.zig), emitted by `kir emit` into [`kernels/hip/common/hix2_arch_spec.h`](../kernels/hip/common/hix2_arch_spec.h) and [`src/gpu/arch_spec.zig`](../src/gpu/arch_spec.zig).
   - Use `kTargetArch.vgpr_budget_for_waves(min_waves)`, `kTargetArch.default_max_vgprs()`, `kTargetArch.has_mall()`, `kTargetArch.supports_portable_sdot4()`, and `kTargetArch.supports_portable_fdot2()` (and matching camelCase methods on Zig `TargetSpec` / `ArchSpec`).
   - Do not alias `gfx1102`/`gfx1103` onto `gfx1101`: `gfx1100`/`gfx1101` have `1536` VGPRs/SIMD (granule `24`), while `gfx1102`/`gfx1103` have `1024` VGPRs/SIMD (granule `16`).

2. **Use capability-driven dot primitives instead of raw arch macros or builtins.**
   - Call `hix2_kir::kir_dot4_i8`, `kir_dot2_f16`, and `kir_dot8_i4` from [`kernels/hip/common/hix2_kir_mma.h`](../kernels/hip/common/hix2_kir_mma.h), or `hi4_dot4_i8` / `hi4_dot8` from [`kernels/hip/common/hix2_hi4_codec.h`](../kernels/hip/common/hix2_hi4_codec.h).
   - These dispatch via `kTargetArch.has_dot4_i8`, `has_dot2_f16`, `has_dot8_i4`, and `has_wmma_i8` (`sdot4` on RDNA1.5/2, `sudot4` on RDNA3, exact portable fallback on `gfx1010`/host).

3. **Separate portable Wave32 tiles from opt-in WMMA acceleration.**
   - INT8: `KirI8MmaTile<P, UseWmma = false>` runs the portable Wave32 `sdot4`/`sudot4` path by default across RDNA1/2/3 (including RDNA3 without WMMA). Passing `UseWmma = kTargetArch.has_wmma_i8` transparently lowers to `v_wmma_i32_16x16x16_iu8` on RDNA3 and falls back to `sdot4` on RDNA1/2.
   - FP16: `KirMmaTile<P, LowRegA, UseWmma = kTargetArch.has_wmma_f16>` preserves default WMMA on RDNA3 while letting kernels opt into portable `v_dot2_f32_f16` by passing `UseWmma = false`. Note: on RDNA3 with `UseWmma = false`, `KirMmaTile` automatically disables `BROT` indexing to match `kir_store_b_chunk_lds`.

4. **Drive cache, Split-K, occupancy, and GEMM-mode dispatch from hardware properties on the host.**
   - Use [`src/hal/arch_policy.zig`](../src/hal/arch_policy.zig) (`shouldUseSlc`, `chooseSplitK`, `defaultMinWavesForVgprs`, `selectGemmMode`) over `ArchCaps` (`l3_infinity_cache_mb`, `cu_count`, `vgprs_per_simd`, `vgpr_granule`, `has_wmma_i8`, `has_dot4_i8`, `l2_mb`, `vram_bytes`).
   - Never compare arch strings in dispatch heuristics: `l3_infinity_cache_mb == 0` disables SLC bypass automatically on RDNA1 and zero-LLC APUs.

5. **Prove zero-`#ifdef` portability with `kir_portable_probe.hsaco` and `kir check-isa`.**
   - [`kernels/hip/common/kir_portable_probe.hip`](../kernels/hip/common/kir_portable_probe.hip) compiles one template into `hix2_kir_portable_i8_sdot4` (`UseWmma = false`) and `hix2_kir_portable_i8_auto` (`UseWmma = kTargetArch.has_wmma_i8`) with zero arch `#ifdef`s in the kernel body.
   - Audited in `build.zig` across `gfx1011`, `gfx1030`, and `gfx1100`: `max_vgprs <= 128`, `0v/0s` spills, `0B` scratch, zero `flat_load_`/`flat_store_`.

## Target Capability Summary

| Target | Family | CUs (default) | VGPRs/SIMD (Granule) | `defaultMaxVgprs()` (8w) | L3 / MALL | `dot4_i8` / `dot2_f16` / `dot8_i4` | `wmma_i8` |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `gfx1011` | `rdna1` | 36 | `1024` (`16`) | `128` | `0 MiB` (`false`) | `yes` / `yes` / `no` | `no` |
| `gfx1030` | `rdna2` | 72 | `1024` (`16`) | `128` | `128 MiB` (`true`) | `yes` / `yes` / `yes` | `no` |
| `gfx1100` | `rdna3` | 96 | `1536` (`24`) | `192` | `96 MiB` (`true`) | `yes` / `yes` / `no` | `yes` |
| `gfx1102` | `rdna3` | 32 | `1024` (`16`) | `128` | `32 MiB` (`true`) | `yes` / `yes` / `no` | `yes` |
| `gfx1103` | `rdna3` | 12 | `1024` (`16`) | `128` | `0 MiB` (`false`) | `yes` / `yes` / `no` | `yes` |
