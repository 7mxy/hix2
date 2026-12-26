# KIR Pillar 2: Wave32 / SIMD32 Micro-Kernel IR

Zero-runtime-dependency micro-IR under `tools/kir/ir/` that lowers **one** kernel definition deterministically to both:

1. **AMD Wave32 HIP C++** (`emit_hip.zig`) built on `hix2_kir_{math,reduce,norm,sched}.h` + `hix2_kir::kTargetArch`.
2. **Apple Metal 4 SIMD32 MSL** (`emit_metal.zig`) using `simd_sum`, `simd_max`, `simd_shuffle_xor`, safe threadgroup bounds guards, and explicit `half`/`float` conversions.

Nothing in `tools/kir/ir/` is imported at inference runtime, and zero `HIX2_*` environment variables are introduced.

## Files

| File | Purpose |
| --- | --- |
| `ast.zig` | Typed IR AST, `Builder`, scope-aware validator (`Kernel.validate`), and usage analyzer |
| `emit_hip.zig` | Deterministic Wave32 HIP C++ backend |
| `emit_metal.zig` | Deterministic Metal 4 SIMD32 MSL backend |
| `ops.zig` | Shared kernels defined once: `rms_norm_f16`, `silu_mul_f16`, `rope_f16` |
| `tests.zig` | Unit tests for validation, determinism, forbidden-token hygiene, and full primitive coverage |

## Core Primitives

- **Inputs / indices:** `Param`, `Const` (`f32`/`u32`/`i32`/`bool`), `Tid`, `LaneId`, `WaveId`, `BlockId`
- **Memory:** `LoadGlobal(cache_policy)` (`.cached`, `.nontemporal`, `.dlc`), `StoreGlobal(cache_policy)`, `LoadLds`, `StoreLds`, `Barrier`
- **Wave32 / SIMD32 collectives:** `WaveSum`, `WaveMax`, `LaneShuffleXor` (power-of-two mask in `{1, 2, 4, 8, 16}`)
- **Math:** `Fma`, `Rsqrt`, `Exp`, `Silu`, `Cos`, `Sin`, `Neg`, `Cast`, `Bin`
- **Control flow:** `Loop`, `If`, scoped `DeclVar`, `Assign`

## Lowering Invariants

1. **Single precision compute with FP16 storage:** `.f16` buffers and scalars widen to `f32` on load (`hix2_kir::f16_bits_to_f32` / `float(...)`) and round-to-nearest-even to `f16` on store (`hix2_kir::f32_to_f16_bits_rn` / `half(...)`).
2. **HIP target hygiene:**
   - **0** raw architecture `#ifdef`s (all cache-hint branching uses `if constexpr (hix2_kir::kTargetArch...)`).
   - **0** `flat_load_` / `flat_store_` ops (all global pointers use `G_PTR` / `G_CPTR`, i.e. `address_space(1)`).
   - **0** `v_movrel` dynamic register indexing.
   - Compile-time `static_assert`s enforce Wave32 block multiplicity and `kTargetArch.lds_per_cu_bytes`.
   - Note: scalar `.dlc` global loads dispatch to `kir_ir_load_global_dlc` (`__builtin_nontemporal_load` gated by `kTargetArch.l3_infinity_cache_mb > 0`); vectorized `uint4` DLC loops continue to use `hix2_kir::kir_load_u4_dlc`.
3. **Metal 4 safety & cleanliness:**
   - Only referenced built-in thread/group attributes are emitted to keep `-Wall -Werror` warning-free.
   - Dynamic `LoadLds` / `StoreLds` indices carry explicit `< count` bounds guards.
   - `WaveSum` / `WaveMax` / `LaneShuffleXor` lower directly to `simd_sum` / `simd_max` / `simd_shuffle_xor`.
4. **Determinism:** Both backends walk indexed slices in fixed order with no hash maps or global state; repeated emissions are byte-for-byte identical.
5. **Validation before emission:** `emitKernel` calls `Kernel.validate()` checking identifier syntax, Wave32 block size, finite float constants, power-of-two shuffle masks `< 32`, read-only pointer stores, use-before-def, mutability, and expression types.

## Adding a New Shared Op

1. Add a `pub fn buildMyOp(allocator: std.mem.Allocator) !ast.Kernel` in `ops.zig` using `ast.Builder`.
2. Guard all global memory accesses with explicit `If` bounds checks or bounded `Loop`s, and keep `WaveSum` / `WaveMax` / `LaneShuffleXor` outside divergent branches so all 32 lanes stay active.
3. Add it to `buildAllSharedOps` (or emit it directly via `emit_hip.emitModule` / `emit_metal.emitModule`).
4. Run `zig test tools/kir/ir/tests.zig` and verify both `xcrun -sdk macosx metal -std=metal4.0 -O2 -Wall -Werror` and HIP/C++17 syntax checks plus numerical parity.
