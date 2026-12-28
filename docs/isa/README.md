# AMD RDNA ISA Quick References

Machine-readable instruction quick references extracted from AMD's official ISA XML specifications via [`tools/query_isa.py`](../../tools/query_isa.py). Source document URLs, release versions, and SHA-256 digests live in [`specs/README.md`](../../specs/README.md).

For write-once kernel conventions across active RDNA targets, see [guides/kir-portability.md](../guides/kir-portability.md).

## Active Hardware Targets

Hardware parameters below match [`src/gpu/arch_spec.zig`](../../src/gpu/arch_spec.zig) (emitted from [`tools/kir/targets.zig`](../../tools/kir/targets.zig)) and [`build.zig`](../../build.zig) `-Dgpu-arch`:

| Doc | Family / Primary Target | Wave | CUs (default) | VGPRs/SIMD (Granule) | Max Waves/SIMD | L2 / L3 (MALL) | Dot / WMMA | VCN | Status |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| [rdna1.md](rdna1.md) | RDNA 1 (`gfx1011`, V520 / BC-160) | 32 | 36 | `1024` (`16`) | 20 | `4 MiB` / `0 MiB` | `dot2_f16`, `dot4_i8` (no `dot8_i4`, no WMMA) | VCN 2.0 | **Experimental** (`-Dgpu-arch=gfx1011`) |
| [rdna2.md](rdna2.md) | RDNA 2 (`gfx1030`, Radeon PRO V620) | 32 | 72 | `1024` (`16`) | 16 | `4 MiB` / `128 MiB` | `dot2_f16`, `dot4_i8`, `dot8_i4` (no WMMA) | VCN 3.0 (`2×`) | **Active / Qualified** (`-Dgpu-arch=gfx1030`) |
| [rdna3.md](rdna3.md) | RDNA 3 (`gfx1100`, RX 7900 XTX) | 32 | 96 | `1536` (`24`) | 16 | `6 MiB` / `96 MiB` | `dot2_f16`, `dot4_i8`, WMMA `16×16×16` (`f16`/`bf16`/`i8`/`i4`) | VCN 4.0 (`2×`) | **Active / Qualified** (`-Dgpu-arch=gfx1100`) |

> Note: `build.zig` `-Dgpu-arch` also accepts `gfx1012`, `gfx1031`–`gfx1036`, and `gfx1101`–`gfx1103` (`gfx1102`/`gfx1103` use `1024` VGPRs/SIMD with granule `16`; `gfx1010` remains unverified).

## Future Reference Targets

Retained strictly as offline porting references — **not yet enabled in `build.zig` `-Dgpu-arch` or active CI**:

| Doc | Family / Targets | Wave | CUs (default) | VGPRs/SIMD (Granule) | Max Waves/SIMD | L2 / L3 (MALL) | Notable Deltas vs. RDNA 3 | Status |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| [rdna35.md](rdna35.md) | RDNA 3.5 (`gfx1150` Strix Point / `gfx1151` Strix Halo) | 32 | `16` / `40` | `1024` (`16`) / `1536` (`24`) | 16 | `2 MiB` / `0 MiB` (`gfx1150`), `4 MiB` / `32 MiB` (`gfx1151`) | Identical WMMA/DOT encodings; adds scalar float (`S_*_F32/F16`) + `S_ATC_PROBE`; unified LPDDR5X APU memory model | **Future reference** (not in CI / `-Dgpu-arch`) |

## Regenerating Quick References

```bash
python3 tools/query_isa.py --arch rdna1 --emit-quickref <out>/RDNA1_ISA_BASE.md
python3 tools/query_isa.py --arch rdna2 --emit-quickref <out>/RDNA2_ISA_BASE.md
python3 tools/query_isa.py --arch rdna3 --emit-quickref <out>/RDNA3_ISA_BASE.md
python3 tools/query_isa.py --arch rdna35 --emit-quickref <out>/RDNA35_ISA_BASE.md
```

(Each quick reference also preserves hand-curated cache, VCN, or target-delta sections beyond the generated sections.)
