# `hix2` Roadmap (Post-`v0.6.0`)

Hardware scope: **RDNA1 (`gfx1011`)**, **RDNA2 (`gfx1030`)**, **RDNA3 (`gfx1100`)**, **Apple Silicon Metal / NAX**, and **CPU SIMD (`AVX-512` / `AVX2` / `NEON`)**.

## Near-Term Performance & Formats

- **TrellisMX RDNA2 Round 3 (`1,060 → 1,800–2,200+ tok/s` prefill target):** Follow up `#316` (`1,060 tok/s` cold `64K`, `46.6 tok/s` `math512`) by removing EP=8 `moe+ar2` skew, fusing/accelerating `qkv+ffn_sh` (`350 ms` chunk floor), and cutting per-token ALU cost on `m=5` DSpark verify (`51.9–57.1 ms` vs `35.5 ms` `m=1`).
- **HI2 v7 runtime & kernel support:** Pair `hix2` loader, dequant, and Wave32/Metal kernels with the normative spec and TrellisMX Mk2 / QTIP quantizer in `BlivionIaG/hi2#166` (Draft).
- **DeepSeek-V4.1 persistent megakernel (`#295`):** Close parity gaps on the RDNA2 megakernel redesign, validate mixed-rate HI2 v6 + fused DSpark on `TP=8`, and promote from opt-in to default once `262K` receipts pass.

## Speculation & Quantization

- **FITQ 2.0:** Extend the `#257` ABI/loader foundation into full RDNA1/2/3 Wave32 and Metal fused prefill/decode kernels.
- **EXLR8 v5:** Advance `#256` manifest/codebook loading to full v5 runtime kernels and qheal overlay validation.
- **SoloSpec:** Pair distilled LoRA adapters with Phase 1 (`#236`) sparse-QSA tiled/WMMA drafting to turn verified graph parity into end-to-end decode speedups on RDNA2/3 and Metal.

## Compiler & Backend Foundations (`hix2-kir`)

- **MALL cache-policy & register primitives:** Expose explicit non-temporal/SLC/DLC load hints and register-budget controls in `hix2-kir` so Wave32 kernels across RDNA1/2/3 preserve Infinity Cache residency and `0v/0s` spills without per-kernel inline asm.
- **Metal / NAX & CPU SIMD parity:** Propagate verified RDNA2/3 kernel, caching, and speculation wins to Apple Silicon (`M4 Pro` / `M5 Ultra` Metal 4 / NAX) and `--backend cpu` (`AVX-512` / `AVX2` / `NEON`).
