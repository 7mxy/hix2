# `HI2-KV` Multimode Rotated KV-Cache Specification (`BlivionIaG/hix2#303`)

> **Status:** PR 1 (`feat/hi2-kv-core-and-spec`) lands the spec, `HIX2-KIR` HIP/Metal rotation & codec headers, `KvPager` `headRecordBytesK/V` + `S4+W32` sizing, CLI parser (gated until PR 2 wires attention readers), and bit-exact CPU↔GPU round-trip parity.
> **Defaults:** `--kv-cache fp16` remains the lossless default; **zero new `HIX2_*` environment variables**.
> **Reference designs (clean-room HIX2-KIR reimplementation, Apache-2.0):**
> - `opengfx1030/vllm-rdna` @ `4569f249` (`int4_kv_layout_common.cuh`, `int4_fp16_kv_cache.cu`, `fa_rdna2_int4.cu`)
> - `opengfx1030/radiance` (`libgfx1030/r2d_kv_i4r.h`, `abi/rad_kv_i4r.h`)
> - `hix2` canonical `HI4` midrise bias (`kernels/hip/common/hix2_hi4_codec.h`) & `FWHT` (`kernels/hip/common/hix2_fwht.h`)

---

## 1. Design Summary

1. **`FWHT-32 + g32` default over `FWHT-128 + g128`:** On heavy-tailed LLM K/V distributions (10–30× persistent outlier channels + mean bias), confining rotation to 32-channel groups keeps outlier channels from smearing across the entire head (`+2.4 to +2.7 dB` K_SQNR, `~2×` lower KL across all bit widths), and every `g32` record is **16-byte aligned** (for `D` multiples of 256; 8B for `D=128`).
2. **`hi2-8b` strictly dominates unrotated `int8_per32`:** Switching from unrotated `f32` scales (`9.00 bpw`) to `FWHT-32` + `f16` scales (`8.50 bpw`) saves **0.50 bpw** while delivering **`+9.8 dB` K_SQNR** and **`10.2×` lower KL**.
3. **Asymmetric `hi2-5b` (`K=6b / V=4b`, GQA) beats uniform `u5` at equal bytes (`5.50 bpw`):** `+6.1 dB` K_SQNR and `3.9×` lower KL on GQA; absorbed MLA (`c_kv` plays both K and V roles) uses uniform `u5` planar `[lo4][hi1]` with `k_pe` always exact FP16.
4. **Uniform midrise beats non-uniform Gaussian Lloyd-Max (`LM4`) on heavy-tailed 4-bit K:** Midrise + 4-cand coarse amax-clipping gets `2×` lower KL than `LM4` (whose outermost bin caps at `±2.74 RMS`) and feeds integer `sdot4` / `v_dot8_i32_i4` / Metal 4 NAX with zero LUT indirection.
5. **`hi4-kv` online `Q8` (`sdot4`) is virtually lossless vs FP16 `Q` (`+0.00010` KL / 0.5%):** Uses the canonical `HI4` `hi4_sa_sum = 0.5 * s_q * sum(q)` bias trick so K stays packed inside the dot loop. Online `Q4` (`v_dot8_i32_i4`) costs `2.3–2.5×` KL and stays opt-in for RDNA3/4.
6. **`sink=4 + win=32` FP16 protection:** Halves KL across every tier for `<0.02%` VRAM at `262K`.

---

## 2. Offline Pareto Summary (4 Heavy-Tailed Dists × 5 Seeds, `n_q=32, n_k=256`)

Suite: `outlier_10x_zm`, `outlier_30x_zm`, `outlier_20x_biased` (`+0.75` K / `-0.5` V bias), `laplace_heavy`, with sink tokens (`k[:4] *= 2.2`, `v[:4] *= 0.4`).

### `D=128` GQA

| Tier | bpw | RAW K/V SQNR | RAW O SQNR | RAW KL | RAW max\|dL\| | S4+W32 O SQNR | S4+W32 KL | S4+W32 max\|dL\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` (default) | 16.00 | ∞ / ∞ | ∞ | 0.00000 | 0.000 | ∞ | 0.00000 | 0.000 |
| `int8_per32` (cur, `f32` sc) | 9.00 | 38.9 / 40.8 | 31.9 | 0.00082 | 0.311 | 34.4 | 0.00037 | 0.246 |
| `hi2-8b` `FWHT32 g32` | 8.50 | **48.7 / 46.6** | **40.8** | **0.00008** | **0.098** | **42.9** | **0.00004** | **0.072** |
| `hi2-6b` `FWHT32 g32` (4c) | 6.50 | 36.6 / 34.6 | 28.8 | 0.00123 | 0.392 | 30.8 | 0.00065 | 0.290 |
| `hi2-5b` asym `K6/V4` `g32` | 5.50 | **36.6 / 22.4** | 21.6 | **0.00123** | **0.392** | 23.9 | **0.00065** | **0.290** |
| `hi2-5b` `u5` `FWHT32 g32` | 5.50 | 30.5 / 28.5 | 23.2 | 0.00474 | 0.838 | 25.5 | 0.00236 | 0.548 |
| `hi2-4b` mr `FWHT32 g32` (4c) | 4.50 | 24.4 / 22.4 | 17.2 | 0.01890 | 1.585 | 19.2 | 0.00976 | 1.191 |
| `hi2-4b` lm4 `FWHT32 g32` (LUT) | 4.50 | 22.6 / 22.2 | 14.7 | 0.03778 | 2.225 | 16.7 | 0.01841 | 1.627 |
| `hi4-kv` mr `Q8` (`sdot4`) | 4.50 | 24.4 / 22.4 | 17.2 | **0.01900** | 1.566 | 19.1 | **0.00982** | 1.195 |
| `hi4-kv` mr `Q4` (`sdot8`) | 4.50 | 24.4 / 22.4 | 14.9 | 0.04419 | 3.003 | 16.7 | 0.02381 | 2.187 |

### `c_kv=512` MLA (`k_pe=64` exact FP16)

| Tier | bpw (`c_kv`) | RAW K/V SQNR | RAW O SQNR | RAW KL | S4+W32 KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `int8_per32` (cur) | 9.00 | 39.1 / 40.9 | 33.1 | 0.00055 | 0.00026 |
| `hi2-8b` `FWHT32 g32` | 8.50 | **48.5 / 46.6** | **41.4** | **0.00007** | **0.00003** |
| `hi2-6b` `FWHT32 g32` | 6.50 | 36.4 / 34.5 | 29.6 | 0.00094 | 0.00050 |
| `hi2-5b` `u5` `FWHT32 g32` | 5.50 | 30.3 / 28.4 | 23.3 | 0.00443 | 0.00206 |
| `hi2-4b` mr `FWHT32 g32` | 4.50 | 24.2 / 22.3 | 16.9 | 0.02003 | 0.00869 |
| `hi4-kv` mr `Q8` (`sdot4`) | 4.50 | 24.2 / 22.3 | 16.9 | 0.02021 | 0.00879 |

### `262K × c=4` VRAM (`1,048,576` token-positions, `4× 32 GiB` V620s)

| Mode | `Qwen4` (10L, H=2, D=256) | `DSv4.1` 10L 1:1 (`c_kv=512`, `k_pe` FP16) | `DSv4.1` 10L 2:1 | `DSv4.1` `+exp/L` vs `int8` (@5 MiB) |
| --- | ---: | ---: | ---: | ---: |
| `fp16` | 20.00 GiB | 11.25 GiB | 5.62 GiB | −89.6 |
| `int8_per32` (cur) | 11.25 GiB | 6.88 GiB | 3.44 GiB | 0.0 |
| `hi2-8b` `g32` | 10.62 GiB | 6.56 GiB | 3.28 GiB | +6.4 |
| `hi2-6b` `g32` | 8.12 GiB | 5.31 GiB | 2.66 GiB | +32.0 |
| `hi2-5b` asym `K6/V4` `g32` | 6.88 GiB | *(uses `u5`)* | — | — |
| `hi2-5b` `u5` `g32` | 6.88 GiB | 4.69 GiB | 2.34 GiB | +44.8 |
| `hi2-4b` / `hi4-kv` `g32` | 5.62 GiB | 4.06 GiB | 2.03 GiB | +57.6 |

---

## 3. Exact Record Layouts (`G=32`, `f16` scale = 2 B/group)

Every record is `[low_planes | high_plane | f16_scales[D/32]]` with zero padding:

| Mode | Per-head bytes (`D`, mult of 32) | `D=128` | `D=256` | `c_kv=512` (+ `k_pe` 128 B) |
| --- | --- | ---: | ---: | ---: |
| `fp16` | `2*D` | 256 B | 512 B | 1152 B |
| `int8_per32` | `D + 4*(D/32)` | 144 B | 288 B | 704 B |
| `hi2-8b` | `D + 2*(D/32)` | 136 B | 272 B | 672 B |
| `hi2-6b` | `D/2 + D/4 + 2*(D/32)` | 104 B | 208 B | 544 B |
| `hi2-5b` (GQA asym) | K: `hi2-6b`, V: `hi2-4b` | K=104 / V=72 B | K=208 / V=144 B | *(use `u5`)* |
| `hi2-5b` (`u5` planar) | `D/2 + D/8 + 2*(D/32)` | 88 B | 176 B | 480 B |
| `hi2-4b` / `hi4-kv` | `D/2 + 2*(D/32)` | 72 B | 144 B | 416 B |

**Planar bit layout per 32-channel group (little-endian):**
- `[lo4]` (`16 B`): channel `2j` in bits `0..3` of byte `j`; `2j+1` in bits `4..7`. Identical across `4b`, `5b`, `6b`.
- `[hi2]` (`6b`, `8 B` = 2×`uint32` per 32ch): element `e` (`0..31`) places its 2 high bits in byte `4*(e>>4) + ((e&7)>>1)`, bit `4*((e>>3)&1) + 2*(e&1)`.
- `[hi1]` (`5b`, `4 B` = 1×`uint32` per 32ch): element `e` (`0..31`) places its 1 high bit at bit `e` of the `uint32`.
- `[scales]` (`2 B` per 32ch): IEEE FP16 scale `s` (`round-to-nearest-even`).
- **Quantization:**
  - `hi2-8b`: symmetric `q = clamp(rint(y / s), -127, 127)`, `s = fp16(max(amax / 127, 1e-8))`, dequant `q * s`.
  - `hi2-6b/5b/4b`, `hi4-kv`: midrise `(q + 0.5) * s`, `q = clamp(floor(y / s), -2^(B-1), 2^(B-1)-1)`, 4-candidate coarse MSE clipping over `m ∈ {1.0, c1, c2, c3}` (`4b`: `{1.00, 0.90, 0.80, 0.72}`, `5b`: `{1.00, 0.94, 0.88, 0.82}`, `6b`: `{1.00, 0.96, 0.92, 0.88}`) against `half_top = 2^(B-1) - 0.5`.

---

## 4. Bit-Identical Rotation Contract (`HI2KV001`)

- **Seed:** `0x4849324B56303031` (`"HI2KV001"`). Splitmix64 generates 32-bit sign words `W_0, W_1, ...` for group index `g = 0, 1, ...`:
  - `x_{g+1} = x_g + 0x9e3779b97f4a7c15`
  - `z = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9)`
  - `z = ((z ^ (z >> 27)) * 0x94d049bb133111eb)`
  - `z = z ^ (z >> 31)` -> `W_g = (uint32_t)z`
  - Channel `i` in group `g` flips sign if `(W_g >> (i & 31)) & 1`.
- **Transform:** Forward = sign flip → ascending-stride Walsh-Hadamard (`1, 2, 4, 8, 16`) → multiply by `1 / sqrt(32) = 0.17677669529663689f`. Inverse = ascending-stride Walsh-Hadamard → multiply by `1 / sqrt(32)` → sign flip.
- **Never rotate:** MLA `k_pe` positional RoPE dims, `sink=4` protected tokens, or `win=32` exact-FP16 rolling ring.

---

## 5. Phased PR Rollout

| PR | Scope | Status |
| --- | --- | --- |
| **PR 1** | This spec, `abi/common/hix2_kv_o1_abi.h` (`HIX2_KV_MODE_HI2_*`), `kernels/hip/common/hix2_kir_rkv.h`, `rkv_emit.hip` (3-arch ISA + GPU round-trip smoke), `kernels/metal/common/hix2_metal_rkv.h`, `src/mem/kv_pager.zig` (`headRecordBytesK/V`, `S4+W32` side-slot helper, CPU oracle tests), gated CLI flag parser. | **This PR** |
| **PR 2** | **Targets `DeepSeek-V4.1` MLA FIRST** (`hi2-6b` `+32.0 exp/L`, `hi2-5b u5` `+44.8 exp/L`, `hi2-4b` `+57.6 exp/L`, `k_pe` always exact FP16) right before GQA models (QSA / Inkling-2 / Mistral-5 / LFM3) + `S4+W32` side-slot in `KvPager`/`RadixTree`/Tier-3 & Metal 4 readers; `262K` needle + PPL eval. | Planned |
| **PR 3** | Wire `hi4-kv` (`Q8×K4` `sdot4` default via `hi4_sa_sum`; opt-in `Q4×K4` `v_dot8_i32_i4` on RDNA3/4) + Metal 4 NAX; full `BENCHMARKING.md` `64K/128K/262K` ABBA receipt. | Planned |
