# LFM3-Omni-2B Support & Design Spec

- **Source checkpoint:** Stock `LiquidAI/LFM3-Omni-2B` BF16 safetensors (`665` tensors in `model.safetensors`, `203` in `audio_tokenizer/model.safetensors`; all BF16 except `decoder.istft.window` F32).
- **Runtime precision:** Convert BF16 to FP16 at `.hix2pack` pack time for `gfx1030` FP16 execution. Stock checkpoints are unquantized. **HI4** checkpoints dispatch to the unified 2-kernel fused W4A4 pipeline (`hi4_fused.hip`), and **HI2 v7.0 (`HI2BLOB7`)** checkpoints are supported via `src/quant/hi2_v7_loader.zig` (`#330`), alongside the `SoloSpec` `conv_all` hook (`#342`).
- **Companion specs:** [Audio Input Spec](lfm3-audio-in.md) · [Speech Output Spec](lfm3-speech-out.md) · [Operator Manual](../MANUAL.md)

## HI4 Checkpoints (unified fused W4A4)

`hix2 pack` recognizes a `quantization_config.quant_method == "hi4"` LFM3
checkpoint (`version: "hi4"`, omitted, or read-only backwards-compatibility
alias `"hi4-v2"`; legacy `"hi4-v0"` and `"hi4-v1"` are rejected fail-closed)
and stores the canonical fields (`hi4_weight`, `hi4_row_scale`,
`hi4_group_scale`, `hi4_rot_signs`, optional pre-FWHT `hi4_esc_cols` with
`K_out <= 16`) plus pack-derived `hi4_sumq` (`int32_t`) and `hi4_meta`
sidecar (loader also accepts existing `.hi4_v2_meta` packs as a read-only
alias). Escaped rows (`hi4_esc_rows` / `hi4_esc_weight8`) and `group_size=16`
are removed. It does **not** materialize FP16 weights for quantized linears.

### Calibration and production export

Production HI4 export is produced by `BlivionIaG/hi2` (`zig/tools/quantizer/`):

```bash
cd <hi2>/zig/tools/quantizer
zig build -Doptimize=ReleaseFast
./zig-out/bin/hi2-zig quantize-model <src_hf_dir> <dst_dir> \
  --format hi4 --qad=1 --group 128 --had-block 128
<hix2>/zig-out/bin/hix2 pack <dst_dir> <out.hix2pack>
```

Canonical contract:
- Always `midrise16` (`q + 0.5`), `group_size` in `{32, 128}`, `had_block` in `{32, 64, 128}`.
- Pre-FWHT `esc_cols` (`<= 16`, strictly ascending unique in `[0, K)`).
- Unified 2-kernel fused runtime (`kernels/hip/quant/hi4_fused.hip`):
  - Kernel 1: `hix2_hi4_fused_act_prep`
  - Kernel 2: `hix2_hi4_gemm_{g32,g128}[_asym][_128x128]_fused_epilogue`
  - Targets RDNA3 (`v_wmma_i32_16x16x16_iu4`), RDNA2 (`v_dot8_i32_i4`), and RDNA1 (`sdot4`).
- `config.json` emits `quantization_config.quant_method: "hi4"`, `version: "hi4"`.
- Only the runtime-wired `model.language_model.*` linear weights are quantized;
  embeddings, norms, vision/audio towers, projectors, depthformer and the audio
  codec are copied through (pack converts BF16 to FP16).

Derived from the HuggingFace reference (`modeling_lfm3*.py`, `processing_lfm3_omni.py`, `feature_extraction_lfm3_omni.py`, `modeling_liquid_codec.py`) and verified tensor shapes. Items marked `UNVERIFIED` require checks against the reference implementation before relying on edge behavior.

## End-to-End Architecture

```mermaid
flowchart LR
  Text["Text Tokens"] --> Embed["Token & Media Embeds"]
  Img["Image Frames"] --> Vision["Vision Tower + Projector"]
  Vid["Video Frames"] --> Vision
  Vision --> Embed
  AudIn["Audio 16kHz PCM"] --> AudEnc["Mel + Audio Encoder"]
  AudEnc --> Embed
  Embed --> Backbone["LFM3 24L Backbone"]
  Backbone --> TextOut["Text Out"]
  Backbone --> Depth["Speech Depth Transformer"]
  Depth --> Feedback["Codebook Feedback Embed"]
  Feedback --> Embed
  Depth --> Codec["LiquidCodec Vocoder"]
  Codec --> AudioOut["24kHz Speech Out"]
```

## Components

| Part | Shape | Notes |
|---|---|---|
| Backbone | 24 layers, `H=2048`, `16Q/4KV` heads, `hd=128`, MLP `7680`, vocab `128000` | 13 conv (`k=7`), 5 SWA (`w=256`), 6 full; sandwich norm |
| Audio encoder | 17 layers, `H=768`, `8Q/4KV` heads, `hd=96`, MLP `1792` | 10 conv (`k=3`), 7 attn, causal, `sliding_window=32` |
| Audio downsampler | 3 stride-2 conv2d stages, `C=256`, flatten `256x16=4096 -> 768` | 8x time reduction (`12.5 tok/s`) |
| Audio projector | `LayerNorm(768) -> Linear 768->2048 -> GELU -> Linear 2048->2048` | Maps encoder features to backbone width |
| Vision tower | 14 layers, `H=1024`, `16Q/8KV` heads, `hd=64`, MLP `2560` | 8 conv (`3x3` depthwise), 6 bidirectional attn, axial RoPE |
| Vision projector | `LayerNorm(1024) -> 2x2 merge (4096) -> Linear 4096->4096 -> GELU -> Linear 4096->2048` | Maps vision patches to backbone width |
| Depthformer | 3 attn layers, `H=1024`, `32Q/8KV` heads, `hd=32`, MLP `2816` | Bidirectional over 12 codebook positions |
| Audio feedback | `codebook_embedding` `[24204, 2048]` = `12 x 2017` | One backbone slot per frame = sum of 12 embeddings |
| LiquidCodec | 24 kHz, `12.5 frames/s`, 12 codebooks, FSQ `[8,7,6,6]` | Decoder: 8 layers (5 conv, 3 attn), `H=512`, window `30` |

## Backbone Block

```text
r = x; h = operator_norm(x); h = attn(h) | shortconv(h); h = post_operator_norm(h); x = r + h
r = x; h = ffn_norm(x);      h = w2(silu(w1 h) * w3 h);   h = post_ffn_norm(h);     x = r + h
out = embedding_norm(x) -> lm_head (tied to embed_tokens)
```

- **RMSNorm:** FP32 stats, `y = x * rsqrt(mean(x^2) + eps)` cast to input dtype, then multiplied by weight. Depth/head norms (`Lfm3OmniRMSNorm`) multiply by weight in FP32 and cast once.
- **Attention:** Per-head RMSNorm on Q and K (`q_norm`/`k_norm`, size `128`) before RoPE; V unnormed; half-split `rotate_half`; full layers use `rope_theta=1e6` with `partial_rotary_factor=0.5` (pairs `j < floor(0.5*128)/2 = 32` rotate, rest freq `0`, denominator is full `head_dim`); SWA layers use `theta=1e4`, full rotary. Head-wise sigmoid gate `g = sigmoid(gate_proj h)` (`gate_proj` `[16, 2048]`) multiplies each head output before `o_proj`. No biases.
- **Short conv:** `[B, C, V] = split3(in_proj u)`; `g = B * V`; causal depthwise conv `k=7` on `g` (weight index `K-1` = current input), no activation; `out_proj(C * g)`. Decode state stores the last `6` values of `g` per layer.

## Tensor-Name Corrections

- **Backbone / depthformer attention:** `self_attn.{q,k,v,o}_proj`, `q_norm`, `k_norm`, `gate_proj`.
- **Audio encoder & vision tower (LFM2-style names):** `self_attn.out_proj`, `q_layernorm`/`k_layernorm`, no `gate_proj`, and no post norms.
- **Vision conv layers:** `conv.{in_proj,out_proj,spatial_conv}` (not `conv.conv`).
- **Audio encoder conv layers:** `conv.{in_proj,conv,out_proj}`, conv weight `[768, 1, 3]`.
- **Downsampler:** `conv_in`, `conv_mid`, `lin_mid`, `conv_end`, `lin_end` (all `C=256`, `1x1` for `lin_*`), `lin_out` `[768, 4096, 1]` (`conv1d k=1`) with bias.
- **Depthformer:** `depth_decoder.{depth_linear [12288,2048]+bias, mask_embedding [1024], depth_embeddings.{0..11}.{embedding [2017,1024], embedding_norm [1024]}, model.*}`.
- **Vision patchifier:** `vision_tower.patchifier.weight` `[1024, 1536]` (`1536 = 3 * 2 * 16 * 16`).

## Modalities Overview

- **Audio input:** 16 kHz mono; `n_fft=400` (periodic Hann, `win=400`), `hop=160`, `center=False`, power spectrum, 128 Slaney mel (`0..8000 Hz`, Slaney norm), `log10` clamped at `-12.0`, then `(x + 4) / 4`. Frames `F = 1 + (pad_len - 400) / 160` with `pad_len = n + ((-(n - 400)) mod 160)`. LLM tokens per clip = `ceil(F / 8)` (`12.5/s`), wrapped as `<|vision_start|><|audio|>*N<|vision_end|>`. Downsampler uses `Conv2d(1->C,k3,s2,p1)+SiLU`, two `(depthwise k3 s2 p1 + pointwise 1x1)+SiLU` stages, channel-major flatten (`c*16+m`), and `Conv1d(16C->768, k1, bias)` with padded frames zeroed before each conv. See [lfm3-audio-in.md](lfm3-audio-in.md).
- **Vision input:** Patch `16`, temporal patch `2`, `2x2` merge (`1` token per `32x32` px; `t*h*w/4` tokens). Video uses `2 fps`, `4..384` frames, max `768` video tokens, formatted per frame-pair group as `"<{t:.1f} seconds>" <|vision_start|> <|video|>*(h*w/4) <|vision_end|>`. Axial 2D RoPE uses `S = hd/2`, `inv_freq_j = theta^(-2j/S)`, `j < S/2` (height and width freqs concatenated and duplicated to `head_dim`). Conv layer applies `out_proj(C * dwconv3x3(B*V))` on each frame's `HxW` grid (un-merging `2x2` block order to raster and back). `UNVERIFIED:` pixel flatten order inside a merge block and resize rules (`shortest_edge 65536 / longest_edge 2097152`).
- **Audio output:** Per frame, `h` is the post-`embedding_norm` backbone hidden state before the frame: `s = depth_linear(h).reshape(12, 1024)` and `z_k = s_k + (mask_emb if masked else Emb_k[c_k])` run through the 3-layer bidirectional trunk to produce `logits_k = RMSNorm_k(u_k) @ Emb_k^T` (tied). MaskGIT splits a random permutation of 12 codebooks as `[4, 4, 4]` (one depth forward per pass). Recommended sampling: audio temperature `0.4`, repetition penalty `1.2` over a 64-frame window; EOS frame = all codes `2016`; feedback `x = sum_k codebook_embedding[c_k + k*2017]`. Interleaved mode (`interleaved_n_text=6`, `interleaved_n_audio=12`) toggles text/audio by slot countdown until `<|text_end|>` / EOS. See [lfm3-speech-out.md](lfm3-speech-out.md).
- **LiquidCodec decode:** Codes `(12, N)` -> FSQ digit `(idx // basis_d) % L_d`, `v = (digit - L//2) / (L//2)` -> `Linear 48->256` -> `Linear 256->512` -> nearest `x6` upsample -> 8L decoder LFM (`window=30`) -> `Linear 512->1282` (`641` log-mag + `641` angle) -> `irfft 1280 * Hann`, overlap-add `hop=320`, divide by sum of `Hann^2`, trim `480`/side (`1920` samples per frame). Codec encoder side is out of scope (voice-conditioning only).

---

## Design & Architecture in `hix2`

### One Block, Five Stacks

LFM3 reuses a single block topology across stacks, parameterized by `LfmStackSpec` on shared `lfm_block` kernels:

| Stack | Layers (conv / attn) | Conv `k` | Attention mask | `gate_proj` | Sandwich norm | Q/K norm name |
|---|---|---|---|---|---|---|
| Backbone | 13 / 11 (6 full, 5 SWA 256) | 7 | Causal / SWA | Yes | Yes | `q_norm` |
| Audio encoder | 10 / 7 | 3 | Causal, window 32 | No | No | `q_layernorm` |
| Depthformer | 0 / 3 | — | Bidirectional (12 pos) | Yes | No | `q_norm` |
| Codec decoder | 5 / 3 | 7 | Causal, window 30 | Yes | Yes | `q_norm` |
| Vision tower | 8 (2D conv) / 6 | `3x3` | Bidirectional/frame, axial RoPE | No | No | `q_layernorm` |

Shared kernels include gated short-conv (causal depthwise prefill, ring-state decode), FP32 RMSNorm, SwiGLU MLP, head-wise gated GQA attention (causal / window / bidirectional masks; partial / full / axial RoPE), and `v_dot2_f32_f16` GEMM/GEMV. Infrastructure reuses `KvConvPager`, the radix prefix tree, continuous batching, GPU sampling, the `io_uring` HTTP/SSE server, `vision_host`, and `VcnVisionPool`.

### Hardware Mapping

| Unit | Role in LFM3-Omni | Status |
|---|---|---|
| VALU `v_dot2_f32_f16` | GEMV/GEMM, attention, conv1d, depthformer (FP32 accumulate) | Active (`AGENTS.md` invariants) |
| LDS / DPP / SALU | Tiles, softmax, scalar hoisting of norm eps/scales | Active |
| Buffer SRD OOB clamp | Conv-ring and window-attention bounds | Active |
| Infinity Cache (`128 MiB`) | Backbone weights (`~1.7 GB` FP16) exceed cache; pin `~12 MB` hot conv/state and `~90 MB` depthformer weights (`slc=0`) across 3 MaskGIT passes/frame | Measurable target |
| MEC queues | Q0 backbone, Q1 vision/audio encoders + codec decode, Q2 depthformer | Reuses existing queue split |
| VCN 3.0 JPEG | Hardware JPEG/MJPEG image decode (`hal/vcn.zig`) | Reused |
| Video containers | `hix2` supports MJPEG data URIs, `frames` arrays, and non-fragmented MP4/MOV (`MJPEG` or progressive `H.264` + `AAC-LC`); hardware H.264/HEVC VCN decode remains a separate HAL step | See [MANUAL.md](../MANUAL.md) |
| Ray accelerators | Not used (no BVH/ray-box workload; unusable for FP16/int dot products per [ARCHITECTURE.md](../ARCHITECTURE.md)) | Not used |
| SDMA | Opt-in only (`--sdma` / `HIX2_SDMA=1`, `off` by default; RDNA1 routes `<4 MiB` copies to compute blit) | Opt-in (`off` by default) |

### Stacked Implementation & Verification CLI

1. **Foundation & text:** `ModelArch.lfm3_omni`, nested config parser, `pack.zig` (`BF16 -> FP16`), shared `lfm_block` kernels, `KvConvPager` conv state, ChatML template, prefix caching, server wiring, and golden-logit parity (`hix2 test lfm3`).
2. **Vision:** Tower on `lfm_block` (`2D` conv + axial RoPE), `2x2` merge projector, VCN JPEG / `nv12_to_cells`, and timestamped video frame groups.
3. **Audio in:** Mel front-end kernel, downsampler, 17-layer streaming-capable encoder (`window=32`), and projector.
4. **Speech out:** Depthformer + MaskGIT (3 passes), 12-codebook feedback embedding, interleave state machine, LiquidCodec decoder (`iSTFT`), and `WAV`/`pcm16` API responses.
5. **CLI validation & profiling** (see [MANUAL.md](../MANUAL.md)):
   - `hix2 test lfm3 --gpus <N> [--model <spec>] [--golden-dir <dir>] [--vision-golden-dir <dir>] [--video-golden-dir <dir>] [--audio-golden-dir <dir>] [--speech-golden-dir <dir>]`
   - `hix2 bench lfm3 --model <spec> --gpus <N> [--prefill-len <n>] [--iters <n>] [--profile]`
   - `hix2 serve <model> --gpus <N>`

Validation follows the local-edit -> remote rsync -> `par1-cs25` build/test workflow in [AGENTS.md](../../AGENTS.md) and [CONTRIBUTING.md](../../CONTRIBUTING.md), with explicit V620 `--gpus` selection (never HIP 0 or HIP 5 on `par1-cs25`) and a Draft PR opened before GPU qualification begins.
