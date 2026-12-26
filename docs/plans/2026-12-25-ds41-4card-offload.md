# Plan: DeepSeek-V4.1 TP=4 expert offload (4x V620)

- Status: Draft PR open for feedback; scope agreed with the maintainer on Discord (2026-12-25)
- Owner: Mxy700000
- Tracking: PR 1 (fixes) and this Draft PR 2 (offload wave)
- Last updated: 2026-12-25

## Agreed scope

- Mxy700000 owns DeepSeek-V4.1 TP=4 expert offload, plus the sampler, parallel loader and
  sparse-MLA determinism fixes. Nobody else is working on this lane; maintainers focus on TP=8
  resident HI2/TrellisMX, HI2 v7 and the #295 resident megakernel.
- Extend `Ds41MoePager` (`src/mem/expert_pager.zig`). Do not touch `MoeExpertPager`
  (Qwen4/Mistral5).
- Base: current `main` (post-v0.6.0). `perf/dsv41-prefill-3k` and wave3j/3k are merged and stale.
- Megakernel with host-RAM experts: on hold until #295 lands. Offload lands on the standard AQL
  path first.

## Goal

Serve DeepSeek-V4.1 Flash (HI2 v6) on 4x V620 32 GB at c=1, cold prompts of 64K and 128K, with
greedy output identical to the same build with the feature switches off.

Where we are (4x V620, 180 W, c=1, greedy, our local stack, not yet gate-qualified):

| | cold experts in host RAM only | + all offload switches | target |
|---|---|---|---|
| 64K cold prefill | 93 tok/s | 334 tok/s | 550-750 tok/s (estimate) |
| 64K decode | 9.3 tok/s | 16.5 tok/s | 20-26 tok/s (estimate) |

## PR 1: fixes (fast merge)

1. `perf(sampling)`: exact faster top-p path. Picks are bit-identical to the old code (kept as
   `sampleFromLogitsReference` for the host test; 28,800 random cases).
2. `perf(dsv41/load)`: load TP ranks in parallel (`HIX2_DS41_SERIAL_LOAD=1` keeps the old loop),
   MADV_WILLNEED on mmapped tensors. 4-rank loads take 216-295 s on our host.

The sparse-MLA candidate-order fix that was planned for PR 1 is **not** included: on 4x V620 it
did not make repeated runs identical (see "Determinism" below).

## PR 2: Draft wave PR, one revertible commit per feature

All switches off by default. Numerics unchanged by design. They are `hix2 serve` flags (no new
`HIX2_*` env vars) and apply only when the MoE pager is active (automatic when the experts do not fit in VRAM, or `--moe-offload-pct`).

| commit | flag | what it does |
|---|---|---|
| GTT-cold experts | `--moe-gtt-cold` | cold experts stay in pinned host RAM, read in place; no host sync per layer |
| shard-only repack | (load path) | each rank repacks only its own HI2 v6 expert shard, in a parallel pool |
| hot-expert order | `--moe-expert-order <json>` | which experts get VRAM slots |
| decode stage | `--moe-decode-stage <slots>` | copies a step's routed cold experts into a VRAM scratch ring |
| prefill ring | `--moe-prefill-ring <lead>`, `--moe-prefill-ring-lanes 2` | stages the next layers' cold experts during prefill, optionally on both SDMA engines |
| prompt tail | `--prompt-tail` | long cold prompts: early chunks run only the layers whose output later tokens read (see below) |
| Engram IO threads | `--engram-io-threads N` | Engram row-read pool size |
| expert cache | `--moe-expert-cache N` | per-layer LRU of cold experts in VRAM, filled by the decode stage, in `Ds41MoePager` |
| `serve --prefill-chunk` | CLI | `serve` accepts `--prefill-chunk` (it was only parsed for `test`) |

### Prompt tail is exact (not approximate layer dropping)

On DeepSeek-V4.1 Flash (40 layers, window 128), every layer that keeps per-position state other
tokens read is in layers 0-20: the KV owners 2/8/14/20 (MLA KV, compressed KV, index keys), the
candidate source layer 20, and the Engram layers 1/14. Layers 21-39 have compress ratio 1. They
own only a 128-token sliding window of their own, and their outputs feed the final position's
logits and the DSpark taps (37-39).

For a cold prompt with no prefix-cache hit, a chunk that ends at least 4,096 tokens before the
prompt end runs layers 0-20 only, writing all owner state. It skips layers 21-39 for those rows,
the lm_head and DSpark seeding. The upper layers' window slots for the skipped rows are zeroed
before the first full-depth chunk.

Why the result is exact: a wrong (zeroed) window entry can reach at most 127 positions further per
upper layer. Over 19 upper layers that is 2,413 positions, plus the target and drafter windows
and verify rows: 19 x 127 + 2 x (128 + 5) = 2,679. The last at least 4,096 prompt rows run at
full depth, so the final position, the last 128 window entries of every upper layer and the
DSpark seed rows only read correctly computed values. The plan refuses itself if any upper layer
owns KV, has compress ratio > 1, holds an Engram table, or is not a DSpark target where needed.

Evidence so far: another engine's version of the same cut matched its production token IDs on
all 6 deterministic cases. HIX2's own greedy-hash parity is pending, because our 4-card runs are
not yet repeat-deterministic (see below).

### PR 2 receipts (BENCHMARKING.md)

- Cold 64K and 128K prefill with needle PASS; 64K is the headline. 200K only if it fits in VRAM.
- c=1 512-token math and code decode, `--speculator auto` and `--speculator none`.
- Loopback 127.0.0.1, `env -u HIX2_MTP_PROF`, `kfd_evicted_ms_delta == 0`, `zero_rocm_maps=true`,
  fixed power caps (175 W on the 8-card `par1-cs25` host, 180 W on our 4-card host).
- Token-exact: greedy hashes with all switches off vs on.
- ABBA: switches off vs on.

On 4 cards `main` cannot decode DS4.1 without offload, so "base" for PR 2 is the same binary with
the PR 2 switches off except `--moe-gtt-cold`.

## Measurements on 4x V620 (2026-12-25)

180 W caps (our 4-card host; `par1-cs25` runs 175 W), c=1, greedy, `--max-active-seqs 1`, TP=4 `--backend kfd --sdma`, HI2 v6 2.8 bpw
with Engram on NFS. Single runs, not ABBA.

### Expert cache (real code-review chat prompts, DSpark auto, prefill / decode tok/s)

| case | all switches, cache off | + `--moe-expert-cache 8` (1.3 GiB/card) |
|---|---|---|
| 8K (6,956 tok) | 169 / 16.3 | 177 / 19.4 |
| 32K (26,935 tok) | 316 / 17.8 | 339 / 21.2 |
| 64K (54,174 tok) | 321 / 17.7 | 352 / 21.1 |

Decode experts already in VRAM: 35.8% with the cache off, 54% with 8 slots. For reference, the
control (cold experts in host RAM, no other switch) runs ~82-93 prefill and ~9-11 decode.
A GPU-cached host pool for the cold experts was tried and failed at load with `error: Unsupported`
(it cannot be allocated GPU-cached this way), so it was dropped from this branch.

### `tools/bench_serve_suite.py` (main 9770c83), cache off, `--max-seq-len 131072`

| row | result |
|---|---|
| math512 / code512, `--speculator auto` | 15.9 / 15.6 tok/s (642 of 1,062 drafts accepted) |
| math512 / code512, `--speculator none` | 14.4 / 14.1 tok/s |
| cold 16K | 790 tok/s prefill, 13.9 decode |
| cold 64K | 1,040 tok/s prefill, 13.9 decode |
| cold 128K (126,507 tok) | 1,096 tok/s prefill, 16.6 decode, needle **PASS** |
| `kfd_evicted_ms_delta` / `zero_rocm_maps` | 0 / true on both loads |

The suite's 16K-128K prefill is about 3x our real-prompt prefill. Its prompts reuse a small set
of sentences and a calibration prompt runs first, so most Engram rows are probably page-cache
warm. With Engram on NFS, real prompts are Engram-bound. Feedback welcome on whether receipts
should use a prompt set with more distinct n-grams.

### Determinism

The same 8K prompt sent 4 times gives 4 different first-token logits (top-1 spread ~0.8-0.9),
with or without our switches, and with or without sorting the sparse-MLA compact candidates.
Generated tokens matched over 32 steps. CPU review so far: the final top-k index lists are
sorted on both paths; `moe_bucket` assigns slots with atomics, but activations are quantized per
row. Next step is a layer-by-layer comparison of two runs on GPU. This blocks the token-exact
gate for PR 2.

## Status

| item | code | CPU tests | GPU on 4x V620 | token-exact | ABBA |
|---|---|---|---|---|---|
| top-p fast path (PR 1) | done | pass | used in every run | n/a (bit-identical by test) | - |
| parallel rank load (PR 1) | done | pass | used in every load | - | - |
| GTT-cold, decode stage, ring, tail, order, Engram IO | done | pass | measured | blocked (determinism) | pending |
| expert cache | done | pass (CPU oracle) | +19% decode | blocked | pending |
| GPU-cached host pool | done | pass | fails at load | - | - |

## Later (not in PR 1 or 2)

- Megakernel with a pager, after #295.
- Contiguous per-layer cold runs for the prefill ring; heat promotion between steps; overlap of
  stage copies with resident GEMM. Only if a phase profile shows each is the floor.

## Risks

- `main` keeps moving in `runner.zig`; rebase PR 2 just before final qualification.
- 128K on 4 cards may cost expert slots (KV vs experts). 200K and 262K may not fit.
- The expert cache only pays off if decode reuses experts across steps; the hit-rate run decides
  whether it stays in PR 2.
