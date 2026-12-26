# HIX2-KIR & HIX2-KIR-Metal Native GLP v3/v4 Specification

| Field | Value |
|---|---|
| **Document Status** | Normative specification (architecture, ABI, lowering, verification, conformance) |
| **Targets** | `HIX2-KIR` (AMD RDNA2/3/3.5/4 Wave32 `/dev/kfd` AQL) · `HIX2-KIR-Metal` (Apple Silicon SIMD32 Metal) |
| **GLP Contract Covered** | `glp.spec_version` `1`, `2`, `3`, `4` (GGUF v3 container) |
| **Upstream Attribution** | [weightle.ss GLP Specification](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md) by Matthieu Suiche ([@msuiche](https://github.com/msuiche)) — v1–v3; Duncan Ogilvie ([@mrexodia](https://github.com/mrexodia)) — v4 RFC & merged revision ([PR #38](https://github.com/msuiche/weightless/pull/38)); and weightle.ss contributors |
| **Companion Docs** | [docs/KIR_SPEC.md](KIR_SPEC.md) · [docs/kir_architecture.md](kir_architecture.md) · [docs/kir_formal_verification.md](kir_formal_verification.md) |

> **Design Invariant:** **Zero Python at runtime, zero per-request graph recompilation, fail-closed container validation, and silicon-audited Wave32/SIMD32 execution.** GLP v1–v4 steering is promoted from a Qwen4-only sidecar (`qwen4_steer.hip` / `Hix2Qwen4SteerArgs`) to a first-class, model-agnostic `HIX2-KIR` and `HIX2-KIR-Metal` op family shared across Qwen4, Mistral-5, DeepSeek-V4.1, LFM3, Inkling-2, and all future architectures.

---

## 1. Current Baseline vs. Normative Target Scope

This specification distinguishes what exists today in `hix2` from the normative v3/v4 unified contract defined below:

| Capability | Current Baseline in `hix2` (Post-`PR #191`) | Remaining / Extended Target |
|---|---|---|
| **GLP spec versions** | `src/loader/glp.zig` parses & validates `glp.spec_version = 1..4` (`clamp`, `stream_convention`, `orientation_margin`, `probe.*`, `layer_biases`, grouped SHA-256). | Maintain full v1–v4 parity as future spec extensions evolve. |
| **Model coverage** | `GlpHookTable` + `glp_runtime.zig` + `kir.glp_*` ops wired on `qwen4`, `mistral5`, and `lfm3`; `deepseek41` config/plan schema validated. | Wire remaining future architectures and `inkling2` upon bringup via the checklist below. |
| **ABI & Kernels** | Shared `abi/common/hix2_glp_abi.h` + `kernels/hip/common/hix2_kir_glp.h` (`<= 32` VGPRs, `0v/0s` spills) + `kernels/metal/common/glp_common.metal` + `GlpHookTable`. | Preserve zero-spill shared GLP helpers across RDNA2/3/3.5/4 and Metal. |
| **Graph & Alpha Updates** | Zero-eager AQL graph execution preserved with `GlpHookTable` and `steer_ctxs` passed cleanly through graphed decode & MTP paths (`PRs #190–#191`). | Per-request GPU-resident `alpha` / layer-mask updates without graph recapture across all models. |
| **Prefix / Radix Cache** | Steering-identity salting (`steer_file`/content hash, `spec_version`, `hook_point`, `clamp`, `tau`, `stream_convention`, `layer_biases`, scales, effective alpha). | Keep prefix isolation strict across all Radix-enabled runners. |
| **Formal & ISA Gates** | `<= 32` VGPRs, `0v/0s` spill, `0B` scratch on `gfx1030`/`gfx1100`, `verify-graph` (`25/25`), and `Hix2Formal.GlpVerifyProof` in Lean 4 (`PR #191`). | Continuous CI enforcement across every PR. |

---

## 2. Normative GLP v1–v4 Math & Metadata Contract

All GLP artifacts use **GGUF v3** (`version == 3`) as the container byte format, with `glp.spec_version` (`uint32`) defining the semantic contract (deliberately distinct from `general.version`). Readers **must not** alias keys from other namespaces to `glp.*`.

### 2.1 Core Modes, Rank-k Subspaces, and Multiplicative Alpha (v1–v2)

1. **`glp.mode` (string; absent → `"add"`):**
   - Recognized values: `"add"` and `"project"`.
   - **Fail-closed:** Any unrecognized value or non-string type **must** abort loading (`error.GlpUnsupportedMode`). Never fall back to `"add"`.
   - **Never fold `alpha` into direction bytes** in `"project"` mode: projection is quadratic in $\|d\|$ ($\alpha (h \cdot d) d$), so scaling $d$ scales removal by $s^2$.
   - **Never merge/sum `"project"` files** across multiple `--steer-file` arguments: two projections do not compose into a projection along their vector sum.
2. **`glp.spec_version` (uint32; absent → `1`):**
   - Recognized values: `1`, `2`, `3`, `4`. Any `0` or `> 4` **must fail closed** (`error.GlpUnsupportedSpecVersion`).
   - Version gates:
     - `rank > 1`, `glp.dir_scales`, or `glp.layer_scales` require `spec_version >= 2`.
     - `glp.hook_point = "hc_fold_pre_engram"` requires `spec_version >= 3`.
     - `glp.clamp`, `glp.stream_convention`, `glp.orientation_margin`, `glp.layer_biases`, `glp.probe_sha256`, or any `probe.*` tensor requires `spec_version >= 4`.
3. **Tensor Container & Layer Indexing:**
   - Every tensor in the file is 1-D `GGML_TYPE_F32` (`F32`) with identical width $D$ across all `direction.*` and `probe.*` tensors, offset-aligned to `general.alignment` (default `32`, power-of-two $\le 4096$). All values **must** be finite (`std.math.isFinite`).
   - Tensor naming: `direction.<N>` for rank-1 (or component `0` of rank-$k$) and `direction.<N>.<j>` ($j = 1 \dots k-1$) for $k > 1$.
   - **Zero-based 1:1 layer mapping:** `direction.N` applies at 0-based execution layer `N` (`0 <= N < num_exec_layers`, where `num_exec_layers == num_layers` on standard decoders and `num_exec_layers == 48` on looped `inkling2_loop`). Never apply a $\pm 1$ offset.
   - **`direction.0` rule:** Rejected (`error.GlpLayer0ForbiddenForHook`) unless `glp.hook_point == "residual_stream_post_layer"` **and** the runtime actually executes layer-0 steering (never silently skip `direction.0`), or the operator explicitly opts in via `--steer-allow-hook-mismatch` (which logs a warning). Fold-site mappings (`hc_fold_pre_engram`) cannot express layer 0.
   - **All-components-present per steered layer:** If a layer `N` supplies any `direction.N*` tensor, all $j \in \{0 \dots k-1\}$ must be present (`error.GlpMissingRankComponent`).
4. **Orthonormal Basis Contract:**
   - Write-time orthogonalization only: when `rank > 1`, `glp.orthonormal = true` **must** be present (`error.GlpOrthonormalFlagRequired`). Readers **must never** re-orthogonalize on load (which would silently alter `content_sha256` semantics and per-direction alpha attribution).
   - **Hard `f64` Gram gate:** For every active layer in `"project"` mode (rank 1 and rank $k$), validate in `f64`:
     $$\max_{0 \le i \le j < k} \left| \sum_{m=0}^{D-1} \hat{v}_{L,i}[m] \cdot \hat{v}_{L,j}[m] - \delta_{ij} \right| \le 10^{-3}$$
     Reject (`error.GlpNonOrthonormalBasis`) if exceeded.
5. **Multiplicative Alpha Composition & `alpha = 0` No-Op:**
   - Effective per-(token, layer, component) scale:
     $$\alpha_{t,L,j} = \alpha_{\text{eff}}(t) \cdot \text{dir\_scales}[j] \cdot \text{layer\_scales}[L] \cdot \text{layer\_mask}[t, L]$$
     where $\alpha_{\text{eff}}(t)$ is the per-request/per-token override (or `glp.alpha_default`, or `1.0` if omitted), `dir_scales` defaults to `1.0` (must parse exact count $k$ of finite floats), and `layer_scales` parses `L:m` finite pairs (missing layers default to `1.0`, out-of-range `L >= num_exec_layers` fails closed). All products must be finite.
   - **Unconditional projective update (v1–v2):**
     $$h \leftarrow h - \sum_{j=0}^{k-1} \alpha_{t,L,j} \left( h \cdot \hat{v}_{L,j} \right) \hat{v}_{L,j}$$
     All dot products $(h \cdot \hat{v}_{L,j})$ **must** be computed against the unmodified input $h$ before subtracting any component.
   - **`alpha = 0` bit-identity invariant:** When $\alpha_{\text{eff}}(t) = 0$ (or `layer_mask[t, L] == 0`), the hook **must** be a true no-op: no arithmetic, no FP16/BF16 round-trip cast, output bit-identical to the unsteered model.

### 2.2 Hyper-Connection Multi-Copy Streams & Fold Site (v3)

| `glp.hook_point` | Min `spec_version` | Application Site & Semantics | Layer Mapping |
|---|---|---|---|
| `residual_stream_post_layer` | `1` | Post-layer accumulated residual after all attention + FFN/MoE writes are folded in (default when key omitted). | Layer `N` output (`N = 0` valid if implemented). |
| `ffn_out_pre_residual` | `1` | FFN / MoE writer output immediately before residual / HC fold. | Layer `N` FFN write. |
| `attn_out_pre_residual` | `1` | Attention writer (`o_proj` / `wo_b`) output immediately before residual / HC fold. | Layer `N` attention write. |
| `hc_fold_pre_engram` | `3` | Post-fold multi-copy HC stream (`[T, C, H]`) immediately after `mhc_post` fold and before Engram / memory injection (or before next layer norm if no Engram). **Atomically paired** with attention writer (`o_proj` / `wo_b`). | Fold consuming layer `N`'s FFN write (runs at start of layer `N+1` for `N < L_last`, after final layer for `N = L_last`). `direction.0` forbidden. |

Normative v3 rules:
1. **Mean-projection over HC copies (legacy v3 / `stream_convention = "mean"`):**
   $$\bar{h} = \frac{1}{C} \sum_{c=0}^{C-1} \text{stream}_c, \qquad \text{stream}_c \leftarrow \text{stream}_c - \Delta(\bar{h}) \quad \forall c \in \{0 \dots C-1\}$$
   Subtracting the same $\Delta \in \mathbb{R}^H$ from every copy shifts the canonical mean $\bar{h}$ by exactly $\Delta$.
2. **Atomic companion attention-writer pairing:** For `hc_fold_pre_engram`, a reader **must** arm both the post-fold stream site **and** the layer's attention output writer (`o_proj` / `wo_b`, `sub_out`) with the same direction stack, probe/bias/clamp parameters, and effective alpha schedule. If a model/backend cannot arm both halves, it **must refuse** the file (`error.GlpCannotArmCompanionWriter`).
3. **Hook mismatch vs. `glp.derived_at`:**
   - If `glp.hook_point` does not match the target model's supported hook site, fail closed (`error.GlpHookPointMismatch`) unless `--steer-allow-hook-mismatch` is explicitly passed (which logs a warning).
   - `glp.derived_at` records where the direction was captured (absent = same as `hook_point`). If `glp.derived_at != glp.hook_point`, **warn and proceed** (do not fail closed); inspect tooling must surface both fields.

### 2.3 Half-Space Clamping, Stream Conventions, and Oblique Projection (v4)

GLP v4 introduces three orthogonal capabilities (all gated by `glp.spec_version >= 4`), unifying v1–v4 under one closed-form equation per token $t$ and layer $L$:

$$h \leftarrow h - \sum_{j=0}^{k-1} \alpha_{t,L,j} \cdot \phi_{L,j}\!\left( w_{L,j} \cdot r(h) - b_{L,j} \right) \cdot \hat{v}_{L,j}$$

where $r(h)$ is the stream-reduced read representation, $w_{L,j}$ is the read probe (`probe.*`, defaulting to $\hat{v}_{L,j}$ when absent), $b_{L,j}$ is the affine bias (`glp.layer_biases`, defaulting to `0.0`), and $\phi_{L,j}$ is the clamping nonlinearity (`glp.clamp`).

#### 2.3.1 Half-Space Clamping (`glp.clamp`, `glp.orientation_margin`, `glp.clamp_tau`)

| Key | Type | Allowed Values & Rules |
|---|---|---|
| `glp.clamp` | `string` | `"none"` (identity $\phi(z) = z$, default) or `"relu"` ($\phi(z) = \max(0, z - \tau_{L,j})$). **Fatal if unrecognized.** Non-`"none"` requires `glp.spec_version >= 4` and `glp.mode == "project"`. |
| `glp.orientation_margin` | `string` | Optional producer attestation: comma-separated `L:m` (`rank == 1`) or `L.j:m` (`rank > 1`) values of $E[w \cdot h_{\text{pos}}] - E[w \cdot h_{\text{neg}}]$. Every parsed value **must** be finite and strictly $> 0$; fail closed otherwise. If `glp.clamp == "relu"` and key is absent, emit a load warning (reader cannot verify row sign from tensors alone). |
| `glp.clamp_tau` / `glp.layer_taus` | `float32` / `string` | Experimental optional threshold $\tau \ge 0$. `glp.clamp_tau` sets the scalar default threshold (`0.0` when omitted). `glp.layer_taus` uses comma-separated `L:tau` (`rank == 1`) or `L.j:tau` (all `0..k-1` for any listed `rank > 1` layer, every listed `L` must exist in `direction.*`) and **overrides `glp.clamp_tau` per `(L, j)`** when both are present. Any negative $\tau < 0$, non-finite value, missing rank component, or unknown layer **must fail closed** (`error.GlpInvalidClampTau`), as $\tau < 0$ shifts negative-projection tokens past zero and violates the half-space contract. |

**Sign Contract:** Unlike `clamp = "none"`, `glp.clamp = "relu"` is **sign-sensitive**: producers must choose each row's orientation so the target class lies in the positive half-space ($E[w_{L,j} \cdot h_{\text{pos}}] > E[w_{L,j} \cdot h_{\text{neg}}]$) and maintain $w_{L,j} \cdot \hat{v}_{L,j} = +1$. If an inverted raw contrast row needs to be re-oriented at export time, negate all three quantities together — $(\hat{v}_{L,j}, w_{L,j}, b_{L,j}) \to (-\hat{v}_{L,j}, -w_{L,j}, -b_{L,j})$ — so biorthogonality holds with positive orientation margin (`glp.orientation_margin > 0`).

#### 2.3.2 Explicit Stream Conventions (`glp.stream_convention`)

Required when tensor width $D \ne H$ under `spec_version >= 4` (e.g., widened/concatenated multi-copy streams $D = S \cdot H$); **fatal if unrecognized** (`error.GlpUnsupportedStreamConvention`); requires `spec_version >= 4` when explicitly present. When `glp.stream_convention` is omitted on a valid file (v1–v4): width $H$ on single-stream ($S = 1$) uses `single`; width $H$ on multi-copy ($S > 1$) defaults to `mean`; and legacy v1–v3 width $S \cdot H$ on `residual_stream_post_layer` uses `concat` (whereas v4 with $D \ne H$ and omitted `stream_convention` **must fail closed**).

| `glp.stream_convention` | Required Tensor Width $D$ | Read Input $r(h)$ | Clamp & Coefficient | Write Target |
|---|---|---|---|---|
| `single` | $H$ | Stream 0 only: $h[:, 0, :]$ (or uncopied $h$) | 1 scalar $c_j = \phi(w_j \cdot h_0 - b_j)$ | Subtract $\Delta \in \mathbb{R}^H$ from **stream 0 only** (streams $1 \dots S-1$ untouched). |
| `mean` | $H$ | Mean over copies: $\bar{h} = \frac{1}{S}\sum_{s=0}^{S-1} h_s$ | 1 scalar $c_j = \phi(w_j \cdot \bar{h} - b_j)$ | Broadcast-subtract $\Delta \in \mathbb{R}^H$ from **every** stream $s \in \{0 \dots S-1\}$. |
| `per_stream` | $H$ | Each copy $h_s$ independently | $S$ scalars $c_{s,j} = \phi(w_j \cdot h_s - b_j)$ | Subtract $\Delta_s = \sum_j \alpha_j c_{s,j} \hat{v}_j$ **only** from stream $s$. |
| `concat` | $S \cdot H$ | Stream-major flatten $h_{\text{flat}} \in \mathbb{R}^{S \cdot H}$ | 1 scalar $c_j = \phi(w_j \cdot h_{\text{flat}} - b_j)$ | Subtract $\Delta_{\text{flat}} \in \mathbb{R}^{S \cdot H}$, reshape back to $[S, H]$. |

> **Critical Precision Rule:** Stream reduction (`mean`), inner product ($w_j \cdot r(h)$), bias subtraction ($- b_j$), clamp ($\max(0, \cdot - \tau)$), alpha scaling, and residual subtraction **must** execute in **FP32** inside the hook kernel before casting back to the model's activation dtype (`FP16` or `BF16`). BF16 accumulation measurably degrades arithmetic and logic outputs.

#### 2.3.3 Oblique Projection (`probe.*`, `glp.layer_biases`, `glp.probe_sha256`)

1. **Read Probe Tensors (`probe.<N>` / `probe.<N>.<j>`):**
   - `F32`, 1-D, finite, non-zero ($\|w_{L,j}\|_2 > 0$). Note: $\|w_{L,j}\|_2 = 1 / \cos(w_{L,j}, \hat{v}_{L,j}) \ge 1$ — **never enforce unit norm on `probe.*`**.
   - **All-or-nothing parity:** If any `probe.*` tensor is present, `probe.*` **must** cover the exact same `(layer, dir)` index set and exact same width $D$ as `direction.*` across every steered layer (`error.GlpProbeParityMismatch`). Mixed orthogonal/oblique files are forbidden (to keep one layer orthogonal inside an oblique file, set `probe.<L> = direction.<L>` and bias `0.0`).
   - **Hard biorthogonality gate:** For every active layer $L$, validate in `f64`:
     $$\max_{0 \le i, j < k} \left| w_{L,i} \cdot \hat{v}_{L,j} - \delta_{ij} \right| \le 10^{-3}$$
     Reject (`error.GlpNonBiorthogonalProbes`) if violated.
   - **Gain warning:** Emit a non-fatal load warning whenever any $\|w_{L,j}\|_2 > 4.0$ (high gain amplifies activation noise).
2. **Affine Layer Biases (`glp.layer_biases`):**
   - Optional under `spec_version >= 4`, valid only with `glp.mode == "project"`.
   - Format: comma-separated `L:b` (`rank == 1`) or `L.j:b` (`rank > 1`) finite floats. Missing layers default to `0.0`.
   - Every referenced layer `L` must exist in `direction.*`, and for `rank > 1` any listed layer must specify all components `0..k-1` (`error.GlpInvalidLayerBiases`).
   - **Affine orthogonal projection:** `glp.layer_biases` without `probe.*` is valid and sets $W = V$, subtracting $b_{L,j}$ from $(\hat{v}_{L,j} \cdot r(h))$ before $\phi$.
   - **v1–v3 bit-exact recovery:** When `probe.*` is absent ($W = V$), `glp.layer_biases` is absent ($b = 0$), and `glp.clamp = "none"` ($\phi = \text{id}$), the v4 kernel reduces algebraically and numerically to the v1–v3 orthogonal projection.
3. **Extended Content Hashing (`glp.content_sha256` & `glp.probe_sha256`):**
   - `glp.content_sha256` hashes raw little-endian tensor payload bytes in **grouped canonical order**:
     $$\text{SHA256}\Big(\, \text{sort}_{(L,j)}(\text{direction}.L.j) \;\|\; \text{sort}_{(L,j)}(\text{probe}.L.j) \,\Big)$$
     When `probe.*` is absent, the second half is empty and the digest is **byte-identical** to v1–v3.
   - If optional `glp.probe_sha256` is present:
     - When `probe.*` tensors exist, verify `SHA256(sort(probe.*))` matches (`error.GlpProbeSha256Mismatch`).
     - An **orphan `glp.probe_sha256` with zero `probe.*` tensors must fail closed** (`error.GlpOrphanProbeSha256`).

### 2.4 Radix / Prefix-Cache Salting & Runtime Gating

#### 2.4.1 Mandatory Prefix-Cache Salt (`RadixTree` & Snapshot Pools)

In `hix2`, KV prefix caching (`src/mem/radix_tree.zig::RadixTree` and per-engine prefix snapshot pools such as `Qwen4PrefixSnapshot` / `VramQwen4PrefixSnapshot`) reuses prefill KV states and recurrent/GDN/conv snapshots across requests. Any steering difference alters all downstream KV states from the first steered layer onward.

Therefore, every prefix-cache lookup and snapshot admission **must** bind a canonical 128-bit or 64-bit `SteerCacheSalt` computed from **all** effective steering state:

$$\text{SteerCacheSalt} = \text{Hash64/128}\Big( \text{steer\_enabled},\; \text{mode},\; \text{computed\_payload\_sha256},\; \text{tensor\_coords},\; \text{spec\_version},\; \text{hook\_point},\; \text{clamp},\; \text{clamp\_tau},\; \text{layer\_taus},\; \text{stream\_convention},\; \text{layer\_biases},\; \text{dir\_scales},\; \text{layer\_scales},\; \text{layer\_filter\_mask},\; \text{alpha\_eff\_bits} \Big)$$

Normative rules:
1. When `--steer-file` is omitted or effective `alpha_eff == 0.0` (canonicalized `+0.0` / `-0.0` → `0x00000000`), `SteerCacheSalt = 0` (stock unsteered prefix pool — safe to share with unsteered requests because `alpha = 0` is bit-identical to stock).
2. Always compute `computed_payload_sha256` from canonical raw `direction.*` / `probe.*` tensor bytes at load time even when `glp.content_sha256` metadata is absent (and verify equality whenever metadata is present). Include canonical per-layer/per-component effective `layer_taus` alongside `clamp_tau`, `mode` (`project` vs. `add`), and canonical sorted `(tensor_kind, L, j)` `tensor_coords` so files differing in payload, thresholds, layer assignments, or mode never alias in prefix/radix caches.
3. Two requests with identical prompt tokens **must not** share a `RadixTree` match or prefix snapshot if their `SteerCacheSalt` differs (even if only `mode`, tensor payloads or layer assignments, `probe.*`, `layer_biases`, `clamp`, `clamp_tau`/`layer_taus`, `stream_convention`, or per-request `steer_alpha` changed).
4. **Current baseline gap to close:** `Qwen4Engine` (`src/model/qwen4/engine.zig::steerAlphaMatchesSnap`) currently checks `steer_alpha_bits` on `snaps[ss]` and skips caching when `sl.sampling.steer_alpha != st.default_alpha`, assuming a static server-wide `--steer-file`. Moving to a `SteerCacheSalt` keyed directly on `RadixTree` / snapshot metadata supports per-request overrides, hot-reloaded or multi-vector steering, and cross-model prefix safety across `qwen4`, `mistral5`, `deepseek41`, and `lfm3`.

#### 2.4.2 Optional Reader-Side Runtime Gating

If an engine enables per-request runtime gating (auto-detecting refusal onset before steering):
1. **Stock bit-identity on gate-off:** Gate-off must behave identically to `alpha = 0` (no hook execution, no cast).
2. **Tool-output injection guard:** If the last turn in the conversation is a tool output (`role == "tool"`), force the gate **off** so untrusted tool payloads cannot flip steering on.
3. **Per-request reset:** Reset gate vote state at prefill start; decode steps inherit the prefill decision of their sequence.
4. **Probe before first steered layer & reuse score:** Probe early layers strictly before the first steered layer using $s_L = \text{mean}_t(w_L \cdot h_t - b_L)$, majority vote ($\ge 2$ of 3 probes), expose an explicit `"off"` switch, and log per-request scores/votes.

---

## 3. First-Class KIR Op Family & Common ABI

Today, GLP steering lives in Qwen4-specific files (`abi/qwen4/hix2_qwen4_abi.h::Hix2Qwen4SteerArgs`, `kernels/hip/qwen4/qwen4_steer.hip`, `src/model/qwen4/types.zig::Qwen4SteerRuntime`). This spec promotes GLP to a shared, model-agnostic KIR subsystem.

### 3.1 Model-Agnostic KIR Op Family

| KIR Op | Mathematical Operation | Hook Sites Served | Notes |
|---|---|---|---|
| `kir.glp_project` | $h \leftarrow h - \sum_j \alpha_{t,L,j}\,\phi(w_{L,j}\cdot r(h) - b_{L,j})\,\hat{v}_{L,j}$ | `residual_stream_post_layer`, `ffn_out_pre_residual` | Supports `single`, `mean`, `per_stream`, `concat` via `stream_convention`; `clamp ∈ {none, relu}`; oblique `probe.*` + `layer_biases`. |
| `kir.glp_hc_fold_project` | $\bar{h} = \text{mean}_c(S_c)$ (or per `stream_convention`), compute $\Delta$ once (or per stream), update $S_c \leftarrow S_c - \Delta$ | `hc_fold_pre_engram` | Operates on `[M, C, H]` multi-copy HC or Wide Residual streams immediately post-fold, pre-Engram/next-norm. |
| `kir.glp_attn_writer_project` | Project attention output `sub_out` (`[M, H]` or `[M, C, H]`) using same `(V, W, b, \phi, \alpha)` stack | `attn_out_pre_residual` & mandatory companion to `hc_fold_pre_engram` | Atomically armed with `kir.glp_hc_fold_project` whenever `hook_point == hc_fold_pre_engram`. Because the attention output writer operates on `H`-wide `sub_out`, `hc_fold_pre_engram` requires `D == H` (`stream_convention ∈ {mean, per_stream, single}`); combining `hc_fold_pre_engram` with `concat` ($D = S \cdot H > H$) **must fail closed** (`error.GlpCannotArmCompanionWriter`) before arming either site. |
| `kir.glp_add` | $h \leftarrow h + \sum_j \alpha_{t,L,j}\,\hat{v}_{L,j}$ | Any additive control-vector site (`mode == .add`) | Legacy llama.cpp `--control-vector` compatibility; rejects `glp.clamp = "relu"` and `probe.*`. |

### 3.2 Common C/Zig ABI (`abi/common/hix2_glp_abi.h`)

All GPU backends (`KfdAql`, `HipThin`, `MetalHal`) and CPU fallback (`CpuHal`) share one `extern "C"` ABI included by `abi/hix2_abi.h`:

```c
#ifndef HIX2_GLP_ABI_H
#define HIX2_GLP_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_GLP_MAX_RANK        64u
#define HIX2_GLP_MAX_BATCH_SLOTS 64u

enum Hix2GlpMode {
    HIX2_GLP_MODE_ADD     = 0u,
    HIX2_GLP_MODE_PROJECT = 1u,
};

enum Hix2GlpClamp {
    HIX2_GLP_CLAMP_NONE = 0u,
    HIX2_GLP_CLAMP_RELU = 1u,
};

enum Hix2GlpStreamConv {
    HIX2_GLP_STREAM_SINGLE     = 0u,
    HIX2_GLP_STREAM_MEAN       = 1u,
    HIX2_GLP_STREAM_PER_STREAM = 2u,
    HIX2_GLP_STREAM_CONCAT     = 3u,
};

enum Hix2GlpActDtype {
    HIX2_GLP_DTYPE_F16  = 0u,
    HIX2_GLP_DTYPE_F32  = 1u,
    HIX2_GLP_DTYPE_BF16 = 2u,
};

enum Hix2GlpHookKind {
    HIX2_GLP_HOOK_RESIDUAL_POST_LAYER = 0u,
    HIX2_GLP_HOOK_FFN_PRE_RESIDUAL    = 1u,
    HIX2_GLP_HOOK_ATTN_PRE_RESIDUAL   = 2u,
    HIX2_GLP_HOOK_HC_FOLD_PRE_ENGRAM  = 3u,
};

/*
 * Per-step GPU-resident control block (double-buffered by io_slot in
 * .host_pinned / MTLResourceStorageModeShared memory).
 * Graph capture binds fixed VAs inside Hix2GlpArgs to these buffers;
 * per-request steer_alpha and layer_mask updates write here in-place
 * with zero graph recapture.
 */
struct Hix2GlpSlotControl {
    float    tok_alpha[HIX2_GLP_MAX_BATCH_SLOTS];          /* [m_tokens] effective request alpha (0.0 => kernel no-op) */
    uint64_t tok_layer_masks[HIX2_GLP_MAX_BATCH_SLOTS][2]; /* [m_tokens][2] per-token layer mask (bit L in word L>>6 => layer L enabled for token t) */
    uint32_t active_tokens;                                /* M <= HIX2_GLP_MAX_BATCH_SLOTS (or overflow via heap tok_alphas_va/tok_layer_masks_va) */
    uint32_t flags;                                        /* bit 0: global_enable */
}; /* 1288 bytes, 8-byte aligned */

/*
 * Unified kernel argument block for HIX2-KIR (HIP) and HIX2-KIR-Metal (MSL).
 * All pointers are 64-bit device/unified VAs (zero raw pointers inside ABI structs).
 */
struct Hix2GlpArgs {
    uint64_t x_io_va;            /* [m_tokens, hc_count, hidden_size] or [m_tokens, D] f16/f32/bf16 */
    uint64_t write_dirs_va;      /* [rank, D] f32 unit orthonormal write basis V (direction.*) */
    uint64_t read_probes_va;     /* [rank, D] f32 biorthogonal read probes W (probe.*, or == write_dirs_va) */
    uint64_t scales_va;          /* [rank] f32 combined (dir_scales[j] * layer_scales[L]) */
    uint64_t biases_va;          /* [rank] f32 affine biases b_{L,j} (0 => all zeros) */
    uint64_t taus_va;            /* [rank] f32 clamp thresholds tau_{L,j} (0 => tau == 0.0f) */
    uint64_t tok_alphas_va;      /* [m_tokens] f32 GPU-resident alpha table (0 => use scalar alpha) */
    uint64_t tok_layer_masks_va; /* [m_tokens][2] uint64_t GPU-resident per-token layer mask table (0 => all layers active) */
    float    alpha;              /* fallback scalar alpha when tok_alphas_va == 0 */
    uint32_t layer_idx;          /* 0-based decoder layer index L (indexes tok_layer_masks_va) */
    uint32_t m_tokens;           /* active token count T */
    uint32_t hidden_size;        /* model hidden_size H (or D when stream_conv == CONCAT) */
    uint32_t rank;               /* subspace rank k in [1..64] */
    uint32_t hc_count;           /* multi-copy stream count C/S (1 for single-stream) */
    uint32_t stream_conv;        /* enum Hix2GlpStreamConv */
    uint32_t clamp_mode;         /* enum Hix2GlpClamp */
    uint32_t dtype;              /* enum Hix2GlpActDtype */
    uint32_t hook_kind;          /* enum Hix2GlpHookKind */
}; /* 104 bytes, 8-byte aligned */

#ifdef __cplusplus
}
static_assert(sizeof(struct Hix2GlpSlotControl) == 1288, "Hix2GlpSlotControl size");
static_assert(sizeof(struct Hix2GlpArgs) == 104, "Hix2GlpArgs size");
#endif

#endif /* HIX2_GLP_ABI_H */
```

**Design notes on `Hix2GlpArgs`:**
1. **`read_probes_va == write_dirs_va` when orthogonal:** Eliminates conditional branches in the inner dot-product loop; v1–v3 orthogonal files bind `read_probes_va = layerDirsVa(r, L)`.
2. **`biases_va == 0` / `taus_va == 0` / `tok_alphas_va == 0` / `tok_layer_masks_va == 0` null-sentinel guards:** All optional tables **must** be null-checked before dereferencing (`biases_va == 0 -> 0.0f`, `taus_va == 0 -> 0.0f`, `tok_alphas_va == 0 -> alpha`, `tok_layer_masks_va == 0 -> all layers enabled`). Never read through a zero VA.
3. **Per-token layer masks + GPU-resident early-exit without CPU graph invalidation:** `Hix2GlpSlotControl` provides 128 per-token layer bits (`[m_tokens][2]`), so `GlpRuntime` enforces `num_exec_layers <= 128` (`L < 128`) whenever `tok_layer_masks_va != 0` (`error.GlpLayerIndexOutOfRange` at load time, and kernel guard `L < 128`). Across all four `kir.glp_*` ops, grid axis `x = blockIdx.x` **always** indexes the request token `t ∈ [0, m_tokens)`. Each workgroup resolves `alpha_t = (tok_alphas_va != 0) ? tok_alphas_va[t] : alpha` and `layer_enabled = (tok_layer_masks_va == 0) || (L < 128 && (((tok_layer_masks_va[t * 2 + (L >> 6)] >> (L & 63)) & 1u) != 0))` (broadcast/kept uniform per token CTA) and **returns immediately if `alpha_t == 0.0f || !layer_enabled` before touching `x_io_va`**, preserving per-request layer filters and `alpha = 0` bit-identity inside a static captured graph.

### 3.3 Shared `GlpHookTable` & Multi-Model Binding Registry

Instead of per-model steer loaders and forward boilerplate, `src/loader/glp.zig` + a shared `src/model/glp_runtime.zig` expose `GlpHookTable`:

```zig
pub const GlpHookSite = struct {
    hook_point: HookPoint,
    /// Virtual addresses of the target activation tensor per TP rank (or bound dynamically per layer).
    stream_kind: enum { single_residual, multi_copy_hc, attn_writer, ffn_writer },
    hc_count: u32,
    hidden_size: u32,
    dtype: ActDtype,
};

pub const GlpHookTable = struct {
    /// Model declares which GLP hook points its forward graph exposes.
    supported_hooks: u8, // bitmask of HookPoint
    default_hook: HookPoint,
    requires_companion_attn_writer_for_fold: bool,
    suppresses_next_layer_norm_fuse: bool,
};
```

How each model family in `hix2` maps onto `GlpHookTable`:

| Model Family | Stream Topology | `default_hook` | Supported Hooks | `GlpHookTable` Site Mapping |
|---|---|---|---|---|
| **Qwen4** (`qwen4_moe`) | `hc_count = 4`, `H = 2048` | `hc_fold_pre_engram` | `hc_fold_pre_engram`, `residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual` | Fold site on `rk.scratch.s` (`[M, 4, H]`, `stream_conv = mean` default for v3 or explicit v4) + paired `rk.scratch.sub_out` (`kir.glp_attn_writer_project`); disables fused next-layer `hc_combine_norm` on active layers. |
| **DeepSeek-V4.1** (`deepseek41`) | `hc_count = 4`, `H = 6144` | `hc_fold_pre_engram` | `hc_fold_pre_engram`, `residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual` | Post-`mhc_post` fold immediately before Engram lookup at layers `{1, 14}` (and pre-next-layer norm elsewhere), paired with `o_proj` (`wo_b`) writer (`kir.glp_attn_writer_project`). |
| **Mistral-5** (`mistral5`) | Wide Residual `S = 3`, `H = 3072` | `residual_stream_post_layer` | `residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual` | `rk.scratch.streams` (`[M, 3, H]`): supports all 4 v4 `stream_convention`s (`single`, `mean`, `per_stream`, `concat` with $D = 3 \cdot 3072 = 9216$); writer hooks on GDP/DSA `attn_out` and dense/Latent-MoE `ffn_out`. |
| **LFM3 / LFM3-Omni** (`lfm3`) | Single residual `S = 1`, `H = 2048` | `residual_stream_post_layer` | `residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual` | Post-layer residual on both `HIX2-KIR` (`lfm3_block.hip`) and `HIX2-KIR-Metal` (`src/model/lfm3/runner.zig`); `direction.0` supported when `hook_point == residual_stream_post_layer`. |
| **Inkling-2** (`inkling2_loop`) | Single residual `S = 1`, `H = 2304` (24 physical layers, `num_exec_layers = 48` visits) | `residual_stream_post_layer` | `residual_stream_post_layer`, `attn_out_pre_residual`, `ffn_out_pre_residual` | **Fixed visit-index convention:** `direction.N` and `probe.N` **always** index the 0-based execution visit `N ∈ [0, 47]` (`num_exec_layers = 48 <= 128`, never physical layer `0..23`), so both loader validation and `tok_layer_masks_va` bounds use `num_exec_layers = 48` and each loop visit can carry distinct steering; when `steer_file != null`, `decode` routes via `AqlGraphCache` (or persistent megakernel only if megakernel dispatches `kir.glp_*` inline). |

---

## 4. Zero-Eager Graph Contract (ROCm `AqlGraphCache` & Metal Replay/ICB)

Per `docs/KIR_SPEC.md` and `tools/kir/graph_contract.zig`, `serve` runs in `.strict_zero_eager` mode (`error.EagerDecodeForbidden` if decode falls back to ungoverned eager dispatch). GLP steering **must** preserve zero-eager execution **without graph cache thrashing**.

### 4.1 Double-Buffered GPU-Resident Control & Zero-Recompilation Invariant

1. **Graph Key Invariance:**
   - Replace per-alpha `steer_sig` fragmentation (`Qwen4GraphKey.steer_sig = (bits << 1) | 1`) with a **single topological bit** `steer_enabled: bool` (plus `hook_kind` / `clamp_mode` / `stream_conv` fixed at model-load time from `--steer-file`).
   - Changing per-request `steer_alpha` (including `0.0` to disable steering for one request in a mixed batch!) or per-request active layer mask **must never** invalidate, evict, or recapture an `AqlGraph` or Metal command sequence.
2. **Double-Buffered Slot Buffers (`io_slot ∈ {0, 1}`):**
   - `GlpRuntime` allocates two host-visible, device-accessible buffers per TP rank (`tok_alphas_bufs[2]` + `tok_layer_masks_bufs[2]`):
     - **ROCm `HIX2-KIR`:** `.host_pinned` (`KfdAql`) updated via CPU store + `sfence` before ringing the AQL doorbell (`src/model/qwen4/forward.zig:8170`).
     - **Apple Silicon `HIX2-KIR-Metal`:** `MTLResourceStorageModeShared` (`MetalHal.allocMem`), where `GpuBuf.va == MTLBuffer.gpuAddress` and `GpuBuf.host_ptr == MTLBuffer.contents`, written directly by Zig before `hix2_metal_replay_ops` / command buffer commit.
   - `Hix2GlpArgs.tok_alphas_va` and `Hix2GlpArgs.tok_layer_masks_va` inside the captured kernarg slab remain **constant** for a given `io_slot`.
   - `PatchKind` (`src/hal/aql_graph.zig`) optionally adds `glp_alpha_buf_va_u64` / `glp_layer_masks_va_u64` if single-graph `io_slot` sharing is desired, or continues indexing `(io_slot)` in the graph key (`<= 2` graphs total regardless of `steer_alpha` values).
3. **Unconditional Kernel Emission + Fast GPU Exit:**
   - Inside a captured graph, `kir.glp_*` is emitted unconditionally for every layer present in the loaded GLP vector (or covered by `--steer-layers`).
   - When `alpha_t == 0.0f` or `tok_layer_masks_va != 0` has token `t`'s bit for layer `L` cleared, the kernel exits on its first uniform per-token branch **before any read/modify/write on `x_io_va`**, preserving bit-exact stock behavior at negligible cost.
4. **Fused Norm-Combine Suppression:**
   - Just as `forward.zig:8710` suppresses fusing the next layer's `hc_combine_norm` on active steered layers (`residual_stream_post_layer` and `hc_fold_pre_engram`), any engine with fused post-residual norm kernels **must** split the fuse point on layers covered by the loaded GLP file's active layer set (static at model load, so graph topology remains fixed across requests).
5. **Metal Replay & ICB Path (`HIX2-KIR-Metal`):**
   - Today (`src/hal/metal_hal.zig` + `src/hal/metal_bridge.m`), `MetalHal.replayGraph` lowers `AqlGraph.fallback_ops` into `hix2_metal_replay_ops` inside a single `MTLCommandBuffer` / `MTLComputeCommandEncoder` (marking all `MTLBuffer`s resident via `useResources:count:usage:` and binding `kernargs` via `[enc setBytes:length:atIndex:0]`), and future Metal 4 `MTLIndirectCommandBuffer` (ICB) encoding binds the same fixed `Hix2GlpArgs` / `MTLBuffer` VAs.
   - Because `setBytes` snapshots kernarg bytes at replay-encode time and `tok_alphas_va` / `tok_layer_masks_va` point to `MTLResourceStorageModeShared` buffers, updating per-request alphas/masks before `replayGraph` requires **zero PSO changes and zero ICB re-encoding**.

---

## 5. Target Lowering & Silicon Verification Gates

### 5.1 `HIX2-KIR` (AMDGPU RDNA2 / RDNA3 / RDNA3.5 / RDNA4 Wave32)

New shared HIP header `kernels/hip/common/hix2_kir_glp.h` and emitted module `kernels/hip/common/glp_common.hip` -> `glp_common.hsaco`:

1. **Workgroup & Reduction Geometry:**
   - `256` threads/workgroup (`8` Wave32 waves), `__launch_bounds__(256)`.
   - Grid: `(m_tokens, 1, 1)` for `kir.glp_project` / `kir.glp_hc_fold_project` / `kir.glp_attn_writer_project`; `(m_tokens, ceil_div(D, 256), hc_rows)` for `kir.glp_add`, where `hc_rows = (stream_conv == HIX2_GLP_STREAM_SINGLE || stream_conv == HIX2_GLP_STREAM_CONCAT) ? 1 : hc_count` and `blockIdx.z` selects copy `s ∈ [0, hc_rows)`. Thus `t = blockIdx.x` indexes `tok_alphas_va` and `tok_layer_masks_va` consistently across all ops.
   - Wave reduction uses `ds_swizzle` butterfly (`hix2_wave_sum_f32` in `hix2_common.h`) followed by `hix2_block_sum_256_f32` over `s_red[8]` (`32 B` LDS) and `s_coeff[64]` (`256 B` LDS) → total **288 B LDS** (`<= 512 B`, zero LDS occupancy bottleneck).
2. **Vectorized Memory Access & Precision:**
   - Align-checked `float4` (`raw_buffer_load_b128` / `global_load_dwordx4`) on `write_dirs_va`, `read_probes_va`, and `F32` `x_io_va`, or `uint2` (`hix2_unpack_h2_word` / `hix2_pack_h2_bits`) on `F16`/`BF16` streams, with scalar tail fallback when `D` or VA is unaligned.
   - All accumulation (`w_j · r(h)`, `- b_j`, `max(0, · - tau)`, `alpha * scale * coeff`, subtraction) runs in `float` (FP32) before rounding to `__fp16` (`__float2half_rn`) or `bf16` (`hix2_f2bf16_rtne_bits`).
3. **Mandatory ISA & VGPR Gates (`build.zig` / `kir check-isa` / `kir verify-isa`):**

| Metric / Rule | `HIX2-KIR` Normative Gate | Notes |
|---|---|---|
| **VGPR ceiling** | **`<= 32` VGPRs** (`kd_vgprs <= 32`) | Tightens current `48`-VGPR limit on `qwen4_steer_project_*` (`build.zig:687-688`); achieves max `16 waves/SIMD` on both `vgpr_granule = 16` (`gfx1030`/`gfx1031`/`gfx1150`) and `vgpr_granule = 24` (`gfx1100`/`gfx1101`/`gfx1151`/`gfx1200`/`gfx1201`). |
| **Spills & Scratch** | **`spill = 0v / 0s`**, **`private_segment_fixed_size = 0 B`** | Zero register spills across all 8 `tools/kir/targets.zig` RDNA targets. |
| **Forbidden ISA** | Zero `flat_load_`, `flat_store_`, `v_movrel`, `s_atomic_`, `buffer_wbinvl1` | Enforced by `kir check-isa` (`zig build isa-audit`). |
| **`kir verify-isa` (Tier 1)** | 1. Every `s_barrier` (RDNA4 `s_barrier_signal`/`s_barrier_wait`) has `exec_state == FULL_UNIFORM` (early-exit `alpha_t == 0` / masked-layer branch depends only on token `t = blockIdx.x`, returns **before** reaching any `__syncthreads()`, or sets `s_coeff[j] = 0` uniformly).<br>2. `s_red` / `s_coeff` LDS writes paired with `lgkmcnt(0)` (`s_wait_dscnt 0`) + barrier before cross-wave reads.<br>3. `ds_swizzle_*` crossbar excluded from addressable LDS checks. | Note: in `qwen4_steer.hip`, `if (alpha_t == 0.0f) return;` precedes `__syncthreads()`; because `alpha_t` and `tok_layer_masks_va[t * 2 + (L >> 6)]` are uniform per token (`blockIdx.x`), all 256 threads in the CTA take the early return identically (`FULL_UNIFORM`). `kir verify-isa` must verify this uniformity via `s_readfirstlane_b32` (`hix2_uniform_u32`). |
| **`kir verify-graph`** | Structural check in `tools/kir/graph_contract.zig`: `GlpRuntime` binds double-buffered `tok_alphas_bufs` / `tok_layer_masks_bufs` and never sets `enable_graphs = false` under `.strict_zero_eager`. | Guarantees zero-eager compliance when steering is active. |

### 5.2 Lean 4 Formal Proof Obligations (`Hix2Formal.GlpVerifyProof`)

Target module: `formal/lean/Hix2Formal/GlpVerifyProof.lean` (pinned to `leanprover/lean4:v4.36.0`, zero Mathlib, zero `sorry`/`admit`, standard Lean axioms `{propext, Classical.choice, Quot.sound}` checked in `.github/workflows/lean4-verify.yml`):

| Theorem / Invariant Group | Exact Property to Prove | Grounded Implementation Target |
|---|---|---|
| **1. Projection Idempotence** | Over rational/exact dot-product model `DotModel`, for rank-$k$ with `W * V^T = I_k`, `alpha = 1`, `b = 0`, `clamp = none`: let $P(h) = h - \sum_{j=0}^{k-1} (w_j \cdot h)\,v_j$. Prove $W \cdot P(h) = 0$ and **$P(P(h)) = P(h)$** (idempotence for both orthogonal $W=V$ and oblique $W \neq V$). | `hix2_kir_glp.h`, `src/loader/glp.zig::applySteerHost` |
| **2. Clamping Non-Negativity & v1–v3 Bit-Exact Recovery** | (a) For any $\tau \ge 0$ and $z$, $\phi_\tau(z) = \max(0, z - \tau) \ge 0$, and $\tau < 0$ is rejected by validation.<br>(b) Half-space identity: at $\tau = 0$, $z > 0 \implies \phi_0(z) = z$ and $z \le 0 \implies \phi_0(z) = 0$.<br>(c) When $W = V$, $b = 0$, `clamp = none`, the v4 dispatch AST reduces identically to the v1–v3 orthogonal projection formula (and `alpha = 0` yields $h' = h$ bit-identically). | `src/loader/glp.zig`, `kernels/hip/common/hix2_kir_glp.h`, `kernels/metal/common/glp_common.metal` |
| **3. Zero-Eager Pointer & Buffer Bounds Stability** | (a) `Hix2GlpArgs` VA slots for `tok_alphas_va` and `tok_layer_masks_va` remain invariant across arbitrary per-request `alpha` and per-token `layer_mask` updates (`patch_count == 0` for alpha/layer changes).<br>(b) Double-buffered `io_slot ∈ {0, 1}` buffer ranges are disjoint, `rank <= 64`, `t < m_tokens`, and `layer_idx < 128` indexes `tok_layer_masks[t][layer_idx >> 6]` in bounds (`< 2`). | `abi/common/hix2_glp_abi.h`, `src/hal/aql_graph.zig`, `src/model/glp_runtime.zig` |

### 5.3 `HIX2-KIR-Metal` (Apple Silicon M-Series SIMD32)

New shared Metal kernel header/file `kernels/metal/common/glp_common.metal` built on `kernels/metal/common/hix2_metal_common.h` and `src/gpu/metal_arch.zig`:

1. **SIMD32 & Threadgroup Geometry:**
   - Apple Silicon executes `APPLE_SIMD_WIDTH = 32` threads per SIMDgroup (`MetalCapabilities.simd_width = 32`), max `1024` threads/TG, `32 KiB` threadgroup memory (`APPLE_TG_MEM_BYTES = 32768`).
   - GLP kernels use `256` threads/threadgroup (`8` SIMDgroups $\times 32$ lanes).
   - Reduction uses `simd_sum(v)` + `threadgroup_barrier(mem_flags::mem_threadgroup)` via `hix2_block_sum_256_f32` (`hix2_metal_common.h:66-75`), consuming `32 B` (`s_red[8]`) + `256 B` (`s_coeff[64]`) = `288 B` threadgroup memory (`< 1%` of `32 KiB`).
2. **FP16 / BF16 / FP32 Accumulation Rules:**
   - `x_io` loads unpack `half2` (`hix2_unpack_h2_word`) or `bfloat` (`float(val)`) into `float` (FP32) immediately.
   - Mean reduction across `hc_count` copies, `w_j · r(h)` dot product, `- b_j`, `max(0.0f, z - tau_j)`, `alpha_t * scale_j * coeff`, and residual subtraction **must** stay in `float` (FP32) end-to-end, casting back with `half(...)` (`hix2_pack_h2_bits`) or `bfloat(...)` only on the final store to `x_io`.
   - `alpha_t == 0.0f` or masked-off layer exits before any load/store on `x_io` (bit-identical to stock).
3. **Unified Memory Zero-Copy Binding & Replay:**
   - All `GlpRuntime` buffers (`write_dirs`, `read_probes`, `scales`, `biases`, `taus`, `tok_alphas[2]`, `layer_mask[2]`) are allocated with `MTLResourceStorageModeShared` (`MetalHal.allocMem`), so `GpuBuf.va == MTLBuffer.gpuAddress` and `GpuBuf.host_ptr == MTLBuffer.contents`.
   - `hix2_metal_replay_ops` (`src/hal/metal_bridge.m:712`) marks all `MTLBuffer`s resident once per compute encoder (`useResources:count:usage:`) and binds `Hix2GlpArgs` (104 B) via `[enc setBytes:(kernarg_base + op->ka_off) length:op->ka_len atIndex:0]`.
   - Because `Hix2GlpArgs` carries `uint64_t` `gpuAddress` VAs directly into unified memory, Metal kernels dereference `device float*` / `device half*` directly (matching `common_ops.metal` / `dense_gemm.metal`) with zero extra buffer binding slots per layer.
4. **Cross-Backend Numerical Parity Tolerance vs. CPU `f64` Reference (`applySteerHost`):**

| Stream Activation Dtype | Parity Gate vs. CPU `f64` Reference (`H <= 8192`, `rank <= 8`, `\|h\|_\infty <= 64`) | Notes |
|---|---|---|
| **FP32** (`HIX2_GLP_DTYPE_F32`) | `max_abs_err <= 1e-5` (typical `~1e-7`–`5e-8`) | Matches `weightless` `GLP.md` Metal (`2.98e-8`) & CUDA (`5.41e-8`) replication bounds. |
| **FP16** (`HIX2_GLP_DTYPE_F16`) | Exact match or `<= 2 ULP(h_ref)` against CPU `f64` reference **rounded to `f16`** | Accumulation/projection runs in FP32 with one final RTNE cast (`half`), avoiding ULP step false positives at `\|h\| = 64` (1 ULP = `0.03125`). |
| **BF16** (`HIX2_GLP_DTYPE_BF16`) | Exact match or `<= 1 ULP(h_ref)` against CPU `f64` reference **rounded to `bf16`** | Accumulation/projection runs in FP32 with one final RTNE cast (`bf16`). |

---

## 6. Conformance Test Matrix & Mandatory New-Model Bringup Checklist

### 6.1 GLP v1–v4 Conformance Test Matrix

Every `glp` implementation in `hix2` **must** pass all rows below (host unit tests + GPU parity tests):

| ID | Category | Test Case | Expected Result |
|---|---|---|---|
| **C1** | Mode & Version | Absent `glp.mode` → `add`; unknown `glp.mode` → fail; `spec_version ∈ {0, 5}` → fail; v2/v3/v4 feature under lower `spec_version` → fail. | Fail-closed (`GlpUnsupportedMode`, `GlpUnsupportedSpecVersion`, `GlpFeatureRequiresSpecV*`). |
| **C2** | Layer Mapping | `direction.0` rejected for `hc_fold_pre_engram`/`*_pre_residual`, accepted for `residual_stream_post_layer` and executes at layer 0; `direction.N` hits layer `N` only. | Exact layer targeting; zero $\pm 1$ drift. |
| **C3** | Rank-k & Ortho | `rank > 1` requires `glp.orthonormal = true`; missing component `direction.N.j` fails; `max\|V V^T - I\| > 1e-3` fails in `f64`. | `GlpOrthonormalFlagRequired`, `GlpMissingRankComponent`, `GlpNonOrthonormalBasis`. |
| **C4** | SHA-256 (v1–v4) | v1–v3 `sha256(directions)` preserved bit-for-bit; v4 oblique `sha256(directions \|\| probes)` out-of-order tensor table passes; corrupt byte fails; orphan `probe_sha256` fails. | `GlpContentSha256Mismatch`, `GlpProbeSha256Mismatch`, `GlpOrphanProbeSha256`. |
| **C5** | Clamp & Sign | `clamp = "unknown"` fails; `clamp = "relu"` with `mode = "add"` fails; negative `orientation_margin` fails; missing `orientation_margin` with `relu` warns; negative `tau` fails. | `GlpUnsupportedClamp`, `GlpClampRequiresProjectMode`, `GlpInvalidOrientationMargin`, `GlpInvalidClampTau`. |
| **C6** | Stream Convention | Unrecognized `stream_convention` fails; $D \ne H$ without `stream_convention` on v4 fails; `single` edits stream 0 only; `mean` edits all copies by $\Delta(\bar{h})$; `per_stream` clamps per copy; `concat` flattens $S \cdot H$. | Exact numerical match vs. CPU `f64` reference for all 4 modes. |
| **C7** | Oblique & Bias | Mixed `probe.*` coverage fails; zero/non-finite probe fails; `max\|W V^T - I\| > 1e-3` fails; `\|w\| > 4` warns; `layer_biases` with missing `rank > 1` dir or missing layer fails; `W = V, b = 0, clamp = none` is bit-exact to v1–v3; $\alpha = 1, b = W \mu_{\text{neg}}$ maps projected coordinates $W P(\mu_{\text{pos}}) = W \mu_{\text{neg}}$ (and $P(\mu_{\text{pos}}) = \mu_{\text{neg}}$ when $\mu_{\text{pos}} - \mu_{\text{neg}} \in \text{span}(V)$). | `GlpProbeParityMismatch`, `GlpNonBiorthogonalProbes`, `GlpInvalidLayerBiases`. |
| **C8** | `hc_fold_pre_engram` | Non-HC model fails; missing companion `attn_writer` support fails; `derived_at != hook_point` warns and proceeds. | Both fold + `o_proj`/`wo_b` armed atomically. |
| **C9** | `alpha = 0` & Zero-Eager | `alpha = 0.0` (both CLI/default and per-request `"steer_alpha": 0.0`) produces **bit-identical** logits/tokens to unsteered stock run; changing `steer_alpha` across `[4.0, 0.0, 1.35]` in consecutive requests produces **zero** new `AqlGraph` / Metal captures. | `0` graph recaptures after warmup; bit-exact `std.mem.eql(u8, ...)` on output tokens & logits. |
| **C10** | Radix Salt | Two identical prompts differing only in `steer_alpha`, `probe.*`, `layer_biases`, `clamp`, `tau`, `stream_convention`, or active layer mask **never** hit the same `RadixTree` / snapshot entry; `alpha = 0` shares stock pool safely. | `0` cross-contamination hits across mismatched salts. |
| **C11** | Silicon & Lean Gates | `glp_common.hsaco` passes `kir check-isa --max-vgprs 32` (`0v/0s` spill, `0B` scratch, `0` forbidden insns) and `kir verify-isa`; `glp_common.metal` passes §5.3 parity (`<= 1e-5` FP32; `<= 2 ULP(h_ref)` against `f16`-rounded ref; `<= 1 ULP(h_ref)` against `bf16`-rounded ref); `Hix2Formal.GlpVerifyProof` passes `lake build` + `#print axioms`. | CI green on `vgpr-and-host-tests`, `isa-audit-core`, `lean4-proofs`, and macOS Metal unit tests. |

### 6.2 Mandatory New-Model Bringup Checklist

Every new model family added to `hix2` (both ROCm `HIX2-KIR` and Apple Silicon `HIX2-KIR-Metal`) **must** satisfy all items below before PR merge:

1. **Declare `GlpHookTable`:** Define the model's supported `HookPoint`s, default hook point, stream count `hc_count` / `S`, and activation dtype in its model descriptor (replacing any ad-hoc `reject*OnlyServeOpts` blocklist).
2. **Wire `GlpRuntime` & Double-Buffered Control:** Initialize shared `GlpRuntime` from `--steer-file` / `--steer-alpha` / `--steer-layers` / `--steer-allow-hook-mismatch` and bind per-request `"steer_alpha"` into the double-buffered `Hix2GlpSlotControl` / `tok_alphas_bufs[2]` without touching graph keys.
3. **Arm All Declared Hook Sites:**
   - Standard residual models: `residual_stream_post_layer` (including layer `0`), `attn_out_pre_residual`, `ffn_out_pre_residual`.
   - Multi-copy HC / Wide Residual models: `hc_fold_pre_engram` (post-fold, pre-Engram/next-norm) **plus** mandatory atomic companion `kir.glp_attn_writer_project` on attention `sub_out` (`o_proj` / `wo_b`), and all 4 `stream_convention`s (`single`, `mean`, `per_stream`, `concat`).
4. **Suppress Post-Hook Norm Fusion on Active Layers:** Ensure fused `combine+norm` / `add+rmsnorm` kernels split at steered layers so projections land *before* the next layer's normalization.
5. **Salt Prefix / Radix Caches:** Thread full `SteerCacheSalt` into the model's `RadixTree` / prefix snapshot matching and admission logic.
6. **Zero-Eager Graph Preservation:** Verify `serve` decode remains `.strict_zero_eager` (`AqlGraphCache` on ROCm, `MetalHal.replayGraph` / ICB on Metal) with `--steer-file` enabled — and if the model uses a persistent megakernel, either execute `kir.glp_*` inline or cleanly route steered runs through `AqlGraphCache` (never eager fallback).
7. **Parity & Conformance Receipt:** Run `test` parity comparing GPU (`HIX2-KIR` / `HIX2-KIR-Metal`) against `glp.applySteerHost` for v1–v4 (rank-k, `clamp = relu`, oblique `probe.*` + `layer_biases`, all applicable `stream_convention`s, and `alpha = 0` bit-identity).

---

## 7. GLP v5 (`spec_version = 5`) & Native Activation-Space Programming (ASP)

`glp_common.{hsaco,metallib}` unifies GLP v1–v5 and native Activation-Space Programming across `HIX2-KIR` (RDNA1/2/3 Wave32, `<= 32` VGPRs on `glp_add`/`glp_project`, `<= 48` VGPRs on `glp_basis`/`act_prog`, `0v/0s` spills, zero `flat_load_`/`flat_store_`) and `HIX2-KIR-Metal` (Apple Silicon SIMD32, unified-memory VA lowering, `<= 296 B` threadgroup memory).

### 7.1 GLP v5 (`set` / `basis` + Linear Gates)

- **Modes & Metadata:** `glp.spec_version = 5` adds `glp.mode = "set" | "basis"`, `glp.gate = "none" | "linear"`, `glp.gate.activation = "identity" | "sigmoid" | "relu"`, and `glp.enabled` (`bool`). Unsupported v5 option combinations fail closed.
- **Tensors:** `basis.Q.<L>.<j>` (or `direction.<L>.<j>`), `target.{pos,neg}.<L>` (`set`, width 1) or `basis.target.{pos,neg}.<L>` (`basis`, width `rank`), optional `basis.mix.<L>` (default `1.0`, clamped `[0, 1]`), and `gate.w.<L>.<j>` / `gate.b.<L>.<j>` when `glp.gate = "linear"`.
- **Update Equation:** For each axis $j \in [0, k)$ with $q_j = h \cdot Q_j$, $t_j = \frac{1 + \alpha}{2}\,\text{pos}_j + \frac{1 - \alpha}{2}\,\text{neg}_j$, $g_j = \text{clamp}(\sigma(w_j \cdot h + b_j), 0, 1)$ (`1.0` when `gate = none`), and $w^{\star}_j = (1 - m_j) q_j + m_j t_j$:
  $$h \leftarrow h + \sum_{j=0}^{k-1} g_j (w^{\star}_j - q_j) Q_j$$
- **ABI & Kernels:** `Hix2GlpV5Args` (`120 B`, including `hc_count` and `stream_conv` across `single`, `mean`, `per_stream`, and `concat`), kernels `hix2_kir_glp_basis_{f16,f32,bf16}` in both `glp_common.hip` and `glp_common.metal`. `alpha = 0` is **not** a no-op in v5 (it selects the midpoint `0.5 * (pos + neg)`); `glp.enabled = false` or `g_j = 0` produces zero change.

### 7.2 Native Activation-Space Programming (`hix2_kir_act_prog_{f16,f32,bf16}`)

Shared fixed-size ABI in `abi/common/hix2_glp_abi.h`:
- `Hix2ActProgInst` (`20 B`, zero padding): `opcode`, `dst_reg`, `src_reg_a`, `src_reg_b`, `vec_idx`, `aux_idx`, `param0`, `param1`, `flags`.
- `Hix2ActProgArgs` (`88 B`): `x_io_va`, `insts_va`, `vecs_va`, `tok_alphas_va`, `tok_layer_masks_va`, `probe_out_va`, `n_insts`, `n_vecs`, `alpha`, `m_tokens`, `hidden_size`, `hc_count`, `stream_conv`, `layer_idx`, `flags`.
- Limits: `HIX2_ACT_PROG_MAX_REGS = 64`, `HIX2_ACT_PROG_MAX_VECS = 128`, `HIX2_ACT_PROG_MAX_INSTS = 512`.

| Opcode | Semantics |
|---|---|
| `READ_PROBE` (`1`) | `reg[dst] = dot(r(h), vec[vec_idx]) + param0`; if `HIX2_ACT_FLAG_EXPORT_PROBE`, writes `probe_out[(tok * n_passes + pass) * n_insts + pc]`. |
| `GATE` (`2`) | `reg[dst] = gate_fn(reg[src_a], tau=param0, margin=param1)` with `fn ∈ {step, relu, sigmoid, clamp, band}` in `flags[3:0]`; `sigmoid` uses scale `(margin == 0) ? 1 : margin`; optional `HIX2_ACT_FLAG_UNIT_CLAMP` clamps to `[0, 1]`. |
| `CONST` (`3`) | `reg[dst] = param0`. |
| `ADD_REG` / `SUB_REG` / `MUL_REG` / `MIN_REG` / `MAX_REG` (`4..8`) | Scalar register combine `reg[dst] = op(reg[src_a], reg[src_b])`. |
| `ADD` (`9`) | `h += am * reg[src_a] * param0 * vec[vec_idx]` (`am = ignore_alpha ? 1 : alpha_t`). |
| `PROJECT` (`10`) | `h -= am * reg[src_a] * (dot(r(h), vec[aux_idx]) + param1) * param0 * vec[vec_idx]`. |
| `SET_BASIS` (`11`) | `h += am * reg[src_a] * (param1 - dot(r(h), vec[aux_idx])) * param0 * vec[vec_idx]`. |
| `NORM_PRESERVE` (`12`) | Rescales `h` so `||r(h')|| == ||r(h_init)||` (zeros if `||h_init|| == 0`; leaves zero if `||h'|| == 0`). |
| `CLAMP_NORM` (`13`) | Rescales `h` so `||r(h')|| <= param0` (`param0 >= 0`). |

- **Deduplication & Interop:** `hix2_kir_glp_basis_impl` and `hix2_kir_act_prog_impl` reuse the shared element load/store, 256-thread block reduction, token/mask/alpha prepare, sigmoid, and stream-convention helpers (`single`, `mean`, `per_stream`, `concat`). `src/loader/glp.zig` provides `ActProgBuilder`, `validateActProg`, `applyActProgHostStreams`, and `lowerGlpPlanToActProg`; `src/model/glp_runtime.zig` mirrors the ABI structs (with `comptime` offset/size checks), loads all 12 kernels from `glp_common.{hsaco,metallib}`, and provides `ActProgRuntime`.
