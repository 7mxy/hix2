# DeepSeek V4.1 Flash on four V620s

Experimental, opt-in serving preset for the 1214 FITQ2 2.60 bpw checkpoint on Linux KFD. Build the host and GPU modules from the same revision.

**Quality note.** Approximate prompt processing (`--approx-prefill`) is **opt-in only** and is NOT enabled by default by this preset. Pass `--approx-prefill` explicitly if you want early-layer skipping on long prompts (which can change output, even with greedy decoding). Omit the preset and `--approx-prefill` for standard full-depth serving and correctness baselines.

## Start the server

Set MODEL to the FITQ2 directory and DRAFT to the matching DSpark companion directory. From the repository root, with freshly built gfx1030 modules, run

```sh
export HIX2_DS41_FITQ2_EXPERT_ORDER="$PWD/examples/ds41-v620-tp4/free64-order.json"
export HIX2_DS41_FITQ2_LAYER_SLOTS="$PWD/examples/ds41-v620-tp4/counts-24.json"
./zig-out/bin/hix2 serve "$MODEL" --offline --mtp-model "$DRAFT" \
  --hsaco-dir ./zig-out/hsaco --preset ds41-fitq2-v620-tp4
```

The example files contain only integer arrays. The first is a permutation of the 384 expert IDs for each of 40 layers. The second contains 40 resident slot counts for each of four ranks. These counts depend on the checkpoint, expert order and memory budget. Supply both to reproduce the example placement. Omit both to let the loader plan placement. The preset reads these two files directly. The upstream `--expert-profile` and `--expert-profile-save` options use a different format. Leave them unset to reproduce this placement.

## Defaults and overrides

| Setting | Default |
|---|---|
| Devices | Four gfx1030 GPUs, IDs 0 through 3, TP4, PP1 |
| Capacity | Four 262144-token slots, FP16 KV, 4096-token chunks |
| Placement | 79% expert offload, host embeddings, SDMA, 0.98 GPU memory utilization |
| Speculation | DSpark with up to five draft tokens, joint verification for eligible greedy groups |
| Request mode | C4 by default. Append `-c1`, `-c2` or `-c4` to select a server default |

Use `--mtp-steps 3` to limit a server to D3. A D5 server can run an individual request with `"hix2_draft_depth": 3`. A D3 server caps a request asking for five at three. Actual depth can be lower depending on the draft model, acceptance and remaining capacity.

The optional request field `hix2_tp4_case` accepts `c1`, `c2`, `c4` or `off`. This selects execution defaults per request. The server does not predict future arrivals. The value `off` removes request defaults only. It leaves server-side options, including prompt processing, in place. Explicit request fields take precedence. Temperature, seed, tools, thinking and output limits remain under client control.

The preset is independent of `--profile`, which selects diagnostic instrumentation. Check the startup line for the mode, TP degree, draft depth, slots, context, chunk and offload. For the example run, check for four layer-slot lines and the actual KV capacity reported by the engine. The preset does not change power limits.

## Check YOCO prefill without moving chunk boundaries

For a cold, single-stream comparison, keep the same 4096-token chunks as
full-depth prefill. Use 2688 as a **minimum** number of full-depth rows.
Forcing exactly 2688 can change chunk shapes even in the lower layers
that run on every token. Greedy output can change as a result.

Use the same model, expert placement, DSpark companion and kernel build
for both runs. Load the five-token draft block to select the 1214 cone
plan, then set request depth to zero to disable drafting. Keep the host
prompt-tail override unset. For the full-depth control, omit
`--approx-prefill` from this command. For the candidate, include it.

```sh
./zig-out/bin/hix2 serve "$MODEL" --offline --mtp-model "$DRAFT" \
  --hsaco-dir ./zig-out/hsaco --preset ds41-fitq2-v620-tp4-c1 \
  --host 127.0.0.1 --port 8080 --served-model-name ds41 \
  --prefill-span 1 --approx-prefill
```

Send the same long prompt to each server in turn. Set `PROMPT` to a UTF-8
text file. The request overrides the preset's tail alignment.

```sh
jq -n --rawfile prompt "$PROMPT" '{
  model: "ds41", messages: [{role: "user", content: $prompt}],
  temperature: 0, seed: 0, max_tokens: 512, hix2_draft_depth: 0,
  hix2_fitq2_gate_norm: true, hix2_fitq2_host_reduce: true,
  hix2_fitq2_wide_prefill: true, hix2_fitq2_tail_cone: true,
  hix2_fitq2_align_tail: false, hix2_fitq2_taper: false
}' | curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
```

Check for `[fitq2-cone] suffix=2688` on the candidate and zero cached
prompt tokens in both runs. Use the server's prompt count after chat
formatting. Only whole chunks with at least 2688 tokens left after them
can stop after layer 20 (zero-based).

| Prompt tokens | Rows through layers 0–20 only | Rows through all 40 layers |
| ---: | ---: | ---: |
| 6783 | 0 | 6783 |
| 6784 | 4096 | 2688 |
| 54174 | 49152 | 5022 |
| 64989 | 61440 | 3549 |

Use `hix2_fitq2_tail_cone: false` on the candidate to compare the more
conservative 4096 minimum. Matching text is a smoke test. A bitwise
check also needs the FP32 logits and live target state at the first
decode step, including every KV and index owner and any pending
compression row. Repeat the full-depth control to check stability.
This experiment leaves the approximate-prefill warning in effect.

## Optional verifier experiments

These switches default to off. Rebuild both the host and the gfx1030 kernels. To test the single-sequence verifier, export the following before starting the server.

```sh
export HIX2_DS41_FITQ2_REFERENCE_SPLIT=1
export HIX2_DS41_FITQ2_SOLO9=1
```

The first switch uses the six-row MLA reduction order for eligible seven, eight and nine row windows with FP16 KV. The second enables grouped verification, narrow indexing when requested and a batched head for eligible nine-row calls. It also enables the matching split on that path. It requires TP4, a 24-row scratch allocation, adaptive LRU expert staging and the tiled verifier. Ring KV and joint requests are excluded.

A window includes the anchor. A D5 server normally verifies six rows. Seven drafts use eight rows. Testing the nine-row path requires a caller that submits eight drafts. These flags do not change the draft limit. Compare the common rows of identical token windows at the same positions and check logits before timing.

### Expert cache and reduction options

With the example placement above and four FP16 contexts, run a separate comparison with these settings.

```sh
export HIX2_DS41_FITQ2_KV_LOAN=3
export HIX2_DS41_FITQ2_KV_PAGES_0=4234432222324444344401140123121124444041
export HIX2_DS41_FITQ2_KV_PAGES_3=3414032140424414333440340302144434331320
export HIX2_DS41_FITQ2_FUSE_ONESHOT=1
export HIX2_DS41_FITQ2_FUSE_WIDE=1
```

**Lending a context discards its cached conversation.** Set the loan limit to 0 to preserve idle sessions. Values 1 through 3 allow the adaptive expert cache to borrow history rows from up to that many idle contexts. Reuse waits for outstanding reads and clears the borrowed range. The optional page maps specify one digit per layer and must fit the computed budget. Omit both to use automatic plans.

The fusion switches combine FP16 all-reduce with the mHC residual update on eligible TP4 paths. The second switch extends the first to compatible two-piece host mailbox reductions. Check the flags independently on the same prompt and verify output, acceptance, evictions and verifier time.

## Validation still needed

Compare the rebased build with and without the preset on the same host. Include cold long-context retrieval, sustained C1 and C4 decode, mixed arrivals, repeated ABBA ordering, eviction and map checks. Assess quality separately against full-depth prefill before considering any deployment.

## Mixed arrivals

When three streams are decoding and a fourth request arrives, the preset can tune the first prefill chunk of that arrival. With both `hix2_fitq2_mixed_budget` and `hix2_fitq2_mixed_floor` enabled, set `hix2_fitq2_mixed_start` on the arriving request to an integer from 1024 through 2048 in increments of 128. Missing and unsupported values use 1024. Larger initial chunks can shorten the wait for the first token while reducing the active streams’ output rate. Subsequent chunks still follow the latency budget and preserve the full-depth suffix.
