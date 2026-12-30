# DeepSeek V4.1 Flash on four V620s

Experimental, opt-in serving preset for the 1214 FITQ2 2.60 bpw checkpoint on Linux KFD. Build the host and GPU modules from the same revision.

**Quality warning.** Long prompts can use approximate prefill. The engine can skip layers on the early part of a prompt and run the full stack on the tail. This can change output, even with greedy decoding. The preset disables host prefix checkpoints. Omit the preset for normal full-depth serving. Do not use the preset for correctness baselines.

## Start the server

Set MODEL to the FITQ2 directory and DRAFT to the matching DSpark companion directory. From the repository root, with freshly built gfx1030 modules, run

```sh
export HIX2_DS41_FITQ2_EXPERT_ORDER="$PWD/examples/ds41-v620-tp4/free64-order.json"
export HIX2_DS41_FITQ2_LAYER_SLOTS="$PWD/examples/ds41-v620-tp4/counts-24.json"
./zig-out/bin/hix2 serve "$MODEL" --offline --mtp-model "$DRAFT" \
  --hsaco-dir ./zig-out/hsaco --preset ds41-fitq2-v620-tp4 \
  --prefill-span 1 --no-expert-profile-save
```

The example disables layer batching to preserve the placement budget. It also disables automatic expert profile loading and saving so that a profile from an earlier session cannot supersede the example order. Rebuild the GPU modules after updating the TI8 all-reduce kernel.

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

## Validation still needed

Compare the rebased build with and without the preset on the same host. Include cold long-context retrieval, sustained C1 and C4 decode, mixed arrivals, repeated ABBA ordering, eviction and map checks. Assess quality separately against full-depth prefill before considering any deployment.

## Mixed arrivals

When three streams are decoding and a fourth request arrives, the preset can tune the first prefill chunk of that arrival. With both `hix2_fitq2_mixed_budget` and `hix2_fitq2_mixed_floor` enabled, set `hix2_fitq2_mixed_start` on the arriving request to an integer from 1024 through 2048 in increments of 128. Missing and unsupported values use 1024. Larger initial chunks can shorten the wait for the first token while reducing the active streams’ output rate. Subsequent chunks still follow the latency budget and preserve the full-depth suffix.
