# Experimental native DSpine2 b8 on four V620s

This is a single-request C1 experiment for the DeepSeek V4.1 Flash 1214 FITQ2 2.60 bpw checkpoint. HIX2 loads the drafter directly on KFD. The target verifies up to seven proposals per turn. Leave the DSpark companion unloaded.

Use four idle gfx1030 devices in order 0 through 3, TP4, FP16 KV, Linux on little-endian x86-64, and a freshly built host and gfx1030 kernel set from the same revision. Check available RAM and VRAM before starting. The default placement on four 32 GiB cards leaves little headroom. The pack also includes a roughly 5 GiB host projection table.

## Prepare weights offline

Set MODEL to the local target directory and DSPINE_MODEL to the local [DSpine2 b8 checkpoint](https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8). Set PROMPT_TOKENS to the exact token count after applying the server chat template, including any special tokens. Use an even length from 4096 through 131072. The compressed RoPE table covers the final 128 prompt rows and the decode window, so prepare a separate pack for a different length.

Use Python 3.12 with PyTorch, NumPy and safetensors. Both commands run on CPU. Use only trusted local checkpoints and packs. Set PACK to a new directory on private storage with at least 18 GiB available. The thread counts below reproduce the preparation settings used for the experiment. CPU math libraries and reduction order can affect rounding.

```sh
tools=examples/ds41-v620-tp4/dspine2
OMP_NUM_THREADS=8 python "$tools/pack.py" "$MODEL" "$DSPINE_MODEL" "$PACK" \
  --prompt-length "$PROMPT_TOKENS"
OMP_NUM_THREADS=18 python "$tools/project.py" "$PACK"
```

The second step computes the token-only half of the tail projections and publishes the length marker after writing all chunks. The pack contains model weights and derived tables. Neither Python nor PyTorch is used by the server.

## Run one greedy request

From the repository root, use the placement described in the [TP4 example](../README.md).

```sh
export HIX2_DS41_FITQ2_EXPERT_ORDER="$PWD/examples/ds41-v620-tp4/free64-order.json"
export HIX2_DS41_FITQ2_LAYER_SLOTS="$PWD/examples/ds41-v620-tp4/counts-24.json"
HIX2_DS41_FITQ2_D7_DIR="$PACK" ./zig-out/bin/hix2 serve "$MODEL" --offline \
  --hsaco-dir ./zig-out/hsaco --preset ds41-fitq2-v620-tp4-c1
```

D7 defaults to `--prefill-span 1` to leave space for the draft weights. Larger spans allocate extra prefill buffers and may prevent D7 from loading. Explicit span settings take precedence.

Check for `[d7-native] KFD standalone ready`. Omit `--mtp-model` and `--mtp-steps`. Send one request with temperature zero and a limit of 1 through 512 generated tokens. Keep the C1 request defaults. Stop the server after the response. Concurrent requests, repeats, sampling and shorter or longer tokenized prompts are unsupported.

Full-depth prefill remains the default. Adding `--approx-prefill` can change the generated text. Keep that setting identical for separate control runs. This path has no bitwise parity guarantee with the PyTorch drafter. Validate proposals, acceptance, generated token IDs, target verification time and clean shutdown independently.
