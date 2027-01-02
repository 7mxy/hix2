#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL to the local FITQ2 model directory}"
: "${DRAFT:?Set DRAFT to the matching local DSpine2 b8 directory}"
cd "$(dirname "$0")/../.."
extra=()
case "$1" in
    target|d7) ;;
    yoco) extra+=(--approx-prefill) ;;
    *) echo "Use target, d7 or yoco" >&2; exit 2 ;;
esac
ulimit -S -s 16384
export HIX2_DS41_FITQ2_KV_LOAN=3
export HIX2_DS41_FITQ2_KV_PAGES_0=4234432222324444344401140123121124444041
export HIX2_DS41_FITQ2_KV_PAGES_3=3414032140424414333440340302144434331320
export HIX2_DS41_FITQ2_EXPERT_ORDER="$PWD/examples/ds41-v620-tp4/free64-order.json"
export HIX2_DS41_FITQ2_LAYER_SLOTS="$PWD/examples/ds41-v620-tp4/counts-24.json"
export HIX2_DS41_FITQ2_DECODE_MAILBOX=1
export HIX2_DS41_FITQ2_FUSE_ONESHOT=1
export HIX2_DS41_FITQ2_FUSE_WIDE=1
export HIX2_DS41_FITQ2_GREEDY_ORDER=1
export HIX2_DS41_FITQ2_JOINT24=1
exec "${HIX2_BIN:-./zig-out/bin/hix2}" serve "$MODEL" --preset ds41-fitq2-v620-tp4-c1 --offline \
    --hsaco-dir "${HIX2_HSACO_DIR:-$PWD/zig-out/hsaco}" --host 127.0.0.1 --port 18451 \
    --served-model-name deepseek-fitq2 --speculator dspine2 --draft-model "$DRAFT" \
    --max-active-seqs 4 --moe-offload-pct 79 --prefill-span 1 --no-expert-profile-save \
    --kv-cache fp16 --prefill-chunk 4096 "${extra[@]}"
