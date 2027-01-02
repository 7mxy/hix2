#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${BENCH_ROOT:?Choose a working directory outside the repository}"
: "${MODEL:?Set the absolute path to the DeepSeek tokenizer directory}"
[[ "$BENCH_ROOT" = /* && "$MODEL" = /* ]]
mkdir -p "$BENCH_ROOT/inputs"
cd "$BENCH_ROOT"
fetch_pinned() {
  local url=$1 dir=$2 rev=$3
  if [[ ! -e "$dir" ]]; then
    git init -q "$dir"
    git -C "$dir" fetch --depth=1 "https://github.com/$url.git" "$rev"
    git -C "$dir" checkout --detach FETCH_HEAD
  fi
  test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
}
fetch_pinned launch80/QualityBench qb 8d23e2f45e99b9b62391d862d296dd82a913a5c0
fetch_pinned THUDM/LongBench lb 2e00731f8d0bff23dc4325161044d0ed8af94c1e
fetch_pinned NVIDIA/RULER ruler db43f92ff634bbce1c33d1fb15858aec4bba509a
fetch_pinned BlivionIaG/benchmarks bb d6671bfd54879d352728ed5a269c3f71cdcc1026
export NLTK_DATA="$BENCH_ROOT/nltk" TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python qb/qualitybench/helpers/build_mrcr.py --ids qb/qualitybench/data/mrcr-ids.json --out inputs
python qb/qualitybench/helpers/build_inputs.py --what needle --tokenizer "$MODEL" --out inputs
curl -fLsS --retry 2 'https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json' -o inputs/longbench.json
(
  cd ruler/scripts
  curl -fLsS --retry 2 https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o data/synthetic/json/squad.json
  for n in 8192 32768 65536 131072; do
    for t in fwe vt niah_multikey_3 qa_1; do
      python data/prepare.py --save_dir "$BENCH_ROOT/inputs/ruler/$n" --task "$t" \
        --tokenizer_path "$MODEL" --tokenizer_type hf --max_seq_length "$n" --num_samples 1 --random_seed 42
      test -s "$BENCH_ROOT/inputs/ruler/$n/$t/validation.jsonl"
    done
  done
)
python "$here/freeze.py" "$MODEL" qb blivion lb ruler
cd inputs
sha256sum -c "$here/inputs.sha256"
