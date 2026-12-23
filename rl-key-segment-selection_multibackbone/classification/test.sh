#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
if [[ ${PAIR_MODE:-0} == 1 ]]; then source "$kit/pair_test.sh" "$@"; exit; fi
dataset="$split/test_idset_only.parquet"
test -s "$dataset"
module=benchmarks.benchmark_ucloud
case "$1" in
 base) flags=(--joint-question-history-embedding); dest="$data/base";;
 selector|selector_kl|joint)
 if [[ $1 == joint ]]; then
  module=benchmarks.benchmark_generation_augmented_selector
  ckpt="$run/joint/best.ckpt"
 elif [[ $1 == selector_kl ]]; then ckpt="$run/rl_kl0.02/best.ckpt"
 else ckpt="$run/rl/best.ckpt"; fi
 test -s "$ckpt"
 if [[ "$mode" == segment_maxsim ]]; then
  export MVR_BOUNDARIES="$MVR_DIR/test_boundaries.json"
  if [[ ! -s "$MVR_BOUNDARIES" ]]; then
   weights=("$MVR_DIR"/ckpt/epoch=*.ckpt)
   [[ ${#weights[@]} == 1 && -s ${weights[0]} ]]
   limit=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_segments"])' "$MVR_DIR/fixed_validation.json")
   BGE_MODEL_PATH="$embed" PYTHONPATH="$(dirname "$MVR_DIR"):$PYTHONPATH" \
    "$py" "$kit/mvr_export.py" test "${weights[0]}" "$limit" "$data" "$MVR_BOUNDARIES"
  fi
 fi
 flags=(--key-selector-checkpoint "$ckpt"
  --key-selector-min-k 2 --key-selector-max-k 4
  --selector-filter-profile classification --selector-word-tokenizer spacy-noun-chunks
  --selector-space-concat-keywords --selector-similarity-mode "$mode"
  --selector-rerank-top-k 30 --selector-audit-sample-limit 1000)
 dest="$run/test_$1";;
 *) exit 2;;
esac
mkdir -p "$dest"
out=$(mktemp -d "$dest/eval_XXXXXX")
echo "Output: $out"
for spec in ${GRID:-6:0.01 6:0.03 6:0.05 6:0.07 6:0.08}; do
 ob=${spec%:*}
 delta=${spec#*:}
 dir="$out/ob${ob}_delta${delta}"
 mkdir "$dir"
 cmd=("$py" -m "$module" --dataset "$dataset" --embedding-model-path "$embed"
   "${flags[@]}" --wrong-candidate-audit-limit 1000 --device cuda --cache-size 100000
   --min-observations "$ob" --question-weight 0.7 --delta "$delta"
   --seed 42 --shuffle --output-dir "$dir")
 printf '%q ' "${cmd[@]}" > "$dir/benchmark_command.txt"
 "${cmd[@]}" 2>&1 | tee "$dir.log"
done
