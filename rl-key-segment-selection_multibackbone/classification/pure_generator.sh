#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
base=${DATA_ROOT:-/data1/zhengzishan/SemBenchmarkClassification}
root=${GEN_ROOT:-$base/pure_generator_3k600}
prepared="$root/prepared"
out="$root/runs/generator"
# Isolate runtime files from selector runs.
export DATA_ROOT="$root" PAIR_MODE=0 MODE=concatenated_cosine ETA=generator LABELS=bce
source "$kit/env.sh"
split="$base/split_train3000_val600_seed42"
case "${1:-}" in
prepare)
  if [[ ! -d "$split" ]]; then
    DATA_ROOT="$base" bash "$kit/prepare.sh" download
    "$py" "$kit/split_3k600.py" --data-root "$base"
  fi
  "$py" "$kit/prepare_pure_generator.py" "$split" "$prepared"
  ;;
train)
  mkdir -p "$out"
  exec 9>"$out/train.lock"
  flock -n 9 || { echo "Training already active"; exit 1; }
  "$py" "$kit/train_pure_generator.py" --data "$prepared" --output "$out" \
    --generator "$bart" --embedding "$embed" 2>&1 | tee -a "$out/train.log"
  ;;
test)
  ckpt=${CKPT:-$out/best.ckpt}
  test -s "$ckpt" && test -s "$split/test_idset_only.parquet" || {
    echo "Check checkpoint $ckpt and test split $split"; exit 1; }
  mkdir -p "$root/tests"
  dest=$(mktemp -d "$root/tests/ob6_XXXXXX")
  echo "Output: $dest"
  cp "$ckpt" "$dest/best_snapshot.ckpt"
  sha256sum "$dest/best_snapshot.ckpt" > "$dest/snapshot.sha256"
  for delta in 0.03 0.05 0.08; do
    cmd=("$py" "$kit/benchmark_pure_generator.py"
      --dataset "$split/test_idset_only.parquet" --embedding-model-path "$embed"
      --key-generator-model "$bart" --key-generator-max-new-tokens 32
      --key-generator-checkpoint "$dest/best_snapshot.ckpt"
      --selector-space-concat-keywords --selector-similarity-mode concatenated_cosine
      --selector-rerank-top-k 30 --selector-audit-sample-limit 1000
      --wrong-candidate-audit-limit 1000 --device cuda --cache-size 100000
      --min-observations 6 --question-weight 0.7 --delta "$delta"
      --seed 42 --shuffle --output-dir "$dest/ob6_delta$delta")
    printf '%q ' "${cmd[@]}" > "$dest/command_$delta.sh"
    "${cmd[@]}" 2>&1 | tee "$dest/ob6_delta$delta.log"
  done
  date -Is > "$dest/test.done"
  ;;
*) echo "Usage: bash pure_generator.sh prepare|train|test"; exit 2 ;;
esac
