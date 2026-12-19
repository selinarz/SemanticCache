#!/bin/bash
set -eu
split=$1
export CUDA_VISIBLE_DEVICES="$2" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
run_dir="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$run_dir/../.." && pwd)"
export TMPDIR="$run_dir/tmp" TEMP="$run_dir/tmp" TMP="$run_dir/tmp"
data=/data2/zhengzishan/NewDataset/prompt_variants_spacy_filtered_groupbalanced_train1000_val200
cd "$repo/vcahce"
source .venv/bin/activate
exec > >(tee -a "$run_dir/$split.log") 2>&1
echo "Starting $split on GPU $CUDA_VISIBLE_DEVICES"
if /home/zhengzishan/.local/bin/poetry run python -u "$repo/rl-key-segment-selection_multibackbone/generate_heuristic_sft_labels.py" \
  --input "$data/$split.jsonl" --output "$run_dir/${split}_heuristic_mr_labeled.jsonl" \
  --audit "$run_dir/${split}_heuristic_mr_audit.json" --history-output "$run_dir/${split}_heuristic_mr_history.jsonl" \
  --embedding-model /data2/zhengzishan/models/bge-base-en-v1.5 --device cuda --embedding-batch-size 256 \
  --max-keywords 4 --min-keywords 1 --lambda-repulsion 0.0025 --mu-sparsity 0.01 \
  --initialization random-singleton --search-scope global --local-search add-drop-swap --restarts 1 \
  --max-forward-steps 0 --max-local-steps 0 --separator space --seed 42; then
  echo "Completed $split"
else
  status=$?
  echo "Failed $split with exit status $status"
  exit "$status"
fi
