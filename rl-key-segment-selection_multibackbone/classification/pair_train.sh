stage=$1
case "$stage" in labels|sft|selector|selector_kl|joint) ;; *) exit 2;; esac
job="$stage"
token_flags=()
question_flags=()
required_indices=()
if [[ "${PAIR_PROMPT_TOKENS:-0}" == 1 ]]; then
 [[ "$mode" == concatenated_cosine ]] || exit 2
 run="$run/token_pipeline"
 mkdir -p "$run"
 token_flags=(--prompt-tokens)
fi
if [[ "${PAIR_REQUIRE_QUESTION:-0}" == 1 ]]; then
 question_flags=(--require-question-keyword)
 required_indices=(--required-indices-field question_indices)
fi
exec 8>"$run/$job.lock"
flock -n 8 || exit 1
for input in train_segments validation_segments train_pairs validation_pairs; do
 source_file="$shared/$input.jsonl"
 test -s "$source_file"
 if [[ $stage == labels && ! -e "$run/$input.jsonl" ]]; then cp "$source_file" "$run/"; fi
 cmp "$source_file" "$run/$input.jsonl" || { echo "Changed input, use a new DATA_ROOT"; exit 1; }
done
test ! -e "$run/$job.done" || { echo "Already finished $stage"; exit 0; }
exec > >(tee -a "$run/$job.log") 2>&1
train="$run/train_specificity_labeled.jsonl"
val="$run/validation_specificity_labeled.jsonl"
if [[ $stage == sft ]]; then test -s "$run/labels.done"; fi
if [[ $stage != labels && $stage != sft ]]; then test -s "$run/sft.done"; fi
set -x
case "$stage" in
labels)
balance_flags=()
if [[ ${BALANCED_BCE:-0} == 1 ]]; then balance_flags=(--balanced-bce); fi
for subset in validation train; do
 "$py" "$kit/pair_run.py" labels "$run/${subset}_pairs.jsonl" "${token_flags[@]}" --embedding-model "$embed" "${balance_flags[@]}" \
   --input "$run/${subset}_segments.jsonl" --output "$run/${subset}_specificity_labeled.jsonl" \
   --device "${PAIR_DEVICE:-cuda}" --batch-size 256 --similarity-mode "$mode" --eta "$eta" "${required_indices[@]}" --min-keywords 2 --max-keywords 4 --seed 42
done
;;
sft)
sft_resume=()
if [[ -n "${PAIR_SFT_RESUME_CHECKPOINT:-}" ]]; then
 sft_resume=(--resume-checkpoint "$PAIR_SFT_RESUME_CHECKPOINT")
fi
"$py" "$code/train_key_segment_selector_teacher_forcing.py" "${token_flags[@]}" "${question_flags[@]}" "${sft_resume[@]}" \
  --train-jsonl "$train" --validation-jsonl "$val" \
  --validation-reward-pairs "$run/validation_pairs.jsonl" --similarity-mode "$mode" --reward-min-k 2 --reward-concat space \
  --label-field llm_prompt_keyword_indices --embedding-model "$embed" --output-dir "$run/sft" \
  --device "${PAIR_DEVICE:-cuda}" --epochs 200 --batch-size 32 --embedding-batch-size 256 --lr 1e-5 --weight-decay 1e-4 \
  --gradient-clip 1 --hidden-dim 256 --encoder-layers 2 --attention-heads 4 --max-k 4 --patience 200 --seed 42
ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"

;;
selector|selector_kl)

output="$run/rl"
extra=()
if [[ "$stage" == selector_kl ]]; then
 output="$run/rl_kl0.02"
 extra=(--selector-kl-weight 0.02)
fi
if [[ ${#token_flags[@]} -gt 0 ]]; then
 extra+=(--prompt-tokens --no-save-every-epoch-checkpoint --train-error-audit-log "$output/train_error_audit.jsonl.gz")
fi
ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"
PYTHONPATH="$code:$PYTHONPATH" "$py" "$kit/pair_run.py" selector \
  --train-jsonl "$run/train_pairs.jsonl" \
  --validation-jsonl "$run/validation_pairs.jsonl" --embedding-model "$embed" \
  --output-dir "$output" --device "${PAIR_DEVICE:-cuda}" --selector-init-checkpoint "$ckpt" "${extra[@]}" \
  --selector-mode keywords --selector-architecture native_transformer --hidden-dim 256 --encoder-layers 2 --attention-heads 4 \
  --lr 1e-5 --gradient-clip-val 1 --precision 32-true --batch-size 16 --entropy-weight 0.0001 \
  "${question_flags[@]}" --min-k 2 --max-k 4 --epochs 2000 --patience 2000 --seed 42 \
  --selection-length-penalty 0 --generic-word-penalty 0 --selection-count-target-ratio 0 \
  --early-stop-penalty 0 --no-filter-stopwords-on-load --similarity-mode "$mode" \
  --space-concat-selected-keywords --dynamic-prompt-pair-sampling --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 --max-segments-per-prompt 300

;;
joint)
joint_extra=()
joint_output="${PAIR_JOINT_OUTPUT_DIR:-$run/joint}"
if [[ ${#token_flags[@]} -gt 0 ]]; then
 joint_extra=(--no-save-every-epoch-checkpoint --train-error-audit-log "$joint_output/train_error_audit.jsonl.gz")
fi
"$py" "$kit/pair_run.py" joint "${token_flags[@]}" "${question_flags[@]}" "${joint_extra[@]}" \
  --selector-init-checkpoint "$run/sft/best_validation_reward.ckpt" \
  --train-jsonl "$run/train_pairs.jsonl" \
  --validation-jsonl "$run/validation_pairs.jsonl" \
  --embedding-model "$embed" \
  --summary-model "$bart" \
  --summary-max-new-tokens 32 \
  --summary-lr 1e-6 \
  --summary-kl-weight 0.02 \
  --summary-repeat-weight 0.1 \
  --no-validation-comparisons \
  --output-dir "$joint_output" \
  --device "${PAIR_DEVICE:-cuda}" \
  --precision bf16-mixed \
  --selector-mode keywords \
  --selector-architecture native_transformer \
  --hidden-dim 256 \
  --encoder-layers 2 \
  --attention-heads 4 \
  --batch-size "${PAIR_JOINT_BATCH_SIZE:-4}" \
  --lr 1e-5 \
  --gradient-clip-val 1 \
  --entropy-weight 0.0001 \
  --min-k 2 \
  --max-k 4 \
  --epochs 2000 \
  --patience 2000 \
  --seed 42 \
  --no-filter-stopwords-on-load \
  --similarity-mode "$mode" \
  --space-concat-selected-keywords \
  --dynamic-prompt-pair-sampling \
  --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 \
  --max-segments-per-prompt 300 \
  --selection-length-penalty 0 \
  --generic-word-penalty 0 \
  --selection-count-target-ratio 0 \
  --early-stop-penalty 0
;;
esac
date -Is > "$run/$job.done"
