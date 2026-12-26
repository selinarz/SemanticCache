stage=$1
flags=()
case "$stage" in
 base) flags=(--joint-question-history-embedding);;
 generator)
  checkpoint=${TM3_GENERATOR_CKPT:-$data/runs/pure_generator/best.ckpt}
  test -s "$checkpoint" || { echo "Missing generator checkpoint: $checkpoint" >&2; exit 1; }
  flags=(--key-generator-checkpoint "$checkpoint" --key-generator-model "$bart"
    --key-generator-max-new-tokens 32 --selector-space-concat-keywords
    --selector-similarity-mode concatenated_cosine --selector-rerank-top-k 30);;
 selector|selector_kl|joint)
  case "$stage" in
   selector) folder=rl;;
   selector_kl) folder=rl_kl0.02;;
   joint) folder=joint;;
  esac
  checkpoint=${TM3_SELECTOR_CKPT:-$run/$folder/best.ckpt}
  test -s "$checkpoint"
  if [[ "$mode" == segment_maxsim ]]; then
    export MVR_BOUNDARIES="$MVR_DIR/test_boundaries.json"
    test -s "$MVR_BOUNDARIES"
  fi
  flags=(--key-selector-checkpoint "$checkpoint"
    --key-selector-min-k 2 --key-selector-max-k 4
    --selector-filter-profile classification --selector-word-tokenizer spacy-noun-chunks
    --selector-space-concat-keywords --selector-similarity-mode "$mode"
    --selector-rerank-top-k 30);;
 *) exit 2;;
esac
if [[ ${TM3_REQUIRE_QUESTION:-0} == 1 && $stage != base && $stage != generator ]]; then
  flags+=(--selector-require-question-keyword)
fi
case ${TM3_ONLINE:-off} in
  off) ;;
  missing|compare|generate)
    umask 077
    if [[ -z ${TM3_CONFIG:-} && -z ${GR_API_KEY:-} && -r "$repo/../config.json" ]]; then
      export TM3_CONFIG="$repo/../config.json"
    fi
    if [[ -z ${TM3_CONFIG:-} && -z ${GR_API_KEY:-} ]]; then
      read -rs -p "GreatRouter GR_API_KEY (paid requests): " GR_API_KEY
      echo
      [[ -n "$GR_API_KEY" ]] || exit 1
      export GR_API_KEY
    fi ;;
  *) echo "TM3_ONLINE must be off, missing, compare or generate"; exit 2 ;;
esac
mkdir -p "$run/test_$stage"
out=$(mktemp -d "$run/test_$stage/eval_XXXXXX")
echo "Output: $out"
for spec in ${GRID:-6:0.01 6:0.03 6:0.05 6:0.07 6:0.08}; do
 ob=${spec%:*}
 delta=${spec#*:}
 dir="$out/ob${ob}_delta${delta}"
 mkdir "$dir"
 cmd=("$py" "$kit/pair_replay.py" "$stage" --dataset "$split/test.parquet"
   --embedding-model-path "$embed" "${flags[@]}" --device "${PAIR_DEVICE:-cuda}" --cache-size 100000
   --min-observations "$ob" --question-weight 0.7 --delta "$delta" --seed 42 --output-dir "$dir")
 printf '%q ' "${cmd[@]}" > "$dir/benchmark_command.txt"
 "${cmd[@]}" 2>&1 | tee "$dir.log"
done
