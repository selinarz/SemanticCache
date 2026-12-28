#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PAIR_PROMPT_TOKENS=1
export TOKEN_ETA=${TOKEN_ETA:-0.003}
export TOKENIZERS_PARALLELISM=false
for stage in labels sft; do
  bash train_tm3.sh "$stage"
done
if [[ "$TOKEN_ETA" == 0.003 ]]; then
  bash train_tm3.sh selector_kl &
  kl_pid=$!
fi
status=0
bash train_tm3.sh selector || status=$?
if [[ -n "${kl_pid:-}" ]]; then wait "$kl_pid" || status=$?; fi
exit "$status"
