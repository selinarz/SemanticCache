#!/usr/bin/env bash
set -euo pipefail
export GPU=3 LABELS=bce MODE=concatenated_cosine ETA=0.003
export GRID="6:0.01 6:0.03 6:0.05 6:0.07 6:0.08"
source "$(dirname "$0")/env.sh"
exec 9>"$run/test_selector_kl.lock"
flock -n 9 || exit 1
exec >>"$run/test_selector_kl.log" 2>&1
[[ ! -s "$run/test_selector_kl.done" ]] || exit 0
trap 'echo "$(date -Is) Exit status $?"' EXIT
echo "$(date -Is) Waiting for selector_bce_kl on GPU 3"
while tmux has-session -t '=selector_bce_kl' 2>/dev/null; do
    sleep 60
done
if [[ ! -s "$run/selector_kl.done" || ! -s "$run/kl_exit_code" || $(cat "$run/kl_exit_code") != 0 ]]; then
    echo "Training did not finish successfully. Skipping evaluation."
    exit 1
fi
test -s "$run/rl_kl0.02/best.ckpt"
echo "$(date -Is) Starting selector_kl evaluation with GRID=$GRID"
bash "$kit/test.sh" selector_kl
date -Is > "$run/test_selector_kl.done"
