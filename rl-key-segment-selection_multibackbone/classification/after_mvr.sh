#!/usr/bin/env bash
set -euo pipefail
grid=$(realpath "${1:?Pass the MVR grid directory}")
export MODE=segment_maxsim LABELS=bce ETA=0.003
export MVR_DIR="$grid"
kit=$(cd "$(dirname "$0")" && pwd)
source "$kit/env.sh"
exec 9>"$grid/after_mvr.lock"
flock -n 9 || exit 1
export BGE_MODEL_PATH="$embed"
rates=(1e-4 1e-5)
limits=(2 8)

infer() {
    local stage=$1 dir=$2 limit=$3 output=$4
    local checkpoints=("$dir"/ckpt/epoch=*.ckpt)
    [[ ${#checkpoints[@]} == 1 && -s ${checkpoints[0]} ]]
    PYTHONPATH="$grid:$PYTHONPATH" "$py" "$kit/mvr_export.py" "$stage" "${checkpoints[0]}" "$limit" "$data" "$output"
}

echo "$(date -Is) Waiting for four successful MVR jobs"
for limit in "${limits[@]}"; do
    for rate in "${rates[@]}"; do
        name=mvr_k${limit}_lr${rate}
        dir="$grid/$name"
        while [[ ! -s "$dir/exit_code" ]]; do
            if ! tmux has-session -t "=$name" 2>/dev/null && [[ ! -s "$dir/exit_code" ]]; then
                echo "Missing session and exit status: $name" >&2
                exit 1
            fi
            sleep 60
        done
        [[ $(cat "$dir/exit_code") == 0 ]] || { echo "Failed: $name"; exit 1; }
        echo "$(date -Is) Finished $name"
    done
done
sha256sum -c "$grid/data.sha256"
for limit in "${limits[@]}"; do
    for rate in "${rates[@]}"; do
        dir="$grid/mvr_k${limit}_lr${rate}"
        infer score "$dir" "$limit" "$dir/fixed_validation.json"
    done
done
rate=$("$py" - "$grid" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
scores = {}
for rate in ("1e-4", "1e-5"):
    scores[rate] = sum(json.loads((root / f"mvr_k{limit}_lr{rate}" / "fixed_validation.json").read_text())["bce"]
                       for limit in (2, 8)) / 2
winner = min(scores, key=scores.get)
(root / "selection.json").write_text(json.dumps(dict(mean_bce=scores, learning_rate=winner), indent=2))
print(winner)
PY
)
echo "$(date -Is) Selected learning rate $rate"
train_branch() (
    local limit=$1
    export GPU=$2 CUDA_VISIBLE_DEVICES=$2
    export MVR_DIR="$grid/mvr_k${limit}_lr${rate}"
    if [[ ! -s "$MVR_DIR/boundaries.json" ]]; then
        infer export "$MVR_DIR" "$limit" "$MVR_DIR/boundaries.json"
    fi
    for stage in labels sft selector; do
        echo "$(date -Is) Starting K=$limit $stage"
        bash "$kit/train.sh" "$stage"
    done
    echo "$(date -Is) Finished K=$limit"
)
train_branch 2 0 > "$grid/k2.log" 2>&1 &
first=$!
train_branch 8 1 > "$grid/k8.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
echo "$(date -Is) Downstream exit status $status"
exit "$status"
