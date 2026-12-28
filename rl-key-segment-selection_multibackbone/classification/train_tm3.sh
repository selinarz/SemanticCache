#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
workspace=$(cd ../../.. && pwd)
export DATA_ROOT=${DATA_ROOT:-$workspace/Multi-Turn-Semantic-Caching/tm3_closed_2844_398}
export BGE=${BGE:-$workspace/models/bge-base-en-v1.5}
export BART=${BART:-$workspace/models/distilbart-cnn-12-6}
python_default="$workspace/venvs/tm3/bin/python"
if [[ ! -x "$python_default" ]]; then python_default="$workspace/SemanticCache/vcahce/.venv/bin/python"; fi
export PYTHON=${PYTHON:-$python_default}
export BALANCED_BCE=${BALANCED_BCE:-1}
[[ "$BALANCED_BCE" =~ ^[01]$ ]] || { echo "BALANCED_BCE must be 0 or 1"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
export GPU=${GPU:-0} PAIR_DEVICE=cuda PAIR_MODE=1 MODE=concatenated_cosine LABELS=bce ETA=0.003
if [[ "${PAIR_PROMPT_TOKENS:-0}" == 1 ]]; then
 export ETA=${TOKEN_ETA:-0.003}
fi
input="$DATA_ROOT/pairwise/input"
run="$DATA_ROOT/pairwise/runs/${MODE}_eta${ETA}"
if [[ ${BALANCED_BCE:-0} == 1 ]]; then run="${run}_balanced_bce"; fi
if [[ "${PAIR_PROMPT_TOKENS:-0}" == 1 ]]; then run="$run/token_pipeline"; fi
printf 'DATA_ROOT=%s\nRUN=%s\n' "$DATA_ROOT" "$run"
echo "BALANCED_BCE=$BALANCED_BCE"
[[ -x "$PYTHON" ]] || { echo "Check PYTHON=$PYTHON"; exit 1; }
[[ -s "$BGE/config.json" ]] || { echo "Check BGE=$BGE"; exit 1; }
case ${1:-all} in
  check|all)
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" - "$input" <<'PY'
from pathlib import Path
import sys, json
import pyarrow.parquet as pq
from pair_data import read_split
root=Path(sys.argv[1])
assert float((root.parent/'hard_negative_probability.txt').read_text())==0.75
seen=set()
for split in ('train','validation'):
    states,edges=read_split(root,split)
    conv=set(pq.read_table(root/f'{split}.parquet',columns=['conversation_id'])['conversation_id'].to_pylist())
    assert not seen.intersection(conv), 'conversation overlap'
    seen.update(conv)
    with (root/f'{split}_pairs.jsonl').open() as f:
        raw=[json.loads(line) for line in f if line.strip()]
    assert all(r.get('symmetric') is True for r in raw), 'expected symmetric export'
    assert len(edges)==2*len(raw), 'check pair_data.py version, duplicate or unknown labels'
    pos={a for (a,b),(y,h) in edges.items() if y}
    neg={a for (a,b),(y,h) in edges.items() if not y}
    anchors=pos & neg
    candidates={b for a,b in edges if a in anchors}
    print(split,'states',len(states),'unique_pairs',len(raw),'anchors',len(anchors),
          'candidates',len(candidates),'equal',anchors==candidates,'hard_pairs',sum(h for y,h in edges.values())//2)
    if root.parent.parent.name == "tm3_closed_2844_398":
        expected = {"train": (2844,18066), "validation": (398,2943)}
        assert (len(states),len(raw)) == expected[split], "Unexpected dataset size"
        assert anchors == candidates == set(states), "Incomplete anchor coverage"
    assert pos and neg and (split!='train' or anchors)
PY
    ( source ./env.sh
      cd "$code"
      "$py" - <<'PY'
import torch, spacy, tensorboard
import train_key_segment_selector_rl4co, train_key_segment_selector_teacher_forcing
spacy.load("en_core_web_sm")
assert torch.cuda.is_available(), 'GPU unavailable'
print(torch.cuda.get_device_name(0))
PY
    )
    [[ ${1:-all} == check ]] && exit 0
    bash prepare.sh pairs
    for stage in labels sft selector; do bash train.sh "$stage"; done
    test -s "$run/rl/best.ckpt"
    echo "$run/rl/best.ckpt"
    ;;
  prepare) bash prepare.sh pairs ;;
  generator|generator_check)
    [[ -s "$BART/config.json" ]] || { echo "Check BART=$BART"; exit 1; }
    source ./env.sh
    out="$data/runs/pure_generator"
    mkdir -p "$out"
    options=()
    if [[ $1 == generator_check ]]; then
      options=(--check-pairs)
    else
      exec 9>"$out/train.lock"
      flock -n 9 || { echo "Generator already running"; exit 1; }
    fi
    "$py" "$kit/train_pure_generator.py" --reviewed-pairs --data "$input" --output "$out" \
      --generator "$bart" --embedding "$embed" "${options[@]}" 2>&1 | tee -a "$out/$1.log"
    ;;
  joint)
    [[ -s "$BART/config.json" ]] || { echo "Check BART=$BART"; exit 1; }
    [[ -s "$run/sft/best_validation_reward.ckpt" ]] || { echo "Run prepare, labels and sft first"; exit 1; }
    bash train.sh joint ;;
  labels|sft|selector|selector_kl) bash train.sh "$1" ;;
  *) echo 'usage: bash train_tm3.sh [check|all|prepare|labels|sft|selector|selector_kl|generator_check|generator|joint]'; exit 2 ;;
esac
