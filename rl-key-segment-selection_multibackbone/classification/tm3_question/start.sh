#!/bin/bash
set -euo pipefail
q=/root/autodl-tmp/tm3-question
cd "$q/rl-key-segment-selection_multibackbone/classification"
export DATA_ROOT="$q/data" PYTHON=/root/SemanticCache/vcahce/.venv/bin/python BGE=/root/autodl-tmp/models/bge-base-en-v1.5 GPU=0 BALANCED_BCE=1 PYTHONPATH=/root/autodl-tmp/tm3-training/deps
exec 9>"$q/lock"
flock -n 9
exec >>"$q/pipeline.log" 2>&1
trap 'echo $? > "$q/pipeline.exit"' EXIT
bash train_tm3.sh labels
"$PYTHON" - "$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce" <<'PY'
from pathlib import Path
import sys,json
for name,n in [('train',2844),('validation',398)]:
 rows=list(map(json.loads,(Path(sys.argv[1])/(name+'_specificity_labeled.jsonl')).open()))
 assert len(rows)==n
 for r in rows:
  idx=r['llm_prompt_keyword_indices']
  assert 2<=len(idx)<=4 and set(idx).intersection(r['question_indices'])
 print(name,n,'question labels verified')
PY
bash train_tm3.sh sft
bash train_tm3.sh selector
