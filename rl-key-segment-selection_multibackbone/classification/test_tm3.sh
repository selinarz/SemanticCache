#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
workspace=$(cd ../../.. && pwd)
export DATA_ROOT=${DATA_ROOT:-$workspace/Multi-Turn-Semantic-Caching/tm3_closed_2844_398}
export BGE=${BGE:-$workspace/models/bge-base-en-v1.5}
py_default="$workspace/venvs/tm3/bin/python"
if [[ ! -x "$py_default" ]]; then py_default="$workspace/SemanticCache/vcahce/.venv/bin/python"; fi
export PYTHON=${PYTHON:-$py_default}
export PAIR_MODE=1 BALANCED_BCE=${BALANCED_BCE:-1} MODE=${MODE:-concatenated_cosine} ETA=${ETA:-0.003}
export GRID=${GRID:-4:0.08 6:0.07 6:0.08} GPU=${GPU:-0} LABELS=bce
export TM3_ONLINE=${TM3_ONLINE:-off} TM3_REQUIRE_QUESTION=${TM3_REQUIRE_QUESTION:-0}
echo "TM3 online=$TM3_ONLINE require_question=$TM3_REQUIRE_QUESTION grid=$GRID"
exec bash test.sh "${1:-selector}"
