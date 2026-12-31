#!/bin/bash
set -eu
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
P=/root/SemanticCache/vcahce/.venv/bin/python
D=${OFFLINE_VCACHE_OUTPUT:-/root/autodl-tmp/离线vCache_冻结缓存_全模型}
source offline_vcache_env.sh
if (( $# == 0 )); then
  mkdir -p "$D"
  if ! tmux has-session -t '=offline_vcache_prepare' 2>/dev/null; then
    tmux new-session -d -s offline_vcache_prepare -c "$PWD" "source offline_vcache_env.sh; export OFFLINE_VCACHE_OUTPUT='$D'; $P -u offline_vcache.py prepare >> '$D/准备.log' 2>&1 && bash offline_vcache_start.sh encode score pointer"
  fi
  echo "离线任务目录 $D"
  exit
fi
for stage in "$@";do
 if [[ "$stage" == pointer ]]; then
  tmux has-session -t "=offline_vcache_pointer" 2>/dev/null || tmux new-session -d -s offline_vcache_pointer -c "$PWD" "source offline_vcache_env.sh; export OFFLINE_VCACHE_OUTPUT='$D'; $P -u offline_vcache.py pointer >> $D/pointer.log 2>&1; echo \$? > $D/pointer.exit"
  continue
 fi
 for i in 0 1 2;do
  n="offline_vcache_${stage}_$i"
  tmux has-session -t "=$n" 2>/dev/null && continue
  tmux new-session -d -s "$n" -c "$PWD" "source offline_vcache_env.sh; export OFFLINE_VCACHE_OUTPUT='$D'; set -o pipefail; $P -u offline_vcache.py $stage $i 3 2>&1 | tee -a '$D/$stage$i.log'; echo \$? > '$D/$stage$i.exit'"
 done
done
