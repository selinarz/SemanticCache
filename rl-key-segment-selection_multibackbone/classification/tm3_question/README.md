# TM3 当前问题关键词实验

沿用 balanced BCE 的 TM3 配置。自动标签、SFT 的 reward 评估和 RL 都要求在 2–4 个候选词内至少选择一个当前问题关键词。

在 AutoDL 上从新建实验目录复现。下列 mkdir 会在实验目录已经存在时停止，以保护已有训练。

```bash
set -eu
repo=/root/SemanticCache
d=rl-key-segment-selection_multibackbone
e=$repo/$d/classification/tm3_question
q=/root/autodl-tmp/tm3-question
export ORIG_TM3=/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960
export DATA_ROOT=$q/data
mkdir "$q"
mkdir -p "$q/$d" "$DATA_ROOT/pairwise/prepared"
git -C "$repo" archive HEAD "$d" | tar -x -C "$q"
ln -s "$repo/vcahce" "$q/vcahce"
ln -s "$ORIG_TM3/pairwise/input" "$DATA_ROOT/pairwise/input"
cd "$q/$d"
patch -p1 < "$e/question.patch"
cp "$e/question_candidates.py" "$e/verify_question.py" .
"$repo/vcahce/.venv/bin/python" question_candidates.py
bash "$e/start.sh"
```

训练日志位于 /root/autodl-tmp/tm3-question/pipeline.log。
