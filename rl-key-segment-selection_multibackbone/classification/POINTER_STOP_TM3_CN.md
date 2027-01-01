# TM3 逐 Token PointerSTOP 训练交接

## Git 和实现

在 SemanticCache 仓库的 feat/key_selector 分支同步包含 179d9de 的版本。可用 `git merge-base --is-ancestor 179d9de HEAD && echo OK` 检查。以下命令只依赖该提交已有的训练代码，不依赖本机归档目录里的 launch.py 和 .args 文件。

- [model.py](../model.py#L212) 开关 KEY_SELECTOR_POINTER_STOP=1 新建一个可训练的 hidden_dim 维 stop_token。默认关闭，沿用独立线性 stop 头。
- [pointer_logits](../model.py#L225) 把 STOP 经共享 key 投影后追加为最后一个候选，和正文候选用同一 query 做缩放点积。无需扩展 BGE 词表，STOP 不进入文本编码或初始状态池。
- [SFT](../train_key_segment_selector_teacher_forcing.py#L294) 的 teacher forcing、[RL 解码](../model.py#L345) 和 [KL 参考策略](../model.py#L394) 都调用 pointer_logits。K 和问题词约束仍由候选掩码处理。
- [加载权重](../model.py#L219) 可自动识别新 checkpoint 中的 stop_token。加载旧线性头权重时应取消开关。

## 数据和环境

先装好 vcahce 的 Poetry 环境和本地 BGE。Git 不会同步服务器上的模型、虚拟环境和数据。要复用这次自动标签，从原服务器复制下列内容，保持相对路径。每个 η 对应自己的标签。

数据根目录为 /root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960 。

- pairwise/hard_negative_probability.txt，值为 0.75。
- pairwise/prepared/ 中 train、validation 两个 split 的 *_segments.jsonl、*_pairs.jsonl。
- pairwise/runs/concatenated_cosine_eta0.0003_balanced_bce/token_pipeline/forced_k4/ 中 train_specificity_labeled.jsonl 和 validation_specificity_labeled.jsonl。切换 η 时替换路径中的数值。

只改 STOP 可以复用同一 η、K、强制问题词和分词设置的自动标签。从头训练 PointerSTOP SFT，然后 RL 读取新 SFT 的 best_validation_reward.ckpt。不要直接初始化自原独立 STOP 头的 SFT。历史运行使用过代码快照，当前 Git 版本另有问题词掩码及续训支持，以下复现配置，不保证逐位相同。

## 在另一台服务器运行

下面整段在 Bash 中执行。根据机器修改路径。每次使用新的 DATA_ROOT，保留旧实验。默认跑 η=0.0003、KL=0.02。其他三组按下表修改 TOKEN_ETA 和 STAGE。若已有同配置 PointerSTOP SFT，可在同一个 shell 里再运行 bash train_tm3.sh selector 训练无 KL 版。

```bash
set -euo pipefail
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
export PYTHON=/root/SemanticCache/vcahce/.venv/bin/python
export BGE=/root/autodl-tmp/models/bge-base-en-v1.5
if [[ -d /root/autodl-tmp/tm3-training/deps ]]; then
  export PYTHONPATH="/root/autodl-tmp/tm3-training/deps${PYTHONPATH:+:$PYTHONPATH}"
fi
export GPU=0 TOKEN_ETA=0.0003
STAGE=selector_kl
export KEY_SELECTOR_POINTER_STOP=1 PAIR_PROMPT_TOKENS=1
export PAIR_REQUIRE_QUESTION=1 KEY_SELECTOR_STRICT_QUESTION_BUDGET=1
export BALANCED_BCE=1 TOKENIZERS_PARALLELISM=false
unset PAIR_SFT_RESUME_CHECKPOINT
SRC=/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960/pairwise
REL="runs/concatenated_cosine_eta${TOKEN_ETA}_balanced_bce/token_pipeline"
test -x "$PYTHON" && test -s "$BGE/config.json" || exit 1
test "$(cat "$SRC/hard_negative_probability.txt")" = 0.75
DATA_ROOT=$(mktemp -d "/root/autodl-tmp/TM3_PointerSTOP_eta${TOKEN_ETA}_XXXXXX")
export DATA_ROOT
RUN="$DATA_ROOT/pairwise/$REL"
mkdir -p "$RUN"
ln -s "$SRC/prepared" "$DATA_ROOT/pairwise/prepared"
cp "$SRC/hard_negative_probability.txt" "$DATA_ROOT/pairwise/"
for split in train validation; do
  for kind in segments pairs; do
    ln -s "$SRC/prepared/${split}_${kind}.jsonl" "$RUN/"
    test -s "$RUN/${split}_${kind}.jsonl"
  done
  label="${split}_specificity_labeled.jsonl"
  cp "$SRC/$REL/forced_k4/$label" "$RUN/"
  test -s "$RUN/$label"
done
echo "复用 forced_k4 的自动标签" > "$RUN/labels.done"
echo "实验目录 $RUN"
bash train_tm3.sh sft
"$PYTHON" - "$RUN/sft/best_validation_reward.ckpt" <<'PY'
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["selector_state_dict"]
assert "stop_token" in sd and "stop.weight" not in sd
print("PointerSTOP OK", sd["stop_token"].shape)
PY
bash train_tm3.sh "$STAGE"
```

| TOKEN_ETA | STAGE | KL |
|---|---|---|
| 0.0003 | selector_kl | 0.02 |
| 0.003 | selector_kl | 0.02 |
| 0.003 | selector | 0 |
| 0.01 | selector_kl | 0.02 |

若没有自动标签，保留 prepared 数据和难负例配置，把上面从 for split 到写入 labels.done 的整段替换为 `bash train_tm3.sh labels`。此步骤要在空的新 RUN 下做。不要复制旧训练的 .done、sft 或 rl 目录。

SFT 200 轮、batch 32。RL 2000 轮、batch 16、每轮抽 1000 个 anchor，每个一正一负。两阶段 LR 1e-5、seed 42、K=2～4、强制当前问题词。RL 权重位于 $RUN/rl_kl0.02/best.ckpt 或 $RUN/rl/best.ckpt。VC_FLOOR 和固定 δ 属于离线评测参数。
