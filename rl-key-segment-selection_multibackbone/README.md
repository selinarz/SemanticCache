# Learned Key-Segment Selection

This is the selection counterpart of MVR-Cache's learned segmentation code. The input prompts are
assumed to have already been split into segments. A shared Pointer Network selects `k` segments from
each prompt without replacement. The selected segments are restored to their original order, joined
with newlines, re-encoded by the frozen BGE model, and compared using direct cosine similarity. The
discrete selection policy is trained with REINFORCE and a greedy self-critical baseline; a sigmoid
calibrator is trained with BCE.

## BGE 整段编码与逐 Token 选择

启用 `PAIR_PROMPT_TOKENS=1` 后，配对训练从原文重建 Token 标签，随机初始化选择器做 SFT，再用本次 SFT 的最佳验证奖励权重启动 RL。冻结的 BGE 仍使用预训练模型。关闭开关后沿用分段训练。旧的 `rl_tokens`、`rl_kl0.02_tokens` 是迁移实验目录，完整流程的结果在 `token_pipeline/`。

### 当前 ABCD 强制选问题 Token 实验

在同一个 Bash 终端设置环境。下例使用已准备好的 ABCD 配对数据，运行目录按 η 隔离。

```bash
experiment=/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/forced
cd "$experiment/rl-key-segment-selection_multibackbone/classification"
export DATA_ROOT="$experiment/data"
export PYTHON=/root/SemanticCache/vcahce/.venv/bin/python
export BGE=/root/autodl-tmp/models/bge-base-en-v1.5
export GPU=0 BALANCED_BCE=1
export TOKEN_ETA=0.003
run="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta${TOKEN_ETA}_balanced_bce/token_pipeline"
```

确认 `$DATA_ROOT/pairwise/prepared/` 下的 train 和 validation 各有一份 `*_segments.jsonl` 和 `*_pairs.jsonl`。前者提供原始 `prompt` 和 `pair_index`，脚本会重新计算候选。后者提供两侧的原文、配对索引和二元标签。动态采样要求锚点有正负样本。

**从标签开始运行一套实验**，按需把上面的 `TOKEN_ETA` 换为 `0.0003` 或 `0.01`。每次设置后重新计算 `run`。

```bash
bash token_pipeline.sh
```

脚本自动开启 Token 模式。每个 η 生成独立标签并训练一套 SFT。η=0.003 会在 SFT 成功后并行启动普通 RL 和 KL=0.02 的 RL，共用同一个新 SFT 起点。其余两个 η 只运行普通 RL。三个 η 共对应四组 RL。脚本检查各阶段的锁和 `.done` 标记，已有任务运行时无需重复启动。中断后重跑会跳过已完成的阶段，未完成阶段默认从头执行。

如需分阶段执行，可使用以下命令代替上面的一键脚本。开关只对单次命令生效。运行 `selector` 前需要新目录里的 `sft.done` 和 `sft/best_validation_reward.ckpt`。

```bash
PAIR_PROMPT_TOKENS=1 bash train_tm3.sh labels
PAIR_PROMPT_TOKENS=1 bash train_tm3.sh sft
PAIR_PROMPT_TOKENS=1 bash train_tm3.sh selector
# 需要 KL 对照时另行运行
PAIR_PROMPT_TOKENS=1 bash train_tm3.sh selector_kl
```

### 进度与检查点

在另一个终端执行环境设置后，按当前阶段查看对应文件。

```bash
tail -n 10 "$run/labels.log"
tail -n 2 "$run/sft/teacher_forcing_metrics.jsonl"
tail -n 2 "$run/rl/epoch_metrics.jsonl"
tail -n 2 "$run/rl_kl0.02/epoch_metrics.jsonl"
```

| 阶段 | 训练设置 | 输出（相对 `$run`） |
| --- | --- | --- |
| 标签搜索 | Balanced BCE，选择 2–4 个位置，候选不足时按实际数量 | `train_specificity_labeled.jsonl`、`validation_specificity_labeled.jsonl` |
| SFT | 200 轮，batch 32 | `sft/last.ckpt`、`sft/best_validation_reward.ckpt` |
| RL | 2000 轮，batch 16 | `rl/last.ckpt`、`rl/best.ckpt` |
| RL + KL | 2000 轮，batch 16 | `rl_kl0.02/last.ckpt`、`rl_kl0.02/best.ckpt` |

SFT 和 RL 每轮先写临时文件，再原子替换 `last.ckpt`，不要求验证奖励提升。RL 错误审计日志使用 gzip 压缩。

### 选择单位和适用范围

- [prompt_tokens.py](prompt_tokens.py) 使用冻结的 BGE 对原文编码，窗口为 512 个 Token（含特殊符号），超长输入保留末尾。停用词参与编码，过滤只限制可选位置。
- 标签搜索按候选下标选择，`token_positions` 将候选映射至 BGE 序列位置。同一个词在不同位置可以有不同的上下文向量。SFT 和 RL 的验证都按原文顺序还原选中位置，连续子词可拼回原词。
- 强制问题版本要求至少选中一个可用的问题位置。若当前问题只有停用词，则恢复其中的词。没有可用文字的位置不计入问题覆盖率。RL 达到 K 上限仍未满足约束时可补选一个位置。
- 本节覆盖配对标签、SFT、RL 和内部验证。在线回放尚未适配 Token 检查点，请勿使用原 spaCy 回放结果作为此模式的测试指标。

## Segment raw prompts first

`segment_prompts.py` performs dialogue-aware Chinese lexical word segmentation with `jieba` before
pair construction. It preserves every CSV column and adds a JSON-array `segments` column. Install
the tokenizer once with `pip install jieba` (or add `jieba` to the project environment):

```bash
python segment_prompts.py \
  --input /data/ucloud.csv \
  --output /data/ucloud_segmented.csv \
  --format csv \
  --text-column prompt \
  --segments-column segments \
  --granularity word \
  --word-tokenizer jieba
```

JSONL is supported with `--format jsonl`. By default it emits lexical words, retains
`[历史]`/`[当前问题]`, removes punctuation-only tokens and speaker labels, and preserves placeholders
such as `[TOKEN]` and `[IP]`. Use `--keep-speaker` if speaker identity should remain in each word.
The former clause baseline remains available through `--granularity clause`.

## Input

Training, validation, and test files use JSONL. One line is one labeled prompt pair:

```json
{"segments_a":["我被多扣了88元","能不能退款","现在让我重新支付"],"segments_b":["我要申请退款"],"correct":1,"id_a":1,"id_b":1}
{"segments_a":["美国手机短信","网站是什么"],"segments_b":["国内网站无法访问"],"correct":0,"id_a":2,"id_b":3}
```

`correct=1` means that the two prompts can reuse the same cached response; `correct=0` means they
cannot. Additional fields are preserved in `selected_segments.jsonl` for auditing.

## Train

Run from this directory:

```bash
CUDA_VISIBLE_DEVICES=1 python train_key_segment_selector.py \
  --train-jsonl /data/train_segments.jsonl \
  --validation-jsonl /data/validation_segments.jsonl \
  --test-jsonl /data/test_segments.jsonl \
  --embedding-model /data2/zhengzishan/models/bge-base-zh-v1.5 \
  --output-dir /data2/zhengzishan/models/ucloud-key-segment-selector \
  --device cuda \
  --k 2 \
  --epochs 100 \
  --batch-size 16 \
  --lr 1e-4 \
  --patience 10 \
  --seed 42
```

Outputs:

- `best_validation_reward.ckpt`: recommended model for testing.
- `lowest_train_loss.ckpt`: model with the lowest training objective, mainly for overfitting checks.
- `last.ckpt`: latest epoch, suitable for manual resumption support later.
- `metrics.jsonl`: per-epoch metrics.
- `selected_segments.jsonl`: greedy selections and predictions on test (or validation when no test is supplied).

The BGE encoder is frozen. Only the segment selector and two calibration parameters are updated.
MaxSim is not used by this selector.

The selector uses variable-length selection. It always selects at least one word, can stop after any
step, and never selects the final remaining word. Use `--max-k 0` (the default) for no artificial
upper bound beyond `candidate_count - 1`; use a positive `--max-k` only to cap computation.

## Create Splits and Pairs

The segmented CSV is converted into labeled pair JSONL files by `split_segmented_pairs.py`. The split
is performed at `ID_Set` level, preventing the same ID_Set from appearing in train and test:

```bash
python split_segmented_pairs.py \
  --input /data1/zhengzishan/semcache/ucloud/ucloud_v9_word_segmented.csv \
  --output-dir /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9 \
  --train-ratio 0.8 \
  --validation-ratio 0.1 \
  --test-ratio 0.1 \
  --negative-per-positive 1 \
  --seed 42
```

It produces `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `split_report.json`. A positive pair
comes from two rows with the same ID_Set; a negative pair comes from different ID_Sets.

## Plot Training Curves

```bash
python plot_metrics.py \
  --metrics /data2/zhengzishan/models/ucloud-key-selector-v9/metrics.jsonl \
  --output /data2/zhengzishan/models/ucloud-key-selector-v9/reward_curve.png
```

For live curves during training, install TensorBoard and start it in another terminal:

```bash
pip install tensorboard
tensorboard --logdir /data2/zhengzishan/models/ucloud-key-selector-v9-variable/tensorboard --bind_all
```

Then open `http://服务器地址:6006`. The training script writes the current epoch immediately, so
the Scalars page updates while training continues. You can set a different directory with
`--tensorboard-dir`.
