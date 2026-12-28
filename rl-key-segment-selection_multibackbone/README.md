# Learned Key-Segment Selection

This is the selection counterpart of MVR-Cache's learned segmentation code. The input prompts are
assumed to have already been split into segments. A shared Pointer Network selects `k` segments from
each prompt without replacement. The selected segments are restored to their original order, joined
with newlines, re-encoded by the frozen BGE model, and compared using direct cosine similarity. The
discrete selection policy is trained with REINFORCE and a greedy self-critical baseline; a sigmoid
calibrator is trained with BCE.

## BGE 整段编码与逐 Token 选择

在配对 RL 训练中启用 `PAIR_PROMPT_TOKENS=1`，启动脚本会传递 `--prompt-tokens`。省略开关或设为 `0` 时沿用原来的分段选择。开关适用于 `selector` 和 `selector_kl`。

### 在当前 ABCD 实验上运行

下面使用已完成 SFT 的 `forced` 副本，要求至少选一个当前问题中的候选（有可用候选时）。在同一个 Bash 终端中执行。可按需修改 GPU 编号。

```bash
experiment=/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/forced
cd "$experiment/rl-key-segment-selection_multibackbone/classification"
export DATA_ROOT="$experiment/data"
export PYTHON=/root/SemanticCache/vcahce/.venv/bin/python
export BGE=/root/autodl-tmp/models/bge-base-en-v1.5
export GPU=0 BALANCED_BCE=1
run="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce"
```

启动前检查。脚本会比较 prepared 与运行目录中的四份输入文件，即使 Token 模式直接读取原文，也需要保留这些文件。配对 JSONL 需要 `prompt_a`、`prompt_b`、`correct`（0 或 1），动态采样要求锚点有正负样本。

```bash
(
  set -e
  test -x "$PYTHON"
  test -s "$BGE/config.json"
  test -s "$run/sft.done"
  test -s "$run/sft/best_validation_reward.ckpt"
  for name in train_segments validation_segments train_pairs validation_pairs; do
    cmp "$DATA_ROOT/pairwise/prepared/$name.jsonl" "$run/$name.jsonl"
  done
  echo "输入检查通过"
)
```

看到“输入检查通过”后启动训练。默认使用已有的分段 SFT 权重初始化，训练 2000 轮，batch size 为 16，K 为 2–4。K 按子词位置计数。若达到上限仍未选到问题候选，强制选择逻辑可额外选一个。

```bash
PAIR_PROMPT_TOKENS=1 bash train_tm3.sh selector
```

如需 KL 版本，将最后的 `selector` 改为 `selector_kl`。原分段版本使用 `bash train_tm3.sh selector`。切换模式会使用不同的日志、锁、完成标记和输出目录。已有对应的完成标记时，脚本会跳过该任务。

### 查看进度与结果

在另一个终端先执行上面的环境设置，再运行以下命令。首轮结束后才会出现指标文件。

```bash
tail -n 20 "$run/selector_tokens.log"
tail -n 2 "$run/rl_tokens/epoch_metrics.jsonl"
```

| 模式 | 日志（相对 `$run`） | 最优检查点 |
| --- | --- | --- |
| Token | `selector_tokens.log` | `rl_tokens/best.ckpt` |
| Token + KL | `selector_kl_tokens.log` | `rl_kl0.02_tokens/best.ckpt` |
| 原分段 | `selector.log` | `rl/best.ckpt` |

### 编码与过滤规则

- [prompt_tokens.py](prompt_tokens.py) 用冻结的 BGE 对每条原文编码，取各位置的隐藏向量。当前 BGE 窗口为 512 个 token（含特殊符号），超长输入保留末尾。原来的 300 个分段上限不适用于此模式。
- 停用词参与编码。选择时按完整单词过滤，跳过词组条目、标点和对话标签，保留否定词及 `US`、`May`、`Will`。候选为空时回退到词汇位置，再回退到有效文本位置。
- Pointer Network 逐步选择位置或 STOP。按原文顺序拼接结果，连续子词可还原为原词。例如同时选中 `ref` 和 `und` 时还原为 `refund`。
- 此开关覆盖配对 RL 训练及其内部验证。在线回放尚未适配 Token 检查点，不能用原 spaCy 回放流程报告该模式的结果。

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
