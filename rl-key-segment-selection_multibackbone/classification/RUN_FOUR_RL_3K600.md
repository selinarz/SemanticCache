# SemBenchmarkClassification 3k/600 · 四个 RL 任务迁移与启动

目标机代码根目录为 `/data1/zhengzishan/SemanticCache`。四个任务均从已有 SFT 开始，无需重新划分、生成标签或训练 SFT。本文只启动 RL，不启动测试或原机调度器。以下命令用 Bash 执行。

| 任务 | 输入目录（相对 runs） | 相似度 | 训练输出（相对输入目录） |
|---|---|---|---|
| sel03 | concatenated_cosine_eta0.03 | 空格拼接后余弦 | rl/ |
| max003 | maxsim_eta0.003 | maxsim | rl/ |
| mr | mr | 空格拼接后余弦 | rl/ |
| joint03 | concatenated_cosine_eta0.03 | 选词与摘要拼接后余弦 | joint/ |

## 目标机已有的 SFT 权重

用户已将三份 SFT 权重传到目标机 `/data1/zhengzishan/models`，无需从原机重复传送。启动脚本直接读取该目录下的文件。如果传过去的是 ZIP，请先在目标机解压到该目录，确保文件名与下表一致。

| 训练任务 | /data1/zhengzishan/models 下的权重文件 |
|---|---|
| sel03 和 joint03 | `Selector_and_Joint_Cosine_eta0.03_best_validation_reward.ckpt` |
| max003 | `Selector_MaxSim_eta0.003_best_validation_reward.ckpt` |
| mr | `Selector_MR_legacy_best_validation_reward.ckpt` |

- 四个拼接余弦 BCE 版本中，η=0.03 在第 87 轮取得最高 SFT 验证 reward −0.785186。joint03 与 sel03 从同一份 SFT 独立启动，生成器从预训练 DistilBART CNN 12-6 初始化。
- η 只用于先前的 BCE 伪标签生成。旧 MR 使用 λ=0.0025、μ=0.01。MaxSim 实验使用 `maxsim`。三个版本都保留已经处理好的候选，加载时不再过滤。
- 每组 3,000 条训练记录，600 条验证 prompt 构成固定 1,200 对。每轮动态抽取 1,000 个 anchor，各配一正一负。负例以 0.5 概率从完整 prompt 的 BGE Top-32 异组池采样。纯 Selector 的采样逻辑在同目录的 train_rl_hard.py 中，联合版通过命令行开启。不要给纯 Selector 再叠加一套采样器。
- K=2–4，最多 300 个候选，2,000 轮，seed 42。纯 Selector 用 FP32、batch 16。联合版用 BF16 mixed、batch 4，生成上限 32 个新 token，关闭逐轮三组对照，保留正常验证。

## 1. 在原服务器传送最小训练输入

假设两台机器已同步训练仓库。把 TARGET 改成目标机 SSH 别名或 user@host。本步骤只传送训练数据、脚本和排名记录。目标机使用独立的新目录，不会同步原机正在写入的 RL 输出。原机队列仍然独立运行，迁移前检查是否已开跑，避免重复计费。

```bash
set -euo pipefail
TARGET=your_ssh_alias
SRC=/data1/zhengzishan/SemBenchmarkClassification/retrain_3k600_20261222
DST=/data1/zhengzishan/SemBenchmarkClassification/rl4_3k600_20261222
cd "$SRC"
ssh "$TARGET" "mkdir -p $(dirname "$DST") && mkdir '$DST'"
files=(train_key_segment_selector_rl4co.py train_generation_augmented_selector_rl.py sft_eta_ranking.json)
for r in runs/concatenated_cosine_eta0.03 runs/maxsim_eta0.003 runs/mr; do
  files+=("$r"/{train_rl_hard.py,train_hard_negative_pools.json,validation_pairs_unique.jsonl})
  files+=("$r"/train_*labeled.jsonl)
done
rsync -aR -- "${files[@]}" "$TARGET:$DST/"
sha256sum "${files[@]}" | ssh "$TARGET" "cd '$DST' && cat > inputs.sha256"
scp /home/zhengzishan/Semantic_Caching_MVR/rl-key-segment-selection_multibackbone/classification/RUN_FOUR_RL_3K600.md "$TARGET:$DST/"
```

排名文件只留作记录，里面的原机绝对路径不会传入训练。原实验根目录的 RL 入口包含单独保存 last.ckpt 的逻辑，所以也一起传送。目标机如未准备好这两个预训练模型，在原机同一终端执行下列命令。仅跑纯 Selector 可以跳过 DistilBART。

```bash
ssh "$TARGET" 'mkdir -p /data1/zhengzishan/models'
rsync -aL --exclude=onnx /data2/zhengzishan/models/bge-base-en-v1.5 "$TARGET:/data1/zhengzishan/models/"
rsync -aL /data1/zhengzishan/models/distilbart-cnn-12-6 "$TARGET:/data1/zhengzishan/models/"
```

## 2. 在目标机检查环境并从本文提取启动脚本

目标机需有 tmux、flock、已安装依赖的 vcahce Poetry 环境和同步的训练源码。原机使用 Python 3.10、torch 2.7.1、Lightning 2.6.0、Transformers 4.54.0、rl4co 0.6.0。默认离线加载模型。

```bash
set -euo pipefail
D=/data1/zhengzishan/SemBenchmarkClassification/rl4_3k600_20261222
cd "$D"
sha256sum -c inputs.sha256
(
  cd /data1/zhengzishan/models
  sha256sum -c - <<'SFT_SHA256'
29174932926948864fdc12c8047829aa54590020a26e36eec98b0e80d622442c  Selector_and_Joint_Cosine_eta0.03_best_validation_reward.ckpt
f149a91e523b5487bf2b79ac6cd473d4fb6981893b5105885126f116e7e2a033  Selector_MaxSim_eta0.003_best_validation_reward.ckpt
8f1d4f6d8cbadba2ec7731699f6152776b0f25154f52a8b6829a4026e0907475  Selector_MR_legacy_best_validation_reward.ckpt
SFT_SHA256
)
awk '/^# BEGIN RUN4$/{p=1;next} /^# END RUN4$/{exit} p' RUN_FOUR_RL_3K600.md > run4.sh
test -s run4.sh && bash -n run4.sh
nvidia-smi
bash run4.sh check 0
```

check 打印可见 GPU、BF16 支持和实际导入路径。确认 model.py 来自 rl-key-segment-selection_multibackbone，RL 入口来自迁移目录。若联合训练使用其他卡，可将 0 换成对应编号再检查。

## 3. 在目标机启动四个 tmux

以下假设有四张空闲卡，编号只是示例。单卡时每次只启动一条，上一条成功结束后再启动下一条，均改成可见卡号 0。联合版优先分配支持 BF16 的大显存卡。原调度器检查纯 Selector 至少空闲 9,500 MiB、联合版 30,000 MiB，这些是调度门槛，不能保证峰值不超限。

```bash
D=/data1/zhengzishan/SemBenchmarkClassification/rl4_3k600_20261222
# 1. Selector η=0.03
tmux new-session -d -s cls_sel03 -c "$D" 'bash run4.sh sel03 0'
# 2. Selector MaxSim η=0.003
tmux new-session -d -s cls_max003 -c "$D" 'bash run4.sh max003 1'
# 3. Selector 旧版 MR
tmux new-session -d -s cls_mr -c "$D" 'bash run4.sh mr 2'
# 4. Selector + DistilBART η=0.03
tmux new-session -d -s cls_joint03 -c "$D" 'bash run4.sh joint03 3'
```

## 4. 检查进度和产物

```bash
cd /data1/zhengzishan/SemBenchmarkClassification/rl4_3k600_20261222
tmux ls
tail -n 10 logs/*.log
find runs -type f \( -name best.ckpt -o -name last.ckpt -o -name '*.done' \)
tmux attach -t cls_joint03
```

按 Ctrl+B 再按 D 退出窗格。日志分别为 logs/sel03.log、logs/max003.log、logs/mr.log、logs/joint03.log。每个输出目录下 best.ckpt 按验证 reward 选取，联合版还要通过摘要质量检查。last.ckpt 用于恢复，每 500 轮另存快照。只有进程正常退出才写对应的 .done。若中断且已有 last.ckpt，可执行 `bash run4.sh sel03 0 resume`，其他任务替换任务名与卡号。

## 5. 完整启动脚本和 Python 参数

第 2 节自动提取以下内容。三个纯 Selector 共用一个 Python 调用，case 分别指定各自的目录和相似度。此脚本只跑指定的一个任务。

```bash
# BEGIN RUN4
#!/usr/bin/env bash
job=${1:?use sel03|max003|mr|joint03|check}
GPU=${2:?provide GPU index}
models=/data1/zhengzishan/models
case "$job" in
  sel03|joint03) MODE=concatenated_cosine ETA=0.03 LABELS=bce ckpt="$models/Selector_and_Joint_Cosine_eta0.03_best_validation_reward.ckpt" ;;
  max003) MODE=maxsim ETA=0.003 LABELS=bce ckpt="$models/Selector_MaxSim_eta0.003_best_validation_reward.ckpt" ;;
  mr) MODE=concatenated_cosine LABELS=mr ckpt="$models/Selector_MR_legacy_best_validation_reward.ckpt" ;;
  check) MODE=concatenated_cosine ETA=0.03 LABELS=bce ;;
  *) exit 2 ;;
esac
set -euo pipefail
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=/data1/zhengzishan/SemanticCache
code="$repo/rl-key-segment-selection_multibackbone"
vc="$repo/vcahce"
data="$kit"
split="$data/split_train3000_val600_seed42"
shared="$data/prepared"
embed=${BGE:-/data1/zhengzishan/models/bge-base-en-v1.5}
if [[ -z "${BGE:-}" && ! -d "$embed" && -d /data2/zhengzishan/models/bge-base-en-v1.5 ]]; then
  embed=/data2/zhengzishan/models/bge-base-en-v1.5
fi
bart=${BART:-/data1/zhengzishan/models/distilbart-cnn-12-6}
mode=${MODE:-concatenated_cosine}
eta=${ETA:-0.003}
case "$mode" in maxsim|concatenated_cosine) ;; *) exit 2;; esac
run="$data/runs/${mode}_eta${eta}"
if [[ "${LABELS:-bce}" == mr ]]; then
 [[ "$mode" == concatenated_cosine ]] || exit 2
 run="$data/runs/mr"
elif [[ "${LABELS:-bce}" != bce ]]; then exit 2; fi
mkdir -p "$run/runtime" "$run/mpl"
export TMPDIR="$run/runtime" TEMP="$run/runtime" TMP="$run/runtime" MPLCONFIGDIR="$run/mpl"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export KEY_SELECTOR_SOURCE_DIR="$code" KEY_SELECTOR_LONG_CANDIDATES=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$vc"
py=${PYTHON:-$vc/.venv/bin/python}
if [[ ! -x "$py" ]]; then py=$(poetry env info --executable); fi
export PYTHONPATH="$data:$code:$vc${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [[ $job == check ]]; then
  "$py" - <<'PYTHON'
import torch, model, train_key_segment_selector_rl4co as entry
from model import FrozenSegmentEncoder
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())
print(model.__file__, entry.__file__)
PYTHON
  exit
fi
mkdir -p "$data/logs"
exec 8>"$run/$job.lock"
flock -n 8 || exit 1
exec > >(tee -a "$data/logs/$job.log") 2>&1
train="$run/train_specificity_labeled.jsonl"
[[ $job != mr ]] || train="$run/train_heuristic_mr_labeled.jsonl"
out="$run/rl"
if [[ $job == joint03 ]]; then
  out="$run/joint"
  test -s "$bart/config.json"
fi
for f in "$embed/config.json" "$train" "$ckpt" "$run/validation_pairs_unique.jsonl" "$run/train_hard_negative_pools.json"; do
  test -s "$f" || { echo "Missing $f"; exit 1; }
done
test ! -e "$run/$job.done" || { echo "Already finished"; exit 0; }
extra=()
if [[ ${3:-} == resume ]]; then
  test -s "$out/last.ckpt"
  extra=(--resume-checkpoint "$out/last.ckpt")
elif [[ -e "$out" ]]; then
  echo "Inspect existing output before restart: $out"
  exit 1
fi
set -x
if [[ $job != joint03 ]]; then
"$py" "$run/train_rl_hard.py" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" --embedding-model "$embed" \
  --output-dir "$run/rl" --device cuda --selector-init-checkpoint "$ckpt" \
  --selector-mode keywords --selector-architecture native_transformer --hidden-dim 256 --encoder-layers 2 --attention-heads 4 \
  --lr 1e-5 --gradient-clip-val 1 --precision 32-true --batch-size 16 --entropy-weight 0.0001 \
  --min-k 2 --max-k 4 --save-every-epoch-checkpoint --checkpoint-every-n-epochs 500 --epochs 2000 --patience 2000 --seed 42 \
  --selection-length-penalty 0 --generic-word-penalty 0 --selection-count-target-ratio 0 \
  --early-stop-penalty 0 --no-filter-stopwords-on-load --similarity-mode "$mode" \
  --space-concat-selected-keywords --dynamic-prompt-pair-sampling --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 --max-segments-per-prompt 300 "${extra[@]}"
else
"$py" "$data/train_generation_augmented_selector_rl.py" \
  --selector-init-checkpoint "$ckpt" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" \
  --embedding-model "$embed" \
  --summary-model "$bart" \
  --summary-max-new-tokens 32 \
  --summary-lr 1e-6 \
  --summary-kl-weight 0.02 \
  --summary-repeat-weight 0.1 \
  --summary-audit-size 200 --no-validation-comparisons \
  --output-dir "$run/joint" \
  --device cuda \
  --precision bf16-mixed \
  --selector-mode keywords \
  --selector-architecture native_transformer \
  --hidden-dim 256 \
  --encoder-layers 2 \
  --attention-heads 4 \
  --batch-size 4 \
  --lr 1e-5 \
  --gradient-clip-val 1 \
  --entropy-weight 0.0001 \
  --min-k 2 \
  --max-k 4 \
  --save-every-epoch-checkpoint --checkpoint-every-n-epochs 500 --epochs 2000 \
  --patience 2000 \
  --seed 42 \
  --no-filter-stopwords-on-load \
  --similarity-mode "$mode" \
  --space-concat-selected-keywords \
  --dynamic-prompt-pair-sampling \
  --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 \
  --max-segments-per-prompt 300 \
  --hard-negative-sampling \
  --hard-negative-mode full_prompt \
  --hard-negative-ratio 0.5 \
  --hard-negative-top-k 32 \
  --hard-negative-pools "$run/train_hard_negative_pools.json" \
  --selection-length-penalty 0 \
  --generic-word-penalty 0 \
  --selection-count-target-ratio 0 \
  --early-stop-penalty 0 "${extra[@]}"
fi
date -Is > "$run/$job.done"
# END RUN4
```
