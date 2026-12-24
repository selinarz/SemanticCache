# 新服务器 Agent 交接｜SemBenchmarkClassification

**Taskmaster-3 请直接看第 8.5 节**，包含无 ID_Set 的纯 Generator 和 Joint 训练命令。第 8.1–8.4 节只用于 Classification。

**2026-12-25 更新**　复现纯 DistilBART 请先看第 1 节的路径，再直接执行第 8 节。第 2–7 节保留 2026-12-19 的 10k/200 实验，包含 Base、KeySelector 和 Selector + DistilBART。第 8 节使用独立的 3k/600 划分，无需伪标签或 SFT。运行前检查 GPU、tmux 和已有输出。

## 1. 服务器路径与环境

|用途|绝对路径|
|---|---|
|训练代码|`/data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone`|
|测试代码|`/data1/zhengzishan/SemanticCache/vcahce`|
| Poetry 环境|`/data1/zhengzishan/vcahce`|
|数据和实验输出默认根目录|`/data1/zhengzishan/SemBenchmarkClassification`|
|仓库内脚本目录|`/data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification`|
|英文向量模型默认目录|`/data1/zhengzishan/models/bge-base-en-v1.5`|
|摘要模型默认目录|`/data1/zhengzishan/models/distilbart-cnn-12-6`|

注意环境和测试代码的路径不同
同步仓库后直接运行。以下示例使用新服务器路径。原服务器从 /home/zhengzishan/Semantic_Caching_MVR/rl-key-segment-selection_multibackbone/classification 进入。env.sh 通过脚本目录定位两个项目。原服务器可用已有 /data2 模型只读回退，模型下载默认写在 /data1。脚本和索引随仓库同步，数据和权重自行准备。

## 2. 从零获取数据和模型

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
export DATA_ROOT=/data1/zhengzishan/SemBenchmarkClassification
export BGE=/data1/zhengzishan/models/bge-base-en-v1.5
export BART=/data1/zhengzishan/models/distilbart-cnn-12-6
bash prepare.sh download
bash prepare.sh split
# 如果两个模型已经在本地，设置上面对应的路径即可跳过下载
HF_ENDPOINT=https://hf-mirror.com bash models.sh
```

数据源 `vCache/SemBenchmarkClassification`，下载根目录的 train.parquet，约 3.7 GiB，共 45,000 行。下载脚本使用镜像、断点续传并验证 SHA-256。镜像不可用可在 prepare.sh 中将 hf-mirror.com 替换为 huggingface.co，不要跳过校验。模型源为 BAAI/bge-base-en-v1.5 和 sshleifer/distilbart-cnn-12-6。只跑纯 Selector 时不需要 BART。模型下载使用仓库默认版本，包内没有锁定权重修订号。训练和测试默认离线读取。

## 3. 如何得到逐行一致的划分

使用仓库内的的原版 split_dataset.py。它放在 split_train10000_val200_seed42 下，从上一级读取原始 train.parquet。不要用通用随机划分脚本代替。原始文件 SHA-256：

`2dd9eea5aec365ac614e43961e1a6341c88685eb3f1acf362f21c1998985707a`

1. 按 (dataset_name, response_llama_3_8b.strip().casefold()) 排序去重并从 1 编号为 ID_Set。相同回答在不同任务中分开编号。
2. 按 prompt.strip() 聚合，不跨集合拆分同一问题。跨标签的 5 组重复问题全部留在测试。
3. 共享类别至少有 73 条可分配样本，训练、验证、测试下限分别是 50、8、15。按容量和比例分配配额，先分验证后分训练。使用 Python random.Random(42)，按 ID 升序处理，组内按完整问题抽样。各集合保持源文件相对顺序。
4. 使用 verify.py 对 dataset_name、id、prompt、response_llama_3_8b、ID_Set 五列逐行计算有序摘要。脚本自动与 fingerprints.json 比较，不能仅比较行数。原机已从源文件重算分配，三个摘要都匹配。Parquet 压缩字节本身可能因版本变化。

|split_train10000_val200_seed42/|行数|ID_Set 数|
|---|---:|---:|
|train.parquet|10000|15|
|validation.parquet|200|15|
|test.parquet|34800|34|
|test_idset_only.parquet|34800|34|

验证组 ⊆ 训练组 ⊆ 测试组。最后一份是从测试集原顺序抽取 prompt、ID_Set 两列，供所有测试使用。原始 prompt 不做词过滤。已存在划分时用 `bash prepare.sh verify`，它同时重新导出两列测试文件。

## 4. 候选、难负例和验证对

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
bash prepare.sh segment
# 推荐：恢复原机训练难负例池和 400 对验证索引
bash prepare.sh reference
# 替代方案：用原始完整问题和本地 BGE 重新挖掘。二选一，目前不要
# GPU=0 bash prepare.sh mine
```

输出在 DATA_ROOT/prepared/。train_segments.jsonl 和 validation_segments.jsonl 保留原问题。训练编号为数字字符串，验证编号统一加 val_，防止撞号。程序使用 vcahce/benchmarks/selector_tokenizer.py 的同一份 144 词表。spaCy 名词短语优先，过滤整段匹配的虚词，保留短语内虚词和 US、May、Will。少于两个候选时退回 spaCy 单词，再不足则不应用该虚词表。两份 segments 均有原实验摘要校验，失败先排查版本与候选生成代码。

train_hard_negative_pools.json 保存同任务、不同 ID_Set 的原始完整问题 BGE Top-32。validation_pairs_unique.jsonl 有 200 正、100 难负、100 随机负。仓库中的 reference_pools.json 和 reference_pairs.json 只含索引和配对信息，不含原问题。原机验证恢复出的 400 对与原文件逐字段相等。自行重挖时，硬件和浮点并列排序可能改变候选。固定对照后不要在实验中途重挖或替换。

## 5. 主实验：BCE 伪标签 → SFT → 两条独立 RL 分支

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
export LABELS=bce MODE=concatenated_cosine ETA=0.003
GPU=0 bash train.sh labels && GPU=0 bash train.sh sft
# 两条分支共用 SFT。单卡时顺序执行；多卡可分别启动
GPU=0 bash train.sh selector
GPU=1 bash train.sh joint
```

GPU 编号是示例，启动前检查实际空闲显存。单卡可把 1 换为 0。原实验联合训练一般等待至少 33000 MiB 可用；这是调度经验值。若希望断开终端后继续，以下 tmux 示例替代上面的前台训练命令，使用默认路径。已有 tmux 服务时显式传入环境，非默认模型路径也应传入。

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
tmux new-session -d -s cls-sft -c "$PWD" 'export GPU=0 LABELS=bce MODE=concatenated_cosine ETA=0.003; bash train.sh labels && bash train.sh sft'
# 等 sft.done 生成后执行
tmux new-session -d -s cls-selector -c "$PWD" 'GPU=0 LABELS=bce MODE=concatenated_cosine ETA=0.003 bash train.sh selector'
tmux new-session -d -s cls-joint -c "$PWD" 'GPU=1 LABELS=bce MODE=concatenated_cosine ETA=0.003 bash train.sh joint'
```

默认输出在 DATA_ROOT/runs/concatenated_cosine_eta0.003/。每阶段有 log 和成功标记 done。脚本按阶段加锁并跳过已成功的阶段。**不自动从中断处续训**。失败时检查现有 checkpoint 和输出目录，确认恢复方式再操作，不要盲目重启或删文件。

|阶段|配置与目标|输出|
|---|---|---|
|labels|验证和训练分别生成。BCE logit 为 10(s−0.5)，目标为 ΣBCE/平均度 − ηΣK。K=2–4，seed 42。训练标签使用难负例池，验证标签不读训练池|train_specificity_labeled.jsonl、validation_specificity_labeled.jsonl 和审计文件|
|sft|监督 llm_prompt_keyword_indices，200 轮，batch 32，lr 1e-5，weight decay 1e-4，按 400 对验证 reward 最大值选权重|sft/best_validation_reward.ckpt|
|selector|只更新关键词选择器。复用原实验 train_rl_hard.py 动态采样，batch 16、FP32|rl/best.ckpt|
|joint|同一个 SFT 初始化！额外加载预训练 DistilBART，联合更新两个模型。batch 4、BF16，摘要最多 32 个新 token，lr 1e-6，KL 0.02，重复惩罚 0.1。关闭额外三路验证对照|joint/best.ckpt|

两条 RL 都用 2000 轮、每轮 1000 个锚点、每锚点一正一负、负例约 50% 来自难池、Selector lr 1e-5、entropy 0.0001、最多 300 个候选。选择器是冻结 BGE 独立编码候选、投影至 256 维、两层四头 Transformer、GRU + Pointer + STOP。Generator 不参与自动标签生成和 SFT。joint 不用 selector 的 RL best 作为起点。纯生成器独立实验不在本包范围。联合 checkpoint 包含摘要权重和模型目录配置，移动到另一台机器时确认目录可访问。

## 6. MaxSim、η 和旧版 MR

下面是已启动过的 **MaxSim 纯 Selector** 路线。必须重新生成标签和 SFT，保留同一份数据及难负例池。

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
export LABELS=bce MODE=maxsim ETA=0.003 GPU=0
bash train.sh labels && bash train.sh sft && bash train.sh selector
# 等 RL 完成后
bash test.sh selector
```

拼接版先将所选词用空格连接再编码。MaxSim 对每个选中词单独编码，构造余弦矩阵 M。分数 = 0.5 × (各行最大值的平均 + 各列最大值的平均)，两边各用自己的有效词数，屏蔽 padding。它不是一对一匹配，不要求词数相同。启发式、SFT 验证、RL 传 `--similarity-mode maxsim`，测试传 `--selector-similarity-mode maxsim`。粗召回仍用完整问题。MaxSim 只改候选比较方式，不改 Top-30 或 K。联合模型的 MaxSim 代码支持把非空摘要作为额外一个单元；此前未完成此组合的端到端验证，不能引用其效果。

```bash
# 其他 η 每组独立跑标签和 SFT，可选 0.0003、0.01、0.03
export LABELS=bce MODE=concatenated_cosine ETA=0.0003 GPU=0
bash train.sh labels && bash train.sh sft && bash train.sh selector
bash train.sh joint
# 可选旧 MR 基线。固定拼接相似度，沿用历史参数
export LABELS=mr MODE=concatenated_cosine GPU=0
bash train.sh labels && bash train.sh sft && bash train.sh selector
# 完成后可选 bash train.sh joint、bash test.sh selector
```

η=0.003 是拼接版已完成对照，不是 MaxSim 调参结论。旧 MR 使用 λ=0.0025、μ=0.01，输出 runs/mr/，不要用 η 解释 MR。实验目录按模式与 η 隔离。后续测试要显式恢复想测的变量。

## 7. vCache 测试

```bash
cd /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification
export GPU=0 LABELS=bce MODE=concatenated_cosine ETA=0.003
export GRID='6:0.03 6:0.04 6:0.05 6:0.06 6:0.08'
bash test.sh base
bash test.sh selector
bash test.sh joint
# 对照旧结果还有以下两组
# GRID='2:0.08 3:0.03' bash test.sh selector
# MaxSim 纯选择器
# MODE=maxsim bash test.sh selector
```

只执行已有对应权重的测试。脚本为每次运行新建 eval_XXXXXX 目录，保存完整 benchmark_command.txt 和日志。Base 放在 DATA_ROOT/base/，训练模型在各自 runs 子目录下的 test_selector/ 或 test_joint/。用 `find "$DATA_ROOT" -name 'results_*.json'` 找最终结果，检查 hit_classification_summary.processed 是否为 34800。运行中的中间结果不代表已完成。

- Base 入口 benchmarks.benchmark_ucloud，无选择器，不过滤完整问题。联合编码开关下 question-weight 被忽略。
- 纯 Selector 入口 benchmarks.benchmark_ucloud。历史的 matched.py 是过滤补丁，迁移版直接指定 --selector-filter-profile classification。切勿开启额外通用停用词过滤。
- 联合模型入口 benchmarks.benchmark_generation_augmented_selector，同样传 --key-selector-checkpoint，但使用 joint/best.ckpt。不要传 --key-generator-model；那个参数用于另一套生成器。联合版在拼接模式下将关键词和摘要组合后编码。
- 两个学习方法均以完整问题 BGE 粗召回 Top-30，再以重排分数选 Top-1 交给 vCache。30 是重排候选数，32 是挖难负例的池大小，2–4 是选择关键词数。测试使用 seed 42 打乱、cache size 100000、英文不排除同对话。缓存策略决定复用或探索。
- 命中率=(TP+FP)/N，命中准确率=TP/(TP+FP)，正确复用率=TP/N。按 ID_Set 判断复用，δ 是策略参数。训练 reward 和测试准确率不能互相替代。

原服务器历史拼接版参考值（命中率 % / 命中准确率 %）。这些是历史结果，迁移脚本没有在目标机上重新训练。联合和 MaxSim 不填未经验证的结果。

|OB|δ|Base|MR Selector|BCE Selector η=0.003|
|---:|---:|---|---|---|
|2|0.08|94.84 / 68.69|87.30 / 67.16|85.47 / 73.49|
|3|0.03|73.78 / 77.87|64.58 / 80.20|60.29 / 84.23|
|6|0.03|28.70 / 92.35|31.78 / 92.48|28.16 / 93.87|
|6|0.04|31.34 / 91.66|33.85 / 91.54|31.83 / 93.34|
|6|0.05|33.94 / 90.79|36.39 / 90.67|34.25 / 92.52|
|6|0.06|34.07 / 89.96|34.89 / 90.86|35.69 / 91.55|
|6|0.08|38.51 / 90.32|37.66 / 89.28|38.88 / 90.61|

## 8. Pure Generator · DistilBART 独立 RL 与 vCache 测试

原实验日期为 2026-12-22 至 24 日。训练直接输入完整 prompt，从预训练的 `sshleifer/distilbart-cnn-12-6` 开始。只需运行本节。跳过前面的 10k 划分、Selector、η 扫描和联合训练。

### 8.1 同步文件和环境

同步整个仓库，包含 `classification/` 下的 `pure_generator.sh`、`train_pure_generator.py`、`benchmark_pure_generator.py`、`prepare_pure_generator.py`、`generator_3k_reference.json`、`split_3k600.py`、`env.sh`、`models.sh` 和 `prepare.sh`。入口还依赖上级目录中的 `model.py`、`generation_augmented_selector.py` 和同仓库的 `vcahce/benchmarks`。本节不依赖原机实验目录里的 Python 脚本。

在目标机同一 Bash 终端执行。原机使用 Python 3.10、PyTorch 2.7.1+cu126、Transformers 4.54.0、Lightning 2.6.0、RL4CO 0.6.0。还需要 PyArrow、tmux、flock 和可用的 CUDA 环境。示例沿用目标机单独安装的 Poetry 环境。若环境在仓库的 vcahce 下，把第二行换成 `export PYTHON="$REPO/vcahce/.venv/bin/python"`。所有路径使用绝对路径。

```bash
export REPO=/data1/zhengzishan/SemanticCache
export PYTHON="$(cd /data1/zhengzishan/vcahce && poetry env info --executable)"
export KIT="$REPO/rl-key-segment-selection_multibackbone/classification"
export DATA_ROOT=/data1/zhengzishan/SemBenchmarkClassification
export GEN_ROOT="$DATA_ROOT/pure_generator_3k600"
export BGE=/data1/zhengzishan/models/bge-base-en-v1.5
export BART=/data1/zhengzishan/models/distilbart-cnn-12-6
cd "$KIT"
"$PYTHON" -c 'import torch, transformers, pyarrow, lightning, rl4co; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available()'
nvidia-smi
# 两个模型已就绪时跳过下载
if [[ ! -s "$BART/pytorch_model.bin" || ! -s "$BGE/model.safetensors" ]]; then
  HF_ENDPOINT=https://hf-mirror.com bash models.sh
fi
bash pure_generator.sh prepare
```

首次运行 prepare 会在缺少 3k 划分时下载或校验原始 train.parquet，再执行 `split_3k600.py`。已有 `$DATA_ROOT/split_train3000_val600_seed42` 时直接核验四个 Parquet 的内容和行序。训练 3,000 条、验证 600 条、测试 41,400 条，分别覆盖 15、15、34 个 ID_Set。

`generator_3k_reference.json` 仅保存原实验的有序索引。脚本还原每个训练 anchor 的同任务异 ID_Set 全文 BGE Top-32 难负例池，以及固定验证对（600 正、300 难负、300 随机负）。输出位于 `$GEN_ROOT/prepared/`。沿用 `train_segments.jsonl` 文件名，实际仅读 prompt、ID_Set、pair_index。验证仅读 prompt_a、prompt_b、correct。省略候选切分和停用词过滤，不要把这些精简文件传给 Selector。

### 8.2 启动训练或恢复训练

```bash
cd "$KIT"
GPU=0 bash pure_generator.sh train
```

长任务可用以下 tmux 命令替代前台命令。显式传入环境，避免已有 tmux 服务沿用旧路径。GPU 编号可调整。本机观察到训练进程约占 24 GiB，建议留足峰值余量。

```bash
gen_tmux() {
  tmux new-session -d -s "$1" -c "$KIT" \
    -e "PYTHON=$PYTHON" -e "DATA_ROOT=$DATA_ROOT" -e "GEN_ROOT=$GEN_ROOT" \
    -e "BGE=$BGE" -e "BART=$BART" -e "GPU=$2" -e "CKPT=${CKPT:-}" \
    "bash pure_generator.sh $3"
}
gen_tmux pure_gen_train 0 train
tail -n 5 "$GEN_ROOT/runs/generator/train.log"
```

训练输出目录为 `$GEN_ROOT/runs/generator/`。重新执行 train 时自动读取 last.ckpt 继续，另起实验应换 GEN_ROOT 并重新 prepare。best.ckpt 按最高验证 reward 保存，每 500 轮另存一次，metrics.jsonl 记录逐轮指标，validation_samples.jsonl 记录固定前 10 条生成样本。仅加载可信来源的 checkpoint。

| 项目 | 实际实现 |
|---|---|
| 采样 | seed 42，2,000 轮，每轮 250 个微批，每批 4 个 anchor，每个配同组不同原文正例和一个异组负例，负例有 50% 概率来自难池 |
| 生成 | 最多 32 个新 token，输入按模型位置上限截断，训练采样，验证和测试贪心解码 |
| 优化 | DistilBART 全参数 AdamW，lr 1e-6，校准器 Adam，lr 1e-5。冻结 BGE 和原始 DistilBART 参考模型。每 4 个微批累积，尾批 2 个微批单独更新，梯度裁剪 1 |
| 奖励 | 两条摘要经 BGE 编码，用可学习 Sigmoid 校准余弦相似度。每对奖励为负 BCE 减去 0.1 倍两侧重复 trigram 比例的平均值。REINFORCE 使用全局奖励移动平均，旧值权重 0.95，损失另加 0.02 倍 KL，校准器用 BCE 更新 |
| 验证 | 固定 1,200 对上的负 BCE，越高越好。没有原文语义保真项，分类效果好也可能出现重复或虚构信息 |

### 8.3 直接测试已有权重，或测试本次训练的 best

只想复测历史结果时，完成 8.1 后可跳过训练。把下面这份原机快照复制到目标机 `/data1/zhengzishan/models/distilbart_pure_3k600_epoch326.ckpt`。该文件不随 Git 分发。

```text
/data1/zhengzishan/SemBenchmarkClassification/retrain_3k600_20261222/ob6_best_20261224_dRHvNB/generator_epoch326/best_snapshot.ckpt
```

```bash
cd "$KIT"
# 复测历史快照
export CKPT=/data1/zhengzishan/models/distilbart_pure_3k600_epoch326.ckpt
printf '%s  %s\n' ad20cdf1dae67eaafd7dcb6cff30c3a8758f918d9e8af423102966af1ddd5b6c "$CKPT" | sha256sum -c -
GPU=1 bash pure_generator.sh test
```

测试自己训练的最佳模型时，跳过上面的历史快照命令，执行以下命令。

```bash
cd "$KIT"
unset CKPT
GPU=1 bash pure_generator.sh test
```

若已定义 8.2 中的函数，可用 `gen_tmux pure_gen_test 1 test` 替代前台测试。单卡改用 GPU 0。脚本在 `$GEN_ROOT/tests/ob6_XXXXXX/` 固定一份权重，保存 SHA-256 和每组的命令及日志。三组全部成功后写入 test.done。训练不会被测试中断。适配器仅在当前进程内替换默认生成器加载器，严格加载完整 DistilBART 参数，调用 `benchmarks.benchmark_ucloud.main()`。无需 Selector checkpoint。

测试读取新划分的 test_idset_only.parquet。原始 prompt 经 BGE 粗召回 Top-30，再对生成摘要的 BGE 向量做余弦重排。缓存容量 100000，OB=6，question weight 0.7，seed 42，shuffle 开启，Insert All 关闭。逐个运行 δ=0.03、0.05、0.08。

### 8.4 第 326 轮快照的原机参考结果

| δ | 命中率 | 错误率 FP / 41400 | 命中准确率 | TP | FP |
|---|---:|---:|---:|---:|---:|
| 0.03 | 46.66% | 2.94% | 93.70% | 18101 | 1217 |
| 0.05 | 48.84% | 3.13% | 93.58% | 18921 | 1297 |
| 0.08 | 53.00% | 4.05% | 92.35% | 20265 | 1678 |

第 326 轮是当时按验证 reward 选出的快照。重新训练时 GPU、依赖或采样差异可能改变最佳轮次和结果。若需要核对历史数值，请使用该快照与相同的预训练模型文件。上文第 7 节旧划分的结果不能与此表直接比较。

## 8.5 Taskmaster-3 无 ID_Set 训练（Pure Generator 与 Joint）

本节独立执行。使用筛选版 `tm3_closed_2844_398`。训练 2,844 个请求、18,066 条无向边，验证 398 个请求、2,943 条无向边。测试 1,960 个请求，训练不读取测试标签。同步当前完整仓库，尤其是更新后的 `classification/train_tm3.sh` 和 `classification/train_pure_generator.py`。旧迁移包可能缺少 generator 和 joint 子命令。

**标签与采样**　TM3 用 `state_id` 定位请求，按 `target_state_id`、`candidate_state_id` 和 `acceptable` 查已标配对。不能用状态 ID 相等判断答案可复用，也不做传递闭包。仅对标有 `symmetric=true` 的训练和验证记录展开反向边，分别得到 36,132 和 5,886 条有向记录。未知配对不采样。两条 RL 分支每轮抽 1,000 个 Anchor，每次从同一 Anchor 已标候选中各抽一正一负。难池来自 `negative_sampling=hard`，优先抽难池的概率由 `pairwise/hard_negative_probability.txt` 设置为 0.75。其他时候抽全部负例，因而实际难例占比可超过 75%。

### 8.5.1 公共环境与预检

每个新终端先执行本段。迁移时修改 WORK，若虚拟环境在其他目录则修改 PYTHON。数据包 `tm3_all_2844_398_1960.tar.gz` 解压在 `$WORK/Multi-Turn-Semantic-Caching/` 下。不要执行第 8.1 节的 `pure_generator.sh prepare`，该脚本固定使用 Classification 划分及 ID_Set。

```bash
export WORK=/data1/zhengzishan
export KIT="$WORK/SemanticCache/rl-key-segment-selection_multibackbone/classification"
export PYTHON="$WORK/vcahce/.venv/bin/python"
export DATA_ROOT="$WORK/Multi-Turn-Semantic-Caching/tm3_closed_2844_398"
export BGE="$WORK/models/bge-base-en-v1.5"
export BART="$WORK/models/distilbart-cnn-12-6"
export GPU=0 BALANCED_BCE=1
cd "$KIT"
test -s "$BART/config.json" && test -s "$BGE/config.json"
nvidia-smi
bash train_tm3.sh generator_check
```

预期输出含 `2844 2844 398 5886` 和 `Sampling check passed`。该检查验证配对加载和每个目标的正负采样，不加载模型训练。GPU 编号按本机空闲情况调整。

### 8.5.2 纯 Generator

```bash
cd "$KIT"
bash train_tm3.sh generator
```

入口直接用 `--reviewed-pairs` 读取 `$DATA_ROOT/pairwise/input` 中的 train 和 validation Parquet、配对 JSONL。完整 prompt 输入 DistilBART，仅将摘要交给冻结的 BGE，不用 Selector、分词候选、关键词伪标签或 SFT。无需先运行 prepare。2,000 轮，每微批 4 个目标，每 4 个微批累积更新，生成上限 32 tokens，生成器 LR 1e-6，校准器 LR 1e-5，参考模型 KL 权重 0.02，重复惩罚 0.1。验证按全部展开配对的平均负 BCE 选 best。BALANCED_BCE 不影响这个分支。

输出在 `$DATA_ROOT/pairwise/runs/pure_generator/`，包含 generator.log、metrics.jsonl、validation_samples.jsonl、best.ckpt 和 last.ckpt。同一数据和配置下重跑 generator 自动读取 last.ckpt。更换数据或初始模型后另设 DATA_ROOT，避免复用旧状态。

### 8.5.3 Joint（Selector + DistilBART）

从原始数据开始运行下面整段。已有同一数据、η 和损失配置的完整 SFT 产物时，可直接执行最后的 joint 命令。不要用 all 代替，该入口默认训练的是 Selector。

```bash
cd "$KIT"
bash train_tm3.sh check &&
bash train_tm3.sh prepare &&
bash train_tm3.sh labels &&
bash train_tm3.sh sft &&
bash train_tm3.sh joint
```

prepare 分词并展开配对。labels 用 η=0.003、K=2–4 做关键词搜索，BALANCED_BCE=1 将正、负两类平均 BCE 各加权 50%。SFT 训练 200 轮。Joint 从 `sft/best_validation_reward.ckpt` 初始化 Selector，从 BART 指定的预训练模型初始化生成器。无需先跑纯 Generator 或 Selector RL。训练时拼接关键词和摘要，再用冻结 BGE 编码。Joint 通过 pair_run.py 的 ReviewedSampler 采样，不能传 Classification 的目录标签覆盖参数或 ID_Set 难负例池。

Joint 默认 2,000 轮、BF16 mixed、batch 4、Selector LR 1e-5、生成器 LR 1e-6、摘要上限 32 tokens、生成器 KL 0.02、重复惩罚 0.1。此处 KL 约束生成器。检查 summary_audit.jsonl 中的重复率和样例，避免只看准确率。

```bash
RUN="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce"
tail -n 5 "$RUN/joint.log"
tail -n 2 "$RUN/joint/epoch_metrics.jsonl"
ls -lh "$RUN/joint/best.ckpt"
```

使用 BALANCED_BCE=0 时，Joint 对应路径去掉 `_balanced_bce` 后缀。已完成的阶段以 .done 标记跳过。Joint 包装脚本不自动从中断轮次恢复。两条分支可在不同 GPU 独立运行，单卡时顺序执行。第 8.3 节的 ID_Set 测试入口只适用于 Classification，TM3 的缓存回放需要有向测试标注。

## 9. 旧版 10k/200 实验脚本与参数

仓库中的脚本为执行入口。以下为交接时的副本，供检查命令。修改脚本后按实际文件运行。

### FILE env.sh

```bash
set -euo pipefail
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$kit/../.." && pwd)
code="$repo/rl-key-segment-selection_multibackbone"
vc="$repo/vcahce"
data=${DATA_ROOT:-/data1/zhengzishan/SemBenchmarkClassification}
split="$data/split_train10000_val200_seed42"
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
export PYTHONPATH="$code:$vc${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

### FILE prepare.sh

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
case "$1" in
download)
cd "$data"
hash=2dd9eea5aec365ac614e43961e1a6341c88685eb3f1acf362f21c1998985707a
url='https://hf-mirror.com/datasets/vCache/SemBenchmarkClassification/resolve/main/train.parquet?download=true'
if [[ ! -e train.parquet ]]; then
  for attempt in 1 2 3 4 5; do
    if curl --silent --show-error --fail --location --connect-timeout 25 --speed-time 90 --speed-limit 1024 -C - -o train.parquet.part "$url"; then
      break
    fi
    [[ "$attempt" -lt 5 ]] || exit 1
    sleep 10
  done
  printf '%s  %s\n' "$hash" train.parquet.part | sha256sum -c -
  mv -n train.parquet.part train.parquet
fi

printf '%s  %s\n' "$hash" train.parquet | sha256sum -c -
;;
split)
test ! -e "$split/train.parquet" || { echo 'Split already exists. Use verify.'; exit 1; }
mkdir -p "$split"
cp "$kit/split_dataset.py" "$split/"
"$py" "$split/split_dataset.py"
"$py" "$kit/verify.py" "$split" split
;;
verify) "$py" "$kit/verify.py" "$split" split ;;
segment)
mkdir -p "$shared"
cp "$kit/prepare_training.py" "$shared/"
"$py" "$shared/prepare_training.py" segment
"$py" "$kit/verify.py" "$shared" segments
;;
reference|mine)
"$py" "$kit/verify.py" "$shared" segments
if [[ $1 == mine ]]; then "$py" "$shared/prepare_training.py" mine "$embed"; fi
"$py" "$kit/pairs.py" "$shared" "$1"
;;
*) exit 2;;
esac
```

### FILE models.sh

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
# Never download into the read-only model fallback.
if [[ -z "${BGE:-}" ]]; then embed=/data1/zhengzishan/models/bge-base-en-v1.5; fi
for dest in "$embed" "$bart"; do
  case "$(realpath -m "$dest")" in /data2|/data2/*) echo "Read-only model path: $dest" >&2; exit 1;; esac
done
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
"$py" - "$embed" "$bart" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo,dest,files in [
 ('BAAI/bge-base-en-v1.5',sys.argv[1],['*.json','*.txt','model.safetensors','1_Pooling/*']),
 ('sshleifer/distilbart-cnn-12-6',sys.argv[2],['config.json','merges.txt','pytorch_model.bin','tokenizer_config.json','vocab.json'])]:
 snapshot_download(repo_id=repo,local_dir=dest,allow_patterns=files,max_workers=2)
PY
```

### FILE train.sh

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
stage=$1
case "$stage" in labels|sft|selector|joint) ;; *) exit 2;; esac
exec 8>"$run/$stage.lock"
flock -n 8 || exit 1
test ! -e "$run/$stage.done" || { echo "Already finished $stage"; exit 0; }
exec > >(tee -a "$run/$stage.log") 2>&1
stem=specificity_labeled
if [[ "${LABELS:-bce}" == mr ]]; then stem=heuristic_mr_labeled; fi
train="$run/train_${stem}.jsonl"
val="$run/validation_${stem}.jsonl"
if [[ $stage == labels ]]; then
 for f in train_segments.jsonl validation_segments.jsonl validation_pairs_unique.jsonl train_hard_negative_pools.json; do
  test -s "$shared/$f"
  if [[ ! -e "$run/$f" ]]; then cp "$shared/$f" "$run/$f"; fi
 done
 cp "$kit/train_rl_hard.py" "$run/"
elif [[ $stage == sft ]]; then test -s "$run/labels.done"
else test -s "$run/sft.done"; test -s "$run/sft/best_validation_reward.ckpt"; fi
set -x
case "$stage" in
labels)
if [[ "${LABELS:-bce}" == mr ]]; then
for split in validation train; do
  "$py" "$code/generate_heuristic_sft_labels.py" \
    --input "$run/${split}_segments.jsonl" --output "$run/${split}_heuristic_mr_labeled.jsonl" \
    --audit "$run/${split}_heuristic_mr_audit.json" --history-output "$run/${split}_heuristic_mr_history.jsonl" \
    --embedding-model "$embed" --device cuda --embedding-batch-size 256 \
    --min-keywords 2 --max-keywords 4 --lambda-repulsion 0.0025 --mu-sparsity 0.01 \
    --initialization existing --search-scope coordinate --max-coordinate-sweeps 3 \
    --local-search add-drop-swap --restarts 1 --max-forward-steps 0 --max-local-steps 0 --separator space --seed 42
done
else
"$py" "$code/generate_specificity_labels.py" --embedding-model "$embed" \
  --input "$run/validation_segments.jsonl" --output "$val" \
  --device cuda --batch-size 256 \
  --similarity-mode "$mode" --eta "$eta" --min-keywords 2 --max-keywords 4 --seed 42
"$py" "$code/generate_specificity_labels.py" --embedding-model "$embed" \
  --input "$run/train_segments.jsonl" --output "$train" \
  --pools "$run/train_hard_negative_pools.json" --device cuda --batch-size 256 \
  --similarity-mode "$mode" --eta "$eta" --min-keywords 2 --max-keywords 4 --seed 42

"$py" - "$run" <<'PY'
import sys,json
from pathlib import Path
root=Path(sys.argv[1])
seen=set()
for split,n in [('train',10000),('validation',200)]:
    rows=list(map(json.loads,open(root/f'{split}_specificity_labeled.jsonl')))
    assert len(rows)==n
    for row in rows:
        idx=(split,str(row['pair_index']))
        assert idx not in seen
        seen.add(idx)
        words=row['llm_prompt_keywords']
        assert 2<=len(words)<=4 and len({x.strip().casefold() for x in words})==len(words)
        assert words==[row['segments'][j] for j in row['llm_prompt_keyword_indices']]
    print(split,len(rows),'mean K',sum(len(row['llm_prompt_keywords']) for row in rows)/n)
PY


fi
;;
sft)


"$py" "$code/train_key_segment_selector_teacher_forcing.py" \
  --train-jsonl "$train" --validation-jsonl "$val" \
  --validation-reward-pairs "$run/validation_pairs_unique.jsonl" --similarity-mode "$mode" --reward-min-k 2 --reward-concat space \
  --label-field llm_prompt_keyword_indices --embedding-model "$embed" --output-dir "$run/sft" \
  --device cuda --epochs 200 --batch-size 32 --embedding-batch-size 256 --lr 1e-5 --weight-decay 1e-4 \
  --gradient-clip 1 --hidden-dim 256 --encoder-layers 2 --attention-heads 4 --max-k 4 --patience 200 --seed 42
ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"


;;
selector)

ckpt="$run/sft/best_validation_reward.ckpt"
test -s "$ckpt"
"$py" "$run/train_rl_hard.py" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" --embedding-model "$embed" \
  --output-dir "$run/rl" --device cuda --selector-init-checkpoint "$ckpt" \
  --selector-mode keywords --selector-architecture native_transformer --hidden-dim 256 --encoder-layers 2 --attention-heads 4 \
  --lr 1e-5 --gradient-clip-val 1 --precision 32-true --batch-size 16 --entropy-weight 0.0001 \
  --min-k 2 --max-k 4 --epochs 2000 --patience 2000 --seed 42 \
  --selection-length-penalty 0 --generic-word-penalty 0 --selection-count-target-ratio 0 \
  --early-stop-penalty 0 --no-filter-stopwords-on-load --similarity-mode "$mode" \
  --space-concat-selected-keywords --dynamic-prompt-pair-sampling --dynamic-anchor-draws-per-epoch 1000 \
  --num-workers 0 --max-segments-per-prompt 300


;;
joint)
"$py" ../rl-key-segment-selection_multibackbone/train_generation_augmented_selector_rl.py \
  --selector-init-checkpoint "$run/sft/best_validation_reward.ckpt" \
  --prompt-catalog-id-overrides "$train" \
  --validation-jsonl "$run/validation_pairs_unique.jsonl" \
  --embedding-model "$embed" \
  --summary-model "$bart" \
  --summary-max-new-tokens 32 \
  --summary-lr 1e-6 \
  --summary-kl-weight 0.02 \
  --summary-repeat-weight 0.1 \
  --no-validation-comparisons \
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
  --epochs 2000 \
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
  --early-stop-penalty 0
;;
esac
date -Is > "$run/$1.done"
```

### FILE test.sh

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
dataset="$split/test_idset_only.parquet"
test -s "$dataset"
module=benchmarks.benchmark_ucloud
case "$1" in
 base) flags=(--joint-question-history-embedding); dest="$data/base";;
 selector|joint)
 if [[ $1 == joint ]]; then
  module=benchmarks.benchmark_generation_augmented_selector
  ckpt="$run/joint/best.ckpt"
 else ckpt="$run/rl/best.ckpt"; fi
 test -s "$ckpt"
 flags=(--key-selector-checkpoint "$ckpt"
  --key-selector-min-k 2 --key-selector-max-k 4
  --selector-filter-profile classification --selector-word-tokenizer spacy-noun-chunks
  --selector-space-concat-keywords --selector-similarity-mode "$mode"
  --selector-rerank-top-k 30 --selector-audit-sample-limit 1000)
 dest="$run/test_$1";;
 *) exit 2;;
esac
mkdir -p "$dest"
out=$(mktemp -d "$dest/eval_XXXXXX")
echo "Output: $out"
for spec in ${GRID:-6:0.03 6:0.04 6:0.05 6:0.06 6:0.08}; do
 ob=${spec%:*}
 delta=${spec#*:}
 dir="$out/ob${ob}_delta${delta}"
 mkdir "$dir"
 cmd=("$py" -m "$module" --dataset "$dataset" --embedding-model-path "$embed"
   "${flags[@]}" --wrong-candidate-audit-limit 1000 --device cuda --cache-size 100000
   --min-observations "$ob" --question-weight 0.7 --delta "$delta"
   --seed 42 --shuffle --output-dir "$dir")
 printf '%q ' "${cmd[@]}" > "$dir/benchmark_command.txt"
 "${cmd[@]}" 2>&1 | tee "$dir.log"
done
```

### FILE split_dataset.py

```python
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

out = Path(__file__).resolve().parent
source = out.parent / "train.parquet"
parquet = pq.ParquetFile(source)
columns = ["dataset_name", "prompt", "response_llama_3_8b"]
metadata = parquet.read(columns=columns)
tasks, prompts, responses = [metadata[c].to_pylist() for c in columns]
keys = [(task, response.strip().casefold()) for task, response in zip(tasks, responses)]
assert all(task and label for task, label in keys)
key_to_id = {key: i for i, key in enumerate(sorted(set(keys)), start=1)}
ids = [key_to_id[key] for key in keys]
groups = defaultdict(list)
for i, prompt in enumerate(prompts):
    groups[prompt.strip()].append(i)
pools = defaultdict(list)
mixed_groups = 0
for rows in groups.values():
    row_ids = {ids[i] for i in rows}
    if len(row_ids) == 1:
        pools[ids[rows[0]]].append(rows)
    else:
        mixed_groups += 1  # Keep conflicting labels together in test.

rng = random.Random(42)
minimum = {"train": 50, "validation": 8, "test": 15}
available = {i: sum(map(len, pool)) for i, pool in pools.items()}
eligible = sorted(i for i, n in available.items() if n >= sum(minimum.values()))
weight_total = sum(available[i] for i in eligible)

def allocate(total, floor, capacity):
    quotas = {i: floor for i in eligible}
    assert sum(quotas.values()) <= total <= sum(capacity.values())
    for _ in range(total - sum(quotas.values())):
        winner = max(
            (i for i in eligible if quotas[i] < capacity[i]),
            key=lambda i: total * available[i] / weight_total - quotas[i],
        )
        quotas[winner] += 1
    return quotas

val_counts = allocate(200, minimum["validation"], {
    i: available[i] - minimum["train"] - minimum["test"] for i in eligible
})
train_counts = allocate(10000, minimum["train"], {
    i: available[i] - val_counts[i] - minimum["test"] for i in eligible
})

def take(pool, count):
    picked, remaining = [], []
    for group in pool:
        if len(group) <= count:
            picked.extend(group)
            count -= len(group)
        else:
            remaining.append(group)
    if count:
        raise ValueError(f"Could not allocate {count} remaining rows without splitting prompts")
    return picked, remaining

assignment = ["test"] * len(ids)
for i in eligible:
    pool = pools[i]
    rng.shuffle(pool)
    validation, pool = take(pool, val_counts[i])
    train, _ = take(pool, train_counts[i])
    for index in validation:
        assignment[index] = "validation"
    for index in train:
        assignment[index] = "train"

counts = {s: Counter(i for i, split in zip(ids, assignment) if split == s) for s in minimum}
assert [sum(counts[s].values()) for s in minimum] == [10000, 200, 34800]
assert counts["validation"].keys() <= counts["train"].keys() <= counts["test"].keys()
assert all(counts[s][i] >= minimum[s] for i in eligible for s in minimum)
assert all(len({assignment[i] for i in rows}) == 1 for rows in groups.values())

schema = parquet.schema_arrow.append(pa.field("ID_Set", pa.int64()))
writers = {s: pq.ParquetWriter(out / f"{s}.parquet", schema, compression="zstd") for s in minimum}
try:
    offset = 0
    for batch in parquet.iter_batches(batch_size=256):
        stop = offset + batch.num_rows
        table = pa.Table.from_batches([batch]).append_column("ID_Set", pa.array(ids[offset:stop]))
        for s, writer in writers.items():
            indices = [j for j, split in enumerate(assignment[offset:stop]) if split == s]
            if indices:
                writer.write_table(table.take(indices), row_group_size=256)
        offset = stop
finally:
    for writer in writers.values():
        writer.close()
for s in minimum:
    assert pq.ParquetFile(out / f"{s}.parquet").metadata.num_rows == sum(counts[s].values())
summary = {
    "source": str(source),
    "seed": 42,
    "label_rule": "dataset_name + stripped casefolded response_llama_3_8b",
    "minimum_rows_per_training_id_set": minimum,
    "duplicate_prompt_key": "prompt.strip()",
    "cross_label_prompt_groups_kept_in_test": mixed_groups,
    "splits": {s: {"rows": sum(c.values()), "id_sets": len(c)} for s, c in counts.items()},
    "id_sets": [
        {"ID_Set": i, "dataset_name": key[0], "normalized_response": key[1],
         **{s: counts[s][i] for s in minimum}}
        for key, i in key_to_id.items()
    ],
}
(out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary["splits"], indent=2), flush=True)
```

### FILE verify.py

```python
import sys,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
def digest(rows):
 h=hashlib.sha256()
 for row in rows:
  h.update((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
 return h.hexdigest()
def fingerprint(p):
 return digest(pq.read_table(p,columns=['dataset_name','id','prompt','response_llama_3_8b','ID_Set']).to_pylist())
def segments(p):
 return digest([json.loads(line)['segments'] for line in open(p)])
if __name__=='__main__':
 d=Path(sys.argv[1])
 ref=json.loads(Path(__file__).with_name('fingerprints.json').read_text())
 for name,sha in ref.items():
  if name.endswith('.jsonl') != (sys.argv[2]=='segments'):continue
  actual=(segments if name.endswith('.jsonl') else fingerprint)(d/name)
  print(name,actual)
  if actual!=sha:raise SystemExit('Mismatch: '+name)
 if sys.argv[2]=='split':
  t=pq.read_table(d/'test.parquet',columns=['prompt','ID_Set'])
  pq.write_table(t,d/'test_idset_only.parquet',compression='zstd')
```

### FILE fingerprints.json

```json
{
  "train.parquet": "483aa4a0c2d189657198fb61892a4eb11705ab4384f2d4276be806325b57e408",
  "validation.parquet": "0cd8aa8f2f157aa335de8b33b3946fedb5a496b822db7ff395110e45c051b17f",
  "test.parquet": "5c65dd0661d61cafcffaf896ed0724e8536ba441491ae3e854ce886e29c0022b",
  "train_segments.jsonl": "95a3d4f0461e5be837b106e78bfec5c5492862246bb0c86d8eb147a416f943d7",
  "validation_segments.jsonl": "c753c202fe520aec43431c4bbf100ce5cedeeb39eb0baf1ff252c45666d24f38"
}
```

### FILE prepare_training.py

```python
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from segment_prompts import segment_prompt

run = Path(__file__).resolve().parent
split_dir = run.parent / "split_train10000_val200_seed42"
rng = random.Random(42)

def read_rows(split):
    with (run / f"{split}_segments.jsonl").open() as handle:
        return [json.loads(line) for line in handle]

def segment():
    from benchmarks.selector_tokenizer import STOPWORDS, PROPER_SPELLINGS
    scope = locals()
    for split in ("train", "validation"):
        rows = pq.read_table(split_dir / f"{split}.parquet", columns=[
            "dataset_name", "prompt", "ID_Set", "response_llama_3_8b"
        ]).to_pylist()
        cache = {}
        fallbacks = 0
        with (run / f"{split}_segments.jsonl").open("w") as handle:
            for index, row in enumerate(rows):
                prompt = row["prompt"]
                if prompt not in cache:
                    def candidates(tokenizer):
                        return [
                            term for term in segment_prompt(
                                prompt, granularity="word", word_tokenizer=tokenizer,
                                keep_section=False, remove_stopwords=False
                            )
                            if term.strip().casefold() not in scope["STOPWORDS"]
                            or term.strip() in scope["PROPER_SPELLINGS"]
                        ]
                    terms = candidates("spacy-noun-chunks")
                    if len(terms) < 2:
                        fallbacks += 1
                        terms = candidates("spacy")
                    if len(terms) < 2:
                        # Preserve the two-candidate budget on very short prompts.
                        terms = segment_prompt(prompt, granularity="word", word_tokenizer="spacy")
                    if len(terms) < 2:
                        raise ValueError(f"{split} row {index} cannot supply two candidates")
                    cache[prompt] = terms
                row.update(pair_index=str(index) if split == "train" else f"val_{index}", response=row["response_llama_3_8b"],
                           segments=cache[prompt])
                print(json.dumps(row, ensure_ascii=False), file=handle)
        print(f"{split}: {len(rows)} rows, {len(cache)} unique prompts, {fallbacks} short-prompt fallbacks", flush=True)

def mine(model_path):
    import torch
    from generate_heuristic_sft_labels import TextEncoder

    encoder = TextEncoder(model_path, "cuda", 256)
    for split in ("train", "validation"):
        rows = read_rows(split)
        embeddings = torch.tensor(encoder.encode([r["prompt"] for r in rows]), device="cuda")
        labels = torch.tensor([r["ID_Set"] for r in rows], device="cuda")
        task_index = {task: i for i, task in enumerate(sorted({r["dataset_name"] for r in rows}))}
        tasks = torch.tensor([task_index[r["dataset_name"]] for r in rows], device="cuda")
        hard = {}
        for start in range(0, len(rows), 256):
            end = min(start + 256, len(rows))
            eligible = (tasks[start:end, None] == tasks) & (labels[start:end, None] != labels)
            sims = (embeddings[start:end] @ embeddings.T).masked_fill(~eligible, -torch.inf)
            scores, indices = sims.topk(32)
            for row, ss, ii in zip(rows[start:end], scores.tolist(), indices.tolist()):
                hard[row["pair_index"]] = [
                    rows[j]["pair_index"] for s, j in zip(ss, ii) if s != float("-inf")
                ]
        assert all(hard.values()), f"{split}: anchor without same-task hard negatives"
        if split == "train":
            (run / "train_hard_negative_pools.json").write_text(json.dumps(hard))
        else:
            by_key = {row["pair_index"]: row for row in rows}
            id_buckets = defaultdict(list)
            for row in rows:
                id_buckets[row["ID_Set"]].append(row)
            with (run / "validation_pairs.jsonl").open("w") as handle:
                for index, a in enumerate(rows):
                    positives = [b for b in id_buckets[a["ID_Set"]] if b["prompt"] != a["prompt"]]
                    if not positives:
                        raise ValueError(f"No distinct validation positive for {a['pair_index']}")
                    positive = rng.choice(positives)
                    negative = (by_key[hard[a["pair_index"]][0]] if index % 2 == 0
                                else rng.choice([b for b in rows if b["ID_Set"] != a["ID_Set"]]))
                    for b, correct, kind in ((positive, 1, "positive"), (negative, 0, "hard" if index % 2 == 0 else "random")):
                        pair = {"correct": correct, "negative_sampling": kind}
                        for side, record in (("a", a), ("b", b)):
                            pair.update({f"segments_{side}": record["segments"], f"prompt_{side}": record["prompt"],
                                         f"id_{side}": record["ID_Set"], f"pair_index_{side}": record["pair_index"]})
                        print(json.dumps(pair, ensure_ascii=False), file=handle)
        print(f"{split}: mined same-task hard negatives for {len(hard)} anchors", flush=True)

if sys.argv[1] == "segment":
    segment()
else:
    mine(sys.argv[2])
```

### FILE pairs.py

```python
import json,sys,shutil
from pathlib import Path
d=Path(sys.argv[1])
ref=Path(__file__).parent
if sys.argv[2]=='reference':
 shutil.copyfile(ref/'reference_pools.json',d/'train_hard_negative_pools.json')
 val={r['pair_index']:r for r in map(json.loads,open(d/'validation_segments.jsonl'))}
 with open(d/'validation_pairs.jsonl','w') as out:
  for a,b,y,kind in json.loads((ref/'reference_pairs.json').read_text()):
   pair=dict(correct=y,negative_sampling=kind)
   for side,key in [('a',a),('b',b)]:
    for field in ['segments','prompt','ID_Set','pair_index']:
     pair[('id' if field=='ID_Set' else field)+'_'+side]=val[key][field]
   assert (val[a]['ID_Set']==val[b]['ID_Set'])==bool(y)
   print(json.dumps(pair,ensure_ascii=False),file=out)
a=list(map(json.loads,open(d/'validation_pairs.jsonl')))
assert len(a)==400 and sum(r['correct'] for r in a)==200
assert all(str(r['pair_index_'+side]).startswith('val_') for r in a for side in 'ab')
assert len(json.load(open(d/'train_hard_negative_pools.json')))==10000
shutil.copyfile(d/'validation_pairs.jsonl',d/'validation_pairs_unique.jsonl')
```

### FILE train_rl_hard.py

```python
import json
import random
from collections import defaultdict
from pathlib import Path

import KeySegmentGenerator as generator
import train_key_segment_selector_rl4co as training
from data import DynamicPromptPairSampler, _make_pair

pools = json.loads(Path(__file__).with_name("train_hard_negative_pools.json").read_text())


class HardNegativeSampler(DynamicPromptPairSampler):
    """Keep positives class-local and mix hard and unrestricted negatives."""

    def __init__(self, rows, seed=42, prompt_catalog=None):
        if not prompt_catalog:
            raise ValueError("Hard-negative training requires a prompt catalog")
        self._rng = random.Random(seed)
        self.prompts = {r.key: r for r in prompt_catalog}
        self.all_keys = list(self.prompts)
        keys_by_index = {r.pair_index: r.key for r in prompt_catalog}
        by_id = defaultdict(list)
        for r in prompt_catalog:
            by_id[r.id_set].append(r.key)
        self.by_id = by_id
        self.hard = {
            key: [keys_by_index[i] for i in pools[self.prompts[key].pair_index] if i in keys_by_index]
            for key in self.all_keys
        }
        self.anchor_keys = sorted(
            key for key in self.all_keys
            if self.hard[key] and any(
                self.prompts[p].prompt != self.prompts[key].prompt
                for p in by_id[self.prompts[key].id_set]
            )
        )
        if not self.anchor_keys:
            raise ValueError("No anchors have both a distinct positive and a hard negative")
        print(f"Hard negatives enabled: {len(self.anchor_keys)} anchors, probability 0.5, up to 32 per anchor")

    def sample(self, anchor_indices):
        pairs = []
        for index in anchor_indices:
            key = self.anchor_keys[int(index) % len(self.anchor_keys)]
            a = self.prompts[key]
            positive = self._rng.choice(self.by_id[a.id_set])
            while self.prompts[positive].prompt == a.prompt:
                positive = self._rng.choice(self.by_id[a.id_set])
            hard = self._rng.random() < 0.5
            negative = self._rng.choice(self.hard[key] if hard else self.all_keys)
            while self.prompts[negative].id_set == a.id_set:
                negative = self._rng.choice(self.all_keys)
            group = f"{key}:{self._rng.getrandbits(64):016x}"
            pairs.append(_make_pair(a, self.prompts[positive], 1., group_id=group, role="positive"))
            pair = _make_pair(a, self.prompts[negative], 0., group_id=group, role="negative")
            pair.metadata["negative_sampling"] = "hard" if hard else "random"
            pairs.append(pair)
        return pairs


generator.DynamicPromptPairSampler = HardNegativeSampler
training.main()
```

### FILE source.sha256

```text
c899bc641f6fab8ce00e5f22947df47446dad42021d57858f36fb6713dcd5410  rl-key-segment-selection_multibackbone/generate_heuristic_sft_labels.py
bf5ba79faab120fabefe7c95d6b475bf8bba034f8cff5f3f8c85fa7ff6af67d4  rl-key-segment-selection_multibackbone/generate_specificity_labels.py
9c0ee3eed246c2437415cdd00ad080fc0ab3f70c5adef553ffaea1e90c5c2faa  rl-key-segment-selection_multibackbone/keyword_maxsim.py
b982c007be6d208a8133e0c2bd809814ea9ad3c163f92d2ea40b887121732e8f  rl-key-segment-selection_multibackbone/train_key_segment_selector_teacher_forcing.py
32df14bb30415c0c6b2bac690d509dbb829b36b34d5a47395dc06e5cdac548bd  rl-key-segment-selection_multibackbone/train_key_segment_selector_rl4co.py
b5fcc6460264b9facc58e346d89ff004ab4e8fb8d42b241451639cb3d8394d8f  rl-key-segment-selection_multibackbone/train_generation_augmented_selector_rl.py
847482a5238141c36e116e36f32157e43a10b6286ae5c3b36d376bb9242dd830  rl-key-segment-selection_multibackbone/generation_augmented_selector.py
a38e407e5d853bd965b2b3b79a6a46c6dbb15858a230d5a21e7e3314ea568ff8  rl-key-segment-selection_multibackbone/KeySegmentEnv.py
6122a02ccb8eaf912b59b8131d8dbe0b577ef25c52b1d103f31825b9cca97faa  rl-key-segment-selection_multibackbone/KeySegmentGenerator.py
43a6bc2d32c1d99fea618f2407668b9c93ae6aa8da53fcc4102cba4e47ca7e4e  rl-key-segment-selection_multibackbone/KeySegmentPolicy.py
00530dd41d8e25246d10d47ac6bcf86fa6c9e03ab755c1c5834ce1bc5a672e24  rl-key-segment-selection_multibackbone/KeySegmentREINFORCE.py
f801a51914b0ff05c62cf88e58b4684805bac043a1ff460eda756068ac555852  rl-key-segment-selection_multibackbone/model.py
6ac2d47e6a2e723dc805586eb6b96ff3c2c2895f1666317273e31ce24facc97c  rl-key-segment-selection_multibackbone/hard_negative_sampling.py
18b5419a5f72729cd2c7b57ee1b71f766c416a6dd9fdfd0fb78843dd70803a55  rl-key-segment-selection_multibackbone/segment_prompts.py
751493ba1534856b6afce6ca4da74d2d33d60260c75b544fdc3d9de002f387b8  rl-key-segment-selection_multibackbone/data.py
692cf8253c0e75b540b49bbf67d54ec5e226f5e48c5ed40d42d997a565f3d094  rl-key-segment-selection_multibackbone/key_segment_utils.py
46e1ab85587504639bb9bfdc875cc4f6f52521b5ea49e93e98239c4ec73f7c79  vcahce/benchmarks/benchmark_ucloud.py
47258d23fbfa4ea080cdcdfbccf2e36bbe3fe5b628b0c0ed9f6260f155cd7c16  vcahce/benchmarks/benchmark_generation_augmented_selector.py
4f94bc3043a1c01f3cb7e9f49fca5d7eb6ee5a0e4eb33d5738e76b1a450c52cd  vcahce/benchmarks/benchmark.py
8132d28aa1f717e75d13884f8813aba7c5ebbf5cbee294080253e3c7e2f9c11e  vcahce/benchmarks/selector_tokenizer.py
```

