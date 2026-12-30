# Taskmaster-3 双向复用配对训练指南

默认使用 tm3_closed_2844_398，训练 2,844 条、验证 398 条、测试 1,960 条。训练和验证分别使用 18,066 和 2,943 条无向配对。仅 train_tm3.sh 默认开启 BALANCED_BCE=1。关键词搜索保留全部配对，分别计算正例和负例的平均 BCE，再各占一半。SFT 学习每条请求的关键词，RL 维持每次一正一负。

## 1. 环境与文件已准备好时直接运行

在新服务器执行。新开终端建议进入 tmux 后再运行训练，防止 SSH 断开。

```bash
tmux new -s tm3-train
```

在 tmux 内执行以下命令。默认使用 GPU 0，可将 GPU 改为目标物理卡号。

```bash
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
export DATA_ROOT=/root/Multi-Turn-Semantic-Caching/tm3_closed_2844_398
export PYTHON=/root/venvs/tm3/bin/python
export BGE=/root/models/bge-base-en-v1.5
export GPU=0
bash train_tm3.sh all
```

`all` 依次执行环境和数据检查、分词及配对准备、BCE 关键词伪标签生成、200 轮 SFT、2,000 轮 RL。任一步失败都会停止。按 Ctrl+B 再按 D 离开，之后用 `tmux attach -t tm3-train` 返回。只检查时执行 `bash train_tm3.sh check`。

## 2. 导入筛选后的数据

在新机 /root 下首次导入时执行以下命令。

```bash
sha256sum -c tm3_all_2844_398_1960.tar.gz.sha256
mkdir -p Multi-Turn-Semantic-Caching
tar -xzkf tm3_all_2844_398_1960.tar.gz -C Multi-Turn-Semantic-Caching
```

本机在 /data1/zhengzishan/SemanticCache/rl-key-segment-selection_multibackbone/classification 下直接运行 bash train_tm3.sh check 即可。脚本按仓库位置推断数据、模型和 Python 路径。用 BALANCED_BCE=0 bash train_tm3.sh all 可跑旧损失，对照组输出目录去掉 _balanced_bce 后缀。

训练需要的目录结构如下。若改用扁平布局，将 `DATA_ROOT` 设置成直接包含 `pairwise` 的那一级即可。脚本自动追加 `pairwise/input`。

```text
$DATA_ROOT/
└── pairwise/
    ├── hard_negative_probability.txt       # 内容 0.75
    └── input/
        ├── train.parquet
        ├── train_pairs.jsonl
        ├── validation.parquet
        ├── validation_pairs.jsonl
        ├── test.parquet                    # 仅用于测试
        └── test_pairs.jsonl                # 仅用于测试
```

只训练时不用传 SQLite、原始 embeddings、补标日志或任何密钥。原服务器保留 SQLite 以便将来续标。新服务器上无需运行 `run.sh`、`prepare.sh split` 或 Classification 的 ID_Set 数据生成脚本。

## 3. 同步训练代码、模型与环境

将 tm3-training-kit-balanced.tar.gz 解压到已有项目的 rl-key-segment-selection_multibackbone 目录。包内含 classification 子目录及同级的 generate_specificity_labels.py。覆盖前请保存本机改动。

复制当前工作区中的 `SemanticCache/rl-key-segment-selection_multibackbone` 和 `SemanticCache/vcahce`，目录名确实是 `vcahce`。尤其要带上 `classification/train_tm3.sh` 和带双向读取改动的 `classification/pair_data.py`。仅拉取旧 Git 提交可能漏掉这两个本地文件。旧服务器的 `vcahce/.venv` 是绝对路径软链接，迁移时排除它。

将原机 `/data1/zhengzishan/models/bge-base-en-v1.5` 的完整模型目录复制到 `/root/models/bge-base-en-v1.5`。如果里面有软链接，需要复制实际权重文件。训练脚本启用 Hugging Face 离线模式。当前 selector 不需要 BART。

如目标服务器已有可用环境，直接修改第 1 节的 PYTHON。需要新建环境时，以下示例假定服务器已有 NVIDIA 驱动、Python 3.11、Poetry 2 和编译工具，且能下载依赖。先检查 GPU，再在新虚拟环境使用仓库锁文件。

```bash
nvidia-smi
cd /root/SemanticCache/vcahce
python3.11 -m venv /root/venvs/tm3
source /root/venvs/tm3/bin/activate
poetry install --no-root --without dev
python -m pip install 'spacy==3.8.7' 'pyarrow==20.0.0' tensorboard
python -m spacy download en_core_web_sm
python -m pip check
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
grep -n symmetric pair_data.py
bash train_tm3.sh check
```

本机已用环境的关键版本为 PyTorch 2.7.1、torchrl 0.9.2、tensordict 0.9.0、RL4CO 0.6.0、Lightning 2.6.0、transformers 4.54.0、sentence-transformers 4.1.0、en_core_web_sm 3.8.0。新服务器的 CUDA 驱动和下载源需自行匹配。离线机请预先准备依赖及 spaCy 模型。

## 4. 检查数据语义和覆盖率

`check` 输出每组的状态数、唯一标注对数、具备正负例的 Anchor 数、这些 Anchor 能用的 Candidate 数、两者集合是否相等以及难负例对数。它也检查训练与验证对话隔离、双向展开、难负例配置及 GPU。最终训练以标签生成完成后的实际数值为准。

- 原始 JSONL 的 `symmetric=true` 表示 AB 和 BA 共用一个标签。训练和验证在准备阶段展开为两个方向，每个端点都有机会成为 Anchor。Unknown 已在导出时跳过。
- 默认数据集要求所有状态都具有正负例，Anchor 和 Candidate 必须覆盖全部状态。
- 补标阶段的 80/20 只控制候选搜索方向。RL 每次抽一个正例和一个负例，有难负例时以 0.75 概率优先从难负例池抽，其余从全部负例抽。实际难负例占比可能超过 75%。8 正 8 负是补标目标，不是训练门槛。
- 训练过程不使用测试集。测试回放可能遇到缺标，不能把缺标直接视为负例。

## 5. 分阶段执行与参数

第 1 节的一键训练与以下分阶段命令二选一。已在同一终端设置第 1 节环境变量时可直接执行。

```bash
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
bash train_tm3.sh prepare &&
bash train_tm3.sh labels &&
bash train_tm3.sh sft &&
bash train_tm3.sh selector
```

对应的原仓库命令如下。直接执行时务必设置 `PAIR_MODE=1`，并沿用第 1 节中的 DATA_ROOT、PYTHON、BGE 和 GPU。

```bash
export BALANCED_BCE=1 PAIR_MODE=1 PAIR_DEVICE=cuda LABELS=bce MODE=concatenated_cosine ETA=0.003
bash prepare.sh pairs &&
bash train.sh labels &&
bash train.sh sft &&
bash train.sh selector
```

| 阶段 | 主要配置与产物 |
|---|---|
| prepare | spaCy 生成片段，写入 `pairwise/prepared` |
| labels | 本地 BGE + 已判定配对生成关键词索引，选 2～4 个，batch 256，eta 0.003 |
| sft | 200 epochs，batch 32，lr 1e-5，按验证 reward 选择权重 |
| selector | 从 SFT 最优权重初始化，2,000 epochs，patience 2,000，每轮动态抽 1,000 次 Anchor，batch 16，lr 1e-5，entropy 0.0001，seed 42 |
| selector_kl | 可选独立对照，SFT 后运行 `bash train_tm3.sh selector_kl`，KL 权重 0.02 |

## 6. 查看结果和恢复

```bash
RUN="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce"
ls -lh "$RUN"
tail -f "$RUN/selector.log"
```

RL 开始后应出现 `pair_hard_probability=0.75`。其他阶段查看 `labels.log` 和 `sft.log`。主要文件如下。

- `$RUN/sft/best_validation_reward.ckpt` 为 RL 初始化权重。
- `$RUN/rl/best.ckpt` 为验证 reward 最佳的 selector，`$RUN/rl/last.ckpt` 为最后保存的权重。
- `$RUN/rl/epoch_metrics.jsonl` 记录各轮指标。KL 对照输出到 `$RUN/rl_kl0.02/`。

已完成的阶段有对应的 `.done` 标志，重新执行时会跳过。输入变化会触发一致性检查，需要新的实验根目录。中途失败后可重新执行对应阶段，现有脚本不保证从中断 epoch 自动恢复。

可选测试在相同环境变量下执行。当前测试读取器按有向键查表，单条双向记录的反向命中也可能被报为缺标。若出现 `missing_pairs.jsonl`，先核对已有对称标签及方向，再补真正缺失的配对，不能把中断结果当完整指标。

```bash
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
export BALANCED_BCE=1 PAIR_MODE=1 PAIR_DEVICE=cuda LABELS=bce MODE=concatenated_cosine ETA=0.003
bash test.sh base
bash test.sh selector
```

## 在另一台机器从头复现本次 Joint 的 SFT

本次 AutoDL Joint 的启动日志记录了 `BALANCED_BCE=1`，并确认加载了下方的 `sft/best_validation_reward.ckpt`。50% 指自动生成关键词标签时，正例平均 BCE 和负例平均 BCE 各占 50%。SFT 用 teacher forcing 学这些标签。Joint 每次抽一个 anchor 配一正一负，每轮抽 1,000 次，共 2,000 对；负例采样的 hard 概率为 0.75。本次 Joint 使用普通 selector，未开启强制选择当前问题关键词的开关。

用仓库版本 `97afe4e`，按第 2 节解压同一份数据到新目录，按第 3 节准备环境、spaCy 模型和相同的 BGE 权重。使用该提交自带的训练脚本即可。下面是原机路径，迁移时调整前三个路径和 GPU。DATA_ROOT 应指向新解压且没有旧训练产物的数据集目录，因为脚本会跳过已有完成标记的阶段。

```bash
set -eu
export DATA_ROOT=/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960
export PYTHON=/root/SemanticCache/vcahce/.venv/bin/python
export BGE=/root/autodl-tmp/models/bge-base-en-v1.5
export GPU=0 BALANCED_BCE=1
# 原机将额外 Python 依赖放在这里；新机若已装入 Poetry 环境可跳过。
export PYTHONPATH=/root/autodl-tmp/tm3-training/deps:${PYTHONPATH:-}
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
bash train_tm3.sh check
bash train_tm3.sh prepare
bash train_tm3.sh labels
run="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce"
(cd "$run" && sha256sum -c <<'HASHES'
9ec7b519c1e279646c28e23e4daf6d9c131de6233427be0a17b015af47410c6c  train_specificity_labeled.jsonl
30e1a8832fbbc502f812ddfe046d5c711a07a7d69519ca0da06a891e7b84333f  validation_specificity_labeled.jsonl
HASHES
)
bash train_tm3.sh sft
test -s "$run/sft/best_validation_reward.ckpt"
```

两项 SHA-256 校验对应原机实际使用的训练和验证标签。SFT 使用 2,844 条训练样本、398 条验证样本，batch size 32，embedding batch size 256，学习率 1e-5，weight decay 1e-4，梯度裁剪 1，200 epochs，patience 200，seed 42。Selector 隐层维度 256、2 层、4 个注意力头。标签选择 2–4 个关键词，η=0.003。验证 reward 用空格拼接关键词后计算 concatenated cosine。

Joint 取验证 reward 最高的 SFT checkpoint。原机该文件的 SHA-256 为 `b894a2375d9f25b47297864f8cdb4f08d598b2cc632fd5c3ad4bc78e7a871554`，可用于校验复制的权重。跨机器重新训练可复用相同标签和超参数，GPU 与软件版本可能影响最终权重。

### 可选的生成内容语义约束

本地默认开启。设置 SEMANTIC_REWARD=0 可为对照实验关闭。开关不会改变输出目录，做对照实验时请使用独立的 DATA_ROOT，避免复用之前的完成标记或覆盖检查点。

```bash
SEMANTIC_REWARD=1 bash train_tm3.sh generator
SEMANTIC_REWARD=1 bash train_tm3.sh joint
```

直接调用 Python 训练入口时也可加 `--semantic-reward`。冻结的 BGE 比较当前问题与生成文本，奖励扣除 `0.5 * max(0, 0.6 - similarity)`。Generator 使用锚点的相似度，验证仍按原 BCE 选模型。Joint 先对配对两侧的相似度取平均，再计算惩罚。仅训练 Selector 时不使用这个开关。
