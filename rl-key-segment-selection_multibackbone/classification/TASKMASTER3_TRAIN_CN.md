# Taskmaster-3 双向复用配对训练指南

适用于新服务器上的 `/root/Multi-Turn-Semantic-Caching` 和 `/root/SemanticCache`。使用 Bash，单卡训练英文 BGE 关键片段选择器。训练集 3,000 个状态，验证集 600 个状态。本文使用当前双向标注实验目录 `95e7b62b046efe94`。训练无需 GreatRouter、API Key 或额外付费判定。

## 1. 环境与文件已准备好时直接运行

在新服务器执行。新开终端建议进入 tmux 后再运行训练，防止 SSH 断开。

```bash
tmux new -s tm3-train
```

在 tmux 内执行以下命令。默认使用 GPU 0，可将 GPU 改为目标物理卡号。

```bash
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
export DATA_ROOT=/root/Multi-Turn-Semantic-Caching/pair_pilot/tm3_closed3000/sol_3k600/95e7b62b046efe94
export PYTHON=/root/venvs/tm3/bin/python
export BGE=/root/models/bge-base-en-v1.5
export GPU=0
bash train_tm3.sh all
```

`all` 依次执行环境和数据检查、分词及配对准备、BCE 关键词伪标签生成、200 轮 SFT、2,000 轮 RL。任一步失败都会停止。按 Ctrl+B 再按 D 离开，之后用 `tmux attach -t tm3-train` 返回。只检查时执行 `bash train_tm3.sh check`。

## 2. 在原服务器冻结最终数据

等待标注进程结束并释放锁，再执行一次导出。运行中的任务会定期写文件，复制时不要混用不同时间点的训练和验证文件。导出不发送标注请求。使用本次标注时相同的模型、接口和规则，确认输出目录仍是 `95e7b62b046efe94`。

```bash
cd /data1/zhengzishan/Multi-Turn-Semantic-Caching/pair_pilot/tm3_closed3000/sol_3k600
SOL_BASE_URL=https://endpoint.greatrouter.com bash run.sh export
```

如果已经复制了完整项目，只需要核对以下文件在新服务器存在。也可在原服务器单独打包导出结果，保留路径结构。

```bash
(
set -e
cd /data1/zhengzishan/Multi-Turn-Semantic-Caching
P=pair_pilot/tm3_closed3000/sol_3k600/95e7b62b046efe94/pairwise
tar -czf "$HOME/tm3-input.tar.gz" "$P/input" "$P/hard_negative_probability.txt"
cd "$HOME"
sha256sum tm3-input.tar.gz > tm3-input.tar.gz.sha256
)
```

把两个文件传到新服务器的 `/root` 后执行。仅在首次导入时解压，已有实验需要换一份独立的 DATA_ROOT 来保存新数据。

```bash
cd /root
mkdir -p /root/Multi-Turn-Semantic-Caching
sha256sum -c tm3-input.tar.gz.sha256 && tar -xzf tm3-input.tar.gz -C /root/Multi-Turn-Semantic-Caching
```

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

若已迁移完整代码但缺少本次新增文件，将随附的 `tm3-training-kit.tar.gz` 传到新机，进入 `/root/SemanticCache/rl-key-segment-selection_multibackbone/classification` 后执行 `tar -xzf /root/tm3-training-kit.tar.gz`。包内含本说明、启动脚本和当前版 `pair_data.py`，会覆盖同名文件，若另有修改请先备份。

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
- `equal=False` 时仍可按当前代码训练。RL 只从至少有 1 正 1 负的 Anchor 中抽样，Candidate 可以来自其余有标签的状态。BCE 和 SFT 仍使用有标签边涉及的状态。这个流程不自动裁剪成 Anchor 与 Candidate 完全相同的子集。若实验要求严格相等，先停止在 check 阶段，补齐或另行递归筛选，再用新 DATA_ROOT 训练。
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
export PAIR_MODE=1 PAIR_DEVICE=cuda LABELS=bce MODE=concatenated_cosine ETA=0.003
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
RUN="$DATA_ROOT/pairwise/runs/concatenated_cosine_eta0.003"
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
export PAIR_MODE=1 PAIR_DEVICE=cuda LABELS=bce MODE=concatenated_cosine ETA=0.003
GRID=6:0.05 bash test.sh base
GRID=6:0.05 bash test.sh selector
```
