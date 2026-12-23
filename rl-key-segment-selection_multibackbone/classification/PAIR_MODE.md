# 按有向配对训练与测试

在 classification 目录执行。默认不设置 PAIR_MODE 或设为 0，沿用原 ID_Set 流程。只有 PAIR_MODE=1 使用本页流程。单独的输出目录避免误用旧的 done 文件和权重。

## 数据

在 `$DATA_ROOT/pairwise/input/` 放置 train、validation、test 三组文件。训练准备只读取前两组，测试只读取 test。每组包含如下两个文件。

- `train.parquet` 每行含唯一的 state_id（字符串或整数）、prompt（包含对话历史和当前问题），可选 answer 或 response。确保同一个状态对应固定的候选答案和模型版本。先按对话隔离三个集合，使用全局唯一状态编号。
- `train_pairs.jsonl` 每行说明当前 target 能否直接使用 candidate 的答案。两个编号必须在同一集合中。validation 和 test 同样以各自的集合名替换 train。

```jsonl
{"target_state_id":"q3","candidate_state_id":"q1","acceptable":true}
{"target_state_id":"q3","candidate_state_id":"q2","acceptable":false,"negative_sampling":"hard"}
```

不推断反向或传递关系。缺行和 null 都表示未知。每组训练、验证都需有正负样本。BCE 伪标签使用所有已标有向边，每条一次。SFT 只训练这些边的端点，验证奖励使用固定验证配对。RL 每次只从同一目标已标的候选中各选一正一负，缺任一类的目标不会作为 RL 锚点。默认每次有 50% 概率优先抽取标为 hard 的负例，其余从全部已标负例抽取。没有 hard 时只从已标负例抽取。可在显式指定的 `$DATA_ROOT/pairwise/hard_negative_probability.txt` 写入 0 到 1 的小数（如 0.75），RL 启动时读取，日志显示 `pair_hard_probability`。全部负例池也包含 hard，因此实际 hard 占比可能更高。当前相似度依然是原模型的打分方式，有向标签不能保证模型能区分两个方向。

## 运行

```bash
export DATA_ROOT=/data1/zhengzishan/SemBenchmarkClassification
export PAIR_MODE=1
bash prepare.sh pairs
bash train.sh labels
bash train.sh sft
bash train.sh selector
bash test.sh base
bash test.sh selector
unset PAIR_MODE
```

可用 selector_kl 或 joint 替换 selector。只支持 BCE 标签。segment_maxsim 需要为当前数据预先提供对应 MVR_DIR 的训练和测试边界。改变训练、验证数据或分段模型后使用新的 DATA_ROOT 并重新准备。测试可单独追加标注后重跑。

## 回放

按 test.parquet 行序从空缓存回放，建议按时间排序。Selector 使用 BGE 粗排 Top 30 及原有精排。内部缓存的 id_set 字段只传递行号，正确性完全由有向表决定。每次探索的反馈同步更新。仅实际选中的候选需要标签，探索和命中均需。换 checkpoint、顺序或 delta 可能出现新配对。

缺标时在本次输出目录写入 missing_pairs.jsonl 并停止。补上该方向的 true 或 false 到 test_pairs.jsonl，重新运行。后续候选取决于先前反馈，可能需要多轮补标。不会把未知当作负例。可用 GRID=6:0.05 单跑一组。

输出在 `$DATA_ROOT/pairwise/runs/<模式>_eta<值>/test_<阶段>/eval_*/ob*_delta*/`。decisions.jsonl 逐行记录请求，pair_metrics.json 仅在成功后生成。hit_rate 是命中数除以请求数，hit_precision 是正确命中数除以命中数（零命中时为 null），wrong_hits_per_request 是错误命中数除以请求数。稀疏标注不能判定所有未命中的请求是否存在其他可复用答案，因此不输出全库召回率、FN、TN。
