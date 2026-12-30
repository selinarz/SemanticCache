# TM3 在线回答语义比较

将 tm3-deepseek-vcache.tar.gz 解压到 /root/SemanticCache，或同步当前代码。包含 vcahce/benchmarks/common/comparison.py 中提取的共享 Prompt 函数。使用与训练相同的 PYTHON、BGE、BALANCED_BCE 和 DATA_ROOT。普通 BCE 权重设 BALANCED_BCE=0。

```bash
cd /root/SemanticCache/rl-key-segment-selection_multibackbone/classification
export DATA_ROOT=/root/Multi-Turn-Semantic-Caching/tm3_closed_2844_398
export PYTHON=/root/venvs/tm3/bin/python
export BGE=/root/models/bge-base-en-v1.5
export GPU=0 BALANCED_BCE=1 GRID=6:0.05
export TM3_ONLINE=compare
bash test_tm3.sh base
bash test_tm3.sh selector
# 可选，要求有可用候选时至少选一个当前问题关键词
TM3_REQUIRE_QUESTION=1 bash test_tm3.sh selector
```

设置 TM3_CONFIG 指向含 API_KEY 的 JSON 文件。未指定时优先使用 GR_API_KEY，再尝试 SemanticCache 同级 config.json，最后提示隐藏输入。GreatRouter Chat Completions 直连 https://endpoint.wendalog.com，忽略系统代理环境变量，模型 DeepSeek-V4.1-Flash-1017，temperature=0，reasoning_effort=none（GreatRouter 关闭思考）。比较时只发送两条回答，使用仓库 comparison_prompts 原文，YES 表示语义等价，NO 表示不等价。异常和无效输出会中止，避免误计为负例。

- compare 使用 test.parquet 的已有回复，对回放实际选中的所有配对使用在线比较或其缓存。适合同口径比较 base 与 selector。
- missing 保留 test_pairs.jsonl 已有标签，只在线判缺失项。已有标签采用双向替换标准，混合后的指标与 compare 口径不同。
- generate 用同一 DeepSeek 配置根据数据集历史和问题生成各轮回复，再用 comparison.py 比较生成的回复。为评估命中也会生成目标回复。使用 TM3_ONLINE=generate TM3_API_LIMIT=4000 bash test_tm3.sh selector。
- off 是默认值，使用本地查表。所有模式仍需在 pairwise/input 下保留 test.parquet 和 test_pairs.jsonl。

每个 GRID 配置独立计数，TM3_API_LIMIT 默认 2000 次新调用，触顶后停止。可用 TM3_API_LIMIT=10 限额试跑。重新执行从头回放，已成功的请求从 DATA_ROOT/pairwise/tm3_online.sqlite 复用。缓存按模型、参数、Prompt 和输入内容区分。日志输出目录含 decisions.jsonl、额外判定 online_pairs.jsonl 和完成后的 pair_metrics.json。对比不同模式时分别记录目录。

## 回放图表

pair_replay.py 完成回放后会在 pair_metrics.json 所在目录保存 PNG 和 PDF。cache_summary 汇总累计命中率、正确命中占请求比、错误命中占请求比、命中精度。第一次命中前精度无定义。selected_candidate_accuracy_precision_recall_f1 仅评估实际选中且已判定的候选，未检索到的其他可用答案不在统计范围内。新记录的 replay_seconds 包括检索、在线判定和策略计算，旧日志缺少逐条计时则不出耗时图。

只使用已完成的结果补图或对比，目录参数指向各自包含 decisions.jsonl 和 pair_metrics.json 的目录。两组对比要求请求编号和顺序一致。

```bash
"$PYTHON" pair_plots.py --base "$BASE_DIR" --selector "$SELECTOR_DIR" --output "$COMPARE_DIR"
```
