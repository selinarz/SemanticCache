"""修改下方配置后运行 python eval_selector.py。每组参数独立启动，使用同一份权重。"""
from contextlib import nullcontext
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import time
TASK = "tm3"  # "tm3" 或 "classification"（带 ID_Set）
MODEL = "selector"  # "selector" 或 "generator"（纯 DistilBART）
# /root/autodl-tmp/tm3_online_BnwOWK/selector_kl.ckpt"
# /root/autodl-tmp/tm3-question/data/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce/rl/best.ckpt"
CHECKPOINT = Path("/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/forced/data/pairwise/runs/concatenated_cosine_eta0.01_balanced_bce/token_pipeline/rl/best.ckpt"
)
GENERATOR_CHECKPOINT = Path("/root/Multi-Turn-Semantic-Caching/tm3_all_2844_398_1960/pairwise/runs/pure_generator/best.ckpt")
BART = Path("/root/autodl-tmp/models/distilbart-cnn-12-6")
MAX_NEW_TOKENS = 32  # Generator 生成长度，MIN_K、MAX_K 和 REQUIRE_QUESTION 只用于 Selector
BGE = Path("/root/autodl-tmp/models/bge-base-en-v1.5")
# TM3 的同目录需有同名的 *_pairs.jsonl，例如 test_pairs.jsonl。
DATASET = Path("/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/abcd/input/test.parquet")
# Classification 示例：同时修改 TASK、CHECKPOINT 和 DATASET
# DATASET = Path("/root/autodl-tmp/SemBenchmarkClassification/3k600/split_train3000_val600_seed42/test_idset_only.parquet")
OUTPUT = Path("/root/autodl-tmp/abcd_token_eval_1229/ab_0p01")

OBSERVATIONS = [7]  # 例如 [4, 6]
DELTAS = [0.01,0.03,0.008]     # 例如 [0.03, 0.05, 0.08]，与上面列表全组合

PAIRS = []          # 只跑指定组合时填写 [(4, 0.08), (6, 0.05)]，优先于两个列表
MIN_K, MAX_K = 2,4
TOP_K = 30
# TM3 Selector：True 逐 Token，False 旧关键词组，None 按 token_pipeline 路径判断。
# 批量脚本的 PAIR_TOKEN_REPLAY=1/0 优先于此开关。
TOKEN_REPLAY = True
REQUIRE_QUESTION = True  # Selector 测试强制至少一个当前问题关键词
GPU = 0
MAX_SAMPLES = None  # None 跑全部，填 100 可先试跑
JUDGE = "missing"   # TM3：missing 缺标时调用付费 Judge，off 只查本地标签

JUDGE_API_LIMIT = 1000000  # 每次回放最多的新 Judge 请求数，TM3_API_LIMIT 环境变量可覆盖
MAX_RETRIES = 3 # 每组首次失败后最多重跑几次
RETRY_DELAY_SECONDS = 10

JUDGE_RETRIES = 5  # 同一请求失败后最多再试几次，0 关闭重试

JUDGE_CONFIG = Path("/root/config.json")  # 文件内含 API_KEY，也可设置 GR_API_KEY
# ABCD 强制问题关键词 KL 评测：ABCD_KL_EVAL=1 python eval_selector.py
if os.environ.get("ABCD_KL_EVAL") == "1":
    MODEL = "selector"
    CHECKPOINT = Path("/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/forced/data/pairwise/runs/concatenated_cosine_eta0.003_balanced_bce/rl_kl0.02/best.ckpt")
    GENERATOR_CHECKPOINT = Path("/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/runs/pure_generator/best.ckpt")
    DATASET = Path("/root/autodl-tmp/Multi-Turn-Semantic-Caching/data/data/abcd/pairwise/abcd/input/test.parquet")
    OUTPUT = Path("/root/autodl-tmp/abcd_selector_eval/question_forced/kl")
    OBSERVATIONS = [7]
    DELTAS = [0.07,0.75,0.065]
    REQUIRE_QUESTION = True
    TOKEN_REPLAY = False  # 此预设使用旧版权重
# ---------- 配置结束 ----------

HERE = Path(__file__).resolve().parent
VCACHE = HERE.parents[1] / "vcahce"
PYTHON = VCACHE / ".venv/bin/python"

# # ---------- 配置区 ----------
# TASK = "tm3"  # "tm3" 或 "classification"（带 ID_Set）
# MODEL = "base"  # "base"、"selector"、"generator" 或 "joint"
# CHECKPOINT = None  # MODEL="selector" 时填写纯 Selector 权重路径
# TM3_ROOT = Path("/data1/zhengzishan/taskmaster3")
# GENERATOR_CHECKPOINT = TM3_ROOT / "tm3_online_best_ZW3ffe/generator.ckpt"  # Epoch 198，已完成的 TM3 测试使用的快照
# JOINT_CHECKPOINT = TM3_ROOT / "tm3_online_best_ZW3ffe/joint.ckpt"  # Epoch 106
# BART = Path("/data1/zhengzishan/models/distilbart-cnn-12-6")
# MAX_NEW_TOKENS = 32  # 纯 Generator 的生成上限。Joint 从 checkpoint 读取
# BGE = Path("/data2/zhengzishan/models/bge-base-en-v1.5")

# # TM3 使用同目录的 *_pairs.jsonl（如有）；JUDGE="missing" 时由在线 Judge 补标。

# DATASET = TM3_ROOT / "pairwise/input/test.parquet"
# # Classification 示例：同时修改 TASK、CHECKPOINT 和 DATASET
# # DATASET = Path("/root/autodl-tmp/SemBenchmarkClassification/3k600/split_train3000_val600_seed42/test_idset_only.parquet")
# OUTPUT = TM3_ROOT / "selector_eval/base"

# OBSERVATIONS = [4,6]  # 例如 [4, 6]
# DELTAS = [0.08,0.1]     # 例如 [0.03, 0.05, 0.08]，与上面列表全组合
# PAIRS = []          # 只跑指定组合时填写 [(4, 0.08), (6, 0.05)]，优先于两个列表
# MIN_K, MAX_K = 2, 4
# TOP_K = 30
# REQUIRE_QUESTION = False
# GPU = 0
# MAX_SAMPLES = None  # None 跑全部，填 100 可先试跑
# JUDGE = "missing"   # TM3：missing 缺标时调用付费 Judge，off 只查本地标签
# JUDGE_CONFIG = Path("/data1/zhengzishan/config.json")  # 文件内含 API_KEY，也可设置 GR_API_KEY
# # ---------- 配置结束 ----------

# HERE = Path(__file__).resolve().parent
# VCACHE = HERE.parents[1] / "vcahce"
# PYTHON = VCACHE / ".venv/bin/python"


def main():
    if TASK not in ("tm3", "classification"):
        raise ValueError("TASK 应为 tm3 或 classification")
    token_replay = False
    if TASK == "tm3" and MODEL == "selector":
        override = os.getenv("PAIR_TOKEN_REPLAY")
        if override is not None:
            if override not in ("0", "1"):
                raise ValueError("PAIR_TOKEN_REPLAY 应为 0 或 1")
            token_replay = override == "1"
        elif TOKEN_REPLAY is None:
            token_replay = CHECKPOINT is not None and "token_pipeline" in Path(CHECKPOINT).parts
        else:
            token_replay = TOKEN_REPLAY
        print(f"TM3 Selector: TOKEN_REPLAY={token_replay}, REQUIRE_QUESTION={REQUIRE_QUESTION}", flush=True)
    grid = list(dict.fromkeys(PAIRS or itertools.product(OBSERVATIONS, DELTAS)))
    if not grid or any(not isinstance(ob, int) or ob < 1 or not 0 < delta < 1 for ob, delta in grid):
        raise ValueError("请提供正整数 OB 和 0 到 1 之间的 delta")
    if TOP_K < 1 or (MAX_SAMPLES is not None and MAX_SAMPLES < 1):
        raise ValueError("检查 TOP_K 和 MAX_SAMPLES")
    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for ob, delta in grid:
        folder = output / f"ob{ob}_delta{delta}"
        if folder.exists():
            print(f"跳过已有目录 {folder}", flush=True)
        else:
            pending.append((ob, delta, folder))
    if not pending:
        return

    if MODEL == "generator":
        checkpoint = GENERATOR_CHECKPOINT
        if MAX_NEW_TOKENS < 1 or not (BART / "config.json").is_file():
            raise ValueError("检查 BART 模型目录和 MAX_NEW_TOKENS")
    elif MODEL in ("selector", "joint"):
        checkpoint = JOINT_CHECKPOINT if MODEL == "joint" else CHECKPOINT
        if checkpoint is None:
            raise ValueError("请设置纯 Selector 的 CHECKPOINT")
        if not 1 <= MIN_K <= MAX_K:
            raise ValueError("检查 MIN_K 和 MAX_K")
    elif MODEL == "base":
        checkpoint = None
    else:
        raise ValueError("MODEL 应为 base、selector、generator 或 joint")
    paths = [DATASET, BGE / "config.json"]
    if checkpoint is not None:
        paths.append(checkpoint)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), MPLBACKEND="Agg",
               KEY_SELECTOR_SOURCE_DIR=str(HERE.parent), KEY_SELECTOR_LONG_CANDIDATES="1",
               PAIR_TOKEN_REPLAY="1" if token_replay else "0",
               KEY_SELECTOR_STRICT_QUESTION_BUDGET="1" if REQUIRE_QUESTION and not token_replay else "0",
               PYTHONPATH=os.pathsep.join([str(HERE.parent), str(VCACHE), os.getenv("PYTHONPATH", "")]))
    if TASK == "tm3":
        pairs_file = DATASET.with_name(f"{DATASET.stem}_pairs.jsonl")
        if JUDGE == "off" and not pairs_file.is_file():
            raise FileNotFoundError(f"{pairs_file}：JUDGE=off 需要本地标签")
        entry = [str(HERE / "pair_replay.py"), "base_full_prompt" if MODEL == "base" else MODEL]

        env.update(TM3_ONLINE=JUDGE, TM3_PLOTS="1")
        env.setdefault("TM3_API_LIMIT", str(JUDGE_API_LIMIT))

        if type(JUDGE_RETRIES) is not int or JUDGE_RETRIES < 0:
            raise ValueError("JUDGE_RETRIES 应为非负整数")
        env.update(TM3_ONLINE=JUDGE, TM3_PLOTS="1", TM3_JUDGE_RETRIES=str(JUDGE_RETRIES))

        if JUDGE != "off" and not env.get("GR_API_KEY"):
            env["TM3_CONFIG"] = str(JUDGE_CONFIG.resolve())
    elif MODEL == "generator":
        entry = [str(HERE / "benchmark_pure_generator.py"), "--shuffle"]
    elif MODEL == "joint":
        entry = ["-m", "benchmarks.benchmark_generation_augmented_selector", "--shuffle"]
    else:
        entry = ["-m", "benchmarks.benchmark_ucloud", "--shuffle"]

    snapshot = tempfile.TemporaryDirectory(prefix="selector_checkpoint_") if checkpoint is not None else nullcontext()
    with snapshot as snapshot_dir:
        if checkpoint is not None:
            model = Path(snapshot_dir) / f"{MODEL}.ckpt"
            shutil.copyfile(checkpoint, model)
            print(f"Checkpoint {checkpoint} -> {model}", flush=True)
        print(f"结果目录 {output}", flush=True)
        python = str(PYTHON) if PYTHON.exists() else sys.executable
        command = [python, *entry,
                   "--dataset", str(DATASET.resolve()), "--embedding-model-path", str(BGE.resolve()),
                   "--device", os.getenv("PAIR_EVAL_DEVICE", "cuda"), "--seed", "42",
                   "--selector-space-concat-keywords", "--selector-similarity-mode", "concatenated_cosine",
                   "--selector-rerank-top-k", str(TOP_K), "--question-weight", "0.7", "--cache-size", "100000"]
        if MODEL == "generator":
            command.extend(["--key-generator-checkpoint", str(model), "--key-generator-model", str(BART.resolve()),
                            "--key-generator-max-new-tokens", str(MAX_NEW_TOKENS)])
        elif MODEL in ("selector", "joint"):
            command.extend(["--key-selector-checkpoint", str(model),
                            "--key-selector-min-k", str(MIN_K), "--key-selector-max-k", str(MAX_K),
                            "--selector-filter-profile", "classification",
                            "--selector-word-tokenizer", "spacy-noun-chunks"])
            if REQUIRE_QUESTION:
                command.append("--selector-require-question-keyword")
        if MAX_SAMPLES:
            command.extend(["--max-samples", str(MAX_SAMPLES)])


        failed = []
        for ob, delta, folder in pending:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    folder.mkdir()
                except FileExistsError:
                    print(f"跳过已有目录 {folder}", flush=True)
                    break
                args = command + ["--min-observations", str(ob), "--delta", str(delta), "--output-dir", str(folder)]
                print(f"运行 OB={ob}, delta={delta}，第 {attempt + 1}/{MAX_RETRIES + 1} 次，目录 {folder}", flush=True)
                result = subprocess.run(args, cwd=VCACHE, env=env)
                pdf_count = len(list(folder.rglob("*.pdf"))) if result.returncode == 0 else 0
                if pdf_count:
                    print(f"已生成 {pdf_count} 张 PDF，目录 {folder}", flush=True)
                    break
                error = f"子进程退出码 {result.returncode}" if result.returncode else "未生成 PDF"
                failure_index = 1
                failure_dir = folder.with_name(f"{folder.name}_failed{failure_index}")
                while failure_dir.exists():
                    failure_index += 1
                    failure_dir = folder.with_name(f"{folder.name}_failed{failure_index}")
                folder.rename(failure_dir)
                print(f"{error}，日志目录 {failure_dir}", file=sys.stderr, flush=True)
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS)
            else:
                failed.append(folder.name)

        if failed:
            raise SystemExit(f"以下参数组重试后仍失败：{', '.join(failed)}。结果目录 {output}")



if __name__ == "__main__":
    main()
