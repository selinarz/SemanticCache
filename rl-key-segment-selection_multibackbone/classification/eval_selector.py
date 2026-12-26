"""修改下方配置后运行 python eval_selector.py。每组参数独立启动，使用同一份权重。"""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

# ---------- 配置区 ----------
TASK = "tm3"  # "tm3" 或 "classification"（带 ID_Set）
MODEL = "joint"  # "base"、"selector"、"generator" 或 "joint"
CHECKPOINT = None  # MODEL="selector" 时填写纯 Selector 权重路径
TM3_ROOT = Path("/data1/zhengzishan/taskmaster3")
GENERATOR_CHECKPOINT = TM3_ROOT / "tm3_online_best_ZW3ffe/generator.ckpt"  # Epoch 198，已完成的 TM3 测试使用的快照
JOINT_CHECKPOINT = TM3_ROOT / "tm3_online_best_ZW3ffe/joint.ckpt"  # Epoch 106
BART = Path("/data1/zhengzishan/models/distilbart-cnn-12-6")
MAX_NEW_TOKENS = 32  # 纯 Generator 的生成上限。Joint 从 checkpoint 读取
BGE = Path("/data2/zhengzishan/models/bge-base-en-v1.5")
# TM3 的同目录需有同名的 *_pairs.jsonl，例如 test_pairs.jsonl。
DATASET = TM3_ROOT / "pairwise/input/test.parquet"
# Classification 示例：同时修改 TASK、CHECKPOINT 和 DATASET
# DATASET = Path("/root/autodl-tmp/SemBenchmarkClassification/3k600/split_train3000_val600_seed42/test_idset_only.parquet")
OUTPUT = TM3_ROOT / "selector_eval"

OBSERVATIONS = [4,6]  # 例如 [4, 6]
DELTAS = [0.08,0.1]     # 例如 [0.03, 0.05, 0.08]，与上面列表全组合
PAIRS = []          # 只跑指定组合时填写 [(4, 0.08), (6, 0.05)]，优先于两个列表
MIN_K, MAX_K = 2, 4
TOP_K = 30
REQUIRE_QUESTION = False
GPU = 0
MAX_SAMPLES = None  # None 跑全部，填 100 可先试跑
JUDGE = "missing"   # TM3：missing 缺标时调用付费 Judge，off 只查本地标签
JUDGE_CONFIG = Path("/data1/zhengzishan/config.json")  # 文件内含 API_KEY，也可设置 GR_API_KEY
# ---------- 配置结束 ----------

HERE = Path(__file__).resolve().parent
VCACHE = HERE.parents[1] / "vcahce"
PYTHON = VCACHE / ".venv/bin/python"


def main():
    if TASK not in ("tm3", "classification"):
        raise ValueError("TASK 应为 tm3 或 classification")
    grid = list(dict.fromkeys(PAIRS or itertools.product(OBSERVATIONS, DELTAS)))
    if not grid or any(not isinstance(ob, int) or ob < 1 or not 0 < delta < 1 for ob, delta in grid):
        raise ValueError("请提供正整数 OB 和 0 到 1 之间的 delta")
    if TOP_K < 1 or (MAX_SAMPLES is not None and MAX_SAMPLES < 1):
        raise ValueError("检查 TOP_K 和 MAX_SAMPLES")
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
               PYTHONPATH=os.pathsep.join([str(HERE.parent), str(VCACHE), os.getenv("PYTHONPATH", "")]))
    if TASK == "tm3":
        pairs_file = DATASET.with_name(f"{DATASET.stem}_pairs.jsonl")
        if not pairs_file.is_file():
            raise FileNotFoundError(pairs_file)
        entry = [str(HERE / "pair_replay.py"), "base_full_prompt" if MODEL == "base" else MODEL]
        env.update(TM3_ONLINE=JUDGE, TM3_PLOTS="1")
        if JUDGE != "off" and not env.get("GR_API_KEY"):
            env["TM3_CONFIG"] = str(JUDGE_CONFIG.resolve())
    elif MODEL == "generator":
        entry = [str(HERE / "benchmark_pure_generator.py"), "--shuffle"]
    elif MODEL == "joint":
        entry = ["-m", "benchmarks.benchmark_generation_augmented_selector", "--shuffle"]
    else:
        entry = ["-m", "benchmarks.benchmark_ucloud", "--shuffle"]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="eval_", dir=OUTPUT.resolve()))
    model = batch / f"{MODEL}.ckpt"
    if checkpoint is not None:
        shutil.copyfile(checkpoint, model)
    print(f"本次结果目录 {batch}", flush=True)
    python = str(PYTHON) if PYTHON.exists() else sys.executable
    command = [python, *entry,
               "--dataset", str(DATASET.resolve()), "--embedding-model-path", str(BGE.resolve()),
               "--device", "cuda", "--seed", "42",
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

    for ob, delta in grid:
        folder = batch / f"ob{ob}_delta{delta}"
        folder.mkdir()
        args = command + ["--min-observations", str(ob), "--delta", str(delta), "--output-dir", str(folder)]
        print(f"运行 OB={ob}, delta={delta}", flush=True)
        subprocess.run(args, cwd=VCACHE, env=env, check=True)
        pdf_count = len(list(folder.rglob("*.pdf")))
        if not pdf_count:
            raise RuntimeError(f"未生成 PDF，请检查 {folder}/benchmark.log")
        print(f"已生成 {pdf_count} 张 PDF，目录 {folder}", flush=True)


if __name__ == "__main__":
    main()
