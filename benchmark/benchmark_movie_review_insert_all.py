"""
电影评论数据集 Benchmark 启动脚本 - Insert All 版本

与 benchmark_movie_review.py 的区别：
- 每个 prompt 都会插入到缓存中（无论 cache hit 还是 miss）
- 适合用于构建完整的缓存数据库
- 适合评估在"理想缓存"下的性能上限

使用步骤：
1. 先运行预处理：python preprocess_movie_reviews.py
2. 再运行此脚本：python benchmark_movie_review_insert_all.py
"""

import sys
import os
from typing import Optional, Tuple

# 添加 vcahce 目录到 Python 路径（benchmarks 的父目录）
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

# 导入 benchmark 模块（在定义 InsertAllVerifiedDecisionPolicy 之前）
import benchmark as base_benchmark
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import (
    EmbeddingMetadataObj,
)
from vcache.vcache_policy.strategies.verified import _Action


# 定义 InsertAllVerifiedDecisionPolicy 类（在脚本内部）
class InsertAllVerifiedDecisionPolicy(base_benchmark.VerifiedDecisionPolicy):
    """
    Same as VerifiedDecisionPolicy, except every request is inserted into cache.

    Behavior:
    - Cold start/no neighbor: same as base (insert)
    - Exploit/hit: insert current sample as well (with correct response)
    - Explore/miss: insert current sample immediately (with new response)
    """

    def process_request(
        self, prompt: str, system_prompt: Optional[str], id_set: int
    ) -> Tuple[bool, str, EmbeddingMetadataObj]:
        if self.inference_engine is None or self.cache is None:
            raise ValueError("Policy has not been setup")

        knn = self.cache.get_knn(prompt=prompt, k=1)
        
        if not knn:
            response = self.inference_engine.create(prompt=prompt, system_prompt=system_prompt)
            self.cache.add(prompt=prompt, response=response, id_set=id_set)
            return False, response, EmbeddingMetadataObj(embedding_id=-1, response="")

        similarity_score, embedding_id = knn[0]

        try:
            nn_metadata: EmbeddingMetadataObj = self.cache.get_metadata(
                embedding_id=embedding_id
            )
        except Exception:
            new_response: str = self.inference_engine.create(
                prompt=prompt, system_prompt=system_prompt
            )
            self.cache.add(prompt=prompt, response=new_response, id_set=id_set)
            return (
                False,
                new_response,
                EmbeddingMetadataObj(embedding_id=-1, response=""),
            )

        action = self.bayesian.select_action(
            similarity_score=similarity_score, metadata=nn_metadata
        )

        if action == _Action.EXPLOIT:
            # Cache hit: generate current response and insert it
            current_response = self.inference_engine.create(
                prompt=prompt, system_prompt=system_prompt
            )
            self.cache.add(prompt=prompt, response=current_response, id_set=id_set)
            return True, nn_metadata.response, nn_metadata

        elif action == _Action.EXPLORE:
            # Cache miss: generate new response
            response = self.inference_engine.create(
                prompt=prompt, system_prompt=system_prompt
            )
            self._VerifiedDecisionPolicy__update_cache(
                response=response,
                nn_metadata=nn_metadata,
                similarity_score=similarity_score,
                embedding_id=embedding_id,
                prompt=prompt,
                label_id_set=id_set,
            )
            self.cache.add(prompt=prompt, response=response, id_set=id_set)
            return False, response, nn_metadata

        raise RuntimeError("Unexpected action returned by Bayesian policy")

    def _VerifiedDecisionPolicy__perform_cache_update(self, update_args: tuple) -> None:
        """Override to only update metadata, not insert (already inserted in process_request)"""
        (
            should_have_exploited,
            _new_response,
            similarity_score,
            embedding_id,
            _prompt,
            _id_set,
        ) = update_args

        if self.cache is None:
            return

        try:
            latest_metdata_object = self.cache.get_metadata(embedding_id=embedding_id)
        except (ValueError, KeyError):
            return

        if latest_metdata_object is None:
            return

        try:
            self.bayesian.add_observation_to_metadata(
                similarity_score=similarity_score,
                is_correct=should_have_exploited,
                metadata=latest_metdata_object,
            )
        except (ValueError, KeyError):
            return

        try:
            self.cache.update_metadata(
                embedding_id=embedding_id, embedding_metadata=latest_metdata_object
            )
        except (ValueError, KeyError):
            return


# 替换 benchmark 模块中的 VerifiedDecisionPolicy
base_benchmark.VerifiedDecisionPolicy = InsertAllVerifiedDecisionPolicy

# 修改输出路径生成函数，添加 _insert_all 后缀
_original_run_baseline = base_benchmark.__run_baseline if hasattr(base_benchmark, '__run_baseline') else None

def _patched_path_generator(results_dir, dataset_name, embedding_model_name, llm_model_name, baseline_name, delta, run_num):
    """生成带有 _insert_all 后缀的输出路径"""
    # 在 baseline_name 后面添加 _insert_all
    modified_baseline_name = f"{baseline_name}_insert_all"
    return os.path.join(
        results_dir,
        dataset_name,
        embedding_model_name,
        llm_model_name,
        modified_baseline_name,
    )

# Monkey patch: 修改 benchmark 模块中生成路径的部分
# 我们需要在 main() 函数运行前设置一个标志
os.environ["VCACHE_INSERT_ALL_MODE"] = "1"

# 配置
MOVIE_REVIEW_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
MODEL_DIR = "/data2/zhengzishan/models"

# 优先使用已下载的模型，避免网络问题
AVAILABLE_MODELS = [
    "Qwen--Qwen3.5-9B",
    "Qwen--Qwen2.5-7B-Instruct",
    "meta-llama--Llama-3.1-8B-Instruct",
]

# 自动检测可用模型
MODEL_NAME = None
for model_dir_name in AVAILABLE_MODELS:
    model_path = os.path.join(MODEL_DIR, model_dir_name)
    if os.path.exists(model_path):
        MODEL_NAME = model_dir_name.replace("--", "/")
        print(f"✓ 找到已下载的模型: {MODEL_NAME} at {model_path}")
        break

if MODEL_NAME is None:
    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    print(f"⚠️  未找到已下载的模型，将尝试下载: {MODEL_NAME}")


def check_gpu_memory():
    """检查GPU内存使用情况"""
    try:
        import torch
        if torch.cuda.is_available():
            print("\nGPU状态:")
            for i in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                free = total - allocated
                print(f"  GPU {i}: {free:.2f}GB 空闲 / {total:.2f}GB 总计")
                
                if free < 10:
                    print(f"    ⚠️  警告: GPU {i} 空闲内存不足10GB")
        else:
            print("⚠️  未检测到CUDA GPU")
    except Exception as e:
        print(f"无法检查GPU状态: {e}")


if __name__ == "__main__":
    print("=" * 80)
    print("电影评论数据集 Benchmark - INSERT ALL 模式")
    print("=" * 80)
    print("\n特点:")
    print("  - 每个 prompt 都会插入到缓存中")
    print("  - 适合构建完整的缓存数据库")
    print("  - 适合评估理想缓存的性能上限")
    print("  - 输出文件夹名称带有 '_insert_all' 后缀")
    print("\n断点续跑:")
    print("  - 如果检测到已有数据，会跳过运行")
    print("  - 自动为已有数据重新生成图表")
    print("  - 删除输出文件夹可以重新运行")
    
    # 1. 检查预处理后的数据集
    print("\n1. 检查数据集:")
    if not os.path.exists(MOVIE_REVIEW_CSV):
        print(f"  ✗ 错误: 找不到 {MOVIE_REVIEW_CSV}")
        print("  请先运行: python preprocess_movie_reviews.py")
        sys.exit(1)
    else:
        print(f"  ✓ 数据集: {MOVIE_REVIEW_CSV}")
        
        # 检查是否有答案列和 embedding 列
        try:
            import pandas as pd
            df = pd.read_csv(MOVIE_REVIEW_CSV, nrows=1)
            has_response_col = 'Llama_3_8B_Instruct_response' in df.columns
            has_embedding_col = 'emb_gte' in df.columns
            
            if has_response_col:
                print(f"  ✓ 检测到答案列: Llama_3_8B_Instruct_response")
                print(f"  → LLM: 离线模式（不调用 LLM）")
                use_offline_mode = True
            else:
                print(f"  ⚠️  未检测到答案列")
                print(f"  → LLM: 在线模式（需要调用 LLM）")
                use_offline_mode = False
            
            if has_embedding_col:
                print(f"  ✓ 检测到 embedding 列: emb_gte")
                print(f"  → Embedding: 离线模式（使用预计算的 embedding）")
                print(f"  → 不会重复计算 embedding，速度快且稳定！")
            else:
                print(f"  ⚠️  未检测到 embedding 列")
                print(f"  → Embedding: 在线模式（需要实时计算 embedding）")
            
            if has_response_col and has_embedding_col:
                print(f"\n  ✓✓✓ 完全离线模式 - 最快速度！")
            elif has_response_col:
                print(f"\n  ⚠️  半离线模式")
            else:
                print(f"\n  ✗ 在线模式")
                
        except Exception as e:
            print(f"  ⚠️  无法检查数据集: {e}")
            use_offline_mode = False
    
    # 2. 检查GPU内存
    print("\n2. 检查GPU:")
    check_gpu_memory()
    
    # 3. 设置环境变量
    print("\n3. 配置环境变量:")
    
    # 设置 INSERT_ALL 模式
    os.environ["VCACHE_INSERT_ALL"] = "1"
    print(f"  ✓ VCACHE_INSERT_ALL=1 (每个 prompt 都插入缓存)")
    
    if use_offline_mode:
        print(f"  模式: 离线（使用预计算的答案）")
        os.environ["BGE_DEVICE"] = "cuda:0"
        print(f"  BGE_DEVICE=cuda:0 (Embedding设备)")
    else:
        print(f"  模式: 在线（需要调用 LLM）")
        os.environ["USE_LOCAL_TRANSFORMERS"] = "1"
        os.environ["LOCAL_MODEL_NAME"] = MODEL_NAME
        os.environ["INFERENCE_DEVICE"] = "cuda:0"
        os.environ["BGE_DEVICE"] = "cuda:0"
        print(f"  USE_LOCAL_TRANSFORMERS=1")
        print(f"  LOCAL_MODEL_NAME={MODEL_NAME}")
        print(f"  INFERENCE_DEVICE=cuda:0 (LLM设备)")
        print(f"  BGE_DEVICE=cuda:0 (Embedding设备)")
    
    # 4. 导入并运行benchmark
    print("\n" + "=" * 80)
    print("开始运行Benchmark (INSERT ALL 模式)...")
    print("=" * 80)
    
    if use_offline_mode:
        print("\n说明:")
        print("  - 使用离线模式，从 CSV 读取预计算的答案")
        print("  - 每个 prompt 都会插入到缓存中")
        print("  - 缓存会快速增长到数据集大小")
        print("\n验证配置:")
        print(f"  ✓ 模式: INSERT ALL + 离线")
        print(f"  ✓ Embedding: {'预计算 (从 CSV)' if has_embedding_col else '实时计算 (本地BGE)'}")
        print(f"  ✓ 答案来源: CSV 文件")
        print(f"  ✓ 插入策略: 每个 prompt 都插入")
        
        if has_embedding_col:
            print(f"\n  🚀 完全离线 + INSERT ALL 模式！")
            print(f"  🚀 不会重复计算 embedding")
            print(f"  🚀 每个 prompt 都会插入缓存")
            print(f"  🚀 适合构建完整的缓存数据库")
    else:
        print("\n说明:")
        print("  - 使用在线模式，需要调用 LLM 生成答案")
        print("  - 每个 prompt 都会插入到缓存中")
        print("  - 缓存会快速增长到数据集大小")
        print("\n验证配置:")
        print(f"  ✓ 模式: INSERT ALL + 在线")
        print(f"  ✓ LLM: 本地Transformers")
        print(f"  ✓ 插入策略: 每个 prompt 都插入")
    
    print("\n")
    
    # 导入 main 函数（在替换 VerifiedDecisionPolicy 之后）
    from benchmark import main
    main()
