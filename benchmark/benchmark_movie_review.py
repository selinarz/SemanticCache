"""
电影评论数据集 Benchmark 启动脚本

使用步骤：
1. 先运行预处理：python preprocess_movie_reviews.py
2. 再运行此脚本：python benchmark_movie_review.py

会自动从HuggingFace下载Qwen/Qwen2.5-7B-Instruct模型到 /data2/zhengzishan/models
然后使用transformers加载本地模型进行推理（不用vLLM）
"""

import sys
import os

# 添加 vcahce 目录到 Python 路径（benchmarks 的父目录）
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

# 配置
MOVIE_REVIEW_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
MODEL_DIR = "/data2/zhengzishan/models"

# 优先使用已下载的模型，避免网络问题
# 按优先级检查已下载的模型
AVAILABLE_MODELS = [
    "Qwen--Qwen3.5-9B",           # 已下载但需要新版 transformers
    "Qwen--Qwen2.5-7B-Instruct",  # 稳定版本
    "meta-llama--Llama-3.1-8B-Instruct",
]

# 自动检测可用模型
MODEL_NAME = None
for model_dir_name in AVAILABLE_MODELS:
    model_path = os.path.join(MODEL_DIR, model_dir_name)
    if os.path.exists(model_path):
        # 转换回 HuggingFace 格式
        MODEL_NAME = model_dir_name.replace("--", "/")
        print(f"✓ 找到已下载的模型: {MODEL_NAME} at {model_path}")
        break

# 如果没有找到已下载的模型，使用默认值（会尝试下载）
if MODEL_NAME is None:
    MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
    print(f"⚠️  未找到已下载的模型，将尝试下载: {MODEL_NAME}")
    print(f"   如果网络不稳定，请手动下载模型到 {MODEL_DIR}")


def check_gpu_memory():
    """
    检查GPU内存使用情况
    """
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
                    print(f"    建议: 关闭其他占用GPU的程序")
        else:
            print("⚠️  未检测到CUDA GPU")
    except Exception as e:
        print(f"无法检查GPU状态: {e}")


if __name__ == "__main__":
    print("=" * 80)
    print("电影评论数据集 Benchmark")
    print("=" * 80)
    
    # 1. 检查预处理后的数据集
    print("\n1. 检查数据集:")
    if not os.path.exists(MOVIE_REVIEW_CSV):
        print(f"  ✗ 错误: 找不到 {MOVIE_REVIEW_CSV}")
        print("  请先运行: python preprocess_movie_reviews.py")
        sys.exit(1)
    else:
        print(f"  ✓ 数据集: {MOVIE_REVIEW_CSV}")
        
        # 检查是否有答案列（决定使用离线还是在线模式）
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
                print(f"  → 会随缓存增长而变慢")
            
            if has_response_col and has_embedding_col:
                print(f"\n  ✓✓✓ 完全离线模式 - 最快速度！")
            elif has_response_col:
                print(f"\n  ⚠️  半离线模式 - 可能会变慢")
            else:
                print(f"\n  ✗ 在线模式 - 会很慢")
                
        except Exception as e:
            print(f"  ⚠️  无法检查数据集: {e}")
            use_offline_mode = False
    
    # 2. 检查GPU内存
    print("\n2. 检查GPU:")
    check_gpu_memory()
    
    # 3. 设置环境变量
    print("\n3. 配置环境变量:")
    
    if use_offline_mode:
        # 离线模式：不需要设置 LLM 相关的环境变量
        print(f"  模式: 离线（使用预计算的答案）")
        os.environ["BGE_DEVICE"] = "cuda:0"  # 只需要 Embedding
        print(f"  BGE_DEVICE=cuda:0 (Embedding设备)")
    else:
        # 在线模式：需要设置 LLM
        print(f"  模式: 在线（需要调用 LLM）")
        os.environ["USE_LOCAL_TRANSFORMERS"] = "1"
        os.environ["LOCAL_MODEL_NAME"] = MODEL_NAME
        os.environ["INFERENCE_DEVICE"] = "cuda:0"
        os.environ["BGE_DEVICE"] = "cuda:0"
        print(f"  USE_LOCAL_TRANSFORMERS=1")
        print(f"  LOCAL_MODEL_NAME={MODEL_NAME}")
        print(f"  INFERENCE_DEVICE=cuda:0 (LLM设备)")
        print(f"  BGE_DEVICE=cuda:0 (Embedding设备)")
        print(f"  模型保存路径: {MODEL_DIR}/{MODEL_NAME.replace('/', '--')}")
    
    # 4. 导入并运行benchmark
    print("\n" + "=" * 80)
    print("开始运行Benchmark...")
    print("=" * 80)
    
    if use_offline_mode:
        print("\n说明:")
        print("  - 使用离线模式，从 CSV 读取预计算的答案")
        print("  - 使用本地BGE模型计算embedding")
        print("  - 不需要调用 LLM，速度很快！")
        print("\n验证配置:")
        print(f"  ✓ 模式: 离线")
        print(f"  ✓ Embedding: {'预计算 (从 CSV)' if has_embedding_col else '实时计算 (本地BGE)'}")
        print(f"  ✓ 答案来源: CSV 文件 (Llama_3_8B_Instruct_response 列)")
        
        if has_embedding_col:
            print(f"\n  🚀 完全离线模式启用！")
            print(f"  🚀 不会重复计算 embedding")
            print(f"  🚀 速度快且稳定，不会越跑越慢")
        else:
            print(f"\n  ⚠️  半离线模式")
            print(f"  ⚠️  需要实时计算 embedding")
            print(f"  ⚠️  建议运行: python vcahce/benchmarks/preprocess_movie_reviews.py")
    else:
        print("\n说明:")
        print("  - 使用在线模式，需要调用 LLM 生成答案")
        print("  - 使用transformers库加载本地模型（不用vLLM）")
        print("  - 使用本地BGE模型计算embedding")
        print("  - 如果模型不存在，会自动从HuggingFace下载")
        print("  - 第一次加载模型会比较慢，请耐心等待")
        print("\n验证配置:")
        print(f"  ✓ 模式: 在线")
        print(f"  ✓ Embedding: 本地BGE (设备: {os.environ.get('BGE_DEVICE', 'cuda:0')})")
        print(f"  ✓ LLM: 本地Transformers (设备: {os.environ.get('INFERENCE_DEVICE', 'cuda:0')})")
        print(f"  ✓ 模型: {MODEL_NAME}")
    
    print("\n")
    
    from benchmark import main
    main()
