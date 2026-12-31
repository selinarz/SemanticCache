export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TM3_CONFIG=/root/config.json TM3_API_LIMIT=30000 TM3_JUDGE_RETRIES=5
export PYTHONPATH=/root/SemanticCache/rl-key-segment-selection_multibackbone:/root/SemanticCache/vcahce:/root/autodl-tmp/tm3-training/deps
export KEY_SELECTOR_SOURCE_DIR=/root/SemanticCache/rl-key-segment-selection_multibackbone KEY_SELECTOR_LONG_CANDIDATES=1 BGE_MODEL_PATH=/root/autodl-tmp/models/bge-base-en-v1.5
