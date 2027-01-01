# TM3 离线 vCache 评测

项目根目录保存了独立入口，训练代码仍在 rl-key-segment-selection_multibackbone/classification/。

- 脚本：[offline_vcache.py](offline_vcache.py)
- 环境：[offline_vcache_env.sh](offline_vcache_env.sh)
- 启动：[offline_vcache_start.sh](offline_vcache_start.sh)
- 结果：/root/autodl-tmp/离线vCache_冻结缓存_全模型/

评测调用论文仓库的离线 vCache 回放、验证集 δ 选择和冻结测试流程。测试集请求不进入缓存。当前任务只跑 TM3 的原版 vCache 和 Selector 重排，排除了 Classification、Generator 和 Joint。

直接运行：

    cd /root/SemanticCache
    bash offline_vcache_start.sh

查看结果目录中的进度：

    bash /root/autodl-tmp/离线vCache_冻结缓存_全模型/查看进度.sh

单独启动某阶段可以传入 encode、score 或 pointer：

    bash offline_vcache_start.sh encode score pointer

当前只运行 TM3 小样本，已暂停大样本并保留历史文件。
