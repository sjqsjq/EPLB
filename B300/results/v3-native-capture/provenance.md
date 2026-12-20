# DeepSeek-V3 原生真实路由及离线回放

- 固定模型 `e815299b0bcbac849fa540c768ef21845365c9eb`，SGLang 0.5.6.post2 source overlay 独立副本、相同 SM103a sgl-kernel 0.3.19 构建，原生 Identity、固定 EP8/DP8/TP8、无冗余专家、无动态 EPLB，关闭共享专家融合、CUDA Graph 和前缀缓存。无哈希路由层，稠密层 0–2 不参加统计。
- 05:31:58–05:34:21 UTC，冻结换域流 2048 个 1024/1 请求，使用原生 per_pass recorder 的真实 top-k 物理 ID 计数，增加 forward mode、原生有效 token 和 extend token 元数据。八个 rank 的 forward ID 和固定 Identity 映射一致，逐 rank 逐层检查非负、单个专家次数不超过有效 token 数、后 58 层计数和为本 rank 有效行数乘 8，前三层为零。根据独立 DP8 分片汇总；纯 Prefill 129 个前向、2,097,152 个真实输入 token，排除 1 个非有效纯 Prefill 前向。
- 使用相同 AERO 规划器，以最初 16 个前向拟合，后 113 个按时间顺序留出，不重新规划。300 对计划交换，拟合峰值之和下降 27.29%，留出下降 7.32%，留出最差层峰值/均值 1.5285 → 1.3294。只分析原始 token 计数，未验证该次 grouped GEMM 每次对齐执行粒度，故采用 token-proxy。
- 证据仅为原生采集与离线规划模拟，未执行迁移，不作为吞吐、延迟或在线 AERO 收益。原始八份 recorder 文件和 JSONL 留在私有盘，正式 V3 online pilot 的输出不一致见 v3-01/ 和 v3-byte-diagnostic/，未解决前不运行论文版配对 main。
