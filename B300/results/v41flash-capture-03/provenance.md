# DeepSeek-V4.1-Flash 文本 EP8 路由和离线回放

2026-12-20 12:31:48–12:38:21 UTC，代码 0f65ad112d396f4c407be31af0a89e47e14e901f。软硬件、模型和镜像限制见 [原生 TP8](../v41flash-03/provenance.md)。采集 01 因视觉模块要求 MegaMoE 失败。02 已切至文本，确认采集管理接口需要认证后在请求开始前主动停止。03 使用独立服务管理认证，三次管理操作均成功，未加载 AERO 或 EPLB。

- 在独立 SGLang 1.0.1 采集副本按 REPLAY.md 执行 capture_modern.py，记录器文件 SHA-256 为 143904e8e07a3ef12e4b24800cbbbdb697bb6d1436563ddb22a6f5503a65cf4a。仅文本，TP8、注意力 DP8、注意力 TP1、CP1、EP8、DeepEP normal、MoE runner auto。关闭共享专家融合、通用 CUDA Graph、V4 独立尾层图及前缀缓存。每组分块 2048。
- 固定 2048 条换域请求，1024/1、并发 128，全部完成、零错误。请求流 SHA-256 为 e097a59a9ddb7494990db4ca47b0e6f8f8da14ee12928872bd98b033b6fc7dd8。逐 rank 核对 0–39 层共 384 个专家的 top-6 计数、实际 DP 输入和映射。8 份记录合并为 129 次有效前向，零省略，共 2097152 个输入 token。原始数据留在私有盘。
- 按时间顺序使用 replay_routes.py --fit-forwards 16 --budget 300 --token-proxy。只用前 16 次前向拟合，300 对模拟计划，拟合与留出后 113 次的各层峰值之和分别下降 30.48% 和 9.62%。留出最差层峰均比由 1.8234 降至 1.5198。采集文件无逐次对齐实测，仅为 token 代理和离线规划结果，无实际迁移和在线吞吐收益。
