# Qwen 旧多 token Prover · 阈值 0 块

2026-12-21 06:55:32–07:00:44 UTC，B300 a197b76。原 [q235-02](../q235-02/provenance.md) 4096 条 1024/32、C128、TP8/DP8/EP8、FP8 DeepGEMM/DeepEP normal 冻结 Prover；模型 39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35；同一模型索引、软件版本、精度、缓存和暂存（4096 MiB）。硬件/镜像仍待平台确认。历史对照提交 39177d846a9f83a49dac38494f1d14b100b0d54f。当前严格预检通过的运行时复制到私有目录，按旧严格预检 35 个源文件摘要逐项复原，仅 async_swapper.py 和 controller.py 需从该 B300 历史提交取原文，全部校验通过后改变 planner eligibility 为 remaining > 0、queue 重入为 residual >= 1 block。原 1 块算法是 remaining > 1 与 residual >= 2 blocks。最小实际改善保持 1 块，预算 300 步、每窗最少 8 对、常规/恢复窗口 16/8 和异步交换不变。另在 rank0 增加逐窗口模拟剩余偏斜和停止原因日志，存在少量额外计时内 CPU 开销，历史对照无此日志。

模型加载后检查 Qwen 活跃参数和 FP8 scale，逐 8 rank 核对下发与提交序列。4096/4096 成功、每条输出 32 token、零请求错误。完整输出相对历史 Identity 1691/4096、相对默认 AERO 1699/4096，原 32-token 组已存在跨方法输出差异，无法得到严格逐请求等价结论。保留探索性计时结果，禁止上升为正式在线收益。

- 17.716 请求/秒，计时服务 231.207 秒，完整会话 312.137 秒，平均 TTFT 1402.160 ms，P95 2042.937 ms。相对原 Identity / 默认 1 块吞吐变化 −1.818% / −3.467%，P95 变化 −6.886% / +0.238%。跨时段单次对照。
- 有效采样前向 288，7 次搜索、1802 次候选检查，7 次提交 1614 对，零跳过，EP0 暂存及提交主机时间累计 2460.3 ms。5 次搜索因预算结束，2 次因候选队列耗尽。模拟提交后峰均比跨窗最大 1.36194，最大剩余块数 259；两个队列耗尽窗口最大残留均为 2，部分层仍符合阈值但无候选实现至少一块改善。模拟残留和实际调度日志均留档。
- 原始记录私有，复现 B300/qwen_stop_threshold.py --threshold 0 --root 原根目录 --until 原截止 --session 新的 q235-stop-0-*，之后 B300/qwen_stop_report.py 生成脱敏结果。原运行 planner SHA-256 01ac0db610af56c3948b9775c2c55348492839fd97ae4d3c61d52ce0eb2f085a，controller SHA-256 28ccbe95c05d4064631a3d91059607d9e61e0b1fe9ee321999b234232fae54da。
