# q235-01 实验记录（pilot 故障暂停）

- 源码提交 `7ffba11`（实验会话 manifest 的完整 SHA 见 summary.csv），模型 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`，FP8 权重索引 SHA-256 见导出表。
- SGLang 0.5.6.post2，torch 2.9.1+cu129，sgl-kernel 0.3.19 的 precise-math common_ops SM103a 独立编译（源码 `5c8bd8b51b53b9b39eb1edec582ee43b21002106`，二进制 SHA-256 `a97a0d2e644eee5aba2248eb7c6f27ed7665ea5d9626be03758cd61f5291405a`），Triton 3.5.1 + CUDA 12.9.86 ptxas，DeepEP 1.2.1，FP8 DeepGEMM。镜像摘要未由平台确认。
- 八张 SM 10.3 GPU，设备报告名与计划物理型号存在差异，待平台确认。TP=EP=DP=8，PP=1，DeepEP normal，默认 trtllm_mha 注意力，关闭前缀缓存与 CUDA Graph。
- 03:35:58–03:41:40 UTC。Identity 两次均完成 2048/2048、零错误，串行探针前后 4/4 一致；两次 Identity 并发输出 2048/2048 完全匹配。正式 main 未开始。
- AERO 组所有 2048 个请求返回，但其前后相同输入的 4 条串行探针输出 0/4 一致；迁移前对 Identity 4/4，迁移后对 Identity 0/4，并发输出对 Identity 932/2048。运行判为无效，性能数值未导出。私有 server.log 审核计数：15 个有效窗口、132 个采样前向、15 次搜索、4372 对计划/下发/实际提交，15 次提交、0 次暂存跳过。不以此运行声称有效迁移或在线收益。
- 原生动态 EPLB 和静态 EPLB 尚未运行；等待修复后重新开会话完整验收。私有原始记录与两个预编译失败日志均可用，未上传。
