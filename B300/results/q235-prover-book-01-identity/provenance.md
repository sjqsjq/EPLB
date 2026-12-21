# Qwen 双段排空流 Identity 检查点

2026-12-21 10:06:17–10:09:47 UTC，代码 65384d050909387036985ae83fe0ff571e58c078，正式单 token [参考会话](../q235-prefill-01/provenance.md) 的相同 Qwen 模型、SGLang 0.5.6.post2、FP8 DeepGEMM/DeepEP normal、EP8/TP8/DP8、1024 输入、1 输出、C128、无额外专家副本、禁用前缀缓存和 CUDA Graph。硬件显示名及镜像摘要限制沿用参考会话。已核对原截止、旧 pilot、冻结模型权重及活跃运行时。

按 B300/PROVER_BOOK.md 重排原四段冻结流为 4096 Prover 加 4096 BookCorpus，保持域内原序，输入摘要 0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40。Identity 一次独立服务，无调度器重置或人为等待，客户端确认最后一条 Prover 完成后才发送首条 BookCorpus，跨界在途为 0，测得间隙 0.675 ms。8192/8192 成功，全部为 1 输出 token。原生 Identity 无迁移，作为等待后续 AERO 及两 EPLB 逐条等价验收的基准。尚未比较跨方法结果。

整流 61.812 请求/秒，P95 TTFT 2086.56 ms。两域吞吐 61.842 / 61.783，P95 2078.82 / 2088.55 ms。Book 首 256 / 余 3840 条 P95 2419.31 / 2087.51 ms。两组客户端区间可能交叠，不相加其 span；可用首个 Book 及第 257 条 Book 发送时刻切开整段墙钟时间。首条 Book 开始距计时起点 66.234761 秒，第 257 条为 68.715479 秒，Book 最后完成 132.531123 秒。此为仅完成 Identity 的阶段性脱敏表，完整配对由同会话 B300/qwen_prover_book_report.py 导出。原始记录保留在私有目录。
