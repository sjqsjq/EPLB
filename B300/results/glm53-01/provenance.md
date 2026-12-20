# GLM-5.3 原生 TP8 单 token 覆盖

2026-12-20 12:11–12:23 UTC。B300 代码 324ce831a1a8f92e15a607313c8d328a9905f17c，zai-org/GLM-5.3 提交 ba32f8c19c8738e2c57c71798c601d477a7bf844，索引 SHA-256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf，141 个权重分片的 SHA-256 均与下载元数据一致。前三次下载中断与恢复过程见 REMOTE-029、034。模型未完整时的启动前检查退出，没有执行 GPU 试验。

独立 SGLang 1.0.1、torch 2.15.0+cu132、CUDA 13.2.86、FlashInfer 0.7.7、sglang-kernel 0.4.12、transformers 5.19.0，CUDA 与上游测试组合 13.4 有差异。设备报告名 NVIDIA L20D，八卡 SM10.3，镜像摘要及物理型号待核实。TP8、EP1、注意力 DP1，DSA 预填充和解码使用 trtllm，FP8 权重，KV 为 fp8_e4m3，MoE 后端 flashinfer_trtllm。关闭通用 Prefill 与 Decode CUDA Graph 和前缀缓存，随机种子 42。没有 AERO、动态 EPLB 或路由采集。

复现用新会话执行 `python3 B300/modern.py run --model-id glm53 --root "$AERO_ROOT" --until "$END_UTC" --session "$SESSION" --prefill`。12:20:37 UTC 报告预热完成，之后至停止服务前日志未见新增编译、图捕获、请求错误或重试提示。12:23:38 测量完成后主动发送 SIGTERM，子进程退出码 -15 触发框架清理消息。客户端三组均已完成并写入通过标记，服务日志和各请求记录留在私有盘。

- 验收组并发 8，128 条均完成。串行探针前后 4/4 输出摘要相同。
- 同一服务依次处理 Prover、换域，各 4096 条、并发 128，分别含 1409 和 3456 个不同输入。均无缓存命中，所有请求均核对输入摘要、1024 输入与 1 输出、输出汇总摘要和完成数量。单 token 不报 TPOT。
- 仅原生覆盖。尚无同拓扑重复基线、跨方法输出对照和任务准确率结论。不能据此计算在线 AERO 收益。
