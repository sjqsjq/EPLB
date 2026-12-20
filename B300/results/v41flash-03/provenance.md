# V4.1-Flash 原生 TP8 单 token 覆盖

- 本次为原生服务可用性与吞吐记录，未启用 AERO、EP8 或原生 EPLB。代码 `5b5e3deb53192bc87f903912d1738558e2bdaedf`，模型 `314113f8a7dadb388215396ba5fbee2c610a04d6`，48 分片，索引 SHA-256 `74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`。镜像摘要与物理卡型号待平台核实，设备报告名 NVIDIA L20D，八卡 SM10.3。
- 独立 SGLang 1.0.1、torch 2.15.0+cu132、CUDA 13.2.86、FlashInfer 0.7.7、sglang-kernel 0.4.12、cuRAND 10.4.5.76、transformers 5.19.0。与上游测试组合 CUDA 13.4 存在差异。TP8、EP1、注意力 DP1，dsv4、MXFP8 dense、flashinfer_mxfp4、fp8_e4m3 KV，按版本默认值选择。关闭前缀缓存，设置了关闭 Prefill 和 Decode CUDA Graph 的通用开关，但模型内部另有实际启用的 decoder tail graph，随机种子 42。FABRIC 句柄导出失败，自动回退 POSIX fd。
- 复现入口为 `python3 B300/modern.py run --model-id v41flash --root "$AERO_ROOT" --until "$END_UTC" --session "$SESSION" --prefill`，用新会话。原始输入、逐请求结果和服务日志保留在私有盘。v41flash-01 因废弃 CLI 开关失败，v41flash-02 缺少 cuRAND 头文件，均未产生服务指标。修复见 NEW_MODELS.md。三个会话的探针文件一致，02 与 03 的三个输入流均逐字节相同。
- 08:52 UTC 服务端点可用。probe 的 4 个串行探针前后一致，128/128 个并发 8 请求长度通过，均为 1024 输入、1 输出，零缓存命中。08:54:24–38 UTC 验收测量与 08:54:26 Triton 编译及 08:54:33 预热完成重叠，保留该行作诊断，不用于稳态性能对比。后两组各 4096 条、1024/1、并发 128，复用同一服务。单 token 不计算 TPOT。请求哈希在 summary.csv。
- Prover 共 1589 个不同输入，首批 128 条 TTFT 均超过 11 秒，测量期间模型专用 decoder tail graph 首次捕获耗时 9.27 秒，并出现新 Triton 编译缓存。换域共 3636 个不同输入，仍有捕获，至 08:55:34 累计 16 个图。保留所有请求和全时段吞吐，均为含首次开销的原生覆盖记录，不用于稳态或在线 AERO 收益。未来需单独处理模型专用图和充分预热。单 token 的前后探针一致性不代表任务准确率，未做重复基线或跨方法比较。
