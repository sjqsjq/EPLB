# q235-02 实验记录

- 代码 `39177d846a9f83a49dac38494f1d14b100b0d54f`，模型 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`，FP8 权重，索引 SHA-256 `e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6`。下载文件大小和元数据经固定清单核验。
- 旧版独立 overlay SGLang 0.5.6.post2、torch 2.9.1+cu129、sgl-kernel 0.3.19 precise-math SM103a 现场构建，二进制 SHA-256 `a97a0d2e644eee5aba2248eb7c6f27ed7665ea5d9626be03758cd61f5291405a`，Triton 3.5.1 + CUDA 12.9.86 ptxas、DeepEP 1.2.1、DeepGEMM JIT、transformers 4.57.1、flashinfer-python/cubin 0.5.3。容器镜像摘要待平台证明。
- 八卡 SM 10.3 与 NV18，实际 TP=EP=DP=8、PP=1、DeepEP normal + FP8 DeepGEMM、trtllm_mha 注意力、无 CUDA Graph 与前缀缓存。每卡暂存 4096 MiB。硬件显示名与计划型号存在差异，物理 B300 身份待平台确认。
- 静态画像仓库内 `B300/profiles/logical_count_235b.json`，SHA-256 `41007ef959d75dc5b942cf7bfeda6eb0cccb1bb0badac1bf07cb6026acda1f22`；画像数据独立性尚未核实。动态及静态 EPLB 每层增加 16 个冗余专家。
- 相对 q235-01 的改变：消除 Qwen 上游 FP8 后处理前缓存的旧专家参数视图，新增 live-weight 审计要求；干净会话重新完成严格预检和图预编译。原无效会话及错误日志见 q235-01 provenance，私有原始请求与日志保留。
- 03:47:54–03:58:05 UTC，pilot 五组全部有效：每组 2048/2048 返回，串行探针前后及跨方法均 4/4，并发逐请求输出均与 Identity 2048/2048 一致。AERO 14 个窗口、131 个采样前向、10 次搜索、2925 对计划/下发/提交、10 次实际提交、0 暂存跳过；所有 rank 的 live FP8 权重/尺度别名审计通过。动态 EPLB 完成 1 次重排。保留全部正负吞吐变化，pilot 仅用于验收。
- main 首块（Prover、BookCorpus、换域）正在执行；second、third、机制、规模、长输出尚未执行。其他三模型优先于重复块。

- 03:58:05–04:18:48 UTC，main Prover 第一组四方法完整完成，每组 4096 条 1024/32 请求、并发 128，均零错误。AERO 5 次实际提交、1074 对交换、0 次暂存跳过。吞吐 18.35 req/s，相对 Identity +1.71%，相对静态 +0.22%，相对动态 +13.82%。32-token 并发输出哈希一致率相对 Identity，AERO 41.28%、原生动态 40.99%、静态 41.26%；首轮 1-token 串行验收通过，但长输出完整哈希差异仍待核实，不声称输出完全不变。拟增加同负载 32-token Identity 重复与串行前后对照，保留当前全部运行。
- 04:18:48–04:40:04 UTC，BookCorpus 首块四方法完整完成，每组 4096/4096、零错误；AERO 31 次提交、8557 对交换、0 暂存跳过，动态 EPLB 13 次重排。AERO 相对 Identity -7.81%、动态 +1.96%、静态 -3.17%；32-token 完整输出对 Identity，AERO 40.58%、动态 40.33%、静态 40.43%。切换负载首组动态 EPLB 已启动。
- 04:40:04–05:01:52 UTC，换域首块全部四方法完成（每组 4096/4096、无错误）。Identity 18.72、AERO 17.13、动态 16.14、静态 17.84 req/s；AERO +6.19% 相对动态、-8.50% 相对 Identity、-3.95% 相对静态。AERO 实际提交 28 次、7461 对专家交换、0 暂存跳过，动态 EPLB 13 次重排；相对 Identity 完整输出哈希 AERO 40.04%、动态 40.75%、静态 40.31%。第一轮全部 17 次启动已通过运行验收，三个正式块都具有四方法配对。跨 32-token 输出差异仍须补充等长 repeat 和串行探针，不将三组吞吐当作已证明完全等价输出。
- first 完成后释放八卡；按四模型覆盖优先原则继续 V3。q235 的 32-token 正确性附加组与第二/三块后续执行，尚未测量。
