# Qwen3-235B-A22B-FP8 单 token 主实验

第一块为正式配对的单块预览。使用分支提交 `0fc3c850b75b02ab8f97f0f0289a4cde7578774f`，权重 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`，索引 SHA-256 `e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6`。镜像摘要和物理型号仍待核实，设备名 NVIDIA L20D，8×SM10.3、NV18。所有原始请求与日志留在本地私有盘。

- SGLang 0.5.6.post2，torch 2.9.1+cu129、sgl-kernel 0.3.19 现场 SM103a 构建（SHA-256 `a97a0d2e644eee5aba2248eb7c6f27ed7665ea5d9626be03758cd61f5291405a`），Triton 3.5.1、CUDA 12.9.86 ptxas、DeepEP 1.2.1 normal、FP8 DeepGEMM、trtllm_mha，TP=EP=DP=8，PP1，暂存 4096 MiB/卡。关闭前缀缓存和 CUDA Graph。可选的逐字节迁移排错未开启，重新执行严格预检。每个方法独立启动服务，检查 17 份服务日志，客户端计时开始后未发现带时间戳的 JIT/编译事件。
- 动态与静态 EPLB 各增加 16 个冗余专家。静态画像 `B300/profiles/logical_count_235b.json` 的 SHA-256 为 `41007ef959d75dc5b942cf7bfeda6eb0cccb1bb0badac1bf07cb6026acda1f22`，画像独立性尚未确认。复现使用 `B300/campaign.py run --step q235-prefill-1 --session q235-prefill-01` 并提供同一环境、私有根目录和分配截止时间。冻结流哈希见 summary.csv。
- 2026-12-20 09:13:29–10:05:44 UTC。pilot 五组各 2048 条，Identity 复测及其余方法对 Identity 并发匹配 100%，前后和跨方法串行各 4/4。AERO 10 次提交、2911 对交换、零暂存跳过，动态 EPLB 重排一次。pilot 的 AERO 对 Identity 吞吐为 −6.19%，仅供验收。
- 正式组 3 场景 × 4 方法，每组 8192 条，全部成功，每条 1024 输入、实际 1 输出，并发 128，单 token 不计算 TPOT。Prover、BookCorpus、换域的不同输入数分别为 1489、2047、3536。换域连续四段各 2048 条。各方法对同场景 Identity 的逐请求输出哈希匹配 8192/8192。正式组不额外插入串行探针。一致性不代表任务准确率。
- 三组 AERO 均有八个 rank 的活跃权重和尺度检查。分别采样 191/191/356 个前向，提交 3/3/11 次，894/897/3276 对实际交换，计划、下发、提交对数相同，零暂存跳过。八份 rank 提交记录与 EP0 一致计数。动态 EPLB 各重排 5 次。最差窗口的最大层填充偏斜分别为 2.48053、2.22564、2.47817，QUIET 窗口为 27/32、27/32、14/37。未复现旧 main 的长期无 QUIET 现象，保持控制策略不变。
- 保留负结果。换域 AERO 对静态吞吐 −0.064%，相对 Identity 的 P95 TTFT 增加 21.06%。累计迁移主机时间只描述开销，不能视为请求阻塞时间。尚缺第二、三块，单块不能证明统计显著性。
