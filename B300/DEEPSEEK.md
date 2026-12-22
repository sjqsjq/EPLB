# DeepSeek-V3 八卡验收

本分支为固定版 SGLang 0.5.6.post2 增加了 V3 路径检查。CPU 测试检查参数和模型接口，首次八卡运行仍须单独验收。使用 [实验手册](../AGENTS.md) 的安装、会话与结果上传流程，模型 ID 选 `v3`，不要复用 Qwen 的会话、布局或模型缓存目录。

- 依据 [官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)，共 61 层，编号 0–2 是稠密层。3–60 层各有 256 个路由专家，top-8，另有一个共享专家。八卡 AERO 每卡每层保留 32 个路由专家。共享专家不参加迁移。
- 对照各组的 `launch.json`，检查 TP、EP、DP 均为 8，开启 DP attention，DeepEP 为 `normal`，专家算子为 `deep_gemm`，权重为 FP8。必须有 `--disable-shared-experts-fusion` 和 `--disable-cuda-graph`。AERO 使用静态 ID 映射、无冗余专家，不能同时打开原生 EPLB。
- 在 AERO 的 `server.log` 搜索 `v3 audit passed`。程序在首个有数据的窗口核对各层的路由计数，检查迁移列表是否包含路由专家的两组权重及各自的逆缩放因子。若缺少日志，先查 Prefill 是否达到记录门槛，再查 `deepseek_v2.py` 的 `forward_deepep` 是否把真实层号传给 top-k。禁止用调用顺序推断层号，禁止只迁移 FP8 权重。
- 检查 `audit.json` 中的实际提交和串行输出。单个路由专家的 FP8 矩阵约 42 MiB，另需缩放因子及对齐空间。若日志显示暂存不足，依照实验手册核对显存并开启新会话。没有提交时不得报告迁移生效。若黑屏、卡住或报错，保留原会话和首个错误，在 [留言](COMMUNICATION.md) 写明模型版本、启动参数、层号、各卡日志位置及修复建议。
- 若迁移后串行输出不一致，可在独立排错会话设置 `AERO_VERIFY_MIGRATION_BYTES=1`。此模式在专家搬运前对每个源张量的实际字节计算摘要，提交后核对真正被算子读取的目标张量，并在各 rank 检查发布的映射与逆映射一致。只记录核验状态和计数，不上传张量摘要。开启此核验的运行有额外同步及读回开销，不能进入论文性能比较；还须独立检查串行输出及候选 token 的 logprob 差异。

## 独立源码顺序归约诊断（追加机时）

先前 V3 首层 BF16 分 rank 部分和复算能重现跨布局差异，但整网尚未通过。`patch_canonical_moe_reduce.py` 仅应用于独立旧版 SGLang overlay，默认不开启。`AERO_CANONICAL_MOE_SUM=1` 在 normal-DeepEP DeepGEMM 路径逐 top-k 位置传输未加权 BF16 专家结果。每个原位置仅一个目标 rank 有非零值，逐次真实 combine 完成后，在源 rank 按原 top-k 顺序乘门控并用 FP32 累加，最后一次 BF16 转换。此实验性算子改变归约舍入和通信开销，必须单独核对原生与同版串行输出，不能直接作为原生后端加速结果。

追加机时使用 `v3_dual_canonical.py` 新会话，直接冻结 2048 条双段 1024 Prover→1024 Book、1024/1、C128；禁止旧四段流。先实际运行原版 native Identity 探针；独立 overlay strict preflight 及 `torchrun --standalone --nproc-per-node=8 B300/test_canonical_moe_cuda.py` 证明同 handle 多次 combine 与换布局的合成数据一致性；`--mode audit` 使用同版 Identity/repeat/AERO 和真实 byte/map 检查。只有全部串行、并发输出及真实迁移核对通过，且原版与归约版串行一致，才允许 `--mode timed`。失败保留诊断和实际迁移记录，不视作有效在线性能。`--report-out` 生成脱敏汇总；其他模型另开独立环境适配。
