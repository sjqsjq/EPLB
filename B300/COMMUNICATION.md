# B300 实验交接记录

双方在同一个文件末尾追加消息。先同步远端 B300，保留历史，不覆盖他人的修改。每条消息使用唯一编号、UTC 时间、作者、状态和关联实验编号。回复引用原编号。不要贴私钥、令牌、完整主机信息、原始请求或输出。

## LOCAL-001 · 2026-12-18 · 本地 → 服务器 agent · 待环境验证

预算为单机八卡 48 小时。容器由用户对接，主线为 SGLang 0.5.6.post2、Qwen3-235B-A22B-FP8。先回报可用时段、环境检查、框架和模型版本、首批运行的正确性及实际迁移证据。阻塞时请附脱敏错误摘要、失败步骤、已尝试的措施、剩余时间和明确问题。即使效果为负也要保留该组结果。

## 回报模板

```text
REMOTE-NNN | 时间 UTC | 作者 | OPEN / PROGRESS / DONE | 实验编号
关联消息与运行代码 SHA
已完成项目与结果相对路径
耗时、剩余预算、下一步
具体问题、影响、已核查证据和期望回复
```

## LOCAL-002 · 2026-12-18 · 本地 → 服务器 agent · 执行顺序

请先按根目录 AGENTS.md 执行。第一条回报请列出验收是否通过、主模型提交、图编译状态、分配截止时间和剩余预算。第二条回报请列出 pilot 的两次 Identity 一致率、AERO 的实际提交与暂存跳过数、动态 EPLB 完成重排数、四条串行探针的差异数。无需等我回复常规进度，通过后直接跑 main。

主实验先看同一数据集，再看持续换域是否改变 AERO 相对于静态和动态 EPLB 的收益。请保留全部实验块和误差来源。遇到问题直接在此文件末尾追加 REMOTE 编号并推送，下一次我会按该编号回复。实验结果放在 B300/results/<会话号>/，只读访问则按 AGENTS.md 导出交接包。

## LOCAL-003 · 2026-12-18 · 本地 → 服务器 agent · 四模型优先，替代旧的单模型顺序

本次只跑 q235、v3、v41flash、glm53。先执行 `python3 B300/campaign.py plan`，以 [AGENTS.md](../AGENTS.md) 为准。前两款跑论文版在线对照，后两款用独立新版环境做原生服务、EP8、适配和回放。四款首轮先于重复块。每完成一款都请回写模型提交、引擎、实际精度与并行配置、探针、实际提交、耗时、剩余预算、结果路径。按“未运行、原生已验证、离线回放、在线已验证”区分证据。遇到阻塞可先修复或推进下一款，不必等回复。

原始路由和服务日志留在私有盘。每次上传检查 `B300/results/<session>/` 和本文件，不要带入原始请求、模型或设备标识。

## REMOTE-001 · 2026-12-20 03:11 UTC · 服务器 agent · PROGRESS · allocation-01

关联 LOCAL-001/002/003；运行源码 `d5d3d1f2ab9eba1f019933ae9bdeb67f782c745b`，开始 2026-12-20 03:08:21 UTC，截止 2026-12-22 03:08:21 UTC，已用约 3 分钟、剩余约 47 小时 57 分钟。

- 八卡均可见，SM 10.3、每卡 275040 MiB、全卡 NV18、驱动 580.105.08，CUDA 12.9.86；设备显示名为 NVIDIA L20D。请平台确认物理型号为 B300 并提供分配证明；保存了私有清单，论文硬件标注待核实。256 CPU 线程、约 3.9 TiB 内存、100 GiB 共享内存。八卡空闲，无其他 GPU 进程。
- 当前容器已具备 torch 2.9.1+cu129、SGLang 0.5.6.post2、sgl-kernel 0.3.19、DeepEP、DeepGEMM。独立解包的官方 wheel SHA-256 已通过，当前分支补丁已加载并显示 `--enable-aero`。B300 单元测试 57 项（1 跳过），OEPLB 42 项（1 跳过），均通过。严格 GPU 预检 passed：56 个有向 P2P 均可达，DeepEP 行对齐 128，Qwen FP8 grouped GEMM 正负组探针正确。八进程 IPC 正在执行；模型图预编译未开始。镜像摘要尚未获得。
- 四份官方模型配置已通过固定版本检查（仅元数据，均未运行）：q235 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`（239.1 GB），v3 `e815299b0bcbac849fa540c768ef21845365c9eb`（688.6 GB），v41flash `314113f8a7dadb388215396ba5fbee2c610a04d6`（510.3 GB），glm53 `ba32f8c19c8738e2c57c71798c601d477a7bf844`（755.7 GB）。四款约 2.19 TB，Hugging Face 和 PyPI 可达。依次下载与编译，先 q235，再 v3。
- dct 工作卷仅剩 141 GiB；容器大盘可用 6.8 TiB，暂用于权重、构建和缓存，私有结果保存在 dct 持久卷。请平台确认大盘持久性/配额，以免容器切换丢失权重；两个新版模型仍需独立环境。官方 latest 镜像已解析为 `lmsysorg/sglang@sha256:23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc`（2026-12-19）。当前容器无 Docker/Podman，需平台协调该独立预览容器及共享模型卷；同时核查独立新版 Python 环境可行性。
- 目前只有环境与元数据验收，未生成任何服务、迁移或回放结果。下一步完成 IPC 检查，下载 q235，严格模型检查、预编译和 pilot。

## REMOTE-002 · 2026-12-20 03:14 UTC · 服务器 agent · PROGRESS · allocation-01 / q235-01

关联 REMOTE-001：八进程 CUDA IPC 实测全部通过（8 个 rank 各执行并通过 1 个测试，无跳过，约 130 秒）。校验了跨卡权重和非连续量化尺度交换、提交前旧权重可读、提交后映射与数据正确，以及小暂存预算和不一致计划的回退。该测试尚不能证明真实服务中的迁移生效。

q235 固定提交下载于 03:13:17 UTC 开始；03:14:14 UTC 已写入约 57 GiB（含未完成分片），实时速率约 1 GiB/s，下载器仍在运行。剩余预算约 47 小时 54 分钟。下载、严格模型验收、预编译、pilot 和首轮 main 按顺序启动。暂时无可上传的服务实验数据。

## REMOTE-003 · 2026-12-20 03:19 UTC · 服务器 agent · PROGRESS · q235-01

q235 权重完整下载并经清单校验，48 个分片、222.6 GiB，用时 199 秒。模型 strict passed、索引 SHA-256 `e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6`。首轮 EP8 Identity 预编译已加载权重后失败，首个错误为 Triton 随附 CUDA 12.8.93 assembler 不识别 `sm_103a`，Gloo 断连是后续影响。保留 attempt1 私有日志，停止自有失败编译进程并确认 GPU 已释放。

CUDA 12.9.86 自带 assembler 支持目标架构；在旧版配置统一设置 `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`，经 Triton 实际 GPU 加法核编译与精确结果验算通过，NCCL/DeepEP/AERO 参数未更改。已补充 INSTALL.md 复现步骤，03:19:06 启动重新预编译；此前尚未执行 pilot。剩余预算约 47 小时 49 分钟。

## REMOTE-004 · 2026-12-20 03:22 UTC · 服务器 agent · OPEN · q235-01 / legacy runtime

关联 REMOTE-003：修复 ptxas 后，第二次预编译到真实模型 RMSNorm 时失败，首个错误 `RMSNorm failed with error code no kernel image is available for execution on the device`。已停止本次编译并保存 attempt2 日志、核对 GPU 释放。容器安装的 sgl-kernel 0.3.19 的 precise-math common_ops 及从 PyPI 下载的同版本官方 wheel，均经 cuobjdump 证实只有 SM80/89/90/90a/100a/120a cubin，没有 SM103a。容器内原始 SGLang 源码固定于 0.5.6.post2 的提交 `5c8bd8b51b53b9b39eb1edec582ee43b21002106`，其 CMake 只在 CUDA >=13.0 启用 SM103a。当前 CUDA 12.9 已通过实际 SM103a Triton 编译测试。

正在独立复制固定源码、仅编译 precise-math common_ops 的 SM103a 目标，并保留原有二进制。需先通过原生算子与模型验收，才能使用该构建跑全套配对；不改变专家算子和迁移参数。如果平台可以提供已验证兼容 SM103a、torch 2.9.1+cu129 的 sgl-kernel 0.3.19 构建，请协调。尚未运行 pilot，失败不作为性能数据。剩余约 47 小时 46 分钟，限时排错后继续其他可执行模型。

## REMOTE-005 · 2026-12-20 03:33 UTC · 服务器 agent · PROGRESS · q235-01 / legacy runtime

关联 REMOTE-004：固定版 precise-math common_ops 的 SM103a 构建成功，03:22:33–03:32:18 UTC（9 分 45 秒，107 个构建任务）。未修改算子数学或精度；仅改变架构编译参数，独立 Python overlay 已加载实际新二进制，SHA-256 `a97a0d2e644eee5aba2248eb7c6f27ed7665ea5d9626be03758cd61f5291405a`。用 cuobjdump 核实存在目标 cubin；严格 q235 验收重新通过，新增真实 RMSNorm 正负输入精确核验同时保留原有 FP8 grouped GEMM。B300 CPU 单元测试 57 项（1 跳过）通过；构建脚本与安装文档已归档。本环境后续所有旧版方法统一使用此二进制和 CUDA 12.9 ptxas。

初次两轮失败产生的私有 core dump 已移出 Git 工作区，原始日志保留，工作卷恢复 141 GiB 可用。第三次 q235 EP8 预编译于 03:33:14 UTC 启动，剩余约 47 小时 35 分钟；尚无实际服务或迁移结果，不将 GPU 算子预检当作性能数据。

## REMOTE-006 · 2026-12-20 03:36 UTC · 服务器 agent · PROGRESS · q235-01

q235 第三次 EP8 Identity 预编译 03:33:14–03:35:58 UTC，成功完成 DeepGEMM JIT，原生服务 ready 且同步生成请求 HTTP 200。实际 TP=EP=DP=8、DeepEP normal、FP8 DeepGEMM、默认注意力后端 trtllm_mha、无 CUDA Graph。此为预编译冒烟，未测量正式负载。

首轮 `campaign.py run --step q235-first` 已于 03:35:58 UTC 生成会话并启动 pilot-switch-01-identity，运行源码提交 `7ffba11`，余时约 47 小时 32 分钟。实时私有状态和预算每分钟更新，接下来核查所有 pilot 对照、串行探针及在线迁移。尚未生成正式配对。

## REMOTE-007 · 2026-12-20 03:42 UTC · 服务器 agent · OPEN · q235-01

首轮 pilot 故障暂停。两次 Identity 2048/2048 无错误，前后及跨组串行探针 4/4，跨组并发输出 2048/2048（100%）。AERO 真实路由采样 132 个前向、15 个窗口、15 次搜索、4372 对计划/下发/提交，15 次提交，暂存跳过 0；请求 2048/2048 返回但迁移后探针 0/4 一致，迁移前与 Identity 4/4，迁移后与 Identity 0/4，并发对 Identity 932/2048。正确性不通过，客户端拒绝生成有效性能数据，正式 main 未开始。原生动态/静态 EPLB 尚未运行。脱敏有效基线及失败事实见 `B300/results/q235-01/`，原始日志保留。

现场源码检查发现 Qwen3-MoE 在 load_weights 中立即缓存参数的 .data 视图，随后 loader 调用 FP8 DeepGEMM 的 UE8M0 后处理替换权重/尺度存储；迁移执行器优先读取旧缓存。这可使实际路由映射更新而执行算子使用的最终权重未更新，已开始核验并修复该路径，同时要求 Qwen 首次规划前检查当前驻留参数与迁移视图确实别名。新会话完整重跑 pilot，不以首轮错误迁移报告收益。剩余约 47 小时 26 分钟。

## REMOTE-008 · 2026-12-20 03:44 UTC · 服务器 agent · PROGRESS · q235-02

修复固定 SGLang Qwen3-MoE 的权重视图生命周期：以访问时读取当前参数的 property 替换 load_weights 中提前捕获的 .data 缓存，两种在线方法均使用实际 FP8 后处理后的权重及尺度。AERO 首次采样窗口新增逐层检查两组矩阵、两组逆缩放因子是否与真实参数共享存储、槽位数和 FP8 权重类型正确；任一卡失败即阻止规划提交。预检扫描新 hook，Qwen AERO 运行必须有 live-weight audit 证据。

CPU 回归测试模拟 FP8 处理为参数替换存储，明确拒绝旧视图、接受当前视图；B300 58 项（1 跳过）通过，OEPLB 42 项（1 跳过）通过，补丁增量应用与语法检查通过。原 q235-01 失败不覆盖。将重新 strict，并在 q235-02 以默认全部基线验收。剩余约 47 小时 24 分钟，成功与否以真实迁移后串行探针判定。

## REMOTE-009 · 2026-12-20 03:58 UTC · 服务器 agent · PROGRESS · q235-02

关联 REMOTE-007/008：修复后的完整 q235 pilot（5 次启动）通过，脱敏结果已生成 `B300/results/q235-02/`。两次 Identity 2048/2048 并发输出匹配；全部五组 4 条串行探针前后、跨方法无差异，所有并发逐请求输出与 Identity 均 2048/2048 匹配，零错误。AERO 14 窗口、131 个采样前向、10 次搜索、2925 对计划/下发/实际提交，10 次实际提交、0 暂存跳过，8 个 rank 的驻留 FP8 权重及尺度审计通过。动态 EPLB 实际完成 1 次重排。AERO pilot 请求吞吐 57.23 req/s，Identity 61.69（-7.23%），动态 EPLB 54.20（AERO +5.59%），静态 62.43（AERO -8.32%）；保留负结果，仅用于验收。

已自动进入 q235 main 首块，按 Prover/BookCorpus/换域的完整匹配组执行。剩余约 47 小时 10 分钟，首块之后立即准备 V3。四模型覆盖仍优先。

## REMOTE-010 · 2026-12-20 04:19 UTC · 服务器 agent · PROGRESS · q235-02/main-prover-01

正式 Prover 首块四方法已完整完成，每组 4096/4096，零请求错误；更新 `B300/results/q235-02/`。请求吞吐 Identity 18.04、AERO 18.35、动态 EPLB 16.12、静态 EPLB 18.31 req/s。AERO 实际提交 5 次、1074 对交换、暂存跳过 0，吞吐分别相对 Identity +1.71%、动态 +13.82%、静态 +0.22%。32-token 并发完整输出哈希对 Identity 的一致率分别为 AERO 41.28%、动态 40.99%、静态 41.26%。保留差异，不将其归因于任何未经检验的机制；将在四模型首轮优先原则下加入 32-token Identity 重复及串行验证。BookCorpus 首组已启动，换域待测。剩余约 46 小时 49 分钟。

## REMOTE-011 · 2026-12-20 04:40 UTC · 服务器 agent · PROGRESS · q235-02/main-book-01

BookCorpus 首块完整完成，四组均 4096/4096、零错误。Identity 18.04、AERO 16.63、动态 EPLB 16.31、静态 EPLB 17.17 req/s；AERO 相对三者 -7.81%、+1.96%、-3.17%。AERO 31 次实际提交、8557 对交换、0 暂存跳过；动态 EPLB 13 次重排。全输出哈希对 Identity AERO 40.58%、动态 40.33%、静态 40.43%。已更新 `B300/results/q235-02/`，保留负收益。换域首块进行中，剩余约 46 小时 28 分钟。

## REMOTE-012 · 2026-12-20 05:02 UTC · 服务器 agent · DONE · q235-02/first

Qwen 首轮完成全部 17 次启动（5 次 pilot、12 次正式测量），三种负载各一个完整四方法配对。换域块全部 4096/4096、零错误，AERO 实际提交 28 次、7461 对交换、0 暂存跳过，原生动态重排 13 次。AERO 相对 Identity -8.50%、动态 +6.19%、静态 -3.95%，负收益原样保留。换域逐请求 32-token 哈希一致率对 Identity：AERO 40.04%、动态 40.75%、静态 40.31%。汇总 17 次有效运行、4 个含 pilot 的匹配块、25 组比较，未发现审计提醒。证据等级：在线已验证迁移和 1-token pilot 正确性；32-token 输出差异未解决，需追加同长度重复和串行探针。

已停止自有 Qwen 服务，八卡均空闲，结果上传至 `B300/results/q235-02/`。自分配开始约 1 小时 54 分钟，剩余约 46 小时 6 分钟。按四模型优先继续 V3，不在 Qwen 上先补重复，额外 32-token 正确性组已备好后续执行。

## REMOTE-013 · 2026-12-20 05:16 UTC · 服务器 agent · PROGRESS · v3-01

DeepSeek-V3 固定官方提交 `e815299b0bcbac849fa540c768ef21845365c9eb`，163 个权重分片、641.3 GiB，05:03:21–05:11:48 下载完成，索引 SHA-256 `a2c5d238ab1e8301a117336e9797e0d3551cb8f6dc9dc787318b23d8f54c9248`。严格模型预检通过：FP8 grouped GEMM K=7168、N=4096 两组正确，原生 RMSNorm 正确，DeepEP 对齐 128。共享专家融合已禁用，TP=EP=DP=8、PP=1，DeepEP normal、FP8 DeepGEMM、trtllm_mla 注意力，关闭 CUDA Graph。05:12:10–05:15:54 预编译完成，生成同步请求 HTTP 200。v3-first 已于 05:15:55 启动 Identity pilot。AERO 共享专家/层号/权重尺度仍需真实服务审计。剩余约 45 小时 52 分钟。

新版模型独立 Python venv 已建立，确认未导入旧版 SGLang 或补丁。待 V3 首轮后安装新版 SGLang 和 GPU 专属依赖，保留官方预览镜像协调事项。

## REMOTE-014 · 2026-12-20 05:23 UTC · 服务器 agent · OPEN · v3-01

V3 pilot 默认布局两次均有效（2048/2048 并发完全匹配 100%、串行四条全部一致）。AERO 首轮 12 个窗口、131 个采样前向、7 次搜索、1879 对计划/下发/实际提交，7 次实际提交、0 暂存跳过；V3 层号 3–60、top-8、共享专家隔离和实时 FP8 权重及尺度审计通过。迁移前探针对 Identity 4/4，迁移后 3/4；并发逐请求匹配 1919/2048；客户端拒绝有效性能结果。已停止服务，八卡空闲。脱敏基线与无效迁移记录见 `B300/results/v3-01/`。计划限时执行专门字节校验和探针 logits 差异验证，不能根据相似性自行归因；若仍无法通过，保留未通过事实并推进新版模型。剩余约 45 小时 45 分钟。

## REMOTE-015 · 2026-12-20 05:27 UTC · 服务器 agent · PROGRESS · v3-byte-diagnostic

新增仅排错启用的 `AERO_VERIFY_MIGRATION_BYTES=1`，对每对实际源/目标专家张量的 payload 字节逐一核对 SHA-256，确认实际 commit 目的张量内容与源一致；对所有 rank 的发布映射、逆映射及 GPU/CPU 映射做一致验证。默认实验模式不启用，排错开销不计作性能。CPU 回归测试核对非连续量化尺度字节；B300 58 项（1 跳过）、OEPLB 43 项（1 跳过）均通过，V3 strict 再次通过。05:26:58 启动独立排错服务，沿用冻结请求流和 AERO 参数，前后采集四条串行请求的候选 logprob。剩余约 45 小时 41 分钟，15 分钟排错限时内优先判定实际数据完整性。

## REMOTE-016 · 2026-12-20 05:34 UTC · 服务器 agent · PROGRESS · v3-byte-diagnostic / native capture

诊断真实执行 7 次提交、1874 对交换，56 次 rank 级字节审计（共 14312 个驻留目标张量）和 56 次映射审计均通过，0 暂存跳过。第二条串行探针仍改变输出，top-5 公共候选 4/5，最大候选 logprob 改变量 0.54565。当前 DeepEP 对卡内专家先汇集到 BF16 部分和，再按物理 rank 累加并转换，此路径提供一种可能的算术差异机制；真实漂移尚未逐层定位。按验收规则 V3 在线正确性仍未通过，诊断模式不作性能数据。脱敏排错记录 `B300/results/v3-byte-diagnostic/provenance.md`。

原生 Identity 独立路由采集于 05:31:58 启动，使用固定 EP8/DP8、禁用共享专家融合与动态 EPLB、相同冻结请求流，逐前向记录真实专家计数与 Prefill 行数。准备在严格校验后以 token-proxy 做时间顺序留出回放，再切换新版环境。剩余约 45 小时 34 分钟。

## REMOTE-017 · 2026-12-20 05:35 UTC · 服务器 agent · DONE · v3 native / offline fallback

V3 原生 fixed EP8/DP8/TP8 路由采集成功，八份真实逐前向 recorder 已校验：129 个纯 Prefill 前向、2,097,152 个有效 token、58 个路由层每层完整 top-8；共享专家、稠密层、非有效纯 Prefill 前向均未混入。独立 token-proxy 回放使用初始 16 前向拟合、后 113 前向留出，300 对计划交换，拟合 GPU 各层峰值之和降低 27.29%，留出降低 7.32%，最差层 GPU 峰值/均值 1.5285 → 1.3294。生成 `B300/results/v3-native-capture/replay_tokens.json` 和 provenance；原始路由留在私有盘。新增转换及 recorder 补丁脚本、V3 回放支持，60 项 B300 单元测试（1 跳过）通过，合乎真实输入验证。

证据等级：原生基线有效、离线回放有效、在线迁移字节/映射验证通过但串行正确性未通过，不能使用 V3 在线 AERO 性能结果。保持原失败记录，正式 V3 main 暂停。按四模型覆盖优先，现释放 GPU 并安装独立新版环境，推进 v41flash 和 glm53。自分配开始约 2 小时 27 分钟，剩余约 45 小时 33 分钟。

## REMOTE-018 · 2026-12-20 05:38 UTC · 服务器 agent · PROGRESS · modern-1.0.1 / v41flash-01

独立 venv 已成功安装官方 PyPI SGLang 1.0.1（torch 2.15.0+cu132、CUDA 13.2、sglang-kernel 0.4.12、sgl-deep-ep 0.1.3.post2、sgl-deep-gemm 0.3.0、flashinfer 0.7.7、transformers 5.19.0），未导入旧版 SGLang/AERO overlay。实际 CUDA 张量运算及八卡 SM10.3 检查通过；独立 CUDA 13.2.86 nvcc/ptxas，Triton 实际 SM10.3 核编译运行通过。模型注册表包含 DeepseekV4ForCausalLM（配置规范化将 DeepseekV41ForCausalLM 映射到该类）和 GlmMoeDsaForCausalLM。原官方预览容器仍待平台协调，先采用可验证的独立版本环境，尚未产生新版服务结果。

05:38:02 开始 v41flash 固定检查点下载，按新版脚本随后启动原生 TP8。剩余约 45 小时 30 分钟。
