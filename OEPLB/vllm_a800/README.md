# 八卡 A800 上的 AERO 服务实验

这套实验用本地 Qwen3-30B-A3B 权重在 vLLM 中真实推理。先验证跨卡迁移，再比较整条请求流的耗时。[Grouped GEMM 微基准](../../docs/a800/grouped_gemm.md)可以解释算子现象，不能代替这里的测量。

[查看 1,024 输入、1 输出的八卡单次实验汇总](results/2026-12-18-prefill-1024/README.md)，包含 Prover 和 BookCorpus-medium 的吞吐、TTFT、调度与迁移记录。

[自适应调度与 Fixed-16 的六组单次结果](results/2026-12-18-adaptive-vs-fixed/README.md)覆盖 Prover、BookCorpus 和每 2,048 条请求切换一次的负载。

## 先跑一轮

进入上次使用的 vLLM 环境，在仓库根目录执行。把 MODEL 换成本机已有的完整 Hugging Face 模型目录。OUT 必须是新目录。脚本不会安装软件、下载模型、改写 vLLM 安装目录或终止其他服务。

```bash
git branch --show-current
git rev-parse HEAD
MODEL=/models/Qwen3-30B-A3B
OUT="$HOME/aero-a800/$(date +%Y%m%d-%H%M%S)"
bash OEPLB/vllm_a800/first_run.sh "$MODEL" "$OUT" pilot
```

| 模式 | 执行顺序 | 独立服务启动数 |
|---|---|---:|
| smoke（默认） | 预检、八卡 IPC、Identity 与 AERO、验证迁移生效 | 2 |
| pilot | smoke 通过后，依次测 Prefill 为主和混合生成，每种负载各一轮 | 14 |
| full | smoke 通过后，两个实验各三轮，轮换方法顺序 | 38 |

第一次建议用 pilot。只想尽快确认权重能否正确迁移，先用 smoke。每个阶段都会先检查环境和 IPC。每个方法重新启动独立服务，启动时间不计入吞吐。切换到已拉取的 `new-A800` 后即可运行。也可以把 [AGENT.md](AGENT.md) 交给服务器上的 AI。

## 环境与模型

- 单机 8 张空闲 A800 80 GB，禁用 MIG。八卡间支持 CUDA peer access，NCCL 用于 GPU 集合通信，Gloo 交换 IPC 元数据。按作业已分配的 GPU 运行，不改写 CUDA_VISIBLE_DEVICES。仅监听 127.0.0.1:18765。
- 沿用上次微基准环境 `gpustack/runner:cuda13.0-vllm0.33.0`。参考版本为 Python 3.12.3、PyTorch 2.14.0+cu130、Triton 3.8.0。适配器要求 vLLM 0.33.0（可带本地构建后缀），预检还会核对源码接口、驱动、GPU 拓扑及依赖。需要 transformers、aiohttp、numpy 和 nvidia-smi。
- 选用与上次微基准同形状的 Qwen3-30B-A3B 非量化检查点。48 层、每层 128 个路由专家、top-8、hidden size 2048、MoE intermediate size 768。上次只使用模型形状，本次需要完整权重和 tokenizer。
- 所有方法统一使用 V1 runner、mp、TP=8、EP=8、DP=1、PP=1、BF16、Triton MoE。注意 TP 和 EP 使用同一组八卡。无跨节点、无投机解码。统一 eager、关闭前缀缓存和异步调度，以便逐次观测动态路由。结果只适用于这套配置。
- 初始布局 linear，最大序列长度 2048、批次上限 4096 tokens、最多 128 个并发序列、显存利用率 0.80，随机种子 42。客户端闭环发送，temperature=0，ignore_eos=true，按请求固定生成长度，流式返回 token ID。

## 比较方法

| 方法 | 每层物理专家数 | 每卡每层 | 布局更新 |
|---|---:|---:|---|
| Identity | 128 | 16 | 默认布局，不启用 EPLB |
| vLLM EPLB | 144 | 18 | 16 个冗余专家，原生策略和迁移器，统计窗口 16，重排间隔 64 |
| AERO | 128 | 16 | 仅借用 vLLM 的专家映射与计数接口，AERO 负责采样、决策和 IPC 迁移 |

EPLB 和 AERO 都开启 vLLM 的 EPLB 映射支持。两者都跳过启动用的虚拟计算和 8 次探针前向。EPLB 正式阶段调用上游策略，`use_async=false`，默认 `pynccl`。vLLM 0.33.0 从重排周期的 3/4 处开始，因此第一次评估预计在第 16 次正式前向，之后每 64 次。原生评估次数不等于实际映射改变次数。AERO 不调用该原生重排策略，权重传输由独立 CUDA stream 执行。两者的冗余显存和迁移实现不同，比较反映整套方案的服务表现。

## 实验顺序与数据

| 阶段 | 方法 | 每次请求数 | 输入 / 输出 tokens | 并发 | 目的 |
|---|---|---:|---:|---:|---|
| smoke | Identity、AERO | 512 | 256 / 8 | 64 | 用 Prover 检查迁移和探针输出 |
| prefill | 三种 | 2048 | 256 / 1 | 128 | 观察 Prefill 为主时的吞吐和 TTFT |
| mixed | 三种 | 2048 | 256 / 32 | 128 | 检查生成阶段是否抵消收益，同时报告 TPOT |

每个正式阶段先跑单一类型（2048 条 Prover），再跑类型切换（Prover → BookCorpus → Prover → BookCorpus，每段 512 条）。按发送顺序切换，段间不等在途请求排空。两组数据各自保留文件顺序。切换负载同时改变内容构成，不能把它与单域的差值全部归因于切换。比较方法时只在同一负载、同一轮内配对。

- Prover 来自 `NEW_PAPER/experiments/gb200_ep4_repro/datasets/prover256.jsonl`。
- BookCorpus 来自 `OEPLB/benchmarks/bookcorpus_grid/short_short.jsonl`。
- 使用本地 tokenizer 将输入固定为 256 tokens。对内置聊天提示保留模板，正文过长则截断，过短则循环补足。每条请求保留原长度、调整方式及输入哈希。这里测定长服务，不能用于判断模型准确率。
- 每个服务在计时前、后分别执行同样的 4 条串行探针，每条生成 2 个 token。计时覆盖第一条正式请求发出到最后一个流完成，包括统计、搜索、传输及其等待。按完成请求数或实际输出 token 总数除以完整时间。TPOT 用首、末 token 到达时间差除以输出长度减一。仅生成一个 token 或首包合并多个 token 时，不报告整轮 TPOT。

## 机制与核验

1. 在选定的真实前向中按请求裁出 Prefill 行，至少 32 个 Prefill tokens 才采样。TP8/DP1 各卡可见同一批路由，八卡各取自己负责的 16 个物理槽位，在评估边界汇总。每层原始计数之和必须等于该次采样的 Prefill tokens × 8。
2. 逐层读取实际 Triton `BLOCK_SIZE_M`，按每个专家、每次前向向上对齐后再汇总。不能把上次微基准手动固定的 128 当成服务配置。混合批次里这是 Prefill 工作量的估计，不等于整个混合批次实际执行的行数。窗口内块高变化时用各次块高的最大公约数作为离散步长。
3. 复用 `OEPLB/src/paper_scheduler.py` 和 `paper_planner.py`。TRACK 全采样、每 16 次前向评估；QUIET 每四次取一次、每 16 次评估、跳过搜索；RECOVER 全采样、每 8 次评估。每次只采集符合 Prefill 条件的前向。需求变化阈值为 0.01/0.05，归一化改善空间阈值为 0.05/8 和 0.10/8。一次搜索最多 300 步，至少 8 对交换才尝试迁移。沿用分支参数，尚未经本机调优。
4. 用物理槽位排列合并重复交换，通过 CUDA IPC 向目标卡的暂存区复制 BF16 权重，每卡暂存上限 1024 MiB。下一次前向仍读取原权重，结束后等待复制和旧权重读取完成，再安装权重并更新 vLLM 映射。提交检查逆映射及八卡一致性。实际是否隐藏了传输延迟要由服务实测判断。
5. `AERO_IPC_SMOKE_PASS` 覆盖 28 对 GPU 的双向传输、三卡循环、原位地址、逆置换、未提交丢弃、容量上限和不一致计划拒绝。`AERO_SERVICE_SMOKE_PASS` 还要求实测阶段至少一次有效提交，所有正式请求完成且前后串行探针与 Identity 逐 token 一致。并发输出另做哈希比较，差异需排查，即使探针通过也要报告。

## 结果与排查

- 直接读 OUT 下的 `smoke.md`、`prefill.md`、`mixed.md`。各阶段根目录的 `summary.json` 给出逐轮相对吞吐变化的算术平均。增益为 100 × (AERO 吞吐 / 同轮基线吞吐 − 1)。一次 pilot 只用于观察趋势。
- `<阶段>/single-01/comparison.json` 和 `<阶段>/switch-01/comparison.json` 保留逐方法指标。方法目录下看 `commands.json`、`server.log`、`measure/requests.jsonl`、`measured_events.json`。环境与 GPU 证据在 `env.json`、`ipc.log`。各 worker 文件为 `aero/events/rank0.jsonl` 到 `rank7.jsonl`。同一次决策只统计一次。
- `planned` 表示规划的交换对数，`commits` 是计时期间实际启用新布局的次数，`committed_swaps` 是已生效计划包含的交换对数，重复交换可能合并。只完成暂存或在计时结束后的探针中才提交的计划不计为在测提交。零提交、负收益、并发输出差异都要保留。
- 若失败，先查对应阶段的日志。若 `staging_skips` 非零检查暂存上限，若无搜索检查 `sampled`、`headroom`、`eligible_layers`。若 vLLM 接口不符、P2P 不通、原生基线未评估、串行探针不一致或八卡状态分歧，先排查原因。不要用缺失方法或模拟结果填表。

## 单独运行与复核

以下命令相互独立，均在仓库根目录执行。plan 不需要 GPU 或模型文件。运行其他阶段前使用已有的 MODEL 路径，并选取全新的输出位置。

```bash
python3 OEPLB/vllm_a800/run.py plan --model "$MODEL"
python3 OEPLB/vllm_a800/run.py smoke --model "$MODEL" --out "$OUT/check"
python3 OEPLB/vllm_a800/run.py prefill --model "$MODEL" --out "$OUT/pf" --workload both --blocks 3
python3 OEPLB/vllm_a800/run.py mixed --model "$MODEL" --out "$OUT/gen" --workload both --blocks 3
python3 OEPLB/vllm_a800/report.py "$OUT/pf"
```

可用 `--workload single` 或 `--workload switch` 只跑一组。端口冲突时单独用 `--port`。仅在诊断原生通信故障时另开目录显式使用 `--communicator torch_gloo`，不要与 pynccl 的数据混算。已验证的上游接口版本见 [vLLM Worker](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/worker/gpu_worker.py)、[EPLB 状态与映射](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/eplb/eplb_state.py)和 [Triton MoE](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py)。接口核对和 CPU 测试不能替代八卡实测。
