# AERO · MoE 推理中的在线专家重平衡

AERO 根据 Prefill 路由估计各张 GPU 承担的专家计算负载，在限定的搜索预算内规划专家交换，并按负载变化调整采样和规划频率。**当前为 B300 实验分支**，主线使用 SGLang 0.5.6.post2。八卡 A800 的历史实验和数据仍单独保留。

## 从这里开始

**单机八卡 B300** → [运行环境与任务入口](B300/README.md) · [实验交接与问题记录](B300/COMMUNICATION.md)

| 目标 | 入口 |
|---|---|
| 在八卡 A800 上运行 vLLM 服务对比 | [配置、预检和启动说明](OEPLB/vllm_a800/README.md) · [服务器任务说明](OEPLB/vllm_a800/AGENT.md) |
| 查看 A800 的 Prover 和 BookCorpus-medium 测量 | [1,024 输入、1 输出的单次结果与 CSV](OEPLB/vllm_a800/results/2026-12-18-prefill-1024/README.md) |
| 对比 A800 的自适应调度与固定 16 步调度 | [三种负载的单次结果与核查范围](OEPLB/vllm_a800/results/2026-12-18-adaptive-vs-fixed/README.md) |
| 核对 A800 上的 Triton Grouped GEMM 时间与 padding | [微基准、拟合方法和 1,528 条逐卡记录](docs/a800/grouped_gemm.md) |
| 在 SGLang 中使用 AERO | [部署与设计说明](OEPLB/README.md) · [H20](OEPLB/quickstart_h20/ENVIRONMENT.md) · [A100](OEPLB/quickstart_a100/ENVIRONMENT.md) |
| 查找历史实验和来源 | [论文实验索引](NEW_PAPER/EXPERIMENT_TRACE_INDEX.md) · [GB200 复现](NEW_PAPER/experiments/gb200_ep4_repro/RESULTS.md) · [早期报告](docs/archive/) |
| 使用不同输入和输出长度的测试数据 | [基准数据和恢复方法](OEPLB/benchmarks/README.md) |

## 核心实现

| 模块 | 代码 |
|---|---|
| 路由记录与负载汇总 | [vLLM](OEPLB/vllm_a800/runtime.py) · [按前向对齐和聚合](OEPLB/vllm_a800/policy.py) · [SGLang](OEPLB/src/padding_work.py) |
| 选择目标层与交换专家 | [paper_planner.py](OEPLB/src/paper_planner.py) |
| TRACK、QUIET 和 RECOVER 状态切换 | [paper_scheduler.py](OEPLB/src/paper_scheduler.py) |
| 专家权重迁移与布局切换 | [async_swapper.py](OEPLB/src/async_swapper.py) |
| 引擎接入 | [vLLM Worker](OEPLB/vllm_a800/worker.py) · [SGLang 控制逻辑](OEPLB/src/controller.py) · [配套 SGLang 源码](benchmark/sglang_src/) |

## 快速检查

从仓库根目录执行以下命令。前两条运行本地测试，第三条只打印服务实验计划。真实八卡服务需要本地模型权重和相应的 CUDA 环境。

```bash
python3 -B -m unittest discover -s OEPLB/tests
python3 -B -m unittest discover -s OEPLB/vllm_a800
python3 -B OEPLB/vllm_a800/run.py plan --model /models/Qwen3-30B-A3B
```

早期 PB-OEPLB、当前 AERO 与原生 EPLB 的配置和测量范围不同。引用实验结果时请以相应记录中的模型、框架、输入输出长度及重复次数为准。
