# 交给 A800 服务器 Agent 的任务

请在当前仓库的 new-A800 分支上实测 AERO 在单机 8×A800 80 GB 的 vLLM 服务效果。先阅读 OEPLB/vllm_a800/README.md。[已完成的算子微基准](../../docs/a800/grouped_gemm.md)已归档，这次要跑真实模型服务。

1. 核对 git branch --show-current、git rev-parse HEAD 和工作区状态。保留用户未提交文件。找到上次基准使用的 vLLM 0.33.0 环境与本地非量化 Qwen3-30B-A3B 完整权重。在确认分配给本任务的八卡空闲后运行，不停止别人的进程，不改系统安装，不下载或替换模型。无法定位环境或检查点时先报告缺项。
2. 在仓库根目录设置 MODEL 为真实本地模型路径。选一个全新的 OUT 目录，执行以下命令。无需另外启动 vLLM 或 torchrun。

   ```bash
   OUT="$HOME/aero-a800/$(date +%Y%m%d-%H%M%S)"
   bash OEPLB/vllm_a800/first_run.sh "$MODEL" "$OUT" pilot
   ```
3. 先确认 AERO_IPC_SMOKE_PASS 和 AERO_SERVICE_SMOKE_PASS。先验收八卡权重传输、有效布局提交、探针输出及请求完整性，再解读性能。任一失败都保留现场，报告第一条实际报错和日志路径。不要绕过校验、暗调参数或用模拟数据。若确需兼容修改，列出原因和改动，在新输出目录重新跑完整对照。不要直接更改已安装 vLLM。
4. pilot 自动对比 Identity、vLLM 原生 EPLB（每层 16 冗余专家）、AERO（0 冗余）。正式阶段先测 Prover，再测 Prover 和 BookCorpus 每 512 条交替，分别用 256 入 / 1 出和 256 入 / 32 出。每组每方法 2048 请求、并发 128。保持脚本的配置与数据顺序不变。一次 pilot 先看趋势，未要求时不用追加 38 次启动的 full。
5. 返回分支提交号、硬件拓扑、软件版本、模型、实际 Triton 块高和结果目录。按负载和长度分别列出各方法的请求吞吐、输出吞吐、完整耗时、平均和 P95 TTFT/TPOT、AERO 相对两种基线的增益。另列实际采样、搜索、计划交换对数、实际提交次数、已提交交换对数、暂存跳过和各状态窗口数。明确标记零提交、所有负收益、探针或并发输出差异。不要把分支中的预设值当作测量结果。
6. 在本机保留原始输出。回复时附上 prefill.md、mixed.md 和相应 summary.json、comparison.json、measured_events.json 的路径。如失败，提供 env.json、ipc.log、server.log 或请求错误日志的关键片段。不要上传模型、密钥、原始请求或未经授权的测试结果。
