# AERO | B300 八卡独立实验

**服务器 AI 从 [AGENTS.md](AGENTS.md) 开始。** 本分支包含实验需要的 AERO 实现、两套请求源、静态画像、服务脚本、检查和导出工具。无需访问其他分支或原作者电脑。模型和推理环境按安装说明从官方来源获取。

| 要做的事 | 打开 |
|---|---|
| 把环境要求交给平台 | [八卡运行环境](B300/README.md) |
| 安装及检查 GPU、模型和补丁 | [INSTALL.md](B300/INSTALL.md) |
| 确认测试顺序、方法与比较条件 | [EXPERIMENTS.md](B300/EXPERIMENTS.md) |
| 运行、续跑、看实时进度和回传结果 | [AGENTS.md](AGENTS.md) |
| 两端 AI 提问、回复、报进度 | [COMMUNICATION.md](B300/COMMUNICATION.md) |
| 查收脱敏后的结果 | [B300/results/](B300/results/) |

只取本分支当前版本即可。已经在仓库中的 agent 无需再次克隆。

```bash
git clone --depth 1 --single-branch --branch B300 https://github.com/sjqsjq/EPLB.git aero-b300
cd aero-b300
python3 B300/campaign.py plan
```

**本轮仅有四款模型，先覆盖模型再补重复块。** 单机八卡分配 48 小时，含安装和归档，最多 384 GPU·h。各模型单独固定版本、验收、测量和回传。

| 模型 | ID | 入口与目标 |
|---|---|---|
| Qwen3-235B-A22B-FP8 | `q235` | [论文版 SGLang](B300/INSTALL.md)，AERO 与默认、动态和静态 EPLB 对照 |
| DeepSeek-V3 | `v3` | [V3 在线路径](B300/DEEPSEEK.md)，AERO 与默认、动态 EPLB 对照 |
| DeepSeek-V4.1-Flash | `v41flash` | [独立新版服务](B300/NEW_MODELS.md)，原生推理、EP8、混合精度迁移适配 |
| GLM-5.3 | `glm53` | [独立新版服务](B300/NEW_MODELS.md)，原生推理、EP8、稠密层和共享专家隔离 |

新模型在线迁移尚待移植和验证。只有在对应环境中实际完成迁移并通过探针，才能报告配对的 AERO 收益。未完成时可用真实路由做 [离线规划回放](B300/REPLAY.md)。原生、离线与在线结果分开归档。

`B300/` 是本轮实验工具，`OEPLB/src/` 是本轮直接安装的 AERO 代码，`OEPLB/benchmarks/` 只保留实际使用的请求源，`OEPLB/tests/` 是对应测试。本分支不含论文正文，也不需要其他实验平台的目录。
