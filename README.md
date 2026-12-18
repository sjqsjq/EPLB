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
python3 B300/run.py plan --suite all
```

**实验目标**是判断减少规划和迁移开销能否改善端到端 MoE 服务，是否随请求类型、通信规模与生成长度变化。主线是 Qwen3-235B-A22B-FP8 和 SGLang 0.5.6.post2。先过正确性检查，再测三种负载、四种方法、三轮配对。其余实验按剩余时间依次安排。总额度为 48 小时墙钟时间，八卡合计最多 384 GPU·h。

`B300/` 是本轮实验工具，`OEPLB/src/` 是本轮直接安装的 AERO 代码，`OEPLB/benchmarks/` 只保留实际使用的请求源，`OEPLB/tests/` 是对应测试。本分支不含论文正文，也不需要其他实验平台的目录。
