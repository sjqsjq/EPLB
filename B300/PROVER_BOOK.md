# 一次明确的 Prover → BookCorpus 切换

**12 月 22 日更新。** 本轮使用[追加一天的双段运行手册](EXTENSION.md)及 LOCAL-043。旧截止与旧矩阵只供历史复核。后续禁用四段换域，使用已经冻结的 Prover → BookCorpus 双段。

## 历史记录

本轮只跑这一条请求流。原四段 switch 及结果保留。要回答三个问题。换域前需求能否稳定下来？BookCorpus 开始后，专家需求和峰值负载如何变化，第一次真实迁移何时生效？计入调整开销后，AERO 对相同流上的静态 EPLB、动态 EPLB 和 Identity 有多少收益？

## 输入固定

原始数据来自 q235-prefill-01 的正式 switch。依次取原流的第 1、3、2、4 段，每段 2048 条。域内顺序、重复次数、token ID 均保持不变。单个方法只启动一次服务，前 4096 条全部 Prover，等最后一个 Prover 响应结束再提交后 4096 条 BookCorpus。保持调度状态、参考分布和布局，禁止人为等待、重启、预热第二域。客户端共用计时器，计入排空和切换。这是一次受控的纯域切换，同原四段相比还改变了边界排空方式，不用两组的差值推导切换次数的因果影响。

用原始 JSONL 和 Qwen3-235B-A22B-FP8 tokenizer 离线独立重建，域内不同输入分别为 1489 和 2047，跨域相同输入为零。原顺序和新顺序的 workload_sha256 分别为

```
53293204bc5ffb931d9c0e550ab39200d328a466653ff927ad3ba988e113e61f
0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40
```

## 运行

只用原节点尚有效的八卡分配和旧版已验收 Qwen 环境。保持真实截止和旧会话。EP8，输入 1024，输出 1，闭环并发上限 128。每个方法只跑一个块，先 Identity 和 AERO，再静态、动态 EPLB。各方法独立启动。执行前在仓库根目录确认无并发任务，先在交流文件里报告已读、会话可用性和半小时同步状态。

```bash
set -euo pipefail
source "$AERO_ROOT/env.sh"
export B300_STAGING_MIB=4096
unset AERO_VERIFY_MIGRATION_BYTES
s=q235-prover-book-01
args=(--root "$AERO_ROOT" --until "$END_UTC" --session "$s")
python3 B300/qwen_prover_book.py "${args[@]}" --prepare-only
python3 B300/qwen_prover_book.py "${args[@]}" --through aero
python3 B300/qwen_prover_book_report.py "$AERO_ROOT/private/$s" "B300/results/$s-pair"
# 核查前两组后继续。只跑未完成的方法。
python3 B300/qwen_prover_book.py "${args[@]}" --through eplb
python3 B300/qwen_prover_book_report.py "$AERO_ROOT/private/$s" "B300/results/$s"
```

进度看私有目录的 status.json 和 progress.jsonl。实时按方法回传检查结果，完成前两组马上提交 pair 目录。使用相同会话继续，保留旧目录和异常记录。试验中不要切换源码版本。首个错误先回传，禁止跳过输入、正确性和后端核查。会话、原数据或分配不可用时报告阻塞，勿启动替代任务。

## 验收

- 新流摘要一致，两个域各 4096 次成功，BookCorpus 首次提交时 Prover 在途数为零。任一跨方法输出不一致则保留诊断结果查因。输出一致仅指单 token 一致。
- 每个结果目录只发布 summary.csv、pairs.csv、segments.csv、windows.csv、events.csv 和 provenance.md。不得上传请求、token、日志或私有路径。保留所有方向的结果。
- 用整流时间报告主要吞吐。两段分别报告吞吐和 P95，另看切换后首 256 条与其余 3840 条。域内这两组可能并发，耗时不能相加。切换事件和内部检查窗可能错位，只在时钟校验通过时按 events.csv 发送数范围定位。不要把跨界的统计窗口标成纯 BookCorpus。
- 检查换域前后需求变化得分、改善空间、状态、实际提交及偏斜。明确区分发出计划与迁移完成。没有触发 RECOVER 也照实记录。完成即停，等待用户确认。
