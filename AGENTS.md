# 给 B300 服务器 AI 的任务

**12 月 24 日续用，LOCAL-095。** 先读 [最新双向通信及执行补充](B300/COMMUNICATION.md)。用户已确认至少 48 小时新机时，本轮保守截止为北京时间 12 月 26 日 11:08:21，以实际更早的平台截止为准。立即确认分配、实际进程和任务队列，恢复单一 15 分钟定时同步。双原生入口为 `bash B300/local095_block.sh native`，先设置真实 END_UTC。避免重复启动。一个实验块结束后接续其余已授权队列，不依赖 Git 回信。以最新 LOCAL 为准。

**历史记录，12 月 23 日（LOCAL-079）**。先读 `B300/COMMUNICATION.md` 最新 LOCAL 和末尾追加。只结束已经达标的 V3 Prover 单次调整调优，继续 DeepSeek-V3 其余基线与端到端。在现有单机分配期间，保持唯一队列和独立半小时进度回传。每项结束立即自动接续，至少预排两项。某个配置达标或故障、Git 同步等待、无新消息都不能让其余项目停掉。保留原单例双锁和授权截止。启动立即回传实际 PID 和结果路径。历史排程只作参考。

**12 月 22 日更新。** 本轮使用[追加一天的双段运行手册](B300/EXTENSION.md)及 LOCAL-043。旧截止与旧矩阵只供历史复核。后续禁用四段换域，使用已经冻结的 Prover → BookCorpus 双段。

## 历史记录

本轮唯一 GPU 任务为 [Prover → BookCorpus 双段复核](B300/PROVER_BOOK.md)。先读双方留言 LOCAL-030 和执行补充。旧矩阵暂停，避免重复启动。

只用当前 B300 分支，在仓库根目录用 Bash 执行。读 [双方留言](B300/COMMUNICATION.md) 最后一条、[实验矩阵](B300/EXPERIMENTS.md)、[旧版安装](B300/INSTALL.md) 和[新版部署](B300/NEW_MODELS.md)。立即做可执行工作。无需等待每一步批准。

## 1. 确认分配和模型

1. 记录单机八卡的真实起止时间。总预算 48 小时，含安装和归档。设置持久盘 `AERO_ROOT` 和含时区的实际截止时间 `END_UTC`，所有环境复用，不重新计时。没有截止时间时先做无 GPU 准备。容器由平台对接，不改宿主机、不操作其他任务。
2. 执行下面的检查。依照 INSTALL.md 第 1–4 步准备环境，再按 campaign 输出的四条 inspect 命令固定模型提交和容量。检查下载带宽和配额，计时期间不并发下载或编译。不因一款无法下载而中止其他模型。
3. 第一条留言报告四模型的准备状态、两套环境、截止时间和剩余时长。每次只运行一个 GPU 服务。遇到错误可直接修复并在本分支提交，写明首个错误、修复、测试及影响范围。单个阻塞先排查 15 分钟，再切换可跑的模型，保留失败记录。禁止为了跑通关闭迁移或跳过正确性验收。

```bash
test "$(git branch --show-current)" = B300
python3 B300/campaign.py plan
python3 B300/models.py list
python3 -B -m unittest discover -s B300
python3 -B -m unittest discover -s OEPLB/tests
```

## 2. 第一轮覆盖四款模型

依次准备 q235 和 v3，各自完成 INSTALL.md 第 5–6 步的 fetch、strict 和预编译后执行下列命令。先设 `id=q235`，轮到 V3 时改用 `id=v3`，另看 [V3 验收清单](B300/DEEPSEEK.md)。默认目录以模型名隔离。

```bash
source "$AERO_ROOT/env.sh"
export SESSION="${id:?请先准备当前模型}-01"
export RUN="$AERO_ROOT/private/$SESSION" OUT="B300/results/$SESSION"
python3 B300/campaign.py run --step "$id-first" --root "$AERO_ROOT" --until "${END_UTC:?需要实际截止时间}"
```

first 先验收 pilot，核对两次 Identity、跨方法串行探针、AERO 实际提交和动态 EPLB 重排，再测主实验第一块。检查 review.md、pairs.csv 和暂存跳过数。若仅静态 EPLB 不适配，可另开会话加 `--baselines dynamic`。若动态也不兼容，另开会话用 `--baselines identity` 保留 Identity、重复基线和 AERO 验收。必须记录原因，不能按效果删基线。

接着为 **v41flash 和 glm53** 分别执行 [NEW_MODELS.md](B300/NEW_MODELS.md)。隔离新版环境，保留原生服务指标，验证 EP8，优先适配 AERO。若暂时不能安全迁移，按 [REPLAY.md](B300/REPLAY.md) 收集真实路由和时间顺序留出结果。不能用原生或回放结果宣称在线收益。每款都在留言中注明实际达到的阶段。

四款首轮之后回到旧环境，按 `campaign.py plan` 逐步补 second、third，再选做机制、规模与长输出。每个步骤自动跳过已完成项，换过会话时续跑必须传入相同 `--session` 和 `--baselines`。状态码 75 表示暂停。估算下一整块耗时，预留最后 2 小时收尾，脚本在余时不足 90 分钟时停止新启动。不要用单模型 `run.py --suite all` 占满首轮预算。

## 3. 监控、暂停和恢复

**每 30 分钟双向同步。** 服务器每 30 分钟读取最新 LOCAL 留言，并把当前实验、进度、预计结束时间和结果路径推回 B300/COMMUNICATION.md。没有变化也发简短心跳。每组完成、关键故障或换组时立即同步，不等下一周期。只用一个定时器，延续原分配截止和脱敏规则。

以下监控器和自动续跑适用于 q235、v3。新版服务直接看同目录 status.json、progress.jsonl、server.log，重试使用新会话。进度由服务器在本地实时写入，GitHub 只展示已推送的检查点。

```bash
python3 B300/monitor.py --run-dir "$RUN"
cat "$RUN/status.json"
tail -n 20 -f "$RUN/progress.jsonl"
# 使用 status.json 中的 trial 名替换下方示例
tail -n 50 -f "$RUN/runs/pilot-switch-01-aero/server.log"
```

每次启动目录含 `launch.json`、`server.log`、`before.json`、`client.log`、`requests.jsonl`、`summary.json` 和 `audit.json`。仅 `done.json` 表明本次完整通过。不要为未完成的运行手动创建该文件。计时不含加载、服务启动预热和串行探针。服务事件覆盖至客户端结束，pilot 可能包括探针。

- 需要在本轮测量后暂停时，执行 `touch "$RUN/STOP"`。恢复时只移除该标记，再执行原命令。重复运行会跳过已完成项，未完成目录自动另存。重连后先看进度及本人的服务进程，防止重复启动。
- 异常先读当前目录日志。遇到加载错误、没有路由、提交计数异常或正确性疑问，保存问题和失败条件。避免无限重试。改变配置或软件必须另开会话，沿用最初的截止时间。
- 暂存不足时，只有日志明确显示跳过且确认显存有余量，才可将 `B300_STAGING_MIB` 从 4096 统一调高，换新会话再验收。报告两个配置及失败事实。禁止根据收益选择暂存容量。
- 如串行输出不同，先核对同一输入下两次 Identity、模型版本、专家映射、量化尺度和提交时点。不得自行把差异归因于浮点误差。若只有并发输出存在差异，报告两次 Identity 的匹配率和各方法对 Identity 的匹配率，并单独说明差异。不能声称输出完全不变。
- 不得把未经验证的后端替换、没有实际提交的空跑、默认同名模型或其他机器的记录当成本平台证据。所有有效的正、零、负收益均保留。时间不足时缩减低优先级套件，绝不补造数据。

## 4. 双向交接和上传

**提问和回复只写 [B300/COMMUNICATION.md](B300/COMMUNICATION.md)**。每次启动任务前、每个实验套件完成时和遇到阻塞时读取远端最新消息并追加回报。无需不断推日志。用 `git fetch origin B300` 和 `git show FETCH_HEAD:B300/COMMUNICATION.md` 阅读对方新增内容。仅同步消息和汇总时不要重装实验源码。若运行期间对方提交了代码变更，仍用原来的工作树完成当前配对，另开工作树处理交接。

在环境就绪、pilot 完成、每完成一个套件或故障暂停时回传一次。首次导出后，按 [结果目录说明](B300/results/README.md) 在 `$OUT/provenance.md` 记下实际代码和模型提交、镜像摘要、包版本、配置变化、尚未完成的组、失败原因及私有原始记录是否可用。仅在已有完整结果时运行导出。无结果可导出时只提交留言。以下导出命令适用于 q235、v3。新版原生结果由 modern.py 导出，只提交 summary.csv、provenance.md 和留言。回放另存脱敏 replay.json。仅提交实际生成的文件。

```bash
python3 B300/export.py --run-dir "$RUN" --out "$OUT"
git add -- B300/COMMUNICATION.md "$OUT/summary.csv" "$OUT/pairs.csv" "$OUT/windows.csv" "$OUT/review.md" "$OUT/provenance.md"
git diff --cached --stat
git diff --cached --check
# 逐项审查暂存区，不含原始文本、设备标识、令牌、请求 ID 或日志后执行
git commit -m "B300: report $SESSION checkpoint"
git pull --rebase origin B300
git push origin HEAD:refs/heads/B300
```

同一文件冲突时保留双方记录，按消息编号合并，不要强推。若远端只有只读权限，执行下面的命令，交给用户转发，明确告知 GitHub 尚未更新。

```bash
tar -czf "$AERO_ROOT/private/$SESSION-review.tar.gz" B300/COMMUNICATION.md "$OUT/summary.csv" "$OUT/pairs.csv" "$OUT/windows.csv" "$OUT/review.md" "$OUT/provenance.md"
```

不要用个人访问令牌拼接 URL。收尾确认已停止自己的服务、保存私有记录并释放分配，不做空占显存。
