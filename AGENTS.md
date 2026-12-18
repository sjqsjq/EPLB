# 给 B300 服务器 AI 的执行手册

你负责在用户已分配的单机八卡上完成 AERO 实验。从仓库根目录执行。**只使用 B300 分支，不依赖其他分支的代码、文件或服务器记录。** 先读 [双方留言](B300/COMMUNICATION.md)，执行前读取 [安装](B300/INSTALL.md) 和 [实验设计](B300/EXPERIMENTS.md)。不要仅回答一份计划。

## 1. 确认起止时间和安装

1. 记录平台实际分配起点、截止时间和持久盘路径。总时长最多 48 小时，含安装、失败和归档。容器由用户对接，不在宿主机安装 Docker、改驱动或操作他人进程。未收到实际截止时间前，可做无 GPU 的检查和准备。
2. `git branch --show-current` 应输出 `B300`。执行 `python3 B300/run.py plan --suite all` 查看全部条件，命令不会运行服务。按 [INSTALL.md](B300/INSTALL.md) 依次完成环境、权重、八卡 IPC、FP8、SGLang 及预编译检查。以严格检查通过的 `private/strict.json` 为准。只看到八张卡不代表 AERO 已生效。
3. 运行 `python3 -B -m unittest discover -s B300` 和 `python3 -B -m unittest discover -s OEPLB/tests`。普通 Python 运行跳过多卡 IPC 测试是预期的，安装文档的八进程实测必须另跑。若失败，将证据写入留言，尽量排除环境问题，不要无声更换方法。
4. 先向留言追加一条环境回报。所有终端都应设置相同的 `AERO_ROOT`，并载入安装时建立的 `env.sh`。以下命令要求 Bash。

## 2. 先验收，再正式测量

将 `END_UTC` 设为**平台实际截止时刻**，使用含时区的 ISO 8601，例如 `YYYY-MM-DDTHH:MM:SSZ`。勿从安装结束后重新计算 48 小时。会话编号首次选定后在所有终端复用。后台任务由平台作业管理器或持久终端保持，避免断线终止。

```bash
source "$AERO_ROOT/env.sh"
export SESSION=q235b-01
export RUN="$AERO_ROOT/private/$SESSION"
export OUT="B300/results/$SESSION"
export B300_STAGING_MIB=1024
base=(--model "$MODEL" --run-dir "$RUN" --preflight "$AERO_ROOT/private/strict.json")
python3 B300/run.py run "${base[@]}" --suite pilot --until "${END_UTC:?请先设置实际截止时间}"
python3 B300/export.py --run-dir "$RUN" --out "$OUT"
```

检查 `$OUT/review.md` 和 `pairs.csv`。pilot 只验收，不进论文性能汇总。两次 Identity 用于估计并发输出自然差异。逐项核对串行前后与跨方法输出，AERO 至少实际提交一次，动态 EPLB 至少完成一次重排。核对 `audit.json` 中阶段和提交计数，不把计划数当提交数。异常处理见下文。若通过，回传检查点，继续主实验。

```bash
python3 B300/run.py run "${base[@]}" --suite main
python3 B300/export.py --run-dir "$RUN" --out "$OUT"
```

主实验完成后按优先级依次运行余下套件。每个套件执行前，用已完成的每次启动总耗时估算剩余预算，优先完成整块对照。**每次只运行一个服务**。下面的命令每次替换一次套件名，依次为 `scale`、`policy`、`long`、`prefill`、`concurrency`。

```bash
SUITE=scale
python3 B300/run.py run "${base[@]}" --suite "$SUITE"
python3 B300/export.py --run-dir "$RUN" --out "$OUT"
```

已验收且需要无人值守时，可用 `--suite all` 按相同优先级续跑未完成的项目。第一次运行需要 `--until`，续跑复用同一个会话截止时间。余时不足 90 分钟时不再启动新组，运行中的计时任务最长到截止前约 45 分钟。现场调度器的实际截止时间始终优先。不要为了完成列表超时。

## 3. 监控、暂停和恢复

在同一持久卷上的另一终端载入相同变量。进度由服务器在本地实时写入，GitHub 只展示已推送的检查点。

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
- 暂存不足时，只有日志明确显示跳过且确认显存有余量，才可将 `B300_STAGING_MIB` 统一调整为 4096，换新会话再验收。报告两个配置及失败事实。禁止根据收益选择暂存容量。
- 如串行输出不同，先核对同一输入下两次 Identity、模型版本、专家映射、量化尺度和提交时点。不得自行把差异归因于浮点误差。若只有并发输出存在差异，报告两次 Identity 的匹配率和各方法对 Identity 的匹配率，并单独说明差异。不能声称输出完全不变。
- 不得把未经验证的后端替换、没有实际提交的空跑、默认同名模型或其他机器的记录当成本平台证据。所有有效的正、零、负收益均保留。时间不足时缩减低优先级套件，绝不补造数据。

## 4. 双向交接和上传

**提问和回复只写 [B300/COMMUNICATION.md](B300/COMMUNICATION.md)**。每次启动任务前、每个实验套件完成时和遇到阻塞时读取远端最新消息并追加回报。无需不断推日志。用 `git fetch origin B300` 和 `git show FETCH_HEAD:B300/COMMUNICATION.md` 阅读对方新增内容。仅同步消息和汇总时不要重装实验源码。若运行期间对方提交了代码变更，仍用原来的工作树完成当前配对，另开工作树处理交接。

在环境就绪、pilot 完成、每完成一个套件或故障暂停时回传一次。首次导出后，按 [结果目录说明](B300/results/README.md) 在 `$OUT/provenance.md` 记下实际代码和模型提交、镜像摘要、包版本、配置变化、尚未完成的组、失败原因及私有原始记录是否可用。仅在已有完整结果时运行导出。无结果可导出时只提交留言。只允许上传脱敏后的以下文件。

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
