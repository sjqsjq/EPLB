# 新增 24 小时的双段实验

本轮以 LOCAL-043 和后续实际授权为准。用户已向本地会话说明追加一整天。原截止顺延至 2026-12-23 03:08:21 UTC（北京时间 12 月 23 日 11:08:21），若平台更早则取更早。使用已分配的独占节点，保留旧会话。请在收到远端会话要求的授权确认后立即回复当前任务和下一次唤醒，检查半小时调度和原停止任务的截止。不要在旧环境脚本覆盖结束时间后直接启动。

## 立即开跑

在原 Qwen 严格验收环境、仓库根目录执行。先确认 GPU 空闲、旧进程已退出、平台授权仍有效，且没有另一份等价的队列。禁止再次使用四段 switch，禁止重跑旧 pilot。下列脚本只读取旧 pilot 验收信息和已冻结双段文件，不调用旧请求流。

```bash
export END_UTC=2026-12-23T03:08:21Z
: "${AERO_ROOT:?load the existing private root first}"
python3 -B B300/qwen_extended.py --root "$AERO_ROOT" --until "$END_UTC" --confirmed --concurrency 256 512 64
```

若平台更早，执行前替换上面的时间。脚本在单实例锁内按并发依次测试 Identity、AERO、静态 EPLB +16、动态 EPLB +16。首臂报 starting 和 measuring，核实真实服务进程后立即回复。支持先用 `--prepare-only` 做 CPU 输入核验或 `--through identity --concurrency 256` 单独执行首臂。故障保留现场并转下一档，停止时在当前会话放 STOP。原始结果和源码锁保持不变，跑测期间用独立工作树同步留言。已完成臂会重新核验并跳过。报告目录已有内容不可覆盖。

每个并发对应 `$AERO_ROOT/private/q235-prover-book-<并发>`。监测 status.json、progress.jsonl、各臂的 done.json。每臂后立即推送脱敏进度，整组完成后同步 report/ 和下面的摘要，禁止上传私有原始数据。每个报告目录须为新目录。

```bash
C=256  # 其余两组用 512、64
D="$AERO_ROOT/private/q235-prover-book-$C"
python3 -B B300/qwen_prover_book_tail.py "$D" "$D/report" "$D/tail" --concurrency "$C"
python3 -B B300/qwen_prover_book_capacity.py "$D" "$D/kv" --concurrency "$C"
python3 -B B300/qwen_prover_book_cohorts.py "$D" "$D/report" "$D/tail" "$D/cohorts" --concurrency "$C"
```

## 同输入优化对照

独立工作树应用 `git apply B300/variants/prepare_indices.patch`，重装隔离 SGLang overlay 并重新 strict preflight，使用独立清单和输出目录。禁止在正在跑的环境内覆盖源码。设置 `AERO_PREPARE_INDICES=1` 开启提前准备索引；使用同版补丁且设为 0 做关闭对照。保留两侧完全相同的输入、并发和调度。先运行 CPU 测试和以下 CUDA 验收，短程服务也开启逐字节核验，确认实际迁移和全八卡映射、量化尺度、计数后，正式计时关闭字节核验。不要把 CPU 测试结果当成加速证据。

```bash
AERO_PREPARE_INDICES=1 AERO_VERIFY_MIGRATION_BYTES=1 torchrun --standalone --nproc-per-node=8 OEPLB/tests/test_async_swap_cuda.py
```

优先比较双段 C256、C128。记录开启和关闭时的运行标识、真实提交、布局序列、主机准备与提交时间、显存、全程及分域吞吐和 TTFT 分位数。若布局或批次变化，单列为端到端结果。按域给出前 768 条及其余请求的诊断，主结果含全部请求。保持旧读者安全、跨卡一致性、FP8 权重与尺度同步。若无收益或校验失败，保留全部对照并转到下一项。后备和停止规则见 LOCAL-043。
