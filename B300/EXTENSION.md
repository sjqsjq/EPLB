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

### Bounded IPC staging + prepared slot indices

`B300/variants/reuse_ipc_and_indices.patch` is a combined variant patch against the unmodified B300 source. Apply in a separate checkout of the B300 revision containing this patch; use a separate copy of the already validated legacy runtime overlay and copy the patched `OEPLB/src/*.py` to its `sglang/srt/managers/pb_oeplb/`, then run strict preflight. The original runtime must stay intact. With `AERO_REUSE_IPC=1`, each rank retains one bounded staging allocation and peer mappings until a later layout requires collective growth. Growth closes all imported mappings before owners free their exports, then opens the replacement. All-rank stage completion, prior CUDA readers, install synchronization, and the installation rendezvous remain. Lifetimes are bounded by the configured cap and worker lifetime; the CUDA test also exercises explicit idle collective release. Both feature flags default off. `AERO_PROFILE_MIGRATION=1` records per-rank plan, describe, acquire, enqueue, wait, installation, rendezvous, and metadata host durations and requested/reserved staging bytes.

After the C256 original four-arm group, use the isolated checkout and runtime for `AERO_PREPARE_INDICES=1 AERO_REUSE_IPC=1 AERO_VERIFY_MIGRATION_BYTES=1 torchrun --standalone --nproc-per-node=8 OEPLB/tests/test_async_swap_cuda.py`. Run the full frozen stream as a byte-check diagnostic with `qwen_extended_variant.py --variant audit --concurrency 128` before any optimized timing. Timed `off`, `indices`, `reuse` use the same patched code and profile setting, with byte verification disabled. The script requires the extension confirmation, variant strict preflight, and patch path; record one separate session for each concurrency/flag combination. Compare outputs against the accepted original Identity using its exact ordered inputs; paired timing compares same patched revision with flags off/on. Use `qwen_variant_report.py <variant-session> <new-out-dir> --reference <original-identity-session>` for phase profiles and aggregated results. Exclude byte-audit time from performance conclusions. Cache allocator CPU tests precede GPU validation; do not mark the variant valid merely because its tests pass.

### Reader-event and geometric reserve variant

`B300/variants/reader_event_and_round_cache.patch` is a second combined patch against the unmodified B300 OEPLB source. Apply only in a new isolated checkout/runtime, then run `python3 B300/patch_qwen_reader_events.py <copied-sglang-package>` and strict preflight. It keeps the original full-device barrier as default and fallback. `AERO_IPC_CACHE_ROUND=1` rounds growth up to a power of two bounded by the existing cap. `AERO_FORWARD_EVENT=1` is limited to verified eager Qwen FP8, normal DeepEP, DeepGEMM, PP1 without single/two-batch overlap. The Qwen model hook records actual expert reader layer and stream after `self.experts` returns; normal DeepEP dispatch/combine join their completion events on the current stream. An event join is permitted only when all expected MoE layers were covered on the same stream as forward start/end and the configuration guard still holds. The join explicitly waits for the stage event and existing stream-ordered old readers, synchronizes the joined event and retains the cross-rank rendezvous and destination/metadata synchronization. Any unsupported or incomplete forward, CUDA graph, or administrative commit keeps the full-device wait. Profile logs record actual wait mode and allocated capacity. CUDA test must be run with round/event flags enabled and byte verification; full Qwen audit must confirm byte and mapping agreement and event-wait usage before timed `round` vs `event` comparison from the same second patched revision. These are execution-path variants, with no planner changes.

### Frozen dual-domain supplemental controls

`qwen_dual_supplement.py` provides separate C128 or C256 sessions for static/dynamic +8/+32/+0, independently calibrated DataFore-style/MoETuner-style (reuse the earlier separate source-code profile, verify its mapping SHA and all-rank loaded mapping), Fixed-16/32/64, and raw/padded planning. Every arm reuses the exact frozen Prover/Book stream, same single-request output length and load boundary, checks actual configuration and output agreement, and keeps a distinct manifest. For raw/padded choose a new isolated worktree with `B300/variants/dual_raw_planner.patch`, copied runtime and strict preflight. The raw variant retains identical padded/raw collection and scheduling, selects actual raw counts with unit 1 for planning, and logs its active metric on each rank; padded uses original alignment. Both use the same new source revision and original AERO executor. Use `--root`, `--until`, `--confirmed`, `--control`, `--concurrency` and `--preflight` (only the separate raw/padded runtime); `--report-out` exports validated aggregate latency/KV/route/host profiles and explicitly historical comparisons against the original paired Identity/AERO/static/dynamic arms. Never use old four-stage input or overwrite a prior partial run. Use the old runtime for redundancy, independent static and fixed controls. Experimental raw/padded controls do not change the default production AERO metric.

### New long-input two-domain workload

`qwen_dual_long.py --root "$AERO_ROOT" --until "$END_UTC" --confirmed --length 2048 --prepare-only` freezes a new 8192-request 4096+4096 dual-domain stream directly from the same controlled corpus using the native tokenizer and target input length. Use 4096 for the separate longer stream. The streams are distinct from the 1024-token stream and are matched within each length. The non-prepare command runs the four methods on the same frozen ordered stream, tests actual emissions and migration, verifies one-token output agreement and preserves full reports. Per-arm report uses `--length ... --method ... --report-out <new-result-dir>`. No four-segment workload or previous pilot is executed.

C512 first static arm encountered 13 transport errors at the first BookCorpus requests after all Prover work drained. Starting at the client-fix revision, `client.measure` recreates the HTTP connection pool at the fully drained domain boundary to avoid stale keep-alive sockets. The server, expert placement, recorded load, request order and single wall-clock measurement remain continuous. Connection pool teardown/setup is included in full-stream time. Use `qwen_extended.py --concurrency 512 --session-suffix -retry-02` (or a new numbered suffix) for all four arms on the revised client; retain original partial block and failure, do not combine old and revised arms into one pair. C64 already running uses its own unchanged original checkout; future groups use one consistent client revision per group.

`AERO_PREBUILD_IPC=1` is the separate startup-prebuild control requested in LOCAL-044. It reserves exactly the configured `B300_STAGING_MIB` per rank at controller initialization, collectively exports/imports all peer mappings before any measured request. The configured cap is fixed before the workload and does not use observed routing to choose a reservation. The flags `prebuild-audit` and `prebuild` in `qwen_extended_variant.py` enable this with reuse and round behavior, event wait remains off for the matched round/prebuild comparison. Run a distinct eight-rank CUDA byte test and full Qwen `prebuild-audit` first. The logger reports every actual startup allocation and host duration. `startup.csv` contains per-rank prebuild bytes/time and service start-to-measuring interval; `profile.csv` verifies all timed plans use cached mappings, records first/subsequent acquire, and compares actual KV pool, sampled memory and tail latency separately. Startup reservation may reduce KV capacity; preserve this measured tradeoff. No changes in routing policy or serving measurement window.

After supplemental arms have been individually accepted and exported, run `python3 B300/qwen_dual_supplement_summary.py "$AERO_ROOT/private" B300/results B300/results/q235-dual-supplement-128-01` to assemble their validated full/domain/cohort metrics. It checks the actual service and ordered output evidence, reports same-revision static/dynamic matched-capacity, calibrated static, fixed cadence and raw/padded pairs, and explicitly names controls without accepted reports. Use a new output directory if the set of accepted arms changes.

### Same-source strong controls and first-wave diagnostics

LOCAL-046 specifies a direct C128 comparison of lazy geometric IPC AERO against static and dynamic zero-replica placements. Reuse the accepted `q235-prover-book-128-ipc-round` arm, whose measured source revision is `c1cf957` and whose 101 source-file hashes are recorded in its manifest. `qwen_strong_baseline.py` is driven from outside that pinned checkout so the runtime, client and complete source manifest can remain identical. Pass `--round-code <accepted-event-code>`, `--preflight <accepted-event-strict>`, `--root`, `--until`, `--confirmed`, and `--control static0` or `eplb0`. Use a new `--report-out` to export a validated completed arm. `qwen_strong_compare.py <private> B300/results <new-strong-out> <new-prefix-out>` rechecks the identical manifests, all three direct pairs, original Identity and the five prefix cuts. Earlier zero-replica controls and +16 references remain separate.

`qwen_first_wave_audit.py <completed-trial-dirs> --out <new-out>` uses existing client records and second-resolution server events. For finer host clocks, apply the existing reader-event/round patch in a separate checkout, copy the validated event runtime, and run `patch_first_wave_trace.py <isolated-code> <copied-sglang-package>`. Re-run strict preflight against that overlay, then `qwen_extended_variant.py --variant round-trace --concurrency 128` with the same approved root, patch and deadline. This adds bounded host-clock logging and a client monotonic origin. The `round-window-trace` variant further records phase intervals in the first two actual planner windows. The original host trace was measured using revision `493aa29`; phase tracing uses the subsequent independent revision `a79af18`. `qwen_host_trace_report.py <completed-trace-session> <new-out>` validates all rank clock anchors, actual stage/install/commit counts and relative timing. These instruments add logging overhead; their measured rates are diagnostic only. The main pair uses uninstrumented accepted results. No extra device synchronization is added to the tracing path.

LOCAL-047 asks for the missing default adaptive C128 arm alongside Fixed16/32/64. `qwen_adaptive_control.py` uses the same unmodified `b181c27` checkout (`--code <accepted-supplement-code>`, original strict preflight) and requires all 98 actual source hashes and base configuration to match the existing Fixed16/32/64 and calibrated static controls. Its `--report-out` and `--compare-out` export same-input comparisons; independently calibrated placements retain their verified loader overlay. Full stream throughput and mean TTFT are primary, with P90 and all measured quantiles retained. The existing source-matched controls are reused.

For complete dual-domain figures using the metrics requested in LOCAL-047, run `python3 B300/plot_dual_extension.py --kind strong <output-prefix>` for the verified same-runtime zero-replica group. After the 2048/4096 groups are both complete, `--kind scaling` plots full-stream concurrency and input-length results. Each figure prioritizes throughput and mean TTFT, with P90 as the third panel; all quantiles including P99 stay in the input CSVs. No data are inferred across missing arms.
