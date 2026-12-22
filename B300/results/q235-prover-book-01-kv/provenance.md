# 单次排空换域的 KV 池与服务压力复核

2026-12-22，响应 LOCAL-040，仅 CPU 读取 `q235-prover-book-01` 原四臂的私有 `server.log` 与已验收客户端事件。原实验 C128、每臂 8192 条、1024 输入/1 输出 token。先执行 `export.read_run`、`qwen_prover_book_report.verify_service` 和 `timings`，复验结束标记、服务证据及端到端时间轴。

`summary.csv` 每方法一行，`windows.csv` 每 EP rank 一行。`qwen_prover_book_capacity.py` 解析每 rank 权重加载阶段日志、KV 分配、调度器上限及与计时区间重叠的秒级 prefill 日志。所有八 rank 的 KV 分配均与调度器 `max_total_num_tokens` 一致。客户端在途峰值使用请求开始及结束事件扫描，均值用在途时间面积除以整流时长。

| 方法 | 每 rank KV token 池（日志） | rank 0 K/V 各 GB（日志） | rank 0 权重加载 mem usage GB（日志） | 客户端峰值/平均在途 |
|---|---:|---:|---:|---:|
| Identity | 990336 | 88.78 | 34.88 | 128 / 126.197 |
| AERO | 990336 | 88.78 | 34.87 | 128 / 126.288 |
| 静态 EPLB +16 | 970944 | 87.05 | 38.35 | 128 / 126.239 |
| 动态 EPLB +16 | 970944 | 87.05 | 38.35 | 128 / 126.367 |

两个 +16 布局的日志 KV 池每 rank 减少 19392 token（1.9582%）。各方法每 rank 日志中 `#running-req` 的最大观测值为 511，`#queue-req` 最大观测值为 14，`token usage` 最大观测值均显示为 0.00。后者为日志有限精度值，不能恢复实际瞬时占用率。各 rank 的日志最大值可能在不同时刻出现，客户端 C128 的请求计数与调度器内部计数口径不同。未取得 GPU 利用率、精确 KV 高水位、按量化张量累计的实际参数字节或 AERO 实际 staging 峰值。AERO 的 4096 MiB 为配置上限，实际峰值字段留空。权重加载阶段 GB 保留日志口径，不能等同于参数实际字节。此次测量仅覆盖 C128、+16 与无冗余的既有运行，C256/C512/C64、+0/+8/+32 新对照及满载拐点均无新增结果。

复现命令 `python3 B300/qwen_prover_book_capacity.py <private-session> <new-output-dir>`。只发布聚合结果，原始请求、服务日志与事件时间轴继续留节点私有会话。
