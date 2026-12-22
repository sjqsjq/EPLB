# 单次排空换域的 256 请求分组长尾复核

2026-12-22，响应 LOCAL-042。仅 CPU 读取已验收的 `q235-prover-book-01` 四方法私有日志。`qwen_prover_book_cohorts.py` 复用 `qwen_prover_book_tail.summarize`，内部已核对模型/部署、逐条输入顺序、8192 条输出一致性、服务迁移审计、两域零跨界在途、原均值/P95；再将重算的 12 行均值及 P50/P90/P95/P99 逐项与已发布 tail 表比较。四方法依各域发送顺序固定划分 16 组 × 256，互不重叠，共 128 行，每方法 8192 条，超过整流及域 P99 的计数与整流/域原始统计一致。未启动新实验。

`summary.csv` 的 `cohort` 为域内 1–16，first/last_request 为整流一基闭区间。`median_ttft_ms` 为普通中位数（中间两项均值），同时保留与此前定义一致的 nearest-rank P50；P99 取升序第 254 项。超限采用严格大于，静态 EPLB 阈值使用对应域的 4096 条 P99，比例分母为 256。`count_above_method_domain_p99` 与 `max_ttft_ms` 用于展示域内最慢请求的分布。

## AERO 长尾集中度

| 域 | 首组 median/P99/max (ms) | 域 P99 以上请求 | 整流 P99 以上请求 | 域内超过静态同域 P99 |
|---|---:|---:|---:|---:|
| Prover | 3459.80 / 5957.92 / 5960.64 | 首组 40/40 | 首组 81/81 | 135/4096（3.296%），首组 128/256 |
| BookCorpus | 2398.64 / 2742.05 / 2751.86 | 首组 40/40 | 0 | 388/4096（9.473%），首组 159/256 |

AERO 的整流 P99 4985.38ms、Prover P99 5479.50ms、BookCorpus P99 2719.00ms。两个域所有严格超过各自域 P99 的请求都集中在首 256 组；整流 P99 的 81 条超限全部在 Prover 首组，第二域也有自身长尾。其他方法首组数据亦完整保留：Prover 首组 P99 Identity/静态/动态为 3136.56/2971.38/3079.99ms，BookCorpus 为 2436.25/2458.86/2886.71ms。

## 秒级迁移区间与主机耗时

`events.csv` 从 EP0 逐次 issue/commit 记录恢复七次实际提交的 `stage+commit host time`，重新生成原 `events.csv` 并逐项比对，累计 2468.4ms 与原整日志审计吻合（Prover 951.6ms，BookCorpus 1516.8ms）。每条时间已保留。每次 issue/commit 的时间戳均落入计时区间，未观察到计时前的提交；总和来自全服务日志的 EP0 已提交事务记录，预热路由是否影响首窗仍未知。时间是主机阶段和提交累计耗时，不代表 GPU 空闲、网络时间、阻塞时间或用户请求因果延迟。

- Prover 首次 issue 秒内整流累计已发送 178–194 条，commit 秒内 194–258 条，覆盖首组末段和下一组边界。后两次 issue/commit 的累计计数都在首组之后。
- BookCorpus 首次 issue 与 commit 秒内整流累计均为 4241–4289，即域内 145–193，落在该域首组。后续三次 issue/commit 位于该域第 2、2、3 组附近。
- 这些是服务日志秒级时间与累计发送数的对照。首组包含已启动但尚未完成的请求，发送 cohort 与事务重叠不足以定位具体请求受迁移影响的时长。初次 Prefill 以及迁移之前的长尾均需保留，现有记录不能建立因果关系。

复现 `python3 B300/qwen_prover_book_cohorts.py <private-session> B300/results/q235-prover-book-01 B300/results/q235-prover-book-01-tail <new-output-dir>`。仅发布聚合数据，原始日志、逐请求哈希和请求内容留节点。
