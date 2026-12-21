# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (2/4) — identity, aero. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `65384d050909387036985ae83fe0ff571e58c078`.
Matched ordered input SHA-256 `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 128, 1024 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 61.812 requests/s, drain gap 0.675 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 64.831 requests/s, drain gap 0.661 ms, 7 AERO commits, 2063 committed pairs, 0 EPLB updates.

## 服务器执行与验证

2026-12-21 10:06:17–10:14:26 UTC，基于固定 B300 65384d050909387036985ae83fe0ff571e58c078。沿用 [q235-prefill-01](../q235-prefill-01/provenance.md) 的模型提交、旧版软件环境、硬件限制及已验收 pilot。模型索引、原始环境和静态画像 SHA-256 41007ef959d75dc5b942cf7bfeda6eb0badac1bf07cb6026acda1f22 全部核对。Identity 与 AERO 独立一次模型加载；切换时单服务、不重置布局或调度器、不人为等待，8192/8192 匹配，实际每条 1024/1。两个段各 4096，跨界在途零，Identity/AERO 排空间隙 0.675/0.661 ms。

AERO 整流 64.831 req/s，较 Identity +4.8849%，P95 2397.53/2086.56 ms，延迟增加 14.9033%。Prover 64.640/61.842 req/s，BookCorpus 65.025/61.783 req/s。AERO 34 个窗口（TRACK 8、QUIET 22、RECOVER 4），251 个采样前向，7 次搜索、2309 次检查、八 rank 下发与实际提交 7 次 2063 对，暂存零跳过。EP0 累计暂存和提交主机时间 2468.4ms。

客户端时间、HTTP 时间与 EP0 秒级日志通过时钟对齐。Prover 三次提交 890 对。BookCorpus 首个需求变化超过 0.05 的第 17 窗（0.06531，由 QUIET 转 RECOVER）以及首个实际提交所在秒，累计发送范围 4241–4289，即 Book 145–193 条。第 18 窗变化 0.75051，布局迁移前最差填充峰均比 2.3795；第二次提交累计发送 4385–4433，即 Book 289–337 条。Book 四次提交 1173 对，末次在第 20 窗累计发送 4641–4705（Book 545–609 条），第 21 窗回到 TRACK，第 24 窗进入 QUIET，此后无提交。第 257 条 Book 起的固定分组仍包含迁移，不视为稳态。第 17 窗可能跨实际前向边界，仅按事件日志的秒级发送区间解释。比较连续两次均 4 个有效采样且日志端点确定处于同域的评价，Prover/Book 各 9 对，变化最大 0.000402/0.005672；端点归属不能保证每个采样都不跨域。

| 方法 | Book 首次发送至第 257 条发送 (s) | 第 257 条发送至 Book 末次完成 (s) | 首 256 条 P95 (ms) | 其余 3840 条 P95 (ms) |
|---|---:|---:|---:|---:|
| Identity | 2.480718 | 63.815644 | 2419.31 | 2087.51 |
| AERO | 2.660881 | 60.330299 | 2732.45 | 2227.05 |

上述两段墙钟切分按第 257 条发出时刻计算，和完整 Book 段 span 一致。逐请求 cohort 的耗时仍可能重叠，保留 segments.csv 的完整界限。此处为前两组已验收快照，同一会话继续静态及动态。
