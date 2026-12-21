# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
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
- static — 63.889 requests/s, drain gap 0.636 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 59.623 requests/s, drain gap 1.293 ms, 0 AERO commits, 0 committed pairs, 5 EPLB updates.

## 服务器执行与完整配对

2026-12-21 10:06:17–10:23:47 UTC，代码固定 B300 65384d050909387036985ae83fe0ff571e58c078，模型权重 39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35，软件、硬件/镜像限制沿用 [原正式单 token 会话](../q235-prefill-01/provenance.md)。四方法各独立启动一次，原 pilot、严格环境、模型和输入摘要均校验通过。两个域各 4096 条，域内 1489/2047 个独特输入，跨域重复零。每条输入 1024、输出 1、C128。第一段全部完成后立即提交第二段，服务、调度器和布局不重置。所有方法全部 8192 请求成功，六个成对输出比对各 8192/8192 匹配，跨界在途均为零。先前 pair 的 16 份主要原始文件复验摘要一致、未重复启动。原数据、逐请求和服务日志仅私有保存。

原静态画像 41007ef959d75dc5b942cf7bfeda6eb0badac1bf07cb6026acda1f22 源自 d65507d OEPLB/repro/counts235b.json 的相同 94×128 逻辑计数，八 rank 真实 init_by_eplb。该历史出处无法证明与测试集独立，未使用本轮 Book 重拟合。静态和动态 EPLB 保留每层原 16 个冗余专家，动态每 100 步重排，记录缓冲 32。八个 rank 均核实 5 次真实 EPLB 重排。

| 方法 | 整流 req/s | P95 TTFT ms | Prover req/s | Book req/s | 排空间隙 ms |
|---|---:|---:|---:|---:|---:|
| Identity | 61.812 | 2086.56 | 61.842 | 61.783 | 0.675 |
| AERO | 64.831 | 2397.53 | 64.640 | 65.025 | 0.661 |
| 静态 EPLB | 63.889 | 2079.36 | 65.767 | 62.117 | 0.636 |
| 动态 EPLB | 59.623 | 3057.14 | 58.780 | 60.492 | 1.293 |

单次整流 AERO 相对 Identity/静态/动态 EPLB 的吞吐变化 +4.8849%/+1.4742%/+8.7354%，P95 延迟变化 +14.9033%/+15.3012%/−21.5762%。AERO 251 个采样前向，34 个窗口（TRACK 8、QUIET 22、RECOVER 4）、7 搜索、2309 候选检查、八 rank 7 次实际提交 2063 对、零暂存跳过、EP0 主机累计 2468.4ms。

## 单次切换观察

时钟对齐验证通过。Prover 3 次实际提交共 890 对，Book 4 次共 1173 对。第 16 窗仍 QUIET，累计发送 3986–4050。第 17 窗需求变化 d=0.065312，QUIET→RECOVER，首个真实提交所在秒累计发送 4241–4289，即 Book 第 145–193 条。第 18 窗 d=0.750513，规划前最差层峰均比 2.3795，第二次提交 Book 已发送 289–337 条。最后提交在第 20 窗，Book 已发送 545–609 条。第 21 窗回到 TRACK，第 24 窗在累计发送 5521–5585（Book 1425–1489）范围回 QUIET，此后未提交。只在事件秒级区间解释，不假定窗口内每个采样完全处在同域。前后两次均四样本且评价端点确定同域，Prover/Book 各 9 对，d 最大 0.000402/0.005672。固定的第 257 条起的 cohort 包含后续实际提交和恢复过程。

| 方法 | Book 开始至第 257 条发送 (s) | 第 257 条发送至 Book 末次完成 (s) | Book 首 256 P95 (ms) | Book 余 3840 P95 (ms) |
|---|---:|---:|---:|---:|
| Identity | 2.480718 | 63.815644 | 2419.31 | 2087.51 |
| AERO | 2.660881 | 60.330299 | 2732.45 | 2227.05 |
| 静态 EPLB | 2.503270 | 63.436750 | 2444.35 | 2075.40 |
| 动态 EPLB | 2.915903 | 64.795670 | 2871.67 | 3084.72 |

墙钟按同一计时器中第 257 条 Book 发送时刻切分，两个区间长度相加等于各自 Book 段完整 span。首 256 和余 3840 请求自身 cohort 的 span 会重叠，不得相加。取第 24 个评价事件累计发送上界 5585，再从全流第 5586 条开始截取相同输入后缀（Book 第 1490 条开始，2607 条），同口径计算该 cohort 首次发送至末次完成的速率及 P95，Identity/AERO/静态/动态分别 59.584/64.978/59.976/59.215 req/s，P95 2087.78/1920.00/2074.87/3062.36 ms。此为按 AERO 返回 QUIET 时间事后选取的共同后缀描述性统计，仍可能与先前在途请求交叠。

原四段方案与本次单次换域还存在边界排空方式差异，不作跨方案切换次数的因果解释。完整配对只有一个块，不推断统计显著性。执行入口 [PROVER_BOOK.md](../../PROVER_BOOK.md)，源快照固定，输出全部脱敏。
