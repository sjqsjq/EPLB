# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (3/4) — identity, aero, static. One run per method.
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

服务器阶段快照，2026-12-21 10:06:17–10:19:06 UTC。已有 [Identity/AERO pair](../q235-prover-book-01-pair/provenance.md) 保持不变，16 份 launch/before/server/requests/summary/audit/done/client 核心文件摘要逐项匹配。静态 EPLB 10:15:38–10:19:06 UTC 一次独立加载，沿用原画像摘要 41007ef959d75dc5b942cf7bfeda6eb0badac1bf07cb6026acda1f22，历史出处已追溯至 d65507d 的 OEPLB/repro/counts235b.json；不能确认画像独立性。8 rank 均有 init_by_eplb 初始分配证据，增加原有 16 个冗余专家，零动态更新和在线 AERO 迁移。完整 8192 条单 token 匹配，跨界排空间隙 0.636ms。整流吞吐 63.889 req/s、P95 2079.36ms，两段 65.767/62.117 req/s，Book 首 256/其余 P95 2444.35/2075.40ms。AERO/静态整流吞吐 +1.474%（单块）。保持相同会话和源快照，下一组执行动态 EPLB。
