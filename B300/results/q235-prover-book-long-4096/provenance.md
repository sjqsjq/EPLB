# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `b181c27e858cbf3a3d9547a922010e4bf8edea12`.
Matched ordered input SHA-256 `92dec41224365aeca7898cf87eaae6b8b6ccd943ccca6c1dc0e58935ce6ac78f`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 128, 4096 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 15.181 requests/s, drain gap 2.830 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 16.358 requests/s, drain gap 2.934 ms, 11 AERO commits, 3253 committed pairs, 0 EPLB updates.
- static — 15.597 requests/s, drain gap 3.554 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 15.013 requests/s, drain gap 3.349 ms, 0 AERO commits, 0 committed pairs, 20 EPLB updates.
