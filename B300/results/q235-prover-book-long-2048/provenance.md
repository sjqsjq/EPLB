# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `b181c27e858cbf3a3d9547a922010e4bf8edea12`.
Matched ordered input SHA-256 `9f8bc2ccd31a6cf31b22857ab324c4499d61dcbd77298c19c0724f4fde8698e6`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 128, 2048 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 30.877 requests/s, drain gap 3.812 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 32.835 requests/s, drain gap 4.605 ms, 14 AERO commits, 4130 committed pairs, 0 EPLB updates.
- static — 31.751 requests/s, drain gap 3.944 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 30.250 requests/s, drain gap 3.891 ms, 0 AERO commits, 0 committed pairs, 10 EPLB updates.
