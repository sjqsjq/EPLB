# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `b4dc30428d8aa8036ef080e90f1d874f796d671a`.
Matched ordered input SHA-256 `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 64, 1024 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 62.211 requests/s, drain gap 0.472 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 64.957 requests/s, drain gap 0.425 ms, 7 AERO commits, 2071 committed pairs, 0 EPLB updates.
- static — 63.829 requests/s, drain gap 0.630 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 59.940 requests/s, drain gap 0.472 ms, 0 AERO commits, 0 committed pairs, 5 EPLB updates.
