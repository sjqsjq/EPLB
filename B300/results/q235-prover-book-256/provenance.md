# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `b4dc30428d8aa8036ef080e90f1d874f796d671a`.
Matched ordered input SHA-256 `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 256, 1024 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 62.324 requests/s, drain gap 1.957 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 64.994 requests/s, drain gap 1.887 ms, 7 AERO commits, 2071 committed pairs, 0 EPLB updates.
- static — 63.911 requests/s, drain gap 1.876 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 59.416 requests/s, drain gap 1.323 ms, 0 AERO commits, 0 committed pairs, 5 EPLB updates.

2026-12-22 03:03:23–03:17:21 UTC, user-confirmed 24-hour extension. C256 (the accepted C128 session is separate), full four arms on unchanged isolated legacy code b4dc304 and original strict preflight; 0bf5ba6c… frozen two-domain stream reused in exact order. Six pair comparisons each 8192/8192. Correctness is exact single-token output equality, not long-generation task accuracy. Static profile independence remains unverified. AERO actual EP8 7 commits / 2071 pairs, zero staging skips; dynamic EPLB 5 actual updates. AERO vs Identity/static/dynamic throughput +4.284%/+1.694%/+9.388%; P95 latency changes +22.462%/+22.280%/−3.836%. Main results include all requests. Independent one-block comparison, not a repetition estimate. Raw logs retained locally. New extension cutoff 2026-12-23 03:08:21 UTC; old manifest unchanged.
