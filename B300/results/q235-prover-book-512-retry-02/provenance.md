# Qwen3-235B-A22B-FP8 · Prover to BookCorpus

Completed methods (4/4) — identity, aero, static, eplb. One run per method.
Matched model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`, code `b181c27e858cbf3a3d9547a922010e4bf8edea12`.
Matched ordered input SHA-256 `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
All outputs match across methods — True. Exact one-token agreement is not task accuracy.
EP8, concurrency 512, 1024 input tokens and one generated token per request.
The client drained requests 1–4096 (Prover) before sending 4097–8192 (BookCorpus).
Full throughput uses the original client duration, including the inter-domain gap.
Segment rates divide cohort size by the span from its first send to its last completion.
The first 256 and remaining 3840 requests can overlap within a domain. Their spans are not additive.
TTFT P95 uses nearest rank. The first 256 BookCorpus requests describe the transition.
AERO events use EP0 log order. Sent counts bound the cumulative requests during the logged second.
Blank sent bounds indicate unavailable or unverified alignment. Commit window IDs refer to the issuing plan.
Window load ratios precede planning. Cumulative host time does not measure blocking time.

- identity — 61.866 requests/s, drain gap 12.455 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- aero — 65.666 requests/s, drain gap 10.514 ms, 7 AERO commits, 2078 committed pairs, 0 EPLB updates.
- static — 63.596 requests/s, drain gap 9.533 ms, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
- eplb — 58.886 requests/s, drain gap 12.278 ms, 0 AERO commits, 0 committed pairs, 5 EPLB updates.

User-authorized extension, complete independent C512 rerun with revision b181c27 client-pool correction. The original partial C512 group remains separate, including 13 transport errors in the first Book requests of the static arm. Revised four arms completed 04:00:56–04:14:36 UTC without errors, same server within each two-domain stream and a single measurement clock; pool closes/reopens between completely drained domains. All four methods use the same repaired client and frozen input. Six pairwise checks 8192/8192. Actual AERO 7 commits/2078 pairs, zero staging skips, EP0 cumulative stage+commit host time 2002.1ms; dynamic EPLB five actual updates. Throughput vs Identity/static/dynamic +6.143%/+3.256%/+11.515%, P95 latency changes +4.415%/+5.051%/−36.165%. Original failed static session retained as invalid; no mixing of old and revised runs. Individual arm directories include interval-aligned NVML sample data, actual logged KV and queue statistics. Exact single-token agreement and one independent block; no task-accuracy or repeatability claim.
