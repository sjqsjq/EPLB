# Qwen dual-domain C128 · aero

One completed arm, independent process. Paired group remains in progress until all four arms are validated.
Model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`; measured code `b181c27e858cbf3a3d9547a922010e4bf8edea12`; frozen input `9f8bc2ccd31a6cf31b22857ab324c4499d61dcbd77298c19c0724f4fde8698e6`.
EP8, 8192 requests, 2048 input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.
Exact single-token agreement against Identity: 8192/8192.
Identity reference revision `b181c27e858cbf3a3d9547a922010e4bf8edea12`.
Matched deployment and measured revision.
32.835313 req/s, 14 AERO commits, 4130 committed pairs, 0 EPLB updates.
Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.

Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.
KV audit: passed. Raw logs and request records remain local.
GPU monitor: 47 interval-aligned NVML samples per rank. Sampled utilization and memory are not continuous high-water or saturation evidence.
Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.
