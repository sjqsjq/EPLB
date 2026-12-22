# Qwen dual-domain C128 · moetuner

One completed arm, independent process. Paired group remains in progress until all four arms are validated.
Model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`; measured code `b181c27e858cbf3a3d9547a922010e4bf8edea12`; frozen input `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
EP8, 8192 requests, 1024 input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.
Exact single-token agreement against Identity: 8192/8192.
Identity reference revision `65384d050909387036985ae83fe0ff571e58c078`.
Cross-revision agreement is a correctness check; the timed variant pair uses the same patched code.
62.457952 req/s, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.
The first 768/remaining 3328 cohorts are disjoint by send order, but their timing spans may overlap.
Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.
KV audit: passed. Raw logs and request records remain local.
GPU monitor: 25 interval-aligned NVML samples per rank. Sampled utilization and memory are not continuous high-water or saturation evidence.
Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.

Supplement control `{'control': 'moetuner', 'concurrency': 128, 'end': 1797995301.0, 'reference': 'q235-prover-book-01', 'independent_calibration': 'q235-calibration-01', 'map_sha256': 'acb8321fc4d45d8d3b50376508ab809ed11e83014cb84e8caec0b030ceddd7eb'}`, fixed two-domain stream. Comparisons to an earlier code revision are historical; identical token output is verified separately. Static and dynamic redundant counts have different physical capacity.
