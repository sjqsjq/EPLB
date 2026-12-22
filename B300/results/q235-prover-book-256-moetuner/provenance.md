# Qwen dual-domain C256 · moetuner

One completed arm, independent process. Paired group remains in progress until all four arms are validated.
Model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`; measured code `cb6d4a88eacfcdb23df71c40659a67e3aa7af4fa`; frozen input `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
EP8, 8192 requests, 1024 input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.
Exact single-token agreement against Identity: 8192/8192.
Identity reference revision `cb6d4a88eacfcdb23df71c40659a67e3aa7af4fa`.
Matched deployment and measured revision.
62.488582 req/s, 0 AERO commits, 0 committed pairs, 0 EPLB updates.
Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.
The first 768/remaining 3328 cohorts are disjoint by send order, but their timing spans may overlap.
Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.
KV audit: passed. Raw logs and request records remain local.
GPU monitor: 25 interval-aligned NVML samples per rank. Sampled utilization and memory are not continuous high-water or saturation evidence.
Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.

LOCAL-060 control moetuner, full pinned source hash cb6d4a88eacfcdb23df71c40659a67e3aa7af4fa, frozen 8192 order verified. Control metadata {'control': 'moetuner', 'concurrency': 256, 'end': 1797995301.0, 'reference': 'q235-prover-book-256', 'independent_calibration': 'q235-calibration-01', 'map_sha256': 'acb8321fc4d45d8d3b50376508ab809ed11e83014cb84e8caec0b030ceddd7eb'}. Actual migration and prewarm evidence is present for AERO controls; independent calibrated static controls use a placement-specific loader proof on the same base service source. All performance observations are directly timed.
