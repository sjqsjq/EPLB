# Qwen dual-domain C128 · aero

One completed arm, independent process. Paired group remains in progress until all four arms are validated.
Model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`; measured code `39deedd4a38c8125f4c72b1985255b41ebd5c232`; frozen input `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
EP8, 8192 requests, 1024 input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.
Exact single-token agreement against Identity: 8192/8192.
Identity reference revision `65384d050909387036985ae83fe0ff571e58c078`.
Cross-revision agreement is a correctness check; the timed variant pair uses the same patched code.
55.532784 req/s, 7 AERO commits, 2081 committed pairs, 0 EPLB updates.
Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.
The first 768/remaining 3328 cohorts are disjoint by send order, but their timing spans may overlap.
Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.
KV audit: passed. Raw logs and request records remain local.
Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.

Variant flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '1', 'AERO_PROFILE_MIGRATION': '1'}`, isolated patch SHA-256 `a10dcfda509a59ac9713db6c9e4f7d150c23787f1b70d09066c04c7e7c1d1da0`.
Phase samples are per-rank host durations, with overlap and collective wait; they do not measure GPU idle time. The allocation bytes column records the actual reserved IPC staging allocation, including packed noncontiguous tensors, not the general GPU peak. All-rank profiles cover each actual commit. Byte-check run is diagnostic and excluded from timed comparison.
