# Qwen dual-domain C256 · aero

One completed arm, independent process. This control arm is complete; its same-source C256 prepared counterpart is still pending. The C128 reversed-order pair is also pending.
Model revision `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35`; measured code `cb6d4a88eacfcdb23df71c40659a67e3aa7af4fa`; frozen input `0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40`.
EP8, 8192 requests, 1024 input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.
Exact single-token agreement against Identity: 8192/8192.
Identity reference revision `b4dc30428d8aa8036ef080e90f1d874f796d671a`.
Cross-revision agreement is a correctness check; the timed variant pair uses the same patched code.
66.321075 req/s, 7 AERO commits, 2082 committed pairs, 0 EPLB updates.
Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.
The first 768/remaining 3328 cohorts are disjoint by send order, but their timing spans may overlap.
Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.
KV audit: passed. Raw logs and request records remain local.
GPU monitor: 23 interval-aligned NVML samples per rank. Sampled utilization and memory are not continuous high-water or saturation evidence.
Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.

Variant flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_IPC_CACHE_ROUND': '1', 'AERO_FORWARD_EVENT': '0', 'AERO_PREBUILD_IPC': '0', 'AERO_PROFILE_MIGRATION': '1', 'AERO_FIRST_WAVE_TRACE': '0', 'AERO_WINDOW_PHASE_TRACE': '0', 'AERO_LATE_ROUTE_PREPARE_ROWS': '0'}`, isolated patch SHA-256 `6fa6b48f81ec8fd3b7791ccbd267c52a56192709ca5dba08c8a9312cae30026a`.
Phase samples are per-rank host durations, with overlap and collective wait; they do not measure GPU idle time. The allocation bytes column records the actual reserved IPC staging allocation, including packed noncontiguous tensors, not the general GPU peak. All-rank profiles cover each actual commit. Startup allocation is separately recorded and occurs before measuring; the prebuild capacity is the configured cap. Historical control rows retain the earlier revision; timed variant pairs use the same patched revision. Byte-check run is diagnostic and excluded from timed comparison.

Strict preflight completed 2026-12-22 10:27:13 UTC. Control started 10:27:17, measuring 10:28:31, checked 10:30:43. Runtime versions: sglang 0.5.6.post2, torch 2.9.1+cu129, cuda 12.9, sgl-kernel 0.3.19, transformers 4.57.1, flashinfer-python 0.5.3, flashinfer-cubin 0.5.3, triton 3.5.1. Image digest was not recorded in this manifest. The production source performs the optional startup route SUM after KV allocation; this control has zero startup rows. Both formal flags for timing trace and byte audit are disabled. The independent scheduled worker re-read the complete arm, verified the same ordered inputs and exact 8192 outputs against historical Identity, and verified all-rank plan/layout profile agreement and actual seven commits. No formal prepared/control comparison is claimed yet.

Post-KV startup control: independently checked eight distinct EP rank records, rows=0 and forward/window/samples all zero; free memory before and after the no-op is identical per rank. No startup SUM probe was logged. `post_kv_startup.csv` contains these aggregate rank-level memory and clock records.
