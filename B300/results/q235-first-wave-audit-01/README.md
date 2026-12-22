# First-wave timing evidence

The original client clock provides precise submission/completion times for all 8192 requests. The first-concurrency and first-768 cohorts preserve their actual request latencies. The maximum completion gap uses all completions up to the last first-768 completion, with an in-flight count at its midpoint. This is a client-visible gap, and service thread state is unmeasured.

Server timestamps are second-resolution intervals [low, high), compared against the client wall-clock anchor with HTTP-log consistency checks. Prefill log gaps and queue counts describe observed log events; gaps cannot establish that a worker was idle. The first migration issue/commit windows and possible overlap counts retain the one-second timestamp uncertainty. Known compilation/capture/warmup marker counts indicate only logged events. Absence does not exclude unlogged cold paths. NVML data are interval-aligned sparse samples when available. No new GPU measurement is performed.
