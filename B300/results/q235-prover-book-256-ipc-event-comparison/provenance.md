# C256 same-patch round versus event

Revision `c1cf9575717ad12fd9f2cc216b9a05242552da31`; isolated patch `6fa6b48f81ec8fd3b7791ccbd267c52a56192709ca5dba08c8a9312cae30026a`; frozen workload verified in exact order.
round flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_IPC_CACHE_ROUND': '1', 'AERO_FORWARD_EVENT': '0', 'AERO_PREBUILD_IPC': '0', 'AERO_PROFILE_MIGRATION': '1'}`; event flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_IPC_CACHE_ROUND': '1', 'AERO_FORWARD_EVENT': '1', 'AERO_PREBUILD_IPC': '0', 'AERO_PROFILE_MIGRATION': '1'}`.
Exact single-token agreement 8192/8192. Original Identity agreement checked separately in per-arm reports.
Actual recorded (window,pairs) sequences: round [(1, 298), (2, 297), (3, 293), (17, 297), (18, 298), (19, 298), (20, 294)], event [(1, 299), (2, 299), (3, 298), (17, 297), (18, 300), (19, 297), (20, 295)].
Matching counts alone do not establish identical expert permutations, batch composition, or migration causality. The primary comparisons are end-to-end.
All timing rows include full stream, domains and fixed first-768/remaining-3328 cohorts. Cohort spans may overlap; full stream is primary.
Profile totals/means are per-rank host timings; stage allocation bytes are staging reservation, and wait includes cross-rank rendezvous. Byte-check diagnostic time excluded.
All positive and negative comparisons retained. Original requests/logs are private.

Both arms retain all-rank plan and actual published layout SHA-256, verified at each commit. Ordered window/plan/layout digest sequences identical: False. The full ordered digests stay in each per-arm profile.csv; comparisons use actual end-to-end outcomes.
