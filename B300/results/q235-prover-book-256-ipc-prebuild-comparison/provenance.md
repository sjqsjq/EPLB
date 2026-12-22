# C256 same-patch round versus prebuild

Revision `c1cf9575717ad12fd9f2cc216b9a05242552da31`; isolated patch `6fa6b48f81ec8fd3b7791ccbd267c52a56192709ca5dba08c8a9312cae30026a`; frozen workload verified in exact order.
round flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_IPC_CACHE_ROUND': '1', 'AERO_FORWARD_EVENT': '0', 'AERO_PREBUILD_IPC': '0', 'AERO_PROFILE_MIGRATION': '1'}`; prebuild flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_IPC_CACHE_ROUND': '1', 'AERO_FORWARD_EVENT': '0', 'AERO_PREBUILD_IPC': '1', 'AERO_PROFILE_MIGRATION': '1'}`.
Exact single-token agreement 8192/8192. Original Identity agreement checked separately in per-arm reports.
Actual recorded (window,pairs) sequences: round [(1, 298), (2, 297), (3, 293), (17, 297), (18, 298), (19, 298), (20, 294)], prebuild [(1, 300), (2, 298), (3, 296), (17, 295), (18, 300), (19, 298), (20, 291)].
Matching counts alone do not establish identical expert permutations, batch composition, or migration causality. The primary comparisons are end-to-end.
All timing rows include full stream, domains and fixed first-768/remaining-3328 cohorts. Cohort spans may overlap; full stream is primary.
Profile totals/means are per-rank host timings; stage allocation bytes are staging reservation, and wait includes cross-rank rendezvous. Byte-check diagnostic time excluded.
All positive and negative comparisons retained. Original requests/logs are private.
