# C256 same-patch off versus reuse

Revision `39deedd4a38c8125f4c72b1985255b41ebd5c232`; isolated patch `a10dcfda509a59ac9713db6c9e4f7d150c23787f1b70d09066c04c7e7c1d1da0`; frozen workload verified in exact order.
off flags `{'AERO_PREPARE_INDICES': '0', 'AERO_REUSE_IPC': '0', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_PROFILE_MIGRATION': '1'}`; reuse flags `{'AERO_PREPARE_INDICES': '1', 'AERO_REUSE_IPC': '1', 'AERO_VERIFY_MIGRATION_BYTES': '0', 'AERO_PROFILE_MIGRATION': '1'}`.
Exact single-token agreement 8192/8192. Original Identity agreement checked separately in per-arm reports.
Actual recorded (window,pairs) sequences: off [(1, 298), (2, 298), (3, 291), (17, 293), (18, 300), (19, 298), (20, 298)], reuse [(1, 300), (2, 299), (3, 295), (17, 296), (18, 299), (19, 296), (20, 296)].
Matching counts alone do not establish identical expert permutations, batch composition, or migration causality. The primary comparisons are end-to-end.
All timing rows include full stream, domains and fixed first-768/remaining-3328 cohorts. Cohort spans may overlap; full stream is primary.
Profile totals/means are per-rank host timings; stage allocation bytes are staging reservation, and wait includes cross-rank rendezvous. Byte-check diagnostic time excluded.
All positive and negative comparisons retained. Original requests/logs are private.
