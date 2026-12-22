# C128 supplemental dual-domain control summary

Each accepted arm uses the frozen 8192-request Prover/BookCorpus stream. Direct pairs verify the same measured revision, ordered inputs and actual per-request outputs. Original four-method controls are historical references in each arm, recorded in historical.csv. Raw/padded uses the same patched runtime and only the planner metric differs. Distinct redundancy settings change the physical expert capacity and KV pool. Full stream is the primary throughput measure; domain and first/remaining cohorts are also retained. Single completed arm per control; run-to-run variance has not been estimated.

Accepted: static0, static8, static32, eplb0, eplb8, eplb32, datafore, moetuner, fixed16, fixed32, fixed64, raw, padded.

Without an accepted archive: none. See COMMUNICATION.md for any failures or unfinished arms.
