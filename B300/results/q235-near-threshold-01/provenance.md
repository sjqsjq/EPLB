Frozen actual single-domain stream def7531b6370a8239fc22b8b11b66ca45f4237631bf25ac828fd2268e8b6fb41, 1024 requests, 128 input, one output, C4. Runtime code 4c6975e964106578e590dcf031395c33b3458543, identical 121 source hashes and model/config across four arms. Full client output hashes and server audits rechecked for each arm. Nearest-rank TTFT; six same-stream comparisons.

The initial Identity-layout capture observed a fully separated plan and placement in 0.0% of selected-setting windows and any separation in 0.0%. The live workloads include later migrations and batching, and a distinct causal stopping-threshold effect remains unverified when the initial plans coincide. Retain all measured timing, true migration and stop-class results.

- identity: 8.913854 req/s; mean TTFT 448.557322 ms; P90 477.191676 ms; 1024/1024 exact original Identity outputs; 0 commits/0 ordered pairs; budget/threshold/no-candidate stops 0/0/0.

- 0: 8.580078 req/s; mean TTFT 466.012088 ms; P90 494.996134 ms; 1024/1024 exact original Identity outputs; 9 commits/1796 ordered pairs; budget/threshold/no-candidate stops 3/0/6.

- 1: 8.793756 req/s; mean TTFT 454.549470 ms; P90 458.109276 ms; 1024/1024 exact original Identity outputs; 5 commits/1062 ordered pairs; budget/threshold/no-candidate stops 2/0/3.

- 2: 8.580765 req/s; mean TTFT 465.836106 ms; P90 497.389676 ms; 1024/1024 exact original Identity outputs; 10 commits/1733 ordered pairs; budget/threshold/no-candidate stops 0/0/10.
