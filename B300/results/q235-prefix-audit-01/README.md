# Prefix sensitivity of a drained Prover to BookCorpus trial

All timestamps are seconds from the start of the original client clock. Request indices are zero-based.
main.csv removes only k initial Prover submissions and retains all BookCorpus requests and the inter-domain drain.
At k=0 throughput uses the exact client duration. For k>0 it uses retained submissions from their first send through their last completion.
domains.csv applies k independently to each domain. Domain rates use first send through last completion. Do not add the two rates or their durations.
The latency cohort is always the retained submission suffix. TTFT percentiles use nearest rank.
Dropped requests still running at the first retained send are counted. Removing rows cannot undo their effects on the GPU, planner or queue.
completion_rate_req_s uses the kth completion within the scope and its final completion, with n-k events remaining by rank. At k=0 it uses the untrimmed rate.
This second measurement includes requests already in flight and may involve different request IDs across trials.
Ties at the cutoff have an additional strictly-later rate. Empty rate fields indicate a zero time span.
checks.csv reports whole-stream agreement against a matching Identity at the same concurrency. Include its session to enable verification.
Rows with missing_identity are descriptive only. Byte-audit trials and any output mismatches appear in diagnostics.csv only.
Code and patch revisions stay separate. These are slices of existing runs and do not constitute independent replications.

## IPC event timing sensitivity

ipc_event_overlap.csv uses the validated EP0 server/client clock alignment from qwen_prover_book_report.timeline. Each interval runs from the start of the logged issue second through the end of the logged commit second. Possible overlap counts request first-token intervals intersecting this broad timing bound. Spanning counts intervals covering the entire bound. Windows may overlap, and a request can contribute to multiple windows. These are coarse associations; they cannot establish the exact acquire or rendezvous instant or causality. The P99 threshold is the whole arm nearest-rank P99, with strictly greater TTFT counted. Acquire, rendezvous and staging capacity are rank 0 host profile metrics; growth is the increase in recorded reuse allocation since the previous transaction. Off allocates separately each transaction.
