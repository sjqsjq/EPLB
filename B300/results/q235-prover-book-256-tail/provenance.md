# C256 dual-domain tail latency

CPU nearest-rank P50/90/95/99 and mean, 12 rows, from the four accepted 8192-request C256 arms. Input/output order, drain boundary, endpoint timing, service evidence, original mean/P95 and published full and segment reports independently verified with `qwen_prover_book_tail.py --concurrency 256`. Full stream includes both domains and drain gap. All tail regressions retained. See sibling `q235-prover-book-256` provenance. Raw data remain private.
