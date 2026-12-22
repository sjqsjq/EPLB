# Fused sparse exchange first attempt

The actual eight-rank B300 test ended at 22:13:47 UTC with exit code 1 before producing any completed case. Ranks 2, 4, 5, 6 and 7 reported the same byte-to-int64 view alignment error (packed row stride 14364). The other three ranks were observed waiting in the next exchange. Collective buffer cleanup then produced CUDA errors. No correctness or timing result is claimed.

A CPU reproduction confirmed that empty and singleton slices can retain the packed row stride after contiguous(). The correction allocates each received field in a separate contiguous tensor and copies its bytes before dtype reinterpretation. Error reporting now precedes collective cleanup. One bounded retry uses a new output directory and the same eight-rank data and measurement protocol.
