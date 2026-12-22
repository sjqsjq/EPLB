# C256 dual-domain KV and pressure audit

CPU `qwen_prover_book_capacity.py --concurrency 256` reads the four original rank logs and verified client event intervals. Four method and 32 rank rows. Identity/AERO KV pool per rank 990336 tokens, static/dynamic +16 970944. Client peak 256, mean 248.44–249.16. Queue maximum per rank 30/28/30/30; rounded token utilization 0.0 is finite-precision log data. These are logged samples rather than GPU occupancy or actual staging high-water marks. No full-load claim. Same raw evidence and configuration as sibling C256 group.
