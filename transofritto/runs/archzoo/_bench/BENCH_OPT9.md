# Option 9 benchmark — GATxSoffritto on Apple M3 16 GB (MPS)

Generated 2026-12-28 08:25:18 by `repo/GAT/hic_gat/bench_opt9.py` (5 epochs per run, `--val_only`, seed 42, honest protocol).

| config | params | procs | epochs/s (agg) | epoch s per worker (median of procs) | 400-ep run wall per worker | sum peak RSS MB | MPS driver MB | swap used after MB |
|---|---|---|---|---|---|---|---|---|
| default_gh8_h2_L1_hop124_lh64ll2 | 143920 | 1 | 0.229 | 4.37 | 1750 s | 1685 | 235 | 1482 |
| default_gh8_h2_L1_hop124_lh64ll2 | 143920 | 4 | 0.519 | 7.71 | 3083 s | 6722 | 224 | 1482 |
| default_gh8_h2_L1_hop124_lh64ll2 | 143920 | 6 | 0.543 | 11.04 | 4417 s | 6785 | 216 | 1482 |
| default_gh8_h2_L1_hop124_lh64ll2 | 143920 | 8 | 0.546 | 14.64 | 5856 s | 6715 | 218 | 1482 |
| large_gh64_h4_L2_hop1248_lh64ll2 | 275728 | 1 | 0.203 | 4.93 | 1974 s | 1826 | 1403 | 1482 |
| large_gh64_h4_L2_hop1248_lh64ll2 | 275728 | 4 | 0.363 | 11.01 | 4405 s | 4345 | 1305 | 1482 |
| large_gh64_h4_L2_hop1248_lh64ll2 | 275728 | 6 | 0.368 | 16.32 | 6528 s | 3841 | 1244 | 2420 |
| large_gh64_h4_L2_hop1248_lh64ll2 | 275728 | 8 | 0.332 | 24.07 | 9628 s | 1573 | 1238 | 2068 |

Notes:
- epoch = one full-chromosome pass over all 20 train chromosomes (one AdamW step/epoch) + val chr6 pass;
- `sum peak RSS` = sum of per-process peak RSS (an upper bound of the resident memory of a concurrent group);
- the per-worker epoch seconds include the val pass and gradient accumulation over all train chroms;
- MPS is a single device shared by all processes -> per-process epochs slow down with concurrency while aggregate throughput rises.
