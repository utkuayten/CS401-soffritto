# Aborted Option 9 finals attempt (6 concurrent workers)

First launch of the Option 9 finals: 6 concurrent `train_gat_hic.py` processes (380-epoch cap,
tuned large GAT configs: gh64 x 8 heads, 2 layers, hops 1-2-4-8, ~316k params each). After ~25 min
the epoch time was ~33 s per worker (2x slower than the 15-16 s/epoch seen with 5 workers) and
`vm.swapusage` showed 5.5 GB of swap in use (system under memory pressure); it was killed and the
finals were re-run with 4 workers, 240-epoch cap, in `runs/gat_hic/_opt9_finals/` (see
`../_opt9_finals/trials.json`). The directories here only contain the truncated `train.log` of
the killed runs; they are NOT results.
