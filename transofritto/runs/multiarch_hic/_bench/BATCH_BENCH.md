# multiarch_hic — batch-size & concurrency benchmark (H1, M3 MPS, 16 GB)

Generated 2026-12-23 08:57:17 | device mps

## Batch size (plain 10f, full real epoch; batch 128 = baseline from SPEED_BENCHMARK.md: Autoformer 21.3 s, iTransformer 15.6 s, PatchTST 60.7 s)

| arch | mode | batch | steps/epoch | epoch s | ms/step | ms/sample | MPS driver peak MB | peak RSS MB | ok |
|---|---|---|---|---|---|---|---|---|---|
| autoformer | plain | 256 | 181 | 19.47 | 105.4 | 75.64979392065945 | 1206.8 | 833.1 | True |
| autoformer | plain | 512 | 90 | 19.22 | 209.9 | 37.13292117465224 | 2440.8 | 850.5 | True |
| itransformer | plain | 256 | 181 | 14.05 | 75.9 | 54.59063197664434 | 1184.3 | 619.1 | True |
| itransformer | plain | 512 | 90 | 13.55 | 147.2 | 26.17851622874807 | 1218.3 | 610.6 | True |
| patchtst | plain | 256 | 181 | 68.6 | 376.9 | 266.54216039842004 | 4350.3 | 645.5 | True |
| patchtst | teacher_history | 256 | 181 | 72.88 | 396.9 | 283.1719045165722 | 4429.0 | 798.4 | True |
| patchtst | plain | 512 | 90 | 68.48 | 757.2 | 132.30293663060277 | 7424.3 | 506.4 | True |
| patchtst | teacher_history | 512 | 90 | 71.46 | 790.9 | 138.06027820710975 | 7741.0 | 765.8 | True |

## Concurrency (2 workers, itransformer plain 10f, batch 128, full 1-epoch workers)

- sequential total wall (2 workers one after another): **41.89 s**
- concurrent total wall (2 workers at the same time): **35.29 s**
- speedup sequential/concurrent: **1.187×**
- sum of per-process MPS driver peak: 2272.6 MB; sum peak RSS: 1264.1 MB; system used peak: 6.04 GB (of 16.0 GB)

