# multiarch_hic — speed benchmark (H1, Apple M3 MPS, 16 GB)

Generated: 2026-12-23 08:38:08 | device: mps | batch: 128 (windowed)

## Windowed architectures (full real epoch = 363 steps, 46,584 train windows)

| arch | nf | mode | epoch s | ms/step (steady median) | steps | val KL-only pass s | val full-metrics pass s | MPS driver peak MB | peak RSS MB | trainable params |
|---|---|---|---|---|---|---|---|---|---|---|
| autoformer | 10 | plain | 21.29 | 57.5 | 363 | 0.89 | 2.28 | 1198.8 | 826.4 | 469552 |
| autoformer | 9 | plain | 21.14 | 57.3 | 363 | 0.73 | 2.27 | 1229.4 | 910.6 | 469344 |
| autoformer | 10 | teacher_history | 23.25 | 63.0 | 363 | 0.88 | 2.49 | 1285.7 | 970.9 | 469552 |
| autoformer | 9 | teacher_history | 23.19 | 62.8 | 363 | 0.87 | 2.45 | 1273.8 | 1028.9 | 469344 |
| itransformer | 10 | plain | 15.57 | 41.9 | 363 | 0.38 | 1.97 | 1274.5 | 1150.2 | 2639537 |
| itransformer | 9 | plain | 15.53 | 41.9 | 363 | 0.37 | 1.95 | 1223.2 | 1206.0 | 2639521 |
| itransformer | 10 | teacher_history | 18.88 | 50.9 | 363 | 0.57 | 2.19 | 1317.6 | 1337.0 | 2710273 |
| itransformer | 9 | teacher_history | 18.88 | 50.9 | 363 | 0.52 | 2.21 | 1317.7 | 1359.1 | 2710257 |
| patchtst | 10 | plain | 60.66 | 164.3 | 363 | 1.21 | 2.74 | 2286.2 | 1489.8 | 601058 |
| patchtst | 9 | plain | 54.68 | 147.9 | 363 | 1.09 | 2.66 | 2286.8 | 1551.5 | 601026 |
| patchtst | 10 | teacher_history | 63.57 | 173.1 | 363 | 1.42 | 3.03 | 2444.9 | 1585.9 | 761906 |
| patchtst | 9 | teacher_history | 57.6 | 156.9 | 363 | 1.27 | 2.93 | 2378.9 | 1605.3 | 761874 |

## Soffritto (full-chromosome; chunk = bins per optimizer step)

| nf | chunk | steps/epoch | epoch s | ms/step | val KL-only full-chrom s | val full-metrics s | MPS driver peak MB | peak RSS MB | trainable params |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 32 | 1484 | 26.63 | 17.9 | 0.2 | 6.37 | 2233.6 | 1884.4 | 338960 |
| 9 | 32 | 1484 | 26.08 | 17.6 | 0.18 | 6.37 | 2237.9 | 1977.5 | 338448 |
| 10 | 64 | 747 | 15.02 | 20.1 | 0.17 | 6.37 | 2240.5 | 2075.4 | 338960 |
| 9 | 64 | 747 | 15.22 | 20.4 | 0.17 | 6.39 | 2242.8 | 2117.2 | 338448 |

## Worst-case wall-time estimates (42-run suite: 14 conditions x 3 seeds)

Per-epoch cost = measured train epoch + measured KL-only val pass (what the training loop runs each epoch).

| arch | epochs cap | patience | epoch cost incl. val (s) | per run (min) | runs | arch total (h) |
|---|---|---|---|---|---|---|
| soffritto | 200 | 30 | 26.83 | 89.4 | 6 | 8.94 |
| autoformer | 150 | 25 | 24.13 | 60.3 | 12 | 12.06 |
| itransformer | 150 | 25 | 19.45 | 48.6 | 12 | 9.72 |
| patchtst | 100 | 20 | 64.99 | 108.3 | 12 | 21.66 |

**Total worst case (no early stopping): 52.4 h for 42 runs.** Early stopping on val chr6 KL (patience) reduces runs that stop before the cap; runs where the cap is binding cost the full amount.

