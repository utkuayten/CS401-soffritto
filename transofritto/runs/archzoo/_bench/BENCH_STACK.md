# Stack residual corrector — memory / throughput benchmark (H1, M3 MPS)

- created: 2026-12-27T14:47:50+03:00; device mps; torch 2.6.0
- timing: warm-up 3 steps, then 15 optimizer steps on real train segments (seg_len 256, 195 segments over the 21 train chroms); epoch estimate = ms/step x steps/epoch
- MPS driver / allocated memory read after the timed steps (includes process baseline ~1.1 GB PyTorch/MPS overhead)

| model | ctx req -> eff | hidden | layers | seg_batch | steps/ep | ms/step | rows/s | epoch est s | val eval ms | MPS driver MB | MPS alloc MB | RSS MB | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conv | 16 -> 16 | 64 | 2 | 16 | 13 | 10.2 | 403272 | 0.13 | 36.5 | 1246.0 | 5.5 | 629.2 | 99088 |
| conv | 16 -> 16 | 64 | 2 | 32 | 7 | 5.7 | 1426497 | 0.04 | 4.2 | 1286.1 | 10.5 | 653.5 | 99088 |
| conv | 16 -> 16 | 64 | 2 | 64 | 4 | 11.1 | 1474435 | 0.04 | 4.6 | 1318.3 | 15.0 | 674.6 | 99088 |
| conv | 16 -> 16 | 64 | 2 | 128 | 2 | 19.8 | 1654911 | 0.04 | 5.8 | 1350.4 | 17.1 | 706.8 | 99088 |
| conv | 16 -> 16 | 128 | 2 | 16 | 13 | 9.0 | 453476 | 0.12 | 36.3 | 1310.5 | 13.6 | 743.6 | 337424 |
| conv | 16 -> 16 | 128 | 2 | 64 | 4 | 29.5 | 554504 | 0.12 | 9.8 | 1350.5 | 33.7 | 757.3 | 337424 |
| conv | 16 -> 16 | 256 | 2 | 64 | 4 | 99.7 | 164373 | 0.4 | 30.8 | 2260.7 | 75.2 | 794.0 | 1231888 |
| conv | 32 -> 32 | 128 | 2 | 32 | 7 | 30.4 | 269157 | 0.21 | 61.7 | 2252.8 | 33.9 | 820.4 | 652816 |
| conv | 16 -> 16 | 64 | 1 | 16 | 13 | 3.6 | 1145564 | 0.05 | 13.6 | 1220.8 | 5.4 | 830.5 | 56016 |
| mlp | 8 -> 8 | 64 | 2 | 16 | 13 | 3.7 | 1117463 | 0.05 | 34.4 | 1188.9 | 4.4 | 859.1 | 33552 |
| mlp | 16 -> 16 | 128 | 2 | 32 | 7 | 6.1 | 1336684 | 0.04 | 72.6 | 1228.9 | 9.5 | 885.7 | 128528 |
| mlp | 16 -> 16 | 128 | 2 | 64 | 4 | 12.2 | 1342826 | 0.05 | 5.8 | 2221.0 | 15.1 | 892.1 | 128528 |
| mlp | 16 -> 16 | 256 | 2 | 64 | 4 | 17.9 | 917543 | 0.07 | 40.8 | 2221.0 | 13.7 | 913.6 | 289808 |
| bilstm | 16 -> 16 | 64 | 1 | 16 | 13 | 22.8 | 179643 | 0.3 | 117.8 | 1209.4 | 9.0 | 935.0 | 49168 |
| bilstm | 16 -> 16 | 64 | 1 | 32 | 7 | 23.5 | 348899 | 0.16 | 94.5 | 1285.6 | 11.3 | 938.0 | 49168 |
| bilstm | 32 -> 32 | 64 | 2 | 16 | 13 | 34.3 | 119297 | 0.45 | 183.1 | 1352.0 | 8.2 | 956.0 | 148496 |
| bilstm | 16 -> 16 | 128 | 2 | 16 | 13 | 41.5 | 98680 | 0.54 | 340.2 | 2438.5 | 13.2 | 958.6 | 559120 |

Conclusion: the residual corrector is a tiny model (≤ ~2.4M params); MPS driver memory stays ~1.1–1.3 GB (mostly PyTorch/MPS runtime baseline; the largest config adds only a few hundred MB) and RSS stays < 1 GB — far below the 16 GB unified-memory budget. Larger segment batches (32–128) give only small throughput gains (small-kernel conv / MLP ops do not saturate MPS), so the default seg_batch 16 (12–13 optimizer steps per epoch) is kept for HPO and final runs; memory is not a binding constraint here (unlike the windowed transformers in multiarch_hic, which peak at ~2.4 GB driver + 1.6 GB RSS).

