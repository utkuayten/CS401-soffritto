# Option 10 benchmark — GenomicBERT + masked-patch models on Apple M3 16 GB (MPS)

Generated 2026-12-28T12:56:58 by `bench_opt10.py` (8 timed steps per worker, synthetic 10-feature windows, teacher_history mode with precomputed teacher history).
Training epoch = 46,584 windows (steps/epoch = 46584 / batch).

| config | batch | params | procs | ms/step | agg windows/s | agg s/epoch | peak RSS sum MB | MPS driver MB |
|---|---|---|---|---|---|---|---|---|
| bert_d64_e2_s32 | 128 | 201,440 | 1 | 14.0 | 9117 | 5.11 | 358 | 146 |
| bert_d64_e2_s32 | 256 | 201,440 | 1 | 25.0 | 10223 | 4.56 | 368 | 240 |
| bert_d64_e2_s32 | 256 | 201,440 | 3 | 42.6 | 19162 | 2.43 | 1104 | 240 |
| bert_d64_e2_s32 | 256 | 201,440 | 4 | 65.5 | 18881 | 2.47 | 1470 | 240 |
| bert_d64_e2_s32 | 512 | 201,440 | 1 | 49.5 | 10336 | 4.51 | 374 | 1118 |
| bert_d128_e3_s32 | 128 | 742,048 | 1 | 31.9 | 4017 | 11.60 | 377 | 278 |
| bert_d128_e3_s32 | 256 | 742,048 | 1 | 64.2 | 3986 | 11.69 | 380 | 1112 |
| bert_d128_e3_s32 | 256 | 742,048 | 3 | 183.4 | 4196 | 11.10 | 1138 | 1112 |
| bert_d128_e3_s32 | 512 | 742,048 | 1 | 135.8 | 3770 | 12.36 | 380 | 1132 |
| bert_d256_e4_s32 | 256 | 2,347,168 | 1 | 158.8 | 1612 | 28.90 | 390 | 1130 |
| bert_d256_e4_s32 | 512 | 2,347,168 | 1 | 313.0 | 1636 | 28.48 | 390 | 2146 |
| bert_d256_e6_s32 | 256 | 4,977,312 | 1 | 300.7 | 851 | 54.73 | 401 | 2188 |
| bert_d128_e3_s128 | 128 | 742,048 | 1 | 153.6 | 833 | 55.91 | 380 | 1132 |
| bert_d128_e3_s128 | 256 | 742,048 | 1 | 301.9 | 848 | 54.93 | 380 | 2180 |
| patch_pre_p8s2_d64_e2 | 256 | 111,248 | 1 | 12.7 | 20139 | 2.31 | 314 | 128 |
| patch_pre_p8s2_d64_e2 | 256 | 111,248 | 3 | 14.5 | 52977 | 0.88 | 943 | 128 |
| patch_pre_p8s2_d64_e2 | 512 | 111,248 | 1 | 23.0 | 22232 | 2.10 | 313 | 168 |
| patch_ft_p8s2_d64_e2 | 256 | 321,376 | 1 | 13.9 | 18456 | 2.52 | 362 | 136 |
| patch_ft_p8s2_d64_e2 | 256 | 321,376 | 3 | 36.7 | 20937 | 2.22 | 1118 | 136 |

Notes:
- ms/step = forward + loss + backward + grad-clip for one batch (synthetic tensors); no data-loader or val pass.
- RSS = sum of per-process peak RSS (upper bound of the group's resident memory); MPS driver MB = `torch.mps.driver_allocated_memory()` of one worker (shared device allocator).
- 'agg s/epoch' = 46,584 windows at the measured aggregate throughput (the val chr6 pass of 3,310 windows is extra).
