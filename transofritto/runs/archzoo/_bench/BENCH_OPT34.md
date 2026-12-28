# Option 3/4 benchmark — xLSTM (mLSTM) and TimeMixer on Apple M3 16 GB

Generated 2026-12-28T03:50:54 by `bench_opt34.py` (8 timed steps per worker).
Training epoch = 47,224 bins (train chr1..22 \ {6,9}). CPU = `torch.set_num_threads(k)`.

| config | arch | params | chunk/seg | device | procs | threads/proc | ms/step | agg bins/s | agg s/epoch | peak RSS sum MB | MPS driver MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xlstm_d64_L2_ck64 | xlstm | 90,968 | 64 | cpu | 1 | 1 | 4.8 | 13467 | 3.51 | 278 | 0 |
| xlstm_d64_L2_ck64 | xlstm | 90,968 | 64 | cpu | 4 | 1 | 6.3 | 40777 | 1.16 | 1120 | 0 |
| xlstm_d64_L2_ck64 | xlstm | 90,968 | 64 | mps | 1 | - | 18.2 | 3517 | 13.43 | 482 | 28 |
| xlstm_d64_L2_ck64 | xlstm | 90,968 | 64 | mps | 2 | - | 18.6 | 6907 | 6.84 | 966 | 28 |
| xlstm_d96_L3_ck128 | xlstm | 301,864 | 128 | cpu | 1 | 1 | 12.3 | 10406 | 4.54 | 294 | 0 |
| xlstm_d96_L3_ck128 | xlstm | 301,864 | 128 | cpu | 4 | 1 | 15.6 | 32851 | 1.44 | 1248 | 0 |
| xlstm_d96_L3_ck128 | xlstm | 301,864 | 128 | mps | 1 | - | 26.8 | 4779 | 9.88 | 487 | 36 |
| xlstm_d96_L3_ck128 | xlstm | 301,864 | 128 | mps | 2 | - | 27.5 | 9326 | 5.06 | 980 | 36 |
| xlstm_d128_L4_ck128 | xlstm | 696,752 | 128 | cpu | 1 | 1 | 20.9 | 6123 | 7.71 | 328 | 0 |
| xlstm_d128_L4_ck128 | xlstm | 696,752 | 128 | cpu | 4 | 1 | 26.1 | 19647 | 2.40 | 1344 | 0 |
| xlstm_d128_L4_ck128 | xlstm | 696,752 | 128 | mps | 1 | - | 35.0 | 3654 | 12.92 | 486 | 52 |
| xlstm_d128_L4_ck128 | xlstm | 696,752 | 128 | mps | 2 | - | 36.7 | 6990 | 6.76 | 975 | 52 |
| xlstm_d128_L4_ck128_bidi | xlstm | 1,393,488 | 128 | cpu | 1 | 1 | 41.8 | 3060 | 15.43 | 397 | 0 |
| xlstm_d128_L4_ck128_bidi | xlstm | 1,393,488 | 128 | cpu | 4 | 1 | 52.6 | 9736 | 4.85 | 1537 | 0 |
| xlstm_d128_L4_ck128_bidi | xlstm | 1,393,488 | 128 | mps | 1 | - | 67.3 | 1903 | 24.82 | 489 | 76 |
| xlstm_d128_L4_ck128_bidi | xlstm | 1,393,488 | 128 | mps | 2 | - | 72.6 | 3528 | 13.38 | 981 | 76 |
| xlstm_d192_L4_ck256 | xlstm | 1,533,552 | 256 | cpu | 1 | 1 | 49.5 | 5176 | 9.12 | 482 | 0 |
| xlstm_d192_L4_ck256 | xlstm | 1,533,552 | 256 | cpu | 4 | 1 | 69.1 | 14827 | 3.19 | 1750 | 0 |
| xlstm_d192_L4_ck256 | xlstm | 1,533,552 | 256 | mps | 1 | - | 36.8 | 6958 | 6.79 | 498 | 132 |
| xlstm_d192_L4_ck256 | xlstm | 1,533,552 | 256 | mps | 2 | - | 41.3 | 12396 | 3.81 | 982 | 132 |
| xlstm_d256_L6_ck256 | xlstm | 4,035,904 | 256 | cpu | 1 | 1 | 101.7 | 2516 | 18.77 | 675 | 0 |
| xlstm_d256_L6_ck256 | xlstm | 4,035,904 | 256 | cpu | 4 | 1 | 131.3 | 7799 | 6.06 | 2198 | 0 |
| xlstm_d256_L6_ck256 | xlstm | 4,035,904 | 256 | mps | 1 | - | 53.9 | 4747 | 9.95 | 496 | 204 |
| xlstm_d256_L6_ck256 | xlstm | 4,035,904 | 256 | mps | 2 | - | 57.0 | 9003 | 5.25 | 987 | 204 |
| tm_d64_e2_sc3_S256 | timemixer | 407,856 | 256 | mps | 1 | - | 16.1 | 127379 | 0.37 | 399 | 75 |
| tm_d64_e2_sc3_S256 | timemixer | 407,856 | 256 | mps | 3 | - | 17.5 | 351561 | 0.13 | 1188 | 75 |
| tm_d64_e2_sc3_S256 | timemixer | 407,856 | 256 | cpu | 1 | 1 | 24.8 | 82736 | 0.57 | 395 | 0 |
| tm_d64_e2_sc3_S256 | timemixer | 407,856 | 256 | cpu | 8 | 1 | 58.2 | 282806 | 0.17 | 3017 | 0 |
| tm_d64_e2_sc3_S512 | timemixer | 1,516,080 | 512 | mps | 1 | - | 16.6 | 246472 | 0.19 | 412 | 131 |
| tm_d64_e2_sc3_S512 | timemixer | 1,516,080 | 512 | mps | 3 | - | 27.5 | 446574 | 0.11 | 1245 | 131 |
| tm_d64_e2_sc3_S512 | timemixer | 1,516,080 | 512 | cpu | 1 | 1 | 50.8 | 80613 | 0.59 | 497 | 0 |
| tm_d64_e2_sc3_S512 | timemixer | 1,516,080 | 512 | cpu | 8 | 1 | 130.3 | 252150 | 0.19 | 3502 | 0 |
| tm_d96_e3_sc4_S512 | timemixer | 2,449,120 | 512 | mps | 1 | - | 30.6 | 133995 | 0.35 | 454 | 228 |
| tm_d96_e3_sc4_S512 | timemixer | 2,449,120 | 512 | mps | 3 | - | 37.6 | 327999 | 0.14 | 1370 | 228 |
| tm_d96_e3_sc4_S512 | timemixer | 2,449,120 | 512 | cpu | 1 | 1 | 129.8 | 31565 | 1.50 | 683 | 0 |
| tm_d96_e3_sc4_S512 | timemixer | 2,449,120 | 512 | cpu | 8 | 1 | 322.9 | 101515 | 0.47 | 4720 | 0 |
| tm_d128_e4_sc4_S1024 | timemixer | 13,471,040 | 1024 | mps | 1 | - | 184.1 | 44506 | 1.06 | 499 | 1269 |
| tm_d128_e4_sc4_S1024 | timemixer | 13,471,040 | 1024 | mps | 3 | - | 508.6 | 48328 | 0.98 | 1381 | 1269 |
| tm_d128_e4_sc4_S1024 | timemixer | 13,471,040 | 1024 | cpu | 1 | 1 | 997.1 | 8216 | 5.75 | 1804 | 0 |
| tm_d128_e4_sc4_S1024 | timemixer | 13,471,040 | 1024 | cpu | 8 | 1 | 4421.3 | 14823 | 3.19 | 10704 | 0 |

Notes:
- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group).
- MPS driver MB is `torch.mps.driver_allocated_memory()` of one worker (MPS memory is shared by all MPS processes on the device).
- TimeMixer steps process `batch_size` segments of `seg_len` bins; xLSTM steps process one chunk of `chunk_len` bins.
- 'agg s/epoch' is the wall time one training epoch of 47,224 bins would take at the measured aggregate throughput (ignores per-epoch val eval).
