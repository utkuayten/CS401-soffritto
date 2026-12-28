# Option 5 benchmark — ModernTCN / TSMixer / DLinear (+ TimeMixer EMA config) on Apple M3 16 GB

Generated 2026-12-28T05:07:18 by `bench_opt5.py` (6 timed steps per worker).
Training epoch = 47,224 bins (train chr1..22 \ {6,9}). moderntcn synthetic step = one full chromosome of 2200 bins (mean H1 chromosome length), 22 steps/epoch. CPU = `torch.set_num_threads(k)`.

| config | arch | params | chunk/seg | batch | device | procs | threads/proc | ms/step | agg bins/s | agg s/epoch | peak RSS sum MB | MPS driver MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mtcn_d32-64_b2-2_k51-51 | moderntcn | 1,018,928 | 2200 | 1 | mps | 1 | - | 88.3 | 24903 | 1.90 | 483 | 449 |
| mtcn_d32-64_b2-2_k51-51 | moderntcn | 1,018,928 | 2200 | 1 | mps | 3 | - | 113.1 | 59731 | 0.79 | 1447 | 449 |
| mtcn_d24-48_b1-1_k31-31_ff2 | moderntcn | 184,888 | 2200 | 1 | mps | 1 | - | 24.0 | 91654 | 0.52 | 483 | 161 |
| mtcn_d24-48_b1-1_k31-31_ff2 | moderntcn | 184,888 | 2200 | 1 | mps | 3 | - | 38.8 | 184696 | 0.26 | 1444 | 161 |
| mtcn_d48-96_b2-2_k51-51 | moderntcn | 2,113,600 | 2200 | 1 | mps | 1 | - | 136.7 | 16092 | 2.93 | 486 | 1129 |
| mtcn_d48-96_b2-2_k51-51 | moderntcn | 2,113,600 | 2200 | 1 | mps | 3 | - | 279.8 | 23603 | 2.00 | 1460 | 1129 |
| tsm_d128_e4_S256 | tsmixer | 273,604 | 256 | 8 | mps | 1 | - | 6.2 | 332700 | 0.14 | 366 | 51 |
| tsm_d128_e4_S256 | tsmixer | 273,604 | 256 | 8 | mps | 3 | - | 7.1 | 870622 | 0.05 | 1090 | 51 |
| tsm_d128_e4_S256 | tsmixer | 273,604 | 256 | 8 | cpu | 1 | 1 | 3.8 | 541087 | 0.09 | 312 | 0 |
| tsm_d128_e4_S512 | tsmixer | 536,772 | 512 | 8 | mps | 1 | - | 6.2 | 658275 | 0.07 | 365 | 67 |
| tsm_d128_e4_S512 | tsmixer | 536,772 | 512 | 8 | mps | 3 | - | 7.7 | 1589282 | 0.03 | 1084 | 67 |
| tsm_d128_e4_S512 | tsmixer | 536,772 | 512 | 8 | cpu | 1 | 1 | 7.3 | 558586 | 0.08 | 332 | 0 |
| tsm_d256_e4_S512 | tsmixer | 1,071,300 | 512 | 8 | mps | 1 | - | 6.3 | 652214 | 0.07 | 365 | 67 |
| tsm_d256_e4_S512 | tsmixer | 1,071,300 | 512 | 8 | mps | 3 | - | 8.3 | 1498285 | 0.03 | 1092 | 67 |
| tsm_d256_e4_S512 | tsmixer | 1,071,300 | 512 | 8 | cpu | 1 | 1 | 13.9 | 293954 | 0.16 | 364 | 0 |
| dlin_S256 | dlinear | 131,744 | 256 | 8 | mps | 1 | - | 1.5 | 1355877 | 0.03 | 339 | 27 |
| dlin_S256 | dlinear | 131,744 | 256 | 8 | mps | 3 | - | 1.9 | 3222713 | 0.01 | 1009 | 27 |
| dlin_S256 | dlinear | 131,744 | 256 | 8 | cpu | 1 | 1 | 0.7 | 2736810 | 0.02 | 298 | 0 |
| dlin_S512_ind0 | dlinear | 525,472 | 512 | 8 | mps | 1 | - | 2.0 | 2046481 | 0.02 | 341 | 27 |
| dlin_S512_ind0 | dlinear | 525,472 | 512 | 8 | mps | 3 | - | 2.1 | 5887388 | 0.01 | 1015 | 27 |
| dlin_S512_ind0 | dlinear | 525,472 | 512 | 8 | cpu | 1 | 1 | 1.5 | 2739501 | 0.02 | 301 | 0 |
| dlin_S512_ind1 | dlinear | 4,727,968 | 512 | 8 | mps | 1 | - | 4.9 | 833671 | 0.06 | 359 | 59 |
| dlin_S512_ind1 | dlinear | 4,727,968 | 512 | 8 | mps | 3 | - | 6.2 | 1975319 | 0.02 | 1071 | 59 |
| dlin_S512_ind1 | dlinear | 4,727,968 | 512 | 8 | cpu | 1 | 1 | 5.8 | 705635 | 0.07 | 365 | 0 |
| tm_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | timemixer | 3,224,720 | 512 | 8 | mps | 1 | - | 36.9 | 110867 | 0.43 | 443 | 371 |
| tm_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | timemixer | 3,224,720 | 512 | 8 | mps | 3 | - | 87.3 | 140731 | 0.34 | 1365 | 371 |

Notes:
- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group).
- MPS driver MB is `torch.mps.driver_allocated_memory()` of one worker (MPS memory is shared by all MPS processes on the device).
- moderntcn steps process one whole chromosome (batch 1); segment steps process `batch_size` segments of `seg_len` bins.
- 'agg s/epoch' is the wall time one training epoch of 47,224 bins would take at the measured aggregate throughput (ignores per-epoch val eval).
