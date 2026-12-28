# Option 6 benchmark — multi-scale windowed transformer on Apple M3 16 GB

Generated 2026-12-28T06:25:31 by `bench_opt6.py` (10 timed steps per worker; batch 128 windows, teacher_history mode, frozen teacher included).
Training epoch = 363 steps = 46,584 windows.

| config | params (trainable) | device | procs | ms/step | agg windows/s | agg s/epoch | peak RSS sum MB | MPS driver MB |
|---|---|---|---|---|---|---|---|---|
| ms_patch_abs_concat_d64_e2 | 134,112 (134,112) | mps | 1 | 13.2 | 9683 | 4.80 | 358 | 104 |
| ms_patch_abs_concat_d64_e2 | 134,112 (134,112) | mps | 3 | 15.4 | 24926 | 1.86 | 1079 | 104 |
| ms_patch_rope_concat_d64_e2 | 132,640 (132,640) | mps | 1 | 15.5 | 8249 | 5.63 | 368 | 104 |
| ms_patch_rope_concat_d64_e2 | 132,640 (132,640) | mps | 3 | 21.3 | 18031 | 2.58 | 1121 | 104 |
| ms_patch_alibi_concat_d64_e2 | 132,648 (132,648) | mps | 1 | 14.2 | 9003 | 5.16 | 370 | 104 |
| ms_patch_alibi_concat_d64_e2 | 132,648 (132,648) | mps | 3 | 16.5 | 23285 | 2.00 | 1104 | 104 |
| ms_patch_rope_gate_d64_e2 | 228,768 (228,768) | mps | 1 | 25.0 | 5114 | 9.09 | 462 | 133 |
| ms_patch_rope_gate_d64_e2 | 228,768 (228,768) | mps | 3 | 27.7 | 13894 | 3.34 | 1383 | 133 |
| ms_patch_alibi_gate_d64_e2 | 228,784 (228,784) | mps | 1 | 21.6 | 5936 | 7.83 | 458 | 133 |
| ms_patch_alibi_gate_d64_e2 | 228,784 (228,784) | mps | 3 | 27.7 | 13852 | 3.35 | 1371 | 133 |
| ms_patch_rope_concat_d128_e3 | 474,464 (474,464) | mps | 1 | 19.5 | 6572 | 7.07 | 391 | 187 |
| ms_patch_rope_concat_d128_e3 | 474,464 (474,464) | mps | 3 | 34.8 | 11166 | 4.16 | 1198 | 187 |
| ms_inv_d64_e2 | 171,744 (171,744) | mps | 1 | 12.3 | 10376 | 4.48 | 344 | 92 |
| ms_inv_d64_e2 | 171,744 (171,744) | mps | 3 | 14.3 | 27003 | 1.72 | 1025 | 92 |

Notes:
- ms/step includes the frozen 9-feature Soffritto teacher forward for the 17-step teacher history.
- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group); MPS driver MB is `torch.mps.driver_allocated_memory()` of one worker (shared by all MPS processes).
- 'agg s/epoch' = wall time of one training epoch (46,584 windows) at the measured aggregate throughput; the per-epoch val chr6 pass (3,310 windows) is not included (a fraction of an epoch).
