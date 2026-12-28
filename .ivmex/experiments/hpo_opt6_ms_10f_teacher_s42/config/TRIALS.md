# Option 6 HPO trials (multi-scale windowed transformer; val chr6 only — test chr9 never built)

Updated 2026-12-28 07:15:20 by `tune_opt6.py`.

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | ep s | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t03_inv_d128_e2_scnoscale_dr0 | 0.05832 | 9 | 27 | False | 629600 | 10.69 | `inv scales=[] d128 e2 ff512 dr0 lr=2.40e-03 wd=4.2e-04` |
| 2 | t11_inv_d128_e3_sc10x8_dr0 | 0.05864 | 4 | 22 | False | 829920 | 14.51 | `inv scales=[[10, 8]] d128 e3 ff512 dr0 lr=1.10e-03 wd=9.0e-04` |
| 3 | t20_inv_d128_e2_scnoscale_dr0 | 0.05872 | 5 | 23 | False | 629600 | 8.01 | `inv scales=[] d128 e2 ff512 dr0 lr=2.17e-03 wd=2.2e-03` |
| 4 | t13_inv_d128_e2_sc10x8-100x4_dr0.1 | 0.05904 | 5 | 23 | False | 632672 | 13.31 | `inv scales=[[10, 8], [100, 4]] d128 e2 ff512 dr0.1 lr=5.20e-04 wd=1.2e-03` |
| 5 | t05_inv_d128_e2_sc10x8-100x4_dr0.1 | 0.05908 | 5 | 23 | False | 632672 | 11.17 | `inv scales=[[10, 8], [100, 4]] d128 e2 ff512 dr0.1 lr=5.77e-04 wd=1.3e-03` |
| 6 | t12_inv_d128_e2_scnoscale_dr0 | 0.05933 | 4 | 22 | False | 498016 | 12.33 | `inv scales=[] d128 e2 ff256 dr0 lr=1.65e-03 wd=2.0e-04` |
| 7 | t10_inv_d64_e3_sc10x16-100x8_dr0.1 | 0.05963 | 9 | 27 | False | 255776 | 13.55 | `inv scales=[[10, 16], [100, 8]] d64 e3 ff256 dr0.1 lr=1.67e-03 wd=1.3e-02` |
| 8 | t02_inv_d128_e3_sc10x8-100x4_dr0.1 | 0.05972 | 7 | 25 | False | 633568 | 12.92 | `inv scales=[[10, 8], [100, 4]] d128 e3 ff256 dr0.1 lr=8.06e-04 wd=1.1e-03` |
| 9 | t15_inv_d128_e3_sc10x8-100x8_dr0 | 0.05974 | 4 | 22 | False | 831968 | 15.46 | `inv scales=[[10, 8], [100, 8]] d128 e3 ff512 dr0 lr=1.26e-03 wd=1.9e-03` |
| 10 | t16_inv_d128_e3_sc10x8_dr0 | 0.06006 | 4 | 22 | False | 829920 | 15.56 | `inv scales=[[10, 8]] d128 e3 ff512 dr0 lr=9.91e-04 wd=3.9e-04` |
| 11 | t08_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1 | 0.06022 | 9 | 27 | False | 673248 | 14.40 | `patch abs/concat pl8s8 scales=[[10, 8]] d128 e3 ff512 dr0.1 lr=8.89e-04 wd=2.1e-03` |
| 12 | t09_inv_d64_e3_sc10x16-100x8_dr0 | 0.06054 | 5 | 23 | False | 255776 | 12.49 | `inv scales=[[10, 16], [100, 8]] d64 e3 ff256 dr0 lr=2.50e-03 wd=7.5e-03` |
| 13 | t18_inv_d128_e2_sc10x8-100x4_dr0 | 0.06064 | 7 | 25 | False | 632672 | 13.35 | `inv scales=[[10, 8], [100, 4]] d128 e2 ff512 dr0 lr=2.22e-03 wd=1.2e-03` |
| 14 | t14_inv_d128_e3_sc10x8_dr0 | 0.06080 | 4 | 22 | False | 829920 | 15.46 | `inv scales=[[10, 8]] d128 e3 ff512 dr0 lr=8.54e-04 wd=5.4e-04` |
| 15 | t04_patch_abs_gate_d64_e2_pl8s8_sc10x8-100x8_dr0.1 | 0.06093 | 7 | 25 | False | 230048 | 18.34 | `patch abs/gate pl8s8 scales=[[10, 8], [100, 8]] d64 e2 ff128 dr0.1 lr=3.86e-03 wd=2.7e-02` |
| 16 | t19_inv_d128_e2_sc10x8-100x4_dr0 | 0.06105 | 7 | 25 | False | 632672 | 13.24 | `inv scales=[[10, 8], [100, 4]] d128 e2 ff512 dr0 lr=2.50e-03 wd=1.6e-04` |
| 17 | t00_patch_abs_concat_d64_e2_pl16s8_sc10x8-100x8-1000x4_dr0 | 0.06116 | 9 | 27 | False | 139296 | 10.86 | `patch abs/concat pl16s8 scales=[[10, 8], [100, 8], [1000, 4]] d64 e2 ff128 dr0 lr=5.42e-04 wd=3.7e-02` |
| 18 | t01_patch_rope_gate_d128_e3_pl16s16_sc10x8-100x4_dr0 | 0.06146 | 11 | 29 | False | 997856 | 33.82 | `patch rope/gate pl16s16 scales=[[10, 8], [100, 4]] d128 e3 ff256 dr0 lr=4.91e-03 wd=1.0e-02` |
| 19 | t06_patch_abs_gate_d64_e2_pl8s8_sc10x8-100x8-1000x4_dr0 | 0.06205 | 5 | 23 | False | 230368 | 27.31 | `patch abs/gate pl8s8 scales=[[10, 8], [100, 8], [1000, 4]] d64 e2 ff128 dr0 lr=1.18e-03 wd=5.6e-03` |
| 20 | t07_patch_abs_gate_d64_e3_pl16s8_sc10x8-100x4_dr0 | 0.06270 | 9 | 27 | False | 400864 | 31.39 | `patch abs/gate pl16s8 scales=[[10, 8], [100, 4]] d64 e3 ff256 dr0 lr=2.84e-03 wd=2.7e-04` |
| 21 | t17_inv_d128_e2_sc10x8-100x8-1000x4_dr0 | 0.06290 | 14 | 32 | False | 634720 | 13.33 | `inv scales=[[10, 8], [100, 8], [1000, 4]] d128 e2 ff512 dr0 lr=4.93e-03 wd=7.0e-04` |

Completed 21/21 trials.
