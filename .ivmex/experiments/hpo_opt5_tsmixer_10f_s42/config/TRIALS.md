# tsmixer HPO trials (Option 5; val chr6 only — test chr9 never built)

Updated 2026-12-28 05:33:51 by `tune_opt5.py`.

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | ep s | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t12_d256_e4_S128_dr0.1_nnone | 0.04509 | 118 | 120 | True | 285400 | 0.77 | `S128 d256 e4 dr0.1 n=none lr=9.36e-04 wd=1.1e-03` |
| 2 | t11_d256_e4_S128_dr0.1_nnone | 0.04552 | 107 | 120 | True | 285400 | 1.80 | `S128 d256 e4 dr0.1 n=none lr=1.01e-03 wd=4.3e-04` |
| 3 | t09_d256_e4_S128_dr0.1_nnone | 0.04633 | 113 | 120 | True | 285400 | 1.92 | `S128 d256 e4 dr0.1 n=none lr=1.38e-03 wd=2.8e-03` |
| 4 | t13_d256_e4_S128_dr0.2_nnone | 0.04989 | 94 | 119 | False | 285400 | 0.61 | `S128 d256 e4 dr0.2 n=none lr=6.97e-04 wd=1.5e-04` |
| 5 | t15_d256_e4_S256_dr0.1_nnone | 0.05032 | 118 | 120 | True | 548056 | 0.33 | `S256 d256 e4 dr0.1 n=none lr=1.61e-03 wd=1.2e-04` |
| 6 | t05_d64_e6_S512_dr0_nnone | 0.05108 | 108 | 120 | True | 404972 | 0.60 | `S512 d64 e6 dr0 n=none lr=4.03e-03 wd=1.5e-04` |
| 7 | t07_d64_e4_S256_dr0.1_nnone | 0.05140 | 87 | 112 | False | 137944 | 1.04 | `S256 d64 e4 dr0.1 n=none lr=3.92e-03 wd=9.5e-03` |
| 8 | t01_d64_e6_S128_dr0.1_nlayer | 0.05270 | 119 | 120 | True | 109412 | 2.83 | `S128 d64 e6 dr0.1 n=layer lr=4.08e-04 wd=1.7e-03` |
| 9 | t14_d256_e4_S256_dr0.1_nnone | 0.05278 | 115 | 120 | True | 548056 | 0.32 | `S256 d256 e4 dr0.1 n=none lr=3.54e-04 wd=1.0e-03` |
| 10 | t00_d128_e4_S512_dr0_nnone | 0.05476 | 52 | 77 | False | 537816 | 0.48 | `S512 d128 e4 dr0 n=none lr=2.43e-03 wd=1.6e-04` |
| 11 | t02_d256_e4_S256_dr0.1_nnone | 0.05494 | 50 | 75 | False | 548056 | 1.12 | `S256 d256 e4 dr0.1 n=none lr=3.62e-03 wd=5.2e-02` |
| 12 | t04_d128_e4_S512_dr0.1_nnone | 0.05559 | 84 | 109 | False | 537816 | 0.56 | `S512 d128 e4 dr0.1 n=none lr=1.32e-03 wd=5.0e-03` |
| 13 | t08_d64_e4_S128_dr0.1_nlayer | 0.05604 | 119 | 120 | True | 73000 | 2.27 | `S128 d64 e4 dr0.1 n=layer lr=5.98e-04 wd=4.5e-03` |
| 14 | t10_d256_e4_S512_dr0_nlayer | 0.05838 | 115 | 120 | True | 1077544 | 0.58 | `S512 d256 e4 dr0 n=layer lr=2.96e-03 wd=9.0e-04` |
| 15 | t03_d128_e2_S512_dr0.1_nlayer | 0.06434 | 100 | 120 | True | 271084 | 0.44 | `S512 d128 e2 dr0.1 n=layer lr=3.97e-03 wd=1.7e-04` |
| 16 | t06_d256_e4_S512_dr0_nlayer | 0.06516 | 102 | 120 | True | 1077544 | 0.70 | `S512 d256 e4 dr0 n=layer lr=6.00e-04 wd=6.5e-03` |

Completed 16/16 trials.
