# Option 7 HPO trials (val chr6 only — test split never built)

Updated 2026-12-27 23:22:01 by `tune_opt7.py`.

| run_id | variant | eps | lam | val KL (best) | Δ vs baseline | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| t11_label_ordinal_e0.03 | label_ordinal | 0.03 | 0.0 | 0.03808 | -0.00128 | 17 | 29 | False | 37.2 | 1098 |
| t09_cdf_bce_l0.01 | cdf_bce | 0.0 | 0.01 | 0.03862 | -0.00073 | 17 | 29 | False | 37.8 | 1117 |
| t05_entropy_l0.002 | entropy | 0.0 | 0.002 | 0.03864 | -0.00072 | 17 | 29 | False | 37.1 | 1503 |
| t07_entropy_l0.01 | entropy | 0.0 | 0.01 | 0.03867 | -0.00069 | 17 | 29 | False | 37.0 | 1094 |
| t10_cdf_bce_l0.05 | cdf_bce | 0.0 | 0.05 | 0.03885 | -0.00050 | 17 | 29 | False | 37.6 | 1114 |
| t03_wasserstein_l0.2 | wasserstein | 0.0 | 0.2 | 0.03899 | -0.00037 | 15 | 27 | False | 37.5 | 1436 |
| t02_wasserstein_l0.1 | wasserstein | 0.0 | 0.1 | 0.03921 | -0.00015 | 15 | 27 | False | 37.3 | 1432 |
| t00_kl | none | 0.0 | 0.0 | 0.03936 | +0.00000 | 17 | 29 | False | 36.4 | 1486 |
| t08_cdf_bce_l0.005 | cdf_bce | 0.0 | 0.005 | 0.03936 | +0.00000 | 17 | 29 | False | 37.8 | 1117 |
| t14_tv_l0.1 | tv | 0.0 | 0.1 | 0.03939 | +0.00004 | 17 | 29 | False | 37.4 | 1075 |
| t12_label_ordinal_e0.1 | label_ordinal | 0.1 | 0.0 | 0.03945 | +0.00009 | 17 | 29 | False | 37.6 | 1106 |
| t06_entropy_l0.005 | entropy | 0.0 | 0.005 | 0.03962 | +0.00026 | 15 | 27 | False | 36.9 | 1017 |
| t01_wasserstein_l0.05 | wasserstein | 0.0 | 0.05 | 0.03973 | +0.00037 | 17 | 29 | False | 37.3 | 1510 |
| t15_sinkhorn_l0.1_t0.1 | sinkhorn | 0.0 | 0.1 | 0.03992 | +0.00057 | 17 | 29 | False | 71.2 | 2294 |
| t13_label_uniform_e0.01 | label_uniform | 0.01 | 0.0 | 0.03994 | +0.00059 | 17 | 29 | False | 37.1 | 1086 |
| t04_wasserstein_l0.5 | wasserstein | 0.0 | 0.5 | 0.04080 | +0.00144 | 17 | 29 | False | 37.5 | 1514 |

Completed 16/16 trials.
