# Option 7 HPO trials (val chr6 only — test split never built)

Updated 2026-12-27 22:00:09 by `tune_opt7.py`.

| run_id | variant | eps | lam | val KL (best) | Δ vs baseline | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| t22_entropy_l0.002 | entropy | 0.0 | 0.002 | 0.03754 | -0.00067 | 17 | 29 | False | 36.6 | 1085 |
| t15_wasserstein_l0.1 | wasserstein | 0.0 | 0.1 | 0.03754 | -0.00067 | 17 | 29 | False | 35.3 | 1052 |
| t19_sinkhorn_l0.1_t0.1 | sinkhorn | 0.0 | 0.1 | 0.03777 | -0.00044 | 17 | 29 | False | 68.7 | 1974 |
| t25_tv_l0.1 | tv | 0.0 | 0.1 | 0.03793 | -0.00028 | 17 | 29 | False | 32.0 | 970 |
| t23_entropy_l0.01 | entropy | 0.0 | 0.01 | 0.03800 | -0.00021 | 17 | 29 | False | 36.7 | 1085 |
| t09_cdf_bce_l0.005 | cdf_bce | 0.0 | 0.005 | 0.03809 | -0.00012 | 17 | 29 | False | 35.9 | 1058 |
| t21_entropy_l-0.01 | entropy | 0.0 | -0.01 | 0.03818 | -0.00003 | 17 | 29 | False | 36.5 | 1079 |
| t00_kl | none | 0.0 | 0.0 | 0.03821 | +0.00000 | 17 | 29 | False | 33.4 | 1044 |
| t08_label_ordinal_e0.1 | label_ordinal | 0.1 | 0.0 | 0.03856 | +0.00035 | 17 | 29 | False | 34.8 | 1026 |
| t11_cdf_bce_l0.05 | cdf_bce | 0.0 | 0.05 | 0.03880 | +0.00059 | 17 | 29 | False | 36.1 | 1071 |
| t16_wasserstein_l0.5 | wasserstein | 0.0 | 0.5 | 0.03893 | +0.00072 | 17 | 29 | False | 35.3 | 1051 |
| t04_label_ordinal_e0.03 | label_ordinal | 0.03 | 0.0 | 0.03905 | +0.00084 | 17 | 29 | False | 33.9 | 1063 |
| t24_tv_l0.05 | tv | 0.0 | 0.05 | 0.03913 | +0.00092 | 17 | 29 | False | 31.8 | 967 |
| t01_label_uniform_e0.01 | label_uniform | 0.01 | 0.0 | 0.03919 | +0.00098 | 17 | 29 | False | 33.5 | 1051 |
| t14_wasserstein_l0.05 | wasserstein | 0.0 | 0.05 | 0.03920 | +0.00099 | 17 | 29 | False | 35.5 | 1057 |
| t17_wasserstein_l1 | wasserstein | 0.0 | 1.0 | 0.03924 | +0.00103 | 17 | 29 | False | 35.6 | 1071 |
| t20_sinkhorn_l0.5_t0.1 | sinkhorn | 0.0 | 0.5 | 0.03935 | +0.00114 | 17 | 29 | False | 68.6 | 1968 |
| t02_label_ordinal_e0.01 | label_ordinal | 0.01 | 0.0 | 0.03957 | +0.00136 | 17 | 29 | False | 34.2 | 1071 |
| t06_label_ordinal_e0.05 | label_ordinal | 0.05 | 0.0 | 0.03967 | +0.00146 | 18 | 30 | False | 35.0 | 1069 |
| t13_cdf_bce_l0.5 | cdf_bce | 0.0 | 0.5 | 0.03981 | +0.00160 | 17 | 29 | False | 35.9 | 1072 |
| t10_cdf_bce_l0.01 | cdf_bce | 0.0 | 0.01 | 0.04085 | +0.00264 | 17 | 29 | False | 35.9 | 1059 |
| t12_cdf_bce_l0.1 | cdf_bce | 0.0 | 0.1 | 0.04113 | +0.00292 | 17 | 29 | False | 36.2 | 1079 |
| t26_tv_l0.5 | tv | 0.0 | 0.5 | 0.04114 | +0.00293 | 17 | 29 | False | 31.9 | 957 |
| t18_wasserstein_l2 | wasserstein | 0.0 | 2.0 | 0.04188 | +0.00367 | 19 | 31 | False | 36.7 | 1162 |
| t03_label_uniform_e0.03 | label_uniform | 0.03 | 0.0 | 0.04497 | +0.00676 | 17 | 29 | False | 33.7 | 1053 |
| t05_label_uniform_e0.05 | label_uniform | 0.05 | 0.0 | 0.05016 | +0.01195 | 25 | 37 | False | 33.8 | 1328 |
| t07_label_uniform_e0.1 | label_uniform | 0.1 | 0.0 | 0.06356 | +0.02535 | 17 | 29 | False | 34.7 | 1020 |

Completed 27/27 trials.
