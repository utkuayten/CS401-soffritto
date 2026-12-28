# Option 7 — distribution-aware auxiliary losses on the Soffritto BiLSTM (H1, honest protocol)

## TL;DR

- HPO opt7_9f (val chr6 only, 27 completed trials): best trial `t22_entropy_l0.002` val 0.03754 vs baseline trial 0.03821 (Δ -0.00067).
- HPO opt7_10f (val chr6 only, 16 completed trials): best trial `t11_label_ordinal_e0.03` val 0.03808 vs baseline trial 0.03936 (Δ -0.00128).
- Finals (3 seeds, raw arm): `9f loss=entropy lam=0.002` val 0.03908 ± 0.00139, test 0.04072 ± 0.00264; paired Δ vs raw baseline val -0.00024 (2/3), test -0.00024 (2/3); vs EMA baseline (val/test) val +0.00169 (0/3), test +0.00486 (0/3).
- Finals (3 seeds, raw arm): `10f loss=label_ordinal eps=0.03` val 0.03915 ± 0.00108, test 0.04186 ± 0.00239; paired Δ vs raw baseline val +0.00028 (2/3), test +0.00112 (1/3); vs EMA baseline (val/test) val +0.00217 (0/3), test +0.00650 (0/3).
- Finals (3 seeds, raw arm): `9f loss=wasserstein lam=0.1` val 0.03931 ± 0.00163, test 0.04137 ± 0.00265; paired Δ vs raw baseline val -0.00001 (1/3), test +0.00042 (1/3); vs EMA baseline (val/test) val +0.00191 (0/3), test +0.00552 (0/3).

## Protocol

- Backbone/optimiser identical to the `multiarch_hic` Soffritto baseline (`SoffrittoBiLSTM` hidden 64 / layers 4, chunk 32 with carried BiLSTM hidden state, lr 1e-3, wd 0.01, grad clip 1.0, one AdamW step per 32-bin chunk, constant LR). `train_soffritto_ext.py --variant none` reproduces the baseline trajectory bit-for-bit (smoke T1).
- Train chr1–22 \ {6, 9}; scaler fit on train chroms only; **selection / early stopping ALWAYS on plain val chr6 KL** (the metric), never on the auxiliary term; test chr9 built and evaluated ONCE at the end with the best-val checkpoint.
- HPO: val chr6 only (`--val_only`, test split never built), seed 42, short budget 60 epochs / patience 12 (early stop, min_delta 1e-5). Grid calibrated on the baseline val distribution (KL 0.0368, BCE_CDF 0.286, W1 0.028, TV 0.077, H(p) 2.211) — see `tune_opt7.py`.
- Finals: 3 seeds 42/43/44, full budget 200 epochs / patience 30 (cap non-binding), raw arm + an orthogonally tracked EMA arm (`EMAAdamW`, decay 0.9999, 1-epoch warm-up) with its own best-val checkpoint.

## Loss variants

| variant | formula (loss = ...) | grid | notes |
|---|---|---|---|
| none | KL(p‖y) = `KLDivLoss(batchmean)` | — | baseline |
| label_uniform | KL(p‖(1-ε)y + ε/16) | ε ∈ {0.01, 0.03, 0.05, 0.1} | smoothing target only |
| label_ordinal | KL(p‖(1-ε)y + ε·D y), D = 1-step neighbour diffusion on the 16-class fraction axis (0.5 to each adjacent class, boundary mass reflected) | ε ∈ {0.01, 0.03, 0.05, 0.1} | keeps ordinal structure |
| cdf_bce | KL(p‖y) + λ·mean[-(CDF_y log CDF_p + (1-CDF_y) log(1-CDF_p))] over the 15 interior thresholds | λ ∈ {0.005, 0.01, 0.05, 0.1, 0.5} | CORAL/CORN-like |
| wasserstein | KL(p‖y) + λ·W1, W1 = mean_k \|CDF_p(k) − CDF_y(k)\|, k=1..15 (= scipy W1 on class indices / 15, cost \|i−j\|/15, exact 1-D OT) | λ ∈ {0.05, 0.1, 0.5, 1.0, 2.0} | cheap exact EMD |
| sinkhorn | KL(p‖y) + λ·OT_τ(p, y), entropic OT on 16×16 cost \|i−j\|/15, linear-domain Sinkhorn 40 sweeps | λ ∈ {0.1, 0.5}, τ = 0.1 | → W1 as τ→0; redundant surrogate, kept for completeness |
| entropy | KL(p‖y) + λ·H(p), H(p) = −Σ_c p_c log p_c | λ ∈ {−0.01, 0.002, 0.01} | λ<0 = confidence penalty |
| tv | KL(p‖y) + λ·0.5‖p − y‖₁ | λ ∈ {0.05, 0.1, 0.5} | total variation |

## HPO trials (val chr6 only)

### opt7_9f — 27/27 trials completed, elapsed 87.8 min

Budget: 60 epochs cap, patience 12, seed 42. Baseline trial (`none`): val 0.03821 @ep17

| trial | variant | eps | lam | val KL | Δ vs baseline trial | best ep | epochs run | cap binding | ep sec |
|---|---|---|---|---|---|---|---|---|---|
| t22_entropy_l0.002 | entropy | 0.0 | 0.002 | 0.03754 | -0.00067 | 17 | 29 | False | 36.6 |
| t15_wasserstein_l0.1 | wasserstein | 0.0 | 0.1 | 0.03754 | -0.00067 | 17 | 29 | False | 35.3 |
| t19_sinkhorn_l0.1_t0.1 | sinkhorn | 0.0 | 0.1 | 0.03777 | -0.00044 | 17 | 29 | False | 68.7 |
| t25_tv_l0.1 | tv | 0.0 | 0.1 | 0.03793 | -0.00028 | 17 | 29 | False | 32.0 |
| t23_entropy_l0.01 | entropy | 0.0 | 0.01 | 0.03800 | -0.00021 | 17 | 29 | False | 36.7 |
| t09_cdf_bce_l0.005 | cdf_bce | 0.0 | 0.005 | 0.03809 | -0.00012 | 17 | 29 | False | 35.9 |
| t21_entropy_l-0.01 | entropy | 0.0 | -0.01 | 0.03818 | -0.00003 | 17 | 29 | False | 36.5 |
| t00_kl | none | 0.0 | 0.0 | 0.03821 | +0.00000 | 17 | 29 | False | 33.4 |
| t08_label_ordinal_e0.1 | label_ordinal | 0.1 | 0.0 | 0.03856 | +0.00035 | 17 | 29 | False | 34.8 |
| t11_cdf_bce_l0.05 | cdf_bce | 0.0 | 0.05 | 0.03880 | +0.00059 | 17 | 29 | False | 36.1 |
| t16_wasserstein_l0.5 | wasserstein | 0.0 | 0.5 | 0.03893 | +0.00072 | 17 | 29 | False | 35.3 |
| t04_label_ordinal_e0.03 | label_ordinal | 0.03 | 0.0 | 0.03905 | +0.00084 | 17 | 29 | False | 33.9 |
| t24_tv_l0.05 | tv | 0.0 | 0.05 | 0.03913 | +0.00092 | 17 | 29 | False | 31.8 |
| t01_label_uniform_e0.01 | label_uniform | 0.01 | 0.0 | 0.03919 | +0.00098 | 17 | 29 | False | 33.5 |
| t14_wasserstein_l0.05 | wasserstein | 0.0 | 0.05 | 0.03920 | +0.00099 | 17 | 29 | False | 35.5 |
| t17_wasserstein_l1 | wasserstein | 0.0 | 1.0 | 0.03924 | +0.00103 | 17 | 29 | False | 35.6 |
| t20_sinkhorn_l0.5_t0.1 | sinkhorn | 0.0 | 0.5 | 0.03935 | +0.00114 | 17 | 29 | False | 68.6 |
| t02_label_ordinal_e0.01 | label_ordinal | 0.01 | 0.0 | 0.03957 | +0.00136 | 17 | 29 | False | 34.2 |
| t06_label_ordinal_e0.05 | label_ordinal | 0.05 | 0.0 | 0.03967 | +0.00146 | 18 | 30 | False | 35.0 |
| t13_cdf_bce_l0.5 | cdf_bce | 0.0 | 0.5 | 0.03981 | +0.00160 | 17 | 29 | False | 35.9 |
| t10_cdf_bce_l0.01 | cdf_bce | 0.0 | 0.01 | 0.04085 | +0.00264 | 17 | 29 | False | 35.9 |
| t12_cdf_bce_l0.1 | cdf_bce | 0.0 | 0.1 | 0.04113 | +0.00292 | 17 | 29 | False | 36.2 |
| t26_tv_l0.5 | tv | 0.0 | 0.5 | 0.04114 | +0.00293 | 17 | 29 | False | 31.9 |
| t18_wasserstein_l2 | wasserstein | 0.0 | 2.0 | 0.04188 | +0.00367 | 19 | 31 | False | 36.7 |
| t03_label_uniform_e0.03 | label_uniform | 0.03 | 0.0 | 0.04497 | +0.00676 | 17 | 29 | False | 33.7 |
| t05_label_uniform_e0.05 | label_uniform | 0.05 | 0.0 | 0.05016 | +0.01195 | 25 | 37 | False | 33.8 |
| t07_label_uniform_e0.1 | label_uniform | 0.1 | 0.0 | 0.06356 | +0.02535 | 17 | 29 | False | 34.7 |

Best per variant: entropy: 0.03754 (t22_entropy_l0.002); wasserstein: 0.03754 (t15_wasserstein_l0.1); sinkhorn: 0.03777 (t19_sinkhorn_l0.1_t0.1); tv: 0.03793 (t25_tv_l0.1); cdf_bce: 0.03809 (t09_cdf_bce_l0.005); none: 0.03821 (t00_kl); label_ordinal: 0.03856 (t08_label_ordinal_e0.1); label_uniform: 0.03919 (t01_label_uniform_e0.01)

### opt7_10f — 16/16 trials completed, elapsed 81.8 min

Budget: 60 epochs cap, patience 12, seed 42. Baseline trial (`none`): val 0.03936 @ep17

| trial | variant | eps | lam | val KL | Δ vs baseline trial | best ep | epochs run | cap binding | ep sec |
|---|---|---|---|---|---|---|---|---|---|
| t11_label_ordinal_e0.03 | label_ordinal | 0.03 | 0.0 | 0.03808 | -0.00128 | 17 | 29 | False | 37.2 |
| t09_cdf_bce_l0.01 | cdf_bce | 0.0 | 0.01 | 0.03862 | -0.00073 | 17 | 29 | False | 37.8 |
| t05_entropy_l0.002 | entropy | 0.0 | 0.002 | 0.03864 | -0.00072 | 17 | 29 | False | 37.1 |
| t07_entropy_l0.01 | entropy | 0.0 | 0.01 | 0.03867 | -0.00069 | 17 | 29 | False | 37.0 |
| t10_cdf_bce_l0.05 | cdf_bce | 0.0 | 0.05 | 0.03885 | -0.00050 | 17 | 29 | False | 37.6 |
| t03_wasserstein_l0.2 | wasserstein | 0.0 | 0.2 | 0.03899 | -0.00037 | 15 | 27 | False | 37.5 |
| t02_wasserstein_l0.1 | wasserstein | 0.0 | 0.1 | 0.03921 | -0.00015 | 15 | 27 | False | 37.3 |
| t00_kl | none | 0.0 | 0.0 | 0.03936 | +0.00000 | 17 | 29 | False | 36.4 |
| t08_cdf_bce_l0.005 | cdf_bce | 0.0 | 0.005 | 0.03936 | +0.00000 | 17 | 29 | False | 37.8 |
| t14_tv_l0.1 | tv | 0.0 | 0.1 | 0.03939 | +0.00004 | 17 | 29 | False | 37.4 |
| t12_label_ordinal_e0.1 | label_ordinal | 0.1 | 0.0 | 0.03945 | +0.00009 | 17 | 29 | False | 37.6 |
| t06_entropy_l0.005 | entropy | 0.0 | 0.005 | 0.03962 | +0.00026 | 15 | 27 | False | 36.9 |
| t01_wasserstein_l0.05 | wasserstein | 0.0 | 0.05 | 0.03973 | +0.00037 | 17 | 29 | False | 37.3 |
| t15_sinkhorn_l0.1_t0.1 | sinkhorn | 0.0 | 0.1 | 0.03992 | +0.00057 | 17 | 29 | False | 71.2 |
| t13_label_uniform_e0.01 | label_uniform | 0.01 | 0.0 | 0.03994 | +0.00059 | 17 | 29 | False | 37.1 |
| t04_wasserstein_l0.5 | wasserstein | 0.0 | 0.5 | 0.04080 | +0.00144 | 17 | 29 | False | 37.5 |

Best per variant: label_ordinal: 0.03808 (t11_label_ordinal_e0.03); cdf_bce: 0.03862 (t09_cdf_bce_l0.01); entropy: 0.03864 (t05_entropy_l0.002); wasserstein: 0.03899 (t03_wasserstein_l0.2); none: 0.03936 (t00_kl); tv: 0.03939 (t14_tv_l0.1); sinkhorn: 0.03992 (t15_sinkhorn_l0.1_t0.1); label_uniform: 0.03994 (t13_label_uniform_e0.01)

## Finals (3 seeds, 200 epochs / patience 30, honest protocol)

| run_id | nf | seed | config | arm | val KL | test KL | val Sp | test Sp | best ep | epochs run | cap | wall s | peak mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_opt7_entropy_0.002_9f_s42 | 9 | 42 | loss=entropy lam=0.002 | raw | 0.03754 | 0.04105 | 0.9413 | 0.9300 | 17 | 47 | False | 2150 | peak RSS 1136 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_9f_s42 | 9 | 42 | loss=entropy lam=0.002 | ema0.9999 | 0.03602 | 0.03557 | 0.9428 | 0.9340 | 21 | 47 | False | 2150 | peak RSS 1136 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_9f_s43 | 9 | 43 | loss=entropy lam=0.002 | raw | 0.03949 | 0.03792 | 0.9394 | 0.9325 | 15 | 45 | False | 2282 | peak RSS 859 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_9f_s43 | 9 | 43 | loss=entropy lam=0.002 | ema0.9999 | 0.03822 | 0.03555 | 0.9402 | 0.9328 | 22 | 45 | False | 2282 | peak RSS 859 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_9f_s44 | 9 | 44 | loss=entropy lam=0.002 | raw | 0.04022 | 0.04317 | 0.9393 | 0.9244 | 12 | 42 | False | 2164 | peak RSS 854 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_9f_s44 | 9 | 44 | loss=entropy lam=0.002 | ema0.9999 | 0.03802 | 0.03572 | 0.9408 | 0.9334 | 19 | 42 | False | 2164 | peak RSS 854 MB; peak mps_driver_allocated 172 MB |
| az_opt7_w1_0.1_9f_s42 | 9 | 42 | loss=wasserstein lam=0.1 | raw | 0.03754 | 0.04124 | 0.9410 | 0.9308 | 17 | 47 | False | 2179 | peak RSS 1171 MB; peak mps_driver_allocated 173 MB |
| az_opt7_w1_0.1_9f_s42 | 9 | 42 | loss=wasserstein lam=0.1 | ema0.9999 | 0.03641 | 0.03550 | 0.9423 | 0.9341 | 22 | 47 | False | 2179 | peak RSS 1171 MB; peak mps_driver_allocated 173 MB |
| az_opt7_w1_0.1_9f_s43 | 9 | 43 | loss=wasserstein lam=0.1 | raw | 0.03962 | 0.03879 | 0.9396 | 0.9308 | 15 | 45 | False | 2291 | peak RSS 870 MB; peak mps_driver_allocated 173 MB |
| az_opt7_w1_0.1_9f_s43 | 9 | 43 | loss=wasserstein lam=0.1 | ema0.9999 | 0.03801 | 0.03565 | 0.9406 | 0.9331 | 22 | 45 | False | 2291 | peak RSS 870 MB; peak mps_driver_allocated 173 MB |
| az_opt7_w1_0.1_9f_s44 | 9 | 44 | loss=wasserstein lam=0.1 | raw | 0.04076 | 0.04408 | 0.9394 | 0.9229 | 12 | 42 | False | 2181 | peak RSS 884 MB; peak mps_driver_allocated 173 MB |
| az_opt7_w1_0.1_9f_s44 | 9 | 44 | loss=wasserstein lam=0.1 | ema0.9999 | 0.03851 | 0.03581 | 0.9397 | 0.9331 | 18 | 42 | False | 2181 | peak RSS 884 MB; peak mps_driver_allocated 173 MB |
| az_opt7_entropy_0.002_10f_s42 | 10 | 42 | loss=entropy lam=0.002 | raw | 0.03864 | 0.04479 | 0.9412 | 0.9284 | 17 | 47 | False | 2259 | peak RSS 854 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_10f_s42 | 10 | 42 | loss=entropy lam=0.002 | ema0.9999 | 0.03689 | 0.03593 | 0.9418 | 0.9341 | 20 | 47 | False | 2259 | peak RSS 854 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_10f_s43 | 10 | 43 | loss=entropy lam=0.002 | raw | 0.03866 | 0.04167 | 0.9410 | 0.9290 | 15 | 45 | False | 2069 | peak RSS 940 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_10f_s43 | 10 | 43 | loss=entropy lam=0.002 | ema0.9999 | 0.03667 | 0.03540 | 0.9425 | 0.9342 | 20 | 45 | False | 2069 | peak RSS 940 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_10f_s44 | 10 | 44 | loss=entropy lam=0.002 | raw | 0.04063 | 0.03980 | 0.9392 | 0.9264 | 12 | 42 | False | 1981 | peak RSS 935 MB; peak mps_driver_allocated 172 MB |
| az_opt7_entropy_0.002_10f_s44 | 10 | 44 | loss=entropy lam=0.002 | ema0.9999 | 0.03699 | 0.03464 | 0.9411 | 0.9341 | 20 | 42 | False | 1981 | peak RSS 935 MB; peak mps_driver_allocated 172 MB |
| az_opt7_label_ordinal_0.03_10f_s42 | 10 | 42 | loss=label_ordinal eps=0.03 | raw | 0.03808 | 0.04372 | 0.9408 | 0.9284 | 17 | 47 | False | 2267 | peak RSS 856 MB; peak mps_driver_allocated 171 MB |
| az_opt7_label_ordinal_0.03_10f_s42 | 10 | 42 | loss=label_ordinal eps=0.03 | ema0.9999 | 0.03663 | 0.03757 | 0.9425 | 0.9326 | 25 | 47 | False | 2267 | peak RSS 856 MB; peak mps_driver_allocated 171 MB |
| az_opt7_label_ordinal_0.03_10f_s43 | 10 | 43 | loss=label_ordinal eps=0.03 | raw | 0.04025 | 0.03916 | 0.9398 | 0.9325 | 15 | 45 | False | 2070 | peak RSS 946 MB; peak mps_driver_allocated 171 MB |
| az_opt7_label_ordinal_0.03_10f_s43 | 10 | 43 | loss=label_ordinal eps=0.03 | ema0.9999 | 0.03680 | 0.03464 | 0.9421 | 0.9352 | 21 | 45 | False | 2070 | peak RSS 946 MB; peak mps_driver_allocated 171 MB |
| az_opt7_label_ordinal_0.03_10f_s44 | 10 | 44 | loss=label_ordinal eps=0.03 | raw | 0.03913 | 0.04270 | 0.9391 | 0.9277 | 23 | 53 | False | 2288 | peak RSS 933 MB; peak mps_driver_allocated 171 MB |
| az_opt7_label_ordinal_0.03_10f_s44 | 10 | 44 | loss=label_ordinal eps=0.03 | ema0.9999 | 0.03712 | 0.03500 | 0.9412 | 0.9335 | 20 | 53 | False | 2288 | peak RSS 933 MB; peak mps_driver_allocated 171 MB |

### Grouped (mean ± sd over seeds) + paired deltas

| nf | config | arm | n | val KL | test KL | paired Δ val vs ref baseline | paired Δ test vs ref baseline | Δ vs teacher (val / test) |
|---|---|---|---|---|---|---|---|---|
| 10f | loss=entropy lam=0.002 | ema0.9999 | 3 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | -0.00013 ± 0.00027 (2/3) | -0.00004 ± 0.00047 (2/3) | -0.00002 / -0.00351 |
| 10f | loss=entropy lam=0.002 | raw | 3 | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | +0.00044 ± 0.00101 (1/3) | +0.00135 ± 0.00128 (1/3) | +0.00244 / +0.00326 |
| 10f | loss=label_ordinal eps=0.03 | ema0.9999 | 3 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | -0.00013 ± 0.00049 (1/3) | +0.00037 ± 0.00102 (2/3) | -0.00002 / -0.00310 |
| 10f | loss=label_ordinal eps=0.03 | raw | 3 | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | +0.00028 ± 0.00197 (2/3) | +0.00112 ± 0.00159 (1/3) | +0.00228 / +0.00303 |
| 9f | loss=entropy lam=0.002 | ema0.9999 | 3 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | +0.00002 ± 0.00084 (1/3) | -0.00024 ± 0.00040 (2/3) | +0.00055 / -0.00322 |
| 9f | loss=entropy lam=0.002 | raw | 3 | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | -0.00024 ± 0.00038 (2/3) | -0.00024 ± 0.00116 (2/3) | +0.00221 / +0.00189 |
| 9f | loss=wasserstein lam=0.1 | ema0.9999 | 3 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | +0.00024 ± 0.00058 (1/3) | -0.00020 ± 0.00042 (2/3) | +0.00077 / -0.00318 |
| 9f | loss=wasserstein lam=0.1 | raw | 3 | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | -0.00001 ± 0.00061 (1/3) | +0.00042 ± 0.00150 (1/3) | +0.00244 / +0.00254 |

Reference baselines (3 seeds, same rows): raw Soffritto 9f val 0.03932 ± 0.00102 / test 0.04096 ± 0.00219; 10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171; EMA Soffritto 9f 0.03740 ± 0.00060 / 0.03585 ± 0.00031; 10f 0.03698 ± 0.00030 / 0.03536 ± 0.00058; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883. The reference baseline for the raw arm is the raw Soffritto baseline (paired, same seed/nf); for the ema arm it is the EMA baseline.

### Stability / invariants

- Invariants: 29/29 PASS (`runs/archzoo/_smoke/opt78/smoke_opt78_invariants.json`): variant=none == kl_loss exactly; λ=0 / ε=0 reduce to KL exactly; smoothed targets sum to 1; W1 == scipy/15; Sinkhorn→W1 as τ→0; finite grads all variants; baseline trajectory reproduced; same-seed determinism; reload Δ = 0; λ=0 / ε=0 trainer runs == baseline trajectory.
- Non-finite val KL entries in finals: 0. Reload deltas: max 0.00e+00.
- Cap binding in finals: 0/12 runs; best epochs: [12, 12, 12, 15, 15, 15, 15, 17, 17, 17, 17, 23].
- Throughput/memory (probe, 400 chunks/epoch): single process 20.5 ms/chunk; 5 concurrent 19.8 ms/chunk (≈6× aggregate); 8 concurrent 33.3 ms/chunk (no gain, CPU-dispatch bound); ~700 MB RSS per process; full-budget final run ≈ 47 epochs × ~30 s ≈ 25 min single-process.


## Verdict — light final-report rows (all 3-seed finals, raw arms + EMA arms)

Reference points: raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883; GATxSoffritto 9f 0.05632 / 0.05679, 10f 0.05799 / 0.05546 (val chr6 / test chr9 KL).

| candidate | inputs / features | arm | val KL | test KL | verdict |
|---|---|---|---|---|---|
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | ema0.9999 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | beats EMA Soffritto 10f on val & test (means); below the frozen teacher on val & test |
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | raw | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | ema0.9999 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | no gain vs its EMA baseline (not better on both splits); below the frozen teacher on val & test |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | raw | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | ema0.9999 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | raw | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | beats raw Soffritto 9f on val & test (means), not EMA/stack |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | ema0.9999 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | raw | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | no gain vs its raw baseline (not better on both splits) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 10f node features | raw | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | no gain vs its same-budget GAT none baseline (not better on both splits) |
| Option 8B: none | none · 10f node features | raw | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference row (GAT none, 200 epochs) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 9f node features | raw | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | beats its same-budget GAT none baseline on val & test (means); still far above EMA / stack / teacher |
| Option 8B: none | none · 9f node features | raw | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference row (GAT none, 200 epochs) |

