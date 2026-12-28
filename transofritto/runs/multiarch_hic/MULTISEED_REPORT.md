# H1 multi-seed suite — results report (multiarch_hic, seeds 42/43/44)

Generated 2026-12-24 09:04:55 from saved `metrics.json` / `summary.json` (no numbers from memory).

**Run matrix (36 runs total):**
- `soffritto`: 9f plain × {42,43,44}, 10f plain × {42,43,44} → 6 runs
- `autoformer` / `itransformer` / `patchtst` each: 9f plain × 3, 10f plain × 3, 10f teacher_history × 3, **9f teacher_history × seed 42 only** → 10 runs each (30)
- **9f teacher_history is seed-42 only** (supplementary datapoint; not run for seeds 43/44 by design — the teacher-history comparison is 10f teacher vs 10f plain, 3 seeds).
- Honest protocol unchanged: train chr1–22\{6,9}, train-only scalers, select/early-stop on val chr6, test chr9 once with best-val checkpoint; `HiC` (eig100) as 10th input for 10f; tuned Autoformer (dropout 0.0); budgets Soffritto 200/30, Autoformer 150/25, iTransformer 150/25, PatchTST 100/20; batch 128 / chunk 32; sequential, caffeinate.
- Seeds 43/44 launched 2026-12-23 21:19:13 → 2026-12-24 08:57:18 = **11 h 38 min** for 22 runs (all rc=0, 0 failures, `git=2e5cd26 dirty=false`). Seed-42 runs: 2026-12-23 (7 h 01 min first pass + 47 min tuned Autoformer re-runs).
- Verified: 36 run dirs, 36 `metrics.json`, 36 `.ivmex/experiments/mh_*/` records (`status=completed`, `val_reload_check_abs_delta=0.0`, no NaN); **cap binding 0/36** (every run early-stopped on val chr6 patience).

## 1. Per-run results (all 36)

| run_id | arch | nf | mode | val chr6 KL | val Sp | best ep | run/cap | test chr9 KL | test Sp | runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | soffritto | 9 | plain | 0.03821 | 0.9393 | 17 | 47/200 | 0.04230 | 0.9290 | 20.9 min |
| mh_soffritto_9f_plain_s43 | soffritto | 9 | plain | 0.03952 | 0.9390 | 15 | 45/200 | 0.03843 | 0.9313 | 24.0 min |
| mh_soffritto_9f_plain_s44 | soffritto | 9 | plain | 0.04022 | 0.9390 | 12 | 42/200 | 0.04214 | 0.9260 | 22.4 min |
| mh_soffritto_10f_plain_s42 | soffritto | 10 | plain | 0.03936 | 0.9389 | 17 | 47/200 | 0.04270 | 0.9288 | 21.4 min |
| mh_soffritto_10f_plain_s43 | soffritto | 10 | plain | 0.03775 | 0.9418 | 15 | 45/200 | 0.03957 | 0.9327 | 23.9 min |
| mh_soffritto_10f_plain_s44 | soffritto | 10 | plain | 0.03951 | 0.9399 | 16 | 46/200 | 0.03993 | 0.9311 | 24.5 min |
| mh_autoformer_9f_plain_s42 | autoformer | 9 | plain | 0.16421 | 0.8218 | 8 | 33/150 | 0.16838 | 0.7985 | 11.5 min |
| mh_autoformer_9f_plain_s43 | autoformer | 9 | plain | 0.19305 | 0.7947 | 13 | 38/150 | 0.24179 | 0.7479 | 13.2 min |
| mh_autoformer_9f_plain_s44 | autoformer | 9 | plain | 0.16803 | 0.8139 | 9 | 34/150 | 0.19754 | 0.7707 | 11.8 min |
| mh_autoformer_9f_teacher_s42 | autoformer | 9 | teacher_history | 0.15666 | 0.8303 | 3 | 28/150 | 0.16762 | 0.7990 | 10.8 min |
| mh_autoformer_10f_plain_s42 | autoformer | 10 | plain | 0.17810 | 0.7973 | 4 | 29/150 | 0.18063 | 0.7736 | 10.1 min |
| mh_autoformer_10f_plain_s43 | autoformer | 10 | plain | 0.16236 | 0.8084 | 12 | 37/150 | 0.17204 | 0.7917 | 14.1 min |
| mh_autoformer_10f_plain_s44 | autoformer | 10 | plain | 0.15607 | 0.8320 | 9 | 34/150 | 0.17872 | 0.8000 | 14.2 min |
| mh_autoformer_10f_teacher_s42 | autoformer | 10 | teacher_history | 0.13134 | 0.8496 | 13 | 38/150 | 0.13837 | 0.8388 | 14.5 min |
| mh_autoformer_10f_teacher_s43 | autoformer | 10 | teacher_history | 0.19460 | 0.7806 | 2 | 27/150 | 0.19169 | 0.7730 | 12.9 min |
| mh_autoformer_10f_teacher_s44 | autoformer | 10 | teacher_history | 0.15323 | 0.8397 | 6 | 31/150 | 0.15044 | 0.8283 | 13.8 min |
| mh_itransformer_9f_plain_s42 | itransformer | 9 | plain | 0.06625 | 0.9112 | 26 | 51/150 | 0.08205 | 0.8835 | 16.3 min |
| mh_itransformer_9f_plain_s43 | itransformer | 9 | plain | 0.06650 | 0.9117 | 60 | 85/150 | 0.08409 | 0.8809 | 30.6 min |
| mh_itransformer_9f_plain_s44 | itransformer | 9 | plain | 0.06772 | 0.9111 | 44 | 69/150 | 0.07855 | 0.8865 | 23.2 min |
| mh_itransformer_9f_teacher_s42 | itransformer | 9 | teacher_history | 0.06225 | 0.9209 | 29 | 54/150 | 0.06504 | 0.9027 | 21.2 min |
| mh_itransformer_10f_plain_s42 | itransformer | 10 | plain | 0.06877 | 0.9091 | 29 | 54/150 | 0.08843 | 0.8770 | 17.4 min |
| mh_itransformer_10f_plain_s43 | itransformer | 10 | plain | 0.07277 | 0.9058 | 31 | 56/150 | 0.09371 | 0.8696 | 19.5 min |
| mh_itransformer_10f_plain_s44 | itransformer | 10 | plain | 0.06900 | 0.9104 | 37 | 62/150 | 0.09252 | 0.8711 | 21.2 min |
| mh_itransformer_10f_teacher_s42 | itransformer | 10 | teacher_history | 0.06114 | 0.9230 | 29 | 54/150 | 0.06595 | 0.9039 | 21.1 min |
| mh_itransformer_10f_teacher_s43 | itransformer | 10 | teacher_history | 0.05939 | 0.9219 | 57 | 82/150 | 0.06387 | 0.9022 | 34.0 min |
| mh_itransformer_10f_teacher_s44 | itransformer | 10 | teacher_history | 0.05963 | 0.9238 | 41 | 66/150 | 0.06379 | 0.9039 | 27.8 min |
| mh_patchtst_9f_plain_s42 | patchtst | 9 | plain | 0.08349 | 0.8775 | 15 | 35/100 | 0.08641 | 0.8514 | 35.7 min |
| mh_patchtst_9f_plain_s43 | patchtst | 9 | plain | 0.08416 | 0.8767 | 25 | 45/100 | 0.08816 | 0.8490 | 50.0 min |
| mh_patchtst_9f_plain_s44 | patchtst | 9 | plain | 0.08309 | 0.8794 | 37 | 57/100 | 0.08628 | 0.8525 | 61.7 min |
| mh_patchtst_9f_teacher_s42 | patchtst | 9 | teacher_history | 0.06002 | 0.9237 | 41 | 61/100 | 0.06391 | 0.9037 | 67.8 min |
| mh_patchtst_10f_plain_s42 | patchtst | 10 | plain | 0.08126 | 0.8812 | 47 | 67/100 | 0.08421 | 0.8548 | 74.9 min |
| mh_patchtst_10f_plain_s43 | patchtst | 10 | plain | 0.08297 | 0.8800 | 18 | 38/100 | 0.08503 | 0.8538 | 45.5 min |
| mh_patchtst_10f_plain_s44 | patchtst | 10 | plain | 0.08369 | 0.8758 | 7 | 27/100 | 0.08658 | 0.8511 | 33.3 min |
| mh_patchtst_10f_teacher_s42 | patchtst | 10 | teacher_history | 0.05850 | 0.9229 | 16 | 36/100 | 0.06416 | 0.9012 | 44.5 min |
| mh_patchtst_10f_teacher_s43 | patchtst | 10 | teacher_history | 0.05835 | 0.9249 | 42 | 62/100 | 0.06524 | 0.9022 | 81.6 min |
| mh_patchtst_10f_teacher_s44 | patchtst | 10 | teacher_history | 0.05867 | 0.9223 | 52 | 72/100 | 0.06346 | 0.9033 | 93.8 min |

## 2. Mean ± sample sd across seeds (seeds 42/43/44; 9f teacher = seed 42 only)

| arch | nf | mode | n seeds | val chr6 KL | val Sp | test chr9 KL | test Sp | test MAE | test Wass | test KS | best ep | epochs run | cap binding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soffritto | 9 | plain | 3 [42, 43, 44] | 0.03932 ± 0.00102 | 0.9391 ± 0.0002 | 0.04096 ± 0.00219 | 0.9288 ± 0.0027 | 0.00995 ± 0.00025 | 0.442 ± 0.011 | 0.2795 ± 0.0016 | 14.7 | 44.7 | 0/3 |
| soffritto | 10 | plain | 3 [42, 43, 44] | 0.03887 ± 0.00098 | 0.9402 ± 0.0015 | 0.04073 ± 0.00171 | 0.9309 ± 0.0020 | 0.00996 ± 0.00012 | 0.435 ± 0.001 | 0.2777 ± 0.0004 | 16.0 | 46.0 | 0/3 |
| autoformer | 9 | plain | 3 [42, 43, 44] | 0.17509 ± 0.01567 | 0.8101 ± 0.0139 | 0.20257 ± 0.03696 | 0.7724 ± 0.0254 | 0.02497 ± 0.00240 | 1.133 ± 0.088 | 0.3135 ± 0.0050 | 10.0 | 35.0 | 0/3 |
| autoformer | 9 | teacher_history | 1 [42] | 0.15666 ± 0.00000 | 0.8303 ± 0.0000 | 0.16762 ± 0.00000 | 0.7990 ± 0.0000 | 0.02275 ± 0.00000 | 1.125 ± 0.000 | 0.3353 ± 0.0000 | 3.0 | 28.0 | 0/1 |
| autoformer | 10 | plain | 3 [42, 43, 44] | 0.16551 ± 0.01135 | 0.8126 ± 0.0177 | 0.17713 ± 0.00451 | 0.7884 ± 0.0135 | 0.02355 ± 0.00046 | 1.077 ± 0.052 | 0.3152 ± 0.0048 | 8.3 | 33.3 | 0/3 |
| autoformer | 10 | teacher_history | 3 [42, 43, 44] | 0.15972 ± 0.03212 | 0.8233 ± 0.0373 | 0.16017 ± 0.02796 | 0.8134 ± 0.0354 | 0.02229 ± 0.00250 | 1.032 ± 0.127 | 0.3268 ± 0.0056 | 7.0 | 32.0 | 0/3 |
| itransformer | 9 | plain | 3 [42, 43, 44] | 0.06682 ± 0.00078 | 0.9113 ± 0.0003 | 0.08156 ± 0.00280 | 0.8836 ± 0.0028 | 0.01462 ± 0.00013 | 0.636 ± 0.013 | 0.2960 ± 0.0021 | 43.3 | 68.3 | 0/3 |
| itransformer | 9 | teacher_history | 1 [42] | 0.06225 ± 0.00000 | 0.9209 ± 0.0000 | 0.06504 ± 0.00000 | 0.9027 ± 0.0000 | 0.01317 ± 0.00000 | 0.590 ± 0.000 | 0.2958 ± 0.0000 | 29.0 | 54.0 | 0/1 |
| itransformer | 10 | plain | 3 [42, 43, 44] | 0.07018 ± 0.00225 | 0.9084 ± 0.0024 | 0.09155 ± 0.00277 | 0.8726 ± 0.0039 | 0.01545 ± 0.00015 | 0.687 ± 0.013 | 0.3043 ± 0.0038 | 32.3 | 57.3 | 0/3 |
| itransformer | 10 | teacher_history | 3 [42, 43, 44] | 0.06005 ± 0.00095 | 0.9229 ± 0.0009 | 0.06454 ± 0.00123 | 0.9033 ± 0.0009 | 0.01303 ± 0.00015 | 0.579 ± 0.010 | 0.2916 ± 0.0025 | 42.3 | 67.3 | 0/3 |
| patchtst | 9 | plain | 3 [42, 43, 44] | 0.08358 ± 0.00054 | 0.8778 ± 0.0014 | 0.08695 ± 0.00105 | 0.8510 ± 0.0018 | 0.01486 ± 0.00031 | 0.639 ± 0.011 | 0.2989 ± 0.0019 | 25.7 | 45.7 | 0/3 |
| patchtst | 9 | teacher_history | 1 [42] | 0.06002 ± 0.00000 | 0.9237 ± 0.0000 | 0.06391 ± 0.00000 | 0.9037 ± 0.0000 | 0.01295 ± 0.00000 | 0.580 ± 0.000 | 0.2922 ± 0.0000 | 41.0 | 61.0 | 0/1 |
| patchtst | 10 | plain | 3 [42, 43, 44] | 0.08264 ± 0.00125 | 0.8790 ± 0.0028 | 0.08527 ± 0.00121 | 0.8533 ± 0.0019 | 0.01474 ± 0.00002 | 0.631 ± 0.005 | 0.2978 ± 0.0030 | 24.0 | 44.0 | 0/3 |
| patchtst | 10 | teacher_history | 3 [42, 43, 44] | 0.05851 ± 0.00016 | 0.9233 ± 0.0014 | 0.06428 ± 0.00090 | 0.9022 ± 0.0011 | 0.01307 ± 0.00015 | 0.580 ± 0.007 | 0.2921 ± 0.0012 | 36.7 | 56.7 | 0/3 |

Soffritto window-matched (same target rows as windowed models):

| nf | val chr6 KL | test chr9 KL |
|---|---|---|
| 9 | 0.03926 ± 0.00104 | 0.04100 ± 0.00227 |
| 10 | 0.03870 ± 0.00090 | 0.04078 ± 0.00168 |

## 3. Paired Δ 10f(+HiC) − 9f (negative = 10f better; paired on identical seeds)

Plain conditions: 3 seeds each. Teacher conditions: only seed 42 is paired (9f teacher_history was run for seed 42 only) — indicative, n=1.

| arch | mode | paired seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| soffritto | plain | [42, 43, 44] | [0.001148, -0.001778, -0.000706] | -0.00045 ± 0.00148 | 2/3 | [0.000403, 0.001144, -0.002213] | -0.00022 ± 0.00176 | 1/3 |
| autoformer | plain | [42, 43, 44] | [0.013897, -0.030685, -0.011956] | -0.00958 ± 0.02239 | 2/3 | [0.01225, -0.069752, -0.018823] | -0.02544 ± 0.04140 | 2/3 |
| autoformer | teacher_history | [42] | [-0.02532] | -0.02532 ± 0.00000 | 1/1 | [-0.029243] | -0.02924 ± 0.00000 | 1/1 |
| itransformer | plain | [42, 43, 44] | [0.002517, 0.006272, 0.001286] | +0.00336 ± 0.00260 | 0/3 | [0.006373, 0.009616, 0.013973] | +0.00999 ± 0.00381 | 0/3 |
| itransformer | teacher_history | [42] | [-0.001112] | -0.00111 ± 0.00000 | 1/1 | [0.000916] | +0.00092 ± 0.00000 | 0/1 |
| patchtst | plain | [42, 43, 44] | [-0.002228, -0.00119, 0.000602] | -0.00094 ± 0.00143 | 2/3 | [-0.002204, -0.003137, 0.000299] | -0.00168 ± 0.00178 | 2/3 |
| patchtst | teacher_history | [42] | [-0.001521] | -0.00152 ± 0.00000 | 1/1 | [0.000247] | +0.00025 ± 0.00000 | 0/1 |

## 4. Paired Δ teacher_history − plain (negative = teacher history better)

10f rows: 3 seeds each. 9f rows: seed 42 only (n=1, supplementary).

| arch | nf | paired seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| autoformer | 10f | [42, 43, 44] | [-0.046761, 0.032234, -0.002839] | -0.00579 ± 0.03958 | 2/3 | [-0.042258, 0.019655, -0.028277] | -0.01696 ± 0.03247 | 2/3 |
| autoformer | 9f | [42] | [-0.007544] | -0.00754 ± 0.00000 | 1/1 | [-0.000764] | -0.00076 ± 0.00000 | 1/1 |
| itransformer | 10f | [42, 43, 44] | [-0.007629, -0.013382, -0.009375] | -0.01013 ± 0.00295 | 3/3 | [-0.022472, -0.029842, -0.028732] | -0.02702 ± 0.00397 | 3/3 |
| itransformer | 9f | [42] | [-0.004] | -0.00400 ± 0.00000 | 1/1 | [-0.017015] | -0.01701 ± 0.00000 | 1/1 |
| patchtst | 10f | [42, 43, 44] | [-0.022757, -0.024624, -0.025019] | -0.02413 ± 0.00121 | 3/3 | [-0.02005, -0.019788, -0.023121] | -0.02099 ± 0.00185 | 3/3 |
| patchtst | 9f | [42] | [-0.023464] | -0.02346 ± 0.00000 | 1/1 | [-0.022501] | -0.02250 ± 0.00000 | 1/1 |

## 5. vs frozen H1 Soffritto teacher (full-chromosome forward, 9 cols: chr6 KL 0.03687 / chr9 0.03883)

| arch | nf | mode | val chr6 KL (mean) | val / teacher | test chr9 KL (mean) | test / teacher |
|---|---|---|---|---|---|---|
| soffritto | 9 | plain | 0.03932 | 1.07× | 0.04096 | 1.05× |
| soffritto | 10 | plain | 0.03887 | 1.05× | 0.04073 | 1.05× |
| autoformer | 9 | plain | 0.17509 | 4.75× | 0.20257 | 5.22× |
| autoformer | 9 | teacher_history (s42 only) | 0.15666 | 4.25× | 0.16762 | 4.32× |
| autoformer | 10 | plain | 0.16551 | 4.49× | 0.17713 | 4.56× |
| autoformer | 10 | teacher_history | 0.15972 | 4.33× | 0.16017 | 4.12× |
| itransformer | 9 | plain | 0.06682 | 1.81× | 0.08156 | 2.10× |
| itransformer | 9 | teacher_history (s42 only) | 0.06225 | 1.69× | 0.06504 | 1.67× |
| itransformer | 10 | plain | 0.07018 | 1.90× | 0.09155 | 2.36× |
| itransformer | 10 | teacher_history | 0.06005 | 1.63× | 0.06454 | 1.66× |
| patchtst | 9 | plain | 0.08358 | 2.27× | 0.08695 | 2.24× |
| patchtst | 9 | teacher_history (s42 only) | 0.06002 | 1.63× | 0.06391 | 1.65× |
| patchtst | 10 | plain | 0.08264 | 2.24× | 0.08527 | 2.20× |
| patchtst | 10 | teacher_history | 0.05851 | 1.59× | 0.06428 | 1.66× |

> Frozen teacher = full-chromosome protocol (all rows as one sequence, no Hi-C). Only Soffritto is evaluated on the same protocol; windowed models see 32-bin windows and predict one bin on the same target rows (Soffritto window-matched metrics bridge this). Windowed ratios are reference only.


## 6. Verdicts (3-seed)

### 6.1 Does Hi-C (10th feature) give a seed-robust gain? — NO for any architecture/mode
Δ = 10f − 9f on plain conditions (3 paired seeds; negative = Hi-C better):
- **iTransformer plain**: val +0.00336 ± 0.00260 (0/3 seeds better), test +0.00999 ± 0.00381 (0/3) → Hi-C **consistently hurts** iTransformer on both splits (|mean| > sd, all three seeds worse; ~+14% test KL).
- **PatchTST plain**: val −0.00094 ± 0.00143 (2/3 better), test −0.00168 ± 0.00178 (2/3) → tiny, within seed noise (|mean| < sd).
- **Soffritto**: val −0.00045 ± 0.00148 (2/3), test −0.00022 ± 0.00176 (1/3) → null.
- **Autoformer plain**: val −0.00958 ± 0.02239 (2/3), test −0.02544 ± 0.04140 (2/3) → mean favours 10f but the per-seed spread is 4–5× the mean (seed 42 worse, 43/44 better) and Autoformer is noisy overall → not established.
- Teacher-history conditions: 10f−9f only paired at seed 42 (n=1: iTransformer val −0.0011 / test +0.0009; PatchTST val −0.0015 / test +0.0002; Autoformer val −0.0253 / test −0.0292) → supplementary only.
**Conclusion: no architecture/mode shows a seed-robust positive Hi-C effect; for iTransformer plain the effect is a small but consistent degradation.**

### 6.2 Does LSTM teacher history help? — YES for iTransformer and PatchTST; suggestive but not established for Autoformer
Δ = teacher_history − plain on 10f (3 paired seeds; negative = teacher better):
- **iTransformer**: val −0.01013 ± 0.00295 (3/3), test −0.02702 ± 0.00397 (3/3) → consistent gain (val −14%, test −30% relative).
- **PatchTST**: val −0.02413 ± 0.00121 (3/3), test −0.02099 ± 0.00185 (3/3) → consistent, larger on val (val −29%, test −25% relative).
- **Autoformer**: val −0.00579 ± 0.03958 (2/3), test −0.01696 ± 0.03247 (2/3) → seed 43 flips sign (+0.032 val / +0.020 test); mean gain not separated from seed noise. (9f s42: val −0.0075 / test −0.0008.)
**Conclusion: teacher-history decoding (14 probability steps + zero pad) is a robust improvement for iTransformer and PatchTST across 3 seeds; Autoformer only shows a weak, noisy trend.**

### 6.3 Best models
- **Best overall: Soffritto (full-chromosome BiLSTM, retrained from scratch)** — 9f val 0.03932 ± 0.00102 / test 0.04096 ± 0.00219; 10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171 (window-matched 9f val 0.03926 / test 0.04100). It matches the frozen teacher (0.03687 / 0.03883) within 1.07× / 1.05× (9f) and 1.05× / 1.05× (10f) — the 3-seed anchor confirms the retraining recipe.
- **Best windowed: PatchTST 10f teacher_history** val 0.05851 ± 0.00016 / test 0.06428 ± 0.00090 (1.59× / 1.66× frozen teacher); iTransformer 10f teacher val 0.06005 ± 0.00095 / test 0.06454 ± 0.00123 (1.63× / 1.66×); PatchTST 9f teacher (s42 only) val 0.06002 / test 0.06391. Plain windowed best: iTransformer 9f plain val 0.06682 ± 0.00078 / test 0.08156 ± 0.00280.
- **Ordering (test chr9 KL, 3-seed mean):** Soffritto 9f/10f 0.041 ≈ Soffritto 10f 0.041 → PatchTST 10f teacher 0.0643 ≈ iTransformer 10f teacher 0.0645 ≈ PatchTST 9f teacher (s42) 0.0639 → iTransformer 9f plain 0.0816 → PatchTST plain 0.0853–0.0870 → iTransformer 10f plain 0.0916 → Autoformer 10f teacher 0.160 ≈ Autoformer 10f plain 0.177 → Autoformer 9f plain 0.203. Soffritto beats every windowed model; every windowed model is 1.6–5.2× the frozen teacher's error.

### 6.4 Autoformer caveat (3 seeds)
- Tuned config (dropout 0.0, d64/f5/lr 4.894e-4, 150/25) is usable but noisy across seeds: val sd 0.011–0.032, test sd 0.0045–0.037; best val 0.156–0.195, test 0.150–0.242; 4.1–5.2× worse than the frozen teacher and ~2.5–3.2× worse than the best PatchTST/iTransformer teacher-history conditions.
- Late-training instability persists in most seeds: best checkpoints are at epochs 2–13, runs early-stop at 27–38 epochs after val/train rises (max train KL 0.3–8.2 in the new seeds; 31.5 and 4.5e3 in the superseded default-config runs). Because selection is on val chr6 KL and the best checkpoint is saved pre-divergence, all reported numbers use valid checkpoints (reload Δ = 0.0), but Autoformer needs an LR schedule/decay or lower lr for full stability, and its seed noise limits conclusions at n=3.

### 6.5 Budget / convergence
Cap binding 0/36 runs; every run early-stopped on patience after its best val chr6 KL (Soffritto best ep 12–17 / run 42–47; Autoformer best 2–13 / run 27–38; iTransformer best 26–60 / run 51–85; PatchTST best 7–52 / run 27–72). The chosen budgets were sufficient; no run reached its cap.

## 7. Caveats
- n = 3 seeds (42, 43, 44); paired Δs are per-seed differences (mean ± sample sd, better-count), not formal significance tests.
- `9f teacher_history` is seed-42 only (supplementary); 10f teacher vs 10f plain is the 3-seed teacher-history comparison. 10f−9f Δ for teacher conditions is seed-42-paired only.
- Autoformer is the weakest architecture and its 3-seed variance is the largest; its results should be read with §6.4 in mind. Tuning was val-chr6-only, single-seed (seed 42) — mild selection-bias caveat.
- Frozen teacher / Soffritto: full-chromosome protocol; windowed models: 32-bin windows (Soffritto window-matched metrics bridge). All results H1 only; `HiC` = eig100; other cells/eig50 not run.
- All numbers read from `metrics.json` / `summary.json`; no NaN; reload check Δ = 0.0 for all 36 runs.

