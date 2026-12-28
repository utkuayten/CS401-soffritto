# Option 5 — auto-generated tables

## Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA)

Full report: `OPT5_BASELINES_REPORT.md` (implementation, HPO trials, finals, bench, invariants).

- HPO `opt5_moderntcn_10f` (val chr6 only, test never built): 18 trials; best val chr6 0.04894 @ep50 `{"arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d26-52_b1-1_k15-15_ps16_dr0 | 10f | 3 | 0.04710 ± 0.00160 | 0.04651 ± 0.00096 | +0.01023 | +0.00768 | +0.00823 ± 0.00141 (0/3) | +0.00577 ± 0.00076 (0/3) | +0.01012 ± 0.00130 (0/3) | +0.01114 ± 0.00038 (0/3) | +0.01135 ± 0.00182 (0/3) | +0.00924 ± 0.00083 (0/3) | +0.00976 ± 0.00114 (0/3) | +0.00821 ± 0.00113 (0/3) |
| d26-52_b1-1_k15-15_ps16_dr0 | 9f | 3 | 0.05286 ± 0.00407 | 0.05136 ± 0.00339 | +0.01599 | +0.01253 | +0.01355 ± 0.00351 (0/3) | +0.01040 ± 0.00320 (0/3) | +0.01547 ± 0.00361 (0/3) | +0.01551 ± 0.00332 (0/3) | +0.01676 ± 0.00408 (0/3) | +0.01353 ± 0.00357 (0/3) | +0.01520 ± 0.00337 (0/3) | +0.01288 ± 0.00262 (0/3) |

- HPO `opt5_tsmixer_10f` (val chr6 only, test never built): 16 trials; best val chr6 0.04509 @ep118 `{"arch_config": {"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}, "lr": 0.0009361869981390098, "weight_decay": 0.0010815691816059984}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d256_e4_S128_dr0.1_nnone | 10f | 3 | 0.04244 ± 0.00072 | 0.04440 ± 0.00097 | +0.00557 | +0.00557 | +0.00357 ± 0.00154 (0/3) | +0.00366 ± 0.00263 (0/3) | +0.00546 ± 0.00102 (0/3) | +0.00904 ± 0.00152 (0/3) | +0.00670 ± 0.00049 (0/3) | +0.00713 ± 0.00124 (0/3) | +0.00511 ± 0.00134 (0/3) | +0.00610 ± 0.00089 (0/3) |
| d256_e4_S128_dr0.1_nnone | 9f | 3 | 0.04536 ± 0.00167 | 0.04635 ± 0.00134 | +0.00849 | +0.00752 | +0.00604 ± 0.00125 (0/3) | +0.00539 ± 0.00233 (0/3) | +0.00796 ± 0.00122 (0/3) | +0.01050 ± 0.00160 (0/3) | +0.00926 ± 0.00169 (0/3) | +0.00852 ± 0.00120 (0/3) | +0.00770 ± 0.00110 (0/3) | +0.00787 ± 0.00194 (0/3) |

- HPO `opt5_dlinear_10f` (val chr6 only, test never built): 16 trials; best val chr6 0.08054 @ep238 `{"arch_config": {"seg_len": 128, "moving_avg": 51, "individual": false}, "lr": 0.000563703939073907, "weight_decay": 4.544704141904794e-05}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S128_ma51_ind0 | 10f | 3 | 0.07967 ± 0.00035 | 0.07731 ± 0.00002 | +0.04280 | +0.03848 | +0.04079 ± 0.00116 (0/3) | +0.03658 ± 0.00172 (0/3) | +0.04269 ± 0.00065 (0/3) | +0.04195 ± 0.00059 (0/3) | +0.04392 ± 0.00015 (0/3) | +0.04005 ± 0.00032 (0/3) | +0.04233 ± 0.00095 (0/3) | +0.03902 ± 0.00054 (0/3) |
| S128_ma51_ind0 | 9f | 3 | 0.08027 ± 0.00015 | 0.07848 ± 0.00026 | +0.04340 | +0.03965 | +0.04095 ± 0.00103 (0/3) | +0.03752 ± 0.00214 (0/3) | +0.04287 ± 0.00065 (0/3) | +0.04263 ± 0.00031 (0/3) | +0.04417 ± 0.00010 (0/3) | +0.04065 ± 0.00043 (0/3) | +0.04261 ± 0.00109 (0/3) | +0.04000 ± 0.00072 (0/3) |

## Option 4b / 5 add-on — TimeMixer + EMA

Best TimeMixer config from `OPT4_TIMEMIXER_REPORT.md` (`d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`, lr 1.8e-3, wd 9.39e-2), same trainer (`train_fullchrom_seq.py --ema_decay d --ema_warmup_epochs 1`). Raw and EMA each keep their own best-val chr6 checkpoint; early stopping driven by the raw arm; test chr9 evaluated once per arm at the end. Honest protocol unchanged. **Decay scaling finding:** a literal per-optimizer-step `EMA 0.9999` (the Soffritto value) has a 10,000-step time constant; TimeMixer's tiled trainer takes only 12 optimizer steps per epoch (+ val pass ~9 s/epoch), so 0.9999 is ~830 epochs wide and never converges within a 300-epoch run (literal-0.9999 arm: val 0.133 — a mis-scaled negative control, kept below). The data-normalized equivalent of Soffritto EMA0.9999 is `0.9999^(4096 bins/step / 32 bins/step) = 0.9999^128 = 0.9873` (same ~6.8-epoch data horizon), i.e. decay ~0.99. Decay was chosen on val chr6 only (single seed 42, 9f, 320 ep cap / patience 45):

| val-only tune run | seed | arm | val chr6 KL | best ep | epochs run |
|---|---|---|---|---|---|
| tm_ema_tune_9f_s42_d0.98 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.98 | 42 | ema0.98 | 0.03774 | 186 | 232 |
| tm_ema_tune_9f_s42_d0.99 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.99 | 42 | ema0.99 | 0.03786 | 189 | 232 |
| tm_ema_tune_9f_s42_d0.995 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.995 | 42 | ema0.995 | 0.03808 | 189 | 232 |

Chosen for the finals: **decay 0.99** (data-normalized equivalent of Soffritto EMA0.9999; 0.03786 vs val-best 0.98 = 0.03774, raw 0.03822, all within 1.2e-4 on this single-seed sweep). Literal 0.9999 is reported as the mis-scaled control (9f only; the 10f literal runs were aborted after the 9f round showed the failure).

| run_id | nf | seed | raw val KL | raw test KL | raw best ep | EMA arm | EMA val KL | EMA test KL | EMA best ep | epochs run/cap | cap | dur s | ep s (med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_timemixer_ema0.99_10f_s42 | 10f | 42 | 0.03791 | 0.03820 | 186 | ema0.99 | 0.03705 | 0.03601 | 228 | 246 / 600 | False | 372 | 1.31 |
| az_timemixer_ema0.99_10f_s43 | 10f | 43 | 0.03662 | 0.03779 | 191 | ema0.99 | 0.03537 | 0.03735 | 225 | 251 / 600 | False | 376 | 1.31 |
| az_timemixer_ema0.99_10f_s44 | 10f | 44 | 0.03748 | 0.03889 | 192 | ema0.99 | 0.03704 | 0.03660 | 228 | 252 / 600 | False | 309 | 1.25 |
| az_timemixer_ema0.99_9f_s42 | 9f | 42 | 0.03658 | 0.03947 | 313 | ema0.99 | 0.03653 | 0.03680 | 336 | 373 / 600 | False | 558 | 1.32 |
| az_timemixer_ema0.99_9f_s43 | 9f | 43 | 0.03771 | 0.03767 | 206 | ema0.99 | 0.03727 | 0.03759 | 209 | 266 / 600 | False | 403 | 1.30 |
| az_timemixer_ema0.99_9f_s44 | 9f | 44 | 0.03870 | 0.03829 | 196 | ema0.99 | 0.03800 | 0.03715 | 225 | 256 / 600 | False | 392 | 1.31 |
| az_timemixer_ema_9f_s42 | 9f | 42 | 0.03658 | 0.03947 | 313 | ema0.9999 | 0.13294 | 0.12703 | 194 | 373 / 600 | False | 556 | 1.30 |
| az_timemixer_ema_9f_s43 | 9f | 43 | 0.03771 | 0.03767 | 206 | ema0.9999 | 0.13344 | 0.12847 | 241 | 266 / 600 | False | 406 | 1.31 |
| az_timemixer_ema_9f_s44 | 9f | 44 | 0.03870 | 0.03829 | 196 | ema0.9999 | 0.12823 | 0.11999 | 202 | 256 / 600 | False | 394 | 1.31 |

### Grouped (mean ± sd over seeds 42/43/44) and paired deltas

| nf | arm | n | val chr6 KL | test chr9 KL | paired Δ val vs its raw arm | paired Δ test vs its raw arm | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 Soffritto | paired Δ test vs EMA0.9999 Soffritto | paired Δ val vs TimeMixer raw (OPT4) | paired Δ test vs TimeMixer raw (OPT4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10f | raw | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | - | - | -0.00153 ± 0.00046 (3/3) | -0.00244 ± 0.00182 (3/3) | +0.00036 ± 0.00040 (1/3) | +0.00293 ± 0.00081 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 10f | ema0.99 | 3 | 0.03649 ± 0.00097 | 0.03665 ± 0.00067 | -0.00085 ± 0.00041 (3/3) | -0.00164 ± 0.00105 (3/3) | -0.00239 ± 0.00008 (3/3) | -0.00408 ± 0.00233 (3/3) | -0.00049 ± 0.00078 (2/3) | +0.00129 ± 0.00122 (1/3) | -0.00085 ± 0.00041 (3/3) | -0.00164 ± 0.00105 (3/3) |
| 9f | raw | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | - | - | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 9f | ema0.99 | 3 | 0.03727 ± 0.00074 | 0.03718 ± 0.00039 | -0.00040 ± 0.00032 (3/3) | -0.00130 ± 0.00130 (3/3) | -0.00205 ± 0.00032 (3/3) | -0.00378 ± 0.00255 (3/3) | -0.00013 ± 0.00015 (3/3) | +0.00133 ± 0.00038 (0/3) | -0.00040 ± 0.00032 (3/3) | -0.00130 ± 0.00130 (3/3) |
| 9f | raw | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | - | - | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 9f | ema0.9999 | 3 | 0.13154 ± 0.00288 | 0.12516 ± 0.00454 | +0.09387 ± 0.00378 (0/3) | +0.08668 ± 0.00461 (0/3) | +0.09222 ± 0.00367 (0/3) | +0.08421 ± 0.00611 (0/3) | +0.09414 ± 0.00340 (0/3) | +0.08931 ± 0.00424 (0/3) | +0.09387 ± 0.00378 (0/3) | +0.08668 ± 0.00461 (0/3) |

