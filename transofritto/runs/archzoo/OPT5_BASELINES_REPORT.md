# Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA add-on)

Generated 2026-12-28T07:36:32+03:00 by `repo/transofritto/archzoo_hic/summarize_opt5.py` from saved metrics/trials JSONs (no fabricated numbers).

Honest protocol throughout: train chr1–22 \ {6,9}; scalers fit on train chroms only; select / early-stop on val chr6 KL; test chr9 built + evaluated ONCE per final run with the best-val checkpoint; HPO (val chr6 only) never builds the test split. `HiC` = eig100 as the 10th input for 10f.

## Option 5a — ModernTCN full-chromosome baseline

### Implementation notes

- Pure-PyTorch adaptation of ModernTCN (ICLR 2024, `luodhhh/ModernTCN`: `ModernTCN-Long-term-forecasting/models/ModernTCN.py` + `ModernTCN_Layer.py`) in `repo/transofritto/archzoo_hic/moderntcn_hic.py`.
- Kept reference structure: per-variate stem `Conv1d(1, dims[0], patch_size)` + BatchNorm; inter-stage downsampling `BatchNorm1d + Conv1d(dims[i] -> dims[i+1], stride=downsample_ratio)` with replicate last-value padding; `Stage` = `num_blocks[i]` `Block`s = `ReparamLargeKernelConv` (two-branch large-kernel + small-kernel depthwise conv, groups=nvars*dmodel, each conv+BN) -> BatchNorm1d(dmodel) -> conv-FFN1 (per-variate, groups=nvars, 1x1 conv dmodel->dff, GELU, dff->dmodel, dropout) -> conv-FFN2 (cross-variate, groups=dmodel after transposing variates/dims) + residual; official multi-scale fusing (1x1 `lat_layer` -> k=3 `smooth_layer` -> projected to `align_dim=dims[-1]` -> repeated `ConvTranspose1d(stride=downsample_ratio)+BN` upsampling to the bin grid -> summed over stages).
- Adaptations for per-bin 16-class labeling (documented deviations): **dense stem** (`patch_stride=1`, `padding='same'`, kernel `patch_size`) so the output stays at bin resolution; **per-bin head** `Linear(nvars*align_dim -> 16)` shared across positions + LogSoftmax (replaces the forecasting `Flatten_Head`); RevIN not used (de-normalising class probabilities is undefined; inputs are train-z-scored); no time covariates (`te`).
- Variable chromosome lengths: fully convolutional -> **one full-chromosome forward per training step** (batch 1, no padding, no tiling, no boundary artefacts; shuffled chromosome order per epoch, 22 steps/epoch); evaluation = one forward per chromosome. Optional `forward(x, valid_mask)` zero-fills padded log-probs for padded batches; no recurrence/state -> no cross-chromosome information.

### Tuning search space (val chr6 only)

`{"n_stages": [2, 3], "d_base": [24, 26, 32], "dims": "[d, 2d] or [d, 2d, 2d]", "blocks_per_stage": [1, 2], "large_size": [15, 31, 51], "ffn_ratio": [2.0, 4.0], "dropout": [0.0, 0.1], "patch_size": [8, 16], "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"small_size": 5, "use_multi_scale": true, "downsample_ratio": 2, "head_dropout": 0.1, "batch_size": "1 chromosome/step"}}`

Objective: best val chr6 full-chromosome KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only; test chr9 split never built during HPO"}

### HPO trials (val chr6 only — test chr9 never built or evaluated)

### HPO study `opt5_moderntcn_10f` (val chr6 only; test chr9 never built)

- trials: 18 (complete 18, pruned 0, fail 0); completed trial runs 18; epoch cap 70 / patience 20; device mps (3 workers); search space: `{"n_stages": [2, 3], "d_base": [24, 26, 32], "dims": "[d, 2d] or [d, 2d, 2d]", "blocks_per_stage": [1, 2], "large_size": [15, 31, 51], "ffn_ratio": [2.0, 4.0], "dropout": [0.0, 0.1], "patch_size": [8, 16], "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"small_size": 5, "use_multi_scale": true, "downsample_ratio": 2, "head_dropout": 0.1, "batch_size": "1 chromosome/step"}}`
- best: val chr6 **0.04894** @ep50 (70 ep, cap binding True) `{"arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t17_d26-52_b1-1_k15-15_ps16_dr0 | 0.04894 | 50 | 70 | True | 389366 | 1.04e-03 | 3.35e-02 | `{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}` |
| 2 | t15_d26-52_b1-1_k15-15_ps8_dr0.1 | 0.05005 | 56 | 70 | True | 389158 | 4.63e-04 | 8.65e-02 | `{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.1, "head_dropout": 0.1, "patch_size": 8, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}` |
| 3 | t12_d26-52_b1-1_k15-15_ps8_dr0.1 | 0.05014 | 56 | 70 | True | 389158 | 4.42e-04 | 2.76e-02 | `{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.1, "head_dropout": 0.1, "patch_size": 8, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}` |
| 4 | t16_d32-64_b1-1_k15-15_ps8_dr0.1 | 0.05076 | 25 | 45 | False | 563824 | 1.01e-03 | 6.40e-03 | `{"dims": [32, 64], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.1, "head_dropout": 0.1, "patch_size": 8, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}` |
| 5 | t13_d26-52_b1-1_k15-15_ps8_dr0.1 | 0.05104 | 56 | 70 | True | 389158 | 3.86e-04 | 2.86e-02 | `{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.1, "head_dropout": 0.1, "patch_size": 8, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}` |

### Final runs (seeds 42/43/44; 9f and 10f; test chr9 evaluated once per run)

| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42 | 10f | 42 | 0.04894 | 0.04760 | 0.9244 | 0.9108 | 50 | 90 / 350 | False | 130 | 1.24 | 389,366 | 0.0 |
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43 | 10f | 43 | 0.04608 | 0.04586 | 0.9268 | 0.9111 | 43 | 83 / 350 | False | 125 | 1.34 | 389,366 | 0.0 |
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44 | 10f | 44 | 0.04628 | 0.04605 | 0.9276 | 0.9142 | 44 | 84 / 350 | False | 118 | 1.20 | 389,366 | 0.0 |
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s42 | 9f | 42 | 0.05132 | 0.05524 | 0.9262 | 0.9099 | 80 | 120 / 350 | False | 152 | 1.07 | 347,766 | 0.0 |
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43 | 9f | 43 | 0.04980 | 0.04989 | 0.9258 | 0.9083 | 29 | 69 / 350 | False | 106 | 1.11 | 347,766 | 0.0 |
| az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44 | 9f | 44 | 0.05748 | 0.04894 | 0.9213 | 0.9116 | 51 | 91 / 350 | False | 133 | 1.13 | 347,766 | 0.0 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d26-52_b1-1_k15-15_ps16_dr0 | 10f | 3 | 0.04710 ± 0.00160 | 0.04651 ± 0.00096 | +0.01023 | +0.00768 | +0.00823 ± 0.00141 (0/3) | +0.00577 ± 0.00076 (0/3) | +0.01012 ± 0.00130 (0/3) | +0.01114 ± 0.00038 (0/3) | +0.01135 ± 0.00182 (0/3) | +0.00924 ± 0.00083 (0/3) | +0.00976 ± 0.00114 (0/3) | +0.00821 ± 0.00113 (0/3) |
| d26-52_b1-1_k15-15_ps16_dr0 | 9f | 3 | 0.05286 ± 0.00407 | 0.05136 ± 0.00339 | +0.01599 | +0.01253 | +0.01355 ± 0.00351 (0/3) | +0.01040 ± 0.00320 (0/3) | +0.01547 ± 0.00361 (0/3) | +0.01551 ± 0.00332 (0/3) | +0.01676 ± 0.00408 (0/3) | +0.01353 ± 0.00357 (0/3) | +0.01520 ± 0.00337 (0/3) | +0.01288 ± 0.00262 (0/3) |

Reference rows (same protocol, seeds 42/43/44):

- frozen Soffritto teacher: val chr6 0.03687 / test chr9 0.03883
- raw Soffritto BiLSTM 9f: val 0.03932 / test 0.04096; 10f: val 0.03887 / test 0.04073
- Soffritto + EMA0.9999 9f: val 0.03740 / test 0.03585; 10f: val 0.03698 / test 0.03536
- Option 1 stack residual 9f (conv 64/3): val 0.03610 / test 0.03783; 10f (mlp 256/1): val 0.03575 / test 0.03727
- TimeMixer (OPT4, `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`) 9f: val 0.03766 / test 0.03848; 10f: val 0.03734 / test 0.03829

### Verdict — moderntcn

- `d26-52_b1-1_k15-15_ps16_dr0` 10f: val 0.04710 ± 0.00160, test 0.04651 ± 0.00096 (n=3). vs teacher (0.03687/0.03883): +0.01023 / +0.00768; vs raw Soffritto same nf (0.03887/0.04073): +0.00823 / +0.00577; vs EMA0.9999 (0.03698/0.03536): +0.01012 / +0.01114; vs stack (0.03575/0.03727): +0.01135 / +0.00924; vs TimeMixer (0.03734/0.03829): +0.00976 / +0.00821.
  - paired vs raw Soffritto (same nf): val Δ +0.00823 ± 0.00141 (0/3), test Δ +0.00577 ± 0.00076 (0/3); paired vs TimeMixer: val Δ +0.00976 ± 0.00114 (0/3), test Δ +0.00821 ± 0.00113 (0/3); paired vs stack: val Δ +0.01135 ± 0.00182 (0/3), test Δ +0.00924 ± 0.00083 (0/3).
- `d26-52_b1-1_k15-15_ps16_dr0` 9f: val 0.05286 ± 0.00407, test 0.05136 ± 0.00339 (n=3). vs teacher (0.03687/0.03883): +0.01599 / +0.01253; vs raw Soffritto same nf (0.03932/0.04096): +0.01355 / +0.01040; vs EMA0.9999 (0.03740/0.03585): +0.01547 / +0.01551; vs stack (0.03610/0.03783): +0.01676 / +0.01353; vs TimeMixer (0.03766/0.03848): +0.01520 / +0.01288.
  - paired vs raw Soffritto (same nf): val Δ +0.01355 ± 0.00351 (0/3), test Δ +0.01040 ± 0.00320 (0/3); paired vs TimeMixer: val Δ +0.01520 ± 0.00337 (0/3), test Δ +0.01288 ± 0.00262 (0/3); paired vs stack: val Δ +0.01676 ± 0.00408 (0/3), test Δ +0.01353 ± 0.00357 (0/3).
- `d26-52_b1-1_k15-15_ps16_dr0` paired Δ 10f(+HiC) − 9f: val -0.00576 ± 0.00475 (3/3), test -0.00485 ± 0.00247 (3/3) (negative = 10f better).

## Option 5b — TSMixer all-MLP baseline

### Implementation notes

- Pure-PyTorch adaptation of the TSMixer all-MLP block structure (Chen et al. 2023; TSLib reference `thuml/Time-Series-Library/models/TSMixer.py` `ResBlock`) in `repo/transofritto/archzoo_hic/tsmixer_hic.py`: each block = time-mixing MLP (`Linear(L -> d_model) -> ReLU -> Linear(d_model -> L) -> Dropout`, shared over channels) with residual + feature-mixing MLP (`Linear(C -> d_model) -> ReLU -> Linear(d_model -> C) -> Dropout`, shared over time) with residual; `e_layers` blocks.
- Options: `norm` = `none` (TSLib ResBlock) or `layer` (pre-LayerNorm over the time / feature axis before each mixing MLP, the original TSMixer normalisation); `dropout`; `d_model`; `e_layers`; tile length `seg_len`.
- Per-bin head: shared per-position `Linear(C -> 16)` + LogSoftmax (documented deviation: the official `projection = Linear(seq_len -> pred_len)` forecasting head is replaced).
- Fixed tile length `seg_len` (time-mixing weights are L-shaped): training on random crops of `seg_len` bins (chromosomes shorter than `seg_len` zero-padded, padded rows masked out of the loss; `round(L/seg_len)` crops per chromosome per epoch, batches of 8 segments), evaluation with exact full coverage (non-overlapping tiles, last tile right-aligned, only uncovered bins kept) - same coverage kernel as TimeMixer. No attention/state; no cross-chromosome information.

### Tuning search space (val chr6 only)

`{"seg_len": [128, 256, 512], "d_model": [64, 128, 256], "e_layers": [2, 4, 6], "dropout": [0.0, 0.1, 0.2], "norm": ["none", "layer"], "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"batch_size": 8}}`

Objective: best val chr6 full-chromosome KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only; test chr9 split never built during HPO"}

### HPO trials (val chr6 only — test chr9 never built or evaluated)

### HPO study `opt5_tsmixer_10f` (val chr6 only; test chr9 never built)

- trials: 16 (complete 16, pruned 0, fail 0); completed trial runs 16; epoch cap 120 / patience 25; device mps (2 workers); search space: `{"seg_len": [128, 256, 512], "d_model": [64, 128, 256], "e_layers": [2, 4, 6], "dropout": [0.0, 0.1, 0.2], "norm": ["none", "layer"], "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"batch_size": 8}}`
- best: val chr6 **0.04509** @ep118 (120 ep, cap binding True) `{"arch_config": {"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}, "lr": 0.0009361869981390098, "weight_decay": 0.0010815691816059984}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t12_d256_e4_S128_dr0.1_nnone | 0.04509 | 118 | 120 | True | 285400 | 9.36e-04 | 1.08e-03 | `{"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}` |
| 2 | t11_d256_e4_S128_dr0.1_nnone | 0.04552 | 107 | 120 | True | 285400 | 1.01e-03 | 4.33e-04 | `{"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}` |
| 3 | t09_d256_e4_S128_dr0.1_nnone | 0.04633 | 113 | 120 | True | 285400 | 1.38e-03 | 2.80e-03 | `{"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}` |
| 4 | t13_d256_e4_S128_dr0.2_nnone | 0.04989 | 94 | 119 | False | 285400 | 6.97e-04 | 1.49e-04 | `{"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.2, "norm": "none"}` |
| 5 | t15_d256_e4_S256_dr0.1_nnone | 0.05032 | 118 | 120 | True | 548056 | 1.61e-03 | 1.20e-04 | `{"seg_len": 256, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}` |

### Final runs (seeds 42/43/44; 9f and 10f; test chr9 evaluated once per run)

| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_tsmixer_d256_e4_S128_dr0.1_nnone_10f_s42 | 10f | 42 | 0.04164 | 0.04332 | 0.9340 | 0.9194 | 254 | 304 / 400 | False | 233 | 0.73 | 285,400 | 0.0 |
| az_tsmixer_d256_e4_S128_dr0.1_nnone_10f_s43 | 10f | 43 | 0.04302 | 0.04465 | 0.9344 | 0.9190 | 161 | 211 / 400 | False | 164 | 0.73 | 285,400 | 0.0 |
| az_tsmixer_d256_e4_S128_dr0.1_nnone_10f_s44 | 10f | 44 | 0.04267 | 0.04522 | 0.9333 | 0.9170 | 138 | 188 / 400 | False | 147 | 0.74 | 285,400 | 0.0 |
| az_tsmixer_d256_e4_S128_dr0.1_nnone_9f_s42 | 9f | 42 | 0.04463 | 0.04522 | 0.9326 | 0.9166 | 170 | 220 / 400 | False | 169 | 0.72 | 283,332 | 0.0 |
| az_tsmixer_d256_e4_S128_dr0.1_nnone_9f_s43 | 9f | 43 | 0.04417 | 0.04599 | 0.9326 | 0.9169 | 119 | 169 / 400 | False | 132 | 0.73 | 283,332 | 0.0 |
| az_tsmixer_d256_e4_S128_dr0.1_nnone_9f_s44 | 9f | 44 | 0.04727 | 0.04784 | 0.9286 | 0.9134 | 77 | 127 / 400 | False | 100 | 0.72 | 283,332 | 0.0 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d256_e4_S128_dr0.1_nnone | 10f | 3 | 0.04244 ± 0.00072 | 0.04440 ± 0.00097 | +0.00557 | +0.00557 | +0.00357 ± 0.00154 (0/3) | +0.00366 ± 0.00263 (0/3) | +0.00546 ± 0.00102 (0/3) | +0.00904 ± 0.00152 (0/3) | +0.00670 ± 0.00049 (0/3) | +0.00713 ± 0.00124 (0/3) | +0.00511 ± 0.00134 (0/3) | +0.00610 ± 0.00089 (0/3) |
| d256_e4_S128_dr0.1_nnone | 9f | 3 | 0.04536 ± 0.00167 | 0.04635 ± 0.00134 | +0.00849 | +0.00752 | +0.00604 ± 0.00125 (0/3) | +0.00539 ± 0.00233 (0/3) | +0.00796 ± 0.00122 (0/3) | +0.01050 ± 0.00160 (0/3) | +0.00926 ± 0.00169 (0/3) | +0.00852 ± 0.00120 (0/3) | +0.00770 ± 0.00110 (0/3) | +0.00787 ± 0.00194 (0/3) |

Reference rows (same protocol, seeds 42/43/44):

- frozen Soffritto teacher: val chr6 0.03687 / test chr9 0.03883
- raw Soffritto BiLSTM 9f: val 0.03932 / test 0.04096; 10f: val 0.03887 / test 0.04073
- Soffritto + EMA0.9999 9f: val 0.03740 / test 0.03585; 10f: val 0.03698 / test 0.03536
- Option 1 stack residual 9f (conv 64/3): val 0.03610 / test 0.03783; 10f (mlp 256/1): val 0.03575 / test 0.03727
- TimeMixer (OPT4, `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`) 9f: val 0.03766 / test 0.03848; 10f: val 0.03734 / test 0.03829

### Verdict — tsmixer

- `d256_e4_S128_dr0.1_nnone` 10f: val 0.04244 ± 0.00072, test 0.04440 ± 0.00097 (n=3). vs teacher (0.03687/0.03883): +0.00557 / +0.00557; vs raw Soffritto same nf (0.03887/0.04073): +0.00357 / +0.00366; vs EMA0.9999 (0.03698/0.03536): +0.00546 / +0.00904; vs stack (0.03575/0.03727): +0.00670 / +0.00713; vs TimeMixer (0.03734/0.03829): +0.00511 / +0.00610.
  - paired vs raw Soffritto (same nf): val Δ +0.00357 ± 0.00154 (0/3), test Δ +0.00366 ± 0.00263 (0/3); paired vs TimeMixer: val Δ +0.00511 ± 0.00134 (0/3), test Δ +0.00610 ± 0.00089 (0/3); paired vs stack: val Δ +0.00670 ± 0.00049 (0/3), test Δ +0.00713 ± 0.00124 (0/3).
- `d256_e4_S128_dr0.1_nnone` 9f: val 0.04536 ± 0.00167, test 0.04635 ± 0.00134 (n=3). vs teacher (0.03687/0.03883): +0.00849 / +0.00752; vs raw Soffritto same nf (0.03932/0.04096): +0.00604 / +0.00539; vs EMA0.9999 (0.03740/0.03585): +0.00796 / +0.01050; vs stack (0.03610/0.03783): +0.00926 / +0.00852; vs TimeMixer (0.03766/0.03848): +0.00770 / +0.00787.
  - paired vs raw Soffritto (same nf): val Δ +0.00604 ± 0.00125 (0/3), test Δ +0.00539 ± 0.00233 (0/3); paired vs TimeMixer: val Δ +0.00770 ± 0.00110 (0/3), test Δ +0.00787 ± 0.00194 (0/3); paired vs stack: val Δ +0.00926 ± 0.00169 (0/3), test Δ +0.00852 ± 0.00120 (0/3).
- `d256_e4_S128_dr0.1_nnone` paired Δ 10f(+HiC) − 9f: val -0.00292 ± 0.00173 (3/3), test -0.00195 ± 0.00064 (3/3) (negative = 10f better).

## Option 5c — DLinear-style decomposition-linear baseline

### Implementation notes

- Pure-PyTorch adaptation of DLinear (Zeng et al. 2023; references TSLib `models/DLinear.py` and this repo's `PatchTST/PatchTST_supervised/models/DLinear.py`) in `repo/transofritto/archzoo_hic/dlinear_hic.py`.
- Decomposition: replicate-pad moving average (`nn.AvgPool1d(kernel=K, stride=1)`, exact official `moving_avg`) -> `trend`, `seasonal = x - trend`; temporal linear maps `Linear(seg_len -> seg_len)` applied per channel on the seasonal and trend branches (shared across channels `individual=False` or one map per channel `individual=True`); `x_out = seasonal_out + trend_out`; per-bin head `Linear(C -> 16)` + LogSoftmax.
- Documented deviation from forecast DLinear: the official temporal maps go `seq_len -> pred_len`; for per-bin labeling they are `L -> L` filters (one output per input bin) and the head maps the C-channel output to 16 class log-probs at each bin. `seg_len` is therefore the linear filter's context length (tuned 128/256/512).
- Fixed tile length `seg_len`: trained on random crops, evaluated with exact non-overlapping tiling (last tile right-aligned; chromosomes shorter than `seg_len` zero-padded). Linear in the inputs except decomposition + softmax; no state; no cross-chromosome information.

### Tuning search space (val chr6 only)

`{"seg_len": [128, 256, 512], "moving_avg": [7, 15, 25, 51], "individual": [false, true], "lr": "log-uniform [3e-4, 8e-3]", "weight_decay": "log-uniform [1e-5, 1e-1]", "fixed": {"batch_size": 8}}`

Objective: best val chr6 full-chromosome KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only; test chr9 split never built during HPO"}

### HPO trials (val chr6 only — test chr9 never built or evaluated)

### HPO study `opt5_dlinear_10f` (val chr6 only; test chr9 never built)

- trials: 16 (complete 16, pruned 0, fail 0); completed trial runs 16; epoch cap 250 / patience 50; device mps (2 workers); search space: `{"seg_len": [128, 256, 512], "moving_avg": [7, 15, 25, 51], "individual": [false, true], "lr": "log-uniform [3e-4, 8e-3]", "weight_decay": "log-uniform [1e-5, 1e-1]", "fixed": {"batch_size": 8}}`
- best: val chr6 **0.08054** @ep238 (250 ep, cap binding True) `{"arch_config": {"seg_len": 128, "moving_avg": 51, "individual": false}, "lr": 0.000563703939073907, "weight_decay": 4.544704141904794e-05}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t10_S128_ma51_ind0 | 0.08054 | 238 | 250 | True | 33200 | 5.64e-04 | 4.54e-05 | `{"seg_len": 128, "moving_avg": 51, "individual": false}` |
| 2 | t13_S128_ma51_ind0 | 0.08078 | 236 | 250 | True | 33200 | 4.81e-04 | 3.71e-05 | `{"seg_len": 128, "moving_avg": 51, "individual": false}` |
| 3 | t04_S256_ma7_ind0 | 0.08092 | 237 | 250 | True | 131760 | 2.18e-03 | 1.88e-02 | `{"seg_len": 256, "moving_avg": 7, "individual": false}` |
| 4 | t15_S128_ma51_ind0 | 0.08122 | 236 | 250 | True | 33200 | 4.03e-04 | 2.63e-04 | `{"seg_len": 128, "moving_avg": 51, "individual": false}` |
| 5 | t14_S128_ma51_ind0 | 0.08169 | 236 | 250 | True | 33200 | 3.54e-04 | 1.90e-05 | `{"seg_len": 128, "moving_avg": 51, "individual": false}` |

### Final runs (seeds 42/43/44; 9f and 10f; test chr9 evaluated once per run)

| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_dlinear_S128_ma51_ind0_10f_s42 | 10f | 42 | 0.07926 | 0.07730 | 0.8835 | 0.8620 | 423 | 503 / 800 | False | 143 | 0.27 | 33,200 | 0.0 |
| az_dlinear_S128_ma51_ind0_10f_s43 | 10f | 43 | 0.07985 | 0.07730 | 0.8831 | 0.8621 | 344 | 424 / 800 | False | 124 | 0.27 | 33,200 | 0.0 |
| az_dlinear_S128_ma51_ind0_10f_s44 | 10f | 44 | 0.07989 | 0.07733 | 0.8835 | 0.8624 | 169 | 249 / 800 | False | 76 | 0.28 | 33,200 | 0.0 |
| az_dlinear_S128_ma51_ind0_9f_s42 | 9f | 42 | 0.08021 | 0.07876 | 0.8824 | 0.8602 | 300 | 380 / 800 | False | 111 | 0.27 | 33,184 | 0.0 |
| az_dlinear_S128_ma51_ind0_9f_s43 | 9f | 43 | 0.08044 | 0.07841 | 0.8823 | 0.8607 | 344 | 424 / 800 | False | 123 | 0.27 | 33,184 | 0.0 |
| az_dlinear_S128_ma51_ind0_9f_s44 | 9f | 44 | 0.08016 | 0.07826 | 0.8833 | 0.8611 | 169 | 249 / 800 | False | 75 | 0.27 | 33,184 | 0.0 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S128_ma51_ind0 | 10f | 3 | 0.07967 ± 0.00035 | 0.07731 ± 0.00002 | +0.04280 | +0.03848 | +0.04079 ± 0.00116 (0/3) | +0.03658 ± 0.00172 (0/3) | +0.04269 ± 0.00065 (0/3) | +0.04195 ± 0.00059 (0/3) | +0.04392 ± 0.00015 (0/3) | +0.04005 ± 0.00032 (0/3) | +0.04233 ± 0.00095 (0/3) | +0.03902 ± 0.00054 (0/3) |
| S128_ma51_ind0 | 9f | 3 | 0.08027 ± 0.00015 | 0.07848 ± 0.00026 | +0.04340 | +0.03965 | +0.04095 ± 0.00103 (0/3) | +0.03752 ± 0.00214 (0/3) | +0.04287 ± 0.00065 (0/3) | +0.04263 ± 0.00031 (0/3) | +0.04417 ± 0.00010 (0/3) | +0.04065 ± 0.00043 (0/3) | +0.04261 ± 0.00109 (0/3) | +0.04000 ± 0.00072 (0/3) |

Reference rows (same protocol, seeds 42/43/44):

- frozen Soffritto teacher: val chr6 0.03687 / test chr9 0.03883
- raw Soffritto BiLSTM 9f: val 0.03932 / test 0.04096; 10f: val 0.03887 / test 0.04073
- Soffritto + EMA0.9999 9f: val 0.03740 / test 0.03585; 10f: val 0.03698 / test 0.03536
- Option 1 stack residual 9f (conv 64/3): val 0.03610 / test 0.03783; 10f (mlp 256/1): val 0.03575 / test 0.03727
- TimeMixer (OPT4, `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`) 9f: val 0.03766 / test 0.03848; 10f: val 0.03734 / test 0.03829

### Verdict — dlinear

- `S128_ma51_ind0` 10f: val 0.07967 ± 0.00035, test 0.07731 ± 0.00002 (n=3). vs teacher (0.03687/0.03883): +0.04280 / +0.03848; vs raw Soffritto same nf (0.03887/0.04073): +0.04079 / +0.03658; vs EMA0.9999 (0.03698/0.03536): +0.04269 / +0.04195; vs stack (0.03575/0.03727): +0.04392 / +0.04005; vs TimeMixer (0.03734/0.03829): +0.04233 / +0.03902.
  - paired vs raw Soffritto (same nf): val Δ +0.04079 ± 0.00116 (0/3), test Δ +0.03658 ± 0.00172 (0/3); paired vs TimeMixer: val Δ +0.04233 ± 0.00095 (0/3), test Δ +0.03902 ± 0.00054 (0/3); paired vs stack: val Δ +0.04392 ± 0.00015 (0/3), test Δ +0.04005 ± 0.00032 (0/3).
- `S128_ma51_ind0` 9f: val 0.08027 ± 0.00015, test 0.07848 ± 0.00026 (n=3). vs teacher (0.03687/0.03883): +0.04340 / +0.03965; vs raw Soffritto same nf (0.03932/0.04096): +0.04095 / +0.03752; vs EMA0.9999 (0.03740/0.03585): +0.04287 / +0.04263; vs stack (0.03610/0.03783): +0.04417 / +0.04065; vs TimeMixer (0.03766/0.03848): +0.04261 / +0.04000.
  - paired vs raw Soffritto (same nf): val Δ +0.04095 ± 0.00103 (0/3), test Δ +0.03752 ± 0.00214 (0/3); paired vs TimeMixer: val Δ +0.04261 ± 0.00109 (0/3), test Δ +0.04000 ± 0.00072 (0/3); paired vs stack: val Δ +0.04417 ± 0.00010 (0/3), test Δ +0.04065 ± 0.00043 (0/3).
- `S128_ma51_ind0` paired Δ 10f(+HiC) − 9f: val -0.00060 ± 0.00034 (3/3), test -0.00116 ± 0.00027 (3/3) (negative = 10f better).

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

## Benchmark (memory / throughput)

Full table: `runs/archzoo/_bench/BENCH_OPT5.md` (6 timed steps per worker; training epoch = 47224 bins; moderntcn synthetic step = one full chromosome of 2200 bins, 22 steps/epoch).

- `mtcn_d32-64_b2-2_k51-51` mps x1 procs: 88.3 ms/step, agg 24903 bins/s -> 1.90 s/epoch; peak RSS sum 483 MB; MPS driver 449 MB
- `mtcn_d32-64_b2-2_k51-51` mps x3 procs: 113.1 ms/step, agg 59731 bins/s -> 0.79 s/epoch; peak RSS sum 1447 MB; MPS driver 449 MB
- `mtcn_d24-48_b1-1_k31-31_ff2` mps x1 procs: 24.0 ms/step, agg 91654 bins/s -> 0.52 s/epoch; peak RSS sum 483 MB; MPS driver 161 MB
- `mtcn_d24-48_b1-1_k31-31_ff2` mps x3 procs: 38.8 ms/step, agg 184696 bins/s -> 0.26 s/epoch; peak RSS sum 1444 MB; MPS driver 161 MB
- `mtcn_d48-96_b2-2_k51-51` mps x1 procs: 136.7 ms/step, agg 16092 bins/s -> 2.93 s/epoch; peak RSS sum 486 MB; MPS driver 1129 MB
- `mtcn_d48-96_b2-2_k51-51` mps x3 procs: 279.8 ms/step, agg 23603 bins/s -> 2.00 s/epoch; peak RSS sum 1460 MB; MPS driver 1129 MB
- `tsm_d128_e4_S256` mps x1 procs: 6.2 ms/step, agg 332700 bins/s -> 0.14 s/epoch; peak RSS sum 366 MB; MPS driver 51 MB
- `tsm_d128_e4_S256` mps x3 procs: 7.1 ms/step, agg 870622 bins/s -> 0.05 s/epoch; peak RSS sum 1090 MB; MPS driver 51 MB
- `tsm_d128_e4_S256` cpu x1 procs (threads 1): 3.8 ms/step, agg 541087 bins/s -> 0.09 s/epoch; peak RSS sum 312 MB; MPS driver 0 MB
- `tsm_d128_e4_S512` mps x1 procs: 6.2 ms/step, agg 658275 bins/s -> 0.07 s/epoch; peak RSS sum 365 MB; MPS driver 67 MB
- `tsm_d128_e4_S512` mps x3 procs: 7.7 ms/step, agg 1589282 bins/s -> 0.03 s/epoch; peak RSS sum 1084 MB; MPS driver 67 MB
- `tsm_d128_e4_S512` cpu x1 procs (threads 1): 7.3 ms/step, agg 558586 bins/s -> 0.08 s/epoch; peak RSS sum 332 MB; MPS driver 0 MB
- `tsm_d256_e4_S512` mps x1 procs: 6.3 ms/step, agg 652214 bins/s -> 0.07 s/epoch; peak RSS sum 365 MB; MPS driver 67 MB
- `tsm_d256_e4_S512` mps x3 procs: 8.3 ms/step, agg 1498285 bins/s -> 0.03 s/epoch; peak RSS sum 1092 MB; MPS driver 67 MB
- `tsm_d256_e4_S512` cpu x1 procs (threads 1): 13.9 ms/step, agg 293954 bins/s -> 0.16 s/epoch; peak RSS sum 364 MB; MPS driver 0 MB
- `dlin_S256` mps x1 procs: 1.5 ms/step, agg 1355877 bins/s -> 0.03 s/epoch; peak RSS sum 339 MB; MPS driver 27 MB
- `dlin_S256` mps x3 procs: 1.9 ms/step, agg 3222713 bins/s -> 0.01 s/epoch; peak RSS sum 1009 MB; MPS driver 27 MB
- `dlin_S256` cpu x1 procs (threads 1): 0.7 ms/step, agg 2736810 bins/s -> 0.02 s/epoch; peak RSS sum 298 MB; MPS driver 0 MB
- `dlin_S512_ind0` mps x1 procs: 2.0 ms/step, agg 2046481 bins/s -> 0.02 s/epoch; peak RSS sum 341 MB; MPS driver 27 MB
- `dlin_S512_ind0` mps x3 procs: 2.1 ms/step, agg 5887388 bins/s -> 0.01 s/epoch; peak RSS sum 1015 MB; MPS driver 27 MB
- `dlin_S512_ind0` cpu x1 procs (threads 1): 1.5 ms/step, agg 2739501 bins/s -> 0.02 s/epoch; peak RSS sum 301 MB; MPS driver 0 MB
- `dlin_S512_ind1` mps x1 procs: 4.9 ms/step, agg 833671 bins/s -> 0.06 s/epoch; peak RSS sum 359 MB; MPS driver 59 MB
- `dlin_S512_ind1` mps x3 procs: 6.2 ms/step, agg 1975319 bins/s -> 0.02 s/epoch; peak RSS sum 1071 MB; MPS driver 59 MB
- `dlin_S512_ind1` cpu x1 procs (threads 1): 5.8 ms/step, agg 705635 bins/s -> 0.07 s/epoch; peak RSS sum 365 MB; MPS driver 0 MB
- `tm_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` mps x1 procs: 36.9 ms/step, agg 110867 bins/s -> 0.43 s/epoch; peak RSS sum 443 MB; MPS driver 371 MB
- `tm_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` mps x3 procs: 87.3 ms/step, agg 140731 bins/s -> 0.34 s/epoch; peak RSS sum 1365 MB; MPS driver 371 MB

## Invariants (`smoke_opt5.py`)

23/23 checks passed (all_pass=True); details in `runs/archzoo/_smoke/opt5/smoke_opt5_invariants.json`.

