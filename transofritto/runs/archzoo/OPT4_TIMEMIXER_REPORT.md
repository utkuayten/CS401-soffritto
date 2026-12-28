# Option 4 — TimeMixer full-chromosome multi-scale backbone

Generated 2026-12-28T04:59:06+03:00 by `repo/transofritto/archzoo_hic/summarize_opt34.py` from saved metrics/trials JSONs (no fabricated numbers).

## Implementation

- Faithful pure-PyTorch re-implementation of the TimeMixer encoder core (ICLR 2024, `kwuking/TimeMixer`, `models/TimeMixer.py`, `channel_independence=0` path) adapted to per-bin 16-class labeling (`repo/transofritto/archzoo_hic/timemixer_hic.py`).
- Multi-scale inputs: repeated average pooling (kernel = stride = `downsample_window` = 2) -> lengths `seg_len // 2^i`; per-scale linear embedding (`DataEmbedding_wo_pos` = Linear(C -> d_model)).
- `e_layers` Past-Decomposable-Mixing blocks: moving-average decomposition (replicate boundary padding, odd `moving_avg` kernel) into seasonal = x - trend and trend; cross-layer MLP (d -> d_ff -> d, GELU) on both; bottom-up **season** mixing (`MultiScaleSeasonMixing`: Linear(L_i -> L_{i+1}) -> GELU -> Linear over the time axis, added to the next coarser scale); top-down **trend** mixing (`MultiScaleTrendMixing`: Linear(L_{i+1} -> L_i) -> GELU -> Linear, added to the next finer scale); out_i = mixed season_i + mixed trend_i (official ci=0 path; `residual=True` adds the official ci=1 residual `ori + out_cross_layer(out)`; `layer_norm=True` enables the official block's (otherwise unused) input LayerNorm).
- Per-bin output: head_mode `sum` = official multi-predictor-mixing analogue: one Linear(d -> 16) head per scale, coarser-scale logits nearest-upsampled to the bin grid and summed, then LogSoftmax; `finest` = head on the scale-0 representation only.
- Variable-length chromosomes: the time-mixing linear layers have fixed S-dependent shapes, so the model runs on `seg_len`-bin segments (official TimeMixer is a fixed-seq_len forecaster).  Evaluation covers every bin exactly once: non-overlapping tiles of `seg_len`, last tile right-aligned to the chromosome end, only uncovered bins kept (L < seg_len: zero-pad + first L bins).  Training: `round(L/seg_len)` random crops per chromosome per epoch, shuffled into batches of `batch_size` segments; short chromosomes zero-padded and masked out of the loss (masked batchmean KL = mean per-row KL over valid bins). Parity vs a literal copy of the official `PastDecomposableMixing` (ci=0): max abs diff 0.0.

## Tuning search space (val chr6 only)

`{"d_model": [32, 64, 96, 128], "e_layers": [1, 2, 3, 4], "n_scales": [2, 3, 4], "moving_avg": [7, 15, 25, 51], "seg_len": [256, 512], "d_ff_factor": [1.0, 2.0, 4.0], "head_mode": ["sum", "finest"], "residual": [false, true], "dropout": [0.0, 0.1], "lr": "log-uniform [3e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"downsample_window": 2, "batch_size": 8, "layer_norm": false}}`

Objective: best val chr6 full-chromosome KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only; test chr9 split never built during HPO"}

## HPO trials (val chr6 only — test chr9 never built or evaluated during HPO)

### HPO study `timemixer_9f` (val chr6 only; test chr9 never built)

- trials: 21 (complete 18, pruned 0, fail 0); epoch cap 120 / patience 30; device mps (2 workers); search space: `{"d_model": [32, 64, 96, 128], "e_layers": [1, 2, 3, 4], "n_scales": [2, 3, 4], "moving_avg": [7, 15, 25, 51], "seg_len": [256, 512], "d_ff_factor": [1.0, 2.0, 4.0], "head_mode": ["sum", "finest"], "residual": [false, true], "dropout": [0.0, 0.1], "lr": "log-uniform [3e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"downsample_window": 2, "batch_size": 8, "layer_norm": false}}`
- best: val chr6 **0.04003** @ep115 (120 ep, cap binding True) `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.0017223593899425252, "weight_decay": 0.019082043649223147}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t03_d64_e4_sc2_ma7_S512_ff4_res1_hdfinest_dr0.1 | 0.04003 | 115 | 120 | True | 2631824 | 1.72e-03 | 1.91e-02 | `{"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}` |
| 2 | t11_d64_e4_sc3_ma7_S256_ff1_res1_hdfinest_dr0 | 0.04028 | 114 | 120 | True | 810128 | 1.10e-03 | 6.21e-03 | `{"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 256, "d_ff_factor": 1.0, "head_mode": "finest", "residual": true, "dropout": 0.0}` |
| 3 | t13_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 0.04044 | 115 | 120 | True | 3224720 | 1.80e-03 | 9.39e-02 | `{"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}` |
| 4 | t16_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 0.04198 | 95 | 120 | True | 2434560 | 3.59e-03 | 3.58e-03 | `{"d_model": 64, "e_layers": 3, "n_scales": 4, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "sum", "residual": false, "dropout": 0.0}` |
| 5 | t09_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 0.04324 | 97 | 120 | True | 2434560 | 1.52e-03 | 2.80e-03 | `{"d_model": 64, "e_layers": 3, "n_scales": 4, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "sum", "residual": false, "dropout": 0.0}` |

### HPO study `timemixer_9f_confirm` (val chr6 only; test chr9 never built)

- fixed-config confirmation study (4 configs, 4 completed) ; epoch cap 300 / patience 60; device mps (3 workers); search space: `"fixed list confirm_configs.json: top HPO configs (val chr6) re-run at a longer epoch budget"`
- best: val chr6 **0.03762** @ep278 (300 ep, cap binding True) `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.001799428504645618, "weight_decay": 0.09390203547622014}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | f02_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 0.03762 | 278 | 300 | True | 3224720 | 1.80e-03 | 9.39e-02 | `{"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}` |
| 2 | f00_d64_e4_sc2_ma7_S512_ff4_res1_hdfinest_dr0.1 | 0.03814 | 263 | 300 | True | 2631824 | 1.72e-03 | 1.91e-02 | `{"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}` |
| 3 | f01_d64_e4_sc3_ma7_S256_ff1_res1_hdfinest_dr0 | 0.03897 | 157 | 217 | False | 810128 | 1.10e-03 | 6.21e-03 | `{"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 256, "d_ff_factor": 1.0, "head_mode": "finest", "residual": true, "dropout": 0.0}` |
| 4 | f03_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 0.04198 | 95 | 155 | False | 2434560 | 3.59e-03 | 3.58e-03 | `{"d_model": 64, "e_layers": 3, "n_scales": 4, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "sum", "residual": false, "dropout": 0.0}` |

## Final runs (seeds 42/43/44; test chr9 evaluated ONCE per run with the best-val checkpoint)

| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_10f_s42 | 10f | 42 | 0.03791 | 0.03820 | 0.9376 | 0.9252 | 186 | 246 / 600 | False | 495 | 1.96 | 3,224,784 | 0.0e+00 |
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_10f_s43 | 10f | 43 | 0.03662 | 0.03779 | 0.9408 | 0.9283 | 191 | 251 / 600 | False | 495 | 1.93 | 3,224,784 | 0.0e+00 |
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_10f_s44 | 10f | 44 | 0.03748 | 0.03889 | 0.9392 | 0.9256 | 192 | 252 / 600 | False | 382 | 1.58 | 3,224,784 | 0.0e+00 |
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_9f_s42 | 9f | 42 | 0.03658 | 0.03947 | 0.9411 | 0.9262 | 313 | 373 / 600 | False | 630 | 1.41 | 3,224,720 | 0.0e+00 |
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_9f_s43 | 9f | 43 | 0.03771 | 0.03767 | 0.9379 | 0.9269 | 206 | 266 / 600 | False | 413 | 1.33 | 3,224,720 | 0.0e+00 |
| az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_9f_s44 | 9f | 44 | 0.03870 | 0.03829 | 0.9369 | 0.9254 | 196 | 256 / 600 | False | 395 | 1.33 | 3,224,720 | 0.0e+00 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 10f | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | +0.00047 | -0.00054 | -0.00153 ± 0.00046 (3/3) | -0.00244 ± 0.00182 (3/3) | +0.00036 ± 0.00040 (1/3) | +0.00293 ± 0.00081 (0/3) | +0.00159 ± 0.00086 (0/3) | +0.00103 ± 0.00084 (0/3) |
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 9f | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | +0.00079 | -0.00035 | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00156 ± 0.00102 (0/3) | +0.00065 ± 0.00107 (1/3) |

Reference rows (same protocol, seeds 42/43/44):

- frozen Soffritto teacher: val chr6 0.03687 / test chr9 0.03883
- raw Soffritto BiLSTM 9f: val 0.03932 / test 0.04096; 10f: val 0.03887 / test 0.04073
- Soffritto + EMA0.9999 9f: val 0.03740 / test 0.03585; 10f: val 0.03698 / test 0.03536
- Option 1 stack residual 9f (conv 64/3): val 0.03610 / test 0.03783; 10f (mlp 256/1): val 0.03575 / test 0.03727

## Benchmark (memory / throughput)

Full table: `runs/archzoo/_bench/BENCH_OPT34.md` (steps per worker: 8; training epoch = 47224 bins).

- `tm_d64_e2_sc3_S256` mps x1 procs: 16.1 ms/step, agg 127379 bins/s -> 0.37 s/epoch; peak RSS sum 399 MB; MPS driver 75 MB
- `tm_d64_e2_sc3_S256` mps x3 procs: 17.5 ms/step, agg 351561 bins/s -> 0.13 s/epoch; peak RSS sum 1188 MB; MPS driver 75 MB
- `tm_d64_e2_sc3_S256` cpu x1 procs (threads 1): 24.8 ms/step, agg 82736 bins/s -> 0.57 s/epoch; peak RSS sum 395 MB; MPS driver 0 MB
- `tm_d64_e2_sc3_S256` cpu x8 procs (threads 1): 58.2 ms/step, agg 282806 bins/s -> 0.17 s/epoch; peak RSS sum 3017 MB; MPS driver 0 MB
- `tm_d64_e2_sc3_S512` mps x1 procs: 16.6 ms/step, agg 246472 bins/s -> 0.19 s/epoch; peak RSS sum 412 MB; MPS driver 131 MB
- `tm_d64_e2_sc3_S512` mps x3 procs: 27.5 ms/step, agg 446574 bins/s -> 0.11 s/epoch; peak RSS sum 1245 MB; MPS driver 131 MB
- `tm_d64_e2_sc3_S512` cpu x1 procs (threads 1): 50.8 ms/step, agg 80613 bins/s -> 0.59 s/epoch; peak RSS sum 497 MB; MPS driver 0 MB
- `tm_d64_e2_sc3_S512` cpu x8 procs (threads 1): 130.3 ms/step, agg 252150 bins/s -> 0.19 s/epoch; peak RSS sum 3502 MB; MPS driver 0 MB
- `tm_d96_e3_sc4_S512` mps x1 procs: 30.6 ms/step, agg 133995 bins/s -> 0.35 s/epoch; peak RSS sum 454 MB; MPS driver 228 MB
- `tm_d96_e3_sc4_S512` mps x3 procs: 37.6 ms/step, agg 327999 bins/s -> 0.14 s/epoch; peak RSS sum 1370 MB; MPS driver 228 MB
- `tm_d96_e3_sc4_S512` cpu x1 procs (threads 1): 129.8 ms/step, agg 31565 bins/s -> 1.50 s/epoch; peak RSS sum 683 MB; MPS driver 0 MB
- `tm_d96_e3_sc4_S512` cpu x8 procs (threads 1): 322.9 ms/step, agg 101515 bins/s -> 0.47 s/epoch; peak RSS sum 4720 MB; MPS driver 0 MB
- `tm_d128_e4_sc4_S1024` mps x1 procs: 184.1 ms/step, agg 44506 bins/s -> 1.06 s/epoch; peak RSS sum 499 MB; MPS driver 1269 MB
- `tm_d128_e4_sc4_S1024` mps x3 procs: 508.6 ms/step, agg 48328 bins/s -> 0.98 s/epoch; peak RSS sum 1381 MB; MPS driver 1269 MB
- `tm_d128_e4_sc4_S1024` cpu x1 procs (threads 1): 997.1 ms/step, agg 8216 bins/s -> 5.75 s/epoch; peak RSS sum 1804 MB; MPS driver 0 MB
- `tm_d128_e4_sc4_S1024` cpu x8 procs (threads 1): 4421.3 ms/step, agg 14823 bins/s -> 3.19 s/epoch; peak RSS sum 10704 MB; MPS driver 0 MB

## Invariants (`smoke_opt34.py`)

26/26 checks passed (all_pass=True); details in `runs/archzoo/_smoke/opt34/smoke_opt34_invariants.json`.

## Verdict

- `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` 10f: val 0.03734 ± 0.00066, test 0.03829 ± 0.00056 (n=3). vs teacher (0.03687/0.03883): +0.00047 / -0.00054; vs raw Soffritto same nf (0.03887/0.04073): -0.00153 / -0.00244; vs EMA0.9999 (0.03698/0.03536): +0.00036 / +0.00293; vs stack (0.03575/0.03727): +0.00159 / +0.00103.
  - paired vs raw Soffritto (same nf): val Δ -0.00153 ± 0.00046 (3/3), test Δ -0.00244 ± 0.00182 (3/3); paired vs stack: val Δ +0.00159 ± 0.00086 (0/3), test Δ +0.00103 ± 0.00084 (0/3).
- `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` 9f: val 0.03766 ± 0.00106, test 0.03848 ± 0.00091 (n=3). vs teacher (0.03687/0.03883): +0.00079 / -0.00035; vs raw Soffritto same nf (0.03932/0.04096): -0.00165 / -0.00248; vs EMA0.9999 (0.03740/0.03585): +0.00027 / +0.00263; vs stack (0.03610/0.03783): +0.00156 / +0.00065.
  - paired vs raw Soffritto (same nf): val Δ -0.00165 ± 0.00015 (3/3), test Δ -0.00248 ± 0.00157 (3/3); paired vs stack: val Δ +0.00156 ± 0.00102 (0/3), test Δ +0.00065 ± 0.00107 (1/3).

