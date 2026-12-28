# HPO trials — teacher-stacked residual corrector (10f) — VAL chr6 only

- created: 2026-12-27T15:29:28+03:00; study `stack_resid_10f_s42`; seed 42; val chr6 only (test chr9 never built/evaluated)
- frozen teacher val chr6 KL (delta = 0): 0.03687
- trial epoch cap 120, early-stopping patience 40 (min_delta 1e-05), seg_len 256, seg_batch 16, eval_len 1024
- trials: 45 (complete 22, pruned 23, failed 0), elapsed 1248 s
- pruner: MedianPruner(n_startup_trials=8, n_warmup_steps=40, interval=10) on best-so-far val chr6 KL
- search space: model_type conv/mlp/bilstm; context (halo bins per side) [0,4,8,16,32,64]; hidden [32,64,128,256]; layers [1,2,3]; dropout [0.0,0.1]; lr log 1e-4..5e-3; weight_decay log 1e-4..1e-1; lam log 1e-3..3.0

## Top trials (complete, by best val chr6 KL)

| rank | trial | state | best val KL | best ep | epochs run | model | ctx | hidden | layers | drop | lr | wd | lam | params | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 38 | COMPLETE | 0.03545 | 85 | 120 | mlp | 4 | 256 | 1 | 0.1 | 6.25e-04 | 2.13e-03 | 0.00622 | 64272 | 16.62 |
| 2 | 39 | COMPLETE | 0.03560 | 78 | 118 | conv | 4 | 256 | 1 | 0.1 | 5.22e-04 | 3.89e-03 | 0.00976 | 64272 | 20.17 |
| 3 | 35 | COMPLETE | 0.03561 | 78 | 118 | mlp | 4 | 64 | 1 | 0.0 | 5.26e-04 | 1.57e-04 | 0.0017 | 16080 | 16.0 |
| 4 | 10 | COMPLETE | 0.03561 | 27 | 67 | bilstm | 16 | 64 | 1 | 0.1 | 1.84e-03 | 3.35e-03 | 0.00186 | 49168 | 39.91 |
| 5 | 27 | COMPLETE | 0.03563 | 60 | 100 | mlp | 4 | 256 | 1 | 0.0 | 8.18e-04 | 5.51e-04 | 0.00514 | 64272 | 9.69 |
| 6 | 32 | COMPLETE | 0.03566 | 39 | 79 | mlp | 4 | 256 | 1 | 0.0 | 7.93e-04 | 2.06e-03 | 0.00393 | 64272 | 8.88 |
| 7 | 37 | COMPLETE | 0.03570 | 99 | 120 | mlp | 4 | 64 | 1 | 0.0 | 5.70e-04 | 8.43e-04 | 0.0129 | 16080 | 16.29 |
| 8 | 3 | COMPLETE | 0.03582 | 41 | 81 | bilstm | 16 | 64 | 1 | 0.1 | 1.15e-03 | 9.83e-04 | 0.00166 | 49168 | 44.87 |
| 9 | 1 | COMPLETE | 0.03588 | 53 | 93 | bilstm | 4 | 256 | 1 | 0.1 | 5.60e-04 | 2.32e-04 | 0.0527 | 589840 | 55.02 |
| 10 | 30 | COMPLETE | 0.03591 | 32 | 72 | mlp | 4 | 256 | 3 | 0.0 | 1.15e-03 | 1.64e-04 | 0.00525 | 195856 | 13.86 |
| 11 | 15 | COMPLETE | 0.03594 | 53 | 93 | mlp | 64 | 128 | 2 | 0.1 | 1.98e-03 | 1.59e-03 | 0.00148 | 448016 | 31.93 |
| 12 | 33 | COMPLETE | 0.03595 | 27 | 67 | bilstm | 4 | 256 | 1 | 0.0 | 6.17e-04 | 2.57e-03 | 0.00148 | 589840 | 40.27 |
| 13 | 17 | COMPLETE | 0.03598 | 60 | 100 | bilstm | 16 | 64 | 1 | 0.0 | 3.44e-03 | 6.13e-02 | 0.012 | 49168 | 55.69 |
| 14 | 11 | COMPLETE | 0.03602 | 43 | 83 | bilstm | 16 | 64 | 1 | 0.1 | 2.30e-03 | 9.49e-04 | 0.00296 | 49168 | 45.87 |
| 15 | 20 | COMPLETE | 0.03606 | 27 | 67 | conv | 16 | 32 | 1 | 0.0 | 8.89e-04 | 2.36e-04 | 0.00138 | 28016 | 9.22 |

## Best per model type

- **conv**: trial 39 val 0.03560 (ep 78, 118 ep) `{"model_type": "conv", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.00052238022758744, "weight_decay": 0.0038850872808006754, "lam": 0.00975984498926461}`
- **mlp**: trial 38 val 0.03545 (ep 85, 120 ep) `{"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831}`
- **bilstm**: trial 10 val 0.03561 (ep 27, 67 ep) `{"model_type": "bilstm", "context": 16, "hidden": 64, "layers": 1, "dropout": 0.1, "lr": 0.0018438327811534977, "weight_decay": 0.0033476091278678696, "lam": 0.001861210824796412}`

## Pruned trials

| trial | last reported best val KL | model | ctx | hidden | layers | lr | wd | lam |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.03687 | bilstm | 64 | 64 | 2 | 2.45e-03 | 4.63e-03 | 0.0694 |
| 12 | 0.03630 | mlp | 0 | 64 | 1 | 6.00e-04 | 5.45e-03 | 0.0012 |
| 13 | 0.03640 | bilstm | 16 | 64 | 1 | 3.67e-04 | 4.04e-03 | 0.00111 |
| 14 | 0.03643 | bilstm | 8 | 128 | 3 | 1.33e-03 | 1.71e-02 | 0.00126 |
| 16 | 0.03619 | bilstm | 32 | 256 | 1 | 3.16e-03 | 6.78e-03 | 0.0114 |
| 18 | 0.03610 | conv | 16 | 128 | 3 | 1.56e-03 | 4.02e-04 | 0.00252 |
| 19 | 0.03680 | bilstm | 16 | 64 | 3 | 6.27e-04 | 1.65e-03 | 0.0261 |
| 21 | 0.03648 | bilstm | 4 | 256 | 1 | 7.75e-04 | 1.93e-04 | 0.162 |
| 22 | 0.03650 | bilstm | 16 | 256 | 2 | 1.81e-04 | 1.57e-04 | 0.0567 |
| 23 | 0.03646 | bilstm | 4 | 32 | 1 | 2.69e-04 | 9.30e-04 | 0.0126 |
| 24 | 0.03633 | bilstm | 64 | 256 | 1 | 8.36e-04 | 4.25e-04 | 0.00119 |
| 25 | 0.03625 | bilstm | 0 | 128 | 1 | 2.78e-03 | 7.73e-03 | 0.00149 |
| 26 | 0.03646 | bilstm | 16 | 32 | 2 | 7.60e-04 | 2.04e-02 | 0.00306 |
| 28 | 0.03624 | mlp | 0 | 256 | 1 | 2.78e-04 | 1.26e-03 | 0.0262 |
| 29 | 0.03605 | mlp | 4 | 256 | 2 | 1.09e-03 | 8.08e-03 | 0.0142 |
| 31 | 0.03607 | bilstm | 16 | 256 | 1 | 8.46e-04 | 1.82e-04 | 0.0151 |
| 34 | 0.03632 | mlp | 64 | 256 | 1 | 5.05e-04 | 6.09e-03 | 0.002 |
| 36 | 0.03623 | mlp | 4 | 128 | 1 | 2.30e-03 | 6.43e-04 | 0.00947 |
| 40 | 0.03568 | mlp | 4 | 64 | 2 | 3.97e-04 | 1.87e-04 | 0.00113 |
| 41 | 0.03652 | mlp | 4 | 256 | 1 | 1.56e-03 | 1.26e-02 | 0.0791 |
| 42 | 0.03607 | mlp | 8 | 256 | 1 | 8.57e-04 | 4.33e-03 | 0.00746 |
| 43 | 0.03588 | conv | 4 | 256 | 1 | 7.85e-04 | 6.24e-03 | 0.0025 |
| 44 | 0.03646 | mlp | 32 | 64 | 1 | 1.47e-03 | 4.09e-04 | 0.00148 |

## Notes

- Objective = best val chr6 full-chromosome KL within the trial cap; negative = better.
- Pruning/reporting uses the best-so-far val KL at every prune interval; pruned trials are not counted as complete.
- Selection optimism: the best trial of many is an optimistic val estimate; final configs are re-run at full budget with 3 seeds and evaluated once on test chr9.

