# HPO trials — teacher-stacked residual corrector (9f) — VAL chr6 only

- created: 2026-12-27T15:08:35+03:00; study `stack_resid_9f_s42`; seed 42; val chr6 only (test chr9 never built/evaluated)
- frozen teacher val chr6 KL (delta = 0): 0.03687
- trial epoch cap 120, early-stopping patience 40 (min_delta 1e-05), seg_len 256, seg_batch 16, eval_len 1024
- trials: 45 (complete 19, pruned 26, failed 0), elapsed 1152 s
- pruner: MedianPruner(n_startup_trials=8, n_warmup_steps=40, interval=10) on best-so-far val chr6 KL
- search space: model_type conv/mlp/bilstm; context (halo bins per side) [0,4,8,16,32,64]; hidden [32,64,128,256]; layers [1,2,3]; dropout [0.0,0.1]; lr log 1e-4..5e-3; weight_decay log 1e-4..1e-1; lam log 1e-3..3.0

## Top trials (complete, by best val chr6 KL)

| rank | trial | state | best val KL | best ep | epochs run | model | ctx | hidden | layers | drop | lr | wd | lam | params | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29 | COMPLETE | 0.03588 | 57 | 97 | conv | 8 | 64 | 3 | 0.0 | 2.45e-03 | 2.73e-04 | 0.0284 | 50192 | 13.34 |
| 2 | 42 | COMPLETE | 0.03591 | 60 | 100 | conv | 8 | 256 | 1 | 0.1 | 3.16e-04 | 4.58e-04 | 0.0143 | 113168 | 20.71 |
| 3 | 43 | COMPLETE | 0.03595 | 41 | 81 | mlp | 8 | 256 | 1 | 0.1 | 3.93e-04 | 1.10e-03 | 0.0124 | 113168 | 14.32 |
| 4 | 39 | COMPLETE | 0.03596 | 31 | 71 | conv | 8 | 256 | 3 | 0.1 | 3.58e-04 | 1.26e-04 | 0.00322 | 692240 | 20.53 |
| 5 | 36 | COMPLETE | 0.03598 | 41 | 81 | bilstm | 8 | 256 | 1 | 0.1 | 7.03e-04 | 1.58e-04 | 0.0134 | 587792 | 49.91 |
| 6 | 7 | COMPLETE | 0.03599 | 24 | 64 | conv | 32 | 64 | 3 | 0.0 | 2.63e-03 | 9.17e-04 | 0.00445 | 206864 | 12.36 |
| 7 | 37 | COMPLETE | 0.03600 | 31 | 71 | conv | 8 | 256 | 3 | 0.1 | 3.43e-04 | 2.83e-04 | 0.0038 | 692240 | 21.26 |
| 8 | 1 | COMPLETE | 0.03605 | 53 | 93 | bilstm | 4 | 256 | 1 | 0.1 | 5.60e-04 | 2.32e-04 | 0.0527 | 587792 | 67.06 |
| 9 | 10 | COMPLETE | 0.03610 | 57 | 97 | mlp | 32 | 64 | 3 | 0.0 | 4.00e-03 | 1.50e-02 | 0.00474 | 113424 | 18.66 |
| 10 | 11 | COMPLETE | 0.03614 | 17 | 57 | conv | 4 | 64 | 3 | 0.0 | 2.43e-03 | 2.53e-04 | 0.00125 | 30608 | 7.14 |
| 11 | 5 | COMPLETE | 0.03621 | 93 | 120 | bilstm | 32 | 64 | 1 | 0.0 | 1.54e-04 | 4.83e-04 | 0.0306 | 48656 | 71.93 |
| 12 | 35 | COMPLETE | 0.03628 | 13 | 53 | bilstm | 32 | 256 | 2 | 0.1 | 8.71e-04 | 4.38e-04 | 0.0464 | 2164752 | 69.97 |
| 13 | 26 | COMPLETE | 0.03631 | 4 | 44 | mlp | 16 | 64 | 3 | 0.0 | 4.04e-03 | 1.07e-03 | 0.00148 | 62224 | 7.23 |
| 14 | 9 | COMPLETE | 0.03640 | 13 | 53 | bilstm | 0 | 32 | 2 | 0.1 | 1.34e-03 | 1.04e-04 | 0.00362 | 41232 | 28.9 |
| 15 | 3 | COMPLETE | 0.03642 | 16 | 56 | bilstm | 16 | 64 | 1 | 0.1 | 1.15e-03 | 9.83e-04 | 0.00166 | 48656 | 32.59 |

## Best per model type

- **conv**: trial 29 val 0.03588 (ep 57, 97 ep) `{"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428}`
- **mlp**: trial 43 val 0.03595 (ep 41, 81 ep) `{"model_type": "mlp", "context": 8, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0003925428659671518, "weight_decay": 0.0010983601040796562, "lam": 0.012359054586631854}`
- **bilstm**: trial 36 val 0.03598 (ep 41, 81 ep) `{"model_type": "bilstm", "context": 8, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0007034954456844455, "weight_decay": 0.0001583635210166927, "lam": 0.013413127744630304}`

## Pruned trials

| trial | last reported best val KL | model | ctx | hidden | layers | lr | wd | lam |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.03645 | bilstm | 64 | 64 | 2 | 2.45e-03 | 4.63e-03 | 0.0694 |
| 12 | 0.03683 | conv | 4 | 256 | 1 | 5.26e-04 | 1.13e-04 | 2.67 |
| 13 | 0.03680 | conv | 32 | 64 | 2 | 4.34e-03 | 3.42e-04 | 0.0717 |
| 14 | 0.03647 | bilstm | 4 | 64 | 1 | 2.45e-03 | 1.15e-04 | 0.0839 |
| 15 | 0.03615 | bilstm | 4 | 256 | 1 | 2.59e-04 | 2.93e-04 | 0.0787 |
| 16 | 0.03639 | bilstm | 32 | 256 | 3 | 2.63e-03 | 3.95e-04 | 0.00419 |
| 17 | 0.03676 | conv | 32 | 64 | 3 | 2.31e-03 | 1.83e-03 | 0.00908 |
| 18 | 0.03612 | conv | 16 | 128 | 3 | 4.91e-03 | 5.10e-03 | 0.00606 |
| 19 | 0.03615 | bilstm | 4 | 256 | 1 | 1.24e-03 | 1.01e-03 | 0.0442 |
| 20 | 0.03642 | conv | 32 | 64 | 3 | 5.98e-04 | 2.92e-03 | 0.00388 |
| 21 | 0.03652 | mlp | 32 | 64 | 3 | 4.14e-03 | 3.86e-02 | 0.00689 |
| 22 | 0.03643 | conv | 0 | 64 | 2 | 1.83e-03 | 3.43e-02 | 0.0191 |
| 23 | 0.03635 | bilstm | 64 | 32 | 3 | 3.45e-03 | 1.93e-02 | 0.00261 |
| 24 | 0.03664 | mlp | 8 | 64 | 1 | 4.06e-03 | 4.71e-03 | 0.00429 |
| 25 | 0.03646 | mlp | 32 | 128 | 2 | 4.43e-03 | 4.55e-03 | 0.00305 |
| 27 | 0.03677 | conv | 32 | 256 | 1 | 1.70e-03 | 1.82e-04 | 0.0153 |
| 28 | 0.03645 | mlp | 32 | 128 | 3 | 4.03e-03 | 1.97e-02 | 0.00196 |
| 30 | 0.03621 | conv | 8 | 64 | 3 | 1.60e-03 | 3.40e-04 | 0.109 |
| 31 | 0.03678 | conv | 64 | 64 | 1 | 1.40e-03 | 2.88e-04 | 0.0264 |
| 32 | 0.03620 | mlp | 4 | 256 | 3 | 3.28e-03 | 9.02e-03 | 0.00405 |
| 33 | 0.03679 | conv | 32 | 64 | 1 | 3.59e-03 | 1.69e-03 | 0.00121 |
| 34 | 0.03641 | conv | 8 | 32 | 3 | 4.41e-03 | 1.03e-04 | 0.00306 |
| 38 | 0.03649 | conv | 0 | 256 | 3 | 1.33e-04 | 6.02e-04 | 0.00288 |
| 40 | 0.03650 | bilstm | 16 | 32 | 1 | 3.65e-04 | 1.14e-04 | 0.00624 |
| 41 | 0.03655 | bilstm | 8 | 256 | 3 | 6.09e-04 | 2.70e-04 | 0.00271 |
| 44 | 0.03634 | mlp | 8 | 64 | 1 | 4.40e-04 | 1.87e-03 | 0.0191 |

## Notes

- Objective = best val chr6 full-chromosome KL within the trial cap; negative = better.
- Pruning/reporting uses the best-so-far val KL at every prune interval; pruned trials are not counted as complete.
- Selection optimism: the best trial of many is an optimistic val estimate; final configs are re-run at full budget with 3 seeds and evaluated once on test chr9.

