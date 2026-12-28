# HPO probe — trials (val-only; test split never built)

- model `stack` · protocol `intra` cell `H1` nf 9 · trial cap 300 ep / patience 60 · pruner `none` · TPE seed 42
- trials: 3 (complete 3, pruned 0, fail 0) · elapsed 114 s

| # | state | val KL (best) | epochs run | best ep | cap bound | stop | dur s | params |
|---|---|---|---|---|---|---|---|---|
| 1 | COMPLETE | 0.03615 | 107 | 47 | False | early_stop | 67.05704498291016 | `{"model_config": {"model_type": "bilstm", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1}, "lr": 0.0005595074635794797, "weight_decay": 0.00023233503515390126, "lam": 0.05269751777340593}` |
| 0 | COMPLETE | 0.03671 | 78 | 18 | False | early_stop | 26.827300786972046 | `{"model_config": {"model_type": "mlp", "context": 32, "hidden": 128, "layers": 1, "dropout": 0.1}, "lr": 0.0005418282319533242, "weight_decay": 0.0007476312062252305, "lam": 0.13411788774467906}` |
| 2 | COMPLETE | 0.03685 | 63 | 3 | False | early_stop | 19.63008403778076 | `{"model_config": {"model_type": "mlp", "context": 64, "hidden": 64, "layers": 1, "dropout": 0.1}, "lr": 0.00045745782054754043, "weight_decay": 0.0006516990611177178, "lam": 0.7614139119869378}` |
