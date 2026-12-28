# HPO smoke_stack_hpo — trials (val-only; test split never built)

- model `stack` · protocol `intra` cell `mESC` nf 9 · trial cap 2 ep / patience 2 · pruner `none` · TPE seed 42
- trials: 2 (complete 2, pruned 0, fail 0) · elapsed 10 s

| # | state | val KL (best) | epochs run | best ep | cap bound | stop | dur s | params |
|---|---|---|---|---|---|---|---|---|
| 1 | COMPLETE | 0.04662 | 2 | 1 | True | cap | 3.7682371139526367 | `{"model_config": {"model_type": "bilstm", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1}, "lr": 0.0005595074635794797, "weight_decay": 0.00023233503515390126, "lam": 0.05269751777340593}` |
| 0 | COMPLETE | 0.04681 | 2 | 2 | True | cap | 5.959410905838013 | `{"model_config": {"model_type": "mlp", "context": 32, "hidden": 128, "layers": 1, "dropout": 0.1}, "lr": 0.0005418282319533242, "weight_decay": 0.0007476312062252305, "lam": 0.13411788774467906}` |
