# HPO fp_hpo_h1_stack_10f_s42

- objective: Val-only Optuna HPO: stack (intra, H1, 10f)
- test split never built (val-only)
- trials: 45 (complete 19, pruned 26, failed 0)
- elapsed: 2276 s
- trial budget: 300 ep cap / patience 60
- best: 45 trials (19 complete, 26 pruned, 0 failed); best trial 33 val 0.03508 `{"model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "lr": 0.0007581837818173038, "weight_decay": 0.00032721966395480966, "lam": 0.007655964010801867}`

Full trial table: `runs/final_pipeline/_hpo/h1_stack_10f_s42/TRIALS.md`

