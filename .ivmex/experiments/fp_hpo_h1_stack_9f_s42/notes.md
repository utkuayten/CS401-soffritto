# HPO fp_hpo_h1_stack_9f_s42

- objective: Val-only Optuna HPO: stack (intra, H1, 9f)
- test split never built (val-only)
- trials: 45 (complete 19, pruned 26, failed 0)
- elapsed: 2281 s
- trial budget: 300 ep cap / patience 60
- best: 45 trials (19 complete, 26 pruned, 0 failed); best trial 34 val 0.03573 `{"model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "lam": 0.008769668637784785}`

Full trial table: `runs/final_pipeline/_hpo/h1_stack_9f_s42/TRIALS.md`

