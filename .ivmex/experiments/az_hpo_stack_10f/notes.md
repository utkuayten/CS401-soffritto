# HPO az_hpo_stack_10f

- objective: Optuna HPO (val chr6 only) for the teacher-stacked residual corrector, 10f
- val chr6 only; test chr9 never built
- trials: 45 (complete 22, pruned 23, failed 0)
- elapsed: 1248 s
- teacher val chr6 KL: 0.03687
- best: trial 38 val 0.03545 `{"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831}`

Full trial tables: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_hpo_stack/stack_10f_s42/TRIALS.md`

## Notes
- Best trial is an optimistic val estimate (max over many trials); final configs are re-run at full budget (200 epochs / patience 30) with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run.
