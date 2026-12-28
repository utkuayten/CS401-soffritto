# HPO az_hpo_stack_9f

- objective: Optuna HPO (val chr6 only) for the teacher-stacked residual corrector, 9f
- val chr6 only; test chr9 never built
- trials: 45 (complete 19, pruned 26, failed 0)
- elapsed: 1152 s
- teacher val chr6 KL: 0.03687
- best: trial 29 val 0.03588 `{"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428}`

Full trial tables: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_hpo_stack/stack_9f_s42/TRIALS.md`

## Notes
- Best trial is an optimistic val estimate (max over many trials); final configs are re-run at full budget (200 epochs / patience 30) with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run.
