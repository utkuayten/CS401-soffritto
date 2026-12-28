# HPO hpo_opt5_tsmixer_10f_s42

- objective: Optuna TPE HPO (val chr6 only) for tsmixer (OPT5), 10f
- val chr6 only; test chr9 never built during HPO
- trials: 16 ({'COMPLETE': 16, 'PRUNED': 0, 'FAIL': 0}); completed trial runs: 16
- best: trial run `t12_d256_e4_S128_dr0.1_nnone` val chr6 0.04509 @ep118 (120 epochs, cap_binding=True)

Best config: `{"arch_config": {"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}, "lr": 0.0009361869981390098, "weight_decay": 0.0010815691816059984}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt5_hpo/opt5_tsmixer_10f/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
