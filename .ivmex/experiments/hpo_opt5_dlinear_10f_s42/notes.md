# HPO hpo_opt5_dlinear_10f_s42

- objective: Optuna TPE HPO (val chr6 only) for dlinear (OPT5), 10f
- val chr6 only; test chr9 never built during HPO
- trials: 16 ({'COMPLETE': 16, 'PRUNED': 0, 'FAIL': 0}); completed trial runs: 16
- best: trial run `t10_S128_ma51_ind0` val chr6 0.08054 @ep238 (250 epochs, cap_binding=True)

Best config: `{"arch_config": {"seg_len": 128, "moving_avg": 51, "individual": false}, "lr": 0.000563703939073907, "weight_decay": 4.544704141904794e-05}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt5_hpo/opt5_dlinear_10f/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
