# HPO az_hpo_timemixer_9f

- objective: Optuna TPE HPO (val chr6 only) for the timemixer full-chromosome backbone, 9f
- val chr6 only; test chr9 never built during HPO
- trials: 21 ({'COMPLETE': 18, 'PRUNED': 0, 'FAIL': 0})
- best: trial run `t03_d64_e4_sc2_ma7_S512_ff4_res1_hdfinest_dr0.1` val chr6 0.04003 @ep115 (120 epochs, cap_binding=True)

Best config: `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.0017223593899425252, "weight_decay": 0.019082043649223147}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt34_hpo/timemixer_9f/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the full final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
