# HPO az_hpo_timemixer_9f_confirm

- objective: Optuna TPE HPO (val chr6 only) for the timemixer full-chromosome backbone, 9f
- val chr6 only; test chr9 never built during HPO
- trials: 4 (None)
- best: trial run `f02_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` val chr6 0.03762 @ep278 (300 epochs, cap_binding=True)

Best config: `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.001799428504645618, "weight_decay": 0.09390203547622014, "src_run": "t13_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1", "hpo_val": 0.04044194892048836}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt34_hpo/timemixer_9f_confirm/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the full final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
