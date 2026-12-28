# HPO hpo_opt6_ms_10f_teacher_s42

- objective: Optuna TPE HPO (val chr6 only) for ms_window (OPT6), 10f, mode teacher_history
- val chr6 only; test chr9 never built during HPO
- trials: 21 ({'COMPLETE': 21, 'PRUNED': 0, 'FAIL': 0}); completed trial runs: 21
- best: trial run `t03_inv_d128_e2_scnoscale_dr0` val chr6 0.05832 @ep9 (27 epochs, cap_binding=False)

Best config: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "tag_params": {"pos_enc": "alibi", "fusion": "gate", "patch_cfg": "16x8", "scales_key": "none", "d_ff_factor": 4.0}}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt6_hpo/opt6_ms_10f_teacher/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
