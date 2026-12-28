# HPO hpo_opt6_ablation_10f_s42

- objective: Optuna TPE HPO (val chr6 only) for ms_window (OPT6), 10f, mode teacher_history
- val chr6 only; test chr9 never built during HPO
- trials: 5 ({'COMPLETE': 5, 'PRUNED': 0, 'FAIL': 0}); completed trial runs: 5
- best: trial run `abl_rope_concat_noscale` val chr6 0.05854 @ep9 (27 epochs, cap_binding=False)

Best config: `{"arch_config": {"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "rope", "fusion": "concat", "scales": []}, "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt6_hpo/opt6_ablation_10f_s42/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
