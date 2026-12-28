# HPO hpo_opt5_moderntcn_10f_s42

- objective: Optuna TPE HPO (val chr6 only) for moderntcn (OPT5), 10f
- val chr6 only; test chr9 never built during HPO
- trials: 18 ({'COMPLETE': 18, 'PRUNED': 0, 'FAIL': 0}); completed trial runs: 18
- best: trial run `t17_d26-52_b1-1_k15-15_ps16_dr0` val chr6 0.04894 @ep50 (70 epochs, cap_binding=True)

Best config: `{"arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt5_hpo/opt5_moderntcn_10f/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
