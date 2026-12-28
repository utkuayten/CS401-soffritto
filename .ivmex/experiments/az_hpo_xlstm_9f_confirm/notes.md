# HPO az_hpo_xlstm_9f_confirm

- objective: Optuna TPE HPO (val chr6 only) for the xlstm full-chromosome backbone, 9f
- val chr6 only; test chr9 never built during HPO
- trials: 4 (None)
- best: trial run `f01_d96_L2_h4_ffn2_bi1_ck128_dr0.1` val chr6 0.04140 @ep18 (48 epochs, cap_binding=False)

Best config: `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "src_run": "t13_d96_L2_h4_ffn2_bi0_ck128_dr0.1", "note": "HPO best + bidirectional mLSTM (chunk-local, 2 streams)"}`

Full trial table: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt34_hpo/xlstm_9f_confirm/TRIALS.md`

## Notes
- The HPO best value is an optimistic val estimate (max over trials); the chosen config is re-run at the full final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per final run with the best-val checkpoint.
