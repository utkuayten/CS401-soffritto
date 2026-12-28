# Option 9 GATxSoffritto honest HPO — study opt9_gat_10f (val chr6 only, 70 ep / patience 12, seed 42)

Updated 2026-12-28 10:08:16 by `tune_gat_honest.py`.

| rank | run_id | nf | seed | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t001_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_enone | 10f | 42 | 0.04460 | 68 | 70 | True | 7.22 | 513 | 316944 | `{"dropout": 0.251, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 2 | t004_gh64h8L1_hop1248_lh64ll1_dr0.197_lr2.0e-03_wd5.7e-03_enone | 10f | 42 | 0.04486 | 70 | 70 | True | 5.87 | 415 | 316944 | `{"dropout": 0.197, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.00204, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005696}` |
| 3 | t003_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_el05_s2 | 10f | 42 | 0.04603 | 70 | 70 | True | 7.61 | 537 | 316944 | `{"dropout": 0.251, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 4 | t006_gh64h8L1_hop1248_lh64ll1_dr0.27_lr4.3e-03_wd1.3e-04_enone | 10f | 42 | 0.04612 | 54 | 66 | False | 5.80 | 384 | 316944 | `{"dropout": 0.27, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.004279, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0001312}` |
| 5 | t000_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_enone | 10f | 42 | 0.06865 | 70 | 70 | True | 8.02 | 565 | 143968 | `{"dropout": 0.1, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
