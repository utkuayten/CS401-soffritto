# Option 9 GATxSoffritto — opt9_confirm (fixed configs, 220 ep / patience 30)

Updated 2026-12-28 11:07:26 by `tune_gat_honest.py`.

| rank | run_id | nf | seed | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cf10f_D_gh64h8L2_e_none | 10f | 42 | 0.03964 | 217 | 220 | True | 15.32 | 3227 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| 2 | cf10f_E_gh64h8L1_e_none | 10f | 42 | 0.03984 | 180 | 210 | False | 15.36 | 3149 | 316944 | `{"dropout": 0.19652611782746354, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| 3 | cf9f_A_gh64h8L2_e_g05 | 9f | 42 | 0.04135 | 179 | 209 | False | 15.71 | 3215 | 315408 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| 4 | cf9f_B_gh64h8L1_e_g05 | 9f | 42 | 0.04141 | 191 | 220 | True | 15.66 | 3254 | 315408 | `{"dropout": 0.19652611782746354, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| 5 | cf10f_F_gh64h8L2_e_g05 | 10f | 42 | 0.04280 | 123 | 153 | False | 16.09 | 2588 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
