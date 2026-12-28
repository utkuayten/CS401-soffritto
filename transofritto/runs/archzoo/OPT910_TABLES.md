# Option 9 + Option 10 — auto-generated tables (from saved metrics/trials JSONs)

## Option 9 — GATxSoffritto honest HPO + longer epochs

### Option 9 HPO — `opt9_gat_9f` (val chr6 only; test chr9 never loaded)

- trials 24 (complete 24, pruned 0), cap 90 ep / patience 12, seed 42; sum of trial wall 26797 s
- best: trial 15 val chr6 KL 0.04507 `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | ep s | params | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t015_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_eg05_s2 | 0.04507 | 90 | 90 | True | 15.75 | 315408 | `{"dropout": 0.251, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 2 | t021_gh64h8L1_hop1248_lh64ll1_dr0.197_lr2.0e-03_wd5.7e-03_eg05_s2 | 0.04555 | 87 | 90 | True | 11.24 | 315408 | `{"dropout": 0.197, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.00204, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005696}` |
| 3 | t020_gh64h8L1_hop1248_lh64ll1_dr0.27_lr4.3e-03_wd1.3e-04_el05_s2 | 0.04583 | 66 | 78 | False | 11.48 | 315408 | `{"dropout": 0.27, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.004279, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0001312}` |
| 4 | t014_gh64h8L1_hop1248_lh64ll1_dr0.25_lr1.5e-03_wd6.3e-04_eg05_s2 | 0.04647 | 89 | 90 | True | 18.02 | 315408 | `{"dropout": 0.25, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.001456, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0006266}` |
| 5 | t004_gh64h8L2_hop1248_lh64ll1_dr0.195_lr2.7e-03_wd5.0e-05_eg05_s2 | 0.04667 | 67 | 79 | False | 15.80 | 315408 | `{"dropout": 0.195, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.002742, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 5.038e-05}` |
| 6 | t009_gh16h4L1_hop124_lh32ll1_dr0.131_lr3.7e-03_wd1.9e-03_eg05_s2 | 0.04822 | 90 | 90 | True | 7.76 | 28304 | `{"dropout": 0.131, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.003674, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.001949}` |
| 7 | t002_gh16h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_el05_s2 | 0.04881 | 88 | 90 | True | 14.13 | 152656 | `{"dropout": 0.1, "edge_mode": "l0.5_s2", "gat_heads": 2, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 8 | t022_gh64h8L1_hop1248_lh32ll1_dr0.266_lr2.3e-03_wd1.3e-02_eg05_s2 | 0.04888 | 90 | 90 | True | 10.20 | 158224 | `{"dropout": 0.266, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.002283, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.01282}` |
| 9 | t019_gh8h8L2_hop1248_lh64ll1_dr0.262_lr1.5e-03_wd2.1e-05_eg05_s2 | 0.04910 | 90 | 90 | True | 8.94 | 70800 | `{"dropout": 0.262, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 8, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.001521, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 2.057e-05}` |
| 10 | t011_gh64h2L2_hop1248_lh32ll3_dr0.157_lr1.7e-03_wd9.7e-04_eg05_s2 | 0.04924 | 88 | 90 | True | 18.21 | 97040 | `{"dropout": 0.157, "edge_mode": "g0.5_s2", "gat_heads": 2, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.001721, "lstm_hidden": 32, "lstm_layers": 3, "weight_decay": 0.0009669}` |
| 11 | t016_gh16h4L1_hop124_lh32ll1_dr0.145_lr2.3e-03_wd1.8e-02_eg05_s2 | 0.05051 | 90 | 90 | True | 7.27 | 28304 | `{"dropout": 0.145, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.002296, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0181}` |
| 12 | t018_gh16h4L3_hop124_lh32ll1_dr0.209_lr1.9e-03_wd2.7e-04_eg05_s2 | 0.05213 | 90 | 90 | True | 6.99 | 28304 | `{"dropout": 0.209, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 3, "hop_set": "1-2-4", "lr": 0.001896, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0002746}` |
| 13 | t013_gh64h8L2_hop1248_lh16ll1_dr0.169_lr2.9e-03_wd9.6e-05_eg05_s2 | 0.05259 | 90 | 90 | True | 14.80 | 85776 | `{"dropout": 0.169, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.002937, "lstm_hidden": 16, "lstm_layers": 1, "weight_decay": 9.62e-05}` |
| 14 | t001_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_el05_s2 | 0.05360 | 89 | 90 | True | 14.23 | 143920 | `{"dropout": 0.1, "edge_mode": "l0.5_s2", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 15 | t017_gh32h4L1_hop124_lh32ll1_dr0.173_lr1.3e-03_wd5.6e-04_eg05_s2 | 0.05422 | 89 | 90 | True | 7.73 | 46864 | `{"dropout": 0.173, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 32, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001269, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0005626}` |
| 16 | t000_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_enone | 0.05609 | 89 | 90 | True | 13.36 | 143920 | `{"dropout": 0.1, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 17 | t006_gh64h4L1_hop124_lh16ll2_dr0.135_lr2.3e-03_wd4.1e-04_el05_s2 | 0.05615 | 89 | 90 | True | 11.31 | 50704 | `{"dropout": 0.135, "edge_mode": "l0.5_s2", "gat_heads": 4, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.002261, "lstm_hidden": 16, "lstm_layers": 2, "weight_decay": 0.0004087}` |
| 18 | t008_gh32h2L3_hop1248_lh64ll3_dr0.279_lr5.1e-04_wd1.3e-05_enone | 0.05644 | 90 | 90 | True | 23.17 | 269456 | `{"dropout": 0.279, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 32, "gat_layers": 3, "hop_set": "1-2-4-8", "lr": 0.0005079, "lstm_hidden": 64, "lstm_layers": 3, "weight_decay": 1.306e-05}` |
| 19 | t023_gh64h8L1_hop1248_lh64ll1_dr0.215_lr2.7e-04_wd5.5e-04_el05_s2 | 0.05791 | 90 | 90 | True | 8.29 | 315408 | `{"dropout": 0.215, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0002746, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0005461}` |
| 20 | t003_gh16h4L2_hop1248_lh32ll2_dr0.15_lr5.0e-04_wd1.0e-04_enone | 0.08204 | 90 | 90 | True | 9.46 | 53392 | `{"dropout": 0.15, "edge_mode": "none", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0005, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.0001}` |
| 21 | t012_gh8h4L1_hop1248_lh32ll3_dr0.052_lr3.9e-04_wd2.3e-02_el05_s2 | 0.13832 | 90 | 90 | True | 16.48 | 69200 | `{"dropout": 0.052, "edge_mode": "l0.5_s2", "gat_heads": 4, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0003901, "lstm_hidden": 32, "lstm_layers": 3, "weight_decay": 0.02266}` |
| 22 | t007_gh64h4L2_hop1248_lh32ll1_dr0.102_lr1.9e-04_wd1.1e-02_enone | 0.17338 | 90 | 90 | True | 9.82 | 83984 | `{"dropout": 0.102, "edge_mode": "none", "gat_heads": 4, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0001894, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.01106}` |
| 23 | t005_gh8h2L1_hop124_lh32ll2_dr0.078_lr2.5e-04_wd4.1e-04_enone | 0.29739 | 90 | 90 | True | 9.00 | 39472 | `{"dropout": 0.078, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.0002455, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.0004147}` |
| 24 | t010_gh64h8L2_hop124_lh32ll2_dr0.295_lr1.1e-04_wd6.6e-03_enone | 0.34149 | 90 | 90 | True | 17.14 | 183312 | `{"dropout": 0.295, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4", "lr": 0.0001083, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.006637}` |

### Option 9 HPO marginals — `opt9_gat_9f` (mean best val chr6 KL per level; descriptive, confounded)

Low-learning-rate trials are budget-limited at the 90-epoch HPO cap, which inflates their level means.

| hyperparameter | level | n trials | mean val KL | best val KL |
|---|---|---|---|---|
| gat_hidden | 16 | 5 | 0.05634 | 0.04822 |
| gat_hidden | 32 | 2 | 0.05533 | 0.05422 |
| gat_hidden | 64 | 12 | 0.08410 | 0.04507 |
| gat_hidden | 8 | 5 | 0.11890 | 0.04910 |
| gat_heads | 2 | 6 | 0.09359 | 0.04881 |
| gat_heads | 4 | 8 | 0.08187 | 0.04822 |
| gat_heads | 8 | 10 | 0.07796 | 0.04507 |
| gat_layers | 1 | 14 | 0.07485 | 0.04555 |
| gat_layers | 2 | 8 | 0.10495 | 0.04507 |
| gat_layers | 3 | 2 | 0.05428 | 0.05213 |
| hop_set | 1-2-4 | 10 | 0.10586 | 0.04822 |
| hop_set | 1-2-4-8 | 14 | 0.06696 | 0.04507 |
| lstm_hidden | 16 | 2 | 0.05437 | 0.05259 |
| lstm_hidden | 32 | 11 | 0.12144 | 0.04822 |
| lstm_hidden | 64 | 11 | 0.05014 | 0.04507 |
| lstm_layers | 1 | 14 | 0.05832 | 0.04507 |
| lstm_layers | 2 | 7 | 0.13365 | 0.04881 |
| lstm_layers | 3 | 3 | 0.08133 | 0.04924 |
| dropout | 0.1-0.2 | 13 | 0.06285 | 0.04555 |
| dropout | <0.1 | 2 | 0.21786 | 0.13832 |
| dropout | >=0.2 | 9 | 0.08259 | 0.04507 |
| lr | 1-2e-3 | 8 | 0.05121 | 0.04647 |
| lr | 2-3e-3 | 6 | 0.05006 | 0.04555 |
| lr | <1e-3 | 7 | 0.16385 | 0.05644 |
| lr | >=3e-3 | 3 | 0.04637 | 0.04507 |
| weight_decay | 1e-3-1e-2 | 4 | 0.12008 | 0.04507 |
| weight_decay | 1e-4-1e-3 | 9 | 0.08238 | 0.04583 |
| weight_decay | <1e-4 | 7 | 0.05190 | 0.04667 |
| weight_decay | >=1e-2 | 4 | 0.10277 | 0.04888 |
| edge_mode | g0.5_s2 | 12 | 0.04906 | 0.04507 |
| edge_mode | l0.5_s2 | 6 | 0.06677 | 0.04583 |
| edge_mode | none | 6 | 0.16780 | 0.05609 |

### Option 9 HPO — `opt9_gat_10f` (val chr6 only; test chr9 never loaded)

- trials 7 (complete 5, pruned 0), cap 70 ep / patience 12, seed 42; sum of trial wall 2415 s
- best: trial 1 val chr6 KL 0.04460 `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | ep s | params | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t001_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_enone | 0.04460 | 68 | 70 | True | 7.22 | 316944 | `{"dropout": 0.251, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 2 | t004_gh64h8L1_hop1248_lh64ll1_dr0.197_lr2.0e-03_wd5.7e-03_enone | 0.04486 | 70 | 70 | True | 5.87 | 316944 | `{"dropout": 0.197, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.00204, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005696}` |
| 3 | t003_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_el05_s2 | 0.04603 | 70 | 70 | True | 7.61 | 316944 | `{"dropout": 0.251, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 4 | t006_gh64h8L1_hop1248_lh64ll1_dr0.27_lr4.3e-03_wd1.3e-04_enone | 0.04612 | 54 | 66 | False | 5.80 | 316944 | `{"dropout": 0.27, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.004279, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0001312}` |
| 5 | t000_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_enone | 0.06865 | 70 | 70 | True | 8.02 | 143968 | `{"dropout": 0.1, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |

### Option 9 HPO marginals — `opt9_gat_10f` (mean best val chr6 KL per level; descriptive, confounded)

Low-learning-rate trials are budget-limited at the 90-epoch HPO cap, which inflates their level means.

| hyperparameter | level | n trials | mean val KL | best val KL |
|---|---|---|---|---|
| gat_hidden | 64 | 4 | 0.04540 | 0.04460 |
| gat_hidden | 8 | 1 | 0.06865 | 0.06865 |
| gat_heads | 2 | 1 | 0.06865 | 0.06865 |
| gat_heads | 8 | 4 | 0.04540 | 0.04460 |
| gat_layers | 1 | 3 | 0.05321 | 0.04486 |
| gat_layers | 2 | 2 | 0.04532 | 0.04460 |
| hop_set | 1-2-4 | 1 | 0.06865 | 0.06865 |
| hop_set | 1-2-4-8 | 4 | 0.04540 | 0.04460 |
| lstm_hidden | 64 | 5 | 0.05005 | 0.04460 |
| lstm_layers | 1 | 4 | 0.04540 | 0.04460 |
| lstm_layers | 2 | 1 | 0.06865 | 0.06865 |
| dropout | 0.1-0.2 | 2 | 0.05675 | 0.04486 |
| dropout | >=0.2 | 3 | 0.04558 | 0.04460 |
| lr | 1-2e-3 | 1 | 0.06865 | 0.06865 |
| lr | 2-3e-3 | 1 | 0.04486 | 0.04486 |
| lr | >=3e-3 | 3 | 0.04558 | 0.04460 |
| weight_decay | 1e-3-1e-2 | 3 | 0.04516 | 0.04460 |
| weight_decay | 1e-4-1e-3 | 1 | 0.04612 | 0.04612 |
| weight_decay | <1e-4 | 1 | 0.06865 | 0.06865 |
| edge_mode | l0.5_s2 | 1 | 0.04603 | 0.04603 |
| edge_mode | none | 4 | 0.05105 | 0.04460 |

### Option 9 confirm — top HPO configs on val chr6 at the long cap (val only)

| run_id | nf | val chr6 KL | best ep | epochs run | cap | cap binding | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|
| cf10f_D_gh64h8L2_e_none | 10f | 0.03964 | 217 | 220 | 220 | True | 15.32 | 3227 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| cf10f_E_gh64h8L1_e_none | 10f | 0.03984 | 180 | 210 | 220 | False | 15.36 | 3149 | 316944 | `{"dropout": 0.19652611782746354, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| cf9f_A_gh64h8L2_e_g05 | 9f | 0.04135 | 179 | 209 | 220 | False | 15.71 | 3215 | 315408 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| cf9f_B_gh64h8L1_e_g05 | 9f | 0.04141 | 191 | 220 | 220 | True | 15.66 | 3254 | 315408 | `{"dropout": 0.19652611782746354, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| cf10f_F_gh64h8L2_e_g05 | 10f | 0.04280 | 123 | 153 | 220 | False | 16.09 | 2588 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |

### Option 9 finals (honest, seeds 42/43/44, long cap) — grouped

| nf | edge | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs 100-ep | paired Δ test vs 100-ep | paired Δ val vs 200-ep none | paired Δ test vs 200-ep none | config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | g0.5_s2 | 0.04219 ± 0.00104 | 0.04384 ± 0.00103 | [202, 108, 205] | [240, 148, 240] | [True, False, True] | 11.51 | 315408 | -0.01413 ± 0.00192 (3/3) | -0.01295 ± 0.00126 (3/3) | -0.00395 ± 0.00077 (3/3) | -0.00241 ± 0.00095 (3/3) | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| 10f | none | 0.04022 ± 0.00099 | 0.04295 ± 0.00171 | [199, 234, 216] | [239, 240, 240] | [False, True, True] | 7.66 | 316944 | -0.01777 ± 0.00128 (3/3) | -0.01251 ± 0.00246 (3/3) | -0.00753 ± 0.00063 (3/3) | -0.00175 ± 0.00289 (2/3) | `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |

### Option 9 baselines (existing honest GAT runs)

| baseline | nf | val chr6 KL | test chr9 KL | best ep | epochs |
|---|---|---|---|---|---|
| honest GAT 100 ep | 9f | 0.05632 ± 0.00193 | 0.05679 ± 0.00219 | [100, 99, 100] | [100, 100, 100] |
| honest GAT 100 ep | 10f | 0.05799 ± 0.00215 | 0.05546 ± 0.00076 | [98, 100, 100] | [100, 100, 100] |
| opt8b 200 ep none | 9f | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | [200, 197, 198] | [200, 200, 200] |
| opt8b 200 ep edge | 9f | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | [185, 191, 199] | [200, 200, 200] |
| opt8b 200 ep none | 10f | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | [196, 199, 199] | [200, 200, 200] |
| opt8b 200 ep edge | 10f | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | [186, 200, 200] | [200, 200, 200] |
| frozen teacher | 9 | 0.03687 | 0.03883 | – | – |
| raw Soffritto (multiarch) | 9 | 0.03932 | 0.04096 | – | – |
| raw Soffritto (multiarch) | 10 | 0.03887 | 0.04073 | – | – |

---

## Option 10 — GenomicBERT (10A) + masked-patch pretraining (10B)

### Option 10A HPO — GenomicBERT (val chr6 only)

- trials 8 (complete 3, pruned 2), cap 32 ep / patience 10, seed 42
- best: trial 3 val chr6 KL 0.05821 `{"d_ff": 128, "d_model": 64, "dropout": 0.0381889646085626, "lr": 0.004666504394062258, "mode": "plain", "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false, "seq_len": 32, "weight_decay": 1.2057683079698016e-05}`

| rank | run_id | mode | nf | val chr6 KL | best ep | epochs | cap | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t003_plain_d64e4h2ff128_s32_dr0.038_rt0_nf1_lr4.7e-03_wd1.2e-05_b256 | plain | 10f | 0.05821 | 7 | 17 | False | 26.61 | 453 | 177744 | `{"batch_size": 256, "d_ff": 128, "d_model": 64, "dropout": 0.038, "lr": 0.004667, "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false, "seq_len": 32, "weight_decay": 1.206e-05}` |
| 2 | t000_teach_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | teacher_history | 10f | 0.05968 | 4 | 14 | False | 43.74 | 617 | 742048 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |
| 3 | t002_plain_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | plain | 10f | 0.05999 | 5 | 15 | False | 36.16 | 559 | 680464 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |

### Option 10A val-only grid probes (40 ep / patience 12, seed 42, 10f teacher_history unless stated)

| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | ep s | wall s | config |
|---|---|---|---|---|---|---|---|---|---|
| g_teach_d64e2h4ff256_dr1_rt1_nf0_lr1e-3 | 10f | teacher_history | 32 | 0.05736 | 5 | 17 | 15.57 | 265 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": false, "num_layers": 2, "rt2_concat": true}` lr 0.001 |
| g_teach_d64e4h4ff512_dr15_rt1_nf1_lr1.5e-3 | 10f | teacher_history | 32 | 0.05760 | 9 | 21 | 35.59 | 742 | `{"d_ff": 512, "d_model": 64, "dropout": 0.15, "n_heads": 4, "norm_first": true, "num_layers": 4, "rt2_concat": true}` lr 0.0015 |
| g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | 10f | teacher_history | 32 | 0.05765 | 9 | 21 | 19.66 | 422 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d64e4h2ff128_dr038_rt0_nf1_lr4.7e-3 | 10f | teacher_history | 32 | 0.05782 | 12 | 24 | 20.48 | 497 | `{"d_ff": 128, "d_model": 64, "dropout": 0.038, "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false}` lr 0.004667 |
| g_plain_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | 10f | plain | 32 | 0.05794 | 12 | 24 | 15.62 | 388 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3_s64 | 10f | teacher_history | 64 | 0.05962 | 6 | 18 | 37.00 | 673 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d128e3h4ff512_dr1_rt1_nf1_lr2e-3 | 10f | teacher_history | 32 | 0.05968 | 7 | 19 | 34.83 | 587 | `{"d_ff": 512, "d_model": 128, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |

### Option 10A confirm (val chr6 only, long cap)

| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | lr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_rt2flip_d64e2h4ff256_dr0.1_nf0_lr1.0e-3 | 10f | teacher_history | 32 | 0.05648 | 15 | 33 | False | 13.83 | 472 | 201312 | 0.001 |
| c1_d64e2h4ff256_dr0.1_rt1_nf0_lr1.0e-3 | 10f | teacher_history | 32 | 0.05736 | 5 | 23 | False | 13.73 | 328 | 201440 | 0.001 |
| c2_d64e4h4ff512_dr0.15_rt1_nf1_lr1.5e-3 | 10f | teacher_history | 32 | 0.05760 | 9 | 27 | False | 13.62 | 461 | 433504 | 0.0015 |
| c1_nf1_d64e2h4ff256_dr0.1_rt1_nf1_lr1.0e-3 | 10f | teacher_history | 32 | 0.05786 | 15 | 33 | False | 13.89 | 472 | 201440 | 0.001 |

### Option 10A finals — grouped (mean ± sd, seeds 42/43/44)

| nf | mode | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ val vs iTransformer teacher | paired Δ test vs iTransformer teacher | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | plain | 0.06100 ± 0.00188 | 0.06398 ± 0.00133 | [15, 8, 19] | [31, 24, 35] | [False, False, False] | 18.45 | 143760 | -0.00112 ± 0.00000 (1/1) | -0.00146 ± 0.00000 (1/1) | -0.00334 ± 0.00000 (1/1) | -0.00259 ± 0.00000 (1/1) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44 |
| 9f | teacher_history | 0.06013 ± 0.00127 | 0.06320 ± 0.00063 | [15, 9, 13] | [31, 25, 29] | [False, False, False] | 22.62 | 201248 | -0.00125 ± 0.00000 (1/1) | -0.00134 ± 0.00000 (1/1) | -0.00348 ± 0.00000 (1/1) | -0.00247 ± 0.00000 (1/1) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44 |
| 10f | plain | 0.05976 ± 0.00166 | 0.06214 ± 0.00165 | [12, 8, 6] | [28, 24, 22] | [False, False, False] | 15.06 | 143824 | +0.00125 ± 0.00177 (1/3) | -0.00215 ± 0.00178 (3/3) | -0.00029 ± 0.00251 (2/3) | -0.00240 ± 0.00053 (3/3) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44 |
| 10f | teacher_history | 0.05714 ± 0.00111 | 0.06131 ± 0.00087 | [15, 8, 17] | [31, 24, 33] | [False, False, False] | 22.58 | 201312 | -0.00137 ± 0.00125 (2/3) | -0.00297 ± 0.00065 (3/3) | -0.00291 ± 0.00186 (3/3) | -0.00323 ± 0.00197 (3/3) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44 |

### Option 10B pretraining runs (train chroms only, masked-patch reconstruction)

| run_id | nf | arch | epochs | masked MSE first → last | ep s | params | wall s |
|---|---|---|---|---|---|---|---|
| opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 4}` | 40 | 0.68113 → 0.29619 | 6.20 | 110864 | 258 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.63589 → 0.15699 | 6.87 | 111248 | 317 |
| opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 512, "d_model": 128, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 3, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.61065 → 0.08897 | 10.84 | 617296 | 736 |
| opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 4, "stride": 2}` | 40 | 0.66206 → 0.22732 | 17.81 | 106216 | 703 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.3, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.63449 → 0.14233 | 16.94 | 111248 | 670 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.6, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.65265 → 0.24735 | 14.92 | 111248 | 610 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.5, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.64015 → 0.17555 | 14.47 | 111248 | 560 |
| opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 | 9f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.5, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.68183 → 0.19259 | 6.35 | 110216 | 229 |

### Option 10B fine-tune trials (val chr6 only)

| rank | run_id | nf | init | lr | val chr6 KL | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ft_mr05_ep40_lr3e-4 | 10f | pretrained | 0.0003 | 0.05637 | 12 | 24 | False | 7.32 | 185 |
| 2 | ft_mr05_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05749 | 7 | 19 | False | 7.05 | 138 |
| 3 | ft_mr05_ep20_lr3e-4 | 10f | pretrained | 0.0003 | 0.05785 | 12 | 24 | False | 7.32 | 185 |
| 4 | ft_base_ep40_lr3e-4 | 10f | pretrained | 0.0003 | 0.05789 | 12 | 24 | False | 17.49 | 436 |
| 5 | ft_p8s4_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05789 | 5 | 17 | False | 15.74 | 275 |
| 6 | ft_mr03_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05811 | 5 | 17 | False | 7.94 | 166 |
| 7 | ft_base_ep20_lr1e-3 | 10f | pretrained | 0.001 | 0.05851 | 5 | 17 | False | 17.35 | 319 |
| 8 | ft_base_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05876 | 7 | 19 | False | 17.64 | 355 |
| 9 | ft_d128e3_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05905 | 3 | 15 | False | 19.76 | 356 |
| 10 | ft_base_ep10_lr1e-3 | 10f | pretrained | 0.001 | 0.05916 | 5 | 17 | False | 17.57 | 318 |
| 11 | ft_mr06_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05930 | 5 | 17 | False | 7.13 | 132 |
| 12 | ft_p4s2_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05948 | 3 | 15 | False | 12.90 | 186 |
| 13 | ft_base_ep40_lr3e-3 | 10f | pretrained | 0.003 | 0.05986 | 5 | 17 | False | 17.41 | 308 |
| 14 | ft_base_scratch_lr3e-4 | 10f | scratch | 0.0003 | 0.06122 | 10 | 22 | False | 17.51 | 383 |
| 15 | ft_base_scratch_lr1e-3 | 10f | scratch | 0.001 | 0.06178 | 5 | 17 | False | 17.64 | 313 |

### Option 10B finals — grouped (mean ± sd, seeds 42/43/44)

| nf | mode | init | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ pre − scratch val | paired Δ pre − scratch test | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | teacher_history | from scratch | 0.06426 ± 0.00117 | 0.06662 ± 0.00072 | [7, 9, 8] | [22, 24, 23] | [False, False, False] | 7.55 | 320864 | +0.00464 ± 0.00000 (0/1) | +0.00251 ± 0.00000 (0/1) | n/a | n/a | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44 |
| 9f | teacher_history | pretrained | 0.06123 ± 0.00025 | 0.06381 ± 0.00131 | [12, 6, 12] | [27, 21, 27] | [False, False, False] | 7.59 | 320864 | +0.00093 ± 0.00000 (0/1) | -0.00063 ± 0.00000 (1/1) | -0.00303 ± 0.00119 (3/3) | -0.00281 ± 0.00060 (3/3) | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44 |
| 10f | teacher_history | from scratch | 0.06223 ± 0.00112 | 0.06666 ± 0.00152 | [10, 8, 11] | [25, 23, 26] | [False, False, False] | 7.65 | 321376 | +0.00373 ± 0.00123 (0/3) | +0.00237 ± 0.00114 (0/3) | n/a | n/a | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44 |
| 10f | teacher_history | pretrained | 0.05787 ± 0.00134 | 0.06183 ± 0.00128 | [12, 6, 14] | [27, 21, 29] | [False, False, False] | 7.61 | 321376 | -0.00064 ± 0.00139 (2/3) | -0.00246 ± 0.00048 (3/3) | -0.00437 ± 0.00053 (3/3) | -0.00483 ± 0.00148 (3/3) | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44 |

### Windowed reference baselines (multiarch_hic, seeds 42/43/44, mean ± sd)

| arch | nf | mode | val chr6 KL | test chr9 KL |
|---|---|---|---|---|
| autoformer | 10f | plain | 0.16551 ± 0.01135 | 0.17713 ± 0.00451 |
| autoformer | 10f | teacher_history | 0.15972 ± 0.03212 | 0.16017 ± 0.02796 |
| autoformer | 9f | plain | 0.17509 ± 0.01567 | 0.20257 ± 0.03696 |
| autoformer | 9f | teacher_history | 0.15666 ± 0.00000 | 0.16762 ± 0.00000 |
| itransformer | 10f | plain | 0.07018 ± 0.00225 | 0.09155 ± 0.00277 |
| itransformer | 10f | teacher_history | 0.06005 ± 0.00095 | 0.06454 ± 0.00123 |
| itransformer | 9f | plain | 0.06682 ± 0.00078 | 0.08156 ± 0.00280 |
| itransformer | 9f | teacher_history | 0.06225 ± 0.00000 | 0.06504 ± 0.00000 |
| patchtst | 10f | plain | 0.08264 ± 0.00125 | 0.08527 ± 0.00121 |
| patchtst | 10f | teacher_history | 0.05851 ± 0.00016 | 0.06428 ± 0.00090 |
| patchtst | 9f | plain | 0.08358 ± 0.00054 | 0.08695 ± 0.00105 |
| patchtst | 9f | teacher_history | 0.06002 ± 0.00000 | 0.06391 ± 0.00000 |

Full-chromosome references: frozen teacher 0.03687 / 0.03883; raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA 0.9999 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; teacher-stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; TimeMixer 9f 0.03766 / 0.03848, 10f 0.03734 / 0.03829; TimeMixer+EMA 9f 0.03727 / 0.03718, 10f 0.03649 / 0.03665.

