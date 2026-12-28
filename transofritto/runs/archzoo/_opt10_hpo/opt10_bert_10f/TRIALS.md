# Option 10 HPO — study opt10_bert_10f (val chr6 only, 32 ep / patience 10, seed 42)

Updated 2026-12-28 13:36:37 by `tune_opt10.py`.

| rank | run_id | nf | mode | seed | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t003_plain_d64e4h2ff128_s32_dr0.038_rt0_nf1_lr4.7e-03_wd1.2e-05_b256 | 10f | plain | 42 | 0.05821 | 7 | 17 | False | 26.61 | 453 | 177744 | `{"batch_size": 256, "d_ff": 128, "d_model": 64, "dropout": 0.038, "lr": 0.004667, "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false, "seq_len": 32, "weight_decay": 1.206e-05}` |
| 2 | t000_teach_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | 10f | teacher_history | 42 | 0.05968 | 4 | 14 | False | 43.74 | 617 | 742048 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |
| 3 | t002_plain_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | 10f | plain | 42 | 0.05999 | 5 | 15 | False | 36.16 | 559 | 680464 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |

## Failed

- t004_teach_d64e3h4ff1024_s128_dr0.286_rt0_nf1_lr3.8e-03_wd4.6e-04_b256: ] [t004_teach_d64e3h4ff1024_s128_dr0.286_rt0_nf1_lr3.8e-03_wd4.6e-04_b256] epoch 005 train_kl=0.06033 val_kl=0.06932 best=0.06247@3 135.41s
[2026-12-28 13:23:07] [t004_teach_d64e3h4ff1024_s128_dr0.286_rt0_nf1_lr3.8e-03_wd4.6e-04_b256] epoch 006 train_kl=0.05837 val_kl=0.06379 best=0.06247@3 138.56s

- t005_plain_d64e6h2ff128_s64_dr0.006_rt0_nf1_lr4.2e-04_wd7.6e-04_b256: :22:08] [t005_plain_d64e6h2ff128_s64_dr0.006_rt0_nf1_lr4.2e-04_wd7.6e-04_b256] epoch 004 train_kl=0.06427 val_kl=0.07181 best=0.07035@3 80.89s
[2026-12-28 13:23:29] [t005_plain_d64e6h2ff128_s64_dr0.006_rt0_nf1_lr4.2e-04_wd7.6e-04_b256] epoch 005 train_kl=0.06065 val_kl=0.06164 best=0.06164@5 79.81s

