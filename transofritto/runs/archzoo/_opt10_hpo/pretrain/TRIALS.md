# Option 10B pretraining (40 epochs; train chroms only; checkpoints at 10,20)

Updated 2026-12-28 14:36:32 by `run_opt10_jobs.py`.

| rank | run_id | tag | nf | val chr6 KL | test chr9 KL | best ep | epochs run | cap | ep s | wall s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 6.20 | 258 | 110864 |
| 2 | opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 6.87 | 317 | 111248 |
| 3 | opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 10.84 | 736 | 617296 |
| 4 | opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 17.81 | 703 | 106216 |
| 5 | opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 16.94 | 670 | 111248 |
| 6 | opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 14.92 | 610 | 111248 |
| 7 | opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 | ['opt10b_pretrain'] | 10 | n/a | - | - | 40 | - | 14.47 | 560 | 111248 |
