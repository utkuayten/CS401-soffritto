# Option 10A targeted val-only grid (40 ep / patience 12, seed 42)

Updated 2026-12-28 13:57:28 by `run_opt10_jobs.py`.

| rank | run_id | tag | nf | val chr6 KL | test chr9 KL | best ep | epochs run | cap | ep s | wall s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | g_teach_d64e2h4ff256_dr1_rt1_nf0_lr1e-3 | opt10_grid | 10 | 0.05736 | - | 5 | 17 | False | 15.57 | 265 | 201440 |
| 2 | g_teach_d64e4h4ff512_dr15_rt1_nf1_lr1.5e-3 | opt10_grid | 10 | 0.05760 | - | 9 | 21 | False | 35.59 | 742 | 433504 |
| 3 | g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | opt10_grid | 10 | 0.05765 | - | 9 | 21 | False | 19.66 | 422 | 251424 |
| 4 | g_teach_d64e4h2ff128_dr038_rt0_nf1_lr4.7e-3 | opt10_grid | 10 | 0.05782 | - | 12 | 24 | False | 20.48 | 497 | 235232 |
| 5 | g_plain_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | opt10_grid | 10 | 0.05794 | - | 12 | 24 | False | 15.62 | 388 | 193936 |
| 6 | g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3_s64 | opt10_grid | 10 | 0.05962 | - | 6 | 18 | False | 37.00 | 673 | 251424 |
| 7 | g_teach_d128e3h4ff512_dr1_rt1_nf1_lr2e-3 | opt10_grid | 10 | 0.05968 | - | 7 | 19 | False | 34.83 | 587 | 742048 |
