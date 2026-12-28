# Option 10B fine-tune trials (45 ep / patience 12, val chr6 only)

Updated 2026-12-28 14:57:08 by `run_opt10_jobs.py`.

| rank | run_id | tag | nf | val chr6 KL | test chr9 KL | best ep | epochs run | cap | ep s | wall s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ft_mr05_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05749 | - | 7 | 19 | False | 7.05 | 138 | 321376 |
| 2 | ft_base_ep40_lr3e-4 | opt10b_ft_trial | 10 | 0.05789 | - | 12 | 24 | False | 17.49 | 436 | 321376 |
| 3 | ft_p8s4_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05789 | - | 5 | 17 | False | 15.74 | 275 | 247264 |
| 4 | ft_mr03_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05811 | - | 5 | 17 | False | 7.94 | 166 | 321376 |
| 5 | ft_base_ep20_lr1e-3 | opt10b_ft_trial | 10 | 0.05851 | - | 5 | 17 | False | 17.35 | 319 | 321376 |
| 6 | ft_base_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05876 | - | 7 | 19 | False | 17.64 | 355 | 321376 |
| 7 | ft_d128e3_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05905 | - | 3 | 15 | False | 19.76 | 356 | 982048 |
| 8 | ft_base_ep10_lr1e-3 | opt10b_ft_trial | 10 | 0.05916 | - | 5 | 17 | False | 17.57 | 318 | 321376 |
| 9 | ft_mr06_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05930 | - | 5 | 17 | False | 7.13 | 132 | 321376 |
| 10 | ft_p4s2_ep40_lr1e-3 | opt10b_ft_trial | 10 | 0.05948 | - | 3 | 15 | False | 12.90 | 186 | 343520 |
| 11 | ft_base_ep40_lr3e-3 | opt10b_ft_trial | 10 | 0.05986 | - | 5 | 17 | False | 17.41 | 308 | 321376 |
| 12 | ft_base_scratch_lr3e-4 | opt10b_ft_trial | 10 | 0.06122 | - | 10 | 22 | False | 17.51 | 383 | 321376 |
| 13 | ft_base_scratch_lr1e-3 | opt10b_ft_trial | 10 | 0.06178 | - | 5 | 17 | False | 17.64 | 313 | 321376 |
