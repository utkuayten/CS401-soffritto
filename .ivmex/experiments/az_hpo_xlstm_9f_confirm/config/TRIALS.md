# xlstm HPO trials (val chr6 only — test split never built) (xlstm_9f_confirm, fixed configs)

Updated 2026-12-28 04:42:43 by `tune_opt34.py`.

| run_id | d_model | L | h | ffn | drop | chunk | lr | wd | val KL | best ep | epochs | cap | ep s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f01_d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 2.3e-04 | 5.2e-04 | 0.04140 | 18 | 48 | False | 16.6 |
| f00_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 2.3e-04 | 5.2e-04 | 0.04663 | 28 | 58 | False | 9.4 |
| f02_d64_L4_h4_ffn1.3_bi0_ck256_dr0.1 | 64 | 4 | 4 | 1.3 | 0.1 | 256 | 2.1e-03 | 0.02 | 0.04666 | 62 | 92 | False | 10.5 |
| f03_d64_L2_h4_ffn2_bi0_ck128_dr0.1 | 64 | 2 | 4 | 2.0 | 0.1 | 128 | 5.0e-04 | 3.5e-04 | 0.04732 | 28 | 58 | False | 7.2 |

Completed 4/4 trials.
