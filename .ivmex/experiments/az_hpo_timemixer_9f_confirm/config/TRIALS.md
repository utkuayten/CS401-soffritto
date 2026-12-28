# timemixer HPO trials (val chr6 only — test split never built) (timemixer_9f_confirm, fixed configs)

Updated 2026-12-28 04:22:52 by `tune_opt34.py`.

| run_id | d_model | e | sc | ma | S | ff | head | res | drop | lr | wd | val KL | best ep | epochs | cap | ep s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f02_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 64 | 4 | 3 | 7 | 512 | 4.0 | finest | 1 | 0.1 | 1.8e-03 | 0.09 | 0.03762 | 278 | 300 | True | 1.44 |
| f00_d64_e4_sc2_ma7_S512_ff4_res1_hdfinest_dr0.1 | 64 | 4 | 2 | 7 | 512 | 4.0 | finest | 1 | 0.1 | 1.7e-03 | 0.02 | 0.03814 | 263 | 300 | True | 1.09 |
| f01_d64_e4_sc3_ma7_S256_ff1_res1_hdfinest_dr0 | 64 | 4 | 3 | 7 | 256 | 1.0 | finest | 1 | 0.0 | 1.1e-03 | 6.2e-03 | 0.03897 | 157 | 217 | False | 2.41 |
| f03_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 64 | 3 | 4 | 7 | 512 | 4.0 | sum | 0 | 0.0 | 3.6e-03 | 3.6e-03 | 0.04198 | 95 | 155 | False | 1.20 |

Completed 4/4 trials.
