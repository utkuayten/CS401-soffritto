# timemixer HPO trials (val chr6 only — test split never built) 

Updated 2026-12-28 04:13:53 by `tune_opt34.py`.

| run_id | d_model | e | sc | ma | S | ff | head | res | drop | lr | wd | val KL | best ep | epochs | cap | ep s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t03_d64_e4_sc2_ma7_S512_ff4_res1_hdfinest_dr0.1 | 64 | 4 | 2 | 7 | 512 | 4.0 | finest | 1 | 0.1 | 1.7e-03 | 0.02 | 0.04003 | 115 | 120 | True | 1.13 |
| t11_d64_e4_sc3_ma7_S256_ff1_res1_hdfinest_dr0 | 64 | 4 | 3 | 7 | 256 | 1.0 | finest | 1 | 0.0 | 1.1e-03 | 6.2e-03 | 0.04028 | 114 | 120 | True | 3.43 |
| t13_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 64 | 4 | 3 | 7 | 512 | 4.0 | finest | 1 | 0.1 | 1.8e-03 | 0.09 | 0.04044 | 115 | 120 | True | 2.12 |
| t16_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 64 | 3 | 4 | 7 | 512 | 4.0 | sum | 0 | 0.0 | 3.6e-03 | 3.6e-03 | 0.04198 | 95 | 120 | True | 1.95 |
| t09_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 64 | 3 | 4 | 7 | 512 | 4.0 | sum | 0 | 0.0 | 1.5e-03 | 2.8e-03 | 0.04324 | 97 | 120 | True | 1.67 |
| t01_d128_e3_sc4_ma25_S512_ff2_res1_hdfinest_dr0.1 | 128 | 3 | 4 | 25 | 512 | 2.0 | finest | 1 | 0.1 | 2.2e-03 | 0.01 | 0.04550 | 97 | 120 | True | 1.63 |
| t05_d96_e2_sc2_ma25_S256_ff2_res1_hdsum_dr0.1 | 96 | 2 | 2 | 25 | 256 | 2.0 | sum | 1 | 0.1 | 5.1e-03 | 0.02 | 0.04560 | 104 | 120 | True | 1.30 |
| t15_d64_e3_sc4_ma7_S512_ff4_res0_hdsum_dr0 | 64 | 3 | 4 | 7 | 512 | 4.0 | sum | 0 | 0.0 | 2.1e-03 | 1.3e-03 | 0.04576 | 41 | 71 | False | 2.00 |
| t10_d96_e1_sc2_ma25_S256_ff4_res1_hdsum_dr0.1 | 96 | 1 | 2 | 25 | 256 | 4.0 | sum | 1 | 0.1 | 2.7e-03 | 5.3e-04 | 0.04696 | 87 | 117 | False | 1.08 |
| t17_d64_e4_sc2_ma7_S512_ff4_res0_hdsum_dr0 | 64 | 4 | 2 | 7 | 512 | 4.0 | sum | 0 | 0.0 | 4.3e-04 | 0.04 | 0.04793 | 113 | 120 | True | 1.26 |
| t04_d32_e4_sc4_ma7_S512_ff1_res0_hdsum_dr0.1 | 32 | 4 | 4 | 7 | 512 | 1.0 | sum | 0 | 0.1 | 2.4e-03 | 0.05 | 0.04970 | 115 | 120 | True | 1.90 |
| t12_d96_e2_sc2_ma51_S512_ff1_res1_hdfinest_dr0.1 | 96 | 2 | 2 | 51 | 512 | 1.0 | finest | 1 | 0.1 | 5.9e-04 | 3.6e-03 | 0.05031 | 110 | 120 | True | 0.77 |
| t08_d64_e4_sc4_ma15_S512_ff1_res0_hdfinest_dr0.1 | 64 | 4 | 4 | 15 | 512 | 1.0 | finest | 0 | 0.1 | 3.0e-03 | 5.1e-03 | 0.05078 | 115 | 120 | True | 2.06 |
| t14_d64_e4_sc2_ma51_S512_ff4_res1_hdfinest_dr0.1 | 64 | 4 | 2 | 51 | 512 | 4.0 | finest | 1 | 0.1 | 2.7e-03 | 0.05 | 0.05093 | 46 | 76 | False | 1.54 |
| t00_d96_e1_sc3_ma51_S512_ff1_res1_hdfinest_dr0 | 96 | 1 | 3 | 51 | 512 | 1.0 | finest | 1 | 0.0 | 3.9e-03 | 9.4e-03 | 0.05167 | 29 | 59 | False | 0.44 |
| t06_d32_e3_sc3_ma15_S256_ff1_res0_hdsum_dr0.1 | 32 | 3 | 3 | 15 | 256 | 1.0 | sum | 0 | 0.1 | 3.7e-03 | 1.3e-03 | 0.05226 | 101 | 120 | True | 2.69 |
| t02_d128_e3_sc4_ma51_S256_ff2_res0_hdfinest_dr0 | 128 | 3 | 4 | 51 | 256 | 2.0 | finest | 0 | 0.0 | 1.4e-03 | 5.0e-03 | 0.05645 | 112 | 120 | True | 2.46 |
| t07_d64_e3_sc4_ma25_S256_ff4_res0_hdsum_dr0.1 | 64 | 3 | 4 | 25 | 256 | 4.0 | sum | 0 | 0.1 | 2.6e-03 | 3.3e-04 | 0.06053 | 31 | 61 | False | 3.68 |

Completed 18/18 trials.
