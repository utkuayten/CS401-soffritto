# Option 8B GAT Hi-C edge-bias HPO (val chr6 only)

Updated 2026-12-28 02:19:05 by `run_gat_edge.py`.

| run_id | nf | edge config | seed | val KL | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|
| hpo8b_9f_edge_l0.5_s2_seed42 | 9f | laplace tau=0.5 s=2.0 | 42 | 0.05149 | 99 | 100 | True | 11.14 | 1122 |
| hpo8b_9f_edge_l0.5_s4_seed42 | 9f | laplace tau=0.5 s=4.0 | 42 | 0.05178 | 100 | 100 | True | 11.12 | 1124 |
| hpo8b_9f_edge_g0.5_s2_seed42 | 9f | gauss tau=0.5 s=2.0 | 42 | 0.05187 | 100 | 100 | True | 9.27 | 928 |
| hpo8b_9f_edge_g1_s2_seed42 | 9f | gauss tau=1.0 s=2.0 | 42 | 0.05213 | 100 | 100 | True | 9.22 | 923 |
| hpo8b_9f_edge_l1_s2_seed42 | 9f | laplace tau=1.0 s=2.0 | 42 | 0.05246 | 97 | 100 | True | 9.26 | 924 |
| hpo8b_9f_edge_g0.5_s4_seed42 | 9f | gauss tau=0.5 s=4.0 | 42 | 0.05276 | 100 | 100 | True | 9.25 | 927 |
| hpo8b_9f_edge_g0.5_s1_seed42 | 9f | gauss tau=0.5 s=1.0 | 42 | 0.05301 | 99 | 100 | True | 9.30 | 947 |
| hpo8b_9f_edge_l0.5_s0.5_seed42 | 9f | laplace tau=0.5 s=0.5 | 42 | 0.05309 | 99 | 100 | True | 11.10 | 1115 |
| hpo8b_9f_edge_g0.5_s0.5_seed42 | 9f | gauss tau=0.5 s=0.5 | 42 | 0.05335 | 99 | 100 | True | 10.99 | 1117 |
| hpo8b_9f_edge_l0.5_s1_seed42 | 9f | laplace tau=0.5 s=1.0 | 42 | 0.05355 | 100 | 100 | True | 11.06 | 1121 |
| hpo8b_9f_none_seed42 | 9f | none | 42 | 0.05422 | 100 | 100 | True | 10.30 | 1039 |
