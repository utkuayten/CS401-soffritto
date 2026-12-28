# Option 8B GAT Hi-C edge-bias finals (honest, 200 epochs / patience 30)

Updated 2026-12-28 03:33:02 by `run_gat_edge.py`.

| run_id | nf | edge config | seed | val KL | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s42 | 9f | laplace tau=0.5 s=2.0 | 42 | 0.04481 | 185 | 200 | True | 11.25 | 2248 |
| gat_hic_h1_9f_opt8b_none_e200_s42 | 9f | none | 42 | 0.04559 | 200 | 200 | True | 10.44 | 2101 |
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s43 | 9f | laplace tau=0.5 s=2.0 | 43 | 0.04603 | 191 | 200 | True | 11.21 | 2245 |
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s44 | 9f | laplace tau=0.5 s=2.0 | 44 | 0.04604 | 199 | 200 | True | 11.15 | 2237 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s42 | 10f | laplace tau=0.5 s=2.0 | 42 | 0.04617 | 186 | 200 | True | 11.20 | 2206 |
| gat_hic_h1_10f_opt8b_none_e200_s42 | 10f | none | 42 | 0.04622 | 196 | 200 | True | 10.44 | 2099 |
| gat_hic_h1_9f_opt8b_none_e200_s43 | 9f | none | 43 | 0.04641 | 197 | 200 | True | 10.41 | 2095 |
| gat_hic_h1_9f_opt8b_none_e200_s44 | 9f | none | 44 | 0.04643 | 198 | 200 | True | 10.48 | 2107 |
| gat_hic_h1_10f_opt8b_none_e200_s43 | 10f | none | 43 | 0.04790 | 199 | 200 | True | 10.45 | 2093 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s43 | 10f | laplace tau=0.5 s=2.0 | 43 | 0.04825 | 200 | 200 | True | 11.17 | 2138 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s44 | 10f | laplace tau=0.5 s=2.0 | 44 | 0.04858 | 200 | 200 | True | 11.22 | 2136 |
| gat_hic_h1_10f_opt8b_none_e200_s44 | 10f | none | 44 | 0.04914 | 199 | 200 | True | 10.48 | 2065 |
