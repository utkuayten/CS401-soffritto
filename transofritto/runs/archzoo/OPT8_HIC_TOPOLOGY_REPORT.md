# Option 8 — Hi-C as topology: graph smoothing (A) and GAT attention edge bias (B) (H1, honest protocol)

## TL;DR

- HPO opt8a_graph_9f (val chr6 only, 14 complete / 14 trials): best `t07_gi_cosine3_K8_t0.807_g0.137_L1` val 0.03878 {"graph_mode": "input", "K": 8, "kernel": "cosine3", "log10_tau": -0.09289090710855341, "gate": 0.13662933196819402, "note": "input mode: graph_layers/learn_gate ignored (L=1)"}.
- Finals A (3 seeds, raw): 10f `graph=input cosine3 K=8 tau=0.8074 g=0.1366` val 0.03970 ± 0.00060 / test 0.04105 ± 0.00276; paired Δ vs raw baseline val +0.00083 (0/3), test +0.00032 (2/3); vs EMA baseline val +0.00272 (0/3), test +0.00569 (0/3).
- Finals A (3 seeds, raw): 9f `graph=input cosine3 K=8 tau=0.8074 g=0.1366` val 0.03998 ± 0.00114 / test 0.04087 ± 0.00113; paired Δ vs raw baseline val +0.00066 (1/3), test -0.00008 (2/3); vs EMA baseline val +0.00258 (0/3), test +0.00502 (0/3).
- GAT HPO (val chr6 only, 11 trials): best `hpo8b_9f_edge_l0.5_s2_seed42` val 0.05149; reference none trial 0.05422
- GAT finals B (3 seeds, 10f, edge laplace tau=0.5 s=2.0): val 0.04766 ± 0.00130 / test 0.04495 ± 0.00111; paired Δ vs none (same budget) val -0.00009 (2/3), test +0.00025 (1/3).
- GAT finals B (3 seeds, 10f, none): val 0.04775 ± 0.00147 / test 0.04470 ± 0.00155.
- GAT finals B (3 seeds, 9f, edge laplace tau=0.5 s=2.0): val 0.04563 ± 0.00071 / test 0.04586 ± 0.00125; paired Δ vs none (same budget) val -0.00052 (3/3), test -0.00039 (2/3).
- GAT finals B (3 seeds, 9f, none): val 0.04614 ± 0.00048 / test 0.04624 ± 0.00101.

## Design A — Soffritto + Hi-C-guided graph smoothing (`hic_graph.py`, `train_soffritto_ext.py --graph_mode`)

Hi-C eigenvector column (`HiC` = hic_eig100, raw per-bin value) is used as **structure only**. Per sequence (one chromosome at eval, one 32-bin chunk at train — edges never cross chromosomes):

```
alpha_ij ∝ [|i-j| <= K] · valid_i · valid_j · sim(eig_i, eig_j)     (row-normalised; masked bins isolated)
sim = gauss: exp(-(eig_i-eig_j)^2/(2 tau^2)) | laplace: exp(-|eig_i-eig_j|/tau) | cosine3: exp(cos(E_i,E_j)/tau)
E_i = [eig_i, mean(eig over valid bins i±4), mean(eig over valid bins i±16)]
hidden:  h'_i = h_i + g · sum_j alpha_ij (W h_j + b)   on the BiLSTM output features (2*hidden=128), repeated graph_layers times;
         W (128x128) identity-initialised, b zero, gate g fixed or learnable sigmoid; then Linear(128,16) -> LogSoftmax
input:   X'_i = X_i + g · (sum_j alpha_ij X_j − X_i)   (parameter-free diffusion pre-computed per full chromosome, then the unmodified baseline loop)
```

- `valid` = raw Hi-C != 0.0 (H1: 1,109 masked bins are stored as 0.0): masked bins are isolated (all-zero adjacency row → residual identity); edges are symmetric in similarity but the row-normalised adjacency A = D⁻¹S is not symmetric (standard random-walk normalisation).
- Train = Soffritto chunked BiLSTM (chunk 32, hidden carried & detached, lr 1e-3, wd 0.01, chunk-level AdamW); the graph window in hidden mode is within the current chunk (positions within K of a chunk edge see the truncated window, re-normalised); eval = one full-chromosome sequence with zero initial hidden and the full ±K window. `input` mode has no such mismatch (diffused on the full chromosome before chunking).
- Invariants: gate=0 (or K=0) → model outputs == SoffrittoBiLSTM exactly (same RNG stream) and trainer trajectory == baseline; baseline checkpoint loaded into the graph model with gate=0 gives val KL 0.038209 == recorded; state_dict reload Δ = 0; no NaN (smoke G1–G6, T1–T6).

## Design B — GATxSoffritto with Hi-C attention edge bias (`train_gat_hic.py --hic_edge_mode similarity`)

```
b_ij = s · (k_ij − 1) ∈ [−s, 0],  k_ij = exp(-|eig_i − eig_j|/tau) (laplace) | exp(-(eig_i-eig_j)^2/(2 tau^2)) (gauss)
k_ij *= valid_i · valid_j   (edges touching masked Hi-C bins are penalised by s)
alpha_ij = softmax_j( LeakyReLU(a^T [W_r x_i + W_l x_j]) + b_ij )   (BiasGATv2Conv, additive bias on attention logits)
```

- Same band-hop graph as the existing GATxSoffritto (undirected hops 1, 2, 4 + self-loops; PyG re-added self-loops get bias 0 via fill_value=0.0); Hi-C eig100 from `data/gat_hic/H1_features_hic.npz` col 9 is used for the edge bias only; node features stay 9f (no Hi-C channel) or 10f (+Hi-C scalar).
- `BiasGATv2Conv` has the same parameters/init as `GATv2Conv`; with `--hic_edge_mode none` the code path is the unmodified GATv2Conv (2-epoch smoke reproduces the existing `_smoke/h1_9f_mps` val 0.58451 / test 0.57359 exactly). `--val_only` added for HPO (test chrom never loaded).
- Budget note: the existing 100-epoch GAT runs peak at epoch 98–100 (cap binding), so finals use 200 epochs / patience 30 with a paired `none` rerun at the same budget (9f no Hi-C; 10f Hi-C scalar only).

## Design A — HPO (val chr6 only, seed 42, 60 epochs cap / patience 12, Optuna TPE 6 parallel workers)

### opt8a_graph_9f — 14 completed / 14 trials

| run_id | mode | kernel | K | tau | gate | L | learn_g | val KL | best ep | epochs | cap | ep s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t07_gi_cosine3_K8_t0.807_g0.137_L1 | input | cosine3 | 8 | 0.807 | 0.137 | 1 | False | 0.03878 | 17 | 29 | False | 40.7 |
| t09_gi_cosine3_K8_t1.15_g0.13_L1 | input | cosine3 | 8 | 1.15 | 0.13 | 1 | False | 0.03947 | 18 | 30 | False | 41.5 |
| t10_gi_cosine3_K8_t0.889_g0.116_L1 | input | cosine3 | 8 | 0.889 | 0.116 | 1 | False | 0.03988 | 18 | 30 | False | 41.5 |
| t08_gi_cosine3_K8_t1.19_g0.14_L1 | input | cosine3 | 8 | 1.19 | 0.14 | 1 | False | 0.03994 | 17 | 29 | False | 41.6 |
| t13_gi_cosine3_K8_t1.17_g0.217_L1 | input | cosine3 | 8 | 1.17 | 0.217 | 1 | False | 0.04034 | 17 | 29 | False | 41.4 |
| t11_gi_cosine3_K8_t0.925_g0.217_L1 | input | cosine3 | 8 | 0.925 | 0.217 | 1 | False | 0.04053 | 17 | 29 | False | 41.5 |
| t12_gi_cosine3_K8_t0.847_g0.143_L1 | input | cosine3 | 8 | 0.847 | 0.143 | 1 | False | 0.04058 | 17 | 29 | False | 41.6 |
| t00_gh_gauss_K8_t0.5_g0.5_L1 | hidden | gauss | 8 | 0.5 | 0.5 | 1 | False | 0.04061 | 17 | 29 | False | 45.4 |
| t06_gh_cosine3_K8_t0.555_g0.277_L1_lg | hidden | cosine3 | 8 | 0.555 | 0.277 | 1 | True | 0.04068 | 17 | 29 | False | 47.9 |
| t05_gh_laplace_K16_t0.297_g0.891_L1 | hidden | laplace | 16 | 0.297 | 0.891 | 1 | False | 0.04104 | 17 | 29 | False | 43.6 |
| t02_gh_laplace_K4_t1.39_g0.186_L1_lg | hidden | laplace | 4 | 1.39 | 0.186 | 1 | True | 0.04121 | 17 | 29 | False | 44.7 |
| t03_gi_cosine3_K8_t0.274_g0.286_L1 | input | cosine3 | 8 | 0.274 | 0.286 | 1 | False | 0.04406 | 24 | 36 | False | 40.3 |
| t01_gh_cosine3_K8_t0.759_g1.29_L2 | hidden | cosine3 | 8 | 0.759 | 1.29 | 2 | False | 0.04406 | 17 | 29 | False | 49.7 |
| t04_gh_cosine3_K8_t0.759_g1.29_L2 | hidden | cosine3 | 8 | 0.759 | 1.29 | 2 | False | 0.04406 | 17 | 29 | False | 48.6 |

## Design A — finals (3 seeds, 200 epochs / patience 30)

| run_id | nf | seed | graph config | arm | val KL | test KL | val Sp | test Sp | best ep | epochs | cap | wall s | params (graph) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42 | 9 | 42 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.03878 | 0.04113 | 0.9380 | 0.9292 | 17 | 47 | False | 2225 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42 | 9 | 42 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03731 | 0.03706 | 0.9412 | 0.9317 | 23 | 47 | False | 2225 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43 | 9 | 43 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.04106 | 0.03963 | 0.9378 | 0.9296 | 15 | 45 | False | 2156 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43 | 9 | 43 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03834 | 0.03617 | 0.9399 | 0.9320 | 22 | 45 | False | 2156 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44 | 9 | 44 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.04010 | 0.04185 | 0.9392 | 0.9252 | 12 | 42 | False | 2031 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44 | 9 | 44 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03839 | 0.03607 | 0.9398 | 0.9331 | 20 | 42 | False | 2031 | 338448 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42 | 10 | 42 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.03995 | 0.04423 | 0.9385 | 0.9237 | 15 | 45 | False | 2161 | 338960 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42 | 10 | 42 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03764 | 0.03621 | 0.9408 | 0.9337 | 24 | 45 | False | 2161 | 338960 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43 | 10 | 43 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.03902 | 0.03930 | 0.9396 | 0.9301 | 15 | 45 | False | 2162 | 338960 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43 | 10 | 43 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03783 | 0.03546 | 0.9411 | 0.9343 | 22 | 45 | False | 2162 | 338960 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44 | 10 | 44 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 0.04015 | 0.03963 | 0.9391 | 0.9311 | 16 | 46 | False | 2190 | 338960 (0) |
| az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44 | 10 | 44 | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 0.03734 | 0.03513 | 0.9415 | 0.9342 | 21 | 46 | False | 2190 | 338960 (0) |

### Grouped (mean ± sd) + paired deltas

| nf | config | arm | n | val KL | test KL | paired Δ val vs ref baseline | paired Δ test vs ref baseline | Δ vs teacher (val / test) |
|---|---|---|---|---|---|---|---|---|
| 10f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 3 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | +0.00062 ± 0.00041 (0/3) | +0.00024 ± 0.00025 (0/3) | +0.00073 / -0.00323 |
| 10f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 3 | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | +0.00083 ± 0.00038 (0/3) | +0.00032 ± 0.00105 (2/3) | +0.00283 / +0.00222 |
| 9f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 3 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | +0.00061 ± 0.00033 (0/3) | +0.00058 ± 0.00057 (0/3) | +0.00114 / -0.00240 |
| 9f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 3 | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | +0.00066 ± 0.00083 (1/3) | -0.00008 ± 0.00120 (2/3) | +0.00311 / +0.00204 |

Reference rows (same protocol): raw Soffritto 9f 0.03932 / 0.04096; 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585; 10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883. Raw-arm paired Δ reference = raw baseline; ema-arm reference = EMA baseline (same nf).

## Design B — GAT HPO (val chr6 only, seed 42, 100 epochs / patience 20, existing config)

| run_id | edge config | val KL | Δ vs none | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|
| hpo8b_9f_edge_l0.5_s2_seed42 | laplace tau=0.5 s=2.0 | 0.05149 | -0.00273 | 99 | 100 | True | 11.14 | 1122 |
| hpo8b_9f_edge_l0.5_s4_seed42 | laplace tau=0.5 s=4.0 | 0.05178 | -0.00244 | 100 | 100 | True | 11.12 | 1124 |
| hpo8b_9f_edge_g0.5_s2_seed42 | gauss tau=0.5 s=2.0 | 0.05187 | -0.00235 | 100 | 100 | True | 9.27 | 928 |
| hpo8b_9f_edge_g1_s2_seed42 | gauss tau=1.0 s=2.0 | 0.05213 | -0.00209 | 100 | 100 | True | 9.22 | 923 |
| hpo8b_9f_edge_l1_s2_seed42 | laplace tau=1.0 s=2.0 | 0.05246 | -0.00176 | 97 | 100 | True | 9.26 | 924 |
| hpo8b_9f_edge_g0.5_s4_seed42 | gauss tau=0.5 s=4.0 | 0.05276 | -0.00146 | 100 | 100 | True | 9.25 | 927 |
| hpo8b_9f_edge_g0.5_s1_seed42 | gauss tau=0.5 s=1.0 | 0.05301 | -0.00120 | 99 | 100 | True | 9.30 | 947 |
| hpo8b_9f_edge_l0.5_s0.5_seed42 | laplace tau=0.5 s=0.5 | 0.05309 | -0.00113 | 99 | 100 | True | 11.10 | 1115 |
| hpo8b_9f_edge_g0.5_s0.5_seed42 | gauss tau=0.5 s=0.5 | 0.05335 | -0.00086 | 99 | 100 | True | 10.99 | 1117 |
| hpo8b_9f_edge_l0.5_s1_seed42 | laplace tau=0.5 s=1.0 | 0.05355 | -0.00067 | 100 | 100 | True | 11.06 | 1121 |
| hpo8b_9f_none_seed42 | none | 0.05422 | +0.00000 | 100 | 100 | True | 10.30 | 1039 |

Live `none` reference trial: 0.05422 (existing 100-epoch baseline seed 42: 0.05439).

## Design B — GAT finals (3 seeds, 200 epochs / patience 30, honest, test once)

| run_id | nf | seed | edge config | val KL | test KL | val Sp | test Sp | best ep | epochs | cap | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gat_hic_h1_9f_opt8b_none_e200_s42 | 9f | 42 | none | 0.04559 | 0.04527 | 0.9297 | 0.9155 | 200 | 200 | True | 2097 |
| gat_hic_h1_9f_opt8b_none_e200_s43 | 9f | 43 | none | 0.04641 | 0.04616 | 0.9297 | 0.9141 | 197 | 200 | True | 2091 |
| gat_hic_h1_9f_opt8b_none_e200_s44 | 9f | 44 | none | 0.04643 | 0.04729 | 0.9292 | 0.9122 | 198 | 200 | True | 2102 |
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s42 | 9f | 42 | laplace tau=0.5 s=2.0 | 0.04481 | 0.04445 | 0.9307 | 0.9159 | 185 | 200 | True | 2244 |
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s43 | 9f | 43 | laplace tau=0.5 s=2.0 | 0.04603 | 0.04626 | 0.9296 | 0.9140 | 191 | 200 | True | 2240 |
| gat_hic_h1_9f_opt8b_edge_l0.5_s2_e200_s44 | 9f | 44 | laplace tau=0.5 s=2.0 | 0.04604 | 0.04686 | 0.9295 | 0.9131 | 199 | 200 | True | 2233 |
| gat_hic_h1_10f_opt8b_none_e200_s42 | 10f | 42 | none | 0.04622 | 0.04513 | 0.9303 | 0.9156 | 196 | 200 | True | 2094 |
| gat_hic_h1_10f_opt8b_none_e200_s43 | 10f | 43 | none | 0.04790 | 0.04297 | 0.9302 | 0.9196 | 199 | 200 | True | 2090 |
| gat_hic_h1_10f_opt8b_none_e200_s44 | 10f | 44 | none | 0.04914 | 0.04599 | 0.9291 | 0.9137 | 199 | 200 | True | 2060 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s42 | 10f | 42 | laplace tau=0.5 s=2.0 | 0.04617 | 0.04528 | 0.9302 | 0.9152 | 186 | 200 | True | 2202 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s43 | 10f | 43 | laplace tau=0.5 s=2.0 | 0.04825 | 0.04371 | 0.9296 | 0.9180 | 200 | 200 | True | 2133 |
| gat_hic_h1_10f_opt8b_edge_l0.5_s2_e200_s44 | 10f | 44 | laplace tau=0.5 s=2.0 | 0.04858 | 0.04585 | 0.9295 | 0.9140 | 200 | 200 | True | 2132 |

### GAT grouped (mean ± sd) + paired deltas

| nf | condition | n | val KL | test KL | paired Δ val vs none (same budget) | paired Δ test vs none (same budget) | Δ val / test vs existing 100-epoch baseline |
|---|---|---|---|---|---|---|---|
| 10f | edge laplace tau=0.5 s=2.0 | 3 | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | -0.00009 ± 0.00045 (2/3) | +0.00025 ± 0.00045 (1/3) | -0.01033 / -0.01051 |
| 10f | none | 3 | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference | -0.01024 / -0.01076 |
| 9f | edge laplace tau=0.5 s=2.0 | 3 | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | -0.00052 ± 0.00023 (3/3) | -0.00039 ± 0.00046 (2/3) | -0.01069 / -0.01093 |
| 9f | none | 3 | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference | -0.01018 / -0.01055 |

Existing 100-epoch honest GAT baselines: 9f val 0.05632 / test 0.05679; 10f val 0.05799 / test 0.05546 (`runs/GAT_HIC_SUMMARY.md`).

## Hi-C topology vs scalar Hi-C

| model | val KL | test KL |
|---|---|---|
| 9f baseline (raw Soffritto, Hi-C-free) | 0.03932 | 0.04096 |
| 9f + Hi-C topology (graph input diffusion) [raw] | 0.03998 | 0.04087 |
| 9f EMA baseline (Hi-C-free) | 0.03740 | 0.03585 |
| 9f + Hi-C topology (graph input diffusion) [ema0.9999] | 0.03801 | 0.03643 |
| 10f baseline (Soffritto + Hi-C scalar) | 0.03887 | 0.04073 |
| 10f + Hi-C topology (graph input diffusion) [raw] | 0.03970 | 0.04105 |
| 10f EMA baseline (Hi-C scalar) | 0.03698 | 0.03536 |
| 10f + Hi-C topology (graph input diffusion) [ema0.9999] | 0.03760 | 0.03560 |

- Design A: Hi-C as topology (9f, no scalar Hi-C column) does not beat the 9f Hi-C-free baseline; adding the Hi-C scalar column (10f) is neutral (raw) or slightly better than 9f for the EMA baseline, and topology on top of the scalar (10f + topology) is neutral-to-worse. Neither form of Hi-C helps.
- Design B: 9f + edge bias (no Hi-C node feature) vs 10f + edge bias (Hi-C scalar node feature + edge bias) vs both `none` reruns at the same budget — see GAT grouped table: edge bias helps GAT only on 9f (val −0.00052, test −0.00039 in means) and adds nothing on 10f.

## Memory / time

- Design A: hidden graph layer adds 16,512 params (1 layer) / 33,024 (2 layers) and negligible time (GPU ops tiny vs per-chunk Python dispatch): HPO trials medians listed per row (~30–35 s/epoch with 6 concurrent processes). Probe: single 20.5 ms/chunk vs 5 concurrent 19.8 ms/chunk (≈6× aggregate throughput, ~700 MB RSS each); 8 concurrent 33.3 ms/chunk → no further gain (CPU dispatch bound at 8 cores); peak MPS driver allocation ~170–200 MB.
- Design B: existing GAT ~6 s/epoch (100 epochs ≈ 10 min; 200 epochs ≈ 20–21 min), 3–4 concurrent processes without slowdown; peak RSS < 1 GB.

## Caveats

- A single val chromosome (chr6) and a single test chromosome (chr9) drive every decision; 3 seeds only.
- Design A hidden mode: the graph window is restricted to the 32-bin training chunk (truncated at chunk edges and re-normalised) while eval sees the full ±K chromosome window; `input` mode and `K=0`/`gate=0` are exactly consistent.
- HPO best trials are optimistic val estimates (max over trials); finals use fresh seeds/initialisations.
- GAT: 200-epoch finals rerun the `none` baseline at the same budget because the original 100-epoch cap was binding.
- H1 only; `HiC` = hic_eig100; local Apple M3 MPS (no CUDA), 16 GB unified memory.
- Design A finals were launched from the Optuna best trial whose suggested `graph_layers` was 2; in `input` mode the model is the unmodified SoffrittoBiLSTM (graph_layers / learn_gate unused, params_graph 0) — the `_L1` in those run_ids marks the effective layer count, `config.json` records the unused Optuna value (2).
- GAT HPO: an earlier attempt that ran 2–3 GAT processes alongside 6 Soffritto HPO processes was aborted (MPS contention: Soffritto epoch 36 s → 85–95 s; `runs/gat_hic/_opt8b_aborted/`) and rerun alone. GAT on MPS is not bit-deterministic over 100+ epochs (scatter atomics; trajectories identical to epoch 50, ~1e-4 val divergence by epoch 100). GAT finals at 200 epochs still peak at epoch 185–200 (cap near-binding).


## Verdict — light final-report rows (all 3-seed finals, raw arms + EMA arms)

Reference points: raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883; GATxSoffritto 9f 0.05632 / 0.05679, 10f 0.05799 / 0.05546 (val chr6 / test chr9 KL).

| candidate | inputs / features | arm | val KL | test KL | verdict |
|---|---|---|---|---|---|
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | ema0.9999 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | beats EMA Soffritto 10f on val & test (means); below the frozen teacher on val & test |
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | raw | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | ema0.9999 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | no gain vs its EMA baseline (not better on both splits); below the frozen teacher on val & test |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | raw | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | ema0.9999 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | raw | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | beats raw Soffritto 9f on val & test (means), not EMA/stack |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | ema0.9999 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | raw | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | no gain vs its raw baseline (not better on both splits) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 10f node features | raw | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | no gain vs its same-budget GAT none baseline (not better on both splits) |
| Option 8B: none | none · 10f node features | raw | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference row (GAT none, 200 epochs) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 9f node features | raw | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | beats its same-budget GAT none baseline on val & test (means); still far above EMA / stack / teacher |
| Option 8B: none | none · 9f node features | raw | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference row (GAT none, 200 epochs) |

