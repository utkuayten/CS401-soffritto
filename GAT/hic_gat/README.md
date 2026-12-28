# `hic_gat` — Hi-C as a 10th node feature in GATxSoffritto (GATv2 + BiLSTM)

Self-contained re-implementation of the repo's GAT+BiLSTM per-chromosome model
(`repo/GAT/train_intra_cell.py`: `LocalGATEncoder`, `GATxSoffritto`) with an optional
10th Hi-C node feature and a protocol-honest training loop. Branch `hic-integration`.

```
nodes         : 50 kb bins of ONE full chromosome (no batching over chroms)
node features : 9 base [H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3,
                         GC_content, gene_density, 2-stage]  (+ 10th: HiC = hic_eig100)
edges         : undirected band hops (1,2,4) + self-loops  (build_full_edges)
model         : GATv2Conv(in_dim, 8, heads=2, dropout=0.10) -> ELU -> LayerNorm(res + proj)
                -> BiLSTM(16, 64, 2 layers, bidirectional) -> Linear(128, 16) -> LogSoftmax
loss          : KLDivLoss(reduction='batchmean') per full chromosome; grads accumulated
                over all train chroms; clip_grad_norm 1.0; ONE AdamW step/epoch (lr 1e-3, wd 1e-6)
```

## Honest protocol (default)

* train chroms = all chroms in the features file except val & test (human 1–22 except 6, 9;
  mouse 1–19 except 6, 9);
* `StandardScaler` fit on concatenated **train-chrom** features only (labels never scaled);
* checkpoint selection + early stopping on **val chr6 KL** (patience 20, min_delta 1e-5);
* **test chr9** is forwarded once after training with the best checkpoint (reload-verified);
* `--protocol legacy` reproduces the old repo behaviour (chr6 in training, select/stop on
  test chr9) for reference only — never use those numbers as held-out results.

## Layout

| file | purpose |
|---|---|
| `build_hic_features.py` | builds `data/gat_hic/{cell}_features_hic.npz` (N_bins, 10): cols 0–8 byte-identical to `repo/GAT/data/{cell}_features.npz`, col 9 = `HiC`; H1 candidates `hic_{eig50,eig250,locoe50,insul50}` (`--candidates_only --candidate_tags eig50` rebuilds only a selected candidate); alignment JSONs |
| `train_gat_hic.py` | training CLI (GAT backend, MPS, metrics, checkpoint, preds, `metrics.json`, `run_meta.json`, `.ivmex` record) |
| `run_paired_h1.sh` | paired H1 runner: 3 seeds × conditions (`9f`, `10f`, `10f_eig50`, `10f_eig250`, `10f_locoe50`, `10f_insul50`, `9f_legacy`, `10f_legacy`) |
| `optuna_tune_gat_hic.py` | Optuna TPE on 10-feature H1, objective = val chr6 KL (test never touched in search) |
| `make_summary.py` | builds `transofritto/runs/GAT_HIC_SUMMARY.md` (eig100 + candidates, incl. `10f_eig50`) from saved `metrics.json` files |
| `make_hic50_summary.py` | builds `transofritto/runs/HIC50_SUMMARY.md` (native 50 kb `HiC_eig50`: GAT + HiCHybrid H1 reruns, paired Δ, verdict) |

## Environment

`/opt/anaconda3/envs/sago/bin/python` — torch 2.6.0 (MPS), `torch_geometric` 2.8.1
(installed via `pip install torch_geometric`; `GATv2Conv` works on MPS), optuna 4.3.0.
If PyG is unavailable, `train_gat_hic.py` falls back to the built-in pure-PyTorch
`TorchGATv2Conv` (`--gat_impl auto|pyg|torch`).

## Commands

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
PY=/opt/anaconda3/envs/sago/bin/python

# 1) Hi-C-augmented feature files + alignment checks (all 5 cells + H1 candidates)
$PY repo/GAT/hic_gat/build_hic_features.py
#    rebuild only one H1 candidate (e.g. native 50 kb HiC_eig50 -> H1_features_hic_eig50.npz + alignment_H1_eig50.json)
$PY repo/GAT/hic_gat/build_hic_features.py --candidates_only --candidate_tags eig50

# 2) single honest run — 9 features (no Hi-C)
$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 9 --seed 42 --device mps \
    --run_id gat_hic_h1_9f_seed42 --out_dir runs/gat_hic/gat_hic_h1_9f_seed42

#    single honest run — 10 features (+HiC; default features_file = data/gat_hic/H1_features_hic.npz)
$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --seed 42 --device mps \
    --run_id gat_hic_h1_10f_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_seed42

#    candidate channels (incl. native 50 kb HiC_eig50)
$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --seed 42 --device mps \
    --features_file data/gat_hic/H1_features_hic_eig50.npz --hic_col_name HiC_eig50 \
    --run_id gat_hic_h1_10f_eig50_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_eig50_seed42

# 3) paired H1 experiment (3 seeds x {9f, 10f}, 3 concurrent processes, ~20 min on M3 MPS)
bash repo/GAT/hic_gat/run_paired_h1.sh 3 9f 10f
bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig250 10f_locoe50
bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig50

# 4) optional: honest Optuna search on 10-feature H1 (val chr6 objective)
$PY repo/GAT/hic_gat/optuna_tune_gat_hic.py --n_trials 20 --epochs 50 --patience 10 --min_delta 1e-4 \
    --out_dir runs/gat_hic/_optuna

# 5) summaries
$PY repo/GAT/hic_gat/make_summary.py        # -> runs/GAT_HIC_SUMMARY.md (100 kb eig100 + candidates incl. eig50)
$PY repo/GAT/hic_gat/make_hic50_summary.py  # -> runs/HIC50_SUMMARY.md (native 50 kb eig50: GAT + HiCHybrid)
```

Outputs per run: `<project>/runs/gat_hic/<run_id>/{best_model.pt, metrics.json, run_meta.json,
preds_test.npy, preds_val.npy, preds_logp.npz, train.log}` and
`<project>/../.ivmex/experiments/<run_id>/{run.json, notes.md, config/, logs/, artifacts/}`.

See `transofritto/runs/GAT_HIC_SUMMARY.md` (100 kb `HiC` = eig100 + candidate channels, incl. the
`10f_eig50` native-50kb section) and `transofritto/runs/HIC50_SUMMARY.md` (native 50 kb `HiC_eig50`
H1 reruns for GATxSoffritto and the HiCHybrid: tables, paired deltas, verdict, caveats).

## Option 8B — Hi-C as topology: attention edge bias (`--hic_edge_mode similarity`)

Hi-C eigenvector (`HiC` = hic_eig100, `data/gat_hic/H1_features_hic.npz` col 9, raw) used as
**graph structure** on the existing band-hop edges (hops 1, 2, 4; PyG re-added self-loops get
bias 0):

```
b_ij = s * (k_ij - 1) in [-s, 0],  k_ij = exp(-|eig_i - eig_j| / tau)  (laplace) | exp(-(eig_i-eig_j)^2/(2 tau^2)) (gauss)
k_ij *= valid_i * valid_j          (masked Hi-C bins, raw 0.0, and their edges get bias -s)
alpha_ij = softmax_j( LeakyReLU(a^T [W_r x_i + W_l x_j]) + b_ij )      (BiasGATv2Conv.edge_update)
```

* `BiasGATv2Conv` (subclass of `torch_geometric.nn.GATv2Conv`, only used when
  `--hic_edge_mode similarity`) has identical parameters/init to `GATv2Conv`; with
  `--hic_edge_mode none` the unmodified GATv2Conv path is used (2-epoch smoke reproduces
  `_smoke/h1_9f_mps` val 0.58451 / test 0.57359 exactly; over 100 epochs MPS scatter atomics make
  runs non-bit-deterministic at the ~1e-4 val level — trajectories identical through epoch 50).
* Node features stay 9f (no Hi-C channel) or 10f (+Hi-C scalar) — the edge bias is the only Hi-C signal in 9f.
* New flags: `--hic_edge_mode {none,similarity} --hic_edge_kernel {laplace,gauss} --hic_edge_temp τ
  --hic_edge_scale s --hic_edge_features_file --hic_edge_col 9 --val_only` (`--val_only` = HPO mode:
  the test chromosome is never loaded/evaluated).
* `run_gat_edge.py hpo` (val chr6 only, seed 42, 100 ep / patience 20, 6 concurrent) and
  `run_gat_edge.py finals` (3 seeds × {9f, 10f} × {none, best edge config}, 200 ep / patience 30
  because the existing 100-epoch cap is binding: best epoch 97–100 in every run).
* Results: `transofritto/runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md` (Design B) and
  `transofritto/runs/gat_hic/_opt8b_hpo/`, `_opt8b_finals/`.
* **HPO (val chr6 only, seed 42, 100 ep / patience 20, 11 trials, 9f).** `none` 0.05422; every edge
  config beat it: best `laplace τ=0.5 s=2` **0.05149** (−0.00273), `laplace τ=0.5 s=4` 0.05178,
  `gauss τ=0.5 s=2` 0.05187, `gauss τ=1.0 s=2` 0.05213, `laplace τ=1.0 s=2` 0.05246,
  `gauss τ=0.5 s=4` 0.05276, `gauss τ=0.5 s=1` 0.05301, `laplace τ=0.5 s=0.5` 0.05309,
  `gauss τ=0.5 s=0.5` 0.05335, `laplace τ=0.5 s=1` 0.05355. Larger scale (2–4) and smaller τ help.
* **Finals (3 seeds, 200 ep / patience 30 — the existing 100-epoch cap was binding; paired `none`
  rerun at the same budget).**

  | nf | condition | val KL | test KL | paired Δ val vs none | paired Δ test vs none | Δ val / test vs 100-ep baseline |
  |---|---|---|---|---|---|---|
  | 9f | none (200 ep) | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference | | −0.01018 / −0.01055 |
  | 9f | edge laplace τ=0.5 s=2 | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | **−0.00052 ± 0.00023 (3/3)** | −0.00039 ± 0.00046 (2/3) | −0.01069 / −0.01093 |
  | 10f | none (200 ep, Hi-C scalar only) | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference | | −0.01024 / −0.01076 |
  | 10f | edge laplace τ=0.5 s=2 (+ scalar) | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | −0.00009 ± 0.00045 (2/3) | +0.00025 ± 0.00045 (1/3) | −0.01033 / −0.01051 |

  **Verdict:** the Hi-C attention edge bias gives a small, consistent val gain **for the Hi-C-free
  9f GAT** (3/3 seeds, ~1.1%) and a small test gain in 2/3 seeds, but adds **nothing** on top of
  the Hi-C scalar node feature (10f). The epoch budget matters far more than Hi-C (200 vs 100
  epochs: −0.010 val / −0.011 test for both arms). GAT remains far behind Soffritto (0.0393 raw)
  and EMA/stack/teacher (~0.036–0.037): best GAT 0.04563 / 0.04586.

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"; PY=/opt/anaconda3/envs/sago/bin/python
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py hpo --concurrency 6 --epochs 100 --patience 20
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py finals --concurrency 6 --epochs 200 --patience 30
```
