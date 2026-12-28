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

## Option 9 — honest HPO + longer epochs (GATxSoffritto)

Full report: `transofritto/runs/archzoo/OPT9_GAT_TUNING_REPORT.md` (+ `OPT910_TABLES.md`,
`OPT910_RESULTS.json`); trial tables `runs/gat_hic/_opt9_hpo/{opt9_gat_9f,opt9_gat_10f}/TRIALS.md`,
confirm `runs/gat_hic/_opt9_confirm/TRIALS.md`, finals `runs/gat_hic/_opt9_finals/TRIALS.md`;
bench `runs/archzoo/_bench/BENCH_OPT9.md`.

New code (default path unchanged — `gat_layers=1` builds the untouched `LocalGATEncoder`, module
names and RNG stream identical; a 2-epoch smoke reproduces `_smoke/h1_9f_mps` val 0.58451 / test
0.57359 and the saved 9f checkpoint loads strictly):

| file | purpose |
|---|---|
| `train_gat_hic.py` | + `--gat_layers` (1/2/3) → `GatStackEncoder` (stacked GATv2 layers, residual + LayerNorm each, same edges / edge bias); default 1 = original model |
| `tune_gat_honest.py` | val-chr6-only Optuna TPE HPO (multi-worker SQLite study, every trial `train_gat_hic.py --val_only --no_record`) + `--fixed_configs` runner (confirm / finals / list root separated via `--run_root`/`--list_dir`) |
| `make_opt9_finals_jobs.py` | builds the finals job list from the val-only confirm results (best config per feature set) |
| `bench_opt9.py` | throughput/memory vs concurrency (`_bench/BENCH_OPT9.md`) |

Search space (static; seed 42 for all trials; AdamW, grad clip 1.0, one step/epoch over all train
chroms, KL batchmean, min_delta 1e-5): `gat_hidden {8,16,32,64}`, `gat_heads {2,4,8}`,
`gat_layers {1,2,3}`, `hop_set {"1-2-4","1-2-4-8"}`, `lstm_hidden {16,32,64}`, `lstm_layers {1,2,3}`,
`dropout U(0,0.3)`, `lr logU(1e-4,5e-3)`, `weight_decay logU(1e-5,1e-1)`, `edge_mode` (9f:
`{none, l0.5_s2, g0.5_s2}`; 10f: `{none, l0.5_s2}` — Option 8B edge bias, structure only).

* **HPO 9f** (`opt9_gat_9f`, 24/24 trials, 90 ep / patience 12, seed 42, 6 workers, 4,913 s wall,
  sum of trial wall 26,797 s): default config 0.05609 = the 100-ep honest baseline; best trial
  **t015 0.04507** (`gh64 h8 L2 hop 1-2-4-8 lstm 64x1 dropout 0.251 lr 3.0e-3 wd 3.7e-3 edge
  gauss tau 0.5 s 2`, 315k params, best ep 90/90 = cap binding). Top-5 all share that region and
  all use an edge bias; low LR (<1e-3) is budget-limited at 90 ep (marginals in the report).
* **HPO 10f** (`opt9_gat_10f`, warm-started from the 9f top configs, 70 ep, 4 workers, 950 s):
  7 trials, 5 complete (+2 enqueued trials failed: `g0.5_s2` is not in the 10f categorical space);
  best `t001 0.04460` = t015 arch with `edge_mode none`; the same arch with `l0.5_s2` edge bias
  0.04603 (edge bias does not help on top of the Hi-C scalar, consistent with Option 8B).
* **Confirm (val chr6 only, 220 ep / patience 30, seed 42, 5 workers, ~54 min):** 10f none
  **0.03964** (best ep 217/220), 10f L1 none 0.03984, 9f gauss 0.04135, 9f L1 gauss 0.04141, 10f
  gauss edge 0.04280.
* **Finals (honest, seeds 42/43/44, 240 ep cap / patience 40, 4 workers, ~75 min; test chr9 once
  per run, .ivmex record per run):**

  | nf | config | val chr6 KL | test chr9 KL | best ep / epochs run | paired Δ val / test vs 100-ep baseline | paired Δ val / test vs 200-ep none |
  |---|---|---|---|---|---|---|
  | 9f | t015 arch + gauss edge | **0.04219 ± 0.00104** | **0.04384 ± 0.00103** | 202,108,205 / 240,148,240 | −0.01413 / −0.01295 (3/3) | −0.00395 / −0.00241 (3/3) |
  | 10f | t015 arch, no edge | **0.04022 ± 0.00099** | **0.04295 ± 0.00171** | 199,234,216 / 239,240,240 | −0.01777 / −0.01251 (3/3) | −0.00753 (3/3) / −0.00175 (2/3) |

  **Verdict:** honest tuning + long epochs cut GATxSoffritto by ~0.013-0.018 KL vs the 100-epoch
  runs and ~0.002-0.008 vs the 200-epoch runs, but GAT still does not beat any full-chromosome
  reference (frozen teacher 0.03687/0.03883; raw Soffritto 10f 0.03887/0.04073; EMA 0.03698/0.03536;
  stack 0.03575/0.03727; TimeMixer 0.03734/0.03829). The 240-epoch cap is still binding in 3/6
  runs (best epochs 199-234), so the numbers are conservative; the final budget was 240 (not
  300-600) because the tuned large GAT costs 10-11.5 s/epoch at 4 workers, and a 6-worker attempt
  was killed when the machine swapped (5.5 GB swap, 33 s/epoch).
* **Benchmark** (`_bench/BENCH_OPT9.md`, 5 epochs/run, default and large 10f config): default
  4.37 s/epoch single → 11.0 s/epoch at 6 workers (0.54 ep/s aggregate, saturates: 8 workers
  0.546 ep/s), ~1.1-1.7 GB RSS per proc (6-worker group ≈ 6.8 GB); large config (64x8, 2 layers,
  hops 1-2-4-8) 4.9 s single → 16.3 s at 6 workers and swap growth at 8 workers. Concurrency 6
  is the throughput sweet spot; the HPO runs had no swap.

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"; PY=/opt/anaconda3/envs/sago/bin/python
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/tune_gat_honest.py --study opt9_gat_9f --nf 9 \
    --workers 6 --trials_per_worker 4 --epochs 90 --patience 12 --seed 42 --device mps \
    --extra_enqueue "$(cat runs/gat_hic/_opt9_hpo/opt9_gat_9f_extra_enqueue.json 2>/dev/null || echo '[]')"
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/tune_gat_honest.py --study opt9_gat_10f --nf 10 \
    --workers 4 --trials_per_worker 2 --epochs 70 --patience 12 --seed 42 --device mps \
    --extra_enqueue "$(cat runs/gat_hic/_opt9_hpo/opt9_gat_10f_extra_enqueue.json)"
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/tune_gat_honest.py --study opt9_confirm \
    --fixed_configs runs/gat_hic/_opt9_hpo/confirm_jobs.json --run_root runs/gat_hic/_opt9_confirm \
    --list_dir runs/gat_hic/_opt9_confirm --workers 5 --epochs 220 --patience 30 --val_only --no_record --device mps
$PY repo/GAT/hic_gat/make_opt9_finals_jobs.py --confirm runs/gat_hic/_opt9_confirm/trials.json \
    --out runs/gat_hic/_opt9_hpo/finals_jobs.json --epochs 240 --patience 40
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/GAT/hic_gat/tune_gat_honest.py --study opt9_finals \
    --fixed_configs runs/gat_hic/_opt9_hpo/finals_jobs.json --run_root runs/gat_hic \
    --list_dir runs/gat_hic/_opt9_finals --workers 4 --epochs 240 --patience 40 --device mps
$PY repo/GAT/hic_gat/bench_opt9.py --epochs 5 --concurrency 1 4 6 8
```
