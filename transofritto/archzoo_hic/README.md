# `archzoo_hic` — teacher-stacked residual corrector (Option 1) + ensembling / EMA / SWA / 5-fold chromosome CV (Option 2)

Self-contained additions on top of the existing honest harness (`hic_hybrid`,
`multiarch_hic` are imported, never modified). The frozen H1 Soffritto teacher is
`transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden 64 / layers 4, 9 teacher
columns, train-chrom z-scored inputs); its full-chromosome reference is **val chr6 KL
0.03687 / test chr9 KL 0.03883**.

**Results and verdicts live in `transofritto/runs/archzoo/REPORT.md`** (and the
auto-generated `transofritto/runs/archzoo/TABLES.md`, `RESULTS.json`). Completed runs are
under `transofritto/runs/archzoo/az_*` and `.ivmex/experiments/az_*`.

## Honest protocol (identical to `hic_hybrid` / `multiarch_hic`)

* Train chromosomes 1..22 excluding {6, 9} (H1 CSV `data/H1_genomic_hic.csv`);
  val = chr6 (selection / early stopping); test = chr9.
* All scalers (features `X`, teacher columns `T`, and fold scalers in the CV) are fit on the
  training chromosomes only.
* Test chr9 is built and evaluated **once** at the end of a final run, with the best-val
  checkpoint. HPO / tuning runs use `test_chroms=[]` / `--val_only` and never build or touch
  the test split.
* No ground-truth target ever enters a model forward: the residual network's only input is
  `concat([frozen teacher log-probs, features])`; the target is used only in the loss.
* Metrics are case-identical to `hic_hybrid` / `multiarch_hic`
  (`compute_metrics_from_logp`: KL batchmean on log-probs vs target probs, SpearmanR, MAE,
  Wasserstein, KS).

## Files

| file | purpose |
|---|---|
| `stack_model.py` | `StackResidual`: residual corrector over `[teacher_logp (16), features (nf)]`; types `conv`, `mlp`, `bilstm`; `context` = halo/local-context bins per side; zero-init head (δ = 0 at init → exactly the frozen teacher). Final `logp = log_softmax(teacher_logp + δ)`. |
| `stack_data.py` | full-chromosome arrays (reuses `multiarch_hic.data.build_full_chrom_arrays`), frozen-teacher log-prob cache, halo `SegmentIndex` (train segments), full-coverage evaluation (`predict_chrom` / `evaluate_stack_chrom`), `kl_batchmean_np`. |
| `stack_train.py` | CLI: train / select on val chr6 / test chr9 once; `--val_only` for HPO & ablations; `--model_input {stack, teacher_only, features_only}`; writes run dir + `.ivmex` record. |
| `tune_stack.py` | Optuna TPE + MedianPruner HPO on **val chr6 only** (asserts the test split is empty); writes `TRIALS.md`, `trials.csv/json`, `trials_summary.json`, `best_config.json`, `study.db`. |
| `run_stack_finals.py` | launches the 3-seed finals (seeds 42/43/44) from the HPO best configs + ablations. |
| `record_hpo.py` | `.ivmex` records for the two HPO studies. |
| `smoke_stack.py` | invariant checks (I1–I10, see below). |
| `bench_stack.py` | memory / throughput benchmark of the residual corrector. |
| `ensemble_offline.py` | offline ensembling of *saved* predictions (multiarch + GAT + archzoo + frozen teacher); `val`-selected protocol (`logp_avg` in the final run), full tables in `runs/archzoo/_ensemble/OFFLINE_ENSEMBLE.md`. |
| `train_ema_soffritto.py` | Soffritto full-chromosome trainer + per-step EMA (`EMAAdamW`: shadows updated after every `AdamW.step`, 1-epoch warm-up copies the weights) and sliding-window SWA of epoch-end weight snapshots; raw arm is bit-identical to the `multiarch_hic` Soffritto baseline for the same seed. |
| `cv5_soffritto.py` | 5-fold chromosome CV driver (greedy balanced folds of the 20 training chroms, fold-only scalers, val chr6 early stop, test chr9 once per fold) + fold ensemble (protocol by val chr6). |
| `summarize_archzoo.py` | aggregates every saved `metrics.json` into `runs/archzoo/{RESULTS.json,TABLES.md}` (also embeds the Option 7/8 tables via `summarize_opt78.collect`). |
| `losses_opt7.py` | Option 7 losses: `label_uniform`, `label_ordinal` (1-step neighbour diffusion on the 16-class fraction axis), `cdf_bce` (soft-target BCE over the 15 interior CDF thresholds), `wasserstein` (exact 1-D W1 = mean_k |CDF_p − CDF_y|), `sinkhorn` (entropic OT on |i−j|/15), `entropy`, `tv`; `compute_loss(logp, y, variant, eps, lam, tau, iters)`. |
| `hic_graph.py` | Option 8A topology: `hic_edge_weights` (row-normalised local Hi-C-similarity adjacency, masked bins isolated, never crosses chromosomes), `HiCGraphLayer`, `SoffrittoHiCGraph` (hidden-state residual graph smoothing), `diffuse_inputs` (parameter-free input diffusion). |
| `train_soffritto_ext.py` | extended honest Soffritto trainer: `--variant/--eps/--lam/--sinkhorn_tau` (Option 7), `--graph_mode {none,hidden,input} --K --graph_kernel --graph_tau --gate --graph_layers --learn_gate --topo_hic_col` (Option 8A), optional `--ema_decay` arm, `--val_only`; **bit-identical to the baseline at `--variant none --graph_mode none`** (smoke T1) and same structure/summary fields as `train_ema_soffritto.py`. |
| `tune_opt7.py` | Option 7 val-chr6-only calibrated grid HPO (parallel subprocess pool, `--val_only`, 60 ep / patience 12); `_opt78_hpo/opt7_{9f,10f}/{TRIALS.md,trials.json,trials_summary.json}`. |
| `tune_opt8_graph.py` | Option 8A val-chr6-only Optuna TPE HPO, parallel workers on one SQLite study (`--val_only`); also `--fixed_configs` list mode; `_opt78_hpo/opt8a_graph_9f/{TRIALS.md,trials.json,best_config.json,study.db}`. |
| `run_ext_finals.py` | final-run launcher for `train_soffritto_ext.py` from a JSON job list (honest final mode, `.ivmex` records). |
| `smoke_opt7_opt8.py` | invariants L1–L6 (losses), G1–G6 (graph), T1–T6 (trainer) → `runs/archzoo/_smoke/opt78/smoke_opt78_invariants.json` (29/29 PASS). |
| `summarize_opt78.py` | reads saved HPO/final JSONs → `runs/archzoo/{OPT7_LOSSES_REPORT.md,OPT8_HIC_TOPOLOGY_REPORT.md,OPT78_RESULTS.json,OPT78_TABLES.md}`. |

## Option 1 — teacher-stacked residual corrector

* Frozen teacher forward over the whole chromosome (zero initial hidden, no grad) gives
  per-bin log-probs `t_logp` [L, 16]. Residual input `concat([t_logp, X])` [L, 16 + nf]
  (nf = 9 or 10 with `HiC` = `hic_eig100`).
* `context` k = local context/halo bins per side. `conv`: each of `layers` conv layers has
  radius `k // layers` (kernel `2r+1`) so total receptive field = `layers*r ≤ k`;
  `mlp`: per-bin MLP over the flattened `(2k+1)` neighbourhood; `bilstm`: BiLSTM over the
  halo window with the centre `T` steps predicted.
* Train segments: 256 bins, 16 segments per step (13 steps/epoch over 195 segments, 47,224
  rows); zero-padded chromosome ends; evaluation covers every bin exactly once
  (`eval_len` 1024). For `conv`/`mlp` segment and full-chromosome outputs are identical
  (invariant I4, diff 0.0).
* Loss = `KLDiv(batchmean)` on `log_softmax(t_logp + δ)` vs `target_1..16`
  + `λ · mean_rows(Σ_c δ²)`.
* Head is zero-initialised: epoch-0 model = frozen teacher exactly (invariant I1).
* Ablations (`--model_input`): `teacher_only` (δ from teacher log-probs only, no features),
  `features_only` (no teacher; logits = model output; λ = 0).

### HPO (val chr6 only)

`tune_stack.py` — two Optuna studies (9f, 10f), 45 trials each, TPE (seed 42, multivariate),
MedianPruner (n_startup 8, warm-up 40 epochs, interval 10) on best-so-far val chr6 KL,
trial cap 120 epochs, early-stop patience 40, `test_chroms=[]`.
Search space: `model_type ∈ {conv, mlp, bilstm}`, `context ∈ {0,4,8,16,32,64}`,
`hidden ∈ {32,64,128,256}`, `layers ∈ {1,2,3}`, `dropout ∈ {0.0,0.1}`,
`lr log U[1e-4, 5e-3]`, `weight_decay log U[1e-4, 1e-1]`, `lam log U[1e-3, 3.0]`.

(results: see `runs/archzoo/_hpo_stack/stack_{9f,10f}_s42/TRIALS.md` and REPORT.md)

## Option 2 — ensembling / EMA / SWA / 5-fold CV

* `ensemble_offline.py`: members aligned by CSV row index; `prob_avg` (mean of
  renormalised distributions) vs `logp_avg` (normalised geometric mean); protocol chosen
  by mean val chr6 KL over all ensembles; test chr9 reported once.
* `train_ema_soffritto.py`: `--val_only` for decay/window tuning (tracks EMA
  {0.99, 0.999, 0.9995, 0.9999} and SWA {5, 10, 20} simultaneously in one run); finals use
  `--fixed_ema 0.9999 --fixed_swa 5`; each arm keeps its own best-val chr6 checkpoint;
  checkpoints `best_model.pt` (raw), `ema_<d>_best_model.pt`, `swa<W>_best_model.pt`;
  predictions in `predictions_all_arms.npz` (+ `test_predictions.npz` = EMA arm).
* `cv5_soffritto.py`: folds = greedy row-balanced partition of
  `[1,2,3,4,5,7,8,10..22]`; per-fold scaler on the 16 fold-train chroms; early stop on
  global val chr6; test chr9 once per fold; ensemble via `ensemble_runs`.

## Option 7 — distribution-aware auxiliary losses on the Soffritto BiLSTM

Full report: `runs/archzoo/OPT7_LOSSES_REPORT.md` (+ `OPT78_TABLES.md`, `OPT78_RESULTS.json`).
Backbone/optimiser identical to the Soffritto baseline; selection/early stopping ALWAYS on plain
val chr6 KL. Variants: `label_uniform` (ε-mix with uniform), `label_ordinal` (ε-mix with a 1-step
neighbour diffusion along the 16-class fraction axis), `cdf_bce` (KL + λ·BCE over the 15 interior
CDF thresholds), `wasserstein` (KL + λ·W1, exact 1-D EMD = mean_k |CDF_p−CDF_y|), `sinkhorn`
(KL + λ·entropic OT on |i−j|/15), `entropy` (KL + λ·H(p); λ<0 = confidence penalty), `tv`.

* **HPO (val chr6 only, seed 42, 60 ep cap / patience 12).** 9f: 27 trials (87.8 min) — baseline
  trial 0.03821; best `entropy λ=0.002` 0.03754 and `wasserstein λ=0.1` 0.03754, `sinkhorn λ=0.1 τ=0.1`
  0.03777, `tv λ=0.1` 0.03793, `entropy λ=0.01` 0.03800, `cdf_bce λ=0.005` 0.03809; label smoothing
  hurt monotonically (uniform ε 0.01→0.03919, 0.1→0.06356; ordinal 0.03856–0.03967); large λ hurt
  (cdf_bce 0.01→0.04085, w1 2.0→0.04188). 10f: 16 trials (81.8 min) — baseline 0.03936; best
  `label_ordinal ε=0.03` 0.03808, `cdf_bce 0.01` 0.03862, `entropy 0.002` 0.03864, `w1 0.2` 0.03899.
  Only `entropy λ≈0.002` improved consistently on both feature sets; gains are ≤ 0.0007 (1–2%).
* **Finals (3 seeds, 200 ep / patience 30, cap non-binding; raw arm + EMA 0.9999 arm).**

  | config | nf | arm | val KL | test KL | paired Δ val vs ref | paired Δ test vs ref |
  |---|---|---|---|---|---|---|
  | entropy λ=0.002 | 9f | raw | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | −0.00024 ± 0.00038 (2/3) | −0.00024 ± 0.00116 (2/3) |
  | entropy λ=0.002 | 9f | ema0.9999 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | +0.00002 ± 0.00084 (1/3) | −0.00024 ± 0.00040 (2/3) |
  | wasserstein λ=0.1 | 9f | raw | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | −0.00001 ± 0.00061 (1/3) | +0.00042 ± 0.00150 (1/3) |
  | wasserstein λ=0.1 | 9f | ema0.9999 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | +0.00024 ± 0.00058 (1/3) | −0.00020 ± 0.00042 (2/3) |
  | entropy λ=0.002 | 10f | raw | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | +0.00044 ± 0.00101 (1/3) | +0.00135 ± 0.00128 (1/3) |
  | entropy λ=0.002 | 10f | ema0.9999 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | −0.00013 ± 0.00027 (2/3) | −0.00004 ± 0.00047 (2/3) |
  | label_ordinal ε=0.03 | 10f | raw | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | +0.00028 ± 0.00197 (2/3) | +0.00112 ± 0.00159 (1/3) |
  | label_ordinal ε=0.03 | 10f | ema0.9999 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | −0.00013 ± 0.00049 (1/3) | +0.00037 ± 0.00102 (2/3) |

  (reference: raw baseline for the raw arm, EMA baseline for the ema arm — same nf/seed.)
  **Verdict: no material gain.** The single-seed HPO gains do not replicate on 3 seeds (raw arm
  ≈ baseline within ±0.0005; 10f raw slightly worse); EMA + loss ≈ EMA alone (test −0.0002 on 9f,
  −0.00004 on 10f). Nothing beats EMA / stack / teacher. No NaNs or divergence in any trial/final.
* Determinism: same seed + config → identical val trajectories (smoke T2; two identical Optuna
  trials t01/t04 of Option 8A also produced the identical val 0.04406).

## Option 8A — Hi-C as topology: Hi-C-guided graph smoothing on Soffritto

Full report: `runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md`. The raw per-bin Hi-C column (`HiC` =
hic_eig100) is used as *structure* only (masked bins — raw 0.0, 1,109 on H1 — are isolated;
edges never cross chromosomes):

* `hidden` mode: on the BiLSTM output features h_i (2·64 = 128),
  `h'_i = h_i + g · Σ_j α_ij (W h_j + b)`, `α_ij ∝ [|i−j| ≤ K] valid_i valid_j sim(eig_i, eig_j)`
  row-normalised; `sim` ∈ {gauss, laplace, cosine3 (multi-scale local Hi-C embedding)}; `W` (128×128)
  identity-init; `graph_layers` ∈ {1,2}; gate g fixed or learnable sigmoid. Train = chunk-32 window
  (truncated at chunk edges, re-normalised), eval = full-chromosome ±K window.
* `input` mode: parameter-free diffusion `X' = X + g(A X − X)` pre-computed on the full chromosome
  (no chunk-boundary mismatch), then the unmodified baseline loop.
* Equivalence: gate = 0 (or K = 0) → exactly `SoffrittoBiLSTM` (same RNG stream, same outputs; the
  baseline ckpt loaded with gate 0 gives val 0.038209 == recorded).
* **HPO (val chr6 only, Optuna TPE 6 parallel workers, 14 trials, 60 ep / patience 12; canonical
  config enqueued first).** All 5 `hidden` configs were worse than the seed-42 baseline 0.03821
  (0.04061–0.04406; e.g. hidden gauss K=8 τ=0.5 g=0.5 L=1 → 0.04061, laplace K=16 → 0.04104).
  `input` mode best (and overall best): cosine3 K=8 τ=0.807 g=0.137 → **0.03878** (+0.00057 vs
  baseline, i.e. still no gain); larger gates/K worse (0.0395–0.0441).
* **Finals (best config `input cosine3 K=8 τ=0.8074 g=0.1366`, 3 seeds, 200 ep / patience 30).**

  | nf | arm | val KL | test KL | paired Δ val vs ref | paired Δ test vs ref |
  |---|---|---|---|---|---|
  | 9f (topology only, no scalar Hi-C) | raw | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | +0.00066 ± 0.00083 (1/3) | −0.00008 ± 0.00120 (2/3) |
  | 9f | ema0.9999 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | +0.00061 ± 0.00033 (0/3) | +0.00058 ± 0.00057 (0/3) |
  | 10f (+ Hi-C scalar) | raw | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | +0.00083 ± 0.00038 (0/3) | +0.00032 ± 0.00105 (2/3) |
  | 10f (+ Hi-C scalar) | ema0.9999 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | +0.00062 ± 0.00041 (0/3) | +0.00024 ± 0.00025 (0/3) |

  **Verdict: Hi-C topology does not help Soffritto** — the best HPO config is ≈ baseline (slightly
  worse on val); hidden-state smoothing is consistently worse (val-only HPO, seed 42);
  topology + scalar (10f) is not better than scalar only; nothing beats EMA / stack / teacher.
  Option 8B (GAT attention edge bias) is in `repo/GAT/hic_gat/README.md`.

## Invariants (`smoke_stack.py`, all PASS; `runs/archzoo/_smoke/smoke_stack_invariants.json`)

I1 zero-init head → δ = 0 exactly (all model types) · I2 target perturbation → forward
unchanged (0.0) · I3 every bin predicted exactly once · I4 segment == full-chromosome
outputs for conv/mlp (0.0) · I5 state_dict reload → identical (0.0) · I6 10f = 9f + `HiC`
column (in_ch 25 vs 26) · I7 same seed → identical val trajectory (0.0), different seed
differs · I8 gradients reach head at step 1 and all parameters at step 2 (zero-init head) ·
I9 frozen teacher val chr6 0.03687 / test chr9 0.03883 reproduced · I10 mean per-row KL ==
`F.kl_div(...,'batchmean')` (0.0).

## Reproduce

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"; export PYTHONPATH=repo
PY=/opt/anaconda3/envs/sago/bin/python
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/smoke_stack.py
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/bench_stack.py
# Option 1 HPO (val chr6 only, ~20 min each)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/tune_stack.py --n_features 9  --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/tune_stack.py --n_features 10 --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42
# Option 1 finals (3 seeds x 2 feature sets + ablations) + records
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/record_hpo.py
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/run_stack_finals.py
# Option 2.2 EMA/SWA: val-only tuning (seed 42) then 3-seed finals
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 42 --val_only --run_id az_ema_tune_9f_s42 --device mps
sh runs/archzoo/_ema_tune/run_ema_finals_9f.sh   # seeds 42/43/44, fixed_ema 0.9999, fixed_swa 5
sh runs/archzoo/_ema_tune/run_ema_finals_10f.sh  # optional 10f
# Option 2.3 5-fold CV + ensemble (~90 min)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps
# Option 2.1 offline ensembling (seconds) + aggregate tables
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/ensemble_offline.py
$PY repo/transofritto/archzoo_hic/summarize_archzoo.py
# Option 7 + Option 8A invariants (losses / graph / trainer; 29 checks, ~4 min)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/smoke_opt7_opt8.py
# Option 7 HPO (val chr6 only; 6 concurrent processes; 9f 27 trials ~88 min, 10f 16 trials ~82 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt7.py --nf 9  --concurrency 6
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt7.py --nf 10 --concurrency 6
# Option 7 finals (3 seeds, 200 ep / patience 30, raw + EMA 0.9999 arms)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt7_finals_9f_jobs.json --concurrency 6
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt7_finals_10f_jobs.json --concurrency 6
# Option 8A HPO (Optuna TPE, val chr6 only; batches of 6 parallel workers on one study) + finals
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt8a_finals_jobs.json --concurrency 6
$PY repo/transofritto/archzoo_hic/summarize_opt78.py
# Option 8B (GAT Hi-C edge bias): val-only grid then 3-seed finals at 200 ep / patience 30
caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py hpo --concurrency 6 --epochs 100 --patience 20
caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py finals --concurrency 6 --epochs 200 --patience 30
```

**Concurrency note (measured on the M3, 16 GB):** a single `train_soffritto_ext.py` process is
CPU-dispatch bound (~20.5 ms/chunk); 6 concurrent processes run at ~the same per-process speed
(≈6× aggregate throughput, ~0.7–1.2 GB RSS each), 8 concurrent is slower per process (33 ms/chunk,
no aggregate gain). GAT processes on MPS collide with Soffritto processes (Soffritto epoch 36 s →
85–95 s), so GAT runs were executed separately from Soffritto HPO/finals.

## Bugs found and fixed in the new code (during development; no changes to `hic_hybrid` / `multiarch_hic`)

1. Multi-layer `conv` residual: kernel `2k+1` per layer gives receptive field `layers*k` but the segment
   halo was `k` → segment vs full-chromosome outputs differed (up to 0.17). Fixed: per-layer radius
   `k // layers`, total halo `layers*r` (`smoke_stack.py` I4 now exactly 0.0).
2. `SegmentIndex.batch`: tail segments shorter than `T` are now zero-padded (broadcast error before).
3. `features_only` ablation: input has no teacher channels → target-slice and teacher-logp handling fixed
   (its `train.log` keeps the failed first attempt; metrics are from the successful re-run).
4. Optuna 4.3: `MedianPruner(interval_steps=...)` (not `interval`) and no per-trial dynamic categorical
   choices → one shared `context` list.
5. EMA trainer: load the arm's best state into the eval model before `save_checkpoint` (fixed before any
   final run).

## Caveats

* The stack residual corrector reads a **frozen** teacher; its gains are corrections on
  top of that teacher and it inherits the teacher's dependence on the 9 teacher columns.
* HPO best trials are optimistic val estimates (max over 45 trials); final 3-seed runs use
  fresh initialisations (the teacher forward in `build_stack_data` advances the torch RNG
  before model construction, so a final seed-42 run is not the same initialisation as the
  HPO trial-42 run; final runs are deterministic given the seed — re-running seed 42
  reproduces val 0.03603 / test 0.03763 exactly).
* EMA decay / SWA window were chosen on a single val-only seed-42 run (no test split).
* Single seed for the 5-fold CV (5 fold models); fold models each see 16 of 20 training
  chroms (less data than the full-data baseline).
* `prob_avg` vs `logp_avg` differ by ≤ ~0.0005 in most ensembles; the reported primary
  test numbers use the val-selected protocol (`logp_avg`), `prob_avg` is shown alongside.
* H1 only; `HiC` = `hic_eig100`; local Apple M3 MPS (no CUDA), 16 GB unified memory.
