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
| `summarize_archzoo.py` | aggregates every saved `metrics.json` into `runs/archzoo/{RESULTS.json,TABLES.md}`. |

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
```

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
