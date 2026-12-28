# `final_pipeline` — unified all-cell / all-protocol training, testing and release pipeline

Additive package (does not modify `archzoo_hic`, `multiarch_hic`, `hic_hybrid`). It generalises
the three **beating families** — frozen-teacher-stacked residual corrector (`stack`),
Soffritto BiLSTM with EMA/SWA averaging (`soffritto`), TimeMixer (`timemixer`) — to **all five
cell lines** (`H1, H9, HCT116, mESC, mNPC`) and **all three protocols** (`intra`, `loclo`,
`loco`), with reproducible weights, standalone testing code and a release manifest.

Code: `transofritto/repo/transofritto/final_pipeline/` (branch `hic-integration`).
Runs / caches / reports: `transofritto/runs/final_pipeline/`. Data: `transofritto/data/`.

---

## 1. Data & feature registry (`cells.py`, `data.py`)

| item | definition |
|---|---|
| cells | `H1, H9, HCT116` (human, chroms 1–22) · `mESC, mNPC` (mouse, chroms 1–19) |
| CSV | `transofritto/data/{cell}_genomic_hic.csv` (unchanged) |
| 9f columns (fixed order) | `H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, gene_density, 2-stage` |
| 10f columns | 9f + `HiC` (= `hic_eig100`) as the 10th channel (optional `--hic_col HiC_eig50 / HiC_eig250 / HiC_locoe50 / HiC_insul50 / HiC_eig250m`, availability checked per cell: H9 has no `HiC_insul50`; mESC/mNPC carry `HiC_eig250m`) |
| targets | `target_1..target_16` (fractions summing to 1) |
| splits | dicts keyed `"<cell>:<chrom>"` → `{X [L,nf] scaled, T [L,9] scaled teacher cols, Y [L,16], row_idx, cell, chrom}`; canonical order = (cell index, chrom ascending) |
| scalers | per-column z-score (`fit_scaler`: mean, population std ddof=0, zero-variance→1), **fit on protocol training rows only** |
| data id | `data_id` = sha256[:16] of (protocol spec, keys, nf, hic_col, scalers, CSV sha256) recorded in every run's `metrics.json` |

## 2. Protocols (`data.resolve_splits` / `build_protocol_data`)

| protocol | train | scaler | val (selection / early stop) | test (scored once at the end) |
|---|---|---|---|---|
| `intra --cell C` | cell `C`, chroms all \ {6,9} | per-cell, on those train rows | `C:6` | `C:9` |
| `loclo --cell H` (H = held-out cell) | other 4 cells × their chroms \ {6,9} (74–69 keys) | **one global pooled scaler** on the concatenated train rows of the 4 training cells | chr6 of the 4 training cells (aggregate KL, rows 11,934–12,621) | held-out cell `H:9` |
| `loco --cell C --fold t` | cell `C`, chroms all \ {t, v(t)} | fold scaler on fold train rows | `C:v(t)`, v(t) = 6 if t ≠ 6 else 5 (pre-registered) | `C:t` (once) |

`LOCLO` = leave-one-cell-line-out (Soffritto repo naming); `LOCO` = leave-one-chromosome-out.
The LOCLO scaler reproduces the official Soffritto recipe
(`utils.load_data_leave_one_cell_line_out_train_val_dict` / `..._prediction`: StandardScaler fit
on the concatenated 4-cell train rows). LOCO folds: 22 per human cell, 19 per mouse cell (104).

## 3. Frozen Soffritto teachers (`teachers.py`, `setup_official_teachers.py`)

Official checkpoints copied to `transofritto/data/teachers/official/` with canonical names
`{cell}_intra_cell_line_model.pth` (intra teacher) / `{cell}_left_out_model.pth` (LOCLO teacher of
the held-out cell) + `*_hyperparameters.json` + `MANIFEST.json` (sha256, source, strict-load,
param count). H1 intra comes from `data/teachers/`, H1 left-out from `runs/teacher_validation/`,
the other 8 from `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/` (originals untouched).

| cell | intra hidden/layers | left-out hidden/layers |
|---|---|---|
| H1 | 64 / 4 | 32 / 3 |
| H9 | 128 / 4 | 64 / 4 |
| H116 | 64 / 4 | 32 / 3 |
| mESC | 32 / 4 | 32 / 3 |
| mNPC | 16 / 4 | 64 / 3 |

| protocol | teacher | input scaling |
|---|---|---|
| intra | official `{cell}_intra_cell_line_model.pth` | per-cell train-chrom scaler |
| loclo | official `{held_out}_left_out_model.pth` | pooled 4-cell scaler |
| loco | per-fold raw Soffritto trained without `t`: `runs/final_pipeline/loco_teachers/{cell}_loco_fold{t}/best_model.pt` (train it with `train.py --model soffritto --protocol loco --cell C --fold t --runs_root runs/final_pipeline/loco_teachers --run_id {cell}_loco_fold{t}`). If missing → `FileNotFoundError`; the intra teacher is **never** used as a LOCO fallback. | fold scaler |

Teacher log-probs `teacher_logp` [L,16] = full-chromosome forward of the frozen Soffritto on the
protocol-scaled 9 teacher columns `T` (zero initial hidden, no grad, only `T` enters the forward
— targets / extra features never do). Cached per (data_id, teacher sha256, teacher scaler) in
`runs/final_pipeline/_teacher_cache/`; `verify_keys` recomputes and compares.

## 4. Models (`models.py`)

| family | class (imported, not duplicated) | config keys | defaults |
|---|---|---|---|
| `soffritto` | `multiarch_hic.models.SoffrittoBiLSTM` (9→16 or 10→16, 4-layer BiLSTM, hidden 64) | `hidden, layers` | 64, 4 |
| `stack` | `archzoo_hic.stack_model.StackResidual` over `[teacher_logp(16), X(nf)]`; `logp = log_softmax(t_logp + δ)`; zero-init head ⇒ at init the model == teacher | `model_type, context, hidden, layers, dropout` | conv, 8, 64, 3, 0 |
| `timemixer` | `archzoo_hic.timemixer_hic.TimeMixerHiCModel` (pure-PyTorch multi-scale encoder) | `d_model, e_layers, n_scales, moving_avg, seg_len, d_ff_factor, residual, head_mode, dropout, downsample_window, layer_norm` | 64, 4, 3, 7, 512, 4, True, finest, 0.1, 2, False |

## 5. `train.py` — one trainer for every family × protocol

```
PYTHONPATH=repo python -m transofritto.final_pipeline.train \
  --model {soffritto|stack|timemixer} --protocol {intra|loclo|loco} --cell C [--fold t] \
  [--n_features 9|10] [--hic_col HiC] \
  --config '{"model_type":"conv","context":8,"hidden":64,"layers":3,"dropout":0.0}' \
  [--lr .. --weight_decay .. --grad_clip 1.0 --epochs 200 --patience 30 --min_delta 1e-5] \
  [--batch_size ..] [--seg_len 256 --seg_batch 16 --eval_len 1024 --lam 0.01] \
  [--ema_decays d1 d2 ..] [--ema_warmup_epochs 1.0] [--swa_windows W1 W2 ..] \
  [--val_only] [--save_checkpoints 0|1] [--seed 42] [--run_id ..] [--runs_root ..] [--no_record]
```

* **Deterministic seeding** (`hic_hybrid.exp.set_seed` + fresh per-epoch RNG streams).
* **Training loops** are key-generic copies of the original ones (`core.py`): Soffritto
  chunked full-chromosome BPTT (chunk 32, hidden state carried within a chromosome, reset per
  chromosome); TimeMixer random crops of `seg_len` (batch 8); stack segments of `seg_len` 256 with
  halo `k` (batch 16), loss `KL(batchmean) + λ·mean_rows Σ_c δ²`.
* **EMA / SWA arms** live in the same run: `EMAAdamW` shadow(s) (warmup = 1 epoch of steps) and
  sliding-window SWA snapshots; each arm keeps its **own** best-val checkpoint
  (`ema_{d}_best_model.pt`, `swa{W}_best_model.pt`, raw = `best_model.pt`). Bookkeeping consumes no
  RNG ⇒ the raw arm is bit-identical to a plain run (and to the old archzoo runs, see §9).
* **Early stopping** — no EMA arms: raw-arm patience (old rule). With EMA/SWA arms:
  `stop when every tracked arm has gone patience epochs without its own best` ⇒ an EMA minimum is
  never truncated by the raw arm.
* **Final evaluation** — val full metrics for every arm from the strict-reloaded checkpoint
  (`val_reload_check_abs_delta ≤ 1e-9`, raises otherwise); `--val_only` never builds the test split;
  final mode builds the test split and scores every arm's best-val checkpoint **once**.
* **Outputs** in `<runs_root>/<run_id>/`: `best_model.pt` (+ `ema_{d}_best_model.pt`,
  `swa{W}_best_model.pt`), `config.json`, `run_meta.json` (git, env, command, data_id),
  `metrics.json` (config, data/scalers, per-epoch `history`, `final.arms.{arm}.{val,test,...}` with
  per-key metrics), `predictions.npz` (`{arm}_val_logp/_val_y/_val_row_indices` [+ `_test_*`] and
  top-level `val_*`/`test_*` = primary arm), `train.log`; `.ivmex/experiments/<run_id>/run.json` +
  `notes.md` (+ `config/`) via `archzoo_hic.record.write_experiment_record` (final runs only).
* `primary_arm`: `raw` for plain runs; for EMA/SWA runs the non-raw arm with the best val KL
  (override with `--primary_arm`). All arms are always in `metrics.json`/`predictions.npz`.

## 6. `evaluate.py` — standalone reproducible testing (required testing code)

```
PYTHONPATH=repo python -m transofritto.final_pipeline.evaluate --run_dir <run dir> [--arm raw|ema0.9999|swa5]
# or:  --ckpt <best_model.pt> --config <config.json> [--saved_metrics metrics.json] [--arm raw]
       [--split auto|val|test|both] [--save_preds out.npz] [--out_json res.json]
```

Rebuilds the protocol data + scalers from the config, asserts they equal the scalers/keys/rows
saved in `metrics.json`, strict-loads the checkpoint, recomputes full-coverage metrics (KL =
`F.kl_div(logp, y, 'batchmean')`, SpearmanR, MAE, …) and **asserts |Δ| ≤ 1e-9 vs saved KL /
SpearmanR** and (if `predictions.npz` exists) max|Δ logp| ≤ 1e-6. Works for every
family × protocol × arm. Exit code 0 = PASS.

## 7. `evaluate_official.py` — official Soffritto baselines (intra + LOCLO)

Scores the 10 official checkpoints on chr6 (val) and chr9 (test) under the protocol-correct
scalers → `runs/final_pipeline/baseline_official/{intra,loclo}/{cell}/{metrics.json,preds.npz}`,
`table.json`, report `runs/final_pipeline/BASELINE_OFFICIAL_REPORT.md`. Intra reproduces
`teacher_validation` (|Δ| ≤ 1e-7). The earlier H1/H9 left-out refs (0.1915/0.1339) used the
per-cell scaler and are NOT official LOCLO; official LOCLO (pooled scaler) test chr9 KL:
H1 0.25287 · H9 0.14850 · HCT116 0.26788 · mESC 0.19167 · mNPC 0.12624.

## 8. `hpo.py` — val-only Optuna HPO

```
PYTHONPATH=repo python -m transofritto.final_pipeline.hpo --model {stack|timemixer|soffritto} \
  --protocol intra --cell H1 --n_features 9 --name stack_9f_s42 --n_trials 45 \
  --epochs 300 --patience 60 --out_dir runs/final_pipeline/_hpo/stack_9f_s42 \
  [--pruner median --pruner_warmup_epochs 45 --pruner_interval 10 --n_startup_trials 10] \
  [--enqueue '[{...}]'] [--resume]
```

Each trial is a real `train.run_experiment` with `val_only=True` (test split never built, no
checkpoints, no per-trial record); objective = trial best val KL; MedianPruner on the per-epoch
best-so-far val (pruned trials are logged). Spaces (`SEARCH_SPACES`):

* stack — model_type {conv,mlp,bilstm} × context {0,4,8,16,32,64} × hidden {32,64,128,256} × layers {1,2,3} × dropout {0,0.1} × lr log[1e-4,5e-3] × wd log[1e-4,1e-1] × λ log[1e-3,3]
* timemixer — d_model {64,96,128} × e_layers {2,3,4,5} × n_scales {2,3,4} × seg_len {256,512} × moving_avg {7,15,25} × d_ff_factor {1,2,4} × head_mode {finest,sum} × residual {T,F} × dropout {0,0.1} × lr log[5e-4,4e-3] × wd log[1e-3,2e-1]
* soffritto — hidden {32,64,128} × layers {2,3,4} × lr {3e-4,1e-3,3e-3} × wd {1e-6,1e-2,1e-1}

Outputs in `<out_dir>/`: `study.db`, `study_summary.json`, `trials.csv`, `TRIALS.md`,
`hpo_setup.json`, `trials/<name>_t###/{config,metrics,train.log}` (val_only), tuner.log; `.ivmex`
record `fp_hpo_<name>` (unless `--no_record`).

## 9. `smoke_pipeline.py` & `make_manifest.py`

`smoke_pipeline.py` → `runs/final_pipeline/_smoke/smoke_pipeline_invariants.json` (13/13 PASS):
column mapping, 10f = 9f + HiC, chrom-boundary reset, scaler-on-train-only, LOCLO pooled / LOCO
fold scaler rules, teacher invariants, stack zero-init == teacher, standalone-eval reload delta 0
(all families, intra + loclo + loco), protocol chrom lists (human/mouse), test never built in
HPO/val-only, official checkpoint strict loads, bit-identical reproduction of the old archzoo
trajectories (`az_stack_conv_9f_s42` 57 epochs, TimeMixer raw+EMA0.99 2 epochs, Soffritto
raw+EMA0.9999 1 epoch), deterministic seeding.

`make_manifest.py --runs "<glob>" [--copy]` → `transofritto/release/WEIGHTS_MANIFEST.json` (+ `.md`)
with sha256, config, protocol, metrics, git commit, data_id per (run, arm) checkpoint; `--copy`
snapshots to `transofritto/release/weights/<run_id>/`.

## 10. Typical workflow for a new protocol / cell (5-cell intra, LOCLO, LOCO)

```bash
export PYTHONPATH=repo; PY=/opt/anaconda3/envs/sago/bin/python
# 1) (loco only) fold teacher per (cell, fold)  ->  runs/final_pipeline/loco_teachers/{cell}_loco_fold{t}
# 2) val-only HPO (optional) or transfer the H1 configs
# 3) finals: seeds 42 43 44 x nf 9/10 x families; e.g.
$PY -m transofritto.final_pipeline.train --model stack --protocol loclo --cell HCT116 --n_features 10 \
    --config '{"model_type":"conv","context":8,"hidden":64,"layers":3,"dropout":0.0}' \
    --lr 2.4e-3 --weight_decay 2.7e-4 --lam 0.03 --epochs 300 --patience 60 --seed 42 \
    --runs_root runs/final_pipeline/loclo --run_id fp_stack_loclo_HCT116_..._10f_s42
# 4) verify a checkpoint         -> evaluate.py --run_dir <dir>
# 5) manifest + release snapshot -> make_manifest.py --runs "runs/final_pipeline/loclo/*" --copy
```

Concurrency guidance (measured, 16 GB M3): TimeMixer ≤ 3 MPS processes; Soffritto sequential or
≤ 2 processes; stack is tiny (don't fan out). Use `caffeinate -dimsu` for long runs.

## 11. Environment overrides

`FINAL_PIPELINE_LOCO_TEACHERS_DIR`, `FINAL_PIPELINE_TEACHER_CACHE` (defaults under
`runs/final_pipeline/`) exist so smoke tests / alternate layouts do not touch the real caches.
