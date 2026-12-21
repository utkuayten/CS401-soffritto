# `hic_hybrid` — Hi-C (10th channel) + Informer + frozen Soffritto LSTM-teacher

Self-contained training package for the Transofritto Hi-C hybrid, on branch
`hic-integration` of the repo clone (`<project>/transofritto/repo`).

```
Informer encoder  : enc_in = 10  (9 Soffritto features + HiC), seq_len window, 2-dim stamp [chrom, date]
Informer decoder  : dec_in = 16  history = last label_len steps of teacher probs + zeros(pred_len)
Informer output   : c_out  = 16  LogSoftmax over the 16 S-phase fractions (per predicted bin)
Teacher (frozen)  : Soffritto BiLSTM 9 -> hidden (bidirectional) -> Linear(2h,16) -> LogSoftmax
Loss              : KLDivLoss(reduction='batchmean') on log-probs vs target_1..target_16
Scalers           : fit on TRAIN chroms only (1-22 except 6/9 by default)
```

Decoder modes (`--decoding_mode`): `lstm-teacher` (default), `teacher-forced`,
`cost-aware-1`, `cost-aware-2`.

## Layout

| file | purpose |
|---|---|
| `data.py` | `HiCHybridDataset` (chrom-boundary-aware windows, 5-tuple return), `build_datasets`, `build_dataloaders`, fixed column orders, per-column scalers |
| `model.py` | `SoffrittoTeacher`, `load_teacher` (strict state-dict check + hparams resolution), `HiCHybrid` (Informer + decoder-history modes) |
| `informer_core/` | copy of the repo's `informer/models` + `masking` (relative imports, no `pywt`/wavelet code) |
| `exp.py` | training loop, metrics (KL, MAE, MSE, RMSE, Spearman, Wasserstein, KS), checkpoints, timing/memory logging, `.ivmex` run records |
| `train_hic_hybrid.py` | argparse CLI for one run |
| `optuna_search.py` | resumable Optuna TPE search (sqlite, `n_jobs=1`, Median/Hyperband pruning) |
| `validate_teachers.py` | strict teacher load check + chr9 KL/Spearman report |
| `mem_sweep.py` | MPS batch-size memory / speed sweep (one subprocess per point) |
| `smoke_check.py` | pipeline invariant checks (5-tuple batch, boundary windows, scaler train-only, teacher log-prob sanity, model forward, checkpoint reload) |
| `make_placeholder_csv.py` | writes placeholder `HiC = 0.0` CSVs under `<project>/data/tmp/` for smoke tests |
| `paths.py` | project paths + `TEACHER_REGISTRY` |

Outputs go to `<project>/transofritto/../` → concretely:
* run dir (checkpoints, logs, metrics, predictions): `<project>/runs/<run_id>/`
* experiment record (`run.json`, `notes.md`, `config/resolved_config.json`):
  `<project>/../.ivmex/experiments/<run_id>/` (i.e. `/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/<run_id>/`)

`<project>` = `/Users/ozgun/ivmeX/Default Project/transofritto` (override with env
`TRANSOFRITTO_PROJECT_DIR`). Python: `/opt/anaconda3/envs/sago/bin/python` (torch 2.6.0 MPS).

## Data

* Real augmented CSV (from data-scientist agent): `<project>/data/<cell>_genomic_hic.csv`
  = `chrom, date, H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content,
  gene_density, 2-stage, HiC, target_1 .. target_16` (same row order as the repo CSV).
* Encoder columns (`--selected_cols`): the 9 named features + `HiC`, fixed order
  (`SOFFRITTO_TEACHER_COLS + ["HiC"]`, `enc_in=10`).
* Teacher tensor (`seq_x_teacher`, 9 dims): `SOFFRITTO_TEACHER_COLS` in fixed order.
* **Teacher input scaling matters:** the published Soffritto checkpoints were trained on
  `sklearn.StandardScaler`-transformed features (fit on the training chromosomes).
  Feeding raw CSV values raises chr9 KL by 4-20x (see below). Default
  `--teacher_scaling standard` z-scores the 9 teacher columns with train-chrom stats
  (independent of the 10-column encoder scaler). `--teacher_scaling raw` exists for
  ablations only. (The Desktop `exp_informer_fixed.py` fed "unscaled" values — that was a
  bug.)
* Do **not** use `repo/transofritto/data/raw/*.npz` (stale 55k version) or
  `repo/transofritto_v2/informer/data/*.csv` (stale feat0..feat8).

## Teachers (validated on chr9, full-chromosome forward, `runs/teacher_validation/`)

| cell | checkpoint | hidden/layers | chr9 KL (standard) | Spearman | chr9 KL (raw, wrong) |
|---|---|---|---|---|---|
| H1 | `data/teachers/H1_intra_cell_line_model.pth` (recovered from git 9185793) | 64/4 | **0.0388** | 0.9308 | 0.2745 |
| H9 | `Downloads/Soffritto-main 2/trained_models/H9_intra_cell_line_model.pth` | 128/4 | 0.0608 | 0.9182 | 0.3799 |
| HCT116 | `.../HCT116_intra_cell_line_model.pth` | 64/4 | 0.0504 | 0.9104 | 0.9137 |
| mESC | `.../mESC_intra_cell_line_model.pth` | 32/4 | 0.0388 | 0.9407 | 0.7331 |
| mNPC | `.../mNPC_intra_cell_line_model.pth` | 16/4 | 0.0511 | 0.9270 | 0.3580 |

Reference LOCLO teachers on their own left-out cell: H1_left_out 0.1915, H9_left_out 0.1339.

**H1 teacher status: FOUND** — the H1 intra-cell-line checkpoint is not in
`Downloads/Soffritto-main 2/trained_models/`, but it exists in the repo's git history
(`transofritto/data/trained_models/H1_intra_cell_line_model.pth` at commits `4770eaa` /
`9185793`, hidden 64 / layers 4, sha256 `8cb05dd7…c8db3e`). It loads strictly into
`SoffrittoTeacher` and gives the best chr9 KL of all teachers (0.0388, Spearman 0.931), so
**no retraining is needed**. A copy lives in `<project>/data/teachers/` (provenance copy in
`<project>/runs/teacher_validation/`). The three `--teacher_ckpt/--teacher_hidden/
--teacher_layers` defaults come from `paths.TEACHER_REGISTRY` per `--cell`.

## Commands

Run from `/Users/ozgun/ivmeX/Default Project/transofritto` with `PY=/opt/anaconda3/envs/sago/bin/python`
(the scripts also work as `$PY -m transofritto.hic_hybrid.<script>` with `PYTHONPATH=repo`).

### 1. Placeholder CSV for smoke tests (HiC = 0.0, written under `data/tmp/` only)

```bash
$PY repo/transofritto/hic_hybrid/make_placeholder_csv.py --cell H1
# -> data/tmp/H1_genomic_hic0.csv (52,770 rows, repo CSV columns + HiC=0.0)
```

### 2. Teacher validation report

```bash
$PY repo/transofritto/hic_hybrid/validate_teachers.py --device cpu
# -> runs/teacher_validation/teacher_validation_report.{json,md}
```

### 3. Smoke test — 50 optimizer steps + full val/test eval (recorded run)

```bash
$PY repo/transofritto/hic_hybrid/train_hic_hybrid.py \
  --cell H1 --data_csv "data/tmp/H1_genomic_hic0.csv" \
  --decoding_mode lstm-teacher --teacher_scaling standard \
  --seq_len 32 --label_len 16 --pred_len 1 \
  --d_model 128 --n_heads 4 --e_layers 2 --d_layers 2 --d_ff 1024 --dropout 0.1 \
  --factor 5 --activation gelu --attn prob \
  --lr 2.5e-4 --weight_decay 5e-3 --batch_size 128 --epochs 1 --patience 3 --seed 42 \
  --max_steps_per_epoch 50 --log_every 10 \
  --run_slug smoke-h1-hic0-50steps

# invariant checks + checkpoint reload check (CPU):
$PY repo/transofritto/hic_hybrid/smoke_check.py \
  --data_csv "data/tmp/H1_genomic_hic0.csv" --batch_size 128 \
  --checkpoint "$(ls -d runs/*smoke-h1-hic0-50steps)/best_model.pth" \
  --out_json "$(ls -d runs/*smoke-h1-hic0-50steps)/smoke_check.json"
```

### 4. Smoke test — one full epoch (mid-size config)

```bash
$PY repo/transofritto/hic_hybrid/train_hic_hybrid.py \
  --cell H1 --data_csv "data/tmp/H1_genomic_hic0.csv" \
  --decoding_mode lstm-teacher --teacher_scaling standard \
  --seq_len 32 --label_len 16 --pred_len 1 \
  --d_model 128 --n_heads 4 --e_layers 2 --d_layers 2 --d_ff 1024 --dropout 0.1 \
  --factor 5 --activation gelu --attn prob \
  --lr 2.5e-4 --weight_decay 5e-3 --batch_size 256 --epochs 1 --patience 3 --seed 42 \
  --log_every 25 --run_slug smoke-h1-hic0-1epoch
```

### 5. MPS batch-size memory sweep

```bash
$PY repo/transofritto/hic_hybrid/mem_sweep.py \
  --cell H1 --data_csv "data/tmp/H1_genomic_hic0.csv" \
  --batches 64 128 256 512 1024 --configs 128:2:2 256:2:3 \
  --n_heads 4 --d_ff 1024 --seq_len 32 --warmup 2 --repeat 5
# -> runs/mem_sweep/mem_sweep.{csv,json}, worker_*.log
```

### 6. Optuna search (DO NOT launch until real `data/<cell>_genomic_hic.csv` exists)

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
nohup caffeinate -dimsu $PY repo/transofritto/hic_hybrid/optuna_search.py \
  --study_name hic_hybrid \
  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \
  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \
  --cell H1 --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
  --n_trials 30 --epochs 6 --patience 3 --batch_size 256 \
  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \
  --num_workers 0 --device mps --seed 42 \
  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &
# monitor:
tail -f runs/optuna_hic_hybrid/optuna.log
cat runs/optuna_hic_hybrid/trials.csv
# resume (same command) -> load_if_exists=True continues the study
# outputs: runs/optuna_hic_hybrid/{trials.csv,best_config.json,optuna.log,trials/trial_XXXX/...}
```

Search space: `d_model {128,256}`, `n_heads {2,4,8}`, `e_layers {1,2,3}`,
`d_layers {1,2,3}`, `d_ff {512,1024,2048}`, `dropout U(0.01,0.2)`, `factor {3,5}`,
`lr logU(1e-5,5e-4)`, `weight_decay logU(1e-6,1e-2)`, `seq_len {32,64}` with
`label_len = seq_len//2`, `activation {gelu,relu}`, `attn {prob,full}`; `pred_len=1`,
`epochs=6` with early stopping `patience=3`, objective = best val KL. Failed/NaN trials are
marked FAILED and the search continues.

### 7. Full single run with a chosen config (after Optuna)

Use the same flags as the smoke test without `--max_steps_per_epoch`, e.g.
`--epochs 15 --patience 3 --batch_size <recommended> --data_csv "<project>/data/H1_genomic_hic.csv"`.
Add `--lr_schedule warmup_cosine` (optional) or keep `constant`.

## Measured performance & recommended settings (Apple M3, 16 GB, MPS, torch 2.6.0)

Smoke runs (H1 placeholder `HiC=0`, `seq_len=32 label_len=16 pred_len=1`, `d_model=128
n_heads=4 e_layers=2 d_layers=2 d_ff=1024 attn=prob lr=2.5e-4 batch=256`):
1 full epoch = 181 steps = 42-44 s (**233-241 ms/step** incl. first-step MPS warm-up ~0.7 s)
→ **~50 s per epoch** including val (chrom 6, 3,310 windows) + test (chrom 9, 2,172
windows) evaluations. Train KL 0.768 → 0.185, val KL 0.092, test KL 0.090 (Spearman 0.87).
Peak RSS ≈ 740 MB, `torch.mps.driver_allocated_memory()` ≈ 2.3 GB.

Batch sweep (`runs/mem_sweep/mem_sweep.csv`; `driver` = `torch.mps.driver_allocated_memory()`
at end of the step loop, the real MPS footprint; system baseline before the sweep: ~10.5-10.8
GB available of 16 GB):

| config | batch | ms/step | samples/s | MPS driver GB | headroom GB (vs 10.6 avail) |
|---|---|---|---|---|---|
| dm128 e2 d2 | 64 | 102 | 629 | 1.2 | 9.4 |
| dm128 e2 d2 | 128 | 127 | 1006 | 1.2 | 9.4 |
| dm128 e2 d2 | 256 | 237 | 1080 | 2.3 | 8.3 |
| dm128 e2 d2 | 512 | 380 | 1346 | 3.3 | 7.3 |
| dm128 e2 d2 | 1024 | 729 | 1405 | 5.6 | 5.0 |
| dm256 e2 d3 | 64 | 142 | 450 | 1.2 | 9.4 |
| dm256 e2 d3 | 128 | 263 | 486 | 2.2 | 8.4 |
| dm256 e2 d3 | 256 | 485 | 528 | 2.6 | 8.0 |
| dm256 e2 d3 | 512 | 776 | 659 | 5.0 | 5.6 |
| dm256 e2 d3 | 1024 | 1564 | 655 | 9.5 | 1.2 (too tight) |
| worst case dm256 e3 d3 d_ff2048 seq64 | 256 | 1466 | - | 7.7 | 2.5 (too tight) |
| worst case dm256 e3 d3 d_ff2048 seq64 | 128 | 644 | - | 3.9 | 6.3 |

**Recommendation:** `--batch_size 128` as the default for the Optuna search and for any
large config (d_model 256 with e_layers 3 / d_layers 3 / d_ff 2048 / seq_len 64) — ~4 GB
driver memory worst case, ≤8% slower per sample than 256. `--batch_size 256` is fine for
the final run of a mid-size config (d_model 128/256, e_layers ≤2, d_ff 1024, seq 32; 2.3-2.6
GB driver) when ≥8 GB is available (other agents idle); drop to 128 when the machine is
busy (observed available memory fluctuated 6.3-11 GB during this round). Avoid 1024
everywhere (≥5.6 GB driver; 9.5 GB for d_model 256) and 512 for d_model 256 while other
work is running. `--num_workers 0` is recommended: the whole dataset is in RAM (a batch
costs <1 ms to assemble) and step time is dominated by the model, so extra workers only
add fork overhead / MPS contention.

## Notes / caveats

* **ProbAttention is stochastic even in `eval()`** (Informer samples `factor*ln(L)` keys
  with `torch.randint`). `evaluate()` therefore runs with a fixed eval seed and restores
  the caller's RNG state, so val/test numbers are comparable across epochs and after
  checkpoint reload (`val_reload_check_abs_delta` ≈ 0 in `metrics.json`). `attn=full` is
  deterministic.
* **MPS**: float32 only, single device. First optimizer step is slow (~5-8 s, kernel
  compilation) — use steady-state ms/step. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set by
  `mem_sweep.py` workers; train CLIs work without it for `prob`/`full` attention.
* **Fixed Desktop bugs**: `train()` now unpacks the 5-tuple and uses `batch_x_teacher`;
  no `'pred'` flag (splits are only train/val/test); no `from informer.utils...` top-level
  import (package is self-contained under `transofritto.hic_hybrid`); no
  `torch.autograd.set_detect_anomaly(True)`; `--checkpoints` is never overwritten (each run
  gets its own `run_dir` from `--run_id`).
* **H1 placeholder HiC=0** has zero variance → its encoder scaler has `scale=1.0, mean=0`
  and the column stays 0. Real Hi-C values will be standardized by the same train-only
  scaler automatically.
* **Optuna bookkeeping (commit c6b6478):** `trials.csv` and `best_config.json` now include the
  just-finished trial immediately (it is still RUNNING in sqlite while the objective runs).
  A process started before that commit shows the last finished trial as RUNNING and lags
  `best_config.json` by one trial until the next trial ends (the final rewrite after
  `optimize()` returns is always correct). `--storage` **must be quoted** — the sqlite URL
  contains `Default Project` (a space); unquoted argparse splits it and the script exits with
  `unrecognized arguments`. Resume with the identical command (`load_if_exists=True`); note
  that `RandomSampler(seed=...)` re-draws the same startup sequence in a fresh process, so a
  resume within the first `n_startup_trials=8` trials repeats earlier startup configs — use a
  different `--seed` for that rare case.
* `dataset_split`: rows are split by chromosome (train 1-22 except 6, 9; val 6; test 9)
  before windows are cut; windows never span a chromosome boundary (run-length encoded).
* Checkpoints saved: `best_model.pth` (lowest val KL) and `last_model.pth`, including the
  resolved config, scalers, column order, CSV sha256 and epoch/val metadata.
* Run records: `run.json` + `notes.md` in `<project>/../.ivmex/experiments/<run_id>/`
  (plus a mirror `run.json` in `runs/<run_id>/`).
