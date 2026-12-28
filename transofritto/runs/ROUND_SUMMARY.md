# Round summary — Hi-C hybrid package + smoke tests (2026-12-21/22, ml-trainer)

Branch: `hic-integration` (repo clone `transofritto/repo`), code commit `b3c6a23` (plus README
update in the final commit of this round). Nothing pushed. Placeholder Hi-C=0 CSV used for all
runs this round: `transofritto/data/tmp/H1_genomic_hic0.csv` (52,770 rows; repo CSV columns
+ `HiC=0.0`, inserted after `2-stage`). Repo CSVs untouched.

## 1. Teacher validation (`runs/teacher_validation/teacher_validation_report.{json,md}`)

Full-chromosome (chr9) forward, batch=1, 9 features in fixed `SOFFRITTO_TEACHER_COLS` order.
All 5 intra-cell-line checkpoints load with `strict=True` into `SoffrittoTeacher`
(`nn.LSTM(9, hidden, layers, batch_first=True, bidirectional=True) -> Linear(2h,16) -> LogSoftmax`).

| teacher | ckpt hidden/layers | chr9 KL (standardized inputs) | Spearman | MAE | chr9 KL (raw inputs) |
|---|---|---|---|---|---|
| H1 intra | 64/4 | **0.0388** | 0.9308 | 0.0098 | 0.2745 |
| H9 intra | 128/4 | 0.0608 | 0.9182 | 0.0132 | 0.3799 |
| HCT116 intra | 64/4 | 0.0504 | 0.9104 | 0.0108 | 0.9137 |
| mESC intra | 32/4 | 0.0388 | 0.9407 | 0.0100 | 0.7331 |
| mNPC intra | 16/4 | 0.0511 | 0.9270 | 0.0116 | 0.3580 |
| H1 left-out (ref) | 32/3 | 0.1915 | 0.8196 | 0.0221 | 0.2982 |
| H9 left-out (ref) | 64/4 | 0.1339 | 0.8764 | 0.0207 | 0.5739 |

* **Key finding — teacher inputs must be standardized.** The CSV features equal the raw
  Soffritto NPZ features (max abs diff ~1e-15 vs `Downloads/Soffritto-main 2/data/*.npz`), and
  Soffritto was trained with `sklearn.StandardScaler` fit on the train chromosomes. Feeding
  raw values raises chr9 KL 4-20x. The Desktop `exp_informer_fixed.py` fed "unscaled" values —
  fixed in the package: `--teacher_scaling standard` (default; z-score 9 cols with train-chrom
  stats) vs `raw` (ablations only).
* **H1 teacher: FOUND, no training needed.** Not in `Downloads/Soffritto-main 2/trained_models/`,
  but present in repo git history at commits `4770eaa` / `9185793`:
  `transofritto/data/trained_models/H1_intra_cell_line_model.pth` (hidden 64, layers 4,
  sha256 `8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e`). It is a genuine
  H1 intra-cell model (chr9 KL 0.0388 vs 0.1915 for H1_left_out). Extracted to
  `transofritto/data/teachers/` (+ `_hyperparameters.json`) and registered in
  `hic_hybrid/paths.py::TEACHER_REGISTRY`.
* `soffritto/train_intra_cell_line.py` was NOT run (not needed).

## 2. Package (repo `transofritto/hic_hybrid/`, branch `hic-integration`)

`data.py`, `model.py`, `informer_core/` (repo Informer copy, relative imports, no wavelet/pywt),
`exp.py`, `train_hic_hybrid.py`, `optuna_search.py`, `validate_teachers.py`, `mem_sweep.py`,
`make_placeholder_csv.py`, `smoke_check.py`, `paths.py`, `README.md` (+ `.gitignore` for pycache).
Design: enc_in=10 (`SOFFRITTO_TEACHER_COLS + HiC`), dec_in=16, c_out=16; `lstm-teacher` decoder
history = `exp(teacher_logp)[:, -label_len:, :]` + zeros(pred_len); KLDivLoss(batchmean);
chrom-boundary-aware windows; 5-tuple batch; train-only scalers; AdamW; constant/cosine/
warmup_cosine/step LR schedules; early stopping on val KL; metrics KL, MAE, MSE, RMSE,
Spearman (mean per row), Wasserstein, KS; checkpoints `best_model.pth`/`last_model.pth`;
run dirs `runs/<run_id>/`; `.ivmex` records `.ivmex/experiments/<run_id>/{run.json,notes.md,config/}`.

All Desktop bugs fixed (5-tuple unpacking/`batch_x_teacher`, no `'pred'` flag, no top-level
`informer` import, no anomaly detection, no `--checkpoints` overwrite). Extra fix: ProbAttention
samples random keys even in `eval()` → `evaluate()` uses a fixed eval seed and restores the RNG
state, so val/test KL is deterministic across epochs and after checkpoint reload.

## 3. Smoke tests (MPS, recorded runs)

Config: H1 placeholder HiC=0, seq_len 32, label_len 16, pred_len 1, d_model 128, n_heads 4,
e_layers 2, d_layers 2, d_ff 1024, dropout 0.1, factor 5, gelu, attn prob, lr 2.5e-4,
wd 5e-3, seed 42, device mps. Teacher H1 intra 64/4. Model params: 338,448 frozen teacher +
1,465,616 trainable (total 1,804,064).

| run_id | steps | batch | epoch sec | ms/step | train KL | val KL (Spearman) | test KL (Spearman) | peak RSS | MPS driver alloc |
|---|---|---|---|---|---|---|---|---|---|
| `20261221-235929-smoke-h1-hic0-50steps` | 50 (cap) | 128 | 7.7 | 154.5 (incl. 0.6 s warm-up; steady ~123-151) | 0.368 (first 0.768, last 0.192) | 0.1684 (0.801) | 0.1717 (0.784) | 674-728 MB | 1.21 GB |
| `20261221-235951-smoke-h1-hic0-1epoch` | 181 (full epoch, 46,584 windows) | 256 | 43.7 (241 ms/step; 42.2 s in first pass) | 241 | 0.185 (0.768 → 0.103) | 0.0923 (0.889) | 0.0901 (0.872) | 689-740 MB | 2.34 GB |

* Full wall time incl. val/test eval + record writing: 20.1 s (50 steps) and 53.6 s (1 epoch).
* No NaN/Inf; finite loss throughout; train KL decreases; teacher log-probs sane
  (min -12.1, max -1.16, mean -4.23; exp sums to 1 within 2e-7; teacher chr6 KL 0.0369, Spearman 0.9404).
* Checkpoint reload: `val_reload_check_abs_delta = 0.0` in both runs; `smoke_check.py` on the
  reloaded checkpoints PASSES all invariants (`smoke_check.json` in each run dir; reload delta
  1.5e-8 at same batch size, 3e-5 at a different batch size due to float accumulation order).
* Artifacts per run: `best_model.pth`, `last_model.pth`, `config.json`, `metrics.json`,
  `scaler_stats.json`, `data_meta.json`, `test_predictions.npz`, `train.log`, `run.json`,
  `smoke_check.json`. Records: `/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/<run_id>/`.

## 4. Batch-size memory sweep (`runs/mem_sweep/mem_sweep.{csv,json}`)

`seq_len=32, label_len=16, pred_len=1, n_heads=4, d_ff=1024, dropout=0.1, attn=prob`, warmup 2 +
5 timed steps per point in an isolated subprocess. `driver` = `torch.mps.driver_allocated_memory()`
at end (the real MPS footprint; `torch.mps.current_allocated_memory()` is only 40-125 MB because
the caching allocator holds the rest). System memory before sweep: 10.5-11.0 GB available of
16 GB (macOS `vm_stat` free+inactive+purgeable; baseline used ~3 GB). Note: available memory
fluctuated between ~6.3 GB (other agents active) and ~11 GB during the round.

| config | batch | ms/step | samples/s | driver GB | headroom GB (vs 10.6 avail) |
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
| dm256 e2 d3 | 1024 | 1564 | 655 | 9.5 | 1.2 |
| worst case dm256 e3 d3 d_ff2048 seq64 | 128 | 644 | 199 | 3.9 | 6.3 |
| worst case dm256 e3 d3 d_ff2048 seq64 | 256 | 1466 | 175 | 7.7 | 2.5 |

No OOM at any tested point; all points finite loss. Peak RSS 585-676 MB + MPS driver.

**Recommendation**
* `--batch_size 128` as the default for the Optuna search and for any large config
  (d_model 256 + e3/d3/d_ff 2048 or seq_len 64): worst-case driver 3.9 GB → ~6 GB headroom;
  throughput within ~8% of batch 256.
* `--batch_size 256` for the final run of a mid-size config (d_model 128/256, e_layers ≤2,
  d_ff 1024, seq 32): driver 2.3-2.6 GB → 8+ GB headroom on a quiet machine, ≥4 GB if other
  agents are using ~4 GB. Drop to 128 when the machine is busy.
* Max batch leaving ≥4-5 GB headroom on a quiet 16 GB machine: 1024 for dm128 e2 d2 (5.0 GB
  left, marginal), 512 for dm256 e2 d3 (5.6 GB left). Avoid 1024 for d_model 256 (1.2 GB left)
  and 256 for the worst-case search-space config (2.5 GB left).
* `--num_workers 0` (data in RAM; batch assembly <1 ms; step time is model-bound).

## 5. Optuna (NOT run this round; dev-tested only with tiny trials)

`optuna_search.py` was smoke-tested (3 tiny trials, 2 epochs, 2 steps/epoch, resume verified,
trials.csv + best_config.json written; dev artifacts removed). Search space: d_model {128,256},
n_heads {2,4,8}, e_layers {1,2,3}, d_layers {1,2,3}, d_ff {512,1024,2048}, dropout U(0.01,0.2),
factor {3,5}, lr logU(1e-5,5e-4), weight_decay logU(1e-6,1e-2), seq_len {32,64} (label_len =
seq_len//2), activation {gelu,relu}, attn {prob,full}; 6 epochs/trial, patience 3, MedianPruner
(startup 5, warmup 1), TPE, sqlite storage, `load_if_exists=True`, `n_jobs=1`. Estimated cost:
~50 s/epoch at batch 128-256 → ~5 min per 6-epoch trial → 30 trials ≈ 2.5 h.

**Launch command (next round, once `data/H1_genomic_hic.csv` with the real Hi-C column exists):**

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
PY=/opt/anaconda3/envs/sago/bin/python
nohup caffeinate -dimsu $PY repo/transofritto/hic_hybrid/optuna_search.py \
  --study_name hic_hybrid \
  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \
  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \
  --cell H1 --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
  --n_trials 30 --epochs 6 --patience 3 --batch_size 128 \
  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \
  --num_workers 0 --device mps --seed 42 \
  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &
# monitor: tail -f runs/optuna_hic_hybrid/optuna.log ; cat runs/optuna_hic_hybrid/trials.csv
# resume: rerun the identical command (load_if_exists=True)
```

## 6. Known issues / risks

* **Real Hi-C column not yet present** → all runs this round use `HiC = 0.0` (zero-variance
  column, scaler mean 0 / scale 1). The smoke metrics are therefore NOT a real Hi-C result;
  they only validate the pipeline.
* Teacher input scaling: the hybrid decoder consumes the teacher's standardized-input
  predictions; if the final design wanted raw teacher inputs, flip `--teacher_scaling raw`
  (not recommended; KL 4-20x worse).
* Teacher is frozen inside the model and included in `state_dict`; `save` of the hybrid
  checkpoint stores teacher weights too (12 MB per checkpoint) so checkpoints are
  self-contained. `load_checkpoint` rebuilds the teacher from `teacher_ckpt` then loads the
  full state dict.
* ProbAttention stochastic sampling: handled by fixed eval seed; `attn=full` is deterministic.
  Choice of `prob` vs `full` is part of the search space.
* MPS driver memory is ~40x the live tensor memory (`current_allocated_memory`) because of
  the caching allocator — budget with `driver_allocated_memory`, not `current_allocated_memory`.
* First optimizer step per process includes ~0.6-7 s MPS warm-up (not representative).
* Memory availability on this machine varies with other agents (6.3-11 GB available observed);
  check `vm_stat`/psutil before launching long runs and prefer batch 128 if <8 GB available.
* Checkpoint `last_model.pth` is written every epoch but there is no resume-from-checkpoint
  option in the CLI (not needed for this round; Optuna resume is via sqlite study, not model
  weights).
