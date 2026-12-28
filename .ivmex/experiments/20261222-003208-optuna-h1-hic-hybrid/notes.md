# 20261222-003208-optuna-h1-hic-hybrid — Optuna HPO, H1, real Hi-C channel

Status: **running** (launched 2026-12-22 00:27:54 local, detached via `nohup caffeinate`).

## What this is

Optuna TPE + MedianPruner search (30 trials, 6 epochs each, patience 3, batch 128,
`n_jobs=1`, sqlite storage, `load_if_exists=True`) for the Hi-C hybrid on H1:
Informer `enc_in=10` (9 Soffritto features + `HiC`), `dec_in=16`, `c_out=16`,
`decoding_mode=lstm-teacher` (frozen H1 Soffritto BiLSTM teacher, hidden 64 / layers 4,
standardized 9-col input), KLDivLoss(batchmean). Objective = best val KL on chrom 6.
Data: `transofritto/data/H1_genomic_hic.csv` sha256 `b9c97a77…a44312`
(placeholder `HiC=0` runs from the previous round are NOT real results — these are the first
runs on the real Hi-C column).

Encoder feature order (fixed): `H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3,
GC_content, gene_density, 2-stage, HiC`. Candidate Hi-C columns `HiC_locoe50`, `HiC_eig250`,
`HiC_insul50` are in the CSV but NOT used.

## Pre-launch validation (this session)

1. `smoke_check.py --data_csv data/H1_genomic_hic.csv --batch_size 128 --device cpu`
   → **overall_pass=True** (`runs/20261222-002431-real-hic-h1-sanity-1epoch/smoke_check_real_hic_nockpt.json`):
   * 5-tuple batch shapes `[(128,32,10),(128,17,16),(128,32,2),(128,17,2),(128,32,9)]`, all float32;
   * chrom-boundary windows OK (train 46,584 = Σ max(0, L−32) over 20 train chroms; val 3,310; test 2,172);
   * `scaler_x` fit on train chroms only; `HiC` scaler mean −0.003965, scale 0.997183
     (raw train mean −0.00397, sd 0.99718) → scaled `HiC` train mean 0.000000 / std 1.000000,
     val chr6 mean 0.01524 / std 0.84011, test chr9 mean −0.01939 / std 1.03479; 0 NaN/Inf;
   * teacher tensor is still 9 columns (`SOFFRITTO_TEACHER_COLS`), z-scored with the train-only
     teacher scaler (max abs diff 2.3e-7); teacher chr6 KL 0.0369, Spearman 0.9404;
   * model receives 10 dims (`enc_in=10`), output `(128,1,16)` log-softmax, loss finite.
2. Real-data sanity training run `20261222-002431-real-hic-h1-sanity-1epoch`
   (1 full epoch, batch 128, default mid-size config d_model 128 / e_layers 2 / d_layers 2 /
   d_ff 1024 / seq_len 32, lr 2.5e-4, MPS): 363 steps, 124 ms/step, epoch 45.1 s, total 55.1 s.
   Train KL 0.146 (0.766 → 0.093), **val KL 0.08470** (Spearman 0.9030), **test KL 0.08529**
   (Spearman 0.8845). Finite throughout. Checkpoint reload delta 1.0e-8
   (`smoke_check_real_hic.json` in that run dir). Loss / val KL in the expected sane range
   (val KL 0.085 is slightly better than the HiC=0 placeholder's 0.0923).

## Optuna dry runs

* `runs/_optuna_dryrun/` — 1 trial × 1 epoch (real CSV, MPS, batch 128):
  trial 0 COMPLETE val_kl 0.13086, 37 s, sqlite DB `dryrun.db` created (tables `studies`,
  `trials`, `trial_params`, …), `trials.csv`, `best_config.json`, `optuna.log`,
  `trials/trial_0000/` all written. Re-running the identical command resumed the study
  (`loaded study: 1 existing trials (1 complete)`, `load_if_exists=True`) and added trial 1
  (COMPLETE, same value). Kept as evidence (~37 MB); safe to delete.
* `runs/_optuna_dryrun2/` (deleted after test) — 2 trials × 1 epoch × 250 steps with the
  patched `optuna_search.py` (see below): while trial 1 was still running, `trials.csv`
  showed trial 0 as COMPLETE with value and `best_config.json` already existed.

## Bug found & fixed (commit c6b6478, README 7276868)

1. **`--storage` must be quoted.** The URL contains `Default Project` (a space). The first
   launch attempt (unquoted, literal copy of the instruction) died immediately with
   `optuna_search.py: error: unrecognized arguments: Project/transofritto/runs/optuna_hic_hybrid.db`.
   Relaunched with `--storage "sqlite:////Users/ozgun/ivmeX/Default Project/…/optuna_hic_hybrid.db"`.
   README already had it quoted.
2. **`trials.csv` / `best_config.json` lagged one trial** (pre-existing code): the objective
   wrote them before Optuna marks the trial COMPLETE in storage, so the last finished trial
   showed `RUNNING` with an empty value and `best_config.json` was only written when the *next*
   trial finished. Patched `optuna_search.py` to pass the in-flight trial explicitly
   (`inflight=` override for COMPLETE/PRUNED/FAILED, `extra=` for best-config selection).
   Verified with dry run 2. **The production process (PID 16974) was started before the patch**
   and runs the old code from memory, so until it ends: `trials.csv` shows the just-finished
   trial as `RUNNING` and `best_config.json` appears one trial later (the final rewrite after
   `optimize()` returns is complete/correct, and sqlite is always authoritative). If the study
   is resumed, the patched code is used.
3. **Resume caveat:** `RandomSampler(seed=42)` re-draws the same sequence from the start of a
   fresh process, so restarting within the first `n_startup_trials=8` trials would repeat
   earlier random startup configs. Not an issue for the uninterrupted run; if a restart is
   needed before trial 8 completes, resume with a different `--seed` (e.g. 43). TPE phase
   (after 8 trials) is deterministic given the observed trials.

## Launch (final command, run from `/Users/ozgun/ivmeX/Default Project/transofritto`)

```bash
nohup caffeinate -dimsu /opt/anaconda3/envs/sago/bin/python repo/transofritto/hic_hybrid/optuna_search.py \
  --study_name hic_hybrid \
  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \
  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \
  --cell H1 \
  --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
  --n_trials 30 --epochs 6 --patience 3 --batch_size 128 \
  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \
  --num_workers 0 --device mps --seed 42 \
  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &
```

PID 16974 (python; child `caffeinate` 16975). PGID 16970. `disown`ed; survives the session.

Search space: `seq_len {32,64}` (label_len = seq_len//2), `d_model {128,256}`,
`n_heads {2,4,8}`, `e_layers {1,2,3}`, `d_layers {1,2,3}`, `d_ff {512,1024,2048}`,
`dropout U(0.01,0.2)`, `factor {3,5}`, `lr logU(1e-5,5e-4)`, `weight_decay logU(1e-6,1e-2)`,
`activation {gelu,relu}`, `attn {prob,full}`; pred_len 1, constant LR, grad clip 1.0.
Sampler TPE(seed 42, n_startup_trials 8); MedianPruner(startup 5, warmup 1 epoch).
Fix/incident note: `RandomSampler` is used for the first 8 trials.

## Progress snapshot (2026-12-22 00:36 local, ~8 min after launch)

| trial | state | params (key) | val KL curve | best val KL | test KL (chr9) | time | ms/step | peak RSS / MPS drv |
|---|---|---|---|---|---|---|---|---|
| 0 | COMPLETE | seq64, dm128, h2, e1, d2, dff512, do0.068, f3, lr3.12e-5, wd2.8e-4, relu, full | 0.13086 → 0.09921 → 0.08648 → 0.08109 → 0.07888 → 0.07386 | **0.07386** @ep6 (Spearman 0.9076) | 0.07539 (Sp 0.8869) | 187 s | 78 | 793 MB / 1.26 GB |
| 1 | running | seq32, dm256, h4, e3, d1, dff512, do0.104, f5, lr2.75e-5, wd?, relu, prob | 0.10531 → 0.08362 → … | — | — | 196-210 ms/step (epoch 3 slowed to ~300 by my concurrent dry run) | 2.3 GB drv |

* Trial 0 params identical to dry-run trial 0 (first `RandomSampler(seed=42)` draw) — expected.
* Pace: trial 0 (small config) 187 s = 6 epochs × ~28 s + final eval ~10 s. Trial 1
  (dm256/e3, seq32, prob) ≈ 70-80 s/epoch → ~7-8 min. Worst-case search-space config
  (dm256, e3, d3, dff2048, seq64) was measured at ~644 ms/step → ~230 s/epoch → ~23 min/trial.
  Realistic range per trial: **3–25 min**; rough total for 30 trials **4–7 h** (pruning and
  early stopping cut some short). README's 2.5 h estimate assumed uniform mid-size configs.
* Memory at snapshot: ~7.2 GB available of 16 GB (vm_stat free+inactive+speculative+purgeable,
  `memory_pressure` 65% free); process RSS ~1.1 GB, MPS driver 1.26 GB (trial 0) / 2.3 GB
  (trial 1); worst-case config budget 3.9 GB → ≥3 GB headroom even at worst case.

## Monitoring / control

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
pgrep -af "hic_hybrid/optuna_search.py"                 # alive? PID 16974
tail -f runs/optuna_hic_hybrid.nohup.log                # per-step + per-trial log
grep -E "\[optuna\]" runs/optuna_hic_hybrid.nohup.log | tail    # trial starts/prunes/best
cat runs/optuna_hic_hybrid/optuna.log                   # same [optuna] lines from the script
column -s, -t < runs/optuna_hic_hybrid/trials.csv | cut -c1-200
cat runs/optuna_hic_hybrid/best_config.json             # best config + how_to_use command
/opt/anaconda3/envs/sago/bin/python -c "import optuna; s=optuna.load_study(study_name='hic_hybrid', storage='sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db'); print(len(s.trials), [(t.number,t.state.name,t.value) for t in s.trials])"
```

* **Stop:** `kill 16974` (or `pkill -f "hic_hybrid/optuna_search.py"`); sqlite keeps all
  finished trials; a trial in flight is left RUNNING and is dropped on resume.
* **Resume:** re-run the identical command → `load_if_exists=True` continues
  (existing COMPLETE/PRUNED/FAILED trials + remaining budget up to 30 total trials in the study).
* Cleanup of dry runs: `rm -rf runs/_optuna_dryrun` (optional, evidence only).

## Caveats / next steps

* `best_config.json` / `trials.csv` lag by one trial while the pre-patch process runs (see
  bug 2); trust sqlite or the final files after the study ends.
* Each trial ends with a chr9 test evaluation for logging only; selection uses val KL (chr6).
* After the study: pick `best_config.json`, retrain with `--epochs 15 --patience 3` (batch 128
  or 256 per the mem table), compare against the HiC=0 baseline and the sanity run
  (val KL 0.0847), then run ablations (`HiC` vs no-HiC) with ≥2 seeds.


## Post-run outcome (added after the night runs, 2026-12-22 ~05:30)

* The study **finished cleanly at 02:05:47** — no crash, no resume, no failed trial, 0 Traceback lines in the nohup log.
  Final: 30 trials = 11 COMPLETE + 19 PRUNED (all pruned at epoch 2), elapsed 5873 s (1 h 37 min 53 s).
* Best = **trial 15**, val KL **0.06057** (Sp 0.9199), test chr9 KL 0.06469 (Sp 0.9004), 194 s, 2,920,976 trainable params:
  `seq_len 32, label_len 16, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.027276656148897557, factor 5, lr 5.353079234673615e-05, weight_decay 0.0004399859474086945, activation relu, attn full`.
  Top-5: 15 (0.06057), 8 (0.06183), 6 (0.06196), 23 (0.06207), 12 (0.06250).
* `trials.csv` and `best_config.json` were finalized at 02:05:47 and are consistent with sqlite (the earlier one-trial lag during the run was the
  documented pre-patch bookkeeping only). Process RSS of the long-lived process reached 3.4 GB; system memory stayed ≥58% free.
* The best config was retrained at 15 epochs (patience 3) and used for 36 final runs (12 primary + 24 seed repeats) — see
  `runs/optuna_hic_hybrid/STUDY_SUMMARY.md` and `/Users/ozgun/ivmeX/Default Project/transofritto/runs/NIGHT_SUMMARY.md`.
  Key result: H1 val chr6 KL 0.06027 ± 0.00027 (HiC, 3 seeds) vs 0.06210 ± 0.00064 (no HiC); test chr9 0.06473 ± 0.00035 vs 0.06401 ± 0.00238.
