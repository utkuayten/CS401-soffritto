# NIGHT SUMMARY — overnight HPO + final runs for the Hi-C hybrid (2026-12-22)

Generated 2026-12-22 05:27:44 by the ml-trainer night session, from `runs/night_stats.json` (built from every `runs/final_*/metrics.json`), `runs/optuna_hic_hybrid.db` and the driver logs. All numbers below are read from saved output files, never from memory. Companion: `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

## TL;DR

* **Optuna study `hic_hybrid` finished cleanly at 02:05:47** (no crash, no resume needed): 30 trials = 11 COMPLETE + 19 PRUNED, 0 FAILED, 5873 s (1 h 38 min). Best = **trial 15, val KL 0.06057** (test chr9 0.06469) with `seq_len 32, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.0273, factor 5, lr 5.35e-5, wd 4.4e-4, relu, attn=full`.
* **Phase 2**: 12 primary runs (A–E) + 24 seed-repeat runs = **36 final runs**, all `status=completed`, all rc=0, no NaN/Inf, every run has a `.ivmex/experiments/<run_id>/` record with `run.json`, `notes.md`, `config/`.
* **Key paired ablation, H1 (3 seeds each, identical config/epochs/seed):** val chr6 KL **0.06027 ± 0.00027** with HiC vs **0.06210 ± 0.00064** without HiC (Δ mean -0.00184; HiC better in 3/3 paired seeds); test chr9 KL **0.06473 ± 0.00035** vs **0.06401 ± 0.00238** (Δ mean +0.00071 — the test difference is smaller than the seed spread). → **HiC (hic_eig100) improves val chr6 consistently, but does not improve held-out chr9 test KL beyond seed noise on H1.**
* **Other cells with the H1-tuned config** (3 seeds each, §3.3): Hi-C effects are small and inconsistent. val chr6 improves with HiC in 3/3 seeds for H9 (Δ −0.00117) and mNPC (Δ −0.00340), 2/3 for mESC (Δ −0.00171; flips without one early-stopped no-HiC seed), 1/3 for HCT116 (Δ +0.00203). **test chr9 gets clearly worse with HiC for H9 (0/3 seeds better, Δ +0.01163 = +12.5%) and mNPC (1/3, Δ +0.00396)**, is better for mESC (3/3, Δ −0.00400) and flat for HCT116 (2/3, Δ −0.00024). The hybrid is 1.3–2.3× the frozen teacher's KL on these cells → the H1 hyperparameters do not transfer well; a per-cell HPO is needed before judging Hi-C there.
* **H1 alt channels** (seed-averaged, §3.4): `HiC_eig250` val 0.05986 / test 0.06564 (n=3); `HiC_locoe50` val 0.06124 / test 0.06549 (n=3); primary `hic_eig100` val 0.06027 / test 0.06473; 9-feature val 0.06210 / test 0.06401.
* **vs frozen H1 teacher** (full-chromosome forward, chr9 KL 0.0388): the hybrid's test KL is 1.67× the teacher (different protocols — see §4 caveats). vs the 1-epoch real-HiC sanity (val 0.08470 / test 0.08529) and the HiC=0 placeholder (val 0.09235 / test 0.09013), the final H1 runs are better on both splits.

## 1. Timeline (local time, 2026-12-22)

| time | event |
|---|---|
| 00:27:54 | Optuna study `hic_hybrid` launched (PID 16974; pre-patch code, sqlite authoritative), 30 trials × 6 epochs, batch 128, seed 42 |
| 00:38–02:06 | supervisor checks every 5 min → `runs/night_supervisor.log`; **no crash, no resume, no failed trial, 0 Tracebacks** |
| 02:05:47 | study finished: 11 COMPLETE, 19 PRUNED (all at epoch 2), 5873 s; best trial 15 val KL 0.06057 → `best_config.json`, `trials.csv` finalized |
| 02:16 | first Phase-2 driver attempt failed in argparse (unquoted path with space in the driver; fixed: bash arrays), then bash-3.2 `set -u` empty-array bug (fixed); no run started/affected |
| 02:17:08 | Phase-2 driver started (A–E, 12 runs, seed 42) → finished 03:17:13, all rc=0 |
| 03:17:21 | stage-2 seed repeats (seeds 43, 44 for H1 pair; seed 43 for other cells + alt channels; 14 runs) → finished 04:34:34, all rc=0 |
| 04:35:21 | stage-3 seed 44 for other cells + alt channels (10 runs) |
| 05:26:46 | stage-3 driver done → all 36 final runs complete (rc=0, 0 failures); summaries + records finalized |

Supervisor log: `runs/night_supervisor.log` — 22 checks at ~5-min cadence from 2026-12-22 00:38:16 to 2026-12-22 02:14:48 (18 with the process alive, the rest after its clean exit); 0 error/traceback lines in the nohup log. Process RSS of the long-lived study process grew to 3395 MB over 30 trials (MPS/Python allocator retention; the OS reclaimed it at exit), system memory free never dropped below 58% (memory_pressure). No OOM, no resume, no manual intervention.

## 2. What was run

Model: `HiCHybrid` — Informer encoder (`enc_in=10`: 9 Soffritto features + HiC; or `enc_in=9` for the no-HiC ablation), Informer decoder `dec_in=16`, `c_out=16`, `decoding_mode=lstm-teacher`: the frozen per-cell Soffritto BiLSTM teacher (9 standardized features → 16 log-probs) feeds its last `label_len` steps as decoder history; loss = KLDivLoss(batchmean); `teacher_scaling=standard` (train-chrom StandardScaler); `lr_schedule=constant`; AdamW; grad clip 1.0.

Best-config (Optuna trial 15) used for **every** final run: `seq_len 32, label_len 16, pred_len 1, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.027276656148897557, factor 5, activation relu, attn full (deterministic), lr 5.353079234673615e-05, weight_decay 0.0004399859474086945`; `epochs 15, patience 3, batch_size 128, num_workers 0, device mps`; seeds 42 (primary), 43, 44 (repeats). Trainable params: 2,920,976 (enc_in=10) / 2,920,208 (enc_in=9) + frozen teacher params depending on cell (H1/HCT116 338,448 hidden 64; H9 1,332,240 hidden 128; mESC 87,312 hidden 32; mNPC 23,184 hidden 16; all 4 layers).

Data / splits: train = chroms 1–22 except 6,9 (mouse cells: 1–19 except 6,9), val = chrom 6, test = chrom 9. HiC runs: `transofritto/data/{cell}_genomic_hic.csv` (10th feature `HiC` = `hic_eig100`, 100 kb A/B eigenvector z-scored, masked bins 0.0). no-HiC runs: `repo/transofritto/data/{cell}_genomic.csv` with the 9 named features (`enc_in=9`, verified byte-identical values to the augmented CSV's base columns for H1). Alt-channel H1 runs: `data/tmp/H1_genomic_hic_alt_{eig250,locoe50}.csv` (copy of the H1 augmented CSV with `HiC` := `HiC_eig250` or `HiC_locoe50`; provenance `data/tmp/H1_genomic_hic_alt_provenance.json`).

Driver: `nohup caffeinate -dimsu bash scripts/run_night_final.sh <tsv>` (stage 1) and `scripts/run_night_final_seeds.sh <tsv>` (stages 2–3); per-run command in `runs/<run_id>.command.txt` (and `.ivmex/experiments/<run_id>/config/command.txt`), per-run log in `runs/<run_id>.log`, driver log in `runs/night_final_runs.log`. Wall times: primary runs 155–478 s (early stopping at epoch 6–15), seed runs 154–450 s.

## 3. Results (all from saved metrics.json)

### 3.1 Primary runs (seed 42): the requested table

| run_id | cell | inputs | config source | epochs run (best) | val KL chr6 | val Sp | test KL chr9 | test Sp | wall s | params (trainable) | metrics path |
|---|---|---|---|---|---|---|---|---|---|---|---|
| final_h1_hic_best | H1 | 10 (9+HiC) | Optuna trial 15 | 8 (5) | 0.06057 | 0.9199 | 0.06469 | 0.9004 | 255 | | `runs/final_h1_hic_best/metrics.json` |
| final_h1_hic_eig250 | H1 | 10 (9+HiC_eig250) | trial 15, HiC:=HiC_eig250 | 8 (5) | 0.05980 | 0.9207 | 0.06452 | 0.9006 | 258 | | `runs/final_h1_hic_eig250/metrics.json` |
| final_h1_hic_locoe50 | H1 | 10 (9+HiC_locoe50) | trial 15, HiC:=HiC_locoe50 | 8 (5) | 0.06152 | 0.9183 | 0.06592 | 0.8995 | 259 | | `runs/final_h1_hic_locoe50/metrics.json` |
| final_h1_nohic_best | H1 | 9 (no HiC) | Optuna trial 15 | 15 (15) | 0.06166 | 0.9194 | 0.06233 | 0.9033 | 478 | | `runs/final_h1_nohic_best/metrics.json` |
| final_H9_hic_best | H9 | 10 (9+HiC) | Optuna trial 15 | 13 (10) | 0.07102 | 0.9256 | 0.10740 | 0.8959 | 449 | | `runs/final_H9_hic_best/metrics.json` |
| final_H9_nohic_best | H9 | 9 (no HiC) | Optuna trial 15 | 13 (10) | 0.07307 | 0.9253 | 0.09297 | 0.9035 | 448 | | `runs/final_H9_nohic_best/metrics.json` |
| final_HCT116_hic_best | HCT116 | 10 (9+HiC) | Optuna trial 15 | 8 (5) | 0.10849 | 0.9107 | 0.06331 | 0.9068 | 258 | | `runs/final_HCT116_hic_best/metrics.json` |
| final_HCT116_nohic_best | HCT116 | 9 (no HiC) | Optuna trial 15 | 8 (5) | 0.10305 | 0.9113 | 0.06420 | 0.9060 | 258 | | `runs/final_HCT116_nohic_best/metrics.json` |
| final_mESC_hic_best | mESC | 10 (9+HiC) | Optuna trial 15 | 9 (6) | 0.10099 | 0.8925 | 0.08796 | 0.9089 | 229 | | `runs/final_mESC_hic_best/metrics.json` |
| final_mESC_nohic_best | mESC | 9 (no HiC) | Optuna trial 15 | 13 (10) | 0.09561 | 0.8993 | 0.09012 | 0.9111 | 330 | | `runs/final_mESC_nohic_best/metrics.json` |
| final_mNPC_hic_best | mNPC | 10 (9+HiC) | Optuna trial 15 | 6 (3) | 0.07804 | 0.9093 | 0.08237 | 0.9092 | 155 | | `runs/final_mNPC_hic_best/metrics.json` |
| final_mNPC_nohic_best | mNPC | 9 (no HiC) | Optuna trial 15 | 9 (6) | 0.07862 | 0.9081 | 0.07317 | 0.9159 | 228 | | `runs/final_mNPC_nohic_best/metrics.json` |

* `final_h1_hic_best` reproduces Optuna trial 15 exactly (same seed/config/data → identical first 6 epochs and identical val KL 0.06057 / test KL 0.06469); the 15-epoch budget with `patience 3` stopped it at epoch 8 — no further val improvement after epoch 5.
* Checkpoints: `runs/<run_id>/best_model.pth` (best val KL), `last_model.pth`; other artifacts `config.json`, `data_meta.json`, `scaler_stats.json`, `test_predictions.npz`, `train.log`, `run.json`, `metrics.json`. `val_reload_check_abs_delta` = 0.0 for these runs.

### 3.2 Multi-seed group summary (mean ± sample sd across seeds)

| cell | mode | n seeds | seeds | val KL (chr6) | val Sp | test KL (chr9) | test Sp |
|---|---|---|---|---|---|---|---|
| H1 | hic | 3 | [42, 43, 44] | 0.06027 ± 0.00027 | 0.92077 ± 0.00072 | 0.06473 ± 0.00035 | 0.90028 ± 0.00069 |
| H1 | nohic | 3 | [42, 43, 44] | 0.06210 ± 0.00064 | 0.92015 ± 0.00148 | 0.06401 ± 0.00238 | 0.90196 ± 0.00152 |
| H9 | hic | 3 | [42, 43, 44] | 0.07130 ± 0.00171 | 0.92462 ± 0.00116 | 0.10453 ± 0.00273 | 0.89556 ± 0.00032 |
| H9 | nohic | 3 | [42, 43, 44] | 0.07247 ± 0.00131 | 0.92492 ± 0.00075 | 0.09290 ± 0.00006 | 0.90232 ± 0.00100 |
| HCT116 | hic | 3 | [42, 43, 44] | 0.10533 ± 0.00541 | 0.91245 ± 0.00157 | 0.06312 ± 0.00027 | 0.90714 ± 0.00029 |
| HCT116 | nohic | 3 | [42, 43, 44] | 0.10330 ± 0.00096 | 0.91211 ± 0.00071 | 0.06337 ± 0.00095 | 0.90720 ± 0.00100 |
| mESC | hic | 3 | [42, 43, 44] | 0.09885 ± 0.00193 | 0.89540 ± 0.00258 | 0.08709 ± 0.00088 | 0.91069 ± 0.00158 |
| mESC | nohic | 3 | [42, 43, 44] | 0.10056 ± 0.00665 | 0.89453 ± 0.00894 | 0.09108 ± 0.00354 | 0.91028 ± 0.00305 |
| mNPC | hic | 3 | [42, 43, 44] | 0.07828 ± 0.00041 | 0.90915 ± 0.00196 | 0.08136 ± 0.00088 | 0.90894 ± 0.00055 |
| mNPC | nohic | 3 | [42, 43, 44] | 0.08168 ± 0.00322 | 0.90548 ± 0.00231 | 0.07740 ± 0.00398 | 0.91007 ± 0.00506 |

* Seeds per group: H1/hic: 3 [42, 43, 44], H1/nohic: 3 [42, 43, 44], H9/hic: 3 [42, 43, 44], H9/nohic: 3 [42, 43, 44], HCT116/hic: 3 [42, 43, 44], HCT116/nohic: 3 [42, 43, 44], mESC/hic: 3 [42, 43, 44], mESC/nohic: 3 [42, 43, 44], mNPC/hic: 3 [42, 43, 44], mNPC/nohic: 3 [42, 43, 44].

### 3.3 HiC vs no-HiC paired ablation (Δ = hic − nohic; negative = HiC better)

| cell | paired seeds | val Δ per seed | val Δ mean | test Δ per seed | test Δ mean | verdict |
|---|---|---|---|---|---|---|
| H1 | [42, 43, 44] | [-0.00108, -0.00175, -0.00268] | -0.00184 | [0.00236, -0.00164, 0.00142] | +0.00071 | val: HiC better 3/3 seeds; test: HiC better 1/3 seeds; mean val Δ -0.00184 (-2.96%), mean test Δ +0.00071 (+1.11%) |
| H9 | [42, 43, 44] | [-0.00205, -0.00024, -0.00121] | -0.00117 | [0.01443, 0.00909, 0.01137] | +0.01163 | val: HiC better 3/3 seeds; test: HiC better 0/3 seeds; mean val Δ -0.00117 (-1.61%), mean test Δ +0.01163 (+12.52%) |
| HCT116 | [42, 43, 44] | [0.00544, -0.00341, 0.00405] | +0.00203 | [-0.00089, -0.00032, 0.00047] | -0.00024 | val: HiC better 1/3 seeds; test: HiC better 2/3 seeds; mean val Δ +0.00203 (+1.96%), mean test Δ -0.00024 (-0.39%) |
| mESC | [42, 43, 44] | [0.00538, -0.00071, -0.00979] | -0.00171 | [-0.00216, -0.00102, -0.00882] | -0.00400 | val: HiC better 2/3 seeds; test: HiC better 3/3 seeds; mean val Δ -0.00171 (-1.70%), mean test Δ -0.00400 (-4.39%) |
| mNPC | [42, 43, 44] | [-0.00058, -0.00335, -0.00628] | -0.00340 | [0.0092, 0.00304, -0.00034] | +0.00396 | val: HiC better 3/3 seeds; test: HiC better 1/3 seeds; mean val Δ -0.00340 (-4.17%), mean test Δ +0.00396 (+5.12%) |

Reading: **H1** is the only cell where Hi-C consistently improves val chr6 (3/3 paired seeds, mean Δ −0.00184 = −2.96%); on test chr9 the H1 Δ is tiny (+0.00071) and changes sign across seeds (1/3 seeds better) → no held-out benefit beyond noise. H9: val better 3/3 (Δ −0.00117) but test worse 3/3 (Δ +0.01163, +12.5%). mNPC: val better 3/3 (Δ −0.00340, −4.2%) but test better only 1/3 (Δ +0.00396). mESC: val 2/3 better and test 3/3 better (Δ test per seed [-0.00216, -0.00102, -0.00882], mean −0.00400), but the no-HiC seed-44 run early-stopped at a poor epoch (val 0.10812) and drives most of it; on seeds 42+43 the val direction reverses. HCT116: mixed / no effect (val 1/3 better, Δ +0.00203; test 2/3 better, Δ −0.00024). Within-cell seed spread is small for val on H1 (sd 0.00027–0.00064) and larger for test (up to 0.00238).

### 3.4 H1 alternative Hi-C channels (10th feature replaced, same config)

| channel | runs | val KL (chr6) mean ± sd | test KL (chr9) mean ± sd | individual (seed: val/test) |
|---|---|---|---|---|
| HiC_eig250 | 3 | 0.05986 ± 0.00050 | 0.06564 ± 0.00109 | s42: 0.05980/0.06452; s43: 0.06040/0.06670; s44: 0.05939/0.06569 |
| HiC_locoe50 | 3 | 0.06124 ± 0.00025 | 0.06549 ± 0.00120 | s42: 0.06152/0.06592; s43: 0.06111/0.06642; s44: 0.06108/0.06413 |
| HiC (eig100, primary) | 3 | 0.06027 ± 0.00027 | 0.06473 ± 0.00035 | s42: 0.06057/0.06469; s43: 0.06007/0.06510; s44: 0.06015/0.06439 |
| none (9 features) | 3 | 0.06210 ± 0.00064 | 0.06401 ± 0.00238 | s42: 0.06166/0.06233; s43: 0.06182/0.06674; s44: 0.06284/0.06297 |

All three Hi-C variants beat the 9-feature model on mean val chr6 (eig250 < eig100 < locoe50 < none). On test chr9 the 9-feature model has the lowest mean (by 0.0007 vs eig100) but a ~7× larger seed sd (0.00238 vs 0.00035); eig100 is the most stable on test. eig250 is better than eig100 on val in 2/3 seeds (Δ mean −0.00041) and worse on test in 2/3 (Δ mean +0.00091). `HiC_locoe50` is the weakest on val (r = −0.31 with eig100). 3 seeds each — indicative only.

### 3.5 Hybrid vs frozen teacher reference (same train-chrom scaling; full-chromosome teacher forward)

| cell | teacher chr6 KL | teacher chr9 KL | hybrid val s42 (hic) | hybrid test s42 (hic) | val ratio | test ratio | hybrid val 3-seed (hic) | hybrid test 3-seed (hic) |
|---|---|---|---|---|---|---|---|---|
| H1 | 0.03687 | 0.03883 | 0.06057 | 0.06469 | 1.64× | 1.67× | 0.06027 ± 0.00027 | 0.06473 ± 0.00035 |
| H9 | 0.04379 | 0.06082 | 0.07102 | 0.10740 | 1.62× | 1.77× | 0.07130 ± 0.00171 | 0.10453 ± 0.00273 |
| HCT116 | 0.06374 | 0.05044 | 0.10849 | 0.06331 | 1.70× | 1.26× | 0.10533 ± 0.00541 | 0.06312 ± 0.00027 |
| mESC | 0.04706 | 0.03875 | 0.10099 | 0.08796 | 2.15× | 2.27× | 0.09885 ± 0.00193 | 0.08709 ± 0.00088 |
| mNPC | 0.05116 | 0.05115 | 0.07804 | 0.08237 | 1.53× | 1.61× | 0.07828 ± 0.00041 | 0.08136 ± 0.00088 |

Teacher reference computed in this session (`scripts/teacher_ref_kl.py` → `runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json`): own-cell intra teacher, standardized 9-col input (train-chrom z-score), **one forward pass over the whole chromosome** (no windows, no seq_len=32 truncation), KL computed with the same `compute_metrics_from_logp` as the hybrid. chr9 columns reproduce the README validation table (H1 0.0388, H9 0.0608, HCT116 0.0504, mESC 0.0388, mNPC 0.0511).

## 4. Comparison with earlier / published numbers (protocols DIFFER — read the caveats)

| reference | value | protocol | comparable? |
|---|---|---|---|
| frozen H1 teacher (this session + README) | chr9 KL 0.0388 (Sp 0.9308); chr6 KL 0.0369 | full-chromosome forward of the 9-feature BiLSTM teacher on standardized inputs; same KL metric; teacher is a different architecture (no Hi-C, no windowing, bidirectional LSTM over the entire chrom) | different protocol → not like-for-like. Hybrid/test chr9 0.06469 is 1.67× the teacher's own error; the hybrid also predicts the 16-bin distribution from a 32-bin window of 10 features + teacher history |
| real-HiC 1-epoch sanity (`20261222-002431-real-hic-h1-sanity-1epoch`) | val KL 0.08470 (Sp 0.9030) / test KL 0.08529 (Sp 0.8845) | same hybrid/data/protocol, default mid-size config (d_model 128, e 2 / d 2, d_ff 1024, seq 32, lr 2.5e-4, seed 42), 1 epoch of 363 steps (batch 128) | **same protocol** (same windows, val chr6, test chr9). Final best H1 run improves val by +0.02413 and test by +0.02060 |
| HiC=0 placeholder 1-epoch smoke (`20261221-235951-smoke-h1-hic0-1epoch`) | val KL 0.09235 / test KL 0.09013 | same hybrid, placeholder CSV with `HiC = 0.0` (zero-variance column), mid-size config, batch 256, 1 epoch | same metric/splits but zero Hi-C column: shows the pipeline works; the final H1 runs are better on both val and test. Not a Hi-C ablation (column was constant) |
| `transofritto_v2` H1_val_9 (`repo/transofritto_v2/results/H1_val_9/metrics.txt`) | KL 0.051448, Sp 0.9234 | cost-aware Informer v2 (no LSTM teacher history), 9 features, evaluated on **val chr9** (their val split is the chromosome we call test), different preprocessing/scaling/model/training budget | **not comparable**: different model, features, split naming and (likely) scaling; quoted only as the published reference point |
| pre-ledger cs402 per-cell results (from `.ivmex/progress.md`) | H1 0.018090, H9 0.017425, HCT116 0.017991, mESC 0.024083, mNPC 0.014369 | "val6/test9" runs from the old CS402 code (protocol unknown; KL definition/preprocessing likely differ — e.g. possibly per-bin/per-sample averaging, teacher-forced shortcut) | **not comparable**; the ledger itself flags the teacher-forced numbers as shortcut-driven. Per-cell teacher-forced numbers are not present in any file I could read in the workspace (only the cs402 ledger row exists); not verified, not compared |

**Bottom line on comparisons:** within this session everything is directly comparable (same windows, same scaling, same KL definition); the frozen-teacher reference uses the same KL function but a different input protocol (full chromosome vs 32-bin windows); the transofritto_v2 / cs402 numbers are from different pipelines and must not be placed in the same ranking without re-running that protocol.

## 5. Caveats

* **HPO selection → test estimate.** The Optuna study ranked configs on **val chr6 KL at a 6-epoch budget** with 19/30 trials pruned at epoch 2 (median pruner after 5 startup trials). The chosen config was then retrained at 15 epochs and reported on test chr9. The val number is optimistically biased (selection on val); the test number is a cleaner estimate for the H1 HiC model, but it belongs to a checkpoint selected by val KL (`best_model.pth` = lowest val KL epoch), so both are reported.
* **Early stopping budgets differ between runs** (patience 3 on val KL): the H1 HiC runs stopped at epochs 8–10, the H1 no-HiC runs ran 12–15 epochs (s42 used all 15, still slightly improving: 0.06166@15 vs 0.06204@13). Other cells: epochs run 6–15. All runs used the same rule, so the comparison is protocol-fair, but the 9-feature model may be slightly under-trained at 15 epochs, and a single unlucky early-stop epoch can inflate a no-HiC group mean (mESC s44: val 0.10812, stopped at epoch 5).
* **Single HPO seed.** The search ran once (seed 42); only the final config was repeated (seeds 42/43/44). Top-5 trial ordering (0.06057–0.06250) is within noise; trial 8 (0.06183) or 6 (0.06196) might be as good at 15 epochs. Not tested.
* **Other cells use the H1 config** (no per-cell tuning): their teachers differ in size (H9 hidden 128, HCT116 64, mESC 32, mNPC 16) and the hybrid is 1.3–2.3× the teacher's KL there; the HiC ablation on other cells is therefore confounded by a suboptimal config — conclusions for H9/HCT116/mESC/mNPC are weaker than for H1.
* **H9 chr21**: `hic_eig100` on chr21 is unreliable (r = 0.055 vs 2-stage, per the data-scientist report). It was kept as computed. chr21 is in the training set, so H9's Hi-C runs include that noisy column on chr21.
* **Normalization differs by source**: H9 and HCT116 Hi-C are KR-normalized (GEO .hic); H1, mESC, mNPC are ICE-balanced 4DN mcool (`weight`). Not re-normalized — cross-cell Hi-C comparisons are indicative only.
* **Mouse cells** have only chromosomes 1–19 → train chroms = 1–5, 7–8, 10–19; val 6 / test 9 as for human cells.
* **Teacher protocol gap**: hybrid val/test KL is computed window-by-window (seq_len 32, pred_len 1, batchmean over the last step) with the teacher's standardized inputs; the teacher reference is a single full-chromosome forward. They share the KL metric and targets but not the inputs.
* **MPS/float32**, single device, `num_workers 0`, batch 128; timings are M3 16 GB; peak RSS 789–987 MB, MPS driver 1.18–1.38 GB per run.
* `final_*` run ids are fixed names requested by the Lead (not timestamped); each has a `.ivmex/experiments/final_*/run.json` with full hyperparameters, environment, data sha256 and metrics.
* The study process (started before the `c6b6478` bookkeeping patch) showed the last finished trial as `RUNNING` in `trials.csv` during the run; final `trials.csv` / `best_config.json` (02:05:47) are correct, and resume uses the patched code.

## 6. Files

* Study: `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`, `runs/optuna_hic_hybrid/{trials.csv,best_config.json,optuna.log}`, `runs/optuna_hic_hybrid/trials/trial_XXXX/`, `runs/optuna_hic_hybrid.db`, `runs/optuna_hic_hybrid.nohup.log`, `.ivmex/experiments/20261222-003208-optuna-h1-hic-hybrid/{run.json,notes.md,config/}`
* Final runs: `runs/final_*/{best_model.pth,last_model.pth,metrics.json,config.json,data_meta.json,scaler_stats.json,test_predictions.npz,train.log,run.json}`; `runs/final_*.log`, `runs/final_*.command.txt`; records `.ivmex/experiments/final_*/{run.json,notes.md,config/resolved_config.json,config/command.txt}`
* Tables / stats: `runs/night_final_table.md`, `runs/night_stats_tables.md`, `runs/night_stats.json`, `runs/night_final_runs.log`, `runs/night_supervisor.log`, `runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json`
* Scripts (project, not in the repo clone): `scripts/night_check.py`, `scripts/make_alt_hic_csv.py`, `scripts/run_night_final.sh`, `scripts/run_night_final_seeds.sh`, `scripts/night_final_runs.tsv`, `scripts/night_final_runs_seeds.tsv`, `scripts/night_final_runs_seeds44.tsv`, `scripts/make_study_summary.py`, `scripts/make_night_summary.py`, `scripts/night_stats.py`, `scripts/finalize_records.py`, `scripts/teacher_ref_kl.py`, `scripts/make_night_summary_md.py`
* Repo clone (`branch hic-integration`, not pushed): commits `c6b6478` (optuna_search bookkeeping) and `7276868` (README) from the earlier part of the night; **no repo code patch was needed for the 9-feature ablation** (`--selected_cols` already drives `enc_in`; verified on the real runs).

## 7. What remains / recommendations

1. **Decide the Hi-C verdict for H1**: val chr6 improves consistently (3/3 seeds, −3.0%) but test chr9 does not improve beyond noise (Δ +0.0007, 1/3 seeds better). Before claiming a Hi-C benefit, run ≥5 seeds and/or repeat on the other cells after per-cell HPO (where the H1 config is clearly suboptimal).
2. **Per-cell HPO** (especially HCT116 and mESC, where the hybrid is ~1.7–2.3× the teacher KL) before any claim about Hi-C on other cells.
3. **Alternative channel**: `HiC_eig250` is better than `hic_eig100` on H1 val in 2/3 seeds (mean 0.05986 vs 0.06027) but not on test (0.06564 vs 0.06473); it is not a clear improvement — the primary-channel decision can stay, but eig250 is a reasonable fallback for the H9 chr21 issue.
4. **Longer budget / schedule**: 15 epochs with constant LR and patience 3 leaves H1 no-HiC still improving at 15; test 30 epochs and/or `--lr_schedule warmup_cosine`.
5. **Top-5 configs at 15 epochs** (trials 8, 6, 23, 12) not retrained — HPO ranking noise.
6. **Protocol alignment with cs402/transofritto_v2** before putting numbers side by side (same split naming, KL definition, scaling).

