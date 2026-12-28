> **Note (2026-12-24): superseded by `MULTISEED_REPORT.md`.** Seeds 43/44 were added for 22 conditions (all except the 9f teacher_history conditions, which stay seed-42 only); 3-seed tables and verdicts are in `MULTISEED_REPORT.md` / `SUMMARY.md`. This file is kept as the seed-42 snapshot.

# H1 seed-42 suite — results report (multiarch_hic)

Generated 2026-12-23 21:17:30 from saved `metrics.json` / `summary.json` / `_tune_autoformer/trials_summary.json` (no numbers from memory).

**Scope:** 14 conditions, **seed 42 only** (n = 1 per condition; no seed variance yet): Soffritto 9f/10f (plain) + Autoformer, iTransformer, PatchTST × {9f, 10f} × {plain, teacher_history}. `HiC` = `HiC` (eig100) as 10th input. Honest protocol: train chr1–22\{6,9}, train-only scalers, select/early-stop on val chr6, test chr9 once with the best-val checkpoint.

**Setup:** code `multiarch_hic` @ commit `7f4796f` (branch `hic-integration`; non-Autoformer runs at commit `614fd41`); batch 128 (windowed) / chunk 32 (Soffritto); sequential on M3 MPS under `caffeinate -dimsu`; budgets Soffritto 200/patience 30, Autoformer 150/25, iTransformer 150/25, PatchTST 100/20 (within-arch identical across conditions). **Autoformer was re-run with a validation-only tuned config** (see §0 and `_tune_autoformer/TRIALS.md`); the 4 failed-default Autoformer runs are archived under `_superseded_autoformer_default/` (run dirs, `.ivmex` records and pre-tuned summary snapshots) and excluded from the summary. All 14 current runs completed (rc=0, records in `.ivmex/experiments/mh_*`).

## 0. Autoformer validation-only tuning (val chr6 only; test chr9 never built/evaluated)

Trials ran with `tune_autoformer.py` (plain mode, batch 128, constant LR, seed 42, `test_chroms=[]`), 55-epoch cap / patience 10. Trial logs: `_tune_autoformer/<trial_id>/metrics_val_only.json`, `_tune_autoformer/TRIALS.md`. Base geometry unchanged: seq_len 32, label_len 16, pred_len 1, n_heads 8, e_layers 2, d_layers 1, embed timeF, freq w, gelu, wd 5.5548e-3 unless shown.

| trial_id | nf | d_model | d_ff | moving_avg | factor | dropout | embed_type | lr | best val chr6 KL | best ep | epochs run | max train KL | diverged | min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c01_t04_d128_ff1024_ma25_f1_do05_lr2e4_9f | 9 | 128 | 1024 | 25 | 1 | 0.05 | 1 | 2.00e-04 | **0.25456** | 10 | 20/55 | 0.361 | False | 9.3 |
| c02_v02config_embed0_lr1e4_9f | 9 | 128 | 1024 | 25 | 1 | 0.05 | 0 | 1.00e-04 | **0.30702** | 6 | 16/55 | 0.457 | False | 7.4 |
| v02_d128_ff1024_ma25_f1_do05_lr1e4_embed0 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 0 | 1.00e-04 | **0.16184** | 54 | 55/55 | 0.446 | False | 26.2 |
| t04_d128_ff1024_ma25_f1_do05_lr2e4 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 1 | 2.00e-04 | **0.17142** | 25 | 35/55 | 0.337 | False | 16.5 |
| d03_d64_ff1024_ma25_f5_do00_lr4p89e4_embed1 | 10 | 64 | 1024 | 25 | 5 | 0.0 | 1 | 4.89e-04 | **0.17810** | 4 | 14/55 | 0.282 | False | 5.2 |
| v01_d128_ff1024_ma25_f1_do05_lr2e4_embed0 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 0 | 2.00e-04 | **0.18010** | 27 | 37/55 | 0.380 | False | 17.3 |
| u02_d128_ff1024_ma25_f1_do05_lr4e4 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 1 | 4.00e-04 | **0.18023** | 6 | 16/55 | 0.309 | False | 7.5 |
| t08_d128_ff2048_ma25_f1_do05_lr1e4 | 10 | 128 | 2048 | 25 | 1 | 0.05 | 1 | 1.00e-04 | **0.21073** | 11 | 21/55 | 0.352 | False | 12.1 |
| t03_d64_ff1024_ma25_f1_do05_lr1e4 | 10 | 64 | 1024 | 25 | 1 | 0.05 | 1 | 1.00e-04 | **0.21455** | 15 | 25/55 | 0.473 | False | 8.5 |
| u03_d128_ff1024_ma25_f1_do00_lr2e4 | 10 | 128 | 1024 | 25 | 1 | 0.0 | 1 | 2.00e-04 | **0.21544** | 5 | 15/55 | 0.322 | False | 6.5 |
| u04_d128_ff1024_ma25_f5_do05_lr2e4 | 10 | 128 | 1024 | 25 | 5 | 0.05 | 1 | 2.00e-04 | **0.24409** | 1 | 11/55 | 0.319 | False | 7.6 |
| t06_d128_ff1024_ma25_f5_do05_lr1e4 | 10 | 128 | 1024 | 25 | 5 | 0.05 | 1 | 1.00e-04 | **0.26492** | 2 | 12/55 | 0.380 | False | 8.3 |
| u05_d64_ff1024_ma25_f1_do05_lr2e4 | 10 | 64 | 1024 | 25 | 1 | 0.05 | 1 | 2.00e-04 | **0.29736** | 7 | 17/55 | 0.387 | False | 5.7 |
| t07_d128_ff1024_ma25_f1_do10_lr1e4 | 10 | 128 | 1024 | 25 | 1 | 0.1 | 1 | 1.00e-04 | **0.30894** | 3 | 13/55 | 0.422 | False | 6.2 |
| t01_d128_ff1024_ma25_f1_do05_lr1e4 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 1 | 1.00e-04 | **0.37034** | 3 | 13/55 | 0.398 | False | 6.1 |
| u06_d128_ff2048_ma25_f1_do05_lr2e4 | 10 | 128 | 2048 | 25 | 1 | 0.05 | 1 | 2.00e-04 | **0.37376** | 1 | 11/55 | 0.340 | False | 6.3 |
| u01_d128_ff1024_ma25_f1_do05_lr3e4 | 10 | 128 | 1024 | 25 | 1 | 0.05 | 1 | 3.00e-04 | **0.42796** | 2 | 12/55 | 0.319 | False | 5.5 |
| t02_d128_ff1024_ma25_f1_do00_lr1e4 | 10 | 128 | 1024 | 25 | 1 | 0.0 | 1 | 1.00e-04 | **0.46595** | 8 | 18/55 | 0.368 | False | 7.6 |
| t05_d128_ff1024_ma5_f1_do05_lr1e4 | 10 | 128 | 1024 | 5 | 1 | 0.05 | 1 | 1.00e-04 | **0.53394** | 1 | 11/55 | 47.647 | False | 4.9 |

(19 trials. `_diag/diag_autoformer_9f_plain_dropout0_s42` (9f plain, d64/f5/do0/lr 4.894e-4, 25 epochs) gave val 0.16421@8 — the same config family as d03 and the 9f confirmation.)

**Chosen config (d03 family): repo parser defaults with ONE change — dropout 0.0** (was 0.2474, tuned for PatchTST): d_model 64, n_heads 8, e_layers 2, d_layers 1, d_ff 1024, moving_avg 25, factor 5, **dropout 0.0**, embed_type 1, embed timeF, freq w, gelu, lr 4.894470598e-4, weight_decay 5.55477304e-3, batch 128, constant LR, epochs 150 / patience 25. Why: best balance across both feature sets and stable — val chr6 0.164 (9f) and 0.178 (10f) plain vs t04 config (d128/f1/lr 2e-4: 10f 0.171 but 9f 0.255), v02 config (embed_type 0/lr 1e-4: 10f 0.162 at the 55-epoch cap but 9f 0.307), and the failed defaults (0.377–0.959). It is also the smallest deviation from the repo defaults (dropout only) and the fastest per epoch (~22 s). No test evaluation was performed during tuning.

## 1. All 14 runs (seed 42, tuned Autoformer)

| run_id | arch | nf | mode | val chr6 KL | val Sp | best ep | epochs run | cap binding | test chr9 KL | test Sp | test MAE | runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | soffritto | 9 | plain | 0.03821 | 0.9393 | 17 | 47 / 200 | False | 0.04230 | 0.9290 | 0.00997 | 1255 s (20.9 min) |
| mh_soffritto_10f_plain_s42 | soffritto | 10 | plain | 0.03936 | 0.9389 | 17 | 47 / 200 | False | 0.04270 | 0.9288 | 0.01010 | 1286 s (21.4 min) |
| mh_autoformer_9f_plain_s42 | autoformer | 9 | plain | 0.16421 | 0.8218 | 8 | 33 / 150 | False | 0.16838 | 0.7985 | 0.02280 | 691 s (11.5 min) |
| mh_autoformer_9f_teacher_s42 | autoformer | 9 | teacher_history | 0.15666 | 0.8303 | 3 | 28 / 150 | False | 0.16762 | 0.7990 | 0.02275 | 650 s (10.8 min) |
| mh_autoformer_10f_plain_s42 | autoformer | 10 | plain | 0.17810 | 0.7973 | 4 | 29 / 150 | False | 0.18063 | 0.7736 | 0.02406 | 609 s (10.1 min) |
| mh_autoformer_10f_teacher_s42 | autoformer | 10 | teacher_history | 0.13134 | 0.8496 | 13 | 38 / 150 | False | 0.13837 | 0.8388 | 0.02061 | 867 s (14.5 min) |
| mh_itransformer_9f_plain_s42 | itransformer | 9 | plain | 0.06625 | 0.9112 | 26 | 51 / 150 | False | 0.08205 | 0.8835 | 0.01462 | 980 s (16.3 min) |
| mh_itransformer_9f_teacher_s42 | itransformer | 9 | teacher_history | 0.06225 | 0.9209 | 29 | 54 / 150 | False | 0.06504 | 0.9027 | 0.01317 | 1272 s (21.2 min) |
| mh_itransformer_10f_plain_s42 | itransformer | 10 | plain | 0.06877 | 0.9091 | 29 | 54 / 150 | False | 0.08843 | 0.8770 | 0.01530 | 1047 s (17.4 min) |
| mh_itransformer_10f_teacher_s42 | itransformer | 10 | teacher_history | 0.06114 | 0.9230 | 29 | 54 / 150 | False | 0.06595 | 0.9039 | 0.01318 | 1264 s (21.1 min) |
| mh_patchtst_9f_plain_s42 | patchtst | 9 | plain | 0.08349 | 0.8775 | 15 | 35 / 100 | False | 0.08641 | 0.8514 | 0.01474 | 2143 s (35.7 min) |
| mh_patchtst_9f_teacher_s42 | patchtst | 9 | teacher_history | 0.06002 | 0.9237 | 41 | 61 / 100 | False | 0.06391 | 0.9037 | 0.01295 | 4067 s (67.8 min) |
| mh_patchtst_10f_plain_s42 | patchtst | 10 | plain | 0.08126 | 0.8812 | 47 | 67 / 100 | False | 0.08421 | 0.8548 | 0.01472 | 4492 s (74.9 min) |
| mh_patchtst_10f_teacher_s42 | patchtst | 10 | teacher_history | 0.05850 | 0.9229 | 16 | 36 / 100 | False | 0.06416 | 0.9012 | 0.01303 | 2669 s (44.5 min) |

Soffritto **window-matched** metrics (rows `[seq_len:]` of chr6/chr9 = same target rows as the windowed models):

| run_id | val chr6 KL (wm) | val Sp (wm) | test chr9 KL (wm) | test Sp (wm) |
|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | 0.03809 | 0.9394 | 0.04238 | 0.9288 |
| mh_soffritto_10f_plain_s42 | 0.03916 | 0.9391 | 0.04270 | 0.9287 |

## 2. Paired Δ (seed 42)

### 2.1 Δ 10f(+HiC) − 9f (negative = 10f better)

| arch | mode | val Δ | val better | test Δ | test better |
|---|---|---|---|---|---|
| autoformer | plain | +0.01390 | 0/1 | +0.01225 | 0/1 |
| autoformer | teacher_history | -0.02532 | 1/1 | -0.02924 | 1/1 |
| itransformer | plain | +0.00252 | 0/1 | +0.00637 | 0/1 |
| itransformer | teacher_history | -0.00111 | 1/1 | +0.00092 | 0/1 |
| patchtst | plain | -0.00223 | 1/1 | -0.00220 | 1/1 |
| patchtst | teacher_history | -0.00152 | 1/1 | +0.00025 | 0/1 |
| soffritto | plain | +0.00115 | 0/1 | +0.00040 | 0/1 |

### 2.2 Δ teacher_history − plain (negative = teacher history better)

| arch | nf | val Δ | test Δ |
|---|---|---|---|
| autoformer | 10f | -0.04676 | -0.04226 |
| autoformer | 9f | -0.00754 | -0.00076 |
| itransformer | 10f | -0.00763 | -0.02247 |
| itransformer | 9f | -0.00400 | -0.01701 |
| patchtst | 10f | -0.02276 | -0.02005 |
| patchtst | 9f | -0.02346 | -0.02250 |

## 3. vs frozen H1 Soffritto teacher (full-chromosome forward, 9 cols: chr6 KL 0.03687 / chr9 KL 0.03883)

| run_id | val chr6 KL | val / teacher | test chr9 KL | test / teacher |
|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | 0.03821 | 1.04× | 0.04230 | 1.09× |
| mh_soffritto_10f_plain_s42 | 0.03936 | 1.07× | 0.04270 | 1.10× |
| mh_autoformer_9f_plain_s42 | 0.16421 | 4.45× | 0.16838 | 4.34× |
| mh_autoformer_9f_teacher_s42 | 0.15666 | 4.25× | 0.16762 | 4.32× |
| mh_autoformer_10f_plain_s42 | 0.17810 | 4.83× | 0.18063 | 4.65× |
| mh_autoformer_10f_teacher_s42 | 0.13134 | 3.56× | 0.13837 | 3.56× |
| mh_itransformer_9f_plain_s42 | 0.06625 | 1.80× | 0.08205 | 2.11× |
| mh_itransformer_9f_teacher_s42 | 0.06225 | 1.69× | 0.06504 | 1.67× |
| mh_itransformer_10f_plain_s42 | 0.06877 | 1.87× | 0.08843 | 2.28× |
| mh_itransformer_10f_teacher_s42 | 0.06114 | 1.66× | 0.06595 | 1.70× |
| mh_patchtst_9f_plain_s42 | 0.08349 | 2.26× | 0.08641 | 2.23× |
| mh_patchtst_9f_teacher_s42 | 0.06002 | 1.63× | 0.06391 | 1.65× |
| mh_patchtst_10f_plain_s42 | 0.08126 | 2.20× | 0.08421 | 2.17× |
| mh_patchtst_10f_teacher_s42 | 0.05850 | 1.59× | 0.06416 | 1.65× |

> Frozen teacher = full-chromosome protocol (all rows of the chromosome as one sequence, no Hi-C). Only Soffritto is evaluated on the same protocol; the windowed models see 32-bin windows and predict one bin on the same target rows (Soffritto window-matched metrics bridge this). Ratios for windowed models are reference only.


## 4. Findings (updated with tuned Autoformer)

### 4.1 Soffritto retrained 9f vs frozen teacher (anchor sanity check) — PASS
Retrained 9f Soffritto (hidden 64 / layers 4, lr 1e-3, wd 0.01, chunk 32, 200/30; early stop 47, best 17):
val chr6 KL **0.03821** (Sp 0.9393) vs frozen teacher **0.03687** (Sp 0.9404) → +3.6% / Sp −0.0011;
test chr9 KL **0.04230** (Sp 0.9290) vs frozen teacher **0.03883** (Sp 0.9308) → +8.9% / Sp −0.0018 (window-matched 0.03809 / 0.04238). 10f: val 0.03936 / test 0.04270.

### 4.2 Teacher-history (LSTM prediction history) — consistent gain for iTransformer and PatchTST; also helps tuned Autoformer
- iTransformer: 9f val 0.06625 → 0.06225 (Δ −0.00400), test 0.08205 → 0.06504 (Δ −0.01701); 10f val 0.06877 → 0.06114 (Δ −0.00763), test 0.08843 → 0.06595 (Δ −0.02247).
- PatchTST: 9f val 0.08349 → 0.06002 (Δ −0.02346), test 0.08641 → 0.06391 (Δ −0.02250); 10f val 0.08126 → 0.05850 (Δ −0.02276), test 0.08421 → 0.06416 (Δ −0.02005).
- Autoformer (tuned): 9f val 0.16421 → 0.15666 (Δ −0.00754), test 0.16838 → 0.16762 (Δ −0.00076); 10f val 0.17810 → 0.13134 (Δ −0.04676), test 0.18063 → 0.13837 (Δ −0.04226). Teacher history is the best Autoformer condition (10f teacher: val 0.1313 / test 0.1384, Sp 0.850 / 0.839).
- Best seed-42 results: lowest val chr6 KL = PatchTST 10f teacher_history **0.05850** (test 0.06416); lowest test chr9 KL = PatchTST 9f teacher_history **0.06391** (val 0.06002); iTransformer 10f teacher val 0.06114 / test 0.06595; iTransformer 9f teacher val 0.06225 / test 0.06504. Autoformer's best (10f teacher: val 0.13134 / test 0.13837) is still 2.1–2.3× worse than PatchTST/iTransformer teacher_history (0.058–0.066) and remains the weakest architecture; it is now usable/stable, not competitive.

### 4.3 Hi-C as 10th input (Δ 10f − 9f) — mixed, small, no consistent gain (n = 1)
- Autoformer (tuned): plain val +0.01390 / test +0.01225 (10f worse); teacher val −0.02532 / test −0.02924 (10f better).
- iTransformer: plain val +0.00252 / test +0.00637 (worse); teacher val −0.00111 / test +0.00092 (≈ flat).
- PatchTST: plain val −0.00223 / test −0.00220 (better); teacher val −0.00152 / test +0.00025 (≈ flat).
- Soffritto: val +0.00115 / test +0.00040 (worse).
- Verdict at seed 42: signs flip across arch × mode (better in PatchTST plain, Autoformer teacher; worse in iTransformer plain, Autoformer plain, Soffritto; neutral elsewhere); magnitudes range −0.029 to +0.014. **No consistent Hi-C effect at n = 1** — multi-seed (43/44) needed before any claim.

### 4.4 Epoch budget / convergence: cap NOT binding for any run (0/14)
| arch | epochs cap | patience | best epoch | epochs run | cap binding |
|---|---|---|---|---|---|
| Soffritto | 200 | 30 | 17, 17 | 47, 47 | 0/2 |
| Autoformer (tuned) | 150 | 25 | 8, 3, 4, 13 | 33, 28, 29, 38 | 0/4 |
| iTransformer | 150 | 25 | 26, 29, 29, 29 | 51, 54, 54, 54 | 0/4 |
| PatchTST | 100 | 20 | 15, 41, 47, 16 | 35, 61, 67, 36 | 0/4 |

Every run early-stopped on patience after its best val chr6 KL; no run reached its epoch cap.

### 4.5 Autoformer: from failed defaults to a usable tuned config (and its residual caveat)
- **Previous defaults (archived `_superseded_autoformer_default/`)**: dropout 0.2474 + lr 4.894e-4 (PatchTST-tuned values inherited from `run_longExp.py`) → training KL fell to ~0.11–0.13 then diverged to 1e2–1e4; deterministic eval-mode output pathological (same weights: val KL 0.147 with dropout on vs 0.959 in eval mode); best-val checkpoints val 0.377–0.959 / test 0.410–1.183. Not usable.
- **Tuning (val chr6 only, 19 trials, §0)**: dropout 0.0 is the key change (t04/t03/v02/t08/d03 families all stable without the 0.247 dropout); lr values 4.89e-4–2e-4 work, factor 1 and 5 both fine at low dropout, moving_avg 5 is bad, d_ff 2048 no help, embed_type 0 no help.
- **Tuned seed-42 results** (d64/f5/do 0.0/lr 4.894e-4/embed 1, 150/25): 9f plain val 0.16421 / test 0.16838 (Sp 0.799); 9f teacher val 0.15666 / test 0.16762 (Sp 0.799); 10f plain val 0.17810 / test 0.18063 (Sp 0.774); 10f teacher val 0.13134 / test 0.13837 (Sp 0.839). That is a 2.1–5.8× improvement over the failed defaults (per condition: 9f plain 5.8×, 9f teacher 4.9×, 10f plain 2.1×, 10f teacher 2.9×), but still 2.1–3.0× worse than iTransformer/PatchTST teacher-history (0.058–0.066).
- **Residual caveat (late-training instability)**: the tuned config is stable for the first ~12–26 epochs (where every best checkpoint sits: epochs 3, 4, 8, 13), but 3 of the 4 runs destabilize later and are cut by patience-25 early stopping: 9f teacher rises sharply at epoch 13 (train KL 31.5, val 14.0), 10f plain rises slowly from ~epoch 16 (val 0.9 at 19 → 9.7 at 29), 10f teacher rises after ~epoch 26 (val 0.48 at 38); 9f plain stayed in the 0.165–0.196 range for all 33 epochs (max train KL 0.29). Because selection is on val chr6 KL and the best checkpoint is saved pre-divergence, all four reported results use valid pre-divergence checkpoints (reload check Δ = 0.0, test evaluated once). A fully stable Autoformer would likely need an LR schedule/decay or lower lr; not pursued further here (val-only tuning budget) and not needed for a fair "usable Autoformer" comparison — but the Autoformer numbers should be read with this caveat, and Autoformer remains the weakest architecture on this task.
- **Archive**: old failed-default run dirs (`runs/multiarch_hic/_superseded_autoformer_default/`), old `.ivmex/experiments/_superseded_autoformer_default/`, pre-tuned `SUMMARY_pre_tuned_autoformer.md` / `summary_pre_tuned_autoformer.json` / `SEED42_REPORT_pre_tuned_autoformer.md`; excluded from `summarize.py` (dir names start with `_`).

### 4.6 Runtime summary
Seed-42 suite wall: 08:58:58 → 16:00:33 for the original 10 non-Autoformer + failed Autoformer runs (7 h 01 min); tuned Autoformer re-runs: 20:29:05 → 21:16:12 = **47 min** for 4 runs (609–867 s each); all early-stopped. All records present: `.ivmex/experiments/mh_*` (14), per-run outputs `runs/multiarch_hic/mh_*/`, suite logs `_suite_logs/`, tuning logs `_tune_autoformer/`.

## 5. Caveats
- **n = 1 seed (42) per condition** — no seed variance; paired Δs are single-seed point differences, not significance tests. Seeds 43/44 not run yet.
- Autoformer is tuned (val chr6 only, 19 trials) but still shows late-training instability after the best epoch (selected checkpoints unaffected) and is ~2.1–3.0× worse than iTransformer/PatchTST teacher-history; tuning used a single seed on val chr6 only, so its config may be somewhat seed-specific.
- Frozen teacher / Soffritto use the full-chromosome protocol; windowed models use 32-bin windows (same target rows; Soffritto window-matched table bridges).
- All metric numbers read from `metrics.json` / `summary.json` / `trials_summary.json`; no NaN; reload check Δ = 0.0 for all 14 runs.

