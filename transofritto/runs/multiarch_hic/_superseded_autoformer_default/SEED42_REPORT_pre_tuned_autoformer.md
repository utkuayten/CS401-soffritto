# H1 seed-42 suite — results report (multiarch_hic)

Generated 2026-12-23 16:53:15 from saved `metrics.json` / `summary.json` (no numbers from memory).

**Scope:** 14 conditions, **seed 42 only** (n = 1 per condition; no seed variance yet): Soffritto 9f/10f (plain) + Autoformer, iTransformer, PatchTST × {9f, 10f} × {plain, teacher_history}. `HiC` = `HiC` (eig100) as 10th input. Honest protocol: train chr1–22\{6,9}, train-only scalers, select/early-stop on val chr6, test chr9 once with the best-val checkpoint.

**Setup:** code `multiarch_hic` @ commit `614fd41` (branch `hic-integration`); batch 128 (windowed) / chunk 32 (Soffritto); sequential on M3 MPS under `caffeinate -dimsu`; budgets Soffritto 200/patience 30, Autoformer 150/25, iTransformer 150/25, PatchTST 100/20 (within-arch identical across conditions). Driver: `_suite_logs/suite_driver.log` 08:58:58 → 16:00:33, **14/14 completed, 0 failed** (all rc=0, all records present).

## 1. All 14 runs (seed 42)

| run_id | arch | nf | mode | val chr6 KL | val Sp | best ep | epochs run | cap binding | test chr9 KL | test Sp | test MAE | runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | soffritto | 9 | plain | 0.03821 | 0.9393 | 17 | 47 / 200 | False | 0.04230 | 0.9290 | 0.00997 | 1255 s (20.9 min) |
| mh_soffritto_10f_plain_s42 | soffritto | 10 | plain | 0.03936 | 0.9389 | 17 | 47 / 200 | False | 0.04270 | 0.9288 | 0.01010 | 1286 s (21.4 min) |
| mh_autoformer_9f_plain_s42 | autoformer | 9 | plain | 0.95896 | 0.3785 | 10 | 35 / 150 | False | 1.18301 | 0.2335 | 0.05968 | 897 s (14.9 min) |
| mh_autoformer_9f_teacher_s42 | autoformer | 9 | teacher_history | 0.76169 | 0.5082 | 26 | 51 / 150 | False | 0.95832 | 0.3902 | 0.05014 | 1416 s (23.6 min) |
| mh_autoformer_10f_plain_s42 | autoformer | 10 | plain | 0.37698 | 0.6962 | 21 | 46 / 150 | False | 0.41426 | 0.6626 | 0.03714 | 1201 s (20.0 min) |
| mh_autoformer_10f_teacher_s42 | autoformer | 10 | teacher_history | 0.38202 | 0.6679 | 21 | 46 / 150 | False | 0.41028 | 0.6275 | 0.03738 | 1276 s (21.3 min) |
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
| autoformer | plain | -0.58198 | 1/1 | -0.76875 | 1/1 |
| autoformer | teacher_history | -0.37967 | 1/1 | -0.54804 | 1/1 |
| itransformer | plain | +0.00252 | 0/1 | +0.00637 | 0/1 |
| itransformer | teacher_history | -0.00111 | 1/1 | +0.00092 | 0/1 |
| patchtst | plain | -0.00223 | 1/1 | -0.00220 | 1/1 |
| patchtst | teacher_history | -0.00152 | 1/1 | +0.00025 | 0/1 |
| soffritto | plain | +0.00115 | 0/1 | +0.00040 | 0/1 |

### 2.2 Δ teacher_history − plain (negative = teacher history better)

| arch | nf | val Δ | test Δ |
|---|---|---|---|
| autoformer | 10f | +0.00504 | -0.00398 |
| autoformer | 9f | -0.19727 | -0.22469 |
| itransformer | 10f | -0.00763 | -0.02247 |
| itransformer | 9f | -0.00400 | -0.01701 |
| patchtst | 10f | -0.02276 | -0.02005 |
| patchtst | 9f | -0.02346 | -0.02250 |

## 3. vs frozen H1 Soffritto teacher (full-chromosome forward, 9 cols: chr6 KL 0.03687 / chr9 KL 0.03883)

| run_id | val chr6 KL | val / teacher | test chr9 KL | test / teacher |
|---|---|---|---|---|
| mh_soffritto_9f_plain_s42 | 0.03821 | 1.04× | 0.04230 | 1.09× |
| mh_soffritto_10f_plain_s42 | 0.03936 | 1.07× | 0.04270 | 1.10× |
| mh_autoformer_9f_plain_s42 | 0.95896 | 26.01× | 1.18301 | 30.47× |
| mh_autoformer_9f_teacher_s42 | 0.76169 | 20.66× | 0.95832 | 24.68× |
| mh_autoformer_10f_plain_s42 | 0.37698 | 10.22× | 0.41426 | 10.67× |
| mh_autoformer_10f_teacher_s42 | 0.38202 | 10.36× | 0.41028 | 10.57× |
| mh_itransformer_9f_plain_s42 | 0.06625 | 1.80× | 0.08205 | 2.11× |
| mh_itransformer_9f_teacher_s42 | 0.06225 | 1.69× | 0.06504 | 1.67× |
| mh_itransformer_10f_plain_s42 | 0.06877 | 1.87× | 0.08843 | 2.28× |
| mh_itransformer_10f_teacher_s42 | 0.06114 | 1.66× | 0.06595 | 1.70× |
| mh_patchtst_9f_plain_s42 | 0.08349 | 2.26× | 0.08641 | 2.23× |
| mh_patchtst_9f_teacher_s42 | 0.06002 | 1.63× | 0.06391 | 1.65× |
| mh_patchtst_10f_plain_s42 | 0.08126 | 2.20× | 0.08421 | 2.17× |
| mh_patchtst_10f_teacher_s42 | 0.05850 | 1.59× | 0.06416 | 1.65× |

> Frozen teacher = full-chromosome protocol (all rows of the chromosome as one sequence, no Hi-C). Only Soffritto is evaluated on the same protocol; the windowed models see 32-bin windows and predict one bin on the same target rows (Soffritto window-matched metrics bridge this). Ratios for windowed models are reference only.


## 4. Findings

### 4.1 Soffritto retrained 9f vs frozen teacher (anchor sanity check) — PASS
Retrained 9f Soffritto (hidden 64 / layers 4, lr 1e-3, wd 0.01, chunk 32, 200-epoch cap, patience 30; early-stopped at epoch 47, best 17):
val chr6 KL **0.03821** (Sp 0.9393) vs frozen teacher **0.03687** (Sp 0.9404) → +3.6% / Sp −0.0011;
test chr9 KL **0.04230** (Sp 0.9290) vs frozen teacher **0.03883** (Sp 0.9308) → +8.9% / Sp −0.0018.
Window-matched: val 0.03809 / test 0.04238. The from-scratch recipe reproduces the frozen teacher's full-chromosome accuracy within ~4% (val) / ~9% (test) at seed 42. Cap was not binding (best epoch 17, stopped at 47).

### 4.2 Teacher-history (LSTM prediction history) — consistent gain for the encoder-only transformers
- iTransformer: 9f val 0.06625 → 0.06225 (Δ −0.00400), test 0.08205 → 0.06504 (Δ −0.01701); 10f val 0.06877 → 0.06114 (Δ −0.00763), test 0.08843 → 0.06595 (Δ −0.02247).
- PatchTST: 9f val 0.08349 → 0.06002 (Δ −0.02346), test 0.08641 → 0.06391 (Δ −0.02250); 10f val 0.08126 → 0.05850 (Δ −0.02276), test 0.08421 → 0.06416 (Δ −0.02005).
- Autoformer: teacher-history is less bad than plain in 9f (val −0.197, test −0.225) but both are in the failed regime (see §4.5); not interpretable as an architecture effect.
- Best seed-42 transformer results: lowest val chr6 KL = PatchTST 10f teacher_history **0.05850** (test 0.06416); lowest test chr9 KL = PatchTST 9f teacher_history **0.06391** (val 0.06002); iTransformer 10f teacher val 0.06114 / test 0.06595; iTransformer 9f teacher val 0.06225 / test 0.06504. For reference, the earlier Informer hybrid (HiCHybrid, Optuna-trial-15 config, 15 epochs, 3 seeds) was val 0.06027 ± 0.00027 / test 0.06473 ± 0.00035 — same ballpark (single seed here, different config/protocol budget).

### 4.3 Hi-C as 10th input (Δ 10f − 9f) — mixed, small, no consistent gain (n = 1)
- iTransformer plain: val +0.00252 (worse), test +0.00637 (worse); teacher: val −0.00111 (better), test +0.00092 (worse).
- PatchTST plain: val −0.00223 (better), test −0.00220 (better); teacher: val −0.00152 (better), test +0.00025 (flat/worse).
- Soffritto: val +0.00115 (worse), test +0.00040 (worse).
- Autoformer: Δ dominated by which run diverged later (both failed, see §4.5) — not interpretable.
- Verdict at seed 42: Hi-C helps PatchTST-plain on both splits by ~0.0022 KL (~2.6%), is neutral/slightly harmful elsewhere; signs flip across arch/mode → no robust Hi-C effect at n = 1 (consistent with the earlier HiCHybrid/GAT findings of no test gain beyond seed noise). Needs seeds 43/44 before any claim.

### 4.4 Epoch budget / convergence: cap NOT binding for any run (0/14)
| arch | epochs cap | patience | best epoch | epochs run | cap binding |
|---|---|---|---|---|---|
| Soffritto | 200 | 30 | 17, 17 | 47, 47 | 0/2 |
| Autoformer (failed regime) | 150 | 25 | 10, 26, 21, 21 | 35, 51, 46, 46 | 0/4 |
| iTransformer | 150 | 25 | 26, 29, 29, 29 | 51, 54, 54, 54 | 0/4 |
| PatchTST | 100 | 20 | 15, 41, 47, 16 | 35, 61, 67, 36 | 0/4 |

Every run early-stopped on patience after its best val chr6 KL. No run reached its epoch cap; the long budgets (150/100/200) were sufficient for these configs — further epochs would not have helped the best-val checkpoint on these seeds (e.g. Soffritto best at 17, iTransformer 26–29, PatchTST 15–47, then ≥20 epochs without improvement).

### 4.5 Autoformer FAILURE under the repo-tuned parser defaults (all 4 runs)
The Autoformer runs did not crash, but they are not usable as an architecture comparison. Under the repo `run_longExp.py` parser defaults used for Autoformer (d_model 64, n_heads 8, e/layers 2/1, d_ff 1024, moving_avg 25, factor 5, **dropout 0.2474**, lr 4.894e-4, wd 5.555e-3, batch 128, constant LR — these values were tuned for PatchTST, Autoformer was never run in the repo):
- training KL falls to ~0.11–0.13 by epochs 8–13 and then diverges (train KL 1.4e2–5.0e3 by the end; val KL 1e2–7.8e3); patience-25 early stop at epochs 35–51 after the best epoch (10–26);
- best-val checkpoints: val chr6 KL 0.37698–0.95896, test chr9 KL 0.41028–1.18301, test Spearman 0.23–0.66.
- Mechanism diagnostic (same best checkpoints): the deterministic eval-mode prediction is bad while the *dropout-on* prediction is decent — 9f plain best ckpt val KL 0.959 in eval mode vs 0.147 in train mode with dropout; stripping dropout in train mode returns 0.959, and eval on train windows is 1.727 → the pathology is the large dropout (0.247, tuned for PatchTST) interacting with Autoformer's decoder trend residual, whose magnitude grows ~3× when dropout is off (trend_part mean |·| 3.97 vs 1.38). lr 4.894e-4 is also too high for Autoformer (divergence).
- Diagnostics (not part of the suite, `runs/multiarch_hic/_diag/`, no `.ivmex` records):
  * `diag_autoformer_9f_plain_lr1e-4_s42` (lr 1e-4, dropout 0.247, 16 epochs): no divergence (train KL 0.13 at ep 16) but the same eval-mode pathology (val KL ~1.7, best 0.513@ep1, test 0.593, Sp 0.393) → lr alone does not fix it.
  * `diag_autoformer_9f_plain_dropout0_s42` (dropout 0.0, lr 4.894e-4, 25 epochs): stable; val chr6 KL 0.1642@ep8 (plateau ~0.165–0.19), test chr9 KL 0.1684 (Sp 0.7985) → **dropout 0.247 is the primary cause**. Even so, Autoformer remains ~2.5× worse than iTransformer/PatchTST teacher-history → it needs its own tuning (dropout/lr/d_model; e.g. a small val-chr6 sweep) before a fair architecture comparison.

### 4.6 Runtime summary
Seed-42 suite wall: 08:58:58 → 16:00:33 = **7 h 01 min** (vs 17.5 h worst case at cap), because every run early-stopped: Soffritto 21 min each, Autoformer 15–24 min (failed/early), iTransformer 16–21 min, PatchTST 36–75 min. All runs recorded: `.ivmex/experiments/mh_*/{run.json,notes.md,config/}`, per-run outputs `runs/multiarch_hic/mh_*/`, logs `_suite_logs/`.

## 5. Caveats
- **n = 1 seed (42) per condition** — no seed variance; paired Δs are single-seed point differences, not significance tests. Seeds 43/44 not run in this call.
- Autoformer results reflect a failed configuration (repo parser defaults), not a validated Autoformer capability; do not include Autoformer in architecture rankings until re-tuned (and regenerated).
- Frozen teacher / Soffritto use the full-chromosome protocol; windowed models use 32-bin windows (same target rows; Soffritto window-matched table bridges).
- All metric numbers read from `metrics.json` / `summary.json`; no NaN, reload check Δ = 0.0 for all 14 runs.

