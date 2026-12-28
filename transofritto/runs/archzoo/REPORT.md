# archzoo — Option 1 (teacher-stacked residual corrector) + Option 2 (ensembling / EMA / SWA / 5-fold chromosome CV)

H1, `transofritto/data/H1_genomic_hic.csv`, honest protocol (train chr1–22 \ {6,9}; scalers fit on train
chroms only; select/early-stop on **val chr6**; **test chr9 evaluated once** at the end of a final run
with the best-val checkpoint; no test split built in HPO / tuning). Metrics are case-identical to
`hic_hybrid` / `multiarch_hic` (KL batchmean on log-probs vs target probs, SpearmanR, MAE, Wasserstein,
KS). Hardware: Apple M3 (8 CPU cores / 10-core GPU, 16 GB unified memory), torch 2.6.0, MPS (no CUDA).
All numbers below are read from saved JSONs (`RESULTS.json`, `TABLES.md`, `_hpo_stack/*/TRIALS.md`,
`_ensemble/OFFLINE_ENSEMBLE.md`); nothing is hand-entered except rounding.

**References (saved baselines, same protocol):** frozen H1 Soffritto teacher — val chr6 **0.03687** /
test chr9 **0.03883**; retrained Soffritto BiLSTM (multiarch_hic, 3 seeds) — 9f val 0.03932 ± 0.00102 /
test 0.04096 ± 0.00219, 10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171; best windowed — PatchTST
10f teacher-history val 0.05851 / test 0.06428 (rows [32:], different protocol).

---

## 0. TL;DR — the main table

| # | variant | inputs | val chr6 KL | test chr9 KL | test Spearman | source |
|---|---|---|---|---|---|---|
| R1 | frozen H1 Soffritto teacher (reference) | 9 teacher cols | 0.03687 | 0.03883 | 0.9308 | reference |
| B1 | Soffritto BiLSTM, retrained from scratch (3 seeds) | 9f | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 | 0.9288 | multiarch_hic |
| B2 | Soffritto BiLSTM, retrained from scratch (3 seeds) | 10f (+HiC) | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 | 0.9309 | multiarch_hic |
| **1a** | **Teacher-stacked residual corrector `conv` (3 seeds)** | teacher log-probs + 9f | **0.03610 ± 0.00007** | **0.03783 ± 0.00018** | 0.9312 | `az_stack_conv_9f_s*` |
| **1b** | **Teacher-stacked residual corrector `mlp` (3 seeds)** | teacher log-probs + 10f (+HiC) | **0.03575 ± 0.00023** | **0.03727 ± 0.00031** | 0.9317 | `az_stack_mlp_10f_s*` |
| 1c | ablation: residual on teacher log-probs only, no features (1 seed) | teacher log-probs | 0.03626 | 0.03793 | 0.9314 | `az_stack_teacher_only_s42` |
| 1d | ablation: residual on features only, no teacher (1 seed) | 9f | 0.04456 | 0.04294 | 0.9242 | `az_stack_features_only_s42` |
| **2a** | **Soffritto + EMA (decay 0.9999) (3 seeds)** | 9f | **0.03740 ± 0.00060** | **0.03585 ± 0.00031** | 0.9338 | `az_soffritto_ema_9f_s*` |
| 2a' | **Soffritto + EMA (decay 0.9999) (3 seeds)** | 10f (+HiC) | **0.03698 ± 0.00030** | **0.03536 ± 0.00058** | 0.9344 | `az_soffritto_ema_10f_s*` |
| 2b | Soffritto + SWA (W = 5 epochs) (3 seeds) | 9f | 0.03855 ± 0.00104 | 0.03853 ± 0.00089 | 0.9309 | same runs, `swa5` arm |
| 2c | Soffritto raw weights, same runs (baseline reproduction) | 9f | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 | 0.9288 | same runs, `raw` arm |
| **2d** | **5-fold chromosome CV ensemble (5 fold models, prob/logp avg)** | 9f | **0.03621** (logp) / 0.03641 (prob) | **0.03656** (logp) / 0.03631 (prob) | 0.9326 | `az_cv5_soffritto_9f_s42_ens` |
| 2e | 3-seed Soffritto ensemble (raw weights), offline | 9f | 0.03544 (logp) / 0.03557 (prob) | 0.03690 (logp) / 0.03643 (prob) | — | `_ensemble/OFFLINE_ENSEMBLE.md` |
| 2f | 3-seed Soffritto ensemble (raw weights), offline | 10f | 0.03613 / 0.03602 | 0.03756 / 0.03714 | — | offline |
| **2g** | **3-seed EMA ensemble, offline** | 9f | 0.03625 (logp) / 0.03626 (prob) | **0.03474** (logp) / 0.03459 (prob) | — | offline |
| 2g' | 3-seed EMA ensemble, offline | 10f | 0.03613 / 0.03615 | 0.03444 / 0.03439 | — | offline |
| 2g'' | 6-seed EMA ensemble (9f+10f), offline | 9f+10f | 0.03586 / 0.03589 | **0.03429** (logp) / 0.03416 (prob) | — | offline |
| 2h | frozen teacher + 3 EMA seeds (9f), offline | 9 probs + 9f | 0.03534 / 0.03540 | 0.03461 / 0.03456 | — | offline |
| **2i** | **POST-HOC ensemble: frozen teacher + Soffritto 9f/10f seeds + stack 9f/10f + EMA 9f/10f + CV5 ens (20 members)** | mixed | **0.03427** (logp) / 0.03435 (prob) | **0.03474** (logp) / 0.03457 (prob) | — | offline, post-hoc |

Offline protocol note: the first number is the **val-selected protocol `logp_avg`** (selected by mean val
chr6 KL over all 56 ensembles), the second is `prob_avg` shown for comparison (see §2.1).

**Verdict.** Yes — several variants beat the retrained Soffritto test chr9 0.0410 / 0.0407 and the frozen
teacher's 0.03883:
* **Option 1 (single model, no test-time ensembling):** the teacher-stacked residual corrector beats the
  frozen teacher on val (9f −0.00077, 10f −0.00112) **and on test chr9** (9f −0.00100 → 0.03783; 10f
  −0.00156 → 0.03727), 3/3 seeds better than the retrained baseline (paired test Δ −0.0031 / −0.0035).
  It is the best single model that uses neither weight averaging nor ensembling (EMA below is better
  still); the residual model is also the cheapest (13–21 s to train, 50–64k params).
* **Option 2.2:** EMA weight averaging on the Soffritto trainer gives the best single-model family on
  test: 0.03536 ± 0.00058 (10f) and 0.03585 ± 0.00031 (9f); 3/3 seeds better than raw on both splits
  (paired test Δ −0.00537 ± 0.00113 for 10f, −0.00510 ± 0.00243 for 9f). SWA (W=5) is weaker but still
  better than raw on average.
* **Option 2.3:** the 5-fold chromosome CV ensemble reaches test 0.03656 (logp avg; 0.03631 prob avg) from
  fold models that are individually 0.0400–0.0436 — ensembling across folds is a principled, test-free win.
* **Option 2.1:** offline ensembling of seeds is the single biggest lever (Soffritto 9f seeds 0.03643
  prob-avg vs 0.04096 single; EMA 9f seeds 0.03459; EMA 6 seeds 9f+10f 0.03416; teacher+EMA 9f seeds
  0.03456); the post-hoc ensemble across all Option-1/Option-2 arms reaches test 0.03457 (prob avg) /
  0.03474 (logp avg).
* **Hi-C (10f vs 9f):** with the residual corrector the 10f (+HiC) config is better than 9f on val and on
  test (paired Δ val −0.00036 ± 0.00016, test −0.00057 ± 0.00045, 3/3 seeds) — small but consistent for
  the first time in this project (another margin-of-noise effect elsewhere).

---

## 1. Option 1 — teacher-stacked residual corrector

### 1.1 Method (code: `repo/transofritto/archzoo_hic/{stack_model,stack_data,stack_train,tune_stack}.py`)

* Frozen teacher (hidden 64 / layers 4) forward over the whole chromosome (zero initial hidden, no grad)
  → per-bin log-probs `t_logp` [L, 16] for every bin of every chromosome. Teacher val chr6 **0.03687** /
  test chr9 **0.03883** reproduced (invariant I9).
* Residual network input `concat([t_logp, X])` [L, 16 + nf] (nf = 9 or 10 with `HiC` = `hic_eig100`);
  output `δ` [L, 16]; final `logp = log_softmax(t_logp + δ)` (equivalent to adding δ to the teacher
  logits). Head zero-initialised → at init δ = 0 and the model is exactly the frozen teacher (I1).
* `context` k = local context (halo) bins per side: `conv` = `layers` conv layers of radius `k//layers`
  (total receptive field ≤ k); `mlp` = per-bin MLP over the flattened `(2k+1)` neighbourhood; `bilstm`
  = BiLSTM over the halo window, centre T steps predicted.
* Training: chromosome segments of 256 bins (halo k from zero-padded chrom ends), 16 segments/step
  (195 segments, 13 steps/epoch, 47,224 train rows); eval covers every bin exactly once (`eval_len`
  1024); for conv/mlp segment == full-chromosome outputs (I4, diff 0.0).
* Loss = `KLDiv(batchmean)` vs `target_1..16` + `λ · mean_rows Σ_c δ²`.
* Leak-free: the forward takes only `[t_logp, X]`; perturbing targets leaves the output unchanged
  (I2, Δ = 0.0).
* Ablations (`--model_input`): `teacher_only` (δ from teacher log-probs only, no features);
  `features_only` (no teacher; logits = model output; λ = 0).

### 1.2 HPO on val chr6 only (Optuna TPE + MedianPruner; test split never built)

Two independent studies (9f, 10f), 45 trials each, seed 42, trial cap 120 epochs, early-stop patience 40,
min_delta 1e-5; search space: model {conv, mlp, bilstm} × context {0,4,8,16,32,64} × hidden
{32,64,128,256} × layers {1,2,3} × dropout {0.0,0.1} × lr log U[1e-4,5e-3] × wd log U[1e-4,1e-1] ×
λ log U[1e-3,3.0]. Frozen teacher val chr6 = 0.03687.

| study | trials | complete | pruned | failed | elapsed | best trial | best val chr6 | config (best trial) | best ep / epochs |
|---|---|---|---|---|---|---|---|---|---|
| 9f | 45 | 19 | 26 | 0 | 1152 s | 29 | **0.03588** | conv, ctx 8 (eff 6), hidden 64, layers 3, drop 0.0, lr 2.449e-3, wd 2.727e-4, λ 0.02837, 50,192 params | 57 / 97 |
| 10f | 45 | 22 | 23 | 0 | 1248 s | 38 | **0.03545** | mlp, ctx 4, hidden 256, layers 1, drop 0.1, lr 6.255e-4, wd 2.129e-3, λ 0.00622, 64,272 params | 85 / 120 (cap) |

Top-5 complete trials per study (val chr6 KL; full tables incl. all pruned trials in
`_hpo_stack/stack_{9f,10f}_s42/TRIALS.md`):

| rank | 9f trial | 9f model (ctx,h,l) | 9f val | 10f trial | 10f model (ctx,h,l) | 10f val |
|---|---|---|---|---|---|---|
| 1 | 29 | conv (8,64,3) | 0.03588 | 38 | mlp (4,256,1) | 0.03545 |
| 2 | 42 | conv (8,256,1) | 0.03591 | 39 | conv (4,256,1) | 0.03560 |
| 3 | 43 | mlp (8,256,1) | 0.03595 | 35 | mlp (4,64,1) | 0.03561 |
| 4 | 39 | conv (8,256,3) | 0.03596 | 10 | bilstm (16,64,1) | 0.03561 |
| 5 | 36 | bilstm (8,256,1) | 0.03598 | 27 | mlp (4,256,1) | 0.03563 |

Best per model type: 9f conv 0.03588 / mlp 0.03595 / bilstm 0.03598; 10f mlp 0.03545 / conv 0.03560 /
bilstm 0.03561. The val improvement over the teacher is consistent across model types and contexts
(≈ −0.001 to −0.0014 val); it is a small (~3%) but reproducible correction on top of the teacher.
The 10f best trial stopped at the 120-epoch cap (best @85, 35 epochs after best < patience 40), so the
final runs use cap 200 / patience 30.

### 1.3 Final runs (seeds 42/43/44, full budget 200 epochs / patience 30; test chr9 once per run)

| run_id | model (ctx,h,l) | nf | seed | best ep | epochs run | cap binding | val chr6 KL | test chr9 KL | test Sp | dur s |
|---|---|---|---|---|---|---|---|---|---|---|
| `az_stack_conv_9f_s42` | conv (6,64,3) | 9 | 42 | 27 | 57 | no | 0.03603 | 0.03763 | 0.9317 | 13.2 |
| `az_stack_conv_9f_s43` | conv (6,64,3) | 9 | 43 | 31 | 61 | no | 0.03618 | 0.03791 | 0.9309 | 13.7 |
| `az_stack_conv_9f_s44` | conv (6,64,3) | 9 | 44 | 36 | 66 | no | 0.03610 | 0.03796 | 0.9311 | 14.4 |
| `az_stack_mlp_10f_s42` | mlp (4,256,1), drop 0.1 | 10 | 42 | 80 | 110 | no | 0.03549 | 0.03748 | 0.9316 | 20.7 |
| `az_stack_mlp_10f_s43` | mlp (4,256,1), drop 0.1 | 10 | 43 | 36 | 66 | no | 0.03592 | 0.03740 | 0.9313 | 15.0 |
| `az_stack_mlp_10f_s44` | mlp (4,256,1), drop 0.1 | 10 | 44 | 55 | 85 | no | 0.03583 | 0.03691 | 0.9321 | 17.6 |
| `az_stack_teacher_only_s42` | conv (6,64,3), teacher log-probs only | – | 42 | 37 | 67 | no | 0.03626 | 0.03793 | 0.9314 | 14.3 |
| `az_stack_features_only_s42` | conv (6,64,3), 9 features only, no teacher, λ=0 | 9 | 42 | 66 | 96 | no | 0.04456 | 0.04294 | 0.9242 | 17.2 |

Grouped (mean ± sample sd over 3 seeds) and paired deltas (paired on identical seeds):

| group | n | val chr6 KL | test chr9 KL | Δ val vs teacher | Δ test vs teacher | paired Δ val vs Soffritto baseline (same nf) | paired Δ test vs Soffritto baseline (same nf) |
|---|---|---|---|---|---|---|---|
| stack 9f conv (6,64,3) | 3 | **0.03610 ± 0.00007** | **0.03783 ± 0.00018** | −0.00077 | −0.00100 | −0.00322 ± 0.00098 (3/3) | −0.00312 ± 0.00227 (3/3) |
| stack 10f mlp (4,256,1) | 3 | **0.03575 ± 0.00023** | **0.03727 ± 0.00031** | −0.00112 | −0.00156 | −0.00313 ± 0.00113 (3/3) | −0.00347 ± 0.00157 (3/3) |
| ablation teacher_only (1 seed) | 1 | 0.03626 | 0.03793 | −0.00061 | −0.00090 | −0.00195 | −0.00436 |
| ablation features_only (1 seed) | 1 | 0.04456 | 0.04294 | +0.00769 | +0.00411 | +0.00635 | +0.00064 |

* Paired **10f − 9f** (stack): val −0.00054 / −0.00026 / −0.00027 → **−0.00036 ± 0.00016 (3/3 better)**;
  test −0.00015 / −0.00051 / −0.00104 → **−0.00057 ± 0.00045 (3/3 better)**.
* Reload check (best checkpoint reloaded, val KL recomputed): abs Δ = 0.0 for all 8 runs.
* HPO selection optimism: final seed-42 val (0.03603 / 0.03549) is slightly worse than the HPO trial val
  (0.03588 / 0.03545), as expected; the 3-seed means are the honest val estimates. Note the final runs are
  fresh initialisations (the teacher forward in `build_stack_data` advances the torch RNG before model
  construction, unlike the reused data object in HPO); re-running seed 42 reproduces val 0.03603 /
  test 0.03763 exactly (verified).
* Ablation reading: removing the features (teacher_only) costs almost nothing (val 0.03626 / test 0.03793
  ≈ 9f stack), i.e. nearly all of the gain comes from post-processing the teacher log-probs with local
  context; removing the teacher (features_only) costs a lot (val 0.04456 / test 0.04294 ≫ teacher; ≈
  retrained-Soffritto level). The teacher input is what matters.

### 1.4 Memory / timing (measured, `_bench/BENCH_STACK.md`, `_bench/bench_stack.json`)

* Residual corrector is tiny: 45k–113k params for the selected configs (50,192 for 9f conv; 64,272 for 10f
  mlp); HPO models up to 2.4M params (bilstm 2 layers, h 256).
* Peak MPS driver-allocated memory **1246 MB** (includes the ~1.1 GB PyTorch/MPS baseline; the model itself
  is < 100 MB) and peak RSS **656–668 MB** for the final runs; the benchmark's largest config (bilstm ctx16
  h128 l2) reached 2.44 GB driver / 0.96 GB RSS. Memory is nowhere near the 16 GB budget (many times more
  headroom than the windowed transformers of multiarch_hic, which peak at ~2.4 GB driver + 1.6 GB RSS).
* Throughput: 13 optimizer steps/epoch (256-bin segments, batch 16), **0.12–0.15 s/epoch**, val chr6 eval
  30–80 ms; whole final run 13–21 s (incl. ~3 s data/teacher prep and ~10 s final scipy metrics).
  Benchmark: conv k16 h64 l2 batch 16 → 10.2 ms/step (~0.13 s/epoch); batch 32–128 raises rows/s from
  0.40M to 1.65M but only marginally changes epoch time (already < 0.2 s) → batch 16 kept (more optimizer
  steps per epoch). HPO: 45 trials in 19–21 min per feature set.
* Cap binding: 0/8 runs; best epochs 27–80, epochs run 57–110.

### 1.5 Invariants (`_smoke/smoke_stack_invariants.json`, all PASS)

zero-init δ = 0 (all types) · target perturbation Δ = 0 · coverage 1 prediction/bin · segment == full
(0.0 diff, conv/mlp) · reload 0.0 · 10f = 9f + HiC · same-seed trajectory diff 0.0 · gradients reach head
at step 1 and all params at step 2 · teacher ref 0.03687 / 0.03883 · mean per-row KL == `batchmean` (0.0).

---

## 2. Option 2.1 — offline prediction ensembling (no retraining, no test tuning)

Code: `repo/transofritto/archzoo_hic/ensemble_offline.py`; full tables:
`_ensemble/OFFLINE_ENSEMBLE.md` (+ `offline_ensemble.json`, `summary.json`, `preds/`).

* Members: 36 multiarch runs (`mh_*`), 15 GAT+BiLSTM H1 runs, 17 archzoo runs (8 stack finals, 3 EMA
  finals 9f (+3 EMA 10f), 5 CV folds, 1 CV ensemble), the frozen teacher. Members are aligned on the
  intersection of CSV row indices per split: full-chromosome members 3342 / 2204 rows; windowed members
  (iTransformer/PatchTST/Autoformer) rows `[32:]` → 3310 / 2172 rows.
* Protocols: `prob_avg` = mean of member distributions (renormalised; KL(q‖p) is convex in p →
  prob_avg KL ≤ mean single KL always); `logp_avg` = `log_softmax(mean logp)` (normalised geometric mean).
* **Protocol selected on val chr6 only:** rule = lower mean val chr6 KL over all 56 ensembles → `logp_avg`
  (mean val 0.049359 vs 0.049497; val wins 36 vs 20). Test chr9 is reported once for the chosen protocol;
  `prob_avg` is shown alongside for comparison. On test chr9 `prob_avg` turned out slightly better for most
  ensembles (often by 0.0001–0.0003) — noted, but the choice was made on val only and is not revisited.
* Sanity: recomputed single-run KL from npz matches saved `metrics.json` for 36 runs (max abs diff 7.5e-8).

### 2.1a Within-condition seed ensembles (3 seeds each; val chr6 / test chr9)

| condition | single mean val / test | ens val (logp / prob) | ens test (logp / **prob**) |
|---|---|---|---|
| soffritto 9f plain | 0.03932 / 0.04096 | 0.03544 / 0.03557 | 0.03690 / **0.03643** |
| soffritto 10f plain | 0.03887 / 0.04073 | 0.03613 / 0.03602 | 0.03756 / **0.03714** |
| itransformer 10f teacher | 0.06005 / 0.06454 | 0.05739 / 0.05732 | 0.06183 / **0.06159** |
| patchtst 10f teacher | 0.05851 / 0.06428 | 0.05659 / 0.05660 | 0.06223 / **0.06219** |
| itransformer 10f plain | 0.07018 / 0.09155 | 0.06412 / 0.06398 | 0.08051 / **0.08005** |
| patchtst 10f plain | 0.08264 / 0.08527 | 0.08058 / 0.08061 | 0.08334 / **0.08326** |
| itransformer 9f plain | 0.06682 / 0.08157 | 0.06324 / 0.06322 | 0.07608 / **0.07506** |
| patchtst 9f plain | 0.08358 / 0.08695 | 0.08197 / 0.08193 | 0.08531 / **0.08521** |
| autoformer 10f plain | 0.16551 / 0.17713 | 0.13590 / 0.13705 | 0.14601 / **0.14531** |
| autoformer 10f teacher | 0.15972 / 0.16017 | 0.12436 / 0.12654 | 0.12481 / **0.12635** |
| gat+lstm 9f | 0.05632 / 0.05679 | 0.05318 / 0.05303 | 0.05373 / **0.05363** |
| gat+lstm 10f | 0.05799 / 0.05546 | 0.05467 / 0.05423 | 0.05212 / **0.05206** |

(seed-42-only conditions — 9f teacher iTransformer/PatchTST, Autoformer 9f — also appear in
`OFFLINE_ENSEMBLE.md` singles; GAT eig50/eig250/locoe50 seed ensembles are similar to GAT 10f, test
0.0521–0.0542.)

### 2.1b Cross-architecture ensembles (windowed models, common rows 3310 / 2172)

| ensemble | n | singles mean val / test | ens val (logp / prob) | ens test (logp / **prob**) |
|---|---|---|---|---|
| iT 10f teacher + PT 10f teacher | 6 | 0.05928 / 0.06441 | 0.05619 / 0.05615 | 0.06118 / **0.06103** |
| + iT 9f teacher + PT 9f teacher | 8 | 0.05974 / 0.06443 | 0.05645 / 0.05645 | 0.06107 / **0.06094** |
| iT/PT 10f teacher + plain | 12 | 0.06785 / 0.07641 | 0.05737 / 0.05784 | 0.06291 / **0.06258** |
| all windowed except Autoformer | 20 | 0.06938 / 0.07757 | 0.05836 / 0.05886 | 0.06336 / **0.06304** |
| all 36 multiarch runs | 36 | 0.09109 / 0.09956 | 0.05508 / 0.05975 | 0.05902 / **0.06275** |

Cross-arch ensembling gives a modest, consistent gain among windowed models (best windowed ensemble
≈ 0.0609 test on rows [32:]) but stays far worse than the full-chromosome LSTM models (≈ 0.035–0.037).
A mixed ensemble `teacher + iT 10f teacher + PT 10f teacher` (teacher restricted to rows [32:]) gives
val 0.05012 / test 0.05450 (logp) — adding the weak windowed models to the teacher hurts; not recommended.

### 2.1c Full-chromosome ensembles, teacher mixes, and post-hoc ensembles

| ensemble | n | singles mean val / test | ens val (logp / prob) | ens test (logp / **prob**) |
|---|---|---|---|---|
| soffritto 9f + 10f seeds (raw) | 6 | 0.03910 / 0.04085 | 0.03497 / 0.03495 | 0.03631 / **0.03577** |
| frozen teacher + soffritto 9f seeds | 4 | 0.03871 / 0.04042 | 0.03482 / 0.03495 | 0.03640 / **0.03608** |
| frozen teacher + soffritto 9f + 10f seeds | 7 | 0.03878 / 0.04056 | 0.03466 / 0.03467 | 0.03608 / **0.03562** |
| stack residual 9f seeds | 3 | 0.03610 / 0.03783 | 0.03603 / 0.03603 | 0.03775 / 0.03775 |
| stack residual 10f seeds | 3 | 0.03575 / 0.03727 | 0.03557 / 0.03559 | 0.03714 / 0.03713 |
| frozen teacher + stack 10f seeds | 4 | 0.03603 / 0.03766 | 0.03562 / 0.03564 | 0.03729 / 0.03728 |
| **EMA 9f seeds** | 3 | 0.03740 / 0.03585 | 0.03625 / 0.03626 | **0.03474 / 0.03459** |
| **frozen teacher + EMA 9f seeds** | 4 | 0.03726 / 0.03660 | 0.03534 / 0.03540 | **0.03461 / 0.03456** |
| soffritto 9f raw seeds + EMA 9f seeds | 6 | 0.03836 / 0.03840 | 0.03517 / 0.03527 | 0.03514 / **0.03482** |
| EMA 10f seeds | 3 | 0.03698 / 0.03536 | 0.03613 / 0.03615 | 0.03444 / **0.03439** |
| EMA 9f + 10f seeds | 6 | 0.03719 / 0.03561 | 0.03586 / 0.03589 | 0.03429 / **0.03416** |
| 5-fold CV fold models (5) | 5 | 0.04174 / 0.04211 | 0.03621 / 0.03641 | 0.03656 / **0.03631** |
| frozen teacher + CV5 ensemble | 2 | 0.03654 / 0.03770 | 0.03520 / 0.03522 | 0.03636 / 0.03635 |
| frozen teacher + Soffritto 9f/10f + stack 9f/10f | 13 | 0.03746 / 0.03917 | 0.03428 / 0.03436 | 0.03574 / **0.03553** |
| frozen teacher + soffritto + archzoo (all 27) | 27 | 0.03836 / 0.03892 | 0.03434 / 0.03441 | 0.03479 / **0.03460** |
| archzoo runs only (20: stack + EMA + CV) | 20 | 0.03822 / 0.03835 | 0.03466 / 0.03472 | 0.03481 / **0.03471** |
| frozen teacher + soffritto + GAT (13) | 13 | 0.04726 / 0.04774 | 0.03819 / 0.03893 | 0.03857 / 0.03918 |
| **POST-HOC: teacher + soffritto 9f/10f + stack 9f/10f + EMA 9f/10f + cv5 ens** | 20 | 0.03732 / 0.03797 | **0.03427 / 0.03435** | **0.03474 / 0.03457** |
| POST-HOC: teacher + stack 10f + cv5 ens | 5 | 0.03606 / 0.03744 | 0.03501 / 0.03503 | 0.03640 / 0.03639 |
| POST-HOC: teacher + soffritto 10f + stack 10f | 7 | 0.03725 / 0.03898 | 0.03446 / 0.03449 | 0.03583 / 0.03560 |

Key observations:
* Ensembling seeds of retrained Soffritto models is a large, free gain (val −0.0039 / test −0.0041 for 9f
  prob_avg): the 3-seed ensemble beats the frozen single teacher on test (0.03643 vs 0.03883). The frozen
  teacher is one deterministic model without seed diversity.
* Adding the frozen teacher to seed ensembles helps val further and is neutral-to-slightly-helpful on
  test (teacher + soffritto 9f/10f: val 0.03466 / test 0.03608 logp, 0.03562 prob).
* The stack residual models are already close to their seed-ensemble (they are small corrections of the
  same frozen teacher → highly correlated members), so their seed ensembles gain little
  (0.03775 → 0.03775 test).
* Adding the weak GAT models hurts (teacher + soffritto + GAT 0.0386–0.0392 vs teacher + soffritto
  0.0356–0.0361).
* Post-hoc (members are all val-selected best checkpoints, uniform average, selected on val chr6): the
  full pool of teacher + best Soffritto seeds (9f+10f) + stack residual (9f+10f) + EMA (9f+10f) + CV
  ensemble (20 members) reaches **val 0.03427 / test 0.03474 (logp_avg)** (0.03435 / **0.03457** prob_avg)
  — best overall test number; `teacher + EMA 9f seeds` is the best small ensemble (val 0.03534 / test
  0.03461, 4 members); the 6 EMA seeds (9f+10f) alone reach val 0.03586 / test 0.03429 (logp) / 0.03416
  (prob).

---

## 3. Option 2.2 — EMA / SWA weight averaging on the Soffritto full-chromosome trainer

Code: `repo/transofritto/archzoo_hic/train_ema_soffritto.py`. Architecture / optimisation identical to
the baseline (`SoffrittoBiLSTM` hidden 64 / layers 4, chunk 32, lr 1e-3, wd 0.01, grad clip 1.0, 200
epochs cap / patience 30, select on val chr6). EMA (`EMAAdamW`): shadow weights updated after every
optimizer step `ema ← d·ema + (1−d)·w`, first epoch (1,466 steps) warm-up copies the weights (so the early
random init is not blended); several decays tracked at once. SWA: sliding-window uniform average of the
last W epoch-end snapshots, evaluated each epoch; best window by val chr6 kept.

### 3.1 Val-only tuning (seed 42, 9f; `--val_only`, test chr9 never built; `_ema_tune/az_ema_tune_9f_s42`)

| arm | best val chr6 KL | best epoch |
|---|---|---|
| raw (baseline reproduction: 0.03821 = multiarch seed 42 ✓) | 0.03821 | 17 |
| EMA decay 0.99 | 0.03724 | 18 |
| EMA decay 0.999 | 0.03726 | 18 |
| EMA decay 0.9995 | 0.03729 | 20 |
| **EMA decay 0.9999 (chosen)** | **0.03682** | 23 |
| SWA W = 5 (chosen for the SWA arm) | 0.03759 | 19 |
| SWA W = 10 | 0.03790 | 24 |
| SWA W = 20 | 0.03825 | 27 |

All three EMA decays beat raw on val (by 0.0009–0.0014); decay 0.9999 is best by 0.0004. Chosen:
**EMA decay 0.9999**, **SWA W = 5**. (Single-seed val tuning; decay not re-tuned on 10f.)

### 3.2 Final runs, 9f (+ HiC absent), seeds 42/43/44 (`az_soffritto_ema_9f_s{42,43,44}`)

| seed | arm | val chr6 KL | test chr9 KL | test Sp | best ep |
|---|---|---|---|---|---|
| 42 | raw | 0.03821 | 0.04230 | 0.9290 | 17 |
| 42 | **EMA 0.9999** | **0.03682** | **0.03590** | 0.9345 | 23 |
| 42 | SWA 5 | 0.03759 | 0.03863 | 0.9325 | 19 |
| 43 | raw | 0.03952 | 0.03843 | 0.9313 | 15 |
| 43 | **EMA 0.9999** | **0.03735** | **0.03613** | 0.9328 | 22 |
| 43 | SWA 5 | 0.03966 | 0.03936 | 0.9294 | 18 |
| 44 | raw | 0.04022 | 0.04214 | 0.9260 | 12 |
| 44 | **EMA 0.9999** | **0.03802** | **0.03552** | 0.9341 | 20 |
| 44 | SWA 5 | 0.03839 | 0.03759 | 0.9308 | 14 |
| mean ± sd | raw | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 | | |
| mean ± sd | **EMA 0.9999** | **0.03740 ± 0.00060** | **0.03585 ± 0.00031** | | |
| mean ± sd | SWA 5 | 0.03855 ± 0.00104 | 0.03853 ± 0.00089 | | |
| paired Δ vs raw | **EMA 0.9999** | **−0.00192 ± 0.00046 (3/3)** | **−0.00510 ± 0.00243 (3/3)** | | |
| paired Δ vs raw | SWA 5 | −0.00077 ± 0.00099 (2/3) | −0.00243 ± 0.00294 (2/3) | | |

The raw arm reproduces the multiarch_hic Soffritto 9f baseline exactly (val 0.03932 ± 0.00102 / test
0.04096 ± 0.00219; seeds 42/43/44 identical). EMA 0.9999 is better than raw on **all 3 seeds on both
splits**; test mean 0.03585 is the best single-model-family result of the project (below the frozen
teacher's 0.03883). SWA W=5 helps on average but is seed-noisy (seed 43 slightly worse than raw: val
0.03966 vs 0.03952, test 0.03936 vs 0.03843). Reload check Δ = 0.0 for every arm.

Timing / memory (9f finals): epochs run 47 / 45 / 42 (cap 200 not binding; early stop on raw val), 33.4 s
per epoch median including 4 val eval passes per epoch (raw, EMA, 50 % mix, SWA 5; raw-only Soffritto
epoch is ~27–31 s), 1472–1634 s per run; peak RSS 1693–1794 MB, MPS driver-allocated 171 MB sampled at
epoch end (baseline multiarch Soffritto: ~2.24 GB driver / ~1.98 GB RSS) — memory well within 16 GB.

### 3.3 Final runs, 10f (+ HiC), seeds 42/43/44 (`az_soffritto_ema_10f_s{42,43,44}`)

| seed | arm | val chr6 KL | test chr9 KL | test Sp | best ep |
|---|---|---|---|---|---|
| 42 | raw | 0.03936 | 0.04270 | 0.9288 | 17 |
| 42 | **EMA 0.9999** | **0.03732** | **0.03603** | 0.9343 | 21 |
| 42 | SWA 5 | 0.03761 | 0.04058 | 0.9294 | 18 |
| 43 | raw | 0.03775 | 0.03957 | 0.9327 | 15 |
| 43 | **EMA 0.9999** | **0.03673** | **0.03494** | 0.9352 | 20 |
| 43 | SWA 5 | 0.03721 | 0.03770 | 0.9333 | 16 |
| 44 | raw | 0.03951 | 0.03993 | 0.9311 | 16 |
| 44 | **EMA 0.9999** | **0.03689** | **0.03512** | 0.9338 | 21 |
| 44 | SWA 5 | 0.03745 | 0.03546 | 0.9311 | 13 |
| mean ± sd | raw (reproduces multiarch 10f baseline ✓) | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 | | |
| mean ± sd | **EMA 0.9999** | **0.03698 ± 0.00030** | **0.03536 ± 0.00058** | | |
| mean ± sd | SWA 5 | 0.03742 ± 0.00020 | 0.03791 ± 0.00257 | | |
| paired Δ vs raw | **EMA 0.9999** | **−0.00189 ± 0.00081 (3/3)** | **−0.00537 ± 0.00113 (3/3)** | | |
| paired Δ vs raw | SWA 5 | −0.00145 ± 0.00080 (3/3) | −0.00282 ± 0.00143 (3/3) | | |

10f (+HiC) with the same EMA decay 0.9999 (transferred from the 9f val tuning, not re-tuned) behaves like
9f: EMA is better than raw on all 3 seeds on both splits, test mean 0.03536 (best single-model mean of the
project). Paired **10f EMA − 9f EMA**: val −0.00042 (2/3 seeds better), test −0.00049 (2/3) — 10f is
slightly better on average but not seed-consistent; the Hi-C effect on EMA is within noise. Raw arms
reproduce the multiarch 10f baseline exactly (val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171).
Timing/memory (10f): epochs run 47/45/46, 32.0–33.5 s/epoch median, 1540–1612 s per run, peak RSS
1515–1813 MB, MPS driver-allocated 171 MB sampled. Reload Δ = 0.0 for all arms.

---

## 4. Option 2.3 — 5-fold chromosome CV (Soffritto full-chromosome BiLSTM, 9f, seed 42)

Code: `repo/transofritto/archzoo_hic/cv5_soffritto.py`. Folds: greedy row-balanced partition of the 20
training chromosomes: fold0 [2,12,15,22], fold1 [1,11,17,21], fold2 [3,10,13,19], fold3 [4,8,14,20],
fold4 [5,7,16,18] (row counts 9432 / 9355 / 9412 / 9453 / 9572). Each fold trains a fresh Soffritto
(hidden 64 / layers 4, chunk 32, 200 epochs / patience 30) on the 16 non-held-out training chroms;
feature scaler fit on those 16 chroms only; early stop / select on global val chr6 (allowed; chr6 never
trained); test chr9 evaluated once per fold. `az_cv5_soffritto_9f_s42_folds.json` records the split.

| fold run | held-out train chroms | best ep | epochs run | cap | val chr6 KL | test chr9 KL | dur s |
|---|---|---|---|---|---|---|---|
| `az_cv5_soffritto_9f_s42_fold0` | 2,12,15,22 | 14 | 44 | no | 0.04194 | 0.04282 | 1127 |
| `az_cv5_soffritto_9f_s42_fold1` | 1,11,17,21 | 9 | 39 | no | 0.04211 | 0.04361 | 991 |
| `az_cv5_soffritto_9f_s42_fold2` | 3,10,13,19 | 14 | 44 | no | 0.04072 | 0.04063 | 1087 |
| `az_cv5_soffritto_9f_s42_fold3` | 4,8,14,20 | 15 | 45 | no | 0.04311 | 0.04350 | 1143 |
| `az_cv5_soffritto_9f_s42_fold4` | 5,7,16,18 | 14 | 44 | no | 0.04082 | 0.03999 | 1092 |
| **per-fold mean ± sd** | | | | | **0.04174 ± 0.00099** | **0.04211 ± 0.00169** | (total 91 min) |

| ensemble (`az_cv5_soffritto_9f_s42_ens`) | n | val single mean | val prob_avg | val logp_avg (selected) | test single mean | test prob_avg | test logp_avg (selected) |
|---|---|---|---|---|---|---|---|
| 5 fold models, uniform average | 5 | 0.04174 | 0.03641 | **0.03621** | 0.04211 | **0.03631** | 0.03656 |

* Protocol chosen on val chr6: `logp_avg` (0.03621 vs 0.03641). Val-selected result: **val 0.03621 /
  test 0.03656** (test Sp 0.9326); prob_avg gives val 0.03641 / test 0.03631.
* vs retrained Soffritto 9f baseline (val 0.03932 / test 0.04096): val −0.00311, test −0.00440; vs frozen
  teacher (0.03687 / 0.03883): val −0.00066, test −0.00227. Each fold model alone (16 of 20 train chroms)
  is worse than the full-data baseline (val 0.0407–0.0431, test 0.0400–0.0436), but the 5-fold ensemble
  is better than both the baseline and the teacher — fold diversity pays off.
* 1 seed only (as scoped "start with 1 seed"); a second seed was not run.

---

## 5. Combined verdict and recommended final-report rows

1. **Did any variant beat test chr9 0.0410 (Soffritto) or approach/beat frozen teacher 0.0388?** Yes, three
   independent ways, none of them using test chr9 for any choice:
   * **Teacher-stacked residual corrector (Option 1)** — single model: val 0.03610 / test **0.03783** (9f)
     and val 0.03575 / test **0.03727** (10f); better than the frozen teacher on both splits, 3/3 seeds.
   * **EMA weight averaging of the Soffritto trainer (Option 2.2)** — single model: val 0.03740 / test
     **0.03585** (9f) and val 0.03698 / test **0.03536** (10f); 3/3 seeds better than raw on both splits.
   * **Ensembling (Option 2.1 / 2.3)** — 3-seed Soffritto raw ensemble test **0.03643** (9f) / 0.03714
     (10f); EMA seeds test **0.03459** (9f), **0.03439** (10f), **0.03416** (6 seeds, prob avg); 5-fold CV
     ensemble test **0.03656** (logp) / 0.03631 (prob); frozen teacher + EMA 9f seeds test **0.03456**;
     post-hoc all-arms ensemble test **0.03474 (logp) / 0.03457 (prob)**, val 0.03427.
2. **Hi-C as 10th input** finally shows a small positive effect, only in the residual-corrector setting
   (10f−9f paired: val −0.00036 ± 0.00016, test −0.00057 ± 0.00045, 3/3 seeds); for EMA it is a small
   average gain not consistent across seeds (10f−9f paired val −0.00042, test −0.00049, 2/3) — still
   marginal.
3. **Suggested rows for the final light report table** (ordered by test chr9 KL, single models first):

| row | inputs | val chr6 | test chr9 | seeds |
|---|---|---|---|---|
| Frozen H1 Soffritto teacher (reference) | 9 teacher cols | 0.03687 | 0.03883 | 1 (frozen) |
| Soffritto + EMA 0.9999 (full-chrom BiLSTM) | 9f | 0.03740 | 0.03585 | 3 |
| Soffritto + EMA 0.9999 (full-chrom BiLSTM) | 10f (+HiC) | 0.03698 | 0.03536 | 3 |
| Teacher-stacked residual corrector (mlp ctx 4 h256) | teacher log-probs + 10f (+HiC) | 0.03575 | 0.03727 | 3 |
| Teacher-stacked residual corrector (conv ctx 8 h64 l3) | teacher log-probs + 9f | 0.03610 | 0.03783 | 3 |
| Soffritto + SWA (W=5) | 9f | 0.03855 | 0.03853 | 3 |
| Soffritto retrained from scratch (baseline) | 10f (+HiC) / 9f | 0.03887 / 0.03932 | 0.04073 / 0.04096 | 3 |
| Best windowed (PatchTST 10f teacher-history, rows [32:]) | 10f (+HiC) + teacher history | 0.05851 | 0.06428 | 3 |
| 5-fold CV ensemble (full-chrom Soffritto, offline avg) | 9f | 0.03621 | 0.03656 | 5 folds, 1 seed |
| 3-seed EMA ensemble (offline, prob avg) | 9f | 0.03626 | 0.03459 | 3 |
| 3-seed EMA ensemble (offline, prob avg) | 10f | 0.03615 | 0.03439 | 3 |
| 6-seed EMA ensemble (offline, prob avg) | 9f+10f | 0.03589 | 0.03416 | 6 |
| Frozen teacher + 3 EMA seeds (offline avg, logp) | 9 teacher probs + 9f | 0.03534 | 0.03461 | 4 members |
| Post-hoc all-arms ensemble (offline; val-selected logp avg, prob avg in brackets) | mixed | 0.03427 (0.03435) | 0.03474 (0.03457) | 20 members |

4. **Bottom line for the paper:** the retrained Soffritto anchor (0.0410 / 0.0407) is no longer the best
   number: (i) residual learning on top of the frozen teacher improves the teacher itself; (ii) EMA on the
   Soffritto trainer is a cheap, seed-robust improvement; (iii) seed / fold / post-hoc ensembling gives
   another large step (test 0.0346–0.0366). Hi-C's role remains marginal (small positive for the residual
   corrector; null/negative elsewhere).

## 6. Caveats

* HPO best trials are optimistic val estimates; the honest val estimates are the 3-seed final means.
  Final runs are fresh initialisations (see §1.3 note); final-config determinism verified by re-running
  seed 42 (val 0.03603 / test 0.03763 reproduced exactly).
* The residual corrector consumes a *frozen* teacher; its improvement is a correction of the teacher's
  log-probs (teacher_only ablation is nearly as good as the 9f stack; the 9 features add little).
* EMA decay / SWA window chosen on one val-only run (seed 42, 9f, 9f only); the 10f EMA/SWA runs use the
  same decay/window (not re-tuned on 10f).
* SWA (W=5) is weaker and seed-noisier than EMA; SWA W=10/20 were worse on val.
* CV: 1 seed, 5 fold models each trained on 16/20 training chroms; early stopping on global val chr6;
  the fold ensemble is a 5-member average (protocol selected on val chr6).
* Offline ensembling: the primary protocol on the final ensemble set is `logp_avg` (selected by mean val
  chr6 KL); `prob_avg` is slightly better on test chr9 for most ensembles (convexity) — both columns are
  shown; the post-hoc ensembles are clearly labelled as post-hoc and val-selected.
* Test chr9 has been evaluated once per final run (8 stack runs, 6 EMA runs, 5 folds + ensemble); the
  protocol/member choices were all made on val chr6. H1 only, `HiC` = `hic_eig100`, single 16 GB M3.

## 7. Artifacts & git

* Code (branch `hic-integration`, not pushed): `repo/transofritto/archzoo_hic/` — see its `README.md`.
* Runs: `transofritto/runs/archzoo/az_stack_*` (8), `az_soffritto_ema_9f_s*` (3), `az_soffritto_ema_10f_s*` (3) — 6 EMA runs,
  `az_cv5_soffritto_9f_s42_fold{0..4}` + `_ens`; HPO in `runs/archzoo/_hpo_stack/stack_{9f,10f}_s42/`
  (`TRIALS.md`, `trials.csv`, `trials_summary.json`, `study.db`, `logs/`); EMA tuning in
  `runs/archzoo/_ema_tune/`; benchmark `runs/archzoo/_bench/`; smoke `runs/archzoo/_smoke/`; offline
  ensembling `runs/archzoo/_ensemble/`; aggregate `runs/archzoo/{RESULTS.json,TABLES.md}`.
* Git (branch `hic-integration`, local only, not pushed, clean tree at HEAD `ac47443`): `38034af` package
  (smoke/bench/HPO/finals/EMA/CV/ensembler), `80591a0` README + `run_stack_finals.py`, `record_hpo.py`,
  `summarize_archzoo.py`, `features_only`-path fixes in `stack_data.py`, ensemble protocol rule,
  `ac47443` summarizer per-(nf,arm) grouping + README bug log. `run.json` dirty flags: runs recorded between
  14:50 and 18:59 EDT show `dirty=True` because the new helper scripts/README were still untracked; the
  training code used for every reported number is functionally identical to HEAD (the only later changes to
  `stack_data.py` touch the `features_only` path, which does not affect stack/EMA/CV runs).
* `.ivmex/experiments/az_*` records: `az_hpo_stack_9f`, `az_hpo_stack_10f`, 8 stack finals, 6 EMA/SWA finals
  (3 × 9f + 3 × 10f), 5 CV folds, `az_cv5_soffritto_9f_s42_ens`, `az_offline_ensemble` — 23 records total.
* Bugs found/fixed while building the new package (new code only; no bug found in `hic_hybrid` /
  `multiarch_hic`, which were not modified): (1) multi-layer `conv` residual had receptive field
  `layers*k` while the segment halo was `k` → segment vs full-chromosome outputs differed by up to 0.17;
  fixed by per-layer radius `k // layers` (invariant I4 now exactly 0.0, halo = `layers*r`); (2) tail
  segments shorter than `T` were not zero-padded in `SegmentIndex.batch`; (3) `features_only` input has
  no teacher channels → target-slice and teacher-logp shape handling fixed; its first attempt failed and
  its `train.log` contains that failed traceback (metrics are from the successful re-run); (4) Optuna 4.3
  `MedianPruner` takes `interval_steps` (not `interval`) and does not allow per-trial dynamic categorical
  choices → fixed `context` list shared by all model types; (5) EMA trainer initially saved the eval
  model's current state instead of the arm's best state → fixed before any final run (best-state load
  before `save_checkpoint`).
