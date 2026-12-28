# Extended Training Audit — H1 archzoo convergence / HPO + all-cell generalisation readiness

- **What this is:** read-only diagnostic audit (recomputed from saved `metrics.json`, history, `config.json`, `run_meta.json`, HPO `trials.*`, `_ensemble/summary.json`, `teacher_validation/*`, official Soffritto assets). No training, no code or ledger edits. Full machine-readable detail: `transofritto/runs/EXTENDED_TRAINING_AUDIT.json`.
- **Protocol (all H1 numbers):** train chr1–22\{6,9}; train-only scalers; early-stop/select on **val chr6**; **test chr9 scored once**; seeds 42/43/44. Metric KL (`F.kl_div(logp,q,batchmean)`), lower better. 9f = 6 histones + GC + gene_density + 2-stage; 10f = 9f + `HiC` (hic_eig100).
- **References (same protocol):** frozen H1 teacher **0.03687 / 0.03883** (val/test); raw Soffritto retrain 9f **0.03932 ± 0.00102 / 0.04096 ± 0.00219**, 10f **0.03887 ± 0.00098 / 0.04073 ± 0.00171**. Raw control in the EMA runs reproduces the baseline bit-for-bit per seed.
## A. Exactly which configurations beat Soffritto?
### A1 · Core distinct families — 3 seeds, mean ± sd; Δ vs raw baseline (same nf) and Δ vs frozen teacher; better-counts = seeds better

| family | nf | n | val chr6 KL | test chr9 KL | Δ val / Δ test vs raw Soffritto (better) | Δ val / Δ test vs teacher (better) |
|---|---|---|---|---|---|---|
| stack 9f conv (Opt1) | 9f | 3 | 0.03610 ± 0.00007 | 0.03783 ± 0.00018 | -0.00322 / -0.00313 (3/3, 3/3) | -0.00077 / -0.00100 (3/3, 3/3) |
| stack 10f mlp (Opt1) | 10f | 3 | 0.03575 ± 0.00023 | 0.03727 ± 0.00031 | -0.00312 / -0.00346 (3/3, 3/3) | -0.00112 / -0.00156 (3/3, 3/3) |
| Soffritto+EMA0.9999 9f (Opt2) | 9f | 3 | 0.03740 ± 0.00060 | 0.03585 ± 0.00031 | -0.00192 / -0.00511 (3/3, 3/3) | +0.00053 / -0.00298 (1/3, 3/3) |
| Soffritto+EMA0.9999 10f (Opt2) | 10f | 3 | 0.03698 ± 0.00030 | 0.03536 ± 0.00058 | -0.00189 / -0.00537 (3/3, 3/3) | +0.00011 / -0.00347 (1/3, 3/3) |
| TimeMixer raw 9f (Opt4) | 9f | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | -0.00166 / -0.00248 (3/3, 3/3) | +0.00079 / -0.00035 (1/3, 2/3) |
| TimeMixer raw 10f (Opt4) | 10f | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | -0.00153 / -0.00244 (3/3, 3/3) | +0.00047 / -0.00054 (1/3, 2/3) |
| TimeMixer+EMA0.99 9f (Opt4b) | 9f | 3 | 0.03727 ± 0.00074 | 0.03718 ± 0.00039 | -0.00205 / -0.00378 (3/3, 3/3) | +0.00040 / -0.00165 (1/3, 3/3) |
| TimeMixer+EMA0.99 10f (Opt4b) | 10f | 3 | 0.03649 ± 0.00097 | 0.03665 ± 0.00067 | -0.00238 / -0.00408 (3/3, 3/3) | -0.00038 / -0.00218 (1/3, 3/3) |

*All 8 core rows beat the raw Soffritto retrain on both splits, 3/3 seeds. Against the frozen teacher: only the stack family is better 3/3 on both splits; EMA and TimeMixer+EMA beat it on test 3/3 but on val only 1/3 seeds (mean-only); TimeMixer raw beats it on test 2/3 (mean-only) and val 1/3.*
### A2 · EMA-family derivatives (all inherit the EMA gain over raw, but none adds over EMA0.9999) — mean ± sd, paired per seed vs the matching Soffritto+EMA row

| variant (EMA arm) | nf | val chr6 KL | test chr9 KL | vs raw: mean better? (val / test) | Δ vs EMA0.9999: val / test (seeds better) |
|---|---|---|---|---|---|
| Soffritto+SWA5 9f | 9f | 0.03855 ± 0.00104 | 0.03853 ± 0.00089 | yes / yes | +0.00115 / +0.00268 (0/3, 0/3) |
| Soffritto+SWA5 10f | 10f | 0.03742 ± 0.00020 | 0.03791 ± 0.00257 | yes / yes | +0.00044 / +0.00255 (0/3, 0/3) |
| Opt7 entropy 9f EMA | 9f | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | yes / yes | +0.00002 / -0.00024 (1/3, 2/3) |
| Opt7 entropy 10f EMA | 10f | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | yes / yes | -0.00013 / -0.00004 (2/3, 2/3) |
| Opt7 w1 9f EMA | 9f | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | yes / yes | +0.00024 / -0.00020 (1/3, 2/3) |
| Opt7 label_ordinal 10f EMA | 10f | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | yes / yes | -0.00013 / +0.00037 (1/3, 2/3) |
| Opt8A graph 9f EMA | 9f | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | yes / yes | +0.00061 / +0.00058 (0/3, 0/3) |
| Opt8A graph 10f EMA | 10f | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | yes / yes | +0.00062 / +0.00024 (0/3, 0/3) |

*Reading:* SWA5 and Opt8A graph are worse than EMA 0/3 on both splits; the Opt7 EMA arms are ties (|Δ| ≤ 2.4e-4, 1–2/3 seeds). All are *EMA + something*; the EMA-family statement is 'EMA 0.9999 is the gain, extra loss/topology arms do not add'.
### A3 · Ensembles (offline, `_ensemble/summary.json`; point estimates; val-selected protocol `logp_avg`; `prob_avg` in brackets)

| ensemble (n members) | val chr6 KL | test chr9 KL | note |
|---|---|---|---|
| 5-fold chromosome-CV Soffritto 9f (5; single seed) | 0.03621 (0.03641) | 0.03656 (0.03631) | folds alone 0.04174 / 0.04211 — each fold model worse than raw baseline |
| seed ensemble Soffritto 9f raw (3) | 0.03544 (0.03557) | 0.03690 (0.03643) | |
| seed ensemble Soffritto 9f+10f raw (6) | 0.03497 (0.03495) | 0.03631 (0.03577) | |
| seed ensemble EMA 9f (3) | 0.03625 (0.03626) | 0.03474 (0.03459) | |
| seed ensemble EMA 10f (3) | 0.03613 (0.03615) | 0.03444 (0.03439) | |
| seed ensemble EMA 9f+10f (6) | 0.03586 (0.03589) | 0.03429 (0.03416) | best ensemble test mean |
| frozen teacher + EMA 9f seeds (4) | 0.03534 (0.03540) | 0.03461 (0.03456) | |
| teacher + Soffritto 9f+10f raw (7) | 0.03466 (0.03467) | 0.03608 (0.03562) | |
| teacher + Soffritto 9f/10f + stack 9f/10f (13) | 0.03428 (0.03436) | 0.03574 (0.03553) | |
| stack 9f seeds (3) / stack 10f seeds (3) | 0.03603 / 0.03557 | 0.03775 / 0.03714 | stack seeds gain little (same teacher) |
| **POST-HOC** teacher + Soffritto 9f/10f + stack 9f/10f + EMA 9f/10f + CV5 (20) | 0.03427 (0.03435) | 0.03474 (0.03457) | **optimistic by construction** (val-selected member pool) |
### A4 · Other variants that do NOT beat raw Soffritto (or are ablations/controls)

| variant | 9f val/test | 10f val/test | verdict |
|---|---|---|---|
| Opt7 raw losses (entropy λ0.002; wasserstein λ0.1; label_ordinal ε0.03) | 0.03908 / 0.04072; 0.03931 / 0.04137 | 0.03931 / 0.04209; 0.03915 / 0.04186 | ≈ baseline (paired 1–2/3, means within ±0.0004) — not a distinct gain family |
| Opt8A graph smoothing raw (cosine3 K8) | 0.03998 / 0.04087 | 0.03970 / 0.04105 | ≈ baseline; no gain |
| TimeMixer EMA literal 0.9999 (9f only; 10f aborted) | 0.13154 ± 0.00288 / 0.12516 ± 0.00454 | — | mis-scaled negative control (per-step 0.9999 ≈ 830 epochs at 12 steps/epoch) |
| stack ablation teacher_only (s42, conv, teacher log-probs only) | 0.03626 / 0.03793 | — | ≈ 9f stack → gain is local post-processing of the teacher |
| stack ablation features_only (s42, 9f, no teacher) | 0.04456 / 0.04294 | — | ≈ raw Soffritto level |
| GAT tuned (Opt9, 240 ep; cap binding 4/6) | 0.04219 ± 0.00104 / 0.04384 ± 0.00103 | 0.04022 ± 0.00099 / 0.04295 ± 0.00171 | behind all 8 core rows |

**A verdict.** Beating families = 3 distinct ideas: (1) **teacher-stacked residual corrector** (9f conv, 10f mlp) — best val, beats the teacher itself 3/3; (2) **Soffritto + EMA 0.9999** (9f, 10f) — best single test 0.03536; (3) **TimeMixer** from-scratch and **TimeMixer+EMA0.99** — first from-scratch backbones beating raw Soffritto 3/3 both splits. Everything else that beats raw is EMA + nuisance arm. Ensembles are uniformly stronger (0.0342–0.0366 test) but are not single-model claims.
## B. Convergence / optimality + HPO audit of the core families
### B1 · Training setup (from `config.json` / `run_meta.json` / `metrics.json`)

| family | optimizer | lr | wd / reg | batch · seg/chunk · steps/epoch · rows/epoch | cap / patience / minΔ | params | seeds · device · wall/run | concurrency |
|---|---|---|---|---|---|---|---|---|
| stack 9f conv (ctx 8, h64, l3, do 0) | AdamW | 2.449e-3 | wd 2.73e-4 + λ 0.0284 L2-on-δ | 16 seg × 256 bins · 13 · 47,224 | 200 / 30 / 1e-5 | 50,192 | 42/43/44 · mps · 13–14 s | seq. driver (~18 s/run) |
| stack 10f mlp (ctx 4, h256, l1, do 0.1) | AdamW | 6.255e-4 | wd 2.13e-3 + λ 0.00622 | 16 seg × 256 · 13 · 47,224 | 200 / 30 / 1e-5 | 64,272 | 42/43/44 · mps · 15–21 s | seq. driver |
| Soffritto+EMA0.9999 9f / 10f | AdamW + per-step EMA (warmup 1 ep), SWA W=5 | 1e-3 | wd 0.01 | chunk 32 · 1,484 · ~47k | 200 / 30 / 1e-5 | 338,448 / 338,960 | 42/43/44 · mps · 1472–1634 s (33 s/ep) | sequential loop |
| raw Soffritto retrain 9f / 10f | AdamW | 1e-3 | wd 0.01 | chunk 32 · 1,484 | 200 / 30 / 1e-5 | 338,448 / 338,960 | 42/43/44 · mps · 1255–1470 s | sequential |
| TimeMixer raw 9f / 10f (d64 e4 sc3 ma7 S512 ff4 finest res1 do.1) | AdamW, constant lr | 1.799e-3 | wd 0.0939 | batch 8 seg × 512 · 12 · 46,080 | 600 / 60 / 1e-5 | 3,224,720 / 3,224,784 | 42/43/44 · mps 1 thr · 309–630 s (1.3–2.0 s/ep) | 3 MPS procs (1019 s for 6 runs) |
| TimeMixer+EMA0.99 9f / 10f | AdamW + EMA shadow (warmup 1 ep) | 1.799e-3 | wd 0.0939 | same | 600 / 60 / 1e-5 | same | 42/43/44 · mps · 309–558 s | 3 MPS procs |
Stack ablations (s42, same 9f conv config): `teacher_only` 47,312 params, 0.03626 / 0.03793; `features_only` 45,072 params, 0.04456 / 0.04294.

### B2 · Per-seed convergence (from `metrics.json` `history`; arm val-KL series; slope = OLS over the last 10 / 20 epochs in KL/epoch ×1e5; + = worsening at stop)

| family (arm) | ep run / best (s42, s43, s44) | cap bind | best val (s42/43/44) | test (s42/43/44) | val@last (s42/43/44) | slope10 (×1e-5) | slope20 |
|---|---|---|---|---|---|---|---|
| stack 9f conv | 57/27 · 61/31 · 66/36 | 0/3 | 0.03603 0.03618 0.03610 | 0.03763 0.03791 0.03796 | 0.03660 0.03647 0.03653 | +0.8 +0.0 +0.7 | +0.4 +0.0 +1.9 |
| stack 10f mlp | 110/80 · 66/36 · 85/55 | 0/3 | 0.03549 0.03592 0.03583 | 0.03748 0.03740 0.03691 | 0.03631 0.03598 0.03646 | +1.2 +0.4 +3.2 | +1.9 -0.3 +0.5 |
| · teacher_only (s42) | 67/37 | 0/1 | 0.03626 | 0.03793 | 0.03643 | -0.2 | +0.3 |
| · features_only (s42) | 96/66 | 0/1 | 0.04456 | 0.04294 | 0.05131 | +36.6 | -3.6 |
| Soffritto+EMA0.9999 9f | 47/23 · 45/22 · 42/20 | 0/3 | 0.03682 0.03735 0.03802 | 0.03590 0.03613 0.03552 | 0.03968 0.04321 0.04394 | +3.4 +23.4 +21.0 | +11.1 +28.9 +29.3 |
| Soffritto+EMA0.9999 10f | 47/21 · 45/20 · 46/21 | 0/3 | 0.03732 0.03673 0.03689 | 0.03603 0.03494 0.03512 | 0.04271 0.04240 0.04155 | +19.3 +12.9 +13.3 | +22.4 +24.9 +20.2 |
| raw Soffritto 9f (control) | 47/17 · 45/15 · 42/12 | 0/3 | 0.03821 0.03952 0.04022 | 0.04230 0.03843 0.04214 | 0.04308 0.05191 0.04824 | -26.9 +25.9 -35.7 | -21.1 +20.4 -17.7 |
| raw Soffritto 10f (control) | 47/17 · 45/15 · 46/16 | 0/3 | 0.03936 0.03775 0.03951 | 0.04270 0.03957 0.03993 | 0.04468 0.04760 0.05313 | -0.9 +25.4 +11.7 | -7.5 +4.9 +25.2 |
| TimeMixer raw 9f | 373/313 · 266/206 · 256/196 | 0/3 | 0.03658 0.03771 0.03870 | 0.03947 0.03767 0.03829 | 0.04042 0.04310 0.03952 | +20.9 +29.9 -20.7 | +1.2 +4.9 -7.8 |
| TimeMixer raw 10f | 246/186 · 251/191 · 252/192 | 0/3 | 0.03791 0.03662 0.03748 | 0.03820 0.03779 0.03889 | 0.04005 0.03957 0.03801 | -4.1 -15.3 -10.3 | +5.6 +1.5 +1.4 |
| TimeMixer+EMA0.99 9f | 373/336 · 266/209 · 256/225 | 0/3 | 0.03653 0.03727 0.03800 | 0.03680 0.03759 0.03715 | 0.03699 0.03828 0.03824 | +2.1 +5.4 -4.0 | -0.8 -2.5 -1.5 |
| TimeMixer+EMA0.99 10f | 246/228 · 251/225 · 252/228 | 0/3 | 0.03705 0.03537 0.03704 | 0.03601 0.03735 0.03660 | 0.03733 0.03617 0.03706 | +2.5 +0.1 -5.0 | +1.1 +3.2 -1.3 |

Reload delta `val_reload_check_abs_delta = 0.0` for all 32 runs in this table (saved best checkpoint re-evaluated == selection value). Early stop is always the binding stopper (cap binding = false everywhere in the final runs): `epochs_run − best_epoch` = 30 exactly for stack and raw Soffritto, 60 for TimeMixer, and **30 on the raw arm for every Soffritto-EMA run / 60 raw arm for every TimeMixer-EMA run** (see below).
### B2 verdict — did each family reach an optimal minimum?
- **Stack (9f conv, 10f mlp): YES, local minimum reached.** Stopped by patience 30 with a flat last-10 slope (+0.0…+3.2e-5/epoch); best epoch 27–80 of 57–110; val@last 1–7e-4 above best. Cap 200 never binds. Limits: (a) the 10f HPO winner ate its 120-epoch trial cap (epochs_run 120, best 85) → selection was at a truncated budget; (b) HPO top-10 trials lie in 0.03588–0.03605 (single-seed val noise) → the 'best' config is not distinguishable from ~10 rivals; (c) the 9f final is conv and the 10f final mlp (HPO picked different model types) → 10f−9f is confounded with architecture.
- **Soffritto+EMA0.9999: minimum reached but the stop rule is mismatched.** The EMA arm's own val-KL reaches its minimum at epoch 20–23 of 42–47 and then degrades (last-10 slopes +1e-4…+2.3e-4/epoch; val@last 0.0027–0.0059 above its min). Early stopping in `train_ema_soffritto.py` is driven by the **raw** arm (`epochs_run − best_epoch_raw = 30` in all 6 runs), and the EMA checkpoint is its own best-val one — so the EMA min is not truncated, the best checkpoint survives. Caveats: decay 0.9999 is the grid *maximum* (unbracketed), tuned on 1 seed-42/9f run; 10f reuses it; no backbone HPO.
- **TimeMixer raw: NOT clearly optimal at the HPO stage; final stage early-stopped flat.** Finals: patience 60 binds, cap 600 not binding; slopes at stop between −2.1e-4 and +3.0e-4 (flat/noisy). But the HPO/confirm stage was budget-limited: trial cap 120 binding for **13/18 complete trials incl. the winner** (t03 best ep 115/120); the 300-ep confirm re-ranked the top configs (rank-3 f02 0.03762 beat rank-1 t03 0.03814; both still cap-binding); final seed-42 9f kept improving 0.03762@278 → 0.03658@313 of 373. So TimeMixer numbers are a budget-limited lower bound; a longer-budget HPO/confirm is the missing step.
- **TimeMixer+EMA0.99: flat at stop** (slopes −5e-5…+5e-5). EMA min at ep 209–336, i.e. 18–57 epochs before run end (patience 60 on the raw arm). Decay tuned on one seed-42 9f 3-value sweep (0.98: 0.03774, 0.99: 0.03786, 0.995: 0.03808; 0.99 chosen though 0.98 was 1.2e-4 better — pre-registered 'data-normalized 0.9999' argument). Literal 0.9999 is a mis-scaled negative control.
### B3 · HPO audit (per family)

| family | study dirs | launched / complete / pruned / failed | trial budget | cap-bound | best trial (val@ep, run) | search space sampled | 9f & 10f tuned separately? | test split built? | final vs HPO |
|---|---|---|---|---|---|---|---|---|---|
| stack 9f conv | `_hpo_stack/stack_9f_s42` | 45 / 19 / 26 / 0 (1152 s) | 120 ep, pat 40, MedianPruner(startup 8, warmup 40, int 10) | 1/19 complete | #29: 0.03588 @57, run 97 (conv ctx8 h64 l3 do0 lr 2.45e-3 wd 2.7e-4 λ 0.0284) | model_type {conv,mlp,bilstm}; ctx {0,4,8,16,32,64}; hidden {32,64,128,256}; layers {1,2,3}; dropout {0,0.1}; lr 1e-4–5e-3 log; wd 1e-4–1e-1 log; λ 1e-3–3 log; complete by type 6 conv/6 mlp/7 bilstm | **yes** (separate study) | no (`test_chroms: []`) | final = HPO #29 exactly (3-seed val 0.03610) |
| stack 10f mlp | `_hpo_stack/stack_10f_s42` | 45 / 22 / 23 / 0 (1248 s) | same | 3/22 complete | #38: 0.03545 @85, run 120 (mlp ctx4 h256 l1 do0.1 lr 6.25e-4 wd 2.13e-3 λ 0.00622) — ate the cap | same space; complete 10 mlp / 9 bilstm / 3 conv | yes | no | final = HPO #38 (3-seed val 0.03575) |
| Soffritto+EMA | `_ema_tune/az_ema_tune_9f_s42` (val-only, seed 42, 9f, 1993 s, ran 47 ep) | n/a — no Optuna | 200 ep / pat 30 | 0 | raw 0.03821; ema 0.99→0.03724, 0.999→0.03726, 0.9995→0.03729, **0.9999→0.03682**; swa5 0.03759, swa10 0.03790, swa20 0.03825 | **one trajectory, 4 decays × 3 SWA windows, 1 seed, 9f only** | no — 10f reuses 0.9999 / W=5 | no (`val_only=True`) | chosen = 0.9999/SWA5, applied to both nf |
| TimeMixer raw | `_opt34_hpo/timemixer_9f` (2 workers) + `timemixer_9f_confirm` (4 fixed configs, 300 ep, 3 workers) | 21 / 18 / 0 / 0 (3 in-flight killed) | 120 ep, pat 30, no pruner; confirm 300 ep / pat 60 | **13/18** trials; confirm 2/4 | HPO: t03 (`d64 e4 sc2 …`) 0.04003 @115/120; confirm: f02 (`d64 e4 sc3 ma7 S512 ff4 finest res1 do.1`) 0.03762 @278/300 | d_model {32,64,96,128}; e_layers {1..4}; n_scales {2,3,4}; moving_avg {7,15,25,51}; seg_len {256,512}; d_ff_factor {1,2,4}; head {sum,finest}; residual {F,T}; dropout {0,0.1}; lr 3e-4–6e-3; wd 1e-4–1e-1; fixed batch 8, downsample 2, layer_norm F | **no** — 10f reuses 9f config | no | final = confirm winner f02 (HPO rank 3), 600 ep / pat 60 |
| TimeMixer+EMA0.99 | `_opt5_hpo/timemixer_ema_tune` (3 val-only runs: d=0.98/0.99/0.995) | 3 runs (not trials) | 320 ep / pat 45 (early stop at 232) | 0/3 | raw 0.03822; ema 0.98→0.03774, 0.99→0.03786, 0.995→0.03808 | 3 decays × 1 seed (42) × 9f | no — reused for 10f | no | chosen 0.99 (not sweep winner), applied both nf |

**Candid HPO verdict.** Not 'proper' HPO for optimality claims: (i) everything is **single-seed, val-chr6 only** (seed 42) → the top-10 stack trials differ by < val noise; (ii) **Soffritto backbone hyperparameters were never searched** (hidden 64 / layers 4 / lr 1e-3 / wd 0.01 / batch 32 fixed by `ARCH_DEFAULTS` for retrained baseline and EMA arms) → 'beats raw Soffritto' is **not** a tuned-vs-tuned comparison, while stack (2×45 trials) and TimeMixer (18+4) *were* val-tuned; (iii) the **EMA decay/SWA tuning is a single run/seed/small 4×3 grid** whose winner sits on the grid boundary (0.9999), and the raw arm — not the EMA arm — drives early stopping; (iv) **TimeMixer's HPO trial cap (120 ep) was binding** for most trials including the winner, the confirm at 300 re-ranked the top configs, and 10f never had its own search; (v) **confounds**: stack 9f conv vs 10f mlp (architecture), TimeMixer 10f reuses 9f config, TimeMixer literal-0.9999 is a mis-scaled control, EMA decay 0.99 chosen vs a better-scoring 0.98.
**Specific missing searches to fix it:** (1) matched-family stack pair (9f vs 10f within conv and within mlp, 3 seeds); (2) stack HPO top-8 re-run at 300 ep/pat 60 and at a 2nd seed; (3) TimeMixer HPO at ≥300–400 ep trial cap + a targeted search around f02 (n_scales 3–4, d_model 64–96, lr 1–3e-3, wd 1e-2…1e-1) and a separate 10f confirm; (4) EMA grid bracketing 0.9999 (0.9999, 0.99995, 0.99999) × SWA {3,5,8} × ≥2 seeds, early-stop on max(raw, EMA); (5) Soffritto backbone HPO for the baseline (hidden {32,64,128} × layers {2,3,4} × lr × wd, ~12–20 trials at ~60 ep val-only); (6) LR schedule / warmup / grad-clip untested in every family (constant LR everywhere); (7) TimeMixer EMA decay grid on 2 seeds.
### B4 · Baseline / control summary

| control | nf | val chr6 / test chr9 (mean) | best epochs (s42/43/44) | ep run / cap | cap binding |
|---|---|---|---|---|---|
| raw Soffritto retrain (multiarch) | 9f | 0.03932 / 0.04096 | 17/15/12 | 47/45/42 of 200 | 0/3 |
| raw Soffritto retrain (multiarch) | 10f | 0.03887 / 0.04073 | 17/15/16 | 47/45/46 of 200 | 0/3 |
| frozen H1 teacher (intra ckpt, 64/4) | 9f | 0.03687 / 0.03883 | — | — | — |
| GAT tuned (Opt9, 240 ep) | 9f / 10f | 0.04219 / 0.04384 · 0.04022 / 0.04295 | not extracted | 240 ep | 4/6 |
| TimeMixer literal EMA 0.9999 (mis-scaled control) | 9f | 0.13154 / 0.12516 | 194/241/202 | 373/266/256 of 600 | 0/3 |
## C. All-cell generalisation asset inventory (LOCLO = leave-one-cell-line-out; LOCO = leave-one-chromosome-out)
### C1 · Data — `transofritto/data/{cell}_genomic_hic.csv`

| cell | rows | n chroms | rows/chrom (min–max) | train rows (1..N\{6,9}) | val chr6 | test chr9 | NaN / Inf | HiC columns |
|---|---|---|---|---|---|---|---|---|
| H1 | 52770 | 22 (1–22) | 682–4631 | 47224 | 3342 | 2204 | 0 / 0 | HiC, HiC_locoe50, HiC_eig250, HiC_insul50, HiC_eig50 |
| H9 | 52773 | 22 (1–22) | 683–4631 | 47227 | 3342 | 2204 | 0 / 0 | HiC, HiC_locoe50, HiC_eig250, HiC_eig50 |
| HCT116 | 52591 | 22 (1–22) | 683–4631 | 47107 | 3282 | 2202 | 0 / 0 | HiC, HiC_locoe50, HiC_eig250, HiC_eig50 |
| mESC | 43121 | 19 (1–19) | 1007–3753 | 38396 | 2655 | 2070 | 0 / 0 | HiC, HiC_locoe50, HiC_eig250, HiC_eig250m, HiC_insul50, HiC_eig50 |
| mNPC | 43123 | 19 (1–19) | 1007–3753 | 38398 | 2655 | 2070 | 0 / 0 | HiC, HiC_locoe50, HiC_eig250, HiC_eig250m, HiC_insul50, HiC_eig50 |

- Columns: `chrom, date, H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, gene_density, 2-stage, target_1..target_16`, + HiC variants. Targets: every row sums to 1.000 exactly (min = max = mean), min value 0.0 → no NaN/Inf anywhere (numeric). The 9 teacher cols + 16 targets are value-identical to the official npz arrays (max abs diff ~4e-15 spot-checked H1, mESC).
- **Chr6 and chr9 exist in all 5 cells.** Human: 22 chroms (1–22); mouse (mESC, mNPC): 19 chroms (1–19). The official LOCLO chrom filter 'drop 20–22 for mouse' is a no-op (mouse has none).
- **Oddities:** H9 has **no `HiC_insul50`** column (31 cols); mESC/mNPC carry an extra **`HiC_eig250m`**; **H9 HiC (eig100) on chr21 is unreliable** (r(2-stage)=0.055, anti-correlated with eig250 −0.27; H9 chr9/chr19 weaker; H9 is KR-normalised not 4DN-ICE) → mask chr21 or use `HiC_eig250` for that chrom; H9 chr1 4511 vs H1 4509, chr22 683 vs 682; HCT116 slightly shorter chr 1/3/4/5/7/8/13/14/16/17/19; mouse `date` starts at 2,950,000 (different coordinate origin; unused as a feature).
- **`repo/GAT/data/*_features|labels.npz` are byte-identical (sha256 + element-equal) to `/Users/ozgun/Downloads/Soffritto-main 2/data/`** for all 5 cells; keys are chrom strings `'1'..'22'` (human) / `'1'..'19'` (mouse); features [L,9], labels [L,16]; per-chrom shapes equal the CSV per-chrom counts.
- **Rows for the new protocols:** 5-cell intra train rows ≈ H1 (0.81–1.00×). **LOCLO pooled 4-cell train** = 171,128 (out H1) / 171,125 (out H9) / 171,245 (out HCT116) / 179,956 (out mESC) / 179,954 (out mNPC) = **3.62–3.81× H1**; LOCLO val (4 cells chr6) = 11,934 / 11,934 / 11,994 / 12,621 / 12,621 rows; LOCLO test = held-out cell chr9 (2,204 / 2,204 / 2,202 / 2,070 / 2,070). LOCO per-fold train rows ≈ 0.89–0.96× H1 (all chroms minus outer test minus val chrom).
### C2 · Official Soffritto weights — all load with `torch.load(map_location='cpu')`; dims inferred from state_dict (+ hp json agree)

| file (Downloads/…/trained_models) | bytes | sha256[:16] | in → out | hidden / num_layers | params |
|---|---|---|---|---|---|
| H9_intra_cell_line_model.pth | 5339555 | 710bf59bfef56acf | 9 → 16 | 128 / 4 | 1332240 |
| HCT116_intra_cell_line_model.pth | 1364287 | a904382e4429609c | 9 → 16 | 64 / 4 | 338448 |
| mESC_intra_cell_line_model.pth | 359707 | 50d194f6e75dcc12 | 9 → 16 | 32 / 4 | 87312 |
| mNPC_intra_cell_line_model.pth | 103231 | afecd94e98e16bb1 | 9 → 16 | 16 / 4 | 23184 |
| H1_left_out_model.pth | 257039 | 81e100a254ca9311 | 9 → 16 | 32 / 3 | 62224 |
| H9_left_out_model.pth | 1364323 | 194edd4051f668d5 | 9 → 16 | 64 / 4 | 338448 |
| HCT116_left_out_model.pth | 257039 | 1e0546e01a32d46c | 9 → 16 | 32 / 3 | 62224 |
| mESC_left_out_model.pth | 256955 | 8dfa6b3154b3db3f | 9 → 16 | 32 / 3 | 62224 |
| mNPC_left_out_model.pth | 964687 | 47f0b20dd0c09ee7 | 9 → 16 | 64 / 3 | 239120 |
| **H1_intra** (project copy `data/teachers/H1_intra_cell_line_model.pth`; NOT in Downloads) | 1364323 | 8cb05dd731dbf15f | 9 → 16 | 64 / 4 | 338448 |

- H1 intra project copy == `runs/teacher_validation/H1_intra_cell_line_model.pth` (git-recovered provenance copy, same sha256); the official Downloads folder has **no H1 intra** file. H1 left-out: `runs/teacher_validation/H1_left_out_model.pth` sha 81e100a254ca9311 == official `H1_left_out_model.pth`. One `*_hyperparameters.json` per checkpoint (hidden_size/num_layers) matches the inferred dims.
### C3 · Official baseline metrics — `repo/soffritto/predictions/`

- Files: `{H1,H9,HCT116,mESC,mNPC}_chr9_pred_intra_cell_line.npy` + `_true.npy` (5+5; shapes 2204/2204/2202/2070/2070 × 16). Recomputed chr9 KL (project metric, probabilities → KL(q‖p) batchmean): **H1 0.03883 · H9 0.06082 · HCT116 0.05044 · mESC 0.03875 · mNPC 0.05115** — identical to the teacher-validation refs; `log(p)` with clip 1e-8, renormalised p, and per-row KL all agree to 5 decimals (eps immaterial here). These are also the official intra chr9 baselines — the direct comparison target for the 5-cell intra study.
- **No LOCLO predictions exist anywhere** (project or Downloads). Only refs: H1_left_out 0.1915 and H9_left_out 0.1339 — computed in `teacher_validation` with the *per-cell* train-chrom scaler, **not** the official pooled 4-cell LOCLO scaler → not the official LOCLO numbers. HCT116/mESC/mNPC left-out are unvalidated. Missing: chr9 (and chr6) inference from the 5 left-out checkpoints under the **global pooled 4-cell scaler** (official `utils.load_data_leave_one_cell_line_out_prediction` does exactly that: StandardScaler fit on the concatenated 4-cell train chroms). Flag: official `LOCO_soffritto.py` uses a different eps convention (per-sample Σq·log(q/p) with +1e-8) — use the project KL for new comparisons and note the difference.
### C4 · Teacher availability for the stack

| protocol | what exists | hidden / layers | status |
|---|---|---|---|
| Intra (per cell) | 5 official intra ckpts: H1 `data/teachers/H1_intra…`, H9/HCT116/mESC/mNPC in Downloads | 64/4 · 128/4 · 64/4 · 32/4 · 16/4 | in `TEACHER_REGISTRY`; validated val chr6 / test chr9: H1 0.03687/0.03883, H9 0.04379/0.06082, HCT116 0.06374/0.05044, mESC 0.04706/0.03875, mNPC 0.05116/0.05115 |
| LOCLO (per left-out cell) | 5 official `*_left_out_model.pth`: H1 in `runs/teacher_validation/`, other 4 Downloads | H1 32/3 · H9 64/4 · HCT116 32/3 · mESC 32/3 · mNPC 64/3 | **not registered** (only H1/H9 as 'LOCLO reference' in `validate_teachers.build_jobs`); usable as frozen teachers for a LOCLO stack once registration + pooled-scaler validation exists |
| LOCO (per fold) | **none** | — | **must retrain a teacher per outer fold without the held-out chromosome** — the intra teacher was trained on all 21 non-6/9 chroms and has seen every candidate outer-test chr → using it leaks. Per-fold teacher also needs its own val-chrom validation |

- Scaling: `teacher_validation` uses `teacher_scaling='standard'` = z-score fit on that cell's train chroms (DEFAULT 1..22\{6,9}); it also reports `raw`. For LOCLO the teacher input must be scaled with the **pooled 4-cell global scaler** (official rule) — otherwise teacher-stack and baseline both become mismatched. `hic_hybrid.validate_teachers` can evaluate any (cell, test_chrom) and accept `--data_csv_template`, but cannot do pooled multi-cell scaling or custom train-chrom sets, and its job list is hardcoded. For stack, `load_stack_teacher(cell)` → `TEACHER_REGISTRY` only (intra); `--teacher_ckpt/--teacher_hidden/--teacher_layers` exist on `stack_train.py`.
### C5 · Runtime / scale estimates (measured H1 numbers are from saved metrics & `_bench/*.md`; new-protocol numbers are ESTIMATES)

| task (per run) | measured H1 s/epoch | run wall | peak RSS (MPS driver) | concurrency note |
|---|---|---|---|---|
| stack residual | 0.12–0.15 s (+val 0.03–0.08 s) | 13–21 s | 656–668 MB (1.25 GB driver baseline) | sequential ~18–25 s/run incl. start-up |
| Soffritto raw or +EMA | 26–33 s | 1255–1634 s (42–47 ep) | 1515–1813 MB (171 MB) | sequential loops; no multi-proc bench |
| TimeMixer raw or +EMA | 1.25–2.0 s | 309–630 s (246–373 ep) | 894–1036 MB (443–467 MB) | 3 MPS procs: 6 runs in 1019 s (0.28 h); bench 0.43→0.34 s/ep aggregate ×3 (1.3×) for this config, up to 1.8× for smaller TM configs |

**Concurrency guidance (safe):** TimeMixer → 3 concurrent MPS procs (memory ≈ 1.3–1.5 GB RSS + ~0.45 GB driver each); Soffritto BiLSTM is the heavy case (1.7–1.9 GB RSS, 33 s/ep) → sequential or at most 2 concurrent (unverified); stack is tiny but every process reserves ~1.25 GB MPS driver baseline → don't fan out dozens. CPU dispatch is only favourable for xLSTM (not a core family). All scaling below is on train rows (main axis); epochs assumed similar or slightly higher for bigger pools.

| protocol | rows vs H1 | stack | TimeMixer | Soffritto raw+EMA |
|---|---|---|---|---|
| (a) 5-cell intra, 5 cells × 2 nf × 3 seeds = 30 runs | 0.81–1.00× | ~10 min | 2.5–5 h compute → 1–2 h wall @3 | 12–13 h → 7–9 h wall @2 |
| (b) LOCLO, 5 folds × 2 nf × 3 seeds = 30 runs, pooled 4-cell | 3.62–3.81× (171k–180k) | 45–75 min | 10–25 h compute → 4–8 h wall @3 | 35–50 h sequential → 20–30 h wall @2 |
| (c) LOCO, human 22 folds × 3 seeds × 2 nf = 132 runs | 0.89–0.96× | ~1 h (+ 66 per-fold teachers = 22–33 h) | 11–22 h compute → 4–8 h wall | 44–66 h sequential → 25–35 h @2 |

**Feasibility flag:** a full **5-cell × 22-fold × 3-seed × 2-nf × 3-family** sweep (plus per-fold teachers for the stack) is **not feasible** in reasonable wall time (~hundreds of h, dominated by the Soffritto family and the fold-teacher retrains). Feasible scoped protocols: (i) 5-cell intra as above (~1 day, no per-cell HPO — transfer H1 configs); (ii) LOCLO 5 folds × 3 seeds × 2 nf (~1.5 days; or 1–2 seeds + official baseline inference); (iii) LOCO **H1 only, 1 seed, 2 nf, 8 pre-registered outer folds (1,2,5,8,13,16,19,22)** → stack 0.3 h + TM 1.5–3 h wall + Soffritto EMA 6–10 h + fold-teachers 3.4 h ≈ 12–15 h; extend to 22 folds for stack+TM only (~1 h + 3–5 h).
### C6 · Code-readiness audit (read-only; which code must be generalised)

| where | what blocks arbitrary cells / protocols |
|---|---|
| `hic_hybrid/data.py` | module defaults `DEFAULT_TRAIN_CHROMS = 1..22\{6,9}`, `VAL=[6]`, `TEST=[9]` (human only). Every archzoo trainer defaults to them → must pass per-cell lists for mouse (1–19\{6,9}); `build_full_chrom_arrays` raises on absent chroms (fails fast) |
| `multiarch_hic/data.py` (builders) + `hic_hybrid/data.py` | **single `csv_path`** → no multi-cell pooled builder. LOCLO needs: 4 CSVs, per-(cell,chrom) keys, **one global scaler fit on concatenated train rows**, per-cell val chr6 & held-out cell chr9 |
| all trainers (`train_ema_soffritto.py`, `train_fullchrom_seq.py`, `stack_train.py`, `cv5_soffritto.py`) | `val_chrom = cfg['val_chroms'][0]` → only the first val chrom is evaluated/early-stopped. LOCLO val = chr6 of 4 training cells → multi-cell/multi-chrom val + aggregate early-stop needed |
| `stack_data.py` / `stack_train.py` | teacher input T is z-scored by the single-CSV train-chrom scaler → LOCLO needs pooled-scaler T; LOCO needs a per-fold teacher ckpt (`--teacher_ckpt/hidden/layers` exist but no fold driver). `load_stack_teacher(cell='H1')` default |
| `hic_hybrid/paths.py` TEACHER_REGISTRY | only 5 intra teachers; no left-out (LOCLO) entries; absolute Downloads path; H1 intra is a local copy |
| `train_fullchrom_seq.py` / `timemixer_hic.py` | takes `--cell/--data_csv` (ok), but `arch_config` fixed per run and val single-chrom; TimeMixer forward is row-independent per segment (fine for any cell), `hic_col` choices are `HiC, HiC_eig50, HiC_eig250, HiC_locoe50` → `HiC_insul50` / `HiC_eig250m` not selectable; no cell-aware chrom defaults |
| `ensemble_offline.py` | hardcoded `load_stack_teacher('H1')`; `--csv` default H1; H1 run-dir globs |
| `tune_stack.py`, `tune_opt34.py`, `record_*.py` | `val_chroms=[6]` hardcoded; record strings hardcode `H1_genomic_hic.csv`, `chr1..22`; tune functions take no `--cell` |
| `hic_hybrid/validate_teachers.py` | can score any (cell, test_chrom) with per-cell standard/raw scaling; cannot do pooled scaling or custom train chroms; job list only 5 intra + H1/H9 left-out |
| `repo/soffritto` official LOCO scripts | `LOChromOut_CV_train.get_available_chroms` → human 1..21 (chr22 dropped), mouse 1..19; `LOCO_soffritto.py` → human range(1,23), mouse range(1,21) = 1..20 (**chr20 missing in mouse npz → KeyError**), hardcoded `/Users/ozgun/DataspellProjects/...` defaults; references `./transofritto/data/raw/{cell}_features.npz` (not present). **Do not reuse without fixing** |
| Hi-C column handling | H9 has no `HiC_insul50`; H9 chr21 eig100 flagged unreliable (needs mask or eig250); mESC/mNPC extra `HiC_eig250m`. `HIC_COL_CHOICES` misses insul50/eig250m |
| verified OK | 5 CSVs share the same 9f columns/order; SoffrittoBiLSTM state-dict names match official ckpts (strict load verified); `load_teacher` loads arbitrary (ckpt, hidden, layers); explicit chrom lists work for mouse once passed |
## D. Recommended scoped experiments (advice only; hours are estimates)

**D1 · Extended H1 + proper HPO (≈4–6 h wall, no new Soffritto runs strictly required)**
- **Stack matched pair:** re-run the top-8 configs per nf (conv & mlp × 9f & 10f) at 300 ep / pat 60 seed 42, then 3-seed finals of 9f-conv vs 10f-conv and 9f-mlp vs 10f-mlp (~2–3 min total) → de-confounds the 9f→10f delta. Also report top-k paired deltas (HPO noise < 2e-4).
- **TimeMixer HPO v2:** 20–30 trials around the confirm winner at ≥300–400 ep trial cap (non-binding: ≥2× observed best epoch), d_model 64–128, n_scales 3–4, seg_len 512, lr 1–3e-3, wd 1e-2…1e-1, dropout {0,0.1}, residual True, head finest/sum; then 3-seed finals for 9f *and* a separately confirmed 10f config (≈1.5–2 h wall @3 MPS procs).
- **TimeMixer EMA:** decay {0.985, 0.99, 0.995, 0.997} × seeds {42,43} 9f (320 ep, early-stop on the EMA arm or patience on both) ≈ 2 h; choose decay by mean val. Keep literal-0.9999 as the documented control.
- **Soffritto+EMA:** 3-seed tuning run of the decay grid, bracketing 0.9999 → {0.9995, 0.9999, 0.99999}; SWA {3,5,8}; early-stop on max(raw, EMA); tune 10f separately or confirm reuse (≈2–3 h: 3–4 runs × 33 min).
- **Soffritto backbone HPO (baseline fairness):** 12–20 trials over hidden {32,64,128} × layers {2,3,4} × lr {3e-4,1e-3,3e-3} × wd {1e-6,1e-2} at ~60 ep val-only (≈1–2 h, 2 concurrent) → 3-seed finals of the best baseline; then restate EMA/stack gains vs a tuned baseline.
- *Optional:* bootstrap 95% CIs on the paired per-seed deltas (no training).

**D2 · 5-cell intra-cell-line (≈1 day)** — baseline = published official intra checkpoints (chr9 KL above, already validated) **and** the same-protocol raw Soffritto retrain, which is free as the raw arm inside each EMA run. 3 families × 5 cells × 2 nf × 3 seeds = 30 runs each: stack ~10 min, TimeMixer 1–2 h wall, Soffritto raw+EMA 7–9 h wall (@2). **HPO: transfer H1 configs (no per-cell HPO)**; optional val-only re-tune of the top-2 stack configs per cell only if budget. Pass per-cell chroms (mouse 1–19\{6,9}); mask H9 chr21 HiC or use `HiC_eig250` there.

**D3 · LOCLO (≈1.5–2 days)** — protocol as Soffritto: pool the 4 training cells (train chroms 1–22\{6,9} human, 1–19\{6,9} mouse → 171k–180k rows), **one global pooled StandardScaler**, val = chr6 of the 4 training cells (aggregate, ~12k rows), test = left-out cell chr9 once; 2 nf, seeds 42/43/44. Baseline = official `*_left_out_model.pth` **chr9 inference under the pooled scaler first** (~0.5 h; do not quote the 0.1915/0.1339 per-cell-scaler refs as LOCLO). Stack teacher = the left-out checkpoint of the held-out cell (register it). **HPO: none per fold** (transfer H1 configs; optionally one val-only re-tune on one pooled fold). Estimates: stack 1 h, TimeMixer 4–8 h wall, Soffritto raw+EMA 20–30 h wall. Time-box: 1 seed (42) for all 5 folds + 3 seeds for the held-out H1 fold only.

**D4 · LOCO (≈12–15 h scoped; full sweep infeasible)** — per cell and outer fold t: train = all chroms minus {t, val_chrom(t)}, val_chrom(t) = 6 if t ≠ 6 else 5 (pre-registered), outer test = t scored once, scaler fit on the fold's training chroms only. **Teacher handling: the intra teacher leaks (saw every chrom) → retrain a Soffritto BiLSTM per fold without t (fixed 64/4, lr 1e-3, wd 0.01, 200 ep/pat 30), one teacher per fold, validate on val_chrom(t); share it for 9f/10f stack arms.** Cells/seeds: H1 first (human; 22 folds), one mouse cell (mESC) later; seed 42 for all folds + 42/43/44 for the pre-registered 8-fold subset. **HPO: none per fold** (inherit the H1 intra configs). Scoped estimate (H1, 1 seed, 2 nf, folds {1,2,5,8,13,16,19,22}): stack 0.3 h + TM 1.5–3 h wall + Soffritto EMA 6–10 h + fold-teachers 3.4 h ≈ 12–15 h; then extend to 22 folds for stack+TM only.

**Blockers / open flags:** (1) no LOCLO predictions or official LOCLO numbers exist — need inference from the 5 left-out ckpts under the pooled scaler; (2) LOCO teacher-stack needs per-fold teacher retraining (cost multiplier); (3) official LOCO scripts have chrom-list bugs and hardcoded paths — do not reuse blindly; (4) HPO asymmetry (baseline never tuned; single-seed val-only HPO); (5) stack 9f/10f architecture confound; (6) TimeMixer HPO cap-bound → numbers are a lower bound; (7) EMA decay grid unbracketed (0.9999 max), TimeMixer EMA 0.99 chosen over better-scoring 0.98; (8) H9 chr21 Hi-C unreliable; (9) all test numbers are one chromosome (chr9) × 3 seeds — descriptive, not formal tests.
