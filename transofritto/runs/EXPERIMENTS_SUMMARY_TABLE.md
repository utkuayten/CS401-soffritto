# Transofritto Hi-C — Experiments Summary Table

**Scope:** H1 cell line, honest protocol, project start → end (M1–M15: prior trials M1–M10 + `archzoo` options 1–10).
**Metric:** KL, **lower is better**. Values are **3 seeds (42/43/44) mean ± sample sd** unless marked `1 seed` / `HPO val` / `1 seed s42`.
**Source of truth:** saved `metrics.json`, `config.json`, `run_meta.json` and the reports under `transofritto/runs/` (nothing hand-entered; rounding only). Master report: `transofritto/runs/MASTER_EXPERIMENTS_REPORT.md`.
**Short names:** `9f` / `10f` features, `T` teacher-history, `eig50` native 50 kb eigenvector (definitions in §2). `val` = chr6, `test` = chr9.

---

## 1. Compact master results table

### 1.1 Reference (same H1 honest protocol, full-chromosome)

| Reference | In | val chr6 KL | test chr9 KL |
|---|---|---|---|
| Frozen Soffritto teacher (full-chrom) | 9f | 0.03687 | 0.03883 |
| Raw Soffritto, retrained (multiarch, full-chrom) | 9f | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 |
| Raw Soffritto, retrained (multiarch, full-chrom) | 10f | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 |

Frozen teacher per cell (full-chrom forward, own-cell 9 columns; val chr6 / test chr9):
H1 **0.03687 / 0.03883** · H9 0.04379 / 0.06082 · HCT116 0.06374 / 0.05044 · mESC 0.04706 / 0.03875 · mNPC 0.05116 / 0.05115.

### 1.2 Prior trials (M1–M10), main H1 rows

| Implementation / variant | In | Protocol / HPO / seeds | val chr6 KL | test chr9 KL | Note |
|---|---|---|---|---|---|
| HiCHybrid (Informer + frozen LSTM-teacher decoder) · H1 no-HiC | 9f | Optuna 30 trials (6 ep) → trial-15 config; 15 ep / pat 3; 32-bin; 3 seeds | 0.06210 ± 0.00064 | 0.06401 ± 0.00238 | baseline (1.6–1.7× teacher) |
| HiCHybrid · H1 +HiC eig100 | 10f | same; 3 seeds | 0.06027 ± 0.00027 | 0.06473 ± 0.00035 | val better 3/3 (−0.00184); test 1/3 (+0.00071) n.s. |
| HiCHybrid · H1 +HiC eig250 | 10f | same; 3 seeds | 0.05986 ± 0.00050 | 0.06564 ± 0.00109 | best val channel; test worse |
| HiCHybrid · H1 +HiC locoe50 | 10f | same; 3 seeds | 0.06124 ± 0.00025 | 0.06549 ± 0.00120 | weaker |
| HiCHybrid · H1 +HiC eig50 (native 50 kb) | 10f | same; 3 seeds | 0.06020 ± 0.00026 | 0.06458 ± 0.00023 | ≈ eig100 (Δ −0.00007 / −0.00015) |
| GAT+BiLSTM (GATxSoffritto, full-chrom graph) · 9f | 9f | 100 ep (cap binding), 1 step/ep; 3 seeds | 0.05632 ± 0.00193 | 0.05679 ± 0.00219 | baseline |
| GAT+BiLSTM · +HiC eig100 | 10f | same; 3 seeds | 0.05799 ± 0.00215 | 0.05546 ± 0.00076 | val worse 0/3; test 2/3 within noise |
| GAT+BiLSTM · +HiC eig50 | 10f | same; 3 seeds | 0.05826 ± 0.00265 | 0.05635 ± 0.00109 | val worse 0/3; ≈ eig100 |
| GAT+BiLSTM · +HiC eig250 | 10f | same; 3 seeds | 0.05826 ± 0.00254 | 0.05566 ± 0.00087 | no gain |
| GAT+BiLSTM · +HiC locoe50 | 10f | same; 3 seeds | 0.06083 ± 0.00349 | 0.05767 ± 0.00266 | no gain |
| multiarch_hic · Autoformer plain (dropout 0.0 tuned val-only) | 9f | windowed; 150 ep / pat 25; 3 seeds | 0.17509 ± 0.01567 | 0.20257 ± 0.03696 | weak / noisy (4.1–5.2× teacher) |
| multiarch_hic · Autoformer plain | 10f | same; 3 seeds | 0.16551 ± 0.01135 | 0.17713 ± 0.00451 | noisy, not established |
| multiarch_hic · Autoformer T | 10f | same; 3 seeds | 0.15972 ± 0.03212 | 0.16017 ± 0.02796 | weak / noisy teacher gain (2/3) |
| multiarch_hic · iTransformer plain | 9f | windowed; 150 ep / pat 25; 3 seeds | 0.06682 ± 0.00078 | 0.08156 ± 0.00280 | best plain windowed |
| multiarch_hic · iTransformer plain | 10f | same; 3 seeds | 0.07018 ± 0.00225 | 0.09155 ± 0.00277 | Hi-C consistently worse (0/3) |
| multiarch_hic · iTransformer T | 10f | same; 3 seeds | 0.06005 ± 0.00095 | 0.06454 ± 0.00123 | robust teacher gain (3/3 both) |
| multiarch_hic · PatchTST plain | 9f | windowed; 100 ep / pat 20; 3 seeds | 0.08358 ± 0.00054 | 0.08695 ± 0.00105 | — |
| multiarch_hic · PatchTST plain | 10f | same; 3 seeds | 0.08264 ± 0.00125 | 0.08527 ± 0.00121 | Hi-C null / tiny |
| multiarch_hic · PatchTST T | 10f | same; 3 seeds | 0.05851 ± 0.00016 | 0.06428 ± 0.00090 | robust teacher gain (3/3 both); best vendored windowed |

Extra Table A rows — HiCHybrid other cells, H1-tuned config (hic / 9f no-HiC, 3 seeds, val/test): H9 0.07130 ± 0.00171 / 0.10453 ± 0.00273 vs 0.07247 ± 0.00131 / 0.09290 ± 0.00006;
HCT116 0.10533 ± 0.00541 / 0.06312 ± 0.00027 vs 0.10330 ± 0.00096 / 0.06337 ± 0.00095; mESC 0.09885 ± 0.00193 / 0.08709 ± 0.00088 vs 0.10056 ± 0.00665 / 0.09108 ± 0.00354; mNPC 0.07828 ± 0.00041 / 0.08136 ± 0.00088 vs 0.08168 ± 0.00322 / 0.07740 ± 0.00398.
multiarch 9f teacher_history is seed-42 only (supplementary): Autoformer 0.15666 / 0.16762, iTransformer 0.06225 / 0.06504, PatchTST 0.06002 / 0.06391.

### 1.3 Options 1–10 (archzoo, H1 honest protocol) — rows exactly as master report Table B

| Opt | Model / variant | In | Protocol / HPO / seeds | val chr6 KL | test chr9 KL | Verdict |
|---|---|---|---|---|---|---|
| 1 | Teacher-stack residual (conv ctx6 h64 l3, drop 0) | 9f | full-chrom; HPO 45 val; 3 seeds | 0.03610 ± 0.00007 | 0.03783 ± 0.00018 | beats teacher 3/3 both splits |
| 1 | Teacher-stack residual (mlp ctx4 h256 l1, drop .1) | 10f | HPO 45 val; 3 seeds | 0.03575 ± 0.00023 | 0.03727 ± 0.00031 | **best single non-ensemble**; beats teacher 3/3 (val −0.00112 / test −0.00156) |
| 1 | Ablation: teacher_only (conv, teacher log-probs only) | T only | 1 seed (s42) | 0.03626 | 0.03793 | ≈ 9f stack → gain is teacher post-processing |
| 1 | Ablation: features_only (conv, 9f, no teacher) | 9f | 1 seed (s42) | 0.04456 | 0.04294 | weak (≈ raw Soffritto level) |
| 2 | Soffritto + EMA0.9999 | 9f | val-only tune (s42); 3 seeds | 0.03740 ± 0.00060 | 0.03585 ± 0.00031 | beats raw 3/3 both splits; 2nd best single |
| 2 | Soffritto + EMA0.9999 | 10f | same decay reused; 3 seeds | 0.03698 ± 0.00030 | 0.03536 ± 0.00058 | **best single model**; beats raw 3/3 both splits |
| 2 | Soffritto + SWA5 | 9f | 3 seeds | 0.03855 ± 0.00104 | 0.03853 ± 0.00089 | weaker than EMA |
| 2 | Soffritto + SWA5 | 10f | 3 seeds | 0.03742 ± 0.00020 | 0.03791 ± 0.00257 | weaker than EMA |
| 2 | 5-fold chromosome-CV ensemble | 9f | 5 fold models, logp_avg; 1 seed | 0.03621 | 0.03656 | prob_avg 0.03641 / 0.03631; folds alone 0.04174 / 0.04211 |
| 2 | Seed ensemble Soffritto 9f (3 members) | 9f | prob_avg | 0.03557 | 0.03643 | logp 0.03544 / 0.03690; big free gain |
| 2 | Seed ensemble Soffritto 9f+10f (6) | 9f+10f | prob_avg | 0.03495 | 0.03577 | logp 0.03497 / 0.03631 |
| 2 | Seed ensemble EMA 9f+10f (6) | 9f+10f | prob_avg | 0.03589 | 0.03416 | logp 0.03586 / 0.03429; best ensemble test mean |
| 2 | Teacher + EMA 9f (4 members) | 9f+T | prob_avg | 0.03540 | 0.03456 | logp 0.03534 / 0.03461 |
| 2 | Teacher + Soffritto 9f+10f (7 members) | 9f+10f+T | prob_avg | 0.03467 | 0.03562 | logp 0.03466 / 0.03608 |
| 2 | **POST-HOC** all-arms 20-member | all | val-selected logp_avg | 0.03427 | 0.03474 | prob_avg 0.03435 / 0.03457; optimistic upper ref |
| 7 | Soffritto loss=entropy λ0.002 · raw | 9f | HPO 27/27 val (60 ep); 3 seeds | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | ≈ raw baseline |
| 7 | Soffritto loss=entropy λ0.002 · EMA0.9999 | 9f | 3 seeds | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | ≈ EMA baseline |
| 7 | Soffritto loss=wasserstein λ0.1 · raw | 9f | 3 seeds | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | ≈ baseline |
| 7 | Soffritto loss=wasserstein λ0.1 · EMA0.9999 | 9f | 3 seeds | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | ≈ EMA baseline |
| 7 | Soffritto loss=entropy λ0.002 · raw | 10f | HPO 16/16 val; 3 seeds | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | ≈ baseline / slightly worse |
| 7 | Soffritto loss=entropy λ0.002 · EMA0.9999 | 10f | 3 seeds | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | vs EMA paired −0.00013 / −0.00004 (2/3) → ≈ EMA, not a gain |
| 7 | Soffritto loss=label_ordinal ε0.03 · raw | 10f | 3 seeds | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | ≈ baseline |
| 7 | Soffritto loss=label_ordinal ε0.03 · EMA0.9999 | 10f | 3 seeds | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | ≈ EMA baseline |
| 8A | Soffritto Hi-C graph smoothing (input cosine3 K8) · raw | 9f (topology only) | HPO 14 trials val (9f); 3 seeds | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | no gain |
| 8A | Soffritto Hi-C graph smoothing · EMA0.9999 | 9f | 3 seeds | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | worse than EMA 0/3 both |
| 8A | Soffritto Hi-C graph smoothing · raw | 10f | 10f reuses 9f config; 3 seeds | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | no gain |
| 8A | Soffritto Hi-C graph smoothing · EMA0.9999 | 10f | 3 seeds | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | worse than EMA 0/3 both |
| 8B | GAT edge bias: none (200 ep) | 9f | 3 seeds | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | same-budget ref |
| 8B | GAT edge bias: laplace τ0.5 s2 | 9f | HPO 11 trials val (9f); 3 seeds | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | small 9f-only gain (val 3/3, test 2/3) |
| 8B | GAT edge bias: none (200 ep) | 10f | 3 seeds | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | same-budget ref |
| 8B | GAT edge bias: laplace τ0.5 s2 | 10f | 3 seeds | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | nothing on top of Hi-C scalar |
| 3 | xLSTM (mLSTM, d96 L2, bidi, 120 ep cap) | 9f | HPO 20 trials val (6 NaN); 3 seeds | 0.04189 ± 0.00061 | 0.04212 ± 0.00109 | no — behind raw Soffritto (val 0/3) |
| 3 | xLSTM (mLSTM, d96 L2, bidi) | 10f | 3 seeds | 0.04274 ± 0.00124 | 0.04383 ± 0.00351 | no; 10f worse than 9f |
| 4 | TimeMixer raw (d64 e4 sc3 S512, 3.22M params) | 9f | HPO 18 completed + confirm 4; 3 seeds | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | **1st from-scratch backbone beating raw Soffritto** 3/3 both |
| 4 | TimeMixer raw | 10f | 3 seeds | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | ≈ frozen teacher on test; behind EMA / stack |
| 4b | TimeMixer + EMA0.99 | 9f | val-only decay sweep (s42); 3 seeds | 0.03727 ± 0.00074 | 0.03718 ± 0.00039 | 3rd-best single model |
| 4b | TimeMixer + EMA0.99 | 10f | 3 seeds | 0.03649 ± 0.00097 | 0.03665 ± 0.00067 | best non-Soffritto single; test +0.00129 vs EMA S10f (1/3) |
| 5 | ModernTCN (d26-52, dense stem, full-chrom) | 9f | HPO 18 trials val (10f); 3 seeds | 0.05286 ± 0.00407 | 0.05136 ± 0.00339 | far behind; — |
| 5 | ModernTCN | 10f | 3 seeds | 0.04710 ± 0.00160 | 0.04651 ± 0.00096 | far behind; Hi-C helps 3/3 both |
| 5 | TSMixer (d256 e4 S128) | 9f | HPO 16 trials val (10f); 3 seeds | 0.04536 ± 0.00167 | 0.04635 ± 0.00134 | far behind; — |
| 5 | TSMixer | 10f | 3 seeds | 0.04244 ± 0.00072 | 0.04440 ± 0.00097 | far behind; Hi-C helps 3/3 both; best of the 3 |
| 5 | DLinear (S128 ma51) | 9f | HPO 16 trials val (10f); 3 seeds | 0.08027 ± 0.00015 | 0.07848 ± 0.00026 | very weak; — |
| 5 | DLinear | 10f | 3 seeds | 0.07967 ± 0.00035 | 0.07731 ± 0.00002 | very weak; Hi-C helps 3/3 both |
| 6 | MS window transformer `inv` noscale (teacher) | 10f | windowed; HPO 21 trials + ablate 5; 3 seeds | 0.05892 ± 0.00087 | 0.06439 ± 0.00089 | ≈ PatchTST 10f T; windowed band |
| 6 | MS window transformer `inv` noscale (teacher) | 9f | 3 seeds | 0.06134 ± 0.00123 | 0.06572 ± 0.00036 | Hi-C helps 3/3 both |
| 6 | MS window `patch` abs+scales (teacher) | 10f | 3 seeds | 0.06071 ± 0.00074 | 0.06309 ± 0.00015 | best new windowed test; val worse than PatchTST 0/3 |
| 6 | MS window `patch` alibi+scales (teacher) | 10f | 3 seeds | 0.06001 ± 0.00149 | 0.06378 ± 0.00135 | RPE slight help (single-seed ablation); coarse scales no help |
| 6 | MS window `patch` alibi+scales (teacher) | 9f | 3 seeds | 0.06212 ± 0.00026 | 0.06515 ± 0.00053 | Hi-C helps val 3/3, test 2/3 |
| 9 | GAT tuned 240 ep, gauss edge (g0.5 s2) | 9f | HPO 24 trials val (90 ep); 3 seeds | 0.04219 ± 0.00104 | 0.04384 ± 0.00103 | beats old GAT by ~0.013; still behind Soffritto family; cap binding 2/3 |
| 9 | GAT tuned 240 ep, no edge | 10f | HPO 5 completed (+2 failed enq.); 3 seeds | 0.04022 ± 0.00099 | 0.04295 ± 0.00171 | best GAT; edge hurts on 10f; cap binding 2/3 |
| 10A | GenomicBERT plain | 9f | windowed; HPO 3 + 7 probes + 4 confirm; 3 seeds | 0.06100 ± 0.00188 | 0.06398 ± 0.00133 | windowed band |
| 10A | GenomicBERT + teacher-history | 9f | 3 seeds | 0.06013 ± 0.00127 | 0.06320 ± 0.00063 | T helps slightly |
| 10A | GenomicBERT plain | 10f | 3 seeds | 0.05976 ± 0.00166 | 0.06214 ± 0.00165 | Hi-C helps test 3/3 |
| 10A | GenomicBERT + teacher-history | 10f | 3 seeds | 0.05714 ± 0.00111 | 0.06131 ± 0.00087 | **best windowed of project**; still +0.020 / +0.022 above teacher |
| 10B | Masked-patch model, from scratch (control) | 9f | windowed; pretrain 40 ep; 15 FT trials; 3 seeds | 0.06426 ± 0.00117 | 0.06662 ± 0.00072 | control |
| 10B | Masked-patch pretrained → fine-tuned | 9f | 3 seeds | 0.06123 ± 0.00025 | 0.06381 ± 0.00131 | pretrain −0.00303 / −0.00281 (3/3) |
| 10B | Masked-patch model, from scratch (control) | 10f | 3 seeds | 0.06223 ± 0.00112 | 0.06666 ± 0.00152 | control |
| 10B | Masked-patch pretrained → fine-tuned | 10f | 3 seeds | 0.05787 ± 0.00134 | 0.06183 ± 0.00128 | pretrain −0.00437 / −0.00483 (3/3); ≈ GenomicBERT T |

Table B notes (as in master report): Opt 1 stack input = concat([frozen teacher log-probs, features]) → residual δ on log-probs (zero-init head). Opt 2 EMA/SWA arms use decay 0.9999 / W=5 chosen on one val-only run (s42, 9f), reused for 10f. Opt 5 HPO was on 10f only (9f reuses config); finals at 350 / 400 / 800 ep because HPO caps were binding. Opt 6 models are a new compact `MSWindowTransformer`, not the vendored PatchTST/iTransformer cores; matched ablation (single-seed val): rope no-scales 0.05854, alibi+scales 0.05855, abs no-scales 0.05956, rope+scales 0.06051, abs+scales 0.06058. Opt 10B pretrain = masked-patch reconstruction on train chroms only (mask 0.5, 40 ep, fine-tune lr 3e-4).

### 1.4 Extra: final test-chr9 ranking and key results (mean KL)

**Test-chr9 ranking (mean):** post-hoc ens 0.03474* < EMA S10f 0.03536 < EMA S9f 0.03585 < TM+EMA0.99 10f 0.03665 < stack 10f 0.03727 < stack 9f 0.03783 < raw S10f 0.04073 < GAT tuned 10f 0.04295 < best windowed 0.06131 ≪ Autoformer 0.16017 (*val-selected, post-hoc).

- **Best single model:** Soffritto + EMA 0.9999, 10f → val 0.03698 ± 0.00030 / test 0.03536 ± 0.00058 (9f 0.03740 / 0.03585); beats raw Soffritto 3/3 both splits.
- **Best non-EMA single:** teacher-stacked residual corrector (Opt 1), 10f mlp val 0.03575 / test 0.03727; 9f conv 0.03610 / 0.03783; beats the frozen teacher 3/3 both splits.
- **Best from-scratch backbone:** TimeMixer (Opt 4) 9f 0.03766 / 0.03848, 10f 0.03734 / 0.03829 (beats raw Soffritto 3/3 both); TimeMixer + EMA0.99 10f 0.03649 / 0.03665 is the best non-Soffritto single.
- **Ensembling (offline, val-selected protocol):** EMA seeds 9f+10f (6) test 0.03416 (prob_avg); teacher + EMA 9f (4) 0.03456; post-hoc 20-member 0.03474 (logp) / 0.03457 (prob) — optimistic by construction.
- **No material gain:** Opt 7 losses, Opt 8A Hi-C graph smoothing, Opt 8B GAT edge bias (9f-only small val gain), Opt 3 xLSTM. GAT tuned (Opt 9, 240 ep) improved ~0.013–0.018 KL but stays behind all full-chromosome references; 240-ep cap binding 4/6.
- **Windowed gap persists:** best windowed = GenomicBERT 10f + teacher-history 0.05714 / 0.06131 and masked-patch pretrained 10f 0.05787 / 0.06183 (~+0.020 / +0.022 above frozen teacher).
- **Hi-C (10f − 9f) verdict:** null/negative on strong full-chromosome models (Soffritto, EMA, TimeMixer, xLSTM; stack Δ architecture-confounded); consistently helps only weak backbones (ModernTCN / TSMixer / DLinear 3/3 val+test), windowed Option 6 / GenomicBERT models, and 9f-only GAT edge bias. Not a general Hi-C benefit.

---

## 2. Input features, protocol, metrics

### 2.1 Feature sets
- **`9f`** (fixed order, 9 columns): `H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, gene_density, 2-stage`.
- **`10f`** = 9f + **`HiC`** = `hic_eig100` (100 kb A/B compartment eigenvector mapped to 50 kb rows; z-scored genome-wide; masked bins 0.0). Primary Hi-C channel. `HiC_eig50` (native 50 kb eigenvector) optional, ran only for HiCHybrid / GAT H1 reruns.
- **`T`** = teacher-history: frozen 9f Soffritto teacher probabilities for the last 16 steps of the window + 1 zero-pad step = `[B, 17, 16]`, fed to a `TeacherHistoryConditioner` (residual logit correction; plain mode ignores it).
- **`eig50`** = native 50 kb eigenvector (optional; H1 only).
- Scalers (features, teacher columns, fold scalers) are `StandardScaler` fit on **training chromosomes only**.

### 2.2 Honest protocol (all rows)
- Train chr1–22 \ {6, 9}; val = chr6 (selection / early stopping); test = chr9 held out.
- Model select / early stop on **val chr6 full-chromosome (or windowed-val) KL**; test chr9 is built and evaluated **once** at the end of a final run with the best-val checkpoint.
- HPO / tuning / confirm / ablations: val-chr6 only, seed 42, **test split never built** (`--val_only` / `test_chroms=[]`).
- Seeds 42 / 43 / 44 for finals unless noted; 1-seed items: stack ablations, 5-fold CV, Option 6 ablation, multiarch 9f teacher-history, EMA/SWA & TM-EMA decay tuning.
- **Full-chrom vs windowed:** full-chrom models read the whole chromosome (val chr6 = 3,342 bins, test chr9 = 2,204 bins; train 47,224 rows). **Windowed** models use 32-bin windows (`seq_len 32 / label_len 16 / pred_len 1`; val 3,310 / test 2,172 rows, target rows `[32:]`). Cross-protocol comparisons are reference only.
- No ground-truth target ever enters a model forward; frozen teacher outputs only.
- H1 only. `HiC` = `hic_eig100` unless listed. Non-H1 cells: HiCHybrid only (H1-tuned config).

### 2.3 Metrics (case-identical across hic_hybrid / multiarch_hic / archzoo)
- **KL** = `KLDivLoss(batchmean)` on model log-probabilities vs target probabilities (primary, lower is better; per-row mean equals batchmean).
- Additional: **SpearmanR**, **MAE**, **MSE / RMSE**, **Wasserstein**, **KS** (`KSstat`). Saved in `metrics.json` under `final.val` / `final.test` (+ `KL_batchmean_rows`).

---

## 3. Model parameters (finals)

Values read from saved `config.json` / `run_meta.json` / reports. Common: all finals use AdamW, constant LR, grad clip 1.0, `min_delta 1e-5`, unless noted. "not recorded" would mean absent from saved files.

### 3.1 Finals configuration (one row per final family)

| Family / row | Architecture & key hyperparameters actually used | lr / wd | Batch / steps | ep cap / pat | Params (9f / 10f) |
|---|---|---|---|---|---|
| **O1 stack 9f** | `StackResidual` conv: context 8 (effective RF 6 = 3 layers × radius `8//3=2`), hidden 64, layers 3, dropout 0.0, λ 0.02837. Input concat([t_logp(16), X(9)]) → δ(16); logp = log_softmax(t_logp + δ); zero-init head. Loss KL + λ·mean_rows Σδ² | 2.449e-3 / 2.727e-4 | 256-bin segs, 16 segs/step (13 steps/ep) | 200 / 30 | 50,192 |
| **O1 stack 10f** | `StackResidual` mlp: context 4, hidden 256, layers 1, dropout 0.1, λ 0.00622; same concat/head/loss | 6.255e-4 / 2.129e-3 | same | 200 / 30 | 64,272 |
| **O1 ablation teacher_only** (s42) | same conv config (ctx 8, h64, l3, dr0, λ 0.02837); input = teacher log-probs only (16) | 2.449e-3 / 2.727e-4 | same | 200 / 30 | 47,312 |
| **O1 ablation features_only** (s42) | same conv config, λ 0; 9f only, no teacher; logits = model output | 2.449e-3 / 2.727e-4 | same | 200 / 30 | 45,072 |
| **O2 Soffritto EMA0.9999 / SWA5** | `SoffrittoBiLSTM`: BiLSTM hidden 64, layers 4, fc Linear(128→16), LogSoftmax; chunk 32 bins with carried hidden state (detached; reset per chrom); per-step EMA shadow `ema←d·ema+(1−d)·w` after every optimizer step, 1-epoch warm-up copies weights; SWA = uniform avg of last W=5 epoch-end snapshots | 1e-3 / 0.01 | chunk 32 bins, 1 step/chunk (1,484 steps/ep) | 200 / 30 | 338,448 / 338,960 |
| **O2 5-fold CV** (9f) | same Soffritto backbone; greedy row-balanced folds of 20 train chroms: f0 [2,12,15,22], f1 [1,11,17,21], f2 [3,10,13,19], f3 [4,8,14,20], f4 [5,7,16,18]; fold-only scaler; eval on global val chr6; 1 seed | 1e-3 / 0.01 | chunk 32 | 200 / 30 | 338,448 |
| **O7 losses** (raw + EMA0.9999 arm) | Soffritto backbone; loss = KL + entropy λ 0.002 (9f, 10f) / wasserstein λ 0.1 (9f) / label_ordinal ε 0.03 (10f); EMA decay 0.9999, warm-up 1 epoch, own best-val checkpoint | 1e-3 / 0.01 | chunk 32 | 200 / 30 | 338,448 / 338,960 |
| **O8A graph input** | Soffritto + parameter-free input diffusion `X' = X + g(Σ_j α_ij X_j − X)`, α row-normalised within ±K, kernel cosine3; K 8, τ 0.8074, g 0.1366; input mode → unmodified SoffrittoBiLSTM (config records graph layers 2, unused; `params_graph` 0); raw + EMA0.9999 arm | 1e-3 / 0.01 | chunk 32 | 200 / 30 | 338,448 / 338,960 |
| **O8B GAT edge 200 ep** | GATv2Conv(8, heads 2, dropout 0.10) → ELU → LayerNorm(+residual linear proj→16) → BiLSTM(16→64, 2 layers, bidirectional) → Linear(128→16) → LogSoftmax; hops 1,2,4 + self-loops over full chromosome; edge bias `b_ij = s(k_ij−1)`, laplace τ 0.5 s 2.0 (or none) | 1e-3 / 1e-6 | 1 whole chrom/step, 1 step/ep (grad accum over 20 train chroms) | 200 / 30 | 143,920 / 143,968 |
| **O3 xLSTM** | mLSTM d96, num_blocks 2, heads 4, ffn_factor 2.0, dropout 0.1, chunk_len 128, bidirectional (2 streams); chunkwise-parallel recurrence, state carried, detached between chunks (truncated BPTT), 1 step/chunk; official init; CPU 1 thread | 2.252e-4 / 5.195e-4 | batch_size 8 (config); chunk 128 | 120 / 30 | 481,392 / 481,584 |
| **O4 TimeMixer** | d64, e_layers 4, n_scales 3, moving_avg 7, seg_len 512, d_ff_factor 4 (d_ff 256), head_mode `finest`, residual True, dropout 0.1, downsample_window 2, layer_norm False | 1.799e-3 / 0.0939 | batch 8 segments (12 steps/ep) | 600 / 60 | 3,224,720 / 3,224,784 |
| **O4b TimeMixer+EMA0.99** | same config; optimizer `AdamW+EMA`, decay 0.99, warm-up 1 epoch; raw & EMA each keep own best-val checkpoint; early stop driven by raw arm | same | same | 600 / 60 | 3,224,720 / 3,224,784 |
| **O5 ModernTCN** | dims [26,52], num_blocks [1,1], large_size [15,15], small_size 5, ffn_ratio 4.0, dropout 0.0, head_dropout 0.1, patch_size 16, use_multi_scale True, downsample_ratio 2, dense stem (stride 1) | 1.035e-3 / 0.0335 | 1 whole chrom/step (batch 1; 22 steps/ep) | 350 / 40 | 347,766 / 389,366 |
| **O5 TSMixer** | seg_len 128, d_model 256, e_layers 4, dropout 0.1, norm none | 9.362e-4 / 1.082e-3 | batch 8 segments | 400 / 50 | 283,332 / 285,400 |
| **O5 DLinear** | seg_len 128, moving_avg 51, individual False | 5.637e-4 / 4.545e-5 | batch 8 segments | 800 / 80 | 33,184 / 33,200 |
| **O6 MS `inv` noscale** | fine_mode inv (variate tokens, no time PE), d128, e2, n_heads 4, d_ff 512, dropout 0.0, scales [], pos_enc abs (unused), fusion concat; teacher_history | 2.404e-3 / 4.237e-4 | batch 128 windows | 100 / 20 | 613,216 / 629,600 |
| **O6 MS `patch` abs+scales** | fine_mode patch, pos_enc abs, fusion concat, d128, e3, h4, d_ff 512, patch_len 8 / stride 8, scales [[10,8]], seq_len 32, dropout 0.1; teacher_history | 8.888e-4 / 2.119e-3 | batch 128 windows | 100 / 20 | not run / 673,248 |
| **O6 MS `patch` alibi+scales** | same patch config, pos_enc alibi (alibi_scale 10, rope_base 10000 fixed), scales [[10,8]]; teacher_history | 8.888e-4 / 2.119e-3 | batch 128 windows | 100 / 20 | 670,572 / 671,724 |
| **O9 GAT tuned** | GATv2 hidden 64, heads 8, **gat_layers 1 effective** (CLI `--gat_layers 2`, saved run_meta `gat_layers 1` — see §5.3), hops 1-2-4-8, BiLSTM 64×1, dropout 0.251; 9f edge gauss τ0.5 s2 on Hi-C eig100; 10f edge none | 3.000e-3 / 3.709e-3 | 1 whole chrom/step, 1 step/ep | 240 / 40 | 315,408 / 316,944 |
| **O10A GenomicBERT** | d64, e2, h4, d_ff 256, dropout 0.1, post-norm (`norm_first False`), `rt2_concat False`, seq_len 32, head_hidden 128, max_len 512; mode plain or teacher_history | 1e-3 / 1e-2 | batch 256 windows | 100 / 16 | plain 143,760 / 143,824; T 201,248 / 201,312 |
| **O10B masked-patch** | Pretrain: patch_len 8 / stride 2 (N=13), d64, h4, 2 layers, d_ff 256, pre-norm, dropout 0.1, mask_ratio 0.5, 40 ep, lr 1e-3, wd 0.01, batch 256, train chroms only (46,584 windows, no target). Fine-tune: same embed+encoder (strict transfer from ep40 ckpt; head/conditioner fresh), flatten head d·N→128→16, teacher_history; dropout 0.1 | 3e-4 / 0.01 | batch 256 windows | 60 / 15 | 320,864 / 321,376 |

Stack HPO search space (Opt 1): model {conv, mlp, bilstm} × context {0,4,8,16,32,64} × hidden {32,64,128,256} × layers {1,2,3} × dropout {0.0,0.1} × lr logU[1e-4,5e-3] × wd logU[1e-4,1e-1] × λ logU[1e-3,3.0]; AdamW; loss KL batchmean + λ·mean_rows Σδ².

### 3.2 Key config notes (verified from saved files)
- **Teacher (frozen H1 Soffritto):** `SoffrittoBiLSTM` BiLSTM 9→hidden 64, layers 4, bidirectional, Linear(128→16), LogSoftmax; 338,448 params; checkpoint `transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden 64 / layers 4). Other cells: H9 128/4 (1,332,240 params), HCT116 64/4 (338,448), mESC 32/4 (87,312), mNPC 16/4 (23,184).
- **O2 EMA/SWA val-only tuning (s42, 9f, test never built):** raw 0.03821; EMA decays 0.99 → 0.03724, 0.999 → 0.03726, 0.9995 → 0.03729, **0.9999 → 0.03682 (chosen)**; SWA W 5 → 0.03759 (**chosen**), W 10 → 0.03790, W 20 → 0.03825. 10f reuses decay/window.
- **O2/O7/O8A EMA arm:** per-step shadow update, 1-epoch warm-up copies weights, each arm keeps its own best-val chr6 checkpoint. O2 finals epochs run 42–47 (cap 200 non-binding).
- **O4b decay scaling:** literal per-step EMA 0.9999 is mis-scaled for TimeMixer (12 steps/ep; ≈830 epochs wide) → 9f literal control val 0.13154 ± 0.00288 / test 0.12516 ± 0.00454 (3 seeds); 10f literal runs aborted. Data-normalized equivalent `0.9999^128 ≈ 0.9873` → decay 0.99 chosen on val-only sweep (raw 0.03822; 0.98 0.03774; 0.99 0.03786; 0.995 0.03808).
- **O7 loss definitions:** entropy: KL + λ·H(p), H(p) = −Σ p_c log p_c; wasserstein: KL + λ·W1, W1 = mean_k |CDF_p(k) − CDF_y(k)| (k=1..15); label_ordinal: KL(p‖(1−ε)y + ε·D y), D = 1-step neighbour diffusion on the 16-class fraction axis (0.5 to each adjacent class, boundary reflected). Other HPO-only variants: label_uniform, cdf_bce, sinkhorn, tv. Selection/early stopping always on plain val chr6 KL.
- **O8A graph:** `α_ij ∝ [|i−j| ≤ K]·valid_i·valid_j·sim(eig_i,eig_j)` row-normalised (gauss / laplace / cosine3; cosine3 uses E_i = [eig_i, mean i±4, mean i±16]); masked bins isolated; edges never cross chromosomes. `hidden` mode: `h'_i = h_i + g Σ_j α_ij (W h_j + b)` on 128-dim BiLSTM output, W identity-init, adds 16,512 params/layer; only HPO-tested (all worse), never run to finals.
- **O8B / GAT baseline edge bias:** `b_ij = s(k_ij − 1) ∈ [−s, 0]`, `k_ij = exp(−|eig_i−eig_j|/τ)` (laplace) or gauss, masked bins penalised by s; additive on GATv2 attention logits (`BiasGATv2Conv`, same params/init as GATv2Conv); `--hic_edge_mode none` = unmodified GATv2Conv. GAT baseline + Option 8B: hidden 8, heads 2, BiLSTM 64×2, dropout 0.1, hops 1/2/4, lr 1e-3, wd 1e-6, 143,920 / 143,968 params; PyG 2.8.1 `GATv2Conv` on MPS.
- **O6 model:** `MSWindowTransformer`; `patch` = fine time patches + coarse average-pool tokens (scales [[10,8]] = 8 tokens of 10-bin/0.5 Mb blocks) with learned `abs` or `alibi` relative bias (`-softplus(slope_h)·|Δpos|/10`, init `2^{-8h/H}`) or `rope`; `inv` = iTransformer-style variate tokens from [fine series; coarse pooled; mask]; teacher-history through shared `TeacherHistoryConditioner`. HPO space: fine_mode {patch,inv}, pos_enc {abs,rope,alibi}, fusion {concat,gate}, patch_cfg {8x4,8x8,16x8,16x16}, scales {none,10x8,10x8+100x4,10x8+100x8,10x16+100x8,10x8+100x8+1000x4}, d_model {64,128}, e_layers {2,3}, d_ff_factor {2,4}, dropout {0,0.1}, lr logU[5e-4,5e-3], wd logU[1e-4,1e-1], n_heads 4, alibi_scale 10, rope_base 10000, batch 128.
- **O10A search:** Optuna study (8 launches: 3 complete, 2 pruned) explored d64–d256 / seq 32–128 configs but stalled; a 7-probe val-only grid + 4-run confirm picked d64 e2 h4 ff256 dr0.1 post-norm rt2_concat False seq 32 lr 1e-3 wd 1e-2 batch 256. `rt2_concat` (concatenating raw last-step 2-stage value) hurts: 0.05736 with vs 0.05648 without.
- **O10B fine-tune search:** 15 val-only trials (10f teacher_history, 45 ep / pat 12): chosen mask 0.5, pretrain 40 ep, FT lr 3e-4 (val 0.05637); scratch controls lr 3e-4 0.06122, lr 1e-3 0.06178; mask 0.5 > 0.3 > 0.4 > 0.6; 40 > 20 > 10 ep; FT lr 3e-4 > 1e-3 > 3e-3; patch 8/2 ≥ 8/4 > 4/2; d128 worse.

### 3.3 Prior-trials configurations
- **HiCHybrid (M1–M10)** — model: Informer encoder (`enc_in` 10 = 9f + HiC, or 9 no-HiC), decoder `dec_in=16`, `c_out=16`, `decoding_mode=lstm-teacher` (frozen Soffritto BiLSTM feeds last 16 teacher-prob steps as decoder history + zeros), `teacher_scaling=standard`, LogSoftmax. **Trial-15 config (used for every final run):** `seq_len 32, label_len 16, pred_len 1, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.027276656, factor 5, activation relu, attn full, lr 5.353079e-5, wd 4.399859e-4`; AdamW, constant LR, grad clip 1.0, KLDiv batchmean; `epochs 15, patience 3, batch_size 128, num_workers 0, device mps`; seeds 42/43/44 (H1 pair), other cells same config 3 seeds. Trainable params 2,920,976 (10f) / 2,920,208 (9f) + frozen teacher. HPO: Optuna 30 trials × 6 epochs, batch 128, seed 42, 11 complete / 19 pruned (all at epoch 2; pruner after 5 startup trials), 5,873 s; best trial 15 val KL 0.06057. Runs can reuse config with alt columns HiC_eig250 / HiC_locoe50 / HiC_eig50 (`data/tmp/H1_genomic_hic_alt_*.csv`).
- **GAT+BiLSTM honest (M6–M10; baseline):** `LocalGATEncoder`: GATv2Conv(in_dim, 8, heads=2, dropout=0.10) → ELU → LayerNorm(residual + linear proj in→16) → BiLSTM(16→64, 2 layers, bidirectional) → Linear(128→16) → LogSoftmax. Graph: band hops `(1,2,4)` + self-loops, one full chromosome per graph. 9f `in_dim=9`, 10f `in_dim=10`. AdamW lr 1e-3, wd 1e-6, one step/epoch (gradient accumulated over all 20 train chroms), grad clip 1.0, KLDiv batchmean; epochs 100, patience 20, min_delta 1e-5; PyG GATv2Conv 2.8.1, MPS. Params 143,920 (9f) / 143,968 (10f). No HPO (repo default config); cap binding.
- **multiarch_hic windowed models** (common `seq_len 32, label_len 16, pred_len 1`, c_out 16, LogSoftmax, AdamW, grad clip 1.0, constant LR, batch 128, 363 steps/epoch; `TeacherHistoryConditioner`: d_cond 64, heads 4, 1 layer, d_ff 128, dropout 0.0, max_len 32; teacher-history mode residual logit correction `log_softmax(base_logits + delta)`):

| Arch | d_model / heads / layers / d_ff | Other | lr / wd | Budget ep/pat | Params (9f/10f plain; teacher) |
|---|---|---|---|---|---|
| Soffritto (full-chrom) | hidden 64 / BiLSTM / 4 / fc 128→16 | chunk 32, carried hidden state detached, reset per chrom; 1,484 steps/ep | 1e-3 / 0.01 | 200 / 30 | 338,448 / 338,960 |
| Autoformer (windowed) | 64 / 8 / enc 2, dec 1 / 1024 | moving_avg 25, factor 5, dropout 0.0 (tuned from 0.2474), embed_type 1, timeF, freq w, gelu; enc2dec fix | 4.894e-4 / 5.555e-3 | 150 / 25 | 469,344 / 469,552 |
| iTransformer (windowed) | 256 / 2 / 2 / 2048 | dropout 0.1572, factor 2, use_norm 0, class_strategy projection | 4.952e-4 / 0.0 | 150 / 25 | 2,639,521 / 2,639,537; teacher 2,710,257 / 2,710,273 |
| PatchTST (windowed) | 64 / 8 / 2 / 1024 | dropout 0.2474, fc_dropout 0.001834, head_dropout 0.006437, patch_len 8, stride 2, revin 0, decomposition 1, kernel_size 25, individual 0, BatchNorm | 4.894e-4 / 5.555e-3 | 100 / 20 | 601,026 / 601,058; teacher 761,874 / 761,906 |

Autoformer val-only tuning: 19 trials (55 ep cap / patience 10, seed 42, val chr6 only; plain, batch 128, constant LR, test never built) → chosen d64 / ff1024 / ma25 / factor 5 / dropout 0.0 / lr 4.894e-4 / embed_type 1. iTransformer + PatchTST configs are the ones saved in `runs/multiarch_hic/mh_*/config.json`; no separate trial tables for them under `runs/multiarch_hic/`.

---

## 4. Training & testing process

### 4.1 HPO (all val-chr6 only, seed 42, test split never built)

| Study | Method | Trials | Val budget / patience | Result used for finals |
|---|---|---|---|---|
| O1 stack 9f / 10f | Optuna TPE (multivariate) + MedianPruner (n_startup 8, warm-up 40, interval 10) | 45 each: 9f 19 complete / 26 pruned; 10f 22 / 23 | 120 ep / 40 | best val 0.03588 conv(8,64,3) 50,192p; 0.03545 mlp(4,256,1) 64,272p → finals 200/30 |
| O2 EMA / SWA | val-only single run (s42, 9f; `--val_only`) tracking decays {0.99,0.999,0.9995,0.9999} & SWA {5,10,20} | 1 run, 8 arms | 200 ep | EMA 0.9999 (0.03682) & SWA W=5 (0.03759); reused 10f |
| O7 losses 9f / 10f | calibrated grid (no Optuna) | 27/27, 16/16 | 60 ep / 12 | best 0.03754 (entropy λ.002; wasserstein λ.1), 0.03808 (label_ordinal ε.03); single-seed gains did not replicate |
| O8A graph | Optuna TPE, 6 parallel workers | 14/14 | 60 ep / 12 | best input cosine3 K8 τ0.8074 g0.1366 val 0.03878 (worse than baseline trial 0.03821); hidden mode all worse (0.04061–0.04406) |
| O8B GAT edge | grid, 9f only | 11/11 | 100 ep / 20 | best laplace τ0.5 s2 val 0.05149 vs none 0.05422; 10f reuses 9f edge config (none wins on 10f) |
| O3 xLSTM | Optuna TPE, 4 CPU workers (1 thread) + fixed-config confirm | 20: 14 complete, 6 NaN-diverged (recorded PRUNED; all lr ≥ 1.4e-3); confirm 4 | 40 ep / 12; confirm 100 / 30 | HPO best 0.04663; HPO best + bidirectional confirm 0.04140 chosen |
| O4 TimeMixer | Optuna TPE, 2–4 MPS workers + confirm | 21 created / 18 completed (3 in-flight killed); confirm 4 | 120 ep / 30; confirm 300 / 60 | HPO best 0.04003 (sc2); confirm `d64 e4 sc3 ma7 S512 ff4 res1 finest dr0.1` 0.03762 chosen |
| O4b TM EMA | val-only decay sweep (s42, 9f) | 0.98, 0.99, 0.995 | 320 ep / 45 | raw 0.03822; 0.98 0.03774; **0.99 0.03786 chosen**; 0.995 0.03808 |
| O5 ModernTCN / TSMixer / DLinear | Optuna TPE, val-only, 10f only (9f reuses config) | 18/18, 16/16, 16/16 | 70/20 (3 MPS workers), 120/25 (2), 250/50 (2) | HPO best 0.04894, 0.04509, 0.08054; caps binding → finals 350/400/800 ep |
| O6 MS window | Optuna TPE, 3 MPS workers (10f teacher) + matched ablation | 21/21; ablation 5/6 (6th killed) | 70 ep / 18 | HPO best inv d128 e2 noscale 0.05832; best patch 0.06022; ablation rope 0.05854 / alibi+sc 0.05855 / abs 0.05956 (single-seed) |
| O9 GAT 9f / 10f | Optuna TPE, val-only (10f warm-started from 9f region) + confirm | 9f 24/24 (6 workers, 4,913 s); 10f 7 launched / 5 complete (2 failed enqueues) | 90 ep / 12 (10f 70/12); confirm 5 × 220 ep / 30 | best t015 0.04507 (9f), t001 0.04460 (10f); confirm 10f none 0.03964, 9f gauss 0.04135 |
| O10A GenomicBERT | Optuna stopped (only 3 complete) → 7-probe val-only grid + 4-run confirm | launches 8 (3 complete, 2 pruned); grid 7; confirm 4 | 32 ep / 10; grid 40/12; confirm 100/18 | chosen d64 e2 h4 ff256 dr0.1 post-norm rt2_concat False seq 32 lr 1e-3 wd 1e-2 batch 256 |
| O10B masked-patch | 8 pretrain runs (s42; train chroms only) + 15 val-only fine-tune trials (13+2 refine, 10f teacher) | 8; 15 | pretrain 40 ep; FT 45 ep / 12 | chosen mask 0.5, pretrain 40 ep, FT lr 3e-4 |
| Prior HiCHybrid | Optuna TPE (sqlite, pruning), seed 42 | 30 (11 complete, 19 pruned @ep2) | 6 ep/trial | trial-15 config reused for all finals |
| Prior GAT baseline | none (repo default config) | 3 seeds | 100 ep / 20 | default GATxSoffritto config |
| Prior multiarch Autoformer | val-only grid, seed 42 | 19 | 55 ep / 10 | d64 / ff1024 / ma25 / factor 5 / dropout 0.0 chosen |

**HPO optimism:** all HPO / tuning / ablation numbers are val-chr6-only, single-seed (42) → optimistic; finals are fresh initialisations and 3-seed means are the honest val estimates. HPO bests are never quoted as results.

### 4.2 Final training budget, checkpoint selection, determinism
- **Checkpoint selection:** best val chr6 KL (`min_delta 1e-5`) over the cap; early stopping patience as tabulated; raw arm drives early stopping for EMA / SWA / TM-EMA arms while each arm keeps its own best-val checkpoint; best state saved (`best_model.pt`, `ema_<d>_best_model.pt`, `swa<W>_best_model.pt`, `predictions_all_arms.npz`; GAT `best_model.pt` + `preds_logp.npz`).
- **Cap binding in finals (saved flags):** O1 stack 0/8; O2 EMA/SWA 0/6; CV 0/5; O7 0/12; O8A 0/6; O8B GAT 200 ep near-binding (all 12 runs 200 epochs; best epochs 185–200; 3/12 at cap); O3 xLSTM 0/6 (best ep 18–35, runs 48–65); O4 TimeMixer 0/6 (best ep 186–313, runs 246–373); O4b 0/9 incl. literal control; O5 ModernTCN 0/6 (best 29–80, runs 69–120), TSMixer 0/6 (best 77–254, runs 127–304), DLinear 0/6 (best 169–423, runs 249–503); O6 0/15 (best 5–13, runs 25–33); O9 GAT **4/6 binding** (best 108–234, runs 148–240; cap 240); O10A 0/12 (best 6–19, runs 22–35); O10B 0/12 (best 6–14, runs 21–29); multiarch 0/36; HiCHybrid H1 runs stopped at epochs 6–15 (cap 15, patience 3); GAT 100-ep baseline cap binding (best 98–100).
- **Strict reload check:** best checkpoint reloaded and val KL recomputed: abs Δ 0.0 for stack/EMA/CV/O7/O8A/OPT3/OPT4/OPT5/OPT6/OPT10 runs; GAT ≤ 3.9e-9 (O9 ≤ 1.03e-9); no NaN in any final.
- **Determinism / seeds:** seeds 42/43/44 for finals. Verified deterministic reproductions: stack final seed-42 re-run reproduced val 0.03603 / test 0.03763 exactly; xLSTM final s42 best 0.04140 @18 == confirm f01; TimeMixer final s42 best_val 0.03762 @278 == confirm f02. Smoke checks: same-seed trajectory diff 0.0 (stack, Soffritto, xLSTM). **MPS is not bit-deterministic over long runs** (GAT scatter atomics: trajectories identical to ~epoch 50, ~1e-4 val divergence by epoch 100; multiarch/Option 6 same-config+seed reruns differ ~1e-4–4e-4 KL, e.g. 0.06022 vs 0.06058). CPU runs / short runs reproduce exactly.
- **Optimizer / schedule:** AdamW everywhere; constant LR; grad clip 1.0; O9 GAT & O8B & GAT baseline: one optimizer step/epoch after accumulating gradients over all 20 training chromosomes; Soffritto / EMA / O7 / O8A / CV: one step per 32-bin chunk (1,484 steps/epoch); xLSTM one step per chunk; TimeMixer/TSMixer/DLinear batch 8 segments (TimeMixer 12 steps/ep); ModernTCN 1 whole chromosome/step (22 steps/ep); stack 13 steps/ep (256-bin segments, batch 16); windowed transformers batch 128 (363 steps/ep); GenomicBERT/patch batch 256.

### 4.3 Hardware, concurrency, memory
- **Hardware:** Apple M3, 8 CPU cores (4P+4E), 16 GB unified memory, macOS arm64, Python 3.11.12, torch 2.6.0, MPS (**no CUDA**), torch_geometric 2.8.1 (GAT only), optuna 4.3.0. Long runs wrapped in `caffeinate -dimsu`.
- **Concurrency:** stack tiny (13 steps/ep; 13–21 s/run; peak RSS 656–668 MB; MPS driver ~1.2 GB incl. ~1.1 GB baseline). Soffritto / EMA / O7 / O8A: CPU-dispatch bound, 6 concurrent processes ≈ 6× aggregate (~0.7–1.2 GB RSS each, ≈5–7 GB total; 8 concurrent slower, no gain); peak MPS driver ~170–200 MB. xLSTM: 4 single-thread CPU processes (3.2× aggregate; 1.1–2.2 GB RSS group). TimeMixer: 3 MPS processes (1.8×; RSS 894–975 MB + driver 443 MB each). O5 baselines: 2–3 MPS procs (peak RSS sums ≤ ~1.5 GB, MPS driver ≤ 1.13 GB). O6: 4 MPS procs (real epoch 14–20 s; ~350–460 MB RSS + 92–187 MB driver each). GenomicBERT/patch: 3 MPS workers (d64 4.6 s/epoch single synthetic → 2.4 s at 3 workers; real 7–20 s data-loader bound). GAT: ~4–6 s/epoch alone, 3–4 concurrent OK, 6 workers HPO sweet spot (~6.8 GB RSS); a 6-worker large-GAT finals attempt swapped (5.5 GB swap, ~33 s/epoch) → finals at 4 workers, 10–11.5 s/epoch. **GAT on MPS collides with Soffritto processes** (Soffritto epoch 36 s → 85–95 s) → GAT run separately; first 8B HPO attempt aborted (`runs/gat_hic/_opt8b_aborted/`). multiarch windowed: strictly sequential, peak MPS driver ≤ 2.44 GB, RSS ≤ 2.1 GB. Peak memory never approached 16 GB except the deliberately oversized TimeMixer bench config (10.7 GB RSS sum at 8 CPU procs, no OOM).

### 4.4 Testing procedure and artifacts
- At end of each final run: reload best-val checkpoint → full metrics on val chr6 and **once** on test chr9 (chr9 split built/loaded only then); metrics saved as `metrics.json` (`final.val`, `final.test`: KL, MAE, MSE, RMSE, SpearmanR, Wasserstein, KSstat, KL_batchmean_rows) + per-epoch `history`.
- Saved predictions per run: full-chrom `test_predictions.npz` (archzoo `az_*`; EMA also `predictions_all_arms.npz`), multiarch `test_predictions.npz`, GAT `preds_logp.npz` + `preds_val.npy` + `preds_test.npy`; plus `config.json`, `run_meta.json`, `best_model.pt`, `train.log`. `.ivmex/experiments/<run_id>/` records hold `run.json`, config, command, environment, metrics.
- Windowed models: val chr6 = 3,310 windows, test chr9 = 2,172 windows (32-bin windows, label 16, predict 1 bin); full-chrom: one forward per chromosome, val chr6 = 3,342 bins, test chr9 = 2,204 bins.
- **Ensembles (inference-time, no retraining):** combine saved per-row log-prob predictions of best-val checkpoints over member runs; members aligned on the intersection of CSV row indices (full-chrom 3,342 / 2,204 rows; windowed `[32:]` 3,310 / 2,172 rows). Protocols: `prob_avg` = mean of renormalised distributions; `logp_avg` = `log_softmax(mean logp)`. Protocol chosen on **val chr6 only** (lower mean val KL over all 56 reported ensembles: `logp_avg` 0.049359 vs `prob_avg` 0.049497; val wins 36 vs 20); test chr9 reported once for the chosen protocol, `prob_avg` shown alongside (often slightly better on test, not re-selected). Final member set = 72 members (36 multiarch + 15 GAT + 20 archzoo + frozen teacher); 128 ensembles evaluated; post-hoc 20-member = teacher + Soffritto 9f/10f seeds (6) + stack 9f/10f (6) + EMA 9f/10f (6) + CV5 ensemble (1). **Post-hoc / offline ensembles are val-selected uniform averages of best-val checkpoints → optimistic by construction, not single-model claims.**
- 5-fold CV ensemble: 5 fold models (each trained on 16/20 train chroms, early stop on global val chr6), uniform average, protocol `logp_avg` chosen on val chr6.

### 4.5 Reproduce: code locations and commands
Run artifacts live under `transofritto/runs/...`: `archzoo/az_*` (options 1–8, 10), `gat_hic/gat_hic_h1_*` (GAT baseline, 8B, 9), `multiarch_hic/mh_*`, `final_*` (HiCHybrid), `runs/archzoo/_hpo_stack/`, `_ema_tune/`, `_ensemble/`, `_opt78_hpo/`, `_opt34_hpo/`, `_opt34_finals/`, `_opt5_hpo/`, `_opt6_hpo/`, `_opt10_hpo/`, `_opt10b_pretrain/`, `runs/gat_hic/_opt8b_*`, `_opt9_{hpo,confirm,finals}/`.
Code: `transofritto/repo/transofritto/archzoo_hic/` (options 1–8, 10; see its `README.md`), `repo/transofritto/multiarch_hic/`, `repo/GAT/hic_gat/`, `repo/transofritto/hic_hybrid/`, `repo/soffritto/`. Environment: `PY=/opt/anaconda3/envs/sago/bin/python`; `cd transofritto; export PYTHONPATH=repo`.

```bash
# Option 1 + 2
$PY repo/transofritto/archzoo_hic/tune_stack.py --n_features 9 --trials 45 --epochs 120 --patience 40 --seed 42
$PY repo/transofritto/archzoo_hic/run_stack_finals.py
$PY repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 42 --val_only --run_id az_ema_tune_9f_s42 --device mps
$PY repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps
$PY repo/transofritto/archzoo_hic/ensemble_offline.py && $PY repo/transofritto/archzoo_hic/summarize_archzoo.py
# Options 7 + 8A, 8B
$PY repo/transofritto/archzoo_hic/tune_opt7.py --nf 9 --concurrency 6
$PY repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1
$PY repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt7_finals_9f_jobs.json --concurrency 6
$PY repo/GAT/hic_gat/run_gat_edge.py hpo --concurrency 6 --epochs 100 --patience 20
$PY repo/GAT/hic_gat/run_gat_edge.py finals --concurrency 6 --epochs 200 --patience 30
# Options 3 + 4
$PY repo/transofritto/archzoo_hic/tune_opt34.py --arch xlstm --study xlstm_9f --nf 9 --workers 4 --trials_per_worker 5 --epochs 40 --patience 12 --seed 42 --device cpu --cpu_threads 1
$PY repo/transofritto/archzoo_hic/tune_opt34.py --arch timemixer --study timemixer_9f --nf 9 --workers 2 --trials_per_worker 10 --epochs 120 --patience 30 --seed 42 --device mps
$PY repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt34_finals/jobs_xlstm.json --concurrency 4
# Options 5 + 6
$PY repo/transofritto/archzoo_hic/tune_opt5.py --arch moderntcn --study opt5_moderntcn_10f --nf 10 --workers 3 --trials_per_worker 6 --epochs 70 --patience 20 --device mps
$PY repo/transofritto/archzoo_hic/tune_opt6.py --study opt6_ms_10f_teacher --nf 10 --mode teacher_history --workers 3 --trials_per_worker 7 --epochs 70 --patience 18 --seed 42 --device mps
$PY repo/transofritto/archzoo_hic/run_opt6_finals.py --jobs runs/archzoo/_opt6_hpo/finals_opt6_jobs.json --concurrency 4
# Options 9 + 10
$PY repo/GAT/hic_gat/tune_gat_honest.py --study opt9_gat_9f --nf 9 --workers 6 --trials_per_worker 4 --epochs 90 --patience 12 --seed 42 --device mps
$PY repo/GAT/hic_gat/tune_gat_honest.py --study opt9_finals --fixed_configs runs/gat_hic/_opt9_hpo/finals_jobs.json --run_root runs/gat_hic --list_dir runs/gat_hic/_opt9_finals --workers 4 --epochs 240 --patience 40 --device mps
$PY repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10_bert_finals/jobs.json --concurrency 3
$PY repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10b_finals/jobs.json --concurrency 3
```

Full exact command lists: `archzoo_hic/README.md` "Reproduce" sections, `GAT/hic_gat/README.md`, `multiarch_hic/README.md`, `hic_hybrid/README.md`, and each run's `run.json` / `run_meta.json` `command` field.

---

## 5. Provenance

### 5.1 Repo
- Branch `hic-integration`, HEAD `0e91c58` (local only, no upstream → **not pushed**; working tree clean at check time). Recent commits: `d436f6f` (Options 9–10 code), `0e91c58` (report provenance line), `e628af0` (Option 6 bench note), `c8b8ddd` (Options 5–6), `5b3d1bc` (Options 3–4), `6517a73` (Options 7–8 records), `cb1200f` / `9b0dbd5` / `e680eb3` (Options 7–8), `ac47443` (Options 1–2 summarizer), `80591a0`, `38034af` (Options 1–2 package).
- Many `.ivmex` run records have `dirty=true` because finals ran before their code commit (documented in reports); training code paths are those committed at `d436f6f`/`0e91c58` (M15) and earlier option commits.
- Harness data: `transofritto/data/H1_genomic_hic.csv` (52,770 rows; sha256 `5caffa8f…`); GAT Hi-C features `data/gat_hic/H1_features_hic.npz`; frozen teacher `transofritto/data/teachers/H1_intra_cell_line_model.pth`.

### 5.2 Key reports (all under `transofritto/runs/`)
- `MASTER_EXPERIMENTS_REPORT.md` — master report (135 lines; delivered 2026-12-28); `archzoo/REPORT.md`, `archzoo/TABLES.md`, `archzoo/RESULTS.json` — options 1–2 + aggregate.
- `archzoo/OPT7_LOSSES_REPORT.md`, `archzoo/OPT8_HIC_TOPOLOGY_REPORT.md`, `archzoo/OPT78_TABLES.md`, `archzoo/OPT78_RESULTS.json`.
- `archzoo/OPT3_XLSTM_REPORT.md`, `archzoo/OPT4_TIMEMIXER_REPORT.md`, `archzoo/OPT34_TABLES.md`, `archzoo/OPT34_RESULTS.json`.
- `archzoo/OPT5_BASELINES_REPORT.md`, `archzoo/OPT6_MULTISCALE_REPORT.md`, `archzoo/OPT5_TABLES.md`, `archzoo/OPT6_TABLES.md`, `archzoo/OPT5_RESULTS.json`, `archzoo/OPT6_RESULTS.json`.
- `archzoo/OPT9_GAT_TUNING_REPORT.md`, `archzoo/OPT10_GENOMICBERT_PRETRAIN_REPORT.md`, `archzoo/OPT910_TABLES.md`, `archzoo/OPT910_RESULTS.json`.
- `multiarch_hic/MULTISEED_REPORT.md`, `multiarch_hic/SUMMARY.md`, `multiarch_hic/SEED42_REPORT.md`.
- `NIGHT_SUMMARY.md` (HiCHybrid HPO + finals), `GAT_HIC_SUMMARY.md`, `HIC50_SUMMARY.md`.
- READMEs: `repo/transofritto/archzoo_hic/README.md`, `repo/GAT/hic_gat/README.md`, `repo/transofritto/multiarch_hic/README.md`, `repo/transofritto/hic_hybrid/README.md`.
- Progress ledger: `.ivmex/progress.md`, M1–M15 (M11 options 1–2; M12 options 7–8; M13 options 3–4; M14 options 5–6; M15 options 9–10 + master report delivered).

### 5.3 Source conflicts / doc nits found while compiling (and which source was used)
1. **Option 9 GAT `gat_layers` (material):** `OPT9_GAT_TUNING_REPORT.md`, master Table B/README/progress describe the final config as `gat_layers 2` (run ids `...L2...`, CLI `--gat_layers 2`), but **all 6 final `run_meta.json` files record `gat_layers: 1`** (confirm and HPO trial t015 too), params are 315,408 (9f) / 316,944 (10f), and the saved `best_model.pt` state dict contains a single GAT layer (`gat.gat.*`). Cause: `repo/GAT/hic_gat/train_gat_hic.py` `main()` does not pass `args.gat_layers` into `GATHiCTrainer` (default 1). **This file records "1 layer effective" and flags the report label `L2` as unverified.**
2. **Option 9 cap binding:** master report takeaway 6 & footnote 5 say "3/6"; master Table B rows (2/3 per nf) and `OPT910_RESULTS.json` / progress ledger say **4/6** (9f s42, s44; 10f s43, s44). Used **4/6**.
3. **Option 4 HPO trial count:** report says "21 trials (complete 18, pruned 0)"; `trials.json` holds 18 completed, 21 created (3 in-flight killed). Written "21 created / 18 completed".
4. **Option 3 HPO:** report says "20 trials (complete 14, pruned 6, fail 0)"; progress/README say 6 failed with NaN loss recorded as PRUNED (all lr ≥ 1.4e-3). Written "14 complete, 6 NaN-diverged (recorded PRUNED)".
5. **Option 7 verdict wording:** OPT7 report says "10f entropy EMA beats EMA Soffritto 10f on val & test (means)"; paired Δ −0.00013 / −0.00004 (2/3) → treated as ≈ EMA, not a gain (master Table B wording used).
6. **Option 5 TSMixer best epoch:** report table says best ep 118; README says "~110/120" (approx). Used report value 118 (only in HPO notes).
7. **Option 8A `graph_layers`:** config.json records `graph.layers: 2` and tag `_L2`; run ids/report use `_L1` (effective 1; layers unused in input mode, `params_graph` 0). Noted only; no numeric effect.
8. **Offline ensemble doc staleness:** `_ensemble/OFFLINE_ENSEMBLE.md` method text says "12 H1 GAT runs" and "17 archzoo runs"; actual final member set is 15 GAT + 20 archzoo (72 members, progress M11). Ensemble numbers are from the final run and match `offline_ensemble.json`.
9. **Multiarch 9f teacher-history:** seed-42 only (by design); 9f paired Δs are n=1 — marked in tables and in the Option 10A rows (paired Δs vs PatchTST/iTransformer teacher for 9f are n=1).
