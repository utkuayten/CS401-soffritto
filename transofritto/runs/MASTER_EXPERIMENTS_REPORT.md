# Transofritto Hi-C — Master Experiments Report (light)

- **Scope:** all H1 trials, project start → end (prior M1–M10 + archzoo options 1–10). Metric = KL, **lower is better**; values are **3 seeds (42/43/44) mean ± sd** unless marked.
- **Honest protocol (all rows):** train chr1–22\{6,9}; train-only scalers; select/early-stop on **val chr6**; **test chr9 scored once** with the best-val checkpoint. "HPO (val)" = val-chr6 only, seed 42, test split never built.
- **Features:** `9f` = 6 histones + GC + gene_density + 2-stage; `10f` = 9f + `HiC` (= hic_eig100, 100 kb A/B eigenvector); `T` = teacher-history (frozen 9f Soffritto probs, last 16 steps + zero pad); `eig50` = native 50 kb eigenvector.
- **Full-chrom vs windowed:** full-chrom models read the whole chromosome; **windowed** models use 32-bin windows (seq 32 / label 16 / pred 1; val 3,310 / test 2,172 rows) — cross-protocol comparisons are reference only.
- **Teacher ref (H1 frozen, full-chrom 9f):** val chr6 **0.03687** / chr9 **0.03883**. H9 0.04379 / 0.06082 · HCT116 0.06374 / 0.05044 · mESC 0.04706 / 0.03875 · mNPC 0.05116 / 0.05115.

| Reference (same H1 protocol) | In | val chr6 KL | test chr9 KL |
|---|---|---|---|
| Frozen Soffritto teacher (full-chrom) | 9f | 0.03687 | 0.03883 |
| Raw Soffritto, retrained (multiarch, full-chrom) | 9f | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 |
| Raw Soffritto, retrained (multiarch, full-chrom) | 10f | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 |

## Table A — Prior trials (M1–M10)

| Implementation / variant | In | Protocol / HPO / seeds | val chr6 KL | test chr9 KL | Verdict / notes |
|---|---|---|---|---|---|
| HiCHybrid (Informer + frozen LSTM-teacher decoder) · H1 no-HiC | 9f | Optuna 30 trials (6 ep) → trial-15 config; 15 ep / pat 3; 32-bin; 3 seeds | 0.06210 ± 0.00064 | 0.06401 ± 0.00238 | baseline (1.6–1.7× teacher) |
| HiCHybrid · H1 +HiC eig100 | 10f | same; 3 seeds | 0.06027 ± 0.00027 | 0.06473 ± 0.00035 | val better 3/3 (−0.00184); test 1/3 (+0.00071) n.s. |
| HiCHybrid · H1 +HiC eig250 | 10f | same; 3 seeds | 0.05986 ± 0.00050 | 0.06564 ± 0.00109 | best val channel; test worse |
| HiCHybrid · H1 +HiC locoe50 | 10f | same; 3 seeds | 0.06124 ± 0.00025 | 0.06549 ± 0.00120 | weaker |
| HiCHybrid · H1 +HiC eig50 (Round 3, native 50 kb) | 10f | same; 3 seeds | 0.06020 ± 0.00026 | 0.06458 ± 0.00023 | ≈ eig100 (Δ −0.00007 / −0.00015); val vs 9f 3/3, test 1/3 |
| HiCHybrid · H9 (hic / 9f no-HiC) | 10f | H1-tuned config; 3 seeds | 0.07130 ± 0.00171 | 0.10453 ± 0.00273 | 9f: 0.07247 ± 0.00131 / 0.09290 ± 0.00006; test worse 0/3 with HiC |
| HiCHybrid · HCT116 (hic / 9f no-HiC) | 10f | same; 3 seeds | 0.10533 ± 0.00541 | 0.06312 ± 0.00027 | 9f: 0.10330 ± 0.00096 / 0.06337 ± 0.00095; mixed |
| HiCHybrid · mESC (hic / 9f no-HiC) | 10f | same; 3 seeds | 0.09885 ± 0.00193 | 0.08709 ± 0.00088 | 9f: 0.10056 ± 0.00665 / 0.09108 ± 0.00354; test 3/3 but 1 early-stopped seed drives it |
| HiCHybrid · mNPC (hic / 9f no-HiC) | 10f | same; 3 seeds | 0.07828 ± 0.00041 | 0.08136 ± 0.00088 | 9f: 0.08168 ± 0.00322 / 0.07740 ± 0.00398; test worse 3/3 |
| GAT+BiLSTM (GATxSoffritto, full-chrom graph) · 9f | 9f | 100 ep (cap binding), 1 step/ep; 3 seeds | 0.05632 ± 0.00193 | 0.05679 ± 0.00219 | baseline |
| GAT+BiLSTM · +HiC eig100 | 10f | same; 3 seeds | 0.05799 ± 0.00215 | 0.05546 ± 0.00076 | val worse 0/3; test 2/3 within noise |
| GAT+BiLSTM · +HiC eig50 | 10f | same; 3 seeds | 0.05826 ± 0.00265 | 0.05635 ± 0.00109 | val worse 0/3; ≈ eig100 |
| GAT+BiLSTM · +HiC eig250 | 10f | same; 3 seeds | 0.05826 ± 0.00254 | 0.05566 ± 0.00087 | no gain |
| GAT+BiLSTM · +HiC locoe50 | 10f | same; 3 seeds | 0.06083 ± 0.00349 | 0.05767 ± 0.00266 | no gain |
| multiarch_hic · Soffritto plain | 9f | full-chrom; 200 ep / pat 30; 3 seeds | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 | anchor, 1.05–1.07× teacher |
| multiarch_hic · Soffritto plain | 10f | same; 3 seeds | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 | Hi-C null |
| multiarch_hic · Autoformer plain (dropout 0.0 tuned val-only) | 9f | windowed; 150 ep / pat 25; 3 seeds | 0.17509 ± 0.01567 | 0.20257 ± 0.03696 | weak / noisy (4.1–5.2× teacher) |
| multiarch_hic · Autoformer plain | 10f | same; 3 seeds | 0.16551 ± 0.01135 | 0.17713 ± 0.00451 | noisy, not established |
| multiarch_hic · Autoformer T | 10f | same; 3 seeds | 0.15972 ± 0.03212 | 0.16017 ± 0.02796 | weak / noisy teacher gain (2/3) |
| multiarch_hic · iTransformer plain | 9f | windowed; 150 ep / pat 25; 3 seeds | 0.06682 ± 0.00078 | 0.08156 ± 0.00280 | best plain windowed |
| multiarch_hic · iTransformer plain | 10f | same; 3 seeds | 0.07018 ± 0.00225 | 0.09155 ± 0.00277 | Hi-C consistently worse (0/3) |
| multiarch_hic · iTransformer T | 10f | same; 3 seeds | 0.06005 ± 0.00095 | 0.06454 ± 0.00123 | robust teacher gain (3/3 both) |
| multiarch_hic · PatchTST plain | 9f | windowed; 100 ep / pat 20; 3 seeds | 0.08358 ± 0.00054 | 0.08695 ± 0.00105 | — |
| multiarch_hic · PatchTST plain | 10f | same; 3 seeds | 0.08264 ± 0.00125 | 0.08527 ± 0.00121 | Hi-C null / tiny |
| multiarch_hic · PatchTST T | 10f | same; 3 seeds | 0.05851 ± 0.00016 | 0.06428 ± 0.00090 | robust teacher gain (3/3 both); best vendored windowed |

*Table A notes:* HiCHybrid "eig250/locoe50" replace the 10th column; its HPO was 6-epoch-budget val-only. multiarch 9f teacher_history is seed-42 only (supplementary): Autoformer 0.15666 / 0.16762, iTransformer 0.06225 / 0.06504, PatchTST 0.06002 / 0.06391. GAT legacy/leaky anchors excluded (footnote 10).

## Table B — archzoo options 1–10 (H1, honest protocol)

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

*Table B notes:* Option 1 stack input = concat([frozen teacher log-probs, features]) → residual δ on log-probs (zero-init head). Option 2 EMA/SWA arms use decay 0.9999 / W=5 chosen on one val-only run (s42, 9f), reused for 10f. Option 5 HPO was on 10f only (9f reuses config); finals at 350 / 400 / 800 ep because HPO caps were binding. Option 6 models are a new compact `MSWindowTransformer`, not the vendored PatchTST/iTransformer cores; matched ablation (single-seed val): rope no-scales 0.05854, alibi+scales 0.05855, abs no-scales 0.05956, rope+scales 0.06051, abs+scales 0.06058. Option 10B pretrain = masked-patch reconstruction on train chroms only (mask 0.5, 40 ep, fine-tune lr 3e-4).

## Key takeaways

1. **Best single model:** Soffritto + **EMA 0.9999, 10f** → val 0.03698 / **test 0.03536** (± 0.00030 / 0.00058); beats raw Soffritto 3/3 on both splits. 9f EMA 0.03740 / 0.03585. SWA5 is weaker.
2. **Best non-EMA single = teacher-stacked residual corrector (Option 1):** 10f mlp val **0.03575** / test **0.03727**; 9f conv 0.03610 / 0.03783 — both beat the frozen teacher on val and test, 3/3 seeds. Ablations show the gain is mostly local post-processing of teacher log-probs (`teacher_only` 0.03626 / 0.03793 ≈ 9f stack; `features_only` 0.04456 / 0.04294).
3. **Ensembling:** 0.0342–0.0356 test. Soffritto 9f 3-seed 0.03643; 9f+10f 6-seed 0.03577; teacher+EMA9f 0.03456; EMA 6-seed 0.03416; **post-hoc** 20-member 0.03427 / 0.03474 (logp), 0.03457 (prob) — optimistic by construction.
4. **TimeMixer is the first from-scratch backbone to beat raw Soffritto** (9f 0.03766 / 0.03848; 10f 0.03734 / 0.03829; 3/3 both splits; on par with frozen teacher on test). **TimeMixer + EMA0.99** is the 3rd-best single model (9f 0.03727 / 0.03718; 10f 0.03649 / 0.03665) — still behind EMA Soffritto 10f on test (+0.00129, 1/3).
5. **No gain from losses (Opt 7), Hi-C topology (Opt 8A), GAT edge bias (8B), xLSTM (Opt 3):** all ≈ or worse than their baselines; xLSTM 9f 0.04189 / 0.04212, 10f 0.04274 / 0.04383. Label smoothing hurt.
6. **GAT tuned (Opt 9, 240 ep) improved a lot but stays behind:** best 10f (no edge) 0.04022 / 0.04295, 9f (gauss edge) 0.04219 / 0.04384; behind raw Soffritto 10f, EMA, stack, TimeMixer; 240-ep cap still binding 4/6 → conservative. **Autoformer remains weak/noisy** (0.16–0.20).
7. **Windowed gap persists:** best windowed = GenomicBERT 10f + teacher-history 0.05714 / 0.06131 and masked-patch pretrained 10f 0.05787 / 0.06183 (pretraining −0.003…−0.005, 3/3) — still ~+0.020 / +0.022 above the frozen teacher. Teacher-history decoding is the robust windowed lever (iTransformer/PatchTST, 3/3 both splits).
8. **Hi-C (10f − 9f) verdict:** null/negative on strong full-chrom models (Soffritto, EMA, TimeMixer, xLSTM; stack Δ confounded) and consistently helps **only weak backbones** (ModernTCN / TSMixer / DLinear, 3/3 val+test), the windowed Opt 6 / GenomicBERT models, and 9f-only GAT edge bias. Not a general Hi-C benefit.
9. **Test-chr9 ranking (mean):** post-hoc ens 0.03474\* < EMA S10f 0.03536 < EMA S9f 0.03585 < TM+EMA0.99 10f 0.03665 < stack 10f 0.03727 < stack 9f 0.03783 < raw S10f 0.04073 < GAT tuned 10f 0.04295 < best windowed 0.06131 ≪ Autoformer 0.16017 (\*val-selected, post-hoc).

## Footnotes & caveats

1. **HPO optimism:** all HPO / tuning / ablations are val-chr6-only, seed 42 → optimistic. Finals are 3 seeds (42/43/44) unless marked 1 seed (stack ablations s42; 5-fold CV 1 seed; EMA / SWA / TimeMixer EMA decay tuned on one val-only run; Option 6 ablation single seed).
2. **Scope:** H1 only; `HiC` = hic_eig100 (eig50 / eig250 / locoe50 only where listed). Non-H1 cells were run only for HiCHybrid with the H1-tuned config (1.26–2.27× teacher) → Hi-C conclusions there are confounded. 9f teacher_history runs (multiarch) are seed 42 only.
3. **Stack Hi-C Δ is architecture-confounded:** 9f final is conv, 10f final is mlp (HPO picked different families). Like-for-like evidence is val-only HPO bests per family (10f better in conv/mlp/bilstm by 0.0003–0.0005).
4. **TimeMixer EMA decay scaling:** Soffritto's per-step 0.9999 ≈ 830 epochs at TimeMixer's 12 steps/epoch → literal 0.9999 control val 0.13154 ± 0.00288 / test 0.12516 ± 0.00454. Data-normalized equivalent `0.9999^128 ≈ 0.9873` → decay 0.99 chosen (0.98 was 1.2e-4 better on val, not chosen).
5. **Option 9 caps:** HPO 9f 24 trials at 90 ep; 10f 5 completed (+2 failed enqueues) at 70 ep; confirm 5 val-only runs at 220 ep; finals 240 ep, cap binding 4/6 (best ep 108–234, 4/6 at 240 cap) → GAT numbers are conservative. Option 3 HPO: 20 trials, 6 NaN-diverged (lr ≥ 1.4e-3). Option 4 HPO: 21 launched, 18 completed (report says 21; `trials.json` 18). Option 10A search: 8 launches (3 complete, 2 pruned) replaced by 7 val-only grid probes + 4 confirm.
6. **Windowed vs full-chrom:** windowed rows (multiarch Autoformer/iTransformer/PatchTST, Option 6, Option 10) use 32-bin windows; full-chrom rows (teacher, Soffritto, stack, EMA, TimeMixer, Option 5, GAT) cover the whole chromosome. Ratios to the teacher (1.05–5.2×) are reference only. Soffritto window-matched: 9f 0.03926 / 0.04100, 10f 0.03870 / 0.04078.
7. **Ensembles:** protocol chosen on val chr6 (`logp_avg`); prob_avg often slightly better on test but not re-selected; post-hoc / offline member pools are val-selected uniform averages of best-val checkpoints → optimistic, not single-model claims.
8. **Option 7:** only tested single variants on calibrated grids (no combinations); HPO bests ≤ 0.0013 did not replicate; plain KL kept. Option 7 `10f entropy EMA` beats EMA S10f on means only — paired Δ −0.00013 / −0.00004 (2/3) → treated as ≈ EMA.
9. **Excluded legacy / non-comparable numbers:** historical GAT npy KL 0.05800 and mESC 0.03904 (test-selected, chr6 in training; leaky); GAT legacy anchors 9f 0.05223 / 10f 0.05490 (same leaky protocol); pre-ledger cs402 ~0.018 and transofritto_v2 0.051448 (different protocol/metric); GAT 100-ep baselines are not same-budget with 200/240-ep rows.
10. **Provenance:** repo branch `hic-integration`, HEAD `0e91c58` (not pushed; no upstream). Options 1–8 from ledger M11/M12 + TABLES; options 3–6 from M13/M14 + TABLES; options 9–10 from `OPT9_GAT_TUNING_REPORT.md`, `OPT10_GENOMICBERT_PRETRAIN_REPORT.md`, `OPT910_TABLES.md` (ledger M1–M15 written; final report delivered 2026-12-28). Source of truth = saved `metrics.json` / report tables; all values re-checked against `TABLES.md`, `OPT78_TABLES.md`, `OPT910_TABLES.md`, `NIGHT_SUMMARY.md`, `GAT_HIC_SUMMARY.md`, `HIC50_SUMMARY.md`, `MULTISEED_REPORT.md`.
