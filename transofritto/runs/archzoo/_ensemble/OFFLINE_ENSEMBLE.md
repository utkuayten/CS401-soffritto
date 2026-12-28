# OFFLINE ENSEMBLING OF SAVED PREDICTIONS (Option 2.1)

Generated: 2026-12-27T20:17:34+03:00 — script `repo/transofritto/archzoo_hic/ensemble_offline.py`

## Method

* Members: saved per-row log-probability predictions of the 36 `multiarch_hic` runs (`runs/multiarch_hic/mh_*/test_predictions.npz`), the 12 H1 GAT+BiLSTM runs (`runs/gat_hic/gat_hic_h1_*/preds_logp.npz`, whole chromosome), the frozen H1 Soffritto teacher (deterministic full-chromosome forward; val chr6 KL 0.03687 / test chr9 KL 0.03883) and any `runs/archzoo/az_*` runs present when the script is run. No model is retrained.
* Row alignment: members are aligned on the intersection of CSV row indices per split. Full-chromosome members cover all rows of chr6 (3342) / chr9 (2204); windowed members (iTransformer/PatchTST/Autoformer, `seq_len=32`) cover rows `[32:]` (3310 / 2172). Mixed / cross-arch ensembles therefore use the common rows `[32:]` (reported as `rows`).
* Protocols: `prob_avg` = arithmetic mean of member probability distributions, renormalised (KL(q‖p) is convex in p, so prob_avg KL ≤ mean single KL always); `logp_avg` = `log_softmax(mean logp)` (normalised geometric mean).
* **Protocol chosen by VAL chr6 only:** `logp_avg` (rule: lower MEAN val chr6 KL across the 56 ensembles: prob_avg 0.049497, logp_avg 0.049359; val win counts prob 20 / logp 36); test chr9 is reported once for the chosen protocol and the other protocol is shown for comparison only. Nothing (member, weight, protocol) was selected on test chr9.
* Sanity: recomputed single-run KL from the npz files matches saved `metrics.json` for 36 runs (max abs diff 7.52e-08).

## ENSEMBLES (val = chr6, test = chr9; KL lower is better)


### Within-condition seed ensembles (same arch/features/mode, 3 seeds)


| ensemble | n | rows | val mean single | val logp_avg (val-selected) | val Δ vs mean single | val prob_avg | test mean single | test logp_avg | test Δ vs mean single | test prob_avg |
|---|---|---|---|---|---|---|---|---|---|---|
| `seeds::mh_autoformer_10f_plain` | 3 | 3310 | 0.16551 | 0.13590 | -0.02961 | 0.13705 | 0.17713 | 0.14601 | -0.03112 | 0.14531 |
| `seeds::mh_autoformer_10f_teacher` | 3 | 3310 | 0.15972 | 0.12436 | -0.03536 | 0.12654 | 0.16017 | 0.12481 | -0.03535 | 0.12635 |
| `seeds::mh_autoformer_9f_plain` | 3 | 3310 | 0.17509 | 0.14301 | -0.03209 | 0.14120 | 0.20257 | 0.16680 | -0.03577 | 0.16390 |
| `seeds::mh_itransformer_10f_plain` | 3 | 3310 | 0.07018 | 0.06412 | -0.00606 | 0.06398 | 0.09155 | 0.08051 | -0.01104 | 0.08005 |
| `seeds::mh_itransformer_10f_teacher` | 3 | 3310 | 0.06005 | 0.05739 | -0.00266 | 0.05732 | 0.06454 | 0.06183 | -0.00271 | 0.06159 |
| `seeds::mh_itransformer_9f_plain` | 3 | 3310 | 0.06682 | 0.06324 | -0.00358 | 0.06322 | 0.08157 | 0.07608 | -0.00549 | 0.07506 |
| `seeds::mh_patchtst_10f_plain` | 3 | 3310 | 0.08264 | 0.08058 | -0.00206 | 0.08061 | 0.08527 | 0.08334 | -0.00194 | 0.08326 |
| `seeds::mh_patchtst_10f_teacher` | 3 | 3310 | 0.05851 | 0.05659 | -0.00192 | 0.05660 | 0.06428 | 0.06223 | -0.00206 | 0.06219 |
| `seeds::mh_patchtst_9f_plain` | 3 | 3310 | 0.08358 | 0.08197 | -0.00161 | 0.08193 | 0.08695 | 0.08531 | -0.00164 | 0.08521 |
| `seeds::mh_soffritto_10f_plain` | 3 | 3342 | 0.03887 | 0.03613 | -0.00274 | 0.03602 | 0.04073 | 0.03756 | -0.00317 | 0.03714 |
| `seeds::mh_soffritto_9f_plain` | 3 | 3342 | 0.03932 | 0.03544 | -0.00388 | 0.03557 | 0.04096 | 0.03690 | -0.00406 | 0.03643 |
| `seeds::gat_hic_h1_10f` | 3 | 3342 | 0.05799 | 0.05467 | -0.00332 | 0.05423 | 0.05546 | 0.05212 | -0.00334 | 0.05206 |
| `seeds::gat_hic_h1_10f_eig250` | 3 | 3342 | 0.05826 | 0.05515 | -0.00311 | 0.05475 | 0.05566 | 0.05245 | -0.00322 | 0.05243 |
| `seeds::gat_hic_h1_10f_eig50` | 3 | 3342 | 0.05826 | 0.05473 | -0.00353 | 0.05442 | 0.05635 | 0.05294 | -0.00341 | 0.05295 |
| `seeds::gat_hic_h1_10f_locoe50` | 3 | 3342 | 0.06083 | 0.05770 | -0.00313 | 0.05757 | 0.05767 | 0.05420 | -0.00348 | 0.05422 |
| `seeds::gat_hic_h1_9f` | 3 | 3342 | 0.05632 | 0.05318 | -0.00313 | 0.05303 | 0.05679 | 0.05373 | -0.00306 | 0.05363 |

### Cross-architecture ensembles (windowed models, common rows [32:])


| ensemble | n | rows | val mean single | val logp_avg (val-selected) | val Δ vs mean single | val prob_avg | test mean single | test logp_avg | test Δ vs mean single | test prob_avg |
|---|---|---|---|---|---|---|---|---|---|---|
| `xarch::it10t+pt10t` | 6 | 3310 | 0.05928 | 0.05619 | -0.00309 | 0.05615 | 0.06441 | 0.06118 | -0.00323 | 0.06103 |
| `xarch::it10t+pt10t+it9t+pt9t` | 8 | 3310 | 0.05974 | 0.05645 | -0.00330 | 0.05645 | 0.06443 | 0.06107 | -0.00336 | 0.06094 |
| `xarch::it10t+pt10t+it10p+pt10p` | 12 | 3310 | 0.06785 | 0.05737 | -0.01047 | 0.05784 | 0.07641 | 0.06291 | -0.01350 | 0.06258 |
| `xarch::it10t+pt10t+it10p+pt10p+it9t+pt9t` | 14 | 3310 | 0.06689 | 0.05683 | -0.01006 | 0.05730 | 0.07471 | 0.06200 | -0.01270 | 0.06177 |
| `xarch::all_windowed_except_autoformer` | 20 | 3310 | 0.06938 | 0.05836 | -0.01102 | 0.05886 | 0.07757 | 0.06336 | -0.01422 | 0.06304 |
| `xarch::all_multiarch_36` | 36 | 3310 | 0.09109 | 0.05508 | -0.03600 | 0.05975 | 0.09956 | 0.05902 | -0.04053 | 0.06275 |

### Full-chromosome ensembles (all rows; teacher / Soffritto / GAT / archzoo)


| ensemble | n | rows | val mean single | val logp_avg (val-selected) | val Δ vs mean single | val prob_avg | test mean single | test logp_avg | test Δ vs mean single | test prob_avg |
|---|---|---|---|---|---|---|---|---|---|---|
| `full::soffritto9f_seeds` | 3 | 3342 | 0.03932 | 0.03544 | -0.00388 | 0.03557 | 0.04096 | 0.03690 | -0.00406 | 0.03643 |
| `full::soffritto10f_seeds` | 3 | 3342 | 0.03887 | 0.03613 | -0.00274 | 0.03602 | 0.04073 | 0.03756 | -0.00317 | 0.03714 |
| `full::soffritto9f10f_seeds` | 6 | 3342 | 0.03910 | 0.03497 | -0.00413 | 0.03495 | 0.04085 | 0.03631 | -0.00454 | 0.03577 |
| `full::teacher+soffritto9f` | 4 | 3342 | 0.03871 | 0.03482 | -0.00389 | 0.03495 | 0.04042 | 0.03640 | -0.00403 | 0.03608 |
| `full::teacher+soffritto10f` | 4 | 3342 | 0.03837 | 0.03522 | -0.00315 | 0.03515 | 0.04026 | 0.03670 | -0.00355 | 0.03629 |
| `full::teacher+soffritto9f10f` | 7 | 3342 | 0.03878 | 0.03466 | -0.00411 | 0.03467 | 0.04056 | 0.03608 | -0.00448 | 0.03562 |
| `full::gat9f_seeds` | 3 | 3342 | 0.05632 | 0.05318 | -0.00313 | 0.05303 | 0.05679 | 0.05373 | -0.00306 | 0.05363 |
| `full::gat10f_seeds` | 3 | 3342 | 0.05799 | 0.05467 | -0.00332 | 0.05423 | 0.05546 | 0.05212 | -0.00334 | 0.05206 |
| `full::teacher+gat9f+gat10f` | 7 | 3342 | 0.05425 | 0.04804 | -0.00622 | 0.04812 | 0.05366 | 0.04758 | -0.00608 | 0.04792 |
| `full::teacher+soffritto+gat` | 13 | 3342 | 0.04726 | 0.03819 | -0.00907 | 0.03893 | 0.04774 | 0.03857 | -0.00918 | 0.03918 |
| `full::archzoo_all` | 20 | 3342 | 0.03822 | 0.03466 | -0.00356 | 0.03472 | 0.03835 | 0.03481 | -0.00354 | 0.03471 |
| `full::teacher+archzoo` | 21 | 3342 | 0.03816 | 0.03465 | -0.00351 | 0.03470 | 0.03837 | 0.03488 | -0.00349 | 0.03479 |
| `full::teacher+soffritto+archzoo` | 27 | 3342 | 0.03836 | 0.03434 | -0.00402 | 0.03441 | 0.03892 | 0.03479 | -0.00413 | 0.03460 |
| `full::stack9f_seeds` | 3 | 3342 | 0.03610 | 0.03603 | -0.00007 | 0.03603 | 0.03783 | 0.03775 | -0.00008 | 0.03775 |
| `full::stack10f_seeds` | 3 | 3342 | 0.03575 | 0.03557 | -0.00018 | 0.03559 | 0.03727 | 0.03714 | -0.00013 | 0.03713 |
| `full::stack9f+stack10f_seeds` | 6 | 3342 | 0.03592 | 0.03567 | -0.00025 | 0.03569 | 0.03755 | 0.03734 | -0.00021 | 0.03733 |
| `full::teacher+stack9f` | 4 | 3342 | 0.03629 | 0.03615 | -0.00015 | 0.03615 | 0.03808 | 0.03792 | -0.00016 | 0.03792 |
| `full::teacher+stack10f` | 4 | 3342 | 0.03603 | 0.03562 | -0.00040 | 0.03564 | 0.03766 | 0.03729 | -0.00037 | 0.03728 |
| `full::teacher+stack9f+stack10f` | 7 | 3342 | 0.03606 | 0.03574 | -0.00032 | 0.03576 | 0.03773 | 0.03744 | -0.00029 | 0.03744 |
| `full::teacher+soffritto9f10f+stack9f+stack10f` | 13 | 3342 | 0.03746 | 0.03428 | -0.00318 | 0.03436 | 0.03917 | 0.03574 | -0.00343 | 0.03553 |
| `full::teacher+soffritto+stack` | 13 | 3342 | 0.03746 | 0.03428 | -0.00318 | 0.03436 | 0.03917 | 0.03574 | -0.00343 | 0.03553 |
| `full::ema_9f_seeds` | 3 | 3342 | 0.03740 | 0.03625 | -0.00114 | 0.03626 | 0.03585 | 0.03474 | -0.00112 | 0.03459 |
| `full::ema_10f_seeds` | 3 | 3342 | 0.03698 | 0.03613 | -0.00085 | 0.03615 | 0.03536 | 0.03444 | -0.00092 | 0.03439 |
| `full::ema_all_seeds` | 6 | 3342 | 0.03719 | 0.03586 | -0.00132 | 0.03589 | 0.03561 | 0.03429 | -0.00132 | 0.03416 |
| `full::teacher+ema_9f` | 4 | 3342 | 0.03726 | 0.03534 | -0.00193 | 0.03540 | 0.03660 | 0.03461 | -0.00198 | 0.03456 |
| `full::soffritto9f_raw_vs_ema9` | 6 | 3342 | 0.03836 | 0.03517 | -0.00319 | 0.03527 | 0.03840 | 0.03514 | -0.00327 | 0.03482 |
| `full::cv5_folds_all` | 5 | 3342 | 0.04174 | 0.03621 | -0.00553 | 0.03641 | 0.04211 | 0.03656 | -0.00555 | 0.03631 |
| `full::teacher+cv5_ens` | 2 | 3342 | 0.03654 | 0.03520 | -0.00134 | 0.03522 | 0.03770 | 0.03636 | -0.00134 | 0.03635 |
| `full::soffritto10f_seeds+cv5_ens` | 4 | 3342 | 0.03821 | 0.03543 | -0.00278 | 0.03534 | 0.03969 | 0.03648 | -0.00321 | 0.03606 |

### Mixed-protocol ensembles (teacher restricted to windowed rows [32:])


| ensemble | n | rows | val mean single | val logp_avg (val-selected) | val Δ vs mean single | val prob_avg | test mean single | test logp_avg | test Δ vs mean single | test prob_avg |
|---|---|---|---|---|---|---|---|---|---|---|
| `mixed::teacher+it10t+pt10t` | 7 | 3310 | 0.05608 | 0.05012 | -0.00596 | 0.05008 | 0.06074 | 0.05450 | -0.00624 | 0.05375 |
| `mixed::teacher+soffritto9f+soffritto10f+it10t+pt10t` | 13 | 3310 | 0.04819 | 0.03789 | -0.01030 | 0.03848 | 0.05158 | 0.04042 | -0.01116 | 0.04051 |

### POST-HOC ensembles (teacher + Option-1 stack residual + Option-2 EMA/CV arms; members are best-val checkpoints, combined by uniform probability averaging selected on val chr6)


| ensemble | n | rows | val mean single | val logp_avg (val-selected) | val Δ vs mean single | val prob_avg | test mean single | test logp_avg | test Δ vs mean single | test prob_avg |
|---|---|---|---|---|---|---|---|---|---|---|
| `full::POSTHOC_teacher+soffritto+stack+ema+cv5` | 20 | 3342 | 0.03732 | 0.03427 | -0.00304 | 0.03435 | 0.03797 | 0.03474 | -0.00323 | 0.03457 |
| `full::POSTHOC_teacher+stack10f+cv5_ens` | 5 | 3342 | 0.03606 | 0.03501 | -0.00106 | 0.03503 | 0.03744 | 0.03640 | -0.00103 | 0.03639 |
| `full::POSTHOC_teacher+soffritto10f+stack10f` | 7 | 3342 | 0.03725 | 0.03446 | -0.00279 | 0.03449 | 0.03898 | 0.03583 | -0.00315 | 0.03560 |

## SINGLES (reference; from saved predictions)

| member | n | rows val | val KL | test KL | test rows |
|---|---|---|---|---|---|
| `az_cv5_soffritto_9f_s42_ens` | 1 | 3342 | 0.03621 | 0.03656 | 2204 |
| `az_cv5_soffritto_9f_s42_fold0` | 1 | 3342 | 0.04194 | 0.04282 | 2204 |
| `az_cv5_soffritto_9f_s42_fold1` | 1 | 3342 | 0.04211 | 0.04361 | 2204 |
| `az_cv5_soffritto_9f_s42_fold2` | 1 | 3342 | 0.04072 | 0.04063 | 2204 |
| `az_cv5_soffritto_9f_s42_fold3` | 1 | 3342 | 0.04311 | 0.04350 | 2204 |
| `az_cv5_soffritto_9f_s42_fold4` | 1 | 3342 | 0.04082 | 0.03999 | 2204 |
| `az_soffritto_ema_10f_s42` | 1 | 3342 | 0.03732 | 0.03603 | 2204 |
| `az_soffritto_ema_10f_s43` | 1 | 3342 | 0.03673 | 0.03494 | 2204 |
| `az_soffritto_ema_10f_s44` | 1 | 3342 | 0.03689 | 0.03512 | 2204 |
| `az_soffritto_ema_9f_s42` | 1 | 3342 | 0.03682 | 0.03590 | 2204 |
| `az_soffritto_ema_9f_s43` | 1 | 3342 | 0.03735 | 0.03613 | 2204 |
| `az_soffritto_ema_9f_s44` | 1 | 3342 | 0.03802 | 0.03552 | 2204 |
| `az_stack_conv_9f_s42` | 1 | 3342 | 0.03603 | 0.03763 | 2204 |
| `az_stack_conv_9f_s43` | 1 | 3342 | 0.03618 | 0.03791 | 2204 |
| `az_stack_conv_9f_s44` | 1 | 3342 | 0.03610 | 0.03796 | 2204 |
| `az_stack_features_only_s42` | 1 | 3342 | 0.04456 | 0.04294 | 2204 |
| `az_stack_mlp_10f_s42` | 1 | 3342 | 0.03549 | 0.03748 | 2204 |
| `az_stack_mlp_10f_s43` | 1 | 3342 | 0.03592 | 0.03740 | 2204 |
| `az_stack_mlp_10f_s44` | 1 | 3342 | 0.03583 | 0.03691 | 2204 |
| `az_stack_teacher_only_s42` | 1 | 3342 | 0.03626 | 0.03793 | 2204 |
| `gat_hic_h1_10f_eig250_seed42` | 1 | 3342 | 0.05533 | 0.05527 | 2204 |
| `gat_hic_h1_10f_eig250_seed43` | 1 | 3342 | 0.05988 | 0.05667 | 2204 |
| `gat_hic_h1_10f_eig250_seed44` | 1 | 3342 | 0.05957 | 0.05505 | 2204 |
| `gat_hic_h1_10f_eig50_seed42` | 1 | 3342 | 0.05526 | 0.05682 | 2204 |
| `gat_hic_h1_10f_eig50_seed43` | 1 | 3342 | 0.05926 | 0.05713 | 2204 |
| `gat_hic_h1_10f_eig50_seed44` | 1 | 3342 | 0.06026 | 0.05511 | 2204 |
| `gat_hic_h1_10f_locoe50_seed42` | 1 | 3342 | 0.05714 | 0.05553 | 2204 |
| `gat_hic_h1_10f_locoe50_seed43` | 1 | 3342 | 0.06408 | 0.06066 | 2204 |
| `gat_hic_h1_10f_locoe50_seed44` | 1 | 3342 | 0.06126 | 0.05683 | 2204 |
| `gat_hic_h1_10f_seed42` | 1 | 3342 | 0.05571 | 0.05620 | 2204 |
| `gat_hic_h1_10f_seed43` | 1 | 3342 | 0.05827 | 0.05468 | 2204 |
| `gat_hic_h1_10f_seed44` | 1 | 3342 | 0.05998 | 0.05551 | 2204 |
| `gat_hic_h1_9f_seed42` | 1 | 3342 | 0.05439 | 0.05426 | 2204 |
| `gat_hic_h1_9f_seed43` | 1 | 3342 | 0.05629 | 0.05816 | 2204 |
| `gat_hic_h1_9f_seed44` | 1 | 3342 | 0.05826 | 0.05795 | 2204 |
| `mh_autoformer_10f_plain_s42` | 1 | 3310 | 0.17810 | 0.18063 | 2172 |
| `mh_autoformer_10f_plain_s43` | 1 | 3310 | 0.16236 | 0.17204 | 2172 |
| `mh_autoformer_10f_plain_s44` | 1 | 3310 | 0.15607 | 0.17872 | 2172 |
| `mh_autoformer_10f_teacher_s42` | 1 | 3310 | 0.13134 | 0.13837 | 2172 |
| `mh_autoformer_10f_teacher_s43` | 1 | 3310 | 0.19460 | 0.19169 | 2172 |
| `mh_autoformer_10f_teacher_s44` | 1 | 3310 | 0.15323 | 0.15044 | 2172 |
| `mh_autoformer_9f_plain_s42` | 1 | 3310 | 0.16421 | 0.16838 | 2172 |
| `mh_autoformer_9f_plain_s43` | 1 | 3310 | 0.19305 | 0.24179 | 2172 |
| `mh_autoformer_9f_plain_s44` | 1 | 3310 | 0.16803 | 0.19754 | 2172 |
| `mh_autoformer_9f_teacher_s42` | 1 | 3310 | 0.15666 | 0.16762 | 2172 |
| `mh_itransformer_10f_plain_s42` | 1 | 3310 | 0.06877 | 0.08843 | 2172 |
| `mh_itransformer_10f_plain_s43` | 1 | 3310 | 0.07277 | 0.09371 | 2172 |
| `mh_itransformer_10f_plain_s44` | 1 | 3310 | 0.06900 | 0.09252 | 2172 |
| `mh_itransformer_10f_teacher_s42` | 1 | 3310 | 0.06114 | 0.06595 | 2172 |
| `mh_itransformer_10f_teacher_s43` | 1 | 3310 | 0.05939 | 0.06387 | 2172 |
| `mh_itransformer_10f_teacher_s44` | 1 | 3310 | 0.05963 | 0.06379 | 2172 |
| `mh_itransformer_9f_plain_s42` | 1 | 3310 | 0.06625 | 0.08205 | 2172 |
| `mh_itransformer_9f_plain_s43` | 1 | 3310 | 0.06650 | 0.08409 | 2172 |
| `mh_itransformer_9f_plain_s44` | 1 | 3310 | 0.06772 | 0.07855 | 2172 |
| `mh_itransformer_9f_teacher_s42` | 1 | 3310 | 0.06225 | 0.06504 | 2172 |
| `mh_patchtst_10f_plain_s42` | 1 | 3310 | 0.08126 | 0.08421 | 2172 |
| `mh_patchtst_10f_plain_s43` | 1 | 3310 | 0.08297 | 0.08503 | 2172 |
| `mh_patchtst_10f_plain_s44` | 1 | 3310 | 0.08369 | 0.08658 | 2172 |
| `mh_patchtst_10f_teacher_s42` | 1 | 3310 | 0.05850 | 0.06416 | 2172 |
| `mh_patchtst_10f_teacher_s43` | 1 | 3310 | 0.05835 | 0.06524 | 2172 |
| `mh_patchtst_10f_teacher_s44` | 1 | 3310 | 0.05867 | 0.06346 | 2172 |
| `mh_patchtst_9f_plain_s42` | 1 | 3310 | 0.08349 | 0.08641 | 2172 |
| `mh_patchtst_9f_plain_s43` | 1 | 3310 | 0.08416 | 0.08816 | 2172 |
| `mh_patchtst_9f_plain_s44` | 1 | 3310 | 0.08309 | 0.08628 | 2172 |
| `mh_patchtst_9f_teacher_s42` | 1 | 3310 | 0.06002 | 0.06391 | 2172 |
| `mh_soffritto_10f_plain_s42` | 1 | 3342 | 0.03936 | 0.04270 | 2204 |
| `mh_soffritto_10f_plain_s43` | 1 | 3342 | 0.03775 | 0.03958 | 2204 |
| `mh_soffritto_10f_plain_s44` | 1 | 3342 | 0.03951 | 0.03993 | 2204 |
| `mh_soffritto_9f_plain_s42` | 1 | 3342 | 0.03821 | 0.04230 | 2204 |
| `mh_soffritto_9f_plain_s43` | 1 | 3342 | 0.03952 | 0.03843 | 2204 |
| `mh_soffritto_9f_plain_s44` | 1 | 3342 | 0.04022 | 0.04214 | 2204 |
| `teacher_frozen` | 1 | 3342 | 0.03687 | 0.03883 | 2204 |

## Notes / caveats

* Offline ensembling reuses the saved predictions of models that were each trained with the same honest protocol (select on val chr6, test chr9 evaluated once at the end of each run). The single-run test KLs in the table are the saved ones, recomputed from log-probs.
* The frozen teacher is the strongest single model (0.03687 / 0.03883). Averaging it with weaker models can only help if their errors are sufficiently uncorrelated; the table shows whether that happens on val chr6 and (reported once) on test chr9.
* Windowed-model ensembles are evaluated on the rows [32:] they predict; their KL is not directly comparable to the full-chromosome numbers (same caveat as in multiarch_hic README).
* Ensembling does not add training cost; inference cost = n members' forwards.

