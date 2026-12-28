# archzoo_hic — auto-generated tables (from saved metrics JSONs)

Generated 2026-12-28T15:20:03+03:00 by `repo/transofritto/archzoo_hic/summarize_archzoo.py`.

## Option 1 — HPO (val chr6 only)

- **9f**: trials 45 (complete 19, pruned 26, fail 0), elapsed 1152 s, teacher val 0.03687; best trial 29 val 0.03588 (ep 57, 97 ep) `{"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428}`
  - best conv: trial 29 val 0.03588 (ep 57) `{"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428}`
  - best mlp: trial 43 val 0.03595 (ep 41) `{"model_type": "mlp", "context": 8, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0003925428659671518, "weight_decay": 0.0010983601040796562, "lam": 0.012359054586631854}`
  - best bilstm: trial 36 val 0.03598 (ep 41) `{"model_type": "bilstm", "context": 8, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0007034954456844455, "weight_decay": 0.0001583635210166927, "lam": 0.013413127744630304}`
- **10f**: trials 45 (complete 22, pruned 23, fail 0), elapsed 1248 s, teacher val 0.03687; best trial 38 val 0.03545 (ep 85, 120 ep) `{"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831}`
  - best conv: trial 39 val 0.03560 (ep 78) `{"model_type": "conv", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.00052238022758744, "weight_decay": 0.0038850872808006754, "lam": 0.00975984498926461}`
  - best mlp: trial 38 val 0.03545 (ep 85) `{"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831}`
  - best bilstm: trial 10 val 0.03561 (ep 27) `{"model_type": "bilstm", "context": 16, "hidden": 64, "layers": 1, "dropout": 0.1, "lr": 0.0018438327811534977, "weight_decay": 0.0033476091278678696, "lam": 0.001861210824796412}`

## Option 1 — final stack residual runs (seeds 42/43/44)

| run_id | input | type (ctx,h,l) | nf | seed | val KL | test KL | best ep | epochs | cap | dur s |
|---|---|---|---|---|---|---|---|---|---|---|
| az_stack_conv_9f_s42 | stack | conv (6,64,3) | 9 | 42 | 0.03603 | 0.03763 | 27 | 57 | False | 13.2 |
| az_stack_conv_9f_s43 | stack | conv (6,64,3) | 9 | 43 | 0.03618 | 0.03791 | 31 | 61 | False | 13.7 |
| az_stack_conv_9f_s44 | stack | conv (6,64,3) | 9 | 44 | 0.03610 | 0.03796 | 36 | 66 | False | 14.4 |
| az_stack_features_only_s42 | features_only | conv (6,64,3) | 9 | 42 | 0.04456 | 0.04294 | 66 | 96 | False | 17.2 |
| az_stack_mlp_10f_s42 | stack | mlp (4,256,1) | 10 | 42 | 0.03549 | 0.03748 | 80 | 110 | False | 20.7 |
| az_stack_mlp_10f_s43 | stack | mlp (4,256,1) | 10 | 43 | 0.03592 | 0.03740 | 36 | 66 | False | 15.0 |
| az_stack_mlp_10f_s44 | stack | mlp (4,256,1) | 10 | 44 | 0.03583 | 0.03691 | 55 | 85 | False | 17.6 |
| az_stack_teacher_only_s42 | teacher_only | conv (6,64,3) | 9 | 42 | 0.03626 | 0.03793 | 37 | 67 | False | 14.3 |

### Option 1 — grouped (mean ± sd) + paired deltas

| group | n | val KL | test KL | Δ val vs teacher | Δ test vs teacher | paired Δ val vs Soffritto baseline (same nf) | paired Δ test vs Soffritto baseline (same nf) |
|---|---|---|---|---|---|---|---|
| stack 9f {"context": 6, "dropout": 0.0, "hidden": 64, "in_ch": 25, "layers": 3, "model_input": "stack", "model_type": "conv"} | 3 | 0.03610 ± 0.00007 | 0.03783 ± 0.00018 | -0.00077 | -0.00100 | -0.00322 ± 0.00098 (3/3) | -0.00312 ± 0.00227 (3/3) |
| features_only 9f {"context": 6, "dropout": 0.0, "hidden": 64, "in_ch": 9, "layers": 3, "model_input": "features_only", "model_type": "conv"} | 1 | 0.04456 ± 0.00000 | 0.04294 ± 0.00000 | +0.00769 | +0.00411 | +0.00635 ± 0.00000 (0/1) | +0.00064 ± 0.00000 (0/1) |
| stack 10f {"context": 4, "dropout": 0.1, "hidden": 256, "in_ch": 26, "layers": 1, "model_input": "stack", "model_type": "mlp"} | 3 | 0.03575 ± 0.00023 | 0.03727 ± 0.00031 | -0.00112 | -0.00156 | -0.00313 ± 0.00113 (3/3) | -0.00347 ± 0.00157 (3/3) |
| teacher_only 9f {"context": 6, "dropout": 0.0, "hidden": 64, "in_ch": 16, "layers": 3, "model_input": "teacher_only", "model_type": "conv"} | 1 | 0.03626 ± 0.00000 | 0.03793 ± 0.00000 | -0.00061 | -0.00090 | -0.00195 ± 0.00000 (1/1) | -0.00436 ± 0.00000 (1/1) |

Teacher reference: val chr6 0.03687, test chr9 0.03883. Soffritto baseline: 9f val 0.03932 ± 0.00102 / test 0.04096 ± 0.00219; 10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171 (multiarch, seeds 42/43/44).

## Option 2.2 — EMA / SWA val-only tuning runs (val chr6 only, no test split)

- `az_ema_tune_9f_s42` (nf 9, seed 42, epochs run 47, cap_binding=False):
  - raw: val 0.03821 @ep17
  - ema0.99: val 0.03724 @ep18
  - ema0.999: val 0.03726 @ep18
  - ema0.9995: val 0.03729 @ep20
  - ema0.9999: val 0.03682 @ep23
  - swa5: val 0.03759 @ep19
  - swa10: val 0.03790 @ep24
  - swa20: val 0.03825 @ep27

## Option 2.2 — final EMA/SWA runs

| run_id | seed | arm | val KL | test KL | best ep |
|---|---|---|---|---|---|
| az_soffritto_ema_10f_s42 | 42 | ema0.9999 | 0.03732 | 0.03603 | 21 |
| az_soffritto_ema_10f_s42 | 42 | raw | 0.03936 | 0.04270 | 17 |
| az_soffritto_ema_10f_s42 | 42 | swa5 | 0.03761 | 0.04058 | 18 |
| az_soffritto_ema_10f_s43 | 43 | ema0.9999 | 0.03673 | 0.03494 | 20 |
| az_soffritto_ema_10f_s43 | 43 | raw | 0.03775 | 0.03957 | 15 |
| az_soffritto_ema_10f_s43 | 43 | swa5 | 0.03721 | 0.03770 | 16 |
| az_soffritto_ema_10f_s44 | 44 | ema0.9999 | 0.03689 | 0.03512 | 21 |
| az_soffritto_ema_10f_s44 | 44 | raw | 0.03951 | 0.03993 | 16 |
| az_soffritto_ema_10f_s44 | 44 | swa5 | 0.03745 | 0.03546 | 13 |
| az_soffritto_ema_9f_s42 | 42 | ema0.9999 | 0.03682 | 0.03590 | 23 |
| az_soffritto_ema_9f_s42 | 42 | raw | 0.03821 | 0.04230 | 17 |
| az_soffritto_ema_9f_s42 | 42 | swa5 | 0.03759 | 0.03863 | 19 |
| az_soffritto_ema_9f_s43 | 43 | ema0.9999 | 0.03735 | 0.03613 | 22 |
| az_soffritto_ema_9f_s43 | 43 | raw | 0.03952 | 0.03843 | 15 |
| az_soffritto_ema_9f_s43 | 43 | swa5 | 0.03966 | 0.03936 | 18 |
| az_soffritto_ema_9f_s44 | 44 | ema0.9999 | 0.03802 | 0.03552 | 20 |
| az_soffritto_ema_9f_s44 | 44 | raw | 0.04022 | 0.04214 | 12 |
| az_soffritto_ema_9f_s44 | 44 | swa5 | 0.03839 | 0.03759 | 14 |

### Option 2.2 — grouped per (nf, arm) (mean ± sd over seeds)

| nf | arm | n | val KL | test KL | paired Δ val vs Soffritto baseline (same nf, raw) | paired Δ test vs Soffritto baseline (same nf, raw) |
|---|---|---|---|---|---|---|
| 9f | ema0.9999 | 3 | 0.03740 ± 0.00060 | 0.03585 ± 0.00031 | -0.00192 ± 0.00046 (3/3) | -0.00510 ± 0.00243 (3/3) |
| 9f | raw | 3 | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 9f | swa5 | 3 | 0.03855 ± 0.00104 | 0.03853 ± 0.00089 | -0.00077 ± 0.00099 (2/3) | -0.00243 ± 0.00294 (2/3) |
| 10f | ema0.9999 | 3 | 0.03698 ± 0.00030 | 0.03536 ± 0.00058 | -0.00189 ± 0.00081 (3/3) | -0.00537 ± 0.00113 (3/3) |
| 10f | raw | 3 | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 10f | swa5 | 3 | 0.03742 ± 0.00020 | 0.03791 ± 0.00257 | -0.00145 ± 0.00080 (3/3) | -0.00282 ± 0.00143 (3/3) |

## Option 2.3 — 5-fold chromosome CV

| fold run | fold | held-out train chroms | val chr6 KL | test chr9 KL | best ep | epochs | cap |
|---|---|---|---|---|---|---|---|
| az_cv5_soffritto_9f_s42_fold0 | 0 | [2, 12, 15, 22] | 0.04194 | 0.04282 | 14 | 44 | False |
| az_cv5_soffritto_9f_s42_fold1 | 1 | [1, 11, 17, 21] | 0.04211 | 0.04361 | 9 | 39 | False |
| az_cv5_soffritto_9f_s42_fold2 | 2 | [3, 10, 13, 19] | 0.04072 | 0.04063 | 14 | 44 | False |
| az_cv5_soffritto_9f_s42_fold3 | 3 | [4, 8, 14, 20] | 0.04311 | 0.04350 | 15 | 45 | False |
| az_cv5_soffritto_9f_s42_fold4 | 4 | [5, 7, 16, 18] | 0.04082 | 0.03999 | 14 | 44 | False |

| ensemble | n | protocol (val) | val single mean | val ens | test single mean | test ens | val logp_avg | test logp_avg |
|---|---|---|---|---|---|---|---|---|
| az_cv5_soffritto_9f_s42_ens | 5 | logp_avg | 0.04174 | 0.03621 | 0.04211 | 0.03656 | 0.03621 | 0.03656 |

- per-fold spread (all fold runs): val 0.04174 ± 0.00099 (range 0.04072–0.04311); test 0.04211 ± 0.00169 (range 0.03999–0.04361)


---

## Option 7 — finals grouped (mean ± sd over seeds)

| nf | config | arm | n | val KL | test KL | paired Δ val vs ref baseline | paired Δ test vs ref baseline | Δ vs teacher (val / test) |
|---|---|---|---|---|---|---|---|---|
| 10f | loss=entropy lam=0.002 | ema0.9999 | 3 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | -0.00013 ± 0.00027 (2/3) | -0.00004 ± 0.00047 (2/3) | -0.00002 / -0.00351 |
| 10f | loss=entropy lam=0.002 | raw | 3 | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | +0.00044 ± 0.00101 (1/3) | +0.00135 ± 0.00128 (1/3) | +0.00244 / +0.00326 |
| 10f | loss=label_ordinal eps=0.03 | ema0.9999 | 3 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | -0.00013 ± 0.00049 (1/3) | +0.00037 ± 0.00102 (2/3) | -0.00002 / -0.00310 |
| 10f | loss=label_ordinal eps=0.03 | raw | 3 | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | +0.00028 ± 0.00197 (2/3) | +0.00112 ± 0.00159 (1/3) | +0.00228 / +0.00303 |
| 9f | loss=entropy lam=0.002 | ema0.9999 | 3 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | +0.00002 ± 0.00084 (1/3) | -0.00024 ± 0.00040 (2/3) | +0.00055 / -0.00322 |
| 9f | loss=entropy lam=0.002 | raw | 3 | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | -0.00024 ± 0.00038 (2/3) | -0.00024 ± 0.00116 (2/3) | +0.00221 / +0.00189 |
| 9f | loss=wasserstein lam=0.1 | ema0.9999 | 3 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | +0.00024 ± 0.00058 (1/3) | -0.00020 ± 0.00042 (2/3) | +0.00077 / -0.00318 |
| 9f | loss=wasserstein lam=0.1 | raw | 3 | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | -0.00001 ± 0.00061 (1/3) | +0.00042 ± 0.00150 (1/3) | +0.00244 / +0.00254 |

## Option 8A — Hi-C topology finals grouped (mean ± sd over seeds)

| nf | config | arm | n | val KL | test KL | paired Δ val vs ref baseline | paired Δ test vs ref baseline | Δ vs teacher (val / test) |
|---|---|---|---|---|---|---|---|---|
| 10f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 3 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | +0.00062 ± 0.00041 (0/3) | +0.00024 ± 0.00025 (0/3) | +0.00073 / -0.00323 |
| 10f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 3 | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | +0.00083 ± 0.00038 (0/3) | +0.00032 ± 0.00105 (2/3) | +0.00283 / +0.00222 |
| 9f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | ema0.9999 | 3 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | +0.00061 ± 0.00033 (0/3) | +0.00058 ± 0.00057 (0/3) | +0.00114 / -0.00240 |
| 9f | graph=input cosine3 K=8 tau=0.8074 g=0.1366 | raw | 3 | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | +0.00066 ± 0.00083 (1/3) | -0.00008 ± 0.00120 (2/3) | +0.00311 / +0.00204 |

## Option 8B — GAT Hi-C edge-bias finals grouped (mean ± sd over seeds)

| nf | condition | n | val KL | test KL | paired Δ val vs none (same budget) | paired Δ test vs none (same budget) |
|---|---|---|---|---|---|---|
| 10f | edge laplace tau=0.5 s=2.0 | 3 | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | -0.00009 ± 0.00045 (2/3) | +0.00025 ± 0.00045 (1/3) |
| 10f | none | 3 | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference |
| 9f | edge laplace tau=0.5 s=2.0 | 3 | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | -0.00052 ± 0.00023 (3/3) | -0.00039 ± 0.00046 (2/3) |
| 9f | none | 3 | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference |


---

## Option 3 — xLSTM (mLSTM) full-chromosome backbone

Reports: `OPT3_XLSTM_REPORT.md` / `OPT4_TIMEMIXER_REPORT.md`; HPO & run details there.

- HPO `xlstm_9f` (val chr6 only, test never built): 20 trials; best val chr6 0.04663 @ep28 `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`
- HPO `xlstm_9f_confirm` (val chr6 only, test never built): 4 trials; best val chr6 0.04140 @ep18 `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 10f | 3 | 0.04274 ± 0.00124 | 0.04383 ± 0.00351 | +0.00587 | +0.00500 | +0.00387 ± 0.00150 (0/3) | +0.00310 ± 0.00492 (1/3) | +0.00576 ± 0.00101 (0/3) | +0.00847 ± 0.00398 (0/3) | +0.00700 ± 0.00144 (0/3) | +0.00657 ± 0.00347 (0/3) |
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 9f | 3 | 0.04189 ± 0.00061 | 0.04212 ± 0.00109 | +0.00502 | +0.00329 | +0.00257 ± 0.00054 (0/3) | +0.00117 ± 0.00310 (1/3) | +0.00449 ± 0.00012 (0/3) | +0.00627 ± 0.00108 (0/3) | +0.00579 ± 0.00060 (0/3) | +0.00429 ± 0.00093 (0/3) |


## Option 4 — TimeMixer full-chromosome multi-scale backbone

Reports: `OPT3_XLSTM_REPORT.md` / `OPT4_TIMEMIXER_REPORT.md`; HPO & run details there.

- HPO `timemixer_9f` (val chr6 only, test never built): 21 trials; best val chr6 0.04003 @ep115 `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.0017223593899425252, "weight_decay": 0.019082043649223147}`
- HPO `timemixer_9f_confirm` (val chr6 only, test never built): 4 trials; best val chr6 0.03762 @ep278 `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.001799428504645618, "weight_decay": 0.09390203547622014}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 10f | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | +0.00047 | -0.00054 | -0.00153 ± 0.00046 (3/3) | -0.00244 ± 0.00182 (3/3) | +0.00036 ± 0.00040 (1/3) | +0.00293 ± 0.00081 (0/3) | +0.00159 ± 0.00086 (0/3) | +0.00103 ± 0.00084 (0/3) |
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 9f | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | +0.00079 | -0.00035 | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00156 ± 0.00102 (0/3) | +0.00065 ± 0.00107 (1/3) |


---

## Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA)

Full report: `OPT5_BASELINES_REPORT.md` (implementation, HPO trials, finals, bench, invariants).

- HPO `opt5_moderntcn_10f` (val chr6 only, test never built): 18 trials; best val chr6 0.04894 @ep50 `{"arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d26-52_b1-1_k15-15_ps16_dr0 | 10f | 3 | 0.04710 ± 0.00160 | 0.04651 ± 0.00096 | +0.01023 | +0.00768 | +0.00823 ± 0.00141 (0/3) | +0.00577 ± 0.00076 (0/3) | +0.01012 ± 0.00130 (0/3) | +0.01114 ± 0.00038 (0/3) | +0.01135 ± 0.00182 (0/3) | +0.00924 ± 0.00083 (0/3) | +0.00976 ± 0.00114 (0/3) | +0.00821 ± 0.00113 (0/3) |
| d26-52_b1-1_k15-15_ps16_dr0 | 9f | 3 | 0.05286 ± 0.00407 | 0.05136 ± 0.00339 | +0.01599 | +0.01253 | +0.01355 ± 0.00351 (0/3) | +0.01040 ± 0.00320 (0/3) | +0.01547 ± 0.00361 (0/3) | +0.01551 ± 0.00332 (0/3) | +0.01676 ± 0.00408 (0/3) | +0.01353 ± 0.00357 (0/3) | +0.01520 ± 0.00337 (0/3) | +0.01288 ± 0.00262 (0/3) |

- HPO `opt5_tsmixer_10f` (val chr6 only, test never built): 16 trials; best val chr6 0.04509 @ep118 `{"arch_config": {"seg_len": 128, "d_model": 256, "e_layers": 4, "dropout": 0.1, "norm": "none"}, "lr": 0.0009361869981390098, "weight_decay": 0.0010815691816059984}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d256_e4_S128_dr0.1_nnone | 10f | 3 | 0.04244 ± 0.00072 | 0.04440 ± 0.00097 | +0.00557 | +0.00557 | +0.00357 ± 0.00154 (0/3) | +0.00366 ± 0.00263 (0/3) | +0.00546 ± 0.00102 (0/3) | +0.00904 ± 0.00152 (0/3) | +0.00670 ± 0.00049 (0/3) | +0.00713 ± 0.00124 (0/3) | +0.00511 ± 0.00134 (0/3) | +0.00610 ± 0.00089 (0/3) |
| d256_e4_S128_dr0.1_nnone | 9f | 3 | 0.04536 ± 0.00167 | 0.04635 ± 0.00134 | +0.00849 | +0.00752 | +0.00604 ± 0.00125 (0/3) | +0.00539 ± 0.00233 (0/3) | +0.00796 ± 0.00122 (0/3) | +0.01050 ± 0.00160 (0/3) | +0.00926 ± 0.00169 (0/3) | +0.00852 ± 0.00120 (0/3) | +0.00770 ± 0.00110 (0/3) | +0.00787 ± 0.00194 (0/3) |

- HPO `opt5_dlinear_10f` (val chr6 only, test never built): 16 trials; best val chr6 0.08054 @ep238 `{"arch_config": {"seg_len": 128, "moving_avg": 51, "individual": false}, "lr": 0.000563703939073907, "weight_decay": 4.544704141904794e-05}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S128_ma51_ind0 | 10f | 3 | 0.07967 ± 0.00035 | 0.07731 ± 0.00002 | +0.04280 | +0.03848 | +0.04079 ± 0.00116 (0/3) | +0.03658 ± 0.00172 (0/3) | +0.04269 ± 0.00065 (0/3) | +0.04195 ± 0.00059 (0/3) | +0.04392 ± 0.00015 (0/3) | +0.04005 ± 0.00032 (0/3) | +0.04233 ± 0.00095 (0/3) | +0.03902 ± 0.00054 (0/3) |
| S128_ma51_ind0 | 9f | 3 | 0.08027 ± 0.00015 | 0.07848 ± 0.00026 | +0.04340 | +0.03965 | +0.04095 ± 0.00103 (0/3) | +0.03752 ± 0.00214 (0/3) | +0.04287 ± 0.00065 (0/3) | +0.04263 ± 0.00031 (0/3) | +0.04417 ± 0.00010 (0/3) | +0.04065 ± 0.00043 (0/3) | +0.04261 ± 0.00109 (0/3) | +0.04000 ± 0.00072 (0/3) |

## Option 4b / 5 add-on — TimeMixer + EMA

Best TimeMixer config from `OPT4_TIMEMIXER_REPORT.md` (`d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`, lr 1.8e-3, wd 9.39e-2), same trainer (`train_fullchrom_seq.py --ema_decay d --ema_warmup_epochs 1`). Raw and EMA each keep their own best-val chr6 checkpoint; early stopping driven by the raw arm; test chr9 evaluated once per arm at the end. Honest protocol unchanged. **Decay scaling finding:** a literal per-optimizer-step `EMA 0.9999` (the Soffritto value) has a 10,000-step time constant; TimeMixer's tiled trainer takes only 12 optimizer steps per epoch (+ val pass ~9 s/epoch), so 0.9999 is ~830 epochs wide and never converges within a 300-epoch run (literal-0.9999 arm: val 0.133 — a mis-scaled negative control, kept below). The data-normalized equivalent of Soffritto EMA0.9999 is `0.9999^(4096 bins/step / 32 bins/step) = 0.9999^128 = 0.9873` (same ~6.8-epoch data horizon), i.e. decay ~0.99. Decay was chosen on val chr6 only (single seed 42, 9f, 320 ep cap / patience 45):

| val-only tune run | seed | arm | val chr6 KL | best ep | epochs run |
|---|---|---|---|---|---|
| tm_ema_tune_9f_s42_d0.98 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.98 | 42 | ema0.98 | 0.03774 | 186 | 232 |
| tm_ema_tune_9f_s42_d0.99 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.99 | 42 | ema0.99 | 0.03786 | 189 | 232 |
| tm_ema_tune_9f_s42_d0.995 | 42 | raw | 0.03822 | 187 | 232 |
| tm_ema_tune_9f_s42_d0.995 | 42 | ema0.995 | 0.03808 | 189 | 232 |

Chosen for the finals: **decay 0.99** (data-normalized equivalent of Soffritto EMA0.9999; 0.03786 vs val-best 0.98 = 0.03774, raw 0.03822, all within 1.2e-4 on this single-seed sweep). Literal 0.9999 is reported as the mis-scaled control (9f only; the 10f literal runs were aborted after the 9f round showed the failure).

| run_id | nf | seed | raw val KL | raw test KL | raw best ep | EMA arm | EMA val KL | EMA test KL | EMA best ep | epochs run/cap | cap | dur s | ep s (med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_timemixer_ema0.99_10f_s42 | 10f | 42 | 0.03791 | 0.03820 | 186 | ema0.99 | 0.03705 | 0.03601 | 228 | 246 / 600 | False | 372 | 1.31 |
| az_timemixer_ema0.99_10f_s43 | 10f | 43 | 0.03662 | 0.03779 | 191 | ema0.99 | 0.03537 | 0.03735 | 225 | 251 / 600 | False | 376 | 1.31 |
| az_timemixer_ema0.99_10f_s44 | 10f | 44 | 0.03748 | 0.03889 | 192 | ema0.99 | 0.03704 | 0.03660 | 228 | 252 / 600 | False | 309 | 1.25 |
| az_timemixer_ema0.99_9f_s42 | 9f | 42 | 0.03658 | 0.03947 | 313 | ema0.99 | 0.03653 | 0.03680 | 336 | 373 / 600 | False | 558 | 1.32 |
| az_timemixer_ema0.99_9f_s43 | 9f | 43 | 0.03771 | 0.03767 | 206 | ema0.99 | 0.03727 | 0.03759 | 209 | 266 / 600 | False | 403 | 1.30 |
| az_timemixer_ema0.99_9f_s44 | 9f | 44 | 0.03870 | 0.03829 | 196 | ema0.99 | 0.03800 | 0.03715 | 225 | 256 / 600 | False | 392 | 1.31 |
| az_timemixer_ema_9f_s42 | 9f | 42 | 0.03658 | 0.03947 | 313 | ema0.9999 | 0.13294 | 0.12703 | 194 | 373 / 600 | False | 556 | 1.30 |
| az_timemixer_ema_9f_s43 | 9f | 43 | 0.03771 | 0.03767 | 206 | ema0.9999 | 0.13344 | 0.12847 | 241 | 266 / 600 | False | 406 | 1.31 |
| az_timemixer_ema_9f_s44 | 9f | 44 | 0.03870 | 0.03829 | 196 | ema0.9999 | 0.12823 | 0.11999 | 202 | 256 / 600 | False | 394 | 1.31 |

### Grouped (mean ± sd over seeds 42/43/44) and paired deltas

| nf | arm | n | val chr6 KL | test chr9 KL | paired Δ val vs its raw arm | paired Δ test vs its raw arm | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 Soffritto | paired Δ test vs EMA0.9999 Soffritto | paired Δ val vs TimeMixer raw (OPT4) | paired Δ test vs TimeMixer raw (OPT4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10f | raw | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | - | - | -0.00153 ± 0.00046 (3/3) | -0.00244 ± 0.00182 (3/3) | +0.00036 ± 0.00040 (1/3) | +0.00293 ± 0.00081 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 10f | ema0.99 | 3 | 0.03649 ± 0.00097 | 0.03665 ± 0.00067 | -0.00085 ± 0.00041 (3/3) | -0.00164 ± 0.00105 (3/3) | -0.00239 ± 0.00008 (3/3) | -0.00408 ± 0.00233 (3/3) | -0.00049 ± 0.00078 (2/3) | +0.00129 ± 0.00122 (1/3) | -0.00085 ± 0.00041 (3/3) | -0.00164 ± 0.00105 (3/3) |
| 9f | raw | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | - | - | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 9f | ema0.99 | 3 | 0.03727 ± 0.00074 | 0.03718 ± 0.00039 | -0.00040 ± 0.00032 (3/3) | -0.00130 ± 0.00130 (3/3) | -0.00205 ± 0.00032 (3/3) | -0.00378 ± 0.00255 (3/3) | -0.00013 ± 0.00015 (3/3) | +0.00133 ± 0.00038 (0/3) | -0.00040 ± 0.00032 (3/3) | -0.00130 ± 0.00130 (3/3) |
| 9f | raw | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | - | - | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00000 ± 0.00000 (0/3) | +0.00000 ± 0.00000 (0/3) |
| 9f | ema0.9999 | 3 | 0.13154 ± 0.00288 | 0.12516 ± 0.00454 | +0.09387 ± 0.00378 (0/3) | +0.08668 ± 0.00461 (0/3) | +0.09222 ± 0.00367 (0/3) | +0.08421 ± 0.00611 (0/3) | +0.09414 ± 0.00340 (0/3) | +0.08931 ± 0.00424 (0/3) | +0.09387 ± 0.00378 (0/3) | +0.08668 ± 0.00461 (0/3) |


---

## Option 6 — multi-scale windowed transformer + RoPE/ALiBi + teacher-history

Full report: `OPT6_MULTISCALE_REPORT.md` (design, HPO factor summary, finals, bench, invariants).

- HPO `opt6_ablation_10f_s42` (val chr6 only, test never built): 5 trials; best val chr6 0.05854 @ep9 `{"arch_config": {"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "rope", "fusion": "concat", "scales": []}, "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975}`
- HPO `opt6_ms_10f_teacher` (val chr6 only, test never built): 21 trials; best val chr6 0.05832 @ep9 `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084}`

| config (tag) | family | mode | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | Δ vs PatchTST 10f teacher val | Δ vs PatchTST 10f teacher test | Δ vs iTransformer 10f teacher val | Δ vs iTransformer 10f teacher test | Δ vs raw Soffritto (same nf) val | Δ vs raw Soffritto (same nf) test | Δ vs EMA0.9999 (same nf) val | Δ vs EMA0.9999 (same nf) test | Δ vs stack (same nf) val | Δ vs stack (same nf) test | Δ vs TimeMixer (same nf) val | Δ vs TimeMixer (same nf) test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0 | inv | teacher_history | 10f | 3 | 0.05892 ± 0.00087 | 0.06439 ± 0.00089 | +0.02205 | +0.02556 | +0.00041 ± 0.00100 (2/3) | +0.00010 ± 0.00137 (1/3) | -0.00113 ± 0.00167 (2/3) | -0.00015 ± 0.00035 (2/3) | +0.02005 ± 0.00184 (0/3) | +0.02366 ± 0.00082 (0/3) | +0.02194 ± 0.00112 (0/3) | +0.02903 ± 0.00032 (0/3) | +0.02317 ± 0.00071 (0/3) | +0.02712 ± 0.00076 (0/3) | +0.02158 ± 0.00151 (0/3) | +0.02610 ± 0.00109 (0/3) |
| inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0 | inv | teacher_history | 9f | 3 | 0.06134 ± 0.00123 | 0.06572 ± 0.00036 | +0.02447 | +0.02689 | +0.00283 ± 0.00129 (0/3) | +0.00144 ± 0.00053 (0/3) | +0.00129 ± 0.00217 (1/3) | +0.00119 ± 0.00129 (1/3) | +0.02202 ± 0.00080 (0/3) | +0.02477 ± 0.00251 (0/3) | +0.02394 ± 0.00101 (0/3) | +0.02987 ± 0.00009 (0/3) | +0.02524 ± 0.00116 (0/3) | +0.02789 ± 0.00042 (0/3) | +0.02367 ± 0.00096 (0/3) | +0.02725 ± 0.00111 (0/3) |
| patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 10f | 3 | 0.06071 ± 0.00074 | 0.06309 ± 0.00015 | +0.02384 | +0.02426 | +0.00220 ± 0.00064 (0/3) | -0.00120 ± 0.00103 (3/3) | +0.00065 ± 0.00153 (1/3) | -0.00145 ± 0.00116 (3/3) | +0.02183 ± 0.00102 (0/3) | +0.02235 ± 0.00163 (0/3) | +0.02373 ± 0.00093 (0/3) | +0.02773 ± 0.00050 (0/3) | +0.02496 ± 0.00064 (0/3) | +0.02582 ± 0.00039 (0/3) | +0.02337 ± 0.00104 (0/3) | +0.02480 ± 0.00045 (0/3) |
| patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 10f | 3 | 0.06001 ± 0.00149 | 0.06378 ± 0.00135 | +0.02314 | +0.02495 | +0.00150 ± 0.00144 (1/3) | -0.00050 ± 0.00210 (2/3) | -0.00004 ± 0.00238 (1/3) | -0.00076 ± 0.00232 (2/3) | +0.02114 ± 0.00188 (0/3) | +0.02305 ± 0.00267 (0/3) | +0.02303 ± 0.00175 (0/3) | +0.02842 ± 0.00170 (0/3) | +0.02426 ± 0.00130 (0/3) | +0.02652 ± 0.00166 (0/3) | +0.02267 ± 0.00191 (0/3) | +0.02549 ± 0.00090 (0/3) |
| patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 9f | 3 | 0.06212 ± 0.00026 | 0.06515 ± 0.00053 | +0.02525 | +0.02632 | +0.00361 ± 0.00024 (0/3) | +0.00087 ± 0.00095 (1/3) | +0.00207 ± 0.00118 (0/3) | +0.00062 ± 0.00073 (1/3) | +0.02280 ± 0.00077 (0/3) | +0.02420 ± 0.00213 (0/3) | +0.02472 ± 0.00035 (0/3) | +0.02930 ± 0.00048 (0/3) | +0.02602 ± 0.00022 (0/3) | +0.02732 ± 0.00071 (0/3) | +0.02446 ± 0.00080 (0/3) | +0.02668 ± 0.00059 (0/3) |


---

## Option 9 — GATxSoffritto honest HPO + longer epochs

### Option 9 HPO — `opt9_gat_9f` (val chr6 only; test chr9 never loaded)

- trials 24 (complete 24, pruned 0), cap 90 ep / patience 12, seed 42; sum of trial wall 26797 s
- best: trial 15 val chr6 KL 0.04507 `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | ep s | params | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t015_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_eg05_s2 | 0.04507 | 90 | 90 | True | 15.75 | 315408 | `{"dropout": 0.251, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 2 | t021_gh64h8L1_hop1248_lh64ll1_dr0.197_lr2.0e-03_wd5.7e-03_eg05_s2 | 0.04555 | 87 | 90 | True | 11.24 | 315408 | `{"dropout": 0.197, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.00204, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005696}` |
| 3 | t020_gh64h8L1_hop1248_lh64ll1_dr0.27_lr4.3e-03_wd1.3e-04_el05_s2 | 0.04583 | 66 | 78 | False | 11.48 | 315408 | `{"dropout": 0.27, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.004279, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0001312}` |
| 4 | t014_gh64h8L1_hop1248_lh64ll1_dr0.25_lr1.5e-03_wd6.3e-04_eg05_s2 | 0.04647 | 89 | 90 | True | 18.02 | 315408 | `{"dropout": 0.25, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.001456, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0006266}` |
| 5 | t004_gh64h8L2_hop1248_lh64ll1_dr0.195_lr2.7e-03_wd5.0e-05_eg05_s2 | 0.04667 | 67 | 79 | False | 15.80 | 315408 | `{"dropout": 0.195, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.002742, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 5.038e-05}` |
| 6 | t009_gh16h4L1_hop124_lh32ll1_dr0.131_lr3.7e-03_wd1.9e-03_eg05_s2 | 0.04822 | 90 | 90 | True | 7.76 | 28304 | `{"dropout": 0.131, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.003674, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.001949}` |
| 7 | t002_gh16h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_el05_s2 | 0.04881 | 88 | 90 | True | 14.13 | 152656 | `{"dropout": 0.1, "edge_mode": "l0.5_s2", "gat_heads": 2, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 8 | t022_gh64h8L1_hop1248_lh32ll1_dr0.266_lr2.3e-03_wd1.3e-02_eg05_s2 | 0.04888 | 90 | 90 | True | 10.20 | 158224 | `{"dropout": 0.266, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.002283, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.01282}` |
| 9 | t019_gh8h8L2_hop1248_lh64ll1_dr0.262_lr1.5e-03_wd2.1e-05_eg05_s2 | 0.04910 | 90 | 90 | True | 8.94 | 70800 | `{"dropout": 0.262, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 8, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.001521, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 2.057e-05}` |
| 10 | t011_gh64h2L2_hop1248_lh32ll3_dr0.157_lr1.7e-03_wd9.7e-04_eg05_s2 | 0.04924 | 88 | 90 | True | 18.21 | 97040 | `{"dropout": 0.157, "edge_mode": "g0.5_s2", "gat_heads": 2, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.001721, "lstm_hidden": 32, "lstm_layers": 3, "weight_decay": 0.0009669}` |
| 11 | t016_gh16h4L1_hop124_lh32ll1_dr0.145_lr2.3e-03_wd1.8e-02_eg05_s2 | 0.05051 | 90 | 90 | True | 7.27 | 28304 | `{"dropout": 0.145, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.002296, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0181}` |
| 12 | t018_gh16h4L3_hop124_lh32ll1_dr0.209_lr1.9e-03_wd2.7e-04_eg05_s2 | 0.05213 | 90 | 90 | True | 6.99 | 28304 | `{"dropout": 0.209, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 3, "hop_set": "1-2-4", "lr": 0.001896, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0002746}` |
| 13 | t013_gh64h8L2_hop1248_lh16ll1_dr0.169_lr2.9e-03_wd9.6e-05_eg05_s2 | 0.05259 | 90 | 90 | True | 14.80 | 85776 | `{"dropout": 0.169, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.002937, "lstm_hidden": 16, "lstm_layers": 1, "weight_decay": 9.62e-05}` |
| 14 | t001_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_el05_s2 | 0.05360 | 89 | 90 | True | 14.23 | 143920 | `{"dropout": 0.1, "edge_mode": "l0.5_s2", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 15 | t017_gh32h4L1_hop124_lh32ll1_dr0.173_lr1.3e-03_wd5.6e-04_eg05_s2 | 0.05422 | 89 | 90 | True | 7.73 | 46864 | `{"dropout": 0.173, "edge_mode": "g0.5_s2", "gat_heads": 4, "gat_hidden": 32, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001269, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.0005626}` |
| 16 | t000_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_enone | 0.05609 | 89 | 90 | True | 13.36 | 143920 | `{"dropout": 0.1, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |
| 17 | t006_gh64h4L1_hop124_lh16ll2_dr0.135_lr2.3e-03_wd4.1e-04_el05_s2 | 0.05615 | 89 | 90 | True | 11.31 | 50704 | `{"dropout": 0.135, "edge_mode": "l0.5_s2", "gat_heads": 4, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.002261, "lstm_hidden": 16, "lstm_layers": 2, "weight_decay": 0.0004087}` |
| 18 | t008_gh32h2L3_hop1248_lh64ll3_dr0.279_lr5.1e-04_wd1.3e-05_enone | 0.05644 | 90 | 90 | True | 23.17 | 269456 | `{"dropout": 0.279, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 32, "gat_layers": 3, "hop_set": "1-2-4-8", "lr": 0.0005079, "lstm_hidden": 64, "lstm_layers": 3, "weight_decay": 1.306e-05}` |
| 19 | t023_gh64h8L1_hop1248_lh64ll1_dr0.215_lr2.7e-04_wd5.5e-04_el05_s2 | 0.05791 | 90 | 90 | True | 8.29 | 315408 | `{"dropout": 0.215, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0002746, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0005461}` |
| 20 | t003_gh16h4L2_hop1248_lh32ll2_dr0.15_lr5.0e-04_wd1.0e-04_enone | 0.08204 | 90 | 90 | True | 9.46 | 53392 | `{"dropout": 0.15, "edge_mode": "none", "gat_heads": 4, "gat_hidden": 16, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0005, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.0001}` |
| 21 | t012_gh8h4L1_hop1248_lh32ll3_dr0.052_lr3.9e-04_wd2.3e-02_el05_s2 | 0.13832 | 90 | 90 | True | 16.48 | 69200 | `{"dropout": 0.052, "edge_mode": "l0.5_s2", "gat_heads": 4, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0003901, "lstm_hidden": 32, "lstm_layers": 3, "weight_decay": 0.02266}` |
| 22 | t007_gh64h4L2_hop1248_lh32ll1_dr0.102_lr1.9e-04_wd1.1e-02_enone | 0.17338 | 90 | 90 | True | 9.82 | 83984 | `{"dropout": 0.102, "edge_mode": "none", "gat_heads": 4, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0001894, "lstm_hidden": 32, "lstm_layers": 1, "weight_decay": 0.01106}` |
| 23 | t005_gh8h2L1_hop124_lh32ll2_dr0.078_lr2.5e-04_wd4.1e-04_enone | 0.29739 | 90 | 90 | True | 9.00 | 39472 | `{"dropout": 0.078, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.0002455, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.0004147}` |
| 24 | t010_gh64h8L2_hop124_lh32ll2_dr0.295_lr1.1e-04_wd6.6e-03_enone | 0.34149 | 90 | 90 | True | 17.14 | 183312 | `{"dropout": 0.295, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4", "lr": 0.0001083, "lstm_hidden": 32, "lstm_layers": 2, "weight_decay": 0.006637}` |

### Option 9 HPO marginals — `opt9_gat_9f` (mean best val chr6 KL per level; descriptive, confounded)

Low-learning-rate trials are budget-limited at the 90-epoch HPO cap, which inflates their level means.

| hyperparameter | level | n trials | mean val KL | best val KL |
|---|---|---|---|---|
| gat_hidden | 16 | 5 | 0.05634 | 0.04822 |
| gat_hidden | 32 | 2 | 0.05533 | 0.05422 |
| gat_hidden | 64 | 12 | 0.08410 | 0.04507 |
| gat_hidden | 8 | 5 | 0.11890 | 0.04910 |
| gat_heads | 2 | 6 | 0.09359 | 0.04881 |
| gat_heads | 4 | 8 | 0.08187 | 0.04822 |
| gat_heads | 8 | 10 | 0.07796 | 0.04507 |
| gat_layers | 1 | 14 | 0.07485 | 0.04555 |
| gat_layers | 2 | 8 | 0.10495 | 0.04507 |
| gat_layers | 3 | 2 | 0.05428 | 0.05213 |
| hop_set | 1-2-4 | 10 | 0.10586 | 0.04822 |
| hop_set | 1-2-4-8 | 14 | 0.06696 | 0.04507 |
| lstm_hidden | 16 | 2 | 0.05437 | 0.05259 |
| lstm_hidden | 32 | 11 | 0.12144 | 0.04822 |
| lstm_hidden | 64 | 11 | 0.05014 | 0.04507 |
| lstm_layers | 1 | 14 | 0.05832 | 0.04507 |
| lstm_layers | 2 | 7 | 0.13365 | 0.04881 |
| lstm_layers | 3 | 3 | 0.08133 | 0.04924 |
| dropout | 0.1-0.2 | 13 | 0.06285 | 0.04555 |
| dropout | <0.1 | 2 | 0.21786 | 0.13832 |
| dropout | >=0.2 | 9 | 0.08259 | 0.04507 |
| lr | 1-2e-3 | 8 | 0.05121 | 0.04647 |
| lr | 2-3e-3 | 6 | 0.05006 | 0.04555 |
| lr | <1e-3 | 7 | 0.16385 | 0.05644 |
| lr | >=3e-3 | 3 | 0.04637 | 0.04507 |
| weight_decay | 1e-3-1e-2 | 4 | 0.12008 | 0.04507 |
| weight_decay | 1e-4-1e-3 | 9 | 0.08238 | 0.04583 |
| weight_decay | <1e-4 | 7 | 0.05190 | 0.04667 |
| weight_decay | >=1e-2 | 4 | 0.10277 | 0.04888 |
| edge_mode | g0.5_s2 | 12 | 0.04906 | 0.04507 |
| edge_mode | l0.5_s2 | 6 | 0.06677 | 0.04583 |
| edge_mode | none | 6 | 0.16780 | 0.05609 |

### Option 9 HPO — `opt9_gat_10f` (val chr6 only; test chr9 never loaded)

- trials 7 (complete 5, pruned 0), cap 70 ep / patience 12, seed 42; sum of trial wall 2415 s
- best: trial 1 val chr6 KL 0.04460 `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | ep s | params | config |
|---|---|---|---|---|---|---|---|---|
| 1 | t001_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_enone | 0.04460 | 68 | 70 | True | 7.22 | 316944 | `{"dropout": 0.251, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 2 | t004_gh64h8L1_hop1248_lh64ll1_dr0.197_lr2.0e-03_wd5.7e-03_enone | 0.04486 | 70 | 70 | True | 5.87 | 316944 | `{"dropout": 0.197, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.00204, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005696}` |
| 3 | t003_gh64h8L2_hop1248_lh64ll1_dr0.251_lr3.0e-03_wd3.7e-03_el05_s2 | 0.04603 | 70 | 70 | True | 7.61 | 316944 | `{"dropout": 0.251, "edge_mode": "l0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.003, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.003709}` |
| 4 | t006_gh64h8L1_hop1248_lh64ll1_dr0.27_lr4.3e-03_wd1.3e-04_enone | 0.04612 | 54 | 66 | False | 5.80 | 316944 | `{"dropout": 0.27, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.004279, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0001312}` |
| 5 | t000_gh8h2L1_hop124_lh64ll2_dr0.1_lr1.0e-03_wd1.0e-06_enone | 0.06865 | 70 | 70 | True | 8.02 | 143968 | `{"dropout": 0.1, "edge_mode": "none", "gat_heads": 2, "gat_hidden": 8, "gat_layers": 1, "hop_set": "1-2-4", "lr": 0.001, "lstm_hidden": 64, "lstm_layers": 2, "weight_decay": 1e-06}` |

### Option 9 HPO marginals — `opt9_gat_10f` (mean best val chr6 KL per level; descriptive, confounded)

Low-learning-rate trials are budget-limited at the 90-epoch HPO cap, which inflates their level means.

| hyperparameter | level | n trials | mean val KL | best val KL |
|---|---|---|---|---|
| gat_hidden | 64 | 4 | 0.04540 | 0.04460 |
| gat_hidden | 8 | 1 | 0.06865 | 0.06865 |
| gat_heads | 2 | 1 | 0.06865 | 0.06865 |
| gat_heads | 8 | 4 | 0.04540 | 0.04460 |
| gat_layers | 1 | 3 | 0.05321 | 0.04486 |
| gat_layers | 2 | 2 | 0.04532 | 0.04460 |
| hop_set | 1-2-4 | 1 | 0.06865 | 0.06865 |
| hop_set | 1-2-4-8 | 4 | 0.04540 | 0.04460 |
| lstm_hidden | 64 | 5 | 0.05005 | 0.04460 |
| lstm_layers | 1 | 4 | 0.04540 | 0.04460 |
| lstm_layers | 2 | 1 | 0.06865 | 0.06865 |
| dropout | 0.1-0.2 | 2 | 0.05675 | 0.04486 |
| dropout | >=0.2 | 3 | 0.04558 | 0.04460 |
| lr | 1-2e-3 | 1 | 0.06865 | 0.06865 |
| lr | 2-3e-3 | 1 | 0.04486 | 0.04486 |
| lr | >=3e-3 | 3 | 0.04558 | 0.04460 |
| weight_decay | 1e-3-1e-2 | 3 | 0.04516 | 0.04460 |
| weight_decay | 1e-4-1e-3 | 1 | 0.04612 | 0.04612 |
| weight_decay | <1e-4 | 1 | 0.06865 | 0.06865 |
| edge_mode | l0.5_s2 | 1 | 0.04603 | 0.04603 |
| edge_mode | none | 4 | 0.05105 | 0.04460 |

### Option 9 confirm — top HPO configs on val chr6 at the long cap (val only)

| run_id | nf | val chr6 KL | best ep | epochs run | cap | cap binding | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|
| cf10f_D_gh64h8L2_e_none | 10f | 0.03964 | 217 | 220 | 220 | True | 15.32 | 3227 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| cf10f_E_gh64h8L1_e_none | 10f | 0.03984 | 180 | 210 | 220 | False | 15.36 | 3149 | 316944 | `{"dropout": 0.19652611782746354, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| cf9f_A_gh64h8L2_e_g05 | 9f | 0.04135 | 179 | 209 | 220 | False | 15.71 | 3215 | 315408 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| cf9f_B_gh64h8L1_e_g05 | 9f | 0.04141 | 191 | 220 | 220 | True | 15.66 | 3254 | 315408 | `{"dropout": 0.19652611782746354, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 1, "hop_set": "1-2-4-8", "lr": 0.0020396905838418063, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.005695950809889685}` |
| cf10f_F_gh64h8L2_e_g05 | 10f | 0.04280 | 123 | 153 | 220 | False | 16.09 | 2588 | 316944 | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |

### Option 9 finals (honest, seeds 42/43/44, long cap) — grouped

| nf | edge | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs 100-ep | paired Δ test vs 100-ep | paired Δ val vs 200-ep none | paired Δ test vs 200-ep none | config |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | g0.5_s2 | 0.04219 ± 0.00104 | 0.04384 ± 0.00103 | [202, 108, 205] | [240, 148, 240] | [True, False, True] | 11.51 | 315408 | -0.01413 ± 0.00192 (3/3) | -0.01295 ± 0.00126 (3/3) | -0.00395 ± 0.00077 (3/3) | -0.00241 ± 0.00095 (3/3) | `{"dropout": 0.25102237795745364, "edge_mode": "g0.5_s2", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |
| 10f | none | 0.04022 ± 0.00099 | 0.04295 ± 0.00171 | [199, 234, 216] | [239, 240, 240] | [False, True, True] | 7.66 | 316944 | -0.01777 ± 0.00128 (3/3) | -0.01251 ± 0.00246 (3/3) | -0.00753 ± 0.00063 (3/3) | -0.00175 ± 0.00289 (2/3) | `{"dropout": 0.25102237795745364, "edge_mode": "none", "gat_heads": 8, "gat_hidden": 64, "gat_layers": 2, "hop_set": "1-2-4-8", "lr": 0.0030000221506422367, "lstm_hidden": 64, "lstm_layers": 1, "weight_decay": 0.0037088389398181507}` |

### Option 9 baselines (existing honest GAT runs)

| baseline | nf | val chr6 KL | test chr9 KL | best ep | epochs |
|---|---|---|---|---|---|
| honest GAT 100 ep | 9f | 0.05632 ± 0.00193 | 0.05679 ± 0.00219 | [100, 99, 100] | [100, 100, 100] |
| honest GAT 100 ep | 10f | 0.05799 ± 0.00215 | 0.05546 ± 0.00076 | [98, 100, 100] | [100, 100, 100] |
| opt8b 200 ep none | 9f | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | [200, 197, 198] | [200, 200, 200] |
| opt8b 200 ep edge | 9f | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | [185, 191, 199] | [200, 200, 200] |
| opt8b 200 ep none | 10f | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | [196, 199, 199] | [200, 200, 200] |
| opt8b 200 ep edge | 10f | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | [186, 200, 200] | [200, 200, 200] |
| frozen teacher | 9 | 0.03687 | 0.03883 | – | – |
| raw Soffritto (multiarch) | 9 | 0.03932 | 0.04096 | – | – |
| raw Soffritto (multiarch) | 10 | 0.03887 | 0.04073 | – | – |

---

## Option 10 — GenomicBERT (10A) + masked-patch pretraining (10B)

### Option 10A HPO — GenomicBERT (val chr6 only)

- trials 8 (complete 3, pruned 2), cap 32 ep / patience 10, seed 42
- best: trial 3 val chr6 KL 0.05821 `{"d_ff": 128, "d_model": 64, "dropout": 0.0381889646085626, "lr": 0.004666504394062258, "mode": "plain", "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false, "seq_len": 32, "weight_decay": 1.2057683079698016e-05}`

| rank | run_id | mode | nf | val chr6 KL | best ep | epochs | cap | ep s | wall s | params | config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t003_plain_d64e4h2ff128_s32_dr0.038_rt0_nf1_lr4.7e-03_wd1.2e-05_b256 | plain | 10f | 0.05821 | 7 | 17 | False | 26.61 | 453 | 177744 | `{"batch_size": 256, "d_ff": 128, "d_model": 64, "dropout": 0.038, "lr": 0.004667, "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false, "seq_len": 32, "weight_decay": 1.206e-05}` |
| 2 | t000_teach_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | teacher_history | 10f | 0.05968 | 4 | 14 | False | 43.74 | 617 | 742048 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |
| 3 | t002_plain_d128e3h4ff512_s32_dr0.1_rt1_nf1_lr1.0e-03_wd1.0e-02_b256 | plain | 10f | 0.05999 | 5 | 15 | False | 36.16 | 559 | 680464 | `{"batch_size": 256, "d_ff": 512, "d_model": 128, "dropout": 0.1, "lr": 0.001, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true, "seq_len": 32, "weight_decay": 0.01}` |

### Option 10A val-only grid probes (40 ep / patience 12, seed 42, 10f teacher_history unless stated)

| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | ep s | wall s | config |
|---|---|---|---|---|---|---|---|---|---|
| g_teach_d64e2h4ff256_dr1_rt1_nf0_lr1e-3 | 10f | teacher_history | 32 | 0.05736 | 5 | 17 | 15.57 | 265 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": false, "num_layers": 2, "rt2_concat": true}` lr 0.001 |
| g_teach_d64e4h4ff512_dr15_rt1_nf1_lr1.5e-3 | 10f | teacher_history | 32 | 0.05760 | 9 | 21 | 35.59 | 742 | `{"d_ff": 512, "d_model": 64, "dropout": 0.15, "n_heads": 4, "norm_first": true, "num_layers": 4, "rt2_concat": true}` lr 0.0015 |
| g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | 10f | teacher_history | 32 | 0.05765 | 9 | 21 | 19.66 | 422 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d64e4h2ff128_dr038_rt0_nf1_lr4.7e-3 | 10f | teacher_history | 32 | 0.05782 | 12 | 24 | 20.48 | 497 | `{"d_ff": 128, "d_model": 64, "dropout": 0.038, "n_heads": 2, "norm_first": true, "num_layers": 4, "rt2_concat": false}` lr 0.004667 |
| g_plain_d64e3h4ff256_dr1_rt1_nf1_lr2e-3 | 10f | plain | 32 | 0.05794 | 12 | 24 | 15.62 | 388 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d64e3h4ff256_dr1_rt1_nf1_lr2e-3_s64 | 10f | teacher_history | 64 | 0.05962 | 6 | 18 | 37.00 | 673 | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |
| g_teach_d128e3h4ff512_dr1_rt1_nf1_lr2e-3 | 10f | teacher_history | 32 | 0.05968 | 7 | 19 | 34.83 | 587 | `{"d_ff": 512, "d_model": 128, "dropout": 0.1, "n_heads": 4, "norm_first": true, "num_layers": 3, "rt2_concat": true}` lr 0.002 |

### Option 10A confirm (val chr6 only, long cap)

| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | lr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_rt2flip_d64e2h4ff256_dr0.1_nf0_lr1.0e-3 | 10f | teacher_history | 32 | 0.05648 | 15 | 33 | False | 13.83 | 472 | 201312 | 0.001 |
| c1_d64e2h4ff256_dr0.1_rt1_nf0_lr1.0e-3 | 10f | teacher_history | 32 | 0.05736 | 5 | 23 | False | 13.73 | 328 | 201440 | 0.001 |
| c2_d64e4h4ff512_dr0.15_rt1_nf1_lr1.5e-3 | 10f | teacher_history | 32 | 0.05760 | 9 | 27 | False | 13.62 | 461 | 433504 | 0.0015 |
| c1_nf1_d64e2h4ff256_dr0.1_rt1_nf1_lr1.0e-3 | 10f | teacher_history | 32 | 0.05786 | 15 | 33 | False | 13.89 | 472 | 201440 | 0.001 |

### Option 10A finals — grouped (mean ± sd, seeds 42/43/44)

| nf | mode | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ val vs iTransformer teacher | paired Δ test vs iTransformer teacher | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | plain | 0.06100 ± 0.00188 | 0.06398 ± 0.00133 | [15, 8, 19] | [31, 24, 35] | [False, False, False] | 18.45 | 143760 | -0.00112 ± 0.00000 (1/1) | -0.00146 ± 0.00000 (1/1) | -0.00334 ± 0.00000 (1/1) | -0.00259 ± 0.00000 (1/1) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44 |
| 9f | teacher_history | 0.06013 ± 0.00127 | 0.06320 ± 0.00063 | [15, 9, 13] | [31, 25, 29] | [False, False, False] | 22.62 | 201248 | -0.00125 ± 0.00000 (1/1) | -0.00134 ± 0.00000 (1/1) | -0.00348 ± 0.00000 (1/1) | -0.00247 ± 0.00000 (1/1) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44 |
| 10f | plain | 0.05976 ± 0.00166 | 0.06214 ± 0.00165 | [12, 8, 6] | [28, 24, 22] | [False, False, False] | 15.06 | 143824 | +0.00125 ± 0.00177 (1/3) | -0.00215 ± 0.00178 (3/3) | -0.00029 ± 0.00251 (2/3) | -0.00240 ± 0.00053 (3/3) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44 |
| 10f | teacher_history | 0.05714 ± 0.00111 | 0.06131 ± 0.00087 | [15, 8, 17] | [31, 24, 33] | [False, False, False] | 22.58 | 201312 | -0.00137 ± 0.00125 (2/3) | -0.00297 ± 0.00065 (3/3) | -0.00291 ± 0.00186 (3/3) | -0.00323 ± 0.00197 (3/3) | az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43, az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44 |

### Option 10B pretraining runs (train chroms only, masked-patch reconstruction)

| run_id | nf | arch | epochs | masked MSE first → last | ep s | params | wall s |
|---|---|---|---|---|---|---|---|
| opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 4}` | 40 | 0.68113 → 0.29619 | 6.20 | 110864 | 258 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.63589 → 0.15699 | 6.87 | 111248 | 317 |
| opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 512, "d_model": 128, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 3, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.61065 → 0.08897 | 10.84 | 617296 | 736 |
| opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.4, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 4, "stride": 2}` | 40 | 0.66206 → 0.22732 | 17.81 | 106216 | 703 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.3, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.63449 → 0.14233 | 16.94 | 111248 | 670 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.6, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.65265 → 0.24735 | 14.92 | 111248 | 610 |
| opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 | 10f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.5, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.64015 → 0.17555 | 14.47 | 111248 | 560 |
| opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 | 9f | `{"d_ff": 256, "d_model": 64, "dropout": 0.1, "mask_ratio": 0.5, "n_heads": 4, "n_layers": 2, "norm_first": true, "patch_len": 8, "stride": 2}` | 40 | 0.68183 → 0.19259 | 6.35 | 110216 | 229 |

### Option 10B fine-tune trials (val chr6 only)

| rank | run_id | nf | init | lr | val chr6 KL | best ep | epochs | cap | ep s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ft_mr05_ep40_lr3e-4 | 10f | pretrained | 0.0003 | 0.05637 | 12 | 24 | False | 7.32 | 185 |
| 2 | ft_mr05_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05749 | 7 | 19 | False | 7.05 | 138 |
| 3 | ft_mr05_ep20_lr3e-4 | 10f | pretrained | 0.0003 | 0.05785 | 12 | 24 | False | 7.32 | 185 |
| 4 | ft_base_ep40_lr3e-4 | 10f | pretrained | 0.0003 | 0.05789 | 12 | 24 | False | 17.49 | 436 |
| 5 | ft_p8s4_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05789 | 5 | 17 | False | 15.74 | 275 |
| 6 | ft_mr03_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05811 | 5 | 17 | False | 7.94 | 166 |
| 7 | ft_base_ep20_lr1e-3 | 10f | pretrained | 0.001 | 0.05851 | 5 | 17 | False | 17.35 | 319 |
| 8 | ft_base_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05876 | 7 | 19 | False | 17.64 | 355 |
| 9 | ft_d128e3_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05905 | 3 | 15 | False | 19.76 | 356 |
| 10 | ft_base_ep10_lr1e-3 | 10f | pretrained | 0.001 | 0.05916 | 5 | 17 | False | 17.57 | 318 |
| 11 | ft_mr06_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05930 | 5 | 17 | False | 7.13 | 132 |
| 12 | ft_p4s2_ep40_lr1e-3 | 10f | pretrained | 0.001 | 0.05948 | 3 | 15 | False | 12.90 | 186 |
| 13 | ft_base_ep40_lr3e-3 | 10f | pretrained | 0.003 | 0.05986 | 5 | 17 | False | 17.41 | 308 |
| 14 | ft_base_scratch_lr3e-4 | 10f | scratch | 0.0003 | 0.06122 | 10 | 22 | False | 17.51 | 383 |
| 15 | ft_base_scratch_lr1e-3 | 10f | scratch | 0.001 | 0.06178 | 5 | 17 | False | 17.64 | 313 |

### Option 10B finals — grouped (mean ± sd, seeds 42/43/44)

| nf | mode | init | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ pre − scratch val | paired Δ pre − scratch test | run_ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9f | teacher_history | from scratch | 0.06426 ± 0.00117 | 0.06662 ± 0.00072 | [7, 9, 8] | [22, 24, 23] | [False, False, False] | 7.55 | 320864 | +0.00464 ± 0.00000 (0/1) | +0.00251 ± 0.00000 (0/1) | n/a | n/a | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44 |
| 9f | teacher_history | pretrained | 0.06123 ± 0.00025 | 0.06381 ± 0.00131 | [12, 6, 12] | [27, 21, 27] | [False, False, False] | 7.59 | 320864 | +0.00093 ± 0.00000 (0/1) | -0.00063 ± 0.00000 (1/1) | -0.00303 ± 0.00119 (3/3) | -0.00281 ± 0.00060 (3/3) | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44 |
| 10f | teacher_history | from scratch | 0.06223 ± 0.00112 | 0.06666 ± 0.00152 | [10, 8, 11] | [25, 23, 26] | [False, False, False] | 7.65 | 321376 | +0.00373 ± 0.00123 (0/3) | +0.00237 ± 0.00114 (0/3) | n/a | n/a | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44 |
| 10f | teacher_history | pretrained | 0.05787 ± 0.00134 | 0.06183 ± 0.00128 | [12, 6, 14] | [27, 21, 29] | [False, False, False] | 7.61 | 321376 | -0.00064 ± 0.00139 (2/3) | -0.00246 ± 0.00048 (3/3) | -0.00437 ± 0.00053 (3/3) | -0.00483 ± 0.00148 (3/3) | az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43, az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44 |

### Windowed reference baselines (multiarch_hic, seeds 42/43/44, mean ± sd)

| arch | nf | mode | val chr6 KL | test chr9 KL |
|---|---|---|---|---|
| autoformer | 10f | plain | 0.16551 ± 0.01135 | 0.17713 ± 0.00451 |
| autoformer | 10f | teacher_history | 0.15972 ± 0.03212 | 0.16017 ± 0.02796 |
| autoformer | 9f | plain | 0.17509 ± 0.01567 | 0.20257 ± 0.03696 |
| autoformer | 9f | teacher_history | 0.15666 ± 0.00000 | 0.16762 ± 0.00000 |
| itransformer | 10f | plain | 0.07018 ± 0.00225 | 0.09155 ± 0.00277 |
| itransformer | 10f | teacher_history | 0.06005 ± 0.00095 | 0.06454 ± 0.00123 |
| itransformer | 9f | plain | 0.06682 ± 0.00078 | 0.08156 ± 0.00280 |
| itransformer | 9f | teacher_history | 0.06225 ± 0.00000 | 0.06504 ± 0.00000 |
| patchtst | 10f | plain | 0.08264 ± 0.00125 | 0.08527 ± 0.00121 |
| patchtst | 10f | teacher_history | 0.05851 ± 0.00016 | 0.06428 ± 0.00090 |
| patchtst | 9f | plain | 0.08358 ± 0.00054 | 0.08695 ± 0.00105 |
| patchtst | 9f | teacher_history | 0.06002 ± 0.00000 | 0.06391 ± 0.00000 |

Full-chromosome references: frozen teacher 0.03687 / 0.03883; raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA 0.9999 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; teacher-stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; TimeMixer 9f 0.03766 / 0.03848, 10f 0.03734 / 0.03829; TimeMixer+EMA 9f 0.03727 / 0.03718, 10f 0.03649 / 0.03665.

