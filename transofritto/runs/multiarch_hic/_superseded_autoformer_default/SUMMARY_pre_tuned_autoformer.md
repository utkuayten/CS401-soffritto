# multiarch_hic — summary (paired across seeds)

Generated: 2026-12-23T16:00:33+03:00 | cell: H1 | runs found: 14 | root: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic`

Frozen H1 Soffritto teacher reference (full-chromosome forward, 9 cols): chr6 KL **0.03687** (Sp 0.9404) | chr9 KL **0.03883** (Sp 0.9308).

## 1. Mean ± sample sd across seeds

| arch | nf | mode | seeds | val chr6 KL | val Sp | test chr9 KL | test Sp | test MAE | test Wass | test KS | best epoch | epochs run | cap binding | s/run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| soffritto | 9 | plain | 1 [42] | 0.03821 ± 0.00000 | 0.9393 ± 0.0000 | 0.04230 ± 0.00000 | 0.9290 ± 0.0000 | 0.00997 ± 0.00000 | 0.441 ± 0.000 | 0.2790 ± 0.0000 | 17.0 | 47.0 | 0/1 | 1255 ± 0 |
| soffritto | 10 | plain | 1 [42] | 0.03936 ± 0.00000 | 0.9389 ± 0.0000 | 0.04270 ± 0.00000 | 0.9288 ± 0.0000 | 0.01010 ± 0.00000 | 0.437 ± 0.000 | 0.2772 ± 0.0000 | 17.0 | 47.0 | 0/1 | 1286 ± 0 |
| autoformer | 9 | plain | 1 [42] | 0.95896 ± 0.00000 | 0.3785 ± 0.0000 | 1.18301 ± 0.00000 | 0.2335 ± 0.0000 | 0.05968 ± 0.00000 | 3.130 ± 0.000 | 0.3469 ± 0.0000 | 10.0 | 35.0 | 0/1 | 897 ± 0 |
| autoformer | 9 | teacher_history | 1 [42] | 0.76169 ± 0.00000 | 0.5082 ± 0.0000 | 0.95832 ± 0.00000 | 0.3902 ± 0.0000 | 0.05014 ± 0.00000 | 2.702 ± 0.000 | 0.3515 ± 0.0000 | 26.0 | 51.0 | 0/1 | 1416 ± 0 |
| autoformer | 10 | plain | 1 [42] | 0.37698 ± 0.00000 | 0.6962 ± 0.0000 | 0.41426 ± 0.00000 | 0.6626 ± 0.0000 | 0.03714 ± 0.00000 | 1.669 ± 0.000 | 0.3108 ± 0.0000 | 21.0 | 46.0 | 0/1 | 1201 ± 0 |
| autoformer | 10 | teacher_history | 1 [42] | 0.38202 ± 0.00000 | 0.6679 ± 0.0000 | 0.41028 ± 0.00000 | 0.6275 ± 0.0000 | 0.03738 ± 0.00000 | 1.820 ± 0.000 | 0.3332 ± 0.0000 | 21.0 | 46.0 | 0/1 | 1276 ± 0 |
| itransformer | 9 | plain | 1 [42] | 0.06625 ± 0.00000 | 0.9112 ± 0.0000 | 0.08205 ± 0.00000 | 0.8835 ± 0.0000 | 0.01462 ± 0.00000 | 0.629 ± 0.000 | 0.2947 ± 0.0000 | 26.0 | 51.0 | 0/1 | 980 ± 0 |
| itransformer | 9 | teacher_history | 1 [42] | 0.06225 ± 0.00000 | 0.9209 ± 0.0000 | 0.06504 ± 0.00000 | 0.9027 ± 0.0000 | 0.01317 ± 0.00000 | 0.590 ± 0.000 | 0.2958 ± 0.0000 | 29.0 | 54.0 | 0/1 | 1272 ± 0 |
| itransformer | 10 | plain | 1 [42] | 0.06877 ± 0.00000 | 0.9091 ± 0.0000 | 0.08843 ± 0.00000 | 0.8770 ± 0.0000 | 0.01530 ± 0.00000 | 0.672 ± 0.000 | 0.3000 ± 0.0000 | 29.0 | 54.0 | 0/1 | 1047 ± 0 |
| itransformer | 10 | teacher_history | 1 [42] | 0.06114 ± 0.00000 | 0.9230 ± 0.0000 | 0.06595 ± 0.00000 | 0.9039 ± 0.0000 | 0.01318 ± 0.00000 | 0.588 ± 0.000 | 0.2942 ± 0.0000 | 29.0 | 54.0 | 0/1 | 1264 ± 0 |
| patchtst | 9 | plain | 1 [42] | 0.08349 ± 0.00000 | 0.8775 ± 0.0000 | 0.08641 ± 0.00000 | 0.8514 ± 0.0000 | 0.01474 ± 0.00000 | 0.632 ± 0.000 | 0.2968 ± 0.0000 | 15.0 | 35.0 | 0/1 | 2143 ± 0 |
| patchtst | 9 | teacher_history | 1 [42] | 0.06002 ± 0.00000 | 0.9237 ± 0.0000 | 0.06391 ± 0.00000 | 0.9037 ± 0.0000 | 0.01295 ± 0.00000 | 0.580 ± 0.000 | 0.2922 ± 0.0000 | 41.0 | 61.0 | 0/1 | 4067 ± 0 |
| patchtst | 10 | plain | 1 [42] | 0.08126 ± 0.00000 | 0.8812 ± 0.0000 | 0.08421 ± 0.00000 | 0.8548 ± 0.0000 | 0.01472 ± 0.00000 | 0.626 ± 0.000 | 0.2971 ± 0.0000 | 47.0 | 67.0 | 0/1 | 4492 ± 0 |
| patchtst | 10 | teacher_history | 1 [42] | 0.05850 ± 0.00000 | 0.9229 ± 0.0000 | 0.06416 ± 0.00000 | 0.9012 ± 0.0000 | 0.01303 ± 0.00000 | 0.577 ± 0.000 | 0.2908 ± 0.0000 | 16.0 | 36.0 | 0/1 | 2669 ± 0 |

Soffritto **window-matched** metrics (rows ``[seq_len:]`` of chr6/chr9 = the exact target rows the windowed models predict):

| nf | val chr6 KL (wm) | val Sp (wm) | test chr9 KL (wm) | test Sp (wm) |
|---|---|---|---|---|
| 9 | 0.03809 ± 0.00000 | 0.9394 ± 0.0000 | 0.04238 ± 0.00000 | 0.9288 ± 0.0000 |
| 10 | 0.03916 ± 0.00000 | 0.9391 ± 0.0000 | 0.04270 ± 0.00000 | 0.9287 ± 0.0000 |

## 2. Paired Δ 10f(+HiC) − 9f (all architectures; Soffritto = full-chromosome protocol)

Δ = 10f − 9f (negative => 10f better / lower KL). Paired on identical seeds.

| arch | group | seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| autoformer | plain | [42] | [-0.581982] | -0.58198 ± 0.00000 | 1/1 | [-0.76875] | -0.76875 ± 0.00000 | 1/1 |
| autoformer | teacher_history | [42] | [-0.379669] | -0.37967 ± 0.00000 | 1/1 | [-0.548041] | -0.54804 ± 0.00000 | 1/1 |
| itransformer | plain | [42] | [0.002517] | +0.00252 ± 0.00000 | 0/1 | [0.006373] | +0.00637 ± 0.00000 | 0/1 |
| itransformer | teacher_history | [42] | [-0.001112] | -0.00111 ± 0.00000 | 1/1 | [0.000916] | +0.00092 ± 0.00000 | 0/1 |
| patchtst | plain | [42] | [-0.002228] | -0.00223 ± 0.00000 | 1/1 | [-0.002204] | -0.00220 ± 0.00000 | 1/1 |
| patchtst | teacher_history | [42] | [-0.001521] | -0.00152 ± 0.00000 | 1/1 | [0.000247] | +0.00025 ± 0.00000 | 0/1 |
| soffritto | plain | [42] | [0.001148] | +0.00115 ± 0.00000 | 0/1 | [0.000403] | +0.00040 ± 0.00000 | 0/1 |

## 3. Paired Δ teacher_history − plain

Δ = teacher_history − plain (negative => teacher_history better / lower KL). Paired on identical seeds.

| arch | group | seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| autoformer | 10f | [42] | [0.005043] | +0.00504 ± 0.00000 | 0/1 | [-0.003978] | -0.00398 ± 0.00000 | 1/1 |
| autoformer | 9f | [42] | [-0.197271] | -0.19727 ± 0.00000 | 1/1 | [-0.224687] | -0.22469 ± 0.00000 | 1/1 |
| itransformer | 10f | [42] | [-0.007629] | -0.00763 ± 0.00000 | 1/1 | [-0.022472] | -0.02247 ± 0.00000 | 1/1 |
| itransformer | 9f | [42] | [-0.004] | -0.00400 ± 0.00000 | 1/1 | [-0.017015] | -0.01701 ± 0.00000 | 1/1 |
| patchtst | 10f | [42] | [-0.022757] | -0.02276 ± 0.00000 | 1/1 | [-0.02005] | -0.02005 ± 0.00000 | 1/1 |
| patchtst | 9f | [42] | [-0.023464] | -0.02346 ± 0.00000 | 1/1 | [-0.022501] | -0.02250 ± 0.00000 | 1/1 |

## 4. vs frozen H1 teacher (reference only — different protocol for windowed models)

| arch | nf | mode | val chr6 KL | val / teacher chr6 | test chr9 KL | test / teacher chr9 |
|---|---|---|---|---|---|---|
| soffritto | 9 | plain | 0.03821 | 1.04× | 0.04230 | 1.09× |
| soffritto | 10 | plain | 0.03936 | 1.07× | 0.04270 | 1.10× |
| autoformer | 9 | plain | 0.95896 | 26.01× | 1.18301 | 30.47× |
| autoformer | 9 | teacher_history | 0.76169 | 20.66× | 0.95832 | 24.68× |
| autoformer | 10 | plain | 0.37698 | 10.22× | 0.41426 | 10.67× |
| autoformer | 10 | teacher_history | 0.38202 | 10.36× | 0.41028 | 10.57× |
| itransformer | 9 | plain | 0.06625 | 1.80× | 0.08205 | 2.11× |
| itransformer | 9 | teacher_history | 0.06225 | 1.69× | 0.06504 | 1.67× |
| itransformer | 10 | plain | 0.06877 | 1.87× | 0.08843 | 2.28× |
| itransformer | 10 | teacher_history | 0.06114 | 1.66× | 0.06595 | 1.70× |
| patchtst | 9 | plain | 0.08349 | 2.26× | 0.08641 | 2.23× |
| patchtst | 9 | teacher_history | 0.06002 | 1.63× | 0.06391 | 1.65× |
| patchtst | 10 | plain | 0.08126 | 2.20× | 0.08421 | 2.17× |
| patchtst | 10 | teacher_history | 0.05850 | 1.59× | 0.06416 | 1.65× |

> The frozen teacher sees the whole chromosome (full-chromosome forward, 9 features, no Hi-C).
> Soffritto is the only architecture evaluated on the same protocol (full chromosome); the
> windowed models see 32-bin windows and predict one bin — ratios are not like-for-like.


