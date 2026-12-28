# Option 7 / Option 8 — auto-generated tables

Generated 2026-12-28T03:34:05+0300 by `summarize_opt78.py`.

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


## Verdict — light final-report rows (all 3-seed finals, raw arms + EMA arms)

Reference points: raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883; GATxSoffritto 9f 0.05632 / 0.05679, 10f 0.05799 / 0.05546 (val chr6 / test chr9 KL).

| candidate | inputs / features | arm | val KL | test KL | verdict |
|---|---|---|---|---|---|
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | ema0.9999 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | beats EMA Soffritto 10f on val & test (means); below the frozen teacher on val & test |
| Option 7: loss=entropy lam=0.002 | 10f (9f + HiC eig100 scalar) · loss=entropy lam=0.002 | raw | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | ema0.9999 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | no gain vs its EMA baseline (not better on both splits); below the frozen teacher on val & test |
| Option 7: loss=label_ordinal eps=0.03 | 10f (9f + HiC eig100 scalar) · loss=label_ordinal eps=0.03 | raw | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | no gain vs its raw baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | ema0.9999 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=entropy lam=0.002 | 9f (Hi-C-free features) · loss=entropy lam=0.002 | raw | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | beats raw Soffritto 9f on val & test (means), not EMA/stack |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | ema0.9999 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | no gain vs its EMA baseline (not better on both splits) |
| Option 7: loss=wasserstein lam=0.1 | 9f (Hi-C-free features) · loss=wasserstein lam=0.1 | raw | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 10f (9f + HiC eig100 scalar) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | no gain vs its raw baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | ema0.9999 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | no gain vs its EMA baseline (not better on both splits) |
| Option 8A: graph=input cosine3 K=8 tau=0.8074 g=0.1366 | 9f (Hi-C-free features) · graph=input cosine3 K=8 tau=0.8074 g=0.1366 (Hi-C topology only when 9f) | raw | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | no gain vs its raw baseline (not better on both splits) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 10f node features | raw | 0.04766 ± 0.00130 | 0.04495 ± 0.00111 | no gain vs its same-budget GAT none baseline (not better on both splits) |
| Option 8B: none | none · 10f node features | raw | 0.04775 ± 0.00147 | 0.04470 ± 0.00155 | reference row (GAT none, 200 epochs) |
| Option 8B: edge laplace tau=0.5 s=2.0 | edge laplace tau=0.5 s=2.0 · 9f node features | raw | 0.04563 ± 0.00071 | 0.04586 ± 0.00125 | beats its same-budget GAT none baseline on val & test (means); still far above EMA / stack / teacher |
| Option 8B: none | none · 9f node features | raw | 0.04614 ± 0.00048 | 0.04624 ± 0.00101 | reference row (GAT none, 200 epochs) |

