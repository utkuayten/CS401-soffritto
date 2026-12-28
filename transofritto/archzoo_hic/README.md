# `archzoo_hic` — teacher-stacked residual corrector (Option 1) + ensembling / EMA / SWA / 5-fold chromosome CV (Option 2)

Self-contained additions on top of the existing honest harness (`hic_hybrid`,
`multiarch_hic` are imported, never modified). The frozen H1 Soffritto teacher is
`transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden 64 / layers 4, 9 teacher
columns, train-chrom z-scored inputs); its full-chromosome reference is **val chr6 KL
0.03687 / test chr9 KL 0.03883**.

**Results and verdicts live in `transofritto/runs/archzoo/REPORT.md`** (and the
auto-generated `transofritto/runs/archzoo/TABLES.md`, `RESULTS.json`). Completed runs are
under `transofritto/runs/archzoo/az_*` and `.ivmex/experiments/az_*`.

## Honest protocol (identical to `hic_hybrid` / `multiarch_hic`)

* Train chromosomes 1..22 excluding {6, 9} (H1 CSV `data/H1_genomic_hic.csv`);
  val = chr6 (selection / early stopping); test = chr9.
* All scalers (features `X`, teacher columns `T`, and fold scalers in the CV) are fit on the
  training chromosomes only.
* Test chr9 is built and evaluated **once** at the end of a final run, with the best-val
  checkpoint. HPO / tuning runs use `test_chroms=[]` / `--val_only` and never build or touch
  the test split.
* No ground-truth target ever enters a model forward: the residual network's only input is
  `concat([frozen teacher log-probs, features])`; the target is used only in the loss.
* Metrics are case-identical to `hic_hybrid` / `multiarch_hic`
  (`compute_metrics_from_logp`: KL batchmean on log-probs vs target probs, SpearmanR, MAE,
  Wasserstein, KS).

## Files

| file | purpose |
|---|---|
| `stack_model.py` | `StackResidual`: residual corrector over `[teacher_logp (16), features (nf)]`; types `conv`, `mlp`, `bilstm`; `context` = halo/local-context bins per side; zero-init head (δ = 0 at init → exactly the frozen teacher). Final `logp = log_softmax(teacher_logp + δ)`. |
| `stack_data.py` | full-chromosome arrays (reuses `multiarch_hic.data.build_full_chrom_arrays`), frozen-teacher log-prob cache, halo `SegmentIndex` (train segments), full-coverage evaluation (`predict_chrom` / `evaluate_stack_chrom`), `kl_batchmean_np`. |
| `stack_train.py` | CLI: train / select on val chr6 / test chr9 once; `--val_only` for HPO & ablations; `--model_input {stack, teacher_only, features_only}`; writes run dir + `.ivmex` record. |
| `tune_stack.py` | Optuna TPE + MedianPruner HPO on **val chr6 only** (asserts the test split is empty); writes `TRIALS.md`, `trials.csv/json`, `trials_summary.json`, `best_config.json`, `study.db`. |
| `run_stack_finals.py` | launches the 3-seed finals (seeds 42/43/44) from the HPO best configs + ablations. |
| `record_hpo.py` | `.ivmex` records for the two HPO studies. |
| `smoke_stack.py` | invariant checks (I1–I10, see below). |
| `bench_stack.py` | memory / throughput benchmark of the residual corrector. |
| `ensemble_offline.py` | offline ensembling of *saved* predictions (multiarch + GAT + archzoo + frozen teacher); `val`-selected protocol (`logp_avg` in the final run), full tables in `runs/archzoo/_ensemble/OFFLINE_ENSEMBLE.md`. |
| `train_ema_soffritto.py` | Soffritto full-chromosome trainer + per-step EMA (`EMAAdamW`: shadows updated after every `AdamW.step`, 1-epoch warm-up copies the weights) and sliding-window SWA of epoch-end weight snapshots; raw arm is bit-identical to the `multiarch_hic` Soffritto baseline for the same seed. |
| `cv5_soffritto.py` | 5-fold chromosome CV driver (greedy balanced folds of the 20 training chroms, fold-only scalers, val chr6 early stop, test chr9 once per fold) + fold ensemble (protocol by val chr6). |
| `summarize_archzoo.py` | aggregates every saved `metrics.json` into `runs/archzoo/{RESULTS.json,TABLES.md}` (also embeds the Option 7/8 tables via `summarize_opt78.collect`). |
| `losses_opt7.py` | Option 7 losses: `label_uniform`, `label_ordinal` (1-step neighbour diffusion on the 16-class fraction axis), `cdf_bce` (soft-target BCE over the 15 interior CDF thresholds), `wasserstein` (exact 1-D W1 = mean_k |CDF_p − CDF_y|), `sinkhorn` (entropic OT on |i−j|/15), `entropy`, `tv`; `compute_loss(logp, y, variant, eps, lam, tau, iters)`. |
| `hic_graph.py` | Option 8A topology: `hic_edge_weights` (row-normalised local Hi-C-similarity adjacency, masked bins isolated, never crosses chromosomes), `HiCGraphLayer`, `SoffrittoHiCGraph` (hidden-state residual graph smoothing), `diffuse_inputs` (parameter-free input diffusion). |
| `train_soffritto_ext.py` | extended honest Soffritto trainer: `--variant/--eps/--lam/--sinkhorn_tau` (Option 7), `--graph_mode {none,hidden,input} --K --graph_kernel --graph_tau --gate --graph_layers --learn_gate --topo_hic_col` (Option 8A), optional `--ema_decay` arm, `--val_only`; **bit-identical to the baseline at `--variant none --graph_mode none`** (smoke T1) and same structure/summary fields as `train_ema_soffritto.py`. |
| `tune_opt7.py` | Option 7 val-chr6-only calibrated grid HPO (parallel subprocess pool, `--val_only`, 60 ep / patience 12); `_opt78_hpo/opt7_{9f,10f}/{TRIALS.md,trials.json,trials_summary.json}`. |
| `tune_opt8_graph.py` | Option 8A val-chr6-only Optuna TPE HPO, parallel workers on one SQLite study (`--val_only`); also `--fixed_configs` list mode; `_opt78_hpo/opt8a_graph_9f/{TRIALS.md,trials.json,best_config.json,study.db}`. |
| `run_ext_finals.py` | final-run launcher for `train_soffritto_ext.py` from a JSON job list (honest final mode, `.ivmex` records). |
| `smoke_opt7_opt8.py` | invariants L1–L6 (losses), G1–G6 (graph), T1–T6 (trainer) → `runs/archzoo/_smoke/opt78/smoke_opt78_invariants.json` (29/29 PASS). |
| `summarize_opt78.py` | reads saved HPO/final JSONs → `runs/archzoo/{OPT7_LOSSES_REPORT.md,OPT8_HIC_TOPOLOGY_REPORT.md,OPT78_RESULTS.json,OPT78_TABLES.md}`. |
| `xlstm_hic.py` | Option 3: faithful pure-PyTorch xLSTM **mLSTM** block stack (NX-AI `xlstm` equations) — `mLSTMLayer` (causal depthwise conv, headwise q/k/v, stabilised matrix-memory cell, MultiHeadLayerNorm, learnable skip, SiLU output gate), pre-norm residual `xLSTMBlock` with GatedFFN, official init; chunkwise-parallel recurrence with carried state `(C,n,m)` + conv state; optional chunk-local bidirectional stream; 16-class per-bin head. |
| `timemixer_hic.py` | Option 4: faithful pure-PyTorch TimeMixer encoder (`kwuking/TimeMixer`, `channel_independence=0`) — avg-pool multi-scale pyramid, moving-average seasonal/trend decomposition, `MultiScaleSeasonMixing` (bottom-up) / `MultiScaleTrendMixing` (top-down), `PastDecomposableMixing` blocks, per-bin 16-class head (`head_mode` sum/finest), `residual` (official ci=1 residual) / `layer_norm` flags. |
| `train_fullchrom_seq.py` | honest full-chromosome trainer for `--arch {xlstm,timemixer}`: chunked truncated BPTT with carried state (xLSTM) / random-crop segment batching + masked loss (TimeMixer); full-chromosome evaluation; final mode evaluates test chr9 once; writes `runs/archzoo/<run_id>/` + `.ivmex` record. |
| `tune_opt34.py` | Option 3/4 val-chr6-only Optuna TPE HPO (parallel workers on one SQLite study, `--val_only` subprocesses) + `--fixed_configs` confirmation mode; `_opt34_hpo/<study>/`. |
| `run_opt34_finals.py` | final-run launcher from a JSON job list (subprocess pool; 4 CPU procs for xLSTM, 2–3 MPS procs for TimeMixer). |
| `record_opt34_hpo.py` | `.ivmex` records for the Option 3/4 HPO + confirmation studies. |
| `smoke_opt34.py` | invariants/faithfulness checks (xLSTM chunkwise vs official recurrent step, official `mLSTMLayer` parity, state carry, determinism, reload Δ=0, gradients, no target in forward, 10f = 9f + HiC; TimeMixer official PDM parity, tiling coverage, short-chrom padding/masking) → `_smoke/opt34/smoke_opt34_invariants.json` (26/26 PASS). |
| `bench_opt34.py` | memory / throughput benchmark (MPS vs CPU × process concurrency) → `_bench/{BENCH_OPT34.md,bench_opt34.json}`. |
| `summarize_opt34.py` | reads saved HPO/final JSONs → `runs/archzoo/{OPT3_XLSTM_REPORT.md,OPT4_TIMEMIXER_REPORT.md,OPT34_RESULTS.json,OPT34_TABLES.md}`; hooked into `summarize_archzoo.py` (adds Option 3/4 tables to `TABLES.md`/`RESULTS.json`). |

## Option 1 — teacher-stacked residual corrector

* Frozen teacher forward over the whole chromosome (zero initial hidden, no grad) gives
  per-bin log-probs `t_logp` [L, 16]. Residual input `concat([t_logp, X])` [L, 16 + nf]
  (nf = 9 or 10 with `HiC` = `hic_eig100`).
* `context` k = local context/halo bins per side. `conv`: each of `layers` conv layers has
  radius `k // layers` (kernel `2r+1`) so total receptive field = `layers*r ≤ k`;
  `mlp`: per-bin MLP over the flattened `(2k+1)` neighbourhood; `bilstm`: BiLSTM over the
  halo window with the centre `T` steps predicted.
* Train segments: 256 bins, 16 segments per step (13 steps/epoch over 195 segments, 47,224
  rows); zero-padded chromosome ends; evaluation covers every bin exactly once
  (`eval_len` 1024). For `conv`/`mlp` segment and full-chromosome outputs are identical
  (invariant I4, diff 0.0).
* Loss = `KLDiv(batchmean)` on `log_softmax(t_logp + δ)` vs `target_1..16`
  + `λ · mean_rows(Σ_c δ²)`.
* Head is zero-initialised: epoch-0 model = frozen teacher exactly (invariant I1).
* Ablations (`--model_input`): `teacher_only` (δ from teacher log-probs only, no features),
  `features_only` (no teacher; logits = model output; λ = 0).

### HPO (val chr6 only)

`tune_stack.py` — two Optuna studies (9f, 10f), 45 trials each, TPE (seed 42, multivariate),
MedianPruner (n_startup 8, warm-up 40 epochs, interval 10) on best-so-far val chr6 KL,
trial cap 120 epochs, early-stop patience 40, `test_chroms=[]`.
Search space: `model_type ∈ {conv, mlp, bilstm}`, `context ∈ {0,4,8,16,32,64}`,
`hidden ∈ {32,64,128,256}`, `layers ∈ {1,2,3}`, `dropout ∈ {0.0,0.1}`,
`lr log U[1e-4, 5e-3]`, `weight_decay log U[1e-4, 1e-1]`, `lam log U[1e-3, 3.0]`.

(results: see `runs/archzoo/_hpo_stack/stack_{9f,10f}_s42/TRIALS.md` and REPORT.md)

## Option 2 — ensembling / EMA / SWA / 5-fold CV

* `ensemble_offline.py`: members aligned by CSV row index; `prob_avg` (mean of
  renormalised distributions) vs `logp_avg` (normalised geometric mean); protocol chosen
  by mean val chr6 KL over all ensembles; test chr9 reported once.
* `train_ema_soffritto.py`: `--val_only` for decay/window tuning (tracks EMA
  {0.99, 0.999, 0.9995, 0.9999} and SWA {5, 10, 20} simultaneously in one run); finals use
  `--fixed_ema 0.9999 --fixed_swa 5`; each arm keeps its own best-val chr6 checkpoint;
  checkpoints `best_model.pt` (raw), `ema_<d>_best_model.pt`, `swa<W>_best_model.pt`;
  predictions in `predictions_all_arms.npz` (+ `test_predictions.npz` = EMA arm).
* `cv5_soffritto.py`: folds = greedy row-balanced partition of
  `[1,2,3,4,5,7,8,10..22]`; per-fold scaler on the 16 fold-train chroms; early stop on
  global val chr6; test chr9 once per fold; ensemble via `ensemble_runs`.

## Option 7 — distribution-aware auxiliary losses on the Soffritto BiLSTM

Full report: `runs/archzoo/OPT7_LOSSES_REPORT.md` (+ `OPT78_TABLES.md`, `OPT78_RESULTS.json`).
Backbone/optimiser identical to the Soffritto baseline; selection/early stopping ALWAYS on plain
val chr6 KL. Variants: `label_uniform` (ε-mix with uniform), `label_ordinal` (ε-mix with a 1-step
neighbour diffusion along the 16-class fraction axis), `cdf_bce` (KL + λ·BCE over the 15 interior
CDF thresholds), `wasserstein` (KL + λ·W1, exact 1-D EMD = mean_k |CDF_p−CDF_y|), `sinkhorn`
(KL + λ·entropic OT on |i−j|/15), `entropy` (KL + λ·H(p); λ<0 = confidence penalty), `tv`.

* **HPO (val chr6 only, seed 42, 60 ep cap / patience 12).** 9f: 27 trials (87.8 min) — baseline
  trial 0.03821; best `entropy λ=0.002` 0.03754 and `wasserstein λ=0.1` 0.03754, `sinkhorn λ=0.1 τ=0.1`
  0.03777, `tv λ=0.1` 0.03793, `entropy λ=0.01` 0.03800, `cdf_bce λ=0.005` 0.03809; label smoothing
  hurt monotonically (uniform ε 0.01→0.03919, 0.1→0.06356; ordinal 0.03856–0.03967); large λ hurt
  (cdf_bce 0.01→0.04085, w1 2.0→0.04188). 10f: 16 trials (81.8 min) — baseline 0.03936; best
  `label_ordinal ε=0.03` 0.03808, `cdf_bce 0.01` 0.03862, `entropy 0.002` 0.03864, `w1 0.2` 0.03899.
  Only `entropy λ≈0.002` improved consistently on both feature sets; gains are ≤ 0.0007 (1–2%).
* **Finals (3 seeds, 200 ep / patience 30, cap non-binding; raw arm + EMA 0.9999 arm).**

  | config | nf | arm | val KL | test KL | paired Δ val vs ref | paired Δ test vs ref |
  |---|---|---|---|---|---|---|
  | entropy λ=0.002 | 9f | raw | 0.03908 ± 0.00139 | 0.04072 ± 0.00264 | −0.00024 ± 0.00038 (2/3) | −0.00024 ± 0.00116 (2/3) |
  | entropy λ=0.002 | 9f | ema0.9999 | 0.03742 ± 0.00122 | 0.03561 ± 0.00009 | +0.00002 ± 0.00084 (1/3) | −0.00024 ± 0.00040 (2/3) |
  | wasserstein λ=0.1 | 9f | raw | 0.03931 ± 0.00163 | 0.04137 ± 0.00265 | −0.00001 ± 0.00061 (1/3) | +0.00042 ± 0.00150 (1/3) |
  | wasserstein λ=0.1 | 9f | ema0.9999 | 0.03764 ± 0.00109 | 0.03565 ± 0.00015 | +0.00024 ± 0.00058 (1/3) | −0.00020 ± 0.00042 (2/3) |
  | entropy λ=0.002 | 10f | raw | 0.03931 ± 0.00114 | 0.04209 ± 0.00252 | +0.00044 ± 0.00101 (1/3) | +0.00135 ± 0.00128 (1/3) |
  | entropy λ=0.002 | 10f | ema0.9999 | 0.03685 ± 0.00017 | 0.03532 ± 0.00065 | −0.00013 ± 0.00027 (2/3) | −0.00004 ± 0.00047 (2/3) |
  | label_ordinal ε=0.03 | 10f | raw | 0.03915 ± 0.00108 | 0.04186 ± 0.00239 | +0.00028 ± 0.00197 (2/3) | +0.00112 ± 0.00159 (1/3) |
  | label_ordinal ε=0.03 | 10f | ema0.9999 | 0.03685 ± 0.00025 | 0.03573 ± 0.00160 | −0.00013 ± 0.00049 (1/3) | +0.00037 ± 0.00102 (2/3) |

  (reference: raw baseline for the raw arm, EMA baseline for the ema arm — same nf/seed.)
  **Verdict: no material gain.** The single-seed HPO gains do not replicate on 3 seeds (raw arm
  ≈ baseline within ±0.0005; 10f raw slightly worse); EMA + loss ≈ EMA alone (test −0.0002 on 9f,
  −0.00004 on 10f). Nothing beats EMA / stack / teacher. No NaNs or divergence in any trial/final.
* Determinism: same seed + config → identical val trajectories (smoke T2; two identical Optuna
  trials t01/t04 of Option 8A also produced the identical val 0.04406).

## Option 8A — Hi-C as topology: Hi-C-guided graph smoothing on Soffritto

Full report: `runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md`. The raw per-bin Hi-C column (`HiC` =
hic_eig100) is used as *structure* only (masked bins — raw 0.0, 1,109 on H1 — are isolated;
edges never cross chromosomes):

* `hidden` mode: on the BiLSTM output features h_i (2·64 = 128),
  `h'_i = h_i + g · Σ_j α_ij (W h_j + b)`, `α_ij ∝ [|i−j| ≤ K] valid_i valid_j sim(eig_i, eig_j)`
  row-normalised; `sim` ∈ {gauss, laplace, cosine3 (multi-scale local Hi-C embedding)}; `W` (128×128)
  identity-init; `graph_layers` ∈ {1,2}; gate g fixed or learnable sigmoid. Train = chunk-32 window
  (truncated at chunk edges, re-normalised), eval = full-chromosome ±K window.
* `input` mode: parameter-free diffusion `X' = X + g(A X − X)` pre-computed on the full chromosome
  (no chunk-boundary mismatch), then the unmodified baseline loop.
* Equivalence: gate = 0 (or K = 0) → exactly `SoffrittoBiLSTM` (same RNG stream, same outputs; the
  baseline ckpt loaded with gate 0 gives val 0.038209 == recorded).
* **HPO (val chr6 only, Optuna TPE 6 parallel workers, 14 trials, 60 ep / patience 12; canonical
  config enqueued first).** All 5 `hidden` configs were worse than the seed-42 baseline 0.03821
  (0.04061–0.04406; e.g. hidden gauss K=8 τ=0.5 g=0.5 L=1 → 0.04061, laplace K=16 → 0.04104).
  `input` mode best (and overall best): cosine3 K=8 τ=0.807 g=0.137 → **0.03878** (+0.00057 vs
  baseline, i.e. still no gain); larger gates/K worse (0.0395–0.0441).
* **Finals (best config `input cosine3 K=8 τ=0.8074 g=0.1366`, 3 seeds, 200 ep / patience 30).**

  | nf | arm | val KL | test KL | paired Δ val vs ref | paired Δ test vs ref |
  |---|---|---|---|---|---|
  | 9f (topology only, no scalar Hi-C) | raw | 0.03998 ± 0.00114 | 0.04087 ± 0.00113 | +0.00066 ± 0.00083 (1/3) | −0.00008 ± 0.00120 (2/3) |
  | 9f | ema0.9999 | 0.03801 ± 0.00061 | 0.03643 ± 0.00055 | +0.00061 ± 0.00033 (0/3) | +0.00058 ± 0.00057 (0/3) |
  | 10f (+ Hi-C scalar) | raw | 0.03970 ± 0.00060 | 0.04105 ± 0.00276 | +0.00083 ± 0.00038 (0/3) | +0.00032 ± 0.00105 (2/3) |
  | 10f (+ Hi-C scalar) | ema0.9999 | 0.03760 ± 0.00025 | 0.03560 ± 0.00055 | +0.00062 ± 0.00041 (0/3) | +0.00024 ± 0.00025 (0/3) |

  **Verdict: Hi-C topology does not help Soffritto** — the best HPO config is ≈ baseline (slightly
  worse on val); hidden-state smoothing is consistently worse (val-only HPO, seed 42);
  topology + scalar (10f) is not better than scalar only; nothing beats EMA / stack / teacher.
  Option 8B (GAT attention edge bias) is in `repo/GAT/hic_gat/README.md`.

## Option 3 — xLSTM (mLSTM) full-chromosome backbone

Code: `xlstm_hic.py`; trainer `train_fullchrom_seq.py --arch xlstm`; HPO `tune_opt34.py --arch xlstm`;
report **`runs/archzoo/OPT3_XLSTM_REPORT.md`**; runs `runs/archzoo/az_xlstm_*`; HPO `_opt34_hpo/xlstm_9f*`.
Pure PyTorch (CPU/MPS), no dependency on the CUDA-only `xlstm` package kernels.

**Faithful design** (equations/code: Beck et al. 2024, arXiv:2405.04517; official `NX-AI/xlstm` repo files
`xlstm/xlstm_block_stack.py`, `xlstm/blocks/xlstm_block.py`, `xlstm/blocks/mlstm/{layer,cell,backends}.py`,
`xlstm/components/{conv,feedforward,init,linear_headwise,ln}.py`):
- `mLSTMLayer`: `proj_up: d -> 2*inner` (`inner = round(2.0*d)`), split `(x_mlstm, z)`; causal depthwise
  conv1d (kernel 4, SiLU) on `x_mlstm`; headwise block-diagonal q/k/v (`qkv_proj_blocksize=4`); stabilised
  mLSTM cell (`i~ = exp(w_i[q,k,v]+b_i)`, `f~ = sigmoid(w_f[q,k,v]+b_f)` with zero weights and linspace 3..6
  bias, matrix memory `C_t = f_t C_{t-1} + i_t k_t v_t^T`, normaliser `n_t`,
  `h_t = C_t q_t / max(|n_t^T q_t|, exp(-m_t))`, `m_t = max(log f_t + m_{t-1}, log i_t)`), `num_heads` heads,
  MultiHeadLayerNorm (group norm over heads, residual weight `1+w`), learnable skip `h_tilde + skip*conv_act`,
  `* SiLU(z)`, `proj_down`.
- `xLSTMBlock`: `x = x + mLSTM(LN(x))`; `x = x + GatedFFN(LN(x))` (GELU gate, `ffn_factor` ∈ {0, 1.3, 2.0}).
- Official init (small_init proj_up/qkv, wang_init proj_down/FFN with num_blocks, zero (residual) LayerNorm
  weights, zero forget weights + linspace 3..6 bias, N(0,0.1) input-gate bias, ones skip), `bias=False`
  blocks, `Linear(nf -> d)` input embedding, `Linear(d -> 16)` head + LogSoftmax.
- Recurrence = official chunkwise-parallel form (`chunkwise_simple`, one parallel chunk per carried chunk):
  all positions of a chunk in parallel (S×S gate-decay matrix); state `(C, n, m)` per layer/stream + 3-bin
  causal-conv state carried across consecutive chunks of the same chromosome, reset at chromosome start,
  detached between chunks in training (truncated BPTT; one AdamW step per chunk), carried in eval
  (full-chromosome forward, same chunking).  `chunk_len ∈ {64,128,256}` is a hyperparameter.
- `bidirectional=True`: a second mLSTM stream reads every chunk in reverse order (chunk-local bidirectional
  mLSTM = the mLSTM analogue of the Soffritto `nn.LSTM(bidirectional=True)` chunk protocol); states carried
  per stream; outputs concatenated before the head.  Bidi models must be evaluated with the training chunk_len.
- Verified: chunkwise kernel == official sequential recurrent step (float64 max abs diff 6e-13); our layer ==
  literal copy of the official `mLSTMLayer.forward` (1.8e-7); chunk 64 vs 32 eval diff 1e-6; reload Δ 0.0.

**HPO (val chr6 only; test chr9 never built)** — `_opt34_hpo/xlstm_9f`: Optuna TPE (multivariate, n_startup 10),
20 trials (14 complete, **6 diverged** → NaN loss, recorded as PRUNED; all 6 had lr ≥ 1.4e-3, while 2 of the 8 trials
with lr ≥ 1.4e-3 completed — the trainer's `TrainingDiverged` guard), 4 parallel CPU workers (1 thread each), trial cap 40 epochs / patience 12:
`d_model {64,96,128}`, `num_blocks {2,3,4,6}`, `num_heads {2,4}`, `ffn_factor {0,1.3,2}`, `dropout {0,0.1}`,
`chunk_len {64,128,256}`, lr logU[2e-4,6e-3], wd logU[1e-4,1e-1]`.  Best trial val chr6 **0.04663** @ep28
(`d96, L2, h4, ffn2, dr0.1, ck128, lr 2.25e-4, wd 5.2e-4`).  Confirm study `xlstm_9f_confirm` (4 fixed
configs, 100 epochs / patience 30, CPU, val-only): top HPO config 0.04663 @28 (bit-identical to the HPO trial),
**HPO best + bidirectional 0.04140 @18** (best), d64 L4 ffn1.3 ck256 0.04666 @62, d64 L2 ffn2 0.04732 @28
→ chosen final config = HPO best + bidirectional mLSTM (481,392 params).

**Finals** (seeds 42/43/44, cap 120 epochs / patience 30, CPU 1 thread, 4 concurrent processes; test chr9 once
with the best-val checkpoint; best epochs 18/18/18 (9f) and 26/18/35 (10f) → cap non-binding; 7.7–9.1 s/epoch,
392–520 s per run; peak RSS 496–514 MB/process; no MPS memory):

| nf | val chr6 KL | test chr9 KL | paired Δ val vs raw Soffritto (same nf) | paired Δ test vs raw Soffritto | Δ val vs teacher | Δ test vs teacher |
|---|---|---|---|---|---|---|
| 9f | 0.04189 ± 0.00061 | 0.04212 ± 0.00109 | +0.00257 ± 0.00054 (0/3) | +0.00117 ± 0.00310 (1/3) | +0.00502 | +0.00329 |
| 10f | 0.04274 ± 0.00124 | 0.04383 ± 0.00351 | +0.00387 ± 0.00150 (0/3) | +0.00310 ± 0.00492 (1/3) | +0.00587 | +0.00500 |

**Verdict: xLSTM (mLSTM) does not beat raw Soffritto** (val and test worse for 9f and 10f in every seed),
nor EMA0.9999 / stack / frozen teacher; the bidirectional variant is much stronger than unidirectional mLSTM
(0.0414 vs 0.0466 val, val-only) but still behind the BiLSTM baseline. 10f (with `HiC`) is worse than 9f.

## Option 4 — TimeMixer full-chromosome multi-scale backbone

Code: `timemixer_hic.py`; trainer `train_fullchrom_seq.py --arch timemixer`; HPO `tune_opt34.py --arch timemixer`;
report **`runs/archzoo/OPT4_TIMEMIXER_REPORT.md`**; runs `runs/archzoo/az_timemixer_*`; HPO `_opt34_hpo/timemixer_9f*`.

**Faithful design** (`kwuking/TimeMixer` `models/TimeMixer.py`, ICLR 2024, `channel_independence=0` path):
- multi-scale inputs: repeated average pooling (kernel = stride = `downsample_window` = 2); per-scale linear
  embedding `Linear(C -> d_model)`;
- `e_layers` `PastDecomposableMixing` blocks: moving-average decomposition (replicate boundary padding, odd
  `moving_avg` kernel) into seasonal = x − trend and trend; cross-layer MLP (`d -> d_ff -> d`, GELU) on both;
  bottom-up **season** mixing (`MultiScaleSeasonMixing`: `Linear(L_i -> L_{i+1}) -> GELU -> Linear`, added to the
  next coarser scale) and top-down **trend** mixing (`MultiScaleTrendMixing`: `Linear(L_{i+1} -> L_i) -> GELU ->
  Linear`, added to the next finer scale); `out_i = mixed_season_i + mixed_trend_i` (official ci=0 path).
  `residual=True` adds the official ci=1 residual `ori + out_cross_layer(out)` (needed in practice: all top HPO
  configs have `residual=True`); `layer_norm=True` enables the official block's otherwise-unused input LayerNorm.
  Modules the official ci=0 forward never uses (LayerNorm, `out_cross_layer`) are only created when enabled so
  every parameter receives a gradient.
- per-bin output: `head_mode="sum"` (official multi-predictor-mixing analogue: one head per scale,
  nearest-upsampled and summed, then LogSoftmax) or `"finest"` (head on the scale-0 representation).
- variable-length chromosomes: the time-mixing linears have fixed S-dependent shapes, so the model runs on
  `seg_len`-bin segments (official TimeMixer is a fixed-seq_len forecaster).  Evaluation covers every bin
  exactly once: non-overlapping tiles of `seg_len`, last tile right-aligned to the chromosome end, only
  uncovered bins kept (L < seg_len: zero-pad + first L bins).  Training: `round(L/seg_len)` random crops per
  chromosome per epoch → shuffled batches of `batch_size=8` segments; short chromosomes zero-padded and masked
  out of the loss (masked mean per-row KL).  Verified: PDM block == literal copy of the official ci=0
  `PastDecomposableMixing` (max abs diff 0.0); tiling coverage exact.
- selected final config (`d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`): d_model 64, 4 PDM layers, 3 scales,
  moving_avg 7, seg_len 512, d_ff 4×d, residual, head `finest`, dropout 0.1, lr 1.80e-3, wd 0.094 → 3.22M params
  (dominated by the time-axis mixing linears: `Linear(512->256)`, `Linear(256->512)`, `Linear(512->512)` etc.).

**HPO (val chr6 only; test chr9 never built)** — `_opt34_hpo/timemixer_9f`: 18 completed Optuna TPE trials
(stopped at 18 complete / 3 in flight to bound wall time; 2–4 parallel MPS workers), trial cap 120 epochs /
patience 30: `d_model {32,64,96,128}`, `e_layers {1..4}`, `n_scales {2,3,4}`, `moving_avg {7,15,25,51}`,
`seg_len {256,512}`, `d_ff_factor {1,2,4}`, `head_mode {sum,finest}`, `residual {F,T}`, `dropout {0,0.1}`,
lr logU[3e-4,6e-3], wd logU[1e-4,1e-1].  Best trial **0.04003** @ep115 (d64 e4 sc2 ma7 S512 ff4 res1 finest dr0.1).
Confirm study `timemixer_9f_confirm` (300 epochs / patience 60, val-only, 3 MPS workers): d64 e4 **sc3** ma7 S512
ff4 res1 finest dr0.1 **0.03762 @278** (best), sc2 variant 0.03814 @263, S256 ff1 dr0 0.03897 @157, res0/sum
0.04198 @95 → chosen final config = `d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1` (lr 1.80e-3, wd 0.0939).

**Finals** (seeds 42/43/44, cap 600 epochs / patience 60, MPS, 3 concurrent processes; test chr9 once with the
best-val checkpoint; best epochs 313/206/196 (9f) and 186/191/192 (10f), runs 246–373 epochs → cap non-binding;
1.3–2.0 s/epoch while 3 runs share MPS, 382–630 s per run; peak RSS 894–975 MB/process, MPS driver 443 MB/process
(≈1.3 GB across the 3 concurrent MPS processes), reload Δ 0.0):

| nf | val chr6 KL | test chr9 KL | paired Δ val vs raw Soffritto (same nf) | paired Δ test vs raw Soffritto | Δ val vs teacher | Δ test vs teacher |
|---|---|---|---|---|---|---|
| 9f | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | −0.00165 ± 0.00015 (3/3) | −0.00248 ± 0.00157 (3/3) | +0.00079 | −0.00035 |
| 10f | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | −0.00153 ± 0.00046 (3/3) | −0.00244 ± 0.00182 (3/3) | +0.00047 | −0.00054 |

vs EMA0.9999: val +0.00027 ± 0.00047 (1/3, 9f) / +0.00036 ± 0.00040 (1/3, 10f), test +0.00263 ± 0.00102 (0/3) /
+0.00293 ± 0.00081 (0/3); vs stack (9f conv / 10f mlp): worse on val (0/3), test mixed (1/3 better on 9f, 0/3 on 10f).

**Verdict: TimeMixer beats raw Soffritto (both nf, all seeds, val and test) and is statistically on par with the
frozen teacher on test (slightly better on test, slightly worse on val), but it does not beat Soffritto+EMA0.9999
or the Option 1 stack residual corrector.** `HiC` as 10th input gives a small non-significant gain vs 9f
(val −0.00032, test −0.00019; paired per seed: 10f better in 2/3 seeds).

## Option 3/4 — benchmark, memory & concurrency (`bench_opt34.py`, `_bench/BENCH_OPT34.md`)

Apple M3, 8 CPU cores (4P+4E), 16 GB unified memory.  Per-step timing = forward + KL loss + backward + grad-clip;
"epoch" = 47,224 training bins; CPU = `torch.set_num_threads(1)` per process (multi-process concurrency);
duration of the real runs matches these estimates.

| workload | device / concurrency | ms/step | aggregate bins/s | epoch equiv. | peak RSS (per proc / sum) | MPS driver |
|---|---|---|---|---|---|---|
| xLSTM d128 L4 ck128 | CPU 1 proc | 20.9 | 6,123 | 7.7 s | 328 MB | – |
| xLSTM d128 L4 ck128 | **CPU 4 procs** | 26.1 | **19,647** (3.2×) | **2.4 s** | 342 / 1,344 MB | – |
| xLSTM d128 L4 ck128 | MPS 1 proc | 35.0 | 3,654 | 12.9 s | 486 MB | 52 MB |
| xLSTM d128 L4 ck128 | MPS 2 procs | 36.7 | 6,990 | 6.8 s | 491 / 975 MB | 52 MB |
| xLSTM d64 L2 ck64 | CPU 4 procs | 6.3 | 40,777 | 1.2 s | 280 / 1,120 MB | – |
| xLSTM d128 L4 ck128 bidi | CPU 4 procs | 52.6 | 9,736 | 4.9 s | 404 / 1,537 MB | – |
| xLSTM d256 L6 ck256 (4.0M params) | CPU 4 procs | 131.3 | 7,799 | 6.1 s | 578 / 2,198 MB | – |
| xLSTM d256 L6 ck256 | MPS 2 procs | 57.0 | 9,003 | 5.3 s | 497 / 987 MB | 204 MB |
| TimeMixer d64 e2 sc3 S512 | MPS 1 proc | 16.6 | 246,472 | 0.19 s | 412 MB | 131 MB |
| TimeMixer d64 e2 sc3 S512 | **MPS 3 procs** | 27.5 | **446,574** (1.8×) | **0.11 s** | 417 / 1,245 MB | 131 MB |
| TimeMixer d64 e2 sc3 S512 | CPU 8 procs | 130.3 | 252,150 | 0.19 s | 452 / 3,502 MB | – |
| TimeMixer d96 e3 sc4 S512 | MPS 3 procs | 37.6 | 327,999 | 0.14 s | 461 / 1,370 MB | 228 MB |
| TimeMixer d128 e4 sc4 S1024 ff4 | MPS 1 / 3 procs | 184 / 509 | 44,506 / 48,328 | 1.06 / 0.98 s | 499 / 1,381 MB | 1,269 MB |
| TimeMixer d128 e4 sc4 S1024 ff4 | CPU 8 procs | 4,421 | 14,823 | 3.2 s | 1,395 / **10,704 MB** | – |

**Concurrency / memory decisions.**  xLSTM is compute-bound per token (dense MLP + mLSTM matmuls): one process
saturates one CPU core and MPS is 3–4× slower than a CPU process for small widths, so xLSTM HPO/finals run
**4 concurrent single-thread CPU processes** (3.2× aggregate; 6–8 processes oversubscribe the 4P+4E cores and
are slower: 2.5× / 1.5×).  TimeMixer is fastest on MPS and scales to **3 concurrent MPS processes** (1.8×);
8 CPU processes reach the same aggregate but need 3.5 GB+ RSS.  HPO of both options ran concurrently
(4 xLSTM CPU procs + 2–4 TimeMixer MPS procs), each study slowed ~20–30%.  Peak memory of any measured group:
xLSTM 4 × 0.6 GB = 2.2 GB RSS (largest d256/L6 model, MPS driver 204 MB); TimeMixer 3 × 0.5 GB + 0.2–1.3 GB
MPS driver; the deliberately oversized TimeMixer d128/e4/S1024/ff4 config reached 10.7 GB RSS sum with 8 CPU procs
(no OOM; within 16 GB) yet only 14.8k bins/s — 30× slower per epoch than the chosen config on 3 MPS procs).  The workload is compute-bound at this scale
(model state is tiny: 0.1–3.2M params), so memory is not the limiter: the maximum safe utilisation that buys
throughput is achieved by process concurrency (≤ 3.5 GB for TimeMixer MPS×3, ≤ 1.5 GB for xLSTM CPU×4), and
larger models (which would use more RAM) were slower per epoch without being more accurate in HPO.
`caffeinate -dimsu` wrapped every long run.

## Option 3/4 — invariants (`smoke_opt34.py`, 26/26 PASS; `_smoke/opt34/smoke_opt34_invariants.json`)

X1 chunkwise mLSTM == official sequential recurrent step (float64: chunk1 4.6e-14, chunk2 6.5e-13; with state
carried) · X1b extreme negative input gates → finite · X2 our `mLSTMLayer` == literal official code copy
(1.8e-7) · X3 chunk_len 64 vs 32 eval consistent (9.5e-7) · X4 two `forward_chunk` calls with carried state ==
full forward (9.5e-7) · X5 determinism (0.0) · X5b per-chromosome calls independent · X6 all 39 params get
finite grads · X7 checkpoint reload Δ = 0.0 · X8 forward signatures take only `(x, state)` — no target ·
X9 10f = 9f + train-z-scored `HiC` (first 9 cols identical 0.0; HiC col max diff 5.9e-8) · X9b 10th channel used
by the 10f model · X10 param counts (xLSTM d64 L2 94,048; d128 L4 696,752 vs Soffritto BiLSTM(64,4) 338,448) ·
T1 log-prob outputs sum to 1, deterministic · T2 PDM block == literal official `PastDecomposableMixing` (0.0) ·
T3 scale lengths · T4 tiling predicts every chr6 bin exactly once (0.0 vs manual) · T5 short chromosome
(L < seg_len) zero-pad path · T5b masked training epoch on a 687-bin chromosome (loss rows = 687) ·
T6 all 48 params get grads (head_mode sum) · T6b reload Δ = 0.0 · T6c/T6d head_mode sum and residual/dropout/
layer_norm flags · T7 param counts (TimeMixer d64 e2 sc3 S512 1.52M; d128 e3 sc4 2.54M).
Also: deterministic reproduce — the final seed-42 runs retrace the val-only confirm trials exactly: xLSTM bidi
final s42 best 0.04140 @18 == confirm f01; TimeMixer final s42 has best_val 0.03762 at epoch 278 == confirm
f02 (confirm was capped at 300 epochs; the final run continued and improved to 0.03658 @313).

## Invariants (`smoke_stack.py`, all PASS; `runs/archzoo/_smoke/smoke_stack_invariants.json`)

I1 zero-init head → δ = 0 exactly (all model types) · I2 target perturbation → forward
unchanged (0.0) · I3 every bin predicted exactly once · I4 segment == full-chromosome
outputs for conv/mlp (0.0) · I5 state_dict reload → identical (0.0) · I6 10f = 9f + `HiC`
column (in_ch 25 vs 26) · I7 same seed → identical val trajectory (0.0), different seed
differs · I8 gradients reach head at step 1 and all parameters at step 2 (zero-init head) ·
I9 frozen teacher val chr6 0.03687 / test chr9 0.03883 reproduced · I10 mean per-row KL ==
`F.kl_div(...,'batchmean')` (0.0).

## Reproduce

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"; export PYTHONPATH=repo
PY=/opt/anaconda3/envs/sago/bin/python
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/smoke_stack.py
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/bench_stack.py
# Option 1 HPO (val chr6 only, ~20 min each)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/tune_stack.py --n_features 9  --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/tune_stack.py --n_features 10 --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42
# Option 1 finals (3 seeds x 2 feature sets + ablations) + records
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/record_hpo.py
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/run_stack_finals.py
# Option 2.2 EMA/SWA: val-only tuning (seed 42) then 3-seed finals
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 42 --val_only --run_id az_ema_tune_9f_s42 --device mps
sh runs/archzoo/_ema_tune/run_ema_finals_9f.sh   # seeds 42/43/44, fixed_ema 0.9999, fixed_swa 5
sh runs/archzoo/_ema_tune/run_ema_finals_10f.sh  # optional 10f
# Option 2.3 5-fold CV + ensemble (~90 min)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps
# Option 2.1 offline ensembling (seconds) + aggregate tables
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/ensemble_offline.py
$PY repo/transofritto/archzoo_hic/summarize_archzoo.py
# Option 7 + Option 8A invariants (losses / graph / trainer; 29 checks, ~4 min)
caffeinate -dimsu $PY repo/transofritto/archzoo_hic/smoke_opt7_opt8.py
# Option 7 HPO (val chr6 only; 6 concurrent processes; 9f 27 trials ~88 min, 10f 16 trials ~82 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt7.py --nf 9  --concurrency 6
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt7.py --nf 10 --concurrency 6
# Option 7 finals (3 seeds, 200 ep / patience 30, raw + EMA 0.9999 arms)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt7_finals_9f_jobs.json --concurrency 6
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt7_finals_10f_jobs.json --concurrency 6
# Option 8A HPO (Optuna TPE, val chr6 only; batches of 6 parallel workers on one study) + finals
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_ext_finals.py --jobs runs/archzoo/_opt78_hpo/opt8a_finals_jobs.json --concurrency 6
$PY repo/transofritto/archzoo_hic/summarize_opt78.py
# Option 8B (GAT Hi-C edge bias): val-only grid then 3-seed finals at 200 ep / patience 30
caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py hpo --concurrency 6 --epochs 100 --patience 20
caffeinate -dimsu $PY -u repo/GAT/hic_gat/run_gat_edge.py finals --concurrency 6 --epochs 200 --patience 30
# ---- Options 3 & 4 (xLSTM / TimeMixer) ----
# benchmark (MPS vs CPU x process concurrency; ~8 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/bench_opt34.py --steps 8 --warmup 3
# invariants / faithfulness (26 checks, ~1 min)
$PY repo/transofritto/archzoo_hic/smoke_opt34.py
# Option 3 HPO: Optuna TPE on val chr6 only (test never built); 4 CPU workers x 5 trials, 40 ep / patience 12 (~35 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt34.py --arch xlstm --study xlstm_9f --nf 9 --workers 4 --trials_per_worker 5 --epochs 40 --patience 12 --seed 42 --device cpu --cpu_threads 1
# Option 3 confirm: top HPO configs + its bidirectional variant at 100 ep / patience 30 (~15 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt34.py --arch xlstm --study xlstm_9f_confirm --nf 9 --workers 4 --epochs 100 --patience 30 --seed 42 --device cpu --cpu_threads 1 --fixed_configs runs/archzoo/_opt34_hpo/xlstm_9f/confirm_configs.json
# Option 3 finals: chosen config (HPO best + bidirectional), 9f/10f x seeds 42/43/44, cap 120 ep / patience 30, 4 CPU procs
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt34_finals/jobs_xlstm.json --concurrency 4
# Option 4 HPO: 2-4 MPS workers, 120 ep / patience 30, 18-20 trials (~40 min, stopped at 18 complete)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt34.py --arch timemixer --study timemixer_9f --nf 9 --workers 2 --trials_per_worker 10 --epochs 120 --patience 30 --seed 42 --device mps
# Option 4 confirm: top-4 configs at 300 ep / patience 60 on MPS (~8 min)
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt34.py --arch timemixer --study timemixer_9f_confirm --nf 9 --workers 3 --epochs 300 --patience 60 --seed 42 --device mps --fixed_configs runs/archzoo/_opt34_hpo/timemixer_9f/confirm_configs.json
# Option 4 finals: chosen config, 9f/10f x seeds 42/43/44, cap 600 ep / patience 60, 3 MPS procs
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt34_finals/jobs_timemixer.json --concurrency 3
# HPO records + reports/tables
$PY repo/transofritto/archzoo_hic/record_opt34_hpo.py
$PY repo/transofritto/archzoo_hic/summarize_opt34.py && $PY repo/transofritto/archzoo_hic/summarize_archzoo.py
```

**Concurrency note (measured on the M3, 16 GB):** a single `train_soffritto_ext.py` process is
CPU-dispatch bound (~20.5 ms/chunk); 6 concurrent processes run at ~the same per-process speed
(≈6× aggregate throughput, ~0.7–1.2 GB RSS each), 8 concurrent is slower per process (33 ms/chunk,
no aggregate gain). GAT processes on MPS collide with Soffritto processes (Soffritto epoch 36 s →
85–95 s), so GAT runs were executed separately from Soffritto HPO/finals.

## Bugs found and fixed in the new code (during development; no changes to `hic_hybrid` / `multiarch_hic`)

1. Multi-layer `conv` residual: kernel `2k+1` per layer gives receptive field `layers*k` but the segment
   halo was `k` → segment vs full-chromosome outputs differed (up to 0.17). Fixed: per-layer radius
   `k // layers`, total halo `layers*r` (`smoke_stack.py` I4 now exactly 0.0).
2. `SegmentIndex.batch`: tail segments shorter than `T` are now zero-padded (broadcast error before).
3. `features_only` ablation: input has no teacher channels → target-slice and teacher-logp handling fixed
   (its `train.log` keeps the failed first attempt; metrics are from the successful re-run).
4. Optuna 4.3: `MedianPruner(interval_steps=...)` (not `interval`) and no per-trial dynamic categorical
   choices → one shared `context` list.
5. EMA trainer: load the arm's best state into the eval model before `save_checkpoint` (fixed before any
   final run).

6. Options 3/4 (`xlstm_hic.py`): `GatedFeedForward.reset_parameters` referenced a non-existent `cfg_d`
   attribute (init-time `AttributeError`) — fixed to store `d_model`; `CausalConv1d` pad==0 branch cleaned.
7. Option 4 (`timemixer_hic.py`): the PDM block originally always created `layer_norm` and `out_cross_layer`,
   which the official ci=0 forward never uses → those parameters never received gradients (found by
   `smoke_opt34.py` T6: 36/56 params with grad). Fixed: create them only when `layer_norm=True` / `residual=True`;
   default `head_mode` changed to `"sum"` (all scales used) and T6 now uses `head_mode="sum"` (48/48 params).
   With `head_mode="finest"` the last block's seasonal down-mixing branch feeds only the dropped coarse scales
   (no gradient) — harmless, documented.
8. Options 3/4 trainer: `--val_only` now builds `test_chroms=[]` (the test split dict stays empty and is
   asserted empty) instead of building chr9 and discarding it.
9. `summarize_opt34.py`: stack baseline metrics have no `arms` key (`final.*` directly) → KeyError fixed;
   fixed-config confirmation studies lack Optuna `states`/`best` → backfilled `hpo_setup.json` / `best` / `top5`
   with epoch, cap binding and params.
10. `bench_opt34.py`: `PROJECT_DIR`/`REPO_DIR` were off by one `..` (outputs were written to `<project>/runs/`
    instead of `transofritto/runs/`) — fixed to import `paths.py`; bench files moved to the right place.
11. `tune_opt34.py` fixed-config mode did not write `hpo_setup.json` / `best` in `trials_summary.json` → added.

## Caveats

* The stack residual corrector reads a **frozen** teacher; its gains are corrections on
  top of that teacher and it inherits the teacher's dependence on the 9 teacher columns.
* HPO best trials are optimistic val estimates (max over 45 trials); final 3-seed runs use
  fresh initialisations (the teacher forward in `build_stack_data` advances the torch RNG
  before model construction, so a final seed-42 run is not the same initialisation as the
  HPO trial-42 run; final runs are deterministic given the seed — re-running seed 42
  reproduces val 0.03603 / test 0.03763 exactly).
* EMA decay / SWA window were chosen on a single val-only seed-42 run (no test split).
* Single seed for the 5-fold CV (5 fold models); fold models each see 16 of 20 training
  chroms (less data than the full-data baseline).
* `prob_avg` vs `logp_avg` differ by ≤ ~0.0005 in most ensembles; the reported primary
  test numbers use the val-selected protocol (`logp_avg`), `prob_avg` is shown alongside.
* H1 only; `HiC` = `hic_eig100`; local Apple M3 MPS (no CUDA), 16 GB unified memory.
* Options 3/4: HPO was run on 9f only (one search per architecture, val chr6 only); the chosen config was
  re-used unchanged for 10f (only the input embedding width changes).  Confirmation studies re-ran the top
  configs at a longer epoch budget (val chr6 only) before choosing the final config.
* xLSTM: 6 of 20 HPO trials diverged (NaN loss; lr ≥ ~1.4e-3 or large high-lr models) — a genuine stability
  limit of the exponential-gated mLSTM under constant-LR AdamW; these trials are recorded as failed/pruned.
  The bidirectional stream was not part of the Optuna space; it was tested as one confirm config on the best
  HPO config and won clearly (0.04140 vs 0.04663 val), so the final runs use it.  Best epochs are early
  (18–35 of a 120 cap) → xLSTM overfits quickly at this data size; the best-val checkpoint is used.
* TimeMixer: time-mixing linears have fixed lengths, so the full chromosome is covered by non-overlapping
  `seg_len` (512) tiles (last tile right-aligned, no padding for L ≥ seg_len); there is no state carried
  across tiles (official TimeMixer has none).  `residual=True` (the official `channel_independence=1`
  residual path) and the `head_mode` / `layer_norm` flags are documented deviations from the plain ci=0
  forward; the HPO selected `residual=True`, `head_mode="finest"`.
* TimeMixer HPO was stopped after 18 completed Optuna trials (21 created; 3 in-flight trials killed to bound
  wall time); the confirm study (4 configs × 300 epochs, val-only) selected the final config by val chr6.
* TimeMixer confirm (val-only, seed 42, cap 300 epochs) stopped at its best 0.03762 @278; the final s42 run
  (cap 600) follows the same deterministic trajectory (best_val 0.03762 at epoch 278) and improves further to
  0.03658 @313.  So the chosen config benefits from the longer final budget; confirm values are a lower bound.
* TimeMixer d64/e4/S512 (chosen) has 3.22M params, dominated by the time-axis mixing linears; it is still
  ~0.4 s/epoch on MPS (single process) — the long 600-epoch cap is affordable.
* Test chr9 is a single chromosome (2,204 bins); per-seed test variance is visible (e.g. TimeMixer 9f s42
  val 0.03658 / test 0.03947).
