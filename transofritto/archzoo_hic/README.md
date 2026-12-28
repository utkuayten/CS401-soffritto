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
12. Option 5 `moderntcn_hic.py`: `forward_features` permuted `x.unsqueeze(2)` to `[B, 1, M, L]` instead of
    `[B, M, 1, L]` (stem Conv1d(1, ...) then saw M channels) → fixed to `x.permute(0,2,1).unsqueeze(2)`.
13. Option 5 `moderntcn_hic.py`: the padded-mask path zeroed logits *before* LogSoftmax (masked rows became
    −log 16) → mask is applied after LogSoftmax (masked log-probs exactly 0; smoke M7).
14. Option 5 `tune_opt5.py`: Optuna multivariate TPE rejected the moderntcn search because the categorical
    `num_blocks` choices depended on `n_stages` ("CategoricalDistribution does not support dynamic value
    space") → all categorical spaces are static (`blocks_per_stage` 1/2, `large_size` scalar, stage lists
    derived after sampling); worker0 crash fixed and the study restarted from scratch.
15. Option 6 `ms_data.py`: coarse-block cumsum clipped only the left edge (`a`) so blocks with
    `b = p - k*P < 0` indexed `cs` negatively (IndexError on early windows of short chromosomes) → clip
    both `a` and `b` to `[0, L]` (invalid tokens zero + mask 0).
16. Option 6 `ms_data.py`: `os` was not imported after the cache helpers were added (NameError on first
    cache load) → imported.
17. Option 6 `bench_opt6.py`: worker passed the 32×9 teacher *input* instead of the `[B,17,16]`
    teacher-probability history to the model (`linear(): 32x9 vs 16x64`) → fixed to a `[128,17,16]` history.
18. TimeMixer + EMA add-on: the literal per-optimizer-step EMA 0.9999 (Soffritto value) is mis-scaled for
    TimeMixer's tiled trainer (12 steps/epoch → 10,000-step time constant ≈ 830 epochs): literal-0.9999 9f
    finals gave val 0.13154 and the 10f literal runs were aborted (partial dirs removed).  Step-normalised
    to the data-horizon equivalent `0.9999^(4096/32) = 0.9873 ≈ 0.99`, chosen on a val-only sweep
    (0.98/0.99/0.995); finals at 0.99.
19. `run_opt34_finals.py` / `summarize_opt34.py`: needed EMA-flag pass-through, primary-arm parsing and
    skipping `az_timemixer_ema*` runs in the OPT4 grouping (they are reported in OPT5_BASELINES_REPORT.md).
20. `summarize_opt5.py`: in the TimeMixer+EMA grouped table the raw row used the EMA arm's paired deltas
    (swap) → fixed; `summarize_opt6.py` `print` had mismatched quotes / wrong factor label → fixed.
21. `record_opt56_hpo.py`: ablation study name already contained `_s42` → record id doubled the suffix;
    fixed (`hpo_opt6_ablation_10f_s42`).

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

---

## Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA add-on)

Full report: `transofritto/runs/archzoo/OPT5_BASELINES_REPORT.md` (+ `OPT5_TABLES.md`,
`OPT5_RESULTS.json`); HPO trial tables `runs/archzoo/_opt5_hpo/<study>/TRIALS.md`; bench
`runs/archzoo/_bench/BENCH_OPT5.md`; invariants `runs/archzoo/_smoke/opt5/smoke_opt5_invariants.json`
(23/23 PASS).  Code (all new, `hic_hybrid`/`multiarch_hic` untouched):

| file | purpose |
|---|---|
| `moderntcn_hic.py` | Option 5a ModernTCN (`luodhhh/ModernTCN` structure): per-variate stem, stages of `Block` = `ReparamLargeKernelConv` (large+small kernel depthwise, two-branch conv+BN) → BN → conv-FFN1 (per-variate) → conv-FFN2 (cross-variate) + residual; multi-scale fusing (lat 1x1 → smooth k=3 → transposed-conv upsampling, summed). **Adaptations**: dense stem (`patch_stride=1`, same-padding, kernel `patch_size`) so output stays at bin resolution; per-bin head `Linear(nvars*align_dim -> 16)`; no RevIN (undefined for class probs); no time covariates. Fully convolutional → **whole-chromosome forward per step** (batch 1, no tiling/padding; optional `valid_mask` zero-fills padded log-probs). |
| `tsmixer_hic.py` | Option 5b TSMixer (TSLib `ResBlock` structure): `e_layers` blocks of time-mixing MLP (L→d→L, shared over channels) + feature-mixing MLP (C→d→C, shared over time), residual; `norm` `none` (TSLib) or `layer` (pre-LayerNorm variant); per-bin head `Linear(C→16)`. Fixed tile `seg_len` (256 default; HPO chose 128). |
| `dlinear_hic.py` | Option 5c DLinear-style: replicate-pad moving-average decomposition (exact official `moving_avg`) + `Linear(seg_len→seg_len)` seasonal/trend maps per channel (shared or `individual`) + per-bin head `Linear(C→16)`. Documented deviation: forecast DLinear maps `seq_len→pred_len`; here `L→L` filter banks, `seg_len` = context length. |
| `train_fullchrom_seq.py` | extended trainer: arch dispatch for `moderntcn` (full-chromosome epoch: one step per chromosome, shuffled), `tsmixer`/`dlinear` (TimeMixer segment protocol: random crops of `seg_len` batched, exact non-overlapping tiled evaluation, short chromosomes zero-padded; same coverage kernel as TimeMixer); optional **EMA arm** (`--ema_decay d --ema_warmup_epochs`, `EMAAdamW` shadow; raw + EMA each select on val chr6, test chr9 once per arm at the end; early stop driven by raw). |
| `tune_opt5.py` | Optuna TPE HPO (val chr6 only, `--val_only`, test never built), 3 studies: `opt5_moderntcn_10f` (18 trials, 70 ep/patience 20, 3 MPS workers), `opt5_tsmixer_10f` (16 trials, 120/25, 2 workers), `opt5_dlinear_10f` (16 trials, 250/50, 2 workers). |
| `run_opt34_finals.py` | reused finals launcher (now passes `--ema_decay`, reads the primary arm from `metrics.json`). |
| `bench_opt5.py` | throughput/memory benchmark (MPS x1/x3, CPU x1) → `_bench/BENCH_OPT5.md`. |
| `smoke_opt5.py` | invariants (23 checks: output/norm/determinism, variable-length full-chrom, dense stem, block group structure, multi-scale/no-MS, gradient flow, padded-mask zeroing, reload Δ=0, no-target signature, TSMixer block formula parity, batch independence, full-coverage tiling, short-chrom padding, DLinear decomposition parity vs official `moving_avg`, 10f=9f+HiC, EMA shadow semantics, dispatch). |
| `summarize_opt5.py` | builds `OPT5_BASELINES_REPORT.md`, `OPT5_TABLES.md`, `OPT5_RESULTS.json`; hooked into `summarize_archzoo.py` (`TABLES.md`/`RESULTS.json`). |

**HPO best (val chr6 only, single seed; test never built):**
- ModernTCN 18/18 trials: best **0.04894** @ep50/70 (`dims [26,52]`, `num_blocks [1,1]`, `large_size 15`, `ffn_ratio 4`, `patch_size 16`, `dropout 0`, lr 1.04e-3, wd 3.35e-2). 3-stage and large-kernel configs were worse.
- TSMixer 16/16 trials: best **0.04509** @ep~110/120 (`seg_len 128`, `d_model 256`, `e_layers 4`, `dropout 0.1`, `norm none`, lr 9.36e-4, wd 1.08e-3). Short tile 128 > 256 > 512.
- DLinear 16/16 trials: best **0.08054** @ep238/250 (`seg_len 128`, `moving_avg 51`, `individual false`, lr 5.64e-4, wd 4.5e-5); cap binding → finals at 800 epochs.

**Finals (3 seeds 42/43/44, honest protocol, test chr9 once per run; mean ± sd):**

| model | 9f val / test | 10f val / test | paired Δ 10f−9f val / test | params | epoch s (median) |
|---|---|---|---|---|---|
| ModernTCN | 0.05286 ± 0.00407 / 0.05136 ± 0.00339 | 0.04710 ± 0.00160 / 0.04651 ± 0.00096 | −0.00576±0.00475 (3/3) / −0.00485±0.00247 (3/3) | 348k / 389k | ~1.1–1.3 |
| TSMixer | 0.04536 ± 0.00167 / 0.04635 ± 0.00134 | 0.04244 ± 0.00072 / 0.04440 ± 0.00097 | −0.00292±0.00173 (3/3) / −0.00195±0.00064 (3/3) | 283k / 285k | ~0.3–0.4 |
| DLinear | 0.08027 ± 0.00015 / 0.07848 ± 0.00026 | 0.07967 ± 0.00035 / 0.07731 ± 0.00002 | −0.00060±0.00034 (3/3) / −0.00116±0.00027 (3/3) | 33k | ~0.25 |

All three are far behind raw Soffritto (0.03887/0.04073 10f), EMA (0.03698/0.03536), stack (0.03575/0.03727),
TimeMixer (0.03734/0.03829) and the frozen teacher (0.03687/0.03883); paired Δ vs raw Soffritto
10f: ModernTCN +0.00823/+0.00577, TSMixer +0.00357/+0.00366, DLinear +0.04079/+0.03658 (all 0/3 better).
TSMixer is the best of the three and beats the windowed PatchTST/iTransformer teacher baselines
(0.0585/0.0643, 0.0601/0.0645); ModernTCN sits between. Hi-C as 10th feature helps all three
(3/3 on val and test) — the one place in the zoo where 10f clearly beats 9f (weak backbones);
it does not bring any of them near the Soffritto family.

**TimeMixer + EMA add-on (Option 4b):** TimeMixer's tiled trainer takes only 12 optimizer steps per
epoch, so a literal per-step EMA 0.9999 (= 10,000-step time constant ≈ 830 epochs) never converges —
the literal 0.9999 control (9f, 3 seeds) gives val 0.13154 (0/3 better) and the 10f literal runs were
aborted. The data-normalized equivalent of Soffritto EMA0.9999 is `0.9999^(4096/32) = 0.9873 ≈ 0.99`
(same ~6.8-epoch data horizon; val-only sweep 9f s42: raw 0.03822, ema0.98 0.03774, ema0.99 0.03786,
ema0.995 0.03808; decay 0.99 used for finals). Finals with decay 0.99 (3 seeds): **9f val 0.03727 ± 0.00074 /
test 0.03718 ± 0.00039; 10f val 0.03649 ± 0.00097 / test 0.03665 ± 0.00067**; paired EMA−raw:
9f val −0.00040 (3/3) / test −0.00130 (3/3), 10f val −0.00085 (3/3) / test −0.00164 (3/3).
Raw arms reproduce OPT4 exactly (e.g. 10f s42 0.03791/0.03820). 10f TimeMixer+EMA beats the frozen
teacher on both splits (mean), is ≈ EMA Soffritto 9f on val and 0.0013 worse on test than EMA Soffritto 10f
(val better than EMA Soffritto 10f by 0.00049, 2/3), and beats the stack on test (0.03665 vs 0.03727)
but not on val.

Reproduce:
```bash
PY=/opt/anaconda3/envs/sago/bin/python; cd "/Users/ozgun/ivmeX/Default Project/transofritto"; export PYTHONPATH="$PWD/repo"
$PY repo/transofritto/archzoo_hic/smoke_opt5.py
$PY -u repo/transofritto/archzoo_hic/bench_opt5.py --steps 6
# HPO (val chr6 only): moderntcn 18 trials, tsmixer 16, dlinear 16
$PY -u repo/transofritto/archzoo_hic/tune_opt5.py --arch moderntcn --study opt5_moderntcn_10f --nf 10 --workers 3 --trials_per_worker 6 --epochs 70 --patience 20 --device mps
$PY -u repo/transofritto/archzoo_hic/tune_opt5.py --arch tsmixer --study opt5_tsmixer_10f --nf 10 --workers 2 --trials_per_worker 8 --epochs 120 --patience 25 --device mps
$PY -u repo/transofritto/archzoo_hic/tune_opt5.py --arch dlinear --study opt5_dlinear_10f --nf 10 --workers 2 --trials_per_worker 8 --epochs 250 --patience 50 --device mps
# finals (job lists under runs/archzoo/_opt5_hpo/): moderntcn, tsmixer+dlinear, timemixer EMA
$PY -u repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt5_hpo/finals_moderntcn_jobs.json --concurrency 2
$PY -u repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt5_hpo/finals_tsmixer_dlinear_jobs.json --concurrency 3
$PY -u repo/transofritto/archzoo_hic/run_opt34_finals.py --jobs runs/archzoo/_opt5_hpo/finals_timemixer_ema099_jobs.json --concurrency 3
# records + reports
$PY repo/transofritto/archzoo_hic/record_opt56_hpo.py
$PY repo/transofritto/archzoo_hic/summarize_opt5.py && $PY repo/transofritto/archzoo_hic/summarize_archzoo.py
```

### Option 5 caveats
* HPO val-only single seed (optimistic); ModernTCN/TSMixer HPO caps (70/120 epochs) were binding at the
  best trial, so the finals use longer budgets (350/400 epochs; all finals early-stopped, cap 0/18 binding).
  DLinear cap was binding in HPO (250) → finals at 800 epochs (early stop 249–503).
* ModernTCN/TSMixer/DLinear are *adapted* for per-bin labeling (dense stem + per-bin head; L→L linear
  maps; no RevIN) — documented deviations from the forecasting originals; the comparisons to
  Soffritto/TimeMixer are architecture comparisons, not identity claims.
* MPS is non-deterministic at the ~1e-4 KL level (same config+seed rerun: 0.06022 vs 0.06058).
* ModernTCN batch-1 full-chromosome BatchNorm sees the whole chromosome statistics (no batch of
  chromosomes); padded-batch masking is supported but not used by the trainer.
* DLinear is very weak (linear filter over 128 bins, 33k params) — far below every other model.
* EMA decay for TimeMixer was chosen on a single val-only seed (0.98 scored 1.2e-4 better than 0.99 on
  val); 0.99 is the data-normalized equivalent of Soffritto EMA0.9999 and was pre-registered as the
  rationale before finals. The literal 0.9999 9f runs are kept as a mis-scaled negative control; 10f
  literal runs were aborted (partial dirs removed).
* `run_opt34_finals.py` and `summarize_opt34.py` were tweaked (EMA flag + primary-arm parsing; skip
  `_ema` runs in OPT4 grouping) so Options 3/4 reports are unchanged.

---

## Option 6 — multi-scale windowed transformer + RoPE/ALiBi + teacher-history

Full report: `transofritto/runs/archzoo/OPT6_MULTISCALE_REPORT.md` (+ `OPT6_TABLES.md`,
`OPT6_RESULTS.json`); HPO/ablation trial tables `runs/archzoo/_opt6_hpo/<study>/TRIALS.md`
(study dirs `opt6_ms_10f_teacher` 21 trials, `opt6_ablation_10f_s42` 5 matched val-only
ablation runs); bench `runs/archzoo/_bench/BENCH_OPT6.md`; invariants
`runs/archzoo/_smoke/opt6/smoke_opt6_invariants.json` (15/15 PASS); teacher-history cache
`runs/archzoo/_opt6_cache/thist_*.npz`.  Code (new; `multiarch_hic` imported, not modified):

| file | purpose |
|---|---|
| `ms_data.py` | `MSWindowDataset`: same windows as `multiarch_hic` (seq_len=32, label_len=16, pred_len=1 → val chr6 3,310 / test chr9 2,172, identical target row indices, bit-identical fine/teacher/target tensors — D1). Adds **coarse context**: per target bin p and scale `(pool=P, n_tokens=N)`, N average-pooled feature blocks of the same chromosome ending at p (`X[p-(N-j)P : p-(N-j-1)P]`, train-z-scored features, cumsum-computed); a block is valid only if fully inside the chromosome, else zero token + mask 0 (no cross-chrom borrowing — D2/D3). `teacher_hist` [n,17,16]: frozen teacher prob history of the fine window (last 16 probs + zero pad), precomputed offline in batches with the frozen teacher (= `multiarch_hic.teacher.teacher_prob_history(teacher, x_teacher)` to 0.0e+00 — D4) and cached. |
| `ms_model.py` | `MSWindowTransformer` with two families: **`patch`** (time tokens: fine patches `patch_len`×C→`d_model`, coarse tokens `Linear(C→d_model)` + token-type emb, every token has a bin-offset position; `fusion=concat` joint encoder with masked coarse keys, or `fusion=gate` gated hierarchical encoder: fine encoder + coarse encoder + single-query cross-attention from the target token + sigmoid gate); **`inv`** (multi-scale iTransformer-style: one token per variate from `[fine series ; coarse pooled values ; coarse mask]`, encoder over variate tokens, no time PE). Relative position encoding in encoder self-attention (`RelSelfAttention`/`RelEncoder`): `abs` = learned absolute PE per token index (baseline), `rope` = rotary on q/k with bin-offset positions, `alibi` = learnable-slope ALiBi bias `-softplus(slope_h)*|Δpos|/alibi_scale` (init `2^{-8h/H}`, 10 bins/unit). Teacher-history: same `multiarch_hic.cond.TeacherHistoryConditioner` on the readout with the `[B,17,16]` history; no target ever an input. |
| `train_ms_window.py` | honest trainer (batch 128, AdamW constant lr, grad clip 1.0; loss `KLDiv(batchmean)`; select/early-stop on val chr6 KL; test chr9 once at the end with best-val checkpoint; `--val_only` never builds test). |
| `tune_opt6.py` | Optuna TPE HPO on val chr6 only (21 trials, 3 MPS workers, 70 ep / patience 18; static categorical spaces; search: fine_mode {patch,inv}, pos_enc {abs,rope,alibi}, fusion {concat,gate}, patch_cfg, scales {none, 10x8, 10x8+100x4, 10x8+100x8, 10x16+100x8, 3-scale}, d_model {64,128}, e_layers {2,3}, d_ff_factor {2,4}, dropout {0,0.1}, lr logU[5e-4,5e-3], wd logU[1e-4,1e-1]). |
| `run_opt6_finals.py` | finals launcher (jobs JSON; concurrency). |
| `bench_opt6.py` | throughput/memory benchmark (7 configs, MPS x1/x3) → `_bench/BENCH_OPT6.md`. |
| `smoke_opt6.py` | 15 invariants (see report; D1 windows, D2/D3 coarse, D4 teacher history exact, D5 target-perturb Δ=0, D6 reload Δ=0, D9/D10 RoPE/ALiBi translation invariance, D11 abs PE used, D12 gate all-masked finite, D13 token geometry, D14/D15 plain ignores / teacher+coarse used). |
| `summarize_opt6.py` | report/tables/JSON; hooked into `summarize_archzoo.py`. |

**HPO (val chr6 only, 21/21 trials, 10f teacher_history):** best **0.05832** = `inv`, d128/e2/d_ff 512,
`scales=[]` (no coarse context), dropout 0, lr 2.40e-3, wd 4.2e-4, best epoch 9 of 27 (early stop
patience 18).  Top-5 are all `inv`; best `patch`-family trial 0.06022 (`abs`, concat, d128/e3,
patch 8x8, scales [[10,8]], dropout 0.1, lr 8.89e-4, wd 2.12e-3).  **Matched val-only ablation**
(HPO-best patch config, identical seed/lr/wd, one factor changed): rope no-scales 0.05854, alibi
+scales 0.05855, abs no-scales 0.05956, rope +scales 0.06051, abs +scales 0.06058 → relative PE
helps slightly vs learned absolute PE; **coarse multi-scale context does not help** (no-scales ≥
with-scales for abs, rope and inv).  All models peak at epoch 5–13 and overfit afterwards (best-val
checkpoint used; cap 100 never binding).

**Finals (10f/9f, teacher_history, 3 seeds 42/43/44, 100 ep / patience 20; test chr9 once; mean ± sd):**

| condition | 10f val / test | 9f val / test | paired 10f−9f val / test | params | ep s (median, 4-proc) |
|---|---|---|---|---|---|
| `inv` (iTransformer-style multi-scale, noscale) | 0.05892 ± 0.00087 / 0.06439 ± 0.00089 | 0.06134 ± 0.00123 / 0.06572 ± 0.00036 | −0.00242±0.00069 (3/3) / −0.00133±0.00100 (3/3) | 630k | ~14 |
| `patch` abs + coarse [[10,8]] | 0.06071 ± 0.00074 / 0.06309 ± 0.00015 | — | — | 673k | ~19 |
| `patch` alibi + coarse [[10,8]] | 0.06001 ± 0.00149 / 0.06378 ± 0.00135 | 0.06212 ± 0.00026 / 0.06515 ± 0.00053 | −0.00211±0.00123 (3/3) / −0.00137±0.00181 (2/3) | 672k | ~19 |

Every condition stays in the windowed band: vs existing windowed baselines (multiarch):
`inv` 10f ≈ PatchTST 10f teacher (val Δ +0.00041, test +0.00010) and slightly better than
iTransformer 10f teacher (val −0.00113, test −0.00015); `patch` abs 10f has the best test of the
new models (0.06309; Δ −0.00120 vs PatchTST, 3/3) but worse val (+0.00220); `patch` alibi 10f
val ≈ iTransformer (Δ −0.00004), test −0.00076.  All are far above every full-chromosome model
(Δ vs raw Soffritto 10f +0.021…+0.024; vs EMA +0.022…+0.030; vs stack +0.023…+0.029; vs TimeMixer
+0.022…+0.026; vs teacher +0.022/+0.025).  **Multi-scale + RoPE/ALiBi + teacher-history does not
close the windowed ↔ full-chromosome gap.**  Hi-C (10f vs 9f) helps both `inv` and `patch` alibi
(3/3 val).

Reproduce:
```bash
PY=/opt/anaconda3/envs/sago/bin/python; cd "/Users/ozgun/ivmeX/Default Project/transofritto"; export PYTHONPATH="$PWD/repo"
$PY repo/transofritto/archzoo_hic/smoke_opt6.py
$PY -u repo/transofritto/archzoo_hic/bench_opt6.py --steps 10
$PY -u repo/transofritto/archzoo_hic/tune_opt6.py --study opt6_ms_10f_teacher --nf 10 --mode teacher_history --workers 3 --trials_per_worker 7 --epochs 70 --patience 18 --seed 42 --device mps
# matched val-only ablation: runs/archzoo/_opt6_hpo/opt6_ablation_10f_s42/jobs.json (6 variants, 70 ep / patience 18, --val_only)
$PY -u repo/transofritto/archzoo_hic/run_opt6_finals.py --jobs runs/archzoo/_opt6_hpo/finals_opt6_jobs.json --concurrency 4
$PY repo/transofritto/archzoo_hic/record_opt56_hpo.py
$PY repo/transofritto/archzoo_hic/summarize_opt6.py && $PY repo/transofritto/archzoo_hic/summarize_archzoo.py
```

### Option 6 caveats
* The multi-scale models are **new compact windowed transformers** (`MSWindowTransformer`), not the
  vendored PatchTST/iTransformer cores; comparisons against those baselines are architecture
  comparisons, and the within-model matched ablation (HPO `opt6_ablation_10f_s42`) is the clean
  evidence on RPE vs absolute PE and coarse context vs none.
* Coarse context is defined only from feature blocks ending at p (strictly before p, same chromosome,
  full blocks only) — coarse blocks near the chromosome start are masked; coarse teacher-prob
  summaries were not implemented (optional).
* `seq_len` was fixed at 32 so that val/test windows are exactly the multiarch_hic windows
  (3,310 / 2,172); seq_len 64 (3,278 / 2,140 windows) was not tested.
* All models peak at epoch 5–13 and degrade afterwards under constant LR (val rises by 0.004–0.008
  by early stop at 25–33 epochs) → short effective training, best-val checkpoint; finals cap 100
  never bound.  A lower LR / LR decay / stronger regularisation was not explored beyond the HPO
  ranges (lr 5e-4–5e-3, dropout ≤ 0.1, wd ≤ 0.1).
* The teacher-probability history is precomputed offline with the frozen teacher (identical to
  the runtime computation, D4 = 0.0e+00) to remove the frozen BiLSTM from every optimizer step;
  it is cached by CSV sha256 + split signature (val-only caches contain train+val only; final
  caches include test — separate files).
* HPO wall time 2,985 s (21 trials, 3 MPS workers); the matched ablation (5 runs, 3 workers) took ~9 min per run
  because real epochs cost 14-20 s under concurrency (see bench note).
* The 6th ablation variant (`abs_gate`) was killed at a shell timeout and is not reported; the
  fusion comparison relies on HPO trials t04/t06/t07 (gate best 0.06093 vs concat 0.05838–0.06058).
* MPS non-determinism: the same config/seed gave val 0.06022 (HPO t08) vs 0.06058 (ablation rerun).
* The ablation matching uses patch-family configs only (RPE is undefined for the unordered
  variate tokens of `inv`).

---

## Option 9 — GATxSoffritto honest tuning + longer epochs

Code and full detail live in `repo/GAT/hic_gat/` (see its README "Option 9" section and
`repo/GAT/hic_gat/{tune_gat_honest.py, make_opt9_finals_jobs.py, bench_opt9.py}`; `train_gat_hic.py`
gained `--gat_layers`). Reports: `transofritto/runs/archzoo/OPT9_GAT_TUNING_REPORT.md`,
`OPT910_TABLES.md`, `OPT910_RESULTS.json`; bench `_bench/BENCH_OPT9.md`; runs
`runs/gat_hic/_opt9_*`, `runs/gat_hic/gat_hic_h1_*_opt9_*`.

* **HPO (val chr6 only, test never loaded):** Optuna TPE, 9f study 24 trials (90 ep / patience 12,
  seed 42, 6 workers, 4,913 s) → best `0.04507` (vs default config 0.05609 at the same budget);
  10f warm-started study 7 trials (70 ep, 5 complete + 2 failed enqueues) → best `0.04460`.
  Winning region: GATv2 64 x 8 heads (512-d, 1-2 layers), band hops 1-2-4-8, BiLSTM 64 x 1,
  dropout ~0.2-0.27, lr 1.5-4.3e-3, wd ~1e-4-6e-3; 9f keeps the Option 8B gauss Hi-C edge bias
  (tau 0.5, s 2); 10f is better without it (Hi-C scalar node feature only).
* **Confirm (val only, 220 ep / patience 30):** 10f none 0.03964; 9f gauss 0.04135; 10f + gauss
  edge 0.04280 (edge hurts on 10f); 10f L1 none 0.03984; 9f L1 gauss 0.04141.
* **Finals (honest, seeds 42/43/44, 240 ep / patience 40, test chr9 once per run):**

  | nf | val chr6 KL | test chr9 KL | best ep (cap 240) | Δ val / test vs 100-ep GAT | Δ val / test vs 200-ep GAT (none) |
  |---|---|---|---|---|---|
  | 9f (gauss edge) | 0.04219 ± 0.00104 | 0.04384 ± 0.00103 | 202, 108, 205 | −0.01413 / −0.01295 (3/3) | −0.00395 / −0.00241 (3/3) |
  | 10f (no edge) | 0.04022 ± 0.00099 | 0.04295 ± 0.00171 | 199, 234, 216 | −0.01777 / −0.01251 (3/3) | −0.00753 (3/3) / −0.00175 (2/3) |

  **Verdict:** a large, honest gain over the earlier GAT runs (mostly epoch budget + tuned
  LR/capacity), but GATxSoffritto still does not reach any full-chromosome reference (teacher
  0.03687/0.03883, raw Soffritto 10f 0.03887/0.04073, EMA 0.03698/0.03536, stack 0.03575/0.03727,
  TimeMixer 0.03734/0.03829). The 240-epoch cap is binding in 3/6 runs; a 6-worker finals attempt
  was killed (swap, ~33 s/epoch) → finals ran at 4 workers (10-11.5 s/epoch).
* **Benchmark** `_bench/BENCH_OPT9.md`: default config 4.37 s/epoch single → 0.54 ep/s aggregate at
  6 workers (saturated; 8 workers same) with ~6.8 GB summed RSS; large 10f config 4.9 → 16.3 s/epoch
  at 6 workers (swap growth at 8). No swap at 6 workers.

---

## Option 10 — GenomicBERT (10A) + masked-patch pretraining (10B)

Full reports: `transofritto/runs/archzoo/OPT10_GENOMICBERT_PRETRAIN_REPORT.md` (+ `OPT910_TABLES.md`,
`OPT910_RESULTS.json`); bench `_bench/BENCH_OPT10.md`; invariants `_smoke/opt10/smoke_opt10_invariants.json`
(10/10) and `smoke_opt10b_invariants.json` (11/11). Teacher-history caches
`runs/archzoo/_opt10_cache/thist_{trainval,all}_{9,10}f_s{32,64,128}_l16_p1.npz` (built with the frozen
teacher; identical to `multiarch_hic.teacher.teacher_prob_history`).

| file | purpose |
|---|---|
| `bert_window.py` | faithful port of `repo/GenomicBert/bert_genomic.py::GenomicBERT` (`feat_proj`, `pos_embed`, `encoder`, `head`; same state_dict → identical log-probs) + `GenomicBERTWindow` wrapper (teacher-history conditioning via the shared `TeacherHistoryConditioner`, query = last-token repr; `rt2_concat` and `norm_first` switches) |
| `train_bert_window.py` | honest windowed trainer (same windows / scalers / metrics as multiarch_hic; select/early-stop on val chr6; test chr9 once; `--val_only`; run dir + .ivmex record) |
| `patch_mask.py` | `PatchMaskPretrainer` (patch embed + mask token + encoder + patch decoder, masked-patch MSE) and `PatchMaskFinetune` (same encoder + flatten head + teacher-history conditioner, `load_pretrained` copies embed+encoder strictly) |
| `train_patch_mask.py` | `--stage pretrain` (train chromosomes only, checkpoints at `--ckpt_epochs`) and `--stage finetune` (honest windowed protocol, `--init_from`, records) |
| `tune_opt10.py` | Optuna TPE val-only HPO driver for GenomicBERT (static space, large long-sequence combos projected out) + fixed-config runner |
| `opt10_jobs.py`, `run_opt10_jobs.py`, `make_opt10_jobs.py` | declarative job files (confirm / finals / pretrain / fine-tune HPO / 10B finals) and a small concurrent launcher |
| `bench_opt10.py` | throughput / memory benchmark (`_bench/BENCH_OPT10.md`) |
| `smoke_opt10.py`, `smoke_opt10b.py` | invariants (A1-A10, B1-B11) |
| `summarize_opt910.py` | collects Option 9 + 10 results → reports/tables/JSON; hooked into `summarize_archzoo.py` |

### 10A — GenomicBERT (seeds 42/43/44, honest; cap 100 ep / patience 16 — non-binding, runs stop at 22-35 ep)

| condition | val chr6 KL | test chr9 KL | paired Δ val / test vs PatchTST teacher | paired Δ val / test vs iTransformer teacher |
|---|---|---|---|---|
| **10f teacher_history** | **0.05714 ± 0.00111** | **0.06131 ± 0.00087** | −0.00137 ± 0.00125 (2/3) / −0.00297 ± 0.00065 (3/3) | −0.00291 ± 0.00186 (3/3) / −0.00323 ± 0.00197 (3/3) |
| 10f plain | 0.05976 ± 0.00166 | 0.06214 ± 0.00165 | +0.00125 (1/3) / −0.00215 (3/3) | −0.00029 (2/3) / −0.00240 (3/3) |
| 9f teacher_history | 0.06013 ± 0.00127 | 0.06320 ± 0.00063 | −0.00125 (1/1, seed 42) / −0.00134 | −0.00348 / −0.00247 (1/1) |
| 9f plain | 0.06100 ± 0.00188 | 0.06398 ± 0.00133 | −0.00112 / −0.00146 (1/1) | −0.00334 / −0.00259 (1/1) |

(only seed 42 of the 9f PatchTST/iTransformer teacher baselines exists in `runs/multiarch_hic` → n=1.)
Chosen config: d64, 2 layers, 4 heads, d_ff 256, dropout 0.1, post-norm, `rt2_concat=False`, seq 32,
lr 1e-3, wd 1e-2, batch 256 (201k params with the conditioner). Search: 8-trial Optuna study
(`opt10_bert_10f`: 3 complete, rest killed — d128/d256/seq128 cost 36-135 s/epoch at 3 workers) + a
7-probe val-only grid (`opt10_bert_grid`) + 4-run confirm (`opt10_bert_confirm`). Val-only ablations
(seed 42, 100 ep): prototype `rt2_concat` 0.05736 vs no-rt2 0.05648; pre-norm 0.05786 vs post-norm
0.05736; seq 64 0.05962; seq 128 0.06125-0.064; d128 0.05905-0.05968. **Verdict:** the best
windowed variant so far (beats both vendored teacher baselines on val and test; teacher_history
and the Hi-C scalar both help) but still ~+0.018-0.026 KL above every full-chromosome model.

### 10B — masked-patch pretraining (train chroms only) → fine-tune (seeds 42/43/44, cap 60 ep / patience 15)

| condition | val chr6 KL | test chr9 KL | paired Δ pretrained − scratch val / test | paired Δ val / test vs PatchTST teacher |
|---|---|---|---|---|
| **10f pretrained** | **0.05787 ± 0.00134** | **0.06183 ± 0.00128** | −0.00437 ± 0.00053 (3/3) / −0.00483 ± 0.00148 (3/3) | −0.00064 ± 0.00139 (2/3) / −0.00246 ± 0.00048 (3/3) |
| 10f from scratch | 0.06223 ± 0.00112 | 0.06666 ± 0.00152 | reference | +0.00373 (0/3) / +0.00237 (0/3) |
| 9f pretrained | 0.06123 ± 0.00025 | 0.06381 ± 0.00131 | −0.00303 ± 0.00119 (3/3) / −0.00281 ± 0.00060 (3/3) | +0.00093 (0/1) / −0.00063 (1/1) |
| 9f from scratch | 0.06426 ± 0.00117 | 0.06662 ± 0.00072 | reference | +0.00464 / +0.00251 (0/1) |

Chosen: patch_len 8 / stride 2 (N=13), d64, 2 layers, 4 heads, d_ff 256, dropout 0.1, pre-norm,
mask_ratio 0.5, pretrain 40 ep on train chroms (masked-patch MSE 0.64 → 0.18, ~6 s/epoch at 3
workers), fine-tune lr 3e-4, wd 0.01, batch 256, teacher_history. 8 pretrain runs (7 configs 10f +
the chosen config 9f) and 15 val-only fine-tune trials (13 + 2 refine) are tabulated in the report:
mask 0.5 > 0.3 > 0.6, pretrain 40 > 20 > 10 epochs, fine-tune lr 3e-4 > 1e-3 > 3e-3, patch 8/2 ≥
8/4 > 4/2, d128 worse; from-scratch controls 0.06122-0.06178. **Verdict:** masked-patch pretraining
on the train chromosomes is a consistent −0.003 to −0.005 KL gain for the identical windowed patch
model and brings it into the same band as the best GenomicBERT-teacher variant
(0.05787/0.06183 vs 0.05714/0.06131); the windowed ↔ full-chromosome gap is unchanged. The optional
"masked-bin pretraining on the Soffritto feature encoder" bonus was not run (out of budget).

### Option 10 benchmark (`_bench/BENCH_OPT10.md`, synthetic batches, MPS)

GenomicBERT d64 e2 s32 b256: 4.6 s/epoch single → 2.4 s/epoch aggregate at 3 workers (1.9x); d128 e3:
11.6 s/epoch regardless of 1 or 3 workers (MPS-saturated, 1.1 GB MPS driver); d256 e4: 29 s/epoch;
d128 e3 s128: 56 s/epoch; batch 128/256/512 equal throughput. Masked-patch pretrainer p8s2 d64 e2
b256: 2.3 s/epoch single → 0.9 s/epoch at 3 workers (2.6x); fine-tune: 2.5 s/epoch, little gain from
concurrency. Real epochs are data-loader bound (~7-20 s at 3 workers). ⇒ 3 workers for d64/patch
families, no benefit above 3; 4-6 workers only for the GAT family.

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"; PY=/opt/anaconda3/envs/sago/bin/python
$PY repo/transofritto/archzoo_hic/smoke_opt10.py && $PY repo/transofritto/archzoo_hic/smoke_opt10b.py
$PY -u repo/transofritto/archzoo_hic/bench_opt10.py --steps 8
# 10A: Optuna study (3 workers) -> where it stalled, a targeted val-only grid + confirm were run
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_opt10.py --study opt10_bert_10f --nf 10 --workers 3 --trials_per_worker 5 --epochs 32 --patience 10 --device mps
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10_bert_grid/jobs.json --concurrency 3
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10_bert_confirm/jobs.json --concurrency 3
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10_bert_finals/jobs.json --concurrency 3
# 10B: pretraining (train chroms only) -> fine-tune trials -> finals
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/pretrain/jobs.json --concurrency 3
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/pretrain9/jobs.json --concurrency 1
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10b_ft_trials/jobs.json --concurrency 3
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10b_refine/jobs.json --concurrency 2
PYTHONPATH=repo caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/opt10b_finals/jobs.json --concurrency 3
$PY repo/transofritto/archzoo_hic/summarize_opt910.py && $PY repo/transofritto/archzoo_hic/summarize_archzoo.py
```

### Option 10 caveats

* The 10A Optuna study did not converge (3 complete trials): d128/d256/seq128 trials are 4-10x
  slower per epoch and MPS concurrency does not increase aggregate throughput for them, so the
  search was finished with a targeted grid + confirm. The grid is not an unbiased TPE sample.
* The 10A arch config was selected on val chr6 with seed 42 only and then re-used unchanged for
  all four finals conditions; the `rt2_concat=False` choice is a one-seed ablation.
* 9f windowed reference baselines (PatchTST/iTransformer teacher) exist for seed 42 only in
  `runs/multiarch_hic`, so those paired deltas have n=1.
* 10B fine-tune selection used seed 42 val-only trials (15 runs); final numbers are 3 seeds.
  Pretraining selection (mask ratio, epochs, patch geometry) is therefore downstream-val based,
  never test based. A single pretraining run per config (seed 42); the 9f pretraining uses the
  chosen 10f config rather than its own search.
* Windowed models peak at epoch 4-17 and overfit afterwards; the 60-100 epoch caps never bind
  (best-val checkpoint used, early stopping on val chr6).
* Run-time provenance: the final runs were executed with the new Option 9/10 files uncommitted on
  top of `e628af0` (`code.dirty=true` in the .ivmex records); they were committed afterwards.
