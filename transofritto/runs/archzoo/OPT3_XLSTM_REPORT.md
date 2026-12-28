# Option 3 — xLSTM (mLSTM) full-chromosome backbone

Generated 2026-12-28T04:59:06+03:00 by `repo/transofritto/archzoo_hic/summarize_opt34.py` from saved metrics/trials JSONs (no fabricated numbers).

## Implementation

- Faithful pure-PyTorch re-implementation of the NX-AI xLSTM **mLSTM** block stack (`repo/transofritto/archzoo_hic/xlstm_hic.py`), equations/code from Beck et al. 2024 (arXiv:2405.04517) and the official repo files `xlstm/blocks/xlstm_block.py`, `xlstm/blocks/mlstm/{layer,cell,backends}.py`, `xlstm/components/{conv,feedforward,init,linear_headwise,ln}.py`.
- Layer: up-projection `d -> 2*inner` (`inner = round(2.0*d)`), split `(x_mlstm, z)`; causal depthwise conv1d (k=4, SiLU); headwise block-diagonal q/k/v projections (`qkv_proj_blocksize=4`); stabilised mLSTM cell (`i~ = exp(w_i[q,k,v]+b_i)`, `f~ = sigmoid(w_f[q,k,v]+b_f)` with weights 0 / bias linspace 3..6, matrix memory `C_t = f_t C_{t-1} + i_t k_t v_t^T`, normaliser `n_t`, `h_t = C_t q_t / max(|n_t^T q_t|, exp(-m_t))`, `m_t = max(log f_t + m_{t-1}, log i_t)`), multi-head (softmax-free) + MultiHeadLayerNorm (group norm, residual weight `1+w`); learnable skip `h_tilde + skip*conv_act`; `* SiLU(z)`; down-projection.
- Block (= official `xLSTMBlock`): `x = x + mLSTM(LN(x))`; optional `x = x + GatedFFN(LN(x))` (GELU gate, `ffn_factor` in {0, 1.3, 2.0}; official default 1.3).  Official init: small_init (proj_up/qkv), wang_init (proj_down/FFN down with num_blocks), zero LN weights, zero forget weights, linspace 3..6 forget bias, N(0,0.1) input-gate bias, ones skip.  `bias=False` in blocks (official); input embedding `Linear(nf, d)`.
- Recurrence evaluated with the official **chunkwise-parallel** mLSTM form (`chunkwise_simple`, NS=1 per carried chunk): within a chunk all positions in parallel (S x S gate-decay matrix), state `(C, n, m)` + 3-bin causal-conv state carried across consecutive chunks of the same chromosome, reset at chromosome start; detached between chunks in training (truncated BPTT, one AdamW step per chunk), carried without detach in evaluation (full-chromosome forward with the same chunking). Verified against the official sequential recurrent step in float64 (max abs diff 6e-13) and parity vs a literal copy of the official `mLSTMLayer.forward` (max abs diff 1.8e-7).
- `bidirectional` option: a second mLSTM stream reads every chunk in reverse order (chunk-local bidirectional mLSTM = the mLSTM analogue of the Soffritto `nn.LSTM(bidirectional=True)` chunk protocol), states carried per stream, outputs concatenated before the linear 16-class head + LogSoftmax.

## Tuning search space (val chr6 only)

`{"d_model": [64, 96, 128], "num_blocks": [2, 3, 4, 6], "num_heads": [2, 4], "ffn_factor": [0.0, 1.3, 2.0], "dropout": [0.0, 0.1], "chunk_len": [64, 128, 256], "lr": "log-uniform [2e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"proj_factor": 2.0, "qkv_proj_blocksize": 4, "conv_kernel": 4, "bidirectional": false, "bias": false, "embed_bias": true, "head_hidden": 0}}`

Objective: best val chr6 full-chromosome KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only; test chr9 split never built during HPO"}

## HPO trials (val chr6 only — test chr9 never built or evaluated during HPO)

### HPO study `xlstm_9f` (val chr6 only; test chr9 never built)

- trials: 20 (complete 14, pruned 6, fail 0); epoch cap 40 / patience 12; device cpu (4 workers); search space: `{"d_model": [64, 96, 128], "num_blocks": [2, 3, 4, 6], "num_heads": [2, 4], "ffn_factor": [0.0, 1.3, 2.0], "dropout": [0.0, 0.1], "chunk_len": [64, 128, 256], "lr": "log-uniform [2e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"proj_factor": 2.0, "qkv_proj_blocksize": 4, "conv_kernel": 4, "bidirectional": false, "bias": false, "embed_bias": true, "head_hidden": 0}}`
- best: val chr6 **0.04663** @ep28 (40 ep, cap binding True) `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t13_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 0.04663 | 28 | 40 | True | 240704 | 2.25e-04 | 5.19e-04 | `{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}` |
| 2 | t14_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 0.04679 | 28 | 40 | True | 240704 | 2.57e-04 | 8.79e-04 | `{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}` |
| 3 | t03_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 0.04703 | 28 | 40 | True | 240704 | 3.34e-04 | 1.04e-03 | `{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}` |
| 4 | t19_d96_L2_h2_ffn2_bi0_ck256_dr0.1 | 0.04717 | 33 | 40 | True | 236088 | 2.36e-04 | 2.39e-03 | `{"d_model": 96, "num_blocks": 2, "num_heads": 2, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 256}` |
| 5 | t08_d64_L4_h4_ffn1.3_bi0_ck256_dr0.1 | 0.04720 | 16 | 28 | False | 186352 | 2.12e-03 | 1.83e-02 | `{"d_model": 64, "num_blocks": 4, "num_heads": 4, "ffn_factor": 1.3, "dropout": 0.1, "chunk_len": 256}` |

### HPO study `xlstm_9f_confirm` (val chr6 only; test chr9 never built)

- fixed-config confirmation study (4 configs, 4 completed) ; epoch cap 100 / patience 30; device cpu (4 workers); search space: `"fixed list confirm_configs.json: top HPO configs (val chr6) re-run at a longer epoch budget"`
- best: val chr6 **0.04140** @ep18 (48 ep, cap binding False) `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | f01_d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 0.04140 | 18 | 48 | False | 481392 | 2.25e-04 | 5.19e-04 | `{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}` |
| 2 | f00_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 0.04663 | 28 | 58 | False | 240704 | 2.25e-04 | 5.19e-04 | `{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}` |
| 3 | f02_d64_L4_h4_ffn1.3_bi0_ck256_dr0.1 | 0.04666 | 62 | 92 | False | 186352 | 2.12e-03 | 1.83e-02 | `{"d_model": 64, "num_blocks": 4, "num_heads": 4, "ffn_factor": 1.3, "dropout": 0.1, "chunk_len": 256}` |
| 4 | f03_d64_L2_h4_ffn2_bi0_ck128_dr0.1 | 0.04732 | 28 | 58 | False | 111328 | 4.95e-04 | 3.51e-04 | `{"d_model": 64, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}` |

## Final runs (seeds 42/43/44; test chr9 evaluated ONCE per run with the best-val checkpoint)

| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42 | 10f | 42 | 0.04410 | 0.04110 | 0.9360 | 0.9249 | 26 | 56 / 120 | False | 518 | 8.71 | 481,584 | 0.0e+00 |
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43 | 10f | 43 | 0.04248 | 0.04779 | 0.9370 | 0.9167 | 18 | 48 / 120 | False | 392 | 7.72 | 481,584 | 0.0e+00 |
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44 | 10f | 44 | 0.04166 | 0.04262 | 0.9374 | 0.9222 | 35 | 65 / 120 | False | 520 | 7.77 | 481,584 | 0.0e+00 |
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42 | 9f | 42 | 0.04140 | 0.04092 | 0.9358 | 0.9254 | 18 | 48 / 120 | False | 469 | 9.09 | 481,392 | 0.0e+00 |
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43 | 9f | 43 | 0.04170 | 0.04305 | 0.9371 | 0.9219 | 18 | 48 / 120 | False | 447 | 8.64 | 481,392 | 0.0e+00 |
| az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44 | 9f | 44 | 0.04257 | 0.04240 | 0.9344 | 0.9226 | 18 | 48 / 120 | False | 450 | 8.69 | 481,392 | 0.0e+00 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 10f | 3 | 0.04274 ± 0.00124 | 0.04383 ± 0.00351 | +0.00587 | +0.00500 | +0.00387 ± 0.00150 (0/3) | +0.00310 ± 0.00492 (1/3) | +0.00576 ± 0.00101 (0/3) | +0.00847 ± 0.00398 (0/3) | +0.00700 ± 0.00144 (0/3) | +0.00657 ± 0.00347 (0/3) |
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 9f | 3 | 0.04189 ± 0.00061 | 0.04212 ± 0.00109 | +0.00502 | +0.00329 | +0.00257 ± 0.00054 (0/3) | +0.00117 ± 0.00310 (1/3) | +0.00449 ± 0.00012 (0/3) | +0.00627 ± 0.00108 (0/3) | +0.00579 ± 0.00060 (0/3) | +0.00429 ± 0.00093 (0/3) |

Reference rows (same protocol, seeds 42/43/44):

- frozen Soffritto teacher: val chr6 0.03687 / test chr9 0.03883
- raw Soffritto BiLSTM 9f: val 0.03932 / test 0.04096; 10f: val 0.03887 / test 0.04073
- Soffritto + EMA0.9999 9f: val 0.03740 / test 0.03585; 10f: val 0.03698 / test 0.03536
- Option 1 stack residual 9f (conv 64/3): val 0.03610 / test 0.03783; 10f (mlp 256/1): val 0.03575 / test 0.03727

## Benchmark (memory / throughput)

Full table: `runs/archzoo/_bench/BENCH_OPT34.md` (steps per worker: 8; training epoch = 47224 bins).

- `xlstm_d64_L2_ck64` cpu x1 procs (threads 1): 4.8 ms/step, agg 13467 bins/s -> 3.51 s/epoch; peak RSS sum 278 MB; MPS driver 0 MB
- `xlstm_d64_L2_ck64` cpu x4 procs (threads 1): 6.3 ms/step, agg 40777 bins/s -> 1.16 s/epoch; peak RSS sum 1120 MB; MPS driver 0 MB
- `xlstm_d64_L2_ck64` mps x1 procs: 18.2 ms/step, agg 3517 bins/s -> 13.43 s/epoch; peak RSS sum 482 MB; MPS driver 28 MB
- `xlstm_d64_L2_ck64` mps x2 procs: 18.6 ms/step, agg 6907 bins/s -> 6.84 s/epoch; peak RSS sum 966 MB; MPS driver 28 MB
- `xlstm_d96_L3_ck128` cpu x1 procs (threads 1): 12.3 ms/step, agg 10406 bins/s -> 4.54 s/epoch; peak RSS sum 294 MB; MPS driver 0 MB
- `xlstm_d96_L3_ck128` cpu x4 procs (threads 1): 15.6 ms/step, agg 32851 bins/s -> 1.44 s/epoch; peak RSS sum 1248 MB; MPS driver 0 MB
- `xlstm_d96_L3_ck128` mps x1 procs: 26.8 ms/step, agg 4779 bins/s -> 9.88 s/epoch; peak RSS sum 487 MB; MPS driver 36 MB
- `xlstm_d96_L3_ck128` mps x2 procs: 27.5 ms/step, agg 9326 bins/s -> 5.06 s/epoch; peak RSS sum 980 MB; MPS driver 36 MB
- `xlstm_d128_L4_ck128` cpu x1 procs (threads 1): 20.9 ms/step, agg 6123 bins/s -> 7.71 s/epoch; peak RSS sum 328 MB; MPS driver 0 MB
- `xlstm_d128_L4_ck128` cpu x4 procs (threads 1): 26.1 ms/step, agg 19647 bins/s -> 2.40 s/epoch; peak RSS sum 1344 MB; MPS driver 0 MB
- `xlstm_d128_L4_ck128` mps x1 procs: 35.0 ms/step, agg 3654 bins/s -> 12.92 s/epoch; peak RSS sum 486 MB; MPS driver 52 MB
- `xlstm_d128_L4_ck128` mps x2 procs: 36.7 ms/step, agg 6990 bins/s -> 6.76 s/epoch; peak RSS sum 975 MB; MPS driver 52 MB
- `xlstm_d128_L4_ck128_bidi` cpu x1 procs (threads 1): 41.8 ms/step, agg 3060 bins/s -> 15.43 s/epoch; peak RSS sum 397 MB; MPS driver 0 MB
- `xlstm_d128_L4_ck128_bidi` cpu x4 procs (threads 1): 52.6 ms/step, agg 9736 bins/s -> 4.85 s/epoch; peak RSS sum 1537 MB; MPS driver 0 MB
- `xlstm_d128_L4_ck128_bidi` mps x1 procs: 67.3 ms/step, agg 1903 bins/s -> 24.82 s/epoch; peak RSS sum 489 MB; MPS driver 76 MB
- `xlstm_d128_L4_ck128_bidi` mps x2 procs: 72.6 ms/step, agg 3528 bins/s -> 13.38 s/epoch; peak RSS sum 981 MB; MPS driver 76 MB
- `xlstm_d192_L4_ck256` cpu x1 procs (threads 1): 49.5 ms/step, agg 5176 bins/s -> 9.12 s/epoch; peak RSS sum 482 MB; MPS driver 0 MB
- `xlstm_d192_L4_ck256` cpu x4 procs (threads 1): 69.1 ms/step, agg 14827 bins/s -> 3.19 s/epoch; peak RSS sum 1750 MB; MPS driver 0 MB
- `xlstm_d192_L4_ck256` mps x1 procs: 36.8 ms/step, agg 6958 bins/s -> 6.79 s/epoch; peak RSS sum 498 MB; MPS driver 132 MB
- `xlstm_d192_L4_ck256` mps x2 procs: 41.3 ms/step, agg 12396 bins/s -> 3.81 s/epoch; peak RSS sum 982 MB; MPS driver 132 MB
- `xlstm_d256_L6_ck256` cpu x1 procs (threads 1): 101.7 ms/step, agg 2516 bins/s -> 18.77 s/epoch; peak RSS sum 675 MB; MPS driver 0 MB
- `xlstm_d256_L6_ck256` cpu x4 procs (threads 1): 131.3 ms/step, agg 7799 bins/s -> 6.06 s/epoch; peak RSS sum 2198 MB; MPS driver 0 MB
- `xlstm_d256_L6_ck256` mps x1 procs: 53.9 ms/step, agg 4747 bins/s -> 9.95 s/epoch; peak RSS sum 496 MB; MPS driver 204 MB
- `xlstm_d256_L6_ck256` mps x2 procs: 57.0 ms/step, agg 9003 bins/s -> 5.25 s/epoch; peak RSS sum 987 MB; MPS driver 204 MB

## Invariants (`smoke_opt34.py`)

26/26 checks passed (all_pass=True); details in `runs/archzoo/_smoke/opt34/smoke_opt34_invariants.json`.

## Verdict

- `d96_L2_h4_ffn2_bi1_ck128_dr0.1` 10f: val 0.04274 ± 0.00124, test 0.04383 ± 0.00351 (n=3). vs teacher (0.03687/0.03883): +0.00587 / +0.00500; vs raw Soffritto same nf (0.03887/0.04073): +0.00387 / +0.00310; vs EMA0.9999 (0.03698/0.03536): +0.00576 / +0.00847; vs stack (0.03575/0.03727): +0.00700 / +0.00657.
  - paired vs raw Soffritto (same nf): val Δ +0.00387 ± 0.00150 (0/3), test Δ +0.00310 ± 0.00492 (1/3); paired vs stack: val Δ +0.00700 ± 0.00144 (0/3), test Δ +0.00657 ± 0.00347 (0/3).
- `d96_L2_h4_ffn2_bi1_ck128_dr0.1` 9f: val 0.04189 ± 0.00061, test 0.04212 ± 0.00109 (n=3). vs teacher (0.03687/0.03883): +0.00502 / +0.00329; vs raw Soffritto same nf (0.03932/0.04096): +0.00257 / +0.00117; vs EMA0.9999 (0.03740/0.03585): +0.00449 / +0.00627; vs stack (0.03610/0.03783): +0.00579 / +0.00429.
  - paired vs raw Soffritto (same nf): val Δ +0.00257 ± 0.00054 (0/3), test Δ +0.00117 ± 0.00310 (1/3); paired vs stack: val Δ +0.00579 ± 0.00060 (0/3), test Δ +0.00429 ± 0.00093 (0/3).

