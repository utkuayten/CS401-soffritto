# Option 6 — multi-scale windowed transformer + RoPE/ALiBi + teacher-history

Generated 2026-12-28T08:12:10+03:00 by `repo/transofritto/archzoo_hic/summarize_opt6.py` from saved metrics/trials JSONs (no fabricated numbers).

## Design

- **Windows**: exactly the `multiarch_hic` windowed windows (`seq_len=32`, `label_len=16`, `pred_len=1`): val chr6 = 3,310 windows, test chr9 = 2,172 windows, identical target row indices; the fine window / teacher input / target tensors are bit-identical to the multiarch_hic window tensors (invariant D1).
- **Multi-scale context** (`ms_data.py`): per prediction bin p, in addition to the fine window `x[p-seq_len:p]`, average-pooled feature blocks of the same chromosome that end at p at several coarse scales `(pool=P bins, n_tokens=N)`: token j = mean of `X[p-(N-j)P : p-(N-j-1)P]` (train-z-scored features, cumsum-computed, strictly before p, same chromosome). A block is valid only if fully inside the chromosome; otherwise the token is zero-filled and masked (0). Example `scales=[[10,8],[100,8]]` = 8 tokens of 10-bin (0.5 Mb) blocks (4 Mb) + 8 tokens of 100-bin (5 Mb) blocks (40 Mb) before p. Coarse-block means equal a manual computation (D2); synthetic chr1=1 / chr2=7 test shows no cross-chromosome leakage (D3). Coarse teacher-prob summaries were left as an optional extension (not implemented).
- **Model** (`ms_model.py`, `MSWindowTransformer`, two families):
  - `patch` (time tokens): fine path-patches (`patch_len` x C features -> `d_model`), coarse tokens (`Linear(C -> d_model)` per block + token-type embedding), every token carries a position in bin coordinates relative to the target bin (fine patch: right-edge offset; coarse token: `-(N-1-j)P`). `fusion=concat`: one pre-norm transformer encoder over `[fine ; coarse]` tokens with invalid coarse tokens masked as keys, readout = last fine token; `fusion=gate`: gated hierarchical encoder (fine encoder + coarse encoder, single-query cross-attention from the target fine token to the coarse tokens, `out = h_fine + sigmoid(W[h_fine, ctx]) * W_o ctx`).
  - `inv` (multi-scale iTransformer-style variate tokens): each variate token = `Linear(seq_len + 2*sum N_k -> d_model)` of `[fine series ; coarse pooled values ; coarse validity mask]`; transformer encoder over the C variate tokens (no time PE: variates are unordered); flattened readout -> `d_model`.
  - **Relative position encoding** (`patch` family; self-attention in the encoder): `abs` = learned absolute positional embedding per token index (baseline); `rope` = rotary embedding on q/k using the bin-offset position (relative; translation-invariant, D9); `alibi` = per-head bias `-softplus(slope_h)*|pos_i-pos_j|/alibi_scale` with learnable slopes initialised at the ALiBi geometric sequence `2^{-8h/H}` (`alibi_scale=10` bins = 0.5 Mb; D10). `abs` uses a learned `[n_tok, d_model]` table whose perturbation changes the output (D11).
  - **Teacher-history** (`mode=teacher_history`): identical semantics to multiarch_hic — the frozen 9-feature Soffritto teacher's probabilities for the last 16 bins of the fine window + one zero pad step = `[B,17,16]`, computed inside the model from the 9 teacher columns of the fine window (bit-equal to `multiarch_hic.teacher.teacher_prob_history`, D4), fed to the same `TeacherHistoryConditioner` (query = readout, residual logit correction, small init). No ground-truth target history: the forward signature accepts only features, and perturbing the target does not change the output (D5).
- **Honest protocol**: train chr1–22\{6,9}; train-only scalers; select / early-stop on val chr6 KL; test chr9 built + evaluated ONCE per final run with the best-val checkpoint; HPO on val chr6 only (test never built).

## HPO and matched ablation (val chr6 only)

- `opt6_ablation_10f_s42`: objective factor attribution on val chr6 (identical config, one factor changed); optimizer None; device mps (3 workers); epochs cap 70 / patience 18; data {"val_chroms": [6], "test_chroms": []}
- `opt6_ms_10f_teacher`: objective best val chr6 KL within the trial epoch cap; optimizer AdamW, constant lr, grad_clip 1.0; device mps (3 workers); epochs cap 70 / patience 18; data {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [], "note": "val chr6 only (3,310 windows, identical to multiarch_hic); test chr9 never built"}

### HPO study `opt6_ablation_10f_s42` (val chr6 only; test chr9 never built)

- trials: 5 (complete 5, pruned 0, fail 0); completed trial runs 5; epoch cap 70 / patience 18; device mps (3 workers)
- search space: `"matched val-only ablation around the HPO-best patch config: pos_enc {abs,rope,alibi}, coarse scales {[[10,8]], none}, fusion concat (gate = HPO trials t04/t06/t07); one factor per run, identical lr/wd/seed"`
- best: val chr6 **0.05854** @ep9 (27 ep, cap binding False) `{"arch_config": {"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "rope", "fusion": "concat", "scales": []}, "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | abl_rope_concat_noscale | 0.05854 | 9 | 27 | False | 670176 | 8.89e-04 | 2.12e-03 | `{"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "rope", "fusion": "concat", "scales": []}` |
| 2 | abl_alibi_concat_sc10x8 | 0.05855 | 9 | 27 | False | 671724 | 8.89e-04 | 2.12e-03 | `{"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "alibi", "fusion": "concat", "scales": [[10, 8]]}` |
| 3 | abl_abs_concat_noscale | 0.05956 | 19 | 37 | False | 670688 | 8.89e-04 | 2.12e-03 | `{"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "abs", "fusion": "concat", "scales": []}` |
| 4 | abl_rope_concat_sc10x8 | 0.06051 | 9 | 27 | False | 671712 | 8.89e-04 | 2.12e-03 | `{"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "rope", "fusion": "concat", "scales": [[10, 8]]}` |
| 5 | abl_abs_concat_sc10x8 | 0.06058 | 9 | 27 | False | 673248 | 8.89e-04 | 2.12e-03 | `{"fine_mode": "patch", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "seq_len": 32, "dropout": 0.1, "pos_enc": "abs", "fusion": "concat", "scales": [[10, 8]]}` |

HPO-only factor summary (single-seed val chr6 bests; optimistic, not 3-seed evidence):

- best patch+abs = 0.05956 (n=2)
- best patch+rope = 0.05854 (n=2)
- best patch+alibi = 0.05855 (n=1)
- best patch/concat = 0.05854 (n=5)
- best patch fine-only (no coarse) = 0.05854 (n=2)
- best patch with coarse context = 0.05855 (n=3)
- best patch family overall = 0.05854 (n=5)

### HPO study `opt6_ms_10f_teacher` (val chr6 only; test chr9 never built)

- trials: 21 (complete 21, pruned 0, fail 0); completed trial runs 21; epoch cap 70 / patience 18; device mps (3 workers)
- search space: `{"fine_mode": ["patch", "inv"], "pos_enc": ["abs", "rope", "alibi"], "fusion": ["concat", "gate"], "patch_cfg": ["8x4", "8x8", "16x8", "16x16"], "scales": ["none", "10x8", "10x8,100x4", "10x8,100x8", "10x16,100x8", "10x8,100x8,1000x4"], "d_model": [64, 128], "e_layers": [2, 3], "d_ff_factor": [2.0, 4.0], "dropout": [0.0, 0.1], "lr": "log-uniform [5e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]", "fixed": {"n_heads": 4, "alibi_scale": 10.0, "rope_base": 10000.0, "batch_size": 128, "mode": "teacher_history", "n_features": 10, "seq_len": 32, "label_len": 16, "pred_len": 1}, "note": "inv family ignores pos_enc/fusion/patch_cfg (variates are unordered; no time PE); every categorical value space is static (Optuna multivariate TPE requirement)"}`
- best: val chr6 **0.05832** @ep9 (27 ep, cap binding False) `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084}`

| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |
|---|---|---|---|---|---|---|---|---|---|
| 1 | t03_inv_d128_e2_scnoscale_dr0 | 0.05832 | 9 | 27 | False | 629600 | 2.40e-03 | 4.24e-04 | `{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}` |
| 2 | t11_inv_d128_e3_sc10x8_dr0 | 0.05864 | 4 | 22 | False | 829920 | 1.10e-03 | 9.02e-04 | `{"fine_mode": "inv", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [[10, 8]], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}` |
| 3 | t20_inv_d128_e2_scnoscale_dr0 | 0.05872 | 5 | 23 | False | 629600 | 2.17e-03 | 2.20e-03 | `{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}` |
| 4 | t13_inv_d128_e2_sc10x8-100x4_dr0.1 | 0.05904 | 5 | 23 | False | 632672 | 5.20e-04 | 1.21e-03 | `{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.1, "scales": [[10, 8], [100, 4]], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}` |
| 5 | t05_inv_d128_e2_sc10x8-100x4_dr0.1 | 0.05908 | 5 | 23 | False | 632672 | 5.77e-04 | 1.27e-03 | `{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.1, "scales": [[10, 8], [100, 4]], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}` |

HPO-only factor summary (single-seed val chr6 bests; optimistic, not 3-seed evidence):

- best patch+abs = 0.06022 (n=5)
- best patch+rope = 0.06146 (n=1)
- best patch/concat = 0.06022 (n=2)
- best patch/gate = 0.06093 (n=4)
- best patch with coarse context = 0.06022 (n=6)
- best inv family = 0.05832 (n=15)
- best patch family overall = 0.06022 (n=6)

The `opt6_ablation_10f_s42` study is a **matched val-only ablation** around the HPO-best patch config (identical lr 8.89e-4, wd 2.12e-3, d128/e3/pl8s8/dropout 0.1, seed 42, 70 ep / patience 18): one factor changed per run - position encoding `{abs, rope, alibi}`, coarse scales `{[[10,8]], none}`, fusion `concat` (gate was covered by HPO trials t04/t06/t07). 5 of 6 variants completed; the 6th (`abs_gate`) was killed at a shell timeout and is not reported.

## Final runs (seeds 42/43/44, test chr9 once per run with the best-val checkpoint)

| run_id | fine | nf | mode | seed | val KL | test KL | val Sp | test Sp | best ep | run/cap | cap | dur s | ep s (med) | params (trainable) | val/test win | reload Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42 | inv | 10f | teacher_history | 42 | 0.05832 | 0.06542 | 0.9246 | 0.9006 | 9 | 29 / 100 | False | 430 | 14.33 | 629,600 (629600) | 3310/2172 | 0.0 |
| az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43 | inv | 10f | teacher_history | 43 | 0.05991 | 0.06383 | 0.9246 | 0.9028 | 9 | 29 / 100 | False | 436 | 14.39 | 629,600 (629600) | 3310/2172 | 0.0 |
| az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44 | inv | 10f | teacher_history | 44 | 0.05853 | 0.06392 | 0.9245 | 0.9020 | 6 | 26 / 100 | False | 402 | 15.29 | 629,600 (629600) | 3310/2172 | 0.0 |
| az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42 | inv | 9f | teacher_history | 42 | 0.06000 | 0.06570 | 0.9235 | 0.9003 | 7 | 27 / 100 | False | 396 | 14.19 | 613,216 (613216) | 3310/2172 | 0.0 |
| az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43 | inv | 9f | teacher_history | 43 | 0.06244 | 0.06610 | 0.9213 | 0.9003 | 9 | 29 / 100 | False | 432 | 14.30 | 613,216 (613216) | 3310/2172 | 0.0 |
| az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44 | inv | 9f | teacher_history | 44 | 0.06157 | 0.06537 | 0.9213 | 0.8995 | 5 | 25 / 100 | False | 374 | 14.57 | 613,216 (613216) | 3310/2172 | 0.0 |
| az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42 | patch | 10f | teacher_history | 42 | 0.06009 | 0.06318 | 0.9211 | 0.9007 | 9 | 29 / 100 | False | 583 | 19.42 | 673,248 (673248) | 3310/2172 | 0.0 |
| az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43 | patch | 10f | teacher_history | 43 | 0.06050 | 0.06292 | 0.9213 | 0.9015 | 12 | 32 / 100 | False | 652 | 19.93 | 673,248 (673248) | 3310/2172 | 0.0 |
| az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44 | patch | 10f | teacher_history | 44 | 0.06153 | 0.06317 | 0.9208 | 0.9028 | 6 | 26 / 100 | False | 490 | 19.08 | 673,248 (673248) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42 | patch | 10f | teacher_history | 42 | 0.05838 | 0.06285 | 0.9244 | 0.9030 | 13 | 33 / 100 | False | 673 | 19.67 | 671,724 (671724) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43 | patch | 10f | teacher_history | 43 | 0.06036 | 0.06316 | 0.9212 | 0.9014 | 12 | 32 / 100 | False | 671 | 20.46 | 671,724 (671724) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44 | patch | 10f | teacher_history | 44 | 0.06129 | 0.06533 | 0.9206 | 0.8981 | 11 | 31 / 100 | False | 535 | 16.97 | 671,724 (671724) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42 | patch | 9f | teacher_history | 42 | 0.06185 | 0.06574 | 0.9192 | 0.8987 | 7 | 27 / 100 | False | 555 | 20.11 | 670,572 (670572) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43 | patch | 9f | teacher_history | 43 | 0.06215 | 0.06503 | 0.9204 | 0.9014 | 10 | 30 / 100 | False | 630 | 20.70 | 670,572 (670572) | 3310/2172 | 0.0 |
| az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44 | patch | 9f | teacher_history | 44 | 0.06236 | 0.06470 | 0.9184 | 0.9015 | 7 | 27 / 100 | False | 468 | 16.98 | 670,572 (670572) | 3310/2172 | 0.0 |

### Grouped (mean ± sd over seeds) and paired deltas

| config (tag) | family | mode | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | Δ vs PatchTST 10f teacher val | Δ vs PatchTST 10f teacher test | Δ vs iTransformer 10f teacher val | Δ vs iTransformer 10f teacher test | Δ vs raw Soffritto (same nf) val | Δ vs raw Soffritto (same nf) test | Δ vs EMA0.9999 (same nf) val | Δ vs EMA0.9999 (same nf) test | Δ vs stack (same nf) val | Δ vs stack (same nf) test | Δ vs TimeMixer (same nf) val | Δ vs TimeMixer (same nf) test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0 | inv | teacher_history | 10f | 3 | 0.05892 ± 0.00087 | 0.06439 ± 0.00089 | +0.02205 | +0.02556 | +0.00041 ± 0.00100 (2/3) | +0.00010 ± 0.00137 (1/3) | -0.00113 ± 0.00167 (2/3) | -0.00015 ± 0.00035 (2/3) | +0.02005 ± 0.00184 (0/3) | +0.02366 ± 0.00082 (0/3) | +0.02194 ± 0.00112 (0/3) | +0.02903 ± 0.00032 (0/3) | +0.02317 ± 0.00071 (0/3) | +0.02712 ± 0.00076 (0/3) | +0.02158 ± 0.00151 (0/3) | +0.02610 ± 0.00109 (0/3) |
| inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0 | inv | teacher_history | 9f | 3 | 0.06134 ± 0.00123 | 0.06572 ± 0.00036 | +0.02447 | +0.02689 | +0.00283 ± 0.00129 (0/3) | +0.00144 ± 0.00053 (0/3) | +0.00129 ± 0.00217 (1/3) | +0.00119 ± 0.00129 (1/3) | +0.02202 ± 0.00080 (0/3) | +0.02477 ± 0.00251 (0/3) | +0.02394 ± 0.00101 (0/3) | +0.02987 ± 0.00009 (0/3) | +0.02524 ± 0.00116 (0/3) | +0.02789 ± 0.00042 (0/3) | +0.02367 ± 0.00096 (0/3) | +0.02725 ± 0.00111 (0/3) |
| patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 10f | 3 | 0.06071 ± 0.00074 | 0.06309 ± 0.00015 | +0.02384 | +0.02426 | +0.00220 ± 0.00064 (0/3) | -0.00120 ± 0.00103 (3/3) | +0.00065 ± 0.00153 (1/3) | -0.00145 ± 0.00116 (3/3) | +0.02183 ± 0.00102 (0/3) | +0.02235 ± 0.00163 (0/3) | +0.02373 ± 0.00093 (0/3) | +0.02773 ± 0.00050 (0/3) | +0.02496 ± 0.00064 (0/3) | +0.02582 ± 0.00039 (0/3) | +0.02337 ± 0.00104 (0/3) | +0.02480 ± 0.00045 (0/3) |
| patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 10f | 3 | 0.06001 ± 0.00149 | 0.06378 ± 0.00135 | +0.02314 | +0.02495 | +0.00150 ± 0.00144 (1/3) | -0.00050 ± 0.00210 (2/3) | -0.00004 ± 0.00238 (1/3) | -0.00076 ± 0.00232 (2/3) | +0.02114 ± 0.00188 (0/3) | +0.02305 ± 0.00267 (0/3) | +0.02303 ± 0.00175 (0/3) | +0.02842 ± 0.00170 (0/3) | +0.02426 ± 0.00130 (0/3) | +0.02652 ± 0.00166 (0/3) | +0.02267 ± 0.00191 (0/3) | +0.02549 ± 0.00090 (0/3) |
| patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1 | patch | teacher_history | 9f | 3 | 0.06212 ± 0.00026 | 0.06515 ± 0.00053 | +0.02525 | +0.02632 | +0.00361 ± 0.00024 (0/3) | +0.00087 ± 0.00095 (1/3) | +0.00207 ± 0.00118 (0/3) | +0.00062 ± 0.00073 (1/3) | +0.02280 ± 0.00077 (0/3) | +0.02420 ± 0.00213 (0/3) | +0.02472 ± 0.00035 (0/3) | +0.02930 ± 0.00048 (0/3) | +0.02602 ± 0.00022 (0/3) | +0.02732 ± 0.00071 (0/3) | +0.02446 ± 0.00080 (0/3) | +0.02668 ± 0.00059 (0/3) |

Paired deltas are per-seed differences (model − baseline; negative = model better); 9f teacher windowed baselines are seed-42-only in multiarch_hic so their paired Δ is n=1 when applicable.

## Benchmark (memory / throughput)

Full table: `runs/archzoo/_bench/BENCH_OPT6.md` (10 timed steps per worker; training epoch = 363 steps x batch 128 = 46,584 windows).  These are synthetic steady-state steps (fixed tensors, no optimizer step / data loading / val pass): measured `epoch_sec_median` in the real final runs was 14-20 s under 4-process MPS concurrency (vs 2-4 s/epoch aggregate here at 3 processes), so the benchmark is a lower bound; peak RSS per process ~350-460 MB, MPS driver 92-187 MB.

- `ms_patch_abs_concat_d64_e2` mps x1 procs: 13.2 ms/step, agg 9683 windows/s -> 4.80 s/epoch; peak RSS sum 358 MB; MPS driver 104 MB
- `ms_patch_abs_concat_d64_e2` mps x3 procs: 15.4 ms/step, agg 24926 windows/s -> 1.86 s/epoch; peak RSS sum 1079 MB; MPS driver 104 MB
- `ms_patch_rope_concat_d64_e2` mps x1 procs: 15.5 ms/step, agg 8249 windows/s -> 5.63 s/epoch; peak RSS sum 368 MB; MPS driver 104 MB
- `ms_patch_rope_concat_d64_e2` mps x3 procs: 21.3 ms/step, agg 18031 windows/s -> 2.58 s/epoch; peak RSS sum 1121 MB; MPS driver 104 MB
- `ms_patch_alibi_concat_d64_e2` mps x1 procs: 14.2 ms/step, agg 9003 windows/s -> 5.16 s/epoch; peak RSS sum 370 MB; MPS driver 104 MB
- `ms_patch_alibi_concat_d64_e2` mps x3 procs: 16.5 ms/step, agg 23285 windows/s -> 2.00 s/epoch; peak RSS sum 1104 MB; MPS driver 104 MB
- `ms_patch_rope_gate_d64_e2` mps x1 procs: 25.0 ms/step, agg 5114 windows/s -> 9.09 s/epoch; peak RSS sum 462 MB; MPS driver 133 MB
- `ms_patch_rope_gate_d64_e2` mps x3 procs: 27.7 ms/step, agg 13894 windows/s -> 3.34 s/epoch; peak RSS sum 1383 MB; MPS driver 133 MB
- `ms_patch_alibi_gate_d64_e2` mps x1 procs: 21.6 ms/step, agg 5936 windows/s -> 7.83 s/epoch; peak RSS sum 458 MB; MPS driver 133 MB
- `ms_patch_alibi_gate_d64_e2` mps x3 procs: 27.7 ms/step, agg 13852 windows/s -> 3.35 s/epoch; peak RSS sum 1371 MB; MPS driver 133 MB
- `ms_patch_rope_concat_d128_e3` mps x1 procs: 19.5 ms/step, agg 6572 windows/s -> 7.07 s/epoch; peak RSS sum 391 MB; MPS driver 187 MB
- `ms_patch_rope_concat_d128_e3` mps x3 procs: 34.8 ms/step, agg 11166 windows/s -> 4.16 s/epoch; peak RSS sum 1198 MB; MPS driver 187 MB
- `ms_inv_d64_e2` mps x1 procs: 12.3 ms/step, agg 10376 windows/s -> 4.48 s/epoch; peak RSS sum 344 MB; MPS driver 92 MB
- `ms_inv_d64_e2` mps x3 procs: 14.3 ms/step, agg 27003 windows/s -> 1.72 s/epoch; peak RSS sum 1025 MB; MPS driver 92 MB

## Invariants (`smoke_opt6.py`)

15/15 checks passed (all_pass=True): eval windows identical to multiarch_hic (3,310 / 2,172, same row indices, bit-identical fine/teacher/target); coarse blocks equal manual computation + mask; no cross-chromosome leakage (synthetic); teacher history exact; target-perturb Δ=0; reload Δ=0; determinism; all variants finite/normalised; RoPE & ALiBi translation invariance; ALiBi slopes geometric init; abs baseline uses learned embedding; gate all-masked finite; token geometry; plain ignores teacher input; teacher_history uses teacher + coarse. Details: `runs/archzoo/_smoke/opt6/smoke_opt6_invariants.json`.

## Verdict

Reference rows — reference (mean, seeds 42/43/44): PatchTST 10f teacher 0.05851/0.06428; iTransformer 10f teacher 0.06005/0.06454; teacher 0.03687/0.03883; raw Soffritto 10f 0.03887/0.04073; EMA0.9999 10f 0.03698/0.03536; stack 10f 0.03575/0.03727; TimeMixer 10f 0.03734/0.03829.

- `inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0` [inv/teacher_history] 10f: val 0.05892 ± 0.00087, test 0.06439 ± 0.00089 (n=3). vs teacher: +0.02205 / +0.02556; vs PatchTST 10f teacher: +0.00041 / +0.00010; vs iTransformer 10f teacher: -0.00113 / -0.00015; vs raw Soffritto same nf: +0.02005 / +0.02366; vs EMA0.9999 same nf: +0.02194 / +0.02903; vs TimeMixer same nf: +0.02158 / +0.02610.
  - paired vs PatchTST 10f teacher: val Δ +0.00041 ± 0.00100 (2/3), test Δ +0.00010 ± 0.00137 (1/3); paired vs iTransformer 10f teacher: val Δ -0.00113 ± 0.00167 (2/3), test Δ -0.00015 ± 0.00035 (2/3); paired vs raw Soffritto: val Δ +0.02005 ± 0.00184 (0/3), test Δ +0.02366 ± 0.00082 (0/3); paired vs EMA0.9999: val Δ +0.02194 ± 0.00112 (0/3), test Δ +0.02903 ± 0.00032 (0/3); paired vs stack: val Δ +0.02317 ± 0.00071 (0/3), test Δ +0.02712 ± 0.00076 (0/3); paired vs TimeMixer: val Δ +0.02158 ± 0.00151 (0/3), test Δ +0.02610 ± 0.00109 (0/3).
- `inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0` [inv/teacher_history] 9f: val 0.06134 ± 0.00123, test 0.06572 ± 0.00036 (n=3). vs teacher: +0.02447 / +0.02689; vs PatchTST 10f teacher: +0.00283 / +0.00144; vs iTransformer 10f teacher: +0.00129 / +0.00119; vs raw Soffritto same nf: +0.02202 / +0.02477; vs EMA0.9999 same nf: +0.02394 / +0.02987; vs TimeMixer same nf: +0.02367 / +0.02725.
  - paired vs PatchTST 10f teacher: val Δ +0.00283 ± 0.00129 (0/3), test Δ +0.00144 ± 0.00053 (0/3); paired vs iTransformer 10f teacher: val Δ +0.00129 ± 0.00217 (1/3), test Δ +0.00119 ± 0.00129 (1/3); paired vs raw Soffritto: val Δ +0.02202 ± 0.00080 (0/3), test Δ +0.02477 ± 0.00251 (0/3); paired vs EMA0.9999: val Δ +0.02394 ± 0.00101 (0/3), test Δ +0.02987 ± 0.00009 (0/3); paired vs stack: val Δ +0.02524 ± 0.00116 (0/3), test Δ +0.02789 ± 0.00042 (0/3); paired vs TimeMixer: val Δ +0.02367 ± 0.00096 (0/3), test Δ +0.02725 ± 0.00111 (0/3).
- `patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1` [patch/teacher_history] 10f: val 0.06071 ± 0.00074, test 0.06309 ± 0.00015 (n=3). vs teacher: +0.02384 / +0.02426; vs PatchTST 10f teacher: +0.00220 / -0.00120; vs iTransformer 10f teacher: +0.00065 / -0.00145; vs raw Soffritto same nf: +0.02183 / +0.02235; vs EMA0.9999 same nf: +0.02373 / +0.02773; vs TimeMixer same nf: +0.02337 / +0.02480.
  - paired vs PatchTST 10f teacher: val Δ +0.00220 ± 0.00064 (0/3), test Δ -0.00120 ± 0.00103 (3/3); paired vs iTransformer 10f teacher: val Δ +0.00065 ± 0.00153 (1/3), test Δ -0.00145 ± 0.00116 (3/3); paired vs raw Soffritto: val Δ +0.02183 ± 0.00102 (0/3), test Δ +0.02235 ± 0.00163 (0/3); paired vs EMA0.9999: val Δ +0.02373 ± 0.00093 (0/3), test Δ +0.02773 ± 0.00050 (0/3); paired vs stack: val Δ +0.02496 ± 0.00064 (0/3), test Δ +0.02582 ± 0.00039 (0/3); paired vs TimeMixer: val Δ +0.02337 ± 0.00104 (0/3), test Δ +0.02480 ± 0.00045 (0/3).
- `patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1` [patch/teacher_history] 10f: val 0.06001 ± 0.00149, test 0.06378 ± 0.00135 (n=3). vs teacher: +0.02314 / +0.02495; vs PatchTST 10f teacher: +0.00150 / -0.00050; vs iTransformer 10f teacher: -0.00004 / -0.00076; vs raw Soffritto same nf: +0.02114 / +0.02305; vs EMA0.9999 same nf: +0.02303 / +0.02842; vs TimeMixer same nf: +0.02267 / +0.02549.
  - paired vs PatchTST 10f teacher: val Δ +0.00150 ± 0.00144 (1/3), test Δ -0.00050 ± 0.00210 (2/3); paired vs iTransformer 10f teacher: val Δ -0.00004 ± 0.00238 (1/3), test Δ -0.00076 ± 0.00232 (2/3); paired vs raw Soffritto: val Δ +0.02114 ± 0.00188 (0/3), test Δ +0.02305 ± 0.00267 (0/3); paired vs EMA0.9999: val Δ +0.02303 ± 0.00175 (0/3), test Δ +0.02842 ± 0.00170 (0/3); paired vs stack: val Δ +0.02426 ± 0.00130 (0/3), test Δ +0.02652 ± 0.00166 (0/3); paired vs TimeMixer: val Δ +0.02267 ± 0.00191 (0/3), test Δ +0.02549 ± 0.00090 (0/3).
- `patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1` [patch/teacher_history] 9f: val 0.06212 ± 0.00026, test 0.06515 ± 0.00053 (n=3). vs teacher: +0.02525 / +0.02632; vs PatchTST 10f teacher: +0.00361 / +0.00087; vs iTransformer 10f teacher: +0.00207 / +0.00062; vs raw Soffritto same nf: +0.02280 / +0.02420; vs EMA0.9999 same nf: +0.02472 / +0.02930; vs TimeMixer same nf: +0.02446 / +0.02668.
  - paired vs PatchTST 10f teacher: val Δ +0.00361 ± 0.00024 (0/3), test Δ +0.00087 ± 0.00095 (1/3); paired vs iTransformer 10f teacher: val Δ +0.00207 ± 0.00118 (0/3), test Δ +0.00062 ± 0.00073 (1/3); paired vs raw Soffritto: val Δ +0.02280 ± 0.00077 (0/3), test Δ +0.02420 ± 0.00213 (0/3); paired vs EMA0.9999: val Δ +0.02472 ± 0.00035 (0/3), test Δ +0.02930 ± 0.00048 (0/3); paired vs stack: val Δ +0.02602 ± 0.00022 (0/3), test Δ +0.02732 ± 0.00071 (0/3); paired vs TimeMixer: val Δ +0.02446 ± 0.00080 (0/3), test Δ +0.02668 ± 0.00059 (0/3).
- `inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0` [teacher_history] paired Δ 10f(+HiC) − 9f: val -0.00242 ± 0.00069 (3/3), test -0.00133 ± 0.00100 (3/3) (negative = 10f better).
- `patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1` [teacher_history] paired Δ 10f(+HiC) − 9f: val -0.00211 ± 0.00123 (3/3), test -0.00137 ± 0.00181 (2/3) (negative = 10f better).

