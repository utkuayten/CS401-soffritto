# `multiarch_hic` — 4 architectures × Hi-C-as-10th-feature × teacher-history decoding

Self-contained package (repo clone `transofritto/repo`, branch `hic-integration`) that trains
and evaluates four architectures under the same honest protocol with **9 base genomic
features** (`9f`) or **10 features = 9 base + Hi-C as the 10th input channel** (`10f`), and
optionally feeds the frozen Soffritto BiLSTM's predicted probability history to the decoder /
head of the three transformer architectures (the Informer `lstm-teacher` idea):

| arch | family | conditions |
|---|---|---|
| `soffritto` | original bidirectional LSTM, full-chromosome protocol | `9f`, `10f` (plain only — it *is* the LSTM) |
| `autoformer` | Autoformer (auto-correlation + series decomposition) | `9f/10f` × `plain` / `teacher_history` |
| `itransformer` | iTransformer (inverted variate tokens, encoder-only) | `9f/10f` × `plain` / `teacher_history` |
| `patchtst` | PatchTST (channel-independent patches, decomposition) | `9f/10f` × `plain` / `teacher_history` |

14 conditions × 3 seeds (42, 43, 44) = **42 runs** in the full suite.

---

## 1. How we used Hi-C *(short section suitable for reports/paper)*

> The Hi-C signal is used as a **per-bin, per-replicate input feature**, not as a separate
> modality or graph. Each 50 kb bin already carries nine epigenomic/sequence features
> (H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC content, gene density and
> replication timing `2-stage`) used to predict a 16-fraction replication-timing profile.
> We append a **single tenth channel**: the first principal component (compartment
> eigenvector) of the Hi-C contact matrix — `HiC` = eigenvector computed at 100 kb and
> mapped to 50 kb bins (`hic_eig100`, primary channel in all experiments), with
> `HiC_eig50` (native 50 kb eigenvector; Round 3) and `HiC_eig250` / `HiC_locoe50` available
> as alternatives (`--hic_col`). The Hi-C channel is standardised with the **training-chromosome
> mean and standard deviation only** (same `StandardScaler`-style z-score as the other nine
> features; zero-variance columns → scale 1), and every architecture sees it as an ordinary
> 10th input feature: the LSTM as a 10th input channel, PatchTST as a 10th variate (channel),
> iTransformer as a 10th variate token, Autoformer as a 10th input channel (and via its
> encoder decomposition). No Hi-C channel is ever used in the teacher-history input: the
> frozen Soffritto teacher always receives the nine base features. All architecture, window,
> optimizer and evaluation settings are identical between the `9f` and `10f` runs of a given
> model/seed, so the paired difference `10f − 9f` isolates the contribution of the Hi-C
> channel.

Concretely:

* `9f` columns (fixed order): `H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3,
  GC_content, gene_density, 2-stage`.
* `10f` columns: the same 9 + `hic_col` (default `HiC`; choices `HiC`, `HiC_eig50`,
  `HiC_eig250`, `HiC_locoe50`). The 10th column is the raw CSV column z-scored on train
  chroms (so `--hic_col` only selects which CSV column becomes the 10th input).
* Data file: `<project>/data/{cell}_genomic_hic.csv` (H1 default). The 9 base columns +
  targets are byte-identical to the original `{cell}_genomic.csv`; `HiC` etc. are appended
  columns.

---

## 2. Honest protocol (identical to `hic_hybrid`)

* **Splits** (H1 default, `DEFAULT_TRAIN_CHROMS` etc. from `hic_hybrid.data`):
  train = chromosomes 1–22 excluding 6 and 9 (21 chroms, 47,224 bins), val = chr6
  (3,342 bins), **test = chr9** (2,204 bins, evaluated **once** at the end with the best-val
  checkpoint; never used for selection or early stopping). Override with `--train_chroms`,
  `--val_chroms`, `--test_chroms` (mouse cells: 1–19 except 6, 9).
* **Scalers** fit on TRAIN chromosomes only (`fit_scaler`/`apply_scaler` = z-score, ddof=0,
  zero-variance → scale 1), then applied to all rows. The teacher's 9 input columns get their
  own train-only scaler (`teacher_scaling="standard"`, the validated Soffritto preprocessing).
* **Windowed models** (Autoformer, iTransformer, PatchTST): identical windows to
  `hic_hybrid/data.py` — `seq_len=32`, `label_len=16`, `pred_len=1`, windows never cross
  chromosome boundaries. H1: **train 46,584 / val 3,310 / test 2,172 windows** (same for 9f and
  10f; same for every architecture/mode). The 5-tuple batch is
  `(seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_teacher)`:
  `seq_x [B,32,enc_in]`, `seq_y [B,17,16]` (rows = the last 16 input bins + the next bin,
  target probabilities), marks = `[chrom_norm, date_norm]` (train-range normalised),
  `seq_x_teacher [B,32,9]`. The predicted bin of a window starting at `s` is row
  `s + seq_len`; the predicted set for a chromosome of length `L` is rows `[seq_len, L)`.
* **Soffritto** (full-chromosome protocol, matches the frozen-teacher validation): one
  sequence per chromosome in genomic order, zero initial hidden state, full-chromosome
  forward for val chr6 (all 3,342 rows) and test chr9 (all 2,204 rows). Selection/early
  stopping on val chr6 full-chromosome KL; test once. In addition, **window-matched** metrics
  are reported on rows `[seq_len:]` of each chromosome — exactly the target rows the windowed
  models predict (val 3,310 / test 2,172 rows) — so Soffritto can be compared like-for-like
  with the windowed architectures.
* **Objective / loss**: `KLDivLoss(reduction='batchmean')` between model log-probs
  `[B, pred_len, 16]` (or `[1, T, 16]` for Soffritto chunks) and target probabilities
  (`target_1..target_16`, rows sum to 1). Identical to `hic_hybrid`.
* **Metrics**: `compute_metrics_from_logp` imported directly from `hic_hybrid.exp` (same
  function object): `KL` (batchmean on log-probs; `KL_batchmean_rows` = accumulated
  per-predicted-row KL = selection metric), `MAE`, `MSE`, `RMSE`, mean per-row `SpearmanR`,
  mean `Wasserstein`, mean `KSstat`. Parity is asserted in `smoke_test.py` (identical dict,
  KL == manual `F.kl_div`, `kl_loss == hic_hybrid._kl_loss`).
* **Selection / early stopping**: best val chr6 KL (full metrics only at the end; the
  per-epoch validation pass computes KL only — same selection metric, scipy metrics are
  computed once on the reloaded best checkpoint). Improvement threshold `min_delta=1e-5`;
  patience per architecture (see §6). `best_model.pt` = best-val checkpoint; `last_model.pt` =
  last epoch. After training the best checkpoint is reloaded into a fresh model (strict
  `load_state_dict`) and val KL is re-computed (`val_reload_check_abs_delta`, 0.0 in all runs);
  then test chr9 is evaluated **once**. `cap_binding = (epochs_run == epochs)` and
  `best_epoch_is_last` are recorded.
* **No ground-truth target history anywhere**: the target tensor `seq_y` is used only as the
  loss target. It is **not an argument** of any model's forward (`WindowedMultiArch.forward`
  takes `batch_x, batch_x_mark, batch_x_teacher, batch_x_mark_dec`); `forward_batch` unpacks
  the 5-tuple and deliberately drops `seq_y`. Verified by perturbation: replacing `seq_y` with
  random values leaves predictions bit-identical in every arch/mode/feature setting.

---

## 3. Package layout

```
transofritto/multiarch_hic/
  README.md                  this file
  __init__.py
  paths.py                   paths (re-exports hic_hybrid.paths) + runs/_smoke/_bench dirs
  config.py                  repo-tuned defaults per arch, cond-head defaults, run-id helpers, suite_conditions()
  data.py                    build_window_data (hic_hybrid.build_datasets) + build_full_chrom_arrays (Soffritto)
  metrics.py                 re-exports hic_hybrid.exp.compute_metrics_from_logp; kl_loss
  teacher.py                 frozen teacher loading (TEACHER_REGISTRY) + teacher_prob_history
  cond.py                    TeacherHistoryConditioner (shared by iTransformer & PatchTST)
  models.py                  SoffrittoBiLSTM, WindowedMultiArch wrapper, build_* + materialize (LazyLinear)
  run_common.py              train/eval loops (windowed + Soffritto), checkpoints, scheduler
  record.py                  .ivmex record writer (run.json, notes.md, config/)
  train_multiarch.py         main CLI (single run)
  smoke_test.py              invariants + repo-equivalence + 14 tiny smoke trainings
  checks_repo_equivalence.py subprocess helper: plain-mode equality vs repo models (+ repo bugs)
  bench_speed.py             full-epoch speed benchmark + wall-time estimates
  bench_batch.py             batch-size (128/256/512) + 2-process concurrency benchmark
  tune_autoformer.py         validation-only (val chr6, no test split built) Autoformer tuning trials
  run_suite.sh               42-run resumable launcher (caffeinate -dimsu)
  summarize.py               paired aggregation (mean±sd, Δ10f−9f, Δteacher−plain, vs teacher)
  cores/
    autoformer/  Embed.py, AutoCorrelation.py, Autoformer_EncDec.py (vendored), model.py (AutoformerHIC)
    itransformer/ layers.py (vendored subset), model.py (iTransformerHIC)
    patchtst/    PatchTST_layers.py, RevIN.py, PatchTST_backbone.py (vendored), model.py (PatchTSTHIC)
```

`cores/*` are vendored copies of the repo's genomic model code with package-relative imports;
modifications are marked `[multiarch_hic]` in the source and listed in §4.

Outputs per run: `<project>/runs/multiarch_hic/<run_id>/` →
`best_model.pt`, `last_model.pt`, `metrics.json`, `config.json`, `data_meta.json`,
`scaler_stats.json`, `run_meta.json`, `test_predictions.npz` (`val_logp`, `val_y`,
`val_row_indices`, `test_logp`, `test_y`, `test_row_indices`), `train.log`, `run.json`.
Experiment record: `<project>/.ivmex/experiments/<run_id>/` → `run.json`, `notes.md`,
`config/resolved_config.json`, `config/command.txt`. Run ids in the suite:
`mh_<arch>_<9|10>f_<plain|teacher>_s<seed>` (e.g. `mh_patchtst_10f_teacher_s42`).

---

## 4. Architectures, configs and modifications

Common geometry: `seq_len=32, label_len=16, pred_len=1`, `c_out=16`, log-probs via
`LogSoftmax`. Optimizer: AdamW with each architecture's tuned `lr` / `weight_decay`, gradient
clip 1.0, **constant** LR schedule by default (`--lr_schedule cosine|warmup_cosine|step`
available). Windowed batch size **128** for all three transformers (repo defaults: 128 for
iTransformer, 512 for PatchTST/Autoformer; 128 is used uniformly for MPS memory safety and so
every windowed architecture has the same 363 optimizer steps/epoch on H1).

| arch | source (repo) | d_model | heads | layers | d_ff | other | lr | wd | batch | trainable params (9f/10f, plain; teacher) |
|---|---|---|---|---|---|---|---|---|---|---|
| soffritto | `soffritto/train_intra_cell_line.py` + frozen H1 hparams | hidden 64 | bi-LSTM | 4 | — | `fc=Linear(128,16)` | 1e-3 | 0.01 | chunk 32 bins | 338,448 / 338,960 |
| autoformer | `PatchTST_supervised/models/Autoformer.py` | 64 | 8 | enc 2, dec 1 | 1024 | `moving_avg 25, factor 5, dropout 0.0 (tuned; was 0.2474), embed_type 1, embed timeF, freq w, gelu` | 4.894e-4 | 5.555e-3 | 128 | 469,344 / 469,552 |
| itransformer | `iTransformer/model/iTransformer.py` | 256 | 2 | enc 2 | 2048 | `dropout 0.1572, factor 2, use_norm 0, class_strategy projection` | 4.952e-4 | 0.0 | 128 | 2,639,521 / 2,639,537; teacher 2,710,257 / 2,710,273 |
| patchtst | `PatchTST_supervised/models/PatchTST.py` | 64 | 8 | 2 | 1024 | `dropout 0.2474, fc_dropout 0.001834, head_dropout 0.006437, patch_len 8, stride 2, revin 0, decomposition 1, kernel_size 25, individual 0, norm BatchNorm` | 4.894e-4 | 5.555e-3 | 128 | 601,026 / 601,058; teacher 761,874 / 761,906 |

(PatchTST `_ScaledDotProductAttention.scale` is a fixed non-trainable parameter → 4 fewer
trainable than total parameters.) Teacher-history conditioning head (iTransformer &
PatchTST): `d_cond=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.0, max_len=32` (see §4.4).

### 4.1 Soffritto (`models.SoffrittoBiLSTM`)

Faithful Soffritto: `nn.LSTM(input_dim, hidden=64, num_layers=4, batch_first=True,
bidirectional=True) -> Linear(2*hidden, 16) -> LogSoftmax`. Module/parameter names
(`lstm.*`, `fc.*`) are identical to the frozen teacher implementation
(`hic_hybrid.model.SoffrittoTeacher`), so the frozen H1 checkpoint loads strictly into this
class and matches its output (max diff 9.5e-7 float32 noise; smoke check). Trained **from
scratch** (no teacher, plain mode only) for 9f and 10f (input_dim 9 / 10).

**Training semantics** (faithful to `repo/soffritto/train_intra_cell_line.py`): one
chromosome at a time in genomic order; chunks of `batch_size` bins (`--batch_size 32`
default; 64 allowed and benchmarked); the BiLSTM hidden state is carried across consecutive
chunks **within** a chromosome (detached between chunks = truncated BPTT) and **reset to
zeros at every chromosome**; each chunk is an unbatched sequence of length 32 (batch 1 with
`batch_first=True`, equivalent to the original 2-D unbatched call); loss
`KLDivLoss(batchmean)` over the chunk's 16-class log-probs vs target probs; one AdamW step
per chunk; chromosome order shuffled each epoch with the seeded RNG. Per epoch on H1:
47,224 train rows → 1,484 chunks (last chunk of a chromosome may be shorter) → 1,484 steps.
**Evaluation** runs a single full-chromosome forward per chromosome (length 3,342 / 2,204,
zero initial hidden) — the frozen-teacher prediction protocol; the per-epoch validation pass
computes the val chr6 full-chromosome KL only (0.2 s), full metrics are computed once at the
end (6.4 s for chr6).

### 4.2 Autoformer (`cores/autoformer/model.py::AutoformerHIC`)

Vendored from `repo/PatchTST/PatchTST_supervised/models/Autoformer.py` (+ `layers/Embed.py`,
`AutoCorrelation.py`, `Autoformer_EncDec.py`), same submodules/parameter names/forward
structure (verified: with `enc_in=dec_in=c_out=16`, train mode, dropout 0, strict state-dict
load and output `= log_softmax(repo output)` to 0.0 max abs diff). Modifications:

1. **Channel reconciliation (repo bug fix).** The repo `Model.forward` decomposes `x_enc`
   (`[B,32,enc_in]`) and feeds the result (enc_in channels) into the decoder which works in
   `dec_in` channels. With the genomic setting `enc_in=9/10, dec_in=c_out=16` the repo code
   raises `RuntimeError: Sizes of tensors must match ... Expected size 10 but got size 16`
   (reproduced in `checks_repo_equivalence.py --arch autoformer`). Fix: in **plain** mode a
   bias-free `enc2dec = Linear(enc_in, 16)` maps the encoder decomposition into decoder
   channel space (`None` when `enc_in == dec_in`, in which case the computation is identical
   to the repo code). The encoder itself is unchanged (`enc_in` inputs).
2. **LogSoftmax added** to the `[B,1,16]` output (the repo Autoformer returns raw decoder
   outputs; its training code uses `KLDivLoss` which expects log-probabilities, and the repo
   PatchTST/iTransformer genomic adaptations already apply `log_softmax`).
3. **MPS eval fix in the vendored `AutoCorrelation.py`**: `time_delay_agg_inference` had
   hard-coded `.cuda()` (crashes on CPU/MPS in eval; reproduced in the equivalence check) →
   `values.device`.
4. **MPS performance fixes (mathematically identical, same parameters/gradients)**:
   * `time_delay_agg_training` originally called `int(index[i])` (a device→host sync) inside a
     `top_k=17` loop and issued ~3 small kernels per delay (~15 ms fwd + ~30 ms fwd+bwd per
     call on MPS); the vendored version computes the same weighted sum of rolled values with
     one `torch.gather` + weighted sum over the `top_k` delays (`agg[b,h,c,l] = Σ_i
     w[b,i]·values[b,h,c,(l+d_i) mod L]`; forward diff 0.0, gradient diff ≤ 2.4e-7 vs the
     loop).
   * `1×1 Conv1d` (`conv1`/`conv2` in the encoder/decoder layers, 64→1024 / 1024→64) takes
     ~50 ms per call on MPS vs ~0.9 ms for the identical matmul; the vendored
     `Autoformer_EncDec.py` computes them with `F.linear(x, conv.weight.squeeze(-1), conv.bias)`
     using the same `nn.Conv1d` parameters (state dict unchanged).
   * Effect: Autoformer epoch 142.6 s → **21.3 s** (10f plain), repo-equivalence still 0.0.

**Teacher-history mode (`mode=teacher_history`)**: the decoder history series (which in the
original Autoformer is the last `label_len` steps of the encoder-input decomposition) is
replaced by the frozen teacher's probability trajectory: `history = teacher_probs[:,
-label_len:, :]` (`[B,16,16]`, 16 = `dec_in`), decomposed with the same `series_decomp`
(moving average 25) into seasonal/trend initialisations; the future step is padded with the
last history trend step (trend) and zeros (seasonal) — analogous to Autoformer's native
"mean trend + zero seasonal" padding. `dec_embedding -> decoder (auto-correlation self-attn,
cross-attn to encoder) -> projection` is unchanged, and the encoder still sees the 10/9
features. No `batch_y`.

### 4.3 iTransformer (`cores/itransformer/model.py::iTransformerHIC`)

Vendored from `repo/iTransformer/model/iTransformer.py` (+ layers subset `Embed.py`,
`Transformer_EncDec.py`, `SelfAttention_Family.py` without the unused Reformer/ProbAttention
code, so no `reformer_pytorch` dependency). Plain mode is structurally identical: inverted
variate tokens `DataEmbedding_inverted` (9/10 variate tokens + 2 mark tokens),
`Encoder` (2 layers, FullAttention `mask_flag=False`), `projector` → `feature_projection`
(`nn.LazyLinear(16)`, materialised by a dry forward before the optimizer is built) →
`LogSoftmax`; output `[B,1,16]`. Verified: strict state-dict load of the repo `Model` and
exact output equality (max abs diff 0.0 for 9f and 10f). The unused WaveletTokenizer code
path of the repo model (`use_wavelet=False` in every genomic run) is omitted.

**Teacher-history mode**: adds `cond.TeacherHistoryConditioner` (70,736 trainable params for
d_query=d_model=256). The encoder
output is unchanged; the bin-level *query* is the mean over the encoder's variate tokens
(`[B, d_model=256]`); it cross-attends the 17 teacher-history tokens (16 probability steps +
1 zero pad step) and a small linear projection produces a residual logit correction
`delta [B,16]` added to the base logits before `LogSoftmax`: `log_softmax(base_logits +
delta)`. The plain head is untouched.

### 4.4 PatchTST (`cores/patchtst/model.py::PatchTSTHIC`)

Vendored from `repo/PatchTST/PatchTST_supervised/models/PatchTST.py` (+
`layers/PatchTST_backbone.py`, `PatchTST_layers.py`, `RevIN.py`). Plain mode is structurally
identical (channel-independent patching `patch_len=8, stride=2` → 13 patches, `BatchNorm`,
2 encoder layers, `decomposition=1` with moving average 25 → residual + trend branches,
flatten head per variate → channel projection `Linear(10→16)`), with `log_softmax` over
`c_out=16`. The vendored backbone adds a `forward_with_repr()` method (no new parameters)
that also returns the pooled per-bin backbone representation; original `forward` unchanged.
Verified: strict state-dict load of the repo `Model` and exact output equality (max abs diff
0.0 for 9f and 10f).

**Teacher-history mode**: same `TeacherHistoryConditioner` design as iTransformer, with
`d_cond=64, n_heads=4, 1 layer`; the *query* is the pooled per-variate backbone
representation (mean over the 10 variates of the flattened encoder output per branch,
concatenated over the residual/trend branches: `2×d_model×patch_num`), which cross-attends
the 17 teacher-history tokens; the resulting zero-bias small-init projection is added as a
residual correction to the 16 logits before `LogSoftmax`. Patches, RevIN, decomposition and
the flatten head are unchanged. (Adds 160,848 trainable params for 10f, d_query = 2·head_nf = 1,664.)

### 4.5 Teacher-history tensor & why it is leak-free

```
teacher_logp  = frozen_Soffritto(x_teacher)          # [B, 32, 16] log-probs, torch.no_grad
teacher_probs = exp(teacher_logp)                    # [B, 32, 16] probabilities
teacher_hist  = concat(teacher_probs[:, -16:, :],    # last label_len=16 window steps
                       zeros(B, pred_len=1, 16))     # one zero pad step
               -> [B, 17, 16]
```

* `x_teacher` = `seq_x_teacher` = the 9 base columns of the window, z-scored with the
  train-chrom scaler (`teacher_scaling="standard"`); the 10th Hi-C column is never given to
  the teacher.
* The frozen teacher is `hic_hybrid.model.SoffrittoTeacher` loaded strictly from
  `hic_hybrid.paths.TEACHER_REGISTRY` (H1: `data/teachers/H1_intra_cell_line_model.pth`,
  hidden 64 / layers 4, 338,448 params, sha256 recorded in `run.json`), `requires_grad=False`
  and forced to `eval()` by `WindowedMultiArch.train()`.
* Identical semantics to the Informer `lstm-teacher` decoding mode of `hic_hybrid`: the
  decoder/head sees only teacher *predictions* for the last 16 input bins plus a zero pad for
  the predicted bin. No ground-truth target is fed anywhere.
* Difference vs Informer hybrid: Autoformer gets the history through its decoder
  initialisation (seasonal/trend decomposition); iTransformer and PatchTST get it through the
  shared cross-attention conditioning head (§4.3–4.4), because they are encoder-only and
  have no decoder history slot.
* **Perturbation check** (in `smoke_test.py`): perturbing `x_teacher` changes predictions only
  in `teacher_history` mode (|Δ| ≈ 1.0e-2 – 2.0e-1); in plain mode |Δ| = 0 exactly;
  perturbing `seq_y` gives |Δ| = 0 exactly in every mode/arch.

### 4.6 Bugs found in existing repo code (documented, fixed in the new package only)

| where | issue | handling |
|---|---|---|
| `PatchTST_supervised/models/Autoformer.py` | crashes for genomic `enc_in=10`/`dec_in=16` (decoder initialisation mixes enc_in and dec_in channels); returns raw logits while the repo trains with `KLDivLoss` | fixed in `cores/autoformer` (`enc2dec` projection in plain mode, `LogSoftmax`); repo file untouched |
| `PatchTST_supervised/layers/AutoCorrelation.py` | `time_delay_agg_inference` / `_full` hard-code `.cuda()` → eval crashes on CPU/MPS; training branch has per-delay device syncs and 17 small roll kernels | fixed in the vendored copy (`values.device`, single host transfer, vectorised gather) |
| `PatchTST_supervised/layers/Autoformer_EncDec.py` | 1×1 `Conv1d` is ~50× slower than the equivalent matmul on MPS | vendored copy computes the same linear map via `F.linear` with the conv parameters |
| `iTransformer/experiments/exp_long_term_forecasting.py`, `PatchTST_supervised/exp/exp_main.py` | build `dec_inp = cat([batch_y[:, :label_len], zeros])` (ground-truth target history) and pass it (and in one PatchTST branch also `batch_y`) to the model | not used: the new package has its own training loop; `seq_y` is never passed to any model (`WindowedMultiArch` has no `batch_y` argument, `forward_batch` drops it); tested by perturbation |
| `iTransformer` model `nn.LazyLinear` head | lazy params are created on first forward; an optimizer built before that would miss the head | `materialize_window_model()` runs a dry eval forward on real items before the optimizer is created |
| `soffritto/train_intra_cell_line.py` | original 2-D unbatched chunk input + 2-D hidden; checkpoint hparams; no val selection of best epoch by val chr6 beyond simple best tracking | re-implemented faithfully with explicit `batch_first=True` batch-1 chunks, hidden-carry documented (§4.1); checkpoint strict-load tested |

---

## 5. CLI — single run

```bash
PY=/opt/anaconda3/envs/sago/bin/python
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
export PYTHONPATH="$PWD/repo"

# windowed model, 10 features incl. Hi-C, teacher-history decoding, seed 42
$PY repo/transofritto/multiarch_hic/train_multiarch.py \
    --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode teacher_history \
    --seed 42 --epochs 200 --patience 35 \
    --run_id mh_patchtst_10f_teacher_s42

# plain, 9 features, iTransformer
$PY repo/transofritto/multiarch_hic/train_multiarch.py \
    --arch itransformer --n_features 9 --mode plain --seed 42 --run_id mh_itransformer_9f_plain_s42

# Soffritto full-chromosome BiLSTM (10 features = 9 + HiC)
$PY repo/transofritto/multiarch_hic/train_multiarch.py \
    --arch soffritto --n_features 10 --mode plain --seed 42 --epochs 250 --patience 40 \
    --run_id mh_soffritto_10f_plain_s42

# alternative Hi-C channel as 10th input
$PY repo/transofritto/multiarch_hic/train_multiarch.py \
    --arch autoformer --n_features 10 --hic_col HiC_eig50 --mode plain --run_id mh_autoformer_10f_eig50_plain_s42
```

Defaults: `--epochs`/`--patience`/`--batch_size`/`--lr`/`--weight_decay`/architecture
hyperparameters come from `config.py` (table §4); `--run_id` defaults to
`mh_<arch>_<nf>f_<plain|teacher>_s<seed>`, outputs to
`runs/multiarch_hic/<run_id>/`, record to `.ivmex/experiments/<run_id>/`
(`--runs_root`, `--exp_root`, `--run_dir`, `--exp_dir`, `--no_record` to override).
Smoke options: `--max_steps_per_epoch`, `--max_val_batches`, `--max_test_batches`
(windowed); `--max_chunks_per_epoch` (Soffritto).

Other commands:

```bash
# invariants + repo equivalence + 14 tiny smoke trainings (~100 s on M3 MPS)
$PY repo/transofritto/multiarch_hic/smoke_test.py            # -> runs/multiarch_hic/_smoke/

# speed benchmark (full epochs, ~18 min) + wall-time estimates
$PY repo/transofritto/multiarch_hic/bench_speed.py           # -> runs/multiarch_hic/_bench/
$PY repo/transofritto/multiarch_hic/bench_speed.py --recompute   # recompute estimates only

# batch-size (128/256/512) + 2-process concurrency benchmark (~8 min)
$PY repo/transofritto/multiarch_hic/bench_batch.py --batch_sizes 256 512 --include_teacher patchtst

# Autoformer validation-only tuning trials (val chr6 only; no test split built)
$PY repo/transofritto/multiarch_hic/tune_autoformer.py --trials all --epochs 55 --patience 10
# -> runs/multiarch_hic/_tune_autoformer/{TRIALS.md, trials_summary.json, <trial>/metrics_val_only.json}

# aggregate completed runs into paired tables
$PY repo/transofritto/multiarch_hic/summarize.py --runs_root runs/multiarch_hic
# -> runs/multiarch_hic/SUMMARY.md + summary.json
```

---

## 6. Epoch budgets (long-budget defaults) & speed benchmark

Previous runs used 10–15 epochs (transformers/hybrid) or 100 epochs (GAT) / up to 300 (GAT
rerun). This package defaults to long budgets (within-architecture identical for all
conditions and seeds; `--epochs`/`--patience` override):

| arch | epochs | patience |
|---|---|---|
| Soffritto | 200 | 30 |
| Autoformer | 150 | 25 |
| iTransformer | 150 | 25 |
| PatchTST | 100 | 20 |

Best-val chr6 checkpoint, `cap_binding` and `best_epoch_is_last` are recorded in
`metrics.json` so the Lead can see whether the cap was binding. Batch size stays **128** for
all windowed archives (and chunk 32 for Soffritto) — see §6.3 for why 256/512 and
2-process concurrency were not adopted.

### 6.1 Measured speed — H1, Apple M3 (8-core, 16 GB unified memory), MPS, torch 2.6.0

Full real epoch = 363 optimizer steps (46,584 train windows, batch 128) for the windowed
models; 1,484 chunk steps (chunk 32) / 747 (chunk 64) over all 21 train chromosomes for
Soffritto. `val KL-only` is the per-epoch validation pass (what training runs each epoch);
`val full-metrics` is the extra scipy metrics cost paid once at the end.
Source: `runs/multiarch_hic/_bench/SPEED_BENCHMARK.md` / `speed_benchmark.json`.

| arch | nf | mode | epoch s | ms/step | val KL-only s | val full-metrics s | MPS driver peak MB | peak RSS MB | trainable params |
|---|---|---|---|---|---|---|---|---|---|
| autoformer | 10 | plain | 21.29 | 57.5 | 0.89 | 2.28 | 1198.8 | 826.4 | 469,552 |
| autoformer | 9 | plain | 21.14 | 57.3 | 0.73 | 2.27 | 1229.4 | 910.6 | 469,344 |
| autoformer | 10 | teacher_history | 23.25 | 63.0 | 0.88 | 2.49 | 1285.7 | 970.9 | 469,552 |
| autoformer | 9 | teacher_history | 23.19 | 62.8 | 0.87 | 2.45 | 1273.8 | 1028.9 | 469,344 |
| itransformer | 10 | plain | 15.57 | 41.9 | 0.38 | 1.97 | 1274.5 | 1150.2 | 2,639,537 |
| itransformer | 9 | plain | 15.53 | 41.9 | 0.37 | 1.95 | 1223.2 | 1206.0 | 2,639,521 |
| itransformer | 10 | teacher_history | 18.88 | 50.9 | 0.57 | 2.19 | 1317.6 | 1337.0 | 2,710,273 |
| itransformer | 9 | teacher_history | 18.88 | 50.9 | 0.52 | 2.21 | 1317.7 | 1359.1 | 2,710,257 |
| patchtst | 10 | plain | 60.66 | 164.3 | 1.21 | 2.74 | 2286.2 | 1489.8 | 601,058 |
| patchtst | 9 | plain | 54.68 | 147.9 | 1.09 | 2.66 | 2286.8 | 1551.5 | 601,026 |
| patchtst | 10 | teacher_history | 63.57 | 173.1 | 1.42 | 3.03 | 2444.9 | 1585.9 | 761,906 |
| patchtst | 9 | teacher_history | 57.60 | 156.9 | 1.27 | 2.93 | 2378.9 | 1605.3 | 761,874 |
| soffritto | 10 | plain (chunk 32, 1484 steps) | 26.63 | 17.9 | 0.20 | 6.37 | 2233.6 | 1884.4 | 338,960 |
| soffritto | 9 | plain (chunk 32, 1484 steps) | 26.08 | 17.6 | 0.18 | 6.37 | 2237.9 | 1977.5 | 338,448 |
| soffritto | 10 | plain (chunk 64, 747 steps) | 15.02 | 20.1 | 0.17 | 6.37 | 2240.5 | 2075.4 | 338,960 |
| soffritto | 9 | plain (chunk 64, 747 steps) | 15.22 | 20.4 | 0.17 | 6.39 | 2242.8 | 2117.2 | 338,448 |

Notes: 9f vs 10f cost is nearly identical (≤ 3% for Autoformer, < 1% for iTransformer;
PatchTST 9f is ~10% faster — noise/allocation). All peak memory well within 16 GB (max
driver-allocated 2.44 GB, max RSS 2.12 GB) → batch 128 / chunk 32 need no reduction. MPS
first step is slow (warm-up), so epochs are warmed up before timing. `teacher_history` adds
the frozen teacher forward (~1.3 ms/step) + conditioning head: iTransformer +21%, Autoformer
+9%, PatchTST +4%. **Soffritto chunk 64** is 1.8× faster per epoch but halves the optimizer
steps per epoch; at equal number of updates it is not faster (~375–500 epochs would be
needed), so **chunk 32 is kept as the default/recommended** (faithful to the original
Soffritto recipe and the frozen teacher's training).

### 6.2 Chosen budgets and worst-case wall time

Per-run time = `epochs × (epoch_sec + val_KL_sec)` (cap binding, i.e. no early stopping;
early stopping with the stated patience can only reduce it). Per-arch epoch cost uses the
slowest measured condition (teacher_history 10f).

| arch | epochs | patience | epoch cost incl. val (s) | per run (worst case) | runs (3 seeds) | arch total (worst case) |
|---|---|---|---|---|---|---|
| iTransformer | 150 | 25 | 19.45 | 48.6 min (0.81 h) | 12 | **9.72 h** |
| Autoformer | 150 | 25 | 24.13 | 60.3 min (1.01 h) | 12 | **12.06 h** |
| Soffritto (chunk 32) | 200 | 30 | 26.83 | 89.4 min (1.49 h) | 6 | **8.94 h** |
| PatchTST | 100 | 20 | 64.99 | 108.3 min (1.81 h) | 12 | **21.66 h** |
| **total (42 runs)** | | | | | **42** | **≈ 52.4 h** |

**Seed-42 stage (14 conditions, 1 seed):** worst case 2×1.49 + 4×1.01 + 4×0.81 + 4×1.81 ≈
**17.5 h** (mean-condition ≈ 16.5 h). The full 42-run suite at these budgets ≈ 52.4 h
worst case (~49 h mean-condition). Early stopping on val chr6 KL (patience 20–30) cuts runs
that plateau; runs where the cap is binding cost the full amount. The suite still does not
fit "a few hours" → run staged in the background (`--seeds 42` first, then 43/44; or
`--archs` per architecture). Runs are strictly sequential: one MPS process at a time, peak
memory ≤ 2.5 GB MPS driver + ≤ 2.1 GB RSS.

### 6.3 Batch-size and concurrency benchmark (why batch 128 / sequential)

`bench_batch.py` (results: `_bench/BATCH_BENCH.md`, `batch_bench.json`), full real epochs,
plain 10f, batch-128 baseline from §6.1:

| arch | batch 128 (s/epoch) | batch 256 (s/epoch, MPS peak MB) | batch 512 (s/epoch, MPS peak MB) | decision |
|---|---|---|---|---|
| Autoformer | 21.29 | 19.47 (1207 MB) | 19.22 (2441 MB) | **keep 128** (≤ 10% gain; changing batch halves steps/epoch & doubles effective batch with unchanged lr/tuned config) |
| iTransformer | 15.57 | 14.05 (1184 MB) | 13.55 (1218 MB) | **keep 128** (≤ 13% gain, same tradeoff) |
| PatchTST | 60.66 | 68.60 (4350 MB) | 68.48 (7424 MB) | **keep 128** (larger batch is 13% *slower*; memory 4.4–7.7 GB) |

PatchTST teacher_history at 256 / 512: 72.9 s / 71.5 s per epoch, 4429 / 7741 MB MPS peak.
Memory fits at all batch sizes tested, but no batch size gives a large (>15%) speed-up and
larger batches would change training dynamics (half the optimizer steps per epoch at the
same constant LR) — so batch 128 is kept for every windowed architecture (and chunk 32 for
Soffritto). 9f/10f/teacher_history all use the same batch.

**Concurrency:** two identical iTransformer plain-10f full-epoch workers (batch 128) run
sequentially vs simultaneously: sequential wall 41.9 s (2×21 s incl. ~5 s data-load startup
each; epoch 15.6 s), concurrent wall 35.3 s; each concurrent epoch took **28.4 s** instead of
15.6 s. Steady-state throughput gain is only ~1.1× (startup overlap explains the rest) —
i.e. mostly contention on the single MPS GPU. Concurrency is therefore **not used**; the
suite runs one process at a time (also safest for 16 GB unified memory).

---

## 7. Smoke + invariant + repo-equivalence results (this package, H1, M3 MPS)

Full report: `runs/multiarch_hic/_smoke/SMOKE_REPORT.md`, machine-readable
`smoke_invariants.json`, `smoke_runs.json`; 14 smoke runs under
`runs/multiarch_hic/_smoke/multiarch_smoke_*` with records in
`.ivmex/experiments/multiarch_smoke_*`. All sections **PASS**.

* **Data invariants**: window counts identical for 9f/10f = train 46,584 / val 3,310 / test
  2,172 (and equal to `hic_hybrid.build_datasets` item-for-item, same scaler stats, same
  teacher scaler); scaler equals the train-chrom-only recomputation and differs from an
  all-row or val-only fit; 10th Hi-C column: raw train std 0.997 (nonzero), transformed train
  mean 1.9e-9, std 1.0, val mean 0.015 (train stats applied); Soffritto full-chrom arrays use
  the same scaler; Soffritto window-matched rows == windowed target row indices.
* **Model invariants** (12 arch × mode × 9f/10f on MPS): forward `(4,1,16)`, finite loss,
  log-prob normalisation error ≤ 2.4e-7; teacher-history tensor `== exp(teacher(x_teacher))`
  last 16 steps + zero pad exactly; teacher frozen and stays `eval()` after `model.train()`;
  `batch_y` perturbation → max |Δ| = **0.0** in every setting; `x_teacher` perturbation →
  max |Δ| = 0.0 (plain) / 9.8e-3 – 1.99e-1 (teacher_history); checkpoint save→fresh
  model→strict reload output diff = **0.0** on CPU and MPS for all 12 conditions; metric
  parity with `hic_hybrid` exact (same function object, KL == manual batchmean,
  `kl_loss` == `hic_hybrid._kl_loss` diff 0.0).
* **Soffritto invariants**: strict load of the frozen H1 teacher ckpt into
  `SoffrittoBiLSTM` and identical output (max diff 9.5e-7 float32); zero-hidden equals fresh
  forward (0.0); 10f forward `(1,128,16)` normalised; hidden carry changes the second chunk
  (0.026) — carry semantics active; full-chrom eval finite; window-matched rows = 3310 = L6−32.
* **Repo equivalence** (subprocess per arch): plain `iTransformerHIC` == repo
  `iTransformer.Model` (strict load, max abs diff **0.0**, 9f & 10f); plain `PatchTSTHIC` ==
  repo `models.PatchTST.Model` (strict load, **0.0**, 9f & 10f); Autoformer: repo
  `enc_in=10/dec_in=16` crash reproduced, repo eval `.cuda()` crash reproduced, and where the
  repo code works (`enc_in=dec_in=c_out=16`, train mode, dropout 0) our
  `AutoformerHIC` strict-loads its state dict and equals `log_softmax(repo output)` (diff 0.0)
  while ours also runs for enc_in=9/10 → `[3,1,16]` normalised.
* **Smoke training runs** (2 epochs × ≤ 4 steps/epoch / ≤ 8 chunks, val/test on 2-batch
  subsets; **plumbing only, not performance numbers**): all 14 conditions completed
  (`status=completed`, finite val/test KL, `val_reload_check_abs_delta = 0.0`), 3.7–5.6 s wall
  each for windowed models, 14 s for Soffritto; records written.
* **Soffritto learning sanity** (`multiarch_smoke_soffritto_9f_4epochs_s42`, 4 **full**
  epochs, 9f, seed 42, 115 s): val chr6 full-chrom KL 0.05103 at epoch 4 (still improving),
  test chr9 full-chrom KL **0.04746** (Sp 0.9237; window-matched 0.04733) — after only 4 of
  250 epochs it is already approaching the frozen teacher anchor (chr6 0.03687 / chr9
  0.03883). The anchor is for the full 250-epoch runs to confirm; the plumbing and learning
  dynamics are validated.

---

## 8. Launching the full suite

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
mkdir -p runs/multiarch_hic/_suite_logs
nohup bash repo/transofritto/multiarch_hic/run_suite.sh \
    > runs/multiarch_hic/_suite_logs/nohup.log 2>&1 &
```

* `run_suite.sh` re-execs itself under `caffeinate -dimsu` (keeps the Mac awake), sets
  `PYTHONPATH=<repo>`, runs the 42 runs sequentially in order soffritto → autoformer →
  itransformer → patchtst (9f/10f, plain/teacher, seeds 42/43/44), skips any run whose
  `runs/multiarch_hic/<run_id>/metrics.json` already exists (resumable), writes each run's
  stdout to `runs/multiarch_hic/_suite_logs/<run_id>.out` and the driver log to
  `runs/multiarch_hic/_suite_logs/suite_driver.log`, records the exact command in
  `_suite_logs/<run_id>.command.txt`, and at the end runs `summarize.py`.
* Staged/filtered launch: `--archs "itransformer autoformer soffritto"`, `--seeds "42"`,
  `--run_id mh_itransformer_10f_plain_s42`, `--epochs 100`, `--patience 20`,
  `--dry_run` (prints the 42 commands without running), `--runs_root`, `--exp_root`,
  `--hic_col HiC_eig50`.
* Expected outputs: `runs/multiarch_hic/mh_<arch>_<nf>f_<plain|teacher>_s<seed>/` (metrics,
  checkpoints, predictions, logs), `.ivmex/experiments/mh_*/` records, and after completion
  `runs/multiarch_hic/SUMMARY.md` + `summary.json` (paired tables: mean±sd across seeds,
  Δ 10f−9f per seed with better-count, Δ teacher_history−plain, vs frozen-teacher reference;
  Soffritto window-matched table). Re-run `summarize.py` any time for partial results.

---

## 9. Caveats

* **MPS**: float32 only; nondeterministic kernels (reload check is exact for the same
  device/state, but two training runs with the same seed are not guaranteed bit-identical
  across MPS runs — seed-controlled init/shuffle/dropout, no bit-exact reproduction claim).
  First step of each run is slow (warm-up); timings are steady-state full epochs.
* **Protocol differences**: the frozen teacher reference (chr6 0.03687 / chr9 0.03883) and
  Soffritto use the full-chromosome protocol (whole chromosome as one sequence, all rows);
  the windowed models (Autoformer/iTransformer/PatchTST) see 32-bin windows and predict one
  bin on the same target rows (`[32:]` per chromosome). Soffritto's window-matched metrics
  bridge the comparison, but windowed vs full-chromosome remain different input protocols.
* **5-tuple batch vs 4-tuple repo code**: the new loop always passes `seq_x_teacher` (9 cols)
  and marks; repo models that ignore `x_dec`/`x_mark_dec` are unaffected. The repo's
  `dec_inp` from `batch_y` is not used (see §4.6).
* **PatchTST cost** dominates the suite wall time (≈ 3.6 h/run at 200 epochs) because the
  tuned config runs 10 variate sequences × 2 decomposition branches × 2 layers with `d_ff=1024`
  and dropout 0.247 per 128-window step on MPS; it is intrinsic to the repo-tuned config (not
  an implementation artefact — see §6.1 note on where the time goes: 4 transformer layers
  over 1,280 sequences + ff dropout on 17M activations per layer).
* A previous 4-epoch Soffritto run shows the retraining recipe learns quickly; no claim is
  made here about final 200/250-epoch performance — that is what the suite will measure.
* Early stopping: improvements must exceed `min_delta=1e-5` on val chr6 KL; a plateau of
  `patience` epochs stops the run. Best-val checkpoint selection means test chr9 is never
  used for any decision.
* `HiC` is the primary channel (hic_eig100); `HiC_eig50`, `HiC_eig250`, `HiC_locoe50` are
  available via `--hic_col` (10f only) with no other change. H9/HCT116/mESC/mNPC CSVs have
  the same columns; the suite defaults to H1 (`--cell`).

---

## 10. H1 results — 3-seed suite (seeds 42, 43, 44; 2026-12-23/24)

**Run matrix (36 runs).** `soffritto`: 9f/10f plain × seeds 42/43/44 (6 runs).
`autoformer` / `itransformer` / `patchtst` each: 9f plain × 3, 10f plain × 3, 10f
teacher_history × 3, **9f teacher_history × seed 42 only** (10 runs each; the 9f
teacher_history conditions are a supplementary seed-42 datapoint — the teacher-history
comparison is 10f teacher vs 10f plain over 3 seeds). Seeds 43/44 (22 runs; skip flag
`run_suite.sh --seeds "43 44" --skip_teacher_9f`) ran 21:19:13 → 08:57:18 = 11 h 38 min,
all rc=0, 0 failures; seed-42 runs took 7 h 01 min + 47 min tuned Autoformer re-run.
Configs/protocol identical to seed 42: tuned Autoformer (dropout 0.0, §4.2/§10 below),
budgets Soffritto 200/30, Autoformer 150/25, iTransformer 150/25, PatchTST 100/20, batch
128 / chunk 32, honest protocol (val chr6 selection, chr9 test once), `HiC` = eig100.
Verified: 36 run dirs, 36 `metrics.json`, 36 `.ivmex/experiments/mh_*/` records
(`status=completed`, reload Δ = 0.0, no NaN), **cap binding 0/36** (every run early-stopped
on patience). New runs recorded at commit `2e5cd26` (`dirty=false`).

### 10.1 3-seed results (mean ± sample sd; 9f teacher = seed 42 only)

| arch | nf | mode | n | val chr6 KL | val Sp | test chr9 KL | test Sp | test MAE | best ep | epochs run | cap binding |
|---|---|---|---|---|---|---|---|---|---|---|---|
| soffritto | 9 | plain | 3 | 0.03932 ± 0.00102 | 0.9391 | 0.04096 ± 0.00219 | 0.9288 | 0.00995 | 14.7 | 44.7 | 0/3 |
| soffritto | 10 | plain | 3 | 0.03887 ± 0.00098 | 0.9402 | 0.04073 ± 0.00171 | 0.9309 | 0.00996 | 16.0 | 46.0 | 0/3 |
| autoformer | 9 | plain | 3 | 0.17509 ± 0.01567 | 0.8101 | 0.20257 ± 0.03696 | 0.7724 | 0.02497 | 10.0 | 35.0 | 0/3 |
| autoformer | 9 | teacher_history *(s42 only)* | 1 | 0.15666 ± 0.00000 | 0.8303 | 0.16762 ± 0.00000 | 0.7990 | 0.02275 | 3.0 | 28.0 | 0/1 |
| autoformer | 10 | plain | 3 | 0.16551 ± 0.01135 | 0.8126 | 0.17713 ± 0.00451 | 0.7884 | 0.02355 | 8.3 | 33.3 | 0/3 |
| autoformer | 10 | teacher_history | 3 | 0.15972 ± 0.03212 | 0.8233 | 0.16017 ± 0.02796 | 0.8134 | 0.02229 | 7.0 | 32.0 | 0/3 |
| itransformer | 9 | plain | 3 | 0.06682 ± 0.00078 | 0.9113 | 0.08156 ± 0.00280 | 0.8836 | 0.01462 | 43.3 | 68.3 | 0/3 |
| itransformer | 9 | teacher_history *(s42 only)* | 1 | 0.06225 ± 0.00000 | 0.9209 | 0.06504 ± 0.00000 | 0.9027 | 0.01317 | 29.0 | 54.0 | 0/1 |
| itransformer | 10 | plain | 3 | 0.07018 ± 0.00225 | 0.9084 | 0.09155 ± 0.00277 | 0.8726 | 0.01545 | 32.3 | 57.3 | 0/3 |
| itransformer | 10 | teacher_history | 3 | 0.06005 ± 0.00095 | 0.9229 | 0.06454 ± 0.00123 | 0.9033 | 0.01303 | 42.3 | 67.3 | 0/3 |
| patchtst | 9 | plain | 3 | 0.08358 ± 0.00054 | 0.8778 | 0.08695 ± 0.00105 | 0.8510 | 0.01486 | 25.7 | 45.7 | 0/3 |
| patchtst | 9 | teacher_history *(s42 only)* | 1 | 0.06002 ± 0.00000 | 0.9237 | 0.06391 ± 0.00000 | 0.9037 | 0.01295 | 41.0 | 61.0 | 0/1 |
| patchtst | 10 | plain | 3 | 0.08264 ± 0.00125 | 0.8790 | 0.08527 ± 0.00121 | 0.8533 | 0.01474 | 24.0 | 44.0 | 0/3 |
| patchtst | 10 | teacher_history | 3 | 0.05851 ± 0.00016 | 0.9233 | 0.06428 ± 0.00090 | 0.9022 | 0.01307 | 36.7 | 56.7 | 0/3 |

Soffritto window-matched (same target rows as the windowed models): 9f val 0.03926 ± 0.00104 / test 0.04100 ± 0.00227; 10f val 0.03870 ± 0.00090 / test 0.04078 ± 0.00168.

### 10.2 Paired Δ 10f(+HiC) − 9f (negative = 10f better; paired on identical seeds)

Plain conditions: 3 paired seeds. Teacher conditions: seed 42 only (9f teacher_history is seed-42 only) — indicative, n=1.

| arch | group | paired seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| soffritto | plain | [42, 43, 44] | [0.001148, -0.001778, -0.000706] | -0.00045 ± 0.00148 | 2/3 | [0.000403, 0.001144, -0.002213] | -0.00022 ± 0.00176 | 1/3 |
| autoformer | plain | [42, 43, 44] | [0.013897, -0.030685, -0.011956] | -0.00958 ± 0.02239 | 2/3 | [0.01225, -0.069752, -0.018823] | -0.02544 ± 0.04140 | 2/3 |
| autoformer | teacher_history | [42] | [-0.02532] | -0.02532 ± 0.00000 | 1/1 | [-0.029243] | -0.02924 ± 0.00000 | 1/1 |
| itransformer | plain | [42, 43, 44] | [0.002517, 0.006272, 0.001286] | +0.00336 ± 0.00260 | 0/3 | [0.006373, 0.009616, 0.013973] | +0.00999 ± 0.00381 | 0/3 |
| itransformer | teacher_history | [42] | [-0.001112] | -0.00111 ± 0.00000 | 1/1 | [0.000916] | +0.00092 ± 0.00000 | 0/1 |
| patchtst | plain | [42, 43, 44] | [-0.002228, -0.00119, 0.000602] | -0.00094 ± 0.00143 | 2/3 | [-0.002204, -0.003137, 0.000299] | -0.00168 ± 0.00178 | 2/3 |
| patchtst | teacher_history | [42] | [-0.001521] | -0.00152 ± 0.00000 | 1/1 | [0.000247] | +0.00025 ± 0.00000 | 0/1 |

### 10.3 Paired Δ teacher_history − plain (negative = teacher better)

10f rows: 3 paired seeds (the primary teacher-history comparison). 9f rows: seed 42 only.

| arch | nf | paired seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |
|---|---|---|---|---|---|---|---|---|
| autoformer | 10f | [42, 43, 44] | [-0.046761, 0.032234, -0.002839] | -0.00579 ± 0.03958 | 2/3 | [-0.042258, 0.019655, -0.028277] | -0.01696 ± 0.03247 | 2/3 |
| autoformer | 9f | [42] | [-0.007544] | -0.00754 ± 0.00000 | 1/1 | [-0.000764] | -0.00076 ± 0.00000 | 1/1 |
| itransformer | 10f | [42, 43, 44] | [-0.007629, -0.013382, -0.009375] | -0.01013 ± 0.00295 | 3/3 | [-0.022472, -0.029842, -0.028732] | -0.02702 ± 0.00397 | 3/3 |
| itransformer | 9f | [42] | [-0.004] | -0.00400 ± 0.00000 | 1/1 | [-0.017015] | -0.01701 ± 0.00000 | 1/1 |
| patchtst | 10f | [42, 43, 44] | [-0.022757, -0.024624, -0.025019] | -0.02413 ± 0.00121 | 3/3 | [-0.02005, -0.019788, -0.023121] | -0.02099 ± 0.00185 | 3/3 |
| patchtst | 9f | [42] | [-0.023464] | -0.02346 ± 0.00000 | 1/1 | [-0.022501] | -0.02250 ± 0.00000 | 1/1 |

### 10.4 Verdicts

* **Hi-C as 10th input — no seed-robust gain for any architecture/mode.**
  iTransformer plain is the only consistent effect and it is **negative**: val +0.00336 ±
  0.00260 (0/3 seeds better), test +0.00999 ± 0.00381 (0/3). PatchTST plain is tiny and
  within noise (val −0.00094 ± 0.00143, 2/3; test −0.00168 ± 0.00178, 2/3). Soffritto is
  null (val −0.00045 ± 0.00148, 2/3; test −0.00022 ± 0.00176, 1/3). Autoformer plain mean
  favours 10f but with 4–5× larger seed spread (val −0.00958 ± 0.02239; test −0.02544 ±
  0.04140; 2/3) and Autoformer's own noise — not established. Teacher-condition Δ is
  seed-42-paired only (n=1, see table).
* **LSTM teacher history — robust gain for iTransformer and PatchTST (10f, 3 seeds).**
  iTransformer val −0.01013 ± 0.00295 (3/3), test −0.02702 ± 0.00397 (3/3); PatchTST val
  −0.02413 ± 0.00121 (3/3), test −0.02099 ± 0.00185 (3/3). Autoformer: val −0.00579 ±
  0.03958 (2/3), test −0.01696 ± 0.03247 (2/3) — seed 43 flips sign, so a weak/noisy trend,
  not established at n=3.
* **Best overall: Soffritto (full-chromosome BiLSTM, retrained from scratch)** — 9f val
  0.03932 ± 0.00102 / test 0.04096 ± 0.00219; 10f val 0.03887 ± 0.00098 / test 0.04073 ±
  0.00171 → matches the frozen teacher (0.03687 / 0.03883) within 1.07× / 1.05× (9f) and
  1.05× / 1.05× (10f); the 3-seed anchor confirms the retraining recipe.
* **Best windowed: PatchTST 10f teacher_history** val 0.05851 ± 0.00016 / test 0.06428 ±
  0.00090 (1.59× / 1.66× frozen teacher); **iTransformer 10f teacher_history** val 0.06005
  ± 0.00095 / test 0.06454 ± 0.00123 (1.63× / 1.66×); PatchTST 9f teacher (s42) val 0.06002
  / test 0.06391; best plain windowed: iTransformer 9f plain val 0.06682 ± 0.00078 / test
  0.08156 ± 0.00280. Soffritto beats every windowed model; windowed models are 1.6–5.2× the
  frozen teacher's error.
* **Autoformer (tuned, dropout 0.0) caveat** — usable but the weakest and noisiest
  architecture: val sd 0.011–0.032, test sd 0.0045–0.037; 3-seed val 0.156–0.175 / test
  0.160–0.203 (4.1–5.2× frozen teacher, ~2.5–3.2× worse than PatchTST/iTransformer
  teacher_history). Best checkpoints are at epochs 2–13, runs early-stop after late
  val/train rises (max train KL 0.3–8.2 in seeds 43/44; 31.5 in 9f teacher s42; the
  superseded default-config runs diverged to 1e2–1e4). Selection is on val chr6 KL with the
  best checkpoint saved pre-divergence, so all reported numbers use valid checkpoints; a
  fully stable Autoformer would need an LR schedule/decay or lower lr. Tuning (19 val-chr6
  trials, no test built) is in `_tune_autoformer/TRIALS.md`; the original failed-default
  Autoformer runs/records are archived under `_superseded_autoformer_default/`.
* **Budgets**: cap binding 0/36 — the long budgets were sufficient; best epochs Soffritto
  12–17, Autoformer 2–13, iTransformer 26–60, PatchTST 7–52; epochs run 27–85.

**Caveats**: n = 3 seeds (paired Δs are mean ± sd and better-counts, not formal significance
tests); 9f teacher_history is seed-42 only; Autoformer tuning was val-chr6-only, single-seed
(42); frozen teacher/Soffritto use the full-chromosome protocol while windowed models use
32-bin windows (Soffritto window-matched metrics bridge this); H1 only, `HiC` = eig100; no
other cells or eig50 run. Full tables: `runs/multiarch_hic/MULTISEED_REPORT.md`,
`SUMMARY.md`, `summary.json` (`SEED42_REPORT.md` is the seed-42 snapshot).
