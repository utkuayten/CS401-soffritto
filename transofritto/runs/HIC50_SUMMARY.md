# HIC50_SUMMARY — H1 reruns with the NATIVE 50 kb Hi-C channel (`HiC_eig50`)

Generated 2026-12-22 12:42:08 by `repo/GAT/hic_gat/make_hic50_summary.py` from saved `metrics.json` files (never from memory). Companion to `runs/GAT_HIC_SUMMARY.md` (which covers the 100 kb `HiC` = `hic_eig100` experiments). Branch `hic-integration` (not pushed).

## 0. TL;DR

- **What changed:** the 10th Hi-C node/encoder feature is now the **native 50 kb** compartment eigenvector `HiC_eig50` (= `hic_eig50`, A/B eigenvector computed at 50 kb bins, z-scored genome-wide, masked bins 0.0; 51,685 valid / 1,085 masked bins of 52,770) instead of `HiC` = `hic_eig100`, which was computed at 100 kb and repeated over each pair of 50 kb rows (adjacent-row identical fraction: eig100 0.51 vs eig50 0.02). Feature stats (H1, all 52,770 rows): mean -0.0040, sd 0.9892, min -1.911, max 2.436; r(eig50, eig100) = 0.958, r(eig50, 2-stage) = 0.720, r(eig50, eig250) = 0.949. Existing columns/files untouched.
- **Only H1 was rerun** (both models, 3 seeds 42/43/44, identical configs to the earlier paired runs); no other cells were run.
- **Verdict (details in §3):** Native 50 kb Hi-C (`HiC_eig50`) shows **no consistent improvement on both splits for both models**: the gain over the 9-feature baseline (or over the 100 kb eig100 channel) is, where present, limited to one model/split and/or not consistent across seeds — see the per-comparison lines in this section.

## 1. GATxSoffritto (GATv2 + BiLSTM) — H1, honest protocol

Protocol: train chr1–22 \ {6,9}, `StandardScaler` fit on train chroms only, best checkpoint & early stopping on **val chr6** (patience 20, min_delta 1e-5), **test chr9** evaluated once after training with the best checkpoint; architecture/optimizer identical to `runs/GAT_HIC_SUMMARY.md` (gat_hidden 8, heads 2, lstm_hidden 64, 2 layers, dropout 0.10, hops 1/2/4, lr 1e-3, wd 1e-6, epochs **100 cap**, AdamW 1 step/epoch, MPS, PyG GATv2Conv).

### GAT 9f — no-Hi-C (9 features)

| seed | run_id | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_9f_seed42` | 0.05439 | 0.9209 | 0.05426 | 0.9028 | 100 | 100 | 608.3 | 3.7e-10 |
| 43 | `gat_hic_h1_9f_seed43` | 0.05629 | 0.9199 | 0.05816 | 0.8999 | 99 | 100 | 611.4 | 2.1e-09 |
| 44 | `gat_hic_h1_9f_seed44` | 0.05826 | 0.9184 | 0.05795 | 0.8985 | 100 | 100 | 613.5 | 1.7e-09 |
| **mean ± sd** | n=3 | **0.05632 ± 0.00193** | 0.91976 ± 0.00126 | **0.05679 ± 0.00219** | 0.90042 ± 0.00220 | | | | |

### GAT 10f — +HiC (eig100, 100 kb — old primary)

| seed | run_id | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_seed42` | 0.05571 | 0.9226 | 0.05620 | 0.9030 | 98 | 100 | 613.7 | 2.8e-09 |
| 43 | `gat_hic_h1_10f_seed43` | 0.05827 | 0.9207 | 0.05468 | 0.9042 | 100 | 100 | 615.5 | 3.8e-09 |
| 44 | `gat_hic_h1_10f_seed44` | 0.05998 | 0.9189 | 0.05551 | 0.9018 | 100 | 100 | 615.5 | 3.9e-09 |
| **mean ± sd** | n=3 | **0.05799 ± 0.00215** | 0.92076 ± 0.00183 | **0.05546 ± 0.00076** | 0.90298 ± 0.00119 | | | | |

### GAT 10f_eig50 — +HiC_eig50 (NATIVE 50 kb)

| seed | run_id | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_eig50_seed42` | 0.05526 | 0.9214 | 0.05682 | 0.9013 | 97 | 100 | 616.2 | 3.1e-09 |
| 43 | `gat_hic_h1_10f_eig50_seed43` | 0.05926 | 0.9181 | 0.05713 | 0.9004 | 99 | 100 | 608.1 | 2.5e-09 |
| 44 | `gat_hic_h1_10f_eig50_seed44` | 0.06026 | 0.9189 | 0.05511 | 0.9023 | 100 | 100 | 607.2 | 3.7e-09 |
| **mean ± sd** | n=3 | **0.05826 ± 0.00265** | 0.91946 ± 0.00175 | **0.05635 ± 0.00109** | 0.90132 ± 0.00098 | | | | |

### GAT paired Δ (same seed, negative = candidate better)

| comparison | metric | per-seed Δ | mean Δ | sd | better seeds |
|---|---|---|---|---|---|
| eig50 − 9f (no Hi-C) | val KL | s42 +0.00086, s43 +0.00296, s44 +0.00200 | +0.00194 | 0.00105 | 0/3 |
| eig50 − 9f (no Hi-C) | test KL | s42 +0.00256, s43 -0.00103, s44 -0.00284 | -0.00044 | 0.00275 | 2/3 |
| eig50 − 9f (no Hi-C) | val Sp | s42 +0.0005, s43 -0.0018, s44 +0.0004 | -0.0003 | | |
| eig50 − 9f (no Hi-C) | test Sp | s42 -0.0016, s43 +0.0005, s44 +0.0038 | +0.0009 | | |
| eig50 − eig100 | val KL | s42 -0.00045, s43 +0.00099, s44 +0.00028 | +0.00027 | 0.00072 | 1/3 |
| eig50 − eig100 | test KL | s42 +0.00062, s43 +0.00245, s44 -0.00041 | +0.00089 | 0.00145 | 1/3 |
| eig50 − eig100 | val Sp | s42 -0.0012, s43 -0.0027, s44 -0.0000 | -0.0013 | | |
| eig50 − eig100 | test Sp | s42 -0.0017, s43 -0.0038, s44 +0.0005 | -0.0017 | | |

Training-curve note: 9f best epochs [100, 99, 100]; 10f best epochs [98, 100, 100]; 10f_eig50 best epochs [97, 99, 100] — all runs hit the **100-epoch cap** with val KL still improving (early stopping never triggered), so the absolute KL values are budget-limited; the paired comparisons use identical budgets.

## 2. HiCHybrid (Informer + frozen Soffritto LSTM-teacher) — H1, best config from `final_h1_hic_best`

Config = Optuna trial 15 (identical for every run here and for the earlier `final_h1_*` runs): `seq_len 32, label_len 16, pred_len 1, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, dropout 0.027276656148897557, factor 5, activation relu, attn full, lr 5.353079234673615e-05, weight_decay 0.0004399859474086945`, `epochs 15, patience 3, batch_size 128, num_workers 0, device mps, decoding_mode lstm-teacher, teacher_scaling standard`; train chr1–22 \ {6,9}, val chr6, test chr9.

### Hybrid nohic — no-Hi-C (9 features)

| seed | run_id | data_csv | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `final_h1_nohic_best` | `H1_genomic.csv` | 0.06166 | 0.9194 | 0.06233 | 0.9033 | 15 | 15 | 476.3 |
| 43 | `final_h1_nohic_best_s43` | `H1_genomic.csv` | 0.06182 | 0.9219 | 0.06674 | 0.9003 | 10 | 13 | 414.4 |
| 44 | `final_h1_nohic_best_s44` | `H1_genomic.csv` | 0.06284 | 0.9192 | 0.06297 | 0.9022 | 9 | 12 | 383.4 |
| **mean ± sd** | n=3 | | **0.06210 ± 0.00064** | 0.92015 ± 0.00148 | **0.06401 ± 0.00238** | 0.90196 ± 0.00152 | | | |

### Hybrid eig100 — +HiC (eig100, 100 kb)

| seed | run_id | data_csv | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `final_h1_hic_best` | `H1_genomic_hic.csv` | 0.06057 | 0.9199 | 0.06469 | 0.9004 | 5 | 8 | 254.2 |
| 43 | `final_h1_hic_best_s43` | `H1_genomic_hic.csv` | 0.06007 | 0.9211 | 0.06510 | 0.8995 | 7 | 10 | 319.7 |
| 44 | `final_h1_hic_best_s44` | `H1_genomic_hic.csv` | 0.06015 | 0.9212 | 0.06439 | 0.9009 | 7 | 10 | 319.6 |
| **mean ± sd** | n=3 | | **0.06027 ± 0.00027** | 0.92077 ± 0.00072 | **0.06473 ± 0.00035** | 0.90028 ± 0.00069 | | | |

### Hybrid eig50 — +HiC_eig50 (NATIVE 50 kb)

| seed | run_id | data_csv | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `final_h1_hic_eig50_best` | `H1_genomic_hic_alt_eig50.csv` | 0.06027 | 0.9205 | 0.06477 | 0.9001 | 5 | 8 | 660.2 |
| 43 | `final_h1_hic_eig50_best_s43` | `H1_genomic_hic_alt_eig50.csv` | 0.06042 | 0.9237 | 0.06463 | 0.9023 | 10 | 13 | 873.8 |
| 44 | `final_h1_hic_eig50_best_s44` | `H1_genomic_hic_alt_eig50.csv` | 0.05991 | 0.9214 | 0.06433 | 0.9009 | 7 | 10 | 771.0 |
| **mean ± sd** | n=3 | | **0.06020 ± 0.00026** | 0.92185 ± 0.00166 | **0.06458 ± 0.00023** | 0.90110 ± 0.00112 | | | |

### Hybrid paired Δ (same seed, negative = candidate better)

| comparison | metric | per-seed Δ | mean Δ | sd | better seeds |
|---|---|---|---|---|---|
| eig50 − eig100 (100 kb) | val KL | s42 -0.00031, s43 +0.00035, s44 -0.00024 | -0.00007 | 0.00036 | 2/3 |
| eig50 − eig100 (100 kb) | test KL | s42 +0.00009, s43 -0.00047, s44 -0.00006 | -0.00015 | 0.00029 | 2/3 |
| eig50 − eig100 (100 kb) | val Sp | s42 +0.0005, s43 +0.0026, s44 +0.0001 | +0.0011 | | |
| eig50 − eig100 (100 kb) | test Sp | s42 -0.0003, s43 +0.0028, s44 +0.0000 | +0.0008 | | |
| eig50 − no-HiC | val KL | s42 -0.00139, s43 -0.00141, s44 -0.00292 | -0.00191 | 0.00088 | 3/3 |
| eig50 − no-HiC | test KL | s42 +0.00244, s43 -0.00211, s44 +0.00136 | +0.00057 | 0.00238 | 1/3 |
| eig50 − no-HiC | val Sp | s42 +0.0011, s43 +0.0018, s44 +0.0021 | +0.0017 | | |
| eig50 − no-HiC | test Sp | s42 -0.0033, s43 +0.0020, s44 -0.0013 | -0.0009 | | |
| eig100 − no-HiC (reference) | val KL | s42 -0.00108, s43 -0.00175, s44 -0.00268 | -0.00184 | 0.00080 | 3/3 |
| eig100 − no-HiC (reference) | test KL | s42 +0.00236, s43 -0.00164, s44 +0.00142 | +0.00071 | 0.00209 | 1/3 |
| eig100 − no-HiC (reference) | val Sp | s42 +0.0006, s43 -0.0007, s44 +0.0020 | +0.0006 | | |
| eig100 − no-HiC (reference) | test Sp | s42 -0.0029, s43 -0.0008, s44 -0.0013 | -0.0017 | | |

(For reference, eig100 vs no-HiC: val s42 -0.00108, s43 -0.00175, s44 -0.00268; test s42 +0.00236, s43 -0.00164, s44 +0.00142.)

## 3. Verdict

**Paired comparisons (candidate − reference, same seed; negative = better):**

- GAT val chr6, eig50 vs 9f: mean Δ +0.00194 (sd 0.00105; +3.45% vs ref mean 0.05632), worse in 3/3 seeds (consistent), |mean Δ| > paired Δ sd: s42: +0.00086, s43: +0.00296, s44: +0.00200
- GAT test chr9, eig50 vs 9f: mean Δ -0.00044 (sd 0.00275; -0.77% vs ref mean 0.05679), better in 2/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: +0.00256, s43: -0.00103, s44: -0.00284
- GAT val chr6, eig50 vs eig100: mean Δ +0.00027 (sd 0.00072; +0.47% vs ref mean 0.05799), better in 1/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: -0.00045, s43: +0.00099, s44: +0.00028
- GAT test chr9, eig50 vs eig100: mean Δ +0.00089 (sd 0.00145; +1.60% vs ref mean 0.05546), better in 1/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: +0.00062, s43: +0.00245, s44: -0.00041
- Hybrid val chr6, eig50 vs eig100: mean Δ -0.00007 (sd 0.00036; -0.11% vs ref mean 0.06027), better in 2/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: -0.00031, s43: +0.00035, s44: -0.00024
- Hybrid test chr9, eig50 vs eig100: mean Δ -0.00015 (sd 0.00029; -0.23% vs ref mean 0.06473), better in 2/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: +0.00009, s43: -0.00047, s44: -0.00006
- Hybrid val chr6, eig50 vs no-HiC: mean Δ -0.00191 (sd 0.00088; -3.07% vs ref mean 0.06210), better in 3/3 seeds (consistent), |mean Δ| > paired Δ sd: s42: -0.00139, s43: -0.00141, s44: -0.00292
- Hybrid test chr9, eig50 vs no-HiC: mean Δ +0.00057 (sd 0.00238; +0.88% vs ref mean 0.06401), better in 1/3 seeds (not consistent), |mean Δ| < paired Δ sd (within seed spread): s42: +0.00244, s43: -0.00211, s44: +0.00136

**Direct answer — does the native 50 kb channel (`HiC_eig50`) help on H1?**

- **GATxSoffritto (val chr6):** eig50 better than 9f in all seeds: **False**; better than eig100 in all seeds: **False**.
- **GATxSoffritto (test chr9):** eig50 better than 9f in all seeds: **False**; better than eig100 in all seeds: **False**.
- **HiCHybrid (val chr6):** eig50 better than no-Hi-C in all seeds: **True**; better than eig100 in all seeds: **False**.
- **HiCHybrid (test chr9):** eig50 better than no-Hi-C in all seeds: **False**; better than eig100 in all seeds: **False**.

**Bottom line:** Native 50 kb Hi-C (`HiC_eig50`) shows **no consistent improvement on both splits for both models**: the gain over the 9-feature baseline (or over the 100 kb eig100 channel) is, where present, limited to one model/split and/or not consistent across seeds — see the per-comparison lines in this section.

Reading the numbers: with n=3 seeds, a mean Δ whose magnitude is below the paired Δ sd is within seed noise; a sign-consistent 3/3 result with |mean Δ| > sd is the only pattern worth calling an effect. The 100-epoch cap on GAT and the small 15-epoch/patience-3 budget of the hybrid (HPO-selected on val chr6) both apply equally to every condition compared here.

## 4. What changed and alignment checks

### 4.1 New data (from data-scientist Round 3; source files not modified by me)
- `data/hic/features/H1_hic50kb.csv`: appended `hic_eig50_raw, hic_eig50, hic_eig50_valid` (existing columns intact).
- `data/H1_genomic_hic.csv`: appended `HiC_eig50` (= `hic_eig50`, masked bins 0.0, 0 NaN/Inf; existing `HiC` = eig100 untouched). HiC_eig50: mean -0.0040, sd 0.9892, min -1.911, max 2.436; valid 51685/52770 (97.94%). Recomputed here: r(eig50, eig100)=0.958, r(eig50, 2-stage)=0.720.
- Why native matters: `hic_eig100` is constant across each pair of adjacent 50 kb bins (adjacent-row identical fraction 0.51), whereas `HiC_eig50` varies bin-to-bin (fraction 0.02) — the GAT/LSTM sees a genuinely 50 kb-resolution signal per node.

### 4.2 GAT feature file `data/gat_hic/H1_features_hic_eig50.npz` (built by `build_hic_features.py --candidates_only --candidate_tags eig50`)
- same 22 chrom keys / 52,770 rows as `repo/GAT/data/H1_features.npz`; shape (N_bins, 10); **first 9 columns byte-for-byte identical** (max abs diff 0.0); 10th column = `HiC_eig50` aligned by row order
- asserts passed: chrom/date sequences of repo `H1_genomic.csv` == `data/H1_genomic_hic.csv` == `data/hic/features/H1_hic50kb.csv`; npz key order == CSV group order; per-chrom row counts equal; labels rows == features rows; col10 == `HiC_eig50` (max diff 0.0) == `hic50kb.hic_eig50`; **0 NaN/Inf**; 51,685 valid / 1,085 masked bins (=0.0)
- sha256 `8ff466f218857e9d3ca9be799966342c7a5bf98f8ab8b06c3f6051f332a9c20d`; alignment JSON `data/gat_hic/alignment_H1_eig50.json` (`all_checks_passed: True`)

### 4.3 Hybrid CSV `data/tmp/H1_genomic_hic_alt_eig50.csv` (built by `scripts/make_alt_hic_csv_eig50.py`)
- copy of the current 32-column `data/H1_genomic_hic.csv` with `HiC` := `HiC_eig50`; 52,770 rows; source sha256 `5caffa8f691bb129…`, output sha256 `2590d13dcbcd4a47…`
- checks passed: chrom/date row-aligned; all 31 other columns identical to source (max abs diff 0.0); first 27 cols (chrom,date,9 features,16 targets) identical; `HiC` == `HiC_eig50` (max diff 0.0); finite. Earlier alt CSVs (`alt_eig250`, `alt_locoe50`, built from the 31-column source) and their provenance are untouched. Provenance: `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`.

## 5. Exact commands

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
PY=/opt/anaconda3/envs/sago/bin/python
# GAT feature file + alignment JSON
$PY repo/GAT/hic_gat/build_hic_features.py --candidates_only --candidate_tags eig50
# GAT paired runs (3 seeds, honest protocol, 3 concurrent MPS processes; ~19 min)
caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig50
#   -> per seed equivalent to:
#   $PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --protocol honest --device mps --seed 42 \
#       --features_file data/gat_hic/H1_features_hic_eig50.npz --hic_col_name HiC_eig50 \
#       --run_id gat_hic_h1_10f_eig50_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_eig50_seed42
# Hybrid alt CSV + provenance
$PY scripts/make_alt_hic_csv_eig50.py
# Hybrid H1 runs (same best config as final_h1_hic_best, seeds 42/43/44)
$PY repo/transofritto/hic_hybrid/train_hic_hybrid.py --run_id final_h1_hic_eig50_best --cell H1 \
    --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_eig50.csv" \
    --selected_cols H3K27ac H3K27me3 H3K36me3 H3K4me1 H3K4me3 H3K9me3 GC_content gene_density 2-stage HiC \
    --seq_len 32 --label_len 16 --pred_len 1 --d_model 256 --n_heads 2 --e_layers 1 --d_layers 1 --d_ff 2048 \
    --dropout 0.027276656148897557 --factor 5 --activation relu --attn full \
    --lr 5.353079234673615e-05 --weight_decay 0.0004399859474086945 --epochs 15 --patience 3 --batch_size 128 \
    --num_workers 0 --device mps --seed 42 --decoding_mode lstm-teacher --teacher_scaling standard \
    --log_every 50 --tags final best_trial15 seed42 mode=hic hic=eig50
#   (seed 43/44: --run_id final_h1_hic_eig50_best_s43/_s44 and --seed 43/44)
# summaries
$PY repo/GAT/hic_gat/make_summary.py      # -> runs/GAT_HIC_SUMMARY.md
$PY repo/GAT/hic_gat/make_hic50_summary.py  # -> runs/HIC50_SUMMARY.md
```

## 6. Caveats

- **n=3 seeds** per condition: paired Δ sd is the relevant noise scale; single-seed differences smaller than the seed sd are not evidence.
- **GAT 100-epoch cap is binding:** best checkpoints at epoch 98–100, early stopping never triggered; absolute KL values are budget-limited (identical budget for all three GAT conditions, so the paired comparison is fair).
- **Hybrid budget:** 15 epochs, patience 3, best config HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch search budget); test chr9 was never used for selection. Best epochs are early (5–7), so the patience-3 early stop defines the checkpoint.
- **Feature caveat for H1:** H1 has no flagged chromosomes for eig50 (min chr7 r≈0.647 per data-scientist). For future cells: **H9 chr4 (r 0.177), chr9 (0.312), chr21 (0.018) unreliable; HCT116 chr15 used SCALE fallback (0.868)** — not run here, flagged for later.
- **Only H1 was rerun**; other cells (`data/gat_hic/{cell}_features_hic.npz` only hold the 100 kb eig100 as the 10th column — no eig50 10-col files were built for them).
- eig50 and eig100 are highly correlated (r≈0.96) and both correlate with the 2-stage feature; the 10th channel is additive on top of 9 features that already include 2-stage.
- **Legacy-protocol / historical numbers** (`repo/GAT/predictions/H1_chr9_pred_intra_cell_line_GAT.npy` KL 0.05800/Sp 0.9023) are test-selected, not like-for-like.
- MPS: same-seed runs were reproducible across processes in earlier checks; bit-exactness across runs is not guaranteed.

## 7. Artifacts and records

- GAT `gat_hic_h1_9f_seed42`: `runs/gat_hic/gat_hic_h1_9f_seed42/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_9f_seed42/`
- GAT `gat_hic_h1_9f_seed43`: `runs/gat_hic/gat_hic_h1_9f_seed43/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_9f_seed43/`
- GAT `gat_hic_h1_9f_seed44`: `runs/gat_hic/gat_hic_h1_9f_seed44/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_9f_seed44/`
- GAT `gat_hic_h1_10f_seed42`: `runs/gat_hic/gat_hic_h1_10f_seed42/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_seed42/`
- GAT `gat_hic_h1_10f_seed43`: `runs/gat_hic/gat_hic_h1_10f_seed43/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_seed43/`
- GAT `gat_hic_h1_10f_seed44`: `runs/gat_hic/gat_hic_h1_10f_seed44/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_seed44/`
- GAT `gat_hic_h1_10f_eig50_seed42`: `runs/gat_hic/gat_hic_h1_10f_eig50_seed42/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_eig50_seed42/`
- GAT `gat_hic_h1_10f_eig50_seed43`: `runs/gat_hic/gat_hic_h1_10f_eig50_seed43/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_eig50_seed43/`
- GAT `gat_hic_h1_10f_eig50_seed44`: `runs/gat_hic/gat_hic_h1_10f_eig50_seed44/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}`; record `../.ivmex/experiments/gat_hic_h1_10f_eig50_seed44/`
- Hybrid `final_h1_nohic_best`: `runs/final_h1_nohic_best/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_nohic_best/`
- Hybrid `final_h1_nohic_best_s43`: `runs/final_h1_nohic_best_s43/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_nohic_best_s43/`
- Hybrid `final_h1_nohic_best_s44`: `runs/final_h1_nohic_best_s44/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_nohic_best_s44/`
- Hybrid `final_h1_hic_best`: `runs/final_h1_hic_best/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_best/`
- Hybrid `final_h1_hic_best_s43`: `runs/final_h1_hic_best_s43/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_best_s43/`
- Hybrid `final_h1_hic_best_s44`: `runs/final_h1_hic_best_s44/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_best_s44/`
- Hybrid `final_h1_hic_eig50_best`: `runs/final_h1_hic_eig50_best/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_eig50_best/`
- Hybrid `final_h1_hic_eig50_best_s43`: `runs/final_h1_hic_eig50_best_s43/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_eig50_best_s43/`
- Hybrid `final_h1_hic_eig50_best_s44`: `runs/final_h1_hic_eig50_best_s44/{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}`; record `../.ivmex/experiments/final_h1_hic_eig50_best_s44/`
- Feature file: `data/gat_hic/H1_features_hic_eig50.npz` + `data/gat_hic/alignment_H1_eig50.json`
- Hybrid input CSV: `data/tmp/H1_genomic_hic_alt_eig50.csv` + `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`
- Machine-readable stats: `runs/gat_hic/gat_hic_stats.json` (GAT, incl. 10f_eig50), `runs/gat_hic/hic50_stats.json` (GAT + hybrid for this summary); code: `repo/GAT/hic_gat/{build_hic_features.py, train_gat_hic.py, run_paired_h1.sh, make_summary.py, make_hic50_summary.py, README.md}`, `scripts/make_alt_hic_csv_eig50.py`
