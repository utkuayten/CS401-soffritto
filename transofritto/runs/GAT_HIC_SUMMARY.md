# GAT_HIC_SUMMARY — Hi-C as 10th node feature in GATxSoffritto (GATv2 + BiLSTM)

Generated 2026-12-22 12:42:10 by `repo/GAT/hic_gat/make_summary.py` from saved `runs/gat_hic/<run_id>/metrics.json` files (never from memory). Branch `hic-integration` (not pushed).

## 0. TL;DR

- **Honest protocol** (train chr1–22 \ {6,9}, scaler on train only, best checkpoint & early stop on **val chr6**, **test chr9** evaluated once at the end), 3 paired seeds [42, 43, 44], identical hyperparameters (default GATxSoffritto: gat_hidden 8, heads 2, lstm_hidden 64, layers 2, dropout 0.10, hops 1/2/4, lr 1e-3, wd 1e-6, epochs 100, patience 20, AdamW 1 step/epoch).
- **VAL chr6 KL:** no-Hi-C 0.05632 ± 0.00193 vs +HiC 0.05799 ± 0.00215; paired Δ (HiC − noHiC) per seed: s42: +0.00131, s43: +0.00197, s44: +0.00172; mean Δ **+0.00167** (0/3 seeds better with HiC).
- **TEST chr9 KL:** no-Hi-C 0.05679 ± 0.00219 vs +HiC 0.05546 ± 0.00076; paired Δ per seed: s42: +0.00194, s43: -0.00348, s44: -0.00243; mean Δ **-0.00133** (2/3 seeds better with HiC). Test Spearman Δ mean +0.0026.
- **Verdict:** on VAL chr6 Hi-C is consistently **worse** (3/3 seeds; mean Δ +0.00167 ≈ +3.0%, paired Δ sd 0.00033); on held-out TEST chr9 Hi-C is better in 2/3 seeds (mean Δ -0.00133 ≈ -2.3%) but the paired Δ sd (0.00288) is larger than |mean Δ| and one seed flips sign → **within seed noise**. → Adding Hi-C (`hic_eig100`) as a 10th node feature to GATxSoffritto does **not** give a consistent, seed-robust improvement on H1: it does not help val chr6 (the selection split) and the test chr9 gain, where present, is not robust across seeds. See §8 for alternative Hi-C channels, §9 for the legacy-protocol anchor, §11–§12 for the historical/hybrid comparisons.

- **NATIVE 50 kb Hi-C (`HiC_eig50`, follow-up section §8b):** GATxSoffritto 10f_eig50 VAL chr6 KL 0.05826 ± 0.00265 (Sp 0.91946 ± 0.00175) / TEST chr9 KL 0.05635 ± 0.00109 (Sp 0.90132 ± 0.00098). Paired Δ vs 9f no-Hi-C: val per seed s42: +0.00086, s43: +0.00296, s44: +0.00200 (mean +0.00194, 0/3 better); test per seed s42: +0.00256, s43: -0.00103, s44: -0.00284 (mean -0.00044, 2/3 better).
  Paired Δ vs eig100 (10f): val mean +0.00027 (1/3 better), test mean +0.00089 (1/3 better).
  Full tables: §8b (`10f_eig50`) and `runs/HIC50_SUMMARY.md` (GAT + hybrid native-50kb summary).

## 1. What was asked

User: *"Graph Attention Network with LSTM integration again was performing good. Look it up on my project files. Let's try it with Hi-C data integrated."* → add the Hi-C channel as a 10th node feature to the existing GAT+BiLSTM architecture (`repo/GAT/train_intra_cell.py`: `LocalGATEncoder`, `GATxSoffritto`) and run a clean, protocol-honest paired H1 experiment (with vs without Hi-C).

## 2. Architecture (faithful to `repo/GAT/train_intra_cell.py`)

- **Graph:** nodes = 50 kb bins of ONE full chromosome (no batching over chroms). Edges = undirected band hops `hop_list=(1,2,4)` + self-loops (`build_full_edges(n, hops)`). Note: PyG `GATv2Conv(add_self_loops=True)` removes existing self-loops and re-adds them once, so no double counting.
- **Node features:** 9 base features `[H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, gene_density, 2-stage]`; +HiC condition appends the 10th column `HiC` (= `hic_eig100`, z-scored genome-wide, masked bins 0.0). Features standardized with `StandardScaler` fit on **train chroms only**; labels never scaled.
- **Model:** `LocalGATEncoder` = GATv2Conv(in_dim, 8, heads=2, dropout=0.10) → ELU → LayerNorm(residual + linear proj in→16) → `BiLSTM(16, 64, 2 layers, bidirectional)` → `Linear(128, 16)` → `LogSoftmax`. 9f: in_dim=9, 10f: in_dim=10 (only the GAT input projection and first GAT weight change size).
- **Loss/optimizer:** `KLDivLoss(reduction='batchmean')` per full chromosome; gradient accumulated over all 20 train chromosomes; `clip_grad_norm_(1.0)`; ONE AdamW step per epoch (lr 1e-3, wd 1e-6); epochs 100, patience 20, min_delta 1e-5.
- **What changed vs the old repo code:** (i) optional 10th input column; (ii) protocol-honest selection on val chr6 (old code selected/early-stopped on the test chromosome chr9 while chr6 was in training — a leak); (iii) MPS device support; (iv) per-epoch timing, metrics (KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS — same formulas as `repo/transofritto/hic_hybrid/exp.py`), checkpoint + predictions + reload check + `.ivmex` record; (v) pure-PyTorch GATv2 fallback (`TorchGATv2Conv`). The architecture and optimization semantics are otherwise identical.

## 3. Environment / GAT backend

- Hardware: Apple M3, 8 cores, 16 GB unified RAM, MPS; Python 3.11.12 (`/opt/anaconda3/envs/sago/bin/python`), torch 2.6.0, scipy/sklearn/numpy 1.26.4, optuna 4.3.0.
- `torch_geometric` was **not** installed in `sago` → `pip install torch_geometric` installed **2.8.1** (with xxhash). `pyg:GATv2Conv` forward/backward was tested on **mps** (n=4509, 31,549 edges: 2.4 s first call incl. kernel warm-up, ~8 ms/step after) → **PyG on MPS works** and is the path used for every reported run (`--gat_impl auto` → `pyg:GATv2Conv`).
- Fallback `TorchGATv2Conv` (pure PyTorch, same math, no PyG dependency, selectable with `--gat_impl torch`) is included and smoke-tested on MPS: `runs/gat_hic/_smoke/h1_10f_mps_torchimpl` (2 epochs, KL finite, reload delta 1.5e-10).
- MPS vs CPU check (2-epoch smoke, 9f): MPS 4.1 s/epoch vs CPU 10.4 s/epoch; final KL 0.58451 (MPS) vs 0.58451 (CPU) → MPS used.

## 4. Hi-C feature files & alignment checks

- Built by `repo/GAT/hic_gat/build_hic_features.py` → `transofritto/data/gat_hic/{cell}_features_hic.npz` (same chrom keys `1..22` human / `1..19` mouse, shape (N_bins, 10)). Originals in `repo/GAT/data/*.npz` untouched.
- Column 0..8 = byte-for-byte equal to the original `repo/GAT/data/{cell}_features.npz` (asserted per chrom, re-read after save: max abs diff 0.0). Column 9 = `HiC` from `data/{cell}_genomic_hic.csv`, aligned **by order** after asserting:
  - `chrom`/`date` sequences of `repo/transofritto/data/{cell}_genomic.csv` == `data/{cell}_genomic_hic.csv` == `data/hic/features/{cell}_hic50kb.csv`;
  - npz chromosome key order == CSV group order, per-chrom row counts equal, labels rows == features rows;
  - base 9 npz columns == genomic csv numeric columns (H1 max abs diff 3.6e-15);
  - `HiC` is finite (0 NaN/Inf) and equals `hic50kb.hic_eig100` row-for-row (H1 max abs diff 0.0; 51,661 valid / 1,109 masked bins = 0.0).
- Per-cell check JSONs: `data/gat_hic/alignment_{cell}.json` (+ `alignment_H1_{eig250,locoe50,insul50}.json`) and `alignment_summary.json`.
  - H1: rows 52770 / 22 chroms, HiC mean -0.0038 sd 0.9894, first-9 diff 0.0e+00, sha256 `38788dd12a5d…`
  - H9: rows 52773 / 22 chroms, HiC mean 0.0093 sd 1.0029, first-9 diff 0.0e+00, sha256 `beede2bc981e…`
  - HCT116: rows 52591 / 22 chroms, HiC mean 0.0014 sd 1.0045, first-9 diff 0.0e+00, sha256 `d26882aeab87…`
  - mESC: rows 43121 / 19 chroms, HiC mean 0.0238 sd 0.9989, first-9 diff 0.0e+00, sha256 `1613460e2fa4…`
  - mNPC: rows 43123 / 19 chroms, HiC mean 0.0314 sd 0.9904, first-9 diff 0.0e+00, sha256 `a2f1b62da403…`
  - H1 candidate `HiC_eig250`: mean -0.0051 sd 0.9887, first-9 diff 0.0e+00, sha256 `9f0cc4d57f7b…`
  - H1 candidate `HiC_locoe50`: mean -0.0883 sd 0.5275, first-9 diff 0.0e+00, sha256 `ef7807bb7ca0…`
  - H1 candidate `HiC_insul50`: mean -0.0175 sd 0.2854, first-9 diff 0.0e+00, sha256 `f78cca007461…`

## 5. Commands

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
PY=/opt/anaconda3/envs/sago/bin/python
# 1) build Hi-C feature files + alignment JSONs (all 5 cells + H1 candidates)
$PY repo/GAT/hic_gat/build_hic_features.py
# 2) single run (honest protocol by default): 9-feature baseline
$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 9 --seed 42 --device mps \
    --run_id gat_hic_h1_9f_seed42 --out_dir runs/gat_hic/gat_hic_h1_9f_seed42
#    single run: 10-feature with HiC (default features_file = data/gat_hic/H1_features_hic.npz)
$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --seed 42 --device mps \
    --run_id gat_hic_h1_10f_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_seed42
# 3) paired H1 runs (3 seeds x {9f,10f}, 3 concurrent processes)
caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 9f 10f
# 4) candidate 10th channels
caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig250 10f_locoe50
```

## 6. Smoke tests (2 epochs, H1, seed 42) — `runs/gat_hic/_smoke/`

| run | cfg | device | epoch 2 s | val KL | test KL | reload Δ |
|---|---|---|---|---|---|---|
| `_smoke/h1_9f_mps` | 9f, PyG GATv2 | mps | 4.05 | 0.58451 | 0.57359 | 5.8e-11 |
| `_smoke/h1_10f_mps` | 10f, PyG GATv2 | mps | 4.14 | 0.57746 | 0.56392 | 6.3e-10 |
| `_smoke/h1_9f_cpu` | 9f, PyG GATv2 | cpu | 10.36 | 0.58451 | 0.57359 | 0.0e+00 |
| `_smoke/h1_10f_mps_torchimpl` | 10f, TorchGATv2Conv fallback | mps | 4.11 | 0.57321 | 0.55936 | 1.5e-10 |

* All losses finite, reload from saved `best_model.pt` reproduces test KL (Δ ≤ 1e-9). Epoch 1 includes MPS kernel warm-up (~2–3 s extra). One epoch ≈ 4.1–4.2 s (22 train chroms + val eval) when run alone; ≈ 6 s when 3 processes share the MPS.

## 7. Paired H1 results (honest protocol: val chr6 selection, test chr9 held out)

### 9f — 9 features (no Hi-C)

| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_9f_seed42` | 0.05439 | 0.9209 | 0.05426 | 0.9028 | 100 | 100 | 608.3 | 3.7e-10 |
| 43 | `gat_hic_h1_9f_seed43` | 0.05629 | 0.9199 | 0.05816 | 0.8999 | 99 | 100 | 611.4 | 2.1e-09 |
| 44 | `gat_hic_h1_9f_seed44` | 0.05826 | 0.9184 | 0.05795 | 0.8985 | 100 | 100 | 613.5 | 1.7e-09 |
| **mean ± sd** | n=3 | **0.05632 ± 0.00193** | 0.91976 ± 0.00126 | **0.05679 ± 0.00219** | 0.90042 ± 0.00220 | | | | |

All metrics (mean ± sd): val KL 0.05632 ± 0.00193; val SpearmanR 0.91976 ± 0.00126; val MAE 0.01232 ± 0.00018; val Wasserstein 0.52506 ± 0.01040; val KSstat 0.30301 ± 0.00065; test KL 0.05679 ± 0.00219; test SpearmanR 0.90042 ± 0.00220; test MAE 0.01210 ± 0.00019; test Wasserstein 0.52690 ± 0.00992; test KSstat 0.29454 ± 0.00148

### 10f — 10 features (+HiC = hic_eig100)

| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_seed42` | 0.05571 | 0.9226 | 0.05620 | 0.9030 | 98 | 100 | 613.7 | 2.8e-09 |
| 43 | `gat_hic_h1_10f_seed43` | 0.05827 | 0.9207 | 0.05468 | 0.9042 | 100 | 100 | 615.5 | 3.8e-09 |
| 44 | `gat_hic_h1_10f_seed44` | 0.05998 | 0.9189 | 0.05551 | 0.9018 | 100 | 100 | 615.5 | 3.9e-09 |
| **mean ± sd** | n=3 | **0.05799 ± 0.00215** | 0.92076 ± 0.00183 | **0.05546 ± 0.00076** | 0.90298 ± 0.00119 | | | | |

All metrics (mean ± sd): val KL 0.05799 ± 0.00215; val SpearmanR 0.92076 ± 0.00183; val MAE 0.01226 ± 0.00021; val Wasserstein 0.52372 ± 0.00798; val KSstat 0.29963 ± 0.00025; test KL 0.05546 ± 0.00076; test SpearmanR 0.90298 ± 0.00119; test MAE 0.01205 ± 0.00019; test Wasserstein 0.52518 ± 0.01167; test KSstat 0.29326 ± 0.00078

### 10f_eig50 — 10 features (+HiC_eig50, native 50 kb)

| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_eig50_seed42` | 0.05526 | 0.9214 | 0.05682 | 0.9013 | 97 | 100 | 616.2 | 3.1e-09 |
| 43 | `gat_hic_h1_10f_eig50_seed43` | 0.05926 | 0.9181 | 0.05713 | 0.9004 | 99 | 100 | 608.1 | 2.5e-09 |
| 44 | `gat_hic_h1_10f_eig50_seed44` | 0.06026 | 0.9189 | 0.05511 | 0.9023 | 100 | 100 | 607.2 | 3.7e-09 |
| **mean ± sd** | n=3 | **0.05826 ± 0.00265** | 0.91946 ± 0.00175 | **0.05635 ± 0.00109** | 0.90132 ± 0.00098 | | | | |

All metrics (mean ± sd): val KL 0.05826 ± 0.00265; val SpearmanR 0.91946 ± 0.00175; val MAE 0.01231 ± 0.00021; val Wasserstein 0.52759 ± 0.00722; val KSstat 0.30116 ± 0.00128; test KL 0.05635 ± 0.00109; test SpearmanR 0.90132 ± 0.00098; test MAE 0.01210 ± 0.00018; test Wasserstein 0.52908 ± 0.01232; test KSstat 0.29479 ± 0.00137

### 10f_eig250 — 10 features (+HiC_eig250)

| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_eig250_seed42` | 0.05533 | 0.9224 | 0.05527 | 0.9033 | 99 | 100 | 613.1 | 3.4e-10 |
| 43 | `gat_hic_h1_10f_eig250_seed43` | 0.05988 | 0.9191 | 0.05667 | 0.9019 | 98 | 100 | 611.2 | 6.1e-10 |
| 44 | `gat_hic_h1_10f_eig250_seed44` | 0.05957 | 0.9195 | 0.05505 | 0.9020 | 100 | 100 | 609.7 | 2.0e-09 |
| **mean ± sd** | n=3 | **0.05826 ± 0.00254** | 0.92032 ± 0.00182 | **0.05566 ± 0.00087** | 0.90236 ± 0.00079 | | | | |

All metrics (mean ± sd): val KL 0.05826 ± 0.00254; val SpearmanR 0.92032 ± 0.00182; val MAE 0.01224 ± 0.00019; val Wasserstein 0.52287 ± 0.00848; val KSstat 0.30085 ± 0.00147; test KL 0.05566 ± 0.00087; test SpearmanR 0.90236 ± 0.00079; test MAE 0.01209 ± 0.00015; test Wasserstein 0.52714 ± 0.00823; test KSstat 0.29554 ± 0.00157

### 10f_locoe50 — 10 features (+HiC_locoe50)

| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |
|---|---|---|---|---|---|---|---|---|---|
| 42 | `gat_hic_h1_10f_locoe50_seed42` | 0.05714 | 0.9203 | 0.05553 | 0.9034 | 99 | 100 | 613.9 | 6.7e-10 |
| 43 | `gat_hic_h1_10f_locoe50_seed43` | 0.06408 | 0.9143 | 0.06066 | 0.8968 | 99 | 100 | 621.8 | 1.1e-09 |
| 44 | `gat_hic_h1_10f_locoe50_seed44` | 0.06126 | 0.9186 | 0.05683 | 0.9012 | 99 | 100 | 618.8 | 2.9e-09 |
| **mean ± sd** | n=3 | **0.06083 ± 0.00349** | 0.91775 ± 0.00309 | **0.05767 ± 0.00266** | 0.90051 ± 0.00335 | | | | |

All metrics (mean ± sd): val KL 0.06083 ± 0.00349; val SpearmanR 0.91775 ± 0.00309; val MAE 0.01265 ± 0.00034; val Wasserstein 0.54316 ± 0.01583; val KSstat 0.30357 ± 0.00291; test KL 0.05767 ± 0.00266; test SpearmanR 0.90051 ± 0.00335; test MAE 0.01225 ± 0.00031; test Wasserstein 0.53360 ± 0.01502; test KSstat 0.29519 ± 0.00289

### Paired difference (10f +HiC − 9f baseline), same seed

| seed | Δ val KL | Δ val Spearman | Δ test KL | Δ test Spearman | better on val? | better on test? |
|---|---|---|---|---|---|---|
| 42 | +0.00131 | +0.0017 | +0.00194 | +0.0001 | no | no |
| 43 | +0.00197 | +0.0008 | -0.00348 | +0.0043 | no | yes |
| 44 | +0.00172 | +0.0005 | -0.00243 | +0.0033 | no | yes |
| **mean Δ** | +0.00167 (sd 0.00033) | +0.0010 | -0.00133 (sd 0.00288) | +0.0026 | 0/3 | 2/3 |

Relative change in mean KL with HiC: val +2.97%, test -2.34%.

Paired t-test (n=3, reference only — low power): val t=8.68 p=0.013; test t=-0.80 p=0.508.

### Training-curve notes

- 9f: s42: best val KL 0.05439 @ep100, last ep100 train 0.05155 / val 0.05439; s43: best val KL 0.05629 @ep99, last ep100 train 0.05264 / val 0.05673; s44: best val KL 0.05826 @ep100, last ep100 train 0.05228 / val 0.05826.
- 10f: s42: best val KL 0.05571 @ep98, last ep100 train 0.05114 / val 0.05594; s43: best val KL 0.05827 @ep100, last ep100 train 0.05260 / val 0.05827; s44: best val KL 0.05998 @ep100, last ep100 train 0.05266 / val 0.05998.
- 10f_eig250: s42: best val KL 0.05533 @ep99, last ep100 train 0.05084 / val 0.05687; s43: best val KL 0.05988 @ep98, last ep100 train 0.05417 / val 0.06076; s44: best val KL 0.05957 @ep100, last ep100 train 0.05243 / val 0.05957.
- 10f_locoe50: s42: best val KL 0.05714 @ep99, last ep100 train 0.05133 / val 0.05815; s43: best val KL 0.06408 @ep99, last ep100 train 0.05756 / val 0.06460; s44: best val KL 0.06126 @ep99, last ep100 train 0.05258 / val 0.06158.
- **Budget note:** best checkpoint was at epoch 97–100 (runs of 100–100 epochs): early stopping (patience 20, min_delta 1e-5) never triggered because val KL was still improving near the 100-epoch cap. The 100-epoch budget is a binding constraint — absolute KL values would likely improve with a longer budget, but both conditions use the identical budget, so the paired comparison is fair.

## 8. Alternative Hi-C channels (H1, same honest protocol)

### 8b. 10f_eig50 — 10 features (+HiC_eig50, native 50 kb)

*Native 50 kb compartment eigenvector (added 2026-12-22, data-scientist Round 3). `HiC_eig50` = `hic_eig50` (z-scored genome-wide, masked bins 0.0, 51,685 valid / 1,085 masked bins of 52,770) — replaces the 100 kb `hic_eig100` (which was repeated over each pair of 50 kb rows) as the 10th node feature. Same honest protocol, same hyperparameters, same features file layout (`data/gat_hic/H1_features_hic_eig50.npz`).*

### 10f_eig50 — 10 features (+HiC_eig50, native 50 kb)

| seed | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s |
|---|---|---|---|---|---|---|---|
| 42 | 0.05526 | 0.9214 | 0.05682 | 0.9013 | 97 | 100 | 616.2 |
| 43 | 0.05926 | 0.9181 | 0.05713 | 0.9004 | 99 | 100 | 608.1 |
| 44 | 0.06026 | 0.9189 | 0.05511 | 0.9023 | 100 | 100 | 607.2 |
| **mean ± sd** | **0.05826 ± 0.00265** | 0.91946 ± 0.00175 | **0.05635 ± 0.00109** | 0.90132 ± 0.00098 | | | |

### 10f_eig250 — 10 features (+HiC_eig250)

| seed | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s |
|---|---|---|---|---|---|---|---|
| 42 | 0.05533 | 0.9224 | 0.05527 | 0.9033 | 99 | 100 | 613.1 |
| 43 | 0.05988 | 0.9191 | 0.05667 | 0.9019 | 98 | 100 | 611.2 |
| 44 | 0.05957 | 0.9195 | 0.05505 | 0.9020 | 100 | 100 | 609.7 |
| **mean ± sd** | **0.05826 ± 0.00254** | 0.92032 ± 0.00182 | **0.05566 ± 0.00087** | 0.90236 ± 0.00079 | | | |

### 10f_locoe50 — 10 features (+HiC_locoe50)

| seed | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s |
|---|---|---|---|---|---|---|---|
| 42 | 0.05714 | 0.9203 | 0.05553 | 0.9034 | 99 | 100 | 613.9 |
| 43 | 0.06408 | 0.9143 | 0.06066 | 0.8968 | 99 | 100 | 621.8 |
| 44 | 0.06126 | 0.9186 | 0.05683 | 0.9012 | 99 | 100 | 618.8 |
| **mean ± sd** | **0.06083 ± 0.00349** | 0.91775 ± 0.00309 | **0.05767 ± 0.00266** | 0.90051 ± 0.00335 | | | |

### Cross-channel summary (H1, honest protocol, mean over seeds present)

| condition | n | val KL | val Sp | test KL | test Sp |
|---|---|---|---|---|---|
| 9f | 3 | 0.05632 | 0.9198 | 0.05679 | 0.9004 |
| 10f | 3 | 0.05799 | 0.9208 | 0.05546 | 0.9030 |
| 10f_eig50 | 3 | 0.05826 | 0.9195 | 0.05635 | 0.9013 |
| 10f_eig250 | 3 | 0.05826 | 0.9203 | 0.05566 | 0.9024 |
| 10f_locoe50 | 3 | 0.06083 | 0.9178 | 0.05767 | 0.9005 |

## 9. Legacy-protocol reproduction (for reference only — NOT honest)

Old repo behaviour: chr6 included in training, checkpoint selection/early stopping on **test chr9** (leak).

| run_id | cond | seed | val chr6 KL | test chr9 KL (selected) | test Spearman | best epoch | epochs run | wall s |
|---|---|---|---|---|---|---|---|---|
| `gat_hic_h1_10f_legacy_seed42` | HiC (10f) | 42 | 0.05475 | 0.05490 | 0.9038 | 100 | 100 | 542.9 |
| `gat_hic_h1_9f_legacy_seed42` | 2-stage (9f) | 42 | 0.05065 | 0.05223 | 0.9057 | 100 | 100 | 542.9 |

## 11. Comparison with the historical H1 GAT prediction file (caveat-heavy)

`repo/GAT/predictions/H1_chr9_pred_intra_cell_line_GAT.npy` (shape (2204, 16), md5 `da7c6092402e9fdbe1ad7937327a4394`) recomputed vs `H1_labels.npz['9']`: **KL 0.05800, Spearman 0.9023** (MAE 0.01261, Wasserstein 0.5276, KS 0.3089).

- **Not like-for-like:** no checkpoint or hparams were saved for that file; it was produced by the old trainer that trained on chr6 (included in training) and selected the best checkpoint on the test chromosome chr9 itself (test-selection leak → optimistically biased test KL). Our honest runs hold chr9 out completely.
- Same for `optuna_GAT.ipynb` trial 0 (old code, mESC, test KL 0.03904, test-selected, no saved artifacts).
- A `--protocol legacy` run (see §9 if present) reproduces the old selection scheme for a rough sanity anchor.

## 12. Comparison with the Hi-C hybrid (Informer + frozen Soffritto LSTM-teacher) on H1

From `runs/NIGHT_SUMMARY.md` / `runs/night_stats.json` (3 seeds 42–44, honest val chr6 / test chr9 protocol, tuned config; **different architecture** — Informer encoder + decoder with frozen BiLSTM teacher history, 15 epochs, patience 3):

| model | inputs | val chr6 KL | val Sp | test chr9 KL | test Sp |
|---|---|---|---|---|---|
| HiC hybrid (Informer+teacher) | 9 | 0.06210 ± 0.00064 | 0.9202 | 0.06401 ± 0.00238 | 0.9020 |
| HiC hybrid (Informer+teacher) | 10 (+HiC) | 0.06027 ± 0.00027 | 0.9208 | 0.06473 ± 0.00035 | 0.9003 |
| GATxSoffritto (this work) | 10 (+HiC) | 0.05799 ± 0.00215 | 0.9208 | 0.05546 ± 0.00076 | 0.9030 |
| GATxSoffritto (this work) | 9 | 0.05632 ± 0.00193 | 0.9198 | 0.05679 ± 0.00219 | 0.9004 |

Reference: frozen H1 Soffritto teacher (BiLSTM 9→hidden 64, 4 layers) full-chromosome forward: chr6 KL 0.03687 / Sp 0.9404, chr9 KL 0.03883 / Sp 0.9308. Different architecture/budget (4-layer BiLSTM, original Soffritto training used 21 chroms so its chr6 number may be in-sample) and different protocol from GATxSoffritto (2-layer BiLSTM + GAT, 100 optimizer steps) — quoted as context only, not like-for-like.

## 13. Caveats

- **Seed count n=3** → sd and paired t-tests are low-power; treat single-seed differences < seed sd as noise.
- **MPS nondeterminism:** seeds fix torch/numpy/random/MPS RNG and the same seed reproduced identical losses across concurrent runs, but bit-exact reproducibility across processes is not guaranteed on MPS. CPU run (smoke) differed only at 1e-6 level.
- **Node features are per-bin; Hi-C enters only as a node feature** (not as edges/attention bias). A Hi-C-topology-aware graph or Hi-C attention bias was NOT tried.
- **One optimizer step per epoch** (faithful to the original code) → only 100 steps max; the model is tiny (~14k params). Different LR schedule/batching could change the verdict.
- **Test chromosome chr9** was never used for selection in honest runs; test is evaluated once with the best val checkpoint.
- Old repo GAT file / Optuna results were test-selected → not comparable to honest numbers.

## 14. What remains / next steps

- **Not run (out of time budget this round):** Optuna tune on 10-feature H1 (`optuna_tune_gat_hic.py`, honest val-chr6 objective, test never touched in search — driver is ready; estimate 2–4 min per trial at epochs 50 / patience 10 → ~40–80 min for 20 trials), `HiC_insul50` channel, other cells (H9, HCT116, mESC, mNPC — 10-col feature files and alignment JSONs are already built: `data/gat_hic/{cell}_features_hic.npz`), and multi-seed legacy anchors (only seed 42 run, §9).
- **Longer budget:** all runs hit the 100-epoch cap with val KL still decreasing (best epoch 98–100); a longer budget (e.g. 300–500 epochs, still one step/epoch) or a higher-LR / minibatched variant may move absolute numbers; the paired comparison would need to be repeated at that budget.
- **Hi-C as topology:** the 10th node feature is the only way Hi-C entered here. Using Hi-C (e.g. eigenvector/insulation-weighted edges or attention bias) in the graph structure is the untried direction most consistent with the negative/neutral feature result.
- **Tuning per-channel** (eig250 vs eig100) or per-cell before concluding for other cells.

## 15. Artifacts

- Per run: `runs/gat_hic/<run_id>/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, preds_logp.npz, train.log}`
- Experiment records: `../.ivmex/experiments/<run_id>/{run.json, notes.md, config/resolved_config.json, config/command.txt, logs/train.log}`
- Data: `data/gat_hic/{cell}_features_hic.npz` (+ H1 candidates `H1_features_hic_{eig250,locoe50,insul50}.npz`) + alignment JSONs
- Code: `repo/GAT/hic_gat/{train_gat_hic.py, build_hic_features.py, run_paired_h1.sh, make_summary.py, README.md}`
