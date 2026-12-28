# Transofritto

**Transofritto** is a Transformer-based model for predicting high-resolution DNA replication timing (16-fraction Repli-Seq profiles).  
It is inspired by [Soffritto](https://github.com/ay-lab/Soffritto) [1], which uses LSTMs to model genomic signals.  
Transofritto builds on this idea using the **Informer** architecture [2] to better capture long-range dependencies.

> 📖 References  
> [1] D. Bolzan, F. Ay, *Soffritto: a deep-learning model for predicting high-resolution replication timing*, bioRxiv, 2025. [https://doi.org/10.1101/2025.01.23.634644](https://doi.org/10.1101/2025.01.23.634644)  
> [2] Haoyi Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021. [https://arxiv.org/abs/2012.07436](https://arxiv.org/abs/2012.07436)

---

## Overview

Transofritto predicts the distribution of replication timing across 16 S-phase fractions for each 50kb bin using the following inputs:

- 2-fraction Repli-Seq (log2(Early/Late))
- 6 Histone modification signals (H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3)
- GC content
- Gene density

---

## Data Sources

- 16-Fraction Repli-Seq: [GSE137764](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE137764)
- Histone ChIP-seq: [ENCODE Project](https://www.encodeproject.org)
- 2-Fraction RT: [4DN Data Portal](https://data.4dnucleome.org/)
- Gene Annotations: [GENCODE](https://www.gencodegenes.org/)

---

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> The base repository's conda environment is also available at `transofritto/environment.yml`.

### 2. Run transofritto intracell

```bash
python3 transofritto/run_model.py \
  --model informer \
  --setting multitarget \
  --root_path transofritto/data \
  --data_path H1_genomic.csv \
  --target target_1 \
  --seq_len 32 \
  --label_len 16 \
  --pred_len 1 \
  --train_epochs 10 \
  --batch_size 32 \
  --learning_rate 0.0001 \
  --train_chroms 1 2 3 4 5 6 7 8 9 10 11 12 \
  --val_chroms 13 14 \
  --checkpoints ./checkpoints \
  --weight_decay 0.001
```

---

## Hi-C extension (branch `hic-integration`)

Branch `hic-integration` extends Transofritto with **Hi-C as a 10th input channel**. Each 50 kb bin
already carries nine features (`H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content,
gene_density, 2-stage`, referred to as `9f`). The extension appends one Hi-C-derived scalar per bin:
`HiC` = `hic_eig100` — the first principal component (A/B compartment eigenvector) of the 100 kb
balanced cis O/E Hi-C correlation matrix, mapped to 50 kb bins (`10f` = `9f` + `HiC`). Alternative
channels `HiC_eig50` (native 50 kb eigenvector), `HiC_eig250`, `HiC_locoe50` and `HiC_insul50` are
available in the same CSVs. All features are standardised with training-chromosome statistics only.

**Evaluation protocol ("honest"):** train on chromosomes 1–22 \ {6, 9}, select / early-stop on
validation chr6 KL, and score test chr9 **once** with the best-val checkpoint. Metric is KL
divergence (lower is better); results are mean ± sd over 3 seeds (42/43/44) unless noted; HPO and
tuning runs are validation-only. The study cell line is H1; data and the unified pipeline cover all
five cell lines (`H1, H9, HCT116, mESC, mNPC`).

### What was added

| Path | Contents |
|---|---|
| `transofritto/hic_hybrid/` | Informer-based `HiCHybrid` with frozen Soffritto BiLSTM teacher-history decoding (`lstm-teacher`) and 10 inputs; Optuna search, teacher validation, memory sweep, smoke checks. |
| `transofritto/multiarch_hic/` | Four architectures (Soffritto BiLSTM, Autoformer, iTransformer, PatchTST) × `9f`/`10f` × plain / teacher-history decoding under one protocol; multi-seed suite and reports. |
| `transofritto/archzoo_hic/` | Architecture zoo, options 1–10: teacher-stacked residual corrector (1), EMA/SWA/ensembles/5-fold chromosome CV (2), xLSTM (3), TimeMixer (4), ModernTCN/TSMixer/DLinear + TimeMixer+EMA (5), multi-scale window transformer (6), distribution-aware losses (7), Hi-C topology — graph smoothing / GAT edge bias (8), tuned GATxSoffritto (9), GenomicBERT + masked-patch pretraining (10). |
| `transofritto/final_pipeline/` | Unified all-cell (`H1, H9, HCT116, mESC, mNPC`) / all-protocol (`intra`, `loclo`, `loco`) trainer, standalone evaluator, official-teacher setup, val-only HPO and release manifest for the `stack`, `soffritto` (+EMA/SWA) and `timemixer` families. |
| `GAT/hic_gat/` | Hi-C-augmented `GATxSoffritto` (GATv2 + BiLSTM) with a 10th node feature, honest protocol, attention edge-bias mode and honest HPO. |
| `transofritto/scripts/` | Dataset, driver and summary scripts. |
| `.ivmex/` | Project progress ledger (`progress.md`) and per-experiment records (`experiments/<run_id>/`). |

### Repository layout

```
.
├── README.md
├── .gitignore
├── GAT/hic_gat/                 # Hi-C GAT+BiLSTM package + README
├── transofritto/
│   ├── data/                    # tracked processed data (see Data availability)
│   │   ├── {cell}_genomic_hic.csv   # 9 base features + Hi-C columns (5 cell lines)
│   │   ├── hic/                 # DATASETS.json, DISCOVERY.md, features/, scripts/, …
│   │   ├── gat_hic/             # GAT node-feature NPZ files + alignment JSONs
│   │   └── teachers/            # frozen official Soffritto teacher weights + MANIFEST.json
│   ├── hic_hybrid/              # HiCHybrid package
│   ├── multiarch_hic/           # multi-architecture suite
│   ├── archzoo_hic/             # architecture zoo (options 1–10)
│   ├── final_pipeline/          # unified all-cell / all-protocol pipeline
│   ├── scripts/                 # dataset / driver / summary scripts
│   ├── runs/                    # curated reports, metrics, predictions, logs, best checkpoints
│   └── ...                      # original Transofritto code (informer, run_model.py, …)
├── .ivmex/                      # progress ledger + per-experiment records
└── ...                          # original repository code (soffritto, GAT, iTransformer, PatchTST, …)
```

### Data availability

- **Tracked in git:** processed data under `transofritto/data/` — the five Hi-C-augmented CSVs
  `{H1,H9,HCT116,mESC,mNPC}_genomic_hic.csv` (the original base CSVs are untouched and retained),
  Hi-C metadata/features/scripts in `data/hic/` (`DATASETS.json`, `DISCOVERY.md`, `features/`,
  `scripts/`), GAT node features in `data/gat_hic/`, and the official frozen teacher weights +
  manifests in `data/teachers/official/`.
- **Not in git:** raw Hi-C contact maps (~50 GB; download sources, accessions, URLs and md5
  checksums are documented in `transofritto/data/hic/DATASETS.json` and
  `transofritto/data/hic/DISCOVERY.md`), temporary data (`transofritto/data/tmp/`), derived caches
  (`runs/archzoo/_opt10_cache/`, `_opt6_cache/`, `runs/final_pipeline/_teacher_cache/`), and
  non-best checkpoints.
- **Checkpoints:** `.gitignore` excludes `*.pt` / `*.pth` by default. The repository tracks a
  curated best-model set of 294 checkpoints — `runs/final_*/best_model.pth` (39),
  `runs/archzoo/az_*/*best_model.pt` (154, plain/EMA/SWA), `runs/multiarch_hic/mh_*/best_model.pt`
  (36), `runs/gat_hic/*/best_model.pt` (35) and `runs/optuna_hic_hybrid/trials/trial_*/best_model.pth`
  (30) — plus the teacher weights in `data/teachers/`.
- **Runs:** `transofritto/runs/` contains all non-checkpoint result artifacts (reports, metrics
  JSON, logs, predictions `*.npz` / `*.npy`), curated reports under `runs/archzoo/`,
  `runs/multiarch_hic/`, `runs/final_pipeline/`, `runs/gat_hic/`, and the master report.

### Results highlights (H1, val chr6 KL / test chr9 KL, lower is better)

Source of truth: [`transofritto/runs/MASTER_EXPERIMENTS_REPORT.md`](transofritto/runs/MASTER_EXPERIMENTS_REPORT.md)
(3-seed mean ± sd unless noted; honest protocol; `9f` = base features, `10f` = 9f + Hi-C).

| Model | In | val chr6 KL | test chr9 KL |
|---|---|---|---|
| Frozen Soffritto teacher (full-chromosome) | 9f | 0.03687 | 0.03883 |
| Raw Soffritto, retrained | 9f | 0.03932 ± 0.00102 | 0.04096 ± 0.00219 |
| Raw Soffritto, retrained | 10f | 0.03887 ± 0.00098 | 0.04073 ± 0.00171 |
| **Soffritto + EMA 0.9999 (best single model)** | 10f | **0.03698 ± 0.00030** | **0.03536 ± 0.00058** |
| Teacher-stacked residual corrector (Option 1) | 10f | 0.03575 ± 0.00023 | 0.03727 ± 0.00031 |
| TimeMixer (Option 4, from scratch) | 10f | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 |
| Post-hoc 20-member ensemble (optimistic) | all | 0.03427 | 0.03474 |

- **Best single model:** Soffritto + EMA 0.9999, `10f` — val **0.03698** / test **0.03536**; beats
  raw Soffritto 3/3 seeds on both splits (`9f` EMA 0.03740 / 0.03585).
- **Best non-EMA single model:** teacher-stacked residual corrector (Option 1), `10f` mlp — val
  **0.03575** / test **0.03727** (`9f` conv 0.03610 / 0.03783); beats the frozen teacher on both
  splits, 3/3 seeds.
- **TimeMixer** `10f` — val **0.03734** / test **0.03829**; first from-scratch backbone to beat raw
  Soffritto 3/3 seeds on both splits. TimeMixer + EMA 0.99 is the 3rd-best single model (`10f`
  0.03649 / 0.03665).
- **Ensembling:** post-hoc 20-member all-arms ensemble val **0.03427** / test **0.03474** (log-prob
  average; 0.03457 prob average) — optimistic by construction (val-selected member pool).
- **Hi-C verdict:** largely null/mixed. As a 10th channel, Hi-C gives no seed-robust gain on strong
  full-chromosome models (Soffritto, EMA, TimeMixer, xLSTM; the stack Δ is architecture-confounded)
  and consistently helps only weak backbones (ModernTCN / TSMixer / DLinear) and some windowed
  models; GAT attention edge bias helps only the 9f GAT. There is no general Hi-C benefit.
- Full tables (Table A: prior trials, Table B: archzoo options 1–10), caveats and footnotes are in
  `transofritto/runs/MASTER_EXPERIMENTS_REPORT.md`; package-specific reports live under
  `transofritto/runs/{archzoo,multiarch_hic,final_pipeline,gat_hic}/` and in `GAT_HIC_SUMMARY.md`,
  `HIC50_SUMMARY.md`, `NIGHT_SUMMARY.md`, `ROUND_SUMMARY.md`. The experiment ledger is
  `.ivmex/progress.md`.

### How to run

Each package's README documents its CLI, environment and outputs:

- [`transofritto/hic_hybrid/README.md`](transofritto/hic_hybrid/README.md)
- [`transofritto/multiarch_hic/README.md`](transofritto/multiarch_hic/README.md)
- [`transofritto/archzoo_hic/README.md`](transofritto/archzoo_hic/README.md)
- [`transofritto/final_pipeline/README.md`](transofritto/final_pipeline/README.md)
- [`GAT/hic_gat/README.md`](GAT/hic_gat/README.md)

The Hi-C packages were developed in the `sago` conda environment (`transofritto/environment.yml`;
Python 3.11, PyTorch 2.6.0 on Apple Silicon MPS); the GAT package optionally uses
`torch_geometric` 2.8.1 and falls back to a built-in pure-PyTorch `GATv2Conv`.

Package READMEs were written in the original development layout, where the git checkout lived in a
`repo/` subdirectory and the project directory held `data/`, `runs/`, `scripts/`. In this repository
the git checkout **is** the repository root: use `PYTHONPATH=.` from the repo root (instead of
`PYTHONPATH=repo`), and read project paths `runs/...` / `data/...` as `transofritto/runs/...` /
`transofritto/data/...`.
