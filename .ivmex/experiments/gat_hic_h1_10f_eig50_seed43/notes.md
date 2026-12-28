# Run gat_hic_h1_10f_eig50_seed43

- **created_at:** 2026-12-22T12:15:47+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** Paired H1 honest-protocol GATxSoffritto: condition=10f_eig50 seed=43; val chr6 selection, test chr9 held out

## What was run

- cell: H1; protocol: **honest**; device: `mps`; GAT impl: `pyg:GATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/data/gat_hic/H1_features_hic_eig50.npz` (sha256 `8ff466f218857e9d…`), n_features=10
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC_eig50']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 10, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 100, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 43, "protocol": "honest"}
- seed: 43
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/train.log`
- artifacts: `{'out_dir': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43', 'model_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/best_model.pt', 'pred_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/preds_test.npy', 'preds_val_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/preds_val.npy', 'preds_logp_npz': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/preds_logp.npz', 'metrics_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/metrics.json', 'run_meta_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed43/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.63850 | 0.59839 | 0.59839 | 0.59839 | 1 | 8.601 |
| 2 | 0.62761 | 0.58813 | 0.58813 | 0.58813 | 2 | 6.372 |
| 3 | 0.61693 | 0.57744 | 0.57744 | 0.57744 | 3 | 5.769 |
| 4 | 0.60579 | 0.56570 | 0.56570 | 0.56570 | 4 | 6.043 |
| 5 | 0.59357 | 0.55236 | 0.55236 | 0.55236 | 5 | 6.061 |
| 6 | 0.57985 | 0.53692 | 0.53692 | 0.53692 | 6 | 5.882 |
| 7 | 0.56366 | 0.51892 | 0.51892 | 0.51892 | 7 | 5.808 |
| 8 | 0.54494 | 0.49801 | 0.49801 | 0.49801 | 8 | 6.298 |
| 9 | 0.52315 | 0.47413 | 0.47413 | 0.47413 | 9 | 6.164 |
| 10 | 0.49785 | 0.44766 | 0.44766 | 0.44766 | 10 | 6.002 |
| 11 | 0.46921 | 0.41960 | 0.41960 | 0.41960 | 11 | 6.264 |
| 12 | 0.43827 | 0.39170 | 0.39170 | 0.39170 | 12 | 5.936 |
| 13 | 0.40615 | 0.36621 | 0.36621 | 0.36621 | 13 | 6.173 |
| 14 | 0.37539 | 0.34538 | 0.34538 | 0.34538 | 14 | 5.878 |
| 15 | 0.34880 | 0.33057 | 0.33057 | 0.33057 | 15 | 5.811 |
| 16 | 0.32831 | 0.32123 | 0.32123 | 0.32123 | 16 | 5.901 |
| 17 | 0.31498 | 0.31493 | 0.31493 | 0.31493 | 17 | 5.921 |
| 18 | 0.30487 | 0.30880 | 0.30880 | 0.30880 | 18 | 5.665 |
| 19 | 0.29523 | 0.30087 | 0.30087 | 0.30087 | 19 | 6.025 |
| 20 | 0.28647 | 0.29015 | 0.29015 | 0.29015 | 20 | 6.077 |
| 21 | 0.27576 | 0.27629 | 0.27629 | 0.27629 | 21 | 6.243 |
| 22 | 0.26401 | 0.25989 | 0.25989 | 0.25989 | 22 | 5.954 |
| 23 | 0.25069 | 0.24180 | 0.24180 | 0.24180 | 23 | 5.586 |
| 24 | 0.23826 | 0.22366 | 0.22366 | 0.22366 | 24 | 6.145 |
| 25 | 0.22464 | 0.20752 | 0.20752 | 0.20752 | 25 | 5.703 |
| 26 | 0.21295 | 0.19470 | 0.19470 | 0.19470 | 26 | 5.962 |
| 27 | 0.20137 | 0.18531 | 0.18531 | 0.18531 | 27 | 5.789 |
| 28 | 0.19321 | 0.17840 | 0.17840 | 0.17840 | 28 | 5.702 |
| 29 | 0.18585 | 0.17270 | 0.17270 | 0.17270 | 29 | 6.075 |
| 30 | 0.18074 | 0.16739 | 0.16739 | 0.16739 | 30 | 6.303 |
| 31 | 0.17628 | 0.16195 | 0.16195 | 0.16195 | 31 | 6.191 |
| 32 | 0.17089 | 0.15621 | 0.15621 | 0.15621 | 32 | 5.865 |
| 33 | 0.16398 | 0.15039 | 0.15039 | 0.15039 | 33 | 6.018 |
| 34 | 0.15795 | 0.14517 | 0.14517 | 0.14517 | 34 | 6.183 |
| 35 | 0.14941 | 0.14135 | 0.14135 | 0.14135 | 35 | 6.371 |
| 36 | 0.14187 | 0.13905 | 0.13905 | 0.13905 | 36 | 5.877 |
| 37 | 0.13706 | 0.13649 | 0.13649 | 0.13649 | 37 | 6.038 |
| 38 | 0.13299 | 0.13218 | 0.13218 | 0.13218 | 38 | 6.070 |
| 39 | 0.12832 | 0.12646 | 0.12646 | 0.12646 | 39 | 6.052 |
| 40 | 0.12293 | 0.12091 | 0.12091 | 0.12091 | 40 | 5.778 |
| 41 | 0.12010 | 0.11771 | 0.11771 | 0.11771 | 41 | 5.464 |
| 42 | 0.11744 | 0.11510 | 0.11510 | 0.11510 | 42 | 5.820 |
| 43 | 0.11362 | 0.11253 | 0.11253 | 0.11253 | 43 | 6.009 |
| 44 | 0.11024 | 0.11007 | 0.11007 | 0.11007 | 44 | 5.909 |
| 45 | 0.10675 | 0.10825 | 0.10825 | 0.10825 | 45 | 5.801 |
| 46 | 0.10434 | 0.10692 | 0.10692 | 0.10692 | 46 | 5.921 |
| 47 | 0.10212 | 0.10339 | 0.10339 | 0.10339 | 47 | 6.012 |
| 48 | 0.09884 | 0.09926 | 0.09926 | 0.09926 | 48 | 6.032 |
| 49 | 0.09760 | 0.09784 | 0.09784 | 0.09784 | 49 | 5.908 |
| 50 | 0.09554 | 0.09832 | 0.09832 | 0.09784 | 49 | 5.884 |
| 51 | 0.09359 | 0.09742 | 0.09742 | 0.09742 | 51 | 5.963 |
| 52 | 0.09271 | 0.09516 | 0.09516 | 0.09516 | 52 | 6.157 |
| 53 | 0.09064 | 0.09211 | 0.09211 | 0.09211 | 53 | 6.197 |
| 54 | 0.08774 | 0.09075 | 0.09075 | 0.09075 | 54 | 5.828 |
| 55 | 0.08651 | 0.08890 | 0.08890 | 0.08890 | 55 | 6.178 |
| 56 | 0.08535 | 0.08762 | 0.08762 | 0.08762 | 56 | 5.826 |
| 57 | 0.08398 | 0.08841 | 0.08841 | 0.08762 | 56 | 6.138 |
| 58 | 0.08286 | 0.08726 | 0.08726 | 0.08726 | 58 | 6.170 |
| 59 | 0.08129 | 0.08407 | 0.08407 | 0.08407 | 59 | 6.004 |
| 60 | 0.08050 | 0.08353 | 0.08353 | 0.08353 | 60 | 6.011 |
| 61 | 0.07905 | 0.08373 | 0.08373 | 0.08353 | 60 | 6.049 |
| 62 | 0.07831 | 0.08186 | 0.08186 | 0.08186 | 62 | 6.274 |
| 63 | 0.07683 | 0.08010 | 0.08010 | 0.08010 | 63 | 5.987 |
| 64 | 0.07609 | 0.07954 | 0.07954 | 0.07954 | 64 | 6.142 |
| 65 | 0.07459 | 0.07859 | 0.07859 | 0.07859 | 65 | 5.998 |
| 66 | 0.07337 | 0.07713 | 0.07713 | 0.07713 | 66 | 5.897 |
| 67 | 0.07236 | 0.07618 | 0.07618 | 0.07618 | 67 | 6.020 |
| 68 | 0.07185 | 0.07450 | 0.07450 | 0.07450 | 68 | 6.004 |
| 69 | 0.07012 | 0.07450 | 0.07450 | 0.07450 | 68 | 5.931 |
| 70 | 0.06926 | 0.07296 | 0.07296 | 0.07296 | 70 | 5.953 |
| 71 | 0.06854 | 0.07257 | 0.07257 | 0.07257 | 71 | 6.033 |
| 72 | 0.06756 | 0.07072 | 0.07072 | 0.07072 | 72 | 6.116 |
| 73 | 0.06647 | 0.07101 | 0.07101 | 0.07072 | 72 | 6.009 |
| 74 | 0.06579 | 0.06902 | 0.06902 | 0.06902 | 74 | 6.102 |
| 75 | 0.06581 | 0.06956 | 0.06956 | 0.06902 | 74 | 5.631 |
| 76 | 0.06415 | 0.06907 | 0.06907 | 0.06902 | 74 | 5.929 |
| 77 | 0.06350 | 0.06696 | 0.06696 | 0.06696 | 77 | 6.033 |
| 78 | 0.06286 | 0.06698 | 0.06698 | 0.06696 | 77 | 5.969 |
| 79 | 0.06148 | 0.06881 | 0.06881 | 0.06696 | 77 | 6.145 |
| 80 | 0.06146 | 0.06698 | 0.06698 | 0.06696 | 77 | 5.907 |
| 81 | 0.06053 | 0.06452 | 0.06452 | 0.06452 | 81 | 5.690 |
| 82 | 0.06155 | 0.06402 | 0.06402 | 0.06402 | 82 | 6.359 |
| 83 | 0.06148 | 0.06416 | 0.06416 | 0.06402 | 82 | 5.904 |
| 84 | 0.05917 | 0.06846 | 0.06846 | 0.06402 | 82 | 5.904 |
| 85 | 0.06017 | 0.06888 | 0.06888 | 0.06402 | 82 | 5.576 |
| 86 | 0.05905 | 0.06471 | 0.06471 | 0.06402 | 82 | 5.943 |
| 87 | 0.05820 | 0.06172 | 0.06172 | 0.06172 | 87 | 5.990 |
| 88 | 0.05900 | 0.06171 | 0.06171 | 0.06172 | 87 | 5.792 |
| 89 | 0.05957 | 0.06132 | 0.06132 | 0.06132 | 89 | 6.311 |
| 90 | 0.05802 | 0.06347 | 0.06347 | 0.06132 | 89 | 6.156 |
| 91 | 0.05726 | 0.06459 | 0.06459 | 0.06132 | 89 | 6.357 |
| 92 | 0.05662 | 0.06259 | 0.06259 | 0.06132 | 89 | 6.309 |
| 93 | 0.05669 | 0.06001 | 0.06001 | 0.06001 | 93 | 6.245 |
| 94 | 0.05648 | 0.05974 | 0.05974 | 0.05974 | 94 | 6.481 |
| 95 | 0.05644 | 0.06044 | 0.06044 | 0.05974 | 94 | 6.137 |
| 96 | 0.05537 | 0.06213 | 0.06213 | 0.05974 | 94 | 6.253 |
| 97 | 0.05552 | 0.06227 | 0.06227 | 0.05974 | 94 | 6.153 |
| 98 | 0.05527 | 0.06033 | 0.06033 | 0.05974 | 94 | 5.989 |
| 99 | 0.05443 | 0.05926 | 0.05926 | 0.05926 | 99 | 6.245 |
| 100 | 0.05540 | 0.05956 | 0.05956 | 0.05926 | 99 | 5.814 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 99,
  "epochs_run": 100,
  "val": {
    "KL": 0.059255544244894195,
    "MAE": 0.012287816927924444,
    "MSE": 0.0003836464890306038,
    "RMSE": 0.019586895849792122,
    "SpearmanR": 0.9180755488787156,
    "Wasserstein": 0.5284564138399839,
    "KSstat": 0.30251346499102333,
    "KL_batchmean_rows": 0.059255544239852964
  },
  "test": {
    "KL": 0.05712756908669894,
    "MAE": 0.012127025635869022,
    "MSE": 0.00035893247585761835,
    "RMSE": 0.018945513343734403,
    "SpearmanR": 0.9003699611919772,
    "Wasserstein": 0.5335325554718223,
    "KSstat": 0.2963362068965517,
    "KL_batchmean_rows": 0.05712756891863022
  },
  "test_reload_check_abs_delta": 2.4811446577843732e-09
}
```

## Notes

[honest] best epoch 99 (100 epochs run, 608.1s on mps, pyg:GATv2Conv). VAL chr6: KL 0.05926, Sp 0.9181. TEST chr9: KL 0.05713, Sp 0.9004. Reload delta 2.48e-09.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* This run uses the **native 50 kb** compartment eigenvector as the 10th node feature: `HiC_eig50` from `data/H1_genomic_hic.csv` (masked bins 0.0, 0 NaN/Inf), stored as `data/gat_hic/H1_features_hic_eig50.npz` (first 9 columns byte-identical to `repo/GAT/data/H1_features.npz`, col 10 == `HiC_eig50` == `hic50kb.hic_eig50`). Checks: `data/gat_hic/alignment_H1_eig50.json`.
* Honest protocol: train chr1–22 \ {6,9}; selection/early-stop on val chr6; test chr9 evaluated once after training with the best checkpoint; 100-epoch cap (binding: early stopping never triggered).
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`; GAT overview: `transofritto/runs/GAT_HIC_SUMMARY.md` (§8b).
