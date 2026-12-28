# Run gat_hic_h1_10f_eig50_seed44

- **created_at:** 2026-12-22T12:15:47+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** Paired H1 honest-protocol GATxSoffritto: condition=10f_eig50 seed=44; val chr6 selection, test chr9 held out

## What was run

- cell: H1; protocol: **honest**; device: `mps`; GAT impl: `pyg:GATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/data/gat_hic/H1_features_hic_eig50.npz` (sha256 `8ff466f218857e9d…`), n_features=10
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC_eig50']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 10, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 100, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 44, "protocol": "honest"}
- seed: 44
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/train.log`
- artifacts: `{'out_dir': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44', 'model_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/best_model.pt', 'pred_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/preds_test.npy', 'preds_val_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/preds_val.npy', 'preds_logp_npz': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/preds_logp.npz', 'metrics_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/metrics.json', 'run_meta_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed44/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.64308 | 0.59886 | 0.59886 | 0.59886 | 1 | 8.601 |
| 2 | 0.62884 | 0.58518 | 0.58518 | 0.58518 | 2 | 6.372 |
| 3 | 0.61500 | 0.57110 | 0.57110 | 0.57110 | 3 | 6.041 |
| 4 | 0.60068 | 0.55594 | 0.55594 | 0.55594 | 4 | 5.883 |
| 5 | 0.58531 | 0.53912 | 0.53912 | 0.53912 | 5 | 5.950 |
| 6 | 0.56820 | 0.52014 | 0.52014 | 0.52014 | 6 | 5.882 |
| 7 | 0.54883 | 0.49864 | 0.49864 | 0.49864 | 7 | 5.807 |
| 8 | 0.52665 | 0.47446 | 0.47446 | 0.47446 | 8 | 6.106 |
| 9 | 0.50157 | 0.44777 | 0.44777 | 0.44777 | 9 | 5.897 |
| 10 | 0.47368 | 0.41921 | 0.41921 | 0.41921 | 10 | 5.971 |
| 11 | 0.44297 | 0.39001 | 0.39001 | 0.39001 | 11 | 6.097 |
| 12 | 0.41154 | 0.36197 | 0.36197 | 0.36197 | 12 | 5.941 |
| 13 | 0.37972 | 0.33720 | 0.33720 | 0.33720 | 13 | 6.191 |
| 14 | 0.35131 | 0.31771 | 0.31771 | 0.31771 | 14 | 5.977 |
| 15 | 0.32726 | 0.30457 | 0.30457 | 0.30457 | 15 | 6.131 |
| 16 | 0.30880 | 0.29711 | 0.29711 | 0.29711 | 16 | 5.931 |
| 17 | 0.29697 | 0.29324 | 0.29324 | 0.29324 | 17 | 5.671 |
| 18 | 0.28808 | 0.29071 | 0.29071 | 0.29071 | 18 | 5.880 |
| 19 | 0.28034 | 0.28770 | 0.28770 | 0.28770 | 19 | 6.038 |
| 20 | 0.27431 | 0.28287 | 0.28287 | 0.28287 | 20 | 5.832 |
| 21 | 0.26649 | 0.27514 | 0.27514 | 0.27514 | 21 | 6.011 |
| 22 | 0.25706 | 0.26410 | 0.26410 | 0.26410 | 22 | 5.964 |
| 23 | 0.24930 | 0.25026 | 0.25026 | 0.25026 | 23 | 5.760 |
| 24 | 0.23804 | 0.23458 | 0.23458 | 0.23458 | 24 | 5.946 |
| 25 | 0.22580 | 0.21834 | 0.21834 | 0.21834 | 25 | 5.807 |
| 26 | 0.21349 | 0.20270 | 0.20270 | 0.20270 | 26 | 6.101 |
| 27 | 0.20294 | 0.18847 | 0.18847 | 0.18847 | 27 | 5.819 |
| 28 | 0.19197 | 0.17616 | 0.17616 | 0.17616 | 28 | 5.932 |
| 29 | 0.18312 | 0.16588 | 0.16588 | 0.16588 | 29 | 5.742 |
| 30 | 0.17525 | 0.15733 | 0.15733 | 0.15733 | 30 | 5.833 |
| 31 | 0.16845 | 0.14994 | 0.14994 | 0.14994 | 31 | 5.760 |
| 32 | 0.16131 | 0.14328 | 0.14328 | 0.14328 | 32 | 5.961 |
| 33 | 0.15395 | 0.13754 | 0.13754 | 0.13754 | 33 | 5.910 |
| 34 | 0.14650 | 0.13315 | 0.13315 | 0.13315 | 34 | 5.847 |
| 35 | 0.14037 | 0.13006 | 0.13006 | 0.13006 | 35 | 6.114 |
| 36 | 0.13510 | 0.12748 | 0.12748 | 0.12748 | 36 | 6.098 |
| 37 | 0.13204 | 0.12413 | 0.12413 | 0.12413 | 37 | 6.090 |
| 38 | 0.12760 | 0.11970 | 0.11970 | 0.11970 | 38 | 6.156 |
| 39 | 0.12245 | 0.11487 | 0.11487 | 0.11487 | 39 | 6.046 |
| 40 | 0.11888 | 0.11183 | 0.11183 | 0.11183 | 40 | 5.874 |
| 41 | 0.11655 | 0.10994 | 0.10994 | 0.10994 | 41 | 6.127 |
| 42 | 0.11400 | 0.10785 | 0.10785 | 0.10785 | 42 | 6.060 |
| 43 | 0.11099 | 0.10613 | 0.10613 | 0.10613 | 43 | 6.218 |
| 44 | 0.10870 | 0.10611 | 0.10611 | 0.10611 | 44 | 5.887 |
| 45 | 0.10564 | 0.10498 | 0.10498 | 0.10498 | 45 | 6.203 |
| 46 | 0.10221 | 0.10162 | 0.10162 | 0.10162 | 46 | 6.013 |
| 47 | 0.09978 | 0.09793 | 0.09793 | 0.09793 | 47 | 6.030 |
| 48 | 0.09777 | 0.09601 | 0.09601 | 0.09601 | 48 | 6.014 |
| 49 | 0.09527 | 0.09499 | 0.09499 | 0.09499 | 49 | 5.907 |
| 50 | 0.09356 | 0.09543 | 0.09543 | 0.09499 | 49 | 5.897 |
| 51 | 0.09200 | 0.09516 | 0.09516 | 0.09499 | 49 | 5.945 |
| 52 | 0.09054 | 0.09298 | 0.09298 | 0.09298 | 52 | 6.162 |
| 53 | 0.08856 | 0.09056 | 0.09056 | 0.09056 | 53 | 5.927 |
| 54 | 0.08755 | 0.08924 | 0.08924 | 0.08924 | 54 | 6.098 |
| 55 | 0.08682 | 0.08957 | 0.08957 | 0.08924 | 54 | 6.133 |
| 56 | 0.08530 | 0.08877 | 0.08877 | 0.08877 | 56 | 5.871 |
| 57 | 0.08323 | 0.08618 | 0.08618 | 0.08618 | 57 | 6.143 |
| 58 | 0.08181 | 0.08496 | 0.08496 | 0.08496 | 58 | 6.165 |
| 59 | 0.08068 | 0.08390 | 0.08390 | 0.08390 | 59 | 5.846 |
| 60 | 0.07990 | 0.08341 | 0.08341 | 0.08341 | 60 | 5.947 |
| 61 | 0.07870 | 0.08200 | 0.08200 | 0.08200 | 61 | 6.236 |
| 62 | 0.07762 | 0.08029 | 0.08029 | 0.08029 | 62 | 6.307 |
| 63 | 0.07602 | 0.07806 | 0.07806 | 0.07806 | 63 | 5.988 |
| 64 | 0.07467 | 0.07748 | 0.07748 | 0.07748 | 64 | 6.143 |
| 65 | 0.07358 | 0.07788 | 0.07788 | 0.07748 | 64 | 5.809 |
| 66 | 0.07329 | 0.07638 | 0.07638 | 0.07638 | 66 | 5.907 |
| 67 | 0.07162 | 0.07491 | 0.07491 | 0.07491 | 67 | 6.024 |
| 68 | 0.07047 | 0.07484 | 0.07484 | 0.07484 | 68 | 5.935 |
| 69 | 0.06956 | 0.07496 | 0.07496 | 0.07484 | 68 | 6.161 |
| 70 | 0.06899 | 0.07321 | 0.07321 | 0.07321 | 70 | 5.968 |
| 71 | 0.06804 | 0.07250 | 0.07250 | 0.07250 | 71 | 6.036 |
| 72 | 0.06697 | 0.07224 | 0.07224 | 0.07224 | 72 | 6.112 |
| 73 | 0.06627 | 0.07063 | 0.07063 | 0.07063 | 73 | 6.056 |
| 74 | 0.06575 | 0.06924 | 0.06924 | 0.06924 | 74 | 6.058 |
| 75 | 0.06560 | 0.06937 | 0.06937 | 0.06924 | 74 | 5.829 |
| 76 | 0.06408 | 0.06963 | 0.06963 | 0.06924 | 74 | 6.088 |
| 77 | 0.06350 | 0.06847 | 0.06847 | 0.06847 | 77 | 5.956 |
| 78 | 0.06291 | 0.06748 | 0.06748 | 0.06748 | 78 | 5.937 |
| 79 | 0.06179 | 0.06721 | 0.06721 | 0.06721 | 79 | 6.108 |
| 80 | 0.06122 | 0.06780 | 0.06780 | 0.06721 | 79 | 5.793 |
| 81 | 0.06022 | 0.06737 | 0.06737 | 0.06721 | 79 | 5.957 |
| 82 | 0.05999 | 0.06600 | 0.06600 | 0.06600 | 82 | 5.992 |
| 83 | 0.05937 | 0.06508 | 0.06508 | 0.06508 | 83 | 5.919 |
| 84 | 0.05915 | 0.06602 | 0.06602 | 0.06508 | 83 | 5.890 |
| 85 | 0.05874 | 0.06581 | 0.06581 | 0.06508 | 83 | 5.803 |
| 86 | 0.05840 | 0.06443 | 0.06443 | 0.06443 | 86 | 5.814 |
| 87 | 0.05770 | 0.06382 | 0.06382 | 0.06382 | 87 | 5.880 |
| 88 | 0.05694 | 0.06381 | 0.06381 | 0.06382 | 87 | 5.817 |
| 89 | 0.05745 | 0.06371 | 0.06371 | 0.06371 | 89 | 6.112 |
| 90 | 0.05595 | 0.06311 | 0.06311 | 0.06311 | 90 | 6.196 |
| 91 | 0.05520 | 0.06205 | 0.06205 | 0.06205 | 91 | 6.058 |
| 92 | 0.05499 | 0.06248 | 0.06248 | 0.06205 | 91 | 6.157 |
| 93 | 0.05483 | 0.06277 | 0.06277 | 0.06205 | 91 | 6.117 |
| 94 | 0.05469 | 0.06161 | 0.06161 | 0.06161 | 94 | 6.202 |
| 95 | 0.05409 | 0.06161 | 0.06161 | 0.06161 | 94 | 6.059 |
| 96 | 0.05395 | 0.06110 | 0.06110 | 0.06110 | 96 | 5.985 |
| 97 | 0.05327 | 0.06094 | 0.06094 | 0.06094 | 97 | 6.344 |
| 98 | 0.05320 | 0.06075 | 0.06075 | 0.06075 | 98 | 6.240 |
| 99 | 0.05272 | 0.06035 | 0.06035 | 0.06035 | 99 | 5.817 |
| 100 | 0.05223 | 0.06026 | 0.06026 | 0.06026 | 100 | 6.240 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 100,
  "epochs_run": 100,
  "val": {
    "KL": 0.06026132877009514,
    "MAE": 0.012529206624322258,
    "MSE": 0.00040782836791062834,
    "RMSE": 0.020194760902536784,
    "SpearmanR": 0.9188840843076426,
    "Wasserstein": 0.5343385319905471,
    "KSstat": 0.2999700777977259,
    "KL_batchmean_rows": 0.06026132876195429
  },
  "test": {
    "KL": 0.055105659040501305,
    "MAE": 0.01190062997619908,
    "MSE": 0.00035103523236289794,
    "RMSE": 0.01873593425380485,
    "SpearmanR": 0.9023213856460407,
    "Wasserstein": 0.5151474274353152,
    "KSstat": 0.29429446460980035,
    "KL_batchmean_rows": 0.05510565886904526
  },
  "test_reload_check_abs_delta": 3.677916332600617e-09
}
```

## Notes

[honest] best epoch 100 (100 epochs run, 607.2s on mps, pyg:GATv2Conv). VAL chr6: KL 0.06026, Sp 0.9189. TEST chr9: KL 0.05511, Sp 0.9023. Reload delta 3.68e-09.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* This run uses the **native 50 kb** compartment eigenvector as the 10th node feature: `HiC_eig50` from `data/H1_genomic_hic.csv` (masked bins 0.0, 0 NaN/Inf), stored as `data/gat_hic/H1_features_hic_eig50.npz` (first 9 columns byte-identical to `repo/GAT/data/H1_features.npz`, col 10 == `HiC_eig50` == `hic50kb.hic_eig50`). Checks: `data/gat_hic/alignment_H1_eig50.json`.
* Honest protocol: train chr1–22 \ {6,9}; selection/early-stop on val chr6; test chr9 evaluated once after training with the best checkpoint; 100-epoch cap (binding: early stopping never triggered).
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`; GAT overview: `transofritto/runs/GAT_HIC_SUMMARY.md` (§8b).
