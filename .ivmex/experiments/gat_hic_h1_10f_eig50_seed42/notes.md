# Run gat_hic_h1_10f_eig50_seed42

- **created_at:** 2026-12-22T12:15:47+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** Paired H1 honest-protocol GATxSoffritto: condition=10f_eig50 seed=42; val chr6 selection, test chr9 held out

## What was run

- cell: H1; protocol: **honest**; device: `mps`; GAT impl: `pyg:GATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/data/gat_hic/H1_features_hic_eig50.npz` (sha256 `8ff466f218857e9d…`), n_features=10
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC_eig50']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 10, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 100, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 42, "protocol": "honest"}
- seed: 42
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/train.log`
- artifacts: `{'out_dir': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42', 'model_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/best_model.pt', 'pred_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/preds_test.npy', 'preds_val_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/preds_val.npy', 'preds_logp_npz': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/preds_logp.npz', 'metrics_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/metrics.json', 'run_meta_out': '/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/gat_hic_h1_10f_eig50_seed42/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.62866 | 0.58904 | 0.58904 | 0.58904 | 1 | 8.601 |
| 2 | 0.61627 | 0.57667 | 0.57667 | 0.57667 | 2 | 6.551 |
| 3 | 0.60362 | 0.56348 | 0.56348 | 0.56348 | 3 | 5.843 |
| 4 | 0.59015 | 0.54894 | 0.54894 | 0.54894 | 4 | 6.014 |
| 5 | 0.57515 | 0.53257 | 0.53257 | 0.53257 | 5 | 6.329 |
| 6 | 0.55834 | 0.51392 | 0.51392 | 0.51392 | 6 | 6.307 |
| 7 | 0.53891 | 0.49273 | 0.49273 | 0.49273 | 7 | 6.325 |
| 8 | 0.51670 | 0.46897 | 0.46897 | 0.46897 | 8 | 5.961 |
| 9 | 0.49177 | 0.44300 | 0.44300 | 0.44300 | 9 | 6.064 |
| 10 | 0.46363 | 0.41572 | 0.41572 | 0.41572 | 10 | 6.303 |
| 11 | 0.43392 | 0.38860 | 0.38860 | 0.38860 | 11 | 6.371 |
| 12 | 0.40284 | 0.36350 | 0.36350 | 0.36350 | 12 | 5.976 |
| 13 | 0.37369 | 0.34220 | 0.34220 | 0.34220 | 13 | 5.960 |
| 14 | 0.34743 | 0.32564 | 0.32564 | 0.32564 | 14 | 5.963 |
| 15 | 0.32541 | 0.31349 | 0.31349 | 0.31349 | 15 | 6.006 |
| 16 | 0.30853 | 0.30439 | 0.30439 | 0.30439 | 16 | 5.779 |
| 17 | 0.29573 | 0.29686 | 0.29686 | 0.29686 | 17 | 6.123 |
| 18 | 0.28605 | 0.28968 | 0.28968 | 0.28968 | 18 | 6.083 |
| 19 | 0.27797 | 0.28191 | 0.28191 | 0.28191 | 19 | 6.031 |
| 20 | 0.27101 | 0.27291 | 0.27291 | 0.27291 | 20 | 6.278 |
| 21 | 0.26390 | 0.26245 | 0.26245 | 0.26245 | 21 | 5.814 |
| 22 | 0.25543 | 0.25087 | 0.25087 | 0.25087 | 22 | 5.866 |
| 23 | 0.24534 | 0.23886 | 0.23886 | 0.23886 | 23 | 5.976 |
| 24 | 0.23558 | 0.22708 | 0.22708 | 0.22708 | 24 | 6.188 |
| 25 | 0.22541 | 0.21605 | 0.21605 | 0.21605 | 25 | 6.487 |
| 26 | 0.21548 | 0.20609 | 0.20609 | 0.20609 | 26 | 5.990 |
| 27 | 0.20625 | 0.19735 | 0.19735 | 0.19735 | 27 | 6.151 |
| 28 | 0.19823 | 0.18977 | 0.18977 | 0.18977 | 28 | 6.044 |
| 29 | 0.19127 | 0.18314 | 0.18314 | 0.18314 | 29 | 6.137 |
| 30 | 0.18534 | 0.17707 | 0.17707 | 0.17707 | 30 | 6.207 |
| 31 | 0.18013 | 0.17113 | 0.17113 | 0.17113 | 31 | 5.926 |
| 32 | 0.17339 | 0.16509 | 0.16509 | 0.16509 | 32 | 5.859 |
| 33 | 0.16753 | 0.15895 | 0.15895 | 0.15895 | 33 | 5.928 |
| 34 | 0.15999 | 0.15283 | 0.15283 | 0.15283 | 34 | 6.234 |
| 35 | 0.15299 | 0.14693 | 0.14693 | 0.14693 | 35 | 6.021 |
| 36 | 0.14577 | 0.14131 | 0.14131 | 0.14131 | 36 | 6.016 |
| 37 | 0.13816 | 0.13586 | 0.13586 | 0.13586 | 37 | 5.811 |
| 38 | 0.13251 | 0.13069 | 0.13069 | 0.13069 | 38 | 5.710 |
| 39 | 0.12674 | 0.12587 | 0.12587 | 0.12587 | 39 | 5.823 |
| 40 | 0.12258 | 0.12144 | 0.12144 | 0.12144 | 40 | 5.975 |
| 41 | 0.11733 | 0.11713 | 0.11713 | 0.11713 | 41 | 5.647 |
| 42 | 0.11339 | 0.11329 | 0.11329 | 0.11329 | 42 | 6.128 |
| 43 | 0.11071 | 0.10955 | 0.10955 | 0.10955 | 43 | 6.124 |
| 44 | 0.10645 | 0.10644 | 0.10644 | 0.10644 | 44 | 6.083 |
| 45 | 0.10280 | 0.10320 | 0.10320 | 0.10320 | 45 | 6.367 |
| 46 | 0.10128 | 0.09989 | 0.09989 | 0.09989 | 46 | 6.246 |
| 47 | 0.09841 | 0.09683 | 0.09683 | 0.09683 | 47 | 6.086 |
| 48 | 0.09626 | 0.09427 | 0.09427 | 0.09427 | 48 | 6.218 |
| 49 | 0.09399 | 0.09211 | 0.09211 | 0.09211 | 49 | 6.306 |
| 50 | 0.09221 | 0.09059 | 0.09059 | 0.09059 | 50 | 6.380 |
| 51 | 0.09026 | 0.08875 | 0.08875 | 0.08875 | 51 | 6.380 |
| 52 | 0.08867 | 0.08673 | 0.08673 | 0.08673 | 52 | 6.154 |
| 53 | 0.08678 | 0.08439 | 0.08439 | 0.08439 | 53 | 6.254 |
| 54 | 0.08567 | 0.08311 | 0.08311 | 0.08311 | 54 | 6.126 |
| 55 | 0.08362 | 0.08244 | 0.08244 | 0.08244 | 55 | 5.938 |
| 56 | 0.08195 | 0.08091 | 0.08091 | 0.08091 | 56 | 6.144 |
| 57 | 0.08094 | 0.07954 | 0.07954 | 0.07954 | 57 | 6.364 |
| 58 | 0.07902 | 0.07825 | 0.07825 | 0.07825 | 58 | 6.085 |
| 59 | 0.07826 | 0.07707 | 0.07707 | 0.07707 | 59 | 5.730 |
| 60 | 0.07606 | 0.07638 | 0.07638 | 0.07638 | 60 | 6.057 |
| 61 | 0.07508 | 0.07488 | 0.07488 | 0.07488 | 61 | 6.755 |
| 62 | 0.07359 | 0.07337 | 0.07337 | 0.07337 | 62 | 5.989 |
| 63 | 0.07301 | 0.07261 | 0.07261 | 0.07261 | 63 | 6.131 |
| 64 | 0.07178 | 0.07210 | 0.07210 | 0.07210 | 64 | 6.053 |
| 65 | 0.07076 | 0.07086 | 0.07086 | 0.07086 | 65 | 6.110 |
| 66 | 0.06958 | 0.06949 | 0.06949 | 0.06949 | 66 | 6.166 |
| 67 | 0.06820 | 0.06888 | 0.06888 | 0.06888 | 67 | 6.061 |
| 68 | 0.06779 | 0.06811 | 0.06811 | 0.06811 | 68 | 6.444 |
| 69 | 0.06603 | 0.06705 | 0.06705 | 0.06705 | 69 | 6.067 |
| 70 | 0.06559 | 0.06582 | 0.06582 | 0.06582 | 70 | 6.030 |
| 71 | 0.06522 | 0.06494 | 0.06494 | 0.06494 | 71 | 6.453 |
| 72 | 0.06393 | 0.06457 | 0.06457 | 0.06457 | 72 | 6.397 |
| 73 | 0.06261 | 0.06346 | 0.06346 | 0.06346 | 73 | 6.234 |
| 74 | 0.06270 | 0.06216 | 0.06216 | 0.06216 | 74 | 6.323 |
| 75 | 0.06119 | 0.06151 | 0.06151 | 0.06151 | 75 | 6.328 |
| 76 | 0.06059 | 0.06156 | 0.06156 | 0.06151 | 75 | 5.827 |
| 77 | 0.06014 | 0.06098 | 0.06098 | 0.06098 | 77 | 6.353 |
| 78 | 0.05987 | 0.06012 | 0.06012 | 0.06012 | 78 | 6.234 |
| 79 | 0.05863 | 0.06005 | 0.06005 | 0.06005 | 79 | 6.051 |
| 80 | 0.05852 | 0.05923 | 0.05923 | 0.05923 | 80 | 6.159 |
| 81 | 0.05817 | 0.05901 | 0.05901 | 0.05901 | 81 | 6.309 |
| 82 | 0.05747 | 0.05968 | 0.05968 | 0.05901 | 81 | 6.279 |
| 83 | 0.05714 | 0.05941 | 0.05941 | 0.05901 | 81 | 5.960 |
| 84 | 0.05655 | 0.05835 | 0.05835 | 0.05835 | 84 | 5.915 |
| 85 | 0.05587 | 0.05833 | 0.05833 | 0.05833 | 85 | 6.589 |
| 86 | 0.05592 | 0.05778 | 0.05778 | 0.05778 | 86 | 6.040 |
| 87 | 0.05533 | 0.05812 | 0.05812 | 0.05778 | 86 | 6.235 |
| 88 | 0.05573 | 0.05789 | 0.05789 | 0.05778 | 86 | 6.428 |
| 89 | 0.05551 | 0.05761 | 0.05761 | 0.05761 | 89 | 6.140 |
| 90 | 0.05383 | 0.05654 | 0.05654 | 0.05654 | 90 | 5.902 |
| 91 | 0.05397 | 0.05673 | 0.05673 | 0.05654 | 90 | 6.070 |
| 92 | 0.05500 | 0.05623 | 0.05623 | 0.05623 | 92 | 6.248 |
| 93 | 0.05369 | 0.05723 | 0.05723 | 0.05623 | 92 | 6.210 |
| 94 | 0.05413 | 0.05742 | 0.05742 | 0.05623 | 92 | 5.926 |
| 95 | 0.05377 | 0.05562 | 0.05562 | 0.05562 | 95 | 6.234 |
| 96 | 0.05193 | 0.05564 | 0.05564 | 0.05562 | 95 | 6.144 |
| 97 | 0.05333 | 0.05526 | 0.05526 | 0.05526 | 97 | 6.167 |
| 98 | 0.05279 | 0.05582 | 0.05582 | 0.05526 | 97 | 6.232 |
| 99 | 0.05223 | 0.05579 | 0.05579 | 0.05526 | 97 | 4.559 |
| 100 | 0.05159 | 0.05532 | 0.05532 | 0.05526 | 97 | 4.390 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 97,
  "epochs_run": 100,
  "val": {
    "KL": 0.05525821340845516,
    "MAE": 0.012103796263742032,
    "MSE": 0.00035854320207681563,
    "RMSE": 0.01893523704833968,
    "SpearmanR": 0.9214280335928593,
    "Wasserstein": 0.5199685742528178,
    "KSstat": 0.30099865350089766,
    "KL_batchmean_rows": 0.05525821339790747
  },
  "test": {
    "KL": 0.05681535290443594,
    "MAE": 0.012258464009496713,
    "MSE": 0.000357708926255471,
    "RMSE": 0.018913194501603135,
    "SpearmanR": 0.9012624423257645,
    "Wasserstein": 0.5385597656474408,
    "KSstat": 0.2937273139745917,
    "KL_batchmean_rows": 0.056815352732520925
  },
  "test_reload_check_abs_delta": 3.137314331935759e-09
}
```

## Notes

[honest] best epoch 97 (100 epochs run, 616.2s on mps, pyg:GATv2Conv). VAL chr6: KL 0.05526, Sp 0.9214. TEST chr9: KL 0.05682, Sp 0.9013. Reload delta 3.14e-09.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* This run uses the **native 50 kb** compartment eigenvector as the 10th node feature: `HiC_eig50` from `data/H1_genomic_hic.csv` (masked bins 0.0, 0 NaN/Inf), stored as `data/gat_hic/H1_features_hic_eig50.npz` (first 9 columns byte-identical to `repo/GAT/data/H1_features.npz`, col 10 == `HiC_eig50` == `hic50kb.hic_eig50`). Checks: `data/gat_hic/alignment_H1_eig50.json`.
* Honest protocol: train chr1–22 \ {6,9}; selection/early-stop on val chr6; test chr9 evaluated once after training with the best checkpoint; 100-epoch cap (binding: early stopping never triggered).
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`; GAT overview: `transofritto/runs/GAT_HIC_SUMMARY.md` (§8b).
