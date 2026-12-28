# Run gat_hic_smoke_h1_10f_mps

- **created_at:** 2026-12-22T08:05:24+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** 2-epoch smoke test (h1_10f_mps)

## What was run

- cell: H1; protocol: **honest**; device: `mps`; GAT impl: `pyg:GATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/data/gat_hic/H1_features_hic.npz` (sha256 `38788dd12a5d8870…`), n_features=10
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 10, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 2, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 42, "protocol": "honest"}
- seed: 42
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=True
- log: `runs/gat_hic/_smoke/h1_10f_mps/train.log`
- artifacts: `{'out_dir': 'runs/gat_hic/_smoke/h1_10f_mps', 'model_out': 'runs/gat_hic/_smoke/h1_10f_mps/best_model.pt', 'pred_out': 'runs/gat_hic/_smoke/h1_10f_mps/preds_test.npy', 'preds_val_out': 'runs/gat_hic/_smoke/h1_10f_mps/preds_val.npy', 'preds_logp_npz': 'runs/gat_hic/_smoke/h1_10f_mps/preds_logp.npz', 'metrics_out': 'runs/gat_hic/_smoke/h1_10f_mps/metrics.json', 'run_meta_out': 'runs/gat_hic/_smoke/h1_10f_mps/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.62842 | 0.58980 | 0.58980 | 0.58980 | 1 | 6.706 |
| 2 | 0.61603 | 0.57746 | 0.57746 | 0.57746 | 2 | 4.139 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 2,
  "epochs_run": 2,
  "val": {
    "KL": 0.5774641620292604,
    "MAE": 0.05533091626113721,
    "MSE": 0.004003258636871584,
    "RMSE": 0.06327130974518849,
    "SpearmanR": 0.253983409742411,
    "Wasserstein": 3.359001060970234,
    "KSstat": 0.5558984141232794,
    "KL_batchmean_rows": 0.5774641620378316
  },
  "test": {
    "KL": 0.5639159213536418,
    "MAE": 0.054407755941598045,
    "MSE": 0.003908696210385703,
    "RMSE": 0.0625195666202646,
    "SpearmanR": 0.28050766027458107,
    "Wasserstein": 3.362469051041581,
    "KSstat": 0.5506749092558983,
    "KL_batchmean_rows": 0.563915921050581
  },
  "test_reload_check_abs_delta": 6.251826834002827e-10
}
```

## Notes

[honest] best epoch 2 (2 epochs run, 15.0s on mps, pyg:GATv2Conv). VAL chr6: KL 0.57746, Sp 0.2540. TEST chr9: KL 0.56392, Sp 0.2805. Reload delta 6.25e-10.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).
