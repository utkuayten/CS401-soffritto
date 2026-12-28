# Run gat_hic_smoke_h1_9f_cpu

- **created_at:** 2026-12-22T08:05:41+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** 2-epoch smoke test (h1_9f_cpu)

## What was run

- cell: H1; protocol: **honest**; device: `cpu`; GAT impl: `pyg:GATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/GAT/data/H1_features.npz` (sha256 `d371476519af8f9b…`), n_features=9
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 9, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 2, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 42, "protocol": "honest"}
- seed: 42
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=True
- log: `runs/gat_hic/_smoke/h1_9f_cpu/train.log`
- artifacts: `{'out_dir': 'runs/gat_hic/_smoke/h1_9f_cpu', 'model_out': 'runs/gat_hic/_smoke/h1_9f_cpu/best_model.pt', 'pred_out': 'runs/gat_hic/_smoke/h1_9f_cpu/preds_test.npy', 'preds_val_out': 'runs/gat_hic/_smoke/h1_9f_cpu/preds_val.npy', 'preds_logp_npz': 'runs/gat_hic/_smoke/h1_9f_cpu/preds_logp.npz', 'metrics_out': 'runs/gat_hic/_smoke/h1_9f_cpu/metrics.json', 'run_meta_out': 'runs/gat_hic/_smoke/h1_9f_cpu/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.63823 | 0.59692 | 0.59692 | 0.59692 | 1 | 10.397 |
| 2 | 0.62588 | 0.58451 | 0.58451 | 0.58451 | 2 | 10.360 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 2,
  "epochs_run": 2,
  "val": {
    "KL": 0.584514741890194,
    "MAE": 0.05568196393873374,
    "MSE": 0.004057781693506009,
    "RMSE": 0.06370071972518057,
    "SpearmanR": 0.2271951187271835,
    "Wasserstein": 3.4061863755027177,
    "KSstat": 0.5549259425493717,
    "KL_batchmean_rows": 0.5845147419029434
  },
  "test": {
    "KL": 0.5735881883857247,
    "MAE": 0.05486640098570687,
    "MSE": 0.0039838006915162635,
    "RMSE": 0.06311735649974787,
    "SpearmanR": 0.22617651571082079,
    "Wasserstein": 3.4152892068526115,
    "KSstat": 0.5512420598911071,
    "KL_batchmean_rows": 0.5735881880804135
  },
  "test_reload_check_abs_delta": 0.0
}
```

## Notes

[honest] best epoch 2 (2 epochs run, 24.7s on cpu, pyg:GATv2Conv). VAL chr6: KL 0.58451, Sp 0.2272. TEST chr9: KL 0.57359, Sp 0.2262. Reload delta 0.00e+00.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).
