# Run gat_hic_smoke_h1_10f_mps_torchimpl

- **created_at:** 2026-12-22T08:06:38+0300
- **owner:** ml-trainer
- **status:** completed
- **objective:** 2-epoch smoke test (10f, MPS, pure-torch GATv2 fallback)

## What was run

- cell: H1; protocol: **honest**; device: `mps`; GAT impl: `torch:TorchGATv2Conv`
- features: `/Users/ozgun/ivmeX/Default Project/transofritto/data/gat_hic/H1_features_hic.npz` (sha256 `38788dd12a5d8870…`), n_features=10
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- split: train=['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22'] val=['6'] test=['9']
- rows: {'train': 47224, 'val': 3342, 'test': 2204}
- hyperparameters: {"n_features": 10, "hop_list": [1, 2, 4], "gat_hidden": 8, "gat_heads": 2, "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-06, "epochs": 2, "grad_clip": 1.0, "patience": 20, "min_delta": 1e-05, "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch", "loss": "KLDivLoss(batchmean)", "seed": 42, "protocol": "honest"}
- seed: 42
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=True
- log: `runs/gat_hic/_smoke/h1_10f_mps_torchimpl/train.log`
- artifacts: `{'out_dir': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl', 'model_out': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/best_model.pt', 'pred_out': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/preds_test.npy', 'preds_val_out': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/preds_val.npy', 'preds_logp_npz': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/preds_logp.npz', 'metrics_out': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/metrics.json', 'run_meta_out': 'runs/gat_hic/_smoke/h1_10f_mps_torchimpl/run_meta.json'}`

## Eval protocol

HONEST: scaler StandardScaler fit on concatenated train chroms only ['1', '2', '3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22']; val chrom 6 drives checkpoint selection & early stopping; test chrom 9 evaluated after training with best checkpoint (reload-verified). Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py).

## Training history

| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |
|---|---|---|---|---|---|---|
| 1 | 0.62747 | 0.58678 | 0.58678 | 0.58678 | 1 | 6.173 |
| 2 | 0.61378 | 0.57321 | 0.57321 | 0.57321 | 2 | 4.107 |

## Final metrics (best checkpoint)

```json
{
  "best_epoch": 2,
  "epochs_run": 2,
  "val": {
    "KL": 0.5732119270092316,
    "MAE": 0.055065617255347796,
    "MSE": 0.003972210072193316,
    "RMSE": 0.06302547161420782,
    "SpearmanR": 0.33912657375193167,
    "Wasserstein": 3.3490157418531377,
    "KSstat": 0.5548885397965291,
    "KL_batchmean_rows": 0.5732119270177856
  },
  "test": {
    "KL": 0.5593643279906774,
    "MAE": 0.05411794453413409,
    "MSE": 0.003874561119844856,
    "RMSE": 0.062245972719886515,
    "SpearmanR": 0.3783131167688931,
    "Wasserstein": 3.3441110279065507,
    "KSstat": 0.552149500907441,
    "KL_batchmean_rows": 0.5593643276880603
  },
  "test_reload_check_abs_delta": 1.4706813544762554e-10
}
```

## Notes

[honest] best epoch 2 (2 epochs run, 14.4s on mps, torch:TorchGATv2Conv). VAL chr6: KL 0.57321, Sp 0.3391. TEST chr9: KL 0.55936, Sp 0.3783. Reload delta 1.47e-10.

## Next step

- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).
