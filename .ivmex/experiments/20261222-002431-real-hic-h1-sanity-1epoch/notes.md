# Run 20261222-002431-real-hic-h1-sanity-1epoch

- **created_at:** 2026-12-22T00:25:27+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `b9c97a7763a1a0b801553cf36ceaedc9655642c5e85e3b69447f5415f1a44312`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=128 n_heads=4 e_layers=2 d_layers=2 d_ff=1024 dropout=0.1 attn=prob factor=5 activation=gelu
- optimizer: AdamW lr=0.00025 wd=0.005 schedule=constant grad_clip=1.0; batch_size=128 epochs=1 patience=3 seed=42
- device: mps ()
- code: commit 68ce2b63138feb06ad179fa832847c2ae6c8ae88 branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.14605 | 0.08470 | 0.9030 | 45.1 | 124.2 | 31.7 | 647.4 |

## Final metrics

```json
{
  "best_val_kl": 0.08469528489242507,
  "best_epoch": 1,
  "epochs_run": 1,
  "val": {
    "KL": 0.08469520002257819,
    "MAE": 0.015582958441417183,
    "MSE": 0.0005849550768501023,
    "RMSE": 0.024185844555237312,
    "SpearmanR": 0.903040756479343,
    "Wasserstein": 0.6707675112988596,
    "KSstat": 0.30953549848942596,
    "KL_batchmean_rows": 0.08469528489242507
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08528574969158613,
    "MAE": 0.015390576083848223,
    "MSE": 0.0005634586781828773,
    "RMSE": 0.02373728455790336,
    "SpearmanR": 0.884514056166458,
    "Wasserstein": 0.6764389935728478,
    "KSstat": 0.3043853591160221,
    "KL_batchmean_rows": 0.08528583572275292
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261222-002431-real-hic-h1-sanity-1epoch/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.08470 at epoch 1; test KL 0.08529, test Spearman 0.8845.

