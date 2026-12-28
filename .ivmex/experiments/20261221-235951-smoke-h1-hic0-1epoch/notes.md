# Run 20261221-235951-smoke-h1-hic0-1epoch

- **created_at:** 2026-12-22T00:00:45+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Smoke test (1 full epoch, 181 steps) of HiCHybrid lstm-teacher with placeholder HiC=0 H1 data on MPS: verify loss curve, timing per epoch, peak memory, checkpoint reload

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic0.csv` (sha256 `fe5790752fe88b23f6d620eb433cf43e7be642d9fa2a05bb88246f62a839148c`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=128 n_heads=4 e_layers=2 d_layers=2 d_ff=1024 dropout=0.1 attn=prob factor=5 activation=gelu
- optimizer: AdamW lr=0.00025 wd=0.005 schedule=constant grad_clip=1.0; batch_size=256 epochs=1 patience=3 seed=42
- device: mps ()
- code: commit b3c6a237898afe08eddc8179a3b44f6ac62a5347 branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18547 | 0.09235 | 0.8888 | 43.7 | 241.2 | 33.9 | 639.0 |

## Final metrics

```json
{
  "best_val_kl": 0.09234690363673645,
  "best_epoch": 1,
  "epochs_run": 1,
  "val": {
    "KL": 0.09234681826863371,
    "MAE": 0.016473612175369214,
    "MSE": 0.0006141356204640645,
    "RMSE": 0.02478175983387912,
    "SpearmanR": 0.8887702426521864,
    "Wasserstein": 0.7172126215984687,
    "KSstat": 0.32398036253776435,
    "KL_batchmean_rows": 0.09234690363673645
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09013436937969886,
    "MAE": 0.01587198047500435,
    "MSE": 0.0005745414262924302,
    "RMSE": 0.02396959378655446,
    "SpearmanR": 0.8718868558305851,
    "Wasserstein": 0.6996782291417932,
    "KSstat": 0.3167875230202578,
    "KL_batchmean_rows": 0.09013445381740619
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235951-smoke-h1-hic0-1epoch/scaler_stats.json"
  ]
}
```

## Notes / caveats

Placeholder HiC column (all zeros). One full epoch over all 46,584 train windows (20 chroms), batch 256 (181 steps). Mid-size config: d_model 128, n_heads 4, e_layers 2, d_layers 2, d_ff 1024. First step includes MPS kernel warm-up.

## Conclusion

Best val KL 0.09235 at epoch 1; test KL 0.09013, test Spearman 0.8719.

