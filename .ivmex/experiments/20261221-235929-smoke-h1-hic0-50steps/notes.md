# Run 20261221-235929-smoke-h1-hic0-50steps

- **created_at:** 2026-12-21T23:59:50+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Smoke test (50 opt steps) of HiCHybrid lstm-teacher with placeholder HiC=0 H1 data on MPS: verify pipeline end-to-end (no NaN, teacher log-probs, checkpoint save/reload, metrics)

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic0.csv` (sha256 `fe5790752fe88b23f6d620eb433cf43e7be642d9fa2a05bb88246f62a839148c`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=128 n_heads=4 e_layers=2 d_layers=2 d_ff=1024 dropout=0.1 attn=prob factor=5 activation=gelu
- optimizer: AdamW lr=0.00025 wd=0.005 schedule=constant grad_clip=1.0; batch_size=128 epochs=1 patience=3 seed=42
- device: mps ()
- code: commit b3c6a237898afe08eddc8179a3b44f6ac62a5347 branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.36821 | 0.16844 | 0.8010 | 7.7 | 154.5 | 31.8 | 622.5 |

## Final metrics

```json
{
  "best_val_kl": 0.16843773994561048,
  "best_epoch": 1,
  "epochs_run": 1,
  "val": {
    "KL": 0.16843765518247875,
    "MAE": 0.0230273376136264,
    "MSE": 0.001096554317767828,
    "RMSE": 0.03311426154646707,
    "SpearmanR": 0.8010431663262136,
    "Wasserstein": 1.1037986455608708,
    "KSstat": 0.34425981873111783,
    "KL_batchmean_rows": 0.16843773994561048
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.17168221299707284,
    "MAE": 0.02310623545768012,
    "MSE": 0.0011256064636331457,
    "RMSE": 0.03355005907048668,
    "SpearmanR": 0.7841301331173756,
    "Wasserstein": 1.0945421469493108,
    "KSstat": 0.340728591160221,
    "KL_batchmean_rows": 0.17168229807367202
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/20261221-235929-smoke-h1-hic0-50steps/scaler_stats.json"
  ]
}
```

## Notes / caveats

Placeholder HiC column (all zeros). 50 optimizer steps cap (not a full epoch). Mid-size config: d_model 128, n_heads 4, e_layers 2, d_layers 2, d_ff 1024, batch 128, seq 32/label 16/pred 1. First step includes MPS kernel warm-up (~0.6 s logged; ~7 s cold process in dev test).

## Conclusion

Best val KL 0.16844 at epoch 1; test KL 0.17168, test Spearman 0.7841.

