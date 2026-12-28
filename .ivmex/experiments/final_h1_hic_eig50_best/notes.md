# Run final_h1_hic_eig50_best

- **created_at:** 2026-12-22T12:37:29+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_eig50.csv` (sha256 `2590d13dcbcd4a472e527614b11917dc58f661798a9edac0687bc121239f5f3d`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.14952 | 0.08013 | 0.8978 | 80.3 | 221.2 | 61.1 | 646.8 |
| 2 | 0.07437 | 0.06748 | 0.9128 | 76.0 | 209.2 | 60.9 | 708.7 |
| 3 | 0.06674 | 0.06285 | 0.9156 | 77.3 | 213.0 | 60.9 | 731.9 |
| 4 | 0.06346 | 0.06507 | 0.9172 | 78.1 | 215.1 | 60.9 | 745.1 |
| 5 | 0.06126 | 0.06027 | 0.9205 | 78.3 | 215.7 | 60.9 | 763.7 |
| 6 | 0.05935 | 0.06084 | 0.9218 | 78.2 | 215.3 | 60.9 | 789.2 |
| 7 | 0.05809 | 0.06109 | 0.9215 | 78.5 | 216.1 | 60.9 | 800.2 |
| 8 | 0.05695 | 0.06070 | 0.9200 | 78.5 | 216.1 | 60.9 | 812.0 |

## Final metrics

```json
{
  "best_val_kl": 0.060268238808093115,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.06026815287322054,
    "MAE": 0.01285107845359973,
    "MSE": 0.00040301288448692257,
    "RMSE": 0.020075180808324555,
    "SpearmanR": 0.920484062517103,
    "Wasserstein": 0.5562727057950886,
    "KSstat": 0.30198262839879153,
    "KL_batchmean_rows": 0.060268238808093115
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06477324826391301,
    "MAE": 0.012905544070745277,
    "MSE": 0.0004142303071023427,
    "RMSE": 0.020352648650786037,
    "SpearmanR": 0.9000769566972037,
    "Wasserstein": 0.5701016625793447,
    "KSstat": 0.2965872467771639,
    "KL_batchmean_rows": 0.06477333234818601
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06027 at epoch 5; test KL 0.06477, test Spearman 0.9001.

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* Input CSV `data/tmp/H1_genomic_hic_alt_eig50.csv` = copy of `data/H1_genomic_hic.csv` with `HiC` := `HiC_eig50` (native 50 kb compartment eigenvector); all other columns identical to the source (verified, max abs diff 0.0). Provenance: `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`; builder `scripts/make_alt_hic_csv_eig50.py`.
* Config = Optuna trial 15, identical to `final_h1_hic_best` (eig100) and `final_h1_nohic_best` (9 features); seeds 42/43/44.
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`.
