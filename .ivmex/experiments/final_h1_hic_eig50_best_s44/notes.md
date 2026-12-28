# Run final_h1_hic_eig50_best_s44

- **created_at:** 2026-12-22T12:39:19+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15149 | 0.07758 | 0.8998 | 76.6 | 211.0 | 61.1 | 637.8 |
| 2 | 0.07298 | 0.06737 | 0.9121 | 76.7 | 211.3 | 60.9 | 698.6 |
| 3 | 0.06623 | 0.06390 | 0.9169 | 77.0 | 212.0 | 60.9 | 738.0 |
| 4 | 0.06231 | 0.06524 | 0.9186 | 77.7 | 214.0 | 60.9 | 753.4 |
| 5 | 0.05997 | 0.06165 | 0.9192 | 77.8 | 214.4 | 60.9 | 765.5 |
| 6 | 0.05826 | 0.06141 | 0.9203 | 77.6 | 213.9 | 60.9 | 792.9 |
| 7 | 0.05713 | 0.05991 | 0.9214 | 77.8 | 214.5 | 60.9 | 819.0 |
| 8 | 0.05615 | 0.06200 | 0.9188 | 77.7 | 213.9 | 60.9 | 833.3 |
| 9 | 0.05479 | 0.06079 | 0.9210 | 54.2 | 149.4 | 60.9 | 846.4 |
| 10 | 0.05409 | 0.06251 | 0.9201 | 53.6 | 147.8 | 60.9 | 857.7 |

## Final metrics

```json
{
  "best_val_kl": 0.059913004056924776,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.0599129171902407,
    "MAE": 0.012751341391859405,
    "MSE": 0.00040420185280959,
    "RMSE": 0.020104771891508492,
    "SpearmanR": 0.9213666729815772,
    "Wasserstein": 0.5534740868372092,
    "KSstat": 0.29858383685800605,
    "KL_batchmean_rows": 0.059913004056924776
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.0643311947669699,
    "MAE": 0.012807154381174277,
    "MSE": 0.0004111270762919405,
    "RMSE": 0.020276268796105966,
    "SpearmanR": 0.9009144244411738,
    "Wasserstein": 0.569995477121485,
    "KSstat": 0.2938248158379374,
    "KL_batchmean_rows": 0.0643312801533202
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.05991 at epoch 7; test KL 0.06433, test Spearman 0.9009.

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* Input CSV `data/tmp/H1_genomic_hic_alt_eig50.csv` = copy of `data/H1_genomic_hic.csv` with `HiC` := `HiC_eig50` (native 50 kb compartment eigenvector); all other columns identical to the source (verified, max abs diff 0.0). Provenance: `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`; builder `scripts/make_alt_hic_csv_eig50.py`.
* Config = Optuna trial 15, identical to `final_h1_hic_best` (eig100) and `final_h1_nohic_best` (9 features); seeds 42/43/44.
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`.
