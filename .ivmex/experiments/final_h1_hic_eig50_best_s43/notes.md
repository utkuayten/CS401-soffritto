# Run final_h1_hic_eig50_best_s43

- **created_at:** 2026-12-22T12:41:02+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 36d0afc21eee17f22831f8002d76a96fd97b39fb branch hic-integration dirty=True
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15736 | 0.07786 | 0.9023 | 76.9 | 211.8 | 61.1 | 656.5 |
| 2 | 0.07465 | 0.07004 | 0.9122 | 76.2 | 210.0 | 60.9 | 706.2 |
| 3 | 0.06696 | 0.06513 | 0.9159 | 77.0 | 212.2 | 60.9 | 726.4 |
| 4 | 0.06317 | 0.06472 | 0.9193 | 77.4 | 213.3 | 60.9 | 747.2 |
| 5 | 0.06074 | 0.06465 | 0.9180 | 78.2 | 215.4 | 60.9 | 785.7 |
| 6 | 0.05930 | 0.06128 | 0.9196 | 78.0 | 214.9 | 60.9 | 805.4 |
| 7 | 0.05808 | 0.06045 | 0.9210 | 78.2 | 215.3 | 60.9 | 823.6 |
| 8 | 0.05710 | 0.06423 | 0.9170 | 78.2 | 215.4 | 60.9 | 833.9 |
| 9 | 0.05629 | 0.06054 | 0.9217 | 54.4 | 149.8 | 60.9 | 844.3 |
| 10 | 0.05475 | 0.06042 | 0.9237 | 53.8 | 148.1 | 60.9 | 855.9 |
| 11 | 0.05398 | 0.06441 | 0.9174 | 32.9 | 90.6 | 60.9 | 867.2 |
| 12 | 0.05325 | 0.06413 | 0.9215 | 32.1 | 88.4 | 60.9 | 880.1 |
| 13 | 0.05255 | 0.06069 | 0.9234 | 32.3 | 89.1 | 60.9 | 891.4 |

## Final metrics

```json
{
  "best_val_kl": 0.060415837267734494,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.06041575213589224,
    "MAE": 0.012695133753482815,
    "MSE": 0.0004034899867046466,
    "RMSE": 0.020087060180739406,
    "SpearmanR": 0.9237057702752692,
    "Wasserstein": 0.547186450003799,
    "KSstat": 0.29726208459214504,
    "KL_batchmean_rows": 0.060415837267734494
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06462828677333182,
    "MAE": 0.012764555883085405,
    "MSE": 0.0004124975177595114,
    "RMSE": 0.020310034902961425,
    "SpearmanR": 0.9022955135752537,
    "Wasserstein": 0.5673387435463463,
    "KSstat": 0.29103360957642727,
    "KL_batchmean_rows": 0.06462837187624768
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig50_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06042 at epoch 10; test KL 0.06463, test Spearman 0.9023.

<!-- HIC50_CONTEXT -->
## HIC50 context (native 50 kb Hi-C follow-up)

* Input CSV `data/tmp/H1_genomic_hic_alt_eig50.csv` = copy of `data/H1_genomic_hic.csv` with `HiC` := `HiC_eig50` (native 50 kb compartment eigenvector); all other columns identical to the source (verified, max abs diff 0.0). Provenance: `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`; builder `scripts/make_alt_hic_csv_eig50.py`.
* Config = Optuna trial 15, identical to `final_h1_hic_best` (eig100) and `final_h1_nohic_best` (9 features); seeds 42/43/44.
* Summary & paired comparisons: `transofritto/runs/HIC50_SUMMARY.md`.
