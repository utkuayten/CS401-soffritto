# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42

- **created_at:** 2026-12-28T04:50:01+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=10)", "params_total": 481584, "params_trainable": 481584, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 10, "hic_col": "HiC"}`
- seed: 42
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 10 --seed 42 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 10f`
- duration: 518.4516091346741 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 514 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.09, "used_gb": 5.97, "percent": 43.2}, "epoch_sec_median": 8.712340354919434, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.12540 | 0.06801 | 11.18 | 29.34 | None | 494.2 |
| 2 | 0.06645 | 0.05625 | 11.18 | 29.35 | None | 498.3 |
| 3 | 0.05677 | 0.05725 | 10.52 | 27.61 | None | 500.5 |
| 4 | 0.05206 | 0.04969 | 10.46 | 27.45 | None | 503 |
| 5 | 0.04830 | 0.05205 | 10.49 | 27.54 | None | 503.2 |
| 6 | 0.04606 | 0.05041 | 10.57 | 27.73 | None | 503.2 |
| 7 | 0.04326 | 0.04697 | 10.16 | 26.67 | None | 504.6 |
| 8 | 0.04253 | 0.04751 | 9.18 | 24.09 | None | 504.9 |
| 9 | 0.04163 | 0.06257 | 8.682 | 22.79 | None | 506.7 |
| 10 | 0.04102 | 0.04956 | 8.68 | 22.78 | None | 507 |
| 11 | 0.03914 | 0.05794 | 8.669 | 22.75 | None | 507 |
| 12 | 0.03786 | 0.04518 | 8.688 | 22.8 | None | 507.3 |
| 13 | 0.03816 | 0.04704 | 8.721 | 22.89 | None | 510.3 |
| 14 | 0.03641 | 0.05079 | 8.712 | 22.87 | None | 510.3 |
| 15 | 0.03554 | 0.04685 | 8.737 | 22.93 | None | 510.3 |
| 16 | 0.03566 | 0.04544 | 8.749 | 22.96 | None | 510.5 |
| 17 | 0.03495 | 0.04783 | 8.763 | 23 | None | 510.5 |
| 18 | 0.03476 | 0.04505 | 8.715 | 22.87 | None | 510.5 |
| 19 | 0.03294 | 0.05291 | 8.682 | 22.79 | None | 510.6 |
| 20 | 0.03304 | 0.04949 | 8.704 | 22.84 | None | 510.6 |
| 21 | 0.03283 | 0.04993 | 8.648 | 22.7 | None | 510.6 |
| 22 | 0.03103 | 0.05372 | 8.706 | 22.85 | None | 510.6 |
| 23 | 0.03091 | 0.04707 | 8.698 | 22.83 | None | 510.6 |
| 24 | 0.03051 | 0.04612 | 9.646 | 25.32 | None | 511.6 |
| 25 | 0.02925 | 0.04693 | 9.707 | 25.48 | None | 511.6 |
| 26 | 0.02881 | 0.04410 | 8.693 | 22.82 | None | 512.3 |
| 27 | 0.02790 | 0.04776 | 8.717 | 22.88 | None | 512.3 |
| 28 | 0.02754 | 0.04951 | 8.699 | 22.83 | None | 512.3 |
| 29 | 0.02827 | 0.04942 | 8.931 | 23.44 | None | 512.3 |
| 30 | 0.02679 | 0.04625 | 8.72 | 22.89 | None | 512.3 |
| 31 | 0.02626 | 0.04833 | 8.685 | 22.8 | None | 512.3 |
| 32 | 0.02573 | 0.04818 | 8.668 | 22.75 | None | 512.4 |
| 33 | 0.02527 | 0.04877 | 8.689 | 22.81 | None | 512.4 |
| 34 | 0.02411 | 0.04982 | 8.701 | 22.84 | None | 512.4 |
| 35 | 0.02515 | 0.04890 | 8.684 | 22.79 | None | 512.4 |
| 36 | 0.02346 | 0.04674 | 8.669 | 22.75 | None | 512.4 |
| 37 | 0.02324 | 0.05185 | 8.688 | 22.8 | None | 512.4 |
| 38 | 0.02275 | 0.04608 | 8.698 | 22.83 | None | 513.3 |
| 39 | 0.02247 | 0.04786 | 8.681 | 22.78 | None | 513.3 |
| 40 | 0.02166 | 0.05075 | 8.731 | 22.92 | None | 513.3 |
| 41 | 0.02203 | 0.05185 | 8.714 | 22.87 | None | 513.4 |
| 42 | 0.02156 | 0.04742 | 8.778 | 23.04 | None | 514.4 |
| 43 | 0.02105 | 0.05524 | 8.731 | 22.92 | None | 514.4 |
| 44 | 0.02087 | 0.04677 | 8.756 | 22.98 | None | 514.4 |
| 45 | 0.02113 | 0.05151 | 8.786 | 23.06 | None | 514.4 |
| 46 | 0.01925 | 0.05600 | 8.76 | 22.99 | None | 514.4 |
| 47 | 0.01972 | 0.04647 | 8.892 | 23.34 | None | 514.4 |
| 48 | 0.01896 | 0.05364 | 8.705 | 22.85 | None | 514.4 |
| 49 | 0.01921 | 0.05187 | 8.704 | 22.84 | None | 514.4 |
| 50 | 0.01870 | 0.04730 | 8.886 | 23.32 | None | 514.4 |
| 51 | 0.01824 | 0.04808 | 8.531 | 22.39 | None | 514.4 |
| 52 | 0.01746 | 0.04859 | 7.964 | 20.9 | None | 514.4 |
| 53 | 0.01866 | 0.04997 | 7.991 | 20.97 | None | 514.4 |
| 54 | 0.01810 | 0.05130 | 8.006 | 21.01 | None | 514.4 |
| 55 | 0.01759 | 0.05146 | 7.98 | 20.95 | None | 514.4 |
| 56 | 0.01777 | 0.04912 | 8.067 | 21.17 | None | 514.4 |

## Metrics

```json
{
  "best_val_kl": 0.04409882798790932,
  "best_epoch": 26,
  "final": {
    "best_epoch": 26,
    "epochs_run": 56,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04409882798790932,
        "best_epoch": 26,
        "val": {
          "KL": 0.04409882745042795,
          "MAE": 0.010437872188534515,
          "MSE": 0.00029465951901976484,
          "RMSE": 0.0171656493911464,
          "SpearmanR": 0.9360217551418717,
          "Wasserstein": 0.44803652946791456,
          "KSstat": 0.28865574506283664,
          "KL_batchmean_rows": 0.04409882798790932
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04409882745042795,
              "MAE": 0.010437872188534515,
              "MSE": 0.00029465951901976484,
              "RMSE": 0.0171656493911464,
              "SpearmanR": 0.9360217551418717,
              "Wasserstein": 0.44803652946791456,
              "KSstat": 0.28865574506283664,
              "KL_batchmean_rows": 0.04409882798790932
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.0410955460271076,
          "MAE": 0.010162481853647674,
          "MSE": 0.0002657219502486278,
          "RMSE": 0.016300980039513815,
          "SpearmanR": 0.9248832475373453,
          "Wasserstein": 0.4421921549237483,
          "KSstat": 0.27980376588021777,
          "KL_batchmean_rows": 0.0410955473780632
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.0410955460271076,
              "MAE": 0.010162481853647674,
              "MSE": 0.0002657219502486278,
              "RMSE": 0.016300980039513815,
              "SpearmanR": 0.9248832475373453,
              "Wasserstein": 0.4421921549237483,
              "KSstat": 0.27980376588021777,
              "KL_batchmean_rows": 0.0410955473780632
            }
          }
        }
      }
    }
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s42/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 10f seed 42: best val 0.04410@ep26 (run 56/120 epochs, cap_binding=False); test 0.04110@26

