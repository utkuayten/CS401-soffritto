# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44

- **created_at:** 2026-12-28T04:57:35+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=10)", "params_total": 481584, "params_trainable": 481584, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 10, "hic_col": "HiC"}`
- seed: 44
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 10 --seed 44 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 10f`
- duration: 519.6954979896545 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 496 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.48, "used_gb": 5.58, "percent": 40.8}, "epoch_sec_median": 7.769003629684448, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.12714 | 0.06054 | 9.394 | 24.66 | None | 474.6 |
| 2 | 0.06444 | 0.05777 | 8.98 | 23.57 | None | 479.8 |
| 3 | 0.05617 | 0.05187 | 8.43 | 22.13 | None | 484.7 |
| 4 | 0.05337 | 0.05664 | 8.447 | 22.17 | None | 485.2 |
| 5 | 0.04776 | 0.05492 | 8.492 | 22.29 | None | 488.7 |
| 6 | 0.04586 | 0.04602 | 8.522 | 22.37 | None | 489.2 |
| 7 | 0.04390 | 0.04677 | 8.461 | 22.21 | None | 491.3 |
| 8 | 0.04354 | 0.04870 | 8.023 | 21.06 | None | 491.4 |
| 9 | 0.04024 | 0.05157 | 7.75 | 20.34 | None | 491.7 |
| 10 | 0.04095 | 0.04612 | 7.771 | 20.4 | None | 491.7 |
| 11 | 0.03900 | 0.04599 | 7.72 | 20.26 | None | 492 |
| 12 | 0.03816 | 0.04665 | 7.751 | 20.34 | None | 492.5 |
| 13 | 0.03823 | 0.04856 | 7.755 | 20.35 | None | 492.5 |
| 14 | 0.03631 | 0.04738 | 7.778 | 20.42 | None | 492.8 |
| 15 | 0.03637 | 0.04460 | 7.755 | 20.35 | None | 492.8 |
| 16 | 0.03629 | 0.04374 | 7.79 | 20.45 | None | 495.6 |
| 17 | 0.03459 | 0.04287 | 7.755 | 20.35 | None | 495.6 |
| 18 | 0.03371 | 0.04391 | 7.795 | 20.46 | None | 495.6 |
| 19 | 0.03374 | 0.05372 | 7.747 | 20.33 | None | 495.6 |
| 20 | 0.03281 | 0.04424 | 7.757 | 20.36 | None | 495.6 |
| 21 | 0.03211 | 0.04212 | 7.779 | 20.42 | None | 495.6 |
| 22 | 0.03199 | 0.04174 | 7.768 | 20.39 | None | 496.1 |
| 23 | 0.03058 | 0.04440 | 7.773 | 20.4 | None | 496.1 |
| 24 | 0.02993 | 0.04337 | 7.794 | 20.46 | None | 496.1 |
| 25 | 0.03060 | 0.04373 | 7.743 | 20.32 | None | 496.1 |
| 26 | 0.02930 | 0.04691 | 7.766 | 20.38 | None | 496.1 |
| 27 | 0.02908 | 0.04791 | 7.791 | 20.45 | None | 496.1 |
| 28 | 0.02760 | 0.04708 | 7.805 | 20.49 | None | 496.1 |
| 29 | 0.02752 | 0.04281 | 7.776 | 20.41 | None | 496.1 |
| 30 | 0.02729 | 0.04619 | 7.818 | 20.52 | None | 496.2 |
| 31 | 0.02657 | 0.04176 | 7.791 | 20.45 | None | 496.2 |
| 32 | 0.02729 | 0.04313 | 7.801 | 20.47 | None | 496.2 |
| 33 | 0.02623 | 0.04218 | 7.801 | 20.48 | None | 496.2 |
| 34 | 0.02503 | 0.04256 | 7.81 | 20.5 | None | 496.2 |
| 35 | 0.02500 | 0.04166 | 7.845 | 20.59 | None | 496.2 |
| 36 | 0.02458 | 0.04592 | 7.782 | 20.43 | None | 496.2 |
| 37 | 0.02475 | 0.04603 | 7.769 | 20.39 | None | 496.2 |
| 38 | 0.02321 | 0.04334 | 7.772 | 20.4 | None | 496.2 |
| 39 | 0.02261 | 0.04633 | 7.76 | 20.37 | None | 496.2 |
| 40 | 0.02263 | 0.04535 | 7.778 | 20.42 | None | 496.2 |
| 41 | 0.02270 | 0.04645 | 7.781 | 20.42 | None | 496.2 |
| 42 | 0.02155 | 0.04442 | 7.749 | 20.34 | None | 496.3 |
| 43 | 0.02142 | 0.04545 | 7.789 | 20.44 | None | 496.5 |
| 44 | 0.02156 | 0.04458 | 7.786 | 20.43 | None | 496.5 |
| 45 | 0.02073 | 0.05230 | 7.788 | 20.44 | None | 496.5 |
| 46 | 0.02041 | 0.04544 | 7.772 | 20.4 | None | 496.5 |
| 47 | 0.02015 | 0.04571 | 7.744 | 20.33 | None | 496.5 |
| 48 | 0.01992 | 0.04695 | 7.58 | 19.9 | None | 496.5 |
| 49 | 0.02006 | 0.04516 | 7.326 | 19.23 | None | 496.5 |
| 50 | 0.01944 | 0.04757 | 7.228 | 18.97 | None | 496.5 |
| 51 | 0.01956 | 0.04769 | 7.247 | 19.02 | None | 496.5 |
| 52 | 0.01880 | 0.04419 | 7.204 | 18.91 | None | 496.5 |
| 53 | 0.01888 | 0.04604 | 7.248 | 19.02 | None | 496.5 |
| 54 | 0.01789 | 0.04439 | 7.212 | 18.93 | None | 496.5 |
| 55 | 0.01763 | 0.04931 | 7.242 | 19.01 | None | 496.5 |
| 56 | 0.01780 | 0.04769 | 7.247 | 19.02 | None | 496.5 |
| 57 | 0.01797 | 0.04553 | 7.212 | 18.93 | None | 496.5 |
| 58 | 0.01826 | 0.04474 | 7.249 | 19.03 | None | 496.5 |
| 59 | 0.01702 | 0.04435 | 7.242 | 19.01 | None | 496.5 |
| 60 | 0.01679 | 0.04430 | 7.238 | 19 | None | 496.5 |
| 61 | 0.01608 | 0.04749 | 7.22 | 18.95 | None | 496.5 |
| 62 | 0.01621 | 0.04727 | 7.209 | 18.92 | None | 496.5 |
| 63 | 0.01639 | 0.04691 | 7.218 | 18.94 | None | 496.5 |
| 64 | 0.01623 | 0.04561 | 7.239 | 19 | None | 496.5 |
| 65 | 0.01543 | 0.04781 | 7.264 | 19.06 | None | 496.5 |

## Metrics

```json
{
  "best_val_kl": 0.04165837913751602,
  "best_epoch": 35,
  "final": {
    "best_epoch": 35,
    "epochs_run": 65,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04165837913751602,
        "best_epoch": 35,
        "val": {
          "KL": 0.04165837729253701,
          "MAE": 0.01009151708532168,
          "MSE": 0.00026970762527413986,
          "RMSE": 0.016422777635775862,
          "SpearmanR": 0.9374195067435522,
          "Wasserstein": 0.44051112814312054,
          "KSstat": 0.28730924596050267,
          "KL_batchmean_rows": 0.04165837913751602
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04165837729253701,
              "MAE": 0.01009151708532168,
              "MSE": 0.00026970762527413986,
              "RMSE": 0.016422777635775862,
              "SpearmanR": 0.9374195067435522,
              "Wasserstein": 0.44051112814312054,
              "KSstat": 0.28730924596050267,
              "KL_batchmean_rows": 0.04165837913751602
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.042619033001879095,
          "MAE": 0.01033423848220142,
          "MSE": 0.00027631436714437176,
          "RMSE": 0.016622706372440434,
          "SpearmanR": 0.9222393480916627,
          "Wasserstein": 0.4552804620185536,
          "KSstat": 0.2808529945553539,
          "KL_batchmean_rows": 0.04261903837323189
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.042619033001879095,
              "MAE": 0.01033423848220142,
              "MSE": 0.00027631436714437176,
              "RMSE": 0.016622706372440434,
              "SpearmanR": 0.9222393480916627,
              "Wasserstein": 0.4552804620185536,
              "KSstat": 0.2808529945553539,
              "KL_batchmean_rows": 0.04261903837323189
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s44/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 10f seed 44: best val 0.04166@ep35 (run 65/120 epochs, cap_binding=False); test 0.04262@35

