# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42

- **created_at:** 2026-12-28T04:49:11+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=9)", "params_total": 481392, "params_trainable": 481392, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 9, "hic_col": null}`
- seed: 42
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 9 --seed 42 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 9f`
- duration: 468.825786113739 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 500 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.89, "used_gb": 6.17, "percent": 44.5}, "epoch_sec_median": 9.086493015289307, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11653 | 0.06688 | 11.76 | 30.86 | None | 474 |
| 2 | 0.06271 | 0.05482 | 11.47 | 30.1 | None | 482.3 |
| 3 | 0.05599 | 0.06139 | 10.78 | 28.29 | None | 488.5 |
| 4 | 0.05104 | 0.05220 | 10.9 | 28.61 | None | 490.5 |
| 5 | 0.04812 | 0.05221 | 11.02 | 28.93 | None | 490.7 |
| 6 | 0.04638 | 0.04677 | 11.07 | 29.06 | None | 491.6 |
| 7 | 0.04403 | 0.04792 | 10.4 | 27.3 | None | 493.8 |
| 8 | 0.04284 | 0.04621 | 9.25 | 24.28 | None | 494.8 |
| 9 | 0.04172 | 0.05282 | 9.104 | 23.9 | None | 497.3 |
| 10 | 0.04079 | 0.04687 | 9.094 | 23.87 | None | 497.3 |
| 11 | 0.03843 | 0.05473 | 9.094 | 23.87 | None | 498.3 |
| 12 | 0.03756 | 0.04564 | 9.089 | 23.86 | None | 499 |
| 13 | 0.03762 | 0.04532 | 9.099 | 23.88 | None | 499 |
| 14 | 0.03597 | 0.05093 | 9.106 | 23.9 | None | 499 |
| 15 | 0.03520 | 0.04422 | 9.108 | 23.91 | None | 499 |
| 16 | 0.03518 | 0.04532 | 9.05 | 23.75 | None | 499.1 |
| 17 | 0.03514 | 0.04496 | 9.055 | 23.77 | None | 499.1 |
| 18 | 0.03356 | 0.04140 | 9.07 | 23.8 | None | 499.1 |
| 19 | 0.03301 | 0.04594 | 9.046 | 23.74 | None | 499.1 |
| 20 | 0.03248 | 0.04160 | 9.038 | 23.72 | None | 499.1 |
| 21 | 0.03182 | 0.04499 | 9.025 | 23.69 | None | 499.3 |
| 22 | 0.03111 | 0.04893 | 9.024 | 23.68 | None | 499.3 |
| 23 | 0.03082 | 0.04426 | 10.05 | 26.39 | None | 499.5 |
| 24 | 0.02997 | 0.04385 | 9.996 | 26.24 | None | 499.5 |
| 25 | 0.02873 | 0.04404 | 9.024 | 23.68 | None | 499.7 |
| 26 | 0.02905 | 0.04368 | 9.041 | 23.73 | None | 499.8 |
| 27 | 0.02789 | 0.04629 | 9.02 | 23.67 | None | 500.1 |
| 28 | 0.02807 | 0.04235 | 9.281 | 24.36 | None | 500.2 |
| 29 | 0.02770 | 0.04383 | 9.021 | 23.68 | None | 500.2 |
| 30 | 0.02718 | 0.04547 | 9.026 | 23.69 | None | 500.2 |
| 31 | 0.02719 | 0.04546 | 9.01 | 23.65 | None | 500.2 |
| 32 | 0.02558 | 0.04835 | 9.017 | 23.67 | None | 500.2 |
| 33 | 0.02541 | 0.04423 | 9.033 | 23.71 | None | 500.2 |
| 34 | 0.02455 | 0.04654 | 9.044 | 23.74 | None | 500.2 |
| 35 | 0.02521 | 0.04780 | 9.004 | 23.63 | None | 500.2 |
| 36 | 0.02422 | 0.04509 | 8.987 | 23.59 | None | 500.2 |
| 37 | 0.02370 | 0.04524 | 9.045 | 23.74 | None | 500.2 |
| 38 | 0.02348 | 0.04342 | 9.056 | 23.77 | None | 500.2 |
| 39 | 0.02247 | 0.04538 | 9.058 | 23.77 | None | 500.2 |
| 40 | 0.02219 | 0.04419 | 9.082 | 23.84 | None | 500.3 |
| 41 | 0.02208 | 0.04580 | 9.049 | 23.75 | None | 500.4 |
| 42 | 0.02153 | 0.04889 | 9.086 | 23.85 | None | 500.4 |
| 43 | 0.02263 | 0.04427 | 9.121 | 23.94 | None | 500.4 |
| 44 | 0.02145 | 0.04316 | 9.131 | 23.97 | None | 500.4 |
| 45 | 0.02039 | 0.04809 | 9.145 | 24 | None | 500.4 |
| 46 | 0.02041 | 0.04822 | 9.118 | 23.93 | None | 500.4 |
| 47 | 0.02025 | 0.04541 | 8.945 | 23.48 | None | 500.4 |
| 48 | 0.01947 | 0.04681 | 9.197 | 24.14 | None | 500.4 |

## Metrics

```json
{
  "best_val_kl": 0.041397515684366226,
  "best_epoch": 18,
  "final": {
    "best_epoch": 18,
    "epochs_run": 48,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.041397515684366226,
        "best_epoch": 18,
        "val": {
          "KL": 0.04139751786245801,
          "MAE": 0.010354445377225725,
          "MSE": 0.0002737268379713777,
          "RMSE": 0.016544692138912034,
          "SpearmanR": 0.9358086133926492,
          "Wasserstein": 0.4439916817665919,
          "KSstat": 0.29000224416517056,
          "KL_batchmean_rows": 0.041397515684366226
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04139751786245801,
              "MAE": 0.010354445377225725,
              "MSE": 0.0002737268379713777,
              "RMSE": 0.016544692138912034,
              "SpearmanR": 0.9358086133926492,
              "Wasserstein": 0.4439916817665919,
              "KSstat": 0.29000224416517056,
              "KL_batchmean_rows": 0.041397515684366226
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.040924731707348935,
          "MAE": 0.010105095657583888,
          "MSE": 0.00026390485625511496,
          "RMSE": 0.01624514869907675,
          "SpearmanR": 0.9254050964467361,
          "Wasserstein": 0.4426856860525803,
          "KSstat": 0.2817887931034483,
          "KL_batchmean_rows": 0.04092473164200783
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.040924731707348935,
              "MAE": 0.010105095657583888,
              "MSE": 0.00026390485625511496,
              "RMSE": 0.01624514869907675,
              "SpearmanR": 0.9254050964467361,
              "Wasserstein": 0.4426856860525803,
              "KSstat": 0.2817887931034483,
              "KL_batchmean_rows": 0.04092473164200783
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s42/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 9f seed 42: best val 0.04140@ep18 (run 48/120 epochs, cap_binding=False); test 0.04092@18

