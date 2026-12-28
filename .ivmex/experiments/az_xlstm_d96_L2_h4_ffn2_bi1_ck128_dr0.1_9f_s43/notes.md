# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43

- **created_at:** 2026-12-28T04:48:50+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=9)", "params_total": 481392, "params_trainable": 481392, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 9, "hic_col": null}`
- seed: 43
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 9 --seed 43 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 9f`
- duration: 447.49532198905945 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 505 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.88, "used_gb": 6.17, "percent": 44.5}, "epoch_sec_median": 8.642924070358276, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.12414 | 0.06554 | 11.08 | 29.09 | None | 479.8 |
| 2 | 0.06196 | 0.06269 | 11.12 | 29.2 | None | 484.9 |
| 3 | 0.05540 | 0.06104 | 10.28 | 26.99 | None | 488.2 |
| 4 | 0.04993 | 0.05029 | 10.26 | 26.92 | None | 493.5 |
| 5 | 0.04606 | 0.05452 | 10.5 | 27.56 | None | 494.3 |
| 6 | 0.04625 | 0.06319 | 10.36 | 27.18 | None | 495.1 |
| 7 | 0.04451 | 0.04880 | 10.16 | 26.66 | None | 495.5 |
| 8 | 0.04170 | 0.05643 | 9.186 | 24.11 | None | 496.3 |
| 9 | 0.04075 | 0.05257 | 8.57 | 22.49 | None | 496.9 |
| 10 | 0.04030 | 0.04639 | 8.559 | 22.47 | None | 497.2 |
| 11 | 0.03920 | 0.04902 | 8.598 | 22.57 | None | 499.7 |
| 12 | 0.03813 | 0.04461 | 8.605 | 22.59 | None | 499.8 |
| 13 | 0.03702 | 0.04920 | 8.616 | 22.61 | None | 499.8 |
| 14 | 0.03711 | 0.04310 | 8.598 | 22.57 | None | 500.5 |
| 15 | 0.03675 | 0.04707 | 8.589 | 22.54 | None | 500.6 |
| 16 | 0.03513 | 0.04384 | 8.565 | 22.48 | None | 500.6 |
| 17 | 0.03380 | 0.04231 | 8.596 | 22.56 | None | 500.6 |
| 18 | 0.03403 | 0.04170 | 8.61 | 22.6 | None | 502.2 |
| 19 | 0.03378 | 0.04695 | 8.657 | 22.72 | None | 504.1 |
| 20 | 0.03286 | 0.04393 | 8.563 | 22.48 | None | 504.2 |
| 21 | 0.03240 | 0.04454 | 8.636 | 22.67 | None | 504.3 |
| 22 | 0.03196 | 0.04292 | 8.621 | 22.63 | None | 504.3 |
| 23 | 0.03121 | 0.04625 | 8.677 | 22.77 | None | 504.9 |
| 24 | 0.03072 | 0.05044 | 9.623 | 25.26 | None | 505 |
| 25 | 0.03099 | 0.04533 | 9.65 | 25.33 | None | 505 |
| 26 | 0.02925 | 0.05001 | 8.629 | 22.65 | None | 505 |
| 27 | 0.02869 | 0.04654 | 8.627 | 22.64 | None | 505.2 |
| 28 | 0.02881 | 0.04386 | 8.629 | 22.65 | None | 505.2 |
| 29 | 0.02863 | 0.04721 | 8.82 | 23.15 | None | 505.2 |
| 30 | 0.02718 | 0.04716 | 8.648 | 22.7 | None | 505.2 |
| 31 | 0.02723 | 0.04294 | 8.602 | 22.58 | None | 505.2 |
| 32 | 0.02657 | 0.04629 | 8.656 | 22.72 | None | 505.2 |
| 33 | 0.02633 | 0.04834 | 8.617 | 22.62 | None | 505.2 |
| 34 | 0.02547 | 0.04497 | 8.622 | 22.63 | None | 505.2 |
| 35 | 0.02649 | 0.04617 | 8.642 | 22.68 | None | 505.2 |
| 36 | 0.02485 | 0.04445 | 8.635 | 22.66 | None | 505.2 |
| 37 | 0.02475 | 0.04777 | 8.636 | 22.67 | None | 505.3 |
| 38 | 0.02370 | 0.04871 | 8.636 | 22.67 | None | 505.3 |
| 39 | 0.02413 | 0.05251 | 8.644 | 22.69 | None | 505.3 |
| 40 | 0.02282 | 0.04502 | 8.666 | 22.75 | None | 505.3 |
| 41 | 0.02203 | 0.05048 | 8.607 | 22.59 | None | 505.3 |
| 42 | 0.02172 | 0.04806 | 8.643 | 22.68 | None | 505.3 |
| 43 | 0.02220 | 0.04809 | 8.671 | 22.76 | None | 505.3 |
| 44 | 0.02200 | 0.04755 | 8.69 | 22.81 | None | 505.3 |
| 45 | 0.02026 | 0.04953 | 8.71 | 22.86 | None | 505.3 |
| 46 | 0.02062 | 0.04838 | 8.745 | 22.95 | None | 505.3 |
| 47 | 0.02057 | 0.04977 | 8.709 | 22.86 | None | 505.3 |
| 48 | 0.01986 | 0.04645 | 8.843 | 23.21 | None | 505.3 |

## Metrics

```json
{
  "best_val_kl": 0.0416964627802372,
  "best_epoch": 18,
  "final": {
    "best_epoch": 18,
    "epochs_run": 48,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.0416964627802372,
        "best_epoch": 18,
        "val": {
          "KL": 0.04169646154522529,
          "MAE": 0.0103010663425567,
          "MSE": 0.0002766765909259361,
          "RMSE": 0.016633598255516937,
          "SpearmanR": 0.9370934842930824,
          "Wasserstein": 0.43967627855059627,
          "KSstat": 0.28845002992220226,
          "KL_batchmean_rows": 0.0416964627802372
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04169646154522529,
              "MAE": 0.0103010663425567,
              "MSE": 0.0002766765909259361,
              "RMSE": 0.016633598255516937,
              "SpearmanR": 0.9370934842930824,
              "Wasserstein": 0.43967627855059627,
              "KSstat": 0.28845002992220226,
              "KL_batchmean_rows": 0.0416964627802372
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04305078083863663,
          "MAE": 0.010412915968690852,
          "MSE": 0.0002735904817679219,
          "RMSE": 0.01654057078120105,
          "SpearmanR": 0.921854340785557,
          "Wasserstein": 0.448575732107857,
          "KSstat": 0.2818455081669691,
          "KL_batchmean_rows": 0.04305078089237213
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04305078083863663,
              "MAE": 0.010412915968690852,
              "MSE": 0.0002735904817679219,
              "RMSE": 0.01654057078120105,
              "SpearmanR": 0.921854340785557,
              "Wasserstein": 0.448575732107857,
              "KSstat": 0.2818455081669691,
              "KL_batchmean_rows": 0.04305078089237213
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s43/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 9f seed 43: best val 0.04170@ep18 (run 48/120 epochs, cap_binding=False); test 0.04305@18

