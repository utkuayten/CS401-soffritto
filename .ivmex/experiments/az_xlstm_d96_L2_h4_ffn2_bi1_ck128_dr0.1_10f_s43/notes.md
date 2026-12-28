# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43

- **created_at:** 2026-12-28T04:55:23+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=10)", "params_total": 481584, "params_trainable": 481584, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 10, "hic_col": "HiC"}`
- seed: 43
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 10 --seed 43 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 10f`
- duration: 391.5957407951355 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 498 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.3, "used_gb": 5.76, "percent": 41.9}, "epoch_sec_median": 7.71506404876709, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.13293 | 0.06342 | 9.401 | 24.67 | None | 482.7 |
| 2 | 0.06376 | 0.06651 | 9.122 | 23.94 | None | 487.7 |
| 3 | 0.05518 | 0.07441 | 8.402 | 22.05 | None | 489.6 |
| 4 | 0.05093 | 0.04945 | 8.347 | 21.91 | None | 490.2 |
| 5 | 0.04822 | 0.06453 | 8.398 | 22.04 | None | 492.1 |
| 6 | 0.04701 | 0.06018 | 8.393 | 22.03 | None | 494.1 |
| 7 | 0.04501 | 0.04996 | 8.469 | 22.23 | None | 494.1 |
| 8 | 0.04412 | 0.05243 | 8.109 | 21.28 | None | 494.5 |
| 9 | 0.04139 | 0.05118 | 7.707 | 20.23 | None | 494.7 |
| 10 | 0.04228 | 0.04813 | 7.672 | 20.14 | None | 495.5 |
| 11 | 0.03993 | 0.04949 | 7.69 | 20.18 | None | 495.5 |
| 12 | 0.03942 | 0.04475 | 7.681 | 20.16 | None | 495.5 |
| 13 | 0.03832 | 0.04496 | 7.691 | 20.19 | None | 497.2 |
| 14 | 0.03723 | 0.04750 | 7.708 | 20.23 | None | 497.4 |
| 15 | 0.03665 | 0.04413 | 7.697 | 20.2 | None | 497.5 |
| 16 | 0.03593 | 0.04662 | 7.704 | 20.22 | None | 497.6 |
| 17 | 0.03494 | 0.04692 | 7.704 | 20.22 | None | 497.8 |
| 18 | 0.03378 | 0.04248 | 7.722 | 20.27 | None | 497.8 |
| 19 | 0.03377 | 0.04530 | 7.689 | 20.18 | None | 497.8 |
| 20 | 0.03211 | 0.04472 | 7.724 | 20.27 | None | 497.8 |
| 21 | 0.03206 | 0.04293 | 7.697 | 20.2 | None | 497.8 |
| 22 | 0.03173 | 0.04486 | 7.725 | 20.28 | None | 497.8 |
| 23 | 0.03137 | 0.05153 | 7.73 | 20.29 | None | 497.8 |
| 24 | 0.03039 | 0.04775 | 7.687 | 20.18 | None | 497.8 |
| 25 | 0.03086 | 0.04729 | 7.73 | 20.29 | None | 497.8 |
| 26 | 0.02937 | 0.04772 | 7.704 | 20.22 | None | 497.8 |
| 27 | 0.02833 | 0.05283 | 7.728 | 20.28 | None | 497.8 |
| 28 | 0.02910 | 0.04252 | 7.708 | 20.23 | None | 497.8 |
| 29 | 0.02827 | 0.04789 | 7.683 | 20.17 | None | 497.8 |
| 30 | 0.02729 | 0.04492 | 7.722 | 20.27 | None | 497.8 |
| 31 | 0.02674 | 0.05223 | 7.719 | 20.26 | None | 497.8 |
| 32 | 0.02705 | 0.04733 | 7.701 | 20.21 | None | 497.9 |
| 33 | 0.02570 | 0.05082 | 7.71 | 20.24 | None | 497.9 |
| 34 | 0.02549 | 0.04633 | 7.742 | 20.32 | None | 497.9 |
| 35 | 0.02562 | 0.04766 | 7.716 | 20.25 | None | 497.9 |
| 36 | 0.02407 | 0.04461 | 7.713 | 20.24 | None | 497.9 |
| 37 | 0.02410 | 0.04491 | 7.692 | 20.19 | None | 497.9 |
| 38 | 0.02340 | 0.04514 | 7.701 | 20.21 | None | 497.9 |
| 39 | 0.02355 | 0.04763 | 7.712 | 20.24 | None | 497.9 |
| 40 | 0.02272 | 0.04399 | 7.719 | 20.26 | None | 497.9 |
| 41 | 0.02230 | 0.05515 | 7.707 | 20.23 | None | 497.9 |
| 42 | 0.02182 | 0.04540 | 7.725 | 20.28 | None | 497.9 |
| 43 | 0.02130 | 0.04662 | 7.716 | 20.25 | None | 497.9 |
| 44 | 0.02162 | 0.04464 | 7.717 | 20.25 | None | 497.9 |
| 45 | 0.02076 | 0.04435 | 7.729 | 20.29 | None | 497.9 |
| 46 | 0.02066 | 0.04916 | 7.693 | 20.19 | None | 497.9 |
| 47 | 0.02004 | 0.04679 | 7.715 | 20.25 | None | 497.9 |
| 48 | 0.01961 | 0.04512 | 7.7 | 20.21 | None | 497.9 |

## Metrics

```json
{
  "best_val_kl": 0.042477089911699295,
  "best_epoch": 18,
  "final": {
    "best_epoch": 18,
    "epochs_run": 48,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.042477089911699295,
        "best_epoch": 18,
        "val": {
          "KL": 0.042477090727587784,
          "MAE": 0.010201147500874494,
          "MSE": 0.0002748989469080609,
          "RMSE": 0.016580076806458434,
          "SpearmanR": 0.9369692020557936,
          "Wasserstein": 0.4437484909155716,
          "KSstat": 0.28762716935966487,
          "KL_batchmean_rows": 0.042477089911699295
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.042477090727587784,
              "MAE": 0.010201147500874494,
              "MSE": 0.0002748989469080609,
              "RMSE": 0.016580076806458434,
              "SpearmanR": 0.9369692020557936,
              "Wasserstein": 0.4437484909155716,
              "KSstat": 0.28762716935966487,
              "KL_batchmean_rows": 0.042477089911699295
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04778826299207396,
          "MAE": 0.011118545874497579,
          "MSE": 0.0003105133732601748,
          "RMSE": 0.017621389651788954,
          "SpearmanR": 0.9166656022882557,
          "Wasserstein": 0.48190533251343537,
          "KSstat": 0.281448502722323,
          "KL_batchmean_rows": 0.04778825864195824
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04778826299207396,
              "MAE": 0.011118545874497579,
              "MSE": 0.0003105133732601748,
              "RMSE": 0.017621389651788954,
              "SpearmanR": 0.9166656022882557,
              "Wasserstein": 0.48190533251343537,
              "KSstat": 0.281448502722323,
              "KL_batchmean_rows": 0.04778825864195824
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_10f_s43/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 10f seed 43: best val 0.04248@ep18 (run 48/120 epochs, cap_binding=False); test 0.04779@18

