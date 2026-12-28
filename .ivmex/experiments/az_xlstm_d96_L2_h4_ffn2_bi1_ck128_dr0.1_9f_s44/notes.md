# Run az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44

- **created_at:** 2026-12-28T04:48:53+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)

## What was run

- model: `{"name": "XLSTMHiCModel(enc_in=9)", "params_total": 481392, "params_trainable": 481392, "arch": "xlstm", "arch_hparams": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 120, "patience": 30, "min_delta": 1e-05, "tag": "d96_L2_h4_ffn2_bi1_ck128_dr0.1", "n_features": 9, "hic_col": null}`
- seed: 44
- code: commit 6517a73da3a8a3b4053aa4ac2bdb49f69892f95e branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch xlstm --arch_config '{"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}' --n_features 9 --seed 44 --epochs 120 --patience 30 --lr 0.00022520977086178083 --weight_decay 0.0005194624532466301 --device cpu --cpu_threads 1 --run_id az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 3 xLSTM (mLSTM, chunk-local bidirectional) final (120-epoch cap, val chr6 selection, test chr9 once)' --notes 'HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.' --tags H1 xlstm opt3 9f`
- duration: 450.4593539237976 s
- hardware: `{"device": "cpu", "cpu_threads": 1, "gpu_count": 0, "peak_memory": "peak RSS 504 MB; peak mps_driver_allocated 0 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.9, "used_gb": 6.16, "percent": 44.4}, "epoch_sec_median": 8.691187858581543, "steps_per_epoch": 381, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.12685 | 0.06692 | 11.2 | 29.39 | None | 484.5 |
| 2 | 0.06161 | 0.05394 | 11.07 | 29.07 | None | 488.5 |
| 3 | 0.05384 | 0.05143 | 10.46 | 27.46 | None | 490.7 |
| 4 | 0.05024 | 0.05340 | 10.45 | 27.43 | None | 494.1 |
| 5 | 0.04732 | 0.05194 | 10.56 | 27.71 | None | 494.3 |
| 6 | 0.04512 | 0.04828 | 10.52 | 27.62 | None | 494.6 |
| 7 | 0.04338 | 0.04859 | 10.25 | 26.89 | None | 496.8 |
| 8 | 0.04276 | 0.04852 | 9.276 | 24.35 | None | 497.5 |
| 9 | 0.04099 | 0.04963 | 8.669 | 22.75 | None | 497.7 |
| 10 | 0.04010 | 0.04662 | 8.685 | 22.79 | None | 498.1 |
| 11 | 0.04047 | 0.04602 | 8.691 | 22.81 | None | 498.6 |
| 12 | 0.03826 | 0.04462 | 8.661 | 22.73 | None | 498.6 |
| 13 | 0.03817 | 0.04892 | 8.709 | 22.86 | None | 499.2 |
| 14 | 0.03626 | 0.05046 | 8.671 | 22.76 | None | 499.5 |
| 15 | 0.03571 | 0.04659 | 8.678 | 22.78 | None | 499.5 |
| 16 | 0.03549 | 0.04384 | 8.719 | 22.89 | None | 499.5 |
| 17 | 0.03475 | 0.04375 | 8.692 | 22.81 | None | 501.4 |
| 18 | 0.03341 | 0.04257 | 8.627 | 22.64 | None | 501.4 |
| 19 | 0.03328 | 0.04515 | 8.668 | 22.75 | None | 501.8 |
| 20 | 0.03238 | 0.04436 | 8.671 | 22.76 | None | 502.1 |
| 21 | 0.03169 | 0.04451 | 8.636 | 22.67 | None | 502.5 |
| 22 | 0.03218 | 0.04258 | 8.637 | 22.67 | None | 502.8 |
| 23 | 0.03028 | 0.04653 | 8.679 | 22.78 | None | 502.8 |
| 24 | 0.03035 | 0.04921 | 9.674 | 25.39 | None | 503 |
| 25 | 0.03079 | 0.04604 | 9.611 | 25.23 | None | 503.4 |
| 26 | 0.02962 | 0.04863 | 8.677 | 22.77 | None | 503.5 |
| 27 | 0.02827 | 0.04851 | 8.683 | 22.79 | None | 503.5 |
| 28 | 0.02798 | 0.04921 | 8.671 | 22.76 | None | 503.7 |
| 29 | 0.02872 | 0.04517 | 8.957 | 23.51 | None | 503.7 |
| 30 | 0.02724 | 0.04739 | 8.692 | 22.81 | None | 503.7 |
| 31 | 0.02649 | 0.04515 | 8.669 | 22.75 | None | 503.7 |
| 32 | 0.02634 | 0.04386 | 8.688 | 22.8 | None | 503.7 |
| 33 | 0.02632 | 0.05088 | 8.642 | 22.68 | None | 503.7 |
| 34 | 0.02484 | 0.04554 | 8.693 | 22.82 | None | 503.7 |
| 35 | 0.02511 | 0.04476 | 8.646 | 22.69 | None | 503.7 |
| 36 | 0.02452 | 0.05259 | 8.687 | 22.8 | None | 503.7 |
| 37 | 0.02466 | 0.04444 | 8.661 | 22.73 | None | 503.7 |
| 38 | 0.02402 | 0.04498 | 8.712 | 22.87 | None | 503.7 |
| 39 | 0.02234 | 0.04695 | 8.665 | 22.74 | None | 503.8 |
| 40 | 0.02239 | 0.04932 | 8.668 | 22.75 | None | 503.8 |
| 41 | 0.02284 | 0.04571 | 8.66 | 22.73 | None | 503.8 |
| 42 | 0.02263 | 0.05188 | 8.688 | 22.8 | None | 503.8 |
| 43 | 0.02227 | 0.05362 | 8.705 | 22.85 | None | 503.8 |
| 44 | 0.02111 | 0.04610 | 8.7 | 22.84 | None | 503.8 |
| 45 | 0.02137 | 0.05012 | 8.723 | 22.9 | None | 503.8 |
| 46 | 0.02118 | 0.05186 | 8.791 | 23.07 | None | 503.8 |
| 47 | 0.02038 | 0.04513 | 8.819 | 23.15 | None | 503.8 |
| 48 | 0.02020 | 0.04666 | 8.791 | 23.07 | None | 503.9 |

## Metrics

```json
{
  "best_val_kl": 0.042570579797029495,
  "best_epoch": 18,
  "final": {
    "best_epoch": 18,
    "epochs_run": 48,
    "epochs_cap": 120,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.042570579797029495,
        "best_epoch": 18,
        "val": {
          "KL": 0.042570581255818744,
          "MAE": 0.010333372420666306,
          "MSE": 0.0002797181880575603,
          "RMSE": 0.016724777668404453,
          "SpearmanR": 0.9344070811117815,
          "Wasserstein": 0.4482564734768818,
          "KSstat": 0.28880535607420704,
          "KL_batchmean_rows": 0.042570579797029495
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.042570581255818744,
              "MAE": 0.010333372420666306,
              "MSE": 0.0002797181880575603,
              "RMSE": 0.016724777668404453,
              "SpearmanR": 0.9344070811117815,
              "Wasserstein": 0.4482564734768818,
              "KSstat": 0.28880535607420704,
              "KL_batchmean_rows": 0.042570579797029495
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.042396223495828125,
          "MAE": 0.010309199808342412,
          "MSE": 0.00026914960744564743,
          "RMSE": 0.016405779696364555,
          "SpearmanR": 0.9225967663308137,
          "Wasserstein": 0.4494177862325154,
          "KSstat": 0.2811932849364791,
          "KL_batchmean_rows": 0.04239622503519058
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.042396223495828125,
              "MAE": 0.010309199808342412,
              "MSE": 0.00026914960744564743,
              "RMSE": 0.016405779696364555,
              "SpearmanR": 0.9225967663308137,
              "Wasserstein": 0.4494177862325154,
              "KSstat": 0.2811932849364791,
              "KL_batchmean_rows": 0.04239622503519058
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_xlstm_d96_L2_h4_ffn2_bi1_ck128_dr0.1_9f_s44/train.log"
}
```

## Notes / caveats

HPO best (xlstm_9f, val chr6 0.04663) + bidirectional stream; confirm (val chr6 only) val 0.04140 @ep18.

## Conclusion

xlstm[d96_L2_h4_ffn2_bi1_ck128_dr0.1] 9f seed 44: best val 0.04257@ep18 (run 48/120 epochs, cap_binding=False); test 0.04240@18

