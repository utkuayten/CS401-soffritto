# Run multiarch_smoke_soffritto_9f_plain_s42

- **created_at:** 2026-12-23T08:43:35+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train Soffritto BiLSTM from scratch (9 features) for H1; select on val chr6 full-chromosome KL, single test eval on chr9.

## What was run

- architecture: `soffritto`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"hidden_dim": 64, "num_layers": 4}`
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 9 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_soffritto_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_chunks_per_epoch 8`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.62226 | 0.59224 | nan | 0.3 | 42.4 |
| 2 | 0.50328 | 0.55356 | nan | 0.1 | 15.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.5535557270050049,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.5535556855077536,
      "MAE": 0.05397212581951483,
      "MSE": 0.003804832133698447,
      "RMSE": 0.06168332135754727,
      "SpearmanR": 0.33432484710752347,
      "Wasserstein": 3.298828226140855,
      "KSstat": 0.5435368043087971,
      "KL_batchmean_rows": 0.5535557270050049
    },
    "val_window_matched": {
      "KL": 0.5557425227932206,
      "MAE": 0.05410911121459851,
      "MSE": 0.003820672893871446,
      "RMSE": 0.06181159190533314,
      "SpearmanR": 0.33514456526336517,
      "Wasserstein": 3.31122191653264,
      "KSstat": 0.5440143504531723,
      "KL_batchmean_rows": 0.5557425618171692
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5378840859322371,
      "MAE": 0.052866157310587324,
      "MSE": 0.003691206790710084,
      "RMSE": 0.06075530257278029,
      "SpearmanR": 0.35944930878321896,
      "Wasserstein": 3.287349690560086,
      "KSstat": 0.5381408802177858,
      "KL_batchmean_rows": 0.5378841161727905
    },
    "test_window_matched": {
      "KL": 0.5389280974329004,
      "MAE": 0.05291565521392438,
      "MSE": 0.0037007555326656677,
      "RMSE": 0.06083383542623026,
      "SpearmanR": 0.3593621324123307,
      "Wasserstein": 3.29055903121367,
      "KSstat": 0.5385589318600368,
      "KL_batchmean_rows": 0.5389280915260315
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.5535556855077536,
          "MAE": 0.05397212581951483,
          "MSE": 0.003804832133698447,
          "RMSE": 0.06168332135754727,
          "SpearmanR": 0.33432484710752347,
          "Wasserstein": 3.298828226140855,
          "KSstat": 0.5435368043087971,
          "KL_batchmean_rows": 0.5535557270050049
        },
        "window_matched": {
          "KL": 0.5557425227932206,
          "MAE": 0.05410911121459851,
          "MSE": 0.003820672893871446,
          "RMSE": 0.06181159190533314,
          "SpearmanR": 0.33514456526336517,
          "Wasserstein": 3.31122191653264,
          "KSstat": 0.5440143504531723,
          "KL_batchmean_rows": 0.5557425618171692
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.5378840859322371,
          "MAE": 0.052866157310587324,
          "MSE": 0.003691206790710084,
          "RMSE": 0.06075530257278029,
          "SpearmanR": 0.35944930878321896,
          "Wasserstein": 3.287349690560086,
          "KSstat": 0.5381408802177858,
          "KL_batchmean_rows": 0.5378841161727905
        },
        "window_matched": {
          "KL": 0.5389280974329004,
          "MAE": 0.05291565521392438,
          "MSE": 0.0037007555326656677,
          "RMSE": 0.06083383542623026,
          "SpearmanR": 0.3593621324123307,
          "Wasserstein": 3.29055903121367,
          "KSstat": 0.5385589318600368,
          "KL_batchmean_rows": 0.5389280915260315
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.6222578138113022,
      "val_kl": 0.5922402739524841,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.5946540832519531,
      "epoch_sec": 0.33915090560913086,
      "ms_per_step": 42.39386320114136,
      "steps": 8,
      "final_lr": 0.001,
      "best_val_kl": 0.5922402739524841,
      "best_epoch": 1,
      "mem_rss_mb": 493.7,
      "mem_peak_rss_mb": 494.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 27.1
    },
    {
      "epoch": 2,
      "train_kl": 0.5032847970724106,
      "val_kl": 0.5535557270050049,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.5557425618171692,
      "epoch_sec": 0.12292814254760742,
      "ms_per_step": 15.366017818450928,
      "steps": 8,
      "final_lr": 0.001,
      "best_val_kl": 0.5535557270050049,
      "best_epoch": 2,
      "mem_rss_mb": 559.3,
      "mem_peak_rss_mb": 559.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 159.1
    }
  ],
  "duration_seconds": 11.8631272315979,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 559 MB; peak mps_driver_allocated 159 MB"
  },
  "model": {
    "name": "soffritto[full-chrom](enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "multiarch_smoke_soffritto_9f_plain_s42",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "num_windows": null,
  "full_chrom_rows": {
    "train": {
      "1": 4509,
      "2": 4631,
      "3": 3794,
      "4": 3716,
      "5": 3451,
      "7": 3074,
      "8": 2803,
      "10": 2615,
      "11": 2607,
      "12": 2588,
      "13": 1921,
      "14": 1715,
      "15": 1531,
      "16": 1569,
      "17": 1552,
      "18": 1478,
      "19": 1082,
      "20": 1219,
      "21": 687,
      "22": 682
    },
    "val": {
      "6": 3342
    },
    "test": {
      "9": 2204
    }
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 9f (no HiC) seed 42: best val(chr6) full-chrom KL 0.55356 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) full-chrom KL 0.53788 (Sp 0.3594), window-matched test KL 0.53893; reload_delta=0.00e+00

