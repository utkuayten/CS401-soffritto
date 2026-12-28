# Run multiarch_smoke_soffritto_9f_4epochs_s42

- **created_at:** 2026-12-23T08:46:43+03:00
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
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=4 patience=40 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `transofritto/multiarch_hic/train_multiarch.py --arch soffritto --cell H1 --n_features 9 --mode plain --epochs 4 --patience 40 --seed 42 --device mps --log_every 1000 --run_id multiarch_smoke_soffritto_9f_4epochs_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --tags multiarch smoke soffritto_learn_check`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.09480 | 0.06902 | nan | 26.5 | 17.8 |
| 2 | 0.05367 | 0.07539 | nan | 25.6 | 17.3 |
| 3 | 0.04937 | 0.05938 | nan | 25.7 | 17.3 |
| 4 | 0.04537 | 0.05103 | nan | 25.8 | 17.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.05102747306227684,
    "best_epoch": 4,
    "epochs_run": 4,
    "epochs_cap": 4,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.051027470446509716,
      "MAE": 0.012098232419038674,
      "MSE": 0.0003620172955443488,
      "RMSE": 0.01902675210182623,
      "SpearmanR": 0.9296032749651711,
      "Wasserstein": 0.5129065313105566,
      "KSstat": 0.29277004787552363,
      "KL_batchmean_rows": 0.05102747306227684
    },
    "val_window_matched": {
      "KL": 0.05102278230064847,
      "MAE": 0.012093562567439618,
      "MSE": 0.00036278402639325515,
      "RMSE": 0.01904689020268808,
      "SpearmanR": 0.9295848498262294,
      "Wasserstein": 0.5118951436032906,
      "KSstat": 0.2936178247734139,
      "KL_batchmean_rows": 0.05102278292179108
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.04746157953333498,
      "MAE": 0.01129824261442828,
      "MSE": 0.0003209828928304555,
      "RMSE": 0.017915995446261296,
      "SpearmanR": 0.9236846109071807,
      "Wasserstein": 0.48132319698985543,
      "KSstat": 0.28465290381125224,
      "KL_batchmean_rows": 0.047461576759815216
    },
    "test_window_matched": {
      "KL": 0.04733103107656986,
      "MAE": 0.01126036197106376,
      "MSE": 0.0003197913786664193,
      "RMSE": 0.01788271172575399,
      "SpearmanR": 0.9236035744476286,
      "Wasserstein": 0.47933426085491293,
      "KSstat": 0.2848756906077348,
      "KL_batchmean_rows": 0.047331031411886215
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.051027470446509716,
          "MAE": 0.012098232419038674,
          "MSE": 0.0003620172955443488,
          "RMSE": 0.01902675210182623,
          "SpearmanR": 0.9296032749651711,
          "Wasserstein": 0.5129065313105566,
          "KSstat": 0.29277004787552363,
          "KL_batchmean_rows": 0.05102747306227684
        },
        "window_matched": {
          "KL": 0.05102278230064847,
          "MAE": 0.012093562567439618,
          "MSE": 0.00036278402639325515,
          "RMSE": 0.01904689020268808,
          "SpearmanR": 0.9295848498262294,
          "Wasserstein": 0.5118951436032906,
          "KSstat": 0.2936178247734139,
          "KL_batchmean_rows": 0.05102278292179108
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.04746157953333498,
          "MAE": 0.01129824261442828,
          "MSE": 0.0003209828928304555,
          "RMSE": 0.017915995446261296,
          "SpearmanR": 0.9236846109071807,
          "Wasserstein": 0.48132319698985543,
          "KSstat": 0.28465290381125224,
          "KL_batchmean_rows": 0.047461576759815216
        },
        "window_matched": {
          "KL": 0.04733103107656986,
          "MAE": 0.01126036197106376,
          "MSE": 0.0003197913786664193,
          "RMSE": 0.01788271172575399,
          "SpearmanR": 0.9236035744476286,
          "Wasserstein": 0.47933426085491293,
          "KSstat": 0.2848756906077348,
          "KL_batchmean_rows": 0.047331031411886215
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0947956386260948,
      "val_kl": 0.06901534646749496,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06883160024881363,
      "epoch_sec": 26.482331037521362,
      "ms_per_step": 17.84523654819499,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "mem_rss_mb": 692.1,
      "mem_peak_rss_mb": 692.1,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05367281291882581,
      "val_kl": 0.07539303600788116,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.07563664764165878,
      "epoch_sec": 25.599228858947754,
      "ms_per_step": 17.25015421761978,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "mem_rss_mb": 769.3,
      "mem_peak_rss_mb": 769.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04936774469842472,
      "val_kl": 0.059383902698755264,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.059528399258852005,
      "epoch_sec": 25.712641954421997,
      "ms_per_step": 17.32657813640296,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.059383902698755264,
      "best_epoch": 3,
      "mem_rss_mb": 798.7,
      "mem_peak_rss_mb": 798.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04536828499508729,
      "val_kl": 0.05102747306227684,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05102278292179108,
      "epoch_sec": 25.799532890319824,
      "ms_per_step": 17.38512997999988,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05102747306227684,
      "best_epoch": 4,
      "mem_rss_mb": 822.4,
      "mem_peak_rss_mb": 822.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 115.4991090297699,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 822 MB; peak mps_driver_allocated 95 MB"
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
  "run_id": "multiarch_smoke_soffritto_9f_4epochs_s42",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_9f_4epochs_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 9f (no HiC) seed 42: best val(chr6) full-chrom KL 0.05103 at epoch 4 (4/4 epochs run, cap_binding=True); test(chr9) full-chrom KL 0.04746 (Sp 0.9237), window-matched test KL 0.04733; reload_delta=0.00e+00

