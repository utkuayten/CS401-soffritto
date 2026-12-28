# Run multiarch_smoke_soffritto_10f_plain_s42

- **created_at:** 2026-12-23T08:43:49+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train Soffritto BiLSTM from scratch (10 features) for H1; select on val chr6 full-chromosome KL, single test eval on chr9.

## What was run

- architecture: `soffritto`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"hidden_dim": 64, "num_layers": 4}`
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 10 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_soffritto_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_chunks_per_epoch 8`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.61991 | 0.58341 | nan | 0.4 | 45.7 |
| 2 | 0.48568 | 0.51614 | nan | 0.1 | 15.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.516136646270752,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.5161367092232608,
      "MAE": 0.05132149184661278,
      "MSE": 0.0034916887210950072,
      "RMSE": 0.05909051295339216,
      "SpearmanR": 0.39540799620053446,
      "Wasserstein": 3.0926460062318495,
      "KSstat": 0.5145870736086176,
      "KL_batchmean_rows": 0.516136646270752
    },
    "val_window_matched": {
      "KL": 0.5181524594160468,
      "MAE": 0.05145112530951055,
      "MSE": 0.0035055424081946694,
      "RMSE": 0.059207621200270066,
      "SpearmanR": 0.39606673343887033,
      "Wasserstein": 3.104448097095357,
      "KSstat": 0.5155589123867069,
      "KL_batchmean_rows": 0.5181524753570557
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.49134354234883754,
      "MAE": 0.04953197286302228,
      "MSE": 0.0032996826798719217,
      "RMSE": 0.05744286448177808,
      "SpearmanR": 0.4301439841694125,
      "Wasserstein": 3.028329272153988,
      "KSstat": 0.506578947368421,
      "KL_batchmean_rows": 0.49134352803230286
    },
    "test_window_matched": {
      "KL": 0.4920605062527658,
      "MAE": 0.04956343591165773,
      "MSE": 0.0033062543789286365,
      "RMSE": 0.05750003807762771,
      "SpearmanR": 0.4293601526701419,
      "Wasserstein": 3.0301786256525136,
      "KSstat": 0.507078729281768,
      "KL_batchmean_rows": 0.49206048250198364
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.5161367092232608,
          "MAE": 0.05132149184661278,
          "MSE": 0.0034916887210950072,
          "RMSE": 0.05909051295339216,
          "SpearmanR": 0.39540799620053446,
          "Wasserstein": 3.0926460062318495,
          "KSstat": 0.5145870736086176,
          "KL_batchmean_rows": 0.516136646270752
        },
        "window_matched": {
          "KL": 0.5181524594160468,
          "MAE": 0.05145112530951055,
          "MSE": 0.0035055424081946694,
          "RMSE": 0.059207621200270066,
          "SpearmanR": 0.39606673343887033,
          "Wasserstein": 3.104448097095357,
          "KSstat": 0.5155589123867069,
          "KL_batchmean_rows": 0.5181524753570557
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.49134354234883754,
          "MAE": 0.04953197286302228,
          "MSE": 0.0032996826798719217,
          "RMSE": 0.05744286448177808,
          "SpearmanR": 0.4301439841694125,
          "Wasserstein": 3.028329272153988,
          "KSstat": 0.506578947368421,
          "KL_batchmean_rows": 0.49134352803230286
        },
        "window_matched": {
          "KL": 0.4920605062527658,
          "MAE": 0.04956343591165773,
          "MSE": 0.0033062543789286365,
          "RMSE": 0.05750003807762771,
          "SpearmanR": 0.4293601526701419,
          "Wasserstein": 3.0301786256525136,
          "KSstat": 0.507078729281768,
          "KL_batchmean_rows": 0.49206048250198364
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.6199130639433861,
      "val_kl": 0.5834138989448547,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.5858407020568848,
      "epoch_sec": 0.36586809158325195,
      "ms_per_step": 45.733511447906494,
      "steps": 8,
      "final_lr": 0.001,
      "best_val_kl": 0.5834138989448547,
      "best_epoch": 1,
      "mem_rss_mb": 508.5,
      "mem_peak_rss_mb": 508.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 27.1
    },
    {
      "epoch": 2,
      "train_kl": 0.4856830984354019,
      "val_kl": 0.516136646270752,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.5181524753570557,
      "epoch_sec": 0.12460184097290039,
      "ms_per_step": 15.575230121612549,
      "steps": 8,
      "final_lr": 0.001,
      "best_val_kl": 0.516136646270752,
      "best_epoch": 2,
      "mem_rss_mb": 570.9,
      "mem_peak_rss_mb": 570.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 159.1
    }
  ],
  "duration_seconds": 11.91728401184082,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 571 MB; peak mps_driver_allocated 159 MB"
  },
  "model": {
    "name": "soffritto[full-chrom](enc_in=10)",
    "params_total": 338960,
    "params_trainable": 338960,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "multiarch_smoke_soffritto_10f_plain_s42",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_soffritto_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 10f (HiC) seed 42: best val(chr6) full-chrom KL 0.51614 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) full-chrom KL 0.49134 (Sp 0.4301), window-matched test KL 0.49206; reload_delta=0.00e+00

