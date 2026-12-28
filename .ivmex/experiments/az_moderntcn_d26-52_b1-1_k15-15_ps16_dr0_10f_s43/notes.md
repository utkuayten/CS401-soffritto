# Run az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43

- **created_at:** 2026-12-28T05:40:28+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 5a ModernTCN full-chromosome final (HPO best config)

## What was run

- model: `{"name": "ModernTCNHiCModel(enc_in=10)", "params_total": 389366, "params_trainable": 389366, "arch": "moderntcn", "arch_hparams": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "moderntcn", "arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 350, "patience": 40, "min_delta": 1e-05, "tag": "d26-52_b1-1_k15-15_ps16_dr0", "n_features": 10, "hic_col": "HiC", "ema_decay": 0.0, "ema_warmup_epochs": 1.0}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch moderntcn --arch_config '{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}' --n_features 10 --seed 43 --epochs 350 --patience 40 --lr 0.0010353642180133491 --weight_decay 0.03349546261225178 --device mps --cpu_threads 1 --run_id az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 5a ModernTCN full-chromosome final (HPO best config)' --notes 'Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).' --tags opt5 moderntcn 10f`
- duration: 125.04338717460632 s
- hardware: `{"device": "mps", "cpu_threads": null, "gpu_count": 1, "peak_memory": "peak RSS 2220 MB; peak mps_driver_allocated 1287 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.48, "used_gb": 9.37, "percent": 65.7}, "epoch_sec_median": 1.3446002006530762, "steps_per_epoch": 20, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.34312 | 0.25106 | 10.39 | 519.6 | 1287 | 2183 |
| 2 | 0.14744 | 0.11867 | 1.36 | 68 | 1287 | 2190 |
| 3 | 0.11799 | 0.10175 | 1.354 | 67.68 | 1287 | 2192 |
| 4 | 0.10106 | 0.08728 | 1.331 | 66.56 | 1287 | 2193 |
| 5 | 0.09162 | 0.08243 | 1.367 | 68.33 | 1287 | 2195 |
| 6 | 0.07823 | 0.08437 | 1.385 | 69.26 | 1287 | 2196 |
| 7 | 0.07660 | 0.07191 | 1.398 | 69.91 | 1287 | 2196 |
| 8 | 0.07469 | 0.07124 | 1.377 | 68.86 | 1287 | 2197 |
| 9 | 0.06990 | 0.07028 | 1.366 | 68.3 | 1287 | 2199 |
| 10 | 0.06732 | 0.06352 | 1.397 | 69.87 | 1287 | 2200 |
| 11 | 0.06385 | 0.06610 | 1.35 | 67.5 | 1287 | 2200 |
| 12 | 0.05962 | 0.06396 | 1.392 | 69.62 | 1287 | 2201 |
| 13 | 0.05819 | 0.06258 | 1.332 | 66.6 | 1287 | 2202 |
| 14 | 0.05797 | 0.06454 | 1.378 | 68.89 | 1287 | 2202 |
| 15 | 0.05506 | 0.06443 | 1.358 | 67.9 | 1287 | 2202 |
| 16 | 0.05376 | 0.06890 | 1.115 | 55.74 | 1287 | 2203 |
| 17 | 0.05182 | 0.05680 | 1.048 | 52.4 | 1287 | 2203 |
| 18 | 0.04899 | 0.06690 | 1.067 | 53.34 | 1287 | 2204 |
| 19 | 0.04796 | 0.05129 | 1.05 | 52.48 | 1287 | 2205 |
| 20 | 0.04658 | 0.05127 | 1.064 | 53.19 | 1287 | 2206 |
| 21 | 0.04714 | 0.05498 | 1.042 | 52.1 | 1287 | 2206 |
| 22 | 0.04519 | 0.05171 | 1.047 | 52.37 | 1287 | 2206 |
| 23 | 0.04273 | 0.05304 | 1.083 | 54.15 | 1287 | 2207 |
| 24 | 0.04286 | 0.05036 | 1.128 | 56.4 | 1287 | 2207 |
| 25 | 0.04242 | 0.04783 | 1.17 | 58.51 | 1287 | 2207 |
| 26 | 0.04145 | 0.04852 | 1.085 | 54.27 | 1287 | 2208 |
| 27 | 0.03992 | 0.04707 | 1.08 | 54.02 | 1287 | 2208 |
| 28 | 0.03766 | 0.04856 | 1.064 | 53.21 | 1287 | 2209 |
| 29 | 0.03699 | 0.05288 | 0.936 | 46.8 | 1287 | 2210 |
| 30 | 0.03712 | 0.04723 | 0.9224 | 46.12 | 1287 | 2210 |
| 31 | 0.03736 | 0.05272 | 0.8993 | 44.96 | 1287 | 2210 |
| 32 | 0.03625 | 0.05442 | 0.915 | 45.75 | 1287 | 2211 |
| 33 | 0.03540 | 0.04901 | 0.9596 | 47.98 | 1287 | 2211 |
| 34 | 0.03587 | 0.05470 | 1.065 | 53.23 | 1287 | 2212 |
| 35 | 0.03443 | 0.05233 | 0.931 | 46.55 | 1287 | 2212 |
| 36 | 0.03323 | 0.05036 | 0.9638 | 48.19 | 1287 | 2213 |
| 37 | 0.03220 | 0.05742 | 1.071 | 53.55 | 1287 | 2213 |
| 38 | 0.03077 | 0.05265 | 1.227 | 61.35 | 1287 | 2214 |
| 39 | 0.03163 | 0.04816 | 1.179 | 58.95 | 1287 | 2214 |
| 40 | 0.03133 | 0.05330 | 1.173 | 58.66 | 1287 | 2215 |
| 41 | 0.03188 | 0.04834 | 1.19 | 59.52 | 1287 | 2215 |
| 42 | 0.03137 | 0.05186 | 1.182 | 59.12 | 1287 | 2216 |
| 43 | 0.02955 | 0.04608 | 1.249 | 62.45 | 1287 | 2216 |
| 44 | 0.02870 | 0.04994 | 1.177 | 58.87 | 1287 | 2216 |
| 45 | 0.02788 | 0.05155 | 1.166 | 58.3 | 1287 | 2217 |
| 46 | 0.02847 | 0.05106 | 1.209 | 60.44 | 1287 | 2217 |
| 47 | 0.02883 | 0.05337 | 1.182 | 59.12 | 1287 | 2218 |
| 48 | 0.02760 | 0.05028 | 1.237 | 61.83 | 1287 | 2218 |
| 49 | 0.02767 | 0.04760 | 1.257 | 62.85 | 1287 | 2219 |
| 50 | 0.02967 | 0.05092 | 1.215 | 60.73 | 1287 | 2219 |
| 51 | 0.02701 | 0.05177 | 1.212 | 60.62 | 1287 | 2218 |
| 52 | 0.02631 | 0.05103 | 1.329 | 66.45 | 1287 | 2011 |
| 53 | 0.02509 | 0.05138 | 1.357 | 67.84 | 1287 | 1986 |
| 54 | 0.02486 | 0.04765 | 1.419 | 70.95 | 1287 | 1970 |
| 55 | 0.02470 | 0.04783 | 1.363 | 68.13 | 1287 | 1970 |
| 56 | 0.02422 | 0.05079 | 1.37 | 68.51 | 1287 | 1970 |
| 57 | 0.02348 | 0.05261 | 1.345 | 67.23 | 1287 | 1971 |
| 58 | 0.02415 | 0.04628 | 1.38 | 69 | 1287 | 1971 |
| 59 | 0.02455 | 0.04909 | 1.369 | 68.43 | 1287 | 1972 |
| 60 | 0.02342 | 0.05327 | 1.41 | 70.48 | 1287 | 1972 |
| 61 | 0.02259 | 0.04930 | 1.36 | 68.01 | 1287 | 1973 |
| 62 | 0.02275 | 0.05053 | 1.371 | 68.57 | 1287 | 1976 |
| 63 | 0.02365 | 0.05027 | 1.372 | 68.59 | 1287 | 1977 |
| 64 | 0.02322 | 0.05234 | 1.362 | 68.1 | 1287 | 1977 |
| 65 | 0.02452 | 0.04855 | 1.388 | 69.42 | 1287 | 1978 |
| 66 | 0.02280 | 0.05228 | 1.385 | 69.23 | 1287 | 1978 |
| 67 | 0.02587 | 0.05335 | 1.397 | 69.83 | 1287 | 1979 |
| 68 | 0.02275 | 0.04950 | 1.339 | 66.94 | 1287 | 1979 |
| 69 | 0.02213 | 0.05427 | 1.334 | 66.68 | 1287 | 1980 |
| 70 | 0.02087 | 0.04641 | 1.368 | 68.42 | 1287 | 1980 |
| 71 | 0.02063 | 0.04809 | 1.417 | 70.85 | 1287 | 1980 |
| 72 | 0.01911 | 0.05010 | 1.373 | 68.64 | 1287 | 1981 |
| 73 | 0.01918 | 0.05004 | 1.386 | 69.3 | 1287 | 1981 |
| 74 | 0.01890 | 0.05931 | 1.386 | 69.31 | 1287 | 1982 |
| 75 | 0.01989 | 0.04613 | 1.388 | 69.42 | 1287 | 1982 |
| 76 | 0.01837 | 0.05468 | 1.375 | 68.75 | 1287 | 1983 |
| 77 | 0.01903 | 0.05402 | 1.374 | 68.69 | 1287 | 1983 |
| 78 | 0.01879 | 0.05004 | 1.4 | 70.01 | 1287 | 1984 |
| 79 | 0.01786 | 0.04822 | 1.381 | 69.04 | 1287 | 1984 |
| 80 | 0.01787 | 0.05051 | 1.391 | 69.53 | 1287 | 1985 |
| 81 | 0.01786 | 0.04705 | 1.39 | 69.51 | 1287 | 1985 |
| 82 | 0.01747 | 0.05179 | 1.381 | 69.04 | 1287 | 1985 |
| 83 | 0.01750 | 0.04739 | 1.347 | 67.33 | 1287 | 1986 |

## Metrics

```json
{
  "best_val_kl": 0.04608144983649254,
  "best_epoch": 43,
  "final": {
    "best_epoch": 43,
    "epochs_run": 83,
    "epochs_cap": 350,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04608144983649254,
        "best_epoch": 43,
        "val": {
          "KL": 0.046081450430809155,
          "MAE": 0.010841689032009787,
          "MSE": 0.00030242259866463815,
          "RMSE": 0.017390301856627967,
          "SpearmanR": 0.9267664693062692,
          "Wasserstein": 0.45524316945627696,
          "KSstat": 0.2918162776780371,
          "KL_batchmean_rows": 0.04608144983649254
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.046081450430809155,
              "MAE": 0.010841689032009787,
              "MSE": 0.00030242259866463815,
              "RMSE": 0.017390301856627967,
              "SpearmanR": 0.9267664693062692,
              "Wasserstein": 0.45524316945627696,
              "KSstat": 0.2918162776780371,
              "KL_batchmean_rows": 0.04608144983649254
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04586344954655225,
          "MAE": 0.010941172685600653,
          "MSE": 0.0002974731750800438,
          "RMSE": 0.017247410677549365,
          "SpearmanR": 0.911132054505412,
          "Wasserstein": 0.47034280637361137,
          "KSstat": 0.28791401996370236,
          "KL_batchmean_rows": 0.045863449573516846
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04586344954655225,
              "MAE": 0.010941172685600653,
              "MSE": 0.0002974731750800438,
              "RMSE": 0.017247410677549365,
              "SpearmanR": 0.911132054505412,
              "Wasserstein": 0.47034280637361137,
              "KSstat": 0.28791401996370236,
              "KL_batchmean_rows": 0.045863449573516846
            }
          }
        }
      }
    },
    "primary_arm": "raw"
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s43/train.log"
}
```

## Notes / caveats

Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).

## Conclusion

moderntcn[d26-52_b1-1_k15-15_ps16_dr0] 10f seed 43: raw best val 0.04608@ep43 (run 83/350 epochs, cap_binding=False); test 0.04586@43

