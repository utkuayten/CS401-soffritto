# Run az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44

- **created_at:** 2026-12-28T05:38:19+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 5a ModernTCN full-chromosome final (HPO best config)

## What was run

- model: `{"name": "ModernTCNHiCModel(enc_in=9)", "params_total": 347766, "params_trainable": 347766, "arch": "moderntcn", "arch_hparams": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch": "moderntcn", "arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 350, "patience": 40, "min_delta": 1e-05, "tag": "d26-52_b1-1_k15-15_ps16_dr0", "n_features": 9, "hic_col": null, "ema_decay": 0.0, "ema_warmup_epochs": 1.0}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch moderntcn --arch_config '{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}' --n_features 9 --seed 44 --epochs 350 --patience 40 --lr 0.0010353642180133491 --weight_decay 0.03349546261225178 --device mps --cpu_threads 1 --run_id az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 5a ModernTCN full-chromosome final (HPO best config)' --notes 'Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).' --tags opt5 moderntcn 9f`
- duration: 133.3462529182434 s
- hardware: `{"device": "mps", "cpu_threads": null, "gpu_count": 1, "peak_memory": "peak RSS 2243 MB; peak mps_driver_allocated 1473 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.52, "used_gb": 9.35, "percent": 65.5}, "epoch_sec_median": 1.1328461170196533, "steps_per_epoch": 20, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.34474 | 0.23893 | 25.9 | 1295 | 1473 | 2190 |
| 2 | 0.14751 | 0.12364 | 1.16 | 58 | 1473 | 2196 |
| 3 | 0.13783 | 0.11186 | 1.175 | 58.73 | 1473 | 2198 |
| 4 | 0.11158 | 0.11070 | 1.059 | 52.97 | 1473 | 2200 |
| 5 | 0.09426 | 0.09012 | 1.055 | 52.74 | 1473 | 2202 |
| 6 | 0.08333 | 0.07669 | 1.069 | 53.47 | 1473 | 2204 |
| 7 | 0.08215 | 0.08518 | 1.067 | 53.36 | 1473 | 2204 |
| 8 | 0.07171 | 0.07103 | 1.092 | 54.6 | 1473 | 2205 |
| 9 | 0.07037 | 0.07141 | 1.136 | 56.78 | 1473 | 2206 |
| 10 | 0.06742 | 0.06809 | 0.9303 | 46.51 | 1473 | 2207 |
| 11 | 0.06381 | 0.06940 | 0.8053 | 40.26 | 1473 | 2207 |
| 12 | 0.06215 | 0.08295 | 0.8136 | 40.68 | 1473 | 2208 |
| 13 | 0.06106 | 0.05924 | 0.8466 | 42.33 | 1473 | 2209 |
| 14 | 0.05936 | 0.07351 | 0.8381 | 41.91 | 1473 | 2209 |
| 15 | 0.05592 | 0.07891 | 0.8746 | 43.73 | 1473 | 2210 |
| 16 | 0.05524 | 0.06975 | 0.8366 | 41.83 | 1473 | 2210 |
| 17 | 0.05554 | 0.06751 | 0.834 | 41.7 | 1473 | 2211 |
| 18 | 0.05177 | 0.06554 | 0.8473 | 42.36 | 1473 | 2211 |
| 19 | 0.05056 | 0.06472 | 0.8715 | 43.57 | 1473 | 2212 |
| 20 | 0.05154 | 0.08321 | 0.9176 | 45.88 | 1473 | 2212 |
| 21 | 0.05032 | 0.07079 | 0.8246 | 41.23 | 1473 | 2213 |
| 22 | 0.04925 | 0.06586 | 0.8531 | 42.65 | 1473 | 2213 |
| 23 | 0.04832 | 0.07546 | 0.889 | 44.45 | 1473 | 2214 |
| 24 | 0.04803 | 0.07445 | 0.851 | 42.55 | 1473 | 2214 |
| 25 | 0.04652 | 0.07227 | 0.8744 | 43.72 | 1473 | 2214 |
| 26 | 0.04369 | 0.06596 | 0.866 | 43.3 | 1473 | 2215 |
| 27 | 0.04322 | 0.07062 | 0.8797 | 43.98 | 1473 | 2216 |
| 28 | 0.04097 | 0.06573 | 0.8789 | 43.94 | 1473 | 2216 |
| 29 | 0.04428 | 0.06140 | 1.014 | 50.68 | 1473 | 2216 |
| 30 | 0.04183 | 0.08470 | 0.8797 | 43.99 | 1473 | 2217 |
| 31 | 0.03983 | 0.07811 | 0.8693 | 43.47 | 1473 | 2217 |
| 32 | 0.03801 | 0.06590 | 0.8586 | 42.93 | 1473 | 2218 |
| 33 | 0.03804 | 0.07622 | 1.099 | 54.96 | 1473 | 2218 |
| 34 | 0.04131 | 0.06766 | 1.138 | 56.88 | 1473 | 2219 |
| 35 | 0.04132 | 0.07270 | 1.151 | 57.56 | 1473 | 2219 |
| 36 | 0.03634 | 0.06673 | 1.085 | 54.23 | 1473 | 2220 |
| 37 | 0.03434 | 0.07145 | 1.163 | 58.13 | 1473 | 2220 |
| 38 | 0.03384 | 0.06246 | 1.116 | 55.82 | 1473 | 2221 |
| 39 | 0.03353 | 0.06078 | 1.133 | 56.63 | 1473 | 2221 |
| 40 | 0.03508 | 0.07337 | 1.109 | 55.46 | 1473 | 2222 |
| 41 | 0.03867 | 0.06560 | 1.136 | 56.78 | 1473 | 2222 |
| 42 | 0.03549 | 0.06677 | 1.154 | 57.72 | 1473 | 2223 |
| 43 | 0.03276 | 0.06769 | 1.091 | 54.57 | 1473 | 2223 |
| 44 | 0.03149 | 0.06081 | 1.145 | 57.24 | 1473 | 2224 |
| 45 | 0.02995 | 0.06406 | 1.139 | 56.97 | 1473 | 2224 |
| 46 | 0.02962 | 0.07049 | 1.143 | 57.17 | 1473 | 2225 |
| 47 | 0.02979 | 0.07326 | 1.164 | 58.2 | 1473 | 2225 |
| 48 | 0.03055 | 0.06674 | 1.143 | 57.14 | 1473 | 2226 |
| 49 | 0.02875 | 0.06282 | 1.212 | 60.58 | 1473 | 2226 |
| 50 | 0.03016 | 0.07283 | 1.128 | 56.4 | 1473 | 2227 |
| 51 | 0.03147 | 0.05748 | 1.116 | 55.8 | 1473 | 2227 |
| 52 | 0.03069 | 0.07438 | 1.179 | 58.94 | 1473 | 2228 |
| 53 | 0.02999 | 0.06160 | 1.157 | 57.85 | 1473 | 2228 |
| 54 | 0.02738 | 0.06180 | 1.117 | 55.86 | 1473 | 2228 |
| 55 | 0.02713 | 0.06413 | 1.16 | 58.01 | 1473 | 2229 |
| 56 | 0.02605 | 0.06703 | 1.162 | 58.11 | 1473 | 2229 |
| 57 | 0.02549 | 0.07037 | 1.133 | 56.67 | 1473 | 2230 |
| 58 | 0.02505 | 0.06125 | 1.139 | 56.94 | 1473 | 2230 |
| 59 | 0.02460 | 0.06510 | 1.147 | 57.36 | 1473 | 2231 |
| 60 | 0.02418 | 0.07070 | 1.128 | 56.38 | 1473 | 2231 |
| 61 | 0.02393 | 0.06211 | 1.134 | 56.68 | 1473 | 2232 |
| 62 | 0.02324 | 0.06263 | 1.115 | 55.74 | 1473 | 2232 |
| 63 | 0.02257 | 0.06537 | 1.133 | 56.64 | 1473 | 2232 |
| 64 | 0.02235 | 0.06919 | 1.142 | 57.11 | 1473 | 2233 |
| 65 | 0.02215 | 0.06480 | 1.133 | 56.64 | 1473 | 2233 |
| 66 | 0.02568 | 0.07564 | 1.154 | 57.7 | 1473 | 2234 |
| 67 | 0.02443 | 0.06112 | 1.168 | 58.38 | 1473 | 2234 |
| 68 | 0.02320 | 0.06982 | 1.134 | 56.68 | 1473 | 2235 |
| 69 | 0.02235 | 0.05996 | 1.124 | 56.22 | 1473 | 2235 |
| 70 | 0.02136 | 0.06377 | 1.166 | 58.32 | 1473 | 2236 |
| 71 | 0.02046 | 0.06129 | 1.13 | 56.49 | 1473 | 2236 |
| 72 | 0.02078 | 0.06909 | 1.176 | 58.8 | 1473 | 2237 |
| 73 | 0.02010 | 0.06911 | 1.207 | 60.36 | 1473 | 2237 |
| 74 | 0.02130 | 0.06474 | 1.134 | 56.7 | 1473 | 2238 |
| 75 | 0.02095 | 0.06456 | 1.141 | 57.07 | 1473 | 2238 |
| 76 | 0.02161 | 0.06385 | 1.153 | 57.66 | 1473 | 2238 |
| 77 | 0.02082 | 0.06921 | 1.154 | 57.7 | 1473 | 2239 |
| 78 | 0.02887 | 0.06721 | 1.145 | 57.27 | 1473 | 2239 |
| 79 | 0.02366 | 0.06410 | 1.137 | 56.83 | 1473 | 2240 |
| 80 | 0.02112 | 0.06228 | 1.143 | 57.16 | 1473 | 2240 |
| 81 | 0.01971 | 0.06155 | 1.12 | 55.98 | 1473 | 2241 |
| 82 | 0.02011 | 0.06011 | 1.135 | 56.76 | 1473 | 2241 |
| 83 | 0.01873 | 0.06215 | 1.13 | 56.52 | 1473 | 2242 |
| 84 | 0.01810 | 0.06101 | 1.244 | 62.22 | 1473 | 2242 |
| 85 | 0.01716 | 0.06794 | 1.157 | 57.85 | 1473 | 2242 |
| 86 | 0.01773 | 0.06512 | 1.113 | 55.66 | 1473 | 2143 |
| 87 | 0.01768 | 0.06675 | 1.229 | 61.44 | 1473 | 1787 |
| 88 | 0.01838 | 0.06403 | 1.313 | 65.64 | 1473 | 1733 |
| 89 | 0.01718 | 0.06729 | 1.308 | 65.39 | 1473 | 1733 |
| 90 | 0.01779 | 0.06084 | 1.296 | 64.78 | 1473 | 1734 |
| 91 | 0.01676 | 0.06575 | 1.263 | 63.16 | 1473 | 1734 |

## Metrics

```json
{
  "best_val_kl": 0.0574786439538002,
  "best_epoch": 51,
  "final": {
    "best_epoch": 51,
    "epochs_run": 91,
    "epochs_cap": 350,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.0574786439538002,
        "best_epoch": 51,
        "val": {
          "KL": 0.05747864513263557,
          "MAE": 0.011478196168946176,
          "MSE": 0.0003693606485289082,
          "RMSE": 0.019218757725953783,
          "SpearmanR": 0.9213367854299166,
          "Wasserstein": 0.4794837877372222,
          "KSstat": 0.2941352483542789,
          "KL_batchmean_rows": 0.0574786439538002
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.05747864513263557,
              "MAE": 0.011478196168946176,
              "MSE": 0.0003693606485289082,
              "RMSE": 0.019218757725953783,
              "SpearmanR": 0.9213367854299166,
              "Wasserstein": 0.4794837877372222,
              "KSstat": 0.2941352483542789,
              "KL_batchmean_rows": 0.0574786439538002
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04894324497113045,
          "MAE": 0.011733531379552778,
          "MSE": 0.0003341294357726188,
          "RMSE": 0.018279207744664943,
          "SpearmanR": 0.9116103340370392,
          "Wasserstein": 0.49282230199826205,
          "KSstat": 0.2890766787658802,
          "KL_batchmean_rows": 0.04894324392080307
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04894324497113045,
              "MAE": 0.011733531379552778,
              "MSE": 0.0003341294357726188,
              "RMSE": 0.018279207744664943,
              "SpearmanR": 0.9116103340370392,
              "Wasserstein": 0.49282230199826205,
              "KSstat": 0.2890766787658802,
              "KL_batchmean_rows": 0.04894324392080307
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s44/train.log"
}
```

## Notes / caveats

Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).

## Conclusion

moderntcn[d26-52_b1-1_k15-15_ps16_dr0] 9f seed 44: raw best val 0.05748@ep51 (run 91/350 epochs, cap_binding=False); test 0.04894@51

