# Run az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42

- **created_at:** 2026-12-28T05:39:03+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 5a ModernTCN full-chromosome final (HPO best config)

## What was run

- model: `{"name": "ModernTCNHiCModel(enc_in=10)", "params_total": 389366, "params_trainable": 389366, "arch": "moderntcn", "arch_hparams": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "moderntcn", "arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 350, "patience": 40, "min_delta": 1e-05, "tag": "d26-52_b1-1_k15-15_ps16_dr0", "n_features": 10, "hic_col": "HiC", "ema_decay": 0.0, "ema_warmup_epochs": 1.0}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch moderntcn --arch_config '{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}' --n_features 10 --seed 42 --epochs 350 --patience 40 --lr 0.0010353642180133491 --weight_decay 0.03349546261225178 --device mps --cpu_threads 1 --run_id az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 5a ModernTCN full-chromosome final (HPO best config)' --notes 'Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).' --tags opt5 moderntcn 10f`
- duration: 130.44354510307312 s
- hardware: `{"device": "mps", "cpu_threads": null, "gpu_count": 1, "peak_memory": "peak RSS 2232 MB; peak mps_driver_allocated 1177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.38, "used_gb": 9.67, "percent": 66.4}, "epoch_sec_median": 1.237273931503296, "steps_per_epoch": 20, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.32764 | 0.22267 | 8.843 | 442.2 | 1177 | 2184 |
| 2 | 0.14382 | 0.10843 | 1.242 | 62.1 | 1177 | 2191 |
| 3 | 0.11300 | 0.09260 | 1.216 | 60.82 | 1177 | 2193 |
| 4 | 0.10433 | 0.09899 | 1.201 | 60.04 | 1177 | 2194 |
| 5 | 0.08578 | 0.08600 | 1.246 | 62.3 | 1177 | 2196 |
| 6 | 0.08342 | 0.07322 | 1.272 | 63.59 | 1177 | 2196 |
| 7 | 0.08403 | 0.09458 | 1.215 | 60.76 | 1177 | 2197 |
| 8 | 0.07847 | 0.06906 | 1.244 | 62.19 | 1177 | 2198 |
| 9 | 0.06507 | 0.06908 | 1.22 | 60.99 | 1177 | 2198 |
| 10 | 0.06812 | 0.06663 | 1.214 | 60.72 | 1177 | 2199 |
| 11 | 0.06505 | 0.06171 | 1.25 | 62.5 | 1177 | 2200 |
| 12 | 0.05999 | 0.07639 | 1.224 | 61.19 | 1177 | 2200 |
| 13 | 0.05700 | 0.06073 | 1.191 | 59.53 | 1177 | 2201 |
| 14 | 0.05733 | 0.05661 | 1.266 | 63.32 | 1177 | 2201 |
| 15 | 0.05539 | 0.05625 | 1.233 | 61.66 | 1177 | 2202 |
| 16 | 0.05217 | 0.05607 | 1.271 | 63.57 | 1177 | 2203 |
| 17 | 0.05088 | 0.06025 | 1.241 | 62.06 | 1177 | 2203 |
| 18 | 0.05118 | 0.05419 | 1.243 | 62.15 | 1177 | 2204 |
| 19 | 0.04948 | 0.05511 | 1.214 | 60.72 | 1177 | 2204 |
| 20 | 0.04846 | 0.05909 | 1.217 | 60.83 | 1177 | 2205 |
| 21 | 0.04839 | 0.06486 | 1.248 | 62.42 | 1177 | 2206 |
| 22 | 0.04744 | 0.06584 | 1.257 | 62.83 | 1177 | 2206 |
| 23 | 0.04428 | 0.05249 | 1.234 | 61.69 | 1177 | 2207 |
| 24 | 0.04290 | 0.05406 | 1.184 | 59.2 | 1177 | 2208 |
| 25 | 0.04187 | 0.05214 | 1.283 | 64.13 | 1177 | 2208 |
| 26 | 0.03967 | 0.05387 | 1.196 | 59.82 | 1177 | 2209 |
| 27 | 0.03918 | 0.05650 | 1.257 | 62.83 | 1177 | 2210 |
| 28 | 0.04159 | 0.05589 | 1.237 | 61.86 | 1177 | 2210 |
| 29 | 0.03963 | 0.05572 | 1.231 | 61.55 | 1177 | 2211 |
| 30 | 0.03818 | 0.05208 | 1.212 | 60.61 | 1177 | 2211 |
| 31 | 0.03659 | 0.05186 | 1.243 | 62.14 | 1177 | 2211 |
| 32 | 0.03647 | 0.05256 | 1.244 | 62.2 | 1177 | 2212 |
| 33 | 0.03780 | 0.05307 | 1.245 | 62.24 | 1177 | 2213 |
| 34 | 0.03489 | 0.05374 | 1.254 | 62.71 | 1177 | 2213 |
| 35 | 0.03487 | 0.05245 | 1.226 | 61.3 | 1177 | 2214 |
| 36 | 0.03265 | 0.05350 | 1.236 | 61.78 | 1177 | 2214 |
| 37 | 0.03287 | 0.05446 | 1.26 | 63.01 | 1177 | 2215 |
| 38 | 0.03254 | 0.05934 | 1.257 | 62.87 | 1177 | 2215 |
| 39 | 0.03201 | 0.05159 | 1.225 | 61.26 | 1177 | 2215 |
| 40 | 0.03145 | 0.05241 | 1.244 | 62.19 | 1177 | 2216 |
| 41 | 0.02934 | 0.05098 | 1.228 | 61.41 | 1177 | 2216 |
| 42 | 0.02941 | 0.05033 | 1.292 | 64.62 | 1177 | 2217 |
| 43 | 0.02831 | 0.04997 | 1.254 | 62.68 | 1177 | 2217 |
| 44 | 0.02948 | 0.05184 | 1.231 | 61.53 | 1177 | 2218 |
| 45 | 0.02808 | 0.05171 | 1.231 | 61.55 | 1177 | 2218 |
| 46 | 0.02763 | 0.05334 | 1.195 | 59.77 | 1177 | 2219 |
| 47 | 0.02755 | 0.05122 | 1.213 | 60.64 | 1177 | 2219 |
| 48 | 0.02758 | 0.05388 | 1.328 | 66.42 | 1177 | 2220 |
| 49 | 0.02633 | 0.05608 | 1.225 | 61.25 | 1177 | 2221 |
| 50 | 0.02517 | 0.04894 | 1.257 | 62.85 | 1177 | 2221 |
| 51 | 0.02625 | 0.05483 | 1.348 | 67.41 | 1177 | 2222 |
| 52 | 0.02886 | 0.05925 | 1.458 | 72.92 | 1177 | 2222 |
| 53 | 0.02915 | 0.05028 | 1.397 | 69.83 | 1177 | 2222 |
| 54 | 0.02874 | 0.05330 | 1.442 | 72.1 | 1177 | 2223 |
| 55 | 0.02629 | 0.05028 | 1.335 | 66.75 | 1177 | 2223 |
| 56 | 0.02533 | 0.05649 | 1.069 | 53.43 | 1177 | 2224 |
| 57 | 0.02372 | 0.05027 | 1.065 | 53.25 | 1177 | 2224 |
| 58 | 0.02430 | 0.05725 | 1.094 | 54.71 | 1177 | 2225 |
| 59 | 0.02400 | 0.05240 | 1.11 | 55.49 | 1177 | 2225 |
| 60 | 0.02467 | 0.05684 | 1.082 | 54.12 | 1177 | 2226 |
| 61 | 0.02284 | 0.05249 | 1.08 | 54.01 | 1177 | 2226 |
| 62 | 0.02224 | 0.05007 | 1.068 | 53.4 | 1177 | 2226 |
| 63 | 0.02152 | 0.05135 | 1.133 | 56.65 | 1177 | 2227 |
| 64 | 0.02064 | 0.05602 | 1.169 | 58.46 | 1177 | 2227 |
| 65 | 0.02041 | 0.05361 | 1.098 | 54.91 | 1177 | 2228 |
| 66 | 0.02019 | 0.05446 | 1.095 | 54.77 | 1177 | 2228 |
| 67 | 0.01979 | 0.05023 | 1.05 | 52.48 | 1177 | 2228 |
| 68 | 0.02020 | 0.05648 | 1.147 | 57.33 | 1177 | 2229 |
| 69 | 0.02226 | 0.05378 | 1.102 | 55.12 | 1177 | 2229 |
| 70 | 0.02255 | 0.05493 | 1.116 | 55.82 | 1177 | 2230 |
| 71 | 0.02079 | 0.05223 | 1.12 | 56 | 1177 | 2230 |
| 72 | 0.02057 | 0.05990 | 1.226 | 61.29 | 1177 | 2231 |
| 73 | 0.02241 | 0.05967 | 1.14 | 57 | 1177 | 2231 |
| 74 | 0.02449 | 0.05898 | 1.141 | 57.04 | 1177 | 2232 |
| 75 | 0.02234 | 0.05397 | 1.107 | 55.36 | 1177 | 2232 |
| 76 | 0.01933 | 0.05521 | 1.177 | 58.85 | 1177 | 2107 |
| 77 | 0.01919 | 0.05277 | 1.413 | 70.65 | 1177 | 2096 |
| 78 | 0.01848 | 0.05134 | 1.362 | 68.08 | 1177 | 2087 |
| 79 | 0.01861 | 0.05502 | 1.429 | 71.47 | 1177 | 2087 |
| 80 | 0.01822 | 0.05076 | 1.366 | 68.3 | 1177 | 2086 |
| 81 | 0.01769 | 0.05209 | 1.38 | 68.98 | 1177 | 2086 |
| 82 | 0.01748 | 0.05252 | 1.376 | 68.82 | 1177 | 2084 |
| 83 | 0.01668 | 0.05522 | 1.378 | 68.91 | 1177 | 2084 |
| 84 | 0.01566 | 0.05494 | 1.387 | 69.34 | 1177 | 2085 |
| 85 | 0.01585 | 0.05904 | 1.332 | 66.58 | 1177 | 2085 |
| 86 | 0.01685 | 0.05645 | 1.403 | 70.17 | 1177 | 2086 |
| 87 | 0.01588 | 0.05425 | 1.389 | 69.43 | 1177 | 2086 |
| 88 | 0.01800 | 0.05930 | 1.378 | 68.91 | 1177 | 2086 |
| 89 | 0.01862 | 0.05722 | 1.415 | 70.73 | 1177 | 2087 |
| 90 | 0.01637 | 0.05299 | 1.36 | 67.98 | 1177 | 2087 |

## Metrics

```json
{
  "best_val_kl": 0.048942409455776215,
  "best_epoch": 50,
  "final": {
    "best_epoch": 50,
    "epochs_run": 90,
    "epochs_cap": 350,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.048942409455776215,
        "best_epoch": 50,
        "val": {
          "KL": 0.048942410057327024,
          "MAE": 0.011261672218779007,
          "MSE": 0.0003356827145574821,
          "RMSE": 0.018321646065719153,
          "SpearmanR": 0.9243685522280418,
          "Wasserstein": 0.4730121036248282,
          "KSstat": 0.2928074506283663,
          "KL_batchmean_rows": 0.048942409455776215
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.048942410057327024,
              "MAE": 0.011261672218779007,
              "MSE": 0.0003356827145574821,
              "RMSE": 0.018321646065719153,
              "SpearmanR": 0.9243685522280418,
              "Wasserstein": 0.4730121036248282,
              "KSstat": 0.2928074506283663,
              "KL_batchmean_rows": 0.048942409455776215
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04760325187477495,
          "MAE": 0.011500757516170176,
          "MSE": 0.0003348097221592074,
          "RMSE": 0.018297806484909807,
          "SpearmanR": 0.9108413000518953,
          "Wasserstein": 0.4879665272042296,
          "KSstat": 0.2878005898366606,
          "KL_batchmean_rows": 0.04760324954986572
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04760325187477495,
              "MAE": 0.011500757516170176,
              "MSE": 0.0003348097221592074,
              "RMSE": 0.018297806484909807,
              "SpearmanR": 0.9108413000518953,
              "Wasserstein": 0.4879665272042296,
              "KSstat": 0.2878005898366606,
              "KL_batchmean_rows": 0.04760324954986572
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s42/train.log"
}
```

## Notes / caveats

Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).

## Conclusion

moderntcn[d26-52_b1-1_k15-15_ps16_dr0] 10f seed 42: raw best val 0.04894@ep50 (run 90/350 epochs, cap_binding=False); test 0.04760@50

