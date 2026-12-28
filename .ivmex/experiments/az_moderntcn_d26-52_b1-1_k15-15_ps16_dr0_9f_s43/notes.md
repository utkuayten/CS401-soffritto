# Run az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43

- **created_at:** 2026-12-28T05:36:02+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 5a ModernTCN full-chromosome final (HPO best config)

## What was run

- model: `{"name": "ModernTCNHiCModel(enc_in=9)", "params_total": 347766, "params_trainable": 347766, "arch": "moderntcn", "arch_hparams": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch": "moderntcn", "arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 350, "patience": 40, "min_delta": 1e-05, "tag": "d26-52_b1-1_k15-15_ps16_dr0", "n_features": 9, "hic_col": null, "ema_decay": 0.0, "ema_warmup_epochs": 1.0}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch moderntcn --arch_config '{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}' --n_features 9 --seed 43 --epochs 350 --patience 40 --lr 0.0010353642180133491 --weight_decay 0.03349546261225178 --device mps --cpu_threads 1 --run_id az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 5a ModernTCN full-chromosome final (HPO best config)' --notes 'Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).' --tags opt5 moderntcn 9f`
- duration: 105.77196884155273 s
- hardware: `{"device": "mps", "cpu_threads": null, "gpu_count": 1, "peak_memory": "peak RSS 2236 MB; peak mps_driver_allocated 1247 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.35, "used_gb": 9.77, "percent": 66.6}, "epoch_sec_median": 1.1053078174591064, "steps_per_epoch": 20, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.34007 | 0.22858 | 21.16 | 1058 | 1247 | 2190 |
| 2 | 0.14571 | 0.11306 | 1.078 | 53.9 | 1247 | 2197 |
| 3 | 0.11703 | 0.10443 | 1.114 | 55.69 | 1247 | 2200 |
| 4 | 0.10049 | 0.09197 | 1.137 | 56.83 | 1247 | 2201 |
| 5 | 0.08889 | 0.07989 | 1.105 | 55.27 | 1247 | 2202 |
| 6 | 0.07752 | 0.07274 | 1.122 | 56.11 | 1247 | 2203 |
| 7 | 0.07860 | 0.07563 | 1.133 | 56.65 | 1247 | 2204 |
| 8 | 0.07467 | 0.07431 | 1.144 | 57.19 | 1247 | 2204 |
| 9 | 0.06988 | 0.07188 | 1.052 | 52.6 | 1247 | 2205 |
| 10 | 0.06625 | 0.06625 | 1.084 | 54.22 | 1247 | 2206 |
| 11 | 0.06459 | 0.07000 | 1.097 | 54.84 | 1247 | 2207 |
| 12 | 0.06059 | 0.06745 | 1.082 | 54.11 | 1247 | 2208 |
| 13 | 0.05788 | 0.06543 | 1.229 | 61.44 | 1247 | 2208 |
| 14 | 0.05792 | 0.06298 | 1.09 | 54.52 | 1247 | 2209 |
| 15 | 0.05517 | 0.06966 | 1.088 | 54.38 | 1247 | 2209 |
| 16 | 0.05340 | 0.08433 | 1.083 | 54.15 | 1247 | 2210 |
| 17 | 0.05344 | 0.06137 | 1.095 | 54.73 | 1247 | 2211 |
| 18 | 0.05074 | 0.06731 | 1.116 | 55.81 | 1247 | 2211 |
| 19 | 0.04976 | 0.05356 | 1.119 | 55.96 | 1247 | 2212 |
| 20 | 0.04864 | 0.05417 | 1.09 | 54.51 | 1247 | 2212 |
| 21 | 0.04980 | 0.06560 | 1.1 | 54.99 | 1247 | 2213 |
| 22 | 0.04766 | 0.05152 | 1.111 | 55.56 | 1247 | 2214 |
| 23 | 0.04496 | 0.05384 | 1.087 | 54.34 | 1247 | 2215 |
| 24 | 0.04471 | 0.05336 | 1.124 | 56.2 | 1247 | 2215 |
| 25 | 0.04332 | 0.05182 | 1.136 | 56.81 | 1247 | 2215 |
| 26 | 0.04250 | 0.05305 | 1.121 | 56.05 | 1247 | 2216 |
| 27 | 0.04122 | 0.05072 | 1.104 | 55.22 | 1247 | 2216 |
| 28 | 0.04006 | 0.05105 | 1.078 | 53.91 | 1247 | 2217 |
| 29 | 0.03948 | 0.04980 | 1.062 | 53.11 | 1247 | 2218 |
| 30 | 0.03851 | 0.05802 | 1.098 | 54.9 | 1247 | 2219 |
| 31 | 0.03831 | 0.05247 | 1.085 | 54.27 | 1247 | 2219 |
| 32 | 0.03757 | 0.05539 | 1.088 | 54.39 | 1247 | 2219 |
| 33 | 0.03973 | 0.05107 | 1.073 | 53.67 | 1247 | 2220 |
| 34 | 0.03908 | 0.05842 | 1.087 | 54.37 | 1247 | 2220 |
| 35 | 0.03546 | 0.05341 | 1.131 | 56.56 | 1247 | 2221 |
| 36 | 0.03523 | 0.05558 | 1.101 | 55.05 | 1247 | 2221 |
| 37 | 0.03521 | 0.05869 | 1.103 | 55.17 | 1247 | 2222 |
| 38 | 0.03378 | 0.05639 | 1.135 | 56.75 | 1247 | 2222 |
| 39 | 0.03458 | 0.05108 | 1.093 | 54.66 | 1247 | 2222 |
| 40 | 0.03482 | 0.06217 | 1.107 | 55.33 | 1247 | 2223 |
| 41 | 0.03456 | 0.06149 | 1.1 | 55 | 1247 | 2223 |
| 42 | 0.03429 | 0.05374 | 1.112 | 55.61 | 1247 | 2224 |
| 43 | 0.03327 | 0.05481 | 1.068 | 53.41 | 1247 | 2224 |
| 44 | 0.03293 | 0.06506 | 1.142 | 57.08 | 1247 | 2225 |
| 45 | 0.03189 | 0.05383 | 1.118 | 55.88 | 1247 | 2225 |
| 46 | 0.03106 | 0.05956 | 1.127 | 56.33 | 1247 | 2226 |
| 47 | 0.03088 | 0.05857 | 1.122 | 56.12 | 1247 | 2226 |
| 48 | 0.02888 | 0.05715 | 1.143 | 57.14 | 1247 | 2226 |
| 49 | 0.02855 | 0.06236 | 1.076 | 53.8 | 1247 | 2227 |
| 50 | 0.02953 | 0.05616 | 1.135 | 56.75 | 1247 | 2227 |
| 51 | 0.02882 | 0.05759 | 1.114 | 55.7 | 1247 | 2228 |
| 52 | 0.02975 | 0.06868 | 1.131 | 56.56 | 1247 | 2228 |
| 53 | 0.02713 | 0.05678 | 1.111 | 55.56 | 1247 | 2229 |
| 54 | 0.02671 | 0.05957 | 1.076 | 53.78 | 1247 | 2229 |
| 55 | 0.02687 | 0.06466 | 1.097 | 54.84 | 1247 | 2230 |
| 56 | 0.02713 | 0.06105 | 1.149 | 57.46 | 1247 | 2230 |
| 57 | 0.02610 | 0.05885 | 1.111 | 55.57 | 1247 | 2231 |
| 58 | 0.02411 | 0.06013 | 1.134 | 56.71 | 1247 | 2231 |
| 59 | 0.02488 | 0.06200 | 1.11 | 55.49 | 1247 | 2231 |
| 60 | 0.02401 | 0.06035 | 1.08 | 53.99 | 1247 | 2232 |
| 61 | 0.02372 | 0.06179 | 1.118 | 55.88 | 1247 | 2232 |
| 62 | 0.02519 | 0.06462 | 1.1 | 55 | 1247 | 2233 |
| 63 | 0.02527 | 0.06429 | 1.11 | 55.5 | 1247 | 2233 |
| 64 | 0.02461 | 0.05967 | 1.132 | 56.6 | 1247 | 2234 |
| 65 | 0.02511 | 0.06132 | 1.096 | 54.82 | 1247 | 2234 |
| 66 | 0.02416 | 0.06422 | 1.121 | 56.04 | 1247 | 2234 |
| 67 | 0.02575 | 0.06181 | 1.089 | 54.44 | 1247 | 2235 |
| 68 | 0.02319 | 0.06406 | 1.082 | 54.09 | 1247 | 2236 |
| 69 | 0.02292 | 0.07061 | 1.078 | 53.91 | 1247 | 2236 |

## Metrics

```json
{
  "best_val_kl": 0.04979802668094635,
  "best_epoch": 29,
  "final": {
    "best_epoch": 29,
    "epochs_run": 69,
    "epochs_cap": 350,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04979802668094635,
        "best_epoch": 29,
        "val": {
          "KL": 0.04979802918797512,
          "MAE": 0.011264995845072128,
          "MSE": 0.0003161960736286938,
          "RMSE": 0.017781902981084275,
          "SpearmanR": 0.9257997356141751,
          "Wasserstein": 0.4720646226525712,
          "KSstat": 0.30251346499102333,
          "KL_batchmean_rows": 0.04979802668094635
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04979802918797512,
              "MAE": 0.011264995845072128,
              "MSE": 0.0003161960736286938,
              "RMSE": 0.017781902981084275,
              "SpearmanR": 0.9257997356141751,
              "Wasserstein": 0.4720646226525712,
              "KSstat": 0.30251346499102333,
              "KL_batchmean_rows": 0.04979802668094635
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04989201680974217,
          "MAE": 0.011575538926507162,
          "MSE": 0.0003160493654715552,
          "RMSE": 0.01777777729277637,
          "SpearmanR": 0.9083401903968139,
          "Wasserstein": 0.49442516866786945,
          "KSstat": 0.29537205081669693,
          "KL_batchmean_rows": 0.049892015755176544
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04989201680974217,
              "MAE": 0.011575538926507162,
              "MSE": 0.0003160493654715552,
              "RMSE": 0.01777777729277637,
              "SpearmanR": 0.9083401903968139,
              "Wasserstein": 0.49442516866786945,
              "KSstat": 0.29537205081669693,
              "KL_batchmean_rows": 0.049892015755176544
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_9f_s43/train.log"
}
```

## Notes / caveats

Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).

## Conclusion

moderntcn[d26-52_b1-1_k15-15_ps16_dr0] 9f seed 43: raw best val 0.04980@ep29 (run 69/350 epochs, cap_binding=False); test 0.04989@29

