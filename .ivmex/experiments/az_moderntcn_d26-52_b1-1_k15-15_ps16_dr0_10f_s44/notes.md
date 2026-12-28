# Run az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44

- **created_at:** 2026-12-28T05:41:04+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 5a ModernTCN full-chromosome final (HPO best config)

## What was run

- model: `{"name": "ModernTCNHiCModel(enc_in=10)", "params_total": 389366, "params_trainable": 389366, "arch": "moderntcn", "arch_hparams": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch": "moderntcn", "arch_config": {"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}, "lr": 0.0010353642180133491, "weight_decay": 0.03349546261225178, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 8, "epochs": 350, "patience": 40, "min_delta": 1e-05, "tag": "d26-52_b1-1_k15-15_ps16_dr0", "n_features": 10, "hic_col": "HiC", "ema_decay": 0.0, "ema_warmup_epochs": 1.0}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_fullchrom_seq.py --arch moderntcn --arch_config '{"dims": [26, 52], "num_blocks": [1, 1], "large_size": [15, 15], "ffn_ratio": 4.0, "dropout": 0.0, "head_dropout": 0.1, "patch_size": 16, "small_size": 5, "use_multi_scale": true, "downsample_ratio": 2}' --n_features 10 --seed 44 --epochs 350 --patience 40 --lr 0.0010353642180133491 --weight_decay 0.03349546261225178 --device mps --cpu_threads 1 --run_id az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 5a ModernTCN full-chromosome final (HPO best config)' --notes 'Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).' --tags opt5 moderntcn 10f`
- duration: 117.57725095748901 s
- hardware: `{"device": "mps", "cpu_threads": null, "gpu_count": 1, "peak_memory": "peak RSS 2240 MB; peak mps_driver_allocated 1295 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.42, "used_gb": 7.69, "percent": 53.6}, "epoch_sec_median": 1.1994197368621826, "steps_per_epoch": 20, "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.31777 | 0.20716 | 9.375 | 468.7 | 1295 | 2187 |
| 2 | 0.14600 | 0.12191 | 1.187 | 59.33 | 1295 | 2195 |
| 3 | 0.13298 | 0.10391 | 1.217 | 60.83 | 1295 | 2197 |
| 4 | 0.11054 | 0.09545 | 1.178 | 58.91 | 1295 | 2198 |
| 5 | 0.09453 | 0.08225 | 1.216 | 60.81 | 1295 | 2199 |
| 6 | 0.08239 | 0.07454 | 1.16 | 58.01 | 1295 | 2200 |
| 7 | 0.08234 | 0.08536 | 1.187 | 59.34 | 1295 | 2201 |
| 8 | 0.07121 | 0.07156 | 1.215 | 60.73 | 1295 | 2202 |
| 9 | 0.06908 | 0.07023 | 1.167 | 58.35 | 1295 | 2202 |
| 10 | 0.06494 | 0.06565 | 1.177 | 58.85 | 1295 | 2204 |
| 11 | 0.06118 | 0.06434 | 1.174 | 58.7 | 1295 | 2205 |
| 12 | 0.06106 | 0.07938 | 1.199 | 59.97 | 1295 | 2206 |
| 13 | 0.05990 | 0.06002 | 1.3 | 65 | 1295 | 2206 |
| 14 | 0.05788 | 0.06358 | 1.245 | 62.23 | 1295 | 2206 |
| 15 | 0.05474 | 0.06693 | 1.202 | 60.09 | 1295 | 2207 |
| 16 | 0.05216 | 0.06153 | 1.31 | 65.52 | 1295 | 2208 |
| 17 | 0.05331 | 0.05454 | 1.366 | 68.28 | 1295 | 2208 |
| 18 | 0.04877 | 0.05854 | 1.361 | 68.06 | 1295 | 2208 |
| 19 | 0.04858 | 0.06016 | 1.393 | 69.67 | 1295 | 2209 |
| 20 | 0.04837 | 0.06182 | 1.392 | 69.61 | 1295 | 2209 |
| 21 | 0.04784 | 0.06187 | 1.341 | 67.05 | 1295 | 2210 |
| 22 | 0.04717 | 0.05069 | 1.359 | 67.93 | 1295 | 2211 |
| 23 | 0.04576 | 0.05753 | 1.374 | 68.71 | 1295 | 2211 |
| 24 | 0.04523 | 0.05633 | 1.352 | 67.6 | 1295 | 2212 |
| 25 | 0.04311 | 0.05215 | 1.371 | 68.53 | 1295 | 2212 |
| 26 | 0.04107 | 0.05065 | 1.366 | 68.3 | 1295 | 2212 |
| 27 | 0.04078 | 0.05148 | 1.338 | 66.9 | 1295 | 2213 |
| 28 | 0.03912 | 0.04960 | 1.293 | 64.66 | 1295 | 2214 |
| 29 | 0.04071 | 0.04940 | 1.316 | 65.82 | 1295 | 2214 |
| 30 | 0.03768 | 0.05578 | 1.351 | 67.56 | 1295 | 2214 |
| 31 | 0.03750 | 0.05016 | 1.33 | 66.52 | 1295 | 2215 |
| 32 | 0.03555 | 0.05446 | 1.374 | 68.72 | 1295 | 2216 |
| 33 | 0.03504 | 0.05788 | 1.348 | 67.39 | 1295 | 2216 |
| 34 | 0.03590 | 0.05231 | 1.401 | 70.04 | 1295 | 2216 |
| 35 | 0.03752 | 0.06000 | 1.353 | 67.64 | 1295 | 2217 |
| 36 | 0.03409 | 0.04872 | 1.391 | 69.56 | 1295 | 2217 |
| 37 | 0.03255 | 0.05068 | 1.363 | 68.17 | 1295 | 2218 |
| 38 | 0.03208 | 0.04660 | 1.354 | 67.72 | 1295 | 2218 |
| 39 | 0.03178 | 0.04823 | 1.335 | 66.74 | 1295 | 2219 |
| 40 | 0.03330 | 0.05188 | 1.392 | 69.58 | 1295 | 2219 |
| 41 | 0.03471 | 0.05703 | 1.35 | 67.51 | 1295 | 2220 |
| 42 | 0.03089 | 0.05260 | 1.369 | 68.44 | 1295 | 2221 |
| 43 | 0.02893 | 0.05068 | 1.342 | 67.11 | 1295 | 2221 |
| 44 | 0.02874 | 0.04628 | 1.351 | 67.54 | 1295 | 2222 |
| 45 | 0.02773 | 0.04974 | 1.362 | 68.1 | 1295 | 2222 |
| 46 | 0.02746 | 0.04868 | 1.329 | 66.46 | 1295 | 2223 |
| 47 | 0.02858 | 0.05705 | 1.357 | 67.84 | 1295 | 2224 |
| 48 | 0.02832 | 0.04939 | 1.254 | 62.7 | 1295 | 2224 |
| 49 | 0.02729 | 0.04854 | 1.083 | 54.17 | 1295 | 2224 |
| 50 | 0.02804 | 0.05920 | 1.114 | 55.72 | 1295 | 2225 |
| 51 | 0.03210 | 0.04922 | 1.044 | 52.2 | 1295 | 2225 |
| 52 | 0.02843 | 0.05577 | 1.291 | 64.55 | 1295 | 2226 |
| 53 | 0.02588 | 0.06277 | 1.189 | 59.43 | 1295 | 2226 |
| 54 | 0.02628 | 0.04817 | 1.061 | 53.05 | 1295 | 2227 |
| 55 | 0.02407 | 0.04658 | 1.082 | 54.11 | 1295 | 2227 |
| 56 | 0.02286 | 0.04857 | 1.088 | 54.4 | 1295 | 2227 |
| 57 | 0.02237 | 0.05320 | 1.078 | 53.92 | 1295 | 2228 |
| 58 | 0.02298 | 0.04943 | 0.9862 | 49.31 | 1295 | 2228 |
| 59 | 0.02222 | 0.05450 | 0.9781 | 48.91 | 1295 | 2229 |
| 60 | 0.02214 | 0.05428 | 0.993 | 49.65 | 1295 | 2229 |
| 61 | 0.02179 | 0.04979 | 0.999 | 49.95 | 1295 | 2229 |
| 62 | 0.02086 | 0.04991 | 1.004 | 50.18 | 1295 | 2230 |
| 63 | 0.02127 | 0.05417 | 1.115 | 55.76 | 1295 | 2230 |
| 64 | 0.02105 | 0.05334 | 1.003 | 50.17 | 1295 | 2231 |
| 65 | 0.02106 | 0.04914 | 1.004 | 50.21 | 1295 | 2232 |
| 66 | 0.02364 | 0.05189 | 0.9981 | 49.9 | 1295 | 2232 |
| 67 | 0.02260 | 0.04747 | 1.023 | 51.17 | 1295 | 2232 |
| 68 | 0.02026 | 0.05747 | 1.013 | 50.65 | 1295 | 2233 |
| 69 | 0.02147 | 0.05090 | 0.9972 | 49.86 | 1295 | 2233 |
| 70 | 0.01995 | 0.05240 | 0.9907 | 49.54 | 1295 | 2234 |
| 71 | 0.02033 | 0.04940 | 1.006 | 50.28 | 1295 | 2234 |
| 72 | 0.02367 | 0.06032 | 0.9993 | 49.97 | 1295 | 2235 |
| 73 | 0.02164 | 0.05094 | 1.007 | 50.34 | 1295 | 2235 |
| 74 | 0.02528 | 0.06850 | 1.004 | 50.22 | 1295 | 2236 |
| 75 | 0.02325 | 0.05496 | 1.009 | 50.47 | 1295 | 2236 |
| 76 | 0.02397 | 0.05311 | 1.001 | 50.07 | 1295 | 2237 |
| 77 | 0.02088 | 0.06015 | 1.005 | 50.25 | 1295 | 2237 |
| 78 | 0.02319 | 0.05442 | 0.9962 | 49.81 | 1295 | 2237 |
| 79 | 0.02070 | 0.05324 | 0.9941 | 49.71 | 1295 | 2238 |
| 80 | 0.01940 | 0.04855 | 0.9929 | 49.64 | 1295 | 2238 |
| 81 | 0.01874 | 0.05572 | 0.9929 | 49.64 | 1295 | 2239 |
| 82 | 0.01827 | 0.05156 | 0.969 | 48.45 | 1295 | 2239 |
| 83 | 0.01731 | 0.05163 | 1.002 | 50.08 | 1295 | 2240 |
| 84 | 0.02031 | 0.04866 | 1.005 | 50.25 | 1295 | 2240 |

## Metrics

```json
{
  "best_val_kl": 0.04627956822514534,
  "best_epoch": 44,
  "final": {
    "best_epoch": 44,
    "epochs_run": 84,
    "epochs_cap": 350,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04627956822514534,
        "best_epoch": 44,
        "val": {
          "KL": 0.046279568329383555,
          "MAE": 0.011082455590243736,
          "MSE": 0.0003095904979669366,
          "RMSE": 0.017595183942401303,
          "SpearmanR": 0.9275667835661235,
          "Wasserstein": 0.46613369868712673,
          "KSstat": 0.2957435667265111,
          "KL_batchmean_rows": 0.04627956822514534
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.046279568329383555,
              "MAE": 0.011082455590243736,
              "MSE": 0.0003095904979669366,
              "RMSE": 0.017595183942401303,
              "SpearmanR": 0.9275667835661235,
              "Wasserstein": 0.46613369868712673,
              "KSstat": 0.2957435667265111,
              "KL_batchmean_rows": 0.04627956822514534
            }
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04604871760676585,
          "MAE": 0.011324825953205326,
          "MSE": 0.0003185311516652137,
          "RMSE": 0.01784744103969008,
          "SpearmanR": 0.9141884296487368,
          "Wasserstein": 0.4806239463415795,
          "KSstat": 0.2910617059891107,
          "KL_batchmean_rows": 0.046048715710639954
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04604871760676585,
              "MAE": 0.011324825953205326,
              "MSE": 0.0003185311516652137,
              "RMSE": 0.01784744103969008,
              "SpearmanR": 0.9141884296487368,
              "Wasserstein": 0.4806239463415795,
              "KSstat": 0.2910617059891107,
              "KL_batchmean_rows": 0.046048715710639954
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
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_moderntcn_d26-52_b1-1_k15-15_ps16_dr0_10f_s44/train.log"
}
```

## Notes / caveats

Option 5a ModernTCN final: HPO-best config (val chr6 only HPO, 18 trials; best val 0.04894 @ep65/70).

## Conclusion

moderntcn[d26-52_b1-1_k15-15_ps16_dr0] 10f seed 44: raw best val 0.04628@ep44 (run 84/350 epochs, cap_binding=False); test 0.04605@44

