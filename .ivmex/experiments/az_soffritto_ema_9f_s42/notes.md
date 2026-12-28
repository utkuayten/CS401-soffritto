# Run az_soffritto_ema_9f_s42

- **created_at:** 2026-12-27T16:34:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 42)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_soffritto_ema_9f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_9f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 42)", "notes": "EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_9f_s42 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 42)' --notes 'EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.'`
- duration: 1633.476578950882 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1794 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.43, "used_gb": 6.87, "percent": 66.1}, "epoch_sec_median": 33.31442213058472, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09480 | 0.06902 | 33.38 | 22.49 | 171.3 | 752.7 |
| 2 | 0.05367 | 0.07539 | 30.94 | 20.85 | 171.3 | 781.8 |
| 3 | 0.04937 | 0.05938 | 32.03 | 21.58 | 171.3 | 807.3 |
| 4 | 0.04537 | 0.05103 | 31.74 | 21.39 | 171.3 | 839 |
| 5 | 0.04180 | 0.04389 | 32.21 | 21.71 | 171.3 | 862.4 |
| 6 | 0.03961 | 0.05195 | 31.87 | 21.48 | 171.3 | 889.3 |
| 7 | 0.03872 | 0.05185 | 33.2 | 22.37 | 171.3 | 912.2 |
| 8 | 0.03669 | 0.04930 | 33.38 | 22.49 | 171.3 | 937.9 |
| 9 | 0.03575 | 0.04851 | 32.27 | 21.74 | 171.3 | 963.2 |
| 10 | 0.03463 | 0.04212 | 32.94 | 22.19 | 171.3 | 984.8 |
| 11 | 0.03346 | 0.04840 | 32.72 | 22.05 | 171.3 | 1007 |
| 12 | 0.03173 | 0.04643 | 33.23 | 22.39 | 171.3 | 1029 |
| 13 | 0.03111 | 0.04382 | 33.38 | 22.49 | 171.3 | 1051 |
| 14 | 0.02924 | 0.04879 | 32.74 | 22.06 | 171.3 | 1074 |
| 15 | 0.02901 | 0.04248 | 32.35 | 21.8 | 171.3 | 1100 |
| 16 | 0.02788 | 0.04956 | 33.17 | 22.35 | 171.3 | 1122 |
| 17 | 0.02649 | 0.03821 | 33.05 | 22.27 | 171.3 | 1144 |
| 18 | 0.02581 | 0.04133 | 33.09 | 22.3 | 171.3 | 1166 |
| 19 | 0.02431 | 0.04349 | 33.31 | 22.44 | 171.3 | 1190 |
| 20 | 0.02399 | 0.04593 | 33.03 | 22.26 | 171.3 | 1213 |
| 21 | 0.02274 | 0.05470 | 33.8 | 22.78 | 171.3 | 1236 |
| 22 | 0.02150 | 0.05241 | 33.47 | 22.55 | 171.3 | 1258 |
| 23 | 0.02043 | 0.04557 | 33.57 | 22.62 | 171.3 | 1281 |
| 24 | 0.01943 | 0.04104 | 33.48 | 22.56 | 171.3 | 1302 |
| 25 | 0.01882 | 0.04537 | 33.11 | 22.31 | 171.3 | 1325 |
| 26 | 0.01854 | 0.04357 | 33.4 | 22.51 | 171.3 | 1349 |
| 27 | 0.01679 | 0.05098 | 33.52 | 22.59 | 171.3 | 1370 |
| 28 | 0.01655 | 0.04509 | 32.62 | 21.98 | 171.3 | 1392 |
| 29 | 0.01606 | 0.05073 | 33.12 | 22.32 | 171.3 | 1415 |
| 30 | 0.01585 | 0.04421 | 33.82 | 22.79 | 171.3 | 1438 |
| 31 | 0.01483 | 0.04550 | 33.86 | 22.82 | 171.3 | 1461 |
| 32 | 0.01430 | 0.04587 | 33.31 | 22.45 | 171.3 | 1486 |
| 33 | 0.01480 | 0.04402 | 33.89 | 22.84 | 171.3 | 1509 |
| 34 | 0.01362 | 0.04674 | 33.98 | 22.9 | 171.3 | 1532 |
| 35 | 0.01371 | 0.04917 | 33.33 | 22.46 | 171.3 | 1551 |
| 36 | 0.01340 | 0.04301 | 33.56 | 22.61 | 171.3 | 1574 |
| 37 | 0.01296 | 0.04559 | 33.37 | 22.49 | 171.3 | 1598 |
| 38 | 0.01327 | 0.04458 | 33.46 | 22.55 | 171.3 | 1619 |
| 39 | 0.01199 | 0.04478 | 33.22 | 22.39 | 171.3 | 1642 |
| 40 | 0.01203 | 0.04570 | 33.14 | 22.33 | 171.3 | 1666 |
| 41 | 0.01194 | 0.04249 | 33.87 | 22.82 | 171.3 | 1687 |
| 42 | 0.01127 | 0.04634 | 33.43 | 22.53 | 171.3 | 1711 |
| 43 | 0.01145 | 0.04377 | 33.58 | 22.63 | 171.3 | 1733 |
| 44 | 0.01150 | 0.04214 | 33.48 | 22.56 | 171.3 | 1758 |
| 45 | 0.01089 | 0.04272 | 32.67 | 22.02 | 171.3 | 1780 |
| 46 | 0.01060 | 0.04303 | 35.14 | 23.68 | 171.3 | 1672 |
| 47 | 0.01040 | 0.04308 | 34.35 | 23.15 | 171.3 | 1136 |

## Metrics

```json
{
  "final": {
    "best_epoch": 17,
    "epochs_run": 47,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.038209229707717896,
        "best_epoch": 17,
        "val": {
          "KL": 0.038209233974986795,
          "MAE": 0.009890786639974376,
          "MSE": 0.00024311643029641155,
          "RMSE": 0.015592191324390922,
          "SpearmanR": 0.939266411789978,
          "Wasserstein": 0.4249586494257337,
          "KSstat": 0.2865611909036505,
          "KL_batchmean_rows": 0.038209229707717896
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038209233974986795,
              "MAE": 0.009890786639974376,
              "MSE": 0.00024311643029641155,
              "RMSE": 0.015592191324390922,
              "SpearmanR": 0.939266411789978,
              "Wasserstein": 0.4249586494257337,
              "KSstat": 0.2865611909036505,
              "KL_batchmean_rows": 0.038209229707717896
            },
            "window_matched_kl": 0.03809480369091034
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04229726656184243,
          "MAE": 0.00996795715083836,
          "MSE": 0.000271598257562457,
          "RMSE": 0.016480238395194927,
          "SpearmanR": 0.9290278530625076,
          "Wasserstein": 0.4414280540715002,
          "KSstat": 0.27900975499092556,
          "KL_batchmean_rows": 0.04229726642370224
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04229726656184243,
              "MAE": 0.00996795715083836,
              "MSE": 0.000271598257562457,
              "RMSE": 0.016480238395194927,
              "SpearmanR": 0.9290278530625076,
              "Wasserstein": 0.4414280540715002,
              "KSstat": 0.27900975499092556,
              "KL_batchmean_rows": 0.04229726642370224
            },
            "window_matched_kl": 0.04237939044833183
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03682386502623558,
        "best_epoch": 23,
        "val": {
          "KL": 0.03682386597958007,
          "MAE": 0.009658135702212649,
          "MSE": 0.0002357036311198497,
          "RMSE": 0.015352642480037424,
          "SpearmanR": 0.9415670646942362,
          "Wasserstein": 0.41942277484469687,
          "KSstat": 0.28762716935966487,
          "KL_batchmean_rows": 0.03682386502623558
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03682386597958007,
              "MAE": 0.009658135702212649,
              "MSE": 0.0002357036311198497,
              "RMSE": 0.015352642480037424,
              "SpearmanR": 0.9415670646942362,
              "Wasserstein": 0.41942277484469687,
              "KSstat": 0.28762716935966487,
              "KL_batchmean_rows": 0.03682386502623558
            },
            "window_matched_kl": 0.036777008324861526
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03589967944069986,
          "MAE": 0.009331467708779774,
          "MSE": 0.00022192105637845885,
          "RMSE": 0.014897015015715694,
          "SpearmanR": 0.9345065102012722,
          "Wasserstein": 0.4142430193184765,
          "KSstat": 0.2782441016333938,
          "KL_batchmean_rows": 0.035899680107831955
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03589967944069986,
              "MAE": 0.009331467708779774,
              "MSE": 0.00022192105637845885,
              "RMSE": 0.014897015015715694,
              "SpearmanR": 0.9345065102012722,
              "Wasserstein": 0.4142430193184765,
              "KSstat": 0.2782441016333938,
              "KL_batchmean_rows": 0.035899680107831955
            },
            "window_matched_kl": 0.03579779714345932
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.037586603313684464,
        "best_epoch": 19,
        "val": {
          "KL": 0.037586601047952375,
          "MAE": 0.0097980054216534,
          "MSE": 0.0002397776136300701,
          "RMSE": 0.015484754232149444,
          "SpearmanR": 0.9416461401523125,
          "Wasserstein": 0.4235845897852323,
          "KSstat": 0.28730924596050267,
          "KL_batchmean_rows": 0.037586603313684464
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.037586601047952375,
              "MAE": 0.0097980054216534,
              "MSE": 0.0002397776136300701,
              "RMSE": 0.015484754232149444,
              "SpearmanR": 0.9416461401523125,
              "Wasserstein": 0.4235845897852323,
              "KSstat": 0.28730924596050267,
              "KL_batchmean_rows": 0.037586603313684464
            },
            "window_matched_kl": 0.0375223308801651
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.0386341051635864,
          "MAE": 0.009613201545191309,
          "MSE": 0.00024084579984436243,
          "RMSE": 0.01551920744897633,
          "SpearmanR": 0.9325189774121935,
          "Wasserstein": 0.42836184867173654,
          "KSstat": 0.2790948275862069,
          "KL_batchmean_rows": 0.038634102791547775
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.0386341051635864,
              "MAE": 0.009613201545191309,
              "MSE": 0.00024084579984436243,
              "RMSE": 0.01551920744897633,
              "SpearmanR": 0.9325189774121935,
              "Wasserstein": 0.42836184867173654,
              "KSstat": 0.2790948275862069,
              "KL_batchmean_rows": 0.038634102791547775
            },
            "window_matched_kl": 0.03853736072778702
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0947956386260948,
      "val_kl": 0.06901534646749496,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "epoch_sec": 33.38011693954468,
      "ms_per_step": 22.493340255757868,
      "steps": 1484,
      "ema0.9999_val_kl": 0.061965763568878174,
      "ema0.9999_mix50_val_kl": 0.06403851509094238,
      "mem_rss_mb": 752.7,
      "mem_peak_rss_mb": 752.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05367281291882581,
      "val_kl": 0.07539303600788116,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "epoch_sec": 30.94401788711548,
      "ms_per_step": 20.85176407487566,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05763798952102661,
      "ema0.9999_mix50_val_kl": 0.057822611182928085,
      "mem_rss_mb": 781.8,
      "mem_peak_rss_mb": 781.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04936774469842472,
      "val_kl": 0.059383902698755264,
      "best_val_kl": 0.059383902698755264,
      "best_epoch": 3,
      "epoch_sec": 32.02572703361511,
      "ms_per_step": 21.580678594080265,
      "steps": 1484,
      "ema0.9999_val_kl": 0.053553566336631775,
      "ema0.9999_mix50_val_kl": 0.050899822264909744,
      "mem_rss_mb": 807.3,
      "mem_peak_rss_mb": 807.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04536828499508729,
      "val_kl": 0.05102747306227684,
      "best_val_kl": 0.05102747306227684,
      "best_epoch": 4,
      "epoch_sec": 31.74448013305664,
      "ms_per_step": 21.391159119310405,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05026610195636749,
      "ema0.9999_mix50_val_kl": 0.046824339777231216,
      "mem_rss_mb": 839.0,
      "mem_peak_rss_mb": 839.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.041796703662648045,
      "val_kl": 0.0438910610973835,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "epoch_sec": 32.2138090133667,
      "ms_per_step": 21.707418472619068,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0476960614323616,
      "ema0.9999_mix50_val_kl": 0.041982252150774,
      "swa5_val_kl": 0.04816262796521187,
      "mem_rss_mb": 862.4,
      "mem_peak_rss_mb": 862.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.03960926109980687,
      "val_kl": 0.051947254687547684,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "epoch_sec": 31.873694896697998,
      "ms_per_step": 21.478231062464957,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04573992267251015,
      "ema0.9999_mix50_val_kl": 0.0452081561088562,
      "swa5_val_kl": 0.04583600163459778,
      "mem_rss_mb": 889.3,
      "mem_peak_rss_mb": 889.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03872046108741758,
      "val_kl": 0.05185035243630409,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "epoch_sec": 33.203712940216064,
      "ms_per_step": 22.374469636264195,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0442751981317997,
      "ema0.9999_mix50_val_kl": 0.04478026181459427,
      "swa5_val_kl": 0.04429035261273384,
      "mem_rss_mb": 912.2,
      "mem_peak_rss_mb": 912.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.0366929347504311,
      "val_kl": 0.04929912090301514,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "epoch_sec": 33.38114905357361,
      "ms_per_step": 22.49403575038653,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042973972856998444,
      "ema0.9999_mix50_val_kl": 0.0429108664393425,
      "swa5_val_kl": 0.04326816275715828,
      "mem_rss_mb": 937.9,
      "mem_peak_rss_mb": 937.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.035751781937885585,
      "val_kl": 0.04850584268569946,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "epoch_sec": 32.268089056015015,
      "ms_per_step": 21.743995320764835,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04195444658398628,
      "ema0.9999_mix50_val_kl": 0.042404841631650925,
      "swa5_val_kl": 0.042428456246852875,
      "mem_rss_mb": 963.2,
      "mem_peak_rss_mb": 963.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03462547720859399,
      "val_kl": 0.042116936296224594,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 32.936660051345825,
      "ms_per_step": 22.194514859397458,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04106802120804787,
      "ema0.9999_mix50_val_kl": 0.03930411860346794,
      "swa5_val_kl": 0.04177530109882355,
      "mem_rss_mb": 984.8,
      "mem_peak_rss_mb": 984.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03346281085705085,
      "val_kl": 0.0484020859003067,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 32.7197470664978,
      "ms_per_step": 22.04834707985027,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0403033122420311,
      "ema0.9999_mix50_val_kl": 0.040453583002090454,
      "swa5_val_kl": 0.04105779528617859,
      "mem_rss_mb": 1006.8,
      "mem_peak_rss_mb": 1006.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.0317276421939139,
      "val_kl": 0.04642510041594505,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 33.23149013519287,
      "ms_per_step": 22.393187422636707,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03967418149113655,
      "ema0.9999_mix50_val_kl": 0.04048282653093338,
      "swa5_val_kl": 0.040611181408166885,
      "mem_rss_mb": 1029.2,
      "mem_peak_rss_mb": 1029.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03111120064543156,
      "val_kl": 0.043822698295116425,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 33.3775908946991,
      "ms_per_step": 22.491638069204242,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03912150487303734,
      "ema0.9999_mix50_val_kl": 0.03931630030274391,
      "swa5_val_kl": 0.04041900858283043,
      "mem_rss_mb": 1051.3,
      "mem_peak_rss_mb": 1051.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029236594183164336,
      "val_kl": 0.04879074916243553,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 32.73549270629883,
      "ms_per_step": 22.05895734925797,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0387241430580616,
      "ema0.9999_mix50_val_kl": 0.04116825759410858,
      "swa5_val_kl": 0.04100353643298149,
      "mem_rss_mb": 1074.2,
      "mem_peak_rss_mb": 1074.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.029006580630489543,
      "val_kl": 0.042478032410144806,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 32.35468316078186,
      "ms_per_step": 21.802347143384004,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038333360105752945,
      "ema0.9999_mix50_val_kl": 0.038336776196956635,
      "swa5_val_kl": 0.04187127575278282,
      "mem_rss_mb": 1099.9,
      "mem_peak_rss_mb": 1099.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02788244941893131,
      "val_kl": 0.049564581364393234,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "epoch_sec": 33.17203998565674,
      "ms_per_step": 22.35312667497085,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037929993122816086,
      "ema0.9999_mix50_val_kl": 0.040690094232559204,
      "swa5_val_kl": 0.04172487184405327,
      "mem_rss_mb": 1121.9,
      "mem_peak_rss_mb": 1121.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.026491521567190344,
      "val_kl": 0.038209229707717896,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.045450925827026,
      "ms_per_step": 22.26782407400743,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03770558536052704,
      "ema0.9999_mix50_val_kl": 0.036079272627830505,
      "swa5_val_kl": 0.039830077439546585,
      "mem_rss_mb": 1144.1,
      "mem_peak_rss_mb": 1144.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025812466981699707,
      "val_kl": 0.041326627135276794,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.09114623069763,
      "ms_per_step": 22.298616058421583,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03739584982395172,
      "ema0.9999_mix50_val_kl": 0.03668542951345444,
      "swa5_val_kl": 0.03856703266501427,
      "mem_rss_mb": 1165.8,
      "mem_peak_rss_mb": 1165.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.0243083707331749,
      "val_kl": 0.04349027946591377,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.30535292625427,
      "ms_per_step": 22.442960192893715,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03712000325322151,
      "ema0.9999_mix50_val_kl": 0.038337770849466324,
      "swa5_val_kl": 0.037586603313684464,
      "mem_rss_mb": 1189.5,
      "mem_peak_rss_mb": 1189.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023993972744313054,
      "val_kl": 0.045932888984680176,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.03038430213928,
      "ms_per_step": 22.257671362627548,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036946628242731094,
      "ema0.9999_mix50_val_kl": 0.03918278217315674,
      "swa5_val_kl": 0.03805214911699295,
      "mem_rss_mb": 1213.0,
      "mem_peak_rss_mb": 1213.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022740681546167776,
      "val_kl": 0.05469685420393944,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.80257511138916,
      "ms_per_step": 22.778015573712374,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03684621676802635,
      "ema0.9999_mix50_val_kl": 0.04178093373775482,
      "swa5_val_kl": 0.03845841437578201,
      "mem_rss_mb": 1236.2,
      "mem_peak_rss_mb": 1236.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021497161649752895,
      "val_kl": 0.05240669846534729,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.470479011535645,
      "ms_per_step": 22.554231139848817,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036858633160591125,
      "ema0.9999_mix50_val_kl": 0.03967195749282837,
      "swa5_val_kl": 0.038951802998781204,
      "mem_rss_mb": 1258.1,
      "mem_peak_rss_mb": 1258.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020432171074365155,
      "val_kl": 0.0455700047314167,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.56875395774841,
      "ms_per_step": 22.620454149426156,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03682386502623558,
      "ema0.9999_mix50_val_kl": 0.03844515234231949,
      "swa5_val_kl": 0.0401274636387825,
      "mem_rss_mb": 1281.2,
      "mem_peak_rss_mb": 1281.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.01942500718643844,
      "val_kl": 0.04103590175509453,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.4846568107605,
      "ms_per_step": 22.563784912911387,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03685278818011284,
      "ema0.9999_mix50_val_kl": 0.0373200997710228,
      "swa5_val_kl": 0.04020804166793823,
      "mem_rss_mb": 1302.5,
      "mem_peak_rss_mb": 1302.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018824993817392947,
      "val_kl": 0.045368291437625885,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.10598874092102,
      "ms_per_step": 22.30861774994678,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03688320890069008,
      "ema0.9999_mix50_val_kl": 0.03879677876830101,
      "swa5_val_kl": 0.04020807892084122,
      "mem_rss_mb": 1324.7,
      "mem_peak_rss_mb": 1324.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.0185430553104686,
      "val_kl": 0.04357435181736946,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.404176235198975,
      "ms_per_step": 22.509552719136774,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03697999566793442,
      "ema0.9999_mix50_val_kl": 0.038811396807432175,
      "swa5_val_kl": 0.03955274447798729,
      "mem_rss_mb": 1348.6,
      "mem_peak_rss_mb": 1348.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01679024123654756,
      "val_kl": 0.05097757652401924,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.52456498146057,
      "ms_per_step": 22.5906772112268,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03725696727633476,
      "ema0.9999_mix50_val_kl": 0.041657350957393646,
      "swa5_val_kl": 0.04096531122922897,
      "mem_rss_mb": 1369.5,
      "mem_peak_rss_mb": 1369.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016549293831571256,
      "val_kl": 0.045088399201631546,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 32.62059760093689,
      "ms_per_step": 21.981534771520813,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03760654479265213,
      "ema0.9999_mix50_val_kl": 0.040123350918293,
      "swa5_val_kl": 0.04121815413236618,
      "mem_rss_mb": 1391.7,
      "mem_peak_rss_mb": 1391.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01606257807512003,
      "val_kl": 0.05073089525103569,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.124815940856934,
      "ms_per_step": 22.321304542356426,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037972405552864075,
      "ema0.9999_mix50_val_kl": 0.0420532152056694,
      "swa5_val_kl": 0.042598411440849304,
      "mem_rss_mb": 1414.8,
      "mem_peak_rss_mb": 1414.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015848843884060666,
      "val_kl": 0.044213853776454926,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.819316148757935,
      "ms_per_step": 22.78929659619807,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03824472427368164,
      "ema0.9999_mix50_val_kl": 0.03904828056693077,
      "swa5_val_kl": 0.04189641773700714,
      "mem_rss_mb": 1438.2,
      "mem_peak_rss_mb": 1438.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.014827439839707572,
      "val_kl": 0.04550055041909218,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.86333680152893,
      "ms_per_step": 22.818960108846987,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038424503058195114,
      "ema0.9999_mix50_val_kl": 0.040139444172382355,
      "swa5_val_kl": 0.04210762679576874,
      "mem_rss_mb": 1460.6,
      "mem_peak_rss_mb": 1460.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014303356004205325,
      "val_kl": 0.04586741700768471,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.31442213058472,
      "ms_per_step": 22.44907151656652,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038598764687776566,
      "ema0.9999_mix50_val_kl": 0.03994210809469223,
      "swa5_val_kl": 0.04117148742079735,
      "mem_rss_mb": 1485.8,
      "mem_peak_rss_mb": 1485.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014802822610807113,
      "val_kl": 0.04401637241244316,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.89383387565613,
      "ms_per_step": 22.839510697881487,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038812797516584396,
      "ema0.9999_mix50_val_kl": 0.0401744544506073,
      "swa5_val_kl": 0.04114942625164986,
      "mem_rss_mb": 1509.0,
      "mem_peak_rss_mb": 1509.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013616308898874737,
      "val_kl": 0.046744685620069504,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.983190059661865,
      "ms_per_step": 22.89972375987996,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038933005183935165,
      "ema0.9999_mix50_val_kl": 0.04082576185464859,
      "swa5_val_kl": 0.04069650545716286,
      "mem_rss_mb": 1531.8,
      "mem_peak_rss_mb": 1531.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013706044943471593,
      "val_kl": 0.049169063568115234,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.32661581039429,
      "ms_per_step": 22.45728828193685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03894805908203125,
      "ema0.9999_mix50_val_kl": 0.0424417182803154,
      "swa5_val_kl": 0.04131799191236496,
      "mem_rss_mb": 1551.4,
      "mem_peak_rss_mb": 1551.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013397133143529638,
      "val_kl": 0.04301465302705765,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.558637857437134,
      "ms_per_step": 22.613637370240657,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03905230015516281,
      "ema0.9999_mix50_val_kl": 0.03993428125977516,
      "swa5_val_kl": 0.041140973567962646,
      "mem_rss_mb": 1574.1,
      "mem_peak_rss_mb": 1574.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012955785470383448,
      "val_kl": 0.04558949172496796,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.369885206222534,
      "ms_per_step": 22.48644555675373,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039138685911893845,
      "ema0.9999_mix50_val_kl": 0.040471360087394714,
      "swa5_val_kl": 0.04126249998807907,
      "mem_rss_mb": 1598.0,
      "mem_peak_rss_mb": 1598.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013265286833330683,
      "val_kl": 0.04458412528038025,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.46376895904541,
      "ms_per_step": 22.549709541135723,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039297763258218765,
      "ema0.9999_mix50_val_kl": 0.04063064977526665,
      "swa5_val_kl": 0.041428398340940475,
      "mem_rss_mb": 1619.1,
      "mem_peak_rss_mb": 1619.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.011990511602813265,
      "val_kl": 0.044782985001802444,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.22387623786926,
      "ms_per_step": 22.388056764062846,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03947547450661659,
      "ema0.9999_mix50_val_kl": 0.041064176708459854,
      "swa5_val_kl": 0.04154878854751587,
      "mem_rss_mb": 1642.4,
      "mem_peak_rss_mb": 1642.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01203103877790501,
      "val_kl": 0.045699458569288254,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.14411973953247,
      "ms_per_step": 22.33431249294641,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039727721363306046,
      "ema0.9999_mix50_val_kl": 0.04161106422543526,
      "swa5_val_kl": 0.041217610239982605,
      "mem_rss_mb": 1665.8,
      "mem_peak_rss_mb": 1665.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011936240180124048,
      "val_kl": 0.04249320179224014,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.86711096763611,
      "ms_per_step": 22.821503347463686,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03985496237874031,
      "ema0.9999_mix50_val_kl": 0.040062401443719864,
      "swa5_val_kl": 0.04110956937074661,
      "mem_rss_mb": 1687.2,
      "mem_peak_rss_mb": 1687.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011274884822764796,
      "val_kl": 0.04634225368499756,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.430322885513306,
      "ms_per_step": 22.527171755736727,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03994155302643776,
      "ema0.9999_mix50_val_kl": 0.041972965002059937,
      "swa5_val_kl": 0.04143384099006653,
      "mem_rss_mb": 1710.9,
      "mem_peak_rss_mb": 1710.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01144697398046238,
      "val_kl": 0.04376772418618202,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.57837796211243,
      "ms_per_step": 22.62693932756902,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03991091996431351,
      "ema0.9999_mix50_val_kl": 0.04108794778585434,
      "swa5_val_kl": 0.041476182639598846,
      "mem_rss_mb": 1733.2,
      "mem_peak_rss_mb": 1733.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011495930221559961,
      "val_kl": 0.042143315076828,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 33.483062982559204,
      "ms_per_step": 22.562710904689492,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03991873934864998,
      "ema0.9999_mix50_val_kl": 0.03972908481955528,
      "swa5_val_kl": 0.040890760719776154,
      "mem_rss_mb": 1757.8,
      "mem_peak_rss_mb": 1757.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010885862459271107,
      "val_kl": 0.04272376373410225,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 32.671151876449585,
      "ms_per_step": 22.01560099491212,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03977007418870926,
      "ema0.9999_mix50_val_kl": 0.03981321305036545,
      "swa5_val_kl": 0.04053981602191925,
      "mem_rss_mb": 1780.4,
      "mem_peak_rss_mb": 1780.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010602495675261385,
      "val_kl": 0.043034251779317856,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 35.14281964302063,
      "ms_per_step": 23.68114531200851,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039727769792079926,
      "ema0.9999_mix50_val_kl": 0.04048621654510498,
      "swa5_val_kl": 0.04043197259306908,
      "mem_rss_mb": 1672.5,
      "mem_peak_rss_mb": 1794.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010404498941403852,
      "val_kl": 0.0430772490799427,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "epoch_sec": 34.34955406188965,
      "ms_per_step": 23.146599772162837,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039677269756793976,
      "ema0.9999_mix50_val_kl": 0.04062506929039955,
      "swa5_val_kl": 0.03999694809317589,
      "mem_rss_mb": 1136.1,
      "mem_peak_rss_mb": 1794.1,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1633.476578950882,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1794 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.43,
      "used_gb": 6.87,
      "percent": 66.1
    },
    "epoch_sec_median": 33.31442213058472,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "soffritto+EMA/SWA(enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "averaging": {
      "ema_decays": [
        0.9999
      ],
      "swa_windows": [
        5
      ],
      "ema_warmup_epochs": 1.0
    }
  },
  "run_id": "az_soffritto_ema_9f_s42",
  "arch": "soffritto_ema_swa",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "primary_arm": "ema0.9999"
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s42/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 9f seed 42: raw best val 0.03821@ep17; ema0.9999 val 0.03682@ep23 test 0.03590; swa5 val 0.03759@ep19 test 0.03863

