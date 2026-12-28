# Run az_soffritto_ema_10f_s44

- **created_at:** 2026-12-27T20:16:52+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 44)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_soffritto_ema_10f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_10f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 44)", "notes": "EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 44
- code: commit 80591a0fa6897a20c3218858105b698a1c5ab216 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 10 --seed 44 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_10f_s44 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 44)' --notes 'EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.'`
- duration: 1611.8715109825134 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1800 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.67, "used_gb": 7.12, "percent": 64.6}, "epoch_sec_median": 33.46472406387329, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10256 | 0.05367 | 32.66 | 22.01 | 171.3 | 746.1 |
| 2 | 0.05415 | 0.05757 | 33.3 | 22.44 | 171.3 | 772.7 |
| 3 | 0.04957 | 0.06419 | 33.24 | 22.4 | 171.3 | 800 |
| 4 | 0.04463 | 0.05139 | 33.3 | 22.44 | 171.3 | 830 |
| 5 | 0.04382 | 0.04508 | 34.15 | 23.01 | 171.3 | 868.2 |
| 6 | 0.04094 | 0.04375 | 33.07 | 22.29 | 171.3 | 892 |
| 7 | 0.04006 | 0.04145 | 33.66 | 22.68 | 171.3 | 916.8 |
| 8 | 0.03749 | 0.04089 | 34 | 22.91 | 171.3 | 942.9 |
| 9 | 0.03560 | 0.04242 | 33.6 | 22.64 | 171.3 | 968.9 |
| 10 | 0.03449 | 0.04281 | 33.44 | 22.53 | 171.3 | 989.3 |
| 11 | 0.03390 | 0.04179 | 33.45 | 22.54 | 171.3 | 1012 |
| 12 | 0.03232 | 0.03976 | 33.46 | 22.55 | 171.3 | 1035 |
| 13 | 0.03166 | 0.04260 | 33.57 | 22.62 | 171.3 | 1056 |
| 14 | 0.03041 | 0.04863 | 33.46 | 22.55 | 171.3 | 1080 |
| 15 | 0.02976 | 0.04710 | 33.51 | 22.58 | 171.3 | 1100 |
| 16 | 0.02796 | 0.03951 | 33.4 | 22.51 | 171.3 | 1123 |
| 17 | 0.02751 | 0.04431 | 33.53 | 22.59 | 171.3 | 1146 |
| 18 | 0.02612 | 0.04180 | 33.45 | 22.54 | 171.3 | 1169 |
| 19 | 0.02515 | 0.04355 | 33.44 | 22.53 | 171.3 | 1192 |
| 20 | 0.02413 | 0.04063 | 33.43 | 22.53 | 171.3 | 1214 |
| 21 | 0.02276 | 0.04449 | 33.46 | 22.55 | 171.3 | 1236 |
| 22 | 0.02205 | 0.04427 | 33.49 | 22.56 | 171.3 | 1258 |
| 23 | 0.02144 | 0.04147 | 33.47 | 22.55 | 171.3 | 1281 |
| 24 | 0.02040 | 0.04688 | 33.42 | 22.52 | 171.3 | 1303 |
| 25 | 0.01948 | 0.04339 | 33.57 | 22.62 | 171.3 | 1326 |
| 26 | 0.01822 | 0.04356 | 33.56 | 22.62 | 171.3 | 1349 |
| 27 | 0.01785 | 0.04587 | 33.47 | 22.55 | 171.3 | 1370 |
| 28 | 0.01721 | 0.04611 | 33.47 | 22.56 | 171.3 | 1393 |
| 29 | 0.01641 | 0.04474 | 33.55 | 22.61 | 171.3 | 1417 |
| 30 | 0.01588 | 0.04361 | 33.58 | 22.63 | 171.3 | 1441 |
| 31 | 0.01575 | 0.04696 | 33.46 | 22.54 | 171.3 | 1462 |
| 32 | 0.01528 | 0.04501 | 33.41 | 22.52 | 171.3 | 1485 |
| 33 | 0.01515 | 0.04352 | 33.52 | 22.58 | 171.3 | 1506 |
| 34 | 0.01359 | 0.04488 | 33.57 | 22.62 | 171.3 | 1531 |
| 35 | 0.01353 | 0.04734 | 33.44 | 22.54 | 171.3 | 1551 |
| 36 | 0.01356 | 0.04471 | 33.45 | 22.54 | 171.3 | 1574 |
| 37 | 0.01284 | 0.04695 | 33.61 | 22.65 | 171.3 | 1597 |
| 38 | 0.01223 | 0.04849 | 33.59 | 22.64 | 171.3 | 1619 |
| 39 | 0.01302 | 0.04859 | 33.51 | 22.58 | 171.3 | 1641 |
| 40 | 0.01200 | 0.04753 | 33.6 | 22.64 | 171.3 | 1666 |
| 41 | 0.01187 | 0.04983 | 33.49 | 22.57 | 171.3 | 1689 |
| 42 | 0.01183 | 0.04974 | 33.31 | 22.44 | 171.3 | 1713 |
| 43 | 0.01164 | 0.05169 | 33.36 | 22.48 | 171.3 | 1732 |
| 44 | 0.01141 | 0.04360 | 33.28 | 22.43 | 171.3 | 1753 |
| 45 | 0.01071 | 0.04509 | 33.33 | 22.46 | 171.3 | 1778 |
| 46 | 0.01086 | 0.05313 | 33.34 | 22.47 | 171.3 | 1800 |

## Metrics

```json
{
  "final": {
    "best_epoch": 16,
    "epochs_run": 46,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.03951377049088478,
        "best_epoch": 16,
        "val": {
          "KL": 0.03951376924610187,
          "MAE": 0.009909440251795373,
          "MSE": 0.0002535828456143798,
          "RMSE": 0.01592428477559918,
          "SpearmanR": 0.939886453882595,
          "Wasserstein": 0.42784917518575266,
          "KSstat": 0.28403650508677436,
          "KL_batchmean_rows": 0.03951377049088478
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03951376924610187,
              "MAE": 0.009909440251795373,
              "MSE": 0.0002535828456143798,
              "RMSE": 0.01592428477559918,
              "SpearmanR": 0.939886453882595,
              "Wasserstein": 0.42784917518575266,
              "KSstat": 0.28403650508677436,
              "KL_batchmean_rows": 0.03951377049088478
            },
            "window_matched_kl": 0.039279330521821976
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03992767319577963,
          "MAE": 0.009888020227580854,
          "MSE": 0.0002518397607807061,
          "RMSE": 0.01586946000280747,
          "SpearmanR": 0.931144285168724,
          "Wasserstein": 0.43587969311176994,
          "KSstat": 0.2779605263157895,
          "KL_batchmean_rows": 0.03992767259478569
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03992767319577963,
              "MAE": 0.009888020227580854,
              "MSE": 0.0002518397607807061,
              "RMSE": 0.01586946000280747,
              "SpearmanR": 0.931144285168724,
              "Wasserstein": 0.43587969311176994,
              "KSstat": 0.2779605263157895,
              "KL_batchmean_rows": 0.03992767259478569
            },
            "window_matched_kl": 0.03999331593513489
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.036892760545015335,
        "best_epoch": 21,
        "val": {
          "KL": 0.03689276468622487,
          "MAE": 0.009571435812150749,
          "MSE": 0.00023873741931765646,
          "RMSE": 0.015451130033678975,
          "SpearmanR": 0.9417691987343005,
          "Wasserstein": 0.4131241864723989,
          "KSstat": 0.2864302812687014,
          "KL_batchmean_rows": 0.036892760545015335
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03689276468622487,
              "MAE": 0.009571435812150749,
              "MSE": 0.00023873741931765646,
              "RMSE": 0.015451130033678975,
              "SpearmanR": 0.9417691987343005,
              "Wasserstein": 0.4131241864723989,
              "KSstat": 0.2864302812687014,
              "KL_batchmean_rows": 0.036892760545015335
            },
            "window_matched_kl": 0.0368337482213974
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03511767366242369,
          "MAE": 0.009266786566620522,
          "MSE": 0.00022103360542007395,
          "RMSE": 0.014867198976944983,
          "SpearmanR": 0.933775175414387,
          "Wasserstein": 0.41148287503778935,
          "KSstat": 0.2798888384754991,
          "KL_batchmean_rows": 0.03511767461895943
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03511767366242369,
              "MAE": 0.009266786566620522,
              "MSE": 0.00022103360542007395,
              "RMSE": 0.014867198976944983,
              "SpearmanR": 0.933775175414387,
              "Wasserstein": 0.41148287503778935,
              "KSstat": 0.2798888384754991,
              "KL_batchmean_rows": 0.03511767461895943
            },
            "window_matched_kl": 0.03495914861559868
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.037450697273015976,
        "best_epoch": 13,
        "val": {
          "KL": 0.03745069640388298,
          "MAE": 0.009570265153455213,
          "MSE": 0.00024117590930111327,
          "RMSE": 0.015529839319874282,
          "SpearmanR": 0.9414163774441058,
          "Wasserstein": 0.414554314928236,
          "KSstat": 0.28551391382405744,
          "KL_batchmean_rows": 0.037450697273015976
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03745069640388298,
              "MAE": 0.009570265153455213,
              "MSE": 0.00024117590930111327,
              "RMSE": 0.015529839319874282,
              "SpearmanR": 0.9414163774441058,
              "Wasserstein": 0.414554314928236,
              "KSstat": 0.28551391382405744,
              "KL_batchmean_rows": 0.037450697273015976
            },
            "window_matched_kl": 0.03734036535024643
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03545943985918504,
          "MAE": 0.009283143793528367,
          "MSE": 0.00022128694164486013,
          "RMSE": 0.014875716508621026,
          "SpearmanR": 0.9311071705745131,
          "Wasserstein": 0.4116533148491664,
          "KSstat": 0.278839609800363,
          "KL_batchmean_rows": 0.03545944020152092
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03545943985918504,
              "MAE": 0.009283143793528367,
              "MSE": 0.00022128694164486013,
              "RMSE": 0.014875716508621026,
              "SpearmanR": 0.9311071705745131,
              "Wasserstein": 0.4116533148491664,
              "KSstat": 0.278839609800363,
              "KL_batchmean_rows": 0.03545944020152092
            },
            "window_matched_kl": 0.03543225675821304
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.1025600200942599,
      "val_kl": 0.053667351603507996,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "epoch_sec": 32.66466784477234,
      "ms_per_step": 22.01123170132907,
      "steps": 1484,
      "ema0.9999_val_kl": 0.059966783970594406,
      "ema0.9999_mix50_val_kl": 0.0536988340318203,
      "mem_rss_mb": 746.1,
      "mem_peak_rss_mb": 746.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05415221605072668,
      "val_kl": 0.05756690353155136,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "epoch_sec": 33.30105686187744,
      "ms_per_step": 22.4400652708069,
      "steps": 1484,
      "ema0.9999_val_kl": 0.056482210755348206,
      "ema0.9999_mix50_val_kl": 0.04841732606291771,
      "mem_rss_mb": 772.7,
      "mem_peak_rss_mb": 772.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04957018750062779,
      "val_kl": 0.06419097632169724,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "epoch_sec": 33.23576617240906,
      "ms_per_step": 22.39606884933225,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0532844141125679,
      "ema0.9999_mix50_val_kl": 0.05457669869065285,
      "mem_rss_mb": 800.0,
      "mem_peak_rss_mb": 800.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04462559577777372,
      "val_kl": 0.051391467452049255,
      "best_val_kl": 0.051391467452049255,
      "best_epoch": 4,
      "epoch_sec": 33.296504974365234,
      "ms_per_step": 22.436997961162557,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05040901154279709,
      "ema0.9999_mix50_val_kl": 0.04758289456367493,
      "mem_rss_mb": 830.0,
      "mem_peak_rss_mb": 830.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.043821541874092304,
      "val_kl": 0.04508277773857117,
      "best_val_kl": 0.04508277773857117,
      "best_epoch": 5,
      "epoch_sec": 34.14558696746826,
      "ms_per_step": 23.009155638455702,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04802937060594559,
      "ema0.9999_mix50_val_kl": 0.042913440614938736,
      "swa5_val_kl": 0.043418534100055695,
      "mem_rss_mb": 868.2,
      "mem_peak_rss_mb": 868.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.040937752799009845,
      "val_kl": 0.043751560151576996,
      "best_val_kl": 0.043751560151576996,
      "best_epoch": 6,
      "epoch_sec": 33.07291126251221,
      "ms_per_step": 22.286328344010922,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04594496265053749,
      "ema0.9999_mix50_val_kl": 0.043214716017246246,
      "swa5_val_kl": 0.04109548032283783,
      "mem_rss_mb": 892.0,
      "mem_peak_rss_mb": 892.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.040062379859113185,
      "val_kl": 0.04145307093858719,
      "best_val_kl": 0.04145307093858719,
      "best_epoch": 7,
      "epoch_sec": 33.65807914733887,
      "ms_per_step": 22.680646325700046,
      "steps": 1484,
      "ema0.9999_val_kl": 0.044496018439531326,
      "ema0.9999_mix50_val_kl": 0.04072311520576477,
      "swa5_val_kl": 0.03955519571900368,
      "mem_rss_mb": 916.8,
      "mem_peak_rss_mb": 916.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03748999244750147,
      "val_kl": 0.04089438542723656,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "epoch_sec": 33.997804164886475,
      "ms_per_step": 22.90957153968091,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043284427374601364,
      "ema0.9999_mix50_val_kl": 0.040076300501823425,
      "swa5_val_kl": 0.038513075560331345,
      "mem_rss_mb": 942.9,
      "mem_peak_rss_mb": 942.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03560044783186514,
      "val_kl": 0.042421579360961914,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "epoch_sec": 33.60465097427368,
      "ms_per_step": 22.64464351366151,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04223327711224556,
      "ema0.9999_mix50_val_kl": 0.039630308747291565,
      "swa5_val_kl": 0.03805040940642357,
      "mem_rss_mb": 968.9,
      "mem_peak_rss_mb": 968.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03448814152341987,
      "val_kl": 0.04281247779726982,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "epoch_sec": 33.43539881706238,
      "ms_per_step": 22.530592194785967,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041316401213407516,
      "ema0.9999_mix50_val_kl": 0.03968420997262001,
      "swa5_val_kl": 0.03753867372870445,
      "mem_rss_mb": 989.3,
      "mem_peak_rss_mb": 989.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03390185823474341,
      "val_kl": 0.0417906679213047,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "epoch_sec": 33.44691777229309,
      "ms_per_step": 22.53835429399804,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040474485605955124,
      "ema0.9999_mix50_val_kl": 0.040233809500932693,
      "swa5_val_kl": 0.037699997425079346,
      "mem_rss_mb": 1011.8,
      "mem_peak_rss_mb": 1011.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032317960623645114,
      "val_kl": 0.039758358150720596,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "epoch_sec": 33.45914602279663,
      "ms_per_step": 22.546594354984254,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0398181676864624,
      "ema0.9999_mix50_val_kl": 0.03772683069109917,
      "swa5_val_kl": 0.03747383877635002,
      "mem_rss_mb": 1034.7,
      "mem_peak_rss_mb": 1034.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03165512086685843,
      "val_kl": 0.04259634017944336,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "epoch_sec": 33.56952714920044,
      "ms_per_step": 22.620975167924826,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03922728821635246,
      "ema0.9999_mix50_val_kl": 0.03892122209072113,
      "swa5_val_kl": 0.037450697273015976,
      "mem_rss_mb": 1056.1,
      "mem_peak_rss_mb": 1056.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.03040598492483976,
      "val_kl": 0.048634499311447144,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "epoch_sec": 33.46472406387329,
      "ms_per_step": 22.55035314277176,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03866012021899223,
      "ema0.9999_mix50_val_kl": 0.0399949848651886,
      "swa5_val_kl": 0.038016628473997116,
      "mem_rss_mb": 1079.8,
      "mem_peak_rss_mb": 1079.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.029757719449755724,
      "val_kl": 0.0471024215221405,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "epoch_sec": 33.50639510154724,
      "ms_per_step": 22.578433356837763,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03816848248243332,
      "ema0.9999_mix50_val_kl": 0.039448462426662445,
      "swa5_val_kl": 0.0377209298312664,
      "mem_rss_mb": 1100.5,
      "mem_peak_rss_mb": 1100.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.027963301486411705,
      "val_kl": 0.03951377049088478,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.40087699890137,
      "ms_per_step": 22.50732951408448,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03777685761451721,
      "ema0.9999_mix50_val_kl": 0.03699076548218727,
      "swa5_val_kl": 0.038021404296159744,
      "mem_rss_mb": 1123.3,
      "mem_peak_rss_mb": 1123.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027514749280837,
      "val_kl": 0.04430607333779335,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.52856707572937,
      "ms_per_step": 22.5933740402489,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03736984729766846,
      "ema0.9999_mix50_val_kl": 0.03859621658921242,
      "swa5_val_kl": 0.0387183353304863,
      "mem_rss_mb": 1146.3,
      "mem_peak_rss_mb": 1146.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02611659275236348,
      "val_kl": 0.04179798811674118,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.45081114768982,
      "ms_per_step": 22.540977862324677,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03716529533267021,
      "ema0.9999_mix50_val_kl": 0.03760124370455742,
      "swa5_val_kl": 0.038788724690675735,
      "mem_rss_mb": 1169.2,
      "mem_peak_rss_mb": 1169.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02514913259529675,
      "val_kl": 0.04354601725935936,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.440338134765625,
      "ms_per_step": 22.53392057598762,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03707006201148033,
      "ema0.9999_mix50_val_kl": 0.037520281970500946,
      "swa5_val_kl": 0.03841359540820122,
      "mem_rss_mb": 1192.3,
      "mem_peak_rss_mb": 1192.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024130684851454316,
      "val_kl": 0.040629178285598755,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.43390965461731,
      "ms_per_step": 22.5295887160494,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036943450570106506,
      "ema0.9999_mix50_val_kl": 0.03703088313341141,
      "swa5_val_kl": 0.037958238273859024,
      "mem_rss_mb": 1214.3,
      "mem_peak_rss_mb": 1214.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022763132704030194,
      "val_kl": 0.044491834938526154,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.46105599403381,
      "ms_per_step": 22.54788139759691,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036892760545015335,
      "ema0.9999_mix50_val_kl": 0.03797505423426628,
      "swa5_val_kl": 0.03786521404981613,
      "mem_rss_mb": 1235.5,
      "mem_peak_rss_mb": 1235.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.02205445572230095,
      "val_kl": 0.04427091404795647,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.486409187316895,
      "ms_per_step": 22.564965759647503,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0369444377720356,
      "ema0.9999_mix50_val_kl": 0.03858073800802231,
      "swa5_val_kl": 0.038426030427217484,
      "mem_rss_mb": 1258.3,
      "mem_peak_rss_mb": 1258.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02144083077673196,
      "val_kl": 0.04147499427199364,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.46635413169861,
      "ms_per_step": 22.551451571225478,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03713865950703621,
      "ema0.9999_mix50_val_kl": 0.03745611011981964,
      "swa5_val_kl": 0.03831487521529198,
      "mem_rss_mb": 1281.0,
      "mem_peak_rss_mb": 1281.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.020403049177331253,
      "val_kl": 0.04688331112265587,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.41672992706299,
      "ms_per_step": 22.518012080231124,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03724108636379242,
      "ema0.9999_mix50_val_kl": 0.03982345014810562,
      "swa5_val_kl": 0.03880906477570534,
      "mem_rss_mb": 1302.8,
      "mem_peak_rss_mb": 1302.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019477552090700536,
      "val_kl": 0.04339413717389107,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.5701060295105,
      "ms_per_step": 22.62136524899629,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037362322211265564,
      "ema0.9999_mix50_val_kl": 0.03921300545334816,
      "swa5_val_kl": 0.039861153811216354,
      "mem_rss_mb": 1326.1,
      "mem_peak_rss_mb": 1326.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018219932934863264,
      "val_kl": 0.04356143996119499,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.56277298927307,
      "ms_per_step": 22.61642384721905,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037553101778030396,
      "ema0.9999_mix50_val_kl": 0.03987909108400345,
      "swa5_val_kl": 0.04079180955886841,
      "mem_rss_mb": 1349.4,
      "mem_peak_rss_mb": 1349.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01784675452604345,
      "val_kl": 0.045866239815950394,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.46715784072876,
      "ms_per_step": 22.551993154129892,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03791706636548042,
      "ema0.9999_mix50_val_kl": 0.0401371531188488,
      "swa5_val_kl": 0.0409976989030838,
      "mem_rss_mb": 1370.0,
      "mem_peak_rss_mb": 1370.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017212346630960777,
      "val_kl": 0.046111010015010834,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.47379994392395,
      "ms_per_step": 22.556468964908323,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03817019239068031,
      "ema0.9999_mix50_val_kl": 0.04017103090882301,
      "swa5_val_kl": 0.041528236120939255,
      "mem_rss_mb": 1393.4,
      "mem_peak_rss_mb": 1393.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016408901496520037,
      "val_kl": 0.044737618416547775,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.548927307128906,
      "ms_per_step": 22.607093872728374,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03852687031030655,
      "ema0.9999_mix50_val_kl": 0.04084166884422302,
      "swa5_val_kl": 0.04118993505835533,
      "mem_rss_mb": 1417.4,
      "mem_peak_rss_mb": 1417.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.01587509218954073,
      "val_kl": 0.043611492961645126,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.581528186798096,
      "ms_per_step": 22.62906212048389,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03872963413596153,
      "ema0.9999_mix50_val_kl": 0.040367159992456436,
      "swa5_val_kl": 0.04133551940321922,
      "mem_rss_mb": 1440.8,
      "mem_peak_rss_mb": 1440.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.01574869803591798,
      "val_kl": 0.046960607171058655,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.45663118362427,
      "ms_per_step": 22.54489971942336,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03893542289733887,
      "ema0.9999_mix50_val_kl": 0.041548870503902435,
      "swa5_val_kl": 0.04194122925400734,
      "mem_rss_mb": 1462.1,
      "mem_peak_rss_mb": 1462.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015284427108903329,
      "val_kl": 0.04501328989863396,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.413280963897705,
      "ms_per_step": 22.515687981063145,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039152730256319046,
      "ema0.9999_mix50_val_kl": 0.040682870894670486,
      "swa5_val_kl": 0.04189407080411911,
      "mem_rss_mb": 1484.8,
      "mem_peak_rss_mb": 1484.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01515446318807166,
      "val_kl": 0.043521586805582047,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.515321016311646,
      "ms_per_step": 22.584448124199223,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0393344908952713,
      "ema0.9999_mix50_val_kl": 0.04077405110001564,
      "swa5_val_kl": 0.04205257445573807,
      "mem_rss_mb": 1506.5,
      "mem_peak_rss_mb": 1506.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013589937074396199,
      "val_kl": 0.04487862065434456,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.567548990249634,
      "ms_per_step": 22.61964217671808,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03952455520629883,
      "ema0.9999_mix50_val_kl": 0.04106636717915535,
      "swa5_val_kl": 0.04164377227425575,
      "mem_rss_mb": 1531.0,
      "mem_peak_rss_mb": 1531.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013525175922679836,
      "val_kl": 0.04733895882964134,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.44471597671509,
      "ms_per_step": 22.53687060425545,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039797838777303696,
      "ema0.9999_mix50_val_kl": 0.04230361804366112,
      "swa5_val_kl": 0.04261009022593498,
      "mem_rss_mb": 1551.4,
      "mem_peak_rss_mb": 1551.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013560287512301292,
      "val_kl": 0.044714462012052536,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.453102827072144,
      "ms_per_step": 22.54252212066856,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04007306322455406,
      "ema0.9999_mix50_val_kl": 0.04166017472743988,
      "swa5_val_kl": 0.04256083443760872,
      "mem_rss_mb": 1573.7,
      "mem_peak_rss_mb": 1573.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012836393710635805,
      "val_kl": 0.04694773256778717,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.60540175437927,
      "ms_per_step": 22.645149430174712,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04036877304315567,
      "ema0.9999_mix50_val_kl": 0.04233408719301224,
      "swa5_val_kl": 0.042626120150089264,
      "mem_rss_mb": 1597.3,
      "mem_peak_rss_mb": 1597.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012232080238336133,
      "val_kl": 0.048486869782209396,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.59168004989624,
      "ms_per_step": 22.635902998582374,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04056806117296219,
      "ema0.9999_mix50_val_kl": 0.0434139110147953,
      "swa5_val_kl": 0.043522559106349945,
      "mem_rss_mb": 1618.8,
      "mem_peak_rss_mb": 1618.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013024264092913592,
      "val_kl": 0.04859080910682678,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.51442909240723,
      "ms_per_step": 22.58384709730945,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04083670675754547,
      "ema0.9999_mix50_val_kl": 0.042267292737960815,
      "swa5_val_kl": 0.043695930391550064,
      "mem_rss_mb": 1641.1,
      "mem_peak_rss_mb": 1641.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012004596221309125,
      "val_kl": 0.04753291606903076,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.59501075744629,
      "ms_per_step": 22.63814741067809,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0409991554915905,
      "ema0.9999_mix50_val_kl": 0.04224196821451187,
      "swa5_val_kl": 0.04330898076295853,
      "mem_rss_mb": 1665.9,
      "mem_peak_rss_mb": 1665.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.0118704790525361,
      "val_kl": 0.0498281829059124,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.48865795135498,
      "ms_per_step": 22.56648109929581,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04111320152878761,
      "ema0.9999_mix50_val_kl": 0.04347962886095047,
      "swa5_val_kl": 0.04375237226486206,
      "mem_rss_mb": 1688.8,
      "mem_peak_rss_mb": 1688.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011829733081604305,
      "val_kl": 0.049738310277462006,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.30772304534912,
      "ms_per_step": 22.444557308186738,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04117506742477417,
      "ema0.9999_mix50_val_kl": 0.04382055625319481,
      "swa5_val_kl": 0.04406952112913132,
      "mem_rss_mb": 1712.9,
      "mem_peak_rss_mb": 1712.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01163593896813069,
      "val_kl": 0.051688943058252335,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.35727596282959,
      "ms_per_step": 22.47794876201455,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04140468314290047,
      "ema0.9999_mix50_val_kl": 0.04464474320411682,
      "swa5_val_kl": 0.043756600469350815,
      "mem_rss_mb": 1732.1,
      "mem_peak_rss_mb": 1732.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011408227898172517,
      "val_kl": 0.043602168560028076,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.28207302093506,
      "ms_per_step": 22.427272925158395,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04149091988801956,
      "ema0.9999_mix50_val_kl": 0.04176883026957512,
      "swa5_val_kl": 0.04327557981014252,
      "mem_rss_mb": 1753.1,
      "mem_peak_rss_mb": 1753.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010710845643166617,
      "val_kl": 0.04509410634636879,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.33207607269287,
      "ms_per_step": 22.460967703970937,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041537027806043625,
      "ema0.9999_mix50_val_kl": 0.04217533767223358,
      "swa5_val_kl": 0.04332733899354935,
      "mem_rss_mb": 1778.4,
      "mem_peak_rss_mb": 1778.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010864672451857326,
      "val_kl": 0.05312832444906235,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "epoch_sec": 33.34471011161804,
      "ms_per_step": 22.469481207289785,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041546646505594254,
      "ema0.9999_mix50_val_kl": 0.04567540064454079,
      "swa5_val_kl": 0.04403533414006233,
      "mem_rss_mb": 1800.3,
      "mem_peak_rss_mb": 1800.3,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1611.8715109825134,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1800 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.67,
      "used_gb": 7.12,
      "percent": 64.6
    },
    "epoch_sec_median": 33.46472406387329,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "soffritto+EMA/SWA(enc_in=10)",
    "params_total": 338960,
    "params_trainable": 338960,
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
  "run_id": "az_soffritto_ema_10f_s44",
  "arch": "soffritto_ema_swa",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s44/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 10f seed 44: raw best val 0.03951@ep16; ema0.9999 val 0.03689@ep21 test 0.03512; swa5 val 0.03745@ep13 test 0.03546

