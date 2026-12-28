# Run az_soffritto_ema_9f_s43

- **created_at:** 2026-12-27T17:00:36+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 43)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_soffritto_ema_9f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_9f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 43)", "notes": "EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 43
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 43 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_9f_s43 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 43)' --notes 'EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.'`
- duration: 1572.1391370296478 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1770 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.41, "used_gb": 7.1, "percent": 66.2}, "epoch_sec_median": 33.36962294578552, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09572 | 0.05656 | 32.81 | 22.11 | 171.3 | 742.1 |
| 2 | 0.05509 | 0.06070 | 33.19 | 22.37 | 171.3 | 773.3 |
| 3 | 0.04874 | 0.05257 | 33.19 | 22.37 | 171.3 | 800.6 |
| 4 | 0.04469 | 0.04546 | 33.16 | 22.34 | 171.3 | 824.6 |
| 5 | 0.04237 | 0.04749 | 33.2 | 22.37 | 171.3 | 848 |
| 6 | 0.04017 | 0.04696 | 33.27 | 22.42 | 171.3 | 871.7 |
| 7 | 0.03861 | 0.04419 | 33.24 | 22.4 | 171.3 | 895.2 |
| 8 | 0.03721 | 0.04617 | 33.27 | 22.42 | 171.3 | 921.6 |
| 9 | 0.03555 | 0.05284 | 32.64 | 21.99 | 171.3 | 946.1 |
| 10 | 0.03465 | 0.05529 | 33.42 | 22.52 | 171.3 | 969.1 |
| 11 | 0.03445 | 0.04149 | 33.33 | 22.46 | 171.3 | 992.9 |
| 12 | 0.03216 | 0.05110 | 33.34 | 22.46 | 171.3 | 1014 |
| 13 | 0.03147 | 0.04450 | 33.38 | 22.49 | 171.3 | 1036 |
| 14 | 0.03012 | 0.04583 | 33.46 | 22.55 | 171.3 | 1060 |
| 15 | 0.02886 | 0.03952 | 33.44 | 22.53 | 171.3 | 1082 |
| 16 | 0.02760 | 0.04874 | 33.35 | 22.47 | 171.3 | 1104 |
| 17 | 0.02700 | 0.04224 | 33.34 | 22.47 | 171.3 | 1127 |
| 18 | 0.02676 | 0.04206 | 33.26 | 22.41 | 171.3 | 1149 |
| 19 | 0.02434 | 0.04845 | 33.43 | 22.52 | 171.3 | 1173 |
| 20 | 0.02392 | 0.04453 | 33.37 | 22.49 | 171.3 | 1198 |
| 21 | 0.02330 | 0.04392 | 33.34 | 22.47 | 171.3 | 1221 |
| 22 | 0.02162 | 0.04986 | 33.41 | 22.51 | 171.3 | 1244 |
| 23 | 0.02101 | 0.04279 | 33.39 | 22.5 | 171.3 | 1268 |
| 24 | 0.01977 | 0.04352 | 33.38 | 22.49 | 171.3 | 1290 |
| 25 | 0.01930 | 0.04431 | 33.33 | 22.46 | 171.3 | 1315 |
| 26 | 0.01832 | 0.04507 | 33.4 | 22.51 | 171.3 | 1339 |
| 27 | 0.01840 | 0.04441 | 33.38 | 22.49 | 171.3 | 1362 |
| 28 | 0.01663 | 0.04375 | 33.36 | 22.48 | 171.3 | 1386 |
| 29 | 0.01596 | 0.04940 | 33.46 | 22.54 | 171.3 | 1406 |
| 30 | 0.01636 | 0.04686 | 33.53 | 22.59 | 171.3 | 1427 |
| 31 | 0.01516 | 0.05018 | 33.5 | 22.58 | 171.3 | 1452 |
| 32 | 0.01476 | 0.05208 | 33.54 | 22.6 | 171.3 | 1474 |
| 33 | 0.01473 | 0.04645 | 33.39 | 22.5 | 171.3 | 1496 |
| 34 | 0.01433 | 0.04868 | 33.54 | 22.6 | 171.3 | 1520 |
| 35 | 0.01366 | 0.04648 | 33.62 | 22.65 | 171.3 | 1542 |
| 36 | 0.01336 | 0.04671 | 33.29 | 22.43 | 171.3 | 1564 |
| 37 | 0.01299 | 0.04896 | 33.45 | 22.54 | 171.3 | 1588 |
| 38 | 0.01316 | 0.04841 | 33.63 | 22.66 | 171.3 | 1611 |
| 39 | 0.01222 | 0.05149 | 33.51 | 22.58 | 171.3 | 1632 |
| 40 | 0.01153 | 0.04691 | 33.75 | 22.74 | 171.3 | 1656 |
| 41 | 0.01172 | 0.04833 | 33.32 | 22.45 | 171.3 | 1680 |
| 42 | 0.01164 | 0.04934 | 33.33 | 22.46 | 171.3 | 1702 |
| 43 | 0.01114 | 0.04808 | 33.38 | 22.49 | 171.3 | 1723 |
| 44 | 0.01148 | 0.04934 | 33.34 | 22.46 | 171.3 | 1748 |
| 45 | 0.01172 | 0.05191 | 33.37 | 22.48 | 171.3 | 1770 |

## Metrics

```json
{
  "final": {
    "best_epoch": 15,
    "epochs_run": 45,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.0395238995552063,
        "best_epoch": 15,
        "val": {
          "KL": 0.03952389774521462,
          "MAE": 0.009969146145972397,
          "MSE": 0.0002579764287987751,
          "RMSE": 0.016061644648004608,
          "SpearmanR": 0.93897384137348,
          "Wasserstein": 0.42684822047476983,
          "KSstat": 0.28715963494913227,
          "KL_batchmean_rows": 0.0395238995552063
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03952389774521462,
              "MAE": 0.009969146145972397,
              "MSE": 0.0002579764287987751,
              "RMSE": 0.016061644648004608,
              "SpearmanR": 0.93897384137348,
              "Wasserstein": 0.42684822047476983,
              "KSstat": 0.28715963494913227,
              "KL_batchmean_rows": 0.0395238995552063
            },
            "window_matched_kl": 0.039557475596666336
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.038430460831227295,
          "MAE": 0.009691767915759035,
          "MSE": 0.00024513031207555586,
          "RMSE": 0.0156566379556901,
          "SpearmanR": 0.9313496310532612,
          "Wasserstein": 0.4313515996204621,
          "KSstat": 0.27818738656987296,
          "KL_batchmean_rows": 0.038430459797382355
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.038430460831227295,
              "MAE": 0.009691767915759035,
              "MSE": 0.00024513031207555586,
              "RMSE": 0.0156566379556901,
              "SpearmanR": 0.9313496310532612,
              "Wasserstein": 0.4313515996204621,
              "KSstat": 0.27818738656987296,
              "KL_batchmean_rows": 0.038430459797382355
            },
            "window_matched_kl": 0.03837333247065544
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03734736144542694,
        "best_epoch": 22,
        "val": {
          "KL": 0.03734736110174712,
          "MAE": 0.009650695611382877,
          "MSE": 0.00024175011005034765,
          "RMSE": 0.015548315344446409,
          "SpearmanR": 0.9412606371417066,
          "Wasserstein": 0.41731120911642705,
          "KSstat": 0.28715963494913227,
          "KL_batchmean_rows": 0.03734736144542694
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03734736110174712,
              "MAE": 0.009650695611382877,
              "MSE": 0.00024175011005034765,
              "RMSE": 0.015548315344446409,
              "SpearmanR": 0.9412606371417066,
              "Wasserstein": 0.41731120911642705,
              "KSstat": 0.28715963494913227,
              "KL_batchmean_rows": 0.03734736144542694
            },
            "window_matched_kl": 0.03732902184128761
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03613423598767211,
          "MAE": 0.009387723520073311,
          "MSE": 0.00022506332843339965,
          "RMSE": 0.015002110799264204,
          "SpearmanR": 0.9327881618065696,
          "Wasserstein": 0.41928995739038083,
          "KSstat": 0.27912318511796735,
          "KL_batchmean_rows": 0.03613423556089401
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03613423598767211,
              "MAE": 0.009387723520073311,
              "MSE": 0.00022506332843339965,
              "RMSE": 0.015002110799264204,
              "SpearmanR": 0.9327881618065696,
              "Wasserstein": 0.41928995739038083,
              "KSstat": 0.27912318511796735,
              "KL_batchmean_rows": 0.03613423556089401
            },
            "window_matched_kl": 0.03602416068315506
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.03965712711215019,
        "best_epoch": 18,
        "val": {
          "KL": 0.03965712702267116,
          "MAE": 0.010018408586492424,
          "MSE": 0.00026231805049278426,
          "RMSE": 0.016196235688973666,
          "SpearmanR": 0.9396040870804997,
          "Wasserstein": 0.4290424123004636,
          "KSstat": 0.2855513165769001,
          "KL_batchmean_rows": 0.03965712711215019
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03965712702267116,
              "MAE": 0.010018408586492424,
              "MSE": 0.00026231805049278426,
              "RMSE": 0.016196235688973666,
              "SpearmanR": 0.9396040870804997,
              "Wasserstein": 0.4290424123004636,
              "KSstat": 0.2855513165769001,
              "KL_batchmean_rows": 0.03965712711215019
            },
            "window_matched_kl": 0.03962983936071396
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03935963468828871,
          "MAE": 0.009764218343777827,
          "MSE": 0.0002470913245769243,
          "RMSE": 0.015719138798831325,
          "SpearmanR": 0.9293970917345648,
          "Wasserstein": 0.4365212021120321,
          "KSstat": 0.27813067150635207,
          "KL_batchmean_rows": 0.03935963287949562
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03935963468828871,
              "MAE": 0.009764218343777827,
              "MSE": 0.0002470913245769243,
              "RMSE": 0.015719138798831325,
              "SpearmanR": 0.9293970917345648,
              "Wasserstein": 0.4365212021120321,
              "KSstat": 0.27813067150635207,
              "KL_batchmean_rows": 0.03935963287949562
            },
            "window_matched_kl": 0.03937302902340889
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09572494901424979,
      "val_kl": 0.056563060730695724,
      "best_val_kl": 0.056563060730695724,
      "best_epoch": 1,
      "epoch_sec": 32.80768585205078,
      "ms_per_step": 22.10760502159756,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05371931195259094,
      "ema0.9999_mix50_val_kl": 0.05135142430663109,
      "mem_rss_mb": 742.1,
      "mem_peak_rss_mb": 742.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05509445695444373,
      "val_kl": 0.06069663166999817,
      "best_val_kl": 0.056563060730695724,
      "best_epoch": 1,
      "epoch_sec": 33.19383692741394,
      "ms_per_step": 22.367814641114514,
      "steps": 1484,
      "ema0.9999_val_kl": 0.051515839993953705,
      "ema0.9999_mix50_val_kl": 0.05165014788508415,
      "mem_rss_mb": 773.3,
      "mem_peak_rss_mb": 773.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.048740138064339085,
      "val_kl": 0.0525672510266304,
      "best_val_kl": 0.0525672510266304,
      "best_epoch": 3,
      "epoch_sec": 33.19275403022766,
      "ms_per_step": 22.36708492602942,
      "steps": 1484,
      "ema0.9999_val_kl": 0.049585431814193726,
      "ema0.9999_mix50_val_kl": 0.0482221394777298,
      "mem_rss_mb": 800.6,
      "mem_peak_rss_mb": 800.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.0446896052083974,
      "val_kl": 0.045460425317287445,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "epoch_sec": 33.15917491912842,
      "ms_per_step": 22.344457492674135,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04807732254266739,
      "ema0.9999_mix50_val_kl": 0.044875092804431915,
      "mem_rss_mb": 824.6,
      "mem_peak_rss_mb": 824.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04236968507271011,
      "val_kl": 0.04748954623937607,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "epoch_sec": 33.20279502868652,
      "ms_per_step": 22.373851097497656,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046927664428949356,
      "ema0.9999_mix50_val_kl": 0.04471106827259064,
      "swa5_val_kl": 0.046484801918268204,
      "mem_rss_mb": 848.0,
      "mem_peak_rss_mb": 848.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04017083018289319,
      "val_kl": 0.04695773124694824,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "epoch_sec": 33.271037340164185,
      "ms_per_step": 22.41983648259042,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04595651477575302,
      "ema0.9999_mix50_val_kl": 0.04520845040678978,
      "swa5_val_kl": 0.04395530745387077,
      "mem_rss_mb": 871.7,
      "mem_peak_rss_mb": 871.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03860752319127484,
      "val_kl": 0.0441863127052784,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "epoch_sec": 33.23901677131653,
      "ms_per_step": 22.39825927986289,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04517195746302605,
      "ema0.9999_mix50_val_kl": 0.04270061105489731,
      "swa5_val_kl": 0.04188988357782364,
      "mem_rss_mb": 895.2,
      "mem_peak_rss_mb": 895.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.037209276255700766,
      "val_kl": 0.04617033898830414,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "epoch_sec": 33.26818490028381,
      "ms_per_step": 22.41791435329098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0443451963365078,
      "ema0.9999_mix50_val_kl": 0.04386796057224274,
      "swa5_val_kl": 0.040405746549367905,
      "mem_rss_mb": 921.6,
      "mem_peak_rss_mb": 921.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03555186041145835,
      "val_kl": 0.05284419655799866,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "epoch_sec": 32.63851737976074,
      "ms_per_step": 21.993610094178397,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043599262833595276,
      "ema0.9999_mix50_val_kl": 0.044002365320920944,
      "swa5_val_kl": 0.04086671397089958,
      "mem_rss_mb": 946.1,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.034650578350570276,
      "val_kl": 0.055289480835199356,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "epoch_sec": 33.42225909233093,
      "ms_per_step": 22.521737932837556,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042931538075208664,
      "ema0.9999_mix50_val_kl": 0.04393376410007477,
      "swa5_val_kl": 0.041133247315883636,
      "mem_rss_mb": 969.1,
      "mem_peak_rss_mb": 969.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03444862289356256,
      "val_kl": 0.04149176925420761,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "epoch_sec": 33.33115315437317,
      "ms_per_step": 22.460345791356584,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04232632368803024,
      "ema0.9999_mix50_val_kl": 0.039751436561346054,
      "swa5_val_kl": 0.040888722985982895,
      "mem_rss_mb": 992.9,
      "mem_peak_rss_mb": 992.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032157839425943184,
      "val_kl": 0.0510992556810379,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "epoch_sec": 33.33523917198181,
      "ms_per_step": 22.46309917249448,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041631538420915604,
      "ema0.9999_mix50_val_kl": 0.04240606352686882,
      "swa5_val_kl": 0.04173370078206062,
      "mem_rss_mb": 1014.4,
      "mem_peak_rss_mb": 1014.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03146640087596709,
      "val_kl": 0.0445004440844059,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "epoch_sec": 33.37915301322937,
      "ms_per_step": 22.492690709723295,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04097850248217583,
      "ema0.9999_mix50_val_kl": 0.04044942930340767,
      "swa5_val_kl": 0.04274790361523628,
      "mem_rss_mb": 1036.3,
      "mem_peak_rss_mb": 1036.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030122332881865044,
      "val_kl": 0.04583199322223663,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "epoch_sec": 33.45710802078247,
      "ms_per_step": 22.545221038263122,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040315281599760056,
      "ema0.9999_mix50_val_kl": 0.039313238114118576,
      "swa5_val_kl": 0.0420616939663887,
      "mem_rss_mb": 1060.3,
      "mem_peak_rss_mb": 1060.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028860699443348462,
      "val_kl": 0.0395238995552063,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.43622708320618,
      "ms_per_step": 22.531150325610632,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03969654440879822,
      "ema0.9999_mix50_val_kl": 0.03766497224569321,
      "swa5_val_kl": 0.03983836621046066,
      "mem_rss_mb": 1081.6,
      "mem_peak_rss_mb": 1081.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02760464529737257,
      "val_kl": 0.04873623326420784,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.34941506385803,
      "ms_per_step": 22.47265166028169,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039133768528699875,
      "ema0.9999_mix50_val_kl": 0.040439557284116745,
      "swa5_val_kl": 0.040909603238105774,
      "mem_rss_mb": 1104.0,
      "mem_peak_rss_mb": 1104.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.026996086565737033,
      "val_kl": 0.042239297181367874,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.342050075531006,
      "ms_per_step": 22.467688730142186,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03864876925945282,
      "ema0.9999_mix50_val_kl": 0.0383525975048542,
      "swa5_val_kl": 0.039824292063713074,
      "mem_rss_mb": 1126.8,
      "mem_peak_rss_mb": 1126.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.026764873808453285,
      "val_kl": 0.042062655091285706,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.26189374923706,
      "ms_per_step": 22.413675033178613,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03817971423268318,
      "ema0.9999_mix50_val_kl": 0.03835470974445343,
      "swa5_val_kl": 0.03965712711215019,
      "mem_rss_mb": 1149.3,
      "mem_peak_rss_mb": 1149.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024337147780148196,
      "val_kl": 0.04844508320093155,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.425292015075684,
      "ms_per_step": 22.523781681317846,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037834737449884415,
      "ema0.9999_mix50_val_kl": 0.04013662040233612,
      "swa5_val_kl": 0.040698785334825516,
      "mem_rss_mb": 1172.6,
      "mem_peak_rss_mb": 1172.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023915538027998385,
      "val_kl": 0.044529009610414505,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.36962294578552,
      "ms_per_step": 22.48626883139186,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03757473826408386,
      "ema0.9999_mix50_val_kl": 0.03830522671341896,
      "swa5_val_kl": 0.04081284999847412,
      "mem_rss_mb": 1198.5,
      "mem_peak_rss_mb": 1198.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023300602278624787,
      "val_kl": 0.04391702264547348,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.344403982162476,
      "ms_per_step": 22.46927492059466,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037407174706459045,
      "ema0.9999_mix50_val_kl": 0.038455527275800705,
      "swa5_val_kl": 0.0401008315384388,
      "mem_rss_mb": 1221.2,
      "mem_peak_rss_mb": 1221.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021621356016505933,
      "val_kl": 0.04986250028014183,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.407593965530396,
      "ms_per_step": 22.51185577192075,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03734736144542694,
      "ema0.9999_mix50_val_kl": 0.03975361958146095,
      "swa5_val_kl": 0.040588099509477615,
      "mem_rss_mb": 1243.7,
      "mem_peak_rss_mb": 1243.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02101372025981905,
      "val_kl": 0.04278799146413803,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.387200117111206,
      "ms_per_step": 22.498113286463077,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037486135959625244,
      "ema0.9999_mix50_val_kl": 0.03851752728223801,
      "swa5_val_kl": 0.040436211973428726,
      "mem_rss_mb": 1268.0,
      "mem_peak_rss_mb": 1268.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019767287138071337,
      "val_kl": 0.04351536184549332,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.381874799728394,
      "ms_per_step": 22.49452479766064,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03751751035451889,
      "ema0.9999_mix50_val_kl": 0.03908560425043106,
      "swa5_val_kl": 0.04073159769177437,
      "mem_rss_mb": 1290.0,
      "mem_peak_rss_mb": 1290.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019304086275923817,
      "val_kl": 0.04430941492319107,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.32799220085144,
      "ms_per_step": 22.45821576876782,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03761323541402817,
      "ema0.9999_mix50_val_kl": 0.039657749235630035,
      "swa5_val_kl": 0.04046401381492615,
      "mem_rss_mb": 1315.2,
      "mem_peak_rss_mb": 1315.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018315371840649963,
      "val_kl": 0.04507330432534218,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.40414786338806,
      "ms_per_step": 22.509533600665808,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037836283445358276,
      "ema0.9999_mix50_val_kl": 0.03986569121479988,
      "swa5_val_kl": 0.040871694684028625,
      "mem_rss_mb": 1338.6,
      "mem_peak_rss_mb": 1338.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01839845840143931,
      "val_kl": 0.0444125197827816,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.38187789916992,
      "ms_per_step": 22.4945268862331,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03810624033212662,
      "ema0.9999_mix50_val_kl": 0.03984098881483078,
      "swa5_val_kl": 0.0408865325152874,
      "mem_rss_mb": 1362.1,
      "mem_peak_rss_mb": 1362.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016625298223918585,
      "val_kl": 0.04375111311674118,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.36217284202576,
      "ms_per_step": 22.48124854583946,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03839718550443649,
      "ema0.9999_mix50_val_kl": 0.03990558534860611,
      "swa5_val_kl": 0.04102661833167076,
      "mem_rss_mb": 1385.5,
      "mem_peak_rss_mb": 1385.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.015961868230750933,
      "val_kl": 0.04939593747258186,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.45538306236267,
      "ms_per_step": 22.54405866736029,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038830164819955826,
      "ema0.9999_mix50_val_kl": 0.04208466410636902,
      "swa5_val_kl": 0.042109157890081406,
      "mem_rss_mb": 1406.4,
      "mem_peak_rss_mb": 1406.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016359899387203853,
      "val_kl": 0.04685697332024574,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.529937982559204,
      "ms_per_step": 22.59429783191321,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03915949538350105,
      "ema0.9999_mix50_val_kl": 0.04173614829778671,
      "swa5_val_kl": 0.042681947350502014,
      "mem_rss_mb": 1427.4,
      "mem_peak_rss_mb": 1427.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015160784658409754,
      "val_kl": 0.05017895996570587,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.50133395195007,
      "ms_per_step": 22.575022878672556,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03954702988266945,
      "ema0.9999_mix50_val_kl": 0.04300122335553169,
      "swa5_val_kl": 0.043059252202510834,
      "mem_rss_mb": 1452.3,
      "mem_peak_rss_mb": 1452.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014757055474071211,
      "val_kl": 0.052078090608119965,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.53799915313721,
      "ms_per_step": 22.599729887558766,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03996371477842331,
      "ema0.9999_mix50_val_kl": 0.04418623074889183,
      "swa5_val_kl": 0.044545967131853104,
      "mem_rss_mb": 1473.6,
      "mem_peak_rss_mb": 1473.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014734108597186515,
      "val_kl": 0.046451278030872345,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.393166065216064,
      "ms_per_step": 22.50213346712673,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04021591320633888,
      "ema0.9999_mix50_val_kl": 0.041756704449653625,
      "swa5_val_kl": 0.044778965413570404,
      "mem_rss_mb": 1496.0,
      "mem_peak_rss_mb": 1496.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014331993532432252,
      "val_kl": 0.048677220940589905,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.53856611251831,
      "ms_per_step": 22.60011193565924,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040541041642427444,
      "ema0.9999_mix50_val_kl": 0.043135013431310654,
      "swa5_val_kl": 0.04484903812408447,
      "mem_rss_mb": 1519.7,
      "mem_peak_rss_mb": 1519.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013658811820000486,
      "val_kl": 0.04648397117853165,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.617374420166016,
      "ms_per_step": 22.653217264262814,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04079055041074753,
      "ema0.9999_mix50_val_kl": 0.0420735627412796,
      "swa5_val_kl": 0.044392749667167664,
      "mem_rss_mb": 1542.1,
      "mem_peak_rss_mb": 1542.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013364588827043703,
      "val_kl": 0.04670894145965576,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.291470766067505,
      "ms_per_step": 22.433605637511796,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041110046207904816,
      "ema0.9999_mix50_val_kl": 0.042902398854494095,
      "swa5_val_kl": 0.04417259246110916,
      "mem_rss_mb": 1564.3,
      "mem_peak_rss_mb": 1564.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012991437798815696,
      "val_kl": 0.04895982891321182,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.45186996459961,
      "ms_per_step": 22.541691350808364,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04136035963892937,
      "ema0.9999_mix50_val_kl": 0.04431603476405144,
      "swa5_val_kl": 0.0438687801361084,
      "mem_rss_mb": 1588.5,
      "mem_peak_rss_mb": 1588.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013158278390430307,
      "val_kl": 0.048410430550575256,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.63092088699341,
      "ms_per_step": 22.662345611181543,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041615474969148636,
      "ema0.9999_mix50_val_kl": 0.04345136135816574,
      "swa5_val_kl": 0.04441579058766365,
      "mem_rss_mb": 1610.6,
      "mem_peak_rss_mb": 1610.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012220704320408832,
      "val_kl": 0.051492203027009964,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.51112604141235,
      "ms_per_step": 22.58162132170644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04193789139389992,
      "ema0.9999_mix50_val_kl": 0.04557773843407631,
      "swa5_val_kl": 0.04491616412997246,
      "mem_rss_mb": 1632.4,
      "mem_peak_rss_mb": 1632.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011529016323869792,
      "val_kl": 0.04690691456198692,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.74644494056702,
      "ms_per_step": 22.74019200846834,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04218802973628044,
      "ema0.9999_mix50_val_kl": 0.043552812188863754,
      "swa5_val_kl": 0.04501112550497055,
      "mem_rss_mb": 1655.8,
      "mem_peak_rss_mb": 1655.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011717583288317011,
      "val_kl": 0.04832937568426132,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.31942701339722,
      "ms_per_step": 22.452444079108638,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04237404465675354,
      "ema0.9999_mix50_val_kl": 0.04384639114141464,
      "swa5_val_kl": 0.04490610957145691,
      "mem_rss_mb": 1680.2,
      "mem_peak_rss_mb": 1680.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.01164232200091841,
      "val_kl": 0.049337610602378845,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.32518815994263,
      "ms_per_step": 22.456326253330612,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04263439029455185,
      "ema0.9999_mix50_val_kl": 0.0449092872440815,
      "swa5_val_kl": 0.045063287019729614,
      "mem_rss_mb": 1702.3,
      "mem_peak_rss_mb": 1702.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01113614577291084,
      "val_kl": 0.048077475279569626,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.376736879348755,
      "ms_per_step": 22.491062587162233,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0428101047873497,
      "ema0.9999_mix50_val_kl": 0.044639553874731064,
      "swa5_val_kl": 0.045171238481998444,
      "mem_rss_mb": 1723.0,
      "mem_peak_rss_mb": 1723.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011483860972246821,
      "val_kl": 0.049344975501298904,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.336878061294556,
      "ms_per_step": 22.464203545346734,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04300939291715622,
      "ema0.9999_mix50_val_kl": 0.045361876487731934,
      "swa5_val_kl": 0.044858332723379135,
      "mem_rss_mb": 1747.5,
      "mem_peak_rss_mb": 1747.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011724870614626215,
      "val_kl": 0.05191078409552574,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "epoch_sec": 33.36710810661316,
      "ms_per_step": 22.48457419583097,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04320790618658066,
      "ema0.9999_mix50_val_kl": 0.04633752629160881,
      "swa5_val_kl": 0.04587544873356819,
      "mem_rss_mb": 1769.9,
      "mem_peak_rss_mb": 1769.9,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1572.1391370296478,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1770 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.41,
      "used_gb": 7.1,
      "percent": 66.2
    },
    "epoch_sec_median": 33.36962294578552,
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
  "run_id": "az_soffritto_ema_9f_s43",
  "arch": "soffritto_ema_swa",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s43/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 9f seed 43: raw best val 0.03952@ep15; ema0.9999 val 0.03735@ep22 test 0.03613; swa5 val 0.03966@ep18 test 0.03936

