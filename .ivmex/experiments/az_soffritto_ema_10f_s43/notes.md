# Run az_soffritto_ema_10f_s43

- **created_at:** 2026-12-27T19:49:57+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 43)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_soffritto_ema_10f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_10f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 43)", "notes": "EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 43
- code: commit 80591a0fa6897a20c3218858105b698a1c5ab216 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 10 --seed 43 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_10f_s43 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 43)' --notes 'EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.'`
- duration: 1540.1141102313995 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1515 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.33, "used_gb": 6.85, "percent": 66.7}, "epoch_sec_median": 32.42182993888855, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10056 | 0.05131 | 33.16 | 22.35 | 171.3 | 749 |
| 2 | 0.05426 | 0.05704 | 31.61 | 21.3 | 171.3 | 781 |
| 3 | 0.04851 | 0.05148 | 31.6 | 21.3 | 171.3 | 805.2 |
| 4 | 0.04482 | 0.04405 | 32.29 | 21.76 | 171.3 | 841.7 |
| 5 | 0.04204 | 0.04415 | 31.83 | 21.45 | 171.3 | 867.9 |
| 6 | 0.04009 | 0.04500 | 32.11 | 21.63 | 171.3 | 892.4 |
| 7 | 0.03850 | 0.04237 | 32.6 | 21.97 | 171.3 | 915.3 |
| 8 | 0.03723 | 0.04303 | 32.53 | 21.92 | 171.3 | 939.1 |
| 9 | 0.03495 | 0.04980 | 32.33 | 21.78 | 171.3 | 960.4 |
| 10 | 0.03489 | 0.04603 | 31.73 | 21.38 | 171.3 | 981.1 |
| 11 | 0.03330 | 0.04221 | 32.03 | 21.58 | 171.3 | 1004 |
| 12 | 0.03242 | 0.04150 | 32.35 | 21.8 | 171.3 | 1029 |
| 13 | 0.03207 | 0.04220 | 32.42 | 21.85 | 171.3 | 1051 |
| 14 | 0.03036 | 0.04227 | 33.57 | 22.62 | 171.3 | 1074 |
| 15 | 0.02890 | 0.03775 | 33.2 | 22.37 | 171.3 | 1097 |
| 16 | 0.02831 | 0.04033 | 32.4 | 21.84 | 171.3 | 1118 |
| 17 | 0.02751 | 0.04496 | 32.17 | 21.68 | 171.3 | 1142 |
| 18 | 0.02702 | 0.04380 | 33.2 | 22.37 | 171.3 | 1164 |
| 19 | 0.02475 | 0.04362 | 31.77 | 21.41 | 171.3 | 1189 |
| 20 | 0.02393 | 0.04316 | 33.2 | 22.37 | 171.3 | 1212 |
| 21 | 0.02288 | 0.04319 | 32.28 | 21.75 | 171.3 | 1236 |
| 22 | 0.02195 | 0.04705 | 32.29 | 21.76 | 171.3 | 1256 |
| 23 | 0.02073 | 0.04388 | 32.49 | 21.89 | 171.3 | 1280 |
| 24 | 0.02011 | 0.04065 | 32.46 | 21.88 | 171.3 | 1302 |
| 25 | 0.01967 | 0.04505 | 32.67 | 22.02 | 171.3 | 1324 |
| 26 | 0.01864 | 0.04770 | 32.34 | 21.79 | 171.3 | 1347 |
| 27 | 0.01802 | 0.04663 | 31.93 | 21.51 | 171.3 | 1369 |
| 28 | 0.01719 | 0.04650 | 31.79 | 21.42 | 171.3 | 1392 |
| 29 | 0.01679 | 0.05405 | 31.85 | 21.46 | 171.3 | 1414 |
| 30 | 0.01621 | 0.04304 | 31.86 | 21.47 | 171.3 | 1437 |
| 31 | 0.01568 | 0.04635 | 31.68 | 21.35 | 171.3 | 1462 |
| 32 | 0.01507 | 0.04906 | 31.42 | 21.17 | 171.3 | 1483 |
| 33 | 0.01540 | 0.05030 | 31.93 | 21.52 | 171.3 | 1505 |
| 34 | 0.01433 | 0.04485 | 33.05 | 22.27 | 171.3 | 1437 |
| 35 | 0.01391 | 0.04725 | 34.04 | 22.94 | 171.3 | 897.7 |
| 36 | 0.01326 | 0.04561 | 33.68 | 22.7 | 171.3 | 923.3 |
| 37 | 0.01300 | 0.04989 | 33.62 | 22.65 | 171.3 | 945.3 |
| 38 | 0.01346 | 0.04628 | 33.87 | 22.83 | 171.3 | 956.5 |
| 39 | 0.01239 | 0.04604 | 33.75 | 22.75 | 171.3 | 894.4 |
| 40 | 0.01183 | 0.04490 | 33.84 | 22.8 | 171.3 | 919.2 |
| 41 | 0.01198 | 0.04895 | 33.52 | 22.59 | 171.3 | 941 |
| 42 | 0.01211 | 0.05087 | 33.7 | 22.71 | 171.3 | 861.4 |
| 43 | 0.01132 | 0.05299 | 33.59 | 22.63 | 171.3 | 782.7 |
| 44 | 0.01080 | 0.04587 | 33.59 | 22.63 | 171.3 | 775.6 |
| 45 | 0.01180 | 0.04760 | 33.46 | 22.54 | 171.3 | 799.6 |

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
        "best_val_kl": 0.03774629533290863,
        "best_epoch": 15,
        "val": {
          "KL": 0.037746296340159836,
          "MAE": 0.00986448902588517,
          "MSE": 0.00024388152960668185,
          "RMSE": 0.015616706746516112,
          "SpearmanR": 0.9417890717309563,
          "Wasserstein": 0.4223618126879768,
          "KSstat": 0.28469105326152006,
          "KL_batchmean_rows": 0.03774629533290863
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.037746296340159836,
              "MAE": 0.00986448902588517,
              "MSE": 0.00024388152960668185,
              "RMSE": 0.015616706746516112,
              "SpearmanR": 0.9417890717309563,
              "Wasserstein": 0.4223618126879768,
              "KSstat": 0.28469105326152006,
              "KL_batchmean_rows": 0.03774629533290863
            },
            "window_matched_kl": 0.03767041862010956
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03957494986029378,
          "MAE": 0.009893150361356438,
          "MSE": 0.00025228675304134467,
          "RMSE": 0.01588353717033283,
          "SpearmanR": 0.932704797847415,
          "Wasserstein": 0.43379964439108093,
          "KSstat": 0.2779038112522686,
          "KL_batchmean_rows": 0.03957495093345642
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03957494986029378,
              "MAE": 0.009893150361356438,
              "MSE": 0.00025228675304134467,
              "RMSE": 0.01588353717033283,
              "SpearmanR": 0.932704797847415,
              "Wasserstein": 0.43379964439108093,
              "KSstat": 0.2779038112522686,
              "KL_batchmean_rows": 0.03957495093345642
            },
            "window_matched_kl": 0.03963084891438484
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03672971576452255,
        "best_epoch": 20,
        "val": {
          "KL": 0.03672971569290001,
          "MAE": 0.009555704568043302,
          "MSE": 0.00023654358265588204,
          "RMSE": 0.015379973428321717,
          "SpearmanR": 0.942495360802553,
          "Wasserstein": 0.4135593222016849,
          "KSstat": 0.28706612806702575,
          "KL_batchmean_rows": 0.03672971576452255
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03672971569290001,
              "MAE": 0.009555704568043302,
              "MSE": 0.00023654358265588204,
              "RMSE": 0.015379973428321717,
              "SpearmanR": 0.942495360802553,
              "Wasserstein": 0.4135593222016849,
              "KSstat": 0.28706612806702575,
              "KL_batchmean_rows": 0.03672971576452255
            },
            "window_matched_kl": 0.036675430834293365
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03494212704567889,
          "MAE": 0.009311787884870196,
          "MSE": 0.00021977755719997056,
          "RMSE": 0.014824896532521586,
          "SpearmanR": 0.9351602624868565,
          "Wasserstein": 0.41393367032530015,
          "KSstat": 0.28059777676951,
          "KL_batchmean_rows": 0.034942127764225006
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03494212704567889,
              "MAE": 0.009311787884870196,
              "MSE": 0.00021977755719997056,
              "RMSE": 0.014824896532521586,
              "SpearmanR": 0.9351602624868565,
              "Wasserstein": 0.41393367032530015,
              "KSstat": 0.28059777676951,
              "KL_batchmean_rows": 0.034942127764225006
            },
            "window_matched_kl": 0.03489963337779045
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.037208374589681625,
        "best_epoch": 16,
        "val": {
          "KL": 0.0372083770398377,
          "MAE": 0.009687396154191045,
          "MSE": 0.00024158911168447496,
          "RMSE": 0.015543137124933144,
          "SpearmanR": 0.9426937288625544,
          "Wasserstein": 0.4153637712577741,
          "KSstat": 0.2848780670257331,
          "KL_batchmean_rows": 0.037208374589681625
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.0372083770398377,
              "MAE": 0.009687396154191045,
              "MSE": 0.00024158911168447496,
              "RMSE": 0.015543137124933144,
              "SpearmanR": 0.9426937288625544,
              "Wasserstein": 0.4153637712577741,
              "KSstat": 0.2848780670257331,
              "KL_batchmean_rows": 0.037208374589681625
            },
            "window_matched_kl": 0.037136927247047424
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03770465002529041,
          "MAE": 0.009629714245455974,
          "MSE": 0.00024009839324818632,
          "RMSE": 0.01549510868784683,
          "SpearmanR": 0.9332671128594007,
          "Wasserstein": 0.42873102028293936,
          "KSstat": 0.2789530399274047,
          "KL_batchmean_rows": 0.037704646587371826
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03770465002529041,
              "MAE": 0.009629714245455974,
              "MSE": 0.00024009839324818632,
              "RMSE": 0.01549510868784683,
              "SpearmanR": 0.9332671128594007,
              "Wasserstein": 0.42873102028293936,
              "KSstat": 0.2789530399274047,
              "KL_batchmean_rows": 0.037704646587371826
            },
            "window_matched_kl": 0.037780486047267914
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10056196483755615,
      "val_kl": 0.05131123960018158,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "epoch_sec": 33.16252779960632,
      "ms_per_step": 22.346716846095905,
      "steps": 1484,
      "ema0.9999_val_kl": 0.052963998168706894,
      "ema0.9999_mix50_val_kl": 0.05042142793536186,
      "mem_rss_mb": 749.0,
      "mem_peak_rss_mb": 749.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054263652101138427,
      "val_kl": 0.057043999433517456,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "epoch_sec": 31.610056161880493,
      "ms_per_step": 21.300576928490898,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0507655069231987,
      "ema0.9999_mix50_val_kl": 0.04998226836323738,
      "mem_rss_mb": 781.0,
      "mem_peak_rss_mb": 781.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04850585908766227,
      "val_kl": 0.05148299038410187,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "epoch_sec": 31.60371994972229,
      "ms_per_step": 21.296307243748174,
      "steps": 1484,
      "ema0.9999_val_kl": 0.048747505992650986,
      "ema0.9999_mix50_val_kl": 0.04719305410981178,
      "mem_rss_mb": 805.2,
      "mem_peak_rss_mb": 805.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.044822876660332266,
      "val_kl": 0.044054027646780014,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "epoch_sec": 32.29132390022278,
      "ms_per_step": 21.759652223869796,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04714005067944527,
      "ema0.9999_mix50_val_kl": 0.04349464550614357,
      "mem_rss_mb": 841.7,
      "mem_peak_rss_mb": 841.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04204485416107054,
      "val_kl": 0.04415363073348999,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "epoch_sec": 31.830615758895874,
      "ms_per_step": 21.449201993865145,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045897938311100006,
      "ema0.9999_mix50_val_kl": 0.043264783918857574,
      "swa5_val_kl": 0.04435155540704727,
      "mem_rss_mb": 867.9,
      "mem_peak_rss_mb": 867.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04008859304874049,
      "val_kl": 0.04500052332878113,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "epoch_sec": 32.10607290267944,
      "ms_per_step": 21.634820015282642,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04488278925418854,
      "ema0.9999_mix50_val_kl": 0.0438360720872879,
      "swa5_val_kl": 0.04239926114678383,
      "mem_rss_mb": 892.4,
      "mem_peak_rss_mb": 892.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03849779300865875,
      "val_kl": 0.042367491871118546,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "epoch_sec": 32.59857201576233,
      "ms_per_step": 21.966692732993483,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043971557170152664,
      "ema0.9999_mix50_val_kl": 0.04183973744511604,
      "swa5_val_kl": 0.040422797203063965,
      "mem_rss_mb": 915.3,
      "mem_peak_rss_mb": 915.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03722911712333177,
      "val_kl": 0.043026868253946304,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "epoch_sec": 32.53405427932739,
      "ms_per_step": 21.923217169358082,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043040573596954346,
      "ema0.9999_mix50_val_kl": 0.042047493159770966,
      "swa5_val_kl": 0.039301883429288864,
      "mem_rss_mb": 939.1,
      "mem_peak_rss_mb": 939.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.034954500058857176,
      "val_kl": 0.04980349913239479,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "epoch_sec": 32.325896978378296,
      "ms_per_step": 21.78294944634656,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04226091876626015,
      "ema0.9999_mix50_val_kl": 0.04139317572116852,
      "swa5_val_kl": 0.03915709629654884,
      "mem_rss_mb": 960.4,
      "mem_peak_rss_mb": 960.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03488712055630088,
      "val_kl": 0.046026863157749176,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "epoch_sec": 31.733424186706543,
      "ms_per_step": 21.38370902069174,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04143081605434418,
      "ema0.9999_mix50_val_kl": 0.040377724915742874,
      "swa5_val_kl": 0.0386083759367466,
      "mem_rss_mb": 981.1,
      "mem_peak_rss_mb": 981.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03329884129172119,
      "val_kl": 0.04220682382583618,
      "best_val_kl": 0.04220682382583618,
      "best_epoch": 11,
      "epoch_sec": 32.02807283401489,
      "ms_per_step": 21.58225932211246,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04077182337641716,
      "ema0.9999_mix50_val_kl": 0.03808677941560745,
      "swa5_val_kl": 0.038445618003606796,
      "mem_rss_mb": 1004.1,
      "mem_peak_rss_mb": 1004.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032422907337952465,
      "val_kl": 0.04149896651506424,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "epoch_sec": 32.35491871833801,
      "ms_per_step": 21.802505874890844,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04005468264222145,
      "ema0.9999_mix50_val_kl": 0.03816080838441849,
      "swa5_val_kl": 0.03817449137568474,
      "mem_rss_mb": 1029.1,
      "mem_peak_rss_mb": 1029.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03207307147627923,
      "val_kl": 0.04219597950577736,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "epoch_sec": 32.42182993888855,
      "ms_per_step": 21.84759429844242,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039416711777448654,
      "ema0.9999_mix50_val_kl": 0.03870280459523201,
      "swa5_val_kl": 0.0385616272687912,
      "mem_rss_mb": 1051.0,
      "mem_peak_rss_mb": 1051.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030364833915543267,
      "val_kl": 0.042268816381692886,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "epoch_sec": 33.56541323661804,
      "ms_per_step": 22.6182029896348,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038827359676361084,
      "ema0.9999_mix50_val_kl": 0.037546347826719284,
      "swa5_val_kl": 0.03837418928742409,
      "mem_rss_mb": 1074.2,
      "mem_peak_rss_mb": 1074.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028895616920609764,
      "val_kl": 0.03774629533290863,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.20273685455322,
      "ms_per_step": 22.373811896599207,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03825487941503525,
      "ema0.9999_mix50_val_kl": 0.035771071910858154,
      "swa5_val_kl": 0.03730770945549011,
      "mem_rss_mb": 1096.8,
      "mem_peak_rss_mb": 1096.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02830997305895743,
      "val_kl": 0.04033295065164566,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.40367102622986,
      "ms_per_step": 21.8353578343867,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0376724936068058,
      "ema0.9999_mix50_val_kl": 0.037181708961725235,
      "swa5_val_kl": 0.037208374589681625,
      "mem_rss_mb": 1117.8,
      "mem_peak_rss_mb": 1117.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027511058988915905,
      "val_kl": 0.04495706409215927,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.16887879371643,
      "ms_per_step": 21.677142044283308,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03721475601196289,
      "ema0.9999_mix50_val_kl": 0.03786419704556465,
      "swa5_val_kl": 0.0374661423265934,
      "mem_rss_mb": 1142.0,
      "mem_peak_rss_mb": 1142.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02702177396105432,
      "val_kl": 0.04380316287279129,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.20075273513794,
      "ms_per_step": 22.372474888906968,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03695831820368767,
      "ema0.9999_mix50_val_kl": 0.037256866693496704,
      "swa5_val_kl": 0.03769867122173309,
      "mem_rss_mb": 1164.4,
      "mem_peak_rss_mb": 1164.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024751816177119444,
      "val_kl": 0.04362135007977486,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.77095603942871,
      "ms_per_step": 21.409000026569213,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036760322749614716,
      "ema0.9999_mix50_val_kl": 0.03816932067275047,
      "swa5_val_kl": 0.03813813626766205,
      "mem_rss_mb": 1189.0,
      "mem_peak_rss_mb": 1189.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023931578341146512,
      "val_kl": 0.04316304251551628,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.20014190673828,
      "ms_per_step": 22.372063279473235,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03672971576452255,
      "ema0.9999_mix50_val_kl": 0.037726856768131256,
      "swa5_val_kl": 0.039305418729782104,
      "mem_rss_mb": 1212.1,
      "mem_peak_rss_mb": 1212.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022882498321524374,
      "val_kl": 0.043186575174331665,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.276408195495605,
      "ms_per_step": 21.7496012099027,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03672509267926216,
      "ema0.9999_mix50_val_kl": 0.0375714972615242,
      "swa5_val_kl": 0.03952321037650108,
      "mem_rss_mb": 1236.1,
      "mem_peak_rss_mb": 1236.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021948022488477038,
      "val_kl": 0.04704737663269043,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.291687965393066,
      "ms_per_step": 21.759897550803952,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03676612675189972,
      "ema0.9999_mix50_val_kl": 0.03914858400821686,
      "swa5_val_kl": 0.039797376841306686,
      "mem_rss_mb": 1255.8,
      "mem_peak_rss_mb": 1255.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020734349573834552,
      "val_kl": 0.04388059675693512,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.490482807159424,
      "ms_per_step": 21.893856339056214,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036907218396663666,
      "ema0.9999_mix50_val_kl": 0.03816014900803566,
      "swa5_val_kl": 0.0394955575466156,
      "mem_rss_mb": 1280.2,
      "mem_peak_rss_mb": 1280.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02010568659610213,
      "val_kl": 0.04065301641821861,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.46495509147644,
      "ms_per_step": 21.87665437431027,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0371047779917717,
      "ema0.9999_mix50_val_kl": 0.03758000582456589,
      "swa5_val_kl": 0.03939380496740341,
      "mem_rss_mb": 1301.8,
      "mem_peak_rss_mb": 1301.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019671468834519066,
      "val_kl": 0.045046497136354446,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.672340869903564,
      "ms_per_step": 22.01640220343906,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037374820560216904,
      "ema0.9999_mix50_val_kl": 0.039428070187568665,
      "swa5_val_kl": 0.03937290981411934,
      "mem_rss_mb": 1324.1,
      "mem_peak_rss_mb": 1324.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.01864273240825271,
      "val_kl": 0.047702908515930176,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 32.33853101730347,
      "ms_per_step": 21.79146294966541,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0377344936132431,
      "ema0.9999_mix50_val_kl": 0.04119168594479561,
      "swa5_val_kl": 0.04034890606999397,
      "mem_rss_mb": 1346.9,
      "mem_peak_rss_mb": 1346.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018017629088771133,
      "val_kl": 0.04662704095244408,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.92822504043579,
      "ms_per_step": 21.514976442342178,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03814047947525978,
      "ema0.9999_mix50_val_kl": 0.04106816649436951,
      "swa5_val_kl": 0.04088651388883591,
      "mem_rss_mb": 1369.1,
      "mem_peak_rss_mb": 1369.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017192512135312133,
      "val_kl": 0.046504855155944824,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.793164014816284,
      "ms_per_step": 21.423964969552753,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03862632438540459,
      "ema0.9999_mix50_val_kl": 0.04139859229326248,
      "swa5_val_kl": 0.041404563933610916,
      "mem_rss_mb": 1392.0,
      "mem_peak_rss_mb": 1392.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016793072104481967,
      "val_kl": 0.05405469983816147,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.846463918685913,
      "ms_per_step": 21.45988134682339,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039060093462467194,
      "ema0.9999_mix50_val_kl": 0.04355462267994881,
      "swa5_val_kl": 0.04284173995256424,
      "mem_rss_mb": 1413.8,
      "mem_peak_rss_mb": 1413.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016206643969052664,
      "val_kl": 0.043038398027420044,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.859654903411865,
      "ms_per_step": 21.46877015054708,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03937843441963196,
      "ema0.9999_mix50_val_kl": 0.040137164294719696,
      "swa5_val_kl": 0.0434882715344429,
      "mem_rss_mb": 1437.4,
      "mem_peak_rss_mb": 1437.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015679454019197025,
      "val_kl": 0.04634683206677437,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.679578065872192,
      "ms_per_step": 21.347424572690155,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03974447026848793,
      "ema0.9999_mix50_val_kl": 0.041212935000658035,
      "swa5_val_kl": 0.04311425983905792,
      "mem_rss_mb": 1462.5,
      "mem_peak_rss_mb": 1462.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015074927945056507,
      "val_kl": 0.049064792692661285,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.419893980026245,
      "ms_per_step": 21.172435296513644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040012069046497345,
      "ema0.9999_mix50_val_kl": 0.04298945888876915,
      "swa5_val_kl": 0.04347427934408188,
      "mem_rss_mb": 1483.2,
      "mem_peak_rss_mb": 1483.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01539765285395244,
      "val_kl": 0.05029500648379326,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 31.93071413040161,
      "ms_per_step": 21.51665372668572,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04036232829093933,
      "ema0.9999_mix50_val_kl": 0.04385898634791374,
      "swa5_val_kl": 0.04433446750044823,
      "mem_rss_mb": 1505.0,
      "mem_peak_rss_mb": 1505.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014332613654205588,
      "val_kl": 0.04485461115837097,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.04731512069702,
      "ms_per_step": 22.26908027001147,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040771447122097015,
      "ema0.9999_mix50_val_kl": 0.04173582047224045,
      "swa5_val_kl": 0.04282214492559433,
      "mem_rss_mb": 1437.2,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013908208676803872,
      "val_kl": 0.04724648967385292,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 34.03635573387146,
      "ms_per_step": 22.93554968589721,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041038528084754944,
      "ema0.9999_mix50_val_kl": 0.04279904067516327,
      "swa5_val_kl": 0.04351123049855232,
      "mem_rss_mb": 897.7,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013259655788644895,
      "val_kl": 0.04561061039566994,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.68271088600159,
      "ms_per_step": 22.697244532346083,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04134824872016907,
      "ema0.9999_mix50_val_kl": 0.042783454060554504,
      "swa5_val_kl": 0.043919406831264496,
      "mem_rss_mb": 923.3,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.01300068824543874,
      "val_kl": 0.04989005997776985,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.61862015724182,
      "ms_per_step": 22.654056709731684,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04152865707874298,
      "ema0.9999_mix50_val_kl": 0.0440908744931221,
      "swa5_val_kl": 0.04415472224354744,
      "mem_rss_mb": 945.3,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013459394408511335,
      "val_kl": 0.04628080502152443,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.87387204170227,
      "ms_per_step": 22.826059327292636,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04167788848280907,
      "ema0.9999_mix50_val_kl": 0.043076593428850174,
      "swa5_val_kl": 0.04339112341403961,
      "mem_rss_mb": 956.5,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012392033841107127,
      "val_kl": 0.04603584110736847,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.753751039505005,
      "ms_per_step": 22.745115255731136,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0418037474155426,
      "ema0.9999_mix50_val_kl": 0.04312380030751228,
      "swa5_val_kl": 0.04364823177456856,
      "mem_rss_mb": 894.4,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011831228443143379,
      "val_kl": 0.044896673411130905,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.83562207221985,
      "ms_per_step": 22.800284415242487,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04186517745256424,
      "ema0.9999_mix50_val_kl": 0.04213394597172737,
      "swa5_val_kl": 0.043206941336393356,
      "mem_rss_mb": 919.2,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011979588217556273,
      "val_kl": 0.04895230755209923,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.5198438167572,
      "ms_per_step": 22.587495833394343,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042004410177469254,
      "ema0.9999_mix50_val_kl": 0.04399432614445686,
      "swa5_val_kl": 0.04348031058907509,
      "mem_rss_mb": 941.0,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012109086451136335,
      "val_kl": 0.05086500570178032,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.69846510887146,
      "ms_per_step": 22.7078605854929,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04226439818739891,
      "ema0.9999_mix50_val_kl": 0.045413076877593994,
      "swa5_val_kl": 0.0440935455262661,
      "mem_rss_mb": 861.4,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011323821127540058,
      "val_kl": 0.052991338074207306,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.58575224876404,
      "ms_per_step": 22.631908523425903,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0424213632941246,
      "ema0.9999_mix50_val_kl": 0.04615652933716774,
      "swa5_val_kl": 0.04513503238558769,
      "mem_rss_mb": 782.7,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.010798576373046336,
      "val_kl": 0.045874882489442825,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.5850830078125,
      "ms_per_step": 22.6314575524343,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04247208684682846,
      "ema0.9999_mix50_val_kl": 0.042991433292627335,
      "swa5_val_kl": 0.044502921402454376,
      "mem_rss_mb": 775.6,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011801858968966262,
      "val_kl": 0.047601450234651566,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "epoch_sec": 33.45519423484802,
      "ms_per_step": 22.543931425099746,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04240298643708229,
      "ema0.9999_mix50_val_kl": 0.04412496089935303,
      "swa5_val_kl": 0.04566362127661705,
      "mem_rss_mb": 799.6,
      "mem_peak_rss_mb": 1515.2,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1540.1141102313995,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1515 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.33,
      "used_gb": 6.85,
      "percent": 66.7
    },
    "epoch_sec_median": 32.42182993888855,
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
  "run_id": "az_soffritto_ema_10f_s43",
  "arch": "soffritto_ema_swa",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s43/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 10f seed 43: raw best val 0.03775@ep15; ema0.9999 val 0.03673@ep20 test 0.03494; swa5 val 0.03721@ep16 test 0.03770

