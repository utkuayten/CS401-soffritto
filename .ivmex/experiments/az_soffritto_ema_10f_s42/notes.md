# Run az_soffritto_ema_10f_s42

- **created_at:** 2026-12-27T19:24:15+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 42)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_soffritto_ema_10f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_10f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 42)", "notes": "EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 42
- code: commit 80591a0fa6897a20c3218858105b698a1c5ab216 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 10 --seed 42 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_10f_s42 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed 42)' --notes 'EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.'`
- duration: 1579.1265721321106 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1813 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.55, "used_gb": 6.86, "percent": 65.3}, "epoch_sec_median": 32.02385091781616, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09533 | 0.06940 | 32.21 | 21.7 | 171.3 | 751.5 |
| 2 | 0.05359 | 0.08967 | 33.1 | 22.31 | 171.3 | 778.9 |
| 3 | 0.04983 | 0.06350 | 31.96 | 21.53 | 171.3 | 808.5 |
| 4 | 0.04509 | 0.05508 | 31.56 | 21.27 | 171.3 | 830.7 |
| 5 | 0.04260 | 0.04296 | 32.17 | 21.67 | 171.3 | 857.2 |
| 6 | 0.03998 | 0.05264 | 32.48 | 21.89 | 171.3 | 884.9 |
| 7 | 0.03927 | 0.05521 | 32.8 | 22.1 | 171.3 | 909 |
| 8 | 0.03724 | 0.04648 | 32 | 21.56 | 171.3 | 933.5 |
| 9 | 0.03582 | 0.04568 | 32.28 | 21.75 | 171.3 | 957.1 |
| 10 | 0.03462 | 0.04521 | 32.79 | 22.1 | 171.3 | 977.1 |
| 11 | 0.03339 | 0.04714 | 32.86 | 22.15 | 171.3 | 1001 |
| 12 | 0.03271 | 0.04675 | 32.43 | 21.85 | 171.3 | 1024 |
| 13 | 0.03118 | 0.04387 | 33.05 | 22.27 | 171.3 | 1045 |
| 14 | 0.02958 | 0.04368 | 33.13 | 22.32 | 171.3 | 1067 |
| 15 | 0.02899 | 0.03984 | 33.16 | 22.35 | 171.3 | 1091 |
| 16 | 0.02830 | 0.04090 | 32.29 | 21.76 | 171.3 | 1113 |
| 17 | 0.02704 | 0.03936 | 32.41 | 21.84 | 171.3 | 1136 |
| 18 | 0.02546 | 0.04457 | 32.14 | 21.66 | 171.3 | 1158 |
| 19 | 0.02483 | 0.04597 | 32.25 | 21.73 | 171.3 | 1183 |
| 20 | 0.02411 | 0.04332 | 31.74 | 21.39 | 171.3 | 1207 |
| 21 | 0.02307 | 0.05114 | 31.91 | 21.5 | 171.3 | 1230 |
| 22 | 0.02147 | 0.06041 | 32.02 | 21.58 | 171.3 | 1252 |
| 23 | 0.02031 | 0.04924 | 31.56 | 21.27 | 171.3 | 1274 |
| 24 | 0.01983 | 0.04277 | 32.28 | 21.75 | 171.3 | 1297 |
| 25 | 0.01868 | 0.04270 | 32.42 | 21.85 | 171.3 | 1321 |
| 26 | 0.01833 | 0.04415 | 32 | 21.56 | 171.3 | 1344 |
| 27 | 0.01700 | 0.04456 | 31.83 | 21.45 | 171.3 | 1364 |
| 28 | 0.01666 | 0.04723 | 32.48 | 21.89 | 171.3 | 1388 |
| 29 | 0.01637 | 0.04976 | 32.67 | 22.01 | 171.3 | 1410 |
| 30 | 0.01562 | 0.04629 | 31.32 | 21.1 | 171.3 | 1431 |
| 31 | 0.01569 | 0.04501 | 32.02 | 21.58 | 171.3 | 1454 |
| 32 | 0.01409 | 0.04552 | 32.16 | 21.67 | 171.3 | 1476 |
| 33 | 0.01430 | 0.04976 | 31.81 | 21.44 | 171.3 | 1498 |
| 34 | 0.01382 | 0.04348 | 32.61 | 21.97 | 171.3 | 1522 |
| 35 | 0.01296 | 0.05205 | 31.68 | 21.35 | 171.3 | 1543 |
| 36 | 0.01330 | 0.04607 | 31.52 | 21.24 | 171.3 | 1566 |
| 37 | 0.01280 | 0.04359 | 31.71 | 21.37 | 171.3 | 1589 |
| 38 | 0.01225 | 0.04631 | 31.51 | 21.24 | 171.3 | 1611 |
| 39 | 0.01214 | 0.04599 | 32 | 21.56 | 171.3 | 1634 |
| 40 | 0.01213 | 0.04441 | 30.91 | 20.83 | 171.3 | 1656 |
| 41 | 0.01152 | 0.04593 | 32.57 | 21.95 | 171.3 | 1679 |
| 42 | 0.01159 | 0.04376 | 30.75 | 20.72 | 171.3 | 1702 |
| 43 | 0.01094 | 0.05137 | 30.91 | 20.83 | 171.3 | 1723 |
| 44 | 0.01131 | 0.04816 | 31.03 | 20.91 | 171.3 | 1746 |
| 45 | 0.01072 | 0.04798 | 30.54 | 20.58 | 171.3 | 1768 |
| 46 | 0.01071 | 0.04329 | 31.98 | 21.55 | 171.3 | 1789 |
| 47 | 0.01023 | 0.04468 | 31.02 | 20.9 | 171.3 | 1813 |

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
        "best_val_kl": 0.03935740143060684,
        "best_epoch": 17,
        "val": {
          "KL": 0.0393574061560707,
          "MAE": 0.00998563736405518,
          "MSE": 0.0002563514475668823,
          "RMSE": 0.01601097896965961,
          "SpearmanR": 0.9389311814712783,
          "Wasserstein": 0.4297337896447771,
          "KSstat": 0.28403650508677436,
          "KL_batchmean_rows": 0.03935740143060684
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.0393574061560707,
              "MAE": 0.00998563736405518,
              "MSE": 0.0002563514475668823,
              "RMSE": 0.01601097896965961,
              "SpearmanR": 0.9389311814712783,
              "Wasserstein": 0.4297337896447771,
              "KSstat": 0.28403650508677436,
              "KL_batchmean_rows": 0.03935740143060684
            },
            "window_matched_kl": 0.03915762901306152
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.0427000255237617,
          "MAE": 0.010097325240259306,
          "MSE": 0.0002743171756301574,
          "RMSE": 0.016562523226554503,
          "SpearmanR": 0.9288026866705188,
          "Wasserstein": 0.43657837146984074,
          "KSstat": 0.27719487295825773,
          "KL_batchmean_rows": 0.04270002990961075
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.0427000255237617,
              "MAE": 0.010097325240259306,
              "MSE": 0.0002743171756301574,
              "RMSE": 0.016562523226554503,
              "SpearmanR": 0.9288026866705188,
              "Wasserstein": 0.43657837146984074,
              "KSstat": 0.27719487295825773,
              "KL_batchmean_rows": 0.04270002990961075
            },
            "window_matched_kl": 0.042704615741968155
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03731746971607208,
        "best_epoch": 21,
        "val": {
          "KL": 0.03731746538468392,
          "MAE": 0.00962723263388692,
          "MSE": 0.00024407032866970664,
          "RMSE": 0.015622750355481798,
          "SpearmanR": 0.9412618077792086,
          "Wasserstein": 0.41652334167425376,
          "KSstat": 0.2870474266906044,
          "KL_batchmean_rows": 0.03731746971607208
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03731746538468392,
              "MAE": 0.00962723263388692,
              "MSE": 0.00024407032866970664,
              "RMSE": 0.015622750355481798,
              "SpearmanR": 0.9412618077792086,
              "Wasserstein": 0.41652334167425376,
              "KSstat": 0.2870474266906044,
              "KL_batchmean_rows": 0.03731746971607208
            },
            "window_matched_kl": 0.03725603595376015
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03602702129497599,
          "MAE": 0.009462203811069794,
          "MSE": 0.00022736706423741846,
          "RMSE": 0.015078695707434992,
          "SpearmanR": 0.9342857447666361,
          "Wasserstein": 0.41746899093512513,
          "KSstat": 0.2804559891107078,
          "KL_batchmean_rows": 0.03602701798081398
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03602702129497599,
              "MAE": 0.009462203811069794,
              "MSE": 0.00022736706423741846,
              "RMSE": 0.015078695707434992,
              "SpearmanR": 0.9342857447666361,
              "Wasserstein": 0.41746899093512513,
              "KSstat": 0.2804559891107078,
              "KL_batchmean_rows": 0.03602701798081398
            },
            "window_matched_kl": 0.0359339639544487
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.037611283361911774,
        "best_epoch": 18,
        "val": {
          "KL": 0.037611285868240876,
          "MAE": 0.00963432525534421,
          "MSE": 0.0002453985656816095,
          "RMSE": 0.015665202382401877,
          "SpearmanR": 0.9406797341909897,
          "Wasserstein": 0.41800093775645075,
          "KSstat": 0.28551391382405744,
          "KL_batchmean_rows": 0.037611283361911774
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.037611285868240876,
              "MAE": 0.00963432525534421,
              "MSE": 0.0002453985656816095,
              "RMSE": 0.015665202382401877,
              "SpearmanR": 0.9406797341909897,
              "Wasserstein": 0.41800093775645075,
              "KSstat": 0.28551391382405744,
              "KL_batchmean_rows": 0.037611283361911774
            },
            "window_matched_kl": 0.03751813620328903
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04057766741735522,
          "MAE": 0.009766331531646088,
          "MSE": 0.0002585413197242281,
          "RMSE": 0.01607922012176673,
          "SpearmanR": 0.9294287527889186,
          "Wasserstein": 0.42983298444958623,
          "KSstat": 0.2783008166969147,
          "KL_batchmean_rows": 0.04057766869664192
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04057766741735522,
              "MAE": 0.009766331531646088,
              "MSE": 0.0002585413197242281,
              "RMSE": 0.01607922012176673,
              "SpearmanR": 0.9294287527889186,
              "Wasserstein": 0.42983298444958623,
              "KSstat": 0.2783008166969147,
              "KL_batchmean_rows": 0.04057766869664192
            },
            "window_matched_kl": 0.04060063138604164
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09533423851762254,
      "val_kl": 0.06940215826034546,
      "best_val_kl": 0.06940215826034546,
      "best_epoch": 1,
      "epoch_sec": 32.20896315574646,
      "ms_per_step": 21.704153069910014,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06717023998498917,
      "ema0.9999_mix50_val_kl": 0.06657686084508896,
      "mem_rss_mb": 751.5,
      "mem_peak_rss_mb": 751.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.053585998027775056,
      "val_kl": 0.08967448770999908,
      "best_val_kl": 0.06940215826034546,
      "best_epoch": 1,
      "epoch_sec": 33.103882789611816,
      "ms_per_step": 22.30719864529098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06132839620113373,
      "ema0.9999_mix50_val_kl": 0.06252678483724594,
      "mem_rss_mb": 778.9,
      "mem_peak_rss_mb": 778.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04983280171085983,
      "val_kl": 0.06349658221006393,
      "best_val_kl": 0.06349658221006393,
      "best_epoch": 3,
      "epoch_sec": 31.95608878135681,
      "ms_per_step": 21.533752548084106,
      "steps": 1484,
      "ema0.9999_val_kl": 0.056524913758039474,
      "ema0.9999_mix50_val_kl": 0.05479130893945694,
      "mem_rss_mb": 808.5,
      "mem_peak_rss_mb": 808.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04508560969276589,
      "val_kl": 0.0550805926322937,
      "best_val_kl": 0.0550805926322937,
      "best_epoch": 4,
      "epoch_sec": 31.563366889953613,
      "ms_per_step": 21.269115154955266,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05270370841026306,
      "ema0.9999_mix50_val_kl": 0.049881938844919205,
      "mem_rss_mb": 830.7,
      "mem_peak_rss_mb": 830.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04259549236921997,
      "val_kl": 0.04296114295721054,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.16500782966614,
      "ms_per_step": 21.674533577942142,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0496019683778286,
      "ema0.9999_mix50_val_kl": 0.04186678305268288,
      "swa5_val_kl": 0.04900874197483063,
      "mem_rss_mb": 857.2,
      "mem_peak_rss_mb": 857.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.0399798041597199,
      "val_kl": 0.05264217406511307,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.47871685028076,
      "ms_per_step": 21.88592779668515,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0472591258585453,
      "ema0.9999_mix50_val_kl": 0.046216145157814026,
      "swa5_val_kl": 0.0475308895111084,
      "mem_rss_mb": 884.9,
      "mem_peak_rss_mb": 884.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03927194646805276,
      "val_kl": 0.055210746824741364,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.79787230491638,
      "ms_per_step": 22.100992119215892,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045603666454553604,
      "ema0.9999_mix50_val_kl": 0.044986262917518616,
      "swa5_val_kl": 0.04487893730401993,
      "mem_rss_mb": 909.0,
      "mem_peak_rss_mb": 909.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03724229915821258,
      "val_kl": 0.04648468270897865,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.00170969963074,
      "ms_per_step": 21.564494406759255,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04410345107316971,
      "ema0.9999_mix50_val_kl": 0.04283395782113075,
      "swa5_val_kl": 0.04312532767653465,
      "mem_rss_mb": 933.5,
      "mem_peak_rss_mb": 933.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03581964637982249,
      "val_kl": 0.04568082466721535,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.2780978679657,
      "ms_per_step": 21.75073980321139,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04290522262454033,
      "ema0.9999_mix50_val_kl": 0.04237473011016846,
      "swa5_val_kl": 0.042031556367874146,
      "mem_rss_mb": 957.1,
      "mem_peak_rss_mb": 957.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03461938838752417,
      "val_kl": 0.04520943760871887,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.793177127838135,
      "ms_per_step": 22.0978282532602,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04195268452167511,
      "ema0.9999_mix50_val_kl": 0.040633492171764374,
      "swa5_val_kl": 0.04154779389500618,
      "mem_rss_mb": 977.1,
      "mem_peak_rss_mb": 977.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03338894962416489,
      "val_kl": 0.04713510349392891,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.864572048187256,
      "ms_per_step": 22.14593803786203,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041111890226602554,
      "ema0.9999_mix50_val_kl": 0.040812116116285324,
      "swa5_val_kl": 0.04064511880278587,
      "mem_rss_mb": 1001.1,
      "mem_peak_rss_mb": 1001.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03271290757174459,
      "val_kl": 0.046748820692300797,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 32.42602777481079,
      "ms_per_step": 21.85042302884824,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04035228490829468,
      "ema0.9999_mix50_val_kl": 0.04058106616139412,
      "swa5_val_kl": 0.039954740554094315,
      "mem_rss_mb": 1024.0,
      "mem_peak_rss_mb": 1024.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.031183384742243376,
      "val_kl": 0.04387112334370613,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 33.04963397979736,
      "ms_per_step": 22.27064284352922,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03973204270005226,
      "ema0.9999_mix50_val_kl": 0.03913063183426857,
      "swa5_val_kl": 0.039603643119335175,
      "mem_rss_mb": 1045.3,
      "mem_peak_rss_mb": 1045.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029579736231736115,
      "val_kl": 0.04368245601654053,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "epoch_sec": 33.12767171859741,
      "ms_per_step": 22.323228920887743,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03920911252498627,
      "ema0.9999_mix50_val_kl": 0.040017493069171906,
      "swa5_val_kl": 0.0397854708135128,
      "mem_rss_mb": 1067.0,
      "mem_peak_rss_mb": 1067.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028985999459608645,
      "val_kl": 0.03983646258711815,
      "best_val_kl": 0.03983646258711815,
      "best_epoch": 15,
      "epoch_sec": 33.16379380226135,
      "ms_per_step": 22.347569947615465,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038848668336868286,
      "ema0.9999_mix50_val_kl": 0.03784527629613876,
      "swa5_val_kl": 0.039413467049598694,
      "mem_rss_mb": 1090.8,
      "mem_peak_rss_mb": 1090.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028299104501732505,
      "val_kl": 0.040904536843299866,
      "best_val_kl": 0.03983646258711815,
      "best_epoch": 15,
      "epoch_sec": 32.28530931472778,
      "ms_per_step": 21.75559926868449,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03847873955965042,
      "ema0.9999_mix50_val_kl": 0.037794727832078934,
      "swa5_val_kl": 0.03854181990027428,
      "mem_rss_mb": 1112.8,
      "mem_peak_rss_mb": 1112.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027043243205993432,
      "val_kl": 0.03935740143060684,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.40566086769104,
      "ms_per_step": 21.836698697905014,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038170427083969116,
      "ema0.9999_mix50_val_kl": 0.036988869309425354,
      "swa5_val_kl": 0.03789537772536278,
      "mem_rss_mb": 1136.4,
      "mem_peak_rss_mb": 1136.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025459653443826592,
      "val_kl": 0.0445743091404438,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.14273691177368,
      "ms_per_step": 21.659526220871754,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037841085344552994,
      "ema0.9999_mix50_val_kl": 0.03818134218454361,
      "swa5_val_kl": 0.037611283361911774,
      "mem_rss_mb": 1158.5,
      "mem_peak_rss_mb": 1158.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02482824172104129,
      "val_kl": 0.045971617102622986,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.25278091430664,
      "ms_per_step": 21.733679861392616,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03762420639395714,
      "ema0.9999_mix50_val_kl": 0.03954409807920456,
      "swa5_val_kl": 0.038034938275814056,
      "mem_rss_mb": 1182.8,
      "mem_peak_rss_mb": 1182.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024114587062221228,
      "val_kl": 0.04332340881228447,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.739393949508667,
      "ms_per_step": 21.38773177190611,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03742481395602226,
      "ema0.9999_mix50_val_kl": 0.038388822227716446,
      "swa5_val_kl": 0.03830879181623459,
      "mem_rss_mb": 1206.9,
      "mem_peak_rss_mb": 1206.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023066984353831824,
      "val_kl": 0.05114496871829033,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.910590887069702,
      "ms_per_step": 21.50309358966961,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03731746971607208,
      "ema0.9999_mix50_val_kl": 0.0402742400765419,
      "swa5_val_kl": 0.0389726348221302,
      "mem_rss_mb": 1230.2,
      "mem_peak_rss_mb": 1230.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021471946008290752,
      "val_kl": 0.06041457876563072,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.01833128929138,
      "ms_per_step": 21.575694938875593,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03733883053064346,
      "ema0.9999_mix50_val_kl": 0.04233787953853607,
      "swa5_val_kl": 0.04033961892127991,
      "mem_rss_mb": 1251.8,
      "mem_peak_rss_mb": 1251.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020312906704190004,
      "val_kl": 0.049242716282606125,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.560440063476562,
      "ms_per_step": 21.26714289991682,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03748796880245209,
      "ema0.9999_mix50_val_kl": 0.040302179753780365,
      "swa5_val_kl": 0.041136234998703,
      "mem_rss_mb": 1274.4,
      "mem_peak_rss_mb": 1274.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019834068760980005,
      "val_kl": 0.04277179017663002,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.28394603729248,
      "ms_per_step": 21.75468061812162,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03768007829785347,
      "ema0.9999_mix50_val_kl": 0.03826824948191643,
      "swa5_val_kl": 0.04119393602013588,
      "mem_rss_mb": 1296.7,
      "mem_peak_rss_mb": 1296.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018684760445843995,
      "val_kl": 0.04269517958164215,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.41983890533447,
      "ms_per_step": 21.846252631627003,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03785449638962746,
      "ema0.9999_mix50_val_kl": 0.038467325270175934,
      "swa5_val_kl": 0.04125979170203209,
      "mem_rss_mb": 1320.7,
      "mem_peak_rss_mb": 1320.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018330994719802485,
      "val_kl": 0.04415412247180939,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.00125503540039,
      "ms_per_step": 21.564188029245546,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03797246143221855,
      "ema0.9999_mix50_val_kl": 0.03934267535805702,
      "swa5_val_kl": 0.041011299937963486,
      "mem_rss_mb": 1343.5,
      "mem_peak_rss_mb": 1343.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017004229182774347,
      "val_kl": 0.04455984756350517,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.826709032058716,
      "ms_per_step": 21.446569428610996,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0382072813808918,
      "ema0.9999_mix50_val_kl": 0.039957135915756226,
      "swa5_val_kl": 0.04061635956168175,
      "mem_rss_mb": 1364.1,
      "mem_peak_rss_mb": 1364.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016656254703111315,
      "val_kl": 0.0472254604101181,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.480628967285156,
      "ms_per_step": 21.887216285232586,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03850211948156357,
      "ema0.9999_mix50_val_kl": 0.040838006883859634,
      "swa5_val_kl": 0.04047524556517601,
      "mem_rss_mb": 1388.3,
      "mem_peak_rss_mb": 1388.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01636539625077419,
      "val_kl": 0.04975593835115433,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.6675341129303,
      "ms_per_step": 22.013163148874863,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03884115070104599,
      "ema0.9999_mix50_val_kl": 0.04207202047109604,
      "swa5_val_kl": 0.04108591005206108,
      "mem_rss_mb": 1410.2,
      "mem_peak_rss_mb": 1410.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015624857457038873,
      "val_kl": 0.04628732055425644,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.318302869796753,
      "ms_per_step": 21.1039776750652,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039176590740680695,
      "ema0.9999_mix50_val_kl": 0.04092555120587349,
      "swa5_val_kl": 0.04183794558048248,
      "mem_rss_mb": 1431.4,
      "mem_peak_rss_mb": 1431.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015685539607558658,
      "val_kl": 0.045007940381765366,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.02385091781616,
      "ms_per_step": 21.57941436510523,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039423760026693344,
      "ema0.9999_mix50_val_kl": 0.04087706655263901,
      "swa5_val_kl": 0.04169445484876633,
      "mem_rss_mb": 1453.7,
      "mem_peak_rss_mb": 1453.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014086855104742,
      "val_kl": 0.045515961945056915,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.15556287765503,
      "ms_per_step": 21.668169055023604,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03963727504014969,
      "ema0.9999_mix50_val_kl": 0.041635774075984955,
      "swa5_val_kl": 0.04202662408351898,
      "mem_rss_mb": 1476.2,
      "mem_peak_rss_mb": 1476.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014299886180223218,
      "val_kl": 0.049756307154893875,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.811410903930664,
      "ms_per_step": 21.43626071693441,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039993707090616226,
      "ema0.9999_mix50_val_kl": 0.043158773332834244,
      "swa5_val_kl": 0.04275975748896599,
      "mem_rss_mb": 1498.2,
      "mem_peak_rss_mb": 1498.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013818254631083599,
      "val_kl": 0.04347923770546913,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.6063129901886,
      "ms_per_step": 21.97190902303814,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040335457772016525,
      "ema0.9999_mix50_val_kl": 0.04125388339161873,
      "swa5_val_kl": 0.04283956065773964,
      "mem_rss_mb": 1521.6,
      "mem_peak_rss_mb": 1521.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.012961241702053067,
      "val_kl": 0.05205473303794861,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.677412271499634,
      "ms_per_step": 21.34596514251997,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040614690631628036,
      "ema0.9999_mix50_val_kl": 0.04464375227689743,
      "swa5_val_kl": 0.04377458617091179,
      "mem_rss_mb": 1543.0,
      "mem_peak_rss_mb": 1543.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013303938618490005,
      "val_kl": 0.046071138232946396,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.515699863433838,
      "ms_per_step": 21.236994517138704,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040877245366573334,
      "ema0.9999_mix50_val_kl": 0.042397625744342804,
      "swa5_val_kl": 0.04398984834551811,
      "mem_rss_mb": 1566.0,
      "mem_peak_rss_mb": 1566.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012795654845520517,
      "val_kl": 0.0435943678021431,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.707207918167114,
      "ms_per_step": 21.36604307154118,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04106418043375015,
      "ema0.9999_mix50_val_kl": 0.0414007231593132,
      "swa5_val_kl": 0.04346409812569618,
      "mem_rss_mb": 1589.4,
      "mem_peak_rss_mb": 1589.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012249645181041255,
      "val_kl": 0.046309713274240494,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.512890100479126,
      "ms_per_step": 21.235101145875422,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041167426854372025,
      "ema0.9999_mix50_val_kl": 0.04197778180241585,
      "swa5_val_kl": 0.04283633828163147,
      "mem_rss_mb": 1611.3,
      "mem_peak_rss_mb": 1611.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012139627328202085,
      "val_kl": 0.04598626121878624,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.996214151382446,
      "ms_per_step": 21.56079120713103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041257426142692566,
      "ema0.9999_mix50_val_kl": 0.042961426079273224,
      "swa5_val_kl": 0.04310349375009537,
      "mem_rss_mb": 1634.2,
      "mem_peak_rss_mb": 1634.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012129528592056451,
      "val_kl": 0.0444137342274189,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 30.906868934631348,
      "ms_per_step": 20.826731088026513,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04148305952548981,
      "ema0.9999_mix50_val_kl": 0.04221615567803383,
      "swa5_val_kl": 0.042445577681064606,
      "mem_rss_mb": 1655.5,
      "mem_peak_rss_mb": 1655.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011522830338532282,
      "val_kl": 0.04593275487422943,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 32.574568033218384,
      "ms_per_step": 21.95051754259999,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04172024875879288,
      "ema0.9999_mix50_val_kl": 0.043197717517614365,
      "swa5_val_kl": 0.04240303486585617,
      "mem_rss_mb": 1679.1,
      "mem_peak_rss_mb": 1679.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011591747105033651,
      "val_kl": 0.04376331716775894,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 30.746484994888306,
      "ms_per_step": 20.71865565693282,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04200955480337143,
      "ema0.9999_mix50_val_kl": 0.04196809232234955,
      "swa5_val_kl": 0.042635831981897354,
      "mem_rss_mb": 1701.6,
      "mem_peak_rss_mb": 1701.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.010944173530271599,
      "val_kl": 0.0513659343123436,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 30.910895109176636,
      "ms_per_step": 20.829444143650026,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04222335293889046,
      "ema0.9999_mix50_val_kl": 0.04585045576095581,
      "swa5_val_kl": 0.043611299246549606,
      "mem_rss_mb": 1723.0,
      "mem_peak_rss_mb": 1723.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011307657729154059,
      "val_kl": 0.048159826546907425,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.034137725830078,
      "ms_per_step": 20.91249172899601,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04252852872014046,
      "ema0.9999_mix50_val_kl": 0.044012393802404404,
      "swa5_val_kl": 0.04377160221338272,
      "mem_rss_mb": 1745.8,
      "mem_peak_rss_mb": 1745.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010716522858008306,
      "val_kl": 0.047975439578294754,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 30.537979125976562,
      "ms_per_step": 20.578153049849437,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04261903092265129,
      "ema0.9999_mix50_val_kl": 0.0445626825094223,
      "swa5_val_kl": 0.044476885348558426,
      "mem_rss_mb": 1768.1,
      "mem_peak_rss_mb": 1768.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010710195235876555,
      "val_kl": 0.043291155248880386,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.982878923416138,
      "ms_per_step": 21.551805204458315,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04262566193938255,
      "ema0.9999_mix50_val_kl": 0.04195195436477661,
      "swa5_val_kl": 0.04359940066933632,
      "mem_rss_mb": 1789.0,
      "mem_peak_rss_mb": 1789.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010230778741561652,
      "val_kl": 0.044680263847112656,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "epoch_sec": 31.018550872802734,
      "ms_per_step": 20.90198845876195,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042710091918706894,
      "ema0.9999_mix50_val_kl": 0.042649440467357635,
      "swa5_val_kl": 0.043621402233839035,
      "mem_rss_mb": 1813.3,
      "mem_peak_rss_mb": 1813.3,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1579.1265721321106,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1813 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.55,
      "used_gb": 6.86,
      "percent": 65.3
    },
    "epoch_sec_median": 32.02385091781616,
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
  "run_id": "az_soffritto_ema_10f_s42",
  "arch": "soffritto_ema_swa",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_10f_s42/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 10f seed 42: raw best val 0.03936@ep17; ema0.9999 val 0.03732@ep21 test 0.03603; swa5 val 0.03761@ep18 test 0.04058

