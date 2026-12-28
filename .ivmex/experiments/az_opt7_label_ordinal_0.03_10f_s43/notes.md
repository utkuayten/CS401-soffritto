# Run az_opt7_label_ordinal_0.03_10f_s43

- **created_at:** 2026-12-28T00:17:00+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_label_ordinal_0.03_10f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "label_ordinal_e0.03", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_label_ordinal_0.03_10f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "label_ordinal"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt7_label_ordinal_0.03_10f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant label_ordinal --eps 0.03 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + label_ordinal {'"'"'variant'"'"': '"'"'label_ordinal'"'"', '"'"'eps'"'"': 0.03} on 10f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 label_ordinal`
- duration: 2070.4158725738525 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 946 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.06, "used_gb": 4.62, "percent": 55.9}, "epoch_sec_median": 45.239707946777344, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10064 | 0.05149 | 41.1 | 27.69 | 171.3 | 850 |
| 2 | 0.05432 | 0.05698 | 42.92 | 28.92 | 171.3 | 878.2 |
| 3 | 0.04846 | 0.05107 | 43.19 | 29.11 | 171.3 | 903.5 |
| 4 | 0.04490 | 0.04472 | 43.57 | 29.36 | 171.3 | 928.6 |
| 5 | 0.04201 | 0.04402 | 43.81 | 29.52 | 171.3 | 912 |
| 6 | 0.04033 | 0.04595 | 45.29 | 30.52 | 171.3 | 910.1 |
| 7 | 0.03840 | 0.04246 | 44.24 | 29.81 | 171.3 | 933.8 |
| 8 | 0.03689 | 0.04260 | 43.87 | 29.56 | 171.3 | 945.2 |
| 9 | 0.03493 | 0.05004 | 44.22 | 29.8 | 171.3 | 924.1 |
| 10 | 0.03519 | 0.04649 | 44.74 | 30.15 | 171.3 | 925.7 |
| 11 | 0.03352 | 0.04042 | 45.12 | 30.4 | 171.3 | 907.4 |
| 12 | 0.03252 | 0.04135 | 46.2 | 31.13 | 171.3 | 886.6 |
| 13 | 0.03213 | 0.04080 | 38.72 | 26.09 | 171.3 | 765.8 |
| 14 | 0.03070 | 0.04242 | 42.2 | 28.44 | 171.3 | 791.1 |
| 15 | 0.02855 | 0.04025 | 44.2 | 29.79 | 171.3 | 719.5 |
| 16 | 0.02823 | 0.04090 | 44.67 | 30.1 | 171.3 | 661.1 |
| 17 | 0.02755 | 0.04496 | 44.73 | 30.14 | 171.3 | 575.4 |
| 18 | 0.02693 | 0.04521 | 44.39 | 29.91 | 171.3 | 531.7 |
| 19 | 0.02473 | 0.04612 | 44.58 | 30.04 | 171.3 | 539.7 |
| 20 | 0.02475 | 0.04454 | 45.11 | 30.4 | 171.3 | 514.3 |
| 21 | 0.02292 | 0.04536 | 45.51 | 30.66 | 171.3 | 514.8 |
| 22 | 0.02212 | 0.04408 | 45.24 | 30.48 | 171.3 | 528.1 |
| 23 | 0.02113 | 0.04096 | 45.2 | 30.46 | 171.3 | 531.2 |
| 24 | 0.02035 | 0.04416 | 45.78 | 30.85 | 171.3 | 503.4 |
| 25 | 0.01939 | 0.04244 | 45.47 | 30.64 | 171.3 | 517.8 |
| 26 | 0.01863 | 0.04673 | 46.66 | 31.44 | 171.3 | 515.8 |
| 27 | 0.01784 | 0.04331 | 46.58 | 31.39 | 171.3 | 505.4 |
| 28 | 0.01813 | 0.04806 | 47.77 | 32.19 | 171.3 | 515.5 |
| 29 | 0.01706 | 0.04499 | 48.06 | 32.38 | 171.3 | 514.3 |
| 30 | 0.01611 | 0.04398 | 48.47 | 32.66 | 171.3 | 517.2 |
| 31 | 0.01556 | 0.04478 | 48.39 | 32.61 | 171.3 | 517.3 |
| 32 | 0.01553 | 0.04681 | 48.52 | 32.7 | 171.3 | 489 |
| 33 | 0.01458 | 0.04764 | 48.7 | 32.82 | 171.3 | 511.8 |
| 34 | 0.01396 | 0.04610 | 48.19 | 32.47 | 171.3 | 533.5 |
| 35 | 0.01396 | 0.04437 | 47.57 | 32.05 | 171.3 | 539.3 |
| 36 | 0.01365 | 0.04537 | 48.27 | 32.52 | 171.3 | 548.8 |
| 37 | 0.01337 | 0.04725 | 48.55 | 32.71 | 171.3 | 469.8 |
| 38 | 0.01311 | 0.04440 | 48.75 | 32.85 | 171.3 | 480.8 |
| 39 | 0.01252 | 0.04555 | 48.97 | 33 | 171.3 | 469.8 |
| 40 | 0.01212 | 0.04596 | 49.23 | 33.17 | 171.3 | 491.6 |
| 41 | 0.01248 | 0.04859 | 50.34 | 33.92 | 171.3 | 478.5 |
| 42 | 0.01207 | 0.04502 | 45.78 | 30.85 | 171.3 | 486 |
| 43 | 0.01157 | 0.05347 | 37 | 24.93 | 171.3 | 511.7 |
| 44 | 0.01157 | 0.04496 | 30.09 | 20.27 | 171.3 | 573.2 |
| 45 | 0.01289 | 0.04457 | 29.18 | 19.66 | 171.3 | 597.8 |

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
        "best_val_kl": 0.04024529084563255,
        "best_epoch": 15,
        "val": {
          "KL": 0.04024528350850313,
          "MAE": 0.010162118388358045,
          "MSE": 0.00026954247125108113,
          "RMSE": 0.016417748665730057,
          "SpearmanR": 0.9397885199495304,
          "Wasserstein": 0.4317807129649748,
          "KSstat": 0.2850837821663674,
          "KL_batchmean_rows": 0.04024529084563255
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04024528350850313,
              "MAE": 0.010162118388358045,
              "MSE": 0.00026954247125108113,
              "RMSE": 0.016417748665730057,
              "SpearmanR": 0.9397885199495304,
              "Wasserstein": 0.4317807129649748,
              "KSstat": 0.2850837821663674,
              "KL_batchmean_rows": 0.04024529084563255
            },
            "window_matched_kl": 0.04025344178080559
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03915763195547921,
          "MAE": 0.00989508706538302,
          "MSE": 0.00024695344864217924,
          "RMSE": 0.015714752579731546,
          "SpearmanR": 0.9324878633015891,
          "Wasserstein": 0.43482523284825547,
          "KSstat": 0.27847096188747733,
          "KL_batchmean_rows": 0.03915763273835182
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03915763195547921,
              "MAE": 0.00989508706538302,
              "MSE": 0.00024695344864217924,
              "RMSE": 0.015714752579731546,
              "SpearmanR": 0.9324878633015891,
              "Wasserstein": 0.43482523284825547,
              "KSstat": 0.27847096188747733,
              "KL_batchmean_rows": 0.03915763273835182
            },
            "window_matched_kl": 0.039247967302799225
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.036802444607019424,
        "best_epoch": 21,
        "val": {
          "KL": 0.03680244620302612,
          "MAE": 0.009568087564519002,
          "MSE": 0.00023738962241180278,
          "RMSE": 0.015407453469402489,
          "SpearmanR": 0.9421347600152765,
          "Wasserstein": 0.4131727518110875,
          "KSstat": 0.287140933572711,
          "KL_batchmean_rows": 0.036802444607019424
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03680244620302612,
              "MAE": 0.009568087564519002,
              "MSE": 0.00023738962241180278,
              "RMSE": 0.015407453469402489,
              "SpearmanR": 0.9421347600152765,
              "Wasserstein": 0.4131727518110875,
              "KSstat": 0.287140933572711,
              "KL_batchmean_rows": 0.036802444607019424
            },
            "window_matched_kl": 0.03677279129624367
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03463734258157725,
          "MAE": 0.009272513895392609,
          "MSE": 0.00021704161494458206,
          "RMSE": 0.014732332298199835,
          "SpearmanR": 0.9352230831657925,
          "Wasserstein": 0.412446213622296,
          "KSstat": 0.2807679219600726,
          "KL_batchmean_rows": 0.034637339413166046
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03463734258157725,
              "MAE": 0.009272513895392609,
              "MSE": 0.00021704161494458206,
              "RMSE": 0.014732332298199835,
              "SpearmanR": 0.9352230831657925,
              "Wasserstein": 0.412446213622296,
              "KSstat": 0.2807679219600726,
              "KL_batchmean_rows": 0.034637339413166046
            },
            "window_matched_kl": 0.034604378044605255
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.100644052028656,
      "train_loss": 0.09967707857802144,
      "train_aux": NaN,
      "val_kl": 0.05149310827255249,
      "best_val_kl": 0.05149310827255249,
      "best_epoch": 1,
      "epoch_sec": 41.09721899032593,
      "ms_per_step": 27.693543794020165,
      "steps": 1484,
      "ema0.9999_val_kl": 0.053097646683454514,
      "mem_rss_mb": 850.0,
      "mem_peak_rss_mb": 850.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054321300238370895,
      "train_loss": 0.05361074426520543,
      "train_aux": NaN,
      "val_kl": 0.056977368891239166,
      "best_val_kl": 0.05149310827255249,
      "best_epoch": 1,
      "epoch_sec": 42.917256116867065,
      "ms_per_step": 28.919983906244653,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050900835543870926,
      "mem_rss_mb": 878.2,
      "mem_peak_rss_mb": 878.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04845855012536049,
      "train_loss": 0.047800818195894004,
      "train_aux": NaN,
      "val_kl": 0.05106860399246216,
      "best_val_kl": 0.05106860399246216,
      "best_epoch": 3,
      "epoch_sec": 43.19423007965088,
      "ms_per_step": 29.10662404289143,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04896312206983566,
      "mem_rss_mb": 903.5,
      "mem_peak_rss_mb": 903.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.0448988638818264,
      "train_loss": 0.044274088251935975,
      "train_aux": NaN,
      "val_kl": 0.04472007602453232,
      "best_val_kl": 0.04472007602453232,
      "best_epoch": 4,
      "epoch_sec": 43.57176399230957,
      "ms_per_step": 29.36102694899567,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04741242900490761,
      "mem_rss_mb": 928.6,
      "mem_peak_rss_mb": 928.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04200880229473114,
      "train_loss": 0.04141523803487521,
      "train_aux": NaN,
      "val_kl": 0.0440230630338192,
      "best_val_kl": 0.0440230630338192,
      "best_epoch": 5,
      "epoch_sec": 43.805310010910034,
      "ms_per_step": 29.518402972311343,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04618892818689346,
      "mem_rss_mb": 912.0,
      "mem_peak_rss_mb": 943.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04033183678984642,
      "train_loss": 0.0397479404389401,
      "train_aux": NaN,
      "val_kl": 0.0459522120654583,
      "best_val_kl": 0.0440230630338192,
      "best_epoch": 5,
      "epoch_sec": 45.29082775115967,
      "ms_per_step": 30.51942570832862,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045146744698286057,
      "mem_rss_mb": 910.1,
      "mem_peak_rss_mb": 943.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.038398049771785736,
      "train_loss": 0.037835543105089776,
      "train_aux": NaN,
      "val_kl": 0.042456772178411484,
      "best_val_kl": 0.042456772178411484,
      "best_epoch": 7,
      "epoch_sec": 44.23501896858215,
      "ms_per_step": 29.80796426454323,
      "steps": 1484,
      "ema0.9999_val_kl": 0.044209837913513184,
      "mem_rss_mb": 933.8,
      "mem_peak_rss_mb": 943.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.036889344453811646,
      "train_loss": 0.03634146871150154,
      "train_aux": NaN,
      "val_kl": 0.04260309785604477,
      "best_val_kl": 0.042456772178411484,
      "best_epoch": 7,
      "epoch_sec": 43.868536949157715,
      "ms_per_step": 29.56100872584752,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04327256605029106,
      "mem_rss_mb": 945.2,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.034928858280181885,
      "train_loss": 0.034398765217915656,
      "train_aux": NaN,
      "val_kl": 0.050037942826747894,
      "best_val_kl": 0.042456772178411484,
      "best_epoch": 7,
      "epoch_sec": 44.22262907028198,
      "ms_per_step": 29.799615276470337,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04247705265879631,
      "mem_rss_mb": 924.1,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.0351870134472847,
      "train_loss": 0.034653305245673754,
      "train_aux": NaN,
      "val_kl": 0.04648888111114502,
      "best_val_kl": 0.042456772178411484,
      "best_epoch": 7,
      "epoch_sec": 44.73523712158203,
      "ms_per_step": 30.145038491632096,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041741371154785156,
      "mem_rss_mb": 925.7,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03351837024092674,
      "train_loss": 0.03299815199369416,
      "train_aux": NaN,
      "val_kl": 0.04041742905974388,
      "best_val_kl": 0.04041742905974388,
      "best_epoch": 11,
      "epoch_sec": 45.120457887649536,
      "ms_per_step": 30.40462121809268,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0410630889236927,
      "mem_rss_mb": 907.4,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03252079710364342,
      "train_loss": 0.0320141907695137,
      "train_aux": NaN,
      "val_kl": 0.04135200008749962,
      "best_val_kl": 0.04041742905974388,
      "best_epoch": 11,
      "epoch_sec": 46.199010133743286,
      "ms_per_step": 31.131408445918655,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04034379497170448,
      "mem_rss_mb": 886.6,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03213246166706085,
      "train_loss": 0.03162449884580371,
      "train_aux": NaN,
      "val_kl": 0.04079985246062279,
      "best_val_kl": 0.04041742905974388,
      "best_epoch": 11,
      "epoch_sec": 38.71568298339844,
      "ms_per_step": 26.08873516401512,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03968871012330055,
      "mem_rss_mb": 765.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.03070129081606865,
      "train_loss": 0.030209087208489287,
      "train_aux": NaN,
      "val_kl": 0.04242275655269623,
      "best_val_kl": 0.04041742905974388,
      "best_epoch": 11,
      "epoch_sec": 42.19878888130188,
      "ms_per_step": 28.435841564219597,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039065368473529816,
      "mem_rss_mb": 791.1,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028546443209052086,
      "train_loss": 0.028072880696041285,
      "train_aux": NaN,
      "val_kl": 0.04024529084563255,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 44.20485305786133,
      "ms_per_step": 29.787636831442942,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03853711858391762,
      "mem_rss_mb": 719.5,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028233347460627556,
      "train_loss": 0.027763545045164567,
      "train_aux": NaN,
      "val_kl": 0.040899019688367844,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 44.66953492164612,
      "ms_per_step": 30.100764771998733,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03801204636693001,
      "mem_rss_mb": 661.1,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027554284781217575,
      "train_loss": 0.027092075844608394,
      "train_aux": NaN,
      "val_kl": 0.04495844617486,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 44.729653120040894,
      "ms_per_step": 30.141275687359094,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03757569566369057,
      "mem_rss_mb": 575.4,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.026932772248983383,
      "train_loss": 0.026476780259128568,
      "train_aux": NaN,
      "val_kl": 0.04520917683839798,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 44.39367699623108,
      "ms_per_step": 29.914876682096416,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03721889853477478,
      "mem_rss_mb": 531.7,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024725861847400665,
      "train_loss": 0.024285979280895566,
      "train_aux": NaN,
      "val_kl": 0.0461195670068264,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 44.57754182815552,
      "ms_per_step": 30.038774816816385,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03699881583452225,
      "mem_rss_mb": 539.7,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024750184267759323,
      "train_loss": 0.02431347971325874,
      "train_aux": NaN,
      "val_kl": 0.044535767287015915,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.113523960113525,
      "ms_per_step": 30.399948760184316,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03690798953175545,
      "mem_rss_mb": 514.3,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02291950210928917,
      "train_loss": 0.02249653033652953,
      "train_aux": NaN,
      "val_kl": 0.04536395147442818,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.5061891078949,
      "ms_per_step": 30.664547916371223,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036802444607019424,
      "mem_rss_mb": 514.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.022120440378785133,
      "train_loss": 0.021707019068240452,
      "train_aux": NaN,
      "val_kl": 0.04408007860183716,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.239707946777344,
      "ms_per_step": 30.48497840079336,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03681125491857529,
      "mem_rss_mb": 528.1,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02112860046327114,
      "train_loss": 0.020719989636332082,
      "train_aux": NaN,
      "val_kl": 0.04095590487122536,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.201172828674316,
      "ms_per_step": 30.459011340077033,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036914147436618805,
      "mem_rss_mb": 531.2,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02034785784780979,
      "train_loss": 0.019945788095245644,
      "train_aux": NaN,
      "val_kl": 0.04415855184197426,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.78033423423767,
      "ms_per_step": 30.849281829001125,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037114378064870834,
      "mem_rss_mb": 503.4,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.01938503049314022,
      "train_loss": 0.018992127901890064,
      "train_aux": NaN,
      "val_kl": 0.04244071990251541,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.46878504753113,
      "ms_per_step": 30.639343023942807,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03733016923069954,
      "mem_rss_mb": 517.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018629953265190125,
      "train_loss": 0.018241905829434177,
      "train_aux": NaN,
      "val_kl": 0.04672706872224808,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 46.66125702857971,
      "ms_per_step": 31.442895571819214,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03759966790676117,
      "mem_rss_mb": 515.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017838777974247932,
      "train_loss": 0.01745945860730454,
      "train_aux": NaN,
      "val_kl": 0.04331215098500252,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 46.5753858089447,
      "ms_per_step": 31.38503086856112,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037888459861278534,
      "mem_rss_mb": 505.4,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.018127238377928734,
      "train_loss": 0.01774798222387891,
      "train_aux": NaN,
      "val_kl": 0.04806431382894516,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 47.76608633995056,
      "ms_per_step": 32.18738971694782,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03818921372294426,
      "mem_rss_mb": 515.5,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.017060894519090652,
      "train_loss": 0.016690552928378673,
      "train_aux": NaN,
      "val_kl": 0.04499175399541855,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.05596971511841,
      "ms_per_step": 32.3827289185434,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03849631920456886,
      "mem_rss_mb": 514.3,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.0161068644374609,
      "train_loss": 0.01574416228084562,
      "train_aux": NaN,
      "val_kl": 0.04398001357913017,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.471784353256226,
      "ms_per_step": 32.662927461762955,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03882482275366783,
      "mem_rss_mb": 517.2,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015563574619591236,
      "train_loss": 0.015206103106680757,
      "train_aux": NaN,
      "val_kl": 0.04478006064891815,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.39212393760681,
      "ms_per_step": 32.60924793639273,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0392853319644928,
      "mem_rss_mb": 517.3,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015527928248047829,
      "train_loss": 0.015168860491426255,
      "train_aux": NaN,
      "val_kl": 0.046810247004032135,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.52362275123596,
      "ms_per_step": 32.69785899678973,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039640456438064575,
      "mem_rss_mb": 489.0,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014582308940589428,
      "train_loss": 0.014235774181168025,
      "train_aux": NaN,
      "val_kl": 0.04763759672641754,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.69799304008484,
      "ms_per_step": 32.81535919143183,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03985339030623436,
      "mem_rss_mb": 511.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013964287005364895,
      "train_loss": 0.01362126421281446,
      "train_aux": NaN,
      "val_kl": 0.04610354080796242,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.18922996520996,
      "ms_per_step": 32.472526930734475,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04013849422335625,
      "mem_rss_mb": 533.5,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.01396299060434103,
      "train_loss": 0.013622950868793332,
      "train_aux": NaN,
      "val_kl": 0.04436632990837097,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 47.56520080566406,
      "ms_per_step": 32.05202210624263,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04023667424917221,
      "mem_rss_mb": 539.3,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013646059669554234,
      "train_loss": 0.013310386566070509,
      "train_aux": NaN,
      "val_kl": 0.04536622390151024,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.26590943336487,
      "ms_per_step": 32.524197731377946,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040364764630794525,
      "mem_rss_mb": 548.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.013374267145991325,
      "train_loss": 0.013040603941368321,
      "train_aux": NaN,
      "val_kl": 0.04724970832467079,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.54842495918274,
      "ms_per_step": 32.71457207492098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040488116443157196,
      "mem_rss_mb": 469.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013114916160702705,
      "train_loss": 0.012781734428945226,
      "train_aux": NaN,
      "val_kl": 0.04439631104469299,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.749932050704956,
      "ms_per_step": 32.8503585247338,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04054421931505203,
      "mem_rss_mb": 480.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012524987570941448,
      "train_loss": 0.012199008688143683,
      "train_aux": NaN,
      "val_kl": 0.045545220375061035,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 48.971551179885864,
      "ms_per_step": 32.99969756056999,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04063170775771141,
      "mem_rss_mb": 469.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012116282247006893,
      "train_loss": 0.01179670584570705,
      "train_aux": NaN,
      "val_kl": 0.045963600277900696,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 49.22683024406433,
      "ms_per_step": 33.17171849330481,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04078221321105957,
      "mem_rss_mb": 491.6,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012476141564548016,
      "train_loss": 0.012151615982868917,
      "train_aux": NaN,
      "val_kl": 0.04858589917421341,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 50.33986687660217,
      "ms_per_step": 33.92174317830335,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04081784933805466,
      "mem_rss_mb": 478.5,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.01206749863922596,
      "train_loss": 0.011749826581119723,
      "train_aux": NaN,
      "val_kl": 0.04501741752028465,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 45.779271841049194,
      "ms_per_step": 30.84856593062614,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04094066470861435,
      "mem_rss_mb": 486.0,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011568908579647541,
      "train_loss": 0.011254357514444369,
      "train_aux": NaN,
      "val_kl": 0.05347052216529846,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 36.99860215187073,
      "ms_per_step": 24.93167260907731,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04107110947370529,
      "mem_rss_mb": 511.7,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011567947454750538,
      "train_loss": 0.011255763242960218,
      "train_aux": NaN,
      "val_kl": 0.044957954436540604,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 30.085873126983643,
      "ms_per_step": 20.273499411714045,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04109995439648628,
      "mem_rss_mb": 573.2,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.01288642268627882,
      "train_loss": 0.01255824057887098,
      "train_aux": NaN,
      "val_kl": 0.04457258805632591,
      "best_val_kl": 0.04024529084563255,
      "best_epoch": 15,
      "epoch_sec": 29.178290843963623,
      "ms_per_step": 19.661921053883844,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04115203022956848,
      "mem_rss_mb": 597.8,
      "mem_peak_rss_mb": 946.1,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2070.4158725738525,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 946 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 7.06,
      "used_gb": 4.62,
      "percent": 55.9
    },
    "epoch_sec_median": 45.239707946777344,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "SoffrittoBiLSTM(enc_in=10)",
    "params_total": 338960,
    "params_trainable": 338960,
    "params_graph": 0,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "loss": {
      "variant": "label_ordinal",
      "eps": 0.03,
      "lam": 0.0,
      "sinkhorn_tau": 0.1,
      "sinkhorn_iters": 40
    },
    "graph": {
      "mode": "none",
      "K": 8,
      "kernel": "gauss",
      "tau": 0.5,
      "gate": 0.5,
      "layers": 1,
      "learn_gate": false,
      "topo_hic_col": null
    },
    "ema": {
      "decay": 0.9999,
      "warmup_epochs": 1.0
    },
    "topology_stats": null
  },
  "run_id": "az_opt7_label_ordinal_0.03_10f_s43",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 43,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "label_ordinal_e0.03",
  "loss": {
    "variant": "label_ordinal",
    "eps": 0.03,
    "lam": 0.0,
    "sinkhorn_tau": 0.1,
    "sinkhorn_iters": 40
  },
  "graph": {
    "mode": "none",
    "K": 8,
    "kernel": "gauss",
    "tau": 0.5,
    "gate": 0.5,
    "layers": 1,
    "learn_gate": false,
    "topo_hic_col": null
  },
  "primary_arm": "raw",
  "val_only": false
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s43/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[label_ordinal_e0.03] 10f seed 43: raw best val 0.04025@ep15; ema0.9999 val 0.03680@ep21 test 0.03464

