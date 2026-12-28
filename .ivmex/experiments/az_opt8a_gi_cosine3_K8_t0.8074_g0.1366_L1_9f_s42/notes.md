# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42

- **created_at:** 2026-12-28T01:44:35+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 9f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2224.5880992412567 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1323 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.89, "used_gb": 4.53, "percent": 50.7}, "epoch_sec_median": 46.18663191795349, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09488 | 0.06913 | 42.38 | 28.56 | 171.3 | 879.8 |
| 2 | 0.05395 | 0.07202 | 43.8 | 29.52 | 171.3 | 857.1 |
| 3 | 0.04973 | 0.05798 | 45.66 | 30.77 | 171.3 | 698.2 |
| 4 | 0.04545 | 0.04931 | 44.05 | 29.69 | 171.3 | 695.9 |
| 5 | 0.04230 | 0.04482 | 43.99 | 29.65 | 171.3 | 699.8 |
| 6 | 0.03988 | 0.05365 | 44.29 | 29.85 | 171.3 | 706.9 |
| 7 | 0.03934 | 0.04891 | 44.66 | 30.1 | 171.3 | 682.3 |
| 8 | 0.03759 | 0.04928 | 44.89 | 30.25 | 171.3 | 675.4 |
| 9 | 0.03612 | 0.05117 | 45.22 | 30.47 | 171.3 | 678 |
| 10 | 0.03487 | 0.04294 | 45.41 | 30.6 | 171.3 | 699.8 |
| 11 | 0.03439 | 0.05335 | 45.5 | 30.66 | 171.3 | 725.5 |
| 12 | 0.03249 | 0.04566 | 45.95 | 30.96 | 171.3 | 736.7 |
| 13 | 0.03210 | 0.04641 | 46.26 | 31.17 | 171.3 | 735.6 |
| 14 | 0.03079 | 0.04597 | 46.19 | 31.12 | 171.3 | 741.8 |
| 15 | 0.02982 | 0.04197 | 47.01 | 31.68 | 171.3 | 734.6 |
| 16 | 0.02852 | 0.05416 | 47.04 | 31.7 | 171.3 | 736.5 |
| 17 | 0.02771 | 0.03878 | 47.1 | 31.74 | 171.3 | 739.9 |
| 18 | 0.02668 | 0.04208 | 47.55 | 32.04 | 171.3 | 726.2 |
| 19 | 0.02550 | 0.04564 | 48.05 | 32.38 | 171.3 | 688 |
| 20 | 0.02517 | 0.04831 | 48.43 | 32.64 | 171.3 | 648.8 |
| 21 | 0.02338 | 0.05824 | 48.75 | 32.85 | 171.3 | 675 |
| 22 | 0.02313 | 0.04991 | 48.91 | 32.96 | 171.3 | 689.5 |
| 23 | 0.02189 | 0.04541 | 48.89 | 32.95 | 171.3 | 705.2 |
| 24 | 0.02032 | 0.04486 | 49.41 | 33.3 | 171.3 | 717 |
| 25 | 0.02019 | 0.04675 | 49.41 | 33.29 | 171.3 | 719.2 |
| 26 | 0.01924 | 0.04543 | 49.97 | 33.67 | 171.3 | 704.1 |
| 27 | 0.01838 | 0.05179 | 50.13 | 33.78 | 171.3 | 691.9 |
| 28 | 0.01736 | 0.04996 | 50.44 | 33.99 | 171.3 | 696.8 |
| 29 | 0.01691 | 0.04977 | 51.06 | 34.41 | 171.3 | 707 |
| 30 | 0.01606 | 0.04524 | 51.96 | 35.01 | 171.3 | 682.8 |
| 31 | 0.01615 | 0.04682 | 51.71 | 34.84 | 171.3 | 679.8 |
| 32 | 0.01519 | 0.04668 | 46.87 | 31.58 | 171.3 | 653.1 |
| 33 | 0.01490 | 0.05041 | 45.34 | 30.56 | 171.3 | 650.2 |
| 34 | 0.01475 | 0.04783 | 45.6 | 30.73 | 171.3 | 648.5 |
| 35 | 0.01384 | 0.05627 | 45.69 | 30.79 | 171.3 | 624.7 |
| 36 | 0.01388 | 0.04831 | 45.62 | 30.74 | 171.3 | 616.1 |
| 37 | 0.01323 | 0.04904 | 46.01 | 31 | 171.3 | 595.3 |
| 38 | 0.01261 | 0.04563 | 46.07 | 31.04 | 171.3 | 604.5 |
| 39 | 0.01266 | 0.04755 | 46.29 | 31.2 | 171.3 | 583.4 |
| 40 | 0.01252 | 0.04702 | 46.33 | 31.22 | 171.3 | 562.9 |
| 41 | 0.01223 | 0.04733 | 46.51 | 31.34 | 171.3 | 547.3 |
| 42 | 0.01206 | 0.05103 | 46.75 | 31.5 | 171.3 | 561.7 |
| 43 | 0.01160 | 0.04894 | 45.62 | 30.74 | 171.3 | 580.8 |
| 44 | 0.01214 | 0.04689 | 41.57 | 28.01 | 171.3 | 605.6 |
| 45 | 0.01106 | 0.04749 | 41.71 | 28.11 | 171.3 | 630.8 |
| 46 | 0.01096 | 0.04781 | 39.72 | 26.77 | 171.3 | 659.1 |
| 47 | 0.01092 | 0.04252 | 29.76 | 20.06 | 171.3 | 686.7 |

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
        "best_val_kl": 0.03877600282430649,
        "best_epoch": 17,
        "val": {
          "KL": 0.03877599949461963,
          "MAE": 0.010027204908266746,
          "MSE": 0.0002508944778166776,
          "RMSE": 0.015839648917090228,
          "SpearmanR": 0.937991537152395,
          "Wasserstein": 0.4325134113519119,
          "KSstat": 0.28697262118491923,
          "KL_batchmean_rows": 0.03877600282430649
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03877599949461963,
              "MAE": 0.010027204908266746,
              "MSE": 0.0002508944778166776,
              "RMSE": 0.015839648917090228,
              "SpearmanR": 0.937991537152395,
              "Wasserstein": 0.4325134113519119,
              "KSstat": 0.28697262118491923,
              "KL_batchmean_rows": 0.03877600282430649
            },
            "window_matched_kl": 0.03862471878528595
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04112505799942827,
          "MAE": 0.009902203067120873,
          "MSE": 0.00026267191858186223,
          "RMSE": 0.016207156400240674,
          "SpearmanR": 0.9291581576686611,
          "Wasserstein": 0.43297321328315985,
          "KSstat": 0.2805127041742287,
          "KL_batchmean_rows": 0.04112505912780762
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04112505799942827,
              "MAE": 0.009902203067120873,
              "MSE": 0.00026267191858186223,
              "RMSE": 0.016207156400240674,
              "SpearmanR": 0.9291581576686611,
              "Wasserstein": 0.43297321328315985,
              "KSstat": 0.2805127041742287,
              "KL_batchmean_rows": 0.04112505912780762
            },
            "window_matched_kl": 0.04102575406432152
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03730962797999382,
        "best_epoch": 23,
        "val": {
          "KL": 0.03730963065722086,
          "MAE": 0.009726333311297125,
          "MSE": 0.00023926268414812987,
          "RMSE": 0.015468118313102271,
          "SpearmanR": 0.9411731283641375,
          "Wasserstein": 0.42339511455947293,
          "KSstat": 0.28715963494913227,
          "KL_batchmean_rows": 0.03730962797999382
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03730963065722086,
              "MAE": 0.009726333311297125,
              "MSE": 0.00023926268414812987,
              "RMSE": 0.015468118313102271,
              "SpearmanR": 0.9411731283641375,
              "Wasserstein": 0.42339511455947293,
              "KSstat": 0.28715963494913227,
              "KL_batchmean_rows": 0.03730962797999382
            },
            "window_matched_kl": 0.03722596541047096
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03705933270169988,
          "MAE": 0.009468187500194953,
          "MSE": 0.00023156768027477115,
          "RMSE": 0.015217348003997646,
          "SpearmanR": 0.9316999657195693,
          "Wasserstein": 0.4223771506075626,
          "KSstat": 0.2796619782214156,
          "KL_batchmean_rows": 0.03705933317542076
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03705933270169988,
              "MAE": 0.009468187500194953,
              "MSE": 0.00023156768027477115,
              "RMSE": 0.015217348003997646,
              "SpearmanR": 0.9316999657195693,
              "Wasserstein": 0.4223771506075626,
              "KSstat": 0.2796619782214156,
              "KL_batchmean_rows": 0.03705933317542076
            },
            "window_matched_kl": 0.036996569484472275
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09488285332918167,
      "train_loss": 0.09488289627928119,
      "train_aux": NaN,
      "val_kl": 0.06913494318723679,
      "best_val_kl": 0.06913494318723679,
      "best_epoch": 1,
      "epoch_sec": 42.38011384010315,
      "ms_per_step": 28.558028194139588,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06269776821136475,
      "mem_rss_mb": 879.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05395081639289856,
      "train_loss": 0.05395080631807964,
      "train_aux": NaN,
      "val_kl": 0.07201623916625977,
      "best_val_kl": 0.06913494318723679,
      "best_epoch": 1,
      "epoch_sec": 43.80139088630676,
      "ms_per_step": 29.51576205276736,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0584435872733593,
      "mem_rss_mb": 857.1,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.049734123051166534,
      "train_loss": 0.04973405830975177,
      "train_aux": NaN,
      "val_kl": 0.057978760451078415,
      "best_val_kl": 0.057978760451078415,
      "best_epoch": 3,
      "epoch_sec": 45.661930084228516,
      "ms_per_step": 30.76949466592218,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05436878278851509,
      "mem_rss_mb": 698.2,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.045451290905475616,
      "train_loss": 0.045451303829918355,
      "train_aux": NaN,
      "val_kl": 0.049306344240903854,
      "best_val_kl": 0.049306344240903854,
      "best_epoch": 4,
      "epoch_sec": 44.05377411842346,
      "ms_per_step": 29.685831616188317,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05109485238790512,
      "mem_rss_mb": 695.9,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.0423046313226223,
      "train_loss": 0.042304641784805294,
      "train_aux": NaN,
      "val_kl": 0.04482237622141838,
      "best_val_kl": 0.04482237622141838,
      "best_epoch": 5,
      "epoch_sec": 43.99414396286011,
      "ms_per_step": 29.64564957066045,
      "steps": 1484,
      "ema0.9999_val_kl": 0.048451971262693405,
      "mem_rss_mb": 699.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.03988396376371384,
      "train_loss": 0.039883958884062404,
      "train_aux": NaN,
      "val_kl": 0.05365211144089699,
      "best_val_kl": 0.04482237622141838,
      "best_epoch": 5,
      "epoch_sec": 44.290854692459106,
      "ms_per_step": 29.845589415403712,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046384554356336594,
      "mem_rss_mb": 706.9,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03933632746338844,
      "train_loss": 0.039336331066598215,
      "train_aux": NaN,
      "val_kl": 0.04891390725970268,
      "best_val_kl": 0.04482237622141838,
      "best_epoch": 5,
      "epoch_sec": 44.66267275810242,
      "ms_per_step": 30.096140672575753,
      "steps": 1484,
      "ema0.9999_val_kl": 0.044943917542696,
      "mem_rss_mb": 682.3,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03759120777249336,
      "train_loss": 0.03759122613967658,
      "train_aux": NaN,
      "val_kl": 0.04928039759397507,
      "best_val_kl": 0.04482237622141838,
      "best_epoch": 5,
      "epoch_sec": 44.887173891067505,
      "ms_per_step": 30.24742175947945,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04372715950012207,
      "mem_rss_mb": 675.4,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03612199053168297,
      "train_loss": 0.03612198415795519,
      "train_aux": NaN,
      "val_kl": 0.05116690322756767,
      "best_val_kl": 0.04482237622141838,
      "best_epoch": 5,
      "epoch_sec": 45.21732711791992,
      "ms_per_step": 30.469896979730407,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04279696196317673,
      "mem_rss_mb": 678.0,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03487369045615196,
      "train_loss": 0.03487369735005324,
      "train_aux": NaN,
      "val_kl": 0.042940668761730194,
      "best_val_kl": 0.042940668761730194,
      "best_epoch": 10,
      "epoch_sec": 45.4118378162384,
      "ms_per_step": 30.600968878866848,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041999008506536484,
      "mem_rss_mb": 699.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03439236432313919,
      "train_loss": 0.03439236562800057,
      "train_aux": NaN,
      "val_kl": 0.05335481837391853,
      "best_val_kl": 0.042940668761730194,
      "best_epoch": 10,
      "epoch_sec": 45.49582886695862,
      "ms_per_step": 30.65756662193977,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04130028188228607,
      "mem_rss_mb": 725.5,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03248560428619385,
      "train_loss": 0.03248558345483784,
      "train_aux": NaN,
      "val_kl": 0.04566079378128052,
      "best_val_kl": 0.042940668761730194,
      "best_epoch": 10,
      "epoch_sec": 45.94728112220764,
      "ms_per_step": 30.96177973194585,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04064471274614334,
      "mem_rss_mb": 736.7,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.032101597636938095,
      "train_loss": 0.03210160480278903,
      "train_aux": NaN,
      "val_kl": 0.04640955850481987,
      "best_val_kl": 0.042940668761730194,
      "best_epoch": 10,
      "epoch_sec": 46.26268005371094,
      "ms_per_step": 31.174312704656966,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04002534598112106,
      "mem_rss_mb": 735.6,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030792612582445145,
      "train_loss": 0.030792616235197124,
      "train_aux": NaN,
      "val_kl": 0.045968011021614075,
      "best_val_kl": 0.042940668761730194,
      "best_epoch": 10,
      "epoch_sec": 46.18663191795349,
      "ms_per_step": 31.12306733015734,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039534781128168106,
      "mem_rss_mb": 741.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.02982250414788723,
      "train_loss": 0.029822529741074147,
      "train_aux": NaN,
      "val_kl": 0.04197175055742264,
      "best_val_kl": 0.04197175055742264,
      "best_epoch": 15,
      "epoch_sec": 47.01232171058655,
      "ms_per_step": 31.6794620691284,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03905491530895233,
      "mem_rss_mb": 734.6,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02852034941315651,
      "train_loss": 0.02852035505258667,
      "train_aux": NaN,
      "val_kl": 0.05415522679686546,
      "best_val_kl": 0.04197175055742264,
      "best_epoch": 15,
      "epoch_sec": 47.040704011917114,
      "ms_per_step": 31.698587609108568,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03862442448735237,
      "mem_rss_mb": 736.5,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027706582099199295,
      "train_loss": 0.027706606029961018,
      "train_aux": NaN,
      "val_kl": 0.03877600282430649,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 47.101142168045044,
      "ms_per_step": 31.739314129410406,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03829755634069443,
      "mem_rss_mb": 739.9,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02667911723256111,
      "train_loss": 0.026679123371515606,
      "train_aux": NaN,
      "val_kl": 0.042083319276571274,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 47.55378603935242,
      "ms_per_step": 32.04433021519705,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037935223430395126,
      "mem_rss_mb": 726.2,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.025504842400550842,
      "train_loss": 0.025504834476577847,
      "train_aux": NaN,
      "val_kl": 0.04563816636800766,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 48.05176496505737,
      "ms_per_step": 32.379895529014405,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037703704088926315,
      "mem_rss_mb": 688.0,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.025167353451251984,
      "train_loss": 0.025167364917690317,
      "train_aux": NaN,
      "val_kl": 0.04830756410956383,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 48.43262696266174,
      "ms_per_step": 32.63654107996074,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037497151643037796,
      "mem_rss_mb": 648.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023383742198348045,
      "train_loss": 0.023383760199763008,
      "train_aux": NaN,
      "val_kl": 0.058238063007593155,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 48.751112937927246,
      "ms_per_step": 32.85115427084046,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03738464415073395,
      "mem_rss_mb": 675.0,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.02312585711479187,
      "train_loss": 0.023125849387508557,
      "train_aux": NaN,
      "val_kl": 0.049905650317668915,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 48.90642595291138,
      "ms_per_step": 32.95581263673273,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037354420870542526,
      "mem_rss_mb": 689.5,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.021891450509428978,
      "train_loss": 0.021891450925725555,
      "train_aux": NaN,
      "val_kl": 0.045414458960294724,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 48.891680002212524,
      "ms_per_step": 32.94587601227259,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03730962797999382,
      "mem_rss_mb": 705.2,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.020323820412158966,
      "train_loss": 0.02032384183782429,
      "train_aux": NaN,
      "val_kl": 0.044858578592538834,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 49.413196086883545,
      "ms_per_step": 33.29730194533931,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037426404654979706,
      "mem_rss_mb": 717.0,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.020193353295326233,
      "train_loss": 0.020193349958741127,
      "train_aux": NaN,
      "val_kl": 0.04674693942070007,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 49.408570289611816,
      "ms_per_step": 33.29418483127481,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03770071268081665,
      "mem_rss_mb": 719.2,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.019236648455262184,
      "train_loss": 0.019236638944143705,
      "train_aux": NaN,
      "val_kl": 0.04542853310704231,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 49.968698024749756,
      "ms_per_step": 33.67162939673164,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038088757544755936,
      "mem_rss_mb": 704.1,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018376309424638748,
      "train_loss": 0.01837629887752202,
      "train_aux": NaN,
      "val_kl": 0.05179294943809509,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 50.13231015205383,
      "ms_per_step": 33.781880156370505,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038544028997421265,
      "mem_rss_mb": 691.9,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.01735607534646988,
      "train_loss": 0.01735608269278897,
      "train_aux": NaN,
      "val_kl": 0.04995768517255783,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 50.4390389919281,
      "ms_per_step": 33.9885707492777,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03899097442626953,
      "mem_rss_mb": 696.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016911936923861504,
      "train_loss": 0.01691191694391364,
      "train_aux": NaN,
      "val_kl": 0.04976934939622879,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 51.064563035964966,
      "ms_per_step": 34.410082908332186,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03950418159365654,
      "mem_rss_mb": 707.0,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.01605621539056301,
      "train_loss": 0.016056212404392412,
      "train_aux": NaN,
      "val_kl": 0.045236848294734955,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 51.959733963012695,
      "ms_per_step": 35.013297818741705,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04004418104887009,
      "mem_rss_mb": 682.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.016152398660779,
      "train_loss": 0.016152388767246714,
      "train_aux": NaN,
      "val_kl": 0.046817462891340256,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 51.705490827560425,
      "ms_per_step": 34.84197495118627,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04041875898838043,
      "mem_rss_mb": 679.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015193920582532883,
      "train_loss": 0.015193916996106721,
      "train_aux": NaN,
      "val_kl": 0.04668065905570984,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.87178897857666,
      "ms_per_step": 31.584763462652734,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04071803018450737,
      "mem_rss_mb": 653.1,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014900059439241886,
      "train_loss": 0.014900049211773006,
      "train_aux": NaN,
      "val_kl": 0.05041107162833214,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 45.34497308731079,
      "ms_per_step": 30.55591178390215,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04124594107270241,
      "mem_rss_mb": 650.2,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014749376103281975,
      "train_loss": 0.014749368160671485,
      "train_aux": NaN,
      "val_kl": 0.04782775789499283,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 45.5984468460083,
      "ms_per_step": 30.726716203509636,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04154016822576523,
      "mem_rss_mb": 648.5,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013837270438671112,
      "train_loss": 0.013837271248268158,
      "train_aux": NaN,
      "val_kl": 0.05626806616783142,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 45.688676834106445,
      "ms_per_step": 30.78751808228197,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041894152760505676,
      "mem_rss_mb": 624.7,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013877891935408115,
      "train_loss": 0.013877911111922126,
      "train_aux": NaN,
      "val_kl": 0.04831470549106598,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 45.61827111244202,
      "ms_per_step": 30.740074873613217,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04224395379424095,
      "mem_rss_mb": 616.1,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.01322586927562952,
      "train_loss": 0.013225848784629684,
      "train_aux": NaN,
      "val_kl": 0.049042023718357086,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.008947134017944,
      "ms_per_step": 31.00333364826007,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04268282651901245,
      "mem_rss_mb": 595.3,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012609291821718216,
      "train_loss": 0.012609278833760076,
      "train_aux": NaN,
      "val_kl": 0.045634955167770386,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.06501007080078,
      "ms_per_step": 31.041111907547695,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04273737594485283,
      "mem_rss_mb": 604.5,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012659402564167976,
      "train_loss": 0.012659405054324795,
      "train_aux": NaN,
      "val_kl": 0.04754725471138954,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.294052839279175,
      "ms_per_step": 31.195453395740685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042775508016347885,
      "mem_rss_mb": 583.4,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01251700334250927,
      "train_loss": 0.01251699320451023,
      "train_aux": NaN,
      "val_kl": 0.047018878161907196,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.32789087295532,
      "ms_per_step": 31.21825530522596,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042913082987070084,
      "mem_rss_mb": 562.9,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012228067964315414,
      "train_loss": 0.012228071436944378,
      "train_aux": NaN,
      "val_kl": 0.04732795059680939,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.50530934333801,
      "ms_per_step": 31.337809530551223,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04300694540143013,
      "mem_rss_mb": 547.3,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.01206373143941164,
      "train_loss": 0.012063722996586538,
      "train_aux": NaN,
      "val_kl": 0.05103139951825142,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 46.751824140548706,
      "ms_per_step": 31.503924623011258,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043185751885175705,
      "mem_rss_mb": 561.7,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.0116006163880229,
      "train_loss": 0.011600624118363158,
      "train_aux": NaN,
      "val_kl": 0.04893854632973671,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 45.6240451335907,
      "ms_per_step": 30.743965723443868,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043319497257471085,
      "mem_rss_mb": 580.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.012139903381466866,
      "train_loss": 0.012139901974335923,
      "train_aux": NaN,
      "val_kl": 0.04689079895615578,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 41.565234899520874,
      "ms_per_step": 28.008918395903553,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04345639795064926,
      "mem_rss_mb": 605.6,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011064192280173302,
      "train_loss": 0.01106418600679217,
      "train_aux": NaN,
      "val_kl": 0.04749459773302078,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 41.71463203430176,
      "ms_per_step": 28.109590319610348,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043473318219184875,
      "mem_rss_mb": 630.8,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010957347229123116,
      "train_loss": 0.01095734954264775,
      "train_aux": NaN,
      "val_kl": 0.04781295359134674,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 39.7246949672699,
      "ms_per_step": 26.76866237686651,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043552231043577194,
      "mem_rss_mb": 659.1,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010921836830675602,
      "train_loss": 0.010921837682103471,
      "train_aux": NaN,
      "val_kl": 0.04252292588353157,
      "best_val_kl": 0.03877600282430649,
      "best_epoch": 17,
      "epoch_sec": 29.764186143875122,
      "ms_per_step": 20.05672920746302,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043678950518369675,
      "mem_rss_mb": 686.7,
      "mem_peak_rss_mb": 1323.2,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2224.5880992412567,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1323 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 7.89,
      "used_gb": 4.53,
      "percent": 50.7
    },
    "epoch_sec_median": 46.18663191795349,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "SoffrittoBiLSTM(enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "params_graph": 0,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "loss": {
      "variant": "none",
      "eps": 0.0,
      "lam": 0.0,
      "sinkhorn_tau": 0.1,
      "sinkhorn_iters": 40
    },
    "graph": {
      "mode": "input",
      "K": 8,
      "kernel": "cosine3",
      "tau": 0.8074,
      "gate": 0.1366,
      "layers": 2,
      "learn_gate": false,
      "topo_hic_col": "HiC"
    },
    "ema": {
      "decay": 0.9999,
      "warmup_epochs": 1.0
    },
    "topology_stats": {
      "topo_col": "HiC",
      "rows": 52770,
      "masked_bins": 1109
    }
  },
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2",
  "loss": {
    "variant": "none",
    "eps": 0.0,
    "lam": 0.0,
    "sinkhorn_tau": 0.1,
    "sinkhorn_iters": 40
  },
  "graph": {
    "mode": "input",
    "K": 8,
    "kernel": "cosine3",
    "tau": 0.8074,
    "gate": 0.1366,
    "layers": 2,
    "learn_gate": false,
    "topo_hic_col": "HiC"
  },
  "primary_arm": "raw",
  "val_only": false
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s42/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 9f seed 42: raw best val 0.03878@ep17; ema0.9999 val 0.03731@ep23 test 0.03706

