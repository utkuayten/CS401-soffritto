# Run az_opt7_entropy_0.002_9f_s44

- **created_at:** 2026-12-27T23:39:54+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_9f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_9f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_9f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 9f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 2163.9464559555054 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 854 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 3.68, "used_gb": 6.22, "percent": 77.0}, "epoch_sec_median": 45.793591022491455, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09502 | 0.05332 | 42.67 | 28.76 | 172.5 | 800 |
| 2 | 0.05338 | 0.04861 | 52.29 | 35.23 | 172.5 | 439.5 |
| 3 | 0.04802 | 0.06584 | 50.76 | 34.21 | 172.5 | 446.6 |
| 4 | 0.04355 | 0.05616 | 50.55 | 34.07 | 172.5 | 469.9 |
| 5 | 0.04277 | 0.04272 | 51 | 34.37 | 172.5 | 485.9 |
| 6 | 0.04051 | 0.04351 | 51.7 | 34.84 | 172.5 | 508 |
| 7 | 0.03888 | 0.04238 | 52.38 | 35.3 | 172.5 | 520.7 |
| 8 | 0.03747 | 0.04852 | 52.45 | 35.34 | 172.5 | 513.5 |
| 9 | 0.03485 | 0.04404 | 52.89 | 35.64 | 172.5 | 520.8 |
| 10 | 0.03419 | 0.04184 | 53.01 | 35.72 | 172.5 | 537.9 |
| 11 | 0.03354 | 0.04347 | 53.02 | 35.73 | 172.5 | 546.9 |
| 12 | 0.03201 | 0.04022 | 60.44 | 40.73 | 172.5 | 359.8 |
| 13 | 0.03094 | 0.04481 | 68.32 | 46.04 | 172.5 | 397.6 |
| 14 | 0.03024 | 0.05031 | 68.19 | 45.95 | 172.5 | 478.1 |
| 15 | 0.02911 | 0.04702 | 68.4 | 46.09 | 172.5 | 450.2 |
| 16 | 0.02724 | 0.04327 | 68.16 | 45.93 | 172.5 | 435.6 |
| 17 | 0.02650 | 0.04533 | 65.97 | 44.46 | 172.5 | 445 |
| 18 | 0.02552 | 0.04311 | 55.2 | 37.2 | 172.5 | 479.8 |
| 19 | 0.02467 | 0.04494 | 52.76 | 35.56 | 172.5 | 509.6 |
| 20 | 0.02364 | 0.05194 | 46.12 | 31.08 | 172.5 | 564.9 |
| 21 | 0.02294 | 0.04282 | 44.24 | 29.81 | 172.5 | 588.5 |
| 22 | 0.02208 | 0.04404 | 43.69 | 29.44 | 172.5 | 612.6 |
| 23 | 0.02070 | 0.04318 | 43.69 | 29.44 | 172.5 | 636.8 |
| 24 | 0.02017 | 0.05308 | 44.19 | 29.78 | 172.5 | 663.3 |
| 25 | 0.01915 | 0.05121 | 44.1 | 29.72 | 172.5 | 688.1 |
| 26 | 0.01845 | 0.05039 | 44.12 | 29.73 | 172.5 | 711.4 |
| 27 | 0.01783 | 0.04956 | 44.61 | 30.06 | 172.5 | 735.7 |
| 28 | 0.01719 | 0.04561 | 44.77 | 30.17 | 172.5 | 759.4 |
| 29 | 0.01633 | 0.04951 | 45.18 | 30.44 | 172.5 | 784.2 |
| 30 | 0.01581 | 0.04958 | 45.06 | 30.36 | 172.5 | 808 |
| 31 | 0.01482 | 0.04907 | 44.78 | 30.18 | 172.5 | 830.8 |
| 32 | 0.01498 | 0.05232 | 44.39 | 29.92 | 172.5 | 852.5 |
| 33 | 0.01467 | 0.04652 | 44.39 | 29.91 | 172.5 | 853 |
| 34 | 0.01381 | 0.04637 | 44.5 | 29.99 | 172.5 | 845.8 |
| 35 | 0.01351 | 0.04536 | 44.49 | 29.98 | 172.5 | 806.5 |
| 36 | 0.01315 | 0.04788 | 44.86 | 30.23 | 172.5 | 731.6 |
| 37 | 0.01276 | 0.04433 | 45.42 | 30.61 | 172.5 | 710.9 |
| 38 | 0.01280 | 0.04696 | 45.05 | 30.36 | 172.5 | 732.1 |
| 39 | 0.01261 | 0.04455 | 45.11 | 30.4 | 172.5 | 740.1 |
| 40 | 0.01229 | 0.05228 | 45.38 | 30.58 | 172.5 | 754.7 |
| 41 | 0.01177 | 0.04742 | 45.79 | 30.86 | 172.5 | 726.7 |
| 42 | 0.01170 | 0.04936 | 45.96 | 30.97 | 172.5 | 719.3 |

## Metrics

```json
{
  "final": {
    "best_epoch": 12,
    "epochs_run": 42,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.04022165387868881,
        "best_epoch": 12,
        "val": {
          "KL": 0.040221653072994516,
          "MAE": 0.010238753179194036,
          "MSE": 0.00026543136772769676,
          "RMSE": 0.01629206456308398,
          "SpearmanR": 0.9392690409668562,
          "Wasserstein": 0.4401200046907641,
          "KSstat": 0.2885996409335727,
          "KL_batchmean_rows": 0.04022165387868881
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.040221653072994516,
              "MAE": 0.010238753179194036,
              "MSE": 0.00026543136772769676,
              "RMSE": 0.01629206456308398,
              "SpearmanR": 0.9392690409668562,
              "Wasserstein": 0.4401200046907641,
              "KSstat": 0.2885996409335727,
              "KL_batchmean_rows": 0.04022165387868881
            },
            "window_matched_kl": 0.04014303535223007
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04317379927991915,
          "MAE": 0.010272299521210016,
          "MSE": 0.00027380657261314134,
          "RMSE": 0.016547101637844053,
          "SpearmanR": 0.9243508421490235,
          "Wasserstein": 0.4609421580776699,
          "KSstat": 0.28107985480943737,
          "KL_batchmean_rows": 0.04317380115389824
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04317379927991915,
              "MAE": 0.010272299521210016,
              "MSE": 0.00027380657261314134,
              "RMSE": 0.016547101637844053,
              "SpearmanR": 0.9243508421490235,
              "Wasserstein": 0.4609421580776699,
              "KSstat": 0.28107985480943737,
              "KL_batchmean_rows": 0.04317380115389824
            },
            "window_matched_kl": 0.04327469691634178
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03802385553717613,
        "best_epoch": 19,
        "val": {
          "KL": 0.038023855763331844,
          "MAE": 0.009836452137663567,
          "MSE": 0.00024677612471177046,
          "RMSE": 0.0157091096091335,
          "SpearmanR": 0.9407693730363721,
          "Wasserstein": 0.42447406248010155,
          "KSstat": 0.2880385996409336,
          "KL_batchmean_rows": 0.03802385553717613
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038023855763331844,
              "MAE": 0.009836452137663567,
              "MSE": 0.00024677612471177046,
              "RMSE": 0.0157091096091335,
              "SpearmanR": 0.9407693730363721,
              "Wasserstein": 0.42447406248010155,
              "KSstat": 0.2880385996409336,
              "KL_batchmean_rows": 0.03802385553717613
            },
            "window_matched_kl": 0.0380084365606308
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.0357152936541806,
          "MAE": 0.009386611445150248,
          "MSE": 0.00022306137251158924,
          "RMSE": 0.014935239285381043,
          "SpearmanR": 0.9333930385443829,
          "Wasserstein": 0.4192027970939005,
          "KSstat": 0.2798888384754991,
          "KL_batchmean_rows": 0.035715293139219284
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.0357152936541806,
              "MAE": 0.009386611445150248,
              "MSE": 0.00022306137251158924,
              "RMSE": 0.014935239285381043,
              "SpearmanR": 0.9333930385443829,
              "Wasserstein": 0.4192027970939005,
              "KSstat": 0.2798888384754991,
              "KL_batchmean_rows": 0.035715293139219284
            },
            "window_matched_kl": 0.03559916093945503
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09501930326223373,
      "train_loss": 0.09951935666108194,
      "train_aux": 2.25003719329834,
      "val_kl": 0.05331742390990257,
      "best_val_kl": 0.05331742390990257,
      "best_epoch": 1,
      "epoch_sec": 42.673216104507446,
      "ms_per_step": 28.75553645856297,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05789024755358696,
      "mem_rss_mb": 800.0,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 2,
      "train_kl": 0.05337949097156525,
      "train_loss": 0.057784423824573425,
      "train_aux": 2.2024788856506348,
      "val_kl": 0.048611149191856384,
      "best_val_kl": 0.048611149191856384,
      "best_epoch": 2,
      "epoch_sec": 52.28826689720154,
      "ms_per_step": 35.23468119757516,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0546562559902668,
      "mem_rss_mb": 439.5,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 3,
      "train_kl": 0.04802270606160164,
      "train_loss": 0.052416346686730925,
      "train_aux": 2.1968321800231934,
      "val_kl": 0.06583800166845322,
      "best_val_kl": 0.048611149191856384,
      "best_epoch": 2,
      "epoch_sec": 50.76169419288635,
      "ms_per_step": 34.205993391432855,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05155980959534645,
      "mem_rss_mb": 446.6,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 4,
      "train_kl": 0.04354533925652504,
      "train_loss": 0.047932360744719356,
      "train_aux": 2.1935031414031982,
      "val_kl": 0.05615958943963051,
      "best_val_kl": 0.048611149191856384,
      "best_epoch": 2,
      "epoch_sec": 50.553062200546265,
      "ms_per_step": 34.06540579551635,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04895225167274475,
      "mem_rss_mb": 469.9,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 5,
      "train_kl": 0.04277075082063675,
      "train_loss": 0.047155048961951815,
      "train_aux": 2.1921470165252686,
      "val_kl": 0.042717963457107544,
      "best_val_kl": 0.042717963457107544,
      "best_epoch": 5,
      "epoch_sec": 50.998327016830444,
      "ms_per_step": 34.36544947225771,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04691338166594505,
      "mem_rss_mb": 485.9,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 6,
      "train_kl": 0.040510062128305435,
      "train_loss": 0.044890013436937624,
      "train_aux": 2.1899752616882324,
      "val_kl": 0.043511342257261276,
      "best_val_kl": 0.042717963457107544,
      "best_epoch": 5,
      "epoch_sec": 51.699591875076294,
      "ms_per_step": 34.83799991581961,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0452638678252697,
      "mem_rss_mb": 508.0,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 7,
      "train_kl": 0.03888055682182312,
      "train_loss": 0.04325760390322663,
      "train_aux": 2.1885111331939697,
      "val_kl": 0.04238191619515419,
      "best_val_kl": 0.04238191619515419,
      "best_epoch": 7,
      "epoch_sec": 52.38339686393738,
      "ms_per_step": 35.29878494874487,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04396294429898262,
      "mem_rss_mb": 520.7,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 8,
      "train_kl": 0.03747453913092613,
      "train_loss": 0.04184878598323549,
      "train_aux": 2.187119245529175,
      "val_kl": 0.04852469637989998,
      "best_val_kl": 0.04238191619515419,
      "best_epoch": 7,
      "epoch_sec": 52.45153284072876,
      "ms_per_step": 35.34469867973636,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04288886860013008,
      "mem_rss_mb": 513.5,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 9,
      "train_kl": 0.034851767122745514,
      "train_loss": 0.0392212422852294,
      "train_aux": 2.1847336292266846,
      "val_kl": 0.04404164478182793,
      "best_val_kl": 0.04238191619515419,
      "best_epoch": 7,
      "epoch_sec": 52.8875093460083,
      "ms_per_step": 35.63848338679804,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04206239804625511,
      "mem_rss_mb": 520.8,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 10,
      "train_kl": 0.034185390919446945,
      "train_loss": 0.03855359184629352,
      "train_aux": 2.184088945388794,
      "val_kl": 0.04184417426586151,
      "best_val_kl": 0.04184417426586151,
      "best_epoch": 10,
      "epoch_sec": 53.01111102104187,
      "ms_per_step": 35.72177292523037,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041388291865587234,
      "mem_rss_mb": 537.9,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 11,
      "train_kl": 0.03354278579354286,
      "train_loss": 0.03790962509864174,
      "train_aux": 2.183413505554199,
      "val_kl": 0.04347463324666023,
      "best_val_kl": 0.04184417426586151,
      "best_epoch": 10,
      "epoch_sec": 53.02026009559631,
      "ms_per_step": 35.727938069808836,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040771547704935074,
      "mem_rss_mb": 546.9,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 12,
      "train_kl": 0.03200525790452957,
      "train_loss": 0.03636930930354801,
      "train_aux": 2.182030439376831,
      "val_kl": 0.04022165387868881,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 60.44010901451111,
      "ms_per_step": 40.727836263147644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0402461513876915,
      "mem_rss_mb": 359.8,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 13,
      "train_kl": 0.030937379226088524,
      "train_loss": 0.035299165859791,
      "train_aux": 2.1808924674987793,
      "val_kl": 0.04481199383735657,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 68.32297921180725,
      "ms_per_step": 46.039743404182786,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0396420955657959,
      "mem_rss_mb": 397.6,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 14,
      "train_kl": 0.030237862840294838,
      "train_loss": 0.03459765164692869,
      "train_aux": 2.179900884628296,
      "val_kl": 0.050308648496866226,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 68.18745589256287,
      "ms_per_step": 45.94842041277821,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039150118827819824,
      "mem_rss_mb": 478.1,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 15,
      "train_kl": 0.02911115624010563,
      "train_loss": 0.033470185306159105,
      "train_aux": 2.1794986724853516,
      "val_kl": 0.047016583383083344,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 68.40453290939331,
      "ms_per_step": 46.09469872600627,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03873106464743614,
      "mem_rss_mb": 450.2,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 16,
      "train_kl": 0.027237407863140106,
      "train_loss": 0.03159215364279851,
      "train_aux": 2.1773838996887207,
      "val_kl": 0.043268200010061264,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 68.15867495536804,
      "ms_per_step": 45.92902625024801,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03839561343193054,
      "mem_rss_mb": 435.6,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 17,
      "train_kl": 0.026501083746552467,
      "train_loss": 0.03085399560757648,
      "train_aux": 2.176466226577759,
      "val_kl": 0.04532929137349129,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 65.97285676002502,
      "ms_per_step": 44.456102938022255,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03817977383732796,
      "mem_rss_mb": 445.0,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 18,
      "train_kl": 0.02552131935954094,
      "train_loss": 0.029873066087487733,
      "train_aux": 2.175861358642578,
      "val_kl": 0.043107978999614716,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 55.198885917663574,
      "ms_per_step": 37.19601476931508,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038036033511161804,
      "mem_rss_mb": 479.8,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 19,
      "train_kl": 0.02466840296983719,
      "train_loss": 0.029018625832788348,
      "train_aux": 2.175107479095459,
      "val_kl": 0.044943682849407196,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 52.76464796066284,
      "ms_per_step": 35.55569269586445,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03802385553717613,
      "mem_rss_mb": 509.6,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 20,
      "train_kl": 0.023635203018784523,
      "train_loss": 0.027983268971470642,
      "train_aux": 2.1740336418151855,
      "val_kl": 0.051941949874162674,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 46.11929798126221,
      "ms_per_step": 31.077694057454316,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03805268928408623,
      "mem_rss_mb": 564.9,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 21,
      "train_kl": 0.02293851226568222,
      "train_loss": 0.027284408904228508,
      "train_aux": 2.1729509830474854,
      "val_kl": 0.042819686233997345,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.242470264434814,
      "ms_per_step": 29.812985353392733,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03813876584172249,
      "mem_rss_mb": 588.5,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 22,
      "train_kl": 0.02207816205918789,
      "train_loss": 0.026423257805286662,
      "train_aux": 2.1725387573242188,
      "val_kl": 0.04403773322701454,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 43.68610095977783,
      "ms_per_step": 29.438073423030882,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03828970342874527,
      "mem_rss_mb": 612.6,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 23,
      "train_kl": 0.02069731056690216,
      "train_loss": 0.025039477785416164,
      "train_aux": 2.1710896492004395,
      "val_kl": 0.04317820817232132,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 43.6927490234375,
      "ms_per_step": 29.44255325029481,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03851458430290222,
      "mem_rss_mb": 636.8,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 24,
      "train_kl": 0.020167261362075806,
      "train_loss": 0.024507903374739744,
      "train_aux": 2.17033052444458,
      "val_kl": 0.0530795156955719,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.18857717514038,
      "ms_per_step": 29.77666925548543,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03869777172803879,
      "mem_rss_mb": 663.3,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 25,
      "train_kl": 0.019146233797073364,
      "train_loss": 0.023485245099606367,
      "train_aux": 2.169501781463623,
      "val_kl": 0.05120663344860077,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.0997519493103,
      "ms_per_step": 29.71681398201503,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03897489607334137,
      "mem_rss_mb": 688.1,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 26,
      "train_kl": 0.0184459388256073,
      "train_loss": 0.0227833593502151,
      "train_aux": 2.168710470199585,
      "val_kl": 0.05038723722100258,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.11978483200073,
      "ms_per_step": 29.730313229111005,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039365220814943314,
      "mem_rss_mb": 711.4,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 27,
      "train_kl": 0.017827922478318214,
      "train_loss": 0.022164764279606702,
      "train_aux": 2.1684200763702393,
      "val_kl": 0.0495646670460701,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.610471963882446,
      "ms_per_step": 30.06096493523076,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039693448692560196,
      "mem_rss_mb": 735.7,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 28,
      "train_kl": 0.01718532294034958,
      "train_loss": 0.02152032454394255,
      "train_aux": 2.167503595352173,
      "val_kl": 0.04561455547809601,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.773942947387695,
      "ms_per_step": 30.171120584493057,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0400778166949749,
      "mem_rss_mb": 759.4,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 29,
      "train_kl": 0.01633382774889469,
      "train_loss": 0.020667609444125445,
      "train_aux": 2.1669015884399414,
      "val_kl": 0.0495137982070446,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.17671489715576,
      "ms_per_step": 30.44253025414809,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04049963876605034,
      "mem_rss_mb": 784.2,
      "mem_peak_rss_mb": 807.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 30,
      "train_kl": 0.015808066353201866,
      "train_loss": 0.020140024086066896,
      "train_aux": 2.165992259979248,
      "val_kl": 0.049580588936805725,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.056896924972534,
      "ms_per_step": 30.361790380709255,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04090185463428497,
      "mem_rss_mb": 808.0,
      "mem_peak_rss_mb": 808.0,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 31,
      "train_kl": 0.014821351505815983,
      "train_loss": 0.019152399799228566,
      "train_aux": 2.165532350540161,
      "val_kl": 0.04906782880425453,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.783665895462036,
      "ms_per_step": 30.177672436295172,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0413687601685524,
      "mem_rss_mb": 830.8,
      "mem_peak_rss_mb": 830.8,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 32,
      "train_kl": 0.014975146390497684,
      "train_loss": 0.0193055685420088,
      "train_aux": 2.1652119159698486,
      "val_kl": 0.05231921002268791,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.39431881904602,
      "ms_per_step": 29.91530917725473,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04166816920042038,
      "mem_rss_mb": 852.5,
      "mem_peak_rss_mb": 852.5,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 33,
      "train_kl": 0.014670289121568203,
      "train_loss": 0.019000288226594105,
      "train_aux": 2.164997100830078,
      "val_kl": 0.04652261361479759,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.391607999801636,
      "ms_per_step": 29.913482479650696,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04193854704499245,
      "mem_rss_mb": 853.0,
      "mem_peak_rss_mb": 853.9,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 34,
      "train_kl": 0.013813568279147148,
      "train_loss": 0.01814262816456599,
      "train_aux": 2.164532423019409,
      "val_kl": 0.0463687926530838,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.49970102310181,
      "ms_per_step": 29.986321444138685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04215359687805176,
      "mem_rss_mb": 845.8,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 35,
      "train_kl": 0.013509422540664673,
      "train_loss": 0.017837035096467852,
      "train_aux": 2.163804531097412,
      "val_kl": 0.04535897448658943,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.49486994743347,
      "ms_per_step": 29.98306600231366,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04251028597354889,
      "mem_rss_mb": 806.5,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 36,
      "train_kl": 0.013150917366147041,
      "train_loss": 0.017478308899688714,
      "train_aux": 2.163698673248291,
      "val_kl": 0.04788387939333916,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 44.86292600631714,
      "ms_per_step": 30.23108221449942,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042686864733695984,
      "mem_rss_mb": 731.6,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 37,
      "train_kl": 0.012761960737407207,
      "train_loss": 0.01708871929133474,
      "train_aux": 2.1633801460266113,
      "val_kl": 0.04432564973831177,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.41928291320801,
      "ms_per_step": 30.605985790571435,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04284055158495903,
      "mem_rss_mb": 710.9,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 38,
      "train_kl": 0.01279857661575079,
      "train_loss": 0.01712457000856468,
      "train_aux": 2.1630005836486816,
      "val_kl": 0.046959031373262405,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.05346727371216,
      "ms_per_step": 30.359479294954284,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04306536167860031,
      "mem_rss_mb": 732.1,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 39,
      "train_kl": 0.012605460360646248,
      "train_loss": 0.01693189204510147,
      "train_aux": 2.163215398788452,
      "val_kl": 0.04454860836267471,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.108357191085815,
      "ms_per_step": 30.3964671098961,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0432233102619648,
      "mem_rss_mb": 740.1,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 40,
      "train_kl": 0.012294841930270195,
      "train_loss": 0.01662043238036282,
      "train_aux": 2.162799119949341,
      "val_kl": 0.052282292395830154,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.37761116027832,
      "ms_per_step": 30.57790509452717,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043445926159620285,
      "mem_rss_mb": 754.7,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 41,
      "train_kl": 0.011771822348237038,
      "train_loss": 0.016096545705121867,
      "train_aux": 2.1623597145080566,
      "val_kl": 0.04741587117314339,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.793591022491455,
      "ms_per_step": 30.8582149747247,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04349082335829735,
      "mem_rss_mb": 726.7,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 42,
      "train_kl": 0.01169858779758215,
      "train_loss": 0.016022956846123714,
      "train_aux": 2.162184953689575,
      "val_kl": 0.04935971274971962,
      "best_val_kl": 0.04022165387868881,
      "best_epoch": 12,
      "epoch_sec": 45.9578161239624,
      "ms_per_step": 30.968878789732077,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04351365193724632,
      "mem_rss_mb": 719.3,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.5
    }
  ],
  "duration_seconds": 2163.9464559555054,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 854 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 3.68,
      "used_gb": 6.22,
      "percent": 77.0
    },
    "epoch_sec_median": 45.793591022491455,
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
      "variant": "entropy",
      "eps": 0.0,
      "lam": 0.002,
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
  "run_id": "az_opt7_entropy_0.002_9f_s44",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 44,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "entropy_l0.002",
  "loss": {
    "variant": "entropy",
    "eps": 0.0,
    "lam": 0.002,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s44/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[entropy_l0.002] 9f seed 44: raw best val 0.04022@ep12; ema0.9999 val 0.03802@ep19 test 0.03572

