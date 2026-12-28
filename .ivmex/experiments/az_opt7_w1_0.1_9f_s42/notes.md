# Run az_opt7_w1_0.1_9f_s42

- **created_at:** 2026-12-27T23:20:24+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_w1_0.1_9f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "wasserstein_l0.1", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_w1_0.1_9f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "wasserstein"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt7_w1_0.1_9f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant wasserstein --eps 0.0 --lam 0.1 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + wasserstein {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1} on 9f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 wasserstein`
- duration: 2179.169042825699 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1171 MB; peak mps_driver_allocated 173 MB", "system_memory": {"total_gb": 16.0, "available_gb": 3.75, "used_gb": 6.02, "percent": 76.6}, "epoch_sec_median": 40.848243951797485, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09491 | 0.06881 | 39.04 | 26.31 | 172.7 | 860.2 |
| 2 | 0.05352 | 0.07879 | 40.19 | 27.08 | 172.7 | 887.5 |
| 3 | 0.04931 | 0.05994 | 40.28 | 27.14 | 172.7 | 911.8 |
| 4 | 0.04525 | 0.05151 | 40.61 | 27.37 | 172.7 | 937.2 |
| 5 | 0.04177 | 0.04405 | 40.42 | 27.23 | 172.7 | 961 |
| 6 | 0.03956 | 0.05291 | 40.39 | 27.22 | 172.7 | 985 |
| 7 | 0.03860 | 0.05093 | 40.32 | 27.17 | 172.7 | 1009 |
| 8 | 0.03711 | 0.05024 | 40.44 | 27.25 | 172.7 | 1032 |
| 9 | 0.03547 | 0.04918 | 40.34 | 27.18 | 172.7 | 1054 |
| 10 | 0.03457 | 0.04283 | 40.43 | 27.24 | 172.7 | 1078 |
| 11 | 0.03347 | 0.05296 | 40.69 | 27.42 | 172.7 | 1101 |
| 12 | 0.03199 | 0.04370 | 40.42 | 27.24 | 172.7 | 1125 |
| 13 | 0.03122 | 0.04269 | 40.8 | 27.5 | 172.7 | 1150 |
| 14 | 0.02969 | 0.04494 | 40.85 | 27.53 | 172.7 | 1171 |
| 15 | 0.02866 | 0.04155 | 40.99 | 27.62 | 172.7 | 1076 |
| 16 | 0.02768 | 0.04971 | 40.89 | 27.55 | 172.7 | 1055 |
| 17 | 0.02681 | 0.03754 | 40.66 | 27.4 | 172.7 | 1063 |
| 18 | 0.02545 | 0.04142 | 40.85 | 27.53 | 172.7 | 1048 |
| 19 | 0.02482 | 0.04300 | 40.88 | 27.55 | 172.7 | 1000 |
| 20 | 0.02415 | 0.04492 | 40.97 | 27.61 | 172.7 | 842.6 |
| 21 | 0.02293 | 0.04984 | 40.92 | 27.58 | 172.7 | 749.4 |
| 22 | 0.02191 | 0.05304 | 40.95 | 27.6 | 172.7 | 737.8 |
| 23 | 0.02079 | 0.04601 | 39.22 | 26.43 | 172.7 | 750.3 |
| 24 | 0.01928 | 0.04293 | 35.53 | 23.94 | 172.7 | 774.1 |
| 25 | 0.01869 | 0.04355 | 31.05 | 20.93 | 172.7 | 798.3 |
| 26 | 0.01789 | 0.04865 | 29.77 | 20.06 | 172.7 | 820.8 |
| 27 | 0.01764 | 0.04401 | 29.17 | 19.66 | 172.7 | 849.8 |
| 28 | 0.01664 | 0.04596 | 28.41 | 19.14 | 172.7 | 874.2 |
| 29 | 0.01657 | 0.04815 | 28.67 | 19.32 | 172.7 | 898 |
| 30 | 0.01610 | 0.04739 | 28.49 | 19.2 | 172.7 | 931.9 |
| 31 | 0.01501 | 0.04520 | 29.85 | 20.11 | 172.7 | 955.3 |
| 32 | 0.01475 | 0.04580 | 45.91 | 30.93 | 172.7 | 870.6 |
| 33 | 0.01493 | 0.04517 | 53.96 | 36.36 | 172.7 | 510.7 |
| 34 | 0.01457 | 0.04457 | 52.25 | 35.21 | 172.7 | 545.9 |
| 35 | 0.01329 | 0.04827 | 52.45 | 35.34 | 172.7 | 564.5 |
| 36 | 0.01325 | 0.04685 | 52.05 | 35.08 | 172.7 | 586.2 |
| 37 | 0.01267 | 0.04799 | 52.44 | 35.33 | 172.7 | 604.1 |
| 38 | 0.01234 | 0.04528 | 53.27 | 35.9 | 172.7 | 608.8 |
| 39 | 0.01218 | 0.04418 | 53.63 | 36.14 | 172.7 | 594.4 |
| 40 | 0.01199 | 0.04489 | 54.01 | 36.39 | 172.7 | 596.2 |
| 41 | 0.01232 | 0.04551 | 54.16 | 36.49 | 172.7 | 615.5 |
| 42 | 0.01135 | 0.04848 | 54.13 | 36.48 | 172.7 | 600.6 |
| 43 | 0.01121 | 0.04665 | 65.25 | 43.97 | 172.7 | 492.3 |
| 44 | 0.01100 | 0.04536 | 68.75 | 46.33 | 172.7 | 575.3 |
| 45 | 0.01068 | 0.04226 | 68.45 | 46.13 | 172.7 | 429.5 |
| 46 | 0.01096 | 0.04314 | 68.75 | 46.33 | 172.7 | 482.5 |
| 47 | 0.01077 | 0.04381 | 68.43 | 46.11 | 172.7 | 427.7 |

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
        "best_val_kl": 0.03754156082868576,
        "best_epoch": 17,
        "val": {
          "KL": 0.037541561569865524,
          "MAE": 0.009774988920448856,
          "MSE": 0.00023764039775995646,
          "RMSE": 0.015415589439264282,
          "SpearmanR": 0.9410050945210701,
          "Wasserstein": 0.4226235215952297,
          "KSstat": 0.28527079593058047,
          "KL_batchmean_rows": 0.03754156082868576
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.037541561569865524,
              "MAE": 0.009774988920448856,
              "MSE": 0.00023764039775995646,
              "RMSE": 0.015415589439264282,
              "SpearmanR": 0.9410050945210701,
              "Wasserstein": 0.4226235215952297,
              "KSstat": 0.28527079593058047,
              "KL_batchmean_rows": 0.03754156082868576
            },
            "window_matched_kl": 0.03739086911082268
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04123871437291296,
          "MAE": 0.010072020455018427,
          "MSE": 0.00027227648449131545,
          "RMSE": 0.016500802540825567,
          "SpearmanR": 0.9308408773701006,
          "Wasserstein": 0.44194241261859174,
          "KSstat": 0.2789530399274047,
          "KL_batchmean_rows": 0.04123871400952339
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04123871437291296,
              "MAE": 0.010072020455018427,
              "MSE": 0.00027227648449131545,
              "RMSE": 0.016500802540825567,
              "SpearmanR": 0.9308408773701006,
              "Wasserstein": 0.44194241261859174,
              "KSstat": 0.2789530399274047,
              "KL_batchmean_rows": 0.04123871400952339
            },
            "window_matched_kl": 0.041283391416072845
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.036411039531230927,
        "best_epoch": 22,
        "val": {
          "KL": 0.036411041514128994,
          "MAE": 0.009611419761527273,
          "MSE": 0.00023176954703541962,
          "RMSE": 0.015223979342977959,
          "SpearmanR": 0.9423168586511484,
          "Wasserstein": 0.416796534981513,
          "KSstat": 0.287140933572711,
          "KL_batchmean_rows": 0.036411039531230927
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.036411041514128994,
              "MAE": 0.009611419761527273,
              "MSE": 0.00023176954703541962,
              "RMSE": 0.015223979342977959,
              "SpearmanR": 0.9423168586511484,
              "Wasserstein": 0.416796534981513,
              "KSstat": 0.287140933572711,
              "KL_batchmean_rows": 0.036411039531230927
            },
            "window_matched_kl": 0.03634783625602722
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03549949103795077,
          "MAE": 0.009355870295265233,
          "MSE": 0.00022297386975851752,
          "RMSE": 0.014932309592240496,
          "SpearmanR": 0.93412300385129,
          "Wasserstein": 0.41529029442169085,
          "KSstat": 0.2795769056261343,
          "KL_batchmean_rows": 0.035499490797519684
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03549949103795077,
              "MAE": 0.009355870295265233,
              "MSE": 0.00022297386975851752,
              "RMSE": 0.014932309592240496,
              "SpearmanR": 0.93412300385129,
              "Wasserstein": 0.41529029442169085,
              "KSstat": 0.2795769056261343,
              "KL_batchmean_rows": 0.035499490797519684
            },
            "window_matched_kl": 0.035381801426410675
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09491048008203506,
      "train_loss": 0.09970205436820367,
      "train_aux": 0.047915566712617874,
      "val_kl": 0.068807452917099,
      "best_val_kl": 0.068807452917099,
      "best_epoch": 1,
      "epoch_sec": 39.04484677314758,
      "ms_per_step": 26.310543647673573,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06282451003789902,
      "mem_rss_mb": 860.2,
      "mem_peak_rss_mb": 860.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 2,
      "train_kl": 0.05351616069674492,
      "train_loss": 0.05688843926458473,
      "train_aux": 0.03372349590063095,
      "val_kl": 0.07878945767879486,
      "best_val_kl": 0.068807452917099,
      "best_epoch": 1,
      "epoch_sec": 40.190808057785034,
      "ms_per_step": 27.082754755919833,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05824483558535576,
      "mem_rss_mb": 887.5,
      "mem_peak_rss_mb": 887.5,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 3,
      "train_kl": 0.04931015521287918,
      "train_loss": 0.052554171308071995,
      "train_aux": 0.032440103590488434,
      "val_kl": 0.05994086712598801,
      "best_val_kl": 0.05994086712598801,
      "best_epoch": 3,
      "epoch_sec": 40.28055763244629,
      "ms_per_step": 27.14323290596111,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05397763475775719,
      "mem_rss_mb": 911.8,
      "mem_peak_rss_mb": 911.8,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 4,
      "train_kl": 0.04525027796626091,
      "train_loss": 0.048336932585757275,
      "train_aux": 0.030866118147969246,
      "val_kl": 0.05151158943772316,
      "best_val_kl": 0.05151158943772316,
      "best_epoch": 4,
      "epoch_sec": 40.61022591590881,
      "ms_per_step": 27.36538134495203,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050377748906612396,
      "mem_rss_mb": 937.2,
      "mem_peak_rss_mb": 937.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 5,
      "train_kl": 0.04177059978246689,
      "train_loss": 0.044726598700198045,
      "train_aux": 0.029559854418039322,
      "val_kl": 0.04405064135789871,
      "best_val_kl": 0.04405064135789871,
      "best_epoch": 5,
      "epoch_sec": 40.41637897491455,
      "ms_per_step": 27.234756721640533,
      "steps": 1484,
      "ema0.9999_val_kl": 0.047487031668424606,
      "mem_rss_mb": 961.0,
      "mem_peak_rss_mb": 961.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 6,
      "train_kl": 0.039564602077007294,
      "train_loss": 0.04244214543554999,
      "train_aux": 0.02877551130950451,
      "val_kl": 0.05290582776069641,
      "best_val_kl": 0.04405064135789871,
      "best_epoch": 5,
      "epoch_sec": 40.38964486122131,
      "ms_per_step": 27.216741820229995,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04541978985071182,
      "mem_rss_mb": 985.0,
      "mem_peak_rss_mb": 985.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 7,
      "train_kl": 0.03859652206301689,
      "train_loss": 0.04144875655131946,
      "train_aux": 0.028522629290819168,
      "val_kl": 0.05093299597501755,
      "best_val_kl": 0.04405064135789871,
      "best_epoch": 5,
      "epoch_sec": 40.31808304786682,
      "ms_per_step": 27.168519574034246,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04389074072241783,
      "mem_rss_mb": 1009.4,
      "mem_peak_rss_mb": 1009.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 8,
      "train_kl": 0.037114378064870834,
      "train_loss": 0.039901995905378566,
      "train_aux": 0.02787647768855095,
      "val_kl": 0.05023597925901413,
      "best_val_kl": 0.04405064135789871,
      "best_epoch": 5,
      "epoch_sec": 40.43824625015259,
      "ms_per_step": 27.249492082313065,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04260842129588127,
      "mem_rss_mb": 1032.4,
      "mem_peak_rss_mb": 1032.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 9,
      "train_kl": 0.035473622381687164,
      "train_loss": 0.038189872321798365,
      "train_aux": 0.027163231745362282,
      "val_kl": 0.04918093979358673,
      "best_val_kl": 0.04405064135789871,
      "best_epoch": 5,
      "epoch_sec": 40.3352267742157,
      "ms_per_step": 27.18007195028012,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041740380227565765,
      "mem_rss_mb": 1054.5,
      "mem_peak_rss_mb": 1054.5,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 10,
      "train_kl": 0.034566618502140045,
      "train_loss": 0.03725886819217176,
      "train_aux": 0.02692263014614582,
      "val_kl": 0.0428340882062912,
      "best_val_kl": 0.0428340882062912,
      "best_epoch": 10,
      "epoch_sec": 40.431344985961914,
      "ms_per_step": 27.244841634745224,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041057731956243515,
      "mem_rss_mb": 1078.4,
      "mem_peak_rss_mb": 1078.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 11,
      "train_kl": 0.033468738198280334,
      "train_loss": 0.03612173179730636,
      "train_aux": 0.026530174538493156,
      "val_kl": 0.0529642254114151,
      "best_val_kl": 0.0428340882062912,
      "best_epoch": 10,
      "epoch_sec": 40.685619831085205,
      "ms_per_step": 27.416185870003506,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04041093587875366,
      "mem_rss_mb": 1101.1,
      "mem_peak_rss_mb": 1101.1,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 12,
      "train_kl": 0.03199147805571556,
      "train_loss": 0.03456616787928057,
      "train_aux": 0.025746673345565796,
      "val_kl": 0.043700188398361206,
      "best_val_kl": 0.0428340882062912,
      "best_epoch": 10,
      "epoch_sec": 40.41769289970398,
      "ms_per_step": 27.23564211570349,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039809104055166245,
      "mem_rss_mb": 1124.7,
      "mem_peak_rss_mb": 1124.7,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 13,
      "train_kl": 0.031223013997077942,
      "train_loss": 0.033776089551865195,
      "train_aux": 0.02553093060851097,
      "val_kl": 0.042690567672252655,
      "best_val_kl": 0.042690567672252655,
      "best_epoch": 13,
      "epoch_sec": 40.80444812774658,
      "ms_per_step": 27.49625884619042,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03927668556571007,
      "mem_rss_mb": 1149.6,
      "mem_peak_rss_mb": 1149.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 14,
      "train_kl": 0.02968766912817955,
      "train_loss": 0.0321629489055908,
      "train_aux": 0.024752818048000336,
      "val_kl": 0.04493846744298935,
      "best_val_kl": 0.042690567672252655,
      "best_epoch": 13,
      "epoch_sec": 40.848243951797485,
      "ms_per_step": 27.525770857006393,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03881465271115303,
      "mem_rss_mb": 1170.6,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 15,
      "train_kl": 0.02866249904036522,
      "train_loss": 0.03109383656281665,
      "train_aux": 0.02431338280439377,
      "val_kl": 0.041552167385816574,
      "best_val_kl": 0.041552167385816574,
      "best_epoch": 15,
      "epoch_sec": 40.99395298957825,
      "ms_per_step": 27.623957540147067,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03841453045606613,
      "mem_rss_mb": 1075.9,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 16,
      "train_kl": 0.02768327295780182,
      "train_loss": 0.030069887559341226,
      "train_aux": 0.02386627346277237,
      "val_kl": 0.04970681667327881,
      "best_val_kl": 0.041552167385816574,
      "best_epoch": 15,
      "epoch_sec": 40.885634899139404,
      "ms_per_step": 27.550966913166715,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03795521333813667,
      "mem_rss_mb": 1055.1,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026805946603417397,
      "train_loss": 0.029138223832442946,
      "train_aux": 0.023323092609643936,
      "val_kl": 0.03754156082868576,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.65539813041687,
      "ms_per_step": 27.39582084259897,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037596430629491806,
      "mem_rss_mb": 1062.8,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 18,
      "train_kl": 0.025448426604270935,
      "train_loss": 0.027722899164646493,
      "train_aux": 0.02274489961564541,
      "val_kl": 0.04142295569181442,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.85160183906555,
      "ms_per_step": 27.528033584275978,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03721168264746666,
      "mem_rss_mb": 1048.4,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 19,
      "train_kl": 0.024821586906909943,
      "train_loss": 0.027061102151637057,
      "train_aux": 0.022395024076104164,
      "val_kl": 0.04299601539969444,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.88255000114441,
      "ms_per_step": 27.548888140932892,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03684866428375244,
      "mem_rss_mb": 1000.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 20,
      "train_kl": 0.024149565026164055,
      "train_loss": 0.026349517746516216,
      "train_aux": 0.02199953980743885,
      "val_kl": 0.04492444545030594,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.96638321876526,
      "ms_per_step": 27.60537952746985,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03656113147735596,
      "mem_rss_mb": 842.6,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 21,
      "train_kl": 0.022932035848498344,
      "train_loss": 0.025081101900663896,
      "train_aux": 0.02149067260324955,
      "val_kl": 0.04983797296881676,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.92191791534424,
      "ms_per_step": 27.575416385002857,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03646168112754822,
      "mem_rss_mb": 749.4,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 22,
      "train_kl": 0.021906135603785515,
      "train_loss": 0.023979493080345315,
      "train_aux": 0.020733661949634552,
      "val_kl": 0.053042810410261154,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 40.95178508758545,
      "ms_per_step": 27.595542511850034,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036411039531230927,
      "mem_rss_mb": 737.8,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 23,
      "train_kl": 0.020785655826330185,
      "train_loss": 0.02280840535522063,
      "train_aux": 0.020227612927556038,
      "val_kl": 0.046007078140974045,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 39.21559691429138,
      "ms_per_step": 26.42560438968422,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03651345521211624,
      "mem_rss_mb": 750.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 24,
      "train_kl": 0.019275102764368057,
      "train_loss": 0.021204919247021,
      "train_aux": 0.019298234954476357,
      "val_kl": 0.04292866587638855,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 35.52806496620178,
      "ms_per_step": 23.940744586389343,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03665735572576523,
      "mem_rss_mb": 774.1,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 25,
      "train_kl": 0.018693311139941216,
      "train_loss": 0.020584029653839528,
      "train_aux": 0.01890719309449196,
      "val_kl": 0.04355073720216751,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 31.054999113082886,
      "ms_per_step": 20.926549267576068,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03686968982219696,
      "mem_rss_mb": 798.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 26,
      "train_kl": 0.01789386011660099,
      "train_loss": 0.019735369793614743,
      "train_aux": 0.01841500587761402,
      "val_kl": 0.0486455075442791,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 29.76691198348999,
      "ms_per_step": 20.058566026610507,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03715704381465912,
      "mem_rss_mb": 820.8,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 27,
      "train_kl": 0.01763891614973545,
      "train_loss": 0.019463271559127134,
      "train_aux": 0.018243474885821342,
      "val_kl": 0.04400629177689552,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 29.173304080963135,
      "ms_per_step": 19.65856070145764,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037366170436143875,
      "mem_rss_mb": 849.8,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 28,
      "train_kl": 0.016637515276670456,
      "train_loss": 0.01839998680554284,
      "train_aux": 0.017624888569116592,
      "val_kl": 0.045958515256643295,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 28.41073489189148,
      "ms_per_step": 19.144700061921483,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03766709566116333,
      "mem_rss_mb": 874.2,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 29,
      "train_kl": 0.01657194457948208,
      "train_loss": 0.018320354848912673,
      "train_aux": 0.017484180629253387,
      "val_kl": 0.04814951494336128,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 28.673564910888672,
      "ms_per_step": 19.32180923914331,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03794274479150772,
      "mem_rss_mb": 898.0,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 30,
      "train_kl": 0.016099777072668076,
      "train_loss": 0.01783262063659556,
      "train_aux": 0.017328370362520218,
      "val_kl": 0.04739318788051605,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 28.48671317100525,
      "ms_per_step": 19.195898363211086,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038212839514017105,
      "mem_rss_mb": 931.9,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 31,
      "train_kl": 0.015012968331575394,
      "train_loss": 0.016667243135004117,
      "train_aux": 0.016542812809348106,
      "val_kl": 0.04519554600119591,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 29.85038995742798,
      "ms_per_step": 20.114818030611847,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03850201144814491,
      "mem_rss_mb": 955.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 32,
      "train_kl": 0.014747826382517815,
      "train_loss": 0.016390665296718707,
      "train_aux": 0.016428329050540924,
      "val_kl": 0.04580194503068924,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 45.90530300140381,
      "ms_per_step": 30.93349258854704,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03874121233820915,
      "mem_rss_mb": 870.6,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 33,
      "train_kl": 0.014929797500371933,
      "train_loss": 0.016587478192168516,
      "train_aux": 0.016576627269387245,
      "val_kl": 0.0451665073633194,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 53.96212911605835,
      "ms_per_step": 36.362620698152526,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03897416591644287,
      "mem_rss_mb": 510.7,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 34,
      "train_kl": 0.01457189116626978,
      "train_loss": 0.016203703742169333,
      "train_aux": 0.016318053007125854,
      "val_kl": 0.04456711187958717,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 52.24806499481201,
      "ms_per_step": 35.207590966854454,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03912544250488281,
      "mem_rss_mb": 545.9,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 35,
      "train_kl": 0.013293507508933544,
      "train_loss": 0.014831895552493781,
      "train_aux": 0.015383845195174217,
      "val_kl": 0.04826723039150238,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 52.44607400894165,
      "ms_per_step": 35.341020221658795,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03940076753497124,
      "mem_rss_mb": 564.5,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 36,
      "train_kl": 0.013246994465589523,
      "train_loss": 0.014789652547746472,
      "train_aux": 0.015426556579768658,
      "val_kl": 0.04685167223215103,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 52.05462312698364,
      "ms_per_step": 35.077239303897336,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039596300572156906,
      "mem_rss_mb": 586.2,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 37,
      "train_kl": 0.012665342539548874,
      "train_loss": 0.014170884629204253,
      "train_aux": 0.015055287629365921,
      "val_kl": 0.04799098148941994,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 52.43615984916687,
      "ms_per_step": 35.33433952100194,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03990737721323967,
      "mem_rss_mb": 604.1,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 38,
      "train_kl": 0.012343364767730236,
      "train_loss": 0.013809529202277276,
      "train_aux": 0.014661625027656555,
      "val_kl": 0.045277487486600876,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 53.27120614051819,
      "ms_per_step": 35.89703917824676,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04005700722336769,
      "mem_rss_mb": 608.8,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 39,
      "train_kl": 0.012182120233774185,
      "train_loss": 0.013636687930235843,
      "train_aux": 0.014545644633471966,
      "val_kl": 0.044179052114486694,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 53.62922191619873,
      "ms_per_step": 36.13828970094254,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04011843726038933,
      "mem_rss_mb": 594.4,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 40,
      "train_kl": 0.011994162574410439,
      "train_loss": 0.013444633899174305,
      "train_aux": 0.01450466550886631,
      "val_kl": 0.044892676174640656,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 54.0077109336853,
      "ms_per_step": 36.39333620868282,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040191516280174255,
      "mem_rss_mb": 596.2,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 41,
      "train_kl": 0.012324266135692596,
      "train_loss": 0.013797902721913799,
      "train_aux": 0.014736336655914783,
      "val_kl": 0.04551414027810097,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 54.15782117843628,
      "ms_per_step": 36.494488664714474,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04034095257520676,
      "mem_rss_mb": 615.5,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 42,
      "train_kl": 0.011350229382514954,
      "train_loss": 0.012742462658835454,
      "train_aux": 0.013922338373959064,
      "val_kl": 0.04847854748368263,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 54.12923884391785,
      "ms_per_step": 36.47522833148103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040586814284324646,
      "mem_rss_mb": 600.6,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 43,
      "train_kl": 0.011209722608327866,
      "train_loss": 0.012595149092683505,
      "train_aux": 0.0138542540371418,
      "val_kl": 0.04664896801114082,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 65.25349307060242,
      "ms_per_step": 43.971356516578446,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04075239971280098,
      "mem_rss_mb": 492.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 44,
      "train_kl": 0.011003402061760426,
      "train_loss": 0.012374319222742989,
      "train_aux": 0.01370915025472641,
      "val_kl": 0.04536358639597893,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 68.74798488616943,
      "ms_per_step": 46.3261353680387,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04076194018125534,
      "mem_rss_mb": 575.3,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 45,
      "train_kl": 0.010682852938771248,
      "train_loss": 0.012041394134067442,
      "train_aux": 0.013585488311946392,
      "val_kl": 0.04225672408938408,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 68.45320916175842,
      "ms_per_step": 46.127499435147186,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04083401709794998,
      "mem_rss_mb": 429.5,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 46,
      "train_kl": 0.010958782397210598,
      "train_loss": 0.012337365770022769,
      "train_aux": 0.013785827904939651,
      "val_kl": 0.04313839599490166,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 68.75147700309753,
      "ms_per_step": 46.32848854656168,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0408441387116909,
      "mem_rss_mb": 482.5,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 47,
      "train_kl": 0.010768143460154533,
      "train_loss": 0.012122846200209729,
      "train_aux": 0.013547052629292011,
      "val_kl": 0.043812792748212814,
      "best_val_kl": 0.03754156082868576,
      "best_epoch": 17,
      "epoch_sec": 68.4302008152008,
      "ms_per_step": 46.11199515849111,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040834590792655945,
      "mem_rss_mb": 427.7,
      "mem_peak_rss_mb": 1170.6,
      "mem_mps_driver_mb": 172.7
    }
  ],
  "duration_seconds": 2179.169042825699,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1171 MB; peak mps_driver_allocated 173 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 3.75,
      "used_gb": 6.02,
      "percent": 76.6
    },
    "epoch_sec_median": 40.848243951797485,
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
      "variant": "wasserstein",
      "eps": 0.0,
      "lam": 0.1,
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
  "run_id": "az_opt7_w1_0.1_9f_s42",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "wasserstein_l0.1",
  "loss": {
    "variant": "wasserstein",
    "eps": 0.0,
    "lam": 0.1,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s42/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[wasserstein_l0.1] 9f seed 42: raw best val 0.03754@ep17; ema0.9999 val 0.03641@ep22 test 0.03550

