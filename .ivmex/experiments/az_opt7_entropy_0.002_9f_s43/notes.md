# Run az_opt7_entropy_0.002_9f_s43

- **created_at:** 2026-12-27T23:41:52+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_9f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_9f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_9f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 9f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 2282.2564969062805 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 859 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.11, "used_gb": 5.8, "percent": 68.1}, "epoch_sec_median": 45.68099522590637, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09587 | 0.05669 | 43.54 | 29.34 | 172.5 | 716 |
| 2 | 0.05489 | 0.06084 | 52.08 | 35.09 | 172.5 | 433.8 |
| 3 | 0.04832 | 0.05149 | 51.07 | 34.42 | 172.5 | 453 |
| 4 | 0.04446 | 0.04555 | 51.33 | 34.59 | 172.5 | 474.7 |
| 5 | 0.04200 | 0.04761 | 51.16 | 34.47 | 172.5 | 496.2 |
| 6 | 0.04018 | 0.04655 | 51.42 | 34.65 | 172.5 | 514.8 |
| 7 | 0.03846 | 0.04427 | 52.45 | 35.35 | 172.5 | 512.6 |
| 8 | 0.03729 | 0.04467 | 52.86 | 35.62 | 172.5 | 508.7 |
| 9 | 0.03540 | 0.05175 | 53 | 35.72 | 172.5 | 520.1 |
| 10 | 0.03444 | 0.05740 | 53.86 | 36.29 | 172.5 | 535.6 |
| 11 | 0.03363 | 0.04352 | 53.33 | 35.93 | 172.5 | 554.1 |
| 12 | 0.03253 | 0.05148 | 60.65 | 40.87 | 172.5 | 372.6 |
| 13 | 0.03125 | 0.04470 | 69.5 | 46.83 | 172.5 | 397.6 |
| 14 | 0.03006 | 0.04604 | 67.72 | 45.63 | 172.5 | 397.1 |
| 15 | 0.02895 | 0.03949 | 68.22 | 45.97 | 172.5 | 445.9 |
| 16 | 0.02767 | 0.05338 | 68.3 | 46.03 | 172.5 | 428.7 |
| 17 | 0.02732 | 0.04542 | 65.78 | 44.33 | 172.5 | 454 |
| 18 | 0.02600 | 0.04123 | 54.9 | 37 | 172.5 | 481 |
| 19 | 0.02462 | 0.05289 | 52.81 | 35.59 | 172.5 | 541.9 |
| 20 | 0.02384 | 0.04444 | 45.68 | 30.78 | 172.5 | 567.9 |
| 21 | 0.02286 | 0.04235 | 44.73 | 30.14 | 172.5 | 595.1 |
| 22 | 0.02132 | 0.05207 | 43.85 | 29.55 | 172.5 | 618.9 |
| 23 | 0.02097 | 0.04253 | 44.19 | 29.78 | 172.5 | 643.1 |
| 24 | 0.01948 | 0.04408 | 44.22 | 29.8 | 172.5 | 667.7 |
| 25 | 0.01916 | 0.04464 | 44.58 | 30.04 | 172.5 | 692 |
| 26 | 0.01870 | 0.05025 | 44.69 | 30.11 | 172.5 | 715.3 |
| 27 | 0.01826 | 0.04728 | 44.95 | 30.29 | 172.5 | 739.4 |
| 28 | 0.01687 | 0.05355 | 45.08 | 30.38 | 172.5 | 764.2 |
| 29 | 0.01655 | 0.04612 | 45.43 | 30.61 | 172.5 | 788.7 |
| 30 | 0.01594 | 0.04701 | 45.74 | 30.82 | 172.5 | 812 |
| 31 | 0.01515 | 0.05116 | 44.72 | 30.13 | 172.5 | 835.5 |
| 32 | 0.01507 | 0.05139 | 44.57 | 30.04 | 172.5 | 858.2 |
| 33 | 0.01431 | 0.05088 | 44.37 | 29.9 | 172.5 | 859.1 |
| 34 | 0.01457 | 0.04752 | 44.56 | 30.03 | 172.5 | 832 |
| 35 | 0.01379 | 0.04883 | 44.73 | 30.14 | 172.5 | 814.7 |
| 36 | 0.01333 | 0.04799 | 45.33 | 30.55 | 172.5 | 744.5 |
| 37 | 0.01289 | 0.05358 | 45.16 | 30.43 | 172.5 | 736.6 |
| 38 | 0.01248 | 0.04611 | 44.9 | 30.26 | 172.5 | 759.4 |
| 39 | 0.01248 | 0.04879 | 45.62 | 30.74 | 172.5 | 769.6 |
| 40 | 0.01222 | 0.04650 | 45.64 | 30.75 | 172.5 | 779.9 |
| 41 | 0.01229 | 0.04929 | 45.93 | 30.95 | 172.5 | 756.4 |
| 42 | 0.01161 | 0.05386 | 46.09 | 31.06 | 172.5 | 747 |
| 43 | 0.01121 | 0.04829 | 45.8 | 30.86 | 172.5 | 712.3 |
| 44 | 0.01106 | 0.05461 | 35.03 | 23.6 | 172.5 | 740.7 |
| 45 | 0.01122 | 0.04973 | 34.53 | 23.27 | 172.5 | 766.6 |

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
        "best_val_kl": 0.03948715329170227,
        "best_epoch": 15,
        "val": {
          "KL": 0.03948715084590214,
          "MAE": 0.009942651394437,
          "MSE": 0.0002607662717524836,
          "RMSE": 0.01614825909355196,
          "SpearmanR": 0.9394478465460145,
          "Wasserstein": 0.4251596114903106,
          "KSstat": 0.2865798922800718,
          "KL_batchmean_rows": 0.03948715329170227
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03948715084590214,
              "MAE": 0.009942651394437,
              "MSE": 0.0002607662717524836,
              "RMSE": 0.01614825909355196,
              "SpearmanR": 0.9394478465460145,
              "Wasserstein": 0.4251596114903106,
              "KSstat": 0.2865798922800718,
              "KL_batchmean_rows": 0.03948715329170227
            },
            "window_matched_kl": 0.03952543064951897
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.037918763228179504,
          "MAE": 0.009666871530570371,
          "MSE": 0.000242227690567745,
          "RMSE": 0.015563665717553335,
          "SpearmanR": 0.9324900722073629,
          "Wasserstein": 0.42880828053619524,
          "KSstat": 0.27773366606170596,
          "KL_batchmean_rows": 0.03791876137256622
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.037918763228179504,
              "MAE": 0.009666871530570371,
              "MSE": 0.000242227690567745,
              "RMSE": 0.015563665717553335,
              "SpearmanR": 0.9324900722073629,
              "Wasserstein": 0.42880828053619524,
              "KSstat": 0.27773366606170596,
              "KL_batchmean_rows": 0.03791876137256622
            },
            "window_matched_kl": 0.03779311850667
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03821704164147377,
        "best_epoch": 22,
        "val": {
          "KL": 0.03821704256684355,
          "MAE": 0.00975291495048579,
          "MSE": 0.00025184889696605643,
          "RMSE": 0.01586974785452045,
          "SpearmanR": 0.940186751180911,
          "Wasserstein": 0.42212143373150746,
          "KSstat": 0.2873653500897666,
          "KL_batchmean_rows": 0.03821704164147377
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03821704256684355,
              "MAE": 0.00975291495048579,
              "MSE": 0.00025184889696605643,
              "RMSE": 0.01586974785452045,
              "SpearmanR": 0.940186751180911,
              "Wasserstein": 0.42212143373150746,
              "KSstat": 0.2873653500897666,
              "KL_batchmean_rows": 0.03821704164147377
            },
            "window_matched_kl": 0.03823133558034897
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03554748405047489,
          "MAE": 0.009355547978474084,
          "MSE": 0.00022199902394435614,
          "RMSE": 0.014899631671432557,
          "SpearmanR": 0.93283139154372,
          "Wasserstein": 0.4183962000191784,
          "KSstat": 0.27886796733212343,
          "KL_batchmean_rows": 0.03554747998714447
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03554748405047489,
              "MAE": 0.009355547978474084,
              "MSE": 0.00022199902394435614,
              "RMSE": 0.014899631671432557,
              "SpearmanR": 0.93283139154372,
              "Wasserstein": 0.4183962000191784,
              "KSstat": 0.27886796733212343,
              "KL_batchmean_rows": 0.03554747998714447
            },
            "window_matched_kl": 0.03540448099374771
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09587445855140686,
      "train_loss": 0.10037098567634486,
      "train_aux": 2.2482755184173584,
      "val_kl": 0.05669452250003815,
      "best_val_kl": 0.05669452250003815,
      "best_epoch": 1,
      "epoch_sec": 43.541338205337524,
      "ms_per_step": 29.340524397127712,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05371105298399925,
      "mem_rss_mb": 716.0,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 2,
      "train_kl": 0.05488579347729683,
      "train_loss": 0.059292281572225186,
      "train_aux": 2.203252077102661,
      "val_kl": 0.06083819270133972,
      "best_val_kl": 0.05669452250003815,
      "best_epoch": 1,
      "epoch_sec": 52.07863974571228,
      "ms_per_step": 35.093423009240084,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05150798335671425,
      "mem_rss_mb": 433.8,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 3,
      "train_kl": 0.0483204647898674,
      "train_loss": 0.052715847433065566,
      "train_aux": 2.197676420211792,
      "val_kl": 0.05149267241358757,
      "best_val_kl": 0.05149267241358757,
      "best_epoch": 3,
      "epoch_sec": 51.07298421859741,
      "ms_per_step": 34.41575755970176,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04954715073108673,
      "mem_rss_mb": 453.0,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 4,
      "train_kl": 0.04446029290556908,
      "train_loss": 0.04884805739223187,
      "train_aux": 2.193880319595337,
      "val_kl": 0.045554935932159424,
      "best_val_kl": 0.045554935932159424,
      "best_epoch": 4,
      "epoch_sec": 51.32776594161987,
      "ms_per_step": 34.58744335688671,
      "steps": 1484,
      "ema0.9999_val_kl": 0.047977056354284286,
      "mem_rss_mb": 474.7,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 5,
      "train_kl": 0.04199803248047829,
      "train_loss": 0.046380250300789384,
      "train_aux": 2.1911263465881348,
      "val_kl": 0.04761442169547081,
      "best_val_kl": 0.045554935932159424,
      "best_epoch": 4,
      "epoch_sec": 51.15780973434448,
      "ms_per_step": 34.47291761074426,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046786822378635406,
      "mem_rss_mb": 496.2,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 6,
      "train_kl": 0.040184661746025085,
      "train_loss": 0.04456352006922015,
      "train_aux": 2.1894190311431885,
      "val_kl": 0.04655466973781586,
      "best_val_kl": 0.045554935932159424,
      "best_epoch": 4,
      "epoch_sec": 51.415534019470215,
      "ms_per_step": 34.646586266489365,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04584822431206703,
      "mem_rss_mb": 514.8,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 7,
      "train_kl": 0.038456935435533524,
      "train_loss": 0.04283330843906075,
      "train_aux": 2.188180685043335,
      "val_kl": 0.04426993057131767,
      "best_val_kl": 0.04426993057131767,
      "best_epoch": 7,
      "epoch_sec": 52.454312324523926,
      "ms_per_step": 35.34657164725332,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04499727487564087,
      "mem_rss_mb": 512.6,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 8,
      "train_kl": 0.03729356452822685,
      "train_loss": 0.04166673643181682,
      "train_aux": 2.186574935913086,
      "val_kl": 0.04467231035232544,
      "best_val_kl": 0.04426993057131767,
      "best_epoch": 7,
      "epoch_sec": 52.86228585243225,
      "ms_per_step": 35.621486423471865,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04409325122833252,
      "mem_rss_mb": 508.7,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 9,
      "train_kl": 0.035403065383434296,
      "train_loss": 0.03977314499509577,
      "train_aux": 2.1850335597991943,
      "val_kl": 0.05175188556313515,
      "best_val_kl": 0.04426993057131767,
      "best_epoch": 7,
      "epoch_sec": 53.00446796417236,
      "ms_per_step": 35.71729647181426,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04331674799323082,
      "mem_rss_mb": 520.1,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 10,
      "train_kl": 0.03443967550992966,
      "train_loss": 0.03880859737671313,
      "train_aux": 2.1844675540924072,
      "val_kl": 0.05739997699856758,
      "best_val_kl": 0.04426993057131767,
      "best_epoch": 7,
      "epoch_sec": 53.85736799240112,
      "ms_per_step": 36.29202694905736,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042611263692379,
      "mem_rss_mb": 535.6,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 11,
      "train_kl": 0.03362775593996048,
      "train_loss": 0.03799417583783613,
      "train_aux": 2.1831963062286377,
      "val_kl": 0.043516989797353745,
      "best_val_kl": 0.043516989797353745,
      "best_epoch": 11,
      "epoch_sec": 53.327481746673584,
      "ms_per_step": 35.934960745736916,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042022623121738434,
      "mem_rss_mb": 554.1,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 12,
      "train_kl": 0.032533980906009674,
      "train_loss": 0.03689865522161723,
      "train_aux": 2.182332992553711,
      "val_kl": 0.051482997834682465,
      "best_val_kl": 0.043516989797353745,
      "best_epoch": 11,
      "epoch_sec": 60.65083384513855,
      "ms_per_step": 40.86983412745185,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041351400315761566,
      "mem_rss_mb": 372.6,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 13,
      "train_kl": 0.03125103563070297,
      "train_loss": 0.03561338193211781,
      "train_aux": 2.1811623573303223,
      "val_kl": 0.04469800740480423,
      "best_val_kl": 0.043516989797353745,
      "best_epoch": 11,
      "epoch_sec": 69.50121593475342,
      "ms_per_step": 46.83370346007643,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0408666655421257,
      "mem_rss_mb": 397.6,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 14,
      "train_kl": 0.030056532472372055,
      "train_loss": 0.03441686270368641,
      "train_aux": 2.1801538467407227,
      "val_kl": 0.04603569954633713,
      "best_val_kl": 0.043516989797353745,
      "best_epoch": 11,
      "epoch_sec": 67.7196090221405,
      "ms_per_step": 45.63315971842352,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04030356556177139,
      "mem_rss_mb": 397.1,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 15,
      "train_kl": 0.028945308178663254,
      "train_loss": 0.03330332015013749,
      "train_aux": 2.1790051460266113,
      "val_kl": 0.03948715329170227,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 68.21610021591187,
      "ms_per_step": 45.96772251746083,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03982324153184891,
      "mem_rss_mb": 445.9,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 16,
      "train_kl": 0.027666036039590836,
      "train_loss": 0.03202157241967705,
      "train_aux": 2.177769422531128,
      "val_kl": 0.0533779114484787,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 68.30129218101501,
      "ms_per_step": 46.02512950203168,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039337433874607086,
      "mem_rss_mb": 428.7,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 17,
      "train_kl": 0.02732051908969879,
      "train_loss": 0.031675277719309114,
      "train_aux": 2.1773736476898193,
      "val_kl": 0.04541722312569618,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 65.78483390808105,
      "ms_per_step": 44.32940290301958,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03895825520157814,
      "mem_rss_mb": 454.0,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 18,
      "train_kl": 0.02600420080125332,
      "train_loss": 0.030355565696805628,
      "train_aux": 2.175689697265625,
      "val_kl": 0.04122805595397949,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 54.90321707725525,
      "ms_per_step": 36.99677700623669,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03873024880886078,
      "mem_rss_mb": 481.0,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 19,
      "train_kl": 0.02461893856525421,
      "train_loss": 0.028969127721593834,
      "train_aux": 2.175100564956665,
      "val_kl": 0.052891530096530914,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 52.81096410751343,
      "ms_per_step": 35.58690303740797,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03848811239004135,
      "mem_rss_mb": 541.9,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 20,
      "train_kl": 0.023843877017498016,
      "train_loss": 0.0281914336887744,
      "train_aux": 2.173783302307129,
      "val_kl": 0.04443640634417534,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.68099522590637,
      "ms_per_step": 30.782341796432867,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038404811173677444,
      "mem_rss_mb": 567.9,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 21,
      "train_kl": 0.022859662771224976,
      "train_loss": 0.027205503692158694,
      "train_aux": 2.1729254722595215,
      "val_kl": 0.04234740510582924,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.72780108451843,
      "ms_per_step": 30.140027684985466,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038336873054504395,
      "mem_rss_mb": 595.1,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 22,
      "train_kl": 0.021321838721632957,
      "train_loss": 0.025665227180015276,
      "train_aux": 2.171696186065674,
      "val_kl": 0.05207215994596481,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 43.85282588005066,
      "ms_per_step": 29.5504217520557,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03821704164147377,
      "mem_rss_mb": 618.9,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 23,
      "train_kl": 0.02096848003566265,
      "train_loss": 0.025310722611627437,
      "train_aux": 2.171128988265991,
      "val_kl": 0.04252913221716881,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.18748378753662,
      "ms_per_step": 29.775932471385865,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038306448608636856,
      "mem_rss_mb": 643.1,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 24,
      "train_kl": 0.019481200724840164,
      "train_loss": 0.02382078076608299,
      "train_aux": 2.1697916984558105,
      "val_kl": 0.04407675564289093,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.221073150634766,
      "ms_per_step": 29.798566813096205,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03831116110086441,
      "mem_rss_mb": 667.7,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 25,
      "train_kl": 0.01915527507662773,
      "train_loss": 0.023493829695782023,
      "train_aux": 2.169275999069214,
      "val_kl": 0.04463529586791992,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.578356981277466,
      "ms_per_step": 30.039324111372956,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038327109068632126,
      "mem_rss_mb": 692.0,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 26,
      "train_kl": 0.018703514710068703,
      "train_loss": 0.023041941085007914,
      "train_aux": 2.1692137718200684,
      "val_kl": 0.0502469465136528,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.68593978881836,
      "ms_per_step": 30.111819264702397,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03834592550992966,
      "mem_rss_mb": 715.3,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 27,
      "train_kl": 0.018255388364195824,
      "train_loss": 0.022592252512177214,
      "train_aux": 2.1684305667877197,
      "val_kl": 0.04727933183312416,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.94695782661438,
      "ms_per_step": 30.28770743033314,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03859817236661911,
      "mem_rss_mb": 739.4,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 28,
      "train_kl": 0.01686539500951767,
      "train_loss": 0.021200089058750232,
      "train_aux": 2.1673495769500732,
      "val_kl": 0.05355414003133774,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.08349013328552,
      "ms_per_step": 30.37971033240264,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03889412060379982,
      "mem_rss_mb": 764.2,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 29,
      "train_kl": 0.016549983993172646,
      "train_loss": 0.020883180633956302,
      "train_aux": 2.166598320007324,
      "val_kl": 0.046121492981910706,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.426079988479614,
      "ms_per_step": 30.610566029972787,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03916631639003754,
      "mem_rss_mb": 788.7,
      "mem_peak_rss_mb": 788.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 30,
      "train_kl": 0.015936603769659996,
      "train_loss": 0.020269869871365444,
      "train_aux": 2.1666345596313477,
      "val_kl": 0.04700782895088196,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.73830509185791,
      "ms_per_step": 30.820960304486462,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039450161159038544,
      "mem_rss_mb": 812.0,
      "mem_peak_rss_mb": 812.0,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 31,
      "train_kl": 0.015149926766753197,
      "train_loss": 0.019480971721352065,
      "train_aux": 2.165522575378418,
      "val_kl": 0.05115776136517525,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.71974968910217,
      "ms_per_step": 30.134602216376127,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039861224591732025,
      "mem_rss_mb": 835.5,
      "mem_peak_rss_mb": 835.5,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 32,
      "train_kl": 0.015065289102494717,
      "train_loss": 0.01939609258017043,
      "train_aux": 2.1653990745544434,
      "val_kl": 0.05138612166047096,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.574687004089355,
      "ms_per_step": 30.036851080922748,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04028840735554695,
      "mem_rss_mb": 858.2,
      "mem_peak_rss_mb": 858.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 33,
      "train_kl": 0.014306829310953617,
      "train_loss": 0.018636586302403446,
      "train_aux": 2.164885997772217,
      "val_kl": 0.050878603011369705,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.36713004112244,
      "ms_per_step": 29.896987898330483,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04065360501408577,
      "mem_rss_mb": 859.1,
      "mem_peak_rss_mb": 859.1,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 34,
      "train_kl": 0.014570491388440132,
      "train_loss": 0.01890006344202947,
      "train_aux": 2.164781093597412,
      "val_kl": 0.04752129316329956,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.56433320045471,
      "ms_per_step": 30.029874124295628,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04099172726273537,
      "mem_rss_mb": 832.0,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 35,
      "train_kl": 0.01379314437508583,
      "train_loss": 0.01812161309865863,
      "train_aux": 2.164235830307007,
      "val_kl": 0.048834700137376785,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.72681713104248,
      "ms_per_step": 30.139364643559624,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041420672088861465,
      "mem_rss_mb": 814.7,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 36,
      "train_kl": 0.013326982967555523,
      "train_loss": 0.01765452012429404,
      "train_aux": 2.1637704372406006,
      "val_kl": 0.047991495579481125,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.33128499984741,
      "ms_per_step": 30.546688005288015,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04172525182366371,
      "mem_rss_mb": 744.5,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 37,
      "train_kl": 0.012889648787677288,
      "train_loss": 0.01721613518911863,
      "train_aux": 2.1632442474365234,
      "val_kl": 0.05358145385980606,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.15936613082886,
      "ms_per_step": 30.430839710801116,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04207439348101616,
      "mem_rss_mb": 736.6,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 38,
      "train_kl": 0.012484483420848846,
      "train_loss": 0.01681034676072305,
      "train_aux": 2.1629278659820557,
      "val_kl": 0.046108443289995193,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 44.89854288101196,
      "ms_per_step": 30.255082803916416,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04237165302038193,
      "mem_rss_mb": 759.4,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 39,
      "train_kl": 0.012476669624447823,
      "train_loss": 0.016802221501511082,
      "train_aux": 2.162768602371216,
      "val_kl": 0.048790354281663895,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.61782503128052,
      "ms_per_step": 30.739774279838624,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042632002383470535,
      "mem_rss_mb": 769.6,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 40,
      "train_kl": 0.012219435535371304,
      "train_loss": 0.01654499844950049,
      "train_aux": 2.16277813911438,
      "val_kl": 0.04650486260652542,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.63989520072937,
      "ms_per_step": 30.754646361677473,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04289276525378227,
      "mem_rss_mb": 779.9,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 41,
      "train_kl": 0.012289481237530708,
      "train_loss": 0.016614495774917297,
      "train_aux": 2.1625027656555176,
      "val_kl": 0.049291640520095825,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.92613768577576,
      "ms_per_step": 30.947532133272073,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0430724062025547,
      "mem_rss_mb": 756.4,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 42,
      "train_kl": 0.011608640663325787,
      "train_loss": 0.01593257092653946,
      "train_aux": 2.161966562271118,
      "val_kl": 0.05385831743478775,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 46.088078022003174,
      "ms_per_step": 31.05665634905874,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043308112770318985,
      "mem_rss_mb": 747.0,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 43,
      "train_kl": 0.011206239461898804,
      "train_loss": 0.015530005313229175,
      "train_aux": 2.161879777908325,
      "val_kl": 0.04828783869743347,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 45.80316400527954,
      "ms_per_step": 30.864665771751714,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043613772839307785,
      "mem_rss_mb": 712.3,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 44,
      "train_kl": 0.011062233708798885,
      "train_loss": 0.015385310530129563,
      "train_aux": 2.161533832550049,
      "val_kl": 0.05460936948657036,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 35.0270209312439,
      "ms_per_step": 23.603113835070012,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04367130994796753,
      "mem_rss_mb": 740.7,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 45,
      "train_kl": 0.011221549473702908,
      "train_loss": 0.015545291568063738,
      "train_aux": 2.1618638038635254,
      "val_kl": 0.04973316937685013,
      "best_val_kl": 0.03948715329170227,
      "best_epoch": 15,
      "epoch_sec": 34.53062415122986,
      "ms_per_step": 23.268614657162978,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04376472905278206,
      "mem_rss_mb": 766.6,
      "mem_peak_rss_mb": 859.3,
      "mem_mps_driver_mb": 172.5
    }
  ],
  "duration_seconds": 2282.2564969062805,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 859 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.11,
      "used_gb": 5.8,
      "percent": 68.1
    },
    "epoch_sec_median": 45.68099522590637,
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
  "run_id": "az_opt7_entropy_0.002_9f_s43",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s43/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[entropy_l0.002] 9f seed 43: raw best val 0.03949@ep15; ema0.9999 val 0.03822@ep22 test 0.03555

