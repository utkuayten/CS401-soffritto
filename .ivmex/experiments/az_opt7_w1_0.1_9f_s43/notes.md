# Run az_opt7_w1_0.1_9f_s43

- **created_at:** 2026-12-27T23:42:01+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_w1_0.1_9f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "wasserstein_l0.1", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_w1_0.1_9f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "wasserstein"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt7_w1_0.1_9f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant wasserstein --eps 0.0 --lam 0.1 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + wasserstein {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1} on 9f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 wasserstein`
- duration: 2290.768729686737 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 870 MB; peak mps_driver_allocated 173 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.73, "used_gb": 5.62, "percent": 64.2}, "epoch_sec_median": 45.770681858062744, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09576 | 0.05614 | 47.43 | 31.96 | 172.7 | 611.9 |
| 2 | 0.05486 | 0.06199 | 53.64 | 36.15 | 172.7 | 452.6 |
| 3 | 0.04843 | 0.05151 | 51.39 | 34.63 | 172.7 | 485.9 |
| 4 | 0.04468 | 0.04562 | 51.24 | 34.53 | 172.7 | 511.3 |
| 5 | 0.04230 | 0.04735 | 51.3 | 34.57 | 172.7 | 526.5 |
| 6 | 0.04050 | 0.04709 | 51.65 | 34.8 | 172.7 | 535.6 |
| 7 | 0.03860 | 0.04390 | 51.94 | 35 | 172.7 | 537.1 |
| 8 | 0.03708 | 0.04550 | 52.36 | 35.28 | 172.7 | 523.4 |
| 9 | 0.03526 | 0.05288 | 53.19 | 35.84 | 172.7 | 529.5 |
| 10 | 0.03481 | 0.05544 | 53.56 | 36.09 | 172.7 | 550.4 |
| 11 | 0.03402 | 0.04306 | 53.84 | 36.28 | 172.7 | 560.1 |
| 12 | 0.03193 | 0.05362 | 63.13 | 42.54 | 172.7 | 396.7 |
| 13 | 0.03171 | 0.04488 | 69.3 | 46.7 | 172.7 | 486.3 |
| 14 | 0.03042 | 0.04607 | 68.43 | 46.11 | 172.7 | 434.4 |
| 15 | 0.02854 | 0.03962 | 68.18 | 45.94 | 172.7 | 477 |
| 16 | 0.02791 | 0.05267 | 69.01 | 46.5 | 172.7 | 440.9 |
| 17 | 0.02714 | 0.04501 | 65.37 | 44.05 | 172.7 | 487.6 |
| 18 | 0.02677 | 0.04368 | 53.65 | 36.15 | 172.7 | 517.6 |
| 19 | 0.02516 | 0.05450 | 52.51 | 35.38 | 172.7 | 567.9 |
| 20 | 0.02382 | 0.04548 | 45.36 | 30.56 | 172.7 | 593.1 |
| 21 | 0.02319 | 0.04241 | 44.44 | 29.94 | 172.7 | 618.5 |
| 22 | 0.02212 | 0.05175 | 43.81 | 29.52 | 172.7 | 643.4 |
| 23 | 0.02100 | 0.04323 | 44.17 | 29.77 | 172.7 | 666.8 |
| 24 | 0.02068 | 0.04722 | 44.58 | 30.04 | 172.7 | 691.4 |
| 25 | 0.01946 | 0.04692 | 45.01 | 30.33 | 172.7 | 715.7 |
| 26 | 0.01875 | 0.04876 | 44.91 | 30.26 | 172.7 | 738.8 |
| 27 | 0.01872 | 0.04614 | 45.03 | 30.34 | 172.7 | 762.5 |
| 28 | 0.01706 | 0.05186 | 45.39 | 30.59 | 172.7 | 786.9 |
| 29 | 0.01685 | 0.05149 | 45.39 | 30.59 | 172.7 | 810.2 |
| 30 | 0.01659 | 0.04922 | 45.93 | 30.95 | 172.7 | 830.9 |
| 31 | 0.01538 | 0.05343 | 44.77 | 30.17 | 172.7 | 853.2 |
| 32 | 0.01517 | 0.05433 | 44.51 | 30 | 172.7 | 865.7 |
| 33 | 0.01503 | 0.04692 | 44.81 | 30.19 | 172.7 | 858.2 |
| 34 | 0.01435 | 0.04769 | 45.17 | 30.44 | 172.7 | 820.7 |
| 35 | 0.01387 | 0.04938 | 45.34 | 30.55 | 172.7 | 787.1 |
| 36 | 0.01357 | 0.04905 | 45.76 | 30.84 | 172.7 | 710.4 |
| 37 | 0.01294 | 0.05266 | 45.21 | 30.46 | 172.7 | 727.9 |
| 38 | 0.01340 | 0.04619 | 45.59 | 30.72 | 172.7 | 736.7 |
| 39 | 0.01295 | 0.05186 | 45.77 | 30.84 | 172.7 | 754.2 |
| 40 | 0.01172 | 0.04676 | 45.75 | 30.83 | 172.7 | 743.9 |
| 41 | 0.01224 | 0.05007 | 46.02 | 31.01 | 172.7 | 732.2 |
| 42 | 0.01197 | 0.04912 | 46.66 | 31.44 | 172.7 | 716 |
| 43 | 0.01158 | 0.05086 | 43.66 | 29.42 | 172.7 | 715.9 |
| 44 | 0.01169 | 0.04933 | 34.56 | 23.29 | 172.7 | 740 |
| 45 | 0.01099 | 0.04911 | 34.86 | 23.49 | 172.7 | 765.3 |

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
        "best_val_kl": 0.03962375968694687,
        "best_epoch": 15,
        "val": {
          "KL": 0.03962375703810958,
          "MAE": 0.009960497287515274,
          "MSE": 0.0002590519084973768,
          "RMSE": 0.01609508957717778,
          "SpearmanR": 0.9395529059728769,
          "Wasserstein": 0.4263804213729475,
          "KSstat": 0.2853456014362657,
          "KL_batchmean_rows": 0.03962375968694687
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03962375703810958,
              "MAE": 0.009960497287515274,
              "MSE": 0.0002590519084973768,
              "RMSE": 0.01609508957717778,
              "SpearmanR": 0.9395529059728769,
              "Wasserstein": 0.4263804213729475,
              "KSstat": 0.2853456014362657,
              "KL_batchmean_rows": 0.03962375968694687
            },
            "window_matched_kl": 0.03964075818657875
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.038793965343805234,
          "MAE": 0.009737591407301705,
          "MSE": 0.0002471082274332013,
          "RMSE": 0.015719676441746544,
          "SpearmanR": 0.9307557848923684,
          "Wasserstein": 0.4317215052446557,
          "KSstat": 0.27847096188747733,
          "KL_batchmean_rows": 0.03879396989941597
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.038793965343805234,
              "MAE": 0.009737591407301705,
              "MSE": 0.0002471082274332013,
              "RMSE": 0.015719676441746544,
              "SpearmanR": 0.9307557848923684,
              "Wasserstein": 0.4317215052446557,
              "KSstat": 0.27847096188747733,
              "KL_batchmean_rows": 0.03879396989941597
            },
            "window_matched_kl": 0.038751132786273956
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03800681233406067,
        "best_epoch": 22,
        "val": {
          "KL": 0.038006812152331614,
          "MAE": 0.00974188719104215,
          "MSE": 0.0002482600017837246,
          "RMSE": 0.015756268650404658,
          "SpearmanR": 0.9405989979075556,
          "Wasserstein": 0.4208014779982094,
          "KSstat": 0.28757106523040094,
          "KL_batchmean_rows": 0.03800681233406067
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038006812152331614,
              "MAE": 0.00974188719104215,
              "MSE": 0.0002482600017837246,
              "RMSE": 0.015756268650404658,
              "SpearmanR": 0.9405989979075556,
              "Wasserstein": 0.4208014779982094,
              "KSstat": 0.28757106523040094,
              "KL_batchmean_rows": 0.03800681233406067
            },
            "window_matched_kl": 0.03799302130937576
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03564594668832087,
          "MAE": 0.009357366812245912,
          "MSE": 0.0002225188474026141,
          "RMSE": 0.014917065643169037,
          "SpearmanR": 0.933117174591064,
          "Wasserstein": 0.41720930472383777,
          "KSstat": 0.2793500453720508,
          "KL_batchmean_rows": 0.03564594313502312
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03564594668832087,
              "MAE": 0.009357366812245912,
              "MSE": 0.0002225188474026141,
              "RMSE": 0.014917065643169037,
              "SpearmanR": 0.933117174591064,
              "Wasserstein": 0.41720930472383777,
              "KSstat": 0.2793500453720508,
              "KL_batchmean_rows": 0.03564594313502312
            },
            "window_matched_kl": 0.03554850444197655
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09575938433408737,
      "train_loss": 0.10056657603789247,
      "train_aux": 0.04807068035006523,
      "val_kl": 0.0561366006731987,
      "best_val_kl": 0.0561366006731987,
      "best_epoch": 1,
      "epoch_sec": 47.425801038742065,
      "ms_per_step": 31.958086953330234,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05371801555156708,
      "mem_rss_mb": 611.9,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 2,
      "train_kl": 0.05486185848712921,
      "train_loss": 0.05826186526431528,
      "train_aux": 0.03400037810206413,
      "val_kl": 0.061987631022930145,
      "best_val_kl": 0.0561366006731987,
      "best_epoch": 1,
      "epoch_sec": 53.63938307762146,
      "ms_per_step": 36.1451368447584,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0515824593603611,
      "mem_rss_mb": 452.6,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 3,
      "train_kl": 0.04842955991625786,
      "train_loss": 0.05163308456682502,
      "train_aux": 0.03203493356704712,
      "val_kl": 0.05150691419839859,
      "best_val_kl": 0.05150691419839859,
      "best_epoch": 3,
      "epoch_sec": 51.3857626914978,
      "ms_per_step": 34.62652472472898,
      "steps": 1484,
      "ema0.9999_val_kl": 0.049636777490377426,
      "mem_rss_mb": 485.9,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 4,
      "train_kl": 0.0446830578148365,
      "train_loss": 0.04775553449022292,
      "train_aux": 0.030724724754691124,
      "val_kl": 0.045616265386343,
      "best_val_kl": 0.045616265386343,
      "best_epoch": 4,
      "epoch_sec": 51.23966598510742,
      "ms_per_step": 34.528076809371576,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04807046428322792,
      "mem_rss_mb": 511.3,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 5,
      "train_kl": 0.04229961708188057,
      "train_loss": 0.0452867907446592,
      "train_aux": 0.029871826991438866,
      "val_kl": 0.04734908044338226,
      "best_val_kl": 0.045616265386343,
      "best_epoch": 4,
      "epoch_sec": 51.29769492149353,
      "ms_per_step": 34.567179866235534,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046848975121974945,
      "mem_rss_mb": 526.5,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 6,
      "train_kl": 0.040504250675439835,
      "train_loss": 0.04342185267798732,
      "train_aux": 0.02917620912194252,
      "val_kl": 0.047087229788303375,
      "best_val_kl": 0.045616265386343,
      "best_epoch": 4,
      "epoch_sec": 51.648767948150635,
      "ms_per_step": 34.80375198662442,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04589373618364334,
      "mem_rss_mb": 535.6,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 7,
      "train_kl": 0.038599662482738495,
      "train_loss": 0.041453061211175146,
      "train_aux": 0.028534118086099625,
      "val_kl": 0.0438992977142334,
      "best_val_kl": 0.0438992977142334,
      "best_epoch": 7,
      "epoch_sec": 51.93988490104675,
      "ms_per_step": 34.99992244005846,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04510927200317383,
      "mem_rss_mb": 537.1,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 8,
      "train_kl": 0.03708265349268913,
      "train_loss": 0.039858051811341645,
      "train_aux": 0.027753757312893867,
      "val_kl": 0.045500896871089935,
      "best_val_kl": 0.0438992977142334,
      "best_epoch": 7,
      "epoch_sec": 52.36239981651306,
      "ms_per_step": 35.28463599495489,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04422922432422638,
      "mem_rss_mb": 523.4,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 9,
      "train_kl": 0.035259637981653214,
      "train_loss": 0.03796886396323165,
      "train_aux": 0.027092115953564644,
      "val_kl": 0.05287715420126915,
      "best_val_kl": 0.0438992977142334,
      "best_epoch": 7,
      "epoch_sec": 53.19173288345337,
      "ms_per_step": 35.84348577052114,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04344673827290535,
      "mem_rss_mb": 529.5,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 10,
      "train_kl": 0.034812722355127335,
      "train_loss": 0.0375103121457533,
      "train_aux": 0.026975899934768677,
      "val_kl": 0.055443309247493744,
      "best_val_kl": 0.0438992977142334,
      "best_epoch": 7,
      "epoch_sec": 53.55958890914917,
      "ms_per_step": 36.09136718945362,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042746104300022125,
      "mem_rss_mb": 550.4,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 11,
      "train_kl": 0.03402388468384743,
      "train_loss": 0.03669585989954078,
      "train_aux": 0.026720039546489716,
      "val_kl": 0.04306327924132347,
      "best_val_kl": 0.04306327924132347,
      "best_epoch": 11,
      "epoch_sec": 53.83966112136841,
      "ms_per_step": 36.28009509526173,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04216667264699936,
      "mem_rss_mb": 560.1,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 12,
      "train_kl": 0.03192705661058426,
      "train_loss": 0.03449195563623729,
      "train_aux": 0.02564895711839199,
      "val_kl": 0.053619708865880966,
      "best_val_kl": 0.04306327924132347,
      "best_epoch": 11,
      "epoch_sec": 63.12507700920105,
      "ms_per_step": 42.537113887601784,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04146052151918411,
      "mem_rss_mb": 396.7,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 13,
      "train_kl": 0.03170771896839142,
      "train_loss": 0.03427563370864381,
      "train_aux": 0.025678982958197594,
      "val_kl": 0.044877152889966965,
      "best_val_kl": 0.04306327924132347,
      "best_epoch": 11,
      "epoch_sec": 69.30038404464722,
      "ms_per_step": 46.698371997740715,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040935344994068146,
      "mem_rss_mb": 486.3,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 14,
      "train_kl": 0.030423281714320183,
      "train_loss": 0.0329346645047044,
      "train_aux": 0.025113655254244804,
      "val_kl": 0.046071164309978485,
      "best_val_kl": 0.04306327924132347,
      "best_epoch": 11,
      "epoch_sec": 68.42989420890808,
      "ms_per_step": 46.111788550477144,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04042491689324379,
      "mem_rss_mb": 434.4,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 15,
      "train_kl": 0.028542159125208855,
      "train_loss": 0.030971322781711445,
      "train_aux": 0.024292007088661194,
      "val_kl": 0.03962375968694687,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 68.17787599563599,
      "ms_per_step": 45.94196495662802,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03994731977581978,
      "mem_rss_mb": 477.0,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 16,
      "train_kl": 0.027911078184843063,
      "train_loss": 0.030301982783794687,
      "train_aux": 0.02390882559120655,
      "val_kl": 0.05266650766134262,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 69.00671195983887,
      "ms_per_step": 46.50047975730382,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03946252539753914,
      "mem_rss_mb": 440.9,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 17,
      "train_kl": 0.02714482881128788,
      "train_loss": 0.029506203802145095,
      "train_aux": 0.02361387386918068,
      "val_kl": 0.0450085885822773,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 65.3746509552002,
      "ms_per_step": 44.05299929595701,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03902387246489525,
      "mem_rss_mb": 487.6,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 18,
      "train_kl": 0.026766883209347725,
      "train_loss": 0.029100141780298922,
      "train_aux": 0.0233325082808733,
      "val_kl": 0.04368000477552414,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 53.645302057266235,
      "ms_per_step": 36.149125375516334,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03857804834842682,
      "mem_rss_mb": 517.6,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 19,
      "train_kl": 0.025159170851111412,
      "train_loss": 0.027412142482489212,
      "train_aux": 0.022529849782586098,
      "val_kl": 0.054502639919519424,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 52.5095579624176,
      "ms_per_step": 35.3837991660496,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03827454894781113,
      "mem_rss_mb": 567.9,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 20,
      "train_kl": 0.02381705306470394,
      "train_loss": 0.026008115628850435,
      "train_aux": 0.021910516545176506,
      "val_kl": 0.04548322781920433,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.3568959236145,
      "ms_per_step": 30.563946040171498,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038119181990623474,
      "mem_rss_mb": 593.1,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 21,
      "train_kl": 0.02319236844778061,
      "train_loss": 0.025346336017779424,
      "train_aux": 0.021539654582738876,
      "val_kl": 0.04240689426660538,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.436930894851685,
      "ms_per_step": 29.944023514051,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03804115951061249,
      "mem_rss_mb": 618.5,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 22,
      "train_kl": 0.022115450352430344,
      "train_loss": 0.024210502720577537,
      "train_aux": 0.020950403064489365,
      "val_kl": 0.051745329052209854,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 43.81388592720032,
      "ms_per_step": 29.524181891644417,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03800681233406067,
      "mem_rss_mb": 643.4,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 23,
      "train_kl": 0.02100490592420101,
      "train_loss": 0.02304449843414032,
      "train_aux": 0.020395951345562935,
      "val_kl": 0.04323239624500275,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.172786235809326,
      "ms_per_step": 29.766028460787954,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03808050975203514,
      "mem_rss_mb": 666.8,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 24,
      "train_kl": 0.020683366805315018,
      "train_loss": 0.02269441833886106,
      "train_aux": 0.020110348239541054,
      "val_kl": 0.04721692204475403,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.582664012908936,
      "ms_per_step": 30.042226423793082,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038158927112817764,
      "mem_rss_mb": 691.4,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 25,
      "train_kl": 0.019457828253507614,
      "train_loss": 0.021392950352949837,
      "train_aux": 0.019351420924067497,
      "val_kl": 0.046919599175453186,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.01472306251526,
      "ms_per_step": 30.333371335926724,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03848696127533913,
      "mem_rss_mb": 715.7,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 26,
      "train_kl": 0.0187549889087677,
      "train_loss": 0.02065415520849818,
      "train_aux": 0.01899159513413906,
      "val_kl": 0.048757828772068024,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.909144163131714,
      "ms_per_step": 30.262226525021372,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03875322267413139,
      "mem_rss_mb": 738.8,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 27,
      "train_kl": 0.01872108317911625,
      "train_loss": 0.020623552075500318,
      "train_aux": 0.01902461051940918,
      "val_kl": 0.04614214971661568,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.030561685562134,
      "ms_per_step": 30.344044262508177,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03909555450081825,
      "mem_rss_mb": 762.5,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 28,
      "train_kl": 0.017059866338968277,
      "train_loss": 0.018857579428810986,
      "train_aux": 0.01797713153064251,
      "val_kl": 0.05185798928141594,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.39411520957947,
      "ms_per_step": 30.589026421549505,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0394560843706131,
      "mem_rss_mb": 786.9,
      "mem_peak_rss_mb": 804.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 29,
      "train_kl": 0.016853956505656242,
      "train_loss": 0.01862556047008547,
      "train_aux": 0.017715930938720703,
      "val_kl": 0.051490359008312225,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.38852095603943,
      "ms_per_step": 30.58525670892145,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039930615574121475,
      "mem_rss_mb": 810.2,
      "mem_peak_rss_mb": 810.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 30,
      "train_kl": 0.01658805087208748,
      "train_loss": 0.01834943958088635,
      "train_aux": 0.017613910138607025,
      "val_kl": 0.049223415553569794,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.93471384048462,
      "ms_per_step": 30.95331121326457,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04022035002708435,
      "mem_rss_mb": 830.9,
      "mem_peak_rss_mb": 830.9,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 31,
      "train_kl": 0.015384402126073837,
      "train_loss": 0.017068927071966177,
      "train_aux": 0.016845379024744034,
      "val_kl": 0.05342899635434151,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.76909399032593,
      "ms_per_step": 30.16785309321154,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04052199423313141,
      "mem_rss_mb": 853.2,
      "mem_peak_rss_mb": 853.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 32,
      "train_kl": 0.015170831233263016,
      "train_loss": 0.016855613401557716,
      "train_aux": 0.016847718507051468,
      "val_kl": 0.05432584509253502,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.51423215866089,
      "ms_per_step": 29.996113314461514,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040885213762521744,
      "mem_rss_mb": 865.7,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 33,
      "train_kl": 0.015029579401016235,
      "train_loss": 0.016674868518065825,
      "train_aux": 0.016452958807349205,
      "val_kl": 0.04691646993160248,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 44.80718207359314,
      "ms_per_step": 30.193518917515593,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041207149624824524,
      "mem_rss_mb": 858.2,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 34,
      "train_kl": 0.014354280196130276,
      "train_loss": 0.015960642050190915,
      "train_aux": 0.01606352999806404,
      "val_kl": 0.047686826437711716,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.169759035110474,
      "ms_per_step": 30.437843015573094,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04160560294985771,
      "mem_rss_mb": 820.7,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 35,
      "train_kl": 0.013872054405510426,
      "train_loss": 0.015458979109290881,
      "train_aux": 0.015869159251451492,
      "val_kl": 0.0493839792907238,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.336073875427246,
      "ms_per_step": 30.54991501039572,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041852373629808426,
      "mem_rss_mb": 787.1,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 36,
      "train_kl": 0.013568401336669922,
      "train_loss": 0.015128364027772253,
      "train_aux": 0.015599580481648445,
      "val_kl": 0.049050793051719666,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.759544134140015,
      "ms_per_step": 30.83527232758761,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04208793118596077,
      "mem_rss_mb": 710.4,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 37,
      "train_kl": 0.012941825203597546,
      "train_loss": 0.014462761500852135,
      "train_aux": 0.015209367498755455,
      "val_kl": 0.052659403532743454,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.209728956222534,
      "ms_per_step": 30.464776924678258,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04225769639015198,
      "mem_rss_mb": 727.9,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 38,
      "train_kl": 0.013403958640992641,
      "train_loss": 0.014956586813180787,
      "train_aux": 0.015526269562542439,
      "val_kl": 0.046187203377485275,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.59084177017212,
      "ms_per_step": 30.721591489334312,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04254541173577309,
      "mem_rss_mb": 736.7,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 39,
      "train_kl": 0.01295007485896349,
      "train_loss": 0.014476256050467826,
      "train_aux": 0.015261928550899029,
      "val_kl": 0.0518576018512249,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.770681858062744,
      "ms_per_step": 30.842777532387295,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042826078832149506,
      "mem_rss_mb": 754.2,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 40,
      "train_kl": 0.011720193549990654,
      "train_loss": 0.013144661907206354,
      "train_aux": 0.014244654215872288,
      "val_kl": 0.04676458239555359,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 45.751879930496216,
      "ms_per_step": 30.830107769876157,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04298275709152222,
      "mem_rss_mb": 743.9,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 41,
      "train_kl": 0.012235201895236969,
      "train_loss": 0.013701921482666517,
      "train_aux": 0.014667220413684845,
      "val_kl": 0.050067175179719925,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 46.01915502548218,
      "ms_per_step": 31.01021228132222,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04319004341959953,
      "mem_rss_mb": 732.2,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 42,
      "train_kl": 0.011971884407103062,
      "train_loss": 0.013432273480344684,
      "train_aux": 0.014603964984416962,
      "val_kl": 0.04912286624312401,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 46.659141302108765,
      "ms_per_step": 31.4414698801272,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04342645779252052,
      "mem_rss_mb": 716.0,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 43,
      "train_kl": 0.011582886800169945,
      "train_loss": 0.012991136017069584,
      "train_aux": 0.014082471840083599,
      "val_kl": 0.050861746072769165,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 43.66141486167908,
      "ms_per_step": 29.421438586037112,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04360445961356163,
      "mem_rss_mb": 715.9,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 44,
      "train_kl": 0.011692032217979431,
      "train_loss": 0.013118221571351929,
      "train_aux": 0.014261944219470024,
      "val_kl": 0.04933472350239754,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 34.55861496925354,
      "ms_per_step": 23.2874763943757,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04381513223052025,
      "mem_rss_mb": 740.0,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 45,
      "train_kl": 0.010992844589054585,
      "train_loss": 0.01236566413172799,
      "train_aux": 0.013728088699281216,
      "val_kl": 0.04911395162343979,
      "best_val_kl": 0.03962375968694687,
      "best_epoch": 15,
      "epoch_sec": 34.864465951919556,
      "ms_per_step": 23.49357543929889,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04396553710103035,
      "mem_rss_mb": 765.3,
      "mem_peak_rss_mb": 870.0,
      "mem_mps_driver_mb": 172.7
    }
  ],
  "duration_seconds": 2290.768729686737,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 870 MB; peak mps_driver_allocated 173 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.73,
      "used_gb": 5.62,
      "percent": 64.2
    },
    "epoch_sec_median": 45.770681858062744,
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
  "run_id": "az_opt7_w1_0.1_9f_s43",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s43/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[wasserstein_l0.1] 9f seed 43: raw best val 0.03962@ep15; ema0.9999 val 0.03801@ep22 test 0.03565

