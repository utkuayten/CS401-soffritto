# Run az_opt7_label_ordinal_0.03_10f_s42

- **created_at:** 2026-12-27T23:51:45+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_label_ordinal_0.03_10f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "label_ordinal_e0.03", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_label_ordinal_0.03_10f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "label_ordinal"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt7_label_ordinal_0.03_10f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant label_ordinal --eps 0.03 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + label_ordinal {'"'"'variant'"'"': '"'"'label_ordinal'"'"', '"'"'eps'"'"': 0.03} on 10f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 label_ordinal`
- duration: 2266.967194080353 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 856 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.56, "used_gb": 6.34, "percent": 65.2}, "epoch_sec_median": 44.94033479690552, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09514 | 0.06905 | 67.51 | 45.49 | 171.3 | 411.8 |
| 2 | 0.05355 | 0.09033 | 69.08 | 46.55 | 171.3 | 402.4 |
| 3 | 0.04994 | 0.06383 | 67.7 | 45.62 | 171.3 | 416.3 |
| 4 | 0.04510 | 0.05210 | 68.74 | 46.32 | 171.3 | 434.4 |
| 5 | 0.04264 | 0.04348 | 67.42 | 45.43 | 171.3 | 405.5 |
| 6 | 0.03997 | 0.04908 | 58.39 | 39.35 | 171.3 | 464 |
| 7 | 0.03930 | 0.04910 | 52.3 | 35.24 | 171.3 | 489.2 |
| 8 | 0.03681 | 0.04731 | 48.69 | 32.81 | 171.3 | 526.2 |
| 9 | 0.03632 | 0.04430 | 45.01 | 30.33 | 171.3 | 550.8 |
| 10 | 0.03460 | 0.04454 | 43.53 | 29.33 | 171.3 | 575 |
| 11 | 0.03328 | 0.04741 | 43.92 | 29.59 | 171.3 | 597.4 |
| 12 | 0.03295 | 0.04526 | 44.09 | 29.71 | 171.3 | 621 |
| 13 | 0.03109 | 0.04390 | 44.3 | 29.85 | 171.3 | 644.6 |
| 14 | 0.03015 | 0.04307 | 44.6 | 30.05 | 171.3 | 667.2 |
| 15 | 0.02859 | 0.04057 | 44.71 | 30.13 | 171.3 | 692 |
| 16 | 0.02862 | 0.04046 | 44.95 | 30.29 | 171.3 | 717.6 |
| 17 | 0.02698 | 0.03808 | 44.94 | 30.28 | 171.3 | 741.8 |
| 18 | 0.02614 | 0.04538 | 45.13 | 30.41 | 171.3 | 765.8 |
| 19 | 0.02559 | 0.04115 | 44.81 | 30.2 | 171.3 | 790.8 |
| 20 | 0.02387 | 0.04289 | 44.06 | 29.69 | 171.3 | 812.5 |
| 21 | 0.02287 | 0.04772 | 44.29 | 29.85 | 171.3 | 820.2 |
| 22 | 0.02166 | 0.05864 | 44.62 | 30.07 | 171.3 | 812.3 |
| 23 | 0.02158 | 0.04881 | 44.77 | 30.17 | 171.3 | 768.1 |
| 24 | 0.01961 | 0.04199 | 44.87 | 30.24 | 171.3 | 738.7 |
| 25 | 0.01931 | 0.04106 | 45.51 | 30.67 | 171.3 | 670.7 |
| 26 | 0.01840 | 0.04791 | 45.2 | 30.46 | 171.3 | 693.1 |
| 27 | 0.01759 | 0.04464 | 45.48 | 30.65 | 171.3 | 702.4 |
| 28 | 0.01695 | 0.04574 | 45.37 | 30.58 | 171.3 | 719.8 |
| 29 | 0.01617 | 0.04765 | 45.71 | 30.8 | 171.3 | 699.5 |
| 30 | 0.01593 | 0.04686 | 45.9 | 30.93 | 171.3 | 708.6 |
| 31 | 0.01548 | 0.04355 | 47.11 | 31.75 | 171.3 | 672.8 |
| 32 | 0.01458 | 0.04585 | 39.13 | 26.37 | 171.3 | 696.2 |
| 33 | 0.01449 | 0.04676 | 34.39 | 23.17 | 171.3 | 719.6 |
| 34 | 0.01414 | 0.04416 | 34.38 | 23.16 | 171.3 | 745 |
| 35 | 0.01334 | 0.04964 | 31.77 | 21.41 | 171.3 | 773.2 |
| 36 | 0.01352 | 0.04518 | 35.74 | 24.08 | 171.3 | 798 |
| 37 | 0.01260 | 0.04816 | 43.18 | 29.1 | 171.3 | 824.4 |
| 38 | 0.01202 | 0.04205 | 43.91 | 29.59 | 171.3 | 753.5 |
| 39 | 0.01261 | 0.04625 | 44.03 | 29.67 | 171.3 | 772.8 |
| 40 | 0.01187 | 0.04387 | 44.34 | 29.88 | 171.3 | 784 |
| 41 | 0.01264 | 0.04562 | 45.83 | 30.89 | 171.3 | 790.6 |
| 42 | 0.01170 | 0.04372 | 46.31 | 31.21 | 171.3 | 813.4 |
| 43 | 0.01141 | 0.04452 | 44.79 | 30.18 | 171.3 | 835.7 |
| 44 | 0.01115 | 0.04459 | 44.67 | 30.1 | 171.3 | 848.6 |
| 45 | 0.01078 | 0.04440 | 45.41 | 30.6 | 171.3 | 850.6 |
| 46 | 0.01048 | 0.04394 | 45.72 | 30.81 | 171.3 | 847.6 |
| 47 | 0.01048 | 0.04470 | 45.93 | 30.95 | 171.3 | 849.7 |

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
        "best_val_kl": 0.03807893395423889,
        "best_epoch": 17,
        "val": {
          "KL": 0.038078932827071095,
          "MAE": 0.009776387009425576,
          "MSE": 0.0002458611949356346,
          "RMSE": 0.015679961573155547,
          "SpearmanR": 0.9407990836774922,
          "Wasserstein": 0.4204379731457709,
          "KSstat": 0.28355026929982047,
          "KL_batchmean_rows": 0.03807893395423889
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038078932827071095,
              "MAE": 0.009776387009425576,
              "MSE": 0.0002458611949356346,
              "RMSE": 0.015679961573155547,
              "SpearmanR": 0.9407990836774922,
              "Wasserstein": 0.4204379731457709,
              "KSstat": 0.28355026929982047,
              "KL_batchmean_rows": 0.03807893395423889
            },
            "window_matched_kl": 0.037941914051771164
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.043721346749151194,
          "MAE": 0.010100159378270685,
          "MSE": 0.00027742804007230867,
          "RMSE": 0.016656171230877422,
          "SpearmanR": 0.9283704070781202,
          "Wasserstein": 0.4394442694404411,
          "KSstat": 0.2769396551724138,
          "KL_batchmean_rows": 0.04372134432196617
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.043721346749151194,
              "MAE": 0.010100159378270685,
              "MSE": 0.00027742804007230867,
              "RMSE": 0.016656171230877422,
              "SpearmanR": 0.9283704070781202,
              "Wasserstein": 0.4394442694404411,
              "KSstat": 0.2769396551724138,
              "KL_batchmean_rows": 0.04372134432196617
            },
            "window_matched_kl": 0.04380699619650841
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03662635385990143,
        "best_epoch": 25,
        "val": {
          "KL": 0.03662635566515296,
          "MAE": 0.009519640255132408,
          "MSE": 0.00023443084714435037,
          "RMSE": 0.015311134743850645,
          "SpearmanR": 0.9424643892192014,
          "Wasserstein": 0.4146949544622363,
          "KSstat": 0.285364302812687,
          "KL_batchmean_rows": 0.03662635385990143
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03662635566515296,
              "MAE": 0.009519640255132408,
              "MSE": 0.00023443084714435037,
              "RMSE": 0.015311134743850645,
              "SpearmanR": 0.9424643892192014,
              "Wasserstein": 0.4146949544622363,
              "KSstat": 0.285364302812687,
              "KL_batchmean_rows": 0.03662635385990143
            },
            "window_matched_kl": 0.036590516567230225
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.037565542905145494,
          "MAE": 0.009543953299074157,
          "MSE": 0.00023799857548020866,
          "RMSE": 0.015427202451520777,
          "SpearmanR": 0.9325994412895457,
          "Wasserstein": 0.4205050121480923,
          "KSstat": 0.27886796733212343,
          "KL_batchmean_rows": 0.03756554797291756
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.037565542905145494,
              "MAE": 0.009543953299074157,
              "MSE": 0.00023799857548020866,
              "RMSE": 0.015427202451520777,
              "SpearmanR": 0.9325994412895457,
              "Wasserstein": 0.4205050121480923,
              "KSstat": 0.27886796733212343,
              "KL_batchmean_rows": 0.03756554797291756
            },
            "window_matched_kl": 0.037482850253582
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09513544291257858,
      "train_loss": 0.09420073455030224,
      "train_aux": NaN,
      "val_kl": 0.06905196607112885,
      "best_val_kl": 0.06905196607112885,
      "best_epoch": 1,
      "epoch_sec": 67.50608420372009,
      "ms_per_step": 45.489275069892244,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0676025003194809,
      "mem_rss_mb": 411.8,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05355148762464523,
      "train_loss": 0.05284421063441614,
      "train_aux": NaN,
      "val_kl": 0.09032907336950302,
      "best_val_kl": 0.06905196607112885,
      "best_epoch": 1,
      "epoch_sec": 69.07934617996216,
      "ms_per_step": 46.549424649570184,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06154030188918114,
      "mem_rss_mb": 402.4,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04993683844804764,
      "train_loss": 0.04926991413780641,
      "train_aux": NaN,
      "val_kl": 0.06382550299167633,
      "best_val_kl": 0.06382550299167633,
      "best_epoch": 3,
      "epoch_sec": 67.69753384590149,
      "ms_per_step": 45.61828426273685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.056631796061992645,
      "mem_rss_mb": 416.3,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04509957134723663,
      "train_loss": 0.04447226360868858,
      "train_aux": NaN,
      "val_kl": 0.052101410925388336,
      "best_val_kl": 0.052101410925388336,
      "best_epoch": 4,
      "epoch_sec": 68.73844528198242,
      "ms_per_step": 46.319707063330476,
      "steps": 1484,
      "ema0.9999_val_kl": 0.052781540900468826,
      "mem_rss_mb": 434.4,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.042635269463062286,
      "train_loss": 0.042025794124979476,
      "train_aux": NaN,
      "val_kl": 0.043483879417181015,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 67.4176561832428,
      "ms_per_step": 45.42968745501536,
      "steps": 1484,
      "ema0.9999_val_kl": 0.049656301736831665,
      "mem_rss_mb": 405.5,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.03997458145022392,
      "train_loss": 0.039398598864051816,
      "train_aux": NaN,
      "val_kl": 0.04908335953950882,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 58.3932421207428,
      "ms_per_step": 39.3485459034655,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04726482555270195,
      "mem_rss_mb": 464.0,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.039302412420511246,
      "train_loss": 0.03872669351816412,
      "train_aux": NaN,
      "val_kl": 0.04910259321331978,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 52.300413846969604,
      "ms_per_step": 35.242866473699195,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04565710201859474,
      "mem_rss_mb": 489.2,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03680522367358208,
      "train_loss": 0.03625633464554607,
      "train_aux": NaN,
      "val_kl": 0.047309760004282,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 48.69076991081238,
      "ms_per_step": 32.81049185364716,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04418599605560303,
      "mem_rss_mb": 526.2,
      "mem_peak_rss_mb": 541.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03632482886314392,
      "train_loss": 0.035783134987856666,
      "train_aux": NaN,
      "val_kl": 0.04429984837770462,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 45.00536131858826,
      "ms_per_step": 30.327062883145725,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043029122054576874,
      "mem_rss_mb": 550.8,
      "mem_peak_rss_mb": 550.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.034603748470544815,
      "train_loss": 0.03407830488159044,
      "train_aux": NaN,
      "val_kl": 0.044537950307130814,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 43.52514696121216,
      "ms_per_step": 29.329613855264256,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0420709028840065,
      "mem_rss_mb": 575.0,
      "mem_peak_rss_mb": 575.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03328090161085129,
      "train_loss": 0.032762741196758136,
      "train_aux": NaN,
      "val_kl": 0.04740646481513977,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 43.91874575614929,
      "ms_per_step": 29.594842153739414,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041209351271390915,
      "mem_rss_mb": 597.4,
      "mem_peak_rss_mb": 597.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03295009210705757,
      "train_loss": 0.03244032396743897,
      "train_aux": NaN,
      "val_kl": 0.04526268318295479,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 44.09497284889221,
      "ms_per_step": 29.71359356394354,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04038163647055626,
      "mem_rss_mb": 621.0,
      "mem_peak_rss_mb": 621.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.031091274693608284,
      "train_loss": 0.030596705537773286,
      "train_aux": NaN,
      "val_kl": 0.043895307928323746,
      "best_val_kl": 0.043483879417181015,
      "best_epoch": 5,
      "epoch_sec": 44.29594874382019,
      "ms_per_step": 29.84902206456886,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03973416984081268,
      "mem_rss_mb": 644.6,
      "mem_peak_rss_mb": 644.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.03014688566327095,
      "train_loss": 0.02966060950900244,
      "train_aux": NaN,
      "val_kl": 0.04306863620877266,
      "best_val_kl": 0.04306863620877266,
      "best_epoch": 14,
      "epoch_sec": 44.60152077674866,
      "ms_per_step": 30.054933137970792,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03910902515053749,
      "mem_rss_mb": 667.2,
      "mem_peak_rss_mb": 667.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028585055842995644,
      "train_loss": 0.02811549137289686,
      "train_aux": NaN,
      "val_kl": 0.040573056787252426,
      "best_val_kl": 0.040573056787252426,
      "best_epoch": 15,
      "epoch_sec": 44.711671113967896,
      "ms_per_step": 30.12915843259292,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03855545073747635,
      "mem_rss_mb": 692.0,
      "mem_peak_rss_mb": 692.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028624843806028366,
      "train_loss": 0.028151038129233388,
      "train_aux": NaN,
      "val_kl": 0.04046420007944107,
      "best_val_kl": 0.04046420007944107,
      "best_epoch": 16,
      "epoch_sec": 44.95405602455139,
      "ms_per_step": 30.2924905825818,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038107018917798996,
      "mem_rss_mb": 717.6,
      "mem_peak_rss_mb": 717.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.026983773335814476,
      "train_loss": 0.026525676646381287,
      "train_aux": NaN,
      "val_kl": 0.03807893395423889,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.94033479690552,
      "ms_per_step": 30.2832444723083,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03782865032553673,
      "mem_rss_mb": 741.8,
      "mem_peak_rss_mb": 741.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.026141434907913208,
      "train_loss": 0.025693957063237197,
      "train_aux": NaN,
      "val_kl": 0.045378874987363815,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.12872672080994,
      "ms_per_step": 30.41019320809295,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037560444325208664,
      "mem_rss_mb": 765.8,
      "mem_peak_rss_mb": 765.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02558712102472782,
      "train_loss": 0.02514404485227467,
      "train_aux": NaN,
      "val_kl": 0.041154373437166214,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.812249183654785,
      "ms_per_step": 30.1969334121663,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037371084094047546,
      "mem_rss_mb": 790.8,
      "mem_peak_rss_mb": 790.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023874210193753242,
      "train_loss": 0.023444127570214513,
      "train_aux": NaN,
      "val_kl": 0.04288782551884651,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.06337904930115,
      "ms_per_step": 29.692303941577592,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037156108766794205,
      "mem_rss_mb": 812.5,
      "mem_peak_rss_mb": 812.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02287386544048786,
      "train_loss": 0.022451994352088115,
      "train_aux": NaN,
      "val_kl": 0.047715749591588974,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.29184007644653,
      "ms_per_step": 29.846253420786073,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03704909235239029,
      "mem_rss_mb": 820.2,
      "mem_peak_rss_mb": 823.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021660570055246353,
      "train_loss": 0.02124908745943153,
      "train_aux": NaN,
      "val_kl": 0.05864269658923149,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.62165093421936,
      "ms_per_step": 30.06849793411008,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03687224164605141,
      "mem_rss_mb": 812.3,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.021578794345259666,
      "train_loss": 0.02117062412040005,
      "train_aux": NaN,
      "val_kl": 0.048809751868247986,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.76646614074707,
      "ms_per_step": 30.166082305085627,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036728452891111374,
      "mem_rss_mb": 768.1,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.01960986666381359,
      "train_loss": 0.019215145441685157,
      "train_aux": NaN,
      "val_kl": 0.041992612183094025,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.869616746902466,
      "ms_per_step": 30.235590799799507,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0366656556725502,
      "mem_rss_mb": 738.7,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019305773079395294,
      "train_loss": 0.018916895487621273,
      "train_aux": NaN,
      "val_kl": 0.04105513542890549,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.512150049209595,
      "ms_per_step": 30.668564723187057,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03662635385990143,
      "mem_rss_mb": 670.7,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018404169008135796,
      "train_loss": 0.018022579821426993,
      "train_aux": NaN,
      "val_kl": 0.04791383445262909,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.19750499725342,
      "ms_per_step": 30.456539755561604,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03669118881225586,
      "mem_rss_mb": 693.1,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01758856140077114,
      "train_loss": 0.017214065335307102,
      "train_aux": NaN,
      "val_kl": 0.04463528096675873,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.48299312591553,
      "ms_per_step": 30.648917200751704,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03694821894168854,
      "mem_rss_mb": 702.4,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016952551901340485,
      "train_loss": 0.01658495717226874,
      "train_aux": NaN,
      "val_kl": 0.04574229195713997,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.37483191490173,
      "ms_per_step": 30.57603228766963,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03723302483558655,
      "mem_rss_mb": 719.8,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016168061643838882,
      "train_loss": 0.01580403436106545,
      "train_aux": NaN,
      "val_kl": 0.04765259474515915,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.71350598335266,
      "ms_per_step": 30.80424931492767,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037589363753795624,
      "mem_rss_mb": 699.5,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.0159273911267519,
      "train_loss": 0.015571655815561984,
      "train_aux": NaN,
      "val_kl": 0.04685618728399277,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.89618992805481,
      "ms_per_step": 30.927351703540978,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03780641779303551,
      "mem_rss_mb": 708.6,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015476920641958714,
      "train_loss": 0.015120565397470838,
      "train_aux": NaN,
      "val_kl": 0.043545424938201904,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 47.114421129226685,
      "ms_per_step": 31.74826221646003,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03807925432920456,
      "mem_rss_mb": 672.8,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014580760151147842,
      "train_loss": 0.014233412140725788,
      "train_aux": NaN,
      "val_kl": 0.045850127935409546,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 39.13258504867554,
      "ms_per_step": 26.369666474848746,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038310471922159195,
      "mem_rss_mb": 696.2,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014489558525383472,
      "train_loss": 0.014146941798084319,
      "train_aux": NaN,
      "val_kl": 0.04675798863172531,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 34.390849113464355,
      "ms_per_step": 23.17442662632369,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03860708326101303,
      "mem_rss_mb": 719.6,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014142094179987907,
      "train_loss": 0.013802431604098907,
      "train_aux": NaN,
      "val_kl": 0.044157229363918304,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 34.37521505355835,
      "ms_per_step": 23.163891545524493,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038818053901195526,
      "mem_rss_mb": 745.0,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013337510637938976,
      "train_loss": 0.013005631430421527,
      "train_aux": NaN,
      "val_kl": 0.04963761568069458,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 31.76745104789734,
      "ms_per_step": 21.40663817243756,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03906598314642906,
      "mem_rss_mb": 773.2,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013517147861421108,
      "train_loss": 0.013182357432772195,
      "train_aux": NaN,
      "val_kl": 0.045177947729825974,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 35.73900485038757,
      "ms_per_step": 24.08288736549028,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0393812470138073,
      "mem_rss_mb": 798.0,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012595380656421185,
      "train_loss": 0.012270039157662433,
      "train_aux": NaN,
      "val_kl": 0.048155564814805984,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 43.184532165527344,
      "ms_per_step": 29.100089060328397,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0395321398973465,
      "mem_rss_mb": 824.4,
      "mem_peak_rss_mb": 827.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.01201660092920065,
      "train_loss": 0.011699196116327922,
      "train_aux": NaN,
      "val_kl": 0.04205099493265152,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 43.90738487243652,
      "ms_per_step": 29.587186571722725,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03967504948377609,
      "mem_rss_mb": 753.5,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.01260649599134922,
      "train_loss": 0.012282892292806658,
      "train_aux": NaN,
      "val_kl": 0.04624936729669571,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.025026082992554,
      "ms_per_step": 29.666459624658057,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03983663395047188,
      "mem_rss_mb": 772.8,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01187344640493393,
      "train_loss": 0.01155683325524045,
      "train_aux": NaN,
      "val_kl": 0.04387060925364494,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.337095975875854,
      "ms_per_step": 29.87674930988939,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04006126895546913,
      "mem_rss_mb": 784.0,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012642616406083107,
      "train_loss": 0.012322423488093308,
      "train_aux": NaN,
      "val_kl": 0.04561592638492584,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.83455014228821,
      "ms_per_step": 30.885815459762945,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04024912789463997,
      "mem_rss_mb": 790.6,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011697026900947094,
      "train_loss": 0.0113813460470901,
      "train_aux": NaN,
      "val_kl": 0.043724995106458664,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 46.30914616584778,
      "ms_per_step": 31.20562410097559,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04038470610976219,
      "mem_rss_mb": 813.4,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011412684805691242,
      "train_loss": 0.011102923610855549,
      "train_aux": NaN,
      "val_kl": 0.04451928287744522,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.79160189628601,
      "ms_per_step": 30.18302014574529,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040485333651304245,
      "mem_rss_mb": 835.7,
      "mem_peak_rss_mb": 835.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011154070496559143,
      "train_loss": 0.010847293268295156,
      "train_aux": NaN,
      "val_kl": 0.04459467530250549,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 44.66973400115967,
      "ms_per_step": 30.10089892261433,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04053669050335884,
      "mem_rss_mb": 848.6,
      "mem_peak_rss_mb": 848.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010778417810797691,
      "train_loss": 0.010475587860427214,
      "train_aux": NaN,
      "val_kl": 0.04439702257514,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.40836691856384,
      "ms_per_step": 30.59862999903224,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040596622973680496,
      "mem_rss_mb": 850.6,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010477487929165363,
      "train_loss": 0.010177417696007869,
      "train_aux": NaN,
      "val_kl": 0.043942153453826904,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.71930170059204,
      "ms_per_step": 30.808154784765527,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040787965059280396,
      "mem_rss_mb": 847.6,
      "mem_peak_rss_mb": 855.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010475204326212406,
      "train_loss": 0.010176389466796894,
      "train_aux": NaN,
      "val_kl": 0.04469572380185127,
      "best_val_kl": 0.03807893395423889,
      "best_epoch": 17,
      "epoch_sec": 45.93487000465393,
      "ms_per_step": 30.95341644518459,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04078342020511627,
      "mem_rss_mb": 849.7,
      "mem_peak_rss_mb": 855.8,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2266.967194080353,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 856 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.56,
      "used_gb": 6.34,
      "percent": 65.2
    },
    "epoch_sec_median": 44.94033479690552,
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
  "run_id": "az_opt7_label_ordinal_0.03_10f_s42",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s42/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[label_ordinal_e0.03] 10f seed 42: raw best val 0.03808@ep17; ema0.9999 val 0.03663@ep25 test 0.03757

