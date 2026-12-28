# Run az_opt7_entropy_0.002_10f_s43

- **created_at:** 2026-12-28T00:16:59+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_10f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_10f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_10f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 10f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 2068.809974193573 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 940 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.02, "used_gb": 5.16, "percent": 62.4}, "epoch_sec_median": 45.241416215896606, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10055 | 0.05132 | 40.7 | 27.43 | 172.4 | 837.2 |
| 2 | 0.05428 | 0.05716 | 42.81 | 28.85 | 172.4 | 862 |
| 3 | 0.04846 | 0.05126 | 43.4 | 29.25 | 172.4 | 878.1 |
| 4 | 0.04473 | 0.04450 | 43.31 | 29.18 | 172.4 | 903.7 |
| 5 | 0.04208 | 0.04438 | 43.84 | 29.54 | 172.4 | 922.3 |
| 6 | 0.03991 | 0.04502 | 45.3 | 30.53 | 172.4 | 920.3 |
| 7 | 0.03850 | 0.04198 | 44.95 | 30.29 | 172.4 | 926.2 |
| 8 | 0.03690 | 0.04201 | 44.34 | 29.88 | 172.4 | 915.5 |
| 9 | 0.03521 | 0.05104 | 44.63 | 30.07 | 172.4 | 906.4 |
| 10 | 0.03484 | 0.04813 | 45.15 | 30.42 | 172.4 | 914.2 |
| 11 | 0.03366 | 0.04194 | 44.83 | 30.21 | 172.4 | 893 |
| 12 | 0.03288 | 0.04036 | 46.34 | 31.23 | 172.4 | 824.2 |
| 13 | 0.03168 | 0.04109 | 38.2 | 25.74 | 172.4 | 769.4 |
| 14 | 0.03032 | 0.04201 | 42.23 | 28.46 | 172.4 | 794.8 |
| 15 | 0.02908 | 0.03866 | 44.06 | 29.69 | 172.4 | 708.6 |
| 16 | 0.02793 | 0.03979 | 44.17 | 29.76 | 172.4 | 664.1 |
| 17 | 0.02743 | 0.04581 | 44.61 | 30.06 | 172.4 | 567.4 |
| 18 | 0.02720 | 0.04341 | 44.16 | 29.76 | 172.4 | 517.9 |
| 19 | 0.02501 | 0.04434 | 44.3 | 29.85 | 172.4 | 530.6 |
| 20 | 0.02405 | 0.04529 | 44.67 | 30.1 | 172.4 | 523.9 |
| 21 | 0.02308 | 0.04329 | 45.24 | 30.49 | 172.4 | 516.8 |
| 22 | 0.02226 | 0.04773 | 44.96 | 30.3 | 172.4 | 522.3 |
| 23 | 0.02094 | 0.04241 | 45.29 | 30.52 | 172.4 | 528.5 |
| 24 | 0.02006 | 0.04206 | 45.28 | 30.51 | 172.4 | 507 |
| 25 | 0.01981 | 0.04251 | 45.37 | 30.57 | 172.4 | 518.4 |
| 26 | 0.01828 | 0.04511 | 46.37 | 31.25 | 172.4 | 510.1 |
| 27 | 0.01926 | 0.04428 | 46.86 | 31.58 | 172.4 | 494.9 |
| 28 | 0.01688 | 0.05094 | 47.51 | 32.01 | 172.4 | 510.1 |
| 29 | 0.01707 | 0.04670 | 47.79 | 32.2 | 172.4 | 510.6 |
| 30 | 0.01620 | 0.04553 | 48.34 | 32.57 | 172.4 | 509.7 |
| 31 | 0.01593 | 0.04656 | 48.34 | 32.58 | 172.4 | 517 |
| 32 | 0.01508 | 0.04607 | 48.77 | 32.86 | 172.4 | 489.9 |
| 33 | 0.01432 | 0.04941 | 48.57 | 32.73 | 172.4 | 512 |
| 34 | 0.01430 | 0.04724 | 48.25 | 32.52 | 172.4 | 532.9 |
| 35 | 0.01389 | 0.05004 | 48 | 32.35 | 172.4 | 545.9 |
| 36 | 0.01372 | 0.04459 | 47.91 | 32.29 | 172.4 | 551.6 |
| 37 | 0.01314 | 0.04641 | 48.4 | 32.61 | 172.4 | 467.9 |
| 38 | 0.01283 | 0.04594 | 48.4 | 32.61 | 172.4 | 482.2 |
| 39 | 0.01281 | 0.04468 | 48.86 | 32.92 | 172.4 | 480.4 |
| 40 | 0.01190 | 0.04452 | 49.32 | 33.23 | 172.4 | 495.7 |
| 41 | 0.01255 | 0.04631 | 50.1 | 33.76 | 172.4 | 482.5 |
| 42 | 0.01132 | 0.04614 | 46 | 31 | 172.4 | 483.3 |
| 43 | 0.01221 | 0.05041 | 37.35 | 25.17 | 172.4 | 516.2 |
| 44 | 0.01128 | 0.04534 | 30.23 | 20.37 | 172.4 | 577.1 |
| 45 | 0.01052 | 0.04610 | 29.28 | 19.73 | 172.4 | 601.7 |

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
        "best_val_kl": 0.0386631041765213,
        "best_epoch": 15,
        "val": {
          "KL": 0.038663105820919905,
          "MAE": 0.009892196531084009,
          "MSE": 0.0002509393446619259,
          "RMSE": 0.015841065136597537,
          "SpearmanR": 0.9410160812354018,
          "Wasserstein": 0.4234643154707717,
          "KSstat": 0.28527079593058047,
          "KL_batchmean_rows": 0.0386631041765213
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038663105820919905,
              "MAE": 0.009892196531084009,
              "MSE": 0.0002509393446619259,
              "RMSE": 0.015841065136597537,
              "SpearmanR": 0.9410160812354018,
              "Wasserstein": 0.4234643154707717,
              "KSstat": 0.28527079593058047,
              "KL_batchmean_rows": 0.0386631041765213
            },
            "window_matched_kl": 0.038658540695905685
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04166628835580378,
          "MAE": 0.010011755812545042,
          "MSE": 0.0002653095709540502,
          "RMSE": 0.01628832621708106,
          "SpearmanR": 0.929024721467676,
          "Wasserstein": 0.44135182124375516,
          "KSstat": 0.2782441016333938,
          "KL_batchmean_rows": 0.041666291654109955
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04166628835580378,
              "MAE": 0.010011755812545042,
              "MSE": 0.0002653095709540502,
              "RMSE": 0.01628832621708106,
              "SpearmanR": 0.929024721467676,
              "Wasserstein": 0.44135182124375516,
              "KSstat": 0.2782441016333938,
              "KL_batchmean_rows": 0.041666291654109955
            },
            "window_matched_kl": 0.041658055037260056
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03666672110557556,
        "best_epoch": 20,
        "val": {
          "KL": 0.036666719363766136,
          "MAE": 0.00955428027222678,
          "MSE": 0.00023717598984285314,
          "RMSE": 0.015400519141991711,
          "SpearmanR": 0.9424823463775521,
          "Wasserstein": 0.4129208565075736,
          "KSstat": 0.28697262118491923,
          "KL_batchmean_rows": 0.03666672110557556
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.036666719363766136,
              "MAE": 0.00955428027222678,
              "MSE": 0.00023717598984285314,
              "RMSE": 0.015400519141991711,
              "SpearmanR": 0.9424823463775521,
              "Wasserstein": 0.4129208565075736,
              "KSstat": 0.28697262118491923,
              "KL_batchmean_rows": 0.03666672110557556
            },
            "window_matched_kl": 0.0366399772465229
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03539760582078312,
          "MAE": 0.0093541866055517,
          "MSE": 0.00022285778954298763,
          "RMSE": 0.01492842220541031,
          "SpearmanR": 0.9341715626863886,
          "Wasserstein": 0.4160453521853601,
          "KSstat": 0.28025748638838477,
          "KL_batchmean_rows": 0.03539760783314705
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03539760582078312,
              "MAE": 0.0093541866055517,
              "MSE": 0.00022285778954298763,
              "RMSE": 0.01492842220541031,
              "SpearmanR": 0.9341715626863886,
              "Wasserstein": 0.4160453521853601,
              "KSstat": 0.28025748638838477,
              "KL_batchmean_rows": 0.03539760783314705
            },
            "window_matched_kl": 0.0353236198425293
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.1005493625998497,
      "train_loss": 0.10505642770401391,
      "train_aux": 2.2535347938537598,
      "val_kl": 0.051319826394319534,
      "best_val_kl": 0.051319826394319534,
      "best_epoch": 1,
      "epoch_sec": 40.7008011341095,
      "ms_per_step": 27.42641585856435,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05294500291347504,
      "mem_rss_mb": 837.2,
      "mem_peak_rss_mb": 837.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 2,
      "train_kl": 0.05427813529968262,
      "train_loss": 0.0586840706653721,
      "train_aux": 2.202967882156372,
      "val_kl": 0.05716122314333916,
      "best_val_kl": 0.051319826394319534,
      "best_epoch": 1,
      "epoch_sec": 42.81309700012207,
      "ms_per_step": 28.849795822184685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050752267241477966,
      "mem_rss_mb": 862.0,
      "mem_peak_rss_mb": 862.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 3,
      "train_kl": 0.04845615103840828,
      "train_loss": 0.05285142790792007,
      "train_aux": 2.197643518447876,
      "val_kl": 0.05125897005200386,
      "best_val_kl": 0.05125897005200386,
      "best_epoch": 3,
      "epoch_sec": 43.400630950927734,
      "ms_per_step": 29.245708187956694,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04877277836203575,
      "mem_rss_mb": 878.1,
      "mem_peak_rss_mb": 885.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 4,
      "train_kl": 0.04472598060965538,
      "train_loss": 0.04911418672332184,
      "train_aux": 2.1940934658050537,
      "val_kl": 0.04449634626507759,
      "best_val_kl": 0.04449634626507759,
      "best_epoch": 4,
      "epoch_sec": 43.30607509613037,
      "ms_per_step": 29.18199130467006,
      "steps": 1484,
      "ema0.9999_val_kl": 0.047212619334459305,
      "mem_rss_mb": 903.7,
      "mem_peak_rss_mb": 903.7,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 5,
      "train_kl": 0.04207875207066536,
      "train_loss": 0.046461017225167246,
      "train_aux": 2.1911399364471436,
      "val_kl": 0.04437563568353653,
      "best_val_kl": 0.04437563568353653,
      "best_epoch": 5,
      "epoch_sec": 43.83807682991028,
      "ms_per_step": 29.540483039023098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045944299548864365,
      "mem_rss_mb": 922.3,
      "mem_peak_rss_mb": 922.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 6,
      "train_kl": 0.03990867733955383,
      "train_loss": 0.04428807529320063,
      "train_aux": 2.189713716506958,
      "val_kl": 0.045018065720796585,
      "best_val_kl": 0.04437563568353653,
      "best_epoch": 5,
      "epoch_sec": 45.299423933029175,
      "ms_per_step": 30.52521828371238,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04485395550727844,
      "mem_rss_mb": 920.3,
      "mem_peak_rss_mb": 923.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 7,
      "train_kl": 0.03849802166223526,
      "train_loss": 0.04287426205751363,
      "train_aux": 2.1881215572357178,
      "val_kl": 0.04198366776108742,
      "best_val_kl": 0.04198366776108742,
      "best_epoch": 7,
      "epoch_sec": 44.948920011520386,
      "ms_per_step": 30.28902965735875,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0439629927277565,
      "mem_rss_mb": 926.2,
      "mem_peak_rss_mb": 926.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 8,
      "train_kl": 0.0369020514190197,
      "train_loss": 0.041275373214660856,
      "train_aux": 2.1866650581359863,
      "val_kl": 0.04201436787843704,
      "best_val_kl": 0.04198366776108742,
      "best_epoch": 7,
      "epoch_sec": 44.34329581260681,
      "ms_per_step": 29.880927097443944,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04300887510180473,
      "mem_rss_mb": 915.5,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 9,
      "train_kl": 0.03521241247653961,
      "train_loss": 0.039582194315409935,
      "train_aux": 2.184882640838623,
      "val_kl": 0.05103696882724762,
      "best_val_kl": 0.04198366776108742,
      "best_epoch": 7,
      "epoch_sec": 44.62867498397827,
      "ms_per_step": 30.073231121279157,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04222840070724487,
      "mem_rss_mb": 906.4,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 10,
      "train_kl": 0.03484354913234711,
      "train_loss": 0.03921329504567887,
      "train_aux": 2.1848835945129395,
      "val_kl": 0.048130858689546585,
      "best_val_kl": 0.04198366776108742,
      "best_epoch": 7,
      "epoch_sec": 45.145323038101196,
      "ms_per_step": 30.421376710310778,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041421689093112946,
      "mem_rss_mb": 914.2,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 11,
      "train_kl": 0.0336608923971653,
      "train_loss": 0.03802784247208141,
      "train_aux": 2.183459520339966,
      "val_kl": 0.04193811118602753,
      "best_val_kl": 0.04193811118602753,
      "best_epoch": 11,
      "epoch_sec": 44.83361577987671,
      "ms_per_step": 30.211331388057083,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04063419997692108,
      "mem_rss_mb": 893.0,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 12,
      "train_kl": 0.03287825360894203,
      "train_loss": 0.037243408362393114,
      "train_aux": 2.1825602054595947,
      "val_kl": 0.04035564512014389,
      "best_val_kl": 0.04035564512014389,
      "best_epoch": 12,
      "epoch_sec": 46.33796501159668,
      "ms_per_step": 31.225043808353558,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039924826472997665,
      "mem_rss_mb": 824.2,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 13,
      "train_kl": 0.03167914226651192,
      "train_loss": 0.03604229683348599,
      "train_aux": 2.1815922260284424,
      "val_kl": 0.04109003022313118,
      "best_val_kl": 0.04035564512014389,
      "best_epoch": 12,
      "epoch_sec": 38.20081114768982,
      "ms_per_step": 25.741786487661603,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039297789335250854,
      "mem_rss_mb": 769.4,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 14,
      "train_kl": 0.030321456491947174,
      "train_loss": 0.0346823769677286,
      "train_aux": 2.1804425716400146,
      "val_kl": 0.04201474413275719,
      "best_val_kl": 0.04035564512014389,
      "best_epoch": 12,
      "epoch_sec": 42.22982096672058,
      "ms_per_step": 28.456752672992305,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038659874349832535,
      "mem_rss_mb": 794.8,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 15,
      "train_kl": 0.029081108048558235,
      "train_loss": 0.03343955960192102,
      "train_aux": 2.1792242527008057,
      "val_kl": 0.0386631041765213,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.06305694580078,
      "ms_per_step": 29.692086890701336,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03814432770013809,
      "mem_rss_mb": 708.6,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 16,
      "train_kl": 0.0279283057898283,
      "train_loss": 0.03228462607573407,
      "train_aux": 2.17816162109375,
      "val_kl": 0.03979144245386124,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.165668964385986,
      "ms_per_step": 29.761232455785706,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03756861016154289,
      "mem_rss_mb": 664.1,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 17,
      "train_kl": 0.027434425428509712,
      "train_loss": 0.03178932040810751,
      "train_aux": 2.177447557449341,
      "val_kl": 0.04580577090382576,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.61421203613281,
      "ms_per_step": 30.063485199550414,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037128180265426636,
      "mem_rss_mb": 567.4,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 18,
      "train_kl": 0.027197320014238358,
      "train_loss": 0.03155091564124432,
      "train_aux": 2.1768133640289307,
      "val_kl": 0.04341311380267143,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.16225624084473,
      "ms_per_step": 29.758932776849548,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03682290017604828,
      "mem_rss_mb": 517.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 19,
      "train_kl": 0.025005798786878586,
      "train_loss": 0.029356414895274515,
      "train_aux": 2.1752982139587402,
      "val_kl": 0.04433756694197655,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.30051517486572,
      "ms_per_step": 29.852099174437818,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03670036420226097,
      "mem_rss_mb": 530.6,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 20,
      "train_kl": 0.02405153587460518,
      "train_loss": 0.02840001864761037,
      "train_aux": 2.1742520332336426,
      "val_kl": 0.045294139534235,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.66601014137268,
      "ms_per_step": 30.09838958313523,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03666672110557556,
      "mem_rss_mb": 523.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 21,
      "train_kl": 0.023076249286532402,
      "train_loss": 0.027422666572895667,
      "train_aux": 2.1732070446014404,
      "val_kl": 0.04328669607639313,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 45.241416215896606,
      "ms_per_step": 30.486129525536796,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03669668734073639,
      "mem_rss_mb": 516.8,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 22,
      "train_kl": 0.02226041443645954,
      "train_loss": 0.026605417659776556,
      "train_aux": 2.1724913120269775,
      "val_kl": 0.04772688448429108,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 44.959351778030396,
      "ms_per_step": 30.29605914961617,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0367908701300621,
      "mem_rss_mb": 522.3,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 23,
      "train_kl": 0.02093873731791973,
      "train_loss": 0.025281270975834352,
      "train_aux": 2.1712682247161865,
      "val_kl": 0.042414840310811996,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 45.292222023010254,
      "ms_per_step": 30.520365244616073,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03696717321872711,
      "mem_rss_mb": 528.5,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 24,
      "train_kl": 0.020057057961821556,
      "train_loss": 0.02439787271821698,
      "train_aux": 2.1704163551330566,
      "val_kl": 0.04205818846821785,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 45.28339600563049,
      "ms_per_step": 30.514417793551544,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03713038191199303,
      "mem_rss_mb": 507.0,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 25,
      "train_kl": 0.019805103540420532,
      "train_loss": 0.024144710435948055,
      "train_aux": 2.1698050498962402,
      "val_kl": 0.0425141267478466,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 45.371416091918945,
      "ms_per_step": 30.573730520161014,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03745769336819649,
      "mem_rss_mb": 518.4,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 26,
      "train_kl": 0.018277021124958992,
      "train_loss": 0.022614432037648055,
      "train_aux": 2.168715476989746,
      "val_kl": 0.045105911791324615,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 46.373143911361694,
      "ms_per_step": 31.248749266416237,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03778921812772751,
      "mem_rss_mb": 510.1,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 27,
      "train_kl": 0.019259434193372726,
      "train_loss": 0.023597964556033142,
      "train_aux": 2.169271469116211,
      "val_kl": 0.04427728429436684,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 46.860347032547,
      "ms_per_step": 31.577053256433288,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03816666081547737,
      "mem_rss_mb": 494.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 28,
      "train_kl": 0.016884855926036835,
      "train_loss": 0.02121932997710378,
      "train_aux": 2.1672379970550537,
      "val_kl": 0.050936002284288406,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 47.50735688209534,
      "ms_per_step": 32.0130437210885,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03857780620455742,
      "mem_rss_mb": 510.1,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 29,
      "train_kl": 0.017072072252631187,
      "train_loss": 0.021406706858941162,
      "train_aux": 2.1673238277435303,
      "val_kl": 0.046700477600097656,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 47.78849792480469,
      "ms_per_step": 32.202491863075934,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03907458856701851,
      "mem_rss_mb": 510.6,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 30,
      "train_kl": 0.01619715429842472,
      "train_loss": 0.020530211942045642,
      "train_aux": 2.166532278060913,
      "val_kl": 0.04552612826228142,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.340737104415894,
      "ms_per_step": 32.574620690307206,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03939328342676163,
      "mem_rss_mb": 509.7,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 31,
      "train_kl": 0.01593134179711342,
      "train_loss": 0.020264010447320863,
      "train_aux": 2.166332244873047,
      "val_kl": 0.0465623214840889,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.34161591529846,
      "ms_per_step": 32.57521288092888,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039782777428627014,
      "mem_rss_mb": 517.0,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 32,
      "train_kl": 0.015083136036992073,
      "train_loss": 0.01941415349623555,
      "train_aux": 2.165520191192627,
      "val_kl": 0.04606698825955391,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.76595425605774,
      "ms_per_step": 32.86115515906856,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0401972159743309,
      "mem_rss_mb": 489.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 33,
      "train_kl": 0.014319869689643383,
      "train_loss": 0.0186488784506556,
      "train_aux": 2.1645047664642334,
      "val_kl": 0.04941388592123985,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.56561589241028,
      "ms_per_step": 32.726156261731994,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04054708033800125,
      "mem_rss_mb": 512.0,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 34,
      "train_kl": 0.014296767301857471,
      "train_loss": 0.01862614209680123,
      "train_aux": 2.164689779281616,
      "val_kl": 0.04724493622779846,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.252301931381226,
      "ms_per_step": 32.51502825564773,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04083624854683876,
      "mem_rss_mb": 532.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 35,
      "train_kl": 0.013885053806006908,
      "train_loss": 0.018213628975123155,
      "train_aux": 2.164289712905884,
      "val_kl": 0.05004224553704262,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.00179409980774,
      "ms_per_step": 32.346222439223546,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04107265919446945,
      "mem_rss_mb": 545.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 36,
      "train_kl": 0.013723214156925678,
      "train_loss": 0.01805129931254882,
      "train_aux": 2.1640448570251465,
      "val_kl": 0.044591642916202545,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 47.91365885734558,
      "ms_per_step": 32.286832114114276,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04121934995055199,
      "mem_rss_mb": 551.6,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 37,
      "train_kl": 0.013140764087438583,
      "train_loss": 0.01746782540819757,
      "train_aux": 2.163527727127075,
      "val_kl": 0.04641292989253998,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.39993906021118,
      "ms_per_step": 32.61451419151697,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04122420772910118,
      "mem_rss_mb": 467.9,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 38,
      "train_kl": 0.01282572839409113,
      "train_loss": 0.017152270142308176,
      "train_aux": 2.163270950317383,
      "val_kl": 0.04594460502266884,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.39895296096802,
      "ms_per_step": 32.613849704156344,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041380684822797775,
      "mem_rss_mb": 482.2,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 39,
      "train_kl": 0.012812865898013115,
      "train_loss": 0.017139177958696655,
      "train_aux": 2.1631579399108887,
      "val_kl": 0.04468401521444321,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 48.85917091369629,
      "ms_per_step": 32.92396961839373,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04148019105195999,
      "mem_rss_mb": 480.4,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 40,
      "train_kl": 0.011904751881957054,
      "train_loss": 0.01622974675526682,
      "train_aux": 2.1624984741210938,
      "val_kl": 0.04452012479305267,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 49.31510901451111,
      "ms_per_step": 33.231205535384845,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04154057055711746,
      "mem_rss_mb": 495.7,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 41,
      "train_kl": 0.01254735141992569,
      "train_loss": 0.016872826812078134,
      "train_aux": 2.1627423763275146,
      "val_kl": 0.04630967974662781,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 50.09615111351013,
      "ms_per_step": 33.7575142274327,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041692983359098434,
      "mem_rss_mb": 482.5,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 42,
      "train_kl": 0.011318802833557129,
      "train_loss": 0.015642534354915822,
      "train_aux": 2.1618669033050537,
      "val_kl": 0.0461433008313179,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 45.99871110916138,
      "ms_per_step": 30.996436057386372,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04180067032575607,
      "mem_rss_mb": 483.3,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 43,
      "train_kl": 0.0122147798538208,
      "train_loss": 0.016539739678106548,
      "train_aux": 2.1624786853790283,
      "val_kl": 0.05040644481778145,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 37.34536814689636,
      "ms_per_step": 25.165342417046066,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041954100131988525,
      "mem_rss_mb": 516.2,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 44,
      "train_kl": 0.011275669559836388,
      "train_loss": 0.015599119428891244,
      "train_aux": 2.1617233753204346,
      "val_kl": 0.045337285846471786,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 30.234416961669922,
      "ms_per_step": 20.37359633535709,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041970591992139816,
      "mem_rss_mb": 577.1,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 45,
      "train_kl": 0.010520587675273418,
      "train_loss": 0.014843030963387297,
      "train_aux": 2.161214590072632,
      "val_kl": 0.04609750211238861,
      "best_val_kl": 0.0386631041765213,
      "best_epoch": 15,
      "epoch_sec": 29.28311586380005,
      "ms_per_step": 19.732557859703537,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04205358773469925,
      "mem_rss_mb": 601.7,
      "mem_peak_rss_mb": 939.5,
      "mem_mps_driver_mb": 172.4
    }
  ],
  "duration_seconds": 2068.809974193573,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 940 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 6.02,
      "used_gb": 5.16,
      "percent": 62.4
    },
    "epoch_sec_median": 45.241416215896606,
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
  "run_id": "az_opt7_entropy_0.002_10f_s43",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s43/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[entropy_l0.002] 10f seed 43: raw best val 0.03866@ep15; ema0.9999 val 0.03667@ep20 test 0.03540

