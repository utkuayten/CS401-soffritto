# Run az_opt7_entropy_0.002_10f_s42

- **created_at:** 2026-12-27T23:51:37+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_10f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_10f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_10f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 10f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 2259.2647409439087 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 854 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 4.86, "used_gb": 6.64, "percent": 69.6}, "epoch_sec_median": 44.86888599395752, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09535 | 0.06966 | 64.5 | 43.46 | 172.4 | 416.7 |
| 2 | 0.05369 | 0.08693 | 68.67 | 46.27 | 172.4 | 404.1 |
| 3 | 0.04983 | 0.06306 | 67.85 | 45.72 | 172.4 | 426.1 |
| 4 | 0.04506 | 0.05368 | 69.23 | 46.65 | 172.4 | 428.7 |
| 5 | 0.04264 | 0.04352 | 67.58 | 45.54 | 172.4 | 399 |
| 6 | 0.03991 | 0.05008 | 59.03 | 39.78 | 172.4 | 458.2 |
| 7 | 0.03910 | 0.05171 | 52.91 | 35.65 | 172.4 | 485.2 |
| 8 | 0.03688 | 0.04613 | 48.87 | 32.93 | 172.4 | 523.8 |
| 9 | 0.03593 | 0.04286 | 45.21 | 30.47 | 172.4 | 547.9 |
| 10 | 0.03492 | 0.04373 | 43.56 | 29.35 | 172.4 | 572.3 |
| 11 | 0.03354 | 0.04636 | 43.31 | 29.19 | 172.4 | 597.5 |
| 12 | 0.03277 | 0.04529 | 43.89 | 29.57 | 172.4 | 620.5 |
| 13 | 0.03138 | 0.04333 | 44.04 | 29.67 | 172.4 | 642.6 |
| 14 | 0.02990 | 0.04196 | 44.21 | 29.79 | 172.4 | 665.8 |
| 15 | 0.02853 | 0.03918 | 44.22 | 29.8 | 172.4 | 689.8 |
| 16 | 0.02837 | 0.04136 | 44.61 | 30.06 | 172.4 | 713.3 |
| 17 | 0.02740 | 0.03864 | 44.88 | 30.25 | 172.4 | 737.1 |
| 18 | 0.02586 | 0.04627 | 45.01 | 30.33 | 172.4 | 760.5 |
| 19 | 0.02469 | 0.04548 | 44.89 | 30.25 | 172.4 | 784.3 |
| 20 | 0.02358 | 0.04234 | 44.18 | 29.77 | 172.4 | 807.9 |
| 21 | 0.02304 | 0.04919 | 44.09 | 29.71 | 172.4 | 824.3 |
| 22 | 0.02153 | 0.06481 | 44.44 | 29.94 | 172.4 | 821.2 |
| 23 | 0.02076 | 0.04907 | 44.62 | 30.06 | 172.4 | 781.9 |
| 24 | 0.01928 | 0.04237 | 44.84 | 30.21 | 172.4 | 765.7 |
| 25 | 0.01859 | 0.04216 | 45.05 | 30.36 | 172.4 | 700.1 |
| 26 | 0.01812 | 0.04601 | 44.8 | 30.19 | 172.4 | 715.8 |
| 27 | 0.01774 | 0.04334 | 44.94 | 30.29 | 172.4 | 723.9 |
| 28 | 0.01631 | 0.04461 | 45.4 | 30.6 | 172.4 | 743 |
| 29 | 0.01638 | 0.04412 | 45.58 | 30.71 | 172.4 | 737.8 |
| 30 | 0.01556 | 0.04705 | 45.8 | 30.86 | 172.4 | 733 |
| 31 | 0.01460 | 0.04563 | 46.64 | 31.43 | 172.4 | 704.5 |
| 32 | 0.01516 | 0.04715 | 41.02 | 27.64 | 172.4 | 717.9 |
| 33 | 0.01445 | 0.04292 | 34.4 | 23.18 | 172.4 | 743.8 |
| 34 | 0.01399 | 0.04509 | 34.54 | 23.28 | 172.4 | 768.1 |
| 35 | 0.01375 | 0.04856 | 32.46 | 21.87 | 172.4 | 794 |
| 36 | 0.01315 | 0.04542 | 33.85 | 22.81 | 172.4 | 819.2 |
| 37 | 0.01292 | 0.04403 | 42.9 | 28.91 | 172.4 | 844 |
| 38 | 0.01246 | 0.04392 | 43.33 | 29.2 | 172.4 | 743.3 |
| 39 | 0.01202 | 0.04604 | 43.78 | 29.5 | 172.4 | 764.2 |
| 40 | 0.01202 | 0.04443 | 44.01 | 29.66 | 172.4 | 778.7 |
| 41 | 0.01185 | 0.04665 | 44.95 | 30.29 | 172.4 | 790.1 |
| 42 | 0.01162 | 0.04611 | 46.21 | 31.14 | 172.4 | 815.2 |
| 43 | 0.01145 | 0.04363 | 44.87 | 30.24 | 172.4 | 840.3 |
| 44 | 0.01104 | 0.04332 | 44.69 | 30.12 | 172.4 | 843.9 |
| 45 | 0.01061 | 0.04454 | 45.27 | 30.5 | 172.4 | 840.7 |
| 46 | 0.01029 | 0.04469 | 45.29 | 30.52 | 172.4 | 840.4 |
| 47 | 0.01086 | 0.04399 | 45.64 | 30.76 | 172.4 | 840.3 |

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
        "best_val_kl": 0.03863667696714401,
        "best_epoch": 17,
        "val": {
          "KL": 0.03863668265561316,
          "MAE": 0.009856338450947986,
          "MSE": 0.0002478314913477627,
          "RMSE": 0.01574266468383808,
          "SpearmanR": 0.9412357217330158,
          "Wasserstein": 0.4216824551280542,
          "KSstat": 0.28313883901855175,
          "KL_batchmean_rows": 0.03863667696714401
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03863668265561316,
              "MAE": 0.009856338450947986,
              "MSE": 0.0002478314913477627,
              "RMSE": 0.01574266468383808,
              "SpearmanR": 0.9412357217330158,
              "Wasserstein": 0.4216824551280542,
              "KSstat": 0.28313883901855175,
              "KL_batchmean_rows": 0.03863667696714401
            },
            "window_matched_kl": 0.03848682716488838
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04479067365077015,
          "MAE": 0.010260982753771894,
          "MSE": 0.00028679899275470814,
          "RMSE": 0.016935140765718722,
          "SpearmanR": 0.9283753496659426,
          "Wasserstein": 0.4466244263192613,
          "KSstat": 0.2772232304900181,
          "KL_batchmean_rows": 0.04479067400097847
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04479067365077015,
              "MAE": 0.010260982753771894,
              "MSE": 0.00028679899275470814,
              "RMSE": 0.016935140765718722,
              "SpearmanR": 0.9283753496659426,
              "Wasserstein": 0.4466244263192613,
              "KSstat": 0.2772232304900181,
              "KL_batchmean_rows": 0.04479067400097847
            },
            "window_matched_kl": 0.0447816401720047
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03689124435186386,
        "best_epoch": 20,
        "val": {
          "KL": 0.03689124449008746,
          "MAE": 0.009616415688724424,
          "MSE": 0.00023922372437397538,
          "RMSE": 0.015466858904573203,
          "SpearmanR": 0.9418337211085545,
          "Wasserstein": 0.4145325634491073,
          "KSstat": 0.28706612806702575,
          "KL_batchmean_rows": 0.03689124435186386
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03689124449008746,
              "MAE": 0.009616415688724424,
              "MSE": 0.00023922372437397538,
              "RMSE": 0.015466858904573203,
              "SpearmanR": 0.9418337211085545,
              "Wasserstein": 0.4145325634491073,
              "KSstat": 0.28706612806702575,
              "KL_batchmean_rows": 0.03689124435186386
            },
            "window_matched_kl": 0.03683819621801376
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03592795713982174,
          "MAE": 0.009449192452886512,
          "MSE": 0.00022684489277839003,
          "RMSE": 0.015061370879783488,
          "SpearmanR": 0.9341074762345556,
          "Wasserstein": 0.4165658310990515,
          "KSstat": 0.28073956442831216,
          "KL_batchmean_rows": 0.03592795506119728
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03592795713982174,
              "MAE": 0.009449192452886512,
              "MSE": 0.00022684489277839003,
              "RMSE": 0.015061370879783488,
              "SpearmanR": 0.9341074762345556,
              "Wasserstein": 0.4165658310990515,
              "KSstat": 0.28073956442831216,
              "KL_batchmean_rows": 0.03592795506119728
            },
            "window_matched_kl": 0.03583437204360962
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09535439312458038,
      "train_loss": 0.0998530232323763,
      "train_aux": 2.24930739402771,
      "val_kl": 0.06965629756450653,
      "best_val_kl": 0.06965629756450653,
      "best_epoch": 1,
      "epoch_sec": 64.50101399421692,
      "ms_per_step": 43.46429514435103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06744541227817535,
      "mem_rss_mb": 416.7,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 2,
      "train_kl": 0.053693611174821854,
      "train_loss": 0.05809991724906214,
      "train_aux": 2.2031311988830566,
      "val_kl": 0.08693413436412811,
      "best_val_kl": 0.06965629756450653,
      "best_epoch": 1,
      "epoch_sec": 68.67120099067688,
      "ms_per_step": 46.274394198569325,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06148964911699295,
      "mem_rss_mb": 404.1,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 3,
      "train_kl": 0.049834731966257095,
      "train_loss": 0.05423161861561717,
      "train_aux": 2.1984505653381348,
      "val_kl": 0.06305759400129318,
      "best_val_kl": 0.06305759400129318,
      "best_epoch": 3,
      "epoch_sec": 67.85487103462219,
      "ms_per_step": 45.7243066271039,
      "steps": 1484,
      "ema0.9999_val_kl": 0.056639473885297775,
      "mem_rss_mb": 426.1,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 4,
      "train_kl": 0.045057546347379684,
      "train_loss": 0.04944636725898425,
      "train_aux": 2.1944024562835693,
      "val_kl": 0.05368386581540108,
      "best_val_kl": 0.05368386581540108,
      "best_epoch": 4,
      "epoch_sec": 69.23159122467041,
      "ms_per_step": 46.652015650047446,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05279359221458435,
      "mem_rss_mb": 428.7,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 5,
      "train_kl": 0.04264099523425102,
      "train_loss": 0.047025711374524354,
      "train_aux": 2.1923487186431885,
      "val_kl": 0.04351503774523735,
      "best_val_kl": 0.04351503774523735,
      "best_epoch": 5,
      "epoch_sec": 67.58214282989502,
      "ms_per_step": 45.540527513406346,
      "steps": 1484,
      "ema0.9999_val_kl": 0.049753084778785706,
      "mem_rss_mb": 399.0,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 6,
      "train_kl": 0.03991278260946274,
      "train_loss": 0.04429123173994595,
      "train_aux": 2.1892123222351074,
      "val_kl": 0.05007701367139816,
      "best_val_kl": 0.04351503774523735,
      "best_epoch": 5,
      "epoch_sec": 59.03334403038025,
      "ms_per_step": 39.77988142208912,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04721353203058243,
      "mem_rss_mb": 458.2,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 7,
      "train_kl": 0.03910455480217934,
      "train_loss": 0.04348164615033763,
      "train_aux": 2.188549757003784,
      "val_kl": 0.051713936030864716,
      "best_val_kl": 0.04351503774523735,
      "best_epoch": 5,
      "epoch_sec": 52.905839920043945,
      "ms_per_step": 35.65083552563608,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04558693245053291,
      "mem_rss_mb": 485.2,
      "mem_peak_rss_mb": 515.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 8,
      "train_kl": 0.03688211739063263,
      "train_loss": 0.041255177944789105,
      "train_aux": 2.1865451335906982,
      "val_kl": 0.0461321696639061,
      "best_val_kl": 0.04351503774523735,
      "best_epoch": 5,
      "epoch_sec": 48.86679697036743,
      "ms_per_step": 32.929108470598,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04408144950866699,
      "mem_rss_mb": 523.8,
      "mem_peak_rss_mb": 523.8,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 9,
      "train_kl": 0.03592737019062042,
      "train_loss": 0.040298257057767746,
      "train_aux": 2.185438871383667,
      "val_kl": 0.042860668152570724,
      "best_val_kl": 0.042860668152570724,
      "best_epoch": 9,
      "epoch_sec": 45.210638999938965,
      "ms_per_step": 30.46539016168394,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04287756234407425,
      "mem_rss_mb": 547.9,
      "mem_peak_rss_mb": 547.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 10,
      "train_kl": 0.034924060106277466,
      "train_loss": 0.03929266604975486,
      "train_aux": 2.1843037605285645,
      "val_kl": 0.04372934624552727,
      "best_val_kl": 0.042860668152570724,
      "best_epoch": 9,
      "epoch_sec": 43.558266162872314,
      "ms_per_step": 29.351931376598596,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04184504225850105,
      "mem_rss_mb": 572.3,
      "mem_peak_rss_mb": 572.3,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 11,
      "train_kl": 0.03353855758905411,
      "train_loss": 0.03790595134117732,
      "train_aux": 2.1836938858032227,
      "val_kl": 0.04636229947209358,
      "best_val_kl": 0.042860668152570724,
      "best_epoch": 9,
      "epoch_sec": 43.31427788734436,
      "ms_per_step": 29.187518792011023,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040970925241708755,
      "mem_rss_mb": 597.5,
      "mem_peak_rss_mb": 597.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 12,
      "train_kl": 0.03276512026786804,
      "train_loss": 0.037130040170489244,
      "train_aux": 2.182469606399536,
      "val_kl": 0.04528919607400894,
      "best_val_kl": 0.042860668152570724,
      "best_epoch": 9,
      "epoch_sec": 43.88736605644226,
      "ms_per_step": 29.57369680353252,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04017677158117294,
      "mem_rss_mb": 620.5,
      "mem_peak_rss_mb": 620.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 13,
      "train_kl": 0.03137854486703873,
      "train_loss": 0.03574074028329009,
      "train_aux": 2.181103467941284,
      "val_kl": 0.04332634434103966,
      "best_val_kl": 0.042860668152570724,
      "best_epoch": 9,
      "epoch_sec": 44.03750491142273,
      "ms_per_step": 29.67486853869456,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03946761041879654,
      "mem_rss_mb": 642.6,
      "mem_peak_rss_mb": 642.6,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 14,
      "train_kl": 0.029904184862971306,
      "train_loss": 0.0342636299676143,
      "train_aux": 2.17972731590271,
      "val_kl": 0.04196128994226456,
      "best_val_kl": 0.04196128994226456,
      "best_epoch": 14,
      "epoch_sec": 44.20696425437927,
      "ms_per_step": 29.789059470605977,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03888870030641556,
      "mem_rss_mb": 665.8,
      "mem_peak_rss_mb": 665.8,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 15,
      "train_kl": 0.028531573712825775,
      "train_loss": 0.03288844472460724,
      "train_aux": 2.1784095764160156,
      "val_kl": 0.039184488356113434,
      "best_val_kl": 0.039184488356113434,
      "best_epoch": 15,
      "epoch_sec": 44.219772815704346,
      "ms_per_step": 29.79769057662018,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03834044188261032,
      "mem_rss_mb": 689.8,
      "mem_peak_rss_mb": 689.8,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 16,
      "train_kl": 0.02837391383945942,
      "train_loss": 0.03273092106924728,
      "train_aux": 2.1784987449645996,
      "val_kl": 0.041364558041095734,
      "best_val_kl": 0.039184488356113434,
      "best_epoch": 15,
      "epoch_sec": 44.613709926605225,
      "ms_per_step": 30.063146850812146,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03789151459932327,
      "mem_rss_mb": 713.3,
      "mem_peak_rss_mb": 713.3,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 17,
      "train_kl": 0.02739677205681801,
      "train_loss": 0.03175155586284534,
      "train_aux": 2.1773998737335205,
      "val_kl": 0.03863667696714401,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.88384008407593,
      "ms_per_step": 30.245175258811273,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03752909600734711,
      "mem_rss_mb": 737.1,
      "mem_peak_rss_mb": 737.1,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 18,
      "train_kl": 0.025858590379357338,
      "train_loss": 0.030209951996583974,
      "train_aux": 2.1756772994995117,
      "val_kl": 0.04626864939928055,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.006853103637695,
      "ms_per_step": 30.328068129135914,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037251781672239304,
      "mem_rss_mb": 760.5,
      "mem_peak_rss_mb": 760.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 19,
      "train_kl": 0.024685485288500786,
      "train_loss": 0.029035011875075498,
      "train_aux": 2.174753427505493,
      "val_kl": 0.04547500982880592,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.88664197921753,
      "ms_per_step": 30.2470633283137,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03701288253068924,
      "mem_rss_mb": 784.3,
      "mem_peak_rss_mb": 784.3,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 20,
      "train_kl": 0.0235843975096941,
      "train_loss": 0.027931692064746272,
      "train_aux": 2.1736268997192383,
      "val_kl": 0.04234263673424721,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.17792010307312,
      "ms_per_step": 29.76948794007623,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03689124435186386,
      "mem_rss_mb": 807.9,
      "mem_peak_rss_mb": 807.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 21,
      "train_kl": 0.023037850856781006,
      "train_loss": 0.02738472238931046,
      "train_aux": 2.1734251976013184,
      "val_kl": 0.04919466748833656,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.09067225456238,
      "ms_per_step": 29.71069558932775,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0368838906288147,
      "mem_rss_mb": 824.3,
      "mem_peak_rss_mb": 824.3,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 22,
      "train_kl": 0.02152993343770504,
      "train_loss": 0.02587326402043026,
      "train_aux": 2.1716628074645996,
      "val_kl": 0.06480627506971359,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.43771409988403,
      "ms_per_step": 29.944551280245307,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03696749731898308,
      "mem_rss_mb": 821.2,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 23,
      "train_kl": 0.020764971151947975,
      "train_loss": 0.02510685589420332,
      "train_aux": 2.170947313308716,
      "val_kl": 0.04907083138823509,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.61625123023987,
      "ms_per_step": 30.064859319568644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037071943283081055,
      "mem_rss_mb": 781.9,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 24,
      "train_kl": 0.019282948225736618,
      "train_loss": 0.023622138690498316,
      "train_aux": 2.1695895195007324,
      "val_kl": 0.04236900061368942,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.83535814285278,
      "ms_per_step": 30.212505487097562,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037288375198841095,
      "mem_rss_mb": 765.7,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 25,
      "train_kl": 0.018594292923808098,
      "train_loss": 0.022932076024253747,
      "train_aux": 2.1688969135284424,
      "val_kl": 0.042159102857112885,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.053062200546265,
      "ms_per_step": 30.359206334599907,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03753732889890671,
      "mem_rss_mb": 700.1,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 26,
      "train_kl": 0.018115302547812462,
      "train_loss": 0.02245189686571716,
      "train_aux": 2.1683144569396973,
      "val_kl": 0.04601380601525307,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.80315685272217,
      "ms_per_step": 30.190806504529764,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03776466101408005,
      "mem_rss_mb": 715.8,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 27,
      "train_kl": 0.017740992829203606,
      "train_loss": 0.02207675578671355,
      "train_aux": 2.1678876876831055,
      "val_kl": 0.04333971068263054,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.9448881149292,
      "ms_per_step": 30.286312745909164,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03803595155477524,
      "mem_rss_mb": 723.9,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 28,
      "train_kl": 0.01630614697933197,
      "train_loss": 0.02063961441417489,
      "train_aux": 2.1667354106903076,
      "val_kl": 0.0446123443543911,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.40468788146973,
      "ms_per_step": 30.596150863524073,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03834811598062515,
      "mem_rss_mb": 743.0,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 29,
      "train_kl": 0.016380073502659798,
      "train_loss": 0.02071338390088086,
      "train_aux": 2.1666555404663086,
      "val_kl": 0.04411739110946655,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.58013582229614,
      "ms_per_step": 30.71437723874403,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03862485662102699,
      "mem_rss_mb": 737.8,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 30,
      "train_kl": 0.015559819526970387,
      "train_loss": 0.01989143201844656,
      "train_aux": 2.1657989025115967,
      "val_kl": 0.04705168679356575,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.8008451461792,
      "ms_per_step": 30.86310319823396,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038893405348062515,
      "mem_rss_mb": 733.0,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 31,
      "train_kl": 0.014599747024476528,
      "train_loss": 0.01892956624056917,
      "train_aux": 2.1649057865142822,
      "val_kl": 0.04562666639685631,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 46.64416003227234,
      "ms_per_step": 31.431374684819634,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03926219791173935,
      "mem_rss_mb": 704.5,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 32,
      "train_kl": 0.015160937793552876,
      "train_loss": 0.019491932543510473,
      "train_aux": 2.165493965148926,
      "val_kl": 0.04715008661150932,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 41.01989674568176,
      "ms_per_step": 27.641439855580703,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03944160416722298,
      "mem_rss_mb": 717.9,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 33,
      "train_kl": 0.014452473260462284,
      "train_loss": 0.018781764588849805,
      "train_aux": 2.1646392345428467,
      "val_kl": 0.042924780398607254,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 34.40036416053772,
      "ms_per_step": 23.18083838311167,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03964576870203018,
      "mem_rss_mb": 743.8,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 34,
      "train_kl": 0.013987189158797264,
      "train_loss": 0.01831588246042913,
      "train_aux": 2.1643497943878174,
      "val_kl": 0.04508618637919426,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 34.54376792907715,
      "ms_per_step": 23.27747165032153,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03975316509604454,
      "mem_rss_mb": 768.1,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 35,
      "train_kl": 0.0137525275349617,
      "train_loss": 0.01808107363118179,
      "train_aux": 2.1642730236053467,
      "val_kl": 0.048558179289102554,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 32.461549282073975,
      "ms_per_step": 21.874359354497287,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03993813320994377,
      "mem_rss_mb": 794.0,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 36,
      "train_kl": 0.013149023987352848,
      "train_loss": 0.017475975934607913,
      "train_aux": 2.1634750366210938,
      "val_kl": 0.04541813209652901,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 33.854007959365845,
      "ms_per_step": 22.812673827065932,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04017587751150131,
      "mem_rss_mb": 819.2,
      "mem_peak_rss_mb": 826.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 37,
      "train_kl": 0.012922900728881359,
      "train_loss": 0.017249459150261437,
      "train_aux": 2.163276433944702,
      "val_kl": 0.04402787238359451,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 42.90459895133972,
      "ms_per_step": 28.911454818962078,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04040232300758362,
      "mem_rss_mb": 844.0,
      "mem_peak_rss_mb": 844.0,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 38,
      "train_kl": 0.012464391998946667,
      "train_loss": 0.016790210257400427,
      "train_aux": 2.1629109382629395,
      "val_kl": 0.04391855373978615,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 43.325676918029785,
      "ms_per_step": 29.195200079534896,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040461696684360504,
      "mem_rss_mb": 743.3,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 39,
      "train_kl": 0.012015856802463531,
      "train_loss": 0.016340835621000412,
      "train_aux": 2.162485122680664,
      "val_kl": 0.04604489728808403,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 43.78156590461731,
      "ms_per_step": 29.502402900685517,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04056248068809509,
      "mem_rss_mb": 764.2,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 40,
      "train_kl": 0.012016263790428638,
      "train_loss": 0.0163410039051637,
      "train_aux": 2.1623728275299072,
      "val_kl": 0.0444319061934948,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.01183009147644,
      "ms_per_step": 29.65756744708655,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040606122463941574,
      "mem_rss_mb": 778.7,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 41,
      "train_kl": 0.01185195054858923,
      "train_loss": 0.01617656513876362,
      "train_aux": 2.1623055934906006,
      "val_kl": 0.04665336012840271,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.950088024139404,
      "ms_per_step": 30.289816727856742,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040748290717601776,
      "mem_rss_mb": 790.1,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 42,
      "train_kl": 0.011622514575719833,
      "train_loss": 0.01594633004156327,
      "train_aux": 2.161907196044922,
      "val_kl": 0.04611329361796379,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 46.209181785583496,
      "ms_per_step": 31.138262658748985,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04073202237486839,
      "mem_rss_mb": 815.2,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 43,
      "train_kl": 0.011451427824795246,
      "train_loss": 0.015775208356595193,
      "train_aux": 2.1618900299072266,
      "val_kl": 0.043631624430418015,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.86888599395752,
      "ms_per_step": 30.235098378677574,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04069171100854874,
      "mem_rss_mb": 840.3,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 44,
      "train_kl": 0.011036104522645473,
      "train_loss": 0.015359065410763942,
      "train_aux": 2.1614809036254883,
      "val_kl": 0.04331725463271141,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 44.69093704223633,
      "ms_per_step": 30.11518668614308,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04077936336398125,
      "mem_rss_mb": 843.9,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 45,
      "train_kl": 0.010612627491354942,
      "train_loss": 0.014934869795907664,
      "train_aux": 2.1611266136169434,
      "val_kl": 0.04454396665096283,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.26820087432861,
      "ms_per_step": 30.504178486744348,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04081491380929947,
      "mem_rss_mb": 840.7,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 46,
      "train_kl": 0.010287166573107243,
      "train_loss": 0.01460873757026224,
      "train_aux": 2.160788059234619,
      "val_kl": 0.04468522220849991,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.29169988632202,
      "ms_per_step": 30.520013400486537,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040866296738386154,
      "mem_rss_mb": 840.4,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 47,
      "train_kl": 0.010863138362765312,
      "train_loss": 0.015185822785720478,
      "train_aux": 2.161342144012451,
      "val_kl": 0.043992266058921814,
      "best_val_kl": 0.03863667696714401,
      "best_epoch": 17,
      "epoch_sec": 45.64427995681763,
      "ms_per_step": 30.75760104906848,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04089176654815674,
      "mem_rss_mb": 840.3,
      "mem_peak_rss_mb": 854.2,
      "mem_mps_driver_mb": 172.4
    }
  ],
  "duration_seconds": 2259.2647409439087,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 854 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 4.86,
      "used_gb": 6.64,
      "percent": 69.6
    },
    "epoch_sec_median": 44.86888599395752,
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
  "run_id": "az_opt7_entropy_0.002_10f_s42",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s42/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[entropy_l0.002] 10f seed 42: raw best val 0.03864@ep17; ema0.9999 val 0.03689@ep20 test 0.03593

