# Run az_opt7_entropy_0.002_10f_s44

- **created_at:** 2026-12-28T00:15:31+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_10f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_10f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 10f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_10f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 10f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 1980.8879790306091 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 935 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 3.89, "used_gb": 6.29, "percent": 75.7}, "epoch_sec_median": 45.47557091712952, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10255 | 0.05363 | 40.93 | 27.58 | 172.4 | 830.8 |
| 2 | 0.05410 | 0.05713 | 42.76 | 28.81 | 172.4 | 862.8 |
| 3 | 0.04963 | 0.06229 | 43.11 | 29.05 | 172.4 | 893.5 |
| 4 | 0.04475 | 0.05022 | 43.32 | 29.19 | 172.4 | 916.3 |
| 5 | 0.04334 | 0.04522 | 44.07 | 29.7 | 172.4 | 912.2 |
| 6 | 0.04142 | 0.04363 | 45.42 | 30.61 | 172.4 | 898.4 |
| 7 | 0.04004 | 0.04077 | 45.2 | 30.46 | 172.4 | 907.8 |
| 8 | 0.03759 | 0.04156 | 44.3 | 29.85 | 172.4 | 889.4 |
| 9 | 0.03577 | 0.04275 | 44.8 | 30.19 | 172.4 | 876.3 |
| 10 | 0.03466 | 0.04371 | 45.48 | 30.64 | 172.4 | 868 |
| 11 | 0.03365 | 0.04269 | 45.26 | 30.5 | 172.4 | 856.5 |
| 12 | 0.03276 | 0.04063 | 46.58 | 31.39 | 172.4 | 792.4 |
| 13 | 0.03110 | 0.04307 | 37.97 | 25.59 | 172.4 | 774.7 |
| 14 | 0.03096 | 0.04837 | 43.03 | 28.99 | 172.4 | 799.1 |
| 15 | 0.02967 | 0.04902 | 44.16 | 29.76 | 172.4 | 684.4 |
| 16 | 0.02794 | 0.04073 | 44.54 | 30.01 | 172.4 | 646.2 |
| 17 | 0.02740 | 0.04218 | 44.81 | 30.2 | 172.4 | 559.2 |
| 18 | 0.02628 | 0.04066 | 44.38 | 29.91 | 172.4 | 505.6 |
| 19 | 0.02551 | 0.04662 | 44.79 | 30.18 | 172.4 | 500.3 |
| 20 | 0.02356 | 0.04291 | 45.02 | 30.34 | 172.4 | 508.3 |
| 21 | 0.02295 | 0.04347 | 45.68 | 30.78 | 172.4 | 506.4 |
| 22 | 0.02199 | 0.04497 | 45.45 | 30.63 | 172.4 | 517.7 |
| 23 | 0.02104 | 0.04258 | 45.46 | 30.63 | 172.4 | 522.5 |
| 24 | 0.02040 | 0.04892 | 46.05 | 31.03 | 172.4 | 500.5 |
| 25 | 0.01957 | 0.04575 | 46.05 | 31.03 | 172.4 | 492.3 |
| 26 | 0.01843 | 0.04751 | 46.58 | 31.39 | 172.4 | 497.4 |
| 27 | 0.01740 | 0.05193 | 46.92 | 31.61 | 172.4 | 502.4 |
| 28 | 0.01757 | 0.05607 | 48.17 | 32.46 | 172.4 | 512.3 |
| 29 | 0.01620 | 0.04729 | 48.05 | 32.38 | 172.4 | 516.3 |
| 30 | 0.01577 | 0.04796 | 48.47 | 32.66 | 172.4 | 519.3 |
| 31 | 0.01556 | 0.04705 | 48.69 | 32.81 | 172.4 | 517.2 |
| 32 | 0.01535 | 0.04506 | 48.59 | 32.75 | 172.4 | 492.9 |
| 33 | 0.01423 | 0.04721 | 49.13 | 33.1 | 172.4 | 509.2 |
| 34 | 0.01413 | 0.04748 | 48.6 | 32.75 | 172.4 | 542.1 |
| 35 | 0.01347 | 0.04651 | 48.29 | 32.54 | 172.4 | 549.8 |
| 36 | 0.01398 | 0.04492 | 48.27 | 32.53 | 172.4 | 556.7 |
| 37 | 0.01283 | 0.04672 | 48.4 | 32.61 | 172.4 | 476.4 |
| 38 | 0.01243 | 0.04824 | 48.92 | 32.97 | 172.4 | 471.2 |
| 39 | 0.01255 | 0.04253 | 49.35 | 33.25 | 172.4 | 453.8 |
| 40 | 0.01241 | 0.05345 | 49.55 | 33.39 | 172.4 | 444.2 |
| 41 | 0.01168 | 0.04812 | 50.43 | 33.98 | 172.4 | 439.3 |
| 42 | 0.01150 | 0.05022 | 43.61 | 29.39 | 172.4 | 494.6 |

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
        "best_val_kl": 0.0406295545399189,
        "best_epoch": 12,
        "val": {
          "KL": 0.04062955144819614,
          "MAE": 0.01005662148424164,
          "MSE": 0.0002651500453785725,
          "RMSE": 0.01628342855109367,
          "SpearmanR": 0.9392239991168431,
          "Wasserstein": 0.43945277859492227,
          "KSstat": 0.2882817175344105,
          "KL_batchmean_rows": 0.0406295545399189
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04062955144819614,
              "MAE": 0.01005662148424164,
              "MSE": 0.0002651500453785725,
              "RMSE": 0.01628342855109367,
              "SpearmanR": 0.9392239991168431,
              "Wasserstein": 0.43945277859492227,
              "KSstat": 0.2882817175344105,
              "KL_batchmean_rows": 0.0406295545399189
            },
            "window_matched_kl": 0.040547654032707214
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03980102804103839,
          "MAE": 0.009892196944995414,
          "MSE": 0.0002526787146701038,
          "RMSE": 0.015895870994384165,
          "SpearmanR": 0.9263699017458336,
          "Wasserstein": 0.44110796793378326,
          "KSstat": 0.2802007713248639,
          "KL_batchmean_rows": 0.03980102762579918
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03980102804103839,
              "MAE": 0.009892196944995414,
              "MSE": 0.0002526787146701038,
              "RMSE": 0.015895870994384165,
              "SpearmanR": 0.9263699017458336,
              "Wasserstein": 0.44110796793378326,
              "KSstat": 0.2802007713248639,
              "KL_batchmean_rows": 0.03980102762579918
            },
            "window_matched_kl": 0.039948735386133194
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03698935732245445,
        "best_epoch": 20,
        "val": {
          "KL": 0.03698935920429821,
          "MAE": 0.009605787997046856,
          "MSE": 0.00023985854641936217,
          "RMSE": 0.015487367317248021,
          "SpearmanR": 0.9411020493536482,
          "Wasserstein": 0.4140743439644803,
          "KSstat": 0.2862432675044883,
          "KL_batchmean_rows": 0.03698935732245445
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03698935920429821,
              "MAE": 0.009605787997046856,
              "MSE": 0.00023985854641936217,
              "RMSE": 0.015487367317248021,
              "SpearmanR": 0.9411020493536482,
              "Wasserstein": 0.4140743439644803,
              "KSstat": 0.2862432675044883,
              "KL_batchmean_rows": 0.03698935732245445
            },
            "window_matched_kl": 0.036942627280950546
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.034640187704612864,
          "MAE": 0.00920171211970076,
          "MSE": 0.0002163887791415793,
          "RMSE": 0.014710159045420933,
          "SpearmanR": 0.9341187001133007,
          "Wasserstein": 0.40874731553775806,
          "KSstat": 0.27920825771324864,
          "KL_batchmean_rows": 0.03464018553495407
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.034640187704612864,
              "MAE": 0.00920171211970076,
              "MSE": 0.0002163887791415793,
              "RMSE": 0.014710159045420933,
              "SpearmanR": 0.9341187001133007,
              "Wasserstein": 0.40874731553775806,
              "KSstat": 0.27920825771324864,
              "KL_batchmean_rows": 0.03464018553495407
            },
            "window_matched_kl": 0.03456125035881996
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10254903882741928,
      "train_loss": 0.10705973865347337,
      "train_aux": 2.2554209232330322,
      "val_kl": 0.05362684652209282,
      "best_val_kl": 0.05362684652209282,
      "best_epoch": 1,
      "epoch_sec": 40.932892084121704,
      "ms_per_step": 27.5828113774405,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06009020283818245,
      "mem_rss_mb": 830.8,
      "mem_peak_rss_mb": 830.8,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 2,
      "train_kl": 0.05409547686576843,
      "train_loss": 0.05850143198128694,
      "train_aux": 2.2029690742492676,
      "val_kl": 0.05713259428739548,
      "best_val_kl": 0.05362684652209282,
      "best_epoch": 1,
      "epoch_sec": 42.75545120239258,
      "ms_per_step": 28.810950945008475,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05657937377691269,
      "mem_rss_mb": 862.8,
      "mem_peak_rss_mb": 862.8,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 3,
      "train_kl": 0.04963368922472,
      "train_loss": 0.054030990814398445,
      "train_aux": 2.1986513137817383,
      "val_kl": 0.06228991225361824,
      "best_val_kl": 0.05362684652209282,
      "best_epoch": 1,
      "epoch_sec": 43.11486196517944,
      "ms_per_step": 29.053141485969974,
      "steps": 1484,
      "ema0.9999_val_kl": 0.053423404693603516,
      "mem_rss_mb": 893.5,
      "mem_peak_rss_mb": 893.5,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 4,
      "train_kl": 0.044747162610292435,
      "train_loss": 0.04913557928470796,
      "train_aux": 2.194209098815918,
      "val_kl": 0.05021560564637184,
      "best_val_kl": 0.05021560564637184,
      "best_epoch": 4,
      "epoch_sec": 43.31924295425415,
      "ms_per_step": 29.19086452443002,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05053728446364403,
      "mem_rss_mb": 916.3,
      "mem_peak_rss_mb": 916.3,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 5,
      "train_kl": 0.043343670666217804,
      "train_loss": 0.047728229988075896,
      "train_aux": 2.1922950744628906,
      "val_kl": 0.045218102633953094,
      "best_val_kl": 0.045218102633953094,
      "best_epoch": 5,
      "epoch_sec": 44.06770992279053,
      "ms_per_step": 29.69522231993971,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04815340414643288,
      "mem_rss_mb": 912.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 6,
      "train_kl": 0.041423626244068146,
      "train_loss": 0.045805746576982734,
      "train_aux": 2.191056251525879,
      "val_kl": 0.04363396391272545,
      "best_val_kl": 0.04363396391272545,
      "best_epoch": 6,
      "epoch_sec": 45.42467904090881,
      "ms_per_step": 30.609621995221573,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04604916274547577,
      "mem_rss_mb": 898.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 7,
      "train_kl": 0.0400380976498127,
      "train_loss": 0.044416840134087476,
      "train_aux": 2.1893534660339355,
      "val_kl": 0.040765274316072464,
      "best_val_kl": 0.040765274316072464,
      "best_epoch": 7,
      "epoch_sec": 45.19524598121643,
      "ms_per_step": 30.455017507558242,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04457152262330055,
      "mem_rss_mb": 907.8,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 8,
      "train_kl": 0.03759179264307022,
      "train_loss": 0.04196634950468279,
      "train_aux": 2.187284469604492,
      "val_kl": 0.04156158119440079,
      "best_val_kl": 0.040765274316072464,
      "best_epoch": 7,
      "epoch_sec": 44.30409288406372,
      "ms_per_step": 29.854510029692534,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04330025985836983,
      "mem_rss_mb": 889.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 9,
      "train_kl": 0.03577180206775665,
      "train_loss": 0.04014321396255222,
      "train_aux": 2.1856911182403564,
      "val_kl": 0.042745720595121384,
      "best_val_kl": 0.040765274316072464,
      "best_epoch": 7,
      "epoch_sec": 44.801783084869385,
      "ms_per_step": 30.189880784952415,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04220833256840706,
      "mem_rss_mb": 876.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 10,
      "train_kl": 0.034655191004276276,
      "train_loss": 0.03902387501128997,
      "train_aux": 2.184337854385376,
      "val_kl": 0.04370762035250664,
      "best_val_kl": 0.040765274316072464,
      "best_epoch": 7,
      "epoch_sec": 45.47557091712952,
      "ms_per_step": 30.643915712351426,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041268933564424515,
      "mem_rss_mb": 868.0,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 11,
      "train_kl": 0.03364934027194977,
      "train_loss": 0.038016248347258925,
      "train_aux": 2.183446168899536,
      "val_kl": 0.0426890067756176,
      "best_val_kl": 0.040765274316072464,
      "best_epoch": 7,
      "epoch_sec": 45.26138687133789,
      "ms_per_step": 30.499586840524184,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04039253666996956,
      "mem_rss_mb": 856.5,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 12,
      "train_kl": 0.03276274353265762,
      "train_loss": 0.03712740349711719,
      "train_aux": 2.1823270320892334,
      "val_kl": 0.0406295545399189,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 46.57836604118347,
      "ms_per_step": 31.387039111309615,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03976146876811981,
      "mem_rss_mb": 792.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 13,
      "train_kl": 0.031104225665330887,
      "train_loss": 0.035466180299591164,
      "train_aux": 2.180985689163208,
      "val_kl": 0.04306852072477341,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 37.97175693511963,
      "ms_per_step": 25.58743728781646,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03914919123053551,
      "mem_rss_mb": 774.7,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 14,
      "train_kl": 0.030960766598582268,
      "train_loss": 0.035321623249795396,
      "train_aux": 2.180431604385376,
      "val_kl": 0.04837019741535187,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 43.027557134628296,
      "ms_per_step": 28.994310737620147,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03858352079987526,
      "mem_rss_mb": 799.1,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 15,
      "train_kl": 0.02966839261353016,
      "train_loss": 0.03402868293194683,
      "train_aux": 2.1801340579986572,
      "val_kl": 0.049019403755664825,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 44.161548137664795,
      "ms_per_step": 29.758455618372505,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0381435863673687,
      "mem_rss_mb": 684.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 16,
      "train_kl": 0.027937782928347588,
      "train_loss": 0.03229365258131582,
      "train_aux": 2.1779332160949707,
      "val_kl": 0.04073120653629303,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 44.54196619987488,
      "ms_per_step": 30.014802021479028,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037775669246912,
      "mem_rss_mb": 646.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 17,
      "train_kl": 0.0273973997682333,
      "train_loss": 0.03175170478827118,
      "train_aux": 2.177144765853882,
      "val_kl": 0.04217643290758133,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 44.814493894577026,
      "ms_per_step": 30.198446020604464,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037422604858875275,
      "mem_rss_mb": 559.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 18,
      "train_kl": 0.026282163336873055,
      "train_loss": 0.030635698572731917,
      "train_aux": 2.1767618656158447,
      "val_kl": 0.040663231164216995,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 44.381492376327515,
      "ms_per_step": 29.90666602178404,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037161506712436676,
      "mem_rss_mb": 505.6,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 19,
      "train_kl": 0.025511303916573524,
      "train_loss": 0.029862704321249475,
      "train_aux": 2.175689697265625,
      "val_kl": 0.04661554470658302,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 44.790080070495605,
      "ms_per_step": 30.1819946566682,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037045110017061234,
      "mem_rss_mb": 500.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 20,
      "train_kl": 0.023558510467410088,
      "train_loss": 0.027906371458524253,
      "train_aux": 2.1739423274993896,
      "val_kl": 0.042913004755973816,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 45.021092891693115,
      "ms_per_step": 30.33766367364765,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03698935732245445,
      "mem_rss_mb": 508.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 21,
      "train_kl": 0.022949250414967537,
      "train_loss": 0.027294953802837092,
      "train_aux": 2.17285418510437,
      "val_kl": 0.043472472578287125,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 45.683785915374756,
      "ms_per_step": 30.784222314942557,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03701572120189667,
      "mem_rss_mb": 506.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 22,
      "train_kl": 0.021993787959218025,
      "train_loss": 0.02633820512759955,
      "train_aux": 2.1722142696380615,
      "val_kl": 0.044972050935029984,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 45.452884912490845,
      "ms_per_step": 30.62862864723103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037108853459358215,
      "mem_rss_mb": 517.7,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 23,
      "train_kl": 0.02104349248111248,
      "train_loss": 0.025386366567327005,
      "train_aux": 2.171438217163086,
      "val_kl": 0.04258115589618683,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 45.4622483253479,
      "ms_per_step": 30.634938224627966,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037206146866083145,
      "mem_rss_mb": 522.5,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 24,
      "train_kl": 0.020399248227477074,
      "train_loss": 0.024740398189452985,
      "train_aux": 2.170565605163574,
      "val_kl": 0.04892299324274063,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 46.04510998725891,
      "ms_per_step": 31.02770214774859,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037294693291187286,
      "mem_rss_mb": 500.5,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 25,
      "train_kl": 0.019566908478736877,
      "train_loss": 0.02390628698764783,
      "train_aux": 2.169687271118164,
      "val_kl": 0.04574855417013168,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 46.05122470855713,
      "ms_per_step": 31.03182257989025,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03742923587560654,
      "mem_rss_mb": 492.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 26,
      "train_kl": 0.01842532306909561,
      "train_loss": 0.02276245344216893,
      "train_aux": 2.1685619354248047,
      "val_kl": 0.0475139245390892,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 46.577216148376465,
      "ms_per_step": 31.386264250927535,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037610974162817,
      "mem_rss_mb": 497.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 27,
      "train_kl": 0.01739843375980854,
      "train_loss": 0.02173440397611466,
      "train_aux": 2.16798734664917,
      "val_kl": 0.05192859098315239,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 46.91631102561951,
      "ms_per_step": 31.614764842061664,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03777700662612915,
      "mem_rss_mb": 502.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 28,
      "train_kl": 0.017565032467246056,
      "train_loss": 0.021900269312089934,
      "train_aux": 2.1676199436187744,
      "val_kl": 0.05606841668486595,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.169914960861206,
      "ms_per_step": 32.45951142915175,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03814849257469177,
      "mem_rss_mb": 512.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 29,
      "train_kl": 0.016204947605729103,
      "train_loss": 0.02053851592253696,
      "train_aux": 2.1667890548706055,
      "val_kl": 0.04728956148028374,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.04715585708618,
      "ms_per_step": 32.376789661109285,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038518134504556656,
      "mem_rss_mb": 516.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 30,
      "train_kl": 0.015771301463246346,
      "train_loss": 0.020103287725265984,
      "train_aux": 2.1659960746765137,
      "val_kl": 0.04795840010046959,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.47114610671997,
      "ms_per_step": 32.662497376495935,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03888295590877533,
      "mem_rss_mb": 519.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 31,
      "train_kl": 0.015560489147901535,
      "train_loss": 0.01989276308471981,
      "train_aux": 2.1661376953125,
      "val_kl": 0.047054193913936615,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.69404220581055,
      "ms_per_step": 32.812696904185,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039186742156744,
      "mem_rss_mb": 517.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 32,
      "train_kl": 0.015353573486208916,
      "train_loss": 0.019684580401264414,
      "train_aux": 2.1655023097991943,
      "val_kl": 0.045056115835905075,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.59373593330383,
      "ms_per_step": 32.74510507635029,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03938793018460274,
      "mem_rss_mb": 492.9,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 33,
      "train_kl": 0.014226797968149185,
      "train_loss": 0.018555999856160105,
      "train_aux": 2.164597511291504,
      "val_kl": 0.04721228778362274,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 49.125800371170044,
      "ms_per_step": 33.10363906413076,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03964895009994507,
      "mem_rss_mb": 509.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 34,
      "train_kl": 0.014125882647931576,
      "train_loss": 0.018455419700796605,
      "train_aux": 2.1647675037384033,
      "val_kl": 0.047483231872320175,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.59702515602112,
      "ms_per_step": 32.74732153370695,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03988697752356529,
      "mem_rss_mb": 542.1,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 35,
      "train_kl": 0.013472216203808784,
      "train_loss": 0.01779997683244633,
      "train_aux": 2.163881778717041,
      "val_kl": 0.04650779068470001,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.28947305679321,
      "ms_per_step": 32.54007618382292,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04021108150482178,
      "mem_rss_mb": 549.8,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 36,
      "train_kl": 0.013981129974126816,
      "train_loss": 0.018309834077952714,
      "train_aux": 2.1643478870391846,
      "val_kl": 0.044922299683094025,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.269054889678955,
      "ms_per_step": 32.526317311104414,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04040540009737015,
      "mem_rss_mb": 556.7,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 37,
      "train_kl": 0.012830469757318497,
      "train_loss": 0.01715713803192572,
      "train_aux": 2.163332939147949,
      "val_kl": 0.04671882838010788,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.39703130722046,
      "ms_per_step": 32.612554789232114,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04053701460361481,
      "mem_rss_mb": 476.4,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 38,
      "train_kl": 0.01243266835808754,
      "train_loss": 0.01675836096982121,
      "train_aux": 2.1628406047821045,
      "val_kl": 0.048244886100292206,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 48.92029595375061,
      "ms_per_step": 32.96515899848424,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0406867079436779,
      "mem_rss_mb": 471.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 39,
      "train_kl": 0.012549160979688168,
      "train_loss": 0.016875351478714617,
      "train_aux": 2.163094997406006,
      "val_kl": 0.04253412410616875,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 49.34525012969971,
      "ms_per_step": 33.251516259905465,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04082650691270828,
      "mem_rss_mb": 453.8,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 40,
      "train_kl": 0.012407083995640278,
      "train_loss": 0.01673274853697785,
      "train_aux": 2.1628384590148926,
      "val_kl": 0.053447071462869644,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 49.54982399940491,
      "ms_per_step": 33.38936927183619,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040996164083480835,
      "mem_rss_mb": 444.2,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 41,
      "train_kl": 0.01167859137058258,
      "train_loss": 0.016003210064694132,
      "train_aux": 2.1623055934906006,
      "val_kl": 0.04812350869178772,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 50.433228969573975,
      "ms_per_step": 33.984655639874646,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04100020229816437,
      "mem_rss_mb": 439.3,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    },
    {
      "epoch": 42,
      "train_kl": 0.011501993052661419,
      "train_loss": 0.01582600976419401,
      "train_aux": 2.1620066165924072,
      "val_kl": 0.050218407064676285,
      "best_val_kl": 0.0406295545399189,
      "best_epoch": 12,
      "epoch_sec": 43.613417863845825,
      "ms_per_step": 29.38909559558344,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04105951264500618,
      "mem_rss_mb": 494.6,
      "mem_peak_rss_mb": 934.9,
      "mem_mps_driver_mb": 172.4
    }
  ],
  "duration_seconds": 1980.8879790306091,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 935 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 3.89,
      "used_gb": 6.29,
      "percent": 75.7
    },
    "epoch_sec_median": 45.47557091712952,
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
  "run_id": "az_opt7_entropy_0.002_10f_s44",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_10f_s44/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 9f (0.03754) and 2nd best 10f (0.03864 vs 0.03936 baseline); consistent across nf. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[entropy_l0.002] 10f seed 44: raw best val 0.04063@ep12; ema0.9999 val 0.03699@ep20 test 0.03464

