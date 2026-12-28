# Run az_opt7_entropy_0.002_9f_s42

- **created_at:** 2026-12-27T23:19:54+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_entropy_0.002_9f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "entropy", "eps": 0.0, "lam": 0.002, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "entropy_l0.002", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_entropy_0.002_9f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + entropy {'variant': 'entropy', 'lam': 0.002} on 9f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "entropy"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt7_entropy_0.002_9f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant entropy --eps 0.0 --lam 0.002 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + entropy {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002} on 9f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'entropy'"'"', '"'"'lam'"'"': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 entropy`
- duration: 2149.8108100891113 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1136 MB; peak mps_driver_allocated 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 3.09, "used_gb": 5.7, "percent": 80.7}, "epoch_sec_median": 40.081788778305054, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09475 | 0.06890 | 38.2 | 25.74 | 172.5 | 818.2 |
| 2 | 0.05370 | 0.07609 | 39.46 | 26.59 | 172.5 | 846.6 |
| 3 | 0.04934 | 0.05790 | 39.72 | 26.77 | 172.5 | 872.2 |
| 4 | 0.04524 | 0.05101 | 39.73 | 26.77 | 172.5 | 910 |
| 5 | 0.04179 | 0.04400 | 39.7 | 26.75 | 172.5 | 933.4 |
| 6 | 0.03954 | 0.05068 | 39.77 | 26.8 | 172.5 | 957.6 |
| 7 | 0.03867 | 0.05030 | 39.8 | 26.82 | 172.5 | 981 |
| 8 | 0.03687 | 0.05027 | 39.91 | 26.9 | 172.5 | 1006 |
| 9 | 0.03557 | 0.04674 | 39.9 | 26.89 | 172.5 | 1014 |
| 10 | 0.03470 | 0.04214 | 40.08 | 27.01 | 172.5 | 1038 |
| 11 | 0.03325 | 0.04710 | 39.93 | 26.91 | 172.5 | 1062 |
| 12 | 0.03210 | 0.04474 | 39.86 | 26.86 | 172.5 | 1086 |
| 13 | 0.03151 | 0.04230 | 39.87 | 26.87 | 172.5 | 1110 |
| 14 | 0.02945 | 0.04474 | 39.87 | 26.87 | 172.5 | 1134 |
| 15 | 0.02893 | 0.04003 | 40.4 | 27.22 | 172.5 | 1082 |
| 16 | 0.02782 | 0.04919 | 40.04 | 26.98 | 172.5 | 1069 |
| 17 | 0.02675 | 0.03754 | 40.31 | 27.17 | 172.5 | 1057 |
| 18 | 0.02568 | 0.03951 | 40.18 | 27.08 | 172.5 | 1040 |
| 19 | 0.02465 | 0.04150 | 40.1 | 27.02 | 172.5 | 997.8 |
| 20 | 0.02425 | 0.04473 | 40.46 | 27.26 | 172.5 | 834.2 |
| 21 | 0.02258 | 0.05219 | 40.44 | 27.25 | 172.5 | 729.2 |
| 22 | 0.02189 | 0.04696 | 40.48 | 27.28 | 172.5 | 716.5 |
| 23 | 0.02083 | 0.04996 | 40.5 | 27.29 | 172.5 | 724.8 |
| 24 | 0.01951 | 0.04408 | 34.89 | 23.51 | 172.5 | 748.3 |
| 25 | 0.01902 | 0.04362 | 33.09 | 22.3 | 172.5 | 774.4 |
| 26 | 0.01839 | 0.04613 | 29.47 | 19.86 | 172.5 | 798.8 |
| 27 | 0.01769 | 0.04851 | 29.38 | 19.8 | 172.5 | 827.7 |
| 28 | 0.01693 | 0.04322 | 28.36 | 19.11 | 172.5 | 852.1 |
| 29 | 0.01647 | 0.04888 | 28.38 | 19.12 | 172.5 | 874.7 |
| 30 | 0.01578 | 0.04150 | 28.44 | 19.16 | 172.5 | 899.5 |
| 31 | 0.01516 | 0.04115 | 28.56 | 19.25 | 172.5 | 923.3 |
| 32 | 0.01431 | 0.04529 | 39.59 | 26.68 | 172.5 | 899.8 |
| 33 | 0.01451 | 0.04232 | 51.01 | 34.37 | 172.5 | 438.7 |
| 34 | 0.01397 | 0.04854 | 51.44 | 34.66 | 172.5 | 505.9 |
| 35 | 0.01324 | 0.04683 | 51.19 | 34.5 | 172.5 | 533.8 |
| 36 | 0.01343 | 0.04696 | 51.76 | 34.88 | 172.5 | 553.3 |
| 37 | 0.01286 | 0.04453 | 51.44 | 34.66 | 172.5 | 574.4 |
| 38 | 0.01291 | 0.04790 | 52.27 | 35.22 | 172.5 | 595.3 |
| 39 | 0.01208 | 0.04579 | 53.01 | 35.72 | 172.5 | 584.6 |
| 40 | 0.01200 | 0.04410 | 53.03 | 35.73 | 172.5 | 589 |
| 41 | 0.01235 | 0.04416 | 53.33 | 35.93 | 172.5 | 589.1 |
| 42 | 0.01101 | 0.04618 | 53.55 | 36.09 | 172.5 | 607.5 |
| 43 | 0.01129 | 0.04528 | 55.87 | 37.65 | 172.5 | 415.6 |
| 44 | 0.01077 | 0.04379 | 69.83 | 47.06 | 172.5 | 477.8 |
| 45 | 0.01085 | 0.04424 | 68.83 | 46.38 | 172.5 | 488.2 |
| 46 | 0.01059 | 0.04241 | 68.19 | 45.95 | 172.5 | 444 |
| 47 | 0.01063 | 0.04277 | 68.57 | 46.2 | 172.5 | 455 |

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
        "best_val_kl": 0.03753716126084328,
        "best_epoch": 17,
        "val": {
          "KL": 0.03753716255622127,
          "MAE": 0.00980349162188971,
          "MSE": 0.0002395481758530044,
          "RMSE": 0.015477343953437373,
          "SpearmanR": 0.9413230448795593,
          "Wasserstein": 0.4218298174652203,
          "KSstat": 0.28586923997606223,
          "KL_batchmean_rows": 0.03753716126084328
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03753716255622127,
              "MAE": 0.00980349162188971,
              "MSE": 0.0002395481758530044,
              "RMSE": 0.015477343953437373,
              "SpearmanR": 0.9413230448795593,
              "Wasserstein": 0.4218298174652203,
              "KSstat": 0.28586923997606223,
              "KL_batchmean_rows": 0.03753716126084328
            },
            "window_matched_kl": 0.03744252026081085
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.041053817437136,
          "MAE": 0.009895052085642024,
          "MSE": 0.0002639474586606244,
          "RMSE": 0.016246459880867106,
          "SpearmanR": 0.9299926445717404,
          "Wasserstein": 0.43867862963691623,
          "KSstat": 0.27881125226860254,
          "KL_batchmean_rows": 0.04105381667613983
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.041053817437136,
              "MAE": 0.009895052085642024,
              "MSE": 0.0002639474586606244,
              "RMSE": 0.016246459880867106,
              "SpearmanR": 0.9299926445717404,
              "Wasserstein": 0.43867862963691623,
              "KSstat": 0.27881125226860254,
              "KL_batchmean_rows": 0.04105381667613983
            },
            "window_matched_kl": 0.040933866053819656
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.036018673330545425,
        "best_epoch": 21,
        "val": {
          "KL": 0.03601867204614747,
          "MAE": 0.009548287021496502,
          "MSE": 0.00022924740861056546,
          "RMSE": 0.015140918354266543,
          "SpearmanR": 0.9428307269819288,
          "Wasserstein": 0.41404182215241414,
          "KSstat": 0.2877393776181927,
          "KL_batchmean_rows": 0.036018673330545425
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03601867204614747,
              "MAE": 0.009548287021496502,
              "MSE": 0.00022924740861056546,
              "RMSE": 0.015140918354266543,
              "SpearmanR": 0.9428307269819288,
              "Wasserstein": 0.41404182215241414,
              "KSstat": 0.2877393776181927,
              "KL_batchmean_rows": 0.036018673330545425
            },
            "window_matched_kl": 0.03596097230911255
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.035565017581289375,
          "MAE": 0.009360809854258741,
          "MSE": 0.0002223525961442711,
          "RMSE": 0.01491149208309722,
          "SpearmanR": 0.9340094405536631,
          "Wasserstein": 0.41510851785484276,
          "KSstat": 0.2794351179673321,
          "KL_batchmean_rows": 0.03556501865386963
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.035565017581289375,
              "MAE": 0.009360809854258741,
              "MSE": 0.0002223525961442711,
              "RMSE": 0.01491149208309722,
              "SpearmanR": 0.9340094405536631,
              "Wasserstein": 0.41510851785484276,
              "KSstat": 0.2794351179673321,
              "KL_batchmean_rows": 0.03556501865386963
            },
            "window_matched_kl": 0.03544190526008606
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09474853426218033,
      "train_loss": 0.0992454007465332,
      "train_aux": 2.2484188079833984,
      "val_kl": 0.06889549642801285,
      "best_val_kl": 0.06889549642801285,
      "best_epoch": 1,
      "epoch_sec": 38.19990515708923,
      "ms_per_step": 25.74117598186606,
      "steps": 1484,
      "ema0.9999_val_kl": 0.061709482222795486,
      "mem_rss_mb": 818.2,
      "mem_peak_rss_mb": 818.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 2,
      "train_kl": 0.05369986221194267,
      "train_loss": 0.0581061541198716,
      "train_aux": 2.2031469345092773,
      "val_kl": 0.07608717679977417,
      "best_val_kl": 0.06889549642801285,
      "best_epoch": 1,
      "epoch_sec": 39.458555698394775,
      "ms_per_step": 26.58932324689675,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05743821710348129,
      "mem_rss_mb": 846.6,
      "mem_peak_rss_mb": 846.6,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 3,
      "train_kl": 0.04933734983205795,
      "train_loss": 0.0537329151345496,
      "train_aux": 2.1977856159210205,
      "val_kl": 0.05790098011493683,
      "best_val_kl": 0.05790098011493683,
      "best_epoch": 3,
      "epoch_sec": 39.72225904464722,
      "ms_per_step": 26.767020919573596,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05337812379002571,
      "mem_rss_mb": 872.2,
      "mem_peak_rss_mb": 872.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 4,
      "train_kl": 0.045236244797706604,
      "train_loss": 0.04962491878896433,
      "train_aux": 2.1943204402923584,
      "val_kl": 0.05100776627659798,
      "best_val_kl": 0.05100776627659798,
      "best_epoch": 4,
      "epoch_sec": 39.731565713882446,
      "ms_per_step": 26.7732922600286,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05014403164386749,
      "mem_rss_mb": 910.0,
      "mem_peak_rss_mb": 910.0,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 5,
      "train_kl": 0.04179123416543007,
      "train_loss": 0.046174506955735474,
      "train_aux": 2.1916375160217285,
      "val_kl": 0.04399815946817398,
      "best_val_kl": 0.04399815946817398,
      "best_epoch": 5,
      "epoch_sec": 39.701819896698,
      "ms_per_step": 26.753247908826143,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04760062322020531,
      "mem_rss_mb": 933.4,
      "mem_peak_rss_mb": 933.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 6,
      "train_kl": 0.03953857347369194,
      "train_loss": 0.04391565601635327,
      "train_aux": 2.18853759765625,
      "val_kl": 0.05068275332450867,
      "best_val_kl": 0.04399815946817398,
      "best_epoch": 5,
      "epoch_sec": 39.77032399177551,
      "ms_per_step": 26.799409697961934,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045628562569618225,
      "mem_rss_mb": 957.6,
      "mem_peak_rss_mb": 957.6,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 7,
      "train_kl": 0.03866874426603317,
      "train_loss": 0.04304505937246524,
      "train_aux": 2.188162088394165,
      "val_kl": 0.05029561370611191,
      "best_val_kl": 0.04399815946817398,
      "best_epoch": 5,
      "epoch_sec": 39.79814887046814,
      "ms_per_step": 26.818159616218423,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04414895549416542,
      "mem_rss_mb": 981.0,
      "mem_peak_rss_mb": 981.0,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 8,
      "train_kl": 0.036871496587991714,
      "train_loss": 0.04124409498565679,
      "train_aux": 2.1863057613372803,
      "val_kl": 0.05027194693684578,
      "best_val_kl": 0.04399815946817398,
      "best_epoch": 5,
      "epoch_sec": 39.91365313529968,
      "ms_per_step": 26.89599267877337,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04284856840968132,
      "mem_rss_mb": 1005.8,
      "mem_peak_rss_mb": 1005.8,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 9,
      "train_kl": 0.03556675463914871,
      "train_loss": 0.03993641451876203,
      "train_aux": 2.184831142425537,
      "val_kl": 0.04673798754811287,
      "best_val_kl": 0.04399815946817398,
      "best_epoch": 5,
      "epoch_sec": 39.89783191680908,
      "ms_per_step": 26.88533148032957,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04188772663474083,
      "mem_rss_mb": 1014.0,
      "mem_peak_rss_mb": 1018.4,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 10,
      "train_kl": 0.03469996154308319,
      "train_loss": 0.03906859304696917,
      "train_aux": 2.1843197345733643,
      "val_kl": 0.04214173182845116,
      "best_val_kl": 0.04214173182845116,
      "best_epoch": 10,
      "epoch_sec": 40.081788778305054,
      "ms_per_step": 27.009291629585615,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04108073189854622,
      "mem_rss_mb": 1037.7,
      "mem_peak_rss_mb": 1037.7,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 11,
      "train_kl": 0.03325372189283371,
      "train_loss": 0.03761998241369135,
      "train_aux": 2.1831154823303223,
      "val_kl": 0.04710306599736214,
      "best_val_kl": 0.04214173182845116,
      "best_epoch": 10,
      "epoch_sec": 39.93493413925171,
      "ms_per_step": 26.91033297793242,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04033098742365837,
      "mem_rss_mb": 1062.0,
      "mem_peak_rss_mb": 1062.0,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 12,
      "train_kl": 0.032101042568683624,
      "train_loss": 0.036464531935098556,
      "train_aux": 2.1817431449890137,
      "val_kl": 0.0447387658059597,
      "best_val_kl": 0.04214173182845116,
      "best_epoch": 10,
      "epoch_sec": 39.86085820198059,
      "ms_per_step": 26.860416578154037,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03963470086455345,
      "mem_rss_mb": 1086.1,
      "mem_peak_rss_mb": 1086.1,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 13,
      "train_kl": 0.031511340290308,
      "train_loss": 0.035873840944367776,
      "train_aux": 2.1812453269958496,
      "val_kl": 0.04230431839823723,
      "best_val_kl": 0.04214173182845116,
      "best_epoch": 10,
      "epoch_sec": 39.87311387062073,
      "ms_per_step": 26.868675114973534,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03900051489472389,
      "mem_rss_mb": 1109.8,
      "mem_peak_rss_mb": 1109.8,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 14,
      "train_kl": 0.02945432998239994,
      "train_loss": 0.033813229649324976,
      "train_aux": 2.1794397830963135,
      "val_kl": 0.044741395860910416,
      "best_val_kl": 0.04214173182845116,
      "best_epoch": 10,
      "epoch_sec": 39.868969202041626,
      "ms_per_step": 26.865882211618345,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03849567845463753,
      "mem_rss_mb": 1134.2,
      "mem_peak_rss_mb": 1134.2,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 15,
      "train_kl": 0.028927922248840332,
      "train_loss": 0.03328549381640397,
      "train_aux": 2.178781270980835,
      "val_kl": 0.040034789592027664,
      "best_val_kl": 0.040034789592027664,
      "best_epoch": 15,
      "epoch_sec": 40.39685297012329,
      "ms_per_step": 27.221599036471222,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038061730563640594,
      "mem_rss_mb": 1081.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 16,
      "train_kl": 0.027819285169243813,
      "train_loss": 0.03217573699435561,
      "train_aux": 2.178220748901367,
      "val_kl": 0.0491902157664299,
      "best_val_kl": 0.040034789592027664,
      "best_epoch": 15,
      "epoch_sec": 40.03950786590576,
      "ms_per_step": 26.98080044872356,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037626612931489944,
      "mem_rss_mb": 1068.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 17,
      "train_kl": 0.02674945443868637,
      "train_loss": 0.031103362867227712,
      "train_aux": 2.1769495010375977,
      "val_kl": 0.03753716126084328,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.31428003311157,
      "ms_per_step": 27.165956895627744,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03728066012263298,
      "mem_rss_mb": 1057.0,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 18,
      "train_kl": 0.02567833662033081,
      "train_loss": 0.03002971705921945,
      "train_aux": 2.1756887435913086,
      "val_kl": 0.03951415419578552,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.180314779281616,
      "ms_per_step": 27.075683813532088,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036845505237579346,
      "mem_rss_mb": 1039.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 19,
      "train_kl": 0.024647478014230728,
      "train_loss": 0.028997123033493218,
      "train_aux": 2.174830198287964,
      "val_kl": 0.04150184243917465,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.10326790809631,
      "ms_per_step": 27.023765436722584,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036522332578897476,
      "mem_rss_mb": 997.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 20,
      "train_kl": 0.024249814450740814,
      "train_loss": 0.028598208267392077,
      "train_aux": 2.1742048263549805,
      "val_kl": 0.044730182737112045,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.45612120628357,
      "ms_per_step": 27.261537200999708,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036195818334817886,
      "mem_rss_mb": 834.2,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 21,
      "train_kl": 0.02258187346160412,
      "train_loss": 0.026927986195801876,
      "train_aux": 2.173060178756714,
      "val_kl": 0.052193496376276016,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.44183921813965,
      "ms_per_step": 27.251913219770653,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036018673330545425,
      "mem_rss_mb": 729.2,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 22,
      "train_kl": 0.021890707314014435,
      "train_loss": 0.026234687111387756,
      "train_aux": 2.171985626220703,
      "val_kl": 0.0469595231115818,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.48464488983154,
      "ms_per_step": 27.280758012015866,
      "steps": 1484,
      "ema0.9999_val_kl": 0.036053985357284546,
      "mem_rss_mb": 716.5,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 23,
      "train_kl": 0.020833831280469894,
      "train_loss": 0.025176283531301163,
      "train_aux": 2.1712183952331543,
      "val_kl": 0.04996025189757347,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 40.497411012649536,
      "ms_per_step": 27.289360520653325,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03612057492136955,
      "mem_rss_mb": 724.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 24,
      "train_kl": 0.019505789503455162,
      "train_loss": 0.023845706591229185,
      "train_aux": 2.169945478439331,
      "val_kl": 0.044077932834625244,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 34.885411977767944,
      "ms_per_step": 23.507690011973008,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03624008595943451,
      "mem_rss_mb": 748.3,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 25,
      "train_kl": 0.01901673525571823,
      "train_loss": 0.023355556912243714,
      "train_aux": 2.169405221939087,
      "val_kl": 0.043615713715553284,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 33.08723497390747,
      "ms_per_step": 22.295980440638456,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0365399569272995,
      "mem_rss_mb": 774.4,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 26,
      "train_kl": 0.0183920469135046,
      "train_loss": 0.022729268892177933,
      "train_aux": 2.1686079502105713,
      "val_kl": 0.04613078385591507,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 29.465662002563477,
      "ms_per_step": 19.855567387172155,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0367802157998085,
      "mem_rss_mb": 798.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 27,
      "train_kl": 0.01768590323626995,
      "train_loss": 0.022021977786461644,
      "train_aux": 2.168026924133301,
      "val_kl": 0.048505671322345734,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 29.384249210357666,
      "ms_per_step": 19.800707015065814,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03704139590263367,
      "mem_rss_mb": 827.7,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 28,
      "train_kl": 0.016925431787967682,
      "train_loss": 0.021259378829480976,
      "train_aux": 2.166980266571045,
      "val_kl": 0.043223317712545395,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 28.363549947738647,
      "ms_per_step": 19.112904277451918,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03739223629236221,
      "mem_rss_mb": 852.1,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 29,
      "train_kl": 0.01646939478814602,
      "train_loss": 0.020803178872131806,
      "train_aux": 2.1668975353240967,
      "val_kl": 0.04887973517179489,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 28.375670909881592,
      "ms_per_step": 19.121072041699186,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0377940833568573,
      "mem_rss_mb": 874.7,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 30,
      "train_kl": 0.015777848660945892,
      "train_loss": 0.020110034322457865,
      "train_aux": 2.1660945415496826,
      "val_kl": 0.04149534925818443,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 28.4407160282135,
      "ms_per_step": 19.164902983971363,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038045428693294525,
      "mem_rss_mb": 899.5,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 31,
      "train_kl": 0.015160534530878067,
      "train_loss": 0.019491626552451388,
      "train_aux": 2.1655514240264893,
      "val_kl": 0.041150543838739395,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 28.562124013900757,
      "ms_per_step": 19.24671429508137,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03825238347053528,
      "mem_rss_mb": 923.3,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 32,
      "train_kl": 0.014306191354990005,
      "train_loss": 0.018636006482232986,
      "train_aux": 2.1649065017700195,
      "val_kl": 0.0452900230884552,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 39.58980083465576,
      "ms_per_step": 26.677763365670998,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03846483305096626,
      "mem_rss_mb": 899.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 33,
      "train_kl": 0.014506411738693714,
      "train_loss": 0.01883576212281724,
      "train_aux": 2.1646687984466553,
      "val_kl": 0.04231652989983559,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 51.01012182235718,
      "ms_per_step": 34.37339745441858,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038654278963804245,
      "mem_rss_mb": 438.7,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 34,
      "train_kl": 0.013973196037113667,
      "train_loss": 0.01830173826091571,
      "train_aux": 2.164268970489502,
      "val_kl": 0.048539772629737854,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 51.437443017959595,
      "ms_per_step": 34.661349742560375,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0388869047164917,
      "mem_rss_mb": 505.9,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 35,
      "train_kl": 0.013241893611848354,
      "train_loss": 0.017569637817400594,
      "train_aux": 2.163872003555298,
      "val_kl": 0.046832408756017685,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 51.19443202018738,
      "ms_per_step": 34.49759570093489,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039140570908784866,
      "mem_rss_mb": 533.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 36,
      "train_kl": 0.01342689711600542,
      "train_loss": 0.01775445689917678,
      "train_aux": 2.163783311843872,
      "val_kl": 0.04696278274059296,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 51.75693082809448,
      "ms_per_step": 34.876638024322425,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03932443633675575,
      "mem_rss_mb": 553.3,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 37,
      "train_kl": 0.012858368456363678,
      "train_loss": 0.017185013723268142,
      "train_aux": 2.1633260250091553,
      "val_kl": 0.04453466087579727,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 51.44249987602234,
      "ms_per_step": 34.66475732885603,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039395153522491455,
      "mem_rss_mb": 574.4,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 38,
      "train_kl": 0.012913418002426624,
      "train_loss": 0.017240112604084496,
      "train_aux": 2.1633477210998535,
      "val_kl": 0.047900378704071045,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 52.266560792922974,
      "ms_per_step": 35.22005444267047,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03946628421545029,
      "mem_rss_mb": 595.3,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 39,
      "train_kl": 0.012082207947969437,
      "train_loss": 0.016407504546974774,
      "train_aux": 2.162652015686035,
      "val_kl": 0.045788899064064026,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 53.011765003204346,
      "ms_per_step": 35.722213614019104,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03957033157348633,
      "mem_rss_mb": 584.6,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 40,
      "train_kl": 0.011995553970336914,
      "train_loss": 0.016320248611573843,
      "train_aux": 2.1623473167419434,
      "val_kl": 0.04410269856452942,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 53.02978873252869,
      "ms_per_step": 35.73435898418375,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03966008499264717,
      "mem_rss_mb": 589.0,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 41,
      "train_kl": 0.012353504076600075,
      "train_loss": 0.016679081286063362,
      "train_aux": 2.162785291671753,
      "val_kl": 0.04415571317076683,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 53.32743692398071,
      "ms_per_step": 35.93493054176598,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03979512304067612,
      "mem_rss_mb": 589.1,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 42,
      "train_kl": 0.011012068949639797,
      "train_loss": 0.015335120626562627,
      "train_aux": 2.1615257263183594,
      "val_kl": 0.04618094861507416,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 53.55415606498718,
      "ms_per_step": 36.08770624325282,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03973245620727539,
      "mem_rss_mb": 607.5,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 43,
      "train_kl": 0.0112947728484869,
      "train_loss": 0.015618031631437606,
      "train_aux": 2.1616363525390625,
      "val_kl": 0.04528191313147545,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 55.87101197242737,
      "ms_per_step": 37.648929900557526,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03973088413476944,
      "mem_rss_mb": 415.6,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 44,
      "train_kl": 0.010772216133773327,
      "train_loss": 0.015094654078073371,
      "train_aux": 2.161216974258423,
      "val_kl": 0.04378597065806389,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 69.83325982093811,
      "ms_per_step": 47.05745270952703,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03981062024831772,
      "mem_rss_mb": 477.8,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 45,
      "train_kl": 0.010849636048078537,
      "train_loss": 0.015172359815241232,
      "train_aux": 2.161362886428833,
      "val_kl": 0.04424057900905609,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 68.82928824424744,
      "ms_per_step": 46.38092199747132,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0398707240819931,
      "mem_rss_mb": 488.2,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 46,
      "train_kl": 0.010587124153971672,
      "train_loss": 0.01490926295240003,
      "train_aux": 2.1610684394836426,
      "val_kl": 0.04240670055150986,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 68.18801426887512,
      "ms_per_step": 45.94879667713957,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03990662842988968,
      "mem_rss_mb": 444.0,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    },
    {
      "epoch": 47,
      "train_kl": 0.01062704250216484,
      "train_loss": 0.014949559682743434,
      "train_aux": 2.161255359649658,
      "val_kl": 0.042769309133291245,
      "best_val_kl": 0.03753716126084328,
      "best_epoch": 17,
      "epoch_sec": 68.56767797470093,
      "ms_per_step": 46.204634753841596,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039872873574495316,
      "mem_rss_mb": 455.0,
      "mem_peak_rss_mb": 1136.3,
      "mem_mps_driver_mb": 172.5
    }
  ],
  "duration_seconds": 2149.8108100891113,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1136 MB; peak mps_driver_allocated 172 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 3.09,
      "used_gb": 5.7,
      "percent": 80.7
    },
    "epoch_sec_median": 40.081788778305054,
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
  "run_id": "az_opt7_entropy_0.002_9f_s42",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_entropy_0.002_9f_s42/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'entropy', 'lam': 0.002}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[entropy_l0.002] 9f seed 42: raw best val 0.03754@ep17; ema0.9999 val 0.03602@ep21 test 0.03557

