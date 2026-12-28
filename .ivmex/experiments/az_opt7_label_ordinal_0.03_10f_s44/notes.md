# Run az_opt7_label_ordinal_0.03_10f_s44

- **created_at:** 2026-12-28T00:20:38+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt7_label_ordinal_0.03_10f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "label_ordinal", "eps": 0.03, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "label_ordinal_e0.03", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_label_ordinal_0.03_10f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + label_ordinal {'variant': 'label_ordinal', 'eps': 0.03} on 10f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.", "tags": ["opt7", "label_ordinal"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt7_label_ordinal_0.03_10f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant label_ordinal --eps 0.03 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + label_ordinal {'"'"'variant'"'"': '"'"'label_ordinal'"'"', '"'"'eps'"'"': 0.03} on 10f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt7 label_ordinal`
- duration: 2287.640804052353 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 933 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.48, "used_gb": 4.83, "percent": 53.2}, "epoch_sec_median": 44.839828968048096, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10273 | 0.05359 | 40.85 | 27.52 | 171.3 | 833 |
| 2 | 0.05423 | 0.05487 | 42.71 | 28.78 | 171.3 | 859.4 |
| 3 | 0.04962 | 0.06441 | 42.82 | 28.86 | 171.3 | 886.2 |
| 4 | 0.04454 | 0.05099 | 43.33 | 29.2 | 171.3 | 909.3 |
| 5 | 0.04389 | 0.04469 | 44.02 | 29.66 | 171.3 | 927.2 |
| 6 | 0.04135 | 0.04275 | 45.28 | 30.51 | 171.3 | 929.3 |
| 7 | 0.03970 | 0.04126 | 44.63 | 30.08 | 171.3 | 915.9 |
| 8 | 0.03784 | 0.04206 | 44.09 | 29.71 | 171.3 | 931.2 |
| 9 | 0.03554 | 0.04332 | 44.19 | 29.78 | 171.3 | 914.4 |
| 10 | 0.03490 | 0.04261 | 44.74 | 30.15 | 171.3 | 916.8 |
| 11 | 0.03352 | 0.04379 | 45.12 | 30.4 | 171.3 | 906 |
| 12 | 0.03289 | 0.03971 | 45.93 | 30.95 | 171.3 | 893.8 |
| 13 | 0.03087 | 0.04312 | 38.76 | 26.12 | 171.3 | 802.2 |
| 14 | 0.03103 | 0.05005 | 42.15 | 28.4 | 171.3 | 826.1 |
| 15 | 0.03009 | 0.04718 | 44.14 | 29.74 | 171.3 | 714.9 |
| 16 | 0.02813 | 0.04115 | 44.7 | 30.12 | 171.3 | 665.4 |
| 17 | 0.02769 | 0.04499 | 44.84 | 30.22 | 171.3 | 582.9 |
| 18 | 0.02623 | 0.03982 | 44.35 | 29.89 | 171.3 | 535.8 |
| 19 | 0.02497 | 0.04578 | 44.49 | 29.98 | 171.3 | 518.5 |
| 20 | 0.02360 | 0.04121 | 44.93 | 30.28 | 171.3 | 524.7 |
| 21 | 0.02269 | 0.04410 | 45.04 | 30.35 | 171.3 | 527.3 |
| 22 | 0.02169 | 0.04357 | 45.05 | 30.36 | 171.3 | 534.8 |
| 23 | 0.02096 | 0.03913 | 44.98 | 30.31 | 171.3 | 538.5 |
| 24 | 0.02027 | 0.04713 | 45.35 | 30.56 | 171.3 | 552.5 |
| 25 | 0.01930 | 0.04303 | 45.42 | 30.61 | 171.3 | 524.9 |
| 26 | 0.01800 | 0.04397 | 46.36 | 31.24 | 171.3 | 514.6 |
| 27 | 0.01776 | 0.05341 | 46.65 | 31.44 | 171.3 | 501.8 |
| 28 | 0.01716 | 0.04813 | 47.27 | 31.85 | 171.3 | 510.1 |
| 29 | 0.01634 | 0.04735 | 47.85 | 32.25 | 171.3 | 515 |
| 30 | 0.01590 | 0.04744 | 48.11 | 32.42 | 171.3 | 509.7 |
| 31 | 0.01547 | 0.04888 | 48.02 | 32.36 | 171.3 | 518.2 |
| 32 | 0.01483 | 0.04742 | 48.14 | 32.44 | 171.3 | 492.3 |
| 33 | 0.01517 | 0.04408 | 48.36 | 32.58 | 171.3 | 516.2 |
| 34 | 0.01449 | 0.04574 | 48.02 | 32.36 | 171.3 | 538.2 |
| 35 | 0.01374 | 0.04675 | 47.45 | 31.97 | 171.3 | 551.3 |
| 36 | 0.01329 | 0.04783 | 48.13 | 32.43 | 171.3 | 555.2 |
| 37 | 0.01297 | 0.04474 | 48.37 | 32.59 | 171.3 | 471.3 |
| 38 | 0.01289 | 0.04931 | 48.32 | 32.56 | 171.3 | 482.9 |
| 39 | 0.01259 | 0.04416 | 49.17 | 33.13 | 171.3 | 495.8 |
| 40 | 0.01169 | 0.04454 | 49.44 | 33.31 | 171.3 | 495.3 |
| 41 | 0.01232 | 0.04408 | 50.14 | 33.79 | 171.3 | 480.8 |
| 42 | 0.01194 | 0.04547 | 46.1 | 31.06 | 171.3 | 483.9 |
| 43 | 0.01134 | 0.05328 | 37.96 | 25.58 | 171.3 | 519.6 |
| 44 | 0.01140 | 0.04343 | 30.76 | 20.73 | 171.3 | 587.7 |
| 45 | 0.01094 | 0.04331 | 29.46 | 19.85 | 171.3 | 613 |
| 46 | 0.01084 | 0.04674 | 27.34 | 18.43 | 171.3 | 637.9 |
| 47 | 0.01157 | 0.04382 | 26.8 | 18.06 | 171.3 | 668.8 |
| 48 | 0.00993 | 0.04600 | 26.77 | 18.04 | 171.3 | 692.9 |
| 49 | 0.01030 | 0.04725 | 27 | 18.2 | 171.3 | 716.7 |
| 50 | 0.01048 | 0.04526 | 27.24 | 18.35 | 171.3 | 740.9 |
| 51 | 0.00997 | 0.04259 | 27.37 | 18.45 | 171.3 | 764 |
| 52 | 0.00969 | 0.04583 | 27.67 | 18.64 | 171.3 | 786.5 |
| 53 | 0.00961 | 0.04550 | 27.71 | 18.67 | 171.3 | 809.4 |

## Metrics

```json
{
  "final": {
    "best_epoch": 23,
    "epochs_run": 53,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.03912835568189621,
        "best_epoch": 23,
        "val": {
          "KL": 0.039128356471488886,
          "MAE": 0.009944552062373092,
          "MSE": 0.00025409294056694625,
          "RMSE": 0.015940292988742277,
          "SpearmanR": 0.939130759773207,
          "Wasserstein": 0.4280251052061493,
          "KSstat": 0.2840552064631957,
          "KL_batchmean_rows": 0.03912835568189621
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.039128356471488886,
              "MAE": 0.009944552062373092,
              "MSE": 0.00025409294056694625,
              "RMSE": 0.015940292988742277,
              "SpearmanR": 0.939130759773207,
              "Wasserstein": 0.4280251052061493,
              "KSstat": 0.2840552064631957,
              "KL_batchmean_rows": 0.03912835568189621
            },
            "window_matched_kl": 0.038831062614917755
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04269527757410389,
          "MAE": 0.010236002139809533,
          "MSE": 0.0002745641557405156,
          "RMSE": 0.01656997754194361,
          "SpearmanR": 0.9277472534841184,
          "Wasserstein": 0.4552953873544951,
          "KSstat": 0.2776485934664247,
          "KL_batchmean_rows": 0.04269527643918991
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04269527757410389,
              "MAE": 0.010236002139809533,
              "MSE": 0.0002745641557405156,
              "RMSE": 0.01656997754194361,
              "SpearmanR": 0.9277472534841184,
              "Wasserstein": 0.4552953873544951,
              "KSstat": 0.2776485934664247,
              "KL_batchmean_rows": 0.04269527643918991
            },
            "window_matched_kl": 0.042635515332221985
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.037118613719940186,
        "best_epoch": 20,
        "val": {
          "KL": 0.03711861169799218,
          "MAE": 0.00967001839153589,
          "MSE": 0.00024051887882550445,
          "RMSE": 0.01550867108508993,
          "SpearmanR": 0.9412027937699569,
          "Wasserstein": 0.4167444999641377,
          "KSstat": 0.28719703770197486,
          "KL_batchmean_rows": 0.037118613719940186
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03711861169799218,
              "MAE": 0.00967001839153589,
              "MSE": 0.00024051887882550445,
              "RMSE": 0.01550867108508993,
              "SpearmanR": 0.9412027937699569,
              "Wasserstein": 0.4167444999641377,
              "KSstat": 0.28719703770197486,
              "KL_batchmean_rows": 0.037118613719940186
            },
            "window_matched_kl": 0.03705906122922897
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03499513481811067,
          "MAE": 0.00926521250541449,
          "MSE": 0.00021846667449239887,
          "RMSE": 0.014780618203999413,
          "SpearmanR": 0.9335164498899141,
          "Wasserstein": 0.4131712809887073,
          "KSstat": 0.27980376588021777,
          "KL_batchmean_rows": 0.03499513119459152
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03499513481811067,
              "MAE": 0.00926521250541449,
              "MSE": 0.00021846667449239887,
              "RMSE": 0.014780618203999413,
              "SpearmanR": 0.9335164498899141,
              "Wasserstein": 0.4131712809887073,
              "KSstat": 0.27980376588021777,
              "KL_batchmean_rows": 0.03499513119459152
            },
            "window_matched_kl": 0.034876830875873566
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10273497551679611,
      "train_loss": 0.10177520796108962,
      "train_aux": NaN,
      "val_kl": 0.05358510836958885,
      "best_val_kl": 0.05358510836958885,
      "best_epoch": 1,
      "epoch_sec": 40.84615087509155,
      "ms_per_step": 27.524360427959266,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06029285490512848,
      "mem_rss_mb": 833.0,
      "mem_peak_rss_mb": 833.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054230544716119766,
      "train_loss": 0.053522833533926506,
      "train_aux": NaN,
      "val_kl": 0.054865967482328415,
      "best_val_kl": 0.05358510836958885,
      "best_epoch": 1,
      "epoch_sec": 42.70779085159302,
      "ms_per_step": 28.778834805655674,
      "steps": 1484,
      "ema0.9999_val_kl": 0.056702300906181335,
      "mem_rss_mb": 859.4,
      "mem_peak_rss_mb": 859.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04962320625782013,
      "train_loss": 0.04895588097504804,
      "train_aux": NaN,
      "val_kl": 0.06441083550453186,
      "best_val_kl": 0.05358510836958885,
      "best_epoch": 1,
      "epoch_sec": 42.82373881340027,
      "ms_per_step": 28.856966855391015,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0535091906785965,
      "mem_rss_mb": 886.2,
      "mem_peak_rss_mb": 886.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04453764110803604,
      "train_loss": 0.04391053924907001,
      "train_aux": NaN,
      "val_kl": 0.05099271982908249,
      "best_val_kl": 0.05099271982908249,
      "best_epoch": 4,
      "epoch_sec": 43.32556700706482,
      "ms_per_step": 29.195126015542332,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05061810463666916,
      "mem_rss_mb": 909.3,
      "mem_peak_rss_mb": 909.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04389102756977081,
      "train_loss": 0.04327723267284057,
      "train_aux": NaN,
      "val_kl": 0.044691555202007294,
      "best_val_kl": 0.044691555202007294,
      "best_epoch": 5,
      "epoch_sec": 44.02218437194824,
      "ms_per_step": 29.66454472503251,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04815512150526047,
      "mem_rss_mb": 927.2,
      "mem_peak_rss_mb": 929.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.041353363543748856,
      "train_loss": 0.040758324576702955,
      "train_aux": NaN,
      "val_kl": 0.042753927409648895,
      "best_val_kl": 0.042753927409648895,
      "best_epoch": 6,
      "epoch_sec": 45.27572298049927,
      "ms_per_step": 30.509247291441554,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04619622975587845,
      "mem_rss_mb": 929.3,
      "mem_peak_rss_mb": 929.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.039700161665678024,
      "train_loss": 0.03912340102751676,
      "train_aux": NaN,
      "val_kl": 0.041259802877902985,
      "best_val_kl": 0.041259802877902985,
      "best_epoch": 7,
      "epoch_sec": 44.632447957992554,
      "ms_per_step": 30.075773556598755,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04475051164627075,
      "mem_rss_mb": 915.9,
      "mem_peak_rss_mb": 929.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03784453496336937,
      "train_loss": 0.03728751754399652,
      "train_aux": NaN,
      "val_kl": 0.042064640671014786,
      "best_val_kl": 0.041259802877902985,
      "best_epoch": 7,
      "epoch_sec": 44.08878993988037,
      "ms_per_step": 29.709427183207797,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04352394863963127,
      "mem_rss_mb": 931.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03553711995482445,
      "train_loss": 0.03499838027122998,
      "train_aux": NaN,
      "val_kl": 0.04331998527050018,
      "best_val_kl": 0.041259802877902985,
      "best_epoch": 7,
      "epoch_sec": 44.189008951187134,
      "ms_per_step": 29.776960209694835,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042520660907030106,
      "mem_rss_mb": 914.4,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.034897834062576294,
      "train_loss": 0.034367276376115585,
      "train_aux": NaN,
      "val_kl": 0.04261321201920509,
      "best_val_kl": 0.041259802877902985,
      "best_epoch": 7,
      "epoch_sec": 44.74086403846741,
      "ms_per_step": 30.14883021460068,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0416257306933403,
      "mem_rss_mb": 916.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03351932764053345,
      "train_loss": 0.033002024215344455,
      "train_aux": NaN,
      "val_kl": 0.043791063129901886,
      "best_val_kl": 0.041259802877902985,
      "best_epoch": 7,
      "epoch_sec": 45.11515736579895,
      "ms_per_step": 30.40104943786991,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04075754061341286,
      "mem_rss_mb": 906.0,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03288663551211357,
      "train_loss": 0.03237336367293123,
      "train_aux": NaN,
      "val_kl": 0.03971153125166893,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 45.93243193626404,
      "ms_per_step": 30.9517735419569,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040125973522663116,
      "mem_rss_mb": 893.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.030865652486681938,
      "train_loss": 0.0303743040607613,
      "train_aux": NaN,
      "val_kl": 0.04312093183398247,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 38.7566819190979,
      "ms_per_step": 26.116362479176484,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03947358950972557,
      "mem_rss_mb": 802.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.03102746233344078,
      "train_loss": 0.030535757389677082,
      "train_aux": NaN,
      "val_kl": 0.05005493760108948,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 42.14993977546692,
      "ms_per_step": 28.402924376999273,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038892947137355804,
      "mem_rss_mb": 826.1,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.03009207360446453,
      "train_loss": 0.029601180945036693,
      "train_aux": NaN,
      "val_kl": 0.047179125249385834,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.13976693153381,
      "ms_per_step": 29.74377825575055,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03842814639210701,
      "mem_rss_mb": 714.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028129087761044502,
      "train_loss": 0.027657860215629618,
      "train_aux": NaN,
      "val_kl": 0.04114818200469017,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.69655418395996,
      "ms_per_step": 30.118971822075444,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0380089171230793,
      "mem_rss_mb": 665.4,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.02768877148628235,
      "train_loss": 0.02721944362266556,
      "train_aux": NaN,
      "val_kl": 0.04499343782663345,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.839828968048096,
      "ms_per_step": 30.21551817253915,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037588056176900864,
      "mem_rss_mb": 582.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02622714824974537,
      "train_loss": 0.025772593382213167,
      "train_aux": NaN,
      "val_kl": 0.03982355073094368,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.35313820838928,
      "ms_per_step": 29.88755943961542,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03731886297464371,
      "mem_rss_mb": 535.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024967458099126816,
      "train_loss": 0.024525833447359244,
      "train_aux": NaN,
      "val_kl": 0.045782189816236496,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.48653793334961,
      "ms_per_step": 29.977451437567122,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03719913586974144,
      "mem_rss_mb": 518.5,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023599177598953247,
      "train_loss": 0.023167862834445246,
      "train_aux": NaN,
      "val_kl": 0.04120532423257828,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 44.92895293235779,
      "ms_per_step": 30.27557475226266,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037118613719940186,
      "mem_rss_mb": 524.7,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022692382335662842,
      "train_loss": 0.022271982323592746,
      "train_aux": NaN,
      "val_kl": 0.044104889035224915,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 45.0372588634491,
      "ms_per_step": 30.3485571856126,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03715191036462784,
      "mem_rss_mb": 527.3,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.02168651483952999,
      "train_loss": 0.021271370541160614,
      "train_aux": NaN,
      "val_kl": 0.04357331618666649,
      "best_val_kl": 0.03971153125166893,
      "best_epoch": 12,
      "epoch_sec": 45.047415018081665,
      "ms_per_step": 30.355400955580638,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0372159443795681,
      "mem_rss_mb": 534.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020955253392457962,
      "train_loss": 0.020547274981738306,
      "train_aux": NaN,
      "val_kl": 0.03912835568189621,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 44.97576189041138,
      "ms_per_step": 30.307117176827074,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03732263669371605,
      "mem_rss_mb": 538.5,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02027064561843872,
      "train_loss": 0.01986858126874659,
      "train_aux": NaN,
      "val_kl": 0.04712837561964989,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 45.3468222618103,
      "ms_per_step": 30.55715785836274,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037415020167827606,
      "mem_rss_mb": 552.5,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019302697852253914,
      "train_loss": 0.0189112892976634,
      "train_aux": NaN,
      "val_kl": 0.04302996024489403,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 45.42404890060425,
      "ms_per_step": 30.60919737237483,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03762436285614967,
      "mem_rss_mb": 524.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.01800042763352394,
      "train_loss": 0.017620358734032802,
      "train_aux": NaN,
      "val_kl": 0.04397253319621086,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 46.36300992965698,
      "ms_per_step": 31.241920437774247,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037894804030656815,
      "mem_rss_mb": 514.6,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017760762944817543,
      "train_loss": 0.017379812359669296,
      "train_aux": NaN,
      "val_kl": 0.05340908467769623,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 46.652888774871826,
      "ms_per_step": 31.437256586840853,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038190823048353195,
      "mem_rss_mb": 501.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.01716090552508831,
      "train_loss": 0.016788825161203967,
      "train_aux": NaN,
      "val_kl": 0.04812919348478317,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 47.267075061798096,
      "ms_per_step": 31.85112874784238,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03855975717306137,
      "mem_rss_mb": 510.1,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016340749338269234,
      "train_loss": 0.01597346826744629,
      "train_aux": NaN,
      "val_kl": 0.04735352843999863,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 47.853793144226074,
      "ms_per_step": 32.24649133707956,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038796503096818924,
      "mem_rss_mb": 515.0,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015897512435913086,
      "train_loss": 0.01553662804708252,
      "train_aux": NaN,
      "val_kl": 0.047444432973861694,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.10946011543274,
      "ms_per_step": 32.418773662690526,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03903549909591675,
      "mem_rss_mb": 509.7,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015469026751816273,
      "train_loss": 0.015111015363612592,
      "train_aux": NaN,
      "val_kl": 0.04888305068016052,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.02489614486694,
      "ms_per_step": 32.36178985503163,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039316751062870026,
      "mem_rss_mb": 518.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014828873798251152,
      "train_loss": 0.014479200670337141,
      "train_aux": NaN,
      "val_kl": 0.047423139214515686,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.13519906997681,
      "ms_per_step": 32.436117971682485,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03941415995359421,
      "mem_rss_mb": 492.3,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015170781873166561,
      "train_loss": 0.014818065466970173,
      "train_aux": NaN,
      "val_kl": 0.04408395662903786,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.355040073394775,
      "ms_per_step": 32.58425880956521,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03959248214960098,
      "mem_rss_mb": 516.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014488451182842255,
      "train_loss": 0.014145069038454793,
      "train_aux": NaN,
      "val_kl": 0.045740094035863876,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.019325971603394,
      "ms_per_step": 32.358036369004985,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039808474481105804,
      "mem_rss_mb": 538.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013744191266596317,
      "train_loss": 0.013403465718521697,
      "train_aux": NaN,
      "val_kl": 0.04675135016441345,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 47.447571992874146,
      "ms_per_step": 31.972757407597133,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039993081241846085,
      "mem_rss_mb": 551.3,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013288564048707485,
      "train_loss": 0.012952489772532107,
      "train_aux": NaN,
      "val_kl": 0.047832321375608444,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.12583899497986,
      "ms_per_step": 32.42981064351743,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04015973582863808,
      "mem_rss_mb": 555.2,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.01296521071344614,
      "train_loss": 0.012636783276192514,
      "train_aux": NaN,
      "val_kl": 0.04473545402288437,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.37093997001648,
      "ms_per_step": 32.59497302561758,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0403054915368557,
      "mem_rss_mb": 471.3,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.01289101131260395,
      "train_loss": 0.012564762051806833,
      "train_aux": NaN,
      "val_kl": 0.04930859059095383,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 48.32337999343872,
      "ms_per_step": 32.56292452388054,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04059175029397011,
      "mem_rss_mb": 482.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.01259221788495779,
      "train_loss": 0.01226501239565927,
      "train_aux": NaN,
      "val_kl": 0.04416352137923241,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 49.166566133499146,
      "ms_per_step": 33.13110925437948,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040758293122053146,
      "mem_rss_mb": 495.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011689701117575169,
      "train_loss": 0.011374619455761075,
      "train_aux": NaN,
      "val_kl": 0.04454352334141731,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 49.43629193305969,
      "ms_per_step": 33.31286518400249,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040812257677316666,
      "mem_rss_mb": 495.3,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012321680784225464,
      "train_loss": 0.012002286715017652,
      "train_aux": NaN,
      "val_kl": 0.04408108443021774,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 50.14241099357605,
      "ms_per_step": 33.78868665335313,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04095683619379997,
      "mem_rss_mb": 480.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011941857635974884,
      "train_loss": 0.01162656589347023,
      "train_aux": NaN,
      "val_kl": 0.04546995460987091,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 46.09677481651306,
      "ms_per_step": 31.062516722717696,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041133105754852295,
      "mem_rss_mb": 483.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011335542425513268,
      "train_loss": 0.011025701764536577,
      "train_aux": NaN,
      "val_kl": 0.05328402295708656,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 37.96347117424011,
      "ms_per_step": 25.58185389099738,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04128892347216606,
      "mem_rss_mb": 519.6,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011399214155972004,
      "train_loss": 0.011088282131493665,
      "train_aux": NaN,
      "val_kl": 0.04342680424451828,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 30.760461807250977,
      "ms_per_step": 20.72807399410443,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041443757712841034,
      "mem_rss_mb": 587.7,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010941528715193272,
      "train_loss": 0.010635070674706183,
      "train_aux": NaN,
      "val_kl": 0.043310049921274185,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 29.463883876800537,
      "ms_per_step": 19.85436918921869,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041292089968919754,
      "mem_rss_mb": 613.0,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010840903967618942,
      "train_loss": 0.010537730870102763,
      "train_aux": NaN,
      "val_kl": 0.04674309492111206,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.344407081604004,
      "ms_per_step": 18.426150324531,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04122908040881157,
      "mem_rss_mb": 637.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 47,
      "train_kl": 0.011569304391741753,
      "train_loss": 0.011257301881366378,
      "train_aux": NaN,
      "val_kl": 0.04381806403398514,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 26.801712036132812,
      "ms_per_step": 18.060452854536937,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04109770804643631,
      "mem_rss_mb": 668.8,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 48,
      "train_kl": 0.009931720793247223,
      "train_loss": 0.009637728669352438,
      "train_aux": NaN,
      "val_kl": 0.04599850997328758,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 26.766920804977417,
      "ms_per_step": 18.03700862869098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04111398011445999,
      "mem_rss_mb": 692.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 49,
      "train_kl": 0.01029924675822258,
      "train_loss": 0.01000356705371218,
      "train_aux": NaN,
      "val_kl": 0.047251950949430466,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.004804849624634,
      "ms_per_step": 18.197307850151372,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04117675498127937,
      "mem_rss_mb": 716.7,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 50,
      "train_kl": 0.010475507006049156,
      "train_loss": 0.010178509206587957,
      "train_aux": NaN,
      "val_kl": 0.04525769501924515,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.238582134246826,
      "ms_per_step": 18.35483971310433,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04124027118086815,
      "mem_rss_mb": 740.9,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 51,
      "train_kl": 0.00997388269752264,
      "train_loss": 0.009682189985417642,
      "train_aux": NaN,
      "val_kl": 0.04258837178349495,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.37328004837036,
      "ms_per_step": 18.44560650159728,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04114966094493866,
      "mem_rss_mb": 764.0,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 52,
      "train_kl": 0.009694783948361874,
      "train_loss": 0.009402442529120609,
      "train_aux": NaN,
      "val_kl": 0.04582760110497475,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.66648817062378,
      "ms_per_step": 18.643186098803085,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04114137589931488,
      "mem_rss_mb": 786.5,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 53,
      "train_kl": 0.009612302295863628,
      "train_loss": 0.009323319590125376,
      "train_aux": NaN,
      "val_kl": 0.04549582675099373,
      "best_val_kl": 0.03912835568189621,
      "best_epoch": 23,
      "epoch_sec": 27.705232858657837,
      "ms_per_step": 18.669294379149484,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041115984320640564,
      "mem_rss_mb": 809.4,
      "mem_peak_rss_mb": 933.0,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2287.640804052353,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 933 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 7.48,
      "used_gb": 4.83,
      "percent": 53.2
    },
    "epoch_sec_median": 44.839828968048096,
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
  "run_id": "az_opt7_label_ordinal_0.03_10f_s44",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_label_ordinal_0.03_10f_s44/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only): Option 7 HPO: best 10f trial (0.03808 vs 0.03936); not better on 9f (HPO 0.03905 vs 0.03821) -> tested on 10f only to check replication. Final honest run 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[label_ordinal_e0.03] 10f seed 44: raw best val 0.03913@ep23; ema0.9999 val 0.03712@ep20 test 0.03500

