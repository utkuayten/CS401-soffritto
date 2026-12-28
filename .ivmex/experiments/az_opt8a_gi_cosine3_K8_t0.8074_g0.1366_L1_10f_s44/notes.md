# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44

- **created_at:** 2026-12-28T01:44:00+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 10f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2189.7364299297333 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1340 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.0, "used_gb": 4.98, "percent": 56.2}, "epoch_sec_median": 45.95384979248047, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10004 | 0.05450 | 42.21 | 28.44 | 171.3 | 936.6 |
| 2 | 0.05436 | 0.05647 | 43.53 | 29.34 | 171.3 | 956.5 |
| 3 | 0.04945 | 0.06378 | 45.23 | 30.48 | 171.3 | 775.4 |
| 4 | 0.04504 | 0.05356 | 43.8 | 29.51 | 171.3 | 742.2 |
| 5 | 0.04378 | 0.04505 | 43.75 | 29.48 | 171.3 | 738.4 |
| 6 | 0.04118 | 0.04400 | 44.33 | 29.87 | 171.3 | 732.2 |
| 7 | 0.04023 | 0.04326 | 44.52 | 30 | 171.3 | 728.7 |
| 8 | 0.03863 | 0.04287 | 44.55 | 30.02 | 171.3 | 697.1 |
| 9 | 0.03618 | 0.04393 | 44.7 | 30.12 | 171.3 | 687.3 |
| 10 | 0.03533 | 0.04220 | 45.08 | 30.37 | 171.3 | 711.9 |
| 11 | 0.03423 | 0.04361 | 45.59 | 30.72 | 171.3 | 735.6 |
| 12 | 0.03356 | 0.04063 | 45.95 | 30.96 | 171.3 | 751.6 |
| 13 | 0.03231 | 0.04275 | 45.83 | 30.89 | 171.3 | 745.1 |
| 14 | 0.03154 | 0.04902 | 46.31 | 31.21 | 171.3 | 745 |
| 15 | 0.03016 | 0.04629 | 46.17 | 31.11 | 171.3 | 750.5 |
| 16 | 0.02898 | 0.04015 | 46.73 | 31.49 | 171.3 | 747.8 |
| 17 | 0.02829 | 0.04126 | 47.02 | 31.69 | 171.3 | 760.9 |
| 18 | 0.02654 | 0.04062 | 47.13 | 31.76 | 171.3 | 767.5 |
| 19 | 0.02554 | 0.04735 | 47.9 | 32.28 | 171.3 | 744.6 |
| 20 | 0.02455 | 0.04645 | 48.04 | 32.37 | 171.3 | 671.1 |
| 21 | 0.02369 | 0.04167 | 48.5 | 32.68 | 171.3 | 679.7 |
| 22 | 0.02287 | 0.04464 | 48.8 | 32.89 | 171.3 | 702.4 |
| 23 | 0.02223 | 0.04388 | 48.94 | 32.98 | 171.3 | 711.5 |
| 24 | 0.02103 | 0.04568 | 49.01 | 33.02 | 171.3 | 733.6 |
| 25 | 0.01996 | 0.04902 | 49.27 | 33.2 | 171.3 | 741.9 |
| 26 | 0.01901 | 0.04423 | 49.89 | 33.62 | 171.3 | 721.3 |
| 27 | 0.01860 | 0.05369 | 49.28 | 33.21 | 171.3 | 703 |
| 28 | 0.01790 | 0.04939 | 50.27 | 33.87 | 171.3 | 723.2 |
| 29 | 0.01699 | 0.05241 | 50.72 | 34.18 | 171.3 | 758.4 |
| 30 | 0.01669 | 0.04771 | 51.68 | 34.83 | 171.3 | 748.5 |
| 31 | 0.01665 | 0.04772 | 51.66 | 34.81 | 171.3 | 709.2 |
| 32 | 0.01580 | 0.04628 | 47.3 | 31.87 | 171.3 | 698.2 |
| 33 | 0.01556 | 0.04797 | 45.69 | 30.79 | 171.3 | 700.1 |
| 34 | 0.01477 | 0.04939 | 45.54 | 30.69 | 171.3 | 682 |
| 35 | 0.01445 | 0.04918 | 45.94 | 30.95 | 171.3 | 643.6 |
| 36 | 0.01383 | 0.04302 | 45.13 | 30.41 | 171.3 | 636.2 |
| 37 | 0.01420 | 0.04642 | 45.42 | 30.61 | 171.3 | 643 |
| 38 | 0.01331 | 0.05470 | 45.5 | 30.66 | 171.3 | 647.1 |
| 39 | 0.01358 | 0.04239 | 46.3 | 31.2 | 171.3 | 612 |
| 40 | 0.01193 | 0.04994 | 46.16 | 31.11 | 171.3 | 600.8 |
| 41 | 0.01272 | 0.04645 | 45.95 | 30.97 | 171.3 | 599.8 |
| 42 | 0.01249 | 0.04802 | 46.56 | 31.37 | 171.3 | 580.2 |
| 43 | 0.01195 | 0.04732 | 45.88 | 30.92 | 171.3 | 588.5 |
| 44 | 0.01236 | 0.04473 | 40.9 | 27.56 | 171.3 | 610.9 |
| 45 | 0.01095 | 0.04385 | 41.02 | 27.64 | 171.3 | 635.3 |
| 46 | 0.01163 | 0.05001 | 41.94 | 28.26 | 171.3 | 657.6 |

## Metrics

```json
{
  "final": {
    "best_epoch": 16,
    "epochs_run": 46,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.040145497769117355,
        "best_epoch": 16,
        "val": {
          "KL": 0.040145502866997744,
          "MAE": 0.010160315132604791,
          "MSE": 0.00026632890836537926,
          "RMSE": 0.016319586648116405,
          "SpearmanR": 0.9391494661362119,
          "Wasserstein": 0.43592786947720635,
          "KSstat": 0.2854204069419509,
          "KL_batchmean_rows": 0.040145497769117355
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.040145502866997744,
              "MAE": 0.010160315132604791,
              "MSE": 0.00026632890836537926,
              "RMSE": 0.016319586648116405,
              "SpearmanR": 0.9391494661362119,
              "Wasserstein": 0.43592786947720635,
              "KSstat": 0.2854204069419509,
              "KL_batchmean_rows": 0.040145497769117355
            },
            "window_matched_kl": 0.0400085486471653
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03962685070229441,
          "MAE": 0.010072764175911438,
          "MSE": 0.00025693573204762116,
          "RMSE": 0.016029214954189776,
          "SpearmanR": 0.9311179482857587,
          "Wasserstein": 0.44153887141478654,
          "KSstat": 0.279038112522686,
          "KL_batchmean_rows": 0.03962685167789459
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03962685070229441,
              "MAE": 0.010072764175911438,
              "MSE": 0.00025693573204762116,
              "RMSE": 0.016029214954189776,
              "SpearmanR": 0.9311179482857587,
              "Wasserstein": 0.44153887141478654,
              "KSstat": 0.279038112522686,
              "KL_batchmean_rows": 0.03962685167789459
            },
            "window_matched_kl": 0.039688482880592346
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03733999282121658,
        "best_epoch": 21,
        "val": {
          "KL": 0.03733998983799127,
          "MAE": 0.00963193570730384,
          "MSE": 0.0002414742861298894,
          "RMSE": 0.015539442915686824,
          "SpearmanR": 0.9415389894425505,
          "Wasserstein": 0.4181140984999949,
          "KSstat": 0.2860001496110114,
          "KL_batchmean_rows": 0.03733999282121658
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03733998983799127,
              "MAE": 0.00963193570730384,
              "MSE": 0.0002414742861298894,
              "RMSE": 0.015539442915686824,
              "SpearmanR": 0.9415389894425505,
              "Wasserstein": 0.4181140984999949,
              "KSstat": 0.2860001496110114,
              "KL_batchmean_rows": 0.03733999282121658
            },
            "window_matched_kl": 0.037285227328538895
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03513223425086699,
          "MAE": 0.009264608050299309,
          "MSE": 0.00021926804319704292,
          "RMSE": 0.014807702157898872,
          "SpearmanR": 0.9342054353863695,
          "Wasserstein": 0.4127585210056039,
          "KSstat": 0.2803709165154265,
          "KL_batchmean_rows": 0.035132233053445816
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03513223425086699,
              "MAE": 0.009264608050299309,
              "MSE": 0.00021926804319704292,
              "RMSE": 0.014807702157898872,
              "SpearmanR": 0.9342054353863695,
              "Wasserstein": 0.4127585210056039,
              "KSstat": 0.2803709165154265,
              "KL_batchmean_rows": 0.035132233053445816
            },
            "window_matched_kl": 0.03498789668083191
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10004344582557678,
      "train_loss": 0.10004339817634329,
      "train_aux": NaN,
      "val_kl": 0.054498933255672455,
      "best_val_kl": 0.054498933255672455,
      "best_epoch": 1,
      "epoch_sec": 42.211764097213745,
      "ms_per_step": 28.444584971168293,
      "steps": 1484,
      "ema0.9999_val_kl": 0.060459915548563004,
      "mem_rss_mb": 936.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054359931498765945,
      "train_loss": 0.05436000028753483,
      "train_aux": NaN,
      "val_kl": 0.056472886353731155,
      "best_val_kl": 0.054498933255672455,
      "best_epoch": 1,
      "epoch_sec": 43.534790992736816,
      "ms_per_step": 29.336112528798395,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05711446329951286,
      "mem_rss_mb": 956.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.049446314573287964,
      "train_loss": 0.049446319035676436,
      "train_aux": NaN,
      "val_kl": 0.06378217041492462,
      "best_val_kl": 0.054498933255672455,
      "best_epoch": 1,
      "epoch_sec": 45.225506067276,
      "ms_per_step": 30.475408401129382,
      "steps": 1484,
      "ema0.9999_val_kl": 0.053981389850378036,
      "mem_rss_mb": 775.4,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04504140093922615,
      "train_loss": 0.04504137686979751,
      "train_aux": NaN,
      "val_kl": 0.0535615012049675,
      "best_val_kl": 0.0535615012049675,
      "best_epoch": 4,
      "epoch_sec": 43.79792094230652,
      "ms_per_step": 29.51342381557043,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05110538750886917,
      "mem_rss_mb": 742.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04378063976764679,
      "train_loss": 0.043780654085622,
      "train_aux": NaN,
      "val_kl": 0.04504639282822609,
      "best_val_kl": 0.04504639282822609,
      "best_epoch": 5,
      "epoch_sec": 43.75368332862854,
      "ms_per_step": 29.48361410284942,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04882397875189781,
      "mem_rss_mb": 738.4,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04118106886744499,
      "train_loss": 0.04118107820993851,
      "train_aux": NaN,
      "val_kl": 0.044001899659633636,
      "best_val_kl": 0.044001899659633636,
      "best_epoch": 6,
      "epoch_sec": 44.32610726356506,
      "ms_per_step": 29.86934451722713,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046773042529821396,
      "mem_rss_mb": 732.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.040234003216028214,
      "train_loss": 0.04023401356902901,
      "train_aux": NaN,
      "val_kl": 0.04326470196247101,
      "best_val_kl": 0.04326470196247101,
      "best_epoch": 7,
      "epoch_sec": 44.5175507068634,
      "ms_per_step": 29.99834953292682,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04528273642063141,
      "mem_rss_mb": 728.7,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03863142430782318,
      "train_loss": 0.03863141967462058,
      "train_aux": NaN,
      "val_kl": 0.04286745563149452,
      "best_val_kl": 0.04286745563149452,
      "best_epoch": 8,
      "epoch_sec": 44.55208230018616,
      "ms_per_step": 30.021618800664527,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04400424659252167,
      "mem_rss_mb": 697.1,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03618495538830757,
      "train_loss": 0.03618494491831458,
      "train_aux": NaN,
      "val_kl": 0.04393337666988373,
      "best_val_kl": 0.04286745563149452,
      "best_epoch": 8,
      "epoch_sec": 44.69603896141052,
      "ms_per_step": 30.118624637069086,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043030086904764175,
      "mem_rss_mb": 687.3,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03533289209008217,
      "train_loss": 0.035332885835476585,
      "train_aux": NaN,
      "val_kl": 0.042201343923807144,
      "best_val_kl": 0.042201343923807144,
      "best_epoch": 10,
      "epoch_sec": 45.07579183578491,
      "ms_per_step": 30.374522800394146,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0421639010310173,
      "mem_rss_mb": 711.9,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.0342278815805912,
      "train_loss": 0.03422786901594089,
      "train_aux": NaN,
      "val_kl": 0.043612003326416016,
      "best_val_kl": 0.042201343923807144,
      "best_epoch": 10,
      "epoch_sec": 45.587881088256836,
      "ms_per_step": 30.719596420658245,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041335329413414,
      "mem_rss_mb": 735.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03356054425239563,
      "train_loss": 0.03356054073852751,
      "train_aux": NaN,
      "val_kl": 0.04063306003808975,
      "best_val_kl": 0.04063306003808975,
      "best_epoch": 12,
      "epoch_sec": 45.95168209075928,
      "ms_per_step": 30.96474534417741,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040774524211883545,
      "mem_rss_mb": 751.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03231033310294151,
      "train_loss": 0.03231035814637161,
      "train_aux": NaN,
      "val_kl": 0.04274894669651985,
      "best_val_kl": 0.04063306003808975,
      "best_epoch": 12,
      "epoch_sec": 45.83498477935791,
      "ms_per_step": 30.886108341885386,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040094830095767975,
      "mem_rss_mb": 745.1,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.031544867902994156,
      "train_loss": 0.03154488579777109,
      "train_aux": NaN,
      "val_kl": 0.04902009293437004,
      "best_val_kl": 0.04063306003808975,
      "best_epoch": 12,
      "epoch_sec": 46.31056475639343,
      "ms_per_step": 31.206580024523877,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039463117718696594,
      "mem_rss_mb": 745.0,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.030156899243593216,
      "train_loss": 0.03015691317211379,
      "train_aux": NaN,
      "val_kl": 0.04629390686750412,
      "best_val_kl": 0.04063306003808975,
      "best_epoch": 12,
      "epoch_sec": 46.171714782714844,
      "ms_per_step": 31.113015352233724,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03888730704784393,
      "mem_rss_mb": 750.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028980569913983345,
      "train_loss": 0.02898058105019286,
      "train_aux": NaN,
      "val_kl": 0.040145497769117355,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 46.72999715805054,
      "ms_per_step": 31.489216413780685,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0384063795208931,
      "mem_rss_mb": 747.8,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.02828976698219776,
      "train_loss": 0.028289742099385413,
      "train_aux": NaN,
      "val_kl": 0.04125550016760826,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 47.02347922325134,
      "ms_per_step": 31.686980608659933,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03799941763281822,
      "mem_rss_mb": 760.9,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.026537509635090828,
      "train_loss": 0.026537507399754925,
      "train_aux": NaN,
      "val_kl": 0.04062458500266075,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 47.13019394874573,
      "ms_per_step": 31.758890801041595,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03773947432637215,
      "mem_rss_mb": 767.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02553991787135601,
      "train_loss": 0.025539907689228508,
      "train_aux": NaN,
      "val_kl": 0.04734909161925316,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 47.8986279964447,
      "ms_per_step": 32.276703501647376,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03753266856074333,
      "mem_rss_mb": 744.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024550283327698708,
      "train_loss": 0.024550279550499533,
      "train_aux": NaN,
      "val_kl": 0.04645407199859619,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 48.040109157562256,
      "ms_per_step": 32.37204121129532,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03740229085087776,
      "mem_rss_mb": 671.1,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023694846779108047,
      "train_loss": 0.02369484708413187,
      "train_aux": NaN,
      "val_kl": 0.04166921600699425,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 48.49737906455994,
      "ms_per_step": 32.680174571805885,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03733999282121658,
      "mem_rss_mb": 679.7,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.022869475185871124,
      "train_loss": 0.022869468794235574,
      "train_aux": NaN,
      "val_kl": 0.04463851451873779,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 48.80179572105408,
      "ms_per_step": 32.88530708965908,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03736960142850876,
      "mem_rss_mb": 702.4,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.022225262597203255,
      "train_loss": 0.022225254874219384,
      "train_aux": NaN,
      "val_kl": 0.043880388140678406,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 48.939003229141235,
      "ms_per_step": 32.97776497920569,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03742792084813118,
      "mem_rss_mb": 711.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02102748118340969,
      "train_loss": 0.021027489943683614,
      "train_aux": NaN,
      "val_kl": 0.04567594826221466,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 49.00846791267395,
      "ms_per_step": 33.02457406514417,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03749838098883629,
      "mem_rss_mb": 733.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019962504506111145,
      "train_loss": 0.019962499910094786,
      "train_aux": NaN,
      "val_kl": 0.049017906188964844,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 49.2719087600708,
      "ms_per_step": 33.20209485179973,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03768491372466087,
      "mem_rss_mb": 741.9,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.019011955708265305,
      "train_loss": 0.019011952428263243,
      "train_aux": NaN,
      "val_kl": 0.04423283785581589,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 49.88891100883484,
      "ms_per_step": 33.61786456120946,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03805660456418991,
      "mem_rss_mb": 721.3,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018601076677441597,
      "train_loss": 0.01860106883025706,
      "train_aux": NaN,
      "val_kl": 0.053687989711761475,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 49.280725955963135,
      "ms_per_step": 33.208036358465726,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03844071552157402,
      "mem_rss_mb": 703.0,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.01789942942559719,
      "train_loss": 0.017899431013058232,
      "train_aux": NaN,
      "val_kl": 0.049389880150556564,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 50.265942096710205,
      "ms_per_step": 33.871928636597175,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03874007612466812,
      "mem_rss_mb": 723.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016987554728984833,
      "train_loss": 0.016987558091741323,
      "train_aux": NaN,
      "val_kl": 0.05241295322775841,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 50.71618723869324,
      "ms_per_step": 34.1753283279604,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039008837193250656,
      "mem_rss_mb": 758.4,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016688527539372444,
      "train_loss": 0.01668852064610228,
      "train_aux": NaN,
      "val_kl": 0.04770774021744728,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 51.68199324607849,
      "ms_per_step": 34.8261410014006,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03937147930264473,
      "mem_rss_mb": 748.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.016649972647428513,
      "train_loss": 0.016649979192355002,
      "train_aux": NaN,
      "val_kl": 0.04771634563803673,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 51.65797305107117,
      "ms_per_step": 34.80995488616655,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0395558625459671,
      "mem_rss_mb": 709.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015803568065166473,
      "train_loss": 0.015803575928138646,
      "train_aux": NaN,
      "val_kl": 0.04627583548426628,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 47.30092000961304,
      "ms_per_step": 31.873935316450833,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03973245248198509,
      "mem_rss_mb": 698.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015562581829726696,
      "train_loss": 0.015562583380780525,
      "train_aux": NaN,
      "val_kl": 0.04797019436955452,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.690717935562134,
      "ms_per_step": 30.78889348757556,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03993421420454979,
      "mem_rss_mb": 700.1,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.01476514432579279,
      "train_loss": 0.01476512646738363,
      "train_aux": NaN,
      "val_kl": 0.049385204911231995,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.54438900947571,
      "ms_per_step": 30.6902890899432,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04009716957807541,
      "mem_rss_mb": 682.0,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.014454356394708157,
      "train_loss": 0.014454355227961466,
      "train_aux": NaN,
      "val_kl": 0.04917995259165764,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.9368109703064,
      "ms_per_step": 30.95472437352183,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04032200202345848,
      "mem_rss_mb": 643.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013831514865159988,
      "train_loss": 0.01383151559496094,
      "train_aux": NaN,
      "val_kl": 0.04301862791180611,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.1274790763855,
      "ms_per_step": 30.40935247734872,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04050827398896217,
      "mem_rss_mb": 636.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.014200541190803051,
      "train_loss": 0.01420055205813957,
      "train_aux": NaN,
      "val_kl": 0.04641816020011902,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.42204999923706,
      "ms_per_step": 30.607850403798558,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04061193764209747,
      "mem_rss_mb": 643.0,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013313356786966324,
      "train_loss": 0.013313360528783841,
      "train_aux": NaN,
      "val_kl": 0.054698243737220764,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.49908208847046,
      "ms_per_step": 30.65975881972403,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040676213800907135,
      "mem_rss_mb": 647.1,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013584653846919537,
      "train_loss": 0.013584651590421696,
      "train_aux": NaN,
      "val_kl": 0.04239257425069809,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 46.30201816558838,
      "ms_per_step": 31.20082086629945,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040943536907434464,
      "mem_rss_mb": 612.0,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011926617473363876,
      "train_loss": 0.011926601138624246,
      "train_aux": NaN,
      "val_kl": 0.04994304105639458,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 46.16014313697815,
      "ms_per_step": 31.105217747289856,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04110512137413025,
      "mem_rss_mb": 600.8,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012721416540443897,
      "train_loss": 0.01272141568886811,
      "train_aux": NaN,
      "val_kl": 0.04645101726055145,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.95384979248047,
      "ms_per_step": 30.96620605962296,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04111305996775627,
      "mem_rss_mb": 599.8,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012488928623497486,
      "train_loss": 0.012488940955997573,
      "train_aux": NaN,
      "val_kl": 0.04801533743739128,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 46.55773329734802,
      "ms_per_step": 31.373135645113223,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04107354208827019,
      "mem_rss_mb": 580.2,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011945384554564953,
      "train_loss": 0.011945377300526118,
      "train_aux": NaN,
      "val_kl": 0.04731786996126175,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 45.88014817237854,
      "ms_per_step": 30.916541895133786,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04112861678004265,
      "mem_rss_mb": 588.5,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.012362269684672356,
      "train_loss": 0.01236227148226377,
      "train_aux": NaN,
      "val_kl": 0.04472953453660011,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 40.89774012565613,
      "ms_per_step": 27.55912407389227,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041047923266887665,
      "mem_rss_mb": 610.9,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010945175774395466,
      "train_loss": 0.010945184834693629,
      "train_aux": NaN,
      "val_kl": 0.043849192559719086,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 41.023674964904785,
      "ms_per_step": 27.643985825407537,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040981702506542206,
      "mem_rss_mb": 635.3,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 46,
      "train_kl": 0.011629016138613224,
      "train_loss": 0.011629011091480713,
      "train_aux": NaN,
      "val_kl": 0.0500093437731266,
      "best_val_kl": 0.040145497769117355,
      "best_epoch": 16,
      "epoch_sec": 41.93608498573303,
      "ms_per_step": 28.258817375830883,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041045915335416794,
      "mem_rss_mb": 657.6,
      "mem_peak_rss_mb": 1339.5,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2189.7364299297333,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1340 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 7.0,
      "used_gb": 4.98,
      "percent": 56.2
    },
    "epoch_sec_median": 45.95384979248047,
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
      "variant": "none",
      "eps": 0.0,
      "lam": 0.0,
      "sinkhorn_tau": 0.1,
      "sinkhorn_iters": 40
    },
    "graph": {
      "mode": "input",
      "K": 8,
      "kernel": "cosine3",
      "tau": 0.8074,
      "gate": 0.1366,
      "layers": 2,
      "learn_gate": false,
      "topo_hic_col": "HiC"
    },
    "ema": {
      "decay": 0.9999,
      "warmup_epochs": 1.0
    },
    "topology_stats": {
      "topo_col": "HiC",
      "rows": 52770,
      "masked_bins": 1109
    }
  },
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2",
  "loss": {
    "variant": "none",
    "eps": 0.0,
    "lam": 0.0,
    "sinkhorn_tau": 0.1,
    "sinkhorn_iters": 40
  },
  "graph": {
    "mode": "input",
    "K": 8,
    "kernel": "cosine3",
    "tau": 0.8074,
    "gate": 0.1366,
    "layers": 2,
    "learn_gate": false,
    "topo_hic_col": "HiC"
  },
  "primary_arm": "raw",
  "val_only": false
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s44/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 10f seed 44: raw best val 0.04015@ep16; ema0.9999 val 0.03734@ep21 test 0.03513

