# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43

- **created_at:** 2026-12-28T01:43:26+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 9f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2155.6003000736237 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1275 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 4.3, "used_gb": 6.43, "percent": 73.1}, "epoch_sec_median": 45.931411266326904, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09569 | 0.05847 | 42.33 | 28.53 | 171.3 | 897.8 |
| 2 | 0.05491 | 0.05931 | 43.31 | 29.19 | 171.3 | 875.2 |
| 3 | 0.04862 | 0.05033 | 45.45 | 30.62 | 171.3 | 722.5 |
| 4 | 0.04469 | 0.04642 | 43.7 | 29.45 | 171.3 | 735.5 |
| 5 | 0.04283 | 0.04790 | 44.03 | 29.67 | 171.3 | 722.9 |
| 6 | 0.04056 | 0.04621 | 44.05 | 29.68 | 171.3 | 736.6 |
| 7 | 0.03909 | 0.04438 | 44.12 | 29.73 | 171.3 | 735.1 |
| 8 | 0.03796 | 0.04589 | 44.63 | 30.07 | 171.3 | 726.4 |
| 9 | 0.03625 | 0.05458 | 44.79 | 30.18 | 171.3 | 698.7 |
| 10 | 0.03541 | 0.05938 | 45.16 | 30.43 | 171.3 | 720.9 |
| 11 | 0.03467 | 0.04449 | 45.47 | 30.64 | 171.3 | 738.1 |
| 12 | 0.03326 | 0.05461 | 45.77 | 30.84 | 171.3 | 757.8 |
| 13 | 0.03255 | 0.04648 | 45.88 | 30.91 | 171.3 | 757 |
| 14 | 0.03105 | 0.04598 | 45.92 | 30.94 | 171.3 | 753.2 |
| 15 | 0.03016 | 0.04106 | 46.44 | 31.3 | 171.3 | 767.5 |
| 16 | 0.02889 | 0.05478 | 46.45 | 31.3 | 171.3 | 751.5 |
| 17 | 0.02838 | 0.04618 | 46.88 | 31.59 | 171.3 | 762.6 |
| 18 | 0.02820 | 0.04408 | 47.24 | 31.83 | 171.3 | 771 |
| 19 | 0.02590 | 0.05005 | 47.66 | 32.12 | 171.3 | 744.9 |
| 20 | 0.02512 | 0.04512 | 48.05 | 32.38 | 171.3 | 693.5 |
| 21 | 0.02500 | 0.04554 | 48.63 | 32.77 | 171.3 | 673.3 |
| 22 | 0.02296 | 0.04644 | 48.64 | 32.78 | 171.3 | 699.5 |
| 23 | 0.02214 | 0.04414 | 48.88 | 32.94 | 171.3 | 711.5 |
| 24 | 0.02120 | 0.04541 | 49.08 | 33.07 | 171.3 | 730.6 |
| 25 | 0.02050 | 0.04807 | 49.49 | 33.35 | 171.3 | 748.3 |
| 26 | 0.01975 | 0.04871 | 49.75 | 33.53 | 171.3 | 751.1 |
| 27 | 0.01945 | 0.04953 | 49.84 | 33.58 | 171.3 | 712.5 |
| 28 | 0.01832 | 0.05212 | 50.2 | 33.83 | 171.3 | 720.4 |
| 29 | 0.01791 | 0.04783 | 50.93 | 34.32 | 171.3 | 733.1 |
| 30 | 0.01708 | 0.04559 | 52 | 35.04 | 171.3 | 724.3 |
| 31 | 0.01581 | 0.05320 | 51.69 | 34.83 | 171.3 | 722.8 |
| 32 | 0.01655 | 0.04729 | 47.48 | 31.99 | 171.3 | 689.3 |
| 33 | 0.01562 | 0.04710 | 44.98 | 30.31 | 171.3 | 682.9 |
| 34 | 0.01500 | 0.04935 | 45.59 | 30.72 | 171.3 | 680.5 |
| 35 | 0.01478 | 0.05044 | 45.93 | 30.95 | 171.3 | 664.2 |
| 36 | 0.01422 | 0.04814 | 45.33 | 30.54 | 171.3 | 653.7 |
| 37 | 0.01403 | 0.05020 | 45.6 | 30.72 | 171.3 | 628.9 |
| 38 | 0.01376 | 0.04884 | 45.56 | 30.7 | 171.3 | 635.3 |
| 39 | 0.01358 | 0.04426 | 45.93 | 30.95 | 171.3 | 636.6 |
| 40 | 0.01263 | 0.04508 | 46.15 | 31.1 | 171.3 | 610.5 |
| 41 | 0.01266 | 0.04870 | 46.45 | 31.3 | 171.3 | 587.8 |
| 42 | 0.01252 | 0.04963 | 46.29 | 31.19 | 171.3 | 576.5 |
| 43 | 0.01193 | 0.05150 | 46.22 | 31.14 | 171.3 | 585.6 |
| 44 | 0.01188 | 0.04851 | 40.98 | 27.62 | 171.3 | 608.6 |
| 45 | 0.01207 | 0.05341 | 40.92 | 27.57 | 171.3 | 633.4 |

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
        "best_val_kl": 0.041055478155612946,
        "best_epoch": 15,
        "val": {
          "KL": 0.04105548258791953,
          "MAE": 0.010195366364530735,
          "MSE": 0.00026788373924972286,
          "RMSE": 0.01636715428074541,
          "SpearmanR": 0.9378086658869612,
          "Wasserstein": 0.44366872233285864,
          "KSstat": 0.2860936564931179,
          "KL_batchmean_rows": 0.041055478155612946
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04105548258791953,
              "MAE": 0.010195366364530735,
              "MSE": 0.00026788373924972286,
              "RMSE": 0.01636715428074541,
              "SpearmanR": 0.9378086658869612,
              "Wasserstein": 0.44366872233285864,
              "KSstat": 0.2860936564931179,
              "KL_batchmean_rows": 0.041055478155612946
            },
            "window_matched_kl": 0.041072066873311996
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03963491960268692,
          "MAE": 0.009795011515609187,
          "MSE": 0.0002536198616894062,
          "RMSE": 0.015925446985545058,
          "SpearmanR": 0.9295898066187019,
          "Wasserstein": 0.4342576985979313,
          "KSstat": 0.2787828947368421,
          "KL_batchmean_rows": 0.03963492065668106
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03963491960268692,
              "MAE": 0.009795011515609187,
              "MSE": 0.0002536198616894062,
              "RMSE": 0.015925446985545058,
              "SpearmanR": 0.9295898066187019,
              "Wasserstein": 0.4342576985979313,
              "KSstat": 0.2787828947368421,
              "KL_batchmean_rows": 0.03963492065668106
            },
            "window_matched_kl": 0.03967443108558655
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.0383358858525753,
        "best_epoch": 22,
        "val": {
          "KL": 0.038335888665590664,
          "MAE": 0.009846390134422648,
          "MSE": 0.00025004434888703324,
          "RMSE": 0.01581279067359817,
          "SpearmanR": 0.9398701711380073,
          "Wasserstein": 0.42684109753519694,
          "KSstat": 0.28798249551166966,
          "KL_batchmean_rows": 0.0383358858525753
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.038335888665590664,
              "MAE": 0.009846390134422648,
              "MSE": 0.00025004434888703324,
              "RMSE": 0.01581279067359817,
              "SpearmanR": 0.9398701711380073,
              "Wasserstein": 0.42684109753519694,
              "KSstat": 0.28798249551166966,
              "KL_batchmean_rows": 0.0383358858525753
            },
            "window_matched_kl": 0.038296617567539215
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03616526630362079,
          "MAE": 0.009417705990696607,
          "MSE": 0.00022582482597970023,
          "RMSE": 0.015027469047703948,
          "SpearmanR": 0.9320093320304903,
          "Wasserstein": 0.41948447956178325,
          "KSstat": 0.2797754083484574,
          "KL_batchmean_rows": 0.0361652635037899
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03616526630362079,
              "MAE": 0.009417705990696607,
              "MSE": 0.00022582482597970023,
              "RMSE": 0.015027469047703948,
              "SpearmanR": 0.9320093320304903,
              "Wasserstein": 0.41948447956178325,
              "KSstat": 0.2797754083484574,
              "KL_batchmean_rows": 0.0361652635037899
            },
            "window_matched_kl": 0.03609221428632736
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09569490700960159,
      "train_loss": 0.0956948697536811,
      "train_aux": NaN,
      "val_kl": 0.05847499519586563,
      "best_val_kl": 0.05847499519586563,
      "best_epoch": 1,
      "epoch_sec": 42.33352518081665,
      "ms_per_step": 28.526634218879146,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05455780401825905,
      "mem_rss_mb": 897.8,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05491373687982559,
      "train_loss": 0.05491372307525916,
      "train_aux": NaN,
      "val_kl": 0.059308093041181564,
      "best_val_kl": 0.05847499519586563,
      "best_epoch": 1,
      "epoch_sec": 43.313682079315186,
      "ms_per_step": 29.187117304120743,
      "steps": 1484,
      "ema0.9999_val_kl": 0.052322082221508026,
      "mem_rss_mb": 875.2,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04862368479371071,
      "train_loss": 0.04862367723517069,
      "train_aux": NaN,
      "val_kl": 0.05033492669463158,
      "best_val_kl": 0.05033492669463158,
      "best_epoch": 3,
      "epoch_sec": 45.44572377204895,
      "ms_per_step": 30.62380308089552,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0503101721405983,
      "mem_rss_mb": 722.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04469339922070503,
      "train_loss": 0.044693408241943344,
      "train_aux": NaN,
      "val_kl": 0.04641839489340782,
      "best_val_kl": 0.04641839489340782,
      "best_epoch": 4,
      "epoch_sec": 43.69801592826843,
      "ms_per_step": 29.446102377539376,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04868884012103081,
      "mem_rss_mb": 735.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.042828429490327835,
      "train_loss": 0.04282840538232254,
      "train_aux": NaN,
      "val_kl": 0.04789537936449051,
      "best_val_kl": 0.04641839489340782,
      "best_epoch": 4,
      "epoch_sec": 44.033233880996704,
      "ms_per_step": 29.671990485846834,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04748678579926491,
      "mem_rss_mb": 722.9,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04056470841169357,
      "train_loss": 0.040564712978866185,
      "train_aux": NaN,
      "val_kl": 0.04621189087629318,
      "best_val_kl": 0.04621189087629318,
      "best_epoch": 6,
      "epoch_sec": 44.04837989807129,
      "ms_per_step": 29.682196696813538,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04652447625994682,
      "mem_rss_mb": 736.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.039086781442165375,
      "train_loss": 0.03908676730032929,
      "train_aux": NaN,
      "val_kl": 0.04438189044594765,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 44.1151602268219,
      "ms_per_step": 29.727196918343598,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0456869937479496,
      "mem_rss_mb": 735.1,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03796309977769852,
      "train_loss": 0.0379630886985651,
      "train_aux": NaN,
      "val_kl": 0.045894555747509,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 44.629719972610474,
      "ms_per_step": 30.07393529151649,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04484393820166588,
      "mem_rss_mb": 726.4,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03625422716140747,
      "train_loss": 0.03625422963175332,
      "train_aux": NaN,
      "val_kl": 0.0545814223587513,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 44.79393005371094,
      "ms_per_step": 30.184588984980415,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04411405697464943,
      "mem_rss_mb": 698.7,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03540685400366783,
      "train_loss": 0.03540685930032584,
      "train_aux": NaN,
      "val_kl": 0.059377629309892654,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 45.160869121551514,
      "ms_per_step": 30.43185250778404,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0434599332511425,
      "mem_rss_mb": 720.9,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.034672193229198456,
      "train_loss": 0.03467218755213831,
      "train_aux": NaN,
      "val_kl": 0.04449033737182617,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 45.47261309623718,
      "ms_per_step": 30.6419225715884,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0428277924656868,
      "mem_rss_mb": 738.1,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.033258840441703796,
      "train_loss": 0.033258834429484276,
      "train_aux": NaN,
      "val_kl": 0.05461197346448898,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 45.769444942474365,
      "ms_per_step": 30.841944031316956,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042156051844358444,
      "mem_rss_mb": 757.8,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03254516422748566,
      "train_loss": 0.03254514333572049,
      "train_aux": NaN,
      "val_kl": 0.046479057520627975,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 45.87702417373657,
      "ms_per_step": 30.914436774755103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04156896471977234,
      "mem_rss_mb": 757.0,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.031052332371473312,
      "train_loss": 0.03105233042822346,
      "train_aux": NaN,
      "val_kl": 0.04598485678434372,
      "best_val_kl": 0.04438189044594765,
      "best_epoch": 7,
      "epoch_sec": 45.91867184638977,
      "ms_per_step": 30.94250124419796,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040984027087688446,
      "mem_rss_mb": 753.2,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.03015695884823799,
      "train_loss": 0.030157004083688956,
      "train_aux": NaN,
      "val_kl": 0.041055478155612946,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.44446921348572,
      "ms_per_step": 31.296812138467466,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04039178788661957,
      "mem_rss_mb": 767.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02888623997569084,
      "train_loss": 0.028886259241319694,
      "train_aux": NaN,
      "val_kl": 0.05478082597255707,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.448004961013794,
      "ms_per_step": 31.29919471766428,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03988269343972206,
      "mem_rss_mb": 751.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.028382621705532074,
      "train_loss": 0.028382624911201096,
      "train_aux": NaN,
      "val_kl": 0.04617638140916824,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.88121199607849,
      "ms_per_step": 31.591113204904644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03944588825106621,
      "mem_rss_mb": 762.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02819754369556904,
      "train_loss": 0.028197531271617025,
      "train_aux": NaN,
      "val_kl": 0.0440816730260849,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 47.23945379257202,
      "ms_per_step": 31.832516032730474,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03908075392246246,
      "mem_rss_mb": 771.0,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.025903575122356415,
      "train_loss": 0.025903594210347252,
      "train_aux": NaN,
      "val_kl": 0.05004917085170746,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 47.66102600097656,
      "ms_per_step": 32.116594340280706,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03870436176657677,
      "mem_rss_mb": 744.9,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.025119656696915627,
      "train_loss": 0.025119674443302587,
      "train_aux": NaN,
      "val_kl": 0.045121412724256516,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 48.049519062042236,
      "ms_per_step": 32.37838211727914,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03850867226719856,
      "mem_rss_mb": 693.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.025001026690006256,
      "train_loss": 0.025001041965909312,
      "train_aux": NaN,
      "val_kl": 0.04553777724504471,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 48.63126826286316,
      "ms_per_step": 32.770396403546606,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038355037569999695,
      "mem_rss_mb": 673.3,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.022955264896154404,
      "train_loss": 0.022955252827024816,
      "train_aux": NaN,
      "val_kl": 0.04644457623362541,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 48.64169478416443,
      "ms_per_step": 32.777422361296786,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0383358858525753,
      "mem_rss_mb": 699.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.022140083834528923,
      "train_loss": 0.022140099731425455,
      "train_aux": NaN,
      "val_kl": 0.04414436221122742,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 48.878780126571655,
      "ms_per_step": 32.93718337370058,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03841172158718109,
      "mem_rss_mb": 711.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.021204382181167603,
      "train_loss": 0.021204387180651235,
      "train_aux": NaN,
      "val_kl": 0.04540601372718811,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 49.0807728767395,
      "ms_per_step": 33.07329708675169,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03849592059850693,
      "mem_rss_mb": 730.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.020500367507338524,
      "train_loss": 0.020500358525406593,
      "train_aux": NaN,
      "val_kl": 0.04806535318493843,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 49.48697900772095,
      "ms_per_step": 33.347020894690665,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038794051855802536,
      "mem_rss_mb": 748.3,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.01975385844707489,
      "train_loss": 0.019753866580359783,
      "train_aux": NaN,
      "val_kl": 0.04871261119842529,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 49.75394105911255,
      "ms_per_step": 33.52691446031843,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03914721682667732,
      "mem_rss_mb": 751.1,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.019445504993200302,
      "train_loss": 0.01944552446027189,
      "train_aux": NaN,
      "val_kl": 0.049534913152456284,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 49.837867975234985,
      "ms_per_step": 33.583468986007404,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03951007127761841,
      "mem_rss_mb": 712.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.01831779070198536,
      "train_loss": 0.018317784547726423,
      "train_aux": NaN,
      "val_kl": 0.05212078243494034,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 50.20091128349304,
      "ms_per_step": 33.82810733389019,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03993896767497063,
      "mem_rss_mb": 720.4,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.017907794564962387,
      "train_loss": 0.01790776868741067,
      "train_aux": NaN,
      "val_kl": 0.047829754650592804,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 50.929304122924805,
      "ms_per_step": 34.318938088224265,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04027514159679413,
      "mem_rss_mb": 733.1,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.0170762799680233,
      "train_loss": 0.017076303589412454,
      "train_aux": NaN,
      "val_kl": 0.04559241235256195,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 52.00232195854187,
      "ms_per_step": 35.04199592893657,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04047222435474396,
      "mem_rss_mb": 724.3,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015810485929250717,
      "train_loss": 0.015810498292418852,
      "train_aux": NaN,
      "val_kl": 0.05320291221141815,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 51.69179701805115,
      "ms_per_step": 34.83274731674606,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04072585329413414,
      "mem_rss_mb": 722.8,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.016545085236430168,
      "train_loss": 0.01654507966264541,
      "train_aux": NaN,
      "val_kl": 0.047286178916692734,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 47.47851085662842,
      "ms_per_step": 31.99360569853667,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04101799428462982,
      "mem_rss_mb": 689.3,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015622686594724655,
      "train_loss": 0.015622668126494656,
      "train_aux": NaN,
      "val_kl": 0.047100577503442764,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 44.98023700714111,
      "ms_per_step": 30.310132754138216,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04127000644803047,
      "mem_rss_mb": 682.9,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014998541213572025,
      "train_loss": 0.01499854287237819,
      "train_aux": NaN,
      "val_kl": 0.049351662397384644,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.58763003349304,
      "ms_per_step": 30.71942724628911,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041374266147613525,
      "mem_rss_mb": 680.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.01478144247084856,
      "train_loss": 0.014781449782407243,
      "train_aux": NaN,
      "val_kl": 0.050444185733795166,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.931411266326904,
      "ms_per_step": 30.951085758980394,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04155350103974342,
      "mem_rss_mb": 664.2,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.014215563423931599,
      "train_loss": 0.01421555885343579,
      "train_aux": NaN,
      "val_kl": 0.048144105821847916,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.327353954315186,
      "ms_per_step": 30.544039052773037,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04174211248755455,
      "mem_rss_mb": 653.7,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.014026554301381111,
      "train_loss": 0.014026544934392598,
      "train_aux": NaN,
      "val_kl": 0.050196923315525055,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.5950140953064,
      "ms_per_step": 30.72440302918221,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04184100404381752,
      "mem_rss_mb": 628.9,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013758894056081772,
      "train_loss": 0.013758891817373371,
      "train_aux": NaN,
      "val_kl": 0.048838261514902115,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.557868003845215,
      "ms_per_step": 30.6993719702461,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0420076958835125,
      "mem_rss_mb": 635.3,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013582384213805199,
      "train_loss": 0.013582390682436288,
      "train_aux": NaN,
      "val_kl": 0.04425674304366112,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 45.92540717124939,
      "ms_per_step": 30.94703987280956,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04200287535786629,
      "mem_rss_mb": 636.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012631377205252647,
      "train_loss": 0.012631370825450428,
      "train_aux": NaN,
      "val_kl": 0.045083969831466675,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.14658880233765,
      "ms_per_step": 31.096084098610273,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042138274759054184,
      "mem_rss_mb": 610.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012659779749810696,
      "train_loss": 0.01265977352717483,
      "train_aux": NaN,
      "val_kl": 0.04870317876338959,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.44557213783264,
      "ms_per_step": 31.297555348943828,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0422452874481678,
      "mem_rss_mb": 587.8,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012516405433416367,
      "train_loss": 0.01251640783959598,
      "train_aux": NaN,
      "val_kl": 0.049626320600509644,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.28872561454773,
      "ms_per_step": 31.19186362166289,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04236331582069397,
      "mem_rss_mb": 576.5,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011928622610867023,
      "train_loss": 0.011928624047236155,
      "train_aux": NaN,
      "val_kl": 0.05149940773844719,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 46.21720290184021,
      "ms_per_step": 31.143667723612,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04264574870467186,
      "mem_rss_mb": 585.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011877762153744698,
      "train_loss": 0.011877769771619008,
      "train_aux": NaN,
      "val_kl": 0.04850548878312111,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 40.981513023376465,
      "ms_per_step": 27.615574813596,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04282756894826889,
      "mem_rss_mb": 608.6,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.012069610878825188,
      "train_loss": 0.012069607373605257,
      "train_aux": NaN,
      "val_kl": 0.05340641736984253,
      "best_val_kl": 0.041055478155612946,
      "best_epoch": 15,
      "epoch_sec": 40.92057681083679,
      "ms_per_step": 27.574512675766034,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04297933354973793,
      "mem_rss_mb": 633.4,
      "mem_peak_rss_mb": 1274.7,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2155.6003000736237,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1275 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 4.3,
      "used_gb": 6.43,
      "percent": 73.1
    },
    "epoch_sec_median": 45.931411266326904,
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
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s43/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 9f seed 43: raw best val 0.04106@ep15; ema0.9999 val 0.03834@ep22 test 0.03617

