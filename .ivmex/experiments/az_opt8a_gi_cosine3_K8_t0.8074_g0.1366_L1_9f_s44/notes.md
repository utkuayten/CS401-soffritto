# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44

- **created_at:** 2026-12-28T01:41:21+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 9f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 9f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2030.60205078125 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1356 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 3.86, "used_gb": 6.4, "percent": 75.9}, "epoch_sec_median": 46.24807810783386, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09506 | 0.05415 | 42.23 | 28.45 | 171.3 | 1045 |
| 2 | 0.05381 | 0.05130 | 43.32 | 29.19 | 171.3 | 1071 |
| 3 | 0.04835 | 0.06410 | 45.37 | 30.57 | 171.3 | 832.8 |
| 4 | 0.04443 | 0.06061 | 43.53 | 29.33 | 171.3 | 717.6 |
| 5 | 0.04319 | 0.04387 | 43.99 | 29.65 | 171.3 | 720.7 |
| 6 | 0.04077 | 0.04397 | 44.19 | 29.78 | 171.3 | 720.1 |
| 7 | 0.03949 | 0.04419 | 44.45 | 29.95 | 171.3 | 714 |
| 8 | 0.03800 | 0.04617 | 44.77 | 30.17 | 171.3 | 703 |
| 9 | 0.03574 | 0.04485 | 44.75 | 30.15 | 171.3 | 687.9 |
| 10 | 0.03455 | 0.04186 | 45.22 | 30.47 | 171.3 | 709.1 |
| 11 | 0.03381 | 0.04417 | 45.36 | 30.57 | 171.3 | 725 |
| 12 | 0.03277 | 0.04010 | 45.54 | 30.69 | 171.3 | 737.8 |
| 13 | 0.03147 | 0.04196 | 45.86 | 30.9 | 171.3 | 743.9 |
| 14 | 0.03043 | 0.05185 | 46.08 | 31.05 | 171.3 | 743.9 |
| 15 | 0.03045 | 0.04774 | 46.51 | 31.34 | 171.3 | 753.9 |
| 16 | 0.02838 | 0.04122 | 46.52 | 31.35 | 171.3 | 749.1 |
| 17 | 0.02761 | 0.04755 | 46.95 | 31.64 | 171.3 | 761.2 |
| 18 | 0.02687 | 0.04651 | 47.21 | 31.82 | 171.3 | 766.3 |
| 19 | 0.02551 | 0.04395 | 47.86 | 32.25 | 171.3 | 751.1 |
| 20 | 0.02445 | 0.05264 | 48.35 | 32.58 | 171.3 | 688.7 |
| 21 | 0.02337 | 0.04181 | 48.62 | 32.76 | 171.3 | 678.8 |
| 22 | 0.02354 | 0.04420 | 49.04 | 33.05 | 171.3 | 700.6 |
| 23 | 0.02190 | 0.04292 | 48.71 | 32.83 | 171.3 | 715.6 |
| 24 | 0.02112 | 0.05154 | 49.23 | 33.17 | 171.3 | 730 |
| 25 | 0.02054 | 0.05634 | 49.42 | 33.3 | 171.3 | 738 |
| 26 | 0.01945 | 0.05161 | 49.49 | 33.35 | 171.3 | 736 |
| 27 | 0.01849 | 0.04874 | 49.67 | 33.47 | 171.3 | 711 |
| 28 | 0.01805 | 0.04668 | 50.04 | 33.72 | 171.3 | 722.5 |
| 29 | 0.01751 | 0.04814 | 50.97 | 34.34 | 171.3 | 737.8 |
| 30 | 0.01683 | 0.05021 | 51.64 | 34.8 | 171.3 | 733.3 |
| 31 | 0.01598 | 0.04949 | 51.57 | 34.75 | 171.3 | 710.4 |
| 32 | 0.01664 | 0.05675 | 47.82 | 32.23 | 171.3 | 664.9 |
| 33 | 0.01521 | 0.06691 | 45.33 | 30.55 | 171.3 | 667.1 |
| 34 | 0.01515 | 0.04588 | 45.19 | 30.45 | 171.3 | 680.9 |
| 35 | 0.01454 | 0.04744 | 45.52 | 30.67 | 171.3 | 658.4 |
| 36 | 0.01420 | 0.05622 | 45.29 | 30.52 | 171.3 | 643.8 |
| 37 | 0.01351 | 0.04485 | 45.61 | 30.74 | 171.3 | 627.7 |
| 38 | 0.01298 | 0.04505 | 45.99 | 30.99 | 171.3 | 634.2 |
| 39 | 0.01339 | 0.04405 | 46.25 | 31.16 | 171.3 | 608.1 |
| 40 | 0.01290 | 0.04881 | 46.06 | 31.04 | 171.3 | 589.5 |
| 41 | 0.01245 | 0.04779 | 46.45 | 31.3 | 171.3 | 590.3 |
| 42 | 0.01219 | 0.04645 | 46.58 | 31.39 | 171.3 | 581.8 |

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
        "best_val_kl": 0.04009835794568062,
        "best_epoch": 12,
        "val": {
          "KL": 0.04009835396524303,
          "MAE": 0.010149063120960734,
          "MSE": 0.0002632391940520661,
          "RMSE": 0.016224647732757284,
          "SpearmanR": 0.9391653973386104,
          "Wasserstein": 0.43884411882638213,
          "KSstat": 0.2895160083782166,
          "KL_batchmean_rows": 0.04009835794568062
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04009835396524303,
              "MAE": 0.010149063120960734,
              "MSE": 0.0002632391940520661,
              "RMSE": 0.016224647732757284,
              "SpearmanR": 0.9391653973386104,
              "Wasserstein": 0.43884411882638213,
              "KSstat": 0.2895160083782166,
              "KL_batchmean_rows": 0.04009835794568062
            },
            "window_matched_kl": 0.04006185755133629
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04185393145954473,
          "MAE": 0.010148057248783213,
          "MSE": 0.00026545737072935745,
          "RMSE": 0.016292862570136575,
          "SpearmanR": 0.9252089057488351,
          "Wasserstein": 0.4589472447834808,
          "KSstat": 0.28167536297640655,
          "KL_batchmean_rows": 0.04185393452644348
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04185393145954473,
              "MAE": 0.010148057248783213,
              "MSE": 0.00026545737072935745,
              "RMSE": 0.016292862570136575,
              "SpearmanR": 0.9252089057488351,
              "Wasserstein": 0.4589472447834808,
              "KSstat": 0.28167536297640655,
              "KL_batchmean_rows": 0.04185393452644348
            },
            "window_matched_kl": 0.0419122688472271
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03838779777288437,
        "best_epoch": 20,
        "val": {
          "KL": 0.03838779939935439,
          "MAE": 0.009859396485767625,
          "MSE": 0.00024817935243172205,
          "RMSE": 0.01575370916424834,
          "SpearmanR": 0.9398140417399773,
          "Wasserstein": 0.427395653548412,
          "KSstat": 0.28794509275882707,
          "KL_batchmean_rows": 0.03838779777288437
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03838779939935439,
              "MAE": 0.009859396485767625,
              "MSE": 0.00024817935243172205,
              "RMSE": 0.01575370916424834,
              "SpearmanR": 0.9398140417399773,
              "Wasserstein": 0.427395653548412,
              "KSstat": 0.28794509275882707,
              "KL_batchmean_rows": 0.03838779777288437
            },
            "window_matched_kl": 0.03838010132312775
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.036068318205551966,
          "MAE": 0.009416775209440016,
          "MSE": 0.00022307107687586817,
          "RMSE": 0.014935564163293872,
          "SpearmanR": 0.9330814931083354,
          "Wasserstein": 0.421280973565351,
          "KSstat": 0.2807112068965517,
          "KL_batchmean_rows": 0.03606832027435303
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.036068318205551966,
              "MAE": 0.009416775209440016,
              "MSE": 0.00022307107687586817,
              "RMSE": 0.014935564163293872,
              "SpearmanR": 0.9330814931083354,
              "Wasserstein": 0.421280973565351,
              "KSstat": 0.2807112068965517,
              "KL_batchmean_rows": 0.03606832027435303
            },
            "window_matched_kl": 0.035917095839977264
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0950588807463646,
      "train_loss": 0.0950588744111543,
      "train_aux": NaN,
      "val_kl": 0.05415184423327446,
      "best_val_kl": 0.05415184423327446,
      "best_epoch": 1,
      "epoch_sec": 42.22601079940796,
      "ms_per_step": 28.454185174803207,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06075568497180939,
      "mem_rss_mb": 1045.3,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05380617454648018,
      "train_loss": 0.05380624829538687,
      "train_aux": NaN,
      "val_kl": 0.05130361020565033,
      "best_val_kl": 0.05130361020565033,
      "best_epoch": 2,
      "epoch_sec": 43.32164978981018,
      "ms_per_step": 29.192486381273707,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05703625828027725,
      "mem_rss_mb": 1070.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04835347831249237,
      "train_loss": 0.04835346832640371,
      "train_aux": NaN,
      "val_kl": 0.06409630179405212,
      "best_val_kl": 0.05130361020565033,
      "best_epoch": 2,
      "epoch_sec": 45.37067699432373,
      "ms_per_step": 30.573232475959387,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05345003679394722,
      "mem_rss_mb": 832.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.0444270521402359,
      "train_loss": 0.04442705064600178,
      "train_aux": NaN,
      "val_kl": 0.060610149055719376,
      "best_val_kl": 0.05130361020565033,
      "best_epoch": 2,
      "epoch_sec": 43.529770851135254,
      "ms_per_step": 29.332729684053405,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050478558987379074,
      "mem_rss_mb": 717.6,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.043187372386455536,
      "train_loss": 0.043187356554445104,
      "train_aux": NaN,
      "val_kl": 0.04386954754590988,
      "best_val_kl": 0.04386954754590988,
      "best_epoch": 5,
      "epoch_sec": 43.99482703208923,
      "ms_per_step": 29.646109859898406,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04816466569900513,
      "mem_rss_mb": 720.7,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04077115282416344,
      "train_loss": 0.040771183211150974,
      "train_aux": NaN,
      "val_kl": 0.04396621882915497,
      "best_val_kl": 0.04386954754590988,
      "best_epoch": 5,
      "epoch_sec": 44.18629193305969,
      "ms_per_step": 29.775129334945884,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04638548567891121,
      "mem_rss_mb": 720.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.039490241557359695,
      "train_loss": 0.0394902366963852,
      "train_aux": NaN,
      "val_kl": 0.044188037514686584,
      "best_val_kl": 0.04386954754590988,
      "best_epoch": 5,
      "epoch_sec": 44.452412128448486,
      "ms_per_step": 29.954455612162054,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0450044646859169,
      "mem_rss_mb": 714.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03800226375460625,
      "train_loss": 0.03800226290733977,
      "train_aux": NaN,
      "val_kl": 0.046168919652700424,
      "best_val_kl": 0.04386954754590988,
      "best_epoch": 5,
      "epoch_sec": 44.772098779678345,
      "ms_per_step": 30.169877883880286,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04383888468146324,
      "mem_rss_mb": 703.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03573962673544884,
      "train_loss": 0.03573962996135285,
      "train_aux": NaN,
      "val_kl": 0.044850584119558334,
      "best_val_kl": 0.04386954754590988,
      "best_epoch": 5,
      "epoch_sec": 44.74850797653198,
      "ms_per_step": 30.153981116261445,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042840391397476196,
      "mem_rss_mb": 687.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03455309569835663,
      "train_loss": 0.034553086301567844,
      "train_aux": NaN,
      "val_kl": 0.04185562580823898,
      "best_val_kl": 0.04185562580823898,
      "best_epoch": 10,
      "epoch_sec": 45.222854137420654,
      "ms_per_step": 30.47362138640206,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04206389561295509,
      "mem_rss_mb": 709.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03381405398249626,
      "train_loss": 0.033814059294498156,
      "train_aux": NaN,
      "val_kl": 0.04416658356785774,
      "best_val_kl": 0.04185562580823898,
      "best_epoch": 10,
      "epoch_sec": 45.35985469818115,
      "ms_per_step": 30.565939823572204,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04151499271392822,
      "mem_rss_mb": 725.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032768815755844116,
      "train_loss": 0.03276880062032381,
      "train_aux": NaN,
      "val_kl": 0.04009835794568062,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.537495851516724,
      "ms_per_step": 30.685644104795635,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04103661701083183,
      "mem_rss_mb": 737.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03147232159972191,
      "train_loss": 0.03147233330898019,
      "train_aux": NaN,
      "val_kl": 0.041960544884204865,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.856497049331665,
      "ms_per_step": 30.900604480681714,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04042598232626915,
      "mem_rss_mb": 743.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030434781685471535,
      "train_loss": 0.030434770773069747,
      "train_aux": NaN,
      "val_kl": 0.05184788629412651,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.07907700538635,
      "ms_per_step": 31.05059097398002,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03997434303164482,
      "mem_rss_mb": 743.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.030447905883193016,
      "train_loss": 0.030447940487500744,
      "train_aux": NaN,
      "val_kl": 0.04774449020624161,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.5062952041626,
      "ms_per_step": 31.338473857252424,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03954445198178291,
      "mem_rss_mb": 753.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028384925797581673,
      "train_loss": 0.02838493196083394,
      "train_aux": NaN,
      "val_kl": 0.04121822491288185,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.51873517036438,
      "ms_per_step": 31.34685658380349,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039180003106594086,
      "mem_rss_mb": 749.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027612026780843735,
      "train_loss": 0.02761200563422807,
      "train_aux": NaN,
      "val_kl": 0.047551874071359634,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.949110984802246,
      "ms_per_step": 31.63686724043278,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038859788328409195,
      "mem_rss_mb": 761.2,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02686784602701664,
      "train_loss": 0.02686787112038339,
      "train_aux": NaN,
      "val_kl": 0.04651271551847458,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 47.21482491493225,
      "ms_per_step": 31.815919753997473,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03864822909235954,
      "mem_rss_mb": 766.3,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.025508170947432518,
      "train_loss": 0.02550815241053962,
      "train_aux": NaN,
      "val_kl": 0.043952278792858124,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 47.85619878768921,
      "ms_per_step": 32.248112390626154,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03848783299326897,
      "mem_rss_mb": 751.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024449361488223076,
      "train_loss": 0.0244493750202679,
      "train_aux": NaN,
      "val_kl": 0.05263805016875267,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 48.35418224334717,
      "ms_per_step": 32.583680756972484,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03838779777288437,
      "mem_rss_mb": 688.7,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023370567709207535,
      "train_loss": 0.02337056128276227,
      "train_aux": NaN,
      "val_kl": 0.04181285202503204,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 48.615994930267334,
      "ms_per_step": 32.760104400449684,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03849675506353378,
      "mem_rss_mb": 678.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.02353796549141407,
      "train_loss": 0.023537970755648754,
      "train_aux": NaN,
      "val_kl": 0.04420444741845131,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 49.039037227630615,
      "ms_per_step": 33.045173333982895,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03865247592329979,
      "mem_rss_mb": 700.6,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02189592272043228,
      "train_loss": 0.021895941936538644,
      "train_aux": NaN,
      "val_kl": 0.042921412736177444,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 48.7135910987854,
      "ms_per_step": 32.825870012658626,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03876873105764389,
      "mem_rss_mb": 715.6,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.021122418344020844,
      "train_loss": 0.021122419322065353,
      "train_aux": NaN,
      "val_kl": 0.051542118191719055,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 49.230780363082886,
      "ms_per_step": 33.174380298573375,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03895388916134834,
      "mem_rss_mb": 730.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.020537961274385452,
      "train_loss": 0.020537946944261355,
      "train_aux": NaN,
      "val_kl": 0.056341659277677536,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 49.41634678840637,
      "ms_per_step": 33.299425059573025,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039331041276454926,
      "mem_rss_mb": 738.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.019454238936305046,
      "train_loss": 0.019454243270785074,
      "train_aux": NaN,
      "val_kl": 0.05160702392458916,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 49.49208998680115,
      "ms_per_step": 33.35046495067463,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03961263224482536,
      "mem_rss_mb": 736.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018493879586458206,
      "train_loss": 0.018493866246547228,
      "train_aux": NaN,
      "val_kl": 0.048744115978479385,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 49.6666579246521,
      "ms_per_step": 33.46809833197581,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03987952694296837,
      "mem_rss_mb": 711.0,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.0180549006909132,
      "train_loss": 0.018054900802895953,
      "train_aux": NaN,
      "val_kl": 0.046682607382535934,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 50.04183506965637,
      "ms_per_step": 33.72091311971454,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04001980274915695,
      "mem_rss_mb": 722.5,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01750512234866619,
      "train_loss": 0.017505108306052588,
      "train_aux": NaN,
      "val_kl": 0.04814045503735542,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 50.96606516838074,
      "ms_per_step": 34.343709682197264,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040312670171260834,
      "mem_rss_mb": 737.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016827646642923355,
      "train_loss": 0.01682765442418638,
      "train_aux": NaN,
      "val_kl": 0.05020846426486969,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 51.643330812454224,
      "ms_per_step": 34.80008814855406,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04056325927376747,
      "mem_rss_mb": 733.3,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.01597696729004383,
      "train_loss": 0.015976952151111577,
      "train_aux": NaN,
      "val_kl": 0.04948689043521881,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 51.56754207611084,
      "ms_per_step": 34.74901757150326,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04073600843548775,
      "mem_rss_mb": 710.4,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.01663968153297901,
      "train_loss": 0.0166396761795999,
      "train_aux": NaN,
      "val_kl": 0.056750304996967316,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 47.82331395149231,
      "ms_per_step": 32.225952797501556,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04094987362623215,
      "mem_rss_mb": 664.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015213373117148876,
      "train_loss": 0.015213375648150408,
      "train_aux": NaN,
      "val_kl": 0.06690990179777145,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.3326199054718,
      "ms_per_step": 30.547587537379922,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04120779037475586,
      "mem_rss_mb": 667.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.015150142833590508,
      "train_loss": 0.01515014556743505,
      "train_aux": NaN,
      "val_kl": 0.04587844759225845,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.18548893928528,
      "ms_per_step": 30.44844268145908,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04163799062371254,
      "mem_rss_mb": 680.9,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.014540348201990128,
      "train_loss": 0.014540354545335827,
      "train_aux": NaN,
      "val_kl": 0.04744293540716171,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.5199499130249,
      "ms_per_step": 30.673820696108425,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04186736047267914,
      "mem_rss_mb": 658.4,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.014198221266269684,
      "train_loss": 0.014198221750312079,
      "train_aux": NaN,
      "val_kl": 0.05622079223394394,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.291940212249756,
      "ms_per_step": 30.520175345181777,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04216888174414635,
      "mem_rss_mb": 643.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.013510572724044323,
      "train_loss": 0.013510554739186163,
      "train_aux": NaN,
      "val_kl": 0.044854164123535156,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.61094403266907,
      "ms_per_step": 30.735137488321474,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04233245551586151,
      "mem_rss_mb": 627.7,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.01297985203564167,
      "train_loss": 0.012979843813084159,
      "train_aux": NaN,
      "val_kl": 0.045053254812955856,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 45.987263917922974,
      "ms_per_step": 30.988722316659686,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04241197928786278,
      "mem_rss_mb": 634.2,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013388829305768013,
      "train_loss": 0.013388824059194573,
      "train_aux": NaN,
      "val_kl": 0.04405437782406807,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.24807810783386,
      "ms_per_step": 31.16447311848643,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04241003841161728,
      "mem_rss_mb": 608.1,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012898721732199192,
      "train_loss": 0.01289872212157494,
      "train_aux": NaN,
      "val_kl": 0.04880965128540993,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.061545848846436,
      "ms_per_step": 31.038777526176844,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042562130838632584,
      "mem_rss_mb": 589.5,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012447206303477287,
      "train_loss": 0.012447196025401196,
      "train_aux": NaN,
      "val_kl": 0.04778842628002167,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.44653797149658,
      "ms_per_step": 31.29820618025376,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04256352037191391,
      "mem_rss_mb": 590.3,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012188940308988094,
      "train_loss": 0.012188941804602768,
      "train_aux": NaN,
      "val_kl": 0.046447187662124634,
      "best_val_kl": 0.04009835794568062,
      "best_epoch": 12,
      "epoch_sec": 46.57578897476196,
      "ms_per_step": 31.385302543640137,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042641568928956985,
      "mem_rss_mb": 581.8,
      "mem_peak_rss_mb": 1356.2,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2030.60205078125,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1356 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 3.86,
      "used_gb": 6.4,
      "percent": 75.9
    },
    "epoch_sec_median": 46.24807810783386,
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
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_9f_s44/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 9f seed 44: raw best val 0.04010@ep12; ema0.9999 val 0.03839@ep20 test 0.03607

