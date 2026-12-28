# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42

- **created_at:** 2026-12-28T01:43:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 42 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 42 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 42
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 42 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 10f, seed 42 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2161.2883172035217 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1308 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.35, "used_gb": 5.79, "percent": 66.5}, "epoch_sec_median": 46.181633710861206, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09566 | 0.07044 | 45.75 | 30.83 | 171.3 | 944.2 |
| 2 | 0.05404 | 0.08062 | 43.62 | 29.39 | 171.3 | 914.2 |
| 3 | 0.05011 | 0.06495 | 45.31 | 30.53 | 171.3 | 693.8 |
| 4 | 0.04547 | 0.05352 | 43.77 | 29.49 | 171.3 | 679.4 |
| 5 | 0.04291 | 0.04453 | 43.9 | 29.58 | 171.3 | 686.9 |
| 6 | 0.04023 | 0.05243 | 44.5 | 29.99 | 171.3 | 680.4 |
| 7 | 0.03977 | 0.04843 | 44.76 | 30.16 | 171.3 | 665.4 |
| 8 | 0.03789 | 0.04652 | 44.88 | 30.24 | 171.3 | 650.7 |
| 9 | 0.03655 | 0.04443 | 45.12 | 30.41 | 171.3 | 670.5 |
| 10 | 0.03539 | 0.04503 | 45.25 | 30.49 | 171.3 | 694.4 |
| 11 | 0.03397 | 0.04769 | 45.39 | 30.58 | 171.3 | 715.7 |
| 12 | 0.03289 | 0.04732 | 45.51 | 30.67 | 171.3 | 719.3 |
| 13 | 0.03236 | 0.04302 | 46.29 | 31.19 | 171.3 | 709.5 |
| 14 | 0.03024 | 0.04376 | 46.18 | 31.12 | 171.3 | 723.9 |
| 15 | 0.03030 | 0.03995 | 46.23 | 31.15 | 171.3 | 700.6 |
| 16 | 0.02885 | 0.04500 | 46.82 | 31.55 | 171.3 | 712.4 |
| 17 | 0.02828 | 0.04061 | 46.77 | 31.51 | 171.3 | 724.2 |
| 18 | 0.02744 | 0.04527 | 47.31 | 31.88 | 171.3 | 705.8 |
| 19 | 0.02629 | 0.04201 | 47.98 | 32.33 | 171.3 | 673.6 |
| 20 | 0.02472 | 0.04312 | 48.15 | 32.44 | 171.3 | 634.1 |
| 21 | 0.02413 | 0.05267 | 48.62 | 32.76 | 171.3 | 650.3 |
| 22 | 0.02294 | 0.05647 | 48.96 | 32.99 | 171.3 | 663.7 |
| 23 | 0.02249 | 0.04697 | 49.1 | 33.09 | 171.3 | 685.6 |
| 24 | 0.02133 | 0.04421 | 49.03 | 33.04 | 171.3 | 699.2 |
| 25 | 0.02033 | 0.04166 | 49.59 | 33.42 | 171.3 | 706.9 |
| 26 | 0.01963 | 0.04621 | 49.75 | 33.52 | 171.3 | 685.2 |
| 27 | 0.01876 | 0.04243 | 49.75 | 33.52 | 171.3 | 678.5 |
| 28 | 0.01812 | 0.04763 | 49.92 | 33.64 | 171.3 | 687.2 |
| 29 | 0.01696 | 0.04300 | 50.91 | 34.31 | 171.3 | 689.4 |
| 30 | 0.01679 | 0.04363 | 51.7 | 34.84 | 171.3 | 673.8 |
| 31 | 0.01635 | 0.04588 | 51.95 | 35.01 | 171.3 | 671.2 |
| 32 | 0.01554 | 0.04627 | 46.78 | 31.52 | 171.3 | 647.2 |
| 33 | 0.01524 | 0.04712 | 45.22 | 30.47 | 171.3 | 646.4 |
| 34 | 0.01428 | 0.04973 | 45.77 | 30.84 | 171.3 | 642.6 |
| 35 | 0.01369 | 0.05248 | 45.88 | 30.92 | 171.3 | 619.3 |
| 36 | 0.01468 | 0.04636 | 45.35 | 30.56 | 171.3 | 611.6 |
| 37 | 0.01334 | 0.04853 | 45.67 | 30.78 | 171.3 | 605.8 |
| 38 | 0.01408 | 0.04435 | 45.78 | 30.85 | 171.3 | 609.4 |
| 39 | 0.01271 | 0.04492 | 46.15 | 31.1 | 171.3 | 604.3 |
| 40 | 0.01273 | 0.04634 | 46.41 | 31.27 | 171.3 | 579.5 |
| 41 | 0.01243 | 0.04595 | 46.42 | 31.28 | 171.3 | 580.5 |
| 42 | 0.01211 | 0.04652 | 46.85 | 31.57 | 171.3 | 578.8 |
| 43 | 0.01148 | 0.04845 | 45.25 | 30.49 | 171.3 | 587.4 |
| 44 | 0.01195 | 0.04555 | 41.02 | 27.64 | 171.3 | 610.9 |
| 45 | 0.01123 | 0.04738 | 41.22 | 27.77 | 171.3 | 634.3 |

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
        "best_val_kl": 0.03994589298963547,
        "best_epoch": 15,
        "val": {
          "KL": 0.039945892496049046,
          "MAE": 0.010245349724334357,
          "MSE": 0.00026572819673431787,
          "RMSE": 0.016301171636858434,
          "SpearmanR": 0.9385314055586111,
          "Wasserstein": 0.4325328998797607,
          "KSstat": 0.28712223219628963,
          "KL_batchmean_rows": 0.03994589298963547
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.039945892496049046,
              "MAE": 0.010245349724334357,
              "MSE": 0.00026572819673431787,
              "RMSE": 0.016301171636858434,
              "SpearmanR": 0.9385314055586111,
              "Wasserstein": 0.4325328998797607,
              "KSstat": 0.28712223219628963,
              "KL_batchmean_rows": 0.03994589298963547
            },
            "window_matched_kl": 0.03979560732841492
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04423099690717618,
          "MAE": 0.010432514719965464,
          "MSE": 0.0002906758316790983,
          "RMSE": 0.01704921791986654,
          "SpearmanR": 0.9237179775939762,
          "Wasserstein": 0.45121664993112,
          "KSstat": 0.2798888384754991,
          "KL_batchmean_rows": 0.04423099756240845
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04423099690717618,
              "MAE": 0.010432514719965464,
              "MSE": 0.0002906758316790983,
              "RMSE": 0.01704921791986654,
              "SpearmanR": 0.9237179775939762,
              "Wasserstein": 0.45121664993112,
              "KSstat": 0.2798888384754991,
              "KL_batchmean_rows": 0.04423099756240845
            },
            "window_matched_kl": 0.044267039746046066
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03764422982931137,
        "best_epoch": 24,
        "val": {
          "KL": 0.03764423304443805,
          "MAE": 0.009690955893013734,
          "MSE": 0.00024342975367685457,
          "RMSE": 0.015602235534591015,
          "SpearmanR": 0.9408121304181698,
          "Wasserstein": 0.42241069585996477,
          "KSstat": 0.2858879413524835,
          "KL_batchmean_rows": 0.03764422982931137
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03764423304443805,
              "MAE": 0.009690955893013734,
              "MSE": 0.00024342975367685457,
              "RMSE": 0.015602235534591015,
              "SpearmanR": 0.9408121304181698,
              "Wasserstein": 0.42241069585996477,
              "KSstat": 0.2858879413524835,
              "KL_batchmean_rows": 0.03764422982931137
            },
            "window_matched_kl": 0.03754271939396858
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.0362081447798197,
          "MAE": 0.009426000031032281,
          "MSE": 0.00022912189491333193,
          "RMSE": 0.01513677293591114,
          "SpearmanR": 0.9337322883451505,
          "Wasserstein": 0.41815455201442764,
          "KSstat": 0.2791799001814882,
          "KL_batchmean_rows": 0.036208149045705795
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.0362081447798197,
              "MAE": 0.009426000031032281,
              "MSE": 0.00022912189491333193,
              "RMSE": 0.01513677293591114,
              "SpearmanR": 0.9337322883451505,
              "Wasserstein": 0.41815455201442764,
              "KSstat": 0.2791799001814882,
              "KL_batchmean_rows": 0.036208149045705795
            },
            "window_matched_kl": 0.03615812212228775
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09566112607717514,
      "train_loss": 0.09566114122608683,
      "train_aux": NaN,
      "val_kl": 0.0704401507973671,
      "best_val_kl": 0.0704401507973671,
      "best_epoch": 1,
      "epoch_sec": 45.75431203842163,
      "ms_per_step": 30.83174665661835,
      "steps": 1484,
      "ema0.9999_val_kl": 0.06875105947256088,
      "mem_rss_mb": 944.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054038502275943756,
      "train_loss": 0.05403848891493,
      "train_aux": NaN,
      "val_kl": 0.08062323182821274,
      "best_val_kl": 0.0704401507973671,
      "best_epoch": 1,
      "epoch_sec": 43.62025189399719,
      "ms_per_step": 29.393700737194873,
      "steps": 1484,
      "ema0.9999_val_kl": 0.062295764684677124,
      "mem_rss_mb": 914.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.05011312663555145,
      "train_loss": 0.05011316702053987,
      "train_aux": NaN,
      "val_kl": 0.0649455338716507,
      "best_val_kl": 0.0649455338716507,
      "best_epoch": 3,
      "epoch_sec": 45.31231069564819,
      "ms_per_step": 30.5339020860163,
      "steps": 1484,
      "ema0.9999_val_kl": 0.057259853929281235,
      "mem_rss_mb": 693.8,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04547447711229324,
      "train_loss": 0.045474443006563184,
      "train_aux": NaN,
      "val_kl": 0.053520217537879944,
      "best_val_kl": 0.053520217537879944,
      "best_epoch": 4,
      "epoch_sec": 43.76834297180176,
      "ms_per_step": 29.493492568599567,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05337636172771454,
      "mem_rss_mb": 679.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04291101172566414,
      "train_loss": 0.04291097311311145,
      "train_aux": NaN,
      "val_kl": 0.04453130438923836,
      "best_val_kl": 0.04453130438923836,
      "best_epoch": 5,
      "epoch_sec": 43.90374994277954,
      "ms_per_step": 29.584737158207236,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050277452915906906,
      "mem_rss_mb": 686.9,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.040226031094789505,
      "train_loss": 0.04022602470341034,
      "train_aux": NaN,
      "val_kl": 0.05242665112018585,
      "best_val_kl": 0.04453130438923836,
      "best_epoch": 5,
      "epoch_sec": 44.499287128448486,
      "ms_per_step": 29.98604253938577,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04797739535570145,
      "mem_rss_mb": 680.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03976938873529434,
      "train_loss": 0.039769370823970474,
      "train_aux": NaN,
      "val_kl": 0.048434242606163025,
      "best_val_kl": 0.04453130438923836,
      "best_epoch": 5,
      "epoch_sec": 44.761656045913696,
      "ms_per_step": 30.162841001289554,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046403881162405014,
      "mem_rss_mb": 665.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.0378909632563591,
      "train_loss": 0.03789097313600694,
      "train_aux": NaN,
      "val_kl": 0.046517714858055115,
      "best_val_kl": 0.04453130438923836,
      "best_epoch": 5,
      "epoch_sec": 44.88088512420654,
      "ms_per_step": 30.243184045961282,
      "steps": 1484,
      "ema0.9999_val_kl": 0.044962119311094284,
      "mem_rss_mb": 650.7,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.036545444279909134,
      "train_loss": 0.03654546095202688,
      "train_aux": NaN,
      "val_kl": 0.04443209618330002,
      "best_val_kl": 0.04443209618330002,
      "best_epoch": 9,
      "epoch_sec": 45.12353014945984,
      "ms_per_step": 30.40669147537725,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04378215968608856,
      "mem_rss_mb": 670.5,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03539414703845978,
      "train_loss": 0.03539416493802921,
      "train_aux": NaN,
      "val_kl": 0.04503129795193672,
      "best_val_kl": 0.04443209618330002,
      "best_epoch": 9,
      "epoch_sec": 45.25246834754944,
      "ms_per_step": 30.493577053604742,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042859699577093124,
      "mem_rss_mb": 694.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03397451341152191,
      "train_loss": 0.0339744917998169,
      "train_aux": NaN,
      "val_kl": 0.047689396888017654,
      "best_val_kl": 0.04443209618330002,
      "best_epoch": 9,
      "epoch_sec": 45.385798931121826,
      "ms_per_step": 30.58342246032468,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04203921556472778,
      "mem_rss_mb": 715.7,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032885029911994934,
      "train_loss": 0.032885029479940306,
      "train_aux": NaN,
      "val_kl": 0.04731909558176994,
      "best_val_kl": 0.04443209618330002,
      "best_epoch": 9,
      "epoch_sec": 45.507867097854614,
      "ms_per_step": 30.665678637368337,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04125393182039261,
      "mem_rss_mb": 719.3,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03236112371087074,
      "train_loss": 0.03236112804749063,
      "train_aux": NaN,
      "val_kl": 0.043020136654376984,
      "best_val_kl": 0.043020136654376984,
      "best_epoch": 13,
      "epoch_sec": 46.288264989852905,
      "ms_per_step": 31.191553227663682,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04063330218195915,
      "mem_rss_mb": 709.5,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030243471264839172,
      "train_loss": 0.03024349657453893,
      "train_aux": NaN,
      "val_kl": 0.04375898465514183,
      "best_val_kl": 0.043020136654376984,
      "best_epoch": 13,
      "epoch_sec": 46.181633710861206,
      "ms_per_step": 31.119699266078978,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03998061269521713,
      "mem_rss_mb": 723.9,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.03030138462781906,
      "train_loss": 0.030301370454999376,
      "train_aux": NaN,
      "val_kl": 0.03994589298963547,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.22796106338501,
      "ms_per_step": 31.150917158615236,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039530590176582336,
      "mem_rss_mb": 700.6,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028847740963101387,
      "train_loss": 0.028847717202897402,
      "train_aux": NaN,
      "val_kl": 0.0450047068297863,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.821924686431885,
      "ms_per_step": 31.551162187622563,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03903689607977867,
      "mem_rss_mb": 712.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.02828432433307171,
      "train_loss": 0.028284334501117545,
      "train_aux": NaN,
      "val_kl": 0.040610235184431076,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.766183853149414,
      "ms_per_step": 31.513600979211194,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03864721581339836,
      "mem_rss_mb": 724.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.027442259714007378,
      "train_loss": 0.027442279034089273,
      "train_aux": NaN,
      "val_kl": 0.04526786133646965,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 47.31243181228638,
      "ms_per_step": 31.88169259588031,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038320206105709076,
      "mem_rss_mb": 705.8,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.026288356631994247,
      "train_loss": 0.026288371044123324,
      "train_aux": NaN,
      "val_kl": 0.042010944336652756,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 47.98488903045654,
      "ms_per_step": 32.334830883056966,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03810938820242882,
      "mem_rss_mb": 673.6,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024719636887311935,
      "train_loss": 0.02471962837652407,
      "train_aux": NaN,
      "val_kl": 0.043116580694913864,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 48.14733576774597,
      "ms_per_step": 32.44429633945146,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03793758526444435,
      "mem_rss_mb": 634.1,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02413218468427658,
      "train_loss": 0.024132179509777987,
      "train_aux": NaN,
      "val_kl": 0.052671175450086594,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 48.61560797691345,
      "ms_per_step": 32.759843650211224,
      "steps": 1484,
      "ema0.9999_val_kl": 0.037821441888809204,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.022938862442970276,
      "train_loss": 0.02293887526148498,
      "train_aux": NaN,
      "val_kl": 0.05647387355566025,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 48.95720100402832,
      "ms_per_step": 32.990027630746845,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03780058026313782,
      "mem_rss_mb": 663.7,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02249462902545929,
      "train_loss": 0.02249461239497514,
      "train_aux": NaN,
      "val_kl": 0.04697452485561371,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.102349281311035,
      "ms_per_step": 33.087836442931966,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03768185153603554,
      "mem_rss_mb": 685.6,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.021329365670681,
      "train_loss": 0.021329362078436782,
      "train_aux": NaN,
      "val_kl": 0.04420848935842514,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.03019595146179,
      "ms_per_step": 33.039215600715494,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03764422982931137,
      "mem_rss_mb": 699.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.020329052582383156,
      "train_loss": 0.02032905362777904,
      "train_aux": NaN,
      "val_kl": 0.041663337498903275,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.58869194984436,
      "ms_per_step": 33.41556061310267,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03771856054663658,
      "mem_rss_mb": 706.9,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.019625341519713402,
      "train_loss": 0.01962535739069494,
      "train_aux": NaN,
      "val_kl": 0.04621349647641182,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.74868083000183,
      "ms_per_step": 33.52336983153762,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03786561265587807,
      "mem_rss_mb": 685.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018755046650767326,
      "train_loss": 0.018755052913814015,
      "train_aux": NaN,
      "val_kl": 0.04242836311459541,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.7508180141449,
      "ms_per_step": 33.52480998257742,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038048550486564636,
      "mem_rss_mb": 678.5,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.018124669790267944,
      "train_loss": 0.018124672634349824,
      "train_aux": NaN,
      "val_kl": 0.04763441160321236,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 49.92305874824524,
      "ms_per_step": 33.64087516728116,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03820911422371864,
      "mem_rss_mb": 687.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01695943996310234,
      "train_loss": 0.016959450211851496,
      "train_aux": NaN,
      "val_kl": 0.043000515550374985,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 50.912365198135376,
      "ms_per_step": 34.307523718420065,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038426198065280914,
      "mem_rss_mb": 689.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.01679310016334057,
      "train_loss": 0.01679309336730094,
      "train_aux": NaN,
      "val_kl": 0.043632231652736664,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 51.698148012161255,
      "ms_per_step": 34.83702696237281,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038564179092645645,
      "mem_rss_mb": 673.8,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.016353171318769455,
      "train_loss": 0.016353170702647368,
      "train_aux": NaN,
      "val_kl": 0.045880403369665146,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 51.95356607437134,
      "ms_per_step": 35.00914155954942,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03876139596104622,
      "mem_rss_mb": 671.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015543264336884022,
      "train_loss": 0.015543251225060494,
      "train_aux": NaN,
      "val_kl": 0.04626530408859253,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.7751989364624,
      "ms_per_step": 31.519675833195688,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03894690424203873,
      "mem_rss_mb": 647.2,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015240020118653774,
      "train_loss": 0.015240003229305653,
      "train_aux": NaN,
      "val_kl": 0.04711958393454552,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.219796895980835,
      "ms_per_step": 30.47156125066094,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03926105052232742,
      "mem_rss_mb": 646.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014280243776738644,
      "train_loss": 0.01428023409434256,
      "train_aux": NaN,
      "val_kl": 0.04973190277814865,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.768718242645264,
      "ms_per_step": 30.841454341405164,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03959500044584274,
      "mem_rss_mb": 642.6,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013689138926565647,
      "train_loss": 0.013689133303504929,
      "train_aux": NaN,
      "val_kl": 0.05248085781931877,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.87890315055847,
      "ms_per_step": 30.915702931643175,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039857275784015656,
      "mem_rss_mb": 619.3,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.014682824723422527,
      "train_loss": 0.01468281549565315,
      "train_aux": NaN,
      "val_kl": 0.04636136814951897,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.35215783119202,
      "ms_per_step": 30.560753255520225,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04000170901417732,
      "mem_rss_mb": 611.6,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.01334319356828928,
      "train_loss": 0.013343195404950407,
      "train_aux": NaN,
      "val_kl": 0.04852684959769249,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.67451214790344,
      "ms_per_step": 30.777973145487493,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040168944746255875,
      "mem_rss_mb": 605.8,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.014075523242354393,
      "train_loss": 0.014075523171403714,
      "train_aux": NaN,
      "val_kl": 0.044350359588861465,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.78391408920288,
      "ms_per_step": 30.85169413019062,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040532223880290985,
      "mem_rss_mb": 609.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.01270963717252016,
      "train_loss": 0.012709644778610446,
      "train_aux": NaN,
      "val_kl": 0.04491846263408661,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.15268301963806,
      "ms_per_step": 31.10019071404182,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04060659185051918,
      "mem_rss_mb": 604.3,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012734740972518921,
      "train_loss": 0.012734744560315777,
      "train_aux": NaN,
      "val_kl": 0.046337712556123734,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.40656614303589,
      "ms_per_step": 31.27127098587324,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040819473564624786,
      "mem_rss_mb": 579.5,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012426942586898804,
      "train_loss": 0.01242694972990155,
      "train_aux": NaN,
      "val_kl": 0.04595242440700531,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.42068290710449,
      "ms_per_step": 31.280783630124322,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040875621140003204,
      "mem_rss_mb": 580.5,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012106007896363735,
      "train_loss": 0.012106005618191177,
      "train_aux": NaN,
      "val_kl": 0.04652183875441551,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 46.849918842315674,
      "ms_per_step": 31.570026174067166,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04099391773343086,
      "mem_rss_mb": 578.8,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011480584740638733,
      "train_loss": 0.011480593834119528,
      "train_aux": NaN,
      "val_kl": 0.04844965785741806,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 45.24516201019287,
      "ms_per_step": 30.48865364568253,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04106134548783302,
      "mem_rss_mb": 587.4,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.01195070892572403,
      "train_loss": 0.01195071659874166,
      "train_aux": NaN,
      "val_kl": 0.04555189609527588,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 41.020819902420044,
      "ms_per_step": 27.642061928854478,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04127486050128937,
      "mem_rss_mb": 610.9,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011232882738113403,
      "train_loss": 0.011232891843259889,
      "train_aux": NaN,
      "val_kl": 0.0473778061568737,
      "best_val_kl": 0.03994589298963547,
      "best_epoch": 15,
      "epoch_sec": 41.215909004211426,
      "ms_per_step": 27.773523587743547,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041327476501464844,
      "mem_rss_mb": 634.3,
      "mem_peak_rss_mb": 1308.4,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2161.2883172035217,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1308 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.35,
      "used_gb": 5.79,
      "percent": 66.5
    },
    "epoch_sec_median": 46.181633710861206,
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
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s42/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 10f seed 42: raw best val 0.03995@ep15; ema0.9999 val 0.03764@ep24 test 0.03621

