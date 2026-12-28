# Run az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43

- **created_at:** 2026-12-28T01:43:33+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 43 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=10)", "params_total": 338960, "params_trainable": 338960, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": {"topo_col": "HiC", "rows": 52770, "masked_bins": 1109}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "input", "K": 8, "kernel": "cosine3", "tau": 0.8074, "gate": 0.1366, "layers": 2, "learn_gate": false, "topo_hic_col": "HiC"}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "gi_cosine3_K8_t0.8074_g0.1366_L2", "seed": 43, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 8A final: Hi-C graph topology ({'graph_mode': 'input', 'K': 8, 'graph_kernel': 'cosine3', 'graph_tau': 0.8074, 'gate': 0.1366, 'graph_layers': 2, 'learn_gate': False}) on Soffritto 10f, seed 43 (+EMA 0.9999 arm)", "notes": "Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.", "tags": ["opt8a", "input", "cosine3"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 43
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 10 --seed 43 --epochs 200 --patience 30 --device mps --run_id az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant none --eps 0.0 --lam 0.0 --sinkhorn_tau 0.1 --graph_mode input --K 8 --graph_kernel cosine3 --graph_tau 0.8074 --gate 0.1366 --graph_layers 2 --objective 'Option 8A final: Hi-C graph topology ({'"'"'graph_mode'"'"': '"'"'input'"'"', '"'"'K'"'"': 8, '"'"'graph_kernel'"'"': '"'"'cosine3'"'"', '"'"'graph_tau'"'"': 0.8074, '"'"'gate'"'"': 0.1366, '"'"'graph_layers'"'"': 2, '"'"'learn_gate'"'"': False}) on Soffritto 10f, seed 43 (+EMA 0.9999 arm)' --notes 'Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.' --ema_decay 0.9999 --tags opt8a input cosine3`
- duration: 2161.9755671024323 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1296 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.26, "used_gb": 5.97, "percent": 67.2}, "epoch_sec_median": 46.14891004562378, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10113 | 0.05265 | 48.03 | 32.36 | 171.3 | 917.4 |
| 2 | 0.05441 | 0.05838 | 43.53 | 29.33 | 171.3 | 887.6 |
| 3 | 0.04873 | 0.05134 | 45.62 | 30.74 | 171.3 | 697 |
| 4 | 0.04549 | 0.04631 | 43.8 | 29.52 | 171.3 | 684.3 |
| 5 | 0.04248 | 0.04609 | 44.04 | 29.67 | 171.3 | 688 |
| 6 | 0.04086 | 0.04671 | 44.28 | 29.84 | 171.3 | 685.9 |
| 7 | 0.03916 | 0.04253 | 44.74 | 30.15 | 171.3 | 670.2 |
| 8 | 0.03800 | 0.04309 | 44.67 | 30.1 | 171.3 | 659 |
| 9 | 0.03621 | 0.05351 | 45.02 | 30.33 | 171.3 | 677.8 |
| 10 | 0.03562 | 0.04446 | 45.46 | 30.63 | 171.3 | 703.9 |
| 11 | 0.03445 | 0.04215 | 45.38 | 30.58 | 171.3 | 725.2 |
| 12 | 0.03280 | 0.04322 | 45.61 | 30.74 | 171.3 | 728.9 |
| 13 | 0.03203 | 0.04437 | 46.1 | 31.06 | 171.3 | 719.9 |
| 14 | 0.03180 | 0.04189 | 46.15 | 31.1 | 171.3 | 731 |
| 15 | 0.02984 | 0.03902 | 46.39 | 31.26 | 171.3 | 701.6 |
| 16 | 0.02919 | 0.04144 | 46.51 | 31.34 | 171.3 | 708.9 |
| 17 | 0.02852 | 0.04492 | 46.73 | 31.49 | 171.3 | 717.8 |
| 18 | 0.02819 | 0.04271 | 47.39 | 31.94 | 171.3 | 687.4 |
| 19 | 0.02619 | 0.04676 | 47.72 | 32.16 | 171.3 | 660 |
| 20 | 0.02562 | 0.04413 | 48.39 | 32.61 | 171.3 | 612.7 |
| 21 | 0.02443 | 0.04247 | 48.57 | 32.73 | 171.3 | 631 |
| 22 | 0.02374 | 0.04600 | 48.73 | 32.84 | 171.3 | 642.5 |
| 23 | 0.02349 | 0.04256 | 49.17 | 33.13 | 171.3 | 661.9 |
| 24 | 0.02135 | 0.04369 | 48.97 | 33 | 171.3 | 675.5 |
| 25 | 0.02070 | 0.04194 | 49.58 | 33.41 | 171.3 | 675 |
| 26 | 0.02041 | 0.04819 | 49.82 | 33.57 | 171.3 | 654.5 |
| 27 | 0.01949 | 0.04410 | 49.86 | 33.6 | 171.3 | 646.1 |
| 28 | 0.01862 | 0.04719 | 50.04 | 33.72 | 171.3 | 656.8 |
| 29 | 0.01773 | 0.04744 | 50.79 | 34.23 | 171.3 | 663.2 |
| 30 | 0.01754 | 0.04546 | 51.89 | 34.96 | 171.3 | 643.3 |
| 31 | 0.01681 | 0.04640 | 51.8 | 34.9 | 171.3 | 643.2 |
| 32 | 0.01652 | 0.04991 | 46.66 | 31.45 | 171.3 | 616.2 |
| 33 | 0.01540 | 0.04563 | 45.44 | 30.62 | 171.3 | 626.6 |
| 34 | 0.01500 | 0.04523 | 45.5 | 30.66 | 171.3 | 626.5 |
| 35 | 0.01519 | 0.04543 | 45.66 | 30.77 | 171.3 | 613.2 |
| 36 | 0.01432 | 0.04700 | 45.39 | 30.59 | 171.3 | 604.7 |
| 37 | 0.01419 | 0.04778 | 45.68 | 30.78 | 171.3 | 593.3 |
| 38 | 0.01387 | 0.04521 | 45.95 | 30.96 | 171.3 | 601.7 |
| 39 | 0.01397 | 0.04954 | 46.29 | 31.19 | 171.3 | 595 |
| 40 | 0.01287 | 0.04734 | 46.47 | 31.31 | 171.3 | 574.3 |
| 41 | 0.01297 | 0.04674 | 46.11 | 31.07 | 171.3 | 579.1 |
| 42 | 0.01311 | 0.05175 | 46.54 | 31.36 | 171.3 | 576 |
| 43 | 0.01178 | 0.05000 | 45.27 | 30.51 | 171.3 | 588.9 |
| 44 | 0.01181 | 0.05015 | 40.92 | 27.57 | 171.3 | 612.8 |
| 45 | 0.01279 | 0.04662 | 41.08 | 27.68 | 171.3 | 637.4 |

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
        "best_val_kl": 0.03901548311114311,
        "best_epoch": 15,
        "val": {
          "KL": 0.03901548029444595,
          "MAE": 0.009952837077496625,
          "MSE": 0.0002519701194347335,
          "RMSE": 0.015873566689144993,
          "SpearmanR": 0.9395707396868836,
          "Wasserstein": 0.42800560376580704,
          "KSstat": 0.286224566128067,
          "KL_batchmean_rows": 0.03901548311114311
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03901548029444595,
              "MAE": 0.009952837077496625,
              "MSE": 0.0002519701194347335,
              "RMSE": 0.015873566689144993,
              "SpearmanR": 0.9395707396868836,
              "Wasserstein": 0.42800560376580704,
              "KSstat": 0.286224566128067,
              "KL_batchmean_rows": 0.03901548311114311
            },
            "window_matched_kl": 0.03902140632271767
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03929639001755087,
          "MAE": 0.00987985020338458,
          "MSE": 0.0002500887499232484,
          "RMSE": 0.015814194570804053,
          "SpearmanR": 0.9301334247648396,
          "Wasserstein": 0.4401221866501357,
          "KSstat": 0.27952019056261346,
          "KL_batchmean_rows": 0.03929639235138893
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03929639001755087,
              "MAE": 0.00987985020338458,
              "MSE": 0.0002500887499232484,
              "RMSE": 0.015814194570804053,
              "SpearmanR": 0.9301334247648396,
              "Wasserstein": 0.4401221866501357,
              "KSstat": 0.27952019056261346,
              "KL_batchmean_rows": 0.03929639235138893
            },
            "window_matched_kl": 0.03934295475482941
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03782564774155617,
        "best_epoch": 22,
        "val": {
          "KL": 0.03782564801676648,
          "MAE": 0.009704537408824909,
          "MSE": 0.00024469185231533794,
          "RMSE": 0.01564262932870743,
          "SpearmanR": 0.9410765241511723,
          "Wasserstein": 0.42218445869030574,
          "KSstat": 0.28751496110113706,
          "KL_batchmean_rows": 0.03782564774155617
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03782564801676648,
              "MAE": 0.009704537408824909,
              "MSE": 0.00024469185231533794,
              "RMSE": 0.01564262932870743,
              "SpearmanR": 0.9410765241511723,
              "Wasserstein": 0.42218445869030574,
              "KSstat": 0.28751496110113706,
              "KL_batchmean_rows": 0.03782564774155617
            },
            "window_matched_kl": 0.0377812534570694
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03545562587940735,
          "MAE": 0.009367377935813642,
          "MSE": 0.00022244707752126444,
          "RMSE": 0.014914659819159954,
          "SpearmanR": 0.9343275645300604,
          "Wasserstein": 0.41684297408550597,
          "KSstat": 0.28122164246823955,
          "KL_batchmean_rows": 0.035455625504255295
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03545562587940735,
              "MAE": 0.009367377935813642,
              "MSE": 0.00022244707752126444,
              "RMSE": 0.014914659819159954,
              "SpearmanR": 0.9343275645300604,
              "Wasserstein": 0.41684297408550597,
              "KSstat": 0.28122164246823955,
              "KL_batchmean_rows": 0.035455625504255295
            },
            "window_matched_kl": 0.035375066101551056
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10113225877285004,
      "train_loss": 0.10113219878271479,
      "train_aux": NaN,
      "val_kl": 0.05265339836478233,
      "best_val_kl": 0.05265339836478233,
      "best_epoch": 1,
      "epoch_sec": 48.02855610847473,
      "ms_per_step": 32.36425613778621,
      "steps": 1484,
      "ema0.9999_val_kl": 0.052533265203237534,
      "mem_rss_mb": 917.4,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.054410673677921295,
      "train_loss": 0.05441069787252685,
      "train_aux": NaN,
      "val_kl": 0.05837903544306755,
      "best_val_kl": 0.05265339836478233,
      "best_epoch": 1,
      "epoch_sec": 43.52673006057739,
      "ms_per_step": 29.33068063381226,
      "steps": 1484,
      "ema0.9999_val_kl": 0.050585128366947174,
      "mem_rss_mb": 887.6,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04872883856296539,
      "train_loss": 0.04872882597241981,
      "train_aux": NaN,
      "val_kl": 0.05134046450257301,
      "best_val_kl": 0.05134046450257301,
      "best_epoch": 3,
      "epoch_sec": 45.62171387672424,
      "ms_per_step": 30.742394795636283,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04888041689991951,
      "mem_rss_mb": 697.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.045486580580472946,
      "train_loss": 0.04548655477026274,
      "train_aux": NaN,
      "val_kl": 0.046309612691402435,
      "best_val_kl": 0.046309612691402435,
      "best_epoch": 4,
      "epoch_sec": 43.801615953445435,
      "ms_per_step": 29.515913715259728,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0475783608853817,
      "mem_rss_mb": 684.3,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.042480792850255966,
      "train_loss": 0.04248079307382703,
      "train_aux": NaN,
      "val_kl": 0.04608699306845665,
      "best_val_kl": 0.04608699306845665,
      "best_epoch": 5,
      "epoch_sec": 44.03550720214844,
      "ms_per_step": 29.673522373415388,
      "steps": 1484,
      "ema0.9999_val_kl": 0.046588849276304245,
      "mem_rss_mb": 688.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04086020961403847,
      "train_loss": 0.04086022350019572,
      "train_aux": NaN,
      "val_kl": 0.0467090904712677,
      "best_val_kl": 0.04608699306845665,
      "best_epoch": 5,
      "epoch_sec": 44.2839150428772,
      "ms_per_step": 29.84091310166927,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0456852950155735,
      "mem_rss_mb": 685.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.039156295359134674,
      "train_loss": 0.03915632326530386,
      "train_aux": NaN,
      "val_kl": 0.042526062577962875,
      "best_val_kl": 0.042526062577962875,
      "best_epoch": 7,
      "epoch_sec": 44.73625087738037,
      "ms_per_step": 30.145721615485424,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04485445097088814,
      "mem_rss_mb": 670.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.0380045510828495,
      "train_loss": 0.038004563100760495,
      "train_aux": NaN,
      "val_kl": 0.04309185966849327,
      "best_val_kl": 0.042526062577962875,
      "best_epoch": 7,
      "epoch_sec": 44.67056083679199,
      "ms_per_step": 30.101456089482475,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04399602487683296,
      "mem_rss_mb": 659.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03621168062090874,
      "train_loss": 0.036211669034618484,
      "train_aux": NaN,
      "val_kl": 0.053508345037698746,
      "best_val_kl": 0.042526062577962875,
      "best_epoch": 7,
      "epoch_sec": 45.01563596725464,
      "ms_per_step": 30.333986500845445,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0432768352329731,
      "mem_rss_mb": 677.8,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03561844676733017,
      "train_loss": 0.03561845084213761,
      "train_aux": NaN,
      "val_kl": 0.04446069523692131,
      "best_val_kl": 0.042526062577962875,
      "best_epoch": 7,
      "epoch_sec": 45.4563250541687,
      "ms_per_step": 30.630946802000473,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042474355548620224,
      "mem_rss_mb": 703.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.034451380372047424,
      "train_loss": 0.03445137825453205,
      "train_aux": NaN,
      "val_kl": 0.042150117456912994,
      "best_val_kl": 0.042150117456912994,
      "best_epoch": 11,
      "epoch_sec": 45.37959909439087,
      "ms_per_step": 30.579244672770127,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041852064430713654,
      "mem_rss_mb": 725.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032804377377033234,
      "train_loss": 0.032804381309288484,
      "train_aux": NaN,
      "val_kl": 0.04322059825062752,
      "best_val_kl": 0.042150117456912994,
      "best_epoch": 11,
      "epoch_sec": 45.61487412452698,
      "ms_per_step": 30.73778579819877,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04118978977203369,
      "mem_rss_mb": 728.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.032030653208494186,
      "train_loss": 0.032030656158937985,
      "train_aux": NaN,
      "val_kl": 0.04436873644590378,
      "best_val_kl": 0.042150117456912994,
      "best_epoch": 11,
      "epoch_sec": 46.09779906272888,
      "ms_per_step": 31.0632069155855,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04064492508769035,
      "mem_rss_mb": 719.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.0318029522895813,
      "train_loss": 0.03180297625767718,
      "train_aux": NaN,
      "val_kl": 0.04188517481088638,
      "best_val_kl": 0.04188517481088638,
      "best_epoch": 14,
      "epoch_sec": 46.14891004562378,
      "ms_per_step": 31.09764827872222,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04018740728497505,
      "mem_rss_mb": 731.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.029836861416697502,
      "train_loss": 0.029836855644852372,
      "train_aux": NaN,
      "val_kl": 0.03901548311114311,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.39351296424866,
      "ms_per_step": 31.262475043294245,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03972047194838524,
      "mem_rss_mb": 701.6,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.029188083484768867,
      "train_loss": 0.029188091882094813,
      "train_aux": NaN,
      "val_kl": 0.04144186154007912,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.50631308555603,
      "ms_per_step": 31.338485906708915,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03922201320528984,
      "mem_rss_mb": 708.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.028521189466118813,
      "train_loss": 0.028521151618630402,
      "train_aux": NaN,
      "val_kl": 0.044919297099113464,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.73230957984924,
      "ms_per_step": 31.4907746494941,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038849033415317535,
      "mem_rss_mb": 717.8,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.028187718242406845,
      "train_loss": 0.028187700175119675,
      "train_aux": NaN,
      "val_kl": 0.042713459581136703,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 47.394193172454834,
      "ms_per_step": 31.936787852058515,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03852296248078346,
      "mem_rss_mb": 687.4,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02618759498000145,
      "train_loss": 0.026187614689222427,
      "train_aux": NaN,
      "val_kl": 0.04675934463739395,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 47.719603061676025,
      "ms_per_step": 32.15606675315096,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038291532546281815,
      "mem_rss_mb": 660.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.025621267035603523,
      "train_loss": 0.025621279825836566,
      "train_aux": NaN,
      "val_kl": 0.04412927106022835,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 48.38714122772217,
      "ms_per_step": 32.605890315176666,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038079883903265,
      "mem_rss_mb": 612.7,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02443454973399639,
      "train_loss": 0.02443454347493359,
      "train_aux": NaN,
      "val_kl": 0.042474716901779175,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 48.56729197502136,
      "ms_per_step": 32.727285697453745,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03787072375416756,
      "mem_rss_mb": 631.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.023735692724585533,
      "train_loss": 0.023735704098506942,
      "train_aux": NaN,
      "val_kl": 0.04600129649043083,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 48.72961902618408,
      "ms_per_step": 32.83667050281946,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03782564774155617,
      "mem_rss_mb": 642.5,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.023493336513638496,
      "train_loss": 0.02349334828287204,
      "train_aux": NaN,
      "val_kl": 0.04256139323115349,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 49.17162775993347,
      "ms_per_step": 33.134520053863525,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0378771610558033,
      "mem_rss_mb": 661.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02134939469397068,
      "train_loss": 0.021349377798814365,
      "train_aux": NaN,
      "val_kl": 0.04369209334254265,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 48.9658420085907,
      "ms_per_step": 32.995850410101546,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03798699751496315,
      "mem_rss_mb": 675.5,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.020702648907899857,
      "train_loss": 0.020702649957693796,
      "train_aux": NaN,
      "val_kl": 0.041938282549381256,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 49.578367948532104,
      "ms_per_step": 33.40860373890303,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038214944303035736,
      "mem_rss_mb": 675.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.020410403609275818,
      "train_loss": 0.020410405199616306,
      "train_aux": NaN,
      "val_kl": 0.048188403248786926,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 49.818259954452515,
      "ms_per_step": 33.57025603399765,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038456838577985764,
      "mem_rss_mb": 654.5,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01949026808142662,
      "train_loss": 0.01949026796538109,
      "train_aux": NaN,
      "val_kl": 0.0440991185605526,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 49.856425046920776,
      "ms_per_step": 33.59597375129432,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03876758739352226,
      "mem_rss_mb": 646.1,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.018617743626236916,
      "train_loss": 0.018617738432311938,
      "train_aux": NaN,
      "val_kl": 0.04718694090843201,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 50.03621697425842,
      "ms_per_step": 33.71712734114449,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03898758441209793,
      "mem_rss_mb": 656.8,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.017728351056575775,
      "train_loss": 0.017728346621157437,
      "train_aux": NaN,
      "val_kl": 0.04743736609816551,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 50.79427671432495,
      "ms_per_step": 34.22794926841304,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039324186742305756,
      "mem_rss_mb": 663.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.017536431550979614,
      "train_loss": 0.01753643563976025,
      "train_aux": NaN,
      "val_kl": 0.04546310007572174,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 51.887458086013794,
      "ms_per_step": 34.96459439758342,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03944576531648636,
      "mem_rss_mb": 643.3,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.01681271195411682,
      "train_loss": 0.016812717133338886,
      "train_aux": NaN,
      "val_kl": 0.04639798775315285,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 51.79730987548828,
      "ms_per_step": 34.9038476249921,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03969431668519974,
      "mem_rss_mb": 643.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.016521865501999855,
      "train_loss": 0.01652185108820425,
      "train_aux": NaN,
      "val_kl": 0.0499081164598465,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.66477179527283,
      "ms_per_step": 31.44526401298708,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03986287862062454,
      "mem_rss_mb": 616.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.015395640395581722,
      "train_loss": 0.015395644246699772,
      "train_aux": NaN,
      "val_kl": 0.04562929645180702,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.439754009246826,
      "ms_per_step": 30.61978032968115,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04001268744468689,
      "mem_rss_mb": 626.6,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.015003606677055359,
      "train_loss": 0.015003622346081385,
      "train_aux": NaN,
      "val_kl": 0.04522769898176193,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.50457811355591,
      "ms_per_step": 30.663462340671096,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040132876485586166,
      "mem_rss_mb": 626.5,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.015186471864581108,
      "train_loss": 0.015186462743972404,
      "train_aux": NaN,
      "val_kl": 0.045426540076732635,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.662025928497314,
      "ms_per_step": 30.76955925100897,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040261078625917435,
      "mem_rss_mb": 613.2,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.01431556697934866,
      "train_loss": 0.014315577289700161,
      "train_aux": NaN,
      "val_kl": 0.04699502885341644,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.39440608024597,
      "ms_per_step": 30.58922242604176,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04045411944389343,
      "mem_rss_mb": 604.7,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.014194000512361526,
      "train_loss": 0.014193998588488752,
      "train_aux": NaN,
      "val_kl": 0.04777733236551285,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.68481397628784,
      "ms_per_step": 30.78491507836108,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04067561402916908,
      "mem_rss_mb": 593.3,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013874326832592487,
      "train_loss": 0.013874326150509441,
      "train_aux": NaN,
      "val_kl": 0.045207638293504715,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.947818994522095,
      "ms_per_step": 30.962142179597098,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04077962040901184,
      "mem_rss_mb": 601.7,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013971668668091297,
      "train_loss": 0.013971680784307682,
      "train_aux": NaN,
      "val_kl": 0.049538273364305496,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.29247212409973,
      "ms_per_step": 31.19438822378688,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041072335094213486,
      "mem_rss_mb": 595.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012872694991528988,
      "train_loss": 0.012872688532226508,
      "train_aux": NaN,
      "val_kl": 0.04734010621905327,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.47033405303955,
      "ms_per_step": 31.31424127563312,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04131534323096275,
      "mem_rss_mb": 574.3,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012968286871910095,
      "train_loss": 0.012968287454287469,
      "train_aux": NaN,
      "val_kl": 0.046739980578422546,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.11076617240906,
      "ms_per_step": 31.07194486011392,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04152297228574753,
      "mem_rss_mb": 579.1,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.013112811371684074,
      "train_loss": 0.013112803287221532,
      "train_aux": NaN,
      "val_kl": 0.05175460875034332,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 46.54074501991272,
      "ms_per_step": 31.36168801880911,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04164457693696022,
      "mem_rss_mb": 576.0,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011777541600167751,
      "train_loss": 0.011777532040098725,
      "train_aux": NaN,
      "val_kl": 0.04999620467424393,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 45.270365953445435,
      "ms_per_step": 30.505637434936276,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04187311977148056,
      "mem_rss_mb": 588.9,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011810475960373878,
      "train_loss": 0.011810478105746883,
      "train_aux": NaN,
      "val_kl": 0.05015479028224945,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 40.91900610923767,
      "ms_per_step": 27.573454251507865,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042126722633838654,
      "mem_rss_mb": 612.8,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 45,
      "train_kl": 0.012786682695150375,
      "train_loss": 0.012786686703760196,
      "train_aux": NaN,
      "val_kl": 0.04662191867828369,
      "best_val_kl": 0.03901548311114311,
      "best_epoch": 15,
      "epoch_sec": 41.075555086135864,
      "ms_per_step": 27.678945475832794,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04235125705599785,
      "mem_rss_mb": 637.4,
      "mem_peak_rss_mb": 1295.5,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 2161.9755671024323,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1296 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.26,
      "used_gb": 5.97,
      "percent": 67.2
    },
    "epoch_sec_median": 46.14891004562378,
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
  "run_id": "az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43",
  "arch": "soffritto_ext",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt8a_gi_cosine3_K8_t0.8074_g0.1366_L1_10f_s43/train.log"
}
```

## Notes / caveats

Option 8A HPO best config (val chr6 only, 14 trials, val 0.03878) on both feature sets; honest final 200 ep / patience 30, test chr9 once.

## Conclusion

soffritto_ext[gi_cosine3_K8_t0.8074_g0.1366_L2] 10f seed 43: raw best val 0.03902@ep15; ema0.9999 val 0.03783@ep22 test 0.03546

