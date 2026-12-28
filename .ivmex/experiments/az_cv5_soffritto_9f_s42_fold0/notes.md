# Run az_cv5_soffritto_9f_s42_fold0

- **created_at:** 2026-12-27T17:44:36+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto 5-fold chromosome CV — fold 0 (held-out train chroms [2, 12, 15, 22])

## What was run

- model: `{"name": "soffritto_cv5_fold0(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "fold_train=[1, 3, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21] (held_out=[2, 12, 15, 22]) val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30, "min_delta": 1e-05, "n_folds": 5, "val_chroms": [6], "test_chroms": [9], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "no_record": false, "notes": "5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).", "tags": ["h1", "soffritto", "cv5", "option2"], "prefix": "az_cv5_soffritto_9f_s42", "folds": [[2, 12, 15, 22], [1, 11, 17, 21], [3, 10, 13, 19], [4, 8, 14, 20], [5, 7, 16, 18]], "fold_run_ids": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "fold_dirs": ["/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4"], "fold": 0, "held_out_chroms": [2, 12, 15, 22], "fold_train_chroms": [1, 3, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21]}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: 1127.2072372436523 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1488 MB; peak mps_driver 163 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.51, "used_gb": 7.05, "percent": 65.5}}`

## Eval protocol

fold scaler fit on fold-train chroms only; select/early-stop on val chr6; test chr9 once at fold end

## Training history

| epoch | train_kl | val_kl | epoch_sec | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|
| 1 | 0.11486 | 0.06480 | 26.67 | 162.8 | 713 |
| 2 | 0.05667 | 0.05345 | 25.21 | 162.8 | 733.6 |
| 3 | 0.05178 | 0.05715 | 24.97 | 162.8 | 752.8 |
| 4 | 0.04646 | 0.06032 | 24.89 | 162.8 | 771.8 |
| 5 | 0.04539 | 0.05407 | 24.9 | 162.8 | 790.9 |
| 6 | 0.04215 | 0.06572 | 24.91 | 162.8 | 807.8 |
| 7 | 0.04049 | 0.04529 | 24.92 | 162.8 | 826.8 |
| 8 | 0.03835 | 0.06176 | 24.95 | 162.8 | 843.6 |
| 9 | 0.03722 | 0.04920 | 24.95 | 162.8 | 861.4 |
| 10 | 0.03651 | 0.05103 | 24.95 | 162.8 | 879.2 |
| 11 | 0.03411 | 0.04602 | 24.95 | 162.8 | 896.3 |
| 12 | 0.03337 | 0.04631 | 24.96 | 162.8 | 912.8 |
| 13 | 0.03191 | 0.05068 | 25.14 | 162.8 | 932.2 |
| 14 | 0.03149 | 0.04194 | 25.12 | 162.8 | 950.6 |
| 15 | 0.02988 | 0.04740 | 25.13 | 162.8 | 968.8 |
| 16 | 0.02851 | 0.04547 | 25.13 | 162.8 | 986 |
| 17 | 0.02746 | 0.04495 | 25.17 | 162.8 | 1003 |
| 18 | 0.02711 | 0.04430 | 25.14 | 162.8 | 1022 |
| 19 | 0.02517 | 0.04932 | 25.12 | 162.8 | 1040 |
| 20 | 0.02456 | 0.06086 | 25.14 | 162.8 | 1059 |
| 21 | 0.02385 | 0.05037 | 25.12 | 162.8 | 1076 |
| 22 | 0.02217 | 0.04484 | 25.17 | 162.8 | 1095 |
| 23 | 0.02180 | 0.04858 | 25.15 | 162.8 | 1112 |
| 24 | 0.02047 | 0.04832 | 24.93 | 162.8 | 1130 |
| 25 | 0.02045 | 0.04858 | 25.18 | 162.8 | 1147 |
| 26 | 0.01927 | 0.04717 | 25.17 | 162.8 | 1165 |
| 27 | 0.01793 | 0.05116 | 25.14 | 162.8 | 1183 |
| 28 | 0.01764 | 0.04638 | 25.15 | 162.8 | 1201 |
| 29 | 0.01705 | 0.05091 | 25.15 | 162.8 | 1219 |
| 30 | 0.01667 | 0.05111 | 25.13 | 162.8 | 1237 |
| 31 | 0.01594 | 0.05270 | 25.1 | 162.8 | 1255 |
| 32 | 0.01525 | 0.04852 | 25.16 | 162.8 | 1274 |
| 33 | 0.01464 | 0.04607 | 25.19 | 162.8 | 1292 |
| 34 | 0.01505 | 0.04662 | 25.14 | 162.8 | 1310 |
| 35 | 0.01389 | 0.04917 | 25.23 | 162.8 | 1328 |
| 36 | 0.01389 | 0.04477 | 25.17 | 162.8 | 1346 |
| 37 | 0.01360 | 0.05685 | 25.15 | 162.8 | 1364 |
| 38 | 0.01282 | 0.04481 | 25.15 | 162.8 | 1381 |
| 39 | 0.01255 | 0.04973 | 25.18 | 162.8 | 1400 |
| 40 | 0.01214 | 0.04327 | 25.16 | 162.8 | 1418 |
| 41 | 0.01190 | 0.04891 | 25.2 | 162.8 | 1436 |
| 42 | 0.01169 | 0.04525 | 25.21 | 162.8 | 1453 |
| 43 | 0.01180 | 0.05086 | 25.19 | 162.8 | 1470 |
| 44 | 0.01112 | 0.04793 | 25.16 | 162.8 | 1488 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.041935306042432785,
    "best_epoch": 14,
    "epochs_run": 44,
    "epochs_cap": 200,
    "cap_binding": false,
    "val": {
      "KL": 0.04193530702343632,
      "MAE": 0.010350489196829607,
      "MSE": 0.0002727899273792949,
      "RMSE": 0.01651635333175259,
      "SpearmanR": 0.935949944373486,
      "Wasserstein": 0.44825916183216635,
      "KSstat": 0.28753366247755835,
      "KL_batchmean_rows": 0.041935306042432785
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.04193530702343632,
          "MAE": 0.010350489196829607,
          "MSE": 0.0002727899273792949,
          "RMSE": 0.01651635333175259,
          "SpearmanR": 0.935949944373486,
          "Wasserstein": 0.44825916183216635,
          "KSstat": 0.28753366247755835,
          "KL_batchmean_rows": 0.041935306042432785
        },
        "window_matched_kl": 0.041857365518808365
      }
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.04281686783145137,
      "MAE": 0.010239779296025413,
      "MSE": 0.000276603371297306,
      "RMSE": 0.016631397154097005,
      "SpearmanR": 0.9256540901036304,
      "Wasserstein": 0.4527981806469546,
      "KSstat": 0.28034255898366606,
      "KL_batchmean_rows": 0.04281686991453171
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.04281686783145137,
          "MAE": 0.010239779296025413,
          "MSE": 0.000276603371297306,
          "RMSE": 0.016631397154097005,
          "SpearmanR": 0.9256540901036304,
          "Wasserstein": 0.4527981806469546,
          "KSstat": 0.28034255898366606,
          "KL_batchmean_rows": 0.04281686991453171
        },
        "window_matched_kl": 0.042789507657289505
      }
    },
    "fold": 0,
    "held_out_chroms": [
      2,
      12,
      15,
      22
    ],
    "fold_train_chroms": [
      1,
      3,
      4,
      5,
      7,
      8,
      10,
      11,
      13,
      14,
      16,
      17,
      18,
      19,
      20,
      21
    ]
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.11486096587327815,
      "val_kl": 0.0647977963089943,
      "best_val_kl": 0.0647977963089943,
      "best_epoch": 1,
      "epoch_sec": 26.666927099227905,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 713.0
    },
    {
      "epoch": 2,
      "train_kl": 0.056668943674955445,
      "val_kl": 0.05344896391034126,
      "best_val_kl": 0.05344896391034126,
      "best_epoch": 2,
      "epoch_sec": 25.207223892211914,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 733.6
    },
    {
      "epoch": 3,
      "train_kl": 0.051784361051836675,
      "val_kl": 0.05715146288275719,
      "best_val_kl": 0.05344896391034126,
      "best_epoch": 2,
      "epoch_sec": 24.96897315979004,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 752.8
    },
    {
      "epoch": 4,
      "train_kl": 0.04646274758668946,
      "val_kl": 0.0603223480284214,
      "best_val_kl": 0.05344896391034126,
      "best_epoch": 2,
      "epoch_sec": 24.88866424560547,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 771.8
    },
    {
      "epoch": 5,
      "train_kl": 0.045387256911015084,
      "val_kl": 0.0540742352604866,
      "best_val_kl": 0.05344896391034126,
      "best_epoch": 2,
      "epoch_sec": 24.90426278114319,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 790.9
    },
    {
      "epoch": 6,
      "train_kl": 0.04215388609395594,
      "val_kl": 0.06572122871875763,
      "best_val_kl": 0.05344896391034126,
      "best_epoch": 2,
      "epoch_sec": 24.90847682952881,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 807.8
    },
    {
      "epoch": 7,
      "train_kl": 0.04049125201108004,
      "val_kl": 0.04529230296611786,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.924026250839233,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 826.8
    },
    {
      "epoch": 8,
      "train_kl": 0.038353903264055716,
      "val_kl": 0.06175612658262253,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.951973915100098,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 843.6
    },
    {
      "epoch": 9,
      "train_kl": 0.03722301757364349,
      "val_kl": 0.04919755831360817,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.946959018707275,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 861.4
    },
    {
      "epoch": 10,
      "train_kl": 0.03651428902403435,
      "val_kl": 0.05102935805916786,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.952592849731445,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 879.2
    },
    {
      "epoch": 11,
      "train_kl": 0.03411318519891795,
      "val_kl": 0.04601685702800751,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.948903799057007,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 896.3
    },
    {
      "epoch": 12,
      "train_kl": 0.033367169459950996,
      "val_kl": 0.046305425465106964,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 24.961161136627197,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 912.8
    },
    {
      "epoch": 13,
      "train_kl": 0.031908253136308545,
      "val_kl": 0.05067745968699455,
      "best_val_kl": 0.04529230296611786,
      "best_epoch": 7,
      "epoch_sec": 25.135016918182373,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 932.2
    },
    {
      "epoch": 14,
      "train_kl": 0.03149325114685463,
      "val_kl": 0.041935306042432785,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.122270345687866,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 950.6
    },
    {
      "epoch": 15,
      "train_kl": 0.02987800261425212,
      "val_kl": 0.047398753464221954,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.13023614883423,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 968.8
    },
    {
      "epoch": 16,
      "train_kl": 0.028507564387763064,
      "val_kl": 0.04547261446714401,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.125976085662842,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 986.0
    },
    {
      "epoch": 17,
      "train_kl": 0.027457688646684304,
      "val_kl": 0.044953931123018265,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.173190116882324,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1003.3
    },
    {
      "epoch": 18,
      "train_kl": 0.0271132857627727,
      "val_kl": 0.04429902136325836,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.14031481742859,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1021.5
    },
    {
      "epoch": 19,
      "train_kl": 0.02516917738031875,
      "val_kl": 0.04931763932108879,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.12220001220703,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1039.5
    },
    {
      "epoch": 20,
      "train_kl": 0.024563793048408493,
      "val_kl": 0.060862407088279724,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.143182039260864,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1058.7
    },
    {
      "epoch": 21,
      "train_kl": 0.02385232744917873,
      "val_kl": 0.050367262214422226,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.121652126312256,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1075.8
    },
    {
      "epoch": 22,
      "train_kl": 0.02216635711659185,
      "val_kl": 0.04483548924326897,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.170275926589966,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1094.6
    },
    {
      "epoch": 23,
      "train_kl": 0.021800700524320604,
      "val_kl": 0.04857612028717995,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.145164966583252,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1112.0
    },
    {
      "epoch": 24,
      "train_kl": 0.020469559881132325,
      "val_kl": 0.048319168388843536,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 24.930312156677246,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1129.8
    },
    {
      "epoch": 25,
      "train_kl": 0.020449833683970232,
      "val_kl": 0.048579782247543335,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.175415992736816,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1146.7
    },
    {
      "epoch": 26,
      "train_kl": 0.019273446602946467,
      "val_kl": 0.047168657183647156,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.16608214378357,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1164.8
    },
    {
      "epoch": 27,
      "train_kl": 0.01792694211378792,
      "val_kl": 0.05116235837340355,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.143140077590942,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1182.9
    },
    {
      "epoch": 28,
      "train_kl": 0.017637576565016324,
      "val_kl": 0.04638265073299408,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.150975942611694,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1201.0
    },
    {
      "epoch": 29,
      "train_kl": 0.0170534965139327,
      "val_kl": 0.0509105809032917,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.150233030319214,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1219.1
    },
    {
      "epoch": 30,
      "train_kl": 0.016671791498789074,
      "val_kl": 0.051112376153469086,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.13018012046814,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1237.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015943631165658206,
      "val_kl": 0.052697136998176575,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.0956449508667,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1254.9
    },
    {
      "epoch": 32,
      "train_kl": 0.01525011261284093,
      "val_kl": 0.048515114933252335,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.159438133239746,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1273.9
    },
    {
      "epoch": 33,
      "train_kl": 0.014641390727489366,
      "val_kl": 0.046072766184806824,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.189000129699707,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1292.2
    },
    {
      "epoch": 34,
      "train_kl": 0.015045383129356127,
      "val_kl": 0.04661903902888298,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.135226726531982,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1309.5
    },
    {
      "epoch": 35,
      "train_kl": 0.013888457519467797,
      "val_kl": 0.04917267709970474,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.230381965637207,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1328.4
    },
    {
      "epoch": 36,
      "train_kl": 0.013890641113187694,
      "val_kl": 0.04477015510201454,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.16892409324646,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1345.9
    },
    {
      "epoch": 37,
      "train_kl": 0.013602655857000979,
      "val_kl": 0.05684756860136986,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.154217004776,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1363.7
    },
    {
      "epoch": 38,
      "train_kl": 0.012819513769464956,
      "val_kl": 0.04480667784810066,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.15333604812622,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1381.0
    },
    {
      "epoch": 39,
      "train_kl": 0.012552938904042979,
      "val_kl": 0.049734994769096375,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.177448987960815,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1400.2
    },
    {
      "epoch": 40,
      "train_kl": 0.012144034090357015,
      "val_kl": 0.04326570779085159,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.163174152374268,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1417.9
    },
    {
      "epoch": 41,
      "train_kl": 0.011900841542138869,
      "val_kl": 0.04890938475728035,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.200459003448486,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1435.6
    },
    {
      "epoch": 42,
      "train_kl": 0.011687553173017824,
      "val_kl": 0.04525391757488251,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.205398082733154,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1452.9
    },
    {
      "epoch": 43,
      "train_kl": 0.011801318497096093,
      "val_kl": 0.05085946246981621,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.19008708000183,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1469.7
    },
    {
      "epoch": 44,
      "train_kl": 0.011123285313144516,
      "val_kl": 0.04792852699756622,
      "best_val_kl": 0.041935306042432785,
      "best_epoch": 14,
      "epoch_sec": 25.1642963886261,
      "steps": 1188,
      "mem_mps_driver_mb": 162.8,
      "mem_rss_mb": 1488.4
    }
  ],
  "duration_seconds": 1127.2072372436523,
  "run_id": "az_cv5_soffritto_9f_s42_fold0",
  "arch": "soffritto_cv5_fold",
  "fold": 0,
  "n_features": 9,
  "hic_col": null,
  "seed": 42
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0/best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0/train.log"
}
```

## Notes / caveats

5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).

## Conclusion

5-fold chrom CV fold 0 (held-out [2, 12, 15, 22], trained on 16 chroms): val chr6 KL 0.04194 (best 0.04194@ep14, 44 ep), test chr9 KL 0.04282

