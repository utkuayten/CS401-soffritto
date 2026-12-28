# Run az_cv5_soffritto_9f_s42_fold4

- **created_at:** 2026-12-27T18:56:30+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto 5-fold chromosome CV — fold 4 (held-out train chroms [5, 7, 16, 18])

## What was run

- model: `{"name": "soffritto_cv5_fold4(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "fold_train=[1, 2, 3, 4, 8, 10, 11, 12, 13, 14, 15, 17, 19, 20, 21, 22] (held_out=[5, 7, 16, 18]) val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30, "min_delta": 1e-05, "n_folds": 5, "val_chroms": [6], "test_chroms": [9], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "no_record": false, "notes": "5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).", "tags": ["h1", "soffritto", "cv5", "option2"], "prefix": "az_cv5_soffritto_9f_s42", "folds": [[2, 12, 15, 22], [1, 11, 17, 21], [3, 10, 13, 19], [4, 8, 14, 20], [5, 7, 16, 18]], "fold_run_ids": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "fold_dirs": ["/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4"], "fold": 4, "held_out_chroms": [5, 7, 16, 18], "fold_train_chroms": [1, 2, 3, 4, 8, 10, 11, 12, 13, 14, 15, 17, 19, 20, 21, 22]}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: 1092.2057762145996 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 2288 MB; peak mps_driver 180 MB", "system_memory": {"total_gb": 16.0, "available_gb": 4.88, "used_gb": 6.59, "percent": 69.5}}`

## Eval protocol

fold scaler fit on fold-train chroms only; select/early-stop on val chr6; test chr9 once at fold end

## Training history

| epoch | train_kl | val_kl | epoch_sec | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|
| 1 | 0.10680 | 0.07276 | 24.52 | 179.6 | 1981 |
| 2 | 0.05598 | 0.09343 | 24.46 | 179.6 | 1990 |
| 3 | 0.05103 | 0.05061 | 24.2 | 179.6 | 2008 |
| 4 | 0.04736 | 0.05108 | 23.98 | 179.6 | 2009 |
| 5 | 0.04411 | 0.04272 | 24.07 | 179.6 | 2005 |
| 6 | 0.04179 | 0.04581 | 24.41 | 179.6 | 2024 |
| 7 | 0.03974 | 0.05030 | 25.18 | 179.6 | 2021 |
| 8 | 0.03823 | 0.05707 | 23.72 | 179.6 | 2026 |
| 9 | 0.03746 | 0.06190 | 24.23 | 179.6 | 2021 |
| 10 | 0.03654 | 0.05613 | 23.92 | 179.6 | 2008 |
| 11 | 0.03396 | 0.04178 | 24.67 | 179.6 | 2022 |
| 12 | 0.03335 | 0.06024 | 23.27 | 179.6 | 2020 |
| 13 | 0.03286 | 0.04494 | 23.81 | 179.6 | 2029 |
| 14 | 0.03183 | 0.04082 | 24.36 | 179.6 | 2028 |
| 15 | 0.03030 | 0.04160 | 23.95 | 179.6 | 2044 |
| 16 | 0.02897 | 0.04419 | 24.03 | 179.6 | 2053 |
| 17 | 0.02747 | 0.04560 | 24.23 | 179.6 | 2070 |
| 18 | 0.02630 | 0.04208 | 23.61 | 179.6 | 2088 |
| 19 | 0.02509 | 0.04789 | 23.61 | 179.6 | 2106 |
| 20 | 0.02401 | 0.04606 | 23.51 | 179.6 | 2121 |
| 21 | 0.02320 | 0.04914 | 24.07 | 179.6 | 2119 |
| 22 | 0.02247 | 0.04939 | 24.39 | 179.6 | 2120 |
| 23 | 0.02173 | 0.04986 | 24.05 | 179.6 | 2123 |
| 24 | 0.02026 | 0.05335 | 24.22 | 179.6 | 2126 |
| 25 | 0.01924 | 0.05077 | 23.91 | 179.6 | 2127 |
| 26 | 0.01871 | 0.05143 | 23.78 | 179.6 | 2145 |
| 27 | 0.01759 | 0.05126 | 23.8 | 179.6 | 2163 |
| 28 | 0.01733 | 0.05576 | 23.69 | 179.6 | 2185 |
| 29 | 0.01826 | 0.04906 | 24.06 | 179.6 | 2202 |
| 30 | 0.01676 | 0.04849 | 23.16 | 179.6 | 2211 |
| 31 | 0.01553 | 0.05294 | 23.66 | 179.6 | 2218 |
| 32 | 0.01517 | 0.05471 | 23.88 | 179.6 | 2229 |
| 33 | 0.01467 | 0.04581 | 23.73 | 179.6 | 2222 |
| 34 | 0.01372 | 0.05519 | 23.64 | 179.6 | 2233 |
| 35 | 0.01370 | 0.05307 | 24.58 | 179.6 | 2251 |
| 36 | 0.01400 | 0.04955 | 24.85 | 179.6 | 2268 |
| 37 | 0.01272 | 0.05592 | 25.49 | 179.6 | 2273 |
| 38 | 0.01273 | 0.05030 | 25.75 | 179.6 | 2273 |
| 39 | 0.01182 | 0.04776 | 25.78 | 179.6 | 2288 |
| 40 | 0.01180 | 0.04673 | 25.99 | 179.6 | 2214 |
| 41 | 0.01194 | 0.05346 | 25.75 | 179.6 | 2231 |
| 42 | 0.01202 | 0.04883 | 25.72 | 179.6 | 2156 |
| 43 | 0.01096 | 0.05914 | 25.42 | 179.6 | 2173 |
| 44 | 0.01065 | 0.04790 | 25.84 | 179.6 | 2192 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.04082115367054939,
    "best_epoch": 14,
    "epochs_run": 44,
    "epochs_cap": 200,
    "cap_binding": false,
    "val": {
      "KL": 0.040821153867368135,
      "MAE": 0.010246900008546434,
      "MSE": 0.0002654643832719932,
      "RMSE": 0.01629307777161802,
      "SpearmanR": 0.939956771242729,
      "Wasserstein": 0.44067505360297904,
      "KSstat": 0.28586923997606223,
      "KL_batchmean_rows": 0.04082115367054939
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.040821153867368135,
          "MAE": 0.010246900008546434,
          "MSE": 0.0002654643832719932,
          "RMSE": 0.01629307777161802,
          "SpearmanR": 0.939956771242729,
          "Wasserstein": 0.44067505360297904,
          "KSstat": 0.28586923997606223,
          "KL_batchmean_rows": 0.04082115367054939
        },
        "window_matched_kl": 0.04074244201183319
      }
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.03998913936970057,
      "MAE": 0.00994541428807289,
      "MSE": 0.00025184011450567016,
      "RMSE": 0.01586947114763659,
      "SpearmanR": 0.9313314832759871,
      "Wasserstein": 0.43754806367523275,
      "KSstat": 0.2786978221415608,
      "KL_batchmean_rows": 0.03998913988471031
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.03998913936970057,
          "MAE": 0.00994541428807289,
          "MSE": 0.00025184011450567016,
          "RMSE": 0.01586947114763659,
          "SpearmanR": 0.9313314832759871,
          "Wasserstein": 0.43754806367523275,
          "KSstat": 0.2786978221415608,
          "KL_batchmean_rows": 0.03998913988471031
        },
        "window_matched_kl": 0.0400591604411602
      }
    },
    "fold": 4,
    "held_out_chroms": [
      5,
      7,
      16,
      18
    ],
    "fold_train_chroms": [
      1,
      2,
      3,
      4,
      8,
      10,
      11,
      12,
      13,
      14,
      15,
      17,
      19,
      20,
      21,
      22
    ]
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10679850046980055,
      "val_kl": 0.07276275753974915,
      "best_val_kl": 0.07276275753974915,
      "best_epoch": 1,
      "epoch_sec": 24.517159938812256,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1981.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05598087885378778,
      "val_kl": 0.09343454241752625,
      "best_val_kl": 0.07276275753974915,
      "best_epoch": 1,
      "epoch_sec": 24.461774110794067,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1989.7
    },
    {
      "epoch": 3,
      "train_kl": 0.05102541144941333,
      "val_kl": 0.05061286315321922,
      "best_val_kl": 0.05061286315321922,
      "best_epoch": 3,
      "epoch_sec": 24.199630737304688,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2007.6
    },
    {
      "epoch": 4,
      "train_kl": 0.047360910199540425,
      "val_kl": 0.051078181713819504,
      "best_val_kl": 0.05061286315321922,
      "best_epoch": 3,
      "epoch_sec": 23.980578184127808,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2009.2
    },
    {
      "epoch": 5,
      "train_kl": 0.04410628922497761,
      "val_kl": 0.0427200086414814,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 24.07412099838257,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2005.1
    },
    {
      "epoch": 6,
      "train_kl": 0.041792339742908344,
      "val_kl": 0.045807790011167526,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 24.41036891937256,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2024.2
    },
    {
      "epoch": 7,
      "train_kl": 0.03974179494603097,
      "val_kl": 0.0503038614988327,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 25.18228006362915,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2020.7
    },
    {
      "epoch": 8,
      "train_kl": 0.038232568077075584,
      "val_kl": 0.057068947702646255,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 23.72060799598694,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2026.2
    },
    {
      "epoch": 9,
      "train_kl": 0.03746337263885548,
      "val_kl": 0.06189814209938049,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 24.233778953552246,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2021.4
    },
    {
      "epoch": 10,
      "train_kl": 0.03654419854769636,
      "val_kl": 0.05612938851118088,
      "best_val_kl": 0.0427200086414814,
      "best_epoch": 5,
      "epoch_sec": 23.917305946350098,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2008.2
    },
    {
      "epoch": 11,
      "train_kl": 0.03396417187873468,
      "val_kl": 0.041778307408094406,
      "best_val_kl": 0.041778307408094406,
      "best_epoch": 11,
      "epoch_sec": 24.674160957336426,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2022.4
    },
    {
      "epoch": 12,
      "train_kl": 0.03334747483443141,
      "val_kl": 0.06023631989955902,
      "best_val_kl": 0.041778307408094406,
      "best_epoch": 11,
      "epoch_sec": 23.27453303337097,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2019.7
    },
    {
      "epoch": 13,
      "train_kl": 0.03285539197817092,
      "val_kl": 0.04493515193462372,
      "best_val_kl": 0.041778307408094406,
      "best_epoch": 11,
      "epoch_sec": 23.810549020767212,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2029.1
    },
    {
      "epoch": 14,
      "train_kl": 0.03182641820630011,
      "val_kl": 0.04082115367054939,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.36300802230835,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2027.5
    },
    {
      "epoch": 15,
      "train_kl": 0.03030486009916662,
      "val_kl": 0.04159862920641899,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.954787731170654,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2044.0
    },
    {
      "epoch": 16,
      "train_kl": 0.02896721955870734,
      "val_kl": 0.04419136047363281,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.02524995803833,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2052.6
    },
    {
      "epoch": 17,
      "train_kl": 0.02746966861114007,
      "val_kl": 0.045599717646837234,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.229254961013794,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2070.3
    },
    {
      "epoch": 18,
      "train_kl": 0.0263007901789168,
      "val_kl": 0.04208092764019966,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.613047122955322,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2087.9
    },
    {
      "epoch": 19,
      "train_kl": 0.02508663450958461,
      "val_kl": 0.0478888563811779,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.612107753753662,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2106.5
    },
    {
      "epoch": 20,
      "train_kl": 0.024007344009818604,
      "val_kl": 0.04605616629123688,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.513100147247314,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2121.4
    },
    {
      "epoch": 21,
      "train_kl": 0.023203739976213923,
      "val_kl": 0.04913511872291565,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.071306943893433,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2118.8
    },
    {
      "epoch": 22,
      "train_kl": 0.02247112277266036,
      "val_kl": 0.049390316009521484,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.3936870098114,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2120.5
    },
    {
      "epoch": 23,
      "train_kl": 0.021734570944277335,
      "val_kl": 0.049856457859277725,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.052402019500732,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2123.2
    },
    {
      "epoch": 24,
      "train_kl": 0.020256498964230176,
      "val_kl": 0.05334656313061714,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.21699571609497,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2125.9
    },
    {
      "epoch": 25,
      "train_kl": 0.01923956034161798,
      "val_kl": 0.0507674440741539,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.907788038253784,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2127.4
    },
    {
      "epoch": 26,
      "train_kl": 0.018712134002691946,
      "val_kl": 0.05143425613641739,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.775565147399902,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2145.4
    },
    {
      "epoch": 27,
      "train_kl": 0.01758742978855877,
      "val_kl": 0.05126158520579338,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.802207231521606,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2162.6
    },
    {
      "epoch": 28,
      "train_kl": 0.017334724842614727,
      "val_kl": 0.055758245289325714,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.68980383872986,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2185.2
    },
    {
      "epoch": 29,
      "train_kl": 0.01825825023105177,
      "val_kl": 0.049062330275774,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.063519954681396,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2202.5
    },
    {
      "epoch": 30,
      "train_kl": 0.016755488225176293,
      "val_kl": 0.04848609119653702,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.15795087814331,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2210.8
    },
    {
      "epoch": 31,
      "train_kl": 0.01553261315559206,
      "val_kl": 0.052940234541893005,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.659819841384888,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2217.8
    },
    {
      "epoch": 32,
      "train_kl": 0.015166273140248685,
      "val_kl": 0.0547134205698967,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.880136966705322,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2228.7
    },
    {
      "epoch": 33,
      "train_kl": 0.014671952249636378,
      "val_kl": 0.04581458121538162,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.72664785385132,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2222.1
    },
    {
      "epoch": 34,
      "train_kl": 0.013724688882637124,
      "val_kl": 0.05518917739391327,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 23.635925769805908,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2233.0
    },
    {
      "epoch": 35,
      "train_kl": 0.013699126665079643,
      "val_kl": 0.05307397618889809,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.582764863967896,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2251.0
    },
    {
      "epoch": 36,
      "train_kl": 0.013998838750824753,
      "val_kl": 0.04955361783504486,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 24.851716995239258,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2267.7
    },
    {
      "epoch": 37,
      "train_kl": 0.012721206364739465,
      "val_kl": 0.05592258647084236,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.49013900756836,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2272.9
    },
    {
      "epoch": 38,
      "train_kl": 0.012731679508957806,
      "val_kl": 0.05029752478003502,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.748836755752563,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2273.2
    },
    {
      "epoch": 39,
      "train_kl": 0.011817066533301194,
      "val_kl": 0.04775878041982651,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.783562898635864,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2287.9
    },
    {
      "epoch": 40,
      "train_kl": 0.0118038747278956,
      "val_kl": 0.04673250392079353,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.98984670639038,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2214.1
    },
    {
      "epoch": 41,
      "train_kl": 0.011936503528315028,
      "val_kl": 0.05346481502056122,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.748316049575806,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2231.0
    },
    {
      "epoch": 42,
      "train_kl": 0.012016973688296928,
      "val_kl": 0.04882592335343361,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.719653844833374,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2156.1
    },
    {
      "epoch": 43,
      "train_kl": 0.01096352046755185,
      "val_kl": 0.05913689732551575,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.42354106903076,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2173.3
    },
    {
      "epoch": 44,
      "train_kl": 0.010646771949016313,
      "val_kl": 0.04789668321609497,
      "best_val_kl": 0.04082115367054939,
      "best_epoch": 14,
      "epoch_sec": 25.844980001449585,
      "steps": 1183,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2192.3
    }
  ],
  "duration_seconds": 1092.2057762145996,
  "run_id": "az_cv5_soffritto_9f_s42_fold4",
  "arch": "soffritto_cv5_fold",
  "fold": 4,
  "n_features": 9,
  "hic_col": null,
  "seed": 42
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4/best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4/train.log"
}
```

## Notes / caveats

5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).

## Conclusion

5-fold chrom CV fold 4 (held-out [5, 7, 16, 18], trained on 16 chroms): val chr6 KL 0.04082 (best 0.04082@ep14, 44 ep), test chr9 KL 0.03999

