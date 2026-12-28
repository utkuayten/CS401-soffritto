# Run az_cv5_soffritto_9f_s42_fold2

- **created_at:** 2026-12-27T18:19:15+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto 5-fold chromosome CV — fold 2 (held-out train chroms [3, 10, 13, 19])

## What was run

- model: `{"name": "soffritto_cv5_fold2(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "fold_train=[1, 2, 4, 5, 7, 8, 11, 12, 14, 15, 16, 17, 18, 20, 21, 22] (held_out=[3, 10, 13, 19]) val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30, "min_delta": 1e-05, "n_folds": 5, "val_chroms": [6], "test_chroms": [9], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "no_record": false, "notes": "5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).", "tags": ["h1", "soffritto", "cv5", "option2"], "prefix": "az_cv5_soffritto_9f_s42", "folds": [[2, 12, 15, 22], [1, 11, 17, 21], [3, 10, 13, 19], [4, 8, 14, 20], [5, 7, 16, 18]], "fold_run_ids": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "fold_dirs": ["/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4"], "fold": 2, "held_out_chroms": [3, 10, 13, 19], "fold_train_chroms": [1, 2, 4, 5, 7, 8, 11, 12, 14, 15, 16, 17, 18, 20, 21, 22]}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: 1087.0546970367432 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1982 MB; peak mps_driver 180 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.23, "used_gb": 6.91, "percent": 67.3}}`

## Eval protocol

fold scaler fit on fold-train chroms only; select/early-stop on val chr6; test chr9 once at fold end

## Training history

| epoch | train_kl | val_kl | epoch_sec | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|
| 1 | 0.10663 | 0.05676 | 25.07 | 179.6 | 1689 |
| 2 | 0.05589 | 0.05332 | 24.9 | 179.6 | 1574 |
| 3 | 0.04962 | 0.04697 | 23.85 | 179.6 | 1593 |
| 4 | 0.04598 | 0.04842 | 24.91 | 179.6 | 1613 |
| 5 | 0.04333 | 0.06507 | 24.65 | 179.6 | 1630 |
| 6 | 0.04074 | 0.04684 | 24.4 | 179.6 | 1648 |
| 7 | 0.03873 | 0.04827 | 24.8 | 179.6 | 1665 |
| 8 | 0.03747 | 0.05390 | 24.55 | 179.6 | 1684 |
| 9 | 0.03630 | 0.06494 | 24.24 | 179.6 | 1701 |
| 10 | 0.03570 | 0.05184 | 23.13 | 179.6 | 1720 |
| 11 | 0.03411 | 0.04152 | 24.79 | 179.6 | 1737 |
| 12 | 0.03280 | 0.04282 | 24.73 | 179.6 | 1754 |
| 13 | 0.03156 | 0.04226 | 24.83 | 179.6 | 1773 |
| 14 | 0.03035 | 0.04072 | 23.91 | 179.6 | 1780 |
| 15 | 0.02979 | 0.04525 | 23.91 | 179.6 | 1798 |
| 16 | 0.02831 | 0.04819 | 24.22 | 179.6 | 1817 |
| 17 | 0.02865 | 0.04662 | 24.61 | 179.6 | 1836 |
| 18 | 0.02606 | 0.04769 | 24.63 | 179.6 | 1854 |
| 19 | 0.02533 | 0.04123 | 24.18 | 179.6 | 1867 |
| 20 | 0.02437 | 0.04762 | 24.72 | 179.6 | 1885 |
| 21 | 0.02283 | 0.04827 | 24.53 | 179.6 | 1883 |
| 22 | 0.02240 | 0.04548 | 24.33 | 179.6 | 1901 |
| 23 | 0.02044 | 0.05225 | 24.68 | 179.6 | 1897 |
| 24 | 0.02108 | 0.04395 | 24.25 | 179.6 | 1908 |
| 25 | 0.01942 | 0.04365 | 24.96 | 179.6 | 1899 |
| 26 | 0.01878 | 0.04617 | 24.75 | 179.6 | 1891 |
| 27 | 0.01716 | 0.04682 | 24.25 | 179.6 | 1869 |
| 28 | 0.01736 | 0.04721 | 24.34 | 179.6 | 1867 |
| 29 | 0.01669 | 0.04942 | 24.44 | 179.6 | 1873 |
| 30 | 0.01598 | 0.04774 | 23.42 | 179.6 | 1879 |
| 31 | 0.01488 | 0.04739 | 24.14 | 179.6 | 1852 |
| 32 | 0.01503 | 0.04693 | 24.13 | 179.6 | 1850 |
| 33 | 0.01419 | 0.05031 | 24.03 | 179.6 | 1857 |
| 34 | 0.01504 | 0.04412 | 23.85 | 179.6 | 1875 |
| 35 | 0.01297 | 0.04574 | 24.01 | 179.6 | 1894 |
| 36 | 0.01379 | 0.04455 | 23.82 | 179.6 | 1913 |
| 37 | 0.01345 | 0.04748 | 24.55 | 179.6 | 1930 |
| 38 | 0.01276 | 0.04440 | 23.53 | 179.6 | 1948 |
| 39 | 0.01161 | 0.04825 | 23.76 | 179.6 | 1958 |
| 40 | 0.01217 | 0.04775 | 22.78 | 179.6 | 1973 |
| 41 | 0.01205 | 0.04566 | 23.61 | 179.6 | 1959 |
| 42 | 0.01143 | 0.04825 | 23.35 | 179.6 | 1964 |
| 43 | 0.01140 | 0.04782 | 23.71 | 179.6 | 1982 |
| 44 | 0.01178 | 0.04731 | 23.6 | 179.6 | 1982 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.04072060063481331,
    "best_epoch": 14,
    "epochs_run": 44,
    "epochs_cap": 200,
    "cap_binding": false,
    "val": {
      "KL": 0.04072060068477379,
      "MAE": 0.010094884558965721,
      "MSE": 0.00026580670040635444,
      "RMSE": 0.016303579374062446,
      "SpearmanR": 0.9378121145096693,
      "Wasserstein": 0.43425957869297394,
      "KSstat": 0.2874588569718731,
      "KL_batchmean_rows": 0.04072060063481331
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.04072060068477379,
          "MAE": 0.010094884558965721,
          "MSE": 0.00026580670040635444,
          "RMSE": 0.016303579374062446,
          "SpearmanR": 0.9378121145096693,
          "Wasserstein": 0.43425957869297394,
          "KSstat": 0.2874588569718731,
          "KL_batchmean_rows": 0.04072060063481331
        },
        "window_matched_kl": 0.040701862424612045
      }
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.0406289069484553,
      "MAE": 0.010012001002074295,
      "MSE": 0.00026034099674546044,
      "RMSE": 0.016135085892100495,
      "SpearmanR": 0.9315594423861209,
      "Wasserstein": 0.4334110515855393,
      "KSstat": 0.27929333030852993,
      "KL_batchmean_rows": 0.04062890633940697
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.0406289069484553,
          "MAE": 0.010012001002074295,
          "MSE": 0.00026034099674546044,
          "RMSE": 0.016135085892100495,
          "SpearmanR": 0.9315594423861209,
          "Wasserstein": 0.4334110515855393,
          "KSstat": 0.27929333030852993,
          "KL_batchmean_rows": 0.04062890633940697
        },
        "window_matched_kl": 0.040423810482025146
      }
    },
    "fold": 2,
    "held_out_chroms": [
      3,
      10,
      13,
      19
    ],
    "fold_train_chroms": [
      1,
      2,
      4,
      5,
      7,
      8,
      11,
      12,
      14,
      15,
      16,
      17,
      18,
      20,
      21,
      22
    ]
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10663029467829624,
      "val_kl": 0.05675826594233513,
      "best_val_kl": 0.05675826594233513,
      "best_epoch": 1,
      "epoch_sec": 25.070444107055664,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1689.2
    },
    {
      "epoch": 2,
      "train_kl": 0.055889274059509594,
      "val_kl": 0.05332019180059433,
      "best_val_kl": 0.05332019180059433,
      "best_epoch": 2,
      "epoch_sec": 24.899688005447388,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1574.4
    },
    {
      "epoch": 3,
      "train_kl": 0.04961789963841663,
      "val_kl": 0.0469655878841877,
      "best_val_kl": 0.0469655878841877,
      "best_epoch": 3,
      "epoch_sec": 23.852019786834717,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1593.4
    },
    {
      "epoch": 4,
      "train_kl": 0.045983401736210225,
      "val_kl": 0.048418376594781876,
      "best_val_kl": 0.0469655878841877,
      "best_epoch": 3,
      "epoch_sec": 24.907510995864868,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1613.4
    },
    {
      "epoch": 5,
      "train_kl": 0.04333006212491906,
      "val_kl": 0.06507016718387604,
      "best_val_kl": 0.0469655878841877,
      "best_epoch": 3,
      "epoch_sec": 24.65026617050171,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1630.0
    },
    {
      "epoch": 6,
      "train_kl": 0.04074402176172195,
      "val_kl": 0.04683821648359299,
      "best_val_kl": 0.04683821648359299,
      "best_epoch": 6,
      "epoch_sec": 24.398767232894897,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1647.5
    },
    {
      "epoch": 7,
      "train_kl": 0.03872769474590105,
      "val_kl": 0.048272762447595596,
      "best_val_kl": 0.04683821648359299,
      "best_epoch": 6,
      "epoch_sec": 24.80317211151123,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1665.4
    },
    {
      "epoch": 8,
      "train_kl": 0.037467933131305954,
      "val_kl": 0.053895968943834305,
      "best_val_kl": 0.04683821648359299,
      "best_epoch": 6,
      "epoch_sec": 24.553696632385254,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1684.4
    },
    {
      "epoch": 9,
      "train_kl": 0.03630130734955847,
      "val_kl": 0.0649443045258522,
      "best_val_kl": 0.04683821648359299,
      "best_epoch": 6,
      "epoch_sec": 24.24491596221924,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1701.1
    },
    {
      "epoch": 10,
      "train_kl": 0.035700373857543856,
      "val_kl": 0.05183880031108856,
      "best_val_kl": 0.04683821648359299,
      "best_epoch": 6,
      "epoch_sec": 23.127276182174683,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1719.8
    },
    {
      "epoch": 11,
      "train_kl": 0.034111921022437035,
      "val_kl": 0.04151774197816849,
      "best_val_kl": 0.04151774197816849,
      "best_epoch": 11,
      "epoch_sec": 24.787492990493774,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1737.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03280408281264154,
      "val_kl": 0.042822983115911484,
      "best_val_kl": 0.04151774197816849,
      "best_epoch": 11,
      "epoch_sec": 24.72879695892334,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1754.0
    },
    {
      "epoch": 13,
      "train_kl": 0.03156314446392783,
      "val_kl": 0.04226193204522133,
      "best_val_kl": 0.04151774197816849,
      "best_epoch": 11,
      "epoch_sec": 24.831881761550903,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1773.1
    },
    {
      "epoch": 14,
      "train_kl": 0.030345805641394268,
      "val_kl": 0.04072060063481331,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.906744956970215,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1780.3
    },
    {
      "epoch": 15,
      "train_kl": 0.02978546352679335,
      "val_kl": 0.045248765498399734,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.90548086166382,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1797.6
    },
    {
      "epoch": 16,
      "train_kl": 0.02831140869056418,
      "val_kl": 0.04819033294916153,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.22418999671936,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1817.1
    },
    {
      "epoch": 17,
      "train_kl": 0.028645734897981466,
      "val_kl": 0.04662274569272995,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.608316898345947,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1836.2
    },
    {
      "epoch": 18,
      "train_kl": 0.026061847762577053,
      "val_kl": 0.047691088169813156,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.63063907623291,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1853.8
    },
    {
      "epoch": 19,
      "train_kl": 0.025328667425735966,
      "val_kl": 0.04123353213071823,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.182733058929443,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1866.8
    },
    {
      "epoch": 20,
      "train_kl": 0.024365684531119914,
      "val_kl": 0.047617219388484955,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.7223219871521,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1884.9
    },
    {
      "epoch": 21,
      "train_kl": 0.022827417244816232,
      "val_kl": 0.04826616123318672,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.527324199676514,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1883.0
    },
    {
      "epoch": 22,
      "train_kl": 0.02240088404446938,
      "val_kl": 0.04547741636633873,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.32536816596985,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1901.1
    },
    {
      "epoch": 23,
      "train_kl": 0.020436074419460853,
      "val_kl": 0.0522540844976902,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.679664850234985,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1897.3
    },
    {
      "epoch": 24,
      "train_kl": 0.021080599673358773,
      "val_kl": 0.043948426842689514,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.249547958374023,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1908.5
    },
    {
      "epoch": 25,
      "train_kl": 0.019422401443693484,
      "val_kl": 0.04364684969186783,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.962185859680176,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1898.6
    },
    {
      "epoch": 26,
      "train_kl": 0.018781960919436933,
      "val_kl": 0.04617314413189888,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.753966093063354,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1890.7
    },
    {
      "epoch": 27,
      "train_kl": 0.017157183617930987,
      "val_kl": 0.04682299494743347,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.25342106819153,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1869.1
    },
    {
      "epoch": 28,
      "train_kl": 0.017355149066180266,
      "val_kl": 0.04720865562558174,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.340209245681763,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1867.0
    },
    {
      "epoch": 29,
      "train_kl": 0.016690243008005118,
      "val_kl": 0.0494237057864666,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.441728115081787,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1872.8
    },
    {
      "epoch": 30,
      "train_kl": 0.01597765290924998,
      "val_kl": 0.04774441942572594,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.41503405570984,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1879.4
    },
    {
      "epoch": 31,
      "train_kl": 0.014882970757135945,
      "val_kl": 0.04738651216030121,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.14186716079712,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1852.5
    },
    {
      "epoch": 32,
      "train_kl": 0.015032273128519172,
      "val_kl": 0.046928521245718,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.12969183921814,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1850.4
    },
    {
      "epoch": 33,
      "train_kl": 0.014192897178933569,
      "val_kl": 0.05031069368124008,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.031031131744385,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1857.3
    },
    {
      "epoch": 34,
      "train_kl": 0.01503679075248957,
      "val_kl": 0.04411546140909195,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.84757113456726,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1874.9
    },
    {
      "epoch": 35,
      "train_kl": 0.012972716620394743,
      "val_kl": 0.04574360325932503,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.011085033416748,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1893.7
    },
    {
      "epoch": 36,
      "train_kl": 0.013794035670950208,
      "val_kl": 0.044549018144607544,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.81760811805725,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1912.9
    },
    {
      "epoch": 37,
      "train_kl": 0.013452848491100124,
      "val_kl": 0.04747539386153221,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 24.549626111984253,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1930.4
    },
    {
      "epoch": 38,
      "train_kl": 0.012759477607170383,
      "val_kl": 0.04440455138683319,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.53498911857605,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1948.1
    },
    {
      "epoch": 39,
      "train_kl": 0.011606849310635154,
      "val_kl": 0.04824968799948692,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.761375904083252,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1957.8
    },
    {
      "epoch": 40,
      "train_kl": 0.012174021123545965,
      "val_kl": 0.04774904251098633,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 22.78402590751648,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1972.7
    },
    {
      "epoch": 41,
      "train_kl": 0.01205212297723468,
      "val_kl": 0.045658137649297714,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.608761072158813,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1958.9
    },
    {
      "epoch": 42,
      "train_kl": 0.011426220944203057,
      "val_kl": 0.048250336199998856,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.347264051437378,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1964.2
    },
    {
      "epoch": 43,
      "train_kl": 0.011395558762823187,
      "val_kl": 0.04782363399863243,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.710110187530518,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1982.0
    },
    {
      "epoch": 44,
      "train_kl": 0.011782375996094096,
      "val_kl": 0.04730634763836861,
      "best_val_kl": 0.04072060063481331,
      "best_epoch": 14,
      "epoch_sec": 23.6013822555542,
      "steps": 1189,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1981.6
    }
  ],
  "duration_seconds": 1087.0546970367432,
  "run_id": "az_cv5_soffritto_9f_s42_fold2",
  "arch": "soffritto_cv5_fold",
  "fold": 2,
  "n_features": 9,
  "hic_col": null,
  "seed": 42
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2/best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2/train.log"
}
```

## Notes / caveats

5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).

## Conclusion

5-fold chrom CV fold 2 (held-out [3, 10, 13, 19], trained on 16 chroms): val chr6 KL 0.04072 (best 0.04072@ep14, 44 ep), test chr9 KL 0.04063

