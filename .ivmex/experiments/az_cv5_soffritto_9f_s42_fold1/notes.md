# Run az_cv5_soffritto_9f_s42_fold1

- **created_at:** 2026-12-27T18:01:08+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto 5-fold chromosome CV — fold 1 (held-out train chroms [1, 11, 17, 21])

## What was run

- model: `{"name": "soffritto_cv5_fold1(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "fold_train=[2, 3, 4, 5, 7, 8, 10, 12, 13, 14, 15, 16, 18, 19, 20, 22] (held_out=[1, 11, 17, 21]) val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30, "min_delta": 1e-05, "n_folds": 5, "val_chroms": [6], "test_chroms": [9], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "no_record": false, "notes": "5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).", "tags": ["h1", "soffritto", "cv5", "option2"], "prefix": "az_cv5_soffritto_9f_s42", "folds": [[2, 12, 15, 22], [1, 11, 17, 21], [3, 10, 13, 19], [4, 8, 14, 20], [5, 7, 16, 18]], "fold_run_ids": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "fold_dirs": ["/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4"], "fold": 1, "held_out_chroms": [1, 11, 17, 21], "fold_train_chroms": [2, 3, 4, 5, 7, 8, 10, 12, 13, 14, 15, 16, 18, 19, 20, 22]}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: 991.391979932785 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 2038 MB; peak mps_driver 172 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.31, "used_gb": 7.01, "percent": 66.8}}`

## Eval protocol

fold scaler fit on fold-train chroms only; select/early-stop on val chr6; test chr9 once at fold end

## Training history

| epoch | train_kl | val_kl | epoch_sec | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|
| 1 | 0.11055 | 0.06373 | 25.7 | 171.6 | 1583 |
| 2 | 0.05574 | 0.05375 | 25.31 | 171.6 | 1601 |
| 3 | 0.04942 | 0.04879 | 25.23 | 171.6 | 1621 |
| 4 | 0.04591 | 0.04786 | 25.24 | 171.6 | 1638 |
| 5 | 0.04302 | 0.04590 | 25.2 | 171.6 | 1655 |
| 6 | 0.04050 | 0.04747 | 25.22 | 171.6 | 1673 |
| 7 | 0.04036 | 0.04483 | 25.24 | 171.6 | 1692 |
| 8 | 0.03870 | 0.05797 | 25.26 | 171.6 | 1710 |
| 9 | 0.03727 | 0.04211 | 25.23 | 171.6 | 1728 |
| 10 | 0.03543 | 0.04226 | 25.2 | 171.6 | 1746 |
| 11 | 0.03500 | 0.05100 | 25.21 | 171.6 | 1763 |
| 12 | 0.03319 | 0.04236 | 25.26 | 171.6 | 1782 |
| 13 | 0.03222 | 0.04724 | 25.2 | 171.6 | 1802 |
| 14 | 0.03162 | 0.04216 | 25.16 | 171.6 | 1818 |
| 15 | 0.03033 | 0.04760 | 25.23 | 171.6 | 1836 |
| 16 | 0.02923 | 0.05076 | 25.17 | 171.6 | 1854 |
| 17 | 0.02840 | 0.05008 | 25.24 | 171.6 | 1871 |
| 18 | 0.02732 | 0.05183 | 25.2 | 171.6 | 1889 |
| 19 | 0.02614 | 0.04671 | 25.2 | 171.6 | 1908 |
| 20 | 0.02556 | 0.04800 | 25.18 | 171.6 | 1926 |
| 21 | 0.02370 | 0.05022 | 25.2 | 171.6 | 1945 |
| 22 | 0.02282 | 0.05040 | 25.23 | 171.6 | 1902 |
| 23 | 0.02122 | 0.05049 | 23.71 | 171.6 | 1920 |
| 24 | 0.02129 | 0.05379 | 24.34 | 171.6 | 1937 |
| 25 | 0.01941 | 0.05385 | 24.57 | 171.6 | 1955 |
| 26 | 0.01874 | 0.04778 | 23.87 | 171.6 | 1974 |
| 27 | 0.01803 | 0.05920 | 24.44 | 171.6 | 1991 |
| 28 | 0.01801 | 0.05197 | 25.17 | 171.6 | 2011 |
| 29 | 0.01640 | 0.05719 | 24.31 | 171.6 | 2027 |
| 30 | 0.01542 | 0.04918 | 23.73 | 171.6 | 2034 |
| 31 | 0.01596 | 0.04789 | 23.98 | 171.6 | 2038 |
| 32 | 0.01478 | 0.05550 | 24.64 | 171.6 | 2033 |
| 33 | 0.01430 | 0.05382 | 24.53 | 171.6 | 1991 |
| 34 | 0.01376 | 0.04720 | 24.52 | 171.6 | 1976 |
| 35 | 0.01478 | 0.05020 | 24.81 | 171.6 | 1947 |
| 36 | 0.01302 | 0.05310 | 24.74 | 171.6 | 1892 |
| 37 | 0.01330 | 0.05276 | 25.15 | 171.6 | 1909 |
| 38 | 0.01351 | 0.06029 | 24.79 | 171.6 | 1926 |
| 39 | 0.01237 | 0.06036 | 24.62 | 171.6 | 1873 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.04210800305008888,
    "best_epoch": 9,
    "epochs_run": 39,
    "epochs_cap": 200,
    "cap_binding": false,
    "val": {
      "KL": 0.04210799961880398,
      "MAE": 0.010449843457826034,
      "MSE": 0.000273829555506593,
      "RMSE": 0.016547796092126376,
      "SpearmanR": 0.9366803775439686,
      "Wasserstein": 0.4513955105731917,
      "KSstat": 0.29331238779174146,
      "KL_batchmean_rows": 0.04210800305008888
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.04210799961880398,
          "MAE": 0.010449843457826034,
          "MSE": 0.000273829555506593,
          "RMSE": 0.016547796092126376,
          "SpearmanR": 0.9366803775439686,
          "Wasserstein": 0.4513955105731917,
          "KSstat": 0.29331238779174146,
          "KL_batchmean_rows": 0.04210800305008888
        },
        "window_matched_kl": 0.042051684111356735
      }
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.043608910677085326,
      "MAE": 0.010564102496221433,
      "MSE": 0.0002837723290453039,
      "RMSE": 0.01684554329920243,
      "SpearmanR": 0.9241129634393752,
      "Wasserstein": 0.47109383005104016,
      "KSstat": 0.2849931941923775,
      "KL_batchmean_rows": 0.04360891133546829
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.043608910677085326,
          "MAE": 0.010564102496221433,
          "MSE": 0.0002837723290453039,
          "RMSE": 0.01684554329920243,
          "SpearmanR": 0.9241129634393752,
          "Wasserstein": 0.47109383005104016,
          "KSstat": 0.2849931941923775,
          "KL_batchmean_rows": 0.04360891133546829
        },
        "window_matched_kl": 0.04371769353747368
      }
    },
    "fold": 1,
    "held_out_chroms": [
      1,
      11,
      17,
      21
    ],
    "fold_train_chroms": [
      2,
      3,
      4,
      5,
      7,
      8,
      10,
      12,
      13,
      14,
      15,
      16,
      18,
      19,
      20,
      22
    ]
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.11055050040332932,
      "val_kl": 0.06372712552547455,
      "best_val_kl": 0.06372712552547455,
      "best_epoch": 1,
      "epoch_sec": 25.703078985214233,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1583.1
    },
    {
      "epoch": 2,
      "train_kl": 0.055739013328969245,
      "val_kl": 0.0537540577352047,
      "best_val_kl": 0.0537540577352047,
      "best_epoch": 2,
      "epoch_sec": 25.305015087127686,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1601.4
    },
    {
      "epoch": 3,
      "train_kl": 0.04942377397825623,
      "val_kl": 0.04878777265548706,
      "best_val_kl": 0.04878777265548706,
      "best_epoch": 3,
      "epoch_sec": 25.234801054000854,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1620.6
    },
    {
      "epoch": 4,
      "train_kl": 0.045905961027377706,
      "val_kl": 0.047860968858003616,
      "best_val_kl": 0.047860968858003616,
      "best_epoch": 4,
      "epoch_sec": 25.236515760421753,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1637.8
    },
    {
      "epoch": 5,
      "train_kl": 0.04302462478758504,
      "val_kl": 0.04590349644422531,
      "best_val_kl": 0.04590349644422531,
      "best_epoch": 5,
      "epoch_sec": 25.19710898399353,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1655.2
    },
    {
      "epoch": 6,
      "train_kl": 0.0404985908012444,
      "val_kl": 0.04747297987341881,
      "best_val_kl": 0.04590349644422531,
      "best_epoch": 5,
      "epoch_sec": 25.22192096710205,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1673.2
    },
    {
      "epoch": 7,
      "train_kl": 0.04035615494752343,
      "val_kl": 0.04482867568731308,
      "best_val_kl": 0.04482867568731308,
      "best_epoch": 7,
      "epoch_sec": 25.243374824523926,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1691.9
    },
    {
      "epoch": 8,
      "train_kl": 0.03869500241472333,
      "val_kl": 0.0579671673476696,
      "best_val_kl": 0.04482867568731308,
      "best_epoch": 7,
      "epoch_sec": 25.2583909034729,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1709.6
    },
    {
      "epoch": 9,
      "train_kl": 0.037274707900607405,
      "val_kl": 0.04210800305008888,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.23497700691223,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1727.6
    },
    {
      "epoch": 10,
      "train_kl": 0.0354272428608361,
      "val_kl": 0.042263634502887726,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.198684215545654,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1746.1
    },
    {
      "epoch": 11,
      "train_kl": 0.03499580102243679,
      "val_kl": 0.05100126564502716,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.208688974380493,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1763.4
    },
    {
      "epoch": 12,
      "train_kl": 0.03319390836433566,
      "val_kl": 0.04235871881246567,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.263937950134277,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1782.4
    },
    {
      "epoch": 13,
      "train_kl": 0.032217547780023184,
      "val_kl": 0.04723647981882095,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.203891038894653,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1801.5
    },
    {
      "epoch": 14,
      "train_kl": 0.031618935501463004,
      "val_kl": 0.04216182231903076,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.156047105789185,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1818.2
    },
    {
      "epoch": 15,
      "train_kl": 0.030332938782308243,
      "val_kl": 0.04759534075856209,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.22987389564514,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1836.3
    },
    {
      "epoch": 16,
      "train_kl": 0.029227684707135795,
      "val_kl": 0.050760649144649506,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.166321754455566,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1853.7
    },
    {
      "epoch": 17,
      "train_kl": 0.02839517113526516,
      "val_kl": 0.050077810883522034,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.244343996047974,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1871.2
    },
    {
      "epoch": 18,
      "train_kl": 0.027324331248706434,
      "val_kl": 0.05182521417737007,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.197898864746094,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1888.8
    },
    {
      "epoch": 19,
      "train_kl": 0.02613559341081303,
      "val_kl": 0.04670746251940727,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.19617509841919,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1908.0
    },
    {
      "epoch": 20,
      "train_kl": 0.02556383635096757,
      "val_kl": 0.048004601150751114,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.175492763519287,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1926.4
    },
    {
      "epoch": 21,
      "train_kl": 0.023697252428235803,
      "val_kl": 0.05022141709923744,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.196765899658203,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1945.1
    },
    {
      "epoch": 22,
      "train_kl": 0.022818699127597496,
      "val_kl": 0.05040118470788002,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.23242688179016,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1901.8
    },
    {
      "epoch": 23,
      "train_kl": 0.021224270731194574,
      "val_kl": 0.0504893884062767,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 23.712866067886353,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1919.5
    },
    {
      "epoch": 24,
      "train_kl": 0.021288517753186312,
      "val_kl": 0.05379024147987366,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.339715003967285,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1937.4
    },
    {
      "epoch": 25,
      "train_kl": 0.01941181023175968,
      "val_kl": 0.05384717136621475,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.57294988632202,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1954.7
    },
    {
      "epoch": 26,
      "train_kl": 0.018739857802192967,
      "val_kl": 0.04777585342526436,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 23.867199182510376,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1973.6
    },
    {
      "epoch": 27,
      "train_kl": 0.018027329654672016,
      "val_kl": 0.05919615179300308,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.444927215576172,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1991.4
    },
    {
      "epoch": 28,
      "train_kl": 0.018005076767385098,
      "val_kl": 0.051974669098854065,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.166918754577637,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 2010.7
    },
    {
      "epoch": 29,
      "train_kl": 0.016404998096391656,
      "val_kl": 0.05718502029776573,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.307343006134033,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 2027.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015418605881593082,
      "val_kl": 0.04917873814702034,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 23.734220027923584,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 2033.6
    },
    {
      "epoch": 31,
      "train_kl": 0.015957030042424332,
      "val_kl": 0.047893088310956955,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 23.97610592842102,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 2038.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014781566373470677,
      "val_kl": 0.055504459887742996,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.644545793533325,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 2033.0
    },
    {
      "epoch": 33,
      "train_kl": 0.014299918307536916,
      "val_kl": 0.05382180213928223,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.533896923065186,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1991.1
    },
    {
      "epoch": 34,
      "train_kl": 0.013758240899395107,
      "val_kl": 0.047197360545396805,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.518669843673706,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1975.6
    },
    {
      "epoch": 35,
      "train_kl": 0.014783876136954288,
      "val_kl": 0.0501970574259758,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.810730934143066,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1946.8
    },
    {
      "epoch": 36,
      "train_kl": 0.013020093173593749,
      "val_kl": 0.05309639498591423,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.735980987548828,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1892.3
    },
    {
      "epoch": 37,
      "train_kl": 0.013295787233667167,
      "val_kl": 0.05275645852088928,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 25.149179220199585,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1909.2
    },
    {
      "epoch": 38,
      "train_kl": 0.013505052343645147,
      "val_kl": 0.06028624251484871,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.790656805038452,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1925.5
    },
    {
      "epoch": 39,
      "train_kl": 0.012373859236502317,
      "val_kl": 0.06035757064819336,
      "best_val_kl": 0.04210800305008888,
      "best_epoch": 9,
      "epoch_sec": 24.623632669448853,
      "steps": 1190,
      "mem_mps_driver_mb": 171.6,
      "mem_rss_mb": 1873.1
    }
  ],
  "duration_seconds": 991.391979932785,
  "run_id": "az_cv5_soffritto_9f_s42_fold1",
  "arch": "soffritto_cv5_fold",
  "fold": 1,
  "n_features": 9,
  "hic_col": null,
  "seed": 42
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1/best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1/train.log"
}
```

## Notes / caveats

5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).

## Conclusion

5-fold chrom CV fold 1 (held-out [1, 11, 17, 21], trained on 16 chroms): val chr6 KL 0.04211 (best 0.04211@ep9, 39 ep), test chr9 KL 0.04361

