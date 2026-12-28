# Run az_soffritto_ema_9f_s44

- **created_at:** 2026-12-27T17:25:11+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 44)

## What was run

- model: `{"name": "soffritto+EMA/SWA(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "averaging": {"ema_decays": [0.9999], "swa_windows": [5], "ema_warmup_epochs": 1.0}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_soffritto_ema_9f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "ema_decays": [0.9999], "ema_warmup_epochs": 1.0, "swa_windows": [5], "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_soffritto_ema_9f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 44)", "notes": "EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.", "tags": ["h1", "soffritto", "ema", "swa", "option2", "final"], "ema_tag": "ema0.9999", "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint"}`
- seed: 44
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ema_soffritto.py --n_features 9 --seed 44 --epochs 200 --patience 30 --fixed_ema 0.9999 --fixed_swa 5 --run_id az_soffritto_ema_9f_s44 --device mps --tags h1 soffritto ema swa option2 final --objective 'Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed 44)' --notes 'EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.'`
- duration: 1472.327183008194 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1693 MB; peak mps_driver_allocated 171 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.51, "used_gb": 7.03, "percent": 65.6}, "epoch_sec_median": 33.44347310066223, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end (final mode only) with each arm's best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09502 | 0.05332 | 32.64 | 22 | 171.3 | 743.9 |
| 2 | 0.05341 | 0.04924 | 33.22 | 22.38 | 171.3 | 778.9 |
| 3 | 0.04805 | 0.06174 | 33.25 | 22.4 | 171.3 | 803.7 |
| 4 | 0.04345 | 0.05563 | 33.27 | 22.42 | 171.3 | 828 |
| 5 | 0.04280 | 0.04267 | 33.28 | 22.43 | 171.3 | 851.1 |
| 6 | 0.04002 | 0.04207 | 33.35 | 22.47 | 171.3 | 875.2 |
| 7 | 0.03867 | 0.04308 | 33.31 | 22.45 | 171.3 | 899 |
| 8 | 0.03746 | 0.04664 | 33.36 | 22.48 | 171.3 | 921 |
| 9 | 0.03500 | 0.04615 | 33.31 | 22.45 | 171.3 | 949 |
| 10 | 0.03388 | 0.04237 | 33.38 | 22.49 | 171.3 | 971.8 |
| 11 | 0.03315 | 0.04364 | 33.38 | 22.49 | 171.3 | 992.5 |
| 12 | 0.03158 | 0.04022 | 33.42 | 22.52 | 171.3 | 1015 |
| 13 | 0.03057 | 0.04361 | 33.41 | 22.51 | 171.3 | 1037 |
| 14 | 0.02957 | 0.05103 | 33.31 | 22.44 | 171.3 | 1059 |
| 15 | 0.02899 | 0.04859 | 33.44 | 22.53 | 171.3 | 1081 |
| 16 | 0.02716 | 0.04563 | 33.43 | 22.53 | 171.3 | 1104 |
| 17 | 0.02712 | 0.04428 | 33.33 | 22.46 | 171.3 | 1127 |
| 18 | 0.02568 | 0.04390 | 33.43 | 22.52 | 171.3 | 1150 |
| 19 | 0.02483 | 0.04563 | 33.4 | 22.51 | 171.3 | 1172 |
| 20 | 0.02333 | 0.05019 | 33.49 | 22.56 | 171.3 | 1197 |
| 21 | 0.02280 | 0.04438 | 33.43 | 22.53 | 171.3 | 1220 |
| 22 | 0.02170 | 0.04565 | 33.52 | 22.59 | 171.3 | 1240 |
| 23 | 0.02090 | 0.04741 | 33.48 | 22.56 | 171.3 | 1264 |
| 24 | 0.01992 | 0.05311 | 33.53 | 22.6 | 171.3 | 1286 |
| 25 | 0.01884 | 0.05715 | 33.49 | 22.57 | 171.3 | 1308 |
| 26 | 0.01822 | 0.04787 | 33.45 | 22.54 | 171.3 | 1332 |
| 27 | 0.01729 | 0.05179 | 33.45 | 22.54 | 171.3 | 1353 |
| 28 | 0.01707 | 0.04989 | 33.44 | 22.54 | 171.3 | 1376 |
| 29 | 0.01648 | 0.05352 | 33.5 | 22.57 | 171.3 | 1398 |
| 30 | 0.01581 | 0.05011 | 33.46 | 22.55 | 171.3 | 1421 |
| 31 | 0.01526 | 0.04785 | 33.55 | 22.61 | 171.3 | 1445 |
| 32 | 0.01497 | 0.05452 | 33.5 | 22.58 | 171.3 | 1468 |
| 33 | 0.01520 | 0.05446 | 33.58 | 22.62 | 171.3 | 1488 |
| 34 | 0.01360 | 0.04903 | 33.47 | 22.55 | 171.3 | 1512 |
| 35 | 0.01372 | 0.04682 | 33.54 | 22.6 | 171.3 | 1533 |
| 36 | 0.01324 | 0.05566 | 33.49 | 22.56 | 171.3 | 1556 |
| 37 | 0.01367 | 0.04587 | 33.43 | 22.53 | 171.3 | 1578 |
| 38 | 0.01203 | 0.04794 | 33.44 | 22.54 | 171.3 | 1600 |
| 39 | 0.01201 | 0.04684 | 33.49 | 22.57 | 171.3 | 1624 |
| 40 | 0.01199 | 0.05058 | 33.61 | 22.65 | 171.3 | 1646 |
| 41 | 0.01203 | 0.04941 | 33.47 | 22.55 | 171.3 | 1668 |
| 42 | 0.01212 | 0.04824 | 33.55 | 22.61 | 171.3 | 1693 |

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
        "best_val_kl": 0.040219493210315704,
        "best_epoch": 12,
        "val": {
          "KL": 0.040219497708983455,
          "MAE": 0.010151977861452124,
          "MSE": 0.000264107964593626,
          "RMSE": 0.01625139885036442,
          "SpearmanR": 0.9390089331882557,
          "Wasserstein": 0.43659659552632196,
          "KSstat": 0.2885996409335727,
          "KL_batchmean_rows": 0.040219493210315704
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.040219497708983455,
              "MAE": 0.010151977861452124,
              "MSE": 0.000264107964593626,
              "RMSE": 0.01625139885036442,
              "SpearmanR": 0.9390089331882557,
              "Wasserstein": 0.43659659552632196,
              "KSstat": 0.2885996409335727,
              "KL_batchmean_rows": 0.040219493210315704
            },
            "window_matched_kl": 0.04011896252632141
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.042140983405897746,
          "MAE": 0.010193079443798393,
          "MSE": 0.00026996611186704716,
          "RMSE": 0.016430645509749372,
          "SpearmanR": 0.9260293807999992,
          "Wasserstein": 0.4539921305795734,
          "KSstat": 0.28122164246823955,
          "KL_batchmean_rows": 0.042140983045101166
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.042140983405897746,
              "MAE": 0.010193079443798393,
              "MSE": 0.00026996611186704716,
              "RMSE": 0.016430645509749372,
              "SpearmanR": 0.9260293807999992,
              "Wasserstein": 0.4539921305795734,
              "KSstat": 0.28122164246823955,
              "KL_batchmean_rows": 0.042140983045101166
            },
            "window_matched_kl": 0.04224061220884323
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.03801745921373367,
        "best_epoch": 20,
        "val": {
          "KL": 0.03801745848987258,
          "MAE": 0.009827336748822043,
          "MSE": 0.00024588543236349933,
          "RMSE": 0.015680734433166685,
          "SpearmanR": 0.9407036659495615,
          "Wasserstein": 0.4245617479766143,
          "KSstat": 0.2877206762417714,
          "KL_batchmean_rows": 0.03801745921373367
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03801745848987258,
              "MAE": 0.009827336748822043,
              "MSE": 0.00024588543236349933,
              "RMSE": 0.015680734433166685,
              "SpearmanR": 0.9407036659495615,
              "Wasserstein": 0.4245617479766143,
              "KSstat": 0.2877206762417714,
              "KL_batchmean_rows": 0.03801745921373367
            },
            "window_matched_kl": 0.03799615055322647
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03552201370889824,
          "MAE": 0.009354367256906729,
          "MSE": 0.00022200450529557698,
          "RMSE": 0.014899815612804642,
          "SpearmanR": 0.9340745764798112,
          "Wasserstein": 0.4178913392828695,
          "KSstat": 0.27986048094373867,
          "KL_batchmean_rows": 0.03552201762795448
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03552201370889824,
              "MAE": 0.009354367256906729,
              "MSE": 0.00022200450529557698,
              "RMSE": 0.014899815612804642,
              "SpearmanR": 0.9340745764798112,
              "Wasserstein": 0.4178913392828695,
              "KSstat": 0.27986048094373867,
              "KL_batchmean_rows": 0.03552201762795448
            },
            "window_matched_kl": 0.03538844734430313
          }
        }
      },
      "swa5": {
        "best_val_kl": 0.038393355906009674,
        "best_epoch": 14,
        "val": {
          "KL": 0.03839335627824115,
          "MAE": 0.00982923446103921,
          "MSE": 0.0002469558195909944,
          "RMSE": 0.015714828016589757,
          "SpearmanR": 0.9410527772217845,
          "Wasserstein": 0.42342695500579347,
          "KSstat": 0.28796379413524836,
          "KL_batchmean_rows": 0.038393355906009674
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03839335627824115,
              "MAE": 0.00982923446103921,
              "MSE": 0.0002469558195909944,
              "RMSE": 0.015714828016589757,
              "SpearmanR": 0.9410527772217845,
              "Wasserstein": 0.42342695500579347,
              "KSstat": 0.28796379413524836,
              "KL_batchmean_rows": 0.038393355906009674
            },
            "window_matched_kl": 0.03830547630786896
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03759161099649957,
          "MAE": 0.009645784898828355,
          "MSE": 0.0002358032769419503,
          "RMSE": 0.015355887370710633,
          "SpearmanR": 0.9307864067377708,
          "Wasserstein": 0.43220316731741415,
          "KSstat": 0.28034255898366606,
          "KL_batchmean_rows": 0.037591610103845596
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03759161099649957,
              "MAE": 0.009645784898828355,
              "MSE": 0.0002358032769419503,
              "RMSE": 0.015355887370710633,
              "SpearmanR": 0.9307864067377708,
              "Wasserstein": 0.43220316731741415,
              "KSstat": 0.28034255898366606,
              "KL_batchmean_rows": 0.037591610103845596
            },
            "window_matched_kl": 0.03758009895682335
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0950162550506259,
      "val_kl": 0.05332190543413162,
      "best_val_kl": 0.05332190543413162,
      "best_epoch": 1,
      "epoch_sec": 32.64223909378052,
      "ms_per_step": 21.99611798772272,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05782037228345871,
      "ema0.9999_mix50_val_kl": 0.05239242687821388,
      "mem_rss_mb": 743.9,
      "mem_peak_rss_mb": 743.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 2,
      "train_kl": 0.05340646759179991,
      "val_kl": 0.049242112785577774,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "epoch_sec": 33.2152259349823,
      "ms_per_step": 22.38222771899077,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05460001900792122,
      "ema0.9999_mix50_val_kl": 0.04677322134375572,
      "mem_rss_mb": 778.9,
      "mem_peak_rss_mb": 778.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04805395571794389,
      "val_kl": 0.06174013763666153,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "epoch_sec": 33.24561309814453,
      "ms_per_step": 22.4027042440327,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05149289220571518,
      "ema0.9999_mix50_val_kl": 0.052913326770067215,
      "mem_rss_mb": 803.7,
      "mem_peak_rss_mb": 803.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04344828614195047,
      "val_kl": 0.05563206598162651,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "epoch_sec": 33.266181230545044,
      "ms_per_step": 22.41656417152631,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04888702183961868,
      "ema0.9999_mix50_val_kl": 0.048588722944259644,
      "mem_rss_mb": 828.0,
      "mem_peak_rss_mb": 828.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 5,
      "train_kl": 0.042797359974515184,
      "val_kl": 0.0426718033850193,
      "best_val_kl": 0.0426718033850193,
      "best_epoch": 5,
      "epoch_sec": 33.28484296798706,
      "ms_per_step": 22.429139466298558,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04677300155162811,
      "ema0.9999_mix50_val_kl": 0.042176853865385056,
      "swa5_val_kl": 0.044224582612514496,
      "mem_rss_mb": 851.1,
      "mem_peak_rss_mb": 851.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 6,
      "train_kl": 0.040015899456079265,
      "val_kl": 0.04206607863306999,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.35197615623474,
      "ms_per_step": 22.47437746377004,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045204102993011475,
      "ema0.9999_mix50_val_kl": 0.04207997769117355,
      "swa5_val_kl": 0.04186177998781204,
      "mem_rss_mb": 875.2,
      "mem_peak_rss_mb": 875.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03867094452456959,
      "val_kl": 0.043083447962999344,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.309808015823364,
      "ms_per_step": 22.44596227481359,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04399598762392998,
      "ema0.9999_mix50_val_kl": 0.041066545993089676,
      "swa5_val_kl": 0.040070272982120514,
      "mem_rss_mb": 899.0,
      "mem_peak_rss_mb": 899.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03746476729561113,
      "val_kl": 0.04664440080523491,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.355732917785645,
      "ms_per_step": 22.476908974249085,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04293316602706909,
      "ema0.9999_mix50_val_kl": 0.042490504682064056,
      "swa5_val_kl": 0.039126522839069366,
      "mem_rss_mb": 921.0,
      "mem_peak_rss_mb": 921.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03500223881583771,
      "val_kl": 0.04615022614598274,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.30842399597168,
      "ms_per_step": 22.445029646881185,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04202395677566528,
      "ema0.9999_mix50_val_kl": 0.041460439562797546,
      "swa5_val_kl": 0.038902606815099716,
      "mem_rss_mb": 949.0,
      "mem_peak_rss_mb": 949.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03388408578289814,
      "val_kl": 0.04237396642565727,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.382299184799194,
      "ms_per_step": 22.49481077142803,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04125600680708885,
      "ema0.9999_mix50_val_kl": 0.03980941325426102,
      "swa5_val_kl": 0.038615547120571136,
      "mem_rss_mb": 971.8,
      "mem_peak_rss_mb": 971.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03314567825682693,
      "val_kl": 0.04364050179719925,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "epoch_sec": 33.38208889961243,
      "ms_per_step": 22.494669069819693,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04064180701971054,
      "ema0.9999_mix50_val_kl": 0.04031786322593689,
      "swa5_val_kl": 0.03890317305922508,
      "mem_rss_mb": 992.5,
      "mem_peak_rss_mb": 992.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03157959487613424,
      "val_kl": 0.040219493210315704,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.416935205459595,
      "ms_per_step": 22.51815040799164,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040062155574560165,
      "ema0.9999_mix50_val_kl": 0.037724800407886505,
      "swa5_val_kl": 0.03892771527171135,
      "mem_rss_mb": 1015.3,
      "mem_peak_rss_mb": 1015.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03057179329076274,
      "val_kl": 0.04360990226268768,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.406813859939575,
      "ms_per_step": 22.511330094298906,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03948364779353142,
      "ema0.9999_mix50_val_kl": 0.03963197022676468,
      "swa5_val_kl": 0.03871047869324684,
      "mem_rss_mb": 1037.0,
      "mem_peak_rss_mb": 1037.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029571421959658988,
      "val_kl": 0.05103374645113945,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.306782960891724,
      "ms_per_step": 22.443923828094153,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03902164101600647,
      "ema0.9999_mix50_val_kl": 0.03953428566455841,
      "swa5_val_kl": 0.038393355906009674,
      "mem_rss_mb": 1058.7,
      "mem_peak_rss_mb": 1058.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 15,
      "train_kl": 0.02899138410060346,
      "val_kl": 0.04858706146478653,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.43864917755127,
      "ms_per_step": 22.53278246465719,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03861945495009422,
      "ema0.9999_mix50_val_kl": 0.04084905609488487,
      "swa5_val_kl": 0.038719650357961655,
      "mem_rss_mb": 1081.1,
      "mem_peak_rss_mb": 1081.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 16,
      "train_kl": 0.027162529952050374,
      "val_kl": 0.045627061277627945,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.42907500267029,
      "ms_per_step": 22.52633086433308,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03836197778582573,
      "ema0.9999_mix50_val_kl": 0.03996777534484863,
      "swa5_val_kl": 0.0391896516084671,
      "mem_rss_mb": 1104.0,
      "mem_peak_rss_mb": 1104.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027115349214557005,
      "val_kl": 0.04428490996360779,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.32735204696655,
      "ms_per_step": 22.45778439822544,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03816608712077141,
      "ema0.9999_mix50_val_kl": 0.03841255232691765,
      "swa5_val_kl": 0.03976665437221527,
      "mem_rss_mb": 1126.9,
      "mem_peak_rss_mb": 1126.9,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025684239580698116,
      "val_kl": 0.043903447687625885,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.42546725273132,
      "ms_per_step": 22.52389976599146,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038099661469459534,
      "ema0.9999_mix50_val_kl": 0.03910436853766441,
      "swa5_val_kl": 0.039898794144392014,
      "mem_rss_mb": 1149.6,
      "mem_peak_rss_mb": 1149.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024829059615026763,
      "val_kl": 0.045631833374500275,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.40198802947998,
      "ms_per_step": 22.50807818698112,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038087278604507446,
      "ema0.9999_mix50_val_kl": 0.03991733863949776,
      "swa5_val_kl": 0.04101221263408661,
      "mem_rss_mb": 1172.3,
      "mem_peak_rss_mb": 1172.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023334816424615903,
      "val_kl": 0.050188228487968445,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.48578929901123,
      "ms_per_step": 22.564548045155817,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03801745921373367,
      "ema0.9999_mix50_val_kl": 0.04131707921624184,
      "swa5_val_kl": 0.041292138397693634,
      "mem_rss_mb": 1197.2,
      "mem_peak_rss_mb": 1197.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02280271356559087,
      "val_kl": 0.04438344016671181,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.43214988708496,
      "ms_per_step": 22.528402888871266,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03817370906472206,
      "ema0.9999_mix50_val_kl": 0.03952057287096977,
      "swa5_val_kl": 0.04084422439336777,
      "mem_rss_mb": 1219.7,
      "mem_peak_rss_mb": 1219.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021695113603101723,
      "val_kl": 0.04564931243658066,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.52205014228821,
      "ms_per_step": 22.58898257566591,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038311466574668884,
      "ema0.9999_mix50_val_kl": 0.0404057614505291,
      "swa5_val_kl": 0.04194307327270508,
      "mem_rss_mb": 1240.5,
      "mem_peak_rss_mb": 1240.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020903411799033832,
      "val_kl": 0.04741227254271507,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.4779851436615,
      "ms_per_step": 22.559289180364893,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038620080798864365,
      "ema0.9999_mix50_val_kl": 0.041244249790906906,
      "swa5_val_kl": 0.0424310676753521,
      "mem_rss_mb": 1264.5,
      "mem_peak_rss_mb": 1264.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019915299079457886,
      "val_kl": 0.053111620247364044,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.53270173072815,
      "ms_per_step": 22.596160195908457,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03900977969169617,
      "ema0.9999_mix50_val_kl": 0.04300346225500107,
      "swa5_val_kl": 0.04304765537381172,
      "mem_rss_mb": 1286.0,
      "mem_peak_rss_mb": 1286.0,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018837193871131305,
      "val_kl": 0.057152509689331055,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.48851704597473,
      "ms_per_step": 22.56638614957866,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03935607895255089,
      "ema0.9999_mix50_val_kl": 0.045356471091508865,
      "swa5_val_kl": 0.04446161538362503,
      "mem_rss_mb": 1308.2,
      "mem_peak_rss_mb": 1308.2,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018223637719952033,
      "val_kl": 0.047872018069028854,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.45257210731506,
      "ms_per_step": 22.54216449279991,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039791736751794815,
      "ema0.9999_mix50_val_kl": 0.04265772923827171,
      "swa5_val_kl": 0.04562411084771156,
      "mem_rss_mb": 1331.8,
      "mem_peak_rss_mb": 1331.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017289731178507173,
      "val_kl": 0.0517921969294548,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.446982860565186,
      "ms_per_step": 22.538398154019667,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04020316153764725,
      "ema0.9999_mix50_val_kl": 0.04403317719697952,
      "swa5_val_kl": 0.04706066846847534,
      "mem_rss_mb": 1353.1,
      "mem_peak_rss_mb": 1353.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017071035761171735,
      "val_kl": 0.04988571256399155,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.44347310066223,
      "ms_per_step": 22.536033086699618,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040582604706287384,
      "ema0.9999_mix50_val_kl": 0.04333331808447838,
      "swa5_val_kl": 0.04776478558778763,
      "mem_rss_mb": 1376.1,
      "mem_peak_rss_mb": 1376.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01648171886393746,
      "val_kl": 0.053522683680057526,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.500837087631226,
      "ms_per_step": 22.574688064441528,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040905945003032684,
      "ema0.9999_mix50_val_kl": 0.04488394781947136,
      "swa5_val_kl": 0.04774821177124977,
      "mem_rss_mb": 1397.6,
      "mem_peak_rss_mb": 1397.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015810936816023052,
      "val_kl": 0.0501074343919754,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.4612820148468,
      "ms_per_step": 22.548033702726954,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04124316945672035,
      "ema0.9999_mix50_val_kl": 0.04425618797540665,
      "swa5_val_kl": 0.047473590821027756,
      "mem_rss_mb": 1420.7,
      "mem_peak_rss_mb": 1420.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015258620968991391,
      "val_kl": 0.04785435274243355,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.5514349937439,
      "ms_per_step": 22.60878368850667,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04162659868597984,
      "ema0.9999_mix50_val_kl": 0.042753007262945175,
      "swa5_val_kl": 0.04707900807261467,
      "mem_rss_mb": 1444.6,
      "mem_peak_rss_mb": 1444.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014972081181799258,
      "val_kl": 0.05451873689889908,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.50197696685791,
      "ms_per_step": 22.575456177127972,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041902534663677216,
      "ema0.9999_mix50_val_kl": 0.04583099111914635,
      "swa5_val_kl": 0.04640470817685127,
      "mem_rss_mb": 1467.8,
      "mem_peak_rss_mb": 1467.8,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01520345433556218,
      "val_kl": 0.0544649176299572,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.57533383369446,
      "ms_per_step": 22.624888028095995,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042136263102293015,
      "ema0.9999_mix50_val_kl": 0.046342454850673676,
      "swa5_val_kl": 0.04718576744198799,
      "mem_rss_mb": 1488.5,
      "mem_peak_rss_mb": 1488.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013595793169675534,
      "val_kl": 0.04903268814086914,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.46599817276001,
      "ms_per_step": 22.551211706711598,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04245463013648987,
      "ema0.9999_mix50_val_kl": 0.04440780729055405,
      "swa5_val_kl": 0.046479277312755585,
      "mem_rss_mb": 1511.7,
      "mem_peak_rss_mb": 1511.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 35,
      "train_kl": 0.0137155904439118,
      "val_kl": 0.046820104122161865,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.53790903091431,
      "ms_per_step": 22.59966915829805,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0427589975297451,
      "ema0.9999_mix50_val_kl": 0.0438404455780983,
      "swa5_val_kl": 0.04629009962081909,
      "mem_rss_mb": 1533.1,
      "mem_peak_rss_mb": 1533.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013236204777316839,
      "val_kl": 0.05566248297691345,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.485767126083374,
      "ms_per_step": 22.564533103829767,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043067481368780136,
      "ema0.9999_mix50_val_kl": 0.04717455431818962,
      "swa5_val_kl": 0.04740956798195839,
      "mem_rss_mb": 1555.5,
      "mem_peak_rss_mb": 1555.5,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 37,
      "train_kl": 0.013667047462553098,
      "val_kl": 0.045867253094911575,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.427491188049316,
      "ms_per_step": 22.525263603806817,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04325571283698082,
      "ema0.9999_mix50_val_kl": 0.04355015605688095,
      "swa5_val_kl": 0.04621957987546921,
      "mem_rss_mb": 1578.3,
      "mem_peak_rss_mb": 1578.3,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012028384309225038,
      "val_kl": 0.04793601110577583,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.44475698471069,
      "ms_per_step": 22.53689823767567,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043453872203826904,
      "ema0.9999_mix50_val_kl": 0.04430915042757988,
      "swa5_val_kl": 0.044880207628011703,
      "mem_rss_mb": 1600.4,
      "mem_peak_rss_mb": 1600.4,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012008354935461684,
      "val_kl": 0.04684123024344444,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.492586851119995,
      "ms_per_step": 22.569128605876006,
      "steps": 1484,
      "ema0.9999_val_kl": 0.043652474880218506,
      "ema0.9999_mix50_val_kl": 0.0440739244222641,
      "swa5_val_kl": 0.04433601349592209,
      "mem_rss_mb": 1623.6,
      "mem_peak_rss_mb": 1623.6,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01198704162271008,
      "val_kl": 0.0505833700299263,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.60599708557129,
      "ms_per_step": 22.64555059674615,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04387913644313812,
      "ema0.9999_mix50_val_kl": 0.04498276486992836,
      "swa5_val_kl": 0.04425892233848572,
      "mem_rss_mb": 1645.7,
      "mem_peak_rss_mb": 1645.7,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012033544773764315,
      "val_kl": 0.04941068962216377,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.470507860183716,
      "ms_per_step": 22.554250579638623,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04400181025266647,
      "ema0.9999_mix50_val_kl": 0.0453677661716938,
      "swa5_val_kl": 0.044232189655303955,
      "mem_rss_mb": 1668.1,
      "mem_peak_rss_mb": 1668.1,
      "mem_mps_driver_mb": 171.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012121433928118363,
      "val_kl": 0.04824383556842804,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "epoch_sec": 33.54985594749451,
      "ms_per_step": 22.607719641168806,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04393652454018593,
      "ema0.9999_mix50_val_kl": 0.045043133199214935,
      "swa5_val_kl": 0.04421690106391907,
      "mem_rss_mb": 1693.4,
      "mem_peak_rss_mb": 1693.4,
      "mem_mps_driver_mb": 171.3
    }
  ],
  "duration_seconds": 1472.327183008194,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1693 MB; peak mps_driver_allocated 171 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.51,
      "used_gb": 7.03,
      "percent": 65.6
    },
    "epoch_sec_median": 33.44347310066223,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "soffritto+EMA/SWA(enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "averaging": {
      "ema_decays": [
        0.9999
      ],
      "swa_windows": [
        5
      ],
      "ema_warmup_epochs": 1.0
    }
  },
  "run_id": "az_soffritto_ema_9f_s44",
  "arch": "soffritto_ema_swa",
  "n_features": 9,
  "hic_col": null,
  "seed": 44,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "primary_arm": "ema0.9999"
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/ema_0.9999_best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/swa5_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/predictions_all_arms.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_soffritto_ema_9f_s44/train.log"
}
```

## Notes / caveats

EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed.

## Conclusion

soffritto+EMA/SWA 9f seed 44: raw best val 0.04022@ep12; ema0.9999 val 0.03802@ep20 test 0.03552; swa5 val 0.03839@ep14 test 0.03759

