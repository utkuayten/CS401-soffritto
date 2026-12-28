# Run mh_autoformer_10f_teacher_s43

- **created_at:** 2026-12-24T00:00:42+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 43 --device mps --run_id mh_autoformer_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.24267 | 0.20933 | nan | 27.8 | 76.5 |
| 2 | 0.17841 | 0.19460 | nan | 27.2 | 74.8 |
| 3 | 0.17205 | 0.20444 | nan | 27.1 | 74.6 |
| 4 | 0.16181 | 0.21321 | nan | 27.2 | 75.0 |
| 5 | 0.16571 | 0.23782 | nan | 27.2 | 74.9 |
| 6 | 0.17610 | 0.22744 | nan | 27.2 | 75.0 |
| 7 | 0.18228 | 0.21178 | nan | 27.2 | 75.0 |
| 8 | 0.17293 | 0.21288 | nan | 27.3 | 75.1 |
| 9 | 0.16330 | 0.22786 | nan | 27.2 | 75.0 |
| 10 | 0.15459 | 0.22053 | nan | 27.3 | 75.1 |
| 11 | 0.17820 | 0.24350 | nan | 27.2 | 75.0 |
| 12 | 0.23969 | 0.34824 | nan | 27.2 | 75.1 |
| 13 | 0.28777 | 0.28692 | nan | 27.3 | 75.1 |
| 14 | 0.25860 | 0.30288 | nan | 27.3 | 75.1 |
| 15 | 0.27946 | 0.33771 | nan | 27.3 | 75.2 |
| 16 | 0.32045 | 0.34911 | nan | 27.3 | 75.3 |
| 17 | 0.36450 | 0.41745 | nan | 27.3 | 75.2 |
| 18 | 0.47586 | 0.51598 | nan | 27.5 | 75.7 |
| 19 | 0.55807 | 0.84129 | nan | 27.4 | 75.5 |
| 20 | 0.91814 | 1.03758 | nan | 27.5 | 75.8 |
| 21 | 0.90209 | 0.96766 | nan | 27.6 | 76.0 |
| 22 | 0.97765 | 0.70611 | nan | 27.6 | 76.0 |
| 23 | 0.95787 | 1.07291 | nan | 27.7 | 76.2 |
| 24 | 1.28319 | 1.51208 | nan | 27.8 | 76.6 |
| 25 | 1.67427 | 2.24118 | nan | 27.8 | 76.7 |
| 26 | 1.83818 | 2.25530 | nan | 27.9 | 77.0 |
| 27 | 2.90806 | 4.88045 | nan | 27.9 | 76.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.19459721631513982,
    "best_epoch": 2,
    "epochs_run": 27,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.1945971296910057,
      "MAE": 0.025676554271091303,
      "MSE": 0.0013713925856598107,
      "RMSE": 0.03703231812430611,
      "SpearmanR": 0.7805852071275439,
      "Wasserstein": 1.183844860371538,
      "KSstat": 0.3372167673716012,
      "KL_batchmean_rows": 0.19459721631513982
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.1916946765887346,
      "MAE": 0.025163207621715464,
      "MSE": 0.0013148410348816386,
      "RMSE": 0.03626073682210055,
      "SpearmanR": 0.7729667622592539,
      "Wasserstein": 1.172820570828664,
      "KSstat": 0.33307435543278086,
      "KL_batchmean_rows": 0.19169476370346042
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.24266679855910214,
      "val_kl": 0.20933494711930659,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.762085914611816,
      "ms_per_step": 76.47957552234661,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.20933494711930659,
      "best_epoch": 1,
      "mem_rss_mb": 748.1,
      "mem_peak_rss_mb": 748.1,
      "mem_mps_allocated_mb": 33.6,
      "mem_mps_driver_mb": 1220.9
    },
    {
      "epoch": 2,
      "train_kl": 0.17840569591555056,
      "val_kl": 0.19459721631513982,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.170426845550537,
      "ms_per_step": 74.84966073154418,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 849.8,
      "mem_peak_rss_mb": 849.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 3,
      "train_kl": 0.17204914432911833,
      "val_kl": 0.20444230831641805,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.095668077468872,
      "ms_per_step": 74.64371371203546,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 883.8,
      "mem_peak_rss_mb": 883.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 4,
      "train_kl": 0.1618086965369784,
      "val_kl": 0.21321484459130785,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.233038902282715,
      "ms_per_step": 75.02214573631602,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 918.2,
      "mem_peak_rss_mb": 918.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 5,
      "train_kl": 0.16570847405546624,
      "val_kl": 0.2378205354120076,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.17571997642517,
      "ms_per_step": 74.86424235929799,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 947.9,
      "mem_peak_rss_mb": 947.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 6,
      "train_kl": 0.17610422351471977,
      "val_kl": 0.2274387054212864,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.233264923095703,
      "ms_per_step": 75.02276838318376,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 973.1,
      "mem_peak_rss_mb": 973.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 7,
      "train_kl": 0.1822800793513122,
      "val_kl": 0.2117769062699148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.227141857147217,
      "ms_per_step": 75.00590043291244,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 998.4,
      "mem_peak_rss_mb": 998.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 8,
      "train_kl": 0.17293140883288108,
      "val_kl": 0.2128782819765212,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.25087881088257,
      "ms_per_step": 75.07129149003462,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1026.6,
      "mem_peak_rss_mb": 1026.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 9,
      "train_kl": 0.1632973732575569,
      "val_kl": 0.22786363330852588,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.22970700263977,
      "ms_per_step": 75.01296694942086,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1053.5,
      "mem_peak_rss_mb": 1053.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 10,
      "train_kl": 0.15459131584926086,
      "val_kl": 0.2205347833316492,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.254549980163574,
      "ms_per_step": 75.08140490403188,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1079.6,
      "mem_peak_rss_mb": 1079.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 11,
      "train_kl": 0.17820488019094652,
      "val_kl": 0.24350387077677285,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.233468770980835,
      "ms_per_step": 75.0233299476056,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1105.4,
      "mem_peak_rss_mb": 1105.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 12,
      "train_kl": 0.2396918243777325,
      "val_kl": 0.3482400652144971,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.24573588371277,
      "ms_per_step": 75.05712364659165,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1132.7,
      "mem_peak_rss_mb": 1132.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 13,
      "train_kl": 0.2877707539675321,
      "val_kl": 0.28691801261325617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.261607885360718,
      "ms_per_step": 75.10084816903779,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1160.9,
      "mem_peak_rss_mb": 1160.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 14,
      "train_kl": 0.2585969962200186,
      "val_kl": 0.30287730167999727,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.25395917892456,
      "ms_per_step": 75.07977735240925,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1189.0,
      "mem_peak_rss_mb": 1189.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 15,
      "train_kl": 0.2794587163475263,
      "val_kl": 0.33770603744645133,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.29069685935974,
      "ms_per_step": 75.18098308363565,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1217.4,
      "mem_peak_rss_mb": 1217.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 16,
      "train_kl": 0.3204486209170549,
      "val_kl": 0.34910950559863874,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.334842205047607,
      "ms_per_step": 75.30259560619176,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1243.1,
      "mem_peak_rss_mb": 1243.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 17,
      "train_kl": 0.3644997414724886,
      "val_kl": 0.4174549517674749,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.30085515975952,
      "ms_per_step": 75.20896738225764,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1268.5,
      "mem_peak_rss_mb": 1268.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 18,
      "train_kl": 0.4758551388404258,
      "val_kl": 0.5159755568489928,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.480021953582764,
      "ms_per_step": 75.7025398170324,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1294.1,
      "mem_peak_rss_mb": 1294.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 19,
      "train_kl": 0.5580717743920885,
      "val_kl": 0.841285011775544,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.417534828186035,
      "ms_per_step": 75.53039897571911,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1320.9,
      "mem_peak_rss_mb": 1320.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 20,
      "train_kl": 0.9181374896820583,
      "val_kl": 1.0375768286944156,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.513492822647095,
      "ms_per_step": 75.79474606789833,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1345.3,
      "mem_peak_rss_mb": 1345.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 21,
      "train_kl": 0.9020932281477064,
      "val_kl": 0.9676600407257541,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.605634927749634,
      "ms_per_step": 76.04858106818081,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1372.8,
      "mem_peak_rss_mb": 1372.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 22,
      "train_kl": 0.9776482614111309,
      "val_kl": 0.706107664540455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.58920192718506,
      "ms_per_step": 76.00331109417371,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1398.4,
      "mem_peak_rss_mb": 1398.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 23,
      "train_kl": 0.9578652771872266,
      "val_kl": 1.0729147504823806,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.672119140625,
      "ms_per_step": 76.23173316976585,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1425.5,
      "mem_peak_rss_mb": 1425.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 24,
      "train_kl": 1.2831938297952175,
      "val_kl": 1.512076833673114,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.80500602722168,
      "ms_per_step": 76.59781274716717,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1452.3,
      "mem_peak_rss_mb": 1452.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 25,
      "train_kl": 1.6742734255541125,
      "val_kl": 2.241178091919314,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.848758935928345,
      "ms_per_step": 76.71834417611115,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1479.9,
      "mem_peak_rss_mb": 1479.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 26,
      "train_kl": 1.838177868321579,
      "val_kl": 2.2552971370270605,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.937527179718018,
      "ms_per_step": 76.96288479261162,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1505.5,
      "mem_peak_rss_mb": 1505.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 27,
      "train_kl": 2.9080621086204674,
      "val_kl": 4.880454182696846,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.93090796470642,
      "ms_per_step": 76.94465004051355,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19459721631513982,
      "best_epoch": 2,
      "mem_rss_mb": 1530.7,
      "mem_peak_rss_mb": 1530.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    }
  ],
  "duration_seconds": 774.9439527988434,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1531 MB; peak mps_driver_allocated 1222 MB"
  },
  "model": {
    "name": "autoformer[teacher_history](enc_in=10)",
    "params_total": 808000,
    "params_trainable": 469552,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_layers": 1,
      "d_ff": 1024,
      "moving_avg": 25,
      "factor": 5,
      "dropout": 0.0,
      "embed_type": 1,
      "embed": "timeF",
      "freq": "w",
      "activation": "gelu"
    },
    "cond_hparams": null,
    "teacher": {
      "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
      "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
      "hidden_dim": 64,
      "num_layers": 4,
      "input_dim": 9,
      "num_classes": 16,
      "n_params": 338448,
      "hp_json_values": {
        "hidden_size": 64,
        "num_layers": 4
      },
      "inferred_from_state_dict": {
        "hidden": 64,
        "layers": 4,
        "input_dim": 9,
        "num_classes": 16
      },
      "cell": "H1",
      "frozen": true,
      "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
    }
  },
  "teacher": {
    "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
    "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
    "hidden_dim": 64,
    "num_layers": 4,
    "input_dim": 9,
    "num_classes": 16,
    "n_params": 338448,
    "hp_json_values": {
      "hidden_size": 64,
      "num_layers": 4
    },
    "inferred_from_state_dict": {
      "hidden": 64,
      "layers": 4,
      "input_dim": 9,
      "num_classes": 16
    },
    "cell": "H1",
    "frozen": true,
    "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
  },
  "run_id": "mh_autoformer_10f_teacher_s43",
  "arch": "autoformer",
  "mode": "teacher_history",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 43,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "num_windows": {
    "train": 46584,
    "val": 3310,
    "test": 2172
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 10f (HiC) seed 43: best val(chr6) KL 0.19460 at epoch 2 (27/150 epochs run, cap_binding=False); test(chr9) KL 0.19169, Sp 0.7730. reload_delta=0.00e+00

