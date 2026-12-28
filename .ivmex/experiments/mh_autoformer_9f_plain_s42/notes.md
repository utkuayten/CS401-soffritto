# Run mh_autoformer_9f_plain_s42

- **created_at:** 2026-12-23T20:40:38+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 7f4796f94dadd07d5bf7e4fe30dfb9e3a38c1bf1 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_autoformer_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.29345 | 0.22900 | nan | 22.2 | 61.1 |
| 2 | 0.18258 | 0.22121 | nan | 19.9 | 54.9 |
| 3 | 0.15668 | 0.19951 | nan | 19.9 | 54.7 |
| 4 | 0.13881 | 0.18633 | nan | 19.9 | 54.8 |
| 5 | 0.12690 | 0.18318 | nan | 19.9 | 54.8 |
| 6 | 0.11905 | 0.17447 | nan | 19.9 | 54.8 |
| 7 | 0.11249 | 0.16982 | nan | 19.9 | 54.7 |
| 8 | 0.10856 | 0.16421 | nan | 19.9 | 54.9 |
| 9 | 0.10582 | 0.16926 | nan | 19.8 | 54.7 |
| 10 | 0.10305 | 0.17065 | nan | 20.1 | 55.3 |
| 11 | 0.10361 | 0.17383 | nan | 19.8 | 54.6 |
| 12 | 0.10191 | 0.16994 | nan | 19.8 | 54.6 |
| 13 | 0.10200 | 0.18908 | nan | 19.9 | 54.7 |
| 14 | 0.10250 | 0.17376 | nan | 19.8 | 54.6 |
| 15 | 0.10297 | 0.17855 | nan | 19.9 | 54.7 |
| 16 | 0.10284 | 0.16862 | nan | 19.8 | 54.7 |
| 17 | 0.10145 | 0.18602 | nan | 19.8 | 54.6 |
| 18 | 0.10158 | 0.16762 | nan | 19.8 | 54.7 |
| 19 | 0.10350 | 0.16515 | nan | 19.8 | 54.6 |
| 20 | 0.10333 | 0.17049 | nan | 19.9 | 54.8 |
| 21 | 0.10614 | 0.16927 | nan | 20.0 | 55.2 |
| 22 | 0.10613 | 0.16779 | nan | 21.1 | 58.3 |
| 23 | 0.10786 | 0.16727 | nan | 20.7 | 57.0 |
| 24 | 0.10772 | 0.18610 | nan | 20.2 | 55.6 |
| 25 | 0.10797 | 0.17726 | nan | 20.2 | 55.7 |
| 26 | 0.10923 | 0.17215 | nan | 20.1 | 55.5 |
| 27 | 0.11093 | 0.18298 | nan | 20.3 | 55.8 |
| 28 | 0.11023 | 0.18453 | nan | 19.9 | 54.9 |
| 29 | 0.11193 | 0.19432 | nan | 20.0 | 55.0 |
| 30 | 0.11096 | 0.17157 | nan | 20.7 | 57.1 |
| 31 | 0.10811 | 0.18460 | nan | 20.5 | 56.4 |
| 32 | 0.11581 | 0.19602 | nan | 20.4 | 56.3 |
| 33 | 0.11336 | 0.18548 | nan | 20.4 | 56.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.16420513769651107,
    "best_epoch": 8,
    "epochs_run": 33,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.16420505464217172,
      "MAE": 0.022404876668508506,
      "MSE": 0.0011732523252880815,
      "RMSE": 0.034252771059989896,
      "SpearmanR": 0.8218171104459008,
      "Wasserstein": 0.9856529187677234,
      "KSstat": 0.3131231117824773,
      "KL_batchmean_rows": 0.16420513769651107
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.16837956795647754,
      "MAE": 0.022800271424443082,
      "MSE": 0.0011516041186071422,
      "RMSE": 0.03393529311214421,
      "SpearmanR": 0.7985245087969992,
      "Wasserstein": 1.0439667977561486,
      "KSstat": 0.31146408839779005,
      "KL_batchmean_rows": 0.1683796505901695
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.2934546845018371,
      "val_kl": 0.22900497056206187,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.181042194366455,
      "ms_per_step": 61.104799433516405,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.22900497056206187,
      "best_epoch": 1,
      "mem_rss_mb": 759.8,
      "mem_peak_rss_mb": 759.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.18258366965722117,
      "val_kl": 0.2212051806493108,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.936776399612427,
      "ms_per_step": 54.92224903474498,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.2212051806493108,
      "best_epoch": 2,
      "mem_rss_mb": 856.6,
      "mem_peak_rss_mb": 856.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.15667887446637324,
      "val_kl": 0.1995073295431915,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.865973949432373,
      "ms_per_step": 54.72720096262362,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1995073295431915,
      "best_epoch": 3,
      "mem_rss_mb": 882.9,
      "mem_peak_rss_mb": 882.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.13880634295546318,
      "val_kl": 0.1863280768841055,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.877891778945923,
      "ms_per_step": 54.76003244888684,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1863280768841055,
      "best_epoch": 4,
      "mem_rss_mb": 912.8,
      "mem_peak_rss_mb": 912.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.12690156829587027,
      "val_kl": 0.18318012675489903,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.875027894973755,
      "ms_per_step": 54.75214296136021,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18318012675489903,
      "best_epoch": 5,
      "mem_rss_mb": 943.2,
      "mem_peak_rss_mb": 943.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.11904816573726901,
      "val_kl": 0.17446904398523427,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.874503135681152,
      "ms_per_step": 54.75069734347425,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17446904398523427,
      "best_epoch": 6,
      "mem_rss_mb": 968.5,
      "mem_peak_rss_mb": 968.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.11248702709832467,
      "val_kl": 0.16982283491382427,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.86865210533142,
      "ms_per_step": 54.7345788025659,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16982283491382427,
      "best_epoch": 7,
      "mem_rss_mb": 992.5,
      "mem_peak_rss_mb": 992.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.10855794743154988,
      "val_kl": 0.16420513769651107,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.935281991958618,
      "ms_per_step": 54.91813220925239,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1016.9,
      "mem_peak_rss_mb": 1016.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.10582418635118106,
      "val_kl": 0.16926349340248684,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.847859859466553,
      "ms_per_step": 54.67729988833761,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1042.9,
      "mem_peak_rss_mb": 1042.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.10305170312564892,
      "val_kl": 0.1706493474205455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.081669092178345,
      "ms_per_step": 55.321402457791585,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1067.5,
      "mem_peak_rss_mb": 1067.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.103614794813897,
      "val_kl": 0.17383182502585234,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.80472207069397,
      "ms_per_step": 54.558463004666585,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1091.6,
      "mem_peak_rss_mb": 1091.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.10191054356902755,
      "val_kl": 0.16993516795224653,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.83524489402771,
      "ms_per_step": 54.642547917431706,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1115.6,
      "mem_peak_rss_mb": 1115.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.1019982488071623,
      "val_kl": 0.18908449559053264,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.855886936187744,
      "ms_per_step": 54.69941304734916,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1139.5,
      "mem_peak_rss_mb": 1139.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.10249976206252726,
      "val_kl": 0.17375828982119834,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.81818699836731,
      "ms_per_step": 54.595556469331434,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1163.7,
      "mem_peak_rss_mb": 1163.7,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.10297163551257661,
      "val_kl": 0.17854678421942488,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.859946966171265,
      "ms_per_step": 54.71059770295114,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1187.5,
      "mem_peak_rss_mb": 1187.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.10283672265687921,
      "val_kl": 0.16862419508735219,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84562087059021,
      "ms_per_step": 54.67113187490416,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1213.7,
      "mem_peak_rss_mb": 1213.7,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.10144557602724097,
      "val_kl": 0.1860215708568377,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.82400894165039,
      "ms_per_step": 54.61159488057959,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1242.2,
      "mem_peak_rss_mb": 1242.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.10158231224320809,
      "val_kl": 0.16761931047698883,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84803295135498,
      "ms_per_step": 54.67777672549581,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1267.3,
      "mem_peak_rss_mb": 1267.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.1034980914850537,
      "val_kl": 0.1651515346999615,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.81895875930786,
      "ms_per_step": 54.597682532528545,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1291.2,
      "mem_peak_rss_mb": 1291.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.10333093703203622,
      "val_kl": 0.1704930394797887,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.902704000473022,
      "ms_per_step": 54.82838567623422,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1315.3,
      "mem_peak_rss_mb": 1315.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 0.10614276759470133,
      "val_kl": 0.16926543244422382,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.03197693824768,
      "ms_per_step": 55.1845094717567,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1339.3,
      "mem_peak_rss_mb": 1339.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 0.10613366918376654,
      "val_kl": 0.16779119284131375,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.149023056030273,
      "ms_per_step": 58.26177150421563,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1363.8,
      "mem_peak_rss_mb": 1363.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 0.10785881000937837,
      "val_kl": 0.16727264208375867,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.67615818977356,
      "ms_per_step": 56.959113470450575,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1371.8,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 0.10771837493933266,
      "val_kl": 0.18610446791634458,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.19551110267639,
      "ms_per_step": 55.635016811780694,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1229.3,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 0.1079717264113019,
      "val_kl": 0.17725791009171132,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.207832098007202,
      "ms_per_step": 55.66895894767824,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1222.1,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 0.109229934671201,
      "val_kl": 0.17215368582042684,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.13838005065918,
      "ms_per_step": 55.47763099355146,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1242.0,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 0.11093422337422358,
      "val_kl": 0.18297734649519906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.272030115127563,
      "ms_per_step": 55.84581298933213,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1235.0,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 0.11023402097057705,
      "val_kl": 0.18453069208611894,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.93948483467102,
      "ms_per_step": 54.929710288349916,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1188.8,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 0.11192722320967141,
      "val_kl": 0.19431743247271305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.963733911514282,
      "ms_per_step": 54.996512152931906,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1107.4,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 30,
      "train_kl": 0.11096065891675713,
      "val_kl": 0.17156936063507172,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.740037202835083,
      "ms_per_step": 57.135088713044304,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 987.2,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 31,
      "train_kl": 0.10811219175574537,
      "val_kl": 0.18460093581784529,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.474437952041626,
      "ms_per_step": 56.403410336202825,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1015.5,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 32,
      "train_kl": 0.11581392383033579,
      "val_kl": 0.19602490220545282,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.42889380455017,
      "ms_per_step": 56.27794436515199,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1041.2,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 33,
      "train_kl": 0.11335746960370666,
      "val_kl": 0.18548473000886578,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.377347230911255,
      "ms_per_step": 56.13594278487949,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16420513769651107,
      "best_epoch": 8,
      "mem_rss_mb": 1068.2,
      "mem_peak_rss_mb": 1383.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 691.1683068275452,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1384 MB; peak mps_driver_allocated 1179 MB"
  },
  "model": {
    "name": "autoformer[plain](enc_in=9)",
    "params_total": 469344,
    "params_trainable": 469344,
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
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_autoformer_9f_plain_s42",
  "arch": "autoformer",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 9f (no HiC) seed 42: best val(chr6) KL 0.16421 at epoch 8 (33/150 epochs run, cap_binding=False); test(chr9) KL 0.16838, Sp 0.7985. reload_delta=0.00e+00

