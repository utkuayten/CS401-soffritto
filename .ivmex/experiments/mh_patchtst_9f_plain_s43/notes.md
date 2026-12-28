# Run mh_patchtst_9f_plain_s43

- **created_at:** 2026-12-24T03:41:11+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_patchtst_9f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.46459 | 0.32310 | nan | 68.8 | 189.5 |
| 2 | 0.27507 | 0.21888 | nan | 68.9 | 189.7 |
| 3 | 0.17699 | 0.12857 | nan | 69.1 | 190.4 |
| 4 | 0.11934 | 0.09712 | nan | 69.4 | 191.3 |
| 5 | 0.10760 | 0.09220 | nan | 69.6 | 191.8 |
| 6 | 0.10365 | 0.10744 | nan | 69.7 | 191.9 |
| 7 | 0.10191 | 0.09033 | nan | 69.7 | 192.0 |
| 8 | 0.10132 | 0.09469 | nan | 69.6 | 191.8 |
| 9 | 0.09990 | 0.08943 | nan | 69.6 | 191.7 |
| 10 | 0.09891 | 0.08792 | nan | 61.3 | 168.9 |
| 11 | 0.09881 | 0.09105 | nan | 61.0 | 168.2 |
| 12 | 0.09737 | 0.08871 | nan | 61.2 | 168.6 |
| 13 | 0.09631 | 0.09070 | nan | 61.1 | 168.4 |
| 14 | 0.09593 | 0.08573 | nan | 60.9 | 167.9 |
| 15 | 0.09498 | 0.08974 | nan | 61.1 | 168.3 |
| 16 | 0.09462 | 0.09010 | nan | 61.3 | 168.8 |
| 17 | 0.09418 | 0.08509 | nan | 61.4 | 169.1 |
| 18 | 0.09320 | 0.08863 | nan | 61.6 | 169.8 |
| 19 | 0.09250 | 0.08719 | nan | 61.9 | 170.6 |
| 20 | 0.09188 | 0.08509 | nan | 62.2 | 171.3 |
| 21 | 0.09063 | 0.08629 | nan | 62.5 | 172.3 |
| 22 | 0.09027 | 0.08718 | nan | 62.7 | 172.8 |
| 23 | 0.09016 | 0.08901 | nan | 62.9 | 173.4 |
| 24 | 0.09022 | 0.08481 | nan | 63.0 | 173.6 |
| 25 | 0.08958 | 0.08416 | nan | 63.3 | 174.5 |
| 26 | 0.08901 | 0.09042 | nan | 63.5 | 174.9 |
| 27 | 0.08827 | 0.08995 | nan | 63.5 | 175.0 |
| 28 | 0.08828 | 0.08622 | nan | 63.6 | 175.3 |
| 29 | 0.08801 | 0.08663 | nan | 64.1 | 176.7 |
| 30 | 0.08759 | 0.08734 | nan | 64.6 | 178.0 |
| 31 | 0.08815 | 0.08896 | nan | 65.2 | 179.5 |
| 32 | 0.08765 | 0.09329 | nan | 65.9 | 181.5 |
| 33 | 0.08736 | 0.08669 | nan | 66.5 | 183.2 |
| 34 | 0.08728 | 0.09289 | nan | 66.6 | 183.4 |
| 35 | 0.08711 | 0.08469 | nan | 66.7 | 183.8 |
| 36 | 0.08790 | 0.09212 | nan | 66.8 | 184.1 |
| 37 | 0.08796 | 0.08472 | nan | 67.1 | 184.8 |
| 38 | 0.08637 | 0.09229 | nan | 67.2 | 185.2 |
| 39 | 0.08727 | 0.09432 | nan | 67.3 | 185.3 |
| 40 | 0.08680 | 0.09385 | nan | 67.5 | 186.1 |
| 41 | 0.08673 | 0.08603 | nan | 67.8 | 186.9 |
| 42 | 0.08693 | 0.09952 | nan | 68.0 | 187.5 |
| 43 | 0.08623 | 0.09337 | nan | 68.2 | 187.9 |
| 44 | 0.08611 | 0.09667 | nan | 68.5 | 188.7 |
| 45 | 0.08651 | 0.08824 | nan | 68.8 | 189.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08416245192559464,
    "best_epoch": 25,
    "epochs_run": 45,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.08416236648336822,
      "MAE": 0.015218046387999737,
      "MSE": 0.0005287616847968501,
      "RMSE": 0.022994818651097253,
      "SpearmanR": 0.876660808338202,
      "Wasserstein": 0.6485586592542919,
      "KSstat": 0.30906344410876135,
      "KL_batchmean_rows": 0.08416245192559464
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08816238425736798,
      "MAE": 0.015214882351094083,
      "MSE": 0.0005227352179575913,
      "RMSE": 0.022863403463998778,
      "SpearmanR": 0.8490276119255149,
      "Wasserstein": 0.6513730854303827,
      "KSstat": 0.3007021178637201,
      "KL_batchmean_rows": 0.08816246981998395
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.464591257499926,
      "val_kl": 0.32309811871577604,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.79105806350708,
      "ms_per_step": 189.50704700690656,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.32309811871577604,
      "best_epoch": 1,
      "mem_rss_mb": 633.1,
      "mem_peak_rss_mb": 633.1,
      "mem_mps_allocated_mb": 11.3,
      "mem_mps_driver_mb": 1196.3
    },
    {
      "epoch": 2,
      "train_kl": 0.2750738450728829,
      "val_kl": 0.21887559170449247,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.86740303039551,
      "ms_per_step": 189.7173637200978,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21887559170449247,
      "best_epoch": 2,
      "mem_rss_mb": 663.7,
      "mem_peak_rss_mb": 663.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 3,
      "train_kl": 0.17698701382832752,
      "val_kl": 0.12857255647549817,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.09842610359192,
      "ms_per_step": 190.353790918986,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.12857255647549817,
      "best_epoch": 3,
      "mem_rss_mb": 675.2,
      "mem_peak_rss_mb": 675.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 4,
      "train_kl": 0.11933797501417559,
      "val_kl": 0.09712292031579148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.4410810470581,
      "ms_per_step": 191.29774393128955,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09712292031579148,
      "best_epoch": 4,
      "mem_rss_mb": 688.8,
      "mem_peak_rss_mb": 688.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 5,
      "train_kl": 0.10759576459315197,
      "val_kl": 0.09219998852363886,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.6242082118988,
      "ms_per_step": 191.80222647906007,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09219998852363886,
      "best_epoch": 5,
      "mem_rss_mb": 700.2,
      "mem_peak_rss_mb": 700.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 6,
      "train_kl": 0.10365443553560036,
      "val_kl": 0.10743886826621801,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.65338015556335,
      "ms_per_step": 191.88258996022964,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09219998852363886,
      "best_epoch": 5,
      "mem_rss_mb": 711.5,
      "mem_peak_rss_mb": 711.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 7,
      "train_kl": 0.10190983851422292,
      "val_kl": 0.0903259427165697,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.6799111366272,
      "ms_per_step": 191.95567806233387,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0903259427165697,
      "best_epoch": 7,
      "mem_rss_mb": 723.4,
      "mem_peak_rss_mb": 723.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 8,
      "train_kl": 0.10132014172628892,
      "val_kl": 0.09468882897829362,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.64112091064453,
      "ms_per_step": 191.84881793565987,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0903259427165697,
      "best_epoch": 7,
      "mem_rss_mb": 734.9,
      "mem_peak_rss_mb": 734.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 9,
      "train_kl": 0.09989932046038388,
      "val_kl": 0.0894287469523911,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.59605193138123,
      "ms_per_step": 191.72466096799235,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0894287469523911,
      "best_epoch": 9,
      "mem_rss_mb": 746.8,
      "mem_peak_rss_mb": 746.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 10,
      "train_kl": 0.0989135177831676,
      "val_kl": 0.08791733854126714,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.304359912872314,
      "ms_per_step": 168.88253419524054,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08791733854126714,
      "best_epoch": 10,
      "mem_rss_mb": 759.0,
      "mem_peak_rss_mb": 759.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 11,
      "train_kl": 0.09880636384089787,
      "val_kl": 0.09105111119250156,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.04384207725525,
      "ms_per_step": 168.16485420731473,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08791733854126714,
      "best_epoch": 10,
      "mem_rss_mb": 771.4,
      "mem_peak_rss_mb": 771.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 12,
      "train_kl": 0.09736760141271533,
      "val_kl": 0.08871296554173588,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.19782996177673,
      "ms_per_step": 168.58906325558328,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08791733854126714,
      "best_epoch": 10,
      "mem_rss_mb": 781.7,
      "mem_peak_rss_mb": 781.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 13,
      "train_kl": 0.09630772134817665,
      "val_kl": 0.09069627707098186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.13806891441345,
      "ms_per_step": 168.42443227111144,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08791733854126714,
      "best_epoch": 10,
      "mem_rss_mb": 793.7,
      "mem_peak_rss_mb": 793.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 14,
      "train_kl": 0.09593386900901138,
      "val_kl": 0.0857333690378241,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.93074893951416,
      "ms_per_step": 167.85330286367537,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0857333690378241,
      "best_epoch": 14,
      "mem_rss_mb": 805.3,
      "mem_peak_rss_mb": 805.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 15,
      "train_kl": 0.09498415413227948,
      "val_kl": 0.08974459149686231,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.08750009536743,
      "ms_per_step": 168.28512422966236,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0857333690378241,
      "best_epoch": 14,
      "mem_rss_mb": 817.1,
      "mem_peak_rss_mb": 817.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 16,
      "train_kl": 0.09462021317938471,
      "val_kl": 0.09010087644225521,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.28522992134094,
      "ms_per_step": 168.8298344940522,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0857333690378241,
      "best_epoch": 14,
      "mem_rss_mb": 828.9,
      "mem_peak_rss_mb": 828.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 17,
      "train_kl": 0.0941808374993729,
      "val_kl": 0.08509051201926977,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.370096921920776,
      "ms_per_step": 169.06362788407927,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 840.7,
      "mem_peak_rss_mb": 840.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 18,
      "train_kl": 0.09320380368344383,
      "val_kl": 0.08863250035173584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.63349509239197,
      "ms_per_step": 169.78924267876576,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 852.2,
      "mem_peak_rss_mb": 852.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 19,
      "train_kl": 0.09250481289198248,
      "val_kl": 0.08718752861022949,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.91266417503357,
      "ms_per_step": 170.55830351248918,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 864.0,
      "mem_peak_rss_mb": 864.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 20,
      "train_kl": 0.09188039896409374,
      "val_kl": 0.08509115250809315,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.191843032836914,
      "ms_per_step": 171.32739127503282,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 875.6,
      "mem_peak_rss_mb": 875.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 21,
      "train_kl": 0.09062864830507063,
      "val_kl": 0.08628822194125357,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.52748370170593,
      "ms_per_step": 172.25202121682076,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 887.2,
      "mem_peak_rss_mb": 887.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 22,
      "train_kl": 0.09026825713306748,
      "val_kl": 0.0871795253811286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.71935486793518,
      "ms_per_step": 172.78059192268645,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 899.2,
      "mem_peak_rss_mb": 899.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 23,
      "train_kl": 0.09016366132609444,
      "val_kl": 0.08901430357618995,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.93228793144226,
      "ms_per_step": 173.36718438413845,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08509051201926977,
      "best_epoch": 17,
      "mem_rss_mb": 910.4,
      "mem_peak_rss_mb": 910.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 24,
      "train_kl": 0.09022274759108041,
      "val_kl": 0.0848109965598115,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.018770933151245,
      "ms_per_step": 173.60542956790977,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0848109965598115,
      "best_epoch": 24,
      "mem_rss_mb": 922.2,
      "mem_peak_rss_mb": 922.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 25,
      "train_kl": 0.08958147416922672,
      "val_kl": 0.08416245192559464,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.34594416618347,
      "ms_per_step": 174.50673324017487,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 933.8,
      "mem_peak_rss_mb": 933.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 26,
      "train_kl": 0.08901029429077774,
      "val_kl": 0.09041605053351365,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.48607420921326,
      "ms_per_step": 174.89276641656545,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 947.9,
      "mem_peak_rss_mb": 947.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08826852085956528,
      "val_kl": 0.08995121598603863,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.517066955566406,
      "ms_per_step": 174.97814588310305,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 959.2,
      "mem_peak_rss_mb": 959.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 28,
      "train_kl": 0.08827516567936942,
      "val_kl": 0.08621505394442924,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.6243691444397,
      "ms_per_step": 175.2737441995584,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 970.9,
      "mem_peak_rss_mb": 970.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 29,
      "train_kl": 0.08801474555629016,
      "val_kl": 0.08662753206005269,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.12547993659973,
      "ms_per_step": 176.65421470137667,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 982.8,
      "mem_peak_rss_mb": 982.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 30,
      "train_kl": 0.08759341858963664,
      "val_kl": 0.08734364408740825,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.61860203742981,
      "ms_per_step": 178.01267778906285,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 994.0,
      "mem_peak_rss_mb": 994.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 31,
      "train_kl": 0.08815466195919626,
      "val_kl": 0.08896368118931519,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.17394089698792,
      "ms_per_step": 179.5425369063028,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1006.6,
      "mem_peak_rss_mb": 1006.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 32,
      "train_kl": 0.08765267367287444,
      "val_kl": 0.09328660892936039,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.87560892105103,
      "ms_per_step": 181.47550666956207,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1018.0,
      "mem_peak_rss_mb": 1018.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 33,
      "train_kl": 0.08736424858248266,
      "val_kl": 0.08668729574658719,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.50246500968933,
      "ms_per_step": 183.20238294680257,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1029.1,
      "mem_peak_rss_mb": 1029.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 34,
      "train_kl": 0.0872835349856001,
      "val_kl": 0.09288725680094831,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.58008813858032,
      "ms_per_step": 183.41622076743892,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1041.0,
      "mem_peak_rss_mb": 1041.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 35,
      "train_kl": 0.08710860219827697,
      "val_kl": 0.08469473026310209,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.72720885276794,
      "ms_per_step": 183.82151199109626,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1052.8,
      "mem_peak_rss_mb": 1052.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 36,
      "train_kl": 0.08790422067785066,
      "val_kl": 0.09211990984545014,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.8226990699768,
      "ms_per_step": 184.08457044070747,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1064.1,
      "mem_peak_rss_mb": 1064.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 37,
      "train_kl": 0.0879640391830242,
      "val_kl": 0.08472289592477851,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.07303190231323,
      "ms_per_step": 184.774192568356,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1075.9,
      "mem_peak_rss_mb": 1075.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 38,
      "train_kl": 0.08636832994616721,
      "val_kl": 0.09228893233930237,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.24298095703125,
      "ms_per_step": 185.24237178245522,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1087.8,
      "mem_peak_rss_mb": 1087.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 39,
      "train_kl": 0.0872653781875106,
      "val_kl": 0.09431504713444551,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.27956795692444,
      "ms_per_step": 185.3431624157698,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1099.1,
      "mem_peak_rss_mb": 1099.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 40,
      "train_kl": 0.0868033826679566,
      "val_kl": 0.09385139661253039,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.53813600540161,
      "ms_per_step": 186.05547108926064,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1111.0,
      "mem_peak_rss_mb": 1111.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 41,
      "train_kl": 0.08672580761275672,
      "val_kl": 0.086030366701662,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.84081172943115,
      "ms_per_step": 186.88928851082963,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1122.9,
      "mem_peak_rss_mb": 1122.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 42,
      "train_kl": 0.08693393309582692,
      "val_kl": 0.09952008717009668,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.04561495780945,
      "ms_per_step": 187.45348473225744,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1134.4,
      "mem_peak_rss_mb": 1134.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 43,
      "train_kl": 0.0862335083857384,
      "val_kl": 0.09337496397358414,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.19880890846252,
      "ms_per_step": 187.87550663488298,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1147.2,
      "mem_peak_rss_mb": 1147.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 44,
      "train_kl": 0.08611382308003003,
      "val_kl": 0.09667330940684524,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.50983190536499,
      "ms_per_step": 188.73231929852614,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1159.6,
      "mem_peak_rss_mb": 1159.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 45,
      "train_kl": 0.08651365243288439,
      "val_kl": 0.08823582312131577,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.75754022598267,
      "ms_per_step": 189.41471136634343,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08416245192559464,
      "best_epoch": 25,
      "mem_rss_mb": 1170.0,
      "mem_peak_rss_mb": 1170.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    }
  ],
  "duration_seconds": 3002.641655921936,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1170 MB; peak mps_driver_allocated 1197 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=9)",
    "params_total": 601030,
    "params_trainable": 601026,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_ff": 1024,
      "dropout": 0.2474417505,
      "fc_dropout": 0.001834363147,
      "head_dropout": 0.006436888576,
      "patch_len": 8,
      "stride": 2,
      "padding_patch": "None",
      "revin": 0,
      "affine": 0,
      "subtract_last": 0,
      "decomposition": 1,
      "kernel_size": 25,
      "individual": 0
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_patchtst_9f_plain_s43",
  "arch": "patchtst",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 9f (no HiC) seed 43: best val(chr6) KL 0.08416 at epoch 25 (45/100 epochs run, cap_binding=False); test(chr9) KL 0.08816, Sp 0.8490. reload_delta=0.00e+00

