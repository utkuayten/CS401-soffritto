# Run mh_itransformer_10f_plain_s43

- **created_at:** 2026-12-24T01:27:56+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_itransformer_10f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.31741 | 0.14165 | nan | 19.9 | 54.8 |
| 2 | 0.15451 | 0.11678 | nan | 19.6 | 54.0 |
| 3 | 0.12821 | 0.09820 | nan | 19.7 | 54.1 |
| 4 | 0.11338 | 0.09365 | nan | 19.6 | 54.1 |
| 5 | 0.10602 | 0.09067 | nan | 19.7 | 54.3 |
| 6 | 0.09965 | 0.08719 | nan | 19.7 | 54.2 |
| 7 | 0.09392 | 0.08429 | nan | 19.7 | 54.2 |
| 8 | 0.09108 | 0.08082 | nan | 19.8 | 54.5 |
| 9 | 0.08788 | 0.08513 | nan | 19.8 | 54.5 |
| 10 | 0.08586 | 0.07589 | nan | 19.8 | 54.5 |
| 11 | 0.08399 | 0.08828 | nan | 19.8 | 54.5 |
| 12 | 0.08244 | 0.08487 | nan | 19.7 | 54.3 |
| 13 | 0.08116 | 0.07942 | nan | 19.7 | 54.3 |
| 14 | 0.08125 | 0.07678 | nan | 19.7 | 54.3 |
| 15 | 0.07817 | 0.07785 | nan | 19.8 | 54.5 |
| 16 | 0.07661 | 0.08187 | nan | 19.8 | 54.6 |
| 17 | 0.07633 | 0.08328 | nan | 19.8 | 54.6 |
| 18 | 0.07475 | 0.08369 | nan | 19.9 | 54.8 |
| 19 | 0.07703 | 0.08373 | nan | 20.2 | 55.6 |
| 20 | 0.07459 | 0.08007 | nan | 20.3 | 55.8 |
| 21 | 0.07383 | 0.07660 | nan | 20.1 | 55.5 |
| 22 | 0.07371 | 0.08137 | nan | 20.3 | 55.9 |
| 23 | 0.07399 | 0.08359 | nan | 20.3 | 55.9 |
| 24 | 0.07299 | 0.08166 | nan | 20.2 | 55.7 |
| 25 | 0.07275 | 0.07850 | nan | 20.2 | 55.6 |
| 26 | 0.07053 | 0.07794 | nan | 20.3 | 56.0 |
| 27 | 0.07089 | 0.07866 | nan | 20.3 | 55.8 |
| 28 | 0.06924 | 0.07670 | nan | 20.1 | 55.5 |
| 29 | 0.07085 | 0.08347 | nan | 20.3 | 55.9 |
| 30 | 0.06898 | 0.07674 | nan | 20.2 | 55.7 |
| 31 | 0.06852 | 0.07277 | nan | 20.4 | 56.1 |
| 32 | 0.06801 | 0.07976 | nan | 20.2 | 55.8 |
| 33 | 0.06695 | 0.07768 | nan | 20.4 | 56.3 |
| 34 | 0.06654 | 0.08094 | nan | 20.8 | 57.4 |
| 35 | 0.06664 | 0.07733 | nan | 20.8 | 57.4 |
| 36 | 0.06622 | 0.07689 | nan | 20.9 | 57.7 |
| 37 | 0.06558 | 0.07569 | nan | 21.0 | 57.8 |
| 38 | 0.06511 | 0.07613 | nan | 21.0 | 57.9 |
| 39 | 0.06415 | 0.07455 | nan | 21.0 | 57.9 |
| 40 | 0.06658 | 0.07694 | nan | 21.1 | 58.0 |
| 41 | 0.06575 | 0.07858 | nan | 21.0 | 57.9 |
| 42 | 0.06201 | 0.07288 | nan | 21.0 | 58.0 |
| 43 | 0.06500 | 0.07568 | nan | 21.1 | 58.1 |
| 44 | 0.06445 | 0.07854 | nan | 21.1 | 58.1 |
| 45 | 0.06133 | 0.07395 | nan | 21.1 | 58.1 |
| 46 | 0.06080 | 0.08071 | nan | 21.1 | 58.1 |
| 47 | 0.06186 | 0.08014 | nan | 21.1 | 58.2 |
| 48 | 0.06058 | 0.07417 | nan | 21.1 | 58.2 |
| 49 | 0.06050 | 0.08012 | nan | 21.1 | 58.1 |
| 50 | 0.06211 | 0.07977 | nan | 21.1 | 58.2 |
| 51 | 0.06050 | 0.07696 | nan | 21.1 | 58.2 |
| 52 | 0.05956 | 0.08492 | nan | 21.3 | 58.6 |
| 53 | 0.05911 | 0.07969 | nan | 21.1 | 58.2 |
| 54 | 0.05823 | 0.07952 | nan | 21.2 | 58.4 |
| 55 | 0.05807 | 0.07684 | nan | 21.1 | 58.2 |
| 56 | 0.05965 | 0.07758 | nan | 21.1 | 58.2 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.07276895053437109,
    "best_epoch": 31,
    "epochs_run": 56,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0727688652043424,
      "MAE": 0.014344302599524057,
      "MSE": 0.00048413940814159433,
      "RMSE": 0.022003168138738437,
      "SpearmanR": 0.9057605288958039,
      "Wasserstein": 0.6042894180139515,
      "KSstat": 0.30630664652567974,
      "KL_batchmean_rows": 0.07276895053437109
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.09370801133761796,
      "MAE": 0.01559716503425678,
      "MSE": 0.0006049330391191014,
      "RMSE": 0.024595386541363836,
      "SpearmanR": 0.8695790044994295,
      "Wasserstein": 0.691518126267342,
      "KSstat": 0.30579534990791896,
      "KL_batchmean_rows": 0.09370809519049432
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.3174131148528133,
      "val_kl": 0.14165019038220547,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.884823083877563,
      "ms_per_step": 54.77912695283075,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.14165019038220547,
      "best_epoch": 1,
      "mem_rss_mb": 594.6,
      "mem_peak_rss_mb": 594.6,
      "mem_mps_allocated_mb": 101.4,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.15450564915565748,
      "val_kl": 0.11677677091154808,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.59272789955139,
      "ms_per_step": 53.974457023557555,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.11677677091154808,
      "best_epoch": 2,
      "mem_rss_mb": 619.9,
      "mem_peak_rss_mb": 619.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 3,
      "train_kl": 0.1282055492284541,
      "val_kl": 0.09819631879063172,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.651893615722656,
      "ms_per_step": 54.1374479771974,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09819631879063172,
      "best_epoch": 3,
      "mem_rss_mb": 645.5,
      "mem_peak_rss_mb": 645.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 4,
      "train_kl": 0.11337507390943112,
      "val_kl": 0.09365109043178961,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.644886016845703,
      "ms_per_step": 54.1181432970956,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09365109043178961,
      "best_epoch": 4,
      "mem_rss_mb": 663.4,
      "mem_peak_rss_mb": 663.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 5,
      "train_kl": 0.106024903391511,
      "val_kl": 0.09066952304897712,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.723511934280396,
      "ms_per_step": 54.33474362060715,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09066952304897712,
      "best_epoch": 5,
      "mem_rss_mb": 679.0,
      "mem_peak_rss_mb": 679.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 6,
      "train_kl": 0.09965475289453816,
      "val_kl": 0.08718808107865901,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.666802167892456,
      "ms_per_step": 54.178518368849744,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08718808107865901,
      "best_epoch": 6,
      "mem_rss_mb": 694.9,
      "mem_peak_rss_mb": 694.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 7,
      "train_kl": 0.0939186689733802,
      "val_kl": 0.08429318137039231,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.690128803253174,
      "ms_per_step": 54.24277907232279,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08429318137039231,
      "best_epoch": 7,
      "mem_rss_mb": 703.8,
      "mem_peak_rss_mb": 703.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 8,
      "train_kl": 0.09108375599890044,
      "val_kl": 0.08082212292535787,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.798651695251465,
      "ms_per_step": 54.54174020730431,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08082212292535787,
      "best_epoch": 8,
      "mem_rss_mb": 729.5,
      "mem_peak_rss_mb": 729.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 9,
      "train_kl": 0.08787804915885294,
      "val_kl": 0.08512787271482347,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.77225613594055,
      "ms_per_step": 54.46902516788031,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08082212292535787,
      "best_epoch": 8,
      "mem_rss_mb": 748.5,
      "mem_peak_rss_mb": 748.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 10,
      "train_kl": 0.08585855198546874,
      "val_kl": 0.07588545851116814,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.800631046295166,
      "ms_per_step": 54.547192965000455,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 754.5,
      "mem_peak_rss_mb": 754.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 11,
      "train_kl": 0.08399402514387425,
      "val_kl": 0.08827944306088359,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.778961896896362,
      "ms_per_step": 54.48749833855747,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 760.6,
      "mem_peak_rss_mb": 760.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 12,
      "train_kl": 0.08244467818129489,
      "val_kl": 0.0848672716999342,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.72283172607422,
      "ms_per_step": 54.3328697687995,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 766.7,
      "mem_peak_rss_mb": 766.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 13,
      "train_kl": 0.08116337771914879,
      "val_kl": 0.0794187748900353,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.714249849319458,
      "ms_per_step": 54.30922823503983,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 772.7,
      "mem_peak_rss_mb": 772.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 14,
      "train_kl": 0.08124555161956584,
      "val_kl": 0.07677913288335425,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.707080125808716,
      "ms_per_step": 54.289476930602525,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 778.9,
      "mem_peak_rss_mb": 778.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 15,
      "train_kl": 0.07816559973252378,
      "val_kl": 0.07784868179851429,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.79509210586548,
      "ms_per_step": 54.531934175937955,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 789.7,
      "mem_peak_rss_mb": 789.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 16,
      "train_kl": 0.07660549799026536,
      "val_kl": 0.08186827483854266,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.808344841003418,
      "ms_per_step": 54.56844308816368,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 795.8,
      "mem_peak_rss_mb": 795.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 17,
      "train_kl": 0.076333860443397,
      "val_kl": 0.08327940021756913,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.83433508872986,
      "ms_per_step": 54.64004156674892,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 807.8,
      "mem_peak_rss_mb": 807.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 18,
      "train_kl": 0.07474715300622722,
      "val_kl": 0.08369003192175552,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.905131101608276,
      "ms_per_step": 54.83507190525696,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 823.3,
      "mem_peak_rss_mb": 823.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 19,
      "train_kl": 0.07702605696215446,
      "val_kl": 0.08372766633048158,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.200500011444092,
      "ms_per_step": 55.64876036210494,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 829.2,
      "mem_peak_rss_mb": 829.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 20,
      "train_kl": 0.07459313668741667,
      "val_kl": 0.08007445623507313,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.25603199005127,
      "ms_per_step": 55.80174101942499,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 835.5,
      "mem_peak_rss_mb": 835.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 21,
      "train_kl": 0.07383288480033559,
      "val_kl": 0.07660397114710506,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.141831874847412,
      "ms_per_step": 55.4871401510948,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 841.5,
      "mem_peak_rss_mb": 841.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 22,
      "train_kl": 0.07371352815143661,
      "val_kl": 0.08137337707680878,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.290606021881104,
      "ms_per_step": 55.89698628617384,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 847.6,
      "mem_peak_rss_mb": 847.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 23,
      "train_kl": 0.07398631047077744,
      "val_kl": 0.08359470468273336,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.28190803527832,
      "ms_per_step": 55.87302489057389,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 853.5,
      "mem_peak_rss_mb": 853.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 24,
      "train_kl": 0.0729915325429814,
      "val_kl": 0.08166242438140593,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.22500491142273,
      "ms_per_step": 55.716266973616335,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 859.6,
      "mem_peak_rss_mb": 859.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 25,
      "train_kl": 0.07275028704324372,
      "val_kl": 0.07849502765159953,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.174934148788452,
      "ms_per_step": 55.57833098839794,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 865.6,
      "mem_peak_rss_mb": 865.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 26,
      "train_kl": 0.07053014247090691,
      "val_kl": 0.07794448284944379,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.331245183944702,
      "ms_per_step": 56.00893990067411,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 871.7,
      "mem_peak_rss_mb": 871.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 27,
      "train_kl": 0.07088723829010958,
      "val_kl": 0.07866353009042423,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.266566038131714,
      "ms_per_step": 55.830760435624555,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 880.1,
      "mem_peak_rss_mb": 880.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 28,
      "train_kl": 0.06923751212841223,
      "val_kl": 0.07669851023625031,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.135821104049683,
      "ms_per_step": 55.47058155385587,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 885.6,
      "mem_peak_rss_mb": 885.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 29,
      "train_kl": 0.07085316017598488,
      "val_kl": 0.08347234178525803,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.307192087173462,
      "ms_per_step": 55.942677926097694,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 891.7,
      "mem_peak_rss_mb": 891.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 30,
      "train_kl": 0.06898232218976191,
      "val_kl": 0.07674100996864526,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.211467027664185,
      "ms_per_step": 55.67897252800051,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07588545851116814,
      "best_epoch": 10,
      "mem_rss_mb": 897.7,
      "mem_peak_rss_mb": 897.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 31,
      "train_kl": 0.06852090257135304,
      "val_kl": 0.07276895053437109,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.369539260864258,
      "ms_per_step": 56.114433225521374,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 903.6,
      "mem_peak_rss_mb": 903.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 32,
      "train_kl": 0.06800797374370013,
      "val_kl": 0.07976385243349565,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.246657848358154,
      "ms_per_step": 55.775916937625766,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 925.7,
      "mem_peak_rss_mb": 925.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 33,
      "train_kl": 0.06695432876834528,
      "val_kl": 0.07768138686695848,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.430014848709106,
      "ms_per_step": 56.28103264107192,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 931.9,
      "mem_peak_rss_mb": 931.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 34,
      "train_kl": 0.06653795285617353,
      "val_kl": 0.08093889890480618,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.826300144195557,
      "ms_per_step": 57.37272766996021,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 937.9,
      "mem_peak_rss_mb": 937.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 35,
      "train_kl": 0.06663670536571954,
      "val_kl": 0.07732742401768433,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.843026161193848,
      "ms_per_step": 57.418804851773686,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 946.0,
      "mem_peak_rss_mb": 946.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 36,
      "train_kl": 0.06621735120197302,
      "val_kl": 0.07689108056244173,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.933723211288452,
      "ms_per_step": 57.66865898426571,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 952.1,
      "mem_peak_rss_mb": 952.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 37,
      "train_kl": 0.06557558960289009,
      "val_kl": 0.07568562772698993,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.97287392616272,
      "ms_per_step": 57.77651219328573,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 957.8,
      "mem_peak_rss_mb": 957.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 38,
      "train_kl": 0.0651090596250923,
      "val_kl": 0.07612505232819618,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.0233051776886,
      "ms_per_step": 57.91544126085014,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 963.8,
      "mem_peak_rss_mb": 963.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 39,
      "train_kl": 0.06414703394673744,
      "val_kl": 0.07455169729595819,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.00479817390442,
      "ms_per_step": 57.864457779351014,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 969.7,
      "mem_peak_rss_mb": 969.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 40,
      "train_kl": 0.06658026082415555,
      "val_kl": 0.07693739254308972,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.05087685585022,
      "ms_per_step": 57.99139629710805,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 975.9,
      "mem_peak_rss_mb": 975.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 41,
      "train_kl": 0.06575330752191794,
      "val_kl": 0.07858169230089447,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.007723093032837,
      "ms_per_step": 57.87251540780396,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 981.7,
      "mem_peak_rss_mb": 981.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 42,
      "train_kl": 0.06200897962511735,
      "val_kl": 0.07288072462168345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.03642511367798,
      "ms_per_step": 57.95158433520104,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 989.7,
      "mem_peak_rss_mb": 989.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 43,
      "train_kl": 0.06499526088354345,
      "val_kl": 0.07567819007573891,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.095412969589233,
      "ms_per_step": 58.11408531567282,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 995.8,
      "mem_peak_rss_mb": 995.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 44,
      "train_kl": 0.06444829884023706,
      "val_kl": 0.07853764234352688,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.09484314918518,
      "ms_per_step": 58.11251556249361,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1001.8,
      "mem_peak_rss_mb": 1001.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 45,
      "train_kl": 0.0613278376025766,
      "val_kl": 0.07394972639861784,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.10608220100403,
      "ms_per_step": 58.14347713775214,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1007.8,
      "mem_peak_rss_mb": 1007.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 46,
      "train_kl": 0.06080380059552915,
      "val_kl": 0.08071402754308234,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.075119256973267,
      "ms_per_step": 58.058179771276215,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1015.8,
      "mem_peak_rss_mb": 1015.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 47,
      "train_kl": 0.06186437605785273,
      "val_kl": 0.08013508413493453,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.144117832183838,
      "ms_per_step": 58.248258490864565,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1021.3,
      "mem_peak_rss_mb": 1021.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 48,
      "train_kl": 0.0605845831478266,
      "val_kl": 0.07417185371375876,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.132359981536865,
      "ms_per_step": 58.21586771773241,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1027.3,
      "mem_peak_rss_mb": 1027.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 49,
      "train_kl": 0.06049865797244156,
      "val_kl": 0.08012075683501552,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.091099977493286,
      "ms_per_step": 58.102203794747346,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1033.3,
      "mem_peak_rss_mb": 1033.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 50,
      "train_kl": 0.062107225505445285,
      "val_kl": 0.07976863708380846,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.121556997299194,
      "ms_per_step": 58.18610743057629,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1039.4,
      "mem_peak_rss_mb": 1039.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 51,
      "train_kl": 0.060499534370074916,
      "val_kl": 0.07696455223682784,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.12451672554016,
      "ms_per_step": 58.19426095190127,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1045.4,
      "mem_peak_rss_mb": 1045.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 52,
      "train_kl": 0.05956477852481784,
      "val_kl": 0.08491617444778857,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.289182901382446,
      "ms_per_step": 58.647886780667896,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1051.6,
      "mem_peak_rss_mb": 1051.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 53,
      "train_kl": 0.059109002526223496,
      "val_kl": 0.0796920502654015,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.139907836914062,
      "ms_per_step": 58.236660707752236,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1057.7,
      "mem_peak_rss_mb": 1057.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 54,
      "train_kl": 0.05823040088592482,
      "val_kl": 0.079522068767029,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.191601037979126,
      "ms_per_step": 58.37906622032817,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1063.8,
      "mem_peak_rss_mb": 1063.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 55,
      "train_kl": 0.05807485348306411,
      "val_kl": 0.07684368496575024,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.14043092727661,
      "ms_per_step": 58.23810172803474,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1069.8,
      "mem_peak_rss_mb": 1069.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 56,
      "train_kl": 0.05964915337395077,
      "val_kl": 0.07758319846092754,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.12214994430542,
      "ms_per_step": 58.18774089340336,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07276895053437109,
      "best_epoch": 31,
      "mem_rss_mb": 1075.9,
      "mem_peak_rss_mb": 1075.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    }
  ],
  "duration_seconds": 1170.6886348724365,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1076 MB; peak mps_driver_allocated 1138 MB"
  },
  "model": {
    "name": "itransformer[plain](enc_in=10)",
    "params_total": 2639537,
    "params_trainable": 2639537,
    "arch_hparams": {
      "d_model": 256,
      "n_heads": 2,
      "e_layers": 2,
      "d_ff": 2048,
      "dropout": 0.1572093622,
      "factor": 2,
      "embed": "timeF",
      "freq": "w",
      "use_norm": 0,
      "activation": "gelu"
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_itransformer_10f_plain_s43",
  "arch": "itransformer",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 10f (HiC) seed 43: best val(chr6) KL 0.07277 at epoch 31 (56/150 epochs run, cap_binding=False); test(chr9) KL 0.09371, Sp 0.8696. reload_delta=0.00e+00

