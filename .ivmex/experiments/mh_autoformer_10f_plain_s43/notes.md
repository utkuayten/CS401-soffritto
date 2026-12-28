# Run mh_autoformer_10f_plain_s43

- **created_at:** 2026-12-23T23:33:30+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_autoformer_10f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.27844 | 0.21742 | nan | 20.6 | 56.7 |
| 2 | 0.17183 | 0.21546 | nan | 20.1 | 55.3 |
| 3 | 0.15085 | 0.18666 | nan | 20.2 | 55.6 |
| 4 | 0.13840 | 0.18341 | nan | 20.1 | 55.2 |
| 5 | 0.13136 | 0.18602 | nan | 20.1 | 55.2 |
| 6 | 0.12681 | 0.18575 | nan | 20.1 | 55.3 |
| 7 | 0.12298 | 0.18535 | nan | 20.1 | 55.4 |
| 8 | 0.11954 | 0.17720 | nan | 20.1 | 55.3 |
| 9 | 0.11707 | 0.17702 | nan | 20.0 | 55.1 |
| 10 | 0.11573 | 0.17397 | nan | 20.0 | 55.2 |
| 11 | 0.11494 | 0.18726 | nan | 20.0 | 55.2 |
| 12 | 0.11822 | 0.16236 | nan | 20.0 | 55.2 |
| 13 | 0.12124 | 0.17033 | nan | 20.0 | 55.2 |
| 14 | 0.12643 | 0.17461 | nan | 23.0 | 63.4 |
| 15 | 0.13486 | 0.19112 | nan | 22.8 | 62.7 |
| 16 | 0.14186 | 0.20617 | nan | 22.9 | 63.0 |
| 17 | 0.15208 | 0.20722 | nan | 22.8 | 62.8 |
| 18 | 0.17326 | 0.25725 | nan | 22.8 | 62.8 |
| 19 | 0.27996 | 0.22677 | nan | 22.8 | 62.9 |
| 20 | 0.26551 | 0.29826 | nan | 22.9 | 63.0 |
| 21 | 0.23247 | 0.25621 | nan | 22.9 | 63.1 |
| 22 | 0.23522 | 0.26566 | nan | 23.0 | 63.3 |
| 23 | 0.25605 | 0.33948 | nan | 23.0 | 63.3 |
| 24 | 0.28247 | 0.32962 | nan | 23.0 | 63.4 |
| 25 | 0.27548 | 0.43682 | nan | 23.0 | 63.4 |
| 26 | 0.31086 | 0.49062 | nan | 23.0 | 63.5 |
| 27 | 0.32324 | 0.38620 | nan | 23.0 | 63.3 |
| 28 | 0.32964 | 0.30132 | nan | 23.0 | 63.3 |
| 29 | 0.35474 | 0.33442 | nan | 23.0 | 63.4 |
| 30 | 0.45001 | 0.84043 | nan | 23.1 | 63.5 |
| 31 | 0.57653 | 0.68026 | nan | 23.0 | 63.5 |
| 32 | 0.71580 | 0.89563 | nan | 23.1 | 63.6 |
| 33 | 0.81298 | 1.01662 | nan | 23.1 | 63.7 |
| 34 | 0.89650 | 0.99745 | nan | 23.1 | 63.7 |
| 35 | 1.12228 | 1.21426 | nan | 23.1 | 63.6 |
| 36 | 1.12546 | 0.90298 | nan | 23.1 | 63.6 |
| 37 | 1.43867 | 1.36995 | nan | 23.1 | 63.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.16236352027362927,
    "best_epoch": 12,
    "epochs_run": 37,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.162363436867012,
      "MAE": 0.022683200572919855,
      "MSE": 0.001160814128537864,
      "RMSE": 0.034070722454005345,
      "SpearmanR": 0.8084202023224504,
      "Wasserstein": 0.9747706508724605,
      "KSstat": 0.3165974320241692,
      "KL_batchmean_rows": 0.16236352027362927
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.17203943321737986,
      "MAE": 0.023151768278812154,
      "MSE": 0.001171603153411907,
      "RMSE": 0.03422868904021752,
      "SpearmanR": 0.7916879787787094,
      "Wasserstein": 1.0223526358540502,
      "KSstat": 0.3142552946593002,
      "KL_batchmean_rows": 0.17203951847926469
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.27843777080048543,
      "val_kl": 0.2174219494499829,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.581353902816772,
      "ms_per_step": 56.697944635858875,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.2174219494499829,
      "best_epoch": 1,
      "mem_rss_mb": 737.1,
      "mem_peak_rss_mb": 737.1,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.17182593675684338,
      "val_kl": 0.21546117402275525,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.065610885620117,
      "ms_per_step": 55.2771649741601,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21546117402275525,
      "best_epoch": 2,
      "mem_rss_mb": 836.7,
      "mem_peak_rss_mb": 836.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.150850728913608,
      "val_kl": 0.18665768228628846,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.182126998901367,
      "ms_per_step": 55.598146002483105,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18665768228628846,
      "best_epoch": 3,
      "mem_rss_mb": 869.2,
      "mem_peak_rss_mb": 869.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.13839791891660244,
      "val_kl": 0.1834137343207875,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.05269980430603,
      "ms_per_step": 55.241597257041406,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1834137343207875,
      "best_epoch": 4,
      "mem_rss_mb": 903.0,
      "mem_peak_rss_mb": 903.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.13135878871048778,
      "val_kl": 0.18602165297078943,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.054641008377075,
      "ms_per_step": 55.24694492665861,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1834137343207875,
      "best_epoch": 4,
      "mem_rss_mb": 931.9,
      "mem_peak_rss_mb": 931.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.12681333180876145,
      "val_kl": 0.1857489557064552,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.084017038345337,
      "ms_per_step": 55.327870629050516,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1834137343207875,
      "best_epoch": 4,
      "mem_rss_mb": 960.3,
      "mem_peak_rss_mb": 960.3,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.12297511236234145,
      "val_kl": 0.18534709089112067,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.10716223716736,
      "ms_per_step": 55.391631507348094,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1834137343207875,
      "best_epoch": 4,
      "mem_rss_mb": 985.3,
      "mem_peak_rss_mb": 985.3,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.11954453179084236,
      "val_kl": 0.17720306949673104,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.064345121383667,
      "ms_per_step": 55.27367802034068,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17720306949673104,
      "best_epoch": 8,
      "mem_rss_mb": 1009.6,
      "mem_peak_rss_mb": 1009.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.11707495306887902,
      "val_kl": 0.17702039102052994,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.018678903579712,
      "ms_per_step": 55.14787576743722,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17702039102052994,
      "best_epoch": 9,
      "mem_rss_mb": 1033.7,
      "mem_peak_rss_mb": 1033.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.11572914995437811,
      "val_kl": 0.1739672263223239,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.01998281478882,
      "ms_per_step": 55.151467809335585,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1739672263223239,
      "best_epoch": 10,
      "mem_rss_mb": 1060.5,
      "mem_peak_rss_mb": 1060.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.11494364977375535,
      "val_kl": 0.18725539723191736,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.049125909805298,
      "ms_per_step": 55.231751817645446,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1739672263223239,
      "best_epoch": 10,
      "mem_rss_mb": 1085.2,
      "mem_peak_rss_mb": 1085.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.11822458504398992,
      "val_kl": 0.16236352027362927,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.044130086898804,
      "ms_per_step": 55.217989220106894,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1109.5,
      "mem_peak_rss_mb": 1109.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.12124085584373186,
      "val_kl": 0.1703311891354103,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.04978108406067,
      "ms_per_step": 55.23355670540129,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1133.6,
      "mem_peak_rss_mb": 1133.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.1264339012424808,
      "val_kl": 0.17460981409355233,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.00426197052002,
      "ms_per_step": 63.372622508319616,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1159.7,
      "mem_peak_rss_mb": 1159.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.134857698248766,
      "val_kl": 0.19111823459406274,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.756925344467163,
      "ms_per_step": 62.69125439247152,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1183.9,
      "mem_peak_rss_mb": 1183.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.14186459094203865,
      "val_kl": 0.20617091850211614,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.854202032089233,
      "ms_per_step": 62.959234248179705,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1210.0,
      "mem_peak_rss_mb": 1210.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.15207908858773464,
      "val_kl": 0.2072220442158218,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.800663232803345,
      "ms_per_step": 62.81174444298442,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1236.4,
      "mem_peak_rss_mb": 1236.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.1732576751347744,
      "val_kl": 0.2572529887864957,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.811496019363403,
      "ms_per_step": 62.84158683020221,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1262.7,
      "mem_peak_rss_mb": 1262.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.27996128965836253,
      "val_kl": 0.22677377718092812,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.81989097595215,
      "ms_per_step": 62.86471343237506,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1286.8,
      "mem_peak_rss_mb": 1286.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.26550924474214394,
      "val_kl": 0.29826335100248863,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.868260860443115,
      "ms_per_step": 62.9979638028736,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1310.7,
      "mem_peak_rss_mb": 1310.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 0.2324656310078198,
      "val_kl": 0.25620671125337074,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.8877432346344,
      "ms_per_step": 63.05163425519118,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1334.6,
      "mem_peak_rss_mb": 1334.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 0.23521808323452953,
      "val_kl": 0.2656637001613836,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.959829092025757,
      "ms_per_step": 63.250217884368475,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1358.7,
      "mem_peak_rss_mb": 1358.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 0.2560504595684939,
      "val_kl": 0.3394767075506942,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.963335752487183,
      "ms_per_step": 63.2598781060253,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1382.8,
      "mem_peak_rss_mb": 1382.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 0.28247391512571285,
      "val_kl": 0.32961642562082527,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.019582986831665,
      "ms_per_step": 63.41482916482553,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1406.9,
      "mem_peak_rss_mb": 1406.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 0.2754762814721457,
      "val_kl": 0.43681889905670257,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.021682024002075,
      "ms_per_step": 63.42061163636935,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1432.2,
      "mem_peak_rss_mb": 1432.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 0.3108643586067457,
      "val_kl": 0.490624018090009,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.040812015533447,
      "ms_per_step": 63.4733113375577,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1455.6,
      "mem_peak_rss_mb": 1455.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 0.3232361675540278,
      "val_kl": 0.38620033552279287,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.984513998031616,
      "ms_per_step": 63.318220380252384,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1479.8,
      "mem_peak_rss_mb": 1479.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 0.3296441512166961,
      "val_kl": 0.3013198022755971,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.98351526260376,
      "ms_per_step": 63.31546904298556,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1503.8,
      "mem_peak_rss_mb": 1503.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 0.3547437768583455,
      "val_kl": 0.3344175269596526,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.016513109207153,
      "ms_per_step": 63.406372201672596,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1527.9,
      "mem_peak_rss_mb": 1527.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 30,
      "train_kl": 0.45000573922944137,
      "val_kl": 0.8404330135472231,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.051669597625732,
      "ms_per_step": 63.50322203202681,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1551.9,
      "mem_peak_rss_mb": 1551.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 31,
      "train_kl": 0.5765330909697477,
      "val_kl": 0.6802641761987231,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.040553092956543,
      "ms_per_step": 63.47259805222188,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1576.0,
      "mem_peak_rss_mb": 1576.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 32,
      "train_kl": 0.7157979677367144,
      "val_kl": 0.8956286669497764,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.0731680393219,
      "ms_per_step": 63.56244638931653,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1602.1,
      "mem_peak_rss_mb": 1602.1,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 33,
      "train_kl": 0.8129756072171792,
      "val_kl": 1.0166247088383331,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.107839822769165,
      "ms_per_step": 63.65796094426767,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1627.4,
      "mem_peak_rss_mb": 1627.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 34,
      "train_kl": 0.8964955405262877,
      "val_kl": 0.9974483455415939,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.12683892250061,
      "ms_per_step": 63.71030006198515,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1651.2,
      "mem_peak_rss_mb": 1651.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 35,
      "train_kl": 1.1222787568391848,
      "val_kl": 1.2142576096641333,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.08577275276184,
      "ms_per_step": 63.59717011780121,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1674.7,
      "mem_peak_rss_mb": 1674.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 36,
      "train_kl": 1.125456899732926,
      "val_kl": 0.9029822242944262,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.097732067108154,
      "ms_per_step": 63.630115887350286,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1699.1,
      "mem_peak_rss_mb": 1699.1,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 37,
      "train_kl": 1.438672408584721,
      "val_kl": 1.3699461853396135,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.07040309906006,
      "ms_per_step": 63.55482947399465,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16236352027362927,
      "best_epoch": 12,
      "mem_rss_mb": 1723.0,
      "mem_peak_rss_mb": 1723.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 845.8303139209747,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1723 MB; peak mps_driver_allocated 1179 MB"
  },
  "model": {
    "name": "autoformer[plain](enc_in=10)",
    "params_total": 469552,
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
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_autoformer_10f_plain_s43",
  "arch": "autoformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 10f (HiC) seed 43: best val(chr6) KL 0.16236 at epoch 12 (37/150 epochs run, cap_binding=False); test(chr9) KL 0.17204, Sp 0.7917. reload_delta=0.00e+00

