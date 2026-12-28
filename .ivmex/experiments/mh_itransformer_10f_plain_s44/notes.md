# Run mh_itransformer_10f_plain_s44

- **created_at:** 2026-12-24T01:49:12+03:00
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
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_itransformer_10f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.34264 | 0.13341 | nan | 21.6 | 59.5 |
| 2 | 0.13873 | 0.10932 | nan | 21.3 | 58.6 |
| 3 | 0.11272 | 0.09362 | nan | 21.3 | 58.7 |
| 4 | 0.10102 | 0.08332 | nan | 21.3 | 58.8 |
| 5 | 0.09495 | 0.08726 | nan | 21.3 | 58.8 |
| 6 | 0.09083 | 0.07731 | nan | 21.3 | 58.6 |
| 7 | 0.08718 | 0.07872 | nan | 21.3 | 58.7 |
| 8 | 0.08452 | 0.07696 | nan | 21.3 | 58.7 |
| 9 | 0.08336 | 0.07326 | nan | 21.4 | 58.9 |
| 10 | 0.08182 | 0.07228 | nan | 21.2 | 58.5 |
| 11 | 0.07901 | 0.07354 | nan | 19.6 | 54.1 |
| 12 | 0.07888 | 0.08259 | nan | 19.3 | 53.1 |
| 13 | 0.07617 | 0.07407 | nan | 19.3 | 53.1 |
| 14 | 0.07672 | 0.07063 | nan | 19.3 | 53.2 |
| 15 | 0.07537 | 0.07692 | nan | 19.3 | 53.3 |
| 16 | 0.07365 | 0.07308 | nan | 19.3 | 53.1 |
| 17 | 0.07412 | 0.07222 | nan | 19.3 | 53.2 |
| 18 | 0.07247 | 0.07513 | nan | 19.3 | 53.1 |
| 19 | 0.07179 | 0.07123 | nan | 19.3 | 53.2 |
| 20 | 0.07273 | 0.07130 | nan | 19.3 | 53.1 |
| 21 | 0.07010 | 0.07178 | nan | 19.4 | 53.4 |
| 22 | 0.07092 | 0.07333 | nan | 19.4 | 53.5 |
| 23 | 0.07103 | 0.07372 | nan | 19.4 | 53.5 |
| 24 | 0.06938 | 0.07093 | nan | 19.4 | 53.5 |
| 25 | 0.06868 | 0.07687 | nan | 19.4 | 53.5 |
| 26 | 0.06732 | 0.07359 | nan | 19.5 | 53.7 |
| 27 | 0.06648 | 0.07076 | nan | 19.6 | 54.0 |
| 28 | 0.06633 | 0.07375 | nan | 19.6 | 54.0 |
| 29 | 0.06711 | 0.07157 | nan | 19.6 | 54.0 |
| 30 | 0.06643 | 0.06976 | nan | 19.7 | 54.1 |
| 31 | 0.06583 | 0.07770 | nan | 19.7 | 54.2 |
| 32 | 0.06599 | 0.07648 | nan | 19.8 | 54.5 |
| 33 | 0.06523 | 0.07369 | nan | 19.7 | 54.2 |
| 34 | 0.06445 | 0.07878 | nan | 19.7 | 54.3 |
| 35 | 0.06407 | 0.07243 | nan | 19.8 | 54.5 |
| 36 | 0.06276 | 0.07000 | nan | 19.7 | 54.3 |
| 37 | 0.06314 | 0.06900 | nan | 19.7 | 54.3 |
| 38 | 0.06281 | 0.07159 | nan | 19.6 | 54.1 |
| 39 | 0.06185 | 0.07122 | nan | 19.7 | 54.2 |
| 40 | 0.06122 | 0.07740 | nan | 19.7 | 54.4 |
| 41 | 0.06132 | 0.07137 | nan | 19.7 | 54.3 |
| 42 | 0.06048 | 0.07147 | nan | 19.8 | 54.6 |
| 43 | 0.05971 | 0.07493 | nan | 19.9 | 54.9 |
| 44 | 0.05923 | 0.07290 | nan | 19.9 | 54.8 |
| 45 | 0.05979 | 0.07205 | nan | 20.1 | 55.3 |
| 46 | 0.06035 | 0.07187 | nan | 20.2 | 55.6 |
| 47 | 0.05921 | 0.06994 | nan | 20.3 | 56.0 |
| 48 | 0.05846 | 0.07409 | nan | 20.3 | 55.9 |
| 49 | 0.05913 | 0.07555 | nan | 20.2 | 55.7 |
| 50 | 0.05743 | 0.06964 | nan | 20.3 | 55.8 |
| 51 | 0.05657 | 0.07284 | nan | 20.2 | 55.8 |
| 52 | 0.05659 | 0.07245 | nan | 20.2 | 55.6 |
| 53 | 0.05679 | 0.07552 | nan | 20.3 | 55.8 |
| 54 | 0.05699 | 0.07514 | nan | 20.2 | 55.6 |
| 55 | 0.05588 | 0.07553 | nan | 20.1 | 55.4 |
| 56 | 0.05612 | 0.08081 | nan | 20.2 | 55.6 |
| 57 | 0.05459 | 0.07296 | nan | 20.5 | 56.5 |
| 58 | 0.05375 | 0.07256 | nan | 20.6 | 56.9 |
| 59 | 0.05478 | 0.07519 | nan | 20.6 | 56.9 |
| 60 | 0.05447 | 0.07415 | nan | 20.9 | 57.5 |
| 61 | 0.05433 | 0.07551 | nan | 20.9 | 57.7 |
| 62 | 0.05383 | 0.07491 | nan | 21.0 | 57.7 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.06900263898682378,
    "best_epoch": 37,
    "epochs_run": 62,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06900255368718385,
      "MAE": 0.013897382598284165,
      "MSE": 0.0004600359343891655,
      "RMSE": 0.02144844829793441,
      "SpearmanR": 0.9104213769543065,
      "Wasserstein": 0.5894978885798076,
      "KSstat": 0.3075528700906344,
      "KL_batchmean_rows": 0.06900263898682378
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.09252329456168101,
      "MAE": 0.01546073156511359,
      "MSE": 0.0006433583430495049,
      "RMSE": 0.025364509517227116,
      "SpearmanR": 0.8711015683055344,
      "Wasserstein": 0.6964351411243264,
      "KSstat": 0.3070614640883978,
      "KL_batchmean_rows": 0.09252337987910318
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.3426399026938378,
      "val_kl": 0.13341420741239704,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.60633087158203,
      "ms_per_step": 59.521572648986314,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.13341420741239704,
      "best_epoch": 1,
      "mem_rss_mb": 598.3,
      "mem_peak_rss_mb": 598.3,
      "mem_mps_allocated_mb": 101.4,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.13873431441622988,
      "val_kl": 0.10931587190426369,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.264470100402832,
      "ms_per_step": 58.579807439126256,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.10931587190426369,
      "best_epoch": 2,
      "mem_rss_mb": 618.8,
      "mem_peak_rss_mb": 618.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 3,
      "train_kl": 0.11272414921482732,
      "val_kl": 0.09361874545809006,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.293973207473755,
      "ms_per_step": 58.66108321618114,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09361874545809006,
      "best_epoch": 3,
      "mem_rss_mb": 642.5,
      "mem_peak_rss_mb": 642.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 4,
      "train_kl": 0.10101545854540896,
      "val_kl": 0.0833180587457386,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.326262712478638,
      "ms_per_step": 58.750035020602304,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0833180587457386,
      "best_epoch": 4,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 5,
      "train_kl": 0.09494525972066176,
      "val_kl": 0.08725976511791034,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.340886116027832,
      "ms_per_step": 58.79031987886455,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0833180587457386,
      "best_epoch": 4,
      "mem_rss_mb": 662.7,
      "mem_peak_rss_mb": 662.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 6,
      "train_kl": 0.09082663666775076,
      "val_kl": 0.07731461020754904,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.283729076385498,
      "ms_per_step": 58.632862469381536,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07731461020754904,
      "best_epoch": 6,
      "mem_rss_mb": 673.7,
      "mem_peak_rss_mb": 673.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 7,
      "train_kl": 0.08717758237248281,
      "val_kl": 0.07872259854550089,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.317552089691162,
      "ms_per_step": 58.72603881457621,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07731461020754904,
      "best_epoch": 6,
      "mem_rss_mb": 696.4,
      "mem_peak_rss_mb": 696.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 8,
      "train_kl": 0.08452276967609552,
      "val_kl": 0.07696278232101947,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.303956985473633,
      "ms_per_step": 58.68858673684196,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07696278232101947,
      "best_epoch": 8,
      "mem_rss_mb": 710.3,
      "mem_peak_rss_mb": 710.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 9,
      "train_kl": 0.08335906691007706,
      "val_kl": 0.07326495092801097,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.39228916168213,
      "ms_per_step": 58.93192606524003,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07326495092801097,
      "best_epoch": 9,
      "mem_rss_mb": 736.0,
      "mem_peak_rss_mb": 736.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 10,
      "train_kl": 0.08181699757405221,
      "val_kl": 0.07227906662171701,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.244393825531006,
      "ms_per_step": 58.52450089677963,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07227906662171701,
      "best_epoch": 10,
      "mem_rss_mb": 758.0,
      "mem_peak_rss_mb": 758.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 11,
      "train_kl": 0.07900516418919747,
      "val_kl": 0.07353761188933497,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.63562297821045,
      "ms_per_step": 54.0926252843263,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07227906662171701,
      "best_epoch": 10,
      "mem_rss_mb": 764.4,
      "mem_peak_rss_mb": 764.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 12,
      "train_kl": 0.07888215054698884,
      "val_kl": 0.08258982842782472,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.272068977355957,
      "ms_per_step": 53.091099111173435,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07227906662171701,
      "best_epoch": 10,
      "mem_rss_mb": 770.4,
      "mem_peak_rss_mb": 770.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 13,
      "train_kl": 0.07617076964581965,
      "val_kl": 0.07406971548259078,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.2918541431427,
      "ms_per_step": 53.14560370011763,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07227906662171701,
      "best_epoch": 10,
      "mem_rss_mb": 776.4,
      "mem_peak_rss_mb": 776.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 14,
      "train_kl": 0.07671895932108574,
      "val_kl": 0.07062574095596359,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.294525146484375,
      "ms_per_step": 53.15296183604511,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 782.4,
      "mem_peak_rss_mb": 782.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 15,
      "train_kl": 0.07537109077428326,
      "val_kl": 0.07691662102667586,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.330454111099243,
      "ms_per_step": 53.25193969999791,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 788.7,
      "mem_peak_rss_mb": 788.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 16,
      "train_kl": 0.07365033415353987,
      "val_kl": 0.07307529593522455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.27752375602722,
      "ms_per_step": 53.10612604966177,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 796.6,
      "mem_peak_rss_mb": 796.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 17,
      "train_kl": 0.07412087753127758,
      "val_kl": 0.07222002337706414,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.306394815444946,
      "ms_per_step": 53.18566064860867,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 805.0,
      "mem_peak_rss_mb": 805.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 18,
      "train_kl": 0.07247106795591757,
      "val_kl": 0.07513285965357662,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.29135274887085,
      "ms_per_step": 53.144222448680026,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 815.0,
      "mem_peak_rss_mb": 815.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 19,
      "train_kl": 0.07179463792274149,
      "val_kl": 0.07122689806082458,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.32155680656433,
      "ms_per_step": 53.22742921918549,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 821.1,
      "mem_peak_rss_mb": 821.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 20,
      "train_kl": 0.07272868531630387,
      "val_kl": 0.07130090448431378,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.285438299179077,
      "ms_per_step": 53.127929198840434,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 827.1,
      "mem_peak_rss_mb": 827.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 21,
      "train_kl": 0.07009843055456466,
      "val_kl": 0.07178171811867337,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.38618803024292,
      "ms_per_step": 53.40547666733587,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 833.2,
      "mem_peak_rss_mb": 833.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 22,
      "train_kl": 0.07091674321528638,
      "val_kl": 0.07333280168631286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.4077570438385,
      "ms_per_step": 53.46489543757163,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 839.2,
      "mem_peak_rss_mb": 839.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 23,
      "train_kl": 0.07102632047428901,
      "val_kl": 0.07372051913212434,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.40374517440796,
      "ms_per_step": 53.45384345566931,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 845.3,
      "mem_peak_rss_mb": 845.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 24,
      "train_kl": 0.06937617626934012,
      "val_kl": 0.07093398808712685,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.41146183013916,
      "ms_per_step": 53.47510146043846,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 851.3,
      "mem_peak_rss_mb": 851.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 25,
      "train_kl": 0.06867712128589304,
      "val_kl": 0.07686710314448146,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.41212010383606,
      "ms_per_step": 53.47691488660072,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 857.3,
      "mem_peak_rss_mb": 857.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 26,
      "train_kl": 0.06731545588530129,
      "val_kl": 0.07358762259929923,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.49140501022339,
      "ms_per_step": 53.695330606676,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 868.9,
      "mem_peak_rss_mb": 868.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 27,
      "train_kl": 0.06648344113478648,
      "val_kl": 0.0707609290442798,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.592194080352783,
      "ms_per_step": 53.97298644725284,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 884.7,
      "mem_peak_rss_mb": 884.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 28,
      "train_kl": 0.06632897315274913,
      "val_kl": 0.07375495167297179,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.590527057647705,
      "ms_per_step": 53.96839409820304,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 890.8,
      "mem_peak_rss_mb": 890.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 29,
      "train_kl": 0.0671137974856642,
      "val_kl": 0.07157272874768768,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.597509145736694,
      "ms_per_step": 53.98762850065205,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07062574095596359,
      "best_epoch": 14,
      "mem_rss_mb": 896.8,
      "mem_peak_rss_mb": 896.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 30,
      "train_kl": 0.06642912899864935,
      "val_kl": 0.06975625764207177,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.650852918624878,
      "ms_per_step": 54.13458104304374,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 902.8,
      "mem_peak_rss_mb": 902.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 31,
      "train_kl": 0.06582760837534571,
      "val_kl": 0.07769746765989552,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.65809202194214,
      "ms_per_step": 54.15452347642462,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 908.9,
      "mem_peak_rss_mb": 908.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 32,
      "train_kl": 0.06599403768983098,
      "val_kl": 0.07647751897483433,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.769020795822144,
      "ms_per_step": 54.46011238518497,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 914.8,
      "mem_peak_rss_mb": 914.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 33,
      "train_kl": 0.065230067942507,
      "val_kl": 0.07368702326656468,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.691076040267944,
      "ms_per_step": 54.245388540683045,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 920.9,
      "mem_peak_rss_mb": 920.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 34,
      "train_kl": 0.0644512204530318,
      "val_kl": 0.0787766403301965,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.704570055007935,
      "ms_per_step": 54.282562135008085,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 929.2,
      "mem_peak_rss_mb": 929.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 35,
      "train_kl": 0.06406867561589916,
      "val_kl": 0.07242633381639002,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.78718090057373,
      "ms_per_step": 54.510140221966196,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 935.2,
      "mem_peak_rss_mb": 935.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 36,
      "train_kl": 0.06276074368968483,
      "val_kl": 0.06999570509458236,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.727158069610596,
      "ms_per_step": 54.3447880705526,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06975625764207177,
      "best_epoch": 30,
      "mem_rss_mb": 941.2,
      "mem_peak_rss_mb": 941.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 37,
      "train_kl": 0.06313598904112154,
      "val_kl": 0.06900263898682378,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.698293924331665,
      "ms_per_step": 54.26527251882001,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 950.9,
      "mem_peak_rss_mb": 950.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 38,
      "train_kl": 0.06281344745482624,
      "val_kl": 0.0715861451589809,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.64280891418457,
      "ms_per_step": 54.11242125119716,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 957.1,
      "mem_peak_rss_mb": 957.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 39,
      "train_kl": 0.06185424559783016,
      "val_kl": 0.07121902606998685,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.677857875823975,
      "ms_per_step": 54.208974864528855,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 962.9,
      "mem_peak_rss_mb": 962.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 40,
      "train_kl": 0.061215961418697,
      "val_kl": 0.07740231842432857,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.738521099090576,
      "ms_per_step": 54.376091182067704,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 969.3,
      "mem_peak_rss_mb": 969.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 41,
      "train_kl": 0.06132333455786889,
      "val_kl": 0.07137497659896436,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.709991216659546,
      "ms_per_step": 54.297496464626846,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 975.2,
      "mem_peak_rss_mb": 975.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 42,
      "train_kl": 0.0604765844677598,
      "val_kl": 0.07147133141485947,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.811406135559082,
      "ms_per_step": 54.57687640649885,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 981.1,
      "mem_peak_rss_mb": 981.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 43,
      "train_kl": 0.05971241161514577,
      "val_kl": 0.07492575847130167,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.93933892250061,
      "ms_per_step": 54.92930832644796,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 987.3,
      "mem_peak_rss_mb": 987.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 44,
      "train_kl": 0.05923419915775951,
      "val_kl": 0.07289989174672844,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.900188207626343,
      "ms_per_step": 54.821455117427945,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 993.2,
      "mem_peak_rss_mb": 993.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 45,
      "train_kl": 0.05978767934047486,
      "val_kl": 0.07205070023090097,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.078224897384644,
      "ms_per_step": 55.31191431786403,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 999.3,
      "mem_peak_rss_mb": 999.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 46,
      "train_kl": 0.06035028954264875,
      "val_kl": 0.07187250921013132,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.179331064224243,
      "ms_per_step": 55.59044370309709,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1004.8,
      "mem_peak_rss_mb": 1004.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 47,
      "train_kl": 0.05921458197403545,
      "val_kl": 0.06993730233875287,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.318220138549805,
      "ms_per_step": 55.97305823291957,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1010.8,
      "mem_peak_rss_mb": 1010.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 48,
      "train_kl": 0.05845967991169819,
      "val_kl": 0.07409394500478877,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.29871678352356,
      "ms_per_step": 55.919329982158565,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1017.1,
      "mem_peak_rss_mb": 1017.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 49,
      "train_kl": 0.05913259216248168,
      "val_kl": 0.07554697313337527,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.2234148979187,
      "ms_per_step": 55.7118867711259,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1023.3,
      "mem_peak_rss_mb": 1023.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 50,
      "train_kl": 0.057430420378761844,
      "val_kl": 0.06963589292278463,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.266284942626953,
      "ms_per_step": 55.829986067842846,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1029.3,
      "mem_peak_rss_mb": 1029.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 51,
      "train_kl": 0.05657439892367555,
      "val_kl": 0.07284015989735768,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.240433931350708,
      "ms_per_step": 55.75877116074575,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1035.2,
      "mem_peak_rss_mb": 1035.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 52,
      "train_kl": 0.05658546254326161,
      "val_kl": 0.07245338287238268,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.18518900871277,
      "ms_per_step": 55.60658129121975,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1041.3,
      "mem_peak_rss_mb": 1041.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 53,
      "train_kl": 0.056792237890817575,
      "val_kl": 0.07552387476687705,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.263465881347656,
      "ms_per_step": 55.82222005880897,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1047.3,
      "mem_peak_rss_mb": 1047.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 54,
      "train_kl": 0.05698934204609598,
      "val_kl": 0.07513590536088742,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.178553104400635,
      "ms_per_step": 55.588300563087145,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1053.5,
      "mem_peak_rss_mb": 1053.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 55,
      "train_kl": 0.05588100307695465,
      "val_kl": 0.07553214666706558,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.112492084503174,
      "ms_per_step": 55.40631428237789,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1059.4,
      "mem_peak_rss_mb": 1059.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 56,
      "train_kl": 0.05612007745082385,
      "val_kl": 0.08080850843216357,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.191633939743042,
      "ms_per_step": 55.624335922157144,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1065.0,
      "mem_peak_rss_mb": 1065.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 57,
      "train_kl": 0.05458723983570892,
      "val_kl": 0.07295538608401203,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.493935108184814,
      "ms_per_step": 56.457121510151005,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1070.9,
      "mem_peak_rss_mb": 1070.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 58,
      "train_kl": 0.05375300917374201,
      "val_kl": 0.07256297128798378,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.64337396621704,
      "ms_per_step": 56.868798805005625,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1077.0,
      "mem_peak_rss_mb": 1077.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 59,
      "train_kl": 0.05477830079017264,
      "val_kl": 0.07519322248383951,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.64451003074646,
      "ms_per_step": 56.87192845935664,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1083.1,
      "mem_peak_rss_mb": 1083.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 60,
      "train_kl": 0.054474143439662684,
      "val_kl": 0.0741546331215481,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.871329069137573,
      "ms_per_step": 57.49677429514483,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1089.0,
      "mem_peak_rss_mb": 1089.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 61,
      "train_kl": 0.05433233339883407,
      "val_kl": 0.07550920100370563,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.93059206008911,
      "ms_per_step": 57.66003322338598,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1095.0,
      "mem_peak_rss_mb": 1095.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 62,
      "train_kl": 0.05383269336926379,
      "val_kl": 0.07490945597069501,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.96272611618042,
      "ms_per_step": 57.748556793885456,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06900263898682378,
      "best_epoch": 37,
      "mem_rss_mb": 1101.1,
      "mem_peak_rss_mb": 1101.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    }
  ],
  "duration_seconds": 1273.9071519374847,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1101 MB; peak mps_driver_allocated 1138 MB"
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
  "run_id": "mh_itransformer_10f_plain_s44",
  "arch": "itransformer",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 10f (HiC) seed 44: best val(chr6) KL 0.06900 at epoch 37 (62/150 epochs run, cap_binding=False); test(chr9) KL 0.09252, Sp 0.8711. reload_delta=0.00e+00

