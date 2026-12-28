# Run mh_patchtst_10f_teacher_s42

- **created_at:** 2026-12-23T16:00:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_patchtst_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14298 | 0.07812 | nan | 71.0 | 195.5 |
| 2 | 0.07194 | 0.07164 | nan | 70.6 | 194.6 |
| 3 | 0.06679 | 0.07047 | nan | 70.8 | 195.0 |
| 4 | 0.06402 | 0.06882 | nan | 71.1 | 195.9 |
| 5 | 0.06229 | 0.06510 | nan | 71.4 | 196.8 |
| 6 | 0.06094 | 0.06674 | nan | 72.0 | 198.2 |
| 7 | 0.06010 | 0.06416 | nan | 72.4 | 199.4 |
| 8 | 0.05901 | 0.06447 | nan | 72.7 | 200.4 |
| 9 | 0.05856 | 0.06480 | nan | 73.2 | 201.6 |
| 10 | 0.05735 | 0.06333 | nan | 73.6 | 202.7 |
| 11 | 0.05665 | 0.06235 | nan | 73.9 | 203.5 |
| 12 | 0.05687 | 0.06334 | nan | 74.1 | 204.2 |
| 13 | 0.05624 | 0.06099 | nan | 74.2 | 204.5 |
| 14 | 0.05555 | 0.06281 | nan | 74.6 | 205.4 |
| 15 | 0.05524 | 0.05887 | nan | 74.9 | 206.4 |
| 16 | 0.05483 | 0.05850 | nan | 75.3 | 207.5 |
| 17 | 0.05478 | 0.06081 | nan | 75.6 | 208.2 |
| 18 | 0.05465 | 0.05981 | nan | 75.8 | 208.9 |
| 19 | 0.05402 | 0.06005 | nan | 76.0 | 209.5 |
| 20 | 0.05401 | 0.06074 | nan | 76.3 | 210.1 |
| 21 | 0.05396 | 0.05995 | nan | 76.5 | 210.8 |
| 22 | 0.05394 | 0.06149 | nan | 76.8 | 211.5 |
| 23 | 0.05373 | 0.06332 | nan | 77.0 | 212.1 |
| 24 | 0.05328 | 0.05908 | nan | 71.8 | 197.7 |
| 25 | 0.05322 | 0.05935 | nan | 68.8 | 189.6 |
| 26 | 0.05312 | 0.06030 | nan | 69.0 | 190.1 |
| 27 | 0.05282 | 0.06134 | nan | 69.2 | 190.7 |
| 28 | 0.05271 | 0.06131 | nan | 69.4 | 191.3 |
| 29 | 0.05252 | 0.05880 | nan | 69.6 | 191.8 |
| 30 | 0.05258 | 0.05910 | nan | 69.9 | 192.7 |
| 31 | 0.05222 | 0.06154 | nan | 70.2 | 193.5 |
| 32 | 0.05211 | 0.06298 | nan | 71.8 | 197.9 |
| 33 | 0.05212 | 0.06007 | nan | 71.4 | 196.7 |
| 34 | 0.05170 | 0.06184 | nan | 69.3 | 190.9 |
| 35 | 0.05194 | 0.05967 | nan | 69.3 | 190.9 |
| 36 | 0.05154 | 0.05961 | nan | 69.6 | 191.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.058502938596143465,
    "best_epoch": 16,
    "epochs_run": 36,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05850285368498349,
      "MAE": 0.012648000953966594,
      "MSE": 0.00038849787645876355,
      "RMSE": 0.019710349475815073,
      "SpearmanR": 0.9228793326646371,
      "Wasserstein": 0.5449667742322023,
      "KSstat": 0.29767749244712993,
      "KL_batchmean_rows": 0.058502938596143465
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06415757056191183,
      "MAE": 0.013026452277209551,
      "MSE": 0.0004233704844700111,
      "RMSE": 0.020575968615596473,
      "SpearmanR": 0.9011594584330067,
      "Wasserstein": 0.5772913667073774,
      "KSstat": 0.29077463167587475,
      "KL_batchmean_rows": 0.06415765500639464
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14297975462248175,
      "val_kl": 0.07811585092112378,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.96684503555298,
      "ms_per_step": 195.50095051116523,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07811585092112378,
      "best_epoch": 1,
      "mem_rss_mb": 766.9,
      "mem_peak_rss_mb": 766.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07194476149791529,
      "val_kl": 0.07163615500458778,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.63644909858704,
      "ms_per_step": 194.59076886663095,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07163615500458778,
      "best_epoch": 2,
      "mem_rss_mb": 824.1,
      "mem_peak_rss_mb": 824.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 3,
      "train_kl": 0.06679124155238311,
      "val_kl": 0.07047174041724998,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.77592515945435,
      "ms_per_step": 194.97500043926817,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07047174041724998,
      "best_epoch": 3,
      "mem_rss_mb": 844.4,
      "mem_peak_rss_mb": 844.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 4,
      "train_kl": 0.06402189208620508,
      "val_kl": 0.06881512471916452,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.11026096343994,
      "ms_per_step": 195.89603571195576,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06881512471916452,
      "best_epoch": 4,
      "mem_rss_mb": 864.6,
      "mem_peak_rss_mb": 864.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 5,
      "train_kl": 0.06229480772635825,
      "val_kl": 0.06510488778082625,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.42716908454895,
      "ms_per_step": 196.76906083897782,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06510488778082625,
      "best_epoch": 5,
      "mem_rss_mb": 884.1,
      "mem_peak_rss_mb": 884.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 6,
      "train_kl": 0.060939189467384136,
      "val_kl": 0.06674333079703985,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.95229697227478,
      "ms_per_step": 198.215694138498,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06510488778082625,
      "best_epoch": 5,
      "mem_rss_mb": 900.4,
      "mem_peak_rss_mb": 900.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 7,
      "train_kl": 0.06010337470525224,
      "val_kl": 0.06416067774562317,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.39516711235046,
      "ms_per_step": 199.4357220725908,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06416067774562317,
      "best_epoch": 7,
      "mem_rss_mb": 917.7,
      "mem_peak_rss_mb": 917.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 8,
      "train_kl": 0.059010970783381425,
      "val_kl": 0.06447458454489348,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.74198389053345,
      "ms_per_step": 200.391140194307,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06416067774562317,
      "best_epoch": 7,
      "mem_rss_mb": 936.8,
      "mem_peak_rss_mb": 936.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 9,
      "train_kl": 0.05855611216061372,
      "val_kl": 0.06479839558327666,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.19108486175537,
      "ms_per_step": 201.62833295249413,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06416067774562317,
      "best_epoch": 7,
      "mem_rss_mb": 954.4,
      "mem_peak_rss_mb": 954.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 10,
      "train_kl": 0.05735245455805592,
      "val_kl": 0.06333439126835849,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.59680318832397,
      "ms_per_step": 202.7460142929035,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06333439126835849,
      "best_epoch": 10,
      "mem_rss_mb": 972.0,
      "mem_peak_rss_mb": 972.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 11,
      "train_kl": 0.056649428805125975,
      "val_kl": 0.06235011207373121,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.88313889503479,
      "ms_per_step": 203.53481789265783,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06235011207373121,
      "best_epoch": 11,
      "mem_rss_mb": 993.4,
      "mem_peak_rss_mb": 993.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 12,
      "train_kl": 0.05686753541846906,
      "val_kl": 0.06333696359594063,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.11231803894043,
      "ms_per_step": 204.16616539653012,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06235011207373121,
      "best_epoch": 11,
      "mem_rss_mb": 1013.2,
      "mem_peak_rss_mb": 1013.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 13,
      "train_kl": 0.056236207577561544,
      "val_kl": 0.06099102907670589,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.23054194450378,
      "ms_per_step": 204.49185108678728,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06099102907670589,
      "best_epoch": 13,
      "mem_rss_mb": 1031.1,
      "mem_peak_rss_mb": 1031.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 14,
      "train_kl": 0.05554787821800913,
      "val_kl": 0.06281187123762517,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.57101106643677,
      "ms_per_step": 205.4297825521674,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06099102907670589,
      "best_epoch": 13,
      "mem_rss_mb": 1052.0,
      "mem_peak_rss_mb": 1052.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 15,
      "train_kl": 0.05524427519685309,
      "val_kl": 0.0588730997909592,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.91639709472656,
      "ms_per_step": 206.38125921412276,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0588730997909592,
      "best_epoch": 15,
      "mem_rss_mb": 1069.9,
      "mem_peak_rss_mb": 1069.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 16,
      "train_kl": 0.05482584140558545,
      "val_kl": 0.058502938596143465,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.31675004959106,
      "ms_per_step": 207.48415991622883,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1093.5,
      "mem_peak_rss_mb": 1093.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 17,
      "train_kl": 0.0547802288382835,
      "val_kl": 0.06080920617025785,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.59458708763123,
      "ms_per_step": 208.24955120559565,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1112.2,
      "mem_peak_rss_mb": 1112.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 18,
      "train_kl": 0.054650972666572935,
      "val_kl": 0.05981452169735266,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.8138439655304,
      "ms_per_step": 208.85356464333444,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1127.1,
      "mem_peak_rss_mb": 1127.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 19,
      "train_kl": 0.0540182804663155,
      "val_kl": 0.06005289749076359,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.04966497421265,
      "ms_per_step": 209.50320929535164,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1142.9,
      "mem_peak_rss_mb": 1142.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 20,
      "train_kl": 0.05401266577651021,
      "val_kl": 0.060738558207393774,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.27478122711182,
      "ms_per_step": 210.12336426201603,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1160.0,
      "mem_peak_rss_mb": 1160.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 21,
      "train_kl": 0.053957770842822786,
      "val_kl": 0.059949445004189486,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.52232074737549,
      "ms_per_step": 210.805291315084,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1177.0,
      "mem_peak_rss_mb": 1177.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 22,
      "train_kl": 0.05394320259737903,
      "val_kl": 0.06148761852990464,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.7716932296753,
      "ms_per_step": 211.49226785034517,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1194.5,
      "mem_peak_rss_mb": 1194.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 23,
      "train_kl": 0.05372913912472318,
      "val_kl": 0.06331559423233447,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.9941918849945,
      "ms_per_step": 212.10521180439258,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1212.3,
      "mem_peak_rss_mb": 1212.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 24,
      "train_kl": 0.05327878868817955,
      "val_kl": 0.05908413307904477,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.78072595596313,
      "ms_per_step": 197.74304671064223,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1232.0,
      "mem_peak_rss_mb": 1232.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 25,
      "train_kl": 0.05321916642267842,
      "val_kl": 0.059345353838180126,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.8401300907135,
      "ms_per_step": 189.64223165485814,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1250.1,
      "mem_peak_rss_mb": 1250.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 26,
      "train_kl": 0.05312132020545071,
      "val_kl": 0.06029933485739901,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.01385307312012,
      "ms_per_step": 190.12080736396726,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1270.6,
      "mem_peak_rss_mb": 1270.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 27,
      "train_kl": 0.05281753648205894,
      "val_kl": 0.061342234914036314,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.22131609916687,
      "ms_per_step": 190.69233085169935,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1290.1,
      "mem_peak_rss_mb": 1290.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 28,
      "train_kl": 0.05270883579515229,
      "val_kl": 0.061311425183114686,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.44195699691772,
      "ms_per_step": 191.30015701630228,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1309.8,
      "mem_peak_rss_mb": 1309.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 29,
      "train_kl": 0.052524652588630184,
      "val_kl": 0.05880355273128636,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.63752794265747,
      "ms_per_step": 191.83891995222444,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1328.4,
      "mem_peak_rss_mb": 1328.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 30,
      "train_kl": 0.05258448266991242,
      "val_kl": 0.05909521219593521,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.93486404418945,
      "ms_per_step": 192.6580276699434,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1343.8,
      "mem_peak_rss_mb": 1343.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 31,
      "train_kl": 0.052218725130003016,
      "val_kl": 0.061544985065287335,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.23301815986633,
      "ms_per_step": 193.4793888701552,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1359.8,
      "mem_peak_rss_mb": 1359.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 32,
      "train_kl": 0.052105741878104274,
      "val_kl": 0.06298288348218105,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.84149503707886,
      "ms_per_step": 197.91045464760015,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1377.0,
      "mem_peak_rss_mb": 1377.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 33,
      "train_kl": 0.0521229522266828,
      "val_kl": 0.06007304018717878,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.41834688186646,
      "ms_per_step": 196.74475725032082,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1394.8,
      "mem_peak_rss_mb": 1394.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 34,
      "train_kl": 0.05170021709003396,
      "val_kl": 0.06184368378446181,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.29875898361206,
      "ms_per_step": 190.9056721311627,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1412.3,
      "mem_peak_rss_mb": 1412.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 35,
      "train_kl": 0.051943942535022075,
      "val_kl": 0.05966892444115031,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.30394577980042,
      "ms_per_step": 190.91996082589645,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1429.6,
      "mem_peak_rss_mb": 1429.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 36,
      "train_kl": 0.0515398513577037,
      "val_kl": 0.05961056000516494,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.560311794281,
      "ms_per_step": 191.62620329003033,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.058502938596143465,
      "best_epoch": 16,
      "mem_rss_mb": 1446.9,
      "mem_peak_rss_mb": 1446.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    }
  ],
  "duration_seconds": 2668.515188932419,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1447 MB; peak mps_driver_allocated 2279 MB"
  },
  "model": {
    "name": "patchtst[teacher_history](enc_in=10)",
    "params_total": 1100358,
    "params_trainable": 761906,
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
    "cond_hparams": {
      "d_cond": 64,
      "n_heads": 4,
      "n_layers": 1,
      "d_ff": 128,
      "dropout": 0.0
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
  "run_id": "mh_patchtst_10f_teacher_s42",
  "arch": "patchtst",
  "mode": "teacher_history",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [teacher_history] 10f (HiC) seed 42: best val(chr6) KL 0.05850 at epoch 16 (36/100 epochs run, cap_binding=False); test(chr9) KL 0.06416, Sp 0.9012. reload_delta=0.00e+00

