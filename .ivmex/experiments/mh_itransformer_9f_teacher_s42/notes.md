# Run mh_itransformer_9f_teacher_s42

- **created_at:** 2026-12-23T11:38:58+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_itransformer_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14078 | 0.08364 | nan | 24.0 | 66.1 |
| 2 | 0.07341 | 0.07249 | nan | 23.3 | 64.2 |
| 3 | 0.06695 | 0.06991 | nan | 23.4 | 64.4 |
| 4 | 0.06367 | 0.07298 | nan | 23.5 | 64.8 |
| 5 | 0.06212 | 0.06689 | nan | 23.6 | 65.0 |
| 6 | 0.06097 | 0.07139 | nan | 23.6 | 64.9 |
| 7 | 0.06082 | 0.06626 | nan | 23.6 | 65.0 |
| 8 | 0.05969 | 0.06578 | nan | 23.6 | 65.1 |
| 9 | 0.05965 | 0.06614 | nan | 23.7 | 65.2 |
| 10 | 0.05908 | 0.06758 | nan | 23.8 | 65.5 |
| 11 | 0.05842 | 0.06465 | nan | 23.7 | 65.3 |
| 12 | 0.05857 | 0.06445 | nan | 23.7 | 65.4 |
| 13 | 0.05803 | 0.06330 | nan | 23.7 | 65.3 |
| 14 | 0.05755 | 0.06675 | nan | 23.8 | 65.6 |
| 15 | 0.05738 | 0.06554 | nan | 23.8 | 65.5 |
| 16 | 0.05695 | 0.06387 | nan | 23.9 | 65.7 |
| 17 | 0.05671 | 0.06698 | nan | 23.8 | 65.6 |
| 18 | 0.05712 | 0.06469 | nan | 23.9 | 65.7 |
| 19 | 0.05642 | 0.06356 | nan | 23.9 | 65.9 |
| 20 | 0.05595 | 0.06389 | nan | 23.9 | 65.9 |
| 21 | 0.05622 | 0.06271 | nan | 22.9 | 63.1 |
| 22 | 0.05566 | 0.06458 | nan | 21.8 | 60.2 |
| 23 | 0.05547 | 0.06650 | nan | 21.9 | 60.2 |
| 24 | 0.05526 | 0.06455 | nan | 21.9 | 60.4 |
| 25 | 0.05495 | 0.06341 | nan | 21.9 | 60.3 |
| 26 | 0.05490 | 0.06392 | nan | 22.0 | 60.6 |
| 27 | 0.05445 | 0.06691 | nan | 22.1 | 60.8 |
| 28 | 0.05449 | 0.06369 | nan | 22.1 | 61.0 |
| 29 | 0.05416 | 0.06225 | nan | 22.1 | 61.0 |
| 30 | 0.05354 | 0.06275 | nan | 22.3 | 61.3 |
| 31 | 0.05319 | 0.06467 | nan | 22.3 | 61.3 |
| 32 | 0.05303 | 0.06646 | nan | 22.3 | 61.5 |
| 33 | 0.05278 | 0.06381 | nan | 22.3 | 61.5 |
| 34 | 0.05234 | 0.06494 | nan | 22.4 | 61.7 |
| 35 | 0.05221 | 0.06311 | nan | 22.4 | 61.8 |
| 36 | 0.05180 | 0.06499 | nan | 22.5 | 61.9 |
| 37 | 0.05112 | 0.06559 | nan | 22.4 | 61.8 |
| 38 | 0.05089 | 0.06288 | nan | 22.5 | 61.9 |
| 39 | 0.05057 | 0.06314 | nan | 22.5 | 62.0 |
| 40 | 0.05013 | 0.06571 | nan | 22.6 | 62.1 |
| 41 | 0.04992 | 0.06349 | nan | 22.5 | 62.0 |
| 42 | 0.04925 | 0.06463 | nan | 22.6 | 62.2 |
| 43 | 0.04892 | 0.06406 | nan | 22.6 | 62.2 |
| 44 | 0.04855 | 0.06635 | nan | 22.6 | 62.3 |
| 45 | 0.04854 | 0.06822 | nan | 22.6 | 62.3 |
| 46 | 0.04794 | 0.06494 | nan | 22.6 | 62.4 |
| 47 | 0.04783 | 0.06617 | nan | 22.6 | 62.4 |
| 48 | 0.04733 | 0.06568 | nan | 22.6 | 62.3 |
| 49 | 0.04674 | 0.06564 | nan | 22.7 | 62.4 |
| 50 | 0.04608 | 0.06607 | nan | 22.6 | 62.4 |
| 51 | 0.04568 | 0.06919 | nan | 22.6 | 62.3 |
| 52 | 0.04553 | 0.06519 | nan | 22.7 | 62.4 |
| 53 | 0.04519 | 0.06789 | nan | 22.7 | 62.4 |
| 54 | 0.04465 | 0.06752 | nan | 22.7 | 62.5 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.06225232148818739,
    "best_epoch": 29,
    "epochs_run": 54,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06225223546490609,
      "MAE": 0.01324091117484525,
      "MSE": 0.00042094264537305214,
      "RMSE": 0.020516886834338492,
      "SpearmanR": 0.9208957017234917,
      "Wasserstein": 0.5744498759798191,
      "KSstat": 0.30249244712990936,
      "KL_batchmean_rows": 0.06225232148818739
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06503856765711052,
      "MAE": 0.013167810259688967,
      "MSE": 0.0004263238346058936,
      "RMSE": 0.020647610869199702,
      "SpearmanR": 0.90268883462845,
      "Wasserstein": 0.5897039940074963,
      "KSstat": 0.29575276243093923,
      "KL_batchmean_rows": 0.06503865292937278
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14077809549478132,
      "val_kl": 0.08364449598998101,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.982873678207397,
      "ms_per_step": 66.06852252949696,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08364449598998101,
      "best_epoch": 1,
      "mem_rss_mb": 751.3,
      "mem_peak_rss_mb": 751.3,
      "mem_mps_allocated_mb": 112.5,
      "mem_mps_driver_mb": 1195.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07341105080422619,
      "val_kl": 0.07249071547632131,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.298520803451538,
      "ms_per_step": 64.18325290207035,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07249071547632131,
      "best_epoch": 2,
      "mem_rss_mb": 814.6,
      "mem_peak_rss_mb": 814.6,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 3,
      "train_kl": 0.06694833906598327,
      "val_kl": 0.06991051331027397,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.39324688911438,
      "ms_per_step": 64.44420630610021,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06991051331027397,
      "best_epoch": 3,
      "mem_rss_mb": 844.2,
      "mem_peak_rss_mb": 844.2,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 4,
      "train_kl": 0.06366803147124522,
      "val_kl": 0.07298100217951749,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.51004195213318,
      "ms_per_step": 64.7659557910005,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06991051331027397,
      "best_epoch": 3,
      "mem_rss_mb": 865.3,
      "mem_peak_rss_mb": 865.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 5,
      "train_kl": 0.062124635018510926,
      "val_kl": 0.06689223263559024,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.57731008529663,
      "ms_per_step": 64.9512674526078,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06689223263559024,
      "best_epoch": 5,
      "mem_rss_mb": 877.8,
      "mem_peak_rss_mb": 877.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 6,
      "train_kl": 0.06096874656715012,
      "val_kl": 0.07138607004978145,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.569657802581787,
      "ms_per_step": 64.93018678397186,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06689223263559024,
      "best_epoch": 5,
      "mem_rss_mb": 895.7,
      "mem_peak_rss_mb": 895.7,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 7,
      "train_kl": 0.06082328094923792,
      "val_kl": 0.06625721980437771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.595744132995605,
      "ms_per_step": 65.00204995315593,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625721980437771,
      "best_epoch": 7,
      "mem_rss_mb": 911.4,
      "mem_peak_rss_mb": 911.4,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 8,
      "train_kl": 0.05969033367706068,
      "val_kl": 0.06578240481028023,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.624674081802368,
      "ms_per_step": 65.0817467818247,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06578240481028023,
      "best_epoch": 8,
      "mem_rss_mb": 930.7,
      "mem_peak_rss_mb": 930.7,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 9,
      "train_kl": 0.0596548909880734,
      "val_kl": 0.06614130587736286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.66774559020996,
      "ms_per_step": 65.20040107495856,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06578240481028023,
      "best_epoch": 8,
      "mem_rss_mb": 951.5,
      "mem_peak_rss_mb": 951.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 10,
      "train_kl": 0.0590767437494655,
      "val_kl": 0.06757702769829788,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.78580403327942,
      "ms_per_step": 65.52563094567333,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06578240481028023,
      "best_epoch": 8,
      "mem_rss_mb": 968.5,
      "mem_peak_rss_mb": 968.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 11,
      "train_kl": 0.058421541107998076,
      "val_kl": 0.06465152916231184,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.718493938446045,
      "ms_per_step": 65.34020368717918,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06465152916231184,
      "best_epoch": 11,
      "mem_rss_mb": 987.6,
      "mem_peak_rss_mb": 987.6,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 12,
      "train_kl": 0.05856993582007314,
      "val_kl": 0.06444980241020641,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.73907709121704,
      "ms_per_step": 65.39690658737477,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06444980241020641,
      "best_epoch": 12,
      "mem_rss_mb": 1003.3,
      "mem_peak_rss_mb": 1003.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 13,
      "train_kl": 0.05802831781345622,
      "val_kl": 0.06329625956601606,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.71450114250183,
      "ms_per_step": 65.32920424931633,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1015.3,
      "mem_peak_rss_mb": 1015.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 14,
      "train_kl": 0.05754849090966968,
      "val_kl": 0.06674600699156794,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.814013957977295,
      "ms_per_step": 65.60334423685205,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1031.4,
      "mem_peak_rss_mb": 1031.4,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 15,
      "train_kl": 0.057383875903922334,
      "val_kl": 0.06553940960287688,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.78546380996704,
      "ms_per_step": 65.52469369136927,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1043.3,
      "mem_peak_rss_mb": 1043.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 16,
      "train_kl": 0.0569485584812716,
      "val_kl": 0.06386579876579906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.850159883499146,
      "ms_per_step": 65.70291978925384,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1059.6,
      "mem_peak_rss_mb": 1059.6,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 17,
      "train_kl": 0.056706864314959395,
      "val_kl": 0.06697773846974905,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.82914710044861,
      "ms_per_step": 65.64503333456916,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1074.5,
      "mem_peak_rss_mb": 1074.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 18,
      "train_kl": 0.05711694460967684,
      "val_kl": 0.06469363892546594,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.861716985702515,
      "ms_per_step": 65.73475753637057,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1085.8,
      "mem_peak_rss_mb": 1085.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 19,
      "train_kl": 0.05641548336578466,
      "val_kl": 0.06356180153584552,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.910791873931885,
      "ms_per_step": 65.86995006592805,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1097.8,
      "mem_peak_rss_mb": 1097.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 20,
      "train_kl": 0.055950443976181596,
      "val_kl": 0.06388881948419207,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.93131995201111,
      "ms_per_step": 65.92650124520966,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06329625956601606,
      "best_epoch": 13,
      "mem_rss_mb": 1109.9,
      "mem_peak_rss_mb": 1109.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 21,
      "train_kl": 0.05622018286676118,
      "val_kl": 0.06270567657724248,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.899205207824707,
      "ms_per_step": 63.08320993891104,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1121.4,
      "mem_peak_rss_mb": 1121.4,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 22,
      "train_kl": 0.05566427470813441,
      "val_kl": 0.06457992147462965,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.849666118621826,
      "ms_per_step": 60.19191768215379,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1133.4,
      "mem_peak_rss_mb": 1133.4,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 23,
      "train_kl": 0.05546772655499868,
      "val_kl": 0.06650253451482767,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.851025104522705,
      "ms_per_step": 60.19566144496613,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1145.3,
      "mem_peak_rss_mb": 1145.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 24,
      "train_kl": 0.05525510747899037,
      "val_kl": 0.06454615693798238,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.915739059448242,
      "ms_per_step": 60.37393680288772,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1158.9,
      "mem_peak_rss_mb": 1158.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 25,
      "train_kl": 0.054952663012854654,
      "val_kl": 0.06341192088458474,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.892495155334473,
      "ms_per_step": 60.30990400918588,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1170.5,
      "mem_peak_rss_mb": 1170.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 26,
      "train_kl": 0.05489514617264763,
      "val_kl": 0.06392015877807249,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.99318790435791,
      "ms_per_step": 60.58729450236339,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1182.3,
      "mem_peak_rss_mb": 1182.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 27,
      "train_kl": 0.054453967985781754,
      "val_kl": 0.06690849739259103,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.082624912261963,
      "ms_per_step": 60.83367744424783,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1193.9,
      "mem_peak_rss_mb": 1193.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 28,
      "train_kl": 0.05448644131052593,
      "val_kl": 0.06369181053876156,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.128638982772827,
      "ms_per_step": 60.96043796907115,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06270567657724248,
      "best_epoch": 21,
      "mem_rss_mb": 1205.2,
      "mem_peak_rss_mb": 1205.2,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 29,
      "train_kl": 0.05416264508135062,
      "val_kl": 0.06225232148818739,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.1391339302063,
      "ms_per_step": 60.98934966998981,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1217.0,
      "mem_peak_rss_mb": 1217.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 30,
      "train_kl": 0.05354288962384886,
      "val_kl": 0.06275359338143802,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.256542921066284,
      "ms_per_step": 61.31279041616056,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1230.0,
      "mem_peak_rss_mb": 1230.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 31,
      "train_kl": 0.053187249233489525,
      "val_kl": 0.06467190494710225,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.252519845962524,
      "ms_per_step": 61.30170756463505,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1241.2,
      "mem_peak_rss_mb": 1241.2,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 32,
      "train_kl": 0.053028191509079343,
      "val_kl": 0.06646254502034259,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.317940950393677,
      "ms_per_step": 61.48193099282005,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1252.9,
      "mem_peak_rss_mb": 1252.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 33,
      "train_kl": 0.05278000630664103,
      "val_kl": 0.06381126991571616,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.3089280128479,
      "ms_per_step": 61.457101963768324,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1264.9,
      "mem_peak_rss_mb": 1264.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 34,
      "train_kl": 0.05234392536367923,
      "val_kl": 0.06493945640379568,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.39209485054016,
      "ms_per_step": 61.68621170947703,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1276.5,
      "mem_peak_rss_mb": 1276.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 35,
      "train_kl": 0.05220506450074106,
      "val_kl": 0.0631143861666907,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.43967318534851,
      "ms_per_step": 61.817281502337494,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1291.8,
      "mem_peak_rss_mb": 1291.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 36,
      "train_kl": 0.05179505750085368,
      "val_kl": 0.06498702861751314,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.484352827072144,
      "ms_per_step": 61.940365914799294,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1303.8,
      "mem_peak_rss_mb": 1303.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 37,
      "train_kl": 0.05111623320410403,
      "val_kl": 0.06558852959255437,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.435800075531006,
      "ms_per_step": 61.80661177832233,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1315.6,
      "mem_peak_rss_mb": 1315.6,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 38,
      "train_kl": 0.05088976733694392,
      "val_kl": 0.06288221826005919,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.477362871170044,
      "ms_per_step": 61.921109837934004,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1332.7,
      "mem_peak_rss_mb": 1332.7,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 39,
      "train_kl": 0.05056613121315139,
      "val_kl": 0.06314216582076428,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.50301694869995,
      "ms_per_step": 61.991782227823556,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1354.0,
      "mem_peak_rss_mb": 1354.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 40,
      "train_kl": 0.050134181894218297,
      "val_kl": 0.06571331809294548,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.553114891052246,
      "ms_per_step": 62.1297930882982,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1365.8,
      "mem_peak_rss_mb": 1365.8,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 41,
      "train_kl": 0.04992161011810802,
      "val_kl": 0.06349498728610958,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.514870166778564,
      "ms_per_step": 62.02443572115307,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1377.9,
      "mem_peak_rss_mb": 1377.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 42,
      "train_kl": 0.04925358149713065,
      "val_kl": 0.06462728494603828,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.569053888320923,
      "ms_per_step": 62.17370217168298,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1389.4,
      "mem_peak_rss_mb": 1389.4,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 43,
      "train_kl": 0.04892216410395528,
      "val_kl": 0.06405797004699706,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.584434986114502,
      "ms_per_step": 62.21607434191323,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1400.6,
      "mem_peak_rss_mb": 1400.6,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 44,
      "train_kl": 0.04854589203993479,
      "val_kl": 0.0663482702030516,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.613556146621704,
      "ms_per_step": 62.2962979245777,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1412.5,
      "mem_peak_rss_mb": 1412.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 45,
      "train_kl": 0.04854400733039399,
      "val_kl": 0.0682176526579612,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.626757860183716,
      "ms_per_step": 62.332666281497836,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1424.3,
      "mem_peak_rss_mb": 1424.3,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 46,
      "train_kl": 0.04793893379613388,
      "val_kl": 0.06494491006672562,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.643720865249634,
      "ms_per_step": 62.37939632300174,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1436.0,
      "mem_peak_rss_mb": 1436.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 47,
      "train_kl": 0.04782730466160236,
      "val_kl": 0.06617355692422643,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.634658813476562,
      "ms_per_step": 62.35443199304838,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1451.5,
      "mem_peak_rss_mb": 1451.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 48,
      "train_kl": 0.047332462816198996,
      "val_kl": 0.06567934647067436,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.621989965438843,
      "ms_per_step": 62.31953158523097,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1463.5,
      "mem_peak_rss_mb": 1463.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 49,
      "train_kl": 0.04673727943508093,
      "val_kl": 0.06563638315460113,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.65610408782959,
      "ms_per_step": 62.41350988382807,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1480.5,
      "mem_peak_rss_mb": 1480.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 50,
      "train_kl": 0.046076967152600116,
      "val_kl": 0.06606543777212276,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.649476051330566,
      "ms_per_step": 62.395250830111756,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1501.2,
      "mem_peak_rss_mb": 1501.2,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 51,
      "train_kl": 0.045675153667030254,
      "val_kl": 0.06918796210850833,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.62950086593628,
      "ms_per_step": 62.340222771174325,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1522.0,
      "mem_peak_rss_mb": 1522.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 52,
      "train_kl": 0.045525420806049974,
      "val_kl": 0.06518785190006036,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.66788101196289,
      "ms_per_step": 62.445953200999696,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1533.9,
      "mem_peak_rss_mb": 1533.9,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 53,
      "train_kl": 0.04519474493036914,
      "val_kl": 0.06789057161152542,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.657691955566406,
      "ms_per_step": 62.41788417511407,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1545.5,
      "mem_peak_rss_mb": 1545.5,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 54,
      "train_kl": 0.04465020371513754,
      "val_kl": 0.06752142531634098,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.68118190765381,
      "ms_per_step": 62.48259478692509,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06225232148818739,
      "best_epoch": 29,
      "mem_rss_mb": 1562.0,
      "mem_peak_rss_mb": 1562.0,
      "mem_mps_allocated_mb": 112.4,
      "mem_mps_driver_mb": 1195.3
    }
  ],
  "duration_seconds": 1272.0129339694977,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1562 MB; peak mps_driver_allocated 1195 MB"
  },
  "model": {
    "name": "itransformer[teacher_history](enc_in=9)",
    "params_total": 3048705,
    "params_trainable": 2710257,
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
  "run_id": "mh_itransformer_9f_teacher_s42",
  "arch": "itransformer",
  "mode": "teacher_history",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.06225 at epoch 29 (54/150 epochs run, cap_binding=False); test(chr9) KL 0.06504, Sp 0.9027. reload_delta=0.00e+00

