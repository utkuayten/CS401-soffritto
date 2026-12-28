# Run mh_itransformer_10f_teacher_s43

- **created_at:** 2026-12-24T02:23:12+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 43 --device mps --run_id mh_itransformer_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.13822 | 0.07793 | nan | 25.0 | 68.9 |
| 2 | 0.07014 | 0.07652 | nan | 24.2 | 66.7 |
| 3 | 0.06659 | 0.07132 | nan | 24.2 | 66.7 |
| 4 | 0.06348 | 0.06788 | nan | 24.2 | 66.8 |
| 5 | 0.06209 | 0.06782 | nan | 24.3 | 67.0 |
| 6 | 0.06115 | 0.06718 | nan | 24.4 | 67.1 |
| 7 | 0.06025 | 0.06530 | nan | 24.4 | 67.2 |
| 8 | 0.05978 | 0.06382 | nan | 24.6 | 67.6 |
| 9 | 0.05908 | 0.06385 | nan | 24.8 | 68.2 |
| 10 | 0.05870 | 0.06672 | nan | 25.0 | 68.9 |
| 11 | 0.05897 | 0.06865 | nan | 25.0 | 69.0 |
| 12 | 0.05790 | 0.06460 | nan | 25.1 | 69.1 |
| 13 | 0.05818 | 0.06515 | nan | 25.1 | 69.2 |
| 14 | 0.05828 | 0.06506 | nan | 25.1 | 69.3 |
| 15 | 0.05759 | 0.06514 | nan | 25.1 | 69.2 |
| 16 | 0.05772 | 0.07063 | nan | 25.2 | 69.4 |
| 17 | 0.05761 | 0.06414 | nan | 25.2 | 69.4 |
| 18 | 0.05734 | 0.06694 | nan | 25.3 | 69.6 |
| 19 | 0.05736 | 0.06729 | nan | 25.2 | 69.6 |
| 20 | 0.05725 | 0.06322 | nan | 25.3 | 69.6 |
| 21 | 0.05675 | 0.06493 | nan | 25.3 | 69.6 |
| 22 | 0.05663 | 0.06566 | nan | 25.3 | 69.7 |
| 23 | 0.05696 | 0.06533 | nan | 25.4 | 69.8 |
| 24 | 0.05666 | 0.06298 | nan | 25.3 | 69.8 |
| 25 | 0.05659 | 0.06352 | nan | 25.3 | 69.7 |
| 26 | 0.05634 | 0.06494 | nan | 25.3 | 69.7 |
| 27 | 0.05615 | 0.06481 | nan | 25.4 | 70.0 |
| 28 | 0.05626 | 0.06369 | nan | 25.4 | 69.9 |
| 29 | 0.05579 | 0.06708 | nan | 25.4 | 69.9 |
| 30 | 0.05570 | 0.06375 | nan | 25.4 | 69.9 |
| 31 | 0.05587 | 0.06391 | nan | 25.4 | 70.0 |
| 32 | 0.05558 | 0.06198 | nan | 25.4 | 70.0 |
| 33 | 0.05543 | 0.06185 | nan | 25.5 | 70.2 |
| 34 | 0.05509 | 0.06128 | nan | 25.6 | 70.6 |
| 35 | 0.05540 | 0.06532 | nan | 25.8 | 70.9 |
| 36 | 0.05508 | 0.06047 | nan | 24.0 | 66.1 |
| 37 | 0.05494 | 0.06406 | nan | 23.0 | 63.5 |
| 38 | 0.05458 | 0.06245 | nan | 23.0 | 63.5 |
| 39 | 0.05472 | 0.06242 | nan | 23.1 | 63.6 |
| 40 | 0.05461 | 0.06224 | nan | 23.1 | 63.8 |
| 41 | 0.05480 | 0.06119 | nan | 23.2 | 63.8 |
| 42 | 0.05444 | 0.06076 | nan | 23.2 | 64.0 |
| 43 | 0.05421 | 0.06012 | nan | 23.3 | 64.1 |
| 44 | 0.05353 | 0.06202 | nan | 23.3 | 64.1 |
| 45 | 0.05350 | 0.05989 | nan | 23.3 | 64.2 |
| 46 | 0.05350 | 0.06217 | nan | 23.4 | 64.4 |
| 47 | 0.05370 | 0.06303 | nan | 23.4 | 64.4 |
| 48 | 0.05359 | 0.06022 | nan | 23.4 | 64.5 |
| 49 | 0.05322 | 0.06133 | nan | 23.4 | 64.5 |
| 50 | 0.05338 | 0.06111 | nan | 23.5 | 64.8 |
| 51 | 0.05345 | 0.06034 | nan | 23.5 | 64.8 |
| 52 | 0.05332 | 0.06375 | nan | 23.6 | 65.0 |
| 53 | 0.05333 | 0.06149 | nan | 23.6 | 65.1 |
| 54 | 0.05297 | 0.06084 | nan | 23.7 | 65.2 |
| 55 | 0.05309 | 0.06042 | nan | 23.7 | 65.2 |
| 56 | 0.05306 | 0.06220 | nan | 23.8 | 65.5 |
| 57 | 0.05281 | 0.05939 | nan | 23.8 | 65.4 |
| 58 | 0.05265 | 0.06113 | nan | 23.9 | 66.0 |
| 59 | 0.05286 | 0.06074 | nan | 24.0 | 66.0 |
| 60 | 0.05289 | 0.06175 | nan | 24.0 | 66.2 |
| 61 | 0.05303 | 0.06230 | nan | 24.0 | 66.2 |
| 62 | 0.05266 | 0.06045 | nan | 24.1 | 66.4 |
| 63 | 0.05265 | 0.06114 | nan | 24.0 | 66.2 |
| 64 | 0.05280 | 0.06094 | nan | 24.0 | 66.1 |
| 65 | 0.05258 | 0.06237 | nan | 24.1 | 66.3 |
| 66 | 0.05259 | 0.06162 | nan | 24.1 | 66.4 |
| 67 | 0.05218 | 0.06114 | nan | 23.2 | 63.9 |
| 68 | 0.05225 | 0.06062 | nan | 23.1 | 63.7 |
| 69 | 0.05248 | 0.06177 | nan | 23.2 | 63.9 |
| 70 | 0.05203 | 0.06056 | nan | 23.3 | 64.1 |
| 71 | 0.05218 | 0.06059 | nan | 23.2 | 64.0 |
| 72 | 0.05201 | 0.06068 | nan | 23.2 | 64.0 |
| 73 | 0.05187 | 0.06297 | nan | 23.3 | 64.1 |
| 74 | 0.05223 | 0.06142 | nan | 23.3 | 64.2 |
| 75 | 0.05204 | 0.06568 | nan | 23.3 | 64.3 |
| 76 | 0.05242 | 0.06197 | nan | 23.3 | 64.3 |
| 77 | 0.05199 | 0.06242 | nan | 23.4 | 64.5 |
| 78 | 0.05199 | 0.06149 | nan | 23.4 | 64.6 |
| 79 | 0.05188 | 0.06007 | nan | 23.5 | 64.7 |
| 80 | 0.05200 | 0.06047 | nan | 23.5 | 64.8 |
| 81 | 0.05174 | 0.06159 | nan | 23.6 | 64.9 |
| 82 | 0.05210 | 0.06365 | nan | 23.6 | 64.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.05938647398415649,
    "best_epoch": 57,
    "epochs_run": 82,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05938638883942586,
      "MAE": 0.012727476663892349,
      "MSE": 0.00039705129598928505,
      "RMSE": 0.019926146039545255,
      "SpearmanR": 0.9219092604160868,
      "Wasserstein": 0.5502623902927257,
      "KSstat": 0.2946563444108761,
      "KL_batchmean_rows": 0.05938647398415649
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06386624072584224,
      "MAE": 0.012884859024539988,
      "MSE": 0.0004175197804340417,
      "RMSE": 0.020433300771878285,
      "SpearmanR": 0.9022383599755048,
      "Wasserstein": 0.5681167334215804,
      "KSstat": 0.28924953959484345,
      "KL_batchmean_rows": 0.06386632528533373
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.13821978315957323,
      "val_kl": 0.07793055257768429,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.000245094299316,
      "ms_per_step": 68.87119860688517,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07793055257768429,
      "best_epoch": 1,
      "mem_rss_mb": 754.4,
      "mem_peak_rss_mb": 754.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07014173381133185,
      "val_kl": 0.07651895756447784,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.216470956802368,
      "ms_per_step": 66.71204120331231,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07651895756447784,
      "best_epoch": 2,
      "mem_rss_mb": 806.4,
      "mem_peak_rss_mb": 806.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 3,
      "train_kl": 0.06659440585404389,
      "val_kl": 0.07131905354041708,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.21912431716919,
      "ms_per_step": 66.71935073600328,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07131905354041708,
      "best_epoch": 3,
      "mem_rss_mb": 838.3,
      "mem_peak_rss_mb": 838.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 4,
      "train_kl": 0.06348122844149258,
      "val_kl": 0.06788229063558435,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.247973918914795,
      "ms_per_step": 66.79882622290577,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06788229063558435,
      "best_epoch": 4,
      "mem_rss_mb": 863.8,
      "mem_peak_rss_mb": 863.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 5,
      "train_kl": 0.06208786178513664,
      "val_kl": 0.06781843364058665,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.320405960083008,
      "ms_per_step": 66.99836352639947,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06781843364058665,
      "best_epoch": 5,
      "mem_rss_mb": 884.5,
      "mem_peak_rss_mb": 884.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 6,
      "train_kl": 0.06115389527039751,
      "val_kl": 0.06717581360001579,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.355751991271973,
      "ms_per_step": 67.09573551314593,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06717581360001579,
      "best_epoch": 6,
      "mem_rss_mb": 900.4,
      "mem_peak_rss_mb": 900.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 7,
      "train_kl": 0.06025445139030451,
      "val_kl": 0.06530171463496735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.398030757904053,
      "ms_per_step": 67.21220594463927,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06530171463496735,
      "best_epoch": 7,
      "mem_rss_mb": 917.7,
      "mem_peak_rss_mb": 917.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 8,
      "train_kl": 0.05977655202150345,
      "val_kl": 0.06381766371136345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.555377960205078,
      "ms_per_step": 67.64566931185972,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 938.8,
      "mem_peak_rss_mb": 938.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 9,
      "train_kl": 0.05907636133764073,
      "val_kl": 0.06385318952024523,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.766547918319702,
      "ms_per_step": 68.22740473366309,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 951.1,
      "mem_peak_rss_mb": 951.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 10,
      "train_kl": 0.05869635886233043,
      "val_kl": 0.0667195419530494,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.997915983200073,
      "ms_per_step": 68.86478232286521,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 971.2,
      "mem_peak_rss_mb": 971.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 11,
      "train_kl": 0.05896553625006321,
      "val_kl": 0.06864545583004678,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.030895948410034,
      "ms_per_step": 68.95563622151525,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 983.1,
      "mem_peak_rss_mb": 983.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 12,
      "train_kl": 0.05789717797898064,
      "val_kl": 0.06460238223349579,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.065670013427734,
      "ms_per_step": 69.05143254387805,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 997.2,
      "mem_peak_rss_mb": 997.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 13,
      "train_kl": 0.05818399474968923,
      "val_kl": 0.06514904391009282,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.106244802474976,
      "ms_per_step": 69.16320882224511,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1014.9,
      "mem_peak_rss_mb": 1014.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 14,
      "train_kl": 0.05827729474783929,
      "val_kl": 0.06506107379302517,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.138039112091064,
      "ms_per_step": 69.2507964520415,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1032.1,
      "mem_peak_rss_mb": 1032.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 15,
      "train_kl": 0.05759244087888518,
      "val_kl": 0.06513738329677063,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.116415977478027,
      "ms_per_step": 69.19122858809374,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1044.0,
      "mem_peak_rss_mb": 1044.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 16,
      "train_kl": 0.05772400487306689,
      "val_kl": 0.07062965303749476,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.176866054534912,
      "ms_per_step": 69.35775772599149,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1063.8,
      "mem_peak_rss_mb": 1063.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 17,
      "train_kl": 0.057614381802229844,
      "val_kl": 0.06414186846453618,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.179381132125854,
      "ms_per_step": 69.3646863143963,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1086.1,
      "mem_peak_rss_mb": 1086.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 18,
      "train_kl": 0.05733898019330889,
      "val_kl": 0.06694054142586053,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.257663011550903,
      "ms_per_step": 69.58033887479587,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1099.6,
      "mem_peak_rss_mb": 1099.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 19,
      "train_kl": 0.057362337896892844,
      "val_kl": 0.06729101760149722,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.248578786849976,
      "ms_per_step": 69.55531346239663,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06381766371136345,
      "best_epoch": 8,
      "mem_rss_mb": 1111.0,
      "mem_peak_rss_mb": 1111.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 20,
      "train_kl": 0.057250855362283956,
      "val_kl": 0.06321500694643695,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.27434992790222,
      "ms_per_step": 69.62630834132844,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06321500694643695,
      "best_epoch": 20,
      "mem_rss_mb": 1122.7,
      "mem_peak_rss_mb": 1122.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 21,
      "train_kl": 0.056745260215002646,
      "val_kl": 0.06492767045865246,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.274205207824707,
      "ms_per_step": 69.62590966342894,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06321500694643695,
      "best_epoch": 20,
      "mem_rss_mb": 1134.5,
      "mem_peak_rss_mb": 1134.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 22,
      "train_kl": 0.056630763099541674,
      "val_kl": 0.06566068369816437,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.310812950134277,
      "ms_per_step": 69.72675743838644,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06321500694643695,
      "best_epoch": 20,
      "mem_rss_mb": 1146.1,
      "mem_peak_rss_mb": 1146.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 23,
      "train_kl": 0.05696052023448235,
      "val_kl": 0.0653332363082563,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.351789951324463,
      "ms_per_step": 69.83964173918585,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06321500694643695,
      "best_epoch": 20,
      "mem_rss_mb": 1158.1,
      "mem_peak_rss_mb": 1158.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 24,
      "train_kl": 0.05666202177439839,
      "val_kl": 0.06297540779920503,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.347249269485474,
      "ms_per_step": 69.82713297378919,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1169.8,
      "mem_peak_rss_mb": 1169.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 25,
      "train_kl": 0.05658835766852394,
      "val_kl": 0.06351806447585184,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.315505981445312,
      "ms_per_step": 69.73968589929838,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1181.2,
      "mem_peak_rss_mb": 1181.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 26,
      "train_kl": 0.056341651970772046,
      "val_kl": 0.06493749921055358,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.28766107559204,
      "ms_per_step": 69.66297816967504,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1193.1,
      "mem_peak_rss_mb": 1193.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 27,
      "train_kl": 0.056154763023304875,
      "val_kl": 0.06481372755459788,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.396520853042603,
      "ms_per_step": 69.96286736375373,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1204.6,
      "mem_peak_rss_mb": 1204.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 28,
      "train_kl": 0.05626142330816626,
      "val_kl": 0.06369325142252481,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.361406087875366,
      "ms_per_step": 69.86613247348586,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1216.0,
      "mem_peak_rss_mb": 1216.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 29,
      "train_kl": 0.055786497429136404,
      "val_kl": 0.06707504494312666,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.382678031921387,
      "ms_per_step": 69.92473287030685,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1227.8,
      "mem_peak_rss_mb": 1227.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 30,
      "train_kl": 0.05569771413509182,
      "val_kl": 0.06375491943244127,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.378031969070435,
      "ms_per_step": 69.91193379909211,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1239.6,
      "mem_peak_rss_mb": 1239.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 31,
      "train_kl": 0.055869595714672864,
      "val_kl": 0.06391008267589926,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.404477834701538,
      "ms_per_step": 69.98478742342022,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06297540779920503,
      "best_epoch": 24,
      "mem_rss_mb": 1251.3,
      "mem_peak_rss_mb": 1251.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 32,
      "train_kl": 0.055579947651499886,
      "val_kl": 0.061979604343633275,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.4219868183136,
      "ms_per_step": 70.03302153805399,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.061979604343633275,
      "best_epoch": 32,
      "mem_rss_mb": 1262.7,
      "mem_peak_rss_mb": 1262.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 33,
      "train_kl": 0.05543406700751342,
      "val_kl": 0.06184555511820352,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.470119953155518,
      "ms_per_step": 70.16561970566258,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06184555511820352,
      "best_epoch": 33,
      "mem_rss_mb": 1274.6,
      "mem_peak_rss_mb": 1274.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 34,
      "train_kl": 0.05508612023445857,
      "val_kl": 0.061276519838776834,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.618956804275513,
      "ms_per_step": 70.57563857927138,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.061276519838776834,
      "best_epoch": 34,
      "mem_rss_mb": 1291.6,
      "mem_peak_rss_mb": 1291.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 35,
      "train_kl": 0.055400335335123965,
      "val_kl": 0.06531836892903031,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.753055095672607,
      "ms_per_step": 70.94505535997963,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.061276519838776834,
      "best_epoch": 34,
      "mem_rss_mb": 1303.7,
      "mem_peak_rss_mb": 1303.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 36,
      "train_kl": 0.05507772818166691,
      "val_kl": 0.06046893783926604,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.990787744522095,
      "ms_per_step": 66.09032436507464,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1317.9,
      "mem_peak_rss_mb": 1317.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 37,
      "train_kl": 0.05494477600885488,
      "val_kl": 0.06406147213500792,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.045578956604004,
      "ms_per_step": 63.4864434066226,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1329.2,
      "mem_peak_rss_mb": 1329.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 38,
      "train_kl": 0.05458016369296828,
      "val_kl": 0.062447461620918576,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.045372009277344,
      "ms_per_step": 63.485873303794335,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1341.7,
      "mem_peak_rss_mb": 1341.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 39,
      "train_kl": 0.05472214724201473,
      "val_kl": 0.06241650739825384,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.089715003967285,
      "ms_per_step": 63.60803031395946,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1356.3,
      "mem_peak_rss_mb": 1356.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 40,
      "train_kl": 0.0546128675136356,
      "val_kl": 0.062244440061448206,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.14295983314514,
      "ms_per_step": 63.7547102841464,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1370.2,
      "mem_peak_rss_mb": 1370.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 41,
      "train_kl": 0.05480015853589231,
      "val_kl": 0.06119187497660473,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.170148134231567,
      "ms_per_step": 63.82960918521093,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1382.1,
      "mem_peak_rss_mb": 1382.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 42,
      "train_kl": 0.054439887537854434,
      "val_kl": 0.06075983522881914,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.243544101715088,
      "ms_per_step": 64.03180193309942,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06046893783926604,
      "best_epoch": 36,
      "mem_rss_mb": 1393.6,
      "mem_peak_rss_mb": 1393.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 43,
      "train_kl": 0.05420831927501137,
      "val_kl": 0.0601217885031801,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.275372982025146,
      "ms_per_step": 64.11948479896735,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0601217885031801,
      "best_epoch": 43,
      "mem_rss_mb": 1405.5,
      "mem_peak_rss_mb": 1405.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 44,
      "train_kl": 0.05352954762492627,
      "val_kl": 0.06202105813156082,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.25850486755371,
      "ms_per_step": 64.07301616405981,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0601217885031801,
      "best_epoch": 43,
      "mem_rss_mb": 1421.2,
      "mem_peak_rss_mb": 1421.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 45,
      "train_kl": 0.05349729956222631,
      "val_kl": 0.05988635743132531,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.31884217262268,
      "ms_per_step": 64.2392346353242,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1433.3,
      "mem_peak_rss_mb": 1433.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 46,
      "train_kl": 0.05350292405272647,
      "val_kl": 0.06216658667135094,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.362473011016846,
      "ms_per_step": 64.35942978241555,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1444.7,
      "mem_peak_rss_mb": 1444.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 47,
      "train_kl": 0.05370401801443954,
      "val_kl": 0.0630343960131043,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.393094778060913,
      "ms_per_step": 64.44378726738543,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1456.3,
      "mem_peak_rss_mb": 1456.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 48,
      "train_kl": 0.05359257512389792,
      "val_kl": 0.060218283489031375,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.421994924545288,
      "ms_per_step": 64.52340199599253,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1468.3,
      "mem_peak_rss_mb": 1468.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 49,
      "train_kl": 0.053219131006764314,
      "val_kl": 0.06132949399804061,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.42671799659729,
      "ms_per_step": 64.53641321376664,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1483.1,
      "mem_peak_rss_mb": 1483.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 50,
      "train_kl": 0.05337866980674838,
      "val_kl": 0.061108930881650064,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.511868000030518,
      "ms_per_step": 64.77098622597939,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1502.5,
      "mem_peak_rss_mb": 1502.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 51,
      "train_kl": 0.05344655279573002,
      "val_kl": 0.06034174815405532,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.52729296684265,
      "ms_per_step": 64.81347924750041,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1514.1,
      "mem_peak_rss_mb": 1514.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 52,
      "train_kl": 0.05331853510344981,
      "val_kl": 0.063748243856286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.611924171447754,
      "ms_per_step": 65.04662306183954,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1525.8,
      "mem_peak_rss_mb": 1525.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 53,
      "train_kl": 0.05333202795097322,
      "val_kl": 0.06148905538000009,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.63939905166626,
      "ms_per_step": 65.12231143709714,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1543.0,
      "mem_peak_rss_mb": 1543.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 54,
      "train_kl": 0.05297169252491194,
      "val_kl": 0.06083639150659843,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.68528914451599,
      "ms_per_step": 65.2487304256639,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1554.5,
      "mem_peak_rss_mb": 1554.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 55,
      "train_kl": 0.05308622599017521,
      "val_kl": 0.06041602396892997,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.674243927001953,
      "ms_per_step": 65.21830282920648,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1566.5,
      "mem_peak_rss_mb": 1566.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 56,
      "train_kl": 0.05305979061184179,
      "val_kl": 0.062197638134221654,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.764606952667236,
      "ms_per_step": 65.46723678420726,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05988635743132531,
      "best_epoch": 45,
      "mem_rss_mb": 1587.3,
      "mem_peak_rss_mb": 1587.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 57,
      "train_kl": 0.05281098805798972,
      "val_kl": 0.05938647398415649,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.751384735107422,
      "ms_per_step": 65.43081194244469,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1600.2,
      "mem_peak_rss_mb": 1600.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 58,
      "train_kl": 0.05264985503900806,
      "val_kl": 0.0611343818848947,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.944939851760864,
      "ms_per_step": 65.96402163019522,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1619.4,
      "mem_peak_rss_mb": 1619.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 59,
      "train_kl": 0.05285819328438809,
      "val_kl": 0.060736498227652466,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.967754125595093,
      "ms_per_step": 66.02687086940797,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1630.2,
      "mem_peak_rss_mb": 1630.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 60,
      "train_kl": 0.05289095927532711,
      "val_kl": 0.06175247506432663,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.033456802368164,
      "ms_per_step": 66.20786997897567,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1642.1,
      "mem_peak_rss_mb": 1642.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 61,
      "train_kl": 0.05303313035117693,
      "val_kl": 0.06229643360725703,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.01964282989502,
      "ms_per_step": 66.16981495838849,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1653.2,
      "mem_peak_rss_mb": 1653.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 62,
      "train_kl": 0.05265909437469871,
      "val_kl": 0.060453260341079576,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.085627794265747,
      "ms_per_step": 66.35159171974036,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1665.0,
      "mem_peak_rss_mb": 1665.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 63,
      "train_kl": 0.05265487198905183,
      "val_kl": 0.061141736629866404,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.01904582977295,
      "ms_per_step": 66.16817032995303,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1676.9,
      "mem_peak_rss_mb": 1676.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 64,
      "train_kl": 0.05280303596916606,
      "val_kl": 0.06094252695850015,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.98573899269104,
      "ms_per_step": 66.07641595782655,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1688.7,
      "mem_peak_rss_mb": 1688.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 65,
      "train_kl": 0.05257603617451736,
      "val_kl": 0.06236633606187526,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.081178903579712,
      "ms_per_step": 66.33933582253364,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1700.0,
      "mem_peak_rss_mb": 1700.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 66,
      "train_kl": 0.052591193067140815,
      "val_kl": 0.06161541146454134,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.10265803337097,
      "ms_per_step": 66.39850697898339,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1711.6,
      "mem_peak_rss_mb": 1711.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 67,
      "train_kl": 0.05218338679019413,
      "val_kl": 0.06114094480647061,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.19378900527954,
      "ms_per_step": 63.89473555173427,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1723.9,
      "mem_peak_rss_mb": 1723.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 68,
      "train_kl": 0.05225388938689363,
      "val_kl": 0.06062485825979458,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.107014894485474,
      "ms_per_step": 63.65568841456054,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1735.5,
      "mem_peak_rss_mb": 1735.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 69,
      "train_kl": 0.05248416850430578,
      "val_kl": 0.061765620499579205,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.20429015159607,
      "ms_per_step": 63.92366432946576,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1746.7,
      "mem_peak_rss_mb": 1746.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 70,
      "train_kl": 0.05202504522462193,
      "val_kl": 0.06055827861105927,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.273070096969604,
      "ms_per_step": 64.11314076300167,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1758.7,
      "mem_peak_rss_mb": 1758.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 71,
      "train_kl": 0.05218285865075989,
      "val_kl": 0.06059086229145707,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.2357919216156,
      "ms_per_step": 64.01044606505675,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1770.3,
      "mem_peak_rss_mb": 1770.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 72,
      "train_kl": 0.05200623431481606,
      "val_kl": 0.060679553354614814,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.247655868530273,
      "ms_per_step": 64.04312911440847,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1782.2,
      "mem_peak_rss_mb": 1782.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 73,
      "train_kl": 0.05187265996721165,
      "val_kl": 0.06296891143314788,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.27342700958252,
      "ms_per_step": 64.11412399334027,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1793.5,
      "mem_peak_rss_mb": 1793.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 74,
      "train_kl": 0.05222834578969262,
      "val_kl": 0.06142160842065725,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.301739931106567,
      "ms_per_step": 64.19212102233215,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1805.2,
      "mem_peak_rss_mb": 1805.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 75,
      "train_kl": 0.05203656428403763,
      "val_kl": 0.06568112704689048,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.329899072647095,
      "ms_per_step": 64.26969441500577,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1817.2,
      "mem_peak_rss_mb": 1817.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 76,
      "train_kl": 0.05242113082492647,
      "val_kl": 0.061967883009204694,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.339581966400146,
      "ms_per_step": 64.29636905344393,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1829.0,
      "mem_peak_rss_mb": 1829.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 77,
      "train_kl": 0.05199212995524577,
      "val_kl": 0.06242271953479041,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.415263891220093,
      "ms_per_step": 64.50485920446306,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1840.3,
      "mem_peak_rss_mb": 1840.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 78,
      "train_kl": 0.051993378820333926,
      "val_kl": 0.06149023551595175,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.439758777618408,
      "ms_per_step": 64.57233823035374,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1852.2,
      "mem_peak_rss_mb": 1852.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 79,
      "train_kl": 0.051884650075731197,
      "val_kl": 0.060067078930373635,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.490821838378906,
      "ms_per_step": 64.71300781922564,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1864.0,
      "mem_peak_rss_mb": 1864.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 80,
      "train_kl": 0.05200114478831777,
      "val_kl": 0.060469890793284624,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.50594711303711,
      "ms_per_step": 64.75467524252647,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1875.7,
      "mem_peak_rss_mb": 1875.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 81,
      "train_kl": 0.05173822904913879,
      "val_kl": 0.06158640146975791,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.570799827575684,
      "ms_per_step": 64.93333285833522,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1887.0,
      "mem_peak_rss_mb": 1887.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 82,
      "train_kl": 0.05209823194942527,
      "val_kl": 0.06364852222431103,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.554299116134644,
      "ms_per_step": 64.887876352988,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05938647398415649,
      "best_epoch": 57,
      "mem_rss_mb": 1898.8,
      "mem_peak_rss_mb": 1898.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    }
  ],
  "duration_seconds": 2038.1101460456848,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1899 MB; peak mps_driver_allocated 1195 MB"
  },
  "model": {
    "name": "itransformer[teacher_history](enc_in=10)",
    "params_total": 3048721,
    "params_trainable": 2710273,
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
  "run_id": "mh_itransformer_10f_teacher_s43",
  "arch": "itransformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [teacher_history] 10f (HiC) seed 43: best val(chr6) KL 0.05939 at epoch 57 (82/150 epochs run, cap_binding=False); test(chr9) KL 0.06387, Sp 0.9022. reload_delta=0.00e+00

