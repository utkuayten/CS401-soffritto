# Run mh_autoformer_9f_plain_s42

- **created_at:** 2026-12-23T09:56:23+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_autoformer_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.36388 | 1.24113 | nan | 25.3 | 69.6 |
| 2 | 0.19521 | 1.51515 | nan | 24.7 | 68.1 |
| 3 | 0.15439 | 1.55334 | nan | 24.7 | 68.2 |
| 4 | 0.13877 | 1.32526 | nan | 24.8 | 68.2 |
| 5 | 0.13018 | 1.58468 | nan | 24.9 | 68.5 |
| 6 | 0.12501 | 1.47035 | nan | 25.0 | 68.8 |
| 7 | 0.12262 | 1.22573 | nan | 25.1 | 69.0 |
| 8 | 0.12259 | 1.00385 | nan | 25.2 | 69.3 |
| 9 | 0.12292 | 1.14840 | nan | 25.2 | 69.5 |
| 10 | 0.12436 | 0.95896 | nan | 25.2 | 69.5 |
| 11 | 0.12675 | 1.03232 | nan | 25.2 | 69.5 |
| 12 | 0.12940 | 1.34188 | nan | 25.3 | 69.7 |
| 13 | 0.13352 | 1.17452 | nan | 25.3 | 69.8 |
| 14 | 0.13822 | 1.32466 | nan | 25.4 | 70.0 |
| 15 | 0.15421 | 1.48594 | nan | 25.4 | 70.0 |
| 16 | 0.18180 | 1.31625 | nan | 25.4 | 69.9 |
| 17 | 0.24050 | 1.54008 | nan | 24.1 | 66.4 |
| 18 | 0.35667 | 1.39423 | nan | 24.0 | 66.0 |
| 19 | 0.52431 | 1.46657 | nan | 24.1 | 66.3 |
| 20 | 0.71459 | 2.61645 | nan | 24.2 | 66.5 |
| 21 | 0.94013 | 1.76870 | nan | 24.2 | 66.6 |
| 22 | 1.26302 | 2.09206 | nan | 24.2 | 66.7 |
| 23 | 2.23370 | 5.16408 | nan | 24.3 | 66.8 |
| 24 | 3.28958 | 4.56905 | nan | 24.3 | 66.9 |
| 25 | 5.13946 | 4.75796 | nan | 24.3 | 66.8 |
| 26 | 7.35567 | 12.09961 | nan | 24.3 | 66.9 |
| 27 | 10.98305 | 16.81152 | nan | 24.3 | 67.1 |
| 28 | 15.06446 | 22.88670 | nan | 24.4 | 67.1 |
| 29 | 21.13773 | 30.20300 | nan | 24.5 | 67.4 |
| 30 | 31.46020 | 42.91647 | nan | 24.6 | 67.6 |
| 31 | 48.41346 | 89.74781 | nan | 24.6 | 67.7 |
| 32 | 70.00903 | 94.76603 | nan | 24.6 | 67.7 |
| 33 | 87.62844 | 150.30870 | nan | 24.7 | 67.9 |
| 34 | 140.45645 | 266.62009 | nan | 24.6 | 67.9 |
| 35 | 207.65799 | 395.27987 | nan | 24.7 | 67.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.9589608938672392,
    "best_epoch": 10,
    "epochs_run": 35,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.9589608227472786,
      "MAE": 0.05228915950507512,
      "MSE": 0.005639935679836318,
      "RMSE": 0.07509950519035606,
      "SpearmanR": 0.3785179100545628,
      "Wasserstein": 2.6383477092567236,
      "KSstat": 0.34008685800604227,
      "KL_batchmean_rows": 0.9589608938672392
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 1.183008080536416,
      "MAE": 0.059684656260574676,
      "MSE": 0.006754858427153389,
      "RMSE": 0.08218794575333653,
      "SpearmanR": 0.23345312319438039,
      "Wasserstein": 3.1297372221796236,
      "KSstat": 0.34685773480662985,
      "KL_batchmean_rows": 1.1830081570872943
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.3638823939584832,
      "val_kl": 1.2411287832116071,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.263344764709473,
      "ms_per_step": 69.59599108735392,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 756.0,
      "mem_peak_rss_mb": 756.0,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1198.8
    },
    {
      "epoch": 2,
      "train_kl": 0.19520565017688374,
      "val_kl": 1.5151546806727292,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.712374925613403,
      "ms_per_step": 68.07816783915538,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 850.2,
      "mem_peak_rss_mb": 850.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 3,
      "train_kl": 0.1543850916394189,
      "val_kl": 1.55333703723919,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.742619037628174,
      "ms_per_step": 68.16148495214372,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 881.5,
      "mem_peak_rss_mb": 881.5,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 4,
      "train_kl": 0.13876860876139202,
      "val_kl": 1.325263296513399,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.77156400680542,
      "ms_per_step": 68.24122315924357,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 908.8,
      "mem_peak_rss_mb": 908.8,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 5,
      "train_kl": 0.13017620798970056,
      "val_kl": 1.5846823643341525,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.860862970352173,
      "ms_per_step": 68.48722581364235,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 935.8,
      "mem_peak_rss_mb": 935.8,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 6,
      "train_kl": 0.12500615376907276,
      "val_kl": 1.47034815531843,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.97518277168274,
      "ms_per_step": 68.80215639582022,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2411287832116071,
      "best_epoch": 1,
      "mem_rss_mb": 961.9,
      "mem_peak_rss_mb": 961.9,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 7,
      "train_kl": 0.12262367767079146,
      "val_kl": 1.2257342329918437,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.059173345565796,
      "ms_per_step": 69.0335353872336,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.2257342329918437,
      "best_epoch": 7,
      "mem_rss_mb": 991.6,
      "mem_peak_rss_mb": 991.6,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 8,
      "train_kl": 0.12258690197441532,
      "val_kl": 1.0038525267310012,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.15294098854065,
      "ms_per_step": 69.29184845328002,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.0038525267310012,
      "best_epoch": 8,
      "mem_rss_mb": 1018.3,
      "mem_peak_rss_mb": 1018.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 9,
      "train_kl": 0.12292456848562257,
      "val_kl": 1.1484029646006235,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.212369918823242,
      "ms_per_step": 69.45556451466457,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 1.0038525267310012,
      "best_epoch": 8,
      "mem_rss_mb": 1042.3,
      "mem_peak_rss_mb": 1042.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 10,
      "train_kl": 0.12436211053743836,
      "val_kl": 0.9589608938672392,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.224530935287476,
      "ms_per_step": 69.48906593743106,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1067.0,
      "mem_peak_rss_mb": 1067.0,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 11,
      "train_kl": 0.12674560379390873,
      "val_kl": 1.0323236067849704,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.237802982330322,
      "ms_per_step": 69.52562805049675,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1094.5,
      "mem_peak_rss_mb": 1094.5,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 12,
      "train_kl": 0.1293985877935223,
      "val_kl": 1.3418776077086112,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.28827404975891,
      "ms_per_step": 69.66466680374356,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1123.6,
      "mem_peak_rss_mb": 1123.6,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 13,
      "train_kl": 0.13351573353792354,
      "val_kl": 1.1745165700998912,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.33414077758789,
      "ms_per_step": 69.79102142586196,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1149.0,
      "mem_peak_rss_mb": 1149.0,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 14,
      "train_kl": 0.1382211260394945,
      "val_kl": 1.3246627081556983,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.41108727455139,
      "ms_per_step": 70.00299524669805,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1173.2,
      "mem_peak_rss_mb": 1173.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 15,
      "train_kl": 0.15421440731477476,
      "val_kl": 1.4859447139267474,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.42009401321411,
      "ms_per_step": 70.02780719893694,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1197.2,
      "mem_peak_rss_mb": 1197.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 16,
      "train_kl": 0.18179661868853345,
      "val_kl": 1.316254075848444,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.390504837036133,
      "ms_per_step": 69.94629431690394,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1221.2,
      "mem_peak_rss_mb": 1221.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 17,
      "train_kl": 0.2405034223617601,
      "val_kl": 1.5400808305538674,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.11408805847168,
      "ms_per_step": 66.42999465143713,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1246.1,
      "mem_peak_rss_mb": 1246.1,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 18,
      "train_kl": 0.35666719793288176,
      "val_kl": 1.3942255164201165,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.975327014923096,
      "ms_per_step": 66.0477328234796,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1270.3,
      "mem_peak_rss_mb": 1270.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 19,
      "train_kl": 0.5243058455056067,
      "val_kl": 1.466565464630588,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.082481145858765,
      "ms_per_step": 66.34292326682855,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1294.4,
      "mem_peak_rss_mb": 1294.4,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 20,
      "train_kl": 0.7145915072483137,
      "val_kl": 2.616447102987514,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.156230211257935,
      "ms_per_step": 66.54608873624775,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1318.5,
      "mem_peak_rss_mb": 1318.5,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 21,
      "train_kl": 0.9401301362297751,
      "val_kl": 1.768702460343744,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.17974281311035,
      "ms_per_step": 66.61086174410565,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1343.5,
      "mem_peak_rss_mb": 1343.5,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 22,
      "train_kl": 1.2630177448932132,
      "val_kl": 2.092055707395617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.222506046295166,
      "ms_per_step": 66.72866679420156,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1369.0,
      "mem_peak_rss_mb": 1369.0,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 23,
      "train_kl": 2.2337048661281913,
      "val_kl": 5.164076550993674,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.253740072250366,
      "ms_per_step": 66.81471094283847,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1392.8,
      "mem_peak_rss_mb": 1392.8,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 24,
      "train_kl": 3.289580858114994,
      "val_kl": 4.569053709831122,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.283548831939697,
      "ms_per_step": 66.89682873812589,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1416.9,
      "mem_peak_rss_mb": 1416.9,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 25,
      "train_kl": 5.139464325156093,
      "val_kl": 4.757963409884819,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.265985012054443,
      "ms_per_step": 66.84844355937864,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1440.6,
      "mem_peak_rss_mb": 1440.6,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 26,
      "train_kl": 7.355672557820302,
      "val_kl": 12.099613616113576,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.302775144577026,
      "ms_per_step": 66.94979378671357,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1464.9,
      "mem_peak_rss_mb": 1464.9,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 27,
      "train_kl": 10.983052029097376,
      "val_kl": 16.81152008148839,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.34120488166809,
      "ms_per_step": 67.05566083104158,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1488.6,
      "mem_peak_rss_mb": 1488.6,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 28,
      "train_kl": 15.064461655524807,
      "val_kl": 22.88669876144732,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.3709077835083,
      "ms_per_step": 67.13748700690992,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1512.8,
      "mem_peak_rss_mb": 1512.8,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 29,
      "train_kl": 21.137732474271917,
      "val_kl": 30.20300492116692,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.46347975730896,
      "ms_per_step": 67.39250621848198,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1537.2,
      "mem_peak_rss_mb": 1537.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 30,
      "train_kl": 31.46019816858381,
      "val_kl": 42.91647292768127,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.551828861236572,
      "ms_per_step": 67.63589217971507,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1559.3,
      "mem_peak_rss_mb": 1559.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 31,
      "train_kl": 48.41346313014175,
      "val_kl": 89.74780966767372,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.564670085906982,
      "ms_per_step": 67.67126745428921,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1583.2,
      "mem_peak_rss_mb": 1583.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 32,
      "train_kl": 70.00902525846624,
      "val_kl": 94.76603096676737,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.58867383003235,
      "ms_per_step": 67.7373934711635,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1607.3,
      "mem_peak_rss_mb": 1607.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 33,
      "train_kl": 87.62844134033875,
      "val_kl": 150.30869937216767,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.658479928970337,
      "ms_per_step": 67.92969677402297,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1631.3,
      "mem_peak_rss_mb": 1631.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 34,
      "train_kl": 140.45645122685707,
      "val_kl": 266.6200853238293,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.632813930511475,
      "ms_per_step": 67.85899154410875,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1656.3,
      "mem_peak_rss_mb": 1656.3,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 35,
      "train_kl": 207.65799404175814,
      "val_kl": 395.27987160120847,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.65399479866028,
      "ms_per_step": 67.91734104314126,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9589608938672392,
      "best_epoch": 10,
      "mem_rss_mb": 1680.2,
      "mem_peak_rss_mb": 1680.2,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1199.3
    }
  ],
  "duration_seconds": 896.8209209442139,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1680 MB; peak mps_driver_allocated 1199 MB"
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
      "dropout": 0.2474417505,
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

autoformer [plain] 9f (no HiC) seed 42: best val(chr6) KL 0.95896 at epoch 10 (35/150 epochs run, cap_binding=False); test(chr9) KL 1.18301, Sp 0.2335. reload_delta=0.00e+00

