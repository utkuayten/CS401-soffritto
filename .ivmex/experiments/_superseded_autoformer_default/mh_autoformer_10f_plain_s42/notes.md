# Run mh_autoformer_10f_plain_s42

- **created_at:** 2026-12-23T10:40:04+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_autoformer_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.35090 | 0.88626 | nan | 26.2 | 72.3 |
| 2 | 0.18563 | 1.34234 | nan | 25.6 | 70.6 |
| 3 | 0.15173 | 0.99946 | nan | 25.7 | 70.9 |
| 4 | 0.13620 | 0.89959 | nan | 25.8 | 71.1 |
| 5 | 0.13024 | 0.82545 | nan | 26.0 | 71.6 |
| 6 | 0.12617 | 0.66459 | nan | 26.0 | 71.7 |
| 7 | 0.12326 | 0.59327 | nan | 26.1 | 71.9 |
| 8 | 0.12110 | 0.53364 | nan | 26.1 | 71.9 |
| 9 | 0.11802 | 0.56736 | nan | 26.1 | 71.9 |
| 10 | 0.11884 | 0.49526 | nan | 26.2 | 72.1 |
| 11 | 0.11795 | 0.48349 | nan | 26.2 | 72.1 |
| 12 | 0.11912 | 0.44563 | nan | 26.2 | 72.3 |
| 13 | 0.12005 | 0.40124 | nan | 26.3 | 72.4 |
| 14 | 0.12079 | 0.39715 | nan | 26.3 | 72.5 |
| 15 | 0.11927 | 0.46931 | nan | 26.3 | 72.5 |
| 16 | 0.11909 | 0.43156 | nan | 26.4 | 72.7 |
| 17 | 0.11839 | 0.47467 | nan | 26.4 | 72.8 |
| 18 | 0.11855 | 0.40637 | nan | 26.4 | 72.8 |
| 19 | 0.12261 | 0.38907 | nan | 26.5 | 73.0 |
| 20 | 0.12290 | 0.38894 | nan | 26.5 | 73.1 |
| 21 | 0.12771 | 0.37698 | nan | 24.5 | 67.5 |
| 22 | 0.12933 | 0.41791 | nan | 24.1 | 66.3 |
| 23 | 0.13574 | 0.37748 | nan | 24.1 | 66.4 |
| 24 | 0.13692 | 0.39381 | nan | 24.2 | 66.6 |
| 25 | 0.14589 | 0.45430 | nan | 24.2 | 66.6 |
| 26 | 0.15547 | 0.39376 | nan | 24.2 | 66.8 |
| 27 | 0.17288 | 0.38354 | nan | 24.2 | 66.7 |
| 28 | 0.18875 | 0.51385 | nan | 24.3 | 66.8 |
| 29 | 0.22881 | 0.64458 | nan | 24.3 | 66.9 |
| 30 | 0.28985 | 0.40827 | nan | 24.3 | 66.8 |
| 31 | 0.48147 | 0.62229 | nan | 24.4 | 67.2 |
| 32 | 0.86753 | 1.25140 | nan | 24.4 | 67.3 |
| 33 | 1.80558 | 2.66925 | nan | 24.4 | 67.3 |
| 34 | 3.87575 | 7.13000 | nan | 24.5 | 67.4 |
| 35 | 7.86989 | 13.32067 | nan | 24.5 | 67.6 |
| 36 | 19.03344 | 23.94062 | nan | 24.5 | 67.6 |
| 37 | 46.89980 | 70.53185 | nan | 24.6 | 67.8 |
| 38 | 90.70233 | 111.18012 | nan | 24.6 | 67.8 |
| 39 | 162.40728 | 263.97900 | nan | 24.7 | 68.1 |
| 40 | 296.67117 | 688.69478 | nan | 24.6 | 67.9 |
| 41 | 556.92209 | 589.92025 | nan | 24.7 | 68.1 |
| 42 | 1037.66134 | 1620.87429 | nan | 24.7 | 67.9 |
| 43 | 1450.57323 | 1759.57402 | nan | 24.6 | 67.9 |
| 44 | 2257.37914 | 2189.38410 | nan | 24.7 | 68.0 |
| 45 | 3234.15218 | 4841.95204 | nan | 24.7 | 68.0 |
| 46 | 4491.02287 | 7236.14802 | nan | 24.8 | 68.3 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.376978838479771,
    "best_epoch": 21,
    "epochs_run": 46,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.37697875393368824,
      "MAE": 0.03470420054552126,
      "MSE": 0.0027795523320571273,
      "RMSE": 0.05272145988169454,
      "SpearmanR": 0.6962117074852598,
      "Wasserstein": 1.5594845603207403,
      "KSstat": 0.31149924471299095,
      "KL_batchmean_rows": 0.376978838479771
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.41425768803808527,
      "MAE": 0.037137799119162755,
      "MSE": 0.00306124343839464,
      "RMSE": 0.05532850475473416,
      "SpearmanR": 0.6625559303195931,
      "Wasserstein": 1.6686227964965075,
      "KSstat": 0.31083103130755063,
      "KL_batchmean_rows": 0.4142577696461265
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.35090249875360285,
      "val_kl": 0.8862648079402498,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.23148274421692,
      "ms_per_step": 72.26303786285652,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8862648079402498,
      "best_epoch": 1,
      "mem_rss_mb": 757.6,
      "mem_peak_rss_mb": 757.6,
      "mem_mps_allocated_mb": 39.8,
      "mem_mps_driver_mb": 1198.8
    },
    {
      "epoch": 2,
      "train_kl": 0.18563002134486006,
      "val_kl": 1.3423416494963032,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.641043186187744,
      "ms_per_step": 70.63648260657781,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8862648079402498,
      "best_epoch": 1,
      "mem_rss_mb": 851.7,
      "mem_peak_rss_mb": 851.7,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 3,
      "train_kl": 0.15173135804571725,
      "val_kl": 0.999457200848444,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.730542182922363,
      "ms_per_step": 70.88303631659053,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8862648079402498,
      "best_epoch": 1,
      "mem_rss_mb": 880.8,
      "mem_peak_rss_mb": 880.8,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 4,
      "train_kl": 0.136198643954168,
      "val_kl": 0.899592247470268,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.81178879737854,
      "ms_per_step": 71.10685619112546,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8862648079402498,
      "best_epoch": 1,
      "mem_rss_mb": 907.4,
      "mem_peak_rss_mb": 907.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 5,
      "train_kl": 0.13023737861105233,
      "val_kl": 0.8254488146917337,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.98799991607666,
      "ms_per_step": 71.59228627018364,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8254488146917337,
      "best_epoch": 5,
      "mem_rss_mb": 937.0,
      "mem_peak_rss_mb": 937.0,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 6,
      "train_kl": 0.1261695792113454,
      "val_kl": 0.6645867085528878,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.035277128219604,
      "ms_per_step": 71.72252652402095,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.6645867085528878,
      "best_epoch": 6,
      "mem_rss_mb": 967.3,
      "mem_peak_rss_mb": 967.3,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 7,
      "train_kl": 0.12326064307663395,
      "val_kl": 0.5932744507343027,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.0942440032959,
      "ms_per_step": 71.8849697060493,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5932744507343027,
      "best_epoch": 7,
      "mem_rss_mb": 995.7,
      "mem_peak_rss_mb": 995.7,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 8,
      "train_kl": 0.12109582035830527,
      "val_kl": 0.5336431612781167,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.085734128952026,
      "ms_per_step": 71.86152652603865,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5336431612781167,
      "best_epoch": 8,
      "mem_rss_mb": 1021.9,
      "mem_peak_rss_mb": 1021.9,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 9,
      "train_kl": 0.11801933031272625,
      "val_kl": 0.5673575853653184,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.111276865005493,
      "ms_per_step": 71.93189219009778,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5336431612781167,
      "best_epoch": 8,
      "mem_rss_mb": 1046.1,
      "mem_peak_rss_mb": 1046.1,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 10,
      "train_kl": 0.11884344855615915,
      "val_kl": 0.49526209413465055,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.181393146514893,
      "ms_per_step": 72.12504999039915,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.49526209413465055,
      "best_epoch": 10,
      "mem_rss_mb": 1074.2,
      "mem_peak_rss_mb": 1074.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 11,
      "train_kl": 0.11795045494951165,
      "val_kl": 0.4834925596807659,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.168319940567017,
      "ms_per_step": 72.08903564894494,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.4834925596807659,
      "best_epoch": 11,
      "mem_rss_mb": 1100.4,
      "mem_peak_rss_mb": 1100.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 12,
      "train_kl": 0.11912053472493306,
      "val_kl": 0.4456277478497554,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.24352478981018,
      "ms_per_step": 72.2962115421768,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.4456277478497554,
      "best_epoch": 12,
      "mem_rss_mb": 1126.2,
      "mem_peak_rss_mb": 1126.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 13,
      "train_kl": 0.12005024725576406,
      "val_kl": 0.40124327149636074,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.28276562690735,
      "ms_per_step": 72.40431302178332,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.40124327149636074,
      "best_epoch": 13,
      "mem_rss_mb": 1150.1,
      "mem_peak_rss_mb": 1150.1,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 14,
      "train_kl": 0.12079213573995044,
      "val_kl": 0.3971479306408286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.30550789833069,
      "ms_per_step": 72.46696390724708,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3971479306408286,
      "best_epoch": 14,
      "mem_rss_mb": 1174.7,
      "mem_peak_rss_mb": 1174.7,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 15,
      "train_kl": 0.11927229837198888,
      "val_kl": 0.46930512143045755,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.315372943878174,
      "ms_per_step": 72.49414034126218,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3971479306408286,
      "best_epoch": 14,
      "mem_rss_mb": 1202.2,
      "mem_peak_rss_mb": 1202.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 16,
      "train_kl": 0.1190902963691178,
      "val_kl": 0.43156050022275066,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.400289058685303,
      "ms_per_step": 72.72806903219092,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3971479306408286,
      "best_epoch": 14,
      "mem_rss_mb": 1228.2,
      "mem_peak_rss_mb": 1228.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 17,
      "train_kl": 0.11839414248371255,
      "val_kl": 0.47466928015302673,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.432923078536987,
      "ms_per_step": 72.81796991332503,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3971479306408286,
      "best_epoch": 14,
      "mem_rss_mb": 1252.4,
      "mem_peak_rss_mb": 1252.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 18,
      "train_kl": 0.11854991478942971,
      "val_kl": 0.4063746103707397,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.41486096382141,
      "ms_per_step": 72.76821202154659,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3971479306408286,
      "best_epoch": 14,
      "mem_rss_mb": 1276.3,
      "mem_peak_rss_mb": 1276.3,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 19,
      "train_kl": 0.1226055464879212,
      "val_kl": 0.38906779851077905,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.501119136810303,
      "ms_per_step": 73.00583784245262,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38906779851077905,
      "best_epoch": 19,
      "mem_rss_mb": 1300.4,
      "mem_peak_rss_mb": 1300.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 20,
      "train_kl": 0.1229031615102915,
      "val_kl": 0.3889360785124165,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.548792123794556,
      "ms_per_step": 73.13716838510896,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3889360785124165,
      "best_epoch": 20,
      "mem_rss_mb": 1324.4,
      "mem_peak_rss_mb": 1324.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 21,
      "train_kl": 0.12770835954706203,
      "val_kl": 0.376978838479771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.49595022201538,
      "ms_per_step": 67.48195653447763,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1351.7,
      "mem_peak_rss_mb": 1351.7,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 22,
      "train_kl": 0.1293341193768932,
      "val_kl": 0.41790677154172223,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.069951057434082,
      "ms_per_step": 66.3084051168983,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1374.2,
      "mem_peak_rss_mb": 1374.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 23,
      "train_kl": 0.13574363751023927,
      "val_kl": 0.3774762813418293,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.11388111114502,
      "ms_per_step": 66.42942454860886,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1400.2,
      "mem_peak_rss_mb": 1400.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 24,
      "train_kl": 0.136916473282106,
      "val_kl": 0.3938054923204497,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.165510892868042,
      "ms_per_step": 66.57165535225356,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1424.1,
      "mem_peak_rss_mb": 1424.1,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 25,
      "train_kl": 0.1458940717183854,
      "val_kl": 0.4543009443945755,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.186352968215942,
      "ms_per_step": 66.62907153778497,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1448.2,
      "mem_peak_rss_mb": 1448.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 26,
      "train_kl": 0.15547394407682183,
      "val_kl": 0.39375898297819845,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.23570728302002,
      "ms_per_step": 66.76503383752072,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1472.1,
      "mem_peak_rss_mb": 1472.1,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 27,
      "train_kl": 0.17287873860561487,
      "val_kl": 0.3835387106028208,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.21579074859619,
      "ms_per_step": 66.71016735150467,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1496.3,
      "mem_peak_rss_mb": 1496.3,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 28,
      "train_kl": 0.18874858849304765,
      "val_kl": 0.5138539132754968,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.262670755386353,
      "ms_per_step": 66.83931337571998,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1520.3,
      "mem_peak_rss_mb": 1520.3,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 29,
      "train_kl": 0.2288109550134538,
      "val_kl": 0.6445832405205579,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.279256105422974,
      "ms_per_step": 66.88500304524236,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1544.5,
      "mem_peak_rss_mb": 1544.5,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 30,
      "train_kl": 0.289849693699645,
      "val_kl": 0.4082653345298191,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.26364517211914,
      "ms_per_step": 66.84199771933648,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1568.5,
      "mem_peak_rss_mb": 1568.5,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 31,
      "train_kl": 0.48146678921933345,
      "val_kl": 0.6222936993279126,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.381744146347046,
      "ms_per_step": 67.16733924613511,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1592.5,
      "mem_peak_rss_mb": 1592.5,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 32,
      "train_kl": 0.867534493940264,
      "val_kl": 1.251398009331925,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.418390035629272,
      "ms_per_step": 67.26829210917155,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1616.2,
      "mem_peak_rss_mb": 1616.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 33,
      "train_kl": 1.8055754732494511,
      "val_kl": 2.669253115927705,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.417444229125977,
      "ms_per_step": 67.26568658161426,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1641.9,
      "mem_peak_rss_mb": 1641.9,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 34,
      "train_kl": 3.875746449819938,
      "val_kl": 7.129997027532572,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.475522994995117,
      "ms_per_step": 67.42568318180473,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1669.0,
      "mem_peak_rss_mb": 1669.0,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 35,
      "train_kl": 7.869893764989763,
      "val_kl": 13.320671187570808,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.522602081298828,
      "ms_per_step": 67.55537763443203,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1692.8,
      "mem_peak_rss_mb": 1692.8,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 36,
      "train_kl": 19.033442988540187,
      "val_kl": 23.940615522033138,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.54808807373047,
      "ms_per_step": 67.62558697997375,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1720.0,
      "mem_peak_rss_mb": 1720.0,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 37,
      "train_kl": 46.89979523272554,
      "val_kl": 70.53184641120657,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.593628883361816,
      "ms_per_step": 67.75104375581768,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1746.0,
      "mem_peak_rss_mb": 1746.0,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 38,
      "train_kl": 90.70232971443617,
      "val_kl": 111.18011795458837,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.629085063934326,
      "ms_per_step": 67.84871918439208,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1769.8,
      "mem_peak_rss_mb": 1769.8,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 39,
      "train_kl": 162.40727721495406,
      "val_kl": 263.979004201284,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.704187870025635,
      "ms_per_step": 68.05561396701277,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1793.8,
      "mem_peak_rss_mb": 1793.8,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 40,
      "train_kl": 296.67117376826684,
      "val_kl": 688.6947767182779,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.643882989883423,
      "ms_per_step": 67.8894848206155,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1818.8,
      "mem_peak_rss_mb": 1818.8,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 41,
      "train_kl": 556.9220932048871,
      "val_kl": 589.9202511329305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.722593069076538,
      "ms_per_step": 68.1063169947012,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1844.2,
      "mem_peak_rss_mb": 1844.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 42,
      "train_kl": 1037.6613434930807,
      "val_kl": 1620.8742871978852,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.655497074127197,
      "ms_per_step": 67.92147954305013,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1868.2,
      "mem_peak_rss_mb": 1868.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 43,
      "train_kl": 1450.5732347892992,
      "val_kl": 1759.5740181268882,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.64117193222046,
      "ms_per_step": 67.88201634220512,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1893.2,
      "mem_peak_rss_mb": 1893.2,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 44,
      "train_kl": 2257.3791355942235,
      "val_kl": 2189.384101208459,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.67404818534851,
      "ms_per_step": 67.97258453264052,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1917.3,
      "mem_peak_rss_mb": 1917.3,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 45,
      "train_kl": 3234.1521823347107,
      "val_kl": 4841.952039274925,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.701141119003296,
      "ms_per_step": 68.0472207135077,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1940.4,
      "mem_peak_rss_mb": 1940.4,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    },
    {
      "epoch": 46,
      "train_kl": 4491.022869183669,
      "val_kl": 7236.148017371601,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.783565998077393,
      "ms_per_step": 68.27428649608098,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.376978838479771,
      "best_epoch": 21,
      "mem_rss_mb": 1963.6,
      "mem_peak_rss_mb": 1963.6,
      "mem_mps_allocated_mb": 39.9,
      "mem_mps_driver_mb": 1199.3
    }
  ],
  "duration_seconds": 1201.0567400455475,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1964 MB; peak mps_driver_allocated 1199 MB"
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
  "run_id": "mh_autoformer_10f_plain_s42",
  "arch": "autoformer",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 10f (HiC) seed 42: best val(chr6) KL 0.37698 at epoch 21 (46/150 epochs run, cap_binding=False); test(chr9) KL 0.41426, Sp 0.6626. reload_delta=0.00e+00

