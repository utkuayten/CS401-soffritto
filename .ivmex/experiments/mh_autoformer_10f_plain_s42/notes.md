# Run mh_autoformer_10f_plain_s42

- **created_at:** 2026-12-23T21:01:41+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 7f4796f94dadd07d5bf7e4fe30dfb9e3a38c1bf1 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_autoformer_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.28210 | 0.22209 | nan | 21.0 | 57.8 |
| 2 | 0.17618 | 0.21867 | nan | 19.9 | 54.8 |
| 3 | 0.15281 | 0.18551 | nan | 19.7 | 54.3 |
| 4 | 0.14435 | 0.17810 | nan | 19.9 | 54.9 |
| 5 | 0.13394 | 0.18015 | nan | 20.4 | 56.3 |
| 6 | 0.13335 | 0.18814 | nan | 20.5 | 56.4 |
| 7 | 0.13590 | 0.21532 | nan | 20.5 | 56.3 |
| 8 | 0.13359 | 0.19006 | nan | 20.4 | 56.2 |
| 9 | 0.13741 | 0.18749 | nan | 20.4 | 56.1 |
| 10 | 0.18695 | 0.23770 | nan | 20.4 | 56.1 |
| 11 | 0.16394 | 0.21373 | nan | 21.0 | 57.8 |
| 12 | 0.15917 | 0.18582 | nan | 20.4 | 56.1 |
| 13 | 0.15361 | 0.19215 | nan | 20.4 | 56.1 |
| 14 | 0.15673 | 0.20451 | nan | 20.3 | 56.1 |
| 15 | 0.16521 | 0.23412 | nan | 20.3 | 56.0 |
| 16 | 0.18821 | 0.26996 | nan | 20.3 | 56.0 |
| 17 | 0.26212 | 0.32038 | nan | 20.5 | 56.4 |
| 18 | 0.34331 | 0.41377 | nan | 19.9 | 54.8 |
| 19 | 0.65757 | 0.91147 | nan | 19.8 | 54.6 |
| 20 | 0.90143 | 1.02477 | nan | 19.8 | 54.6 |
| 21 | 1.01674 | 1.44738 | nan | 19.8 | 54.6 |
| 22 | 1.88959 | 2.30246 | nan | 19.8 | 54.7 |
| 23 | 2.11861 | 2.08308 | nan | 19.9 | 54.7 |
| 24 | 3.15093 | 2.05996 | nan | 19.9 | 54.7 |
| 25 | 3.77374 | 3.87449 | nan | 19.8 | 54.6 |
| 26 | 4.35500 | 3.94549 | nan | 19.8 | 54.6 |
| 27 | 5.11410 | 7.45826 | nan | 19.8 | 54.7 |
| 28 | 5.89291 | 7.19151 | nan | 19.8 | 54.6 |
| 29 | 8.17902 | 9.68717 | nan | 19.8 | 54.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.17810208098765948,
    "best_epoch": 4,
    "epochs_run": 29,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.1781019917148811,
      "MAE": 0.02388267391251514,
      "MSE": 0.0013357515334173585,
      "RMSE": 0.03654793473532203,
      "SpearmanR": 0.7972867951118177,
      "Wasserstein": 1.081345404733075,
      "KSstat": 0.32069486404833836,
      "KL_batchmean_rows": 0.17810208098765948
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.1806299095281308,
      "MAE": 0.024056388722605893,
      "MSE": 0.001248675481037684,
      "RMSE": 0.035336602567842934,
      "SpearmanR": 0.7736096182838349,
      "Wasserstein": 1.126238578331142,
      "KSstat": 0.3202981123388582,
      "KL_batchmean_rows": 0.18062999235332342
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.282103810592788,
      "val_kl": 0.2220926636295376,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.974014282226562,
      "ms_per_step": 57.779653670045626,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.2220926636295376,
      "best_epoch": 1,
      "mem_rss_mb": 749.0,
      "mem_peak_rss_mb": 749.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.1761785104419246,
      "val_kl": 0.2186660092402801,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.879199981689453,
      "ms_per_step": 54.763636313194084,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.2186660092402801,
      "best_epoch": 2,
      "mem_rss_mb": 848.6,
      "mem_peak_rss_mb": 848.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.15280678894976282,
      "val_kl": 0.18551011416847252,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.696178913116455,
      "ms_per_step": 54.25944604164313,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18551011416847252,
      "best_epoch": 3,
      "mem_rss_mb": 879.8,
      "mem_peak_rss_mb": 879.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.14435309586281947,
      "val_kl": 0.17810208098765948,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.942572832107544,
      "ms_per_step": 54.938217168340344,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 908.6,
      "mem_peak_rss_mb": 908.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.13394460433031902,
      "val_kl": 0.1801455592821012,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.42000699043274,
      "ms_per_step": 56.25346278356127,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 938.2,
      "mem_peak_rss_mb": 938.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.1333455327415926,
      "val_kl": 0.188138127110876,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.478389978408813,
      "ms_per_step": 56.414297461181306,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 968.2,
      "mem_peak_rss_mb": 968.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.1359024797835626,
      "val_kl": 0.21531602335120256,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.450609922409058,
      "ms_per_step": 56.33776838129217,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 992.5,
      "mem_peak_rss_mb": 992.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.13358822267902784,
      "val_kl": 0.19005849411840525,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.383188009262085,
      "ms_per_step": 56.152033083366625,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1016.6,
      "mem_peak_rss_mb": 1016.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.13741161530585985,
      "val_kl": 0.18749015525748722,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.3719642162323,
      "ms_per_step": 56.12111354333967,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1040.5,
      "mem_peak_rss_mb": 1040.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.18695444480282544,
      "val_kl": 0.2376976975501484,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.364114999771118,
      "ms_per_step": 56.099490357496194,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1064.5,
      "mem_peak_rss_mb": 1064.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.1639411607885492,
      "val_kl": 0.21372701696758903,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.98753786087036,
      "ms_per_step": 57.816908707631846,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1089.0,
      "mem_peak_rss_mb": 1089.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.15916538751650777,
      "val_kl": 0.18581710164280457,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.369811058044434,
      "ms_per_step": 56.11518197808384,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1116.8,
      "mem_peak_rss_mb": 1116.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.15360531937484898,
      "val_kl": 0.19214706219215047,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.36350989341736,
      "ms_per_step": 56.09782339784396,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1141.2,
      "mem_peak_rss_mb": 1141.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.15672959676705117,
      "val_kl": 0.20451006183451395,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.34789276123047,
      "ms_per_step": 56.054800995125255,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1163.4,
      "mem_peak_rss_mb": 1163.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.16520503651833074,
      "val_kl": 0.23412033323074755,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.321512937545776,
      "ms_per_step": 55.98212930453382,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1187.2,
      "mem_peak_rss_mb": 1187.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.18821189640803113,
      "val_kl": 0.26995670226405394,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.34595227241516,
      "ms_per_step": 56.04945529590953,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1211.1,
      "mem_peak_rss_mb": 1211.1,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.26212119157156666,
      "val_kl": 0.3203778056579774,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.483259201049805,
      "ms_per_step": 56.427711297657865,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1235.0,
      "mem_peak_rss_mb": 1235.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.34330939088971163,
      "val_kl": 0.41377160570772753,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.903334140777588,
      "ms_per_step": 54.83012159993826,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1262.5,
      "mem_peak_rss_mb": 1262.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.6575693020150681,
      "val_kl": 0.911471525347845,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.817211866378784,
      "ms_per_step": 54.592870155313456,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1288.5,
      "mem_peak_rss_mb": 1288.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.9014273624939039,
      "val_kl": 1.0247717750756762,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.81688094139099,
      "ms_per_step": 54.59195851622862,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1312.6,
      "mem_peak_rss_mb": 1312.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 1.0167385881597346,
      "val_kl": 1.4473754514020014,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.811609983444214,
      "ms_per_step": 54.5774379709207,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1338.7,
      "mem_peak_rss_mb": 1338.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 1.8895918672735041,
      "val_kl": 2.3024582738962778,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.846062183380127,
      "ms_per_step": 54.67234761261743,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1362.4,
      "mem_peak_rss_mb": 1362.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 2.118613373313725,
      "val_kl": 2.0830798284524876,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.868672847747803,
      "ms_per_step": 54.734635944208826,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1386.2,
      "mem_peak_rss_mb": 1386.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 3.1509285426336873,
      "val_kl": 2.0599579595006845,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.855393886566162,
      "ms_per_step": 54.69805478392882,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1410.2,
      "mem_peak_rss_mb": 1410.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 3.7737433995753937,
      "val_kl": 3.874489775597149,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.835397005081177,
      "ms_per_step": 54.642966956146495,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1434.7,
      "mem_peak_rss_mb": 1434.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 4.355004557564896,
      "val_kl": 3.9454850441739637,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.807566165924072,
      "ms_per_step": 54.566297977752264,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1458.8,
      "mem_peak_rss_mb": 1458.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 5.1140972707554,
      "val_kl": 7.458257346715092,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.843250274658203,
      "ms_per_step": 54.66460130759835,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1482.6,
      "mem_peak_rss_mb": 1482.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 5.892908488423371,
      "val_kl": 7.191509087784413,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.83137583732605,
      "ms_per_step": 54.63188935902493,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1506.1,
      "mem_peak_rss_mb": 1506.1,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 8.179024415239487,
      "val_kl": 9.687166095284176,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.836860179901123,
      "ms_per_step": 54.646997740774445,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17810208098765948,
      "best_epoch": 4,
      "mem_rss_mb": 1532.0,
      "mem_peak_rss_mb": 1532.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 608.8335978984833,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1532 MB; peak mps_driver_allocated 1179 MB"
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

autoformer [plain] 10f (HiC) seed 42: best val(chr6) KL 0.17810 at epoch 4 (29/150 epochs run, cap_binding=False); test(chr9) KL 0.18063, Sp 0.7736. reload_delta=0.00e+00

