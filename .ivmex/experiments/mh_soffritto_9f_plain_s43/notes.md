# Run mh_soffritto_9f_plain_s43

- **created_at:** 2026-12-23T21:43:17+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train Soffritto BiLSTM from scratch (9 features) for H1; select on val chr6 full-chromosome KL, single test eval on chr9.

## What was run

- architecture: `soffritto`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"hidden_dim": 64, "num_layers": 4}`
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_soffritto_9f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.09572 | 0.05656 | nan | 32.4 | 21.8 |
| 2 | 0.05509 | 0.06070 | nan | 31.3 | 21.1 |
| 3 | 0.04874 | 0.05257 | nan | 30.0 | 20.2 |
| 4 | 0.04469 | 0.04546 | nan | 31.6 | 21.3 |
| 5 | 0.04237 | 0.04749 | nan | 31.6 | 21.3 |
| 6 | 0.04017 | 0.04696 | nan | 32.7 | 22.0 |
| 7 | 0.03861 | 0.04419 | nan | 31.5 | 21.2 |
| 8 | 0.03721 | 0.04617 | nan | 31.5 | 21.2 |
| 9 | 0.03555 | 0.05284 | nan | 31.6 | 21.3 |
| 10 | 0.03465 | 0.05529 | nan | 31.5 | 21.2 |
| 11 | 0.03445 | 0.04149 | nan | 31.5 | 21.2 |
| 12 | 0.03216 | 0.05110 | nan | 31.5 | 21.2 |
| 13 | 0.03147 | 0.04450 | nan | 31.6 | 21.3 |
| 14 | 0.03012 | 0.04583 | nan | 31.6 | 21.3 |
| 15 | 0.02886 | 0.03952 | nan | 31.6 | 21.3 |
| 16 | 0.02760 | 0.04874 | nan | 31.6 | 21.3 |
| 17 | 0.02700 | 0.04224 | nan | 31.6 | 21.3 |
| 18 | 0.02676 | 0.04206 | nan | 31.6 | 21.3 |
| 19 | 0.02434 | 0.04845 | nan | 31.7 | 21.3 |
| 20 | 0.02392 | 0.04453 | nan | 31.6 | 21.3 |
| 21 | 0.02330 | 0.04392 | nan | 31.5 | 21.2 |
| 22 | 0.02162 | 0.04986 | nan | 31.6 | 21.3 |
| 23 | 0.02101 | 0.04279 | nan | 31.7 | 21.3 |
| 24 | 0.01977 | 0.04352 | nan | 31.5 | 21.2 |
| 25 | 0.01930 | 0.04431 | nan | 31.7 | 21.3 |
| 26 | 0.01832 | 0.04507 | nan | 31.5 | 21.2 |
| 27 | 0.01840 | 0.04441 | nan | 31.6 | 21.3 |
| 28 | 0.01663 | 0.04375 | nan | 31.6 | 21.3 |
| 29 | 0.01596 | 0.04940 | nan | 31.7 | 21.4 |
| 30 | 0.01636 | 0.04686 | nan | 31.6 | 21.3 |
| 31 | 0.01516 | 0.05018 | nan | 31.6 | 21.3 |
| 32 | 0.01476 | 0.05208 | nan | 31.7 | 21.3 |
| 33 | 0.01473 | 0.04645 | nan | 31.7 | 21.4 |
| 34 | 0.01433 | 0.04868 | nan | 31.7 | 21.3 |
| 35 | 0.01366 | 0.04648 | nan | 31.7 | 21.4 |
| 36 | 0.01336 | 0.04671 | nan | 31.6 | 21.3 |
| 37 | 0.01299 | 0.04896 | nan | 31.5 | 21.2 |
| 38 | 0.01316 | 0.04841 | nan | 31.6 | 21.3 |
| 39 | 0.01222 | 0.05149 | nan | 31.6 | 21.3 |
| 40 | 0.01153 | 0.04691 | nan | 31.6 | 21.3 |
| 41 | 0.01172 | 0.04833 | nan | 31.6 | 21.3 |
| 42 | 0.01164 | 0.04934 | nan | 31.7 | 21.4 |
| 43 | 0.01114 | 0.04808 | nan | 31.7 | 21.4 |
| 44 | 0.01148 | 0.04934 | nan | 31.8 | 21.4 |
| 45 | 0.01172 | 0.05191 | nan | 31.7 | 21.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.0395238995552063,
    "best_epoch": 15,
    "epochs_run": 45,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03952389774521462,
      "MAE": 0.009969146145972397,
      "MSE": 0.0002579764287987751,
      "RMSE": 0.016061644648004608,
      "SpearmanR": 0.93897384137348,
      "Wasserstein": 0.42684822047476983,
      "KSstat": 0.28715963494913227,
      "KL_batchmean_rows": 0.0395238995552063
    },
    "val_window_matched": {
      "KL": 0.039557473849167364,
      "MAE": 0.00996450355606588,
      "MSE": 0.0002586636605789945,
      "RMSE": 0.016083023987391008,
      "SpearmanR": 0.9389745932371331,
      "Wasserstein": 0.42636881362550894,
      "KSstat": 0.28797205438066464,
      "KL_batchmean_rows": 0.039557475596666336
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.038430460831227295,
      "MAE": 0.009691767915759035,
      "MSE": 0.00024513031207555586,
      "RMSE": 0.0156566379556901,
      "SpearmanR": 0.9313496310532612,
      "Wasserstein": 0.4313515996204621,
      "KSstat": 0.27818738656987296,
      "KL_batchmean_rows": 0.038430459797382355
    },
    "test_window_matched": {
      "KL": 0.03837333296814152,
      "MAE": 0.009663970797182082,
      "MSE": 0.0002449437947736349,
      "RMSE": 0.015650680329418108,
      "SpearmanR": 0.9311428618825548,
      "Wasserstein": 0.4297964027985677,
      "KSstat": 0.2781998158379374,
      "KL_batchmean_rows": 0.03837333247065544
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.03952389774521462,
          "MAE": 0.009969146145972397,
          "MSE": 0.0002579764287987751,
          "RMSE": 0.016061644648004608,
          "SpearmanR": 0.93897384137348,
          "Wasserstein": 0.42684822047476983,
          "KSstat": 0.28715963494913227,
          "KL_batchmean_rows": 0.0395238995552063
        },
        "window_matched": {
          "KL": 0.039557473849167364,
          "MAE": 0.00996450355606588,
          "MSE": 0.0002586636605789945,
          "RMSE": 0.016083023987391008,
          "SpearmanR": 0.9389745932371331,
          "Wasserstein": 0.42636881362550894,
          "KSstat": 0.28797205438066464,
          "KL_batchmean_rows": 0.039557475596666336
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.038430460831227295,
          "MAE": 0.009691767915759035,
          "MSE": 0.00024513031207555586,
          "RMSE": 0.0156566379556901,
          "SpearmanR": 0.9313496310532612,
          "Wasserstein": 0.4313515996204621,
          "KSstat": 0.27818738656987296,
          "KL_batchmean_rows": 0.038430459797382355
        },
        "window_matched": {
          "KL": 0.03837333296814152,
          "MAE": 0.009663970797182082,
          "MSE": 0.0002449437947736349,
          "RMSE": 0.015650680329418108,
          "SpearmanR": 0.9311428618825548,
          "Wasserstein": 0.4297964027985677,
          "KSstat": 0.2781998158379374,
          "KL_batchmean_rows": 0.03837333247065544
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09572494901424979,
      "val_kl": 0.056563060730695724,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05655822902917862,
      "epoch_sec": 32.40809416770935,
      "ms_per_step": 21.838338387944308,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.056563060730695724,
      "best_epoch": 1,
      "mem_rss_mb": 673.5,
      "mem_peak_rss_mb": 673.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05509445695444373,
      "val_kl": 0.06069663166999817,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06093333289027214,
      "epoch_sec": 31.30493998527527,
      "ms_per_step": 21.094973035899777,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.056563060730695724,
      "best_epoch": 1,
      "mem_rss_mb": 749.3,
      "mem_peak_rss_mb": 749.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.048740138064339085,
      "val_kl": 0.0525672510266304,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05265681818127632,
      "epoch_sec": 30.046201944351196,
      "ms_per_step": 20.24676680886199,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0525672510266304,
      "best_epoch": 3,
      "mem_rss_mb": 775.6,
      "mem_peak_rss_mb": 775.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.0446896052083974,
      "val_kl": 0.045460425317287445,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04542017728090286,
      "epoch_sec": 31.550217866897583,
      "ms_per_step": 21.260254627289477,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "mem_rss_mb": 801.7,
      "mem_peak_rss_mb": 801.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04236968507271011,
      "val_kl": 0.04748954623937607,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04761090874671936,
      "epoch_sec": 31.644564390182495,
      "ms_per_step": 21.323830451605456,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "mem_rss_mb": 825.7,
      "mem_peak_rss_mb": 825.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04017083018289319,
      "val_kl": 0.04695773124694824,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.047078683972358704,
      "epoch_sec": 32.66219401359558,
      "ms_per_step": 22.009564699188395,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.045460425317287445,
      "best_epoch": 4,
      "mem_rss_mb": 850.8,
      "mem_peak_rss_mb": 850.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03860752319127484,
      "val_kl": 0.0441863127052784,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044206805527210236,
      "epoch_sec": 31.475919723510742,
      "ms_per_step": 21.210188492931767,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "mem_rss_mb": 875.6,
      "mem_peak_rss_mb": 875.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.037209276255700766,
      "val_kl": 0.04617033898830414,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04626884683966637,
      "epoch_sec": 31.496246814727783,
      "ms_per_step": 21.223885993751875,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "mem_rss_mb": 900.7,
      "mem_peak_rss_mb": 900.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03555186041145835,
      "val_kl": 0.05284419655799866,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.052819713950157166,
      "epoch_sec": 31.569209098815918,
      "ms_per_step": 21.273051953379998,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "mem_rss_mb": 923.5,
      "mem_peak_rss_mb": 923.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.034650578350570276,
      "val_kl": 0.055289480835199356,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05547746270895004,
      "epoch_sec": 31.52707600593567,
      "ms_per_step": 21.24466038135827,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0441863127052784,
      "best_epoch": 7,
      "mem_rss_mb": 946.2,
      "mem_peak_rss_mb": 946.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03444862289356256,
      "val_kl": 0.04149176925420761,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04151678457856178,
      "epoch_sec": 31.516116857528687,
      "ms_per_step": 21.237275510464073,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "mem_rss_mb": 969.0,
      "mem_peak_rss_mb": 969.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032157839425943184,
      "val_kl": 0.0510992556810379,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051253542304039,
      "epoch_sec": 31.47873616218567,
      "ms_per_step": 21.212086362658805,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "mem_rss_mb": 991.4,
      "mem_peak_rss_mb": 991.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03146640087596709,
      "val_kl": 0.0445004440844059,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044522371143102646,
      "epoch_sec": 31.611831188201904,
      "ms_per_step": 21.301773037871904,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "mem_rss_mb": 1013.5,
      "mem_peak_rss_mb": 1013.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030122332881865044,
      "val_kl": 0.04583199322223663,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045752882957458496,
      "epoch_sec": 31.552773237228394,
      "ms_per_step": 21.26197657495175,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149176925420761,
      "best_epoch": 11,
      "mem_rss_mb": 1037.2,
      "mem_peak_rss_mb": 1037.2,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028860699443348462,
      "val_kl": 0.0395238995552063,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.039557475596666336,
      "epoch_sec": 31.64034938812256,
      "ms_per_step": 21.3209901537214,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1059.1,
      "mem_peak_rss_mb": 1059.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02760464529737257,
      "val_kl": 0.04873623326420784,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04882720485329628,
      "epoch_sec": 31.618042945861816,
      "ms_per_step": 21.30595885839745,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1081.9,
      "mem_peak_rss_mb": 1081.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.026996086565737033,
      "val_kl": 0.042239297181367874,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04209316894412041,
      "epoch_sec": 31.633579969406128,
      "ms_per_step": 21.316428550812756,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1104.0,
      "mem_peak_rss_mb": 1104.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.026764873808453285,
      "val_kl": 0.042062655091285706,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04201032221317291,
      "epoch_sec": 31.64314603805542,
      "ms_per_step": 21.322874688716592,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1125.9,
      "mem_peak_rss_mb": 1125.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024337147780148196,
      "val_kl": 0.04844508320093155,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0484442301094532,
      "epoch_sec": 31.65422010421753,
      "ms_per_step": 21.330336997451166,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1149.7,
      "mem_peak_rss_mb": 1149.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023915538027998385,
      "val_kl": 0.044529009610414505,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044456467032432556,
      "epoch_sec": 31.636443853378296,
      "ms_per_step": 21.31835839176435,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1172.7,
      "mem_peak_rss_mb": 1172.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023300602278624787,
      "val_kl": 0.04391702264547348,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04374167323112488,
      "epoch_sec": 31.470717906951904,
      "ms_per_step": 21.20668322570883,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1195.1,
      "mem_peak_rss_mb": 1195.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021621356016505933,
      "val_kl": 0.04986250028014183,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04969650134444237,
      "epoch_sec": 31.617088079452515,
      "ms_per_step": 21.305315417420832,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1217.4,
      "mem_peak_rss_mb": 1217.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02101372025981905,
      "val_kl": 0.04278799146413803,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04271687567234039,
      "epoch_sec": 31.6548011302948,
      "ms_per_step": 21.330728524457413,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1240.7,
      "mem_peak_rss_mb": 1240.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019767287138071337,
      "val_kl": 0.04351536184549332,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043518900871276855,
      "epoch_sec": 31.501135110855103,
      "ms_per_step": 21.22717999383767,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1262.7,
      "mem_peak_rss_mb": 1262.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019304086275923817,
      "val_kl": 0.04430941492319107,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04423986375331879,
      "epoch_sec": 31.657266855239868,
      "ms_per_step": 21.332390064177808,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1284.8,
      "mem_peak_rss_mb": 1284.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018315371840649963,
      "val_kl": 0.04507330432534218,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045026253908872604,
      "epoch_sec": 31.531574010849,
      "ms_per_step": 21.24769138197372,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1308.3,
      "mem_peak_rss_mb": 1308.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01839845840143931,
      "val_kl": 0.0444125197827816,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0441945418715477,
      "epoch_sec": 31.582580089569092,
      "ms_per_step": 21.282062054965696,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1330.8,
      "mem_peak_rss_mb": 1330.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016625298223918585,
      "val_kl": 0.04375111311674118,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04348885640501976,
      "epoch_sec": 31.594120979309082,
      "ms_per_step": 21.289838934844393,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1352.5,
      "mem_peak_rss_mb": 1352.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.015961868230750933,
      "val_kl": 0.04939593747258186,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04928397014737129,
      "epoch_sec": 31.690610885620117,
      "ms_per_step": 21.354859087345094,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1375.4,
      "mem_peak_rss_mb": 1375.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016359899387203853,
      "val_kl": 0.04685697332024574,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046762943267822266,
      "epoch_sec": 31.564887762069702,
      "ms_per_step": 21.27014000139468,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1397.7,
      "mem_peak_rss_mb": 1397.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015160784658409754,
      "val_kl": 0.05017895996570587,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.050032708793878555,
      "epoch_sec": 31.579433917999268,
      "ms_per_step": 21.279941993260962,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1420.7,
      "mem_peak_rss_mb": 1420.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014757055474071211,
      "val_kl": 0.052078090608119965,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051698893308639526,
      "epoch_sec": 31.674907207489014,
      "ms_per_step": 21.34427709399529,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1444.2,
      "mem_peak_rss_mb": 1444.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014734108597186515,
      "val_kl": 0.046451278030872345,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046386267989873886,
      "epoch_sec": 31.700008153915405,
      "ms_per_step": 21.361191478379652,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1466.8,
      "mem_peak_rss_mb": 1466.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014331993532432252,
      "val_kl": 0.048677220940589905,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04858332499861717,
      "epoch_sec": 31.67089819908142,
      "ms_per_step": 21.341575605850014,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1489.8,
      "mem_peak_rss_mb": 1489.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013658811820000486,
      "val_kl": 0.04648397117853165,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04617482051253319,
      "epoch_sec": 31.685903787612915,
      "ms_per_step": 21.351687188418406,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1512.4,
      "mem_peak_rss_mb": 1512.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013364588827043703,
      "val_kl": 0.04670894145965576,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04652917757630348,
      "epoch_sec": 31.59658718109131,
      "ms_per_step": 21.291500795883632,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1534.7,
      "mem_peak_rss_mb": 1534.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012991437798815696,
      "val_kl": 0.04895982891321182,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.048873644322156906,
      "epoch_sec": 31.508748769760132,
      "ms_per_step": 21.23231049175211,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1557.4,
      "mem_peak_rss_mb": 1557.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013158278390430307,
      "val_kl": 0.048410430550575256,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04813532903790474,
      "epoch_sec": 31.62978196144104,
      "ms_per_step": 21.31386924625407,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1580.2,
      "mem_peak_rss_mb": 1580.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012220704320408832,
      "val_kl": 0.051492203027009964,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05142713338136673,
      "epoch_sec": 31.628607988357544,
      "ms_per_step": 21.31307815927058,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1602.6,
      "mem_peak_rss_mb": 1602.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011529016323869792,
      "val_kl": 0.04690691456198692,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046711839735507965,
      "epoch_sec": 31.634818077087402,
      "ms_per_step": 21.31726285518019,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1625.0,
      "mem_peak_rss_mb": 1625.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011717583288317011,
      "val_kl": 0.04832937568426132,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04789330065250397,
      "epoch_sec": 31.617929935455322,
      "ms_per_step": 21.305882705832428,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1651.2,
      "mem_peak_rss_mb": 1651.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.01164232200091841,
      "val_kl": 0.049337610602378845,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0491410456597805,
      "epoch_sec": 31.719658851623535,
      "ms_per_step": 21.374433188425563,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1674.1,
      "mem_peak_rss_mb": 1674.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01113614577291084,
      "val_kl": 0.048077475279569626,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04787931591272354,
      "epoch_sec": 31.71729588508606,
      "ms_per_step": 21.372840892915136,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1696.9,
      "mem_peak_rss_mb": 1696.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011483860972246821,
      "val_kl": 0.049344975501298904,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.049135081470012665,
      "epoch_sec": 31.783246755599976,
      "ms_per_step": 21.417282180323433,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1719.5,
      "mem_peak_rss_mb": 1719.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011724870614626215,
      "val_kl": 0.05191078409552574,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051649414002895355,
      "epoch_sec": 31.69428300857544,
      "ms_per_step": 21.35733356373008,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0395238995552063,
      "best_epoch": 15,
      "mem_rss_mb": 1741.1,
      "mem_peak_rss_mb": 1741.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1441.528793811798,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1741 MB; peak mps_driver_allocated 95 MB"
  },
  "model": {
    "name": "soffritto[full-chrom](enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_soffritto_9f_plain_s43",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "num_windows": null,
  "full_chrom_rows": {
    "train": {
      "1": 4509,
      "2": 4631,
      "3": 3794,
      "4": 3716,
      "5": 3451,
      "7": 3074,
      "8": 2803,
      "10": 2615,
      "11": 2607,
      "12": 2588,
      "13": 1921,
      "14": 1715,
      "15": 1531,
      "16": 1569,
      "17": 1552,
      "18": 1478,
      "19": 1082,
      "20": 1219,
      "21": 687,
      "22": 682
    },
    "val": {
      "6": 3342
    },
    "test": {
      "9": 2204
    }
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 9f (no HiC) seed 43: best val(chr6) full-chrom KL 0.03952 at epoch 15 (45/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.03843 (Sp 0.9313), window-matched test KL 0.03837; reload_delta=0.00e+00

