# Run mh_soffritto_10f_plain_s44

- **created_at:** 2026-12-23T22:54:15+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train Soffritto BiLSTM from scratch (10 features) for H1; select on val chr6 full-chromosome KL, single test eval on chr9.

## What was run

- architecture: `soffritto`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"hidden_dim": 64, "num_layers": 4}`
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_soffritto_10f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.10256 | 0.05367 | nan | 32.3 | 21.7 |
| 2 | 0.05415 | 0.05757 | nan | 31.2 | 21.0 |
| 3 | 0.04957 | 0.06419 | nan | 31.5 | 21.2 |
| 4 | 0.04463 | 0.05139 | nan | 31.4 | 21.2 |
| 5 | 0.04382 | 0.04508 | nan | 31.3 | 21.1 |
| 6 | 0.04094 | 0.04375 | nan | 31.3 | 21.1 |
| 7 | 0.04006 | 0.04145 | nan | 31.3 | 21.1 |
| 8 | 0.03749 | 0.04089 | nan | 31.3 | 21.1 |
| 9 | 0.03560 | 0.04242 | nan | 31.4 | 21.1 |
| 10 | 0.03449 | 0.04281 | nan | 31.4 | 21.1 |
| 11 | 0.03390 | 0.04179 | nan | 31.4 | 21.1 |
| 12 | 0.03232 | 0.03976 | nan | 31.4 | 21.1 |
| 13 | 0.03166 | 0.04260 | nan | 31.4 | 21.2 |
| 14 | 0.03041 | 0.04863 | nan | 31.4 | 21.2 |
| 15 | 0.02976 | 0.04710 | nan | 31.4 | 21.2 |
| 16 | 0.02796 | 0.03951 | nan | 31.4 | 21.2 |
| 17 | 0.02751 | 0.04431 | nan | 31.4 | 21.2 |
| 18 | 0.02612 | 0.04180 | nan | 31.4 | 21.2 |
| 19 | 0.02515 | 0.04355 | nan | 31.4 | 21.2 |
| 20 | 0.02413 | 0.04063 | nan | 31.5 | 21.2 |
| 21 | 0.02276 | 0.04449 | nan | 31.4 | 21.2 |
| 22 | 0.02205 | 0.04427 | nan | 31.4 | 21.2 |
| 23 | 0.02144 | 0.04147 | nan | 31.5 | 21.2 |
| 24 | 0.02040 | 0.04688 | nan | 31.5 | 21.2 |
| 25 | 0.01948 | 0.04339 | nan | 31.5 | 21.2 |
| 26 | 0.01822 | 0.04356 | nan | 31.4 | 21.2 |
| 27 | 0.01785 | 0.04587 | nan | 31.6 | 21.3 |
| 28 | 0.01721 | 0.04611 | nan | 31.5 | 21.2 |
| 29 | 0.01641 | 0.04474 | nan | 31.6 | 21.3 |
| 30 | 0.01588 | 0.04361 | nan | 31.6 | 21.3 |
| 31 | 0.01575 | 0.04696 | nan | 31.6 | 21.3 |
| 32 | 0.01528 | 0.04501 | nan | 31.5 | 21.2 |
| 33 | 0.01515 | 0.04352 | nan | 31.6 | 21.3 |
| 34 | 0.01359 | 0.04488 | nan | 31.7 | 21.4 |
| 35 | 0.01353 | 0.04734 | nan | 31.6 | 21.3 |
| 36 | 0.01356 | 0.04471 | nan | 31.6 | 21.3 |
| 37 | 0.01284 | 0.04695 | nan | 31.7 | 21.3 |
| 38 | 0.01223 | 0.04849 | nan | 31.6 | 21.3 |
| 39 | 0.01302 | 0.04859 | nan | 31.7 | 21.4 |
| 40 | 0.01200 | 0.04753 | nan | 31.7 | 21.4 |
| 41 | 0.01187 | 0.04983 | nan | 31.6 | 21.3 |
| 42 | 0.01183 | 0.04974 | nan | 31.6 | 21.3 |
| 43 | 0.01164 | 0.05169 | nan | 32.0 | 21.5 |
| 44 | 0.01141 | 0.04360 | nan | 31.8 | 21.4 |
| 45 | 0.01071 | 0.04509 | nan | 32.2 | 21.7 |
| 46 | 0.01086 | 0.05313 | nan | 31.6 | 21.3 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.03951377049088478,
    "best_epoch": 16,
    "epochs_run": 46,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03951376924610187,
      "MAE": 0.009909440251795373,
      "MSE": 0.0002535828456143798,
      "RMSE": 0.01592428477559918,
      "SpearmanR": 0.939886453882595,
      "Wasserstein": 0.42784917518575266,
      "KSstat": 0.28403650508677436,
      "KL_batchmean_rows": 0.03951377049088478
    },
    "val_window_matched": {
      "KL": 0.03927932786354085,
      "MAE": 0.009876665390366045,
      "MSE": 0.00025308296067118704,
      "RMSE": 0.01590858135319385,
      "SpearmanR": 0.9400063461372461,
      "Wasserstein": 0.425627247530544,
      "KSstat": 0.28485649546827796,
      "KL_batchmean_rows": 0.039279330521821976
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.03992767319577963,
      "MAE": 0.009888020227580854,
      "MSE": 0.0002518397607807061,
      "RMSE": 0.01586946000280747,
      "SpearmanR": 0.931144285168724,
      "Wasserstein": 0.43587969311176994,
      "KSstat": 0.2779605263157895,
      "KL_batchmean_rows": 0.03992767259478569
    },
    "test_window_matched": {
      "KL": 0.03999331693795752,
      "MAE": 0.009879934898650243,
      "MSE": 0.0002522362590994686,
      "RMSE": 0.01588194758521349,
      "SpearmanR": 0.9309567789398083,
      "Wasserstein": 0.4359556789920887,
      "KSstat": 0.2780271639042357,
      "KL_batchmean_rows": 0.03999331593513489
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.03951376924610187,
          "MAE": 0.009909440251795373,
          "MSE": 0.0002535828456143798,
          "RMSE": 0.01592428477559918,
          "SpearmanR": 0.939886453882595,
          "Wasserstein": 0.42784917518575266,
          "KSstat": 0.28403650508677436,
          "KL_batchmean_rows": 0.03951377049088478
        },
        "window_matched": {
          "KL": 0.03927932786354085,
          "MAE": 0.009876665390366045,
          "MSE": 0.00025308296067118704,
          "RMSE": 0.01590858135319385,
          "SpearmanR": 0.9400063461372461,
          "Wasserstein": 0.425627247530544,
          "KSstat": 0.28485649546827796,
          "KL_batchmean_rows": 0.039279330521821976
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.03992767319577963,
          "MAE": 0.009888020227580854,
          "MSE": 0.0002518397607807061,
          "RMSE": 0.01586946000280747,
          "SpearmanR": 0.931144285168724,
          "Wasserstein": 0.43587969311176994,
          "KSstat": 0.2779605263157895,
          "KL_batchmean_rows": 0.03992767259478569
        },
        "window_matched": {
          "KL": 0.03999331693795752,
          "MAE": 0.009879934898650243,
          "MSE": 0.0002522362590994686,
          "RMSE": 0.01588194758521349,
          "SpearmanR": 0.9309567789398083,
          "Wasserstein": 0.4359556789920887,
          "KSstat": 0.2780271639042357,
          "KL_batchmean_rows": 0.03999331593513489
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.1025600200942599,
      "val_kl": 0.053667351603507996,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05362897366285324,
      "epoch_sec": 32.27450680732727,
      "ms_per_step": 21.748319951029156,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "mem_rss_mb": 672.6,
      "mem_peak_rss_mb": 672.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05415221605072668,
      "val_kl": 0.05756690353155136,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0574762262403965,
      "epoch_sec": 31.186092138290405,
      "ms_per_step": 21.014886885640436,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "mem_rss_mb": 752.2,
      "mem_peak_rss_mb": 752.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04957018750062779,
      "val_kl": 0.06419097632169724,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06437015533447266,
      "epoch_sec": 31.491564750671387,
      "ms_per_step": 21.220730964064277,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.053667351603507996,
      "best_epoch": 1,
      "mem_rss_mb": 775.4,
      "mem_peak_rss_mb": 775.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04462559577777372,
      "val_kl": 0.051391467452049255,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051564864814281464,
      "epoch_sec": 31.44966697692871,
      "ms_per_step": 21.192497962889966,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.051391467452049255,
      "best_epoch": 4,
      "mem_rss_mb": 799.0,
      "mem_peak_rss_mb": 799.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.043821541874092304,
      "val_kl": 0.04508277773857117,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04491220414638519,
      "epoch_sec": 31.33743906021118,
      "ms_per_step": 21.116872682083006,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04508277773857117,
      "best_epoch": 5,
      "mem_rss_mb": 823.1,
      "mem_peak_rss_mb": 823.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.040937752799009845,
      "val_kl": 0.043751560151576996,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04370949789881706,
      "epoch_sec": 31.323904991149902,
      "ms_per_step": 21.107752689454113,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.043751560151576996,
      "best_epoch": 6,
      "mem_rss_mb": 850.7,
      "mem_peak_rss_mb": 850.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.040062379859113185,
      "val_kl": 0.04145307093858719,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04131205007433891,
      "epoch_sec": 31.346052885055542,
      "ms_per_step": 21.122677146263843,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04145307093858719,
      "best_epoch": 7,
      "mem_rss_mb": 873.9,
      "mem_peak_rss_mb": 873.9,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03748999244750147,
      "val_kl": 0.04089438542723656,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.040816135704517365,
      "epoch_sec": 31.254750967025757,
      "ms_per_step": 21.061152942739728,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "mem_rss_mb": 898.8,
      "mem_peak_rss_mb": 898.8,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03560044783186514,
      "val_kl": 0.042421579360961914,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042232923209667206,
      "epoch_sec": 31.359211921691895,
      "ms_per_step": 21.131544421625264,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "mem_rss_mb": 922.3,
      "mem_peak_rss_mb": 922.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03448814152341987,
      "val_kl": 0.04281247779726982,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042696304619312286,
      "epoch_sec": 31.367527961730957,
      "ms_per_step": 21.13714822219067,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "mem_rss_mb": 944.8,
      "mem_peak_rss_mb": 944.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03390185823474341,
      "val_kl": 0.0417906679213047,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04178199544548988,
      "epoch_sec": 31.368721961975098,
      "ms_per_step": 21.13795280456543,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04089438542723656,
      "best_epoch": 8,
      "mem_rss_mb": 965.7,
      "mem_peak_rss_mb": 965.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032317960623645114,
      "val_kl": 0.039758358150720596,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.03967984765768051,
      "epoch_sec": 31.38367772102356,
      "ms_per_step": 21.148030809315067,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "mem_rss_mb": 989.4,
      "mem_peak_rss_mb": 989.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03165512086685843,
      "val_kl": 0.04259634017944336,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04244673624634743,
      "epoch_sec": 31.430789947509766,
      "ms_per_step": 21.179777592661566,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "mem_rss_mb": 1012.2,
      "mem_peak_rss_mb": 1012.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.03040598492483976,
      "val_kl": 0.048634499311447144,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0484650544822216,
      "epoch_sec": 31.398101091384888,
      "ms_per_step": 21.157750061580114,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "mem_rss_mb": 1033.4,
      "mem_peak_rss_mb": 1033.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.029757719449755724,
      "val_kl": 0.0471024215221405,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.047189392149448395,
      "epoch_sec": 31.44113039970398,
      "ms_per_step": 21.186745552361174,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.039758358150720596,
      "best_epoch": 12,
      "mem_rss_mb": 1056.3,
      "mem_peak_rss_mb": 1056.3,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.027963301486411705,
      "val_kl": 0.03951377049088478,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.039279330521821976,
      "epoch_sec": 31.43705916404724,
      "ms_per_step": 21.184002132107306,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1078.4,
      "mem_peak_rss_mb": 1078.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027514749280837,
      "val_kl": 0.04430607333779335,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04422791302204132,
      "epoch_sec": 31.43600082397461,
      "ms_per_step": 21.18328896494246,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1100.5,
      "mem_peak_rss_mb": 1100.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02611659275236348,
      "val_kl": 0.04179798811674118,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0415603406727314,
      "epoch_sec": 31.40076184272766,
      "ms_per_step": 21.15954302070597,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1123.1,
      "mem_peak_rss_mb": 1123.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02514913259529675,
      "val_kl": 0.04354601725935936,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04327353835105896,
      "epoch_sec": 31.39351487159729,
      "ms_per_step": 21.154659616979306,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1147.1,
      "mem_peak_rss_mb": 1147.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024130684851454316,
      "val_kl": 0.040629178285598755,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04045907035470009,
      "epoch_sec": 31.478420972824097,
      "ms_per_step": 21.211873970905724,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1168.6,
      "mem_peak_rss_mb": 1168.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022763132704030194,
      "val_kl": 0.044491834938526154,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044167421758174896,
      "epoch_sec": 31.42967700958252,
      "ms_per_step": 21.179027634489568,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1190.9,
      "mem_peak_rss_mb": 1190.9,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.02205445572230095,
      "val_kl": 0.04427091404795647,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04406868666410446,
      "epoch_sec": 31.43419909477234,
      "ms_per_step": 21.18207486170643,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1213.3,
      "mem_peak_rss_mb": 1213.3,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.02144083077673196,
      "val_kl": 0.04147499427199364,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04102703928947449,
      "epoch_sec": 31.47414493560791,
      "ms_per_step": 21.208992544210183,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1236.6,
      "mem_peak_rss_mb": 1236.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.020403049177331253,
      "val_kl": 0.04688331112265587,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04640060290694237,
      "epoch_sec": 31.48002314567566,
      "ms_per_step": 21.212953602207318,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1258.7,
      "mem_peak_rss_mb": 1258.7,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019477552090700536,
      "val_kl": 0.04339413717389107,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043169502168893814,
      "epoch_sec": 31.455676078796387,
      "ms_per_step": 21.196547222908617,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1280.7,
      "mem_peak_rss_mb": 1280.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018219932934863264,
      "val_kl": 0.04356143996119499,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04333995655179024,
      "epoch_sec": 31.416078805923462,
      "ms_per_step": 21.169864424476728,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1303.0,
      "mem_peak_rss_mb": 1303.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01784675452604345,
      "val_kl": 0.045866239815950394,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045402057468891144,
      "epoch_sec": 31.558006048202515,
      "ms_per_step": 21.265502727899268,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1326.6,
      "mem_peak_rss_mb": 1326.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017212346630960777,
      "val_kl": 0.046111010015010834,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045796558260917664,
      "epoch_sec": 31.495296001434326,
      "ms_per_step": 21.223245283985396,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1348.8,
      "mem_peak_rss_mb": 1348.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016408901496520037,
      "val_kl": 0.044737618416547775,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04449900984764099,
      "epoch_sec": 31.61434578895569,
      "ms_per_step": 21.303467512773373,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1371.1,
      "mem_peak_rss_mb": 1371.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.01587509218954073,
      "val_kl": 0.043611492961645126,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04350942000746727,
      "epoch_sec": 31.556713342666626,
      "ms_per_step": 21.26463163252468,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1393.9,
      "mem_peak_rss_mb": 1393.9,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.01574869803591798,
      "val_kl": 0.046960607171058655,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04685989022254944,
      "epoch_sec": 31.61924386024475,
      "ms_per_step": 21.306768099895386,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1417.3,
      "mem_peak_rss_mb": 1417.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015284427108903329,
      "val_kl": 0.04501328989863396,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044808581471443176,
      "epoch_sec": 31.51348876953125,
      "ms_per_step": 21.23550456167874,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1440.1,
      "mem_peak_rss_mb": 1440.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01515446318807166,
      "val_kl": 0.043521586805582047,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04325418546795845,
      "epoch_sec": 31.632558822631836,
      "ms_per_step": 21.31574044651741,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1461.6,
      "mem_peak_rss_mb": 1461.6,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013589937074396199,
      "val_kl": 0.04487862065434456,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04473050683736801,
      "epoch_sec": 31.683826208114624,
      "ms_per_step": 21.350287202233574,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1484.0,
      "mem_peak_rss_mb": 1484.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013525175922679836,
      "val_kl": 0.04733895882964134,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04705148562788963,
      "epoch_sec": 31.610073804855347,
      "ms_per_step": 21.30058881728797,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1505.7,
      "mem_peak_rss_mb": 1505.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013560287512301292,
      "val_kl": 0.044714462012052536,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04445607587695122,
      "epoch_sec": 31.597846031188965,
      "ms_per_step": 21.292349077620596,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1529.2,
      "mem_peak_rss_mb": 1529.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012836393710635805,
      "val_kl": 0.04694773256778717,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04664434865117073,
      "epoch_sec": 31.680699825286865,
      "ms_per_step": 21.34818047526069,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1552.0,
      "mem_peak_rss_mb": 1552.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012232080238336133,
      "val_kl": 0.048486869782209396,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0483127161860466,
      "epoch_sec": 31.59827995300293,
      "ms_per_step": 21.29264147776478,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1573.9,
      "mem_peak_rss_mb": 1573.9,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.013024264092913592,
      "val_kl": 0.04859080910682678,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0484534427523613,
      "epoch_sec": 31.69853687286377,
      "ms_per_step": 21.360200049099575,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1596.5,
      "mem_peak_rss_mb": 1596.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012004596221309125,
      "val_kl": 0.04753291606903076,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04743899777531624,
      "epoch_sec": 31.68445372581482,
      "ms_per_step": 21.3507100578267,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1619.0,
      "mem_peak_rss_mb": 1619.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.0118704790525361,
      "val_kl": 0.0498281829059124,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04961997643113136,
      "epoch_sec": 31.607019186019897,
      "ms_per_step": 21.29853044880047,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1641.7,
      "mem_peak_rss_mb": 1641.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011829733081604305,
      "val_kl": 0.049738310277462006,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04943852126598358,
      "epoch_sec": 31.626907348632812,
      "ms_per_step": 21.31193217562858,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1663.5,
      "mem_peak_rss_mb": 1663.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01163593896813069,
      "val_kl": 0.051688943058252335,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051829081028699875,
      "epoch_sec": 31.957397937774658,
      "ms_per_step": 21.534634728958665,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1687.3,
      "mem_peak_rss_mb": 1687.3,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011408227898172517,
      "val_kl": 0.043602168560028076,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04353657364845276,
      "epoch_sec": 31.784906148910522,
      "ms_per_step": 21.4184003698858,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1330.8,
      "mem_peak_rss_mb": 1706.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010710845643166617,
      "val_kl": 0.04509410634636879,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04492443799972534,
      "epoch_sec": 32.15105986595154,
      "ms_per_step": 21.665134680560335,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1349.3,
      "mem_peak_rss_mb": 1706.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010864672451857326,
      "val_kl": 0.05312832444906235,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.053218867629766464,
      "epoch_sec": 31.57443356513977,
      "ms_per_step": 21.276572483247822,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03951377049088478,
      "best_epoch": 16,
      "mem_rss_mb": 1373.8,
      "mem_peak_rss_mb": 1706.2,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1469.739487171173,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1706 MB; peak mps_driver_allocated 95 MB"
  },
  "model": {
    "name": "soffritto[full-chrom](enc_in=10)",
    "params_total": 338960,
    "params_trainable": 338960,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_soffritto_10f_plain_s44",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 10f (HiC) seed 44: best val(chr6) full-chrom KL 0.03951 at epoch 16 (46/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.03993 (Sp 0.9311), window-matched test KL 0.03999; reload_delta=0.00e+00

