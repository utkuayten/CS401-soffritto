# Run mh_soffritto_9f_plain_s44

- **created_at:** 2026-12-23T22:05:44+03:00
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
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_soffritto_9f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.09502 | 0.05332 | nan | 32.7 | 22.0 |
| 2 | 0.05341 | 0.04924 | nan | 31.4 | 21.1 |
| 3 | 0.04805 | 0.06174 | nan | 31.4 | 21.1 |
| 4 | 0.04345 | 0.05563 | nan | 31.4 | 21.1 |
| 5 | 0.04280 | 0.04267 | nan | 31.4 | 21.2 |
| 6 | 0.04002 | 0.04207 | nan | 31.4 | 21.2 |
| 7 | 0.03867 | 0.04308 | nan | 31.4 | 21.2 |
| 8 | 0.03746 | 0.04664 | nan | 31.3 | 21.1 |
| 9 | 0.03500 | 0.04615 | nan | 31.4 | 21.2 |
| 10 | 0.03388 | 0.04237 | nan | 31.4 | 21.2 |
| 11 | 0.03315 | 0.04364 | nan | 31.4 | 21.2 |
| 12 | 0.03158 | 0.04022 | nan | 31.3 | 21.1 |
| 13 | 0.03057 | 0.04361 | nan | 31.5 | 21.2 |
| 14 | 0.02957 | 0.05103 | nan | 31.5 | 21.2 |
| 15 | 0.02899 | 0.04859 | nan | 31.5 | 21.2 |
| 16 | 0.02716 | 0.04563 | nan | 31.4 | 21.2 |
| 17 | 0.02712 | 0.04428 | nan | 31.6 | 21.3 |
| 18 | 0.02568 | 0.04390 | nan | 31.6 | 21.3 |
| 19 | 0.02483 | 0.04563 | nan | 31.6 | 21.3 |
| 20 | 0.02333 | 0.05019 | nan | 31.6 | 21.3 |
| 21 | 0.02280 | 0.04438 | nan | 31.5 | 21.2 |
| 22 | 0.02170 | 0.04565 | nan | 31.6 | 21.3 |
| 23 | 0.02090 | 0.04741 | nan | 31.6 | 21.3 |
| 24 | 0.01992 | 0.05311 | nan | 31.6 | 21.3 |
| 25 | 0.01884 | 0.05715 | nan | 31.5 | 21.2 |
| 26 | 0.01822 | 0.04787 | nan | 31.8 | 21.4 |
| 27 | 0.01729 | 0.05179 | nan | 31.7 | 21.4 |
| 28 | 0.01707 | 0.04989 | nan | 31.6 | 21.3 |
| 29 | 0.01648 | 0.05352 | nan | 31.6 | 21.3 |
| 30 | 0.01581 | 0.05011 | nan | 31.6 | 21.3 |
| 31 | 0.01526 | 0.04785 | nan | 31.6 | 21.3 |
| 32 | 0.01497 | 0.05452 | nan | 31.7 | 21.3 |
| 33 | 0.01520 | 0.05446 | nan | 31.7 | 21.4 |
| 34 | 0.01360 | 0.04903 | nan | 31.7 | 21.4 |
| 35 | 0.01372 | 0.04682 | nan | 31.6 | 21.3 |
| 36 | 0.01324 | 0.05566 | nan | 31.6 | 21.3 |
| 37 | 0.01367 | 0.04587 | nan | 31.6 | 21.3 |
| 38 | 0.01203 | 0.04794 | nan | 31.7 | 21.3 |
| 39 | 0.01201 | 0.04684 | nan | 31.8 | 21.4 |
| 40 | 0.01199 | 0.05058 | nan | 31.7 | 21.4 |
| 41 | 0.01203 | 0.04941 | nan | 31.7 | 21.4 |
| 42 | 0.01212 | 0.04824 | nan | 31.7 | 21.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.040219493210315704,
    "best_epoch": 12,
    "epochs_run": 42,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.040219497708983455,
      "MAE": 0.010151977861452124,
      "MSE": 0.000264107964593626,
      "RMSE": 0.01625139885036442,
      "SpearmanR": 0.9390089331882557,
      "Wasserstein": 0.43659659552632196,
      "KSstat": 0.2885996409335727,
      "KL_batchmean_rows": 0.040219493210315704
    },
    "val_window_matched": {
      "KL": 0.04011895952383605,
      "MAE": 0.01013406676472779,
      "MSE": 0.00026426055502295657,
      "RMSE": 0.016256092858462533,
      "SpearmanR": 0.9390749106074361,
      "Wasserstein": 0.4349843337854887,
      "KSstat": 0.28946374622356497,
      "KL_batchmean_rows": 0.04011896252632141
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.042140983405897746,
      "MAE": 0.010193079443798393,
      "MSE": 0.00026996611186704716,
      "RMSE": 0.016430645509749372,
      "SpearmanR": 0.9260293807999992,
      "Wasserstein": 0.4539921305795734,
      "KSstat": 0.28122164246823955,
      "KL_batchmean_rows": 0.042140983045101166
    },
    "test_window_matched": {
      "KL": 0.04224061551179681,
      "MAE": 0.010183437210361137,
      "MSE": 0.00027045170340988324,
      "RMSE": 0.0164454158782891,
      "SpearmanR": 0.9257969316766573,
      "Wasserstein": 0.4536200197993185,
      "KSstat": 0.28107734806629836,
      "KL_batchmean_rows": 0.04224061220884323
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.040219497708983455,
          "MAE": 0.010151977861452124,
          "MSE": 0.000264107964593626,
          "RMSE": 0.01625139885036442,
          "SpearmanR": 0.9390089331882557,
          "Wasserstein": 0.43659659552632196,
          "KSstat": 0.2885996409335727,
          "KL_batchmean_rows": 0.040219493210315704
        },
        "window_matched": {
          "KL": 0.04011895952383605,
          "MAE": 0.01013406676472779,
          "MSE": 0.00026426055502295657,
          "RMSE": 0.016256092858462533,
          "SpearmanR": 0.9390749106074361,
          "Wasserstein": 0.4349843337854887,
          "KSstat": 0.28946374622356497,
          "KL_batchmean_rows": 0.04011896252632141
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.042140983405897746,
          "MAE": 0.010193079443798393,
          "MSE": 0.00026996611186704716,
          "RMSE": 0.016430645509749372,
          "SpearmanR": 0.9260293807999992,
          "Wasserstein": 0.4539921305795734,
          "KSstat": 0.28122164246823955,
          "KL_batchmean_rows": 0.042140983045101166
        },
        "window_matched": {
          "KL": 0.04224061551179681,
          "MAE": 0.010183437210361137,
          "MSE": 0.00027045170340988324,
          "RMSE": 0.0164454158782891,
          "SpearmanR": 0.9257969316766573,
          "Wasserstein": 0.4536200197993185,
          "KSstat": 0.28107734806629836,
          "KL_batchmean_rows": 0.04224061220884323
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0950162550506259,
      "val_kl": 0.05332190543413162,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05344678834080696,
      "epoch_sec": 32.6634259223938,
      "ms_per_step": 22.010394826410916,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05332190543413162,
      "best_epoch": 1,
      "mem_rss_mb": 692.2,
      "mem_peak_rss_mb": 692.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05340646759179991,
      "val_kl": 0.049242112785577774,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04919097200036049,
      "epoch_sec": 31.352516174316406,
      "ms_per_step": 21.127032462477363,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "mem_rss_mb": 769.4,
      "mem_peak_rss_mb": 769.4,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04805395571794389,
      "val_kl": 0.06174013763666153,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.061979006975889206,
      "epoch_sec": 31.363744020462036,
      "ms_per_step": 21.13459839653776,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "mem_rss_mb": 793.0,
      "mem_peak_rss_mb": 793.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04344828614195047,
      "val_kl": 0.05563206598162651,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.055885687470436096,
      "epoch_sec": 31.37039828300476,
      "ms_per_step": 21.139082400946606,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.049242112785577774,
      "best_epoch": 2,
      "mem_rss_mb": 817.2,
      "mem_peak_rss_mb": 817.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.042797359974515184,
      "val_kl": 0.0426718033850193,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04262266680598259,
      "epoch_sec": 31.402456760406494,
      "ms_per_step": 21.160685148521896,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0426718033850193,
      "best_epoch": 5,
      "mem_rss_mb": 839.9,
      "mem_peak_rss_mb": 839.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.040015899456079265,
      "val_kl": 0.04206607863306999,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04209806025028229,
      "epoch_sec": 31.404475927352905,
      "ms_per_step": 21.162045773148858,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 864.7,
      "mem_peak_rss_mb": 864.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03867094452456959,
      "val_kl": 0.043083447962999344,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04300945624709129,
      "epoch_sec": 31.40392804145813,
      "ms_per_step": 21.161676577801973,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 889.0,
      "mem_peak_rss_mb": 889.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03746476729561113,
      "val_kl": 0.04664440080523491,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04672430083155632,
      "epoch_sec": 31.320570945739746,
      "ms_per_step": 21.105506028126513,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 911.5,
      "mem_peak_rss_mb": 911.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03500223881583771,
      "val_kl": 0.04615022614598274,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04615059122443199,
      "epoch_sec": 31.43064594268799,
      "ms_per_step": 21.17968055437196,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 935.5,
      "mem_peak_rss_mb": 935.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03388408578289814,
      "val_kl": 0.04237396642565727,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04232523590326309,
      "epoch_sec": 31.449915170669556,
      "ms_per_step": 21.19266520934606,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 959.0,
      "mem_peak_rss_mb": 959.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03314567825682693,
      "val_kl": 0.04364050179719925,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043583761900663376,
      "epoch_sec": 31.420390129089355,
      "ms_per_step": 21.172769628766414,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04206607863306999,
      "best_epoch": 6,
      "mem_rss_mb": 980.8,
      "mem_peak_rss_mb": 980.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03157959487613424,
      "val_kl": 0.040219493210315704,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04011896252632141,
      "epoch_sec": 31.27617120742798,
      "ms_per_step": 21.075587066999987,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1003.7,
      "mem_peak_rss_mb": 1003.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03057179329076274,
      "val_kl": 0.04360990226268768,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04359317943453789,
      "epoch_sec": 31.464677810668945,
      "ms_per_step": 21.202613079965598,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1025.7,
      "mem_peak_rss_mb": 1025.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029571421959658988,
      "val_kl": 0.05103374645113945,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05086947977542877,
      "epoch_sec": 31.46597719192505,
      "ms_per_step": 21.203488673803943,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1048.5,
      "mem_peak_rss_mb": 1048.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.02899138410060346,
      "val_kl": 0.04858706146478653,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04866430163383484,
      "epoch_sec": 31.48146891593933,
      "ms_per_step": 21.21392784092947,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1070.7,
      "mem_peak_rss_mb": 1070.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.027162529952050374,
      "val_kl": 0.045627061277627945,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04553457722067833,
      "epoch_sec": 31.406687021255493,
      "ms_per_step": 21.163535728608824,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1093.4,
      "mem_peak_rss_mb": 1093.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027115349214557005,
      "val_kl": 0.04428490996360779,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04400494322180748,
      "epoch_sec": 31.584293842315674,
      "ms_per_step": 21.28321687487579,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1115.4,
      "mem_peak_rss_mb": 1115.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025684239580698116,
      "val_kl": 0.043903447687625885,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04383311793208122,
      "epoch_sec": 31.59831714630127,
      "ms_per_step": 21.29266654063428,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1138.5,
      "mem_peak_rss_mb": 1138.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024829059615026763,
      "val_kl": 0.045631833374500275,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045525845140218735,
      "epoch_sec": 31.617452144622803,
      "ms_per_step": 21.305560744354988,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1161.2,
      "mem_peak_rss_mb": 1161.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023334816424615903,
      "val_kl": 0.050188228487968445,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05015020817518234,
      "epoch_sec": 31.630258083343506,
      "ms_per_step": 21.31419008311557,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1184.0,
      "mem_peak_rss_mb": 1184.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02280271356559087,
      "val_kl": 0.04438344016671181,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04424355551600456,
      "epoch_sec": 31.49409794807434,
      "ms_per_step": 21.2224379704005,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1207.9,
      "mem_peak_rss_mb": 1207.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021695113603101723,
      "val_kl": 0.04564931243658066,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0455164797604084,
      "epoch_sec": 31.6054470539093,
      "ms_per_step": 21.29747106058578,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1229.8,
      "mem_peak_rss_mb": 1229.8,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020903411799033832,
      "val_kl": 0.04741227254271507,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.047149498015642166,
      "epoch_sec": 31.60788917541504,
      "ms_per_step": 21.29911669502361,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1251.8,
      "mem_peak_rss_mb": 1251.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019915299079457886,
      "val_kl": 0.053111620247364044,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.052967239171266556,
      "epoch_sec": 31.61910390853882,
      "ms_per_step": 21.306673792815914,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1274.3,
      "mem_peak_rss_mb": 1274.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018837193871131305,
      "val_kl": 0.057152509689331055,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05693137273192406,
      "epoch_sec": 31.47628402709961,
      "ms_per_step": 21.210433980525345,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1297.4,
      "mem_peak_rss_mb": 1297.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018223637719952033,
      "val_kl": 0.047872018069028854,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04762697219848633,
      "epoch_sec": 31.79874324798584,
      "ms_per_step": 21.42772456063736,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1319.6,
      "mem_peak_rss_mb": 1319.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017289731178507173,
      "val_kl": 0.0517921969294548,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05161139741539955,
      "epoch_sec": 31.726953268051147,
      "ms_per_step": 21.379348563376784,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1342.4,
      "mem_peak_rss_mb": 1342.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017071035761171735,
      "val_kl": 0.04988571256399155,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04961692914366722,
      "epoch_sec": 31.57604694366455,
      "ms_per_step": 21.27765966554215,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1364.2,
      "mem_peak_rss_mb": 1364.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01648171886393746,
      "val_kl": 0.053522683680057526,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05338861420750618,
      "epoch_sec": 31.579788208007812,
      "ms_per_step": 21.280180733158904,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1386.1,
      "mem_peak_rss_mb": 1386.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015810936816023052,
      "val_kl": 0.0501074343919754,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04974370822310448,
      "epoch_sec": 31.566199779510498,
      "ms_per_step": 21.271024110182275,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1409.7,
      "mem_peak_rss_mb": 1409.7,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015258620968991391,
      "val_kl": 0.04785435274243355,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04761989042162895,
      "epoch_sec": 31.557075023651123,
      "ms_per_step": 21.26487535286464,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1431.9,
      "mem_peak_rss_mb": 1431.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014972081181799258,
      "val_kl": 0.05451873689889908,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.054236818104982376,
      "epoch_sec": 31.68154501914978,
      "ms_per_step": 21.348750012904166,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1454.5,
      "mem_peak_rss_mb": 1454.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01520345433556218,
      "val_kl": 0.0544649176299572,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.054372429847717285,
      "epoch_sec": 31.694842100143433,
      "ms_per_step": 21.3577103100697,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1476.6,
      "mem_peak_rss_mb": 1476.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013595793169675534,
      "val_kl": 0.04903268814086914,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.048617806285619736,
      "epoch_sec": 31.69267988204956,
      "ms_per_step": 21.35625328979081,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1499.7,
      "mem_peak_rss_mb": 1499.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.0137155904439118,
      "val_kl": 0.046820104122161865,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04655000939965248,
      "epoch_sec": 31.6245539188385,
      "ms_per_step": 21.310346306494946,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1521.1,
      "mem_peak_rss_mb": 1521.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013236204777316839,
      "val_kl": 0.05566248297691345,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05549302697181702,
      "epoch_sec": 31.610734939575195,
      "ms_per_step": 21.301034325859295,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1543.7,
      "mem_peak_rss_mb": 1543.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.013667047462553098,
      "val_kl": 0.045867253094911575,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04561818391084671,
      "epoch_sec": 31.64456295967102,
      "ms_per_step": 21.323829487648936,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1566.2,
      "mem_peak_rss_mb": 1566.2,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012028384309225038,
      "val_kl": 0.04793601110577583,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04778774455189705,
      "epoch_sec": 31.66143774986267,
      "ms_per_step": 21.335200640069186,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1588.9,
      "mem_peak_rss_mb": 1588.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012008354935461684,
      "val_kl": 0.04684123024344444,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04651067033410072,
      "epoch_sec": 31.790937900543213,
      "ms_per_step": 21.422464892549336,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1610.4,
      "mem_peak_rss_mb": 1610.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01198704162271008,
      "val_kl": 0.0505833700299263,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.050173964351415634,
      "epoch_sec": 31.747376203536987,
      "ms_per_step": 21.393110649283685,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1633.8,
      "mem_peak_rss_mb": 1633.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.012033544773764315,
      "val_kl": 0.04941068962216377,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0491635836660862,
      "epoch_sec": 31.745135068893433,
      "ms_per_step": 21.391600450736814,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1656.1,
      "mem_peak_rss_mb": 1656.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012121433928118363,
      "val_kl": 0.04824383556842804,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.048010945320129395,
      "epoch_sec": 31.746453046798706,
      "ms_per_step": 21.39248857600991,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.040219493210315704,
      "best_epoch": 12,
      "mem_rss_mb": 1678.2,
      "mem_peak_rss_mb": 1678.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1345.0868818759918,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1678 MB; peak mps_driver_allocated 95 MB"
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
  "run_id": "mh_soffritto_9f_plain_s44",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 9f (no HiC) seed 44: best val(chr6) full-chrom KL 0.04022 at epoch 12 (42/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.04214 (Sp 0.9260), window-matched test KL 0.04224; reload_delta=0.00e+00

