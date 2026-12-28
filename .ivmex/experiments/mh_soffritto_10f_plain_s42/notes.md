# Run mh_soffritto_10f_plain_s42

- **created_at:** 2026-12-23T09:41:23+03:00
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
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_soffritto_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.09533 | 0.06940 | nan | 28.6 | 19.2 |
| 2 | 0.05359 | 0.08967 | nan | 27.6 | 18.6 |
| 3 | 0.04983 | 0.06350 | nan | 27.7 | 18.7 |
| 4 | 0.04509 | 0.05508 | nan | 27.6 | 18.6 |
| 5 | 0.04260 | 0.04296 | nan | 27.7 | 18.7 |
| 6 | 0.03998 | 0.05264 | nan | 27.7 | 18.7 |
| 7 | 0.03927 | 0.05521 | nan | 27.7 | 18.7 |
| 8 | 0.03724 | 0.04648 | nan | 27.9 | 18.8 |
| 9 | 0.03582 | 0.04568 | nan | 28.2 | 19.0 |
| 10 | 0.03462 | 0.04521 | nan | 28.1 | 18.9 |
| 11 | 0.03339 | 0.04714 | nan | 28.2 | 19.0 |
| 12 | 0.03271 | 0.04675 | nan | 28.1 | 18.9 |
| 13 | 0.03118 | 0.04387 | nan | 28.1 | 18.9 |
| 14 | 0.02958 | 0.04368 | nan | 28.2 | 19.0 |
| 15 | 0.02899 | 0.03984 | nan | 28.3 | 19.1 |
| 16 | 0.02830 | 0.04090 | nan | 28.2 | 19.0 |
| 17 | 0.02704 | 0.03936 | nan | 28.1 | 19.0 |
| 18 | 0.02546 | 0.04457 | nan | 28.2 | 19.0 |
| 19 | 0.02483 | 0.04597 | nan | 28.1 | 18.9 |
| 20 | 0.02411 | 0.04332 | nan | 28.3 | 19.1 |
| 21 | 0.02307 | 0.05114 | nan | 28.3 | 19.0 |
| 22 | 0.02147 | 0.06041 | nan | 28.4 | 19.1 |
| 23 | 0.02031 | 0.04924 | nan | 25.9 | 17.5 |
| 24 | 0.01983 | 0.04277 | nan | 25.3 | 17.0 |
| 25 | 0.01868 | 0.04270 | nan | 25.4 | 17.1 |
| 26 | 0.01833 | 0.04415 | nan | 25.5 | 17.2 |
| 27 | 0.01700 | 0.04456 | nan | 25.3 | 17.1 |
| 28 | 0.01666 | 0.04723 | nan | 25.4 | 17.1 |
| 29 | 0.01637 | 0.04976 | nan | 25.4 | 17.1 |
| 30 | 0.01562 | 0.04629 | nan | 25.5 | 17.2 |
| 31 | 0.01569 | 0.04501 | nan | 25.3 | 17.1 |
| 32 | 0.01409 | 0.04552 | nan | 25.3 | 17.1 |
| 33 | 0.01430 | 0.04976 | nan | 25.5 | 17.2 |
| 34 | 0.01382 | 0.04348 | nan | 25.5 | 17.2 |
| 35 | 0.01296 | 0.05205 | nan | 25.6 | 17.3 |
| 36 | 0.01330 | 0.04607 | nan | 25.8 | 17.4 |
| 37 | 0.01280 | 0.04359 | nan | 26.1 | 17.6 |
| 38 | 0.01225 | 0.04631 | nan | 26.2 | 17.6 |
| 39 | 0.01214 | 0.04599 | nan | 26.2 | 17.7 |
| 40 | 0.01213 | 0.04441 | nan | 26.3 | 17.7 |
| 41 | 0.01152 | 0.04593 | nan | 26.3 | 17.7 |
| 42 | 0.01159 | 0.04376 | nan | 26.6 | 17.9 |
| 43 | 0.01094 | 0.05137 | nan | 26.7 | 18.0 |
| 44 | 0.01131 | 0.04816 | nan | 26.9 | 18.2 |
| 45 | 0.01072 | 0.04798 | nan | 26.9 | 18.1 |
| 46 | 0.01071 | 0.04329 | nan | 26.8 | 18.1 |
| 47 | 0.01023 | 0.04468 | nan | 26.9 | 18.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.03935740143060684,
    "best_epoch": 17,
    "epochs_run": 47,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0393574061560707,
      "MAE": 0.00998563736405518,
      "MSE": 0.0002563514475668823,
      "RMSE": 0.01601097896965961,
      "SpearmanR": 0.9389311814712783,
      "Wasserstein": 0.4297337896447771,
      "KSstat": 0.28403650508677436,
      "KL_batchmean_rows": 0.03935740143060684
    },
    "val_window_matched": {
      "KL": 0.03915762948578551,
      "MAE": 0.00995575731167915,
      "MSE": 0.00025598108614670686,
      "RMSE": 0.015999408931167015,
      "SpearmanR": 0.9390983265571664,
      "Wasserstein": 0.42764968908423256,
      "KSstat": 0.28470543806646526,
      "KL_batchmean_rows": 0.03915762901306152
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.0427000255237617,
      "MAE": 0.010097325240259306,
      "MSE": 0.0002743171756301574,
      "RMSE": 0.016562523226554503,
      "SpearmanR": 0.9288026866705188,
      "Wasserstein": 0.43657837146984074,
      "KSstat": 0.27719487295825773,
      "KL_batchmean_rows": 0.04270002990961075
    },
    "test_window_matched": {
      "KL": 0.042704615107562245,
      "MAE": 0.010089312772932043,
      "MSE": 0.00027424194557028623,
      "RMSE": 0.01656025197786212,
      "SpearmanR": 0.9287455778769078,
      "Wasserstein": 0.43609008119315235,
      "KSstat": 0.27750920810313073,
      "KL_batchmean_rows": 0.042704615741968155
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.0393574061560707,
          "MAE": 0.00998563736405518,
          "MSE": 0.0002563514475668823,
          "RMSE": 0.01601097896965961,
          "SpearmanR": 0.9389311814712783,
          "Wasserstein": 0.4297337896447771,
          "KSstat": 0.28403650508677436,
          "KL_batchmean_rows": 0.03935740143060684
        },
        "window_matched": {
          "KL": 0.03915762948578551,
          "MAE": 0.00995575731167915,
          "MSE": 0.00025598108614670686,
          "RMSE": 0.015999408931167015,
          "SpearmanR": 0.9390983265571664,
          "Wasserstein": 0.42764968908423256,
          "KSstat": 0.28470543806646526,
          "KL_batchmean_rows": 0.03915762901306152
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.0427000255237617,
          "MAE": 0.010097325240259306,
          "MSE": 0.0002743171756301574,
          "RMSE": 0.016562523226554503,
          "SpearmanR": 0.9288026866705188,
          "Wasserstein": 0.43657837146984074,
          "KSstat": 0.27719487295825773,
          "KL_batchmean_rows": 0.04270002990961075
        },
        "window_matched": {
          "KL": 0.042704615107562245,
          "MAE": 0.010089312772932043,
          "MSE": 0.00027424194557028623,
          "RMSE": 0.01656025197786212,
          "SpearmanR": 0.9287455778769078,
          "Wasserstein": 0.43609008119315235,
          "KSstat": 0.27750920810313073,
          "KL_batchmean_rows": 0.042704615741968155
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09533423851762254,
      "val_kl": 0.06940215826034546,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06923287361860275,
      "epoch_sec": 28.5532009601593,
      "ms_per_step": 19.24070145563295,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06940215826034546,
      "best_epoch": 1,
      "mem_rss_mb": 696.4,
      "mem_peak_rss_mb": 696.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.053585998027775056,
      "val_kl": 0.08967448770999908,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0900750532746315,
      "epoch_sec": 27.576547145843506,
      "ms_per_step": 18.582578939247647,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06940215826034546,
      "best_epoch": 1,
      "mem_rss_mb": 778.8,
      "mem_peak_rss_mb": 778.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04983280171085983,
      "val_kl": 0.06349658221006393,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06359948217868805,
      "epoch_sec": 27.68848419189453,
      "ms_per_step": 18.658008215562354,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06349658221006393,
      "best_epoch": 3,
      "mem_rss_mb": 801.7,
      "mem_peak_rss_mb": 801.7,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04508560969276589,
      "val_kl": 0.0550805926322937,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05496515333652496,
      "epoch_sec": 27.5796799659729,
      "ms_per_step": 18.584690004024864,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0550805926322937,
      "best_epoch": 4,
      "mem_rss_mb": 826.6,
      "mem_peak_rss_mb": 826.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04259549236921997,
      "val_kl": 0.04296114295721054,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043034009635448456,
      "epoch_sec": 27.70167899131775,
      "ms_per_step": 18.66689958983676,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 847.8,
      "mem_peak_rss_mb": 847.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.0399798041597199,
      "val_kl": 0.05264217406511307,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05245345085859299,
      "epoch_sec": 27.70309281349182,
      "ms_per_step": 18.667852300196646,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 871.7,
      "mem_peak_rss_mb": 871.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03927194646805276,
      "val_kl": 0.055210746824741364,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.055372025817632675,
      "epoch_sec": 27.73595905303955,
      "ms_per_step": 18.68999936188649,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 896.2,
      "mem_peak_rss_mb": 896.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03724229915821258,
      "val_kl": 0.04648468270897865,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04620005935430527,
      "epoch_sec": 27.905582189559937,
      "ms_per_step": 18.804300666819366,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 920.1,
      "mem_peak_rss_mb": 920.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.03581964637982249,
      "val_kl": 0.04568082466721535,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045615825802087784,
      "epoch_sec": 28.2244930267334,
      "ms_per_step": 19.01920015278531,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 942.8,
      "mem_peak_rss_mb": 942.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03461938838752417,
      "val_kl": 0.04520943760871887,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04523399472236633,
      "epoch_sec": 28.05664587020874,
      "ms_per_step": 18.90609559987112,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 966.5,
      "mem_peak_rss_mb": 966.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03338894962416489,
      "val_kl": 0.04713510349392891,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04721149429678917,
      "epoch_sec": 28.242214918136597,
      "ms_per_step": 19.03114212812439,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 989.5,
      "mem_peak_rss_mb": 989.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.03271290757174459,
      "val_kl": 0.046748820692300797,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04686916247010231,
      "epoch_sec": 28.093843936920166,
      "ms_per_step": 18.93116168256076,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 1012.2,
      "mem_peak_rss_mb": 1012.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.031183384742243376,
      "val_kl": 0.04387112334370613,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043651264160871506,
      "epoch_sec": 28.083328008651733,
      "ms_per_step": 18.924075477528124,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 1034.7,
      "mem_peak_rss_mb": 1034.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029579736231736115,
      "val_kl": 0.04368245601654053,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043604642152786255,
      "epoch_sec": 28.15601897239685,
      "ms_per_step": 18.973058606736423,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04296114295721054,
      "best_epoch": 5,
      "mem_rss_mb": 1058.0,
      "mem_peak_rss_mb": 1058.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028985999459608645,
      "val_kl": 0.03983646258711815,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.03971642255783081,
      "epoch_sec": 28.328728914260864,
      "ms_per_step": 19.08943996917848,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03983646258711815,
      "best_epoch": 15,
      "mem_rss_mb": 1080.8,
      "mem_peak_rss_mb": 1080.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.028299104501732505,
      "val_kl": 0.040904536843299866,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.040866486728191376,
      "epoch_sec": 28.232866048812866,
      "ms_per_step": 19.024842350952067,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03983646258711815,
      "best_epoch": 15,
      "mem_rss_mb": 1103.4,
      "mem_peak_rss_mb": 1103.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027043243205993432,
      "val_kl": 0.03935740143060684,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.03915762901306152,
      "epoch_sec": 28.135577917099,
      "ms_per_step": 18.95928431071361,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1126.4,
      "mem_peak_rss_mb": 1126.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025459653443826592,
      "val_kl": 0.0445743091404438,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04452311992645264,
      "epoch_sec": 28.188575983047485,
      "ms_per_step": 18.994997293158683,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1150.0,
      "mem_peak_rss_mb": 1150.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.02482824172104129,
      "val_kl": 0.045971617102622986,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04561466723680496,
      "epoch_sec": 28.105787992477417,
      "ms_per_step": 18.939210237518473,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1174.3,
      "mem_peak_rss_mb": 1174.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.024114587062221228,
      "val_kl": 0.04332340881228447,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04329017549753189,
      "epoch_sec": 28.29354500770569,
      "ms_per_step": 19.065731137267985,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1198.3,
      "mem_peak_rss_mb": 1198.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.023066984353831824,
      "val_kl": 0.05114496871829033,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05118595436215401,
      "epoch_sec": 28.268024682998657,
      "ms_per_step": 19.048534152964056,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1220.6,
      "mem_peak_rss_mb": 1220.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021471946008290752,
      "val_kl": 0.06041457876563072,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05988207086920738,
      "epoch_sec": 28.360961198806763,
      "ms_per_step": 19.111159837470865,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1243.3,
      "mem_peak_rss_mb": 1243.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020312906704190004,
      "val_kl": 0.049242716282606125,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04921027645468712,
      "epoch_sec": 25.948277950286865,
      "ms_per_step": 17.485362500193304,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1266.0,
      "mem_peak_rss_mb": 1266.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.019834068760980005,
      "val_kl": 0.04277179017663002,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042436253279447556,
      "epoch_sec": 25.284370183944702,
      "ms_per_step": 17.037985299154112,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1290.0,
      "mem_peak_rss_mb": 1290.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018684760445843995,
      "val_kl": 0.04269517958164215,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04241231456398964,
      "epoch_sec": 25.3869149684906,
      "ms_per_step": 17.107085558282076,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1313.2,
      "mem_peak_rss_mb": 1313.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.018330994719802485,
      "val_kl": 0.04415412247180939,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043831050395965576,
      "epoch_sec": 25.481532335281372,
      "ms_per_step": 17.170843891699036,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1336.0,
      "mem_peak_rss_mb": 1336.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.017004229182774347,
      "val_kl": 0.04455984756350517,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044402532279491425,
      "epoch_sec": 25.326455116271973,
      "ms_per_step": 17.066344417973028,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1358.2,
      "mem_peak_rss_mb": 1358.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016656254703111315,
      "val_kl": 0.0472254604101181,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04711590334773064,
      "epoch_sec": 25.402716159820557,
      "ms_per_step": 17.117733261334607,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1380.9,
      "mem_peak_rss_mb": 1380.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01636539625077419,
      "val_kl": 0.04975593835115433,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.049614325165748596,
      "epoch_sec": 25.443989038467407,
      "ms_per_step": 17.145545174169413,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1403.5,
      "mem_peak_rss_mb": 1403.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015624857457038873,
      "val_kl": 0.04628732055425644,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04607497900724411,
      "epoch_sec": 25.47694683074951,
      "ms_per_step": 17.16775392907649,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1426.1,
      "mem_peak_rss_mb": 1426.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015685539607558658,
      "val_kl": 0.045007940381765366,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0450107716023922,
      "epoch_sec": 25.339648962020874,
      "ms_per_step": 17.075235149609753,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1449.6,
      "mem_peak_rss_mb": 1449.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014086855104742,
      "val_kl": 0.045515961945056915,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0454331636428833,
      "epoch_sec": 25.30774235725403,
      "ms_per_step": 17.053734742084924,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1472.0,
      "mem_peak_rss_mb": 1472.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014299886180223218,
      "val_kl": 0.049756307154893875,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0497564822435379,
      "epoch_sec": 25.548498153686523,
      "ms_per_step": 17.215969106257766,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1494.5,
      "mem_peak_rss_mb": 1494.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013818254631083599,
      "val_kl": 0.04347923770546913,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043364476412534714,
      "epoch_sec": 25.459820985794067,
      "ms_per_step": 17.156213602287107,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1517.8,
      "mem_peak_rss_mb": 1517.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.012961241702053067,
      "val_kl": 0.05205473303794861,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05208897963166237,
      "epoch_sec": 25.61645007133484,
      "ms_per_step": 17.261758808177117,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1539.9,
      "mem_peak_rss_mb": 1539.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013303938618490005,
      "val_kl": 0.046071138232946396,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045963067561388016,
      "epoch_sec": 25.833141088485718,
      "ms_per_step": 17.40777701380439,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1562.7,
      "mem_peak_rss_mb": 1562.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012795654845520517,
      "val_kl": 0.0435943678021431,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04330774396657944,
      "epoch_sec": 26.09448218345642,
      "ms_per_step": 17.583882872949072,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1585.3,
      "mem_peak_rss_mb": 1585.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.012249645181041255,
      "val_kl": 0.046309713274240494,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046190716326236725,
      "epoch_sec": 26.16990900039673,
      "ms_per_step": 17.634709569000492,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1608.4,
      "mem_peak_rss_mb": 1608.4,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012139627328202085,
      "val_kl": 0.04598626121878624,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045899342745542526,
      "epoch_sec": 26.20454502105713,
      "ms_per_step": 17.658049205564105,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1631.0,
      "mem_peak_rss_mb": 1631.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.012129528592056451,
      "val_kl": 0.0444137342274189,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04436395689845085,
      "epoch_sec": 26.327064037322998,
      "ms_per_step": 17.740609189570755,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1652.7,
      "mem_peak_rss_mb": 1652.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011522830338532282,
      "val_kl": 0.04593275487422943,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04575033113360405,
      "epoch_sec": 26.315521240234375,
      "ms_per_step": 17.732831024416694,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1675.2,
      "mem_peak_rss_mb": 1675.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011591747105033651,
      "val_kl": 0.04376331716775894,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04365935176610947,
      "epoch_sec": 26.601521968841553,
      "ms_per_step": 17.925553887359538,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1698.7,
      "mem_peak_rss_mb": 1698.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 43,
      "train_kl": 0.010944173530271599,
      "val_kl": 0.0513659343123436,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05135262757539749,
      "epoch_sec": 26.745712757110596,
      "ms_per_step": 18.022717491314417,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1722.4,
      "mem_peak_rss_mb": 1722.4,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011307657729154059,
      "val_kl": 0.048159826546907425,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04802975431084633,
      "epoch_sec": 26.939141273498535,
      "ms_per_step": 18.153060157344026,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1744.9,
      "mem_peak_rss_mb": 1744.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010716522858008306,
      "val_kl": 0.047975439578294754,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.047683145850896835,
      "epoch_sec": 26.907704830169678,
      "ms_per_step": 18.1318765701952,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1767.3,
      "mem_peak_rss_mb": 1767.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010710195235876555,
      "val_kl": 0.043291155248880386,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043180640786886215,
      "epoch_sec": 26.796430826187134,
      "ms_per_step": 18.05689408772718,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1789.6,
      "mem_peak_rss_mb": 1789.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010230778741561652,
      "val_kl": 0.044680263847112656,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04460260272026062,
      "epoch_sec": 26.929158926010132,
      "ms_per_step": 18.14633350809308,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03935740143060684,
      "best_epoch": 17,
      "mem_rss_mb": 1812.2,
      "mem_peak_rss_mb": 1812.2,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1286.4233767986298,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1812 MB; peak mps_driver_allocated 95 MB"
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
  "run_id": "mh_soffritto_10f_plain_s42",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 10f (HiC) seed 42: best val(chr6) full-chrom KL 0.03936 at epoch 17 (47/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.04270 (Sp 0.9288), window-matched test KL 0.04270; reload_delta=0.00e+00

