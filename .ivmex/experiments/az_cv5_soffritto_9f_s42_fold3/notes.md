# Run az_cv5_soffritto_9f_s42_fold3

- **created_at:** 2026-12-27T18:38:18+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Soffritto 5-fold chromosome CV — fold 3 (held-out train chroms [4, 8, 14, 20])

## What was run

- model: `{"name": "soffritto_cv5_fold3(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "fold_train=[1, 2, 3, 5, 7, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22] (held_out=[4, 8, 14, 20]) val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto", "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30, "min_delta": 1e-05, "n_folds": 5, "val_chroms": [6], "test_chroms": [9], "seed": 42, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "no_record": false, "notes": "5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).", "tags": ["h1", "soffritto", "cv5", "option2"], "prefix": "az_cv5_soffritto_9f_s42", "folds": [[2, 12, 15, 22], [1, 11, 17, 21], [3, 10, 13, 19], [4, 8, 14, 20], [5, 7, 16, 18]], "fold_run_ids": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "fold_dirs": ["/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold0", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold1", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold2", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3", "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold4"], "fold": 3, "held_out_chroms": [4, 8, 14, 20], "fold_train_chroms": [1, 2, 3, 5, 7, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22]}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: 1142.6151008605957 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 2173 MB; peak mps_driver 180 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.06, "used_gb": 6.74, "percent": 68.4}}`

## Eval protocol

fold scaler fit on fold-train chroms only; select/early-stop on val chr6; test chr9 once at fold end

## Training history

| epoch | train_kl | val_kl | epoch_sec | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|
| 1 | 0.10651 | 0.05629 | 24.63 | 179.6 | 1952 |
| 2 | 0.05785 | 0.05581 | 23.43 | 179.6 | 1971 |
| 3 | 0.05128 | 0.05095 | 23.89 | 179.6 | 1989 |
| 4 | 0.04792 | 0.04733 | 24.75 | 179.6 | 2007 |
| 5 | 0.04430 | 0.05991 | 25.07 | 179.6 | 2019 |
| 6 | 0.04248 | 0.05521 | 24.85 | 179.6 | 2025 |
| 7 | 0.04003 | 0.05271 | 25.01 | 179.6 | 2042 |
| 8 | 0.03927 | 0.04603 | 25.6 | 179.6 | 2060 |
| 9 | 0.03677 | 0.05279 | 25.53 | 179.6 | 2072 |
| 10 | 0.03585 | 0.04894 | 25.15 | 179.6 | 2082 |
| 11 | 0.03476 | 0.04448 | 25.34 | 179.6 | 2090 |
| 12 | 0.03384 | 0.04389 | 26 | 179.6 | 2077 |
| 13 | 0.03222 | 0.04823 | 25.77 | 179.6 | 2095 |
| 14 | 0.03141 | 0.05719 | 25.76 | 179.6 | 2112 |
| 15 | 0.03004 | 0.04311 | 25.53 | 179.6 | 2062 |
| 16 | 0.02869 | 0.04562 | 24.87 | 179.6 | 2080 |
| 17 | 0.02766 | 0.04524 | 25.07 | 179.6 | 2096 |
| 18 | 0.02706 | 0.05684 | 25.4 | 179.6 | 2111 |
| 19 | 0.02546 | 0.04717 | 25.66 | 179.6 | 2129 |
| 20 | 0.02477 | 0.04995 | 24.76 | 179.6 | 2147 |
| 21 | 0.02413 | 0.04879 | 25.24 | 179.6 | 2154 |
| 22 | 0.02266 | 0.04700 | 25.36 | 179.6 | 2164 |
| 23 | 0.02153 | 0.05446 | 25.4 | 179.6 | 2151 |
| 24 | 0.02126 | 0.05029 | 25.51 | 179.6 | 2130 |
| 25 | 0.01922 | 0.05012 | 25.25 | 179.6 | 2126 |
| 26 | 0.01866 | 0.05193 | 24.51 | 179.6 | 2138 |
| 27 | 0.01799 | 0.04934 | 25.29 | 179.6 | 2144 |
| 28 | 0.01736 | 0.05194 | 25.09 | 179.6 | 2160 |
| 29 | 0.01707 | 0.04540 | 24.98 | 179.6 | 2173 |
| 30 | 0.01614 | 0.05056 | 25.08 | 179.6 | 2156 |
| 31 | 0.01552 | 0.04830 | 24.79 | 179.6 | 2146 |
| 32 | 0.01524 | 0.04827 | 24.98 | 179.6 | 2151 |
| 33 | 0.01436 | 0.05369 | 24.3 | 179.6 | 2135 |
| 34 | 0.01417 | 0.05566 | 24.37 | 179.6 | 2139 |
| 35 | 0.01392 | 0.04614 | 24.42 | 179.6 | 2078 |
| 36 | 0.01320 | 0.05328 | 24.94 | 179.6 | 2082 |
| 37 | 0.01320 | 0.05138 | 24.66 | 179.6 | 2076 |
| 38 | 0.01298 | 0.04695 | 24.28 | 179.6 | 2062 |
| 39 | 0.01276 | 0.04949 | 24.81 | 179.6 | 2058 |
| 40 | 0.01359 | 0.05641 | 23.83 | 179.6 | 2048 |
| 41 | 0.01150 | 0.04825 | 24.12 | 179.6 | 2054 |
| 42 | 0.01211 | 0.04929 | 24.49 | 179.6 | 2058 |
| 43 | 0.01161 | 0.04925 | 24.28 | 179.6 | 2007 |
| 44 | 0.01116 | 0.05253 | 24.78 | 179.6 | 1950 |
| 45 | 0.01080 | 0.04997 | 24.43 | 179.6 | 1968 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.04311399906873703,
    "best_epoch": 15,
    "epochs_run": 45,
    "epochs_cap": 200,
    "cap_binding": false,
    "val": {
      "KL": 0.04311399918809438,
      "MAE": 0.010367460843592347,
      "MSE": 0.00028050349617551374,
      "RMSE": 0.01674823859919346,
      "SpearmanR": 0.9347551088368781,
      "Wasserstein": 0.45033246443092395,
      "KSstat": 0.29306926989826454,
      "KL_batchmean_rows": 0.04311399906873703
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.04311399918809438,
          "MAE": 0.010367460843592347,
          "MSE": 0.00028050349617551374,
          "RMSE": 0.01674823859919346,
          "SpearmanR": 0.9347551088368781,
          "Wasserstein": 0.45033246443092395,
          "KSstat": 0.29306926989826454,
          "KL_batchmean_rows": 0.04311399906873703
        },
        "window_matched_kl": 0.042972631752491
      }
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.04349633327325911,
      "MAE": 0.010727595070921596,
      "MSE": 0.0002904934321258528,
      "RMSE": 0.01704386787457157,
      "SpearmanR": 0.9270426200152622,
      "Wasserstein": 0.4727620684615796,
      "KSstat": 0.2822708711433757,
      "KL_batchmean_rows": 0.04349633306264877
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.04349633327325911,
          "MAE": 0.010727595070921596,
          "MSE": 0.0002904934321258528,
          "RMSE": 0.01704386787457157,
          "SpearmanR": 0.9270426200152622,
          "Wasserstein": 0.4727620684615796,
          "KSstat": 0.2822708711433757,
          "KL_batchmean_rows": 0.04349633306264877
        },
        "window_matched_kl": 0.043489694595336914
      }
    },
    "fold": 3,
    "held_out_chroms": [
      4,
      8,
      14,
      20
    ],
    "fold_train_chroms": [
      1,
      2,
      3,
      5,
      7,
      10,
      11,
      12,
      13,
      15,
      16,
      17,
      18,
      19,
      21,
      22
    ]
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10650681182225279,
      "val_kl": 0.056287288665771484,
      "best_val_kl": 0.056287288665771484,
      "best_epoch": 1,
      "epoch_sec": 24.63243794441223,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1952.4
    },
    {
      "epoch": 2,
      "train_kl": 0.05785015025391499,
      "val_kl": 0.05581439658999443,
      "best_val_kl": 0.05581439658999443,
      "best_epoch": 2,
      "epoch_sec": 23.429623126983643,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1971.4
    },
    {
      "epoch": 3,
      "train_kl": 0.05128320760396853,
      "val_kl": 0.05095475912094116,
      "best_val_kl": 0.05095475912094116,
      "best_epoch": 3,
      "epoch_sec": 23.894747018814087,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1989.0
    },
    {
      "epoch": 4,
      "train_kl": 0.04792378573329296,
      "val_kl": 0.04733199626207352,
      "best_val_kl": 0.04733199626207352,
      "best_epoch": 4,
      "epoch_sec": 24.746191024780273,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2007.4
    },
    {
      "epoch": 5,
      "train_kl": 0.044295712581108586,
      "val_kl": 0.059905730187892914,
      "best_val_kl": 0.04733199626207352,
      "best_epoch": 4,
      "epoch_sec": 25.070495128631592,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2019.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04247959630918492,
      "val_kl": 0.0552135705947876,
      "best_val_kl": 0.04733199626207352,
      "best_epoch": 4,
      "epoch_sec": 24.849026918411255,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2024.6
    },
    {
      "epoch": 7,
      "train_kl": 0.040027329303029706,
      "val_kl": 0.05270503833889961,
      "best_val_kl": 0.04733199626207352,
      "best_epoch": 4,
      "epoch_sec": 25.008965253829956,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2042.4
    },
    {
      "epoch": 8,
      "train_kl": 0.039273072060184475,
      "val_kl": 0.04603054001927376,
      "best_val_kl": 0.04603054001927376,
      "best_epoch": 8,
      "epoch_sec": 25.597065925598145,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2059.5
    },
    {
      "epoch": 9,
      "train_kl": 0.036766642180023554,
      "val_kl": 0.05279466137290001,
      "best_val_kl": 0.04603054001927376,
      "best_epoch": 8,
      "epoch_sec": 25.529783010482788,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2072.1
    },
    {
      "epoch": 10,
      "train_kl": 0.035854726483025366,
      "val_kl": 0.048944443464279175,
      "best_val_kl": 0.04603054001927376,
      "best_epoch": 8,
      "epoch_sec": 25.15002989768982,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2082.1
    },
    {
      "epoch": 11,
      "train_kl": 0.03476453126582026,
      "val_kl": 0.044483695179224014,
      "best_val_kl": 0.044483695179224014,
      "best_epoch": 11,
      "epoch_sec": 25.342636108398438,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2089.5
    },
    {
      "epoch": 12,
      "train_kl": 0.033844765245904795,
      "val_kl": 0.04389125481247902,
      "best_val_kl": 0.04389125481247902,
      "best_epoch": 12,
      "epoch_sec": 26.004952907562256,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2077.4
    },
    {
      "epoch": 13,
      "train_kl": 0.032220640453238275,
      "val_kl": 0.04822539538145065,
      "best_val_kl": 0.04389125481247902,
      "best_epoch": 12,
      "epoch_sec": 25.77120566368103,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2095.1
    },
    {
      "epoch": 14,
      "train_kl": 0.03140740934315527,
      "val_kl": 0.057185105979442596,
      "best_val_kl": 0.04389125481247902,
      "best_epoch": 12,
      "epoch_sec": 25.759180068969727,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2112.5
    },
    {
      "epoch": 15,
      "train_kl": 0.030040444048416635,
      "val_kl": 0.04311399906873703,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.526286840438843,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2061.8
    },
    {
      "epoch": 16,
      "train_kl": 0.02869269973386975,
      "val_kl": 0.045622993260622025,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.86546301841736,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2080.5
    },
    {
      "epoch": 17,
      "train_kl": 0.0276627138754337,
      "val_kl": 0.04523762688040733,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.072951793670654,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2095.6
    },
    {
      "epoch": 18,
      "train_kl": 0.02705654503135568,
      "val_kl": 0.05684329941868782,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.397983074188232,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2111.3
    },
    {
      "epoch": 19,
      "train_kl": 0.025460254757775396,
      "val_kl": 0.04717225953936577,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.664684057235718,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2129.2
    },
    {
      "epoch": 20,
      "train_kl": 0.02476583685067647,
      "val_kl": 0.049945518374443054,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.756067991256714,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2147.1
    },
    {
      "epoch": 21,
      "train_kl": 0.02413273574438441,
      "val_kl": 0.04879417270421982,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.238224983215332,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2153.6
    },
    {
      "epoch": 22,
      "train_kl": 0.0226635481638641,
      "val_kl": 0.046997591853141785,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.362688064575195,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2164.5
    },
    {
      "epoch": 23,
      "train_kl": 0.02153099456451319,
      "val_kl": 0.05445822700858116,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.401417016983032,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2150.7
    },
    {
      "epoch": 24,
      "train_kl": 0.021256492594011155,
      "val_kl": 0.05028568208217621,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.505563020706177,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2130.5
    },
    {
      "epoch": 25,
      "train_kl": 0.019218979805924727,
      "val_kl": 0.05011969432234764,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.251138925552368,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2126.1
    },
    {
      "epoch": 26,
      "train_kl": 0.018663589357784328,
      "val_kl": 0.05192641541361809,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.507990837097168,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2138.4
    },
    {
      "epoch": 27,
      "train_kl": 0.017994719215834516,
      "val_kl": 0.04933933541178703,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.2875018119812,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2144.4
    },
    {
      "epoch": 28,
      "train_kl": 0.017359670210046186,
      "val_kl": 0.05193891003727913,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.08616280555725,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2159.5
    },
    {
      "epoch": 29,
      "train_kl": 0.017065351191735415,
      "val_kl": 0.04539664089679718,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.982319116592407,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2173.0
    },
    {
      "epoch": 30,
      "train_kl": 0.016137559940795014,
      "val_kl": 0.05056268349289894,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 25.077867031097412,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2155.5
    },
    {
      "epoch": 31,
      "train_kl": 0.01552331955753936,
      "val_kl": 0.04830198362469673,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.79374098777771,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2145.8
    },
    {
      "epoch": 32,
      "train_kl": 0.015241756523865169,
      "val_kl": 0.04826702922582626,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.98324203491211,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2151.2
    },
    {
      "epoch": 33,
      "train_kl": 0.014361527676834969,
      "val_kl": 0.053694140166044235,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.304086685180664,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2134.8
    },
    {
      "epoch": 34,
      "train_kl": 0.014165702521591004,
      "val_kl": 0.05566481873393059,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.371266841888428,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2139.4
    },
    {
      "epoch": 35,
      "train_kl": 0.013920605853331141,
      "val_kl": 0.046142011880874634,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.41968822479248,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2078.5
    },
    {
      "epoch": 36,
      "train_kl": 0.013204016401489292,
      "val_kl": 0.053278110921382904,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.937010049819946,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2081.9
    },
    {
      "epoch": 37,
      "train_kl": 0.013203897797674077,
      "val_kl": 0.051375292241573334,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.663205862045288,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2075.9
    },
    {
      "epoch": 38,
      "train_kl": 0.012977353538308332,
      "val_kl": 0.04694785550236702,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.276712894439697,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2062.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012760183471154521,
      "val_kl": 0.04949313402175903,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.80734896659851,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2058.2
    },
    {
      "epoch": 40,
      "train_kl": 0.013593427975228533,
      "val_kl": 0.05641018971800804,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 23.832762241363525,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2048.5
    },
    {
      "epoch": 41,
      "train_kl": 0.011504674356319017,
      "val_kl": 0.04824783280491829,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.116652965545654,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2053.7
    },
    {
      "epoch": 42,
      "train_kl": 0.012111154039410087,
      "val_kl": 0.04929414391517639,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.49428391456604,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2057.8
    },
    {
      "epoch": 43,
      "train_kl": 0.011607368950721671,
      "val_kl": 0.049247317016124725,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.284541130065918,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 2007.2
    },
    {
      "epoch": 44,
      "train_kl": 0.011156305339354173,
      "val_kl": 0.052525103092193604,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.776609182357788,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1950.2
    },
    {
      "epoch": 45,
      "train_kl": 0.010801084384780517,
      "val_kl": 0.049967795610427856,
      "best_val_kl": 0.04311399906873703,
      "best_epoch": 15,
      "epoch_sec": 24.428810119628906,
      "steps": 1186,
      "mem_mps_driver_mb": 179.6,
      "mem_rss_mb": 1967.5
    }
  ],
  "duration_seconds": 1142.6151008605957,
  "run_id": "az_cv5_soffritto_9f_s42_fold3",
  "arch": "soffritto_cv5_fold",
  "fold": 3,
  "n_features": 9,
  "hic_col": null,
  "seed": 42
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3/best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_fold3/train.log"
}
```

## Notes / caveats

5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).

## Conclusion

5-fold chrom CV fold 3 (held-out [4, 8, 14, 20], trained on 16 chroms): val chr6 KL 0.04311 (best 0.04311@ep15, 45 ep), test chr9 KL 0.04350

