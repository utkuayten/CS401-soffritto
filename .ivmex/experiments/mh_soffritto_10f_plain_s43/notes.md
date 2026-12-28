# Run mh_soffritto_10f_plain_s43

- **created_at:** 2026-12-23T22:29:43+03:00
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
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_soffritto_10f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.10056 | 0.05131 | nan | 32.4 | 21.9 |
| 2 | 0.05426 | 0.05704 | nan | 31.5 | 21.2 |
| 3 | 0.04851 | 0.05148 | nan | 31.5 | 21.2 |
| 4 | 0.04482 | 0.04405 | nan | 31.4 | 21.2 |
| 5 | 0.04204 | 0.04415 | nan | 31.6 | 21.3 |
| 6 | 0.04009 | 0.04500 | nan | 31.4 | 21.2 |
| 7 | 0.03850 | 0.04237 | nan | 31.3 | 21.1 |
| 8 | 0.03723 | 0.04303 | nan | 31.3 | 21.1 |
| 9 | 0.03495 | 0.04980 | nan | 31.4 | 21.1 |
| 10 | 0.03489 | 0.04603 | nan | 31.4 | 21.1 |
| 11 | 0.03330 | 0.04221 | nan | 31.4 | 21.2 |
| 12 | 0.03242 | 0.04150 | nan | 31.4 | 21.2 |
| 13 | 0.03207 | 0.04220 | nan | 31.4 | 21.2 |
| 14 | 0.03036 | 0.04227 | nan | 31.4 | 21.2 |
| 15 | 0.02890 | 0.03775 | nan | 31.4 | 21.2 |
| 16 | 0.02831 | 0.04033 | nan | 31.4 | 21.2 |
| 17 | 0.02751 | 0.04496 | nan | 31.4 | 21.2 |
| 18 | 0.02702 | 0.04380 | nan | 31.4 | 21.2 |
| 19 | 0.02475 | 0.04362 | nan | 31.4 | 21.2 |
| 20 | 0.02393 | 0.04316 | nan | 31.4 | 21.2 |
| 21 | 0.02288 | 0.04319 | nan | 31.5 | 21.2 |
| 22 | 0.02195 | 0.04705 | nan | 31.4 | 21.2 |
| 23 | 0.02073 | 0.04388 | nan | 31.6 | 21.3 |
| 24 | 0.02011 | 0.04065 | nan | 31.6 | 21.3 |
| 25 | 0.01967 | 0.04505 | nan | 31.8 | 21.4 |
| 26 | 0.01864 | 0.04770 | nan | 31.6 | 21.3 |
| 27 | 0.01802 | 0.04663 | nan | 31.4 | 21.1 |
| 28 | 0.01719 | 0.04650 | nan | 31.4 | 21.2 |
| 29 | 0.01679 | 0.05405 | nan | 31.6 | 21.3 |
| 30 | 0.01621 | 0.04304 | nan | 31.5 | 21.2 |
| 31 | 0.01568 | 0.04635 | nan | 31.5 | 21.2 |
| 32 | 0.01507 | 0.04906 | nan | 31.5 | 21.2 |
| 33 | 0.01540 | 0.05030 | nan | 31.5 | 21.2 |
| 34 | 0.01433 | 0.04485 | nan | 31.5 | 21.2 |
| 35 | 0.01391 | 0.04725 | nan | 31.4 | 21.2 |
| 36 | 0.01326 | 0.04561 | nan | 31.6 | 21.3 |
| 37 | 0.01300 | 0.04989 | nan | 31.6 | 21.3 |
| 38 | 0.01346 | 0.04628 | nan | 31.7 | 21.3 |
| 39 | 0.01239 | 0.04604 | nan | 31.5 | 21.2 |
| 40 | 0.01183 | 0.04490 | nan | 31.5 | 21.3 |
| 41 | 0.01198 | 0.04895 | nan | 31.4 | 21.2 |
| 42 | 0.01211 | 0.05087 | nan | 31.4 | 21.2 |
| 43 | 0.01132 | 0.05299 | nan | 31.5 | 21.2 |
| 44 | 0.01080 | 0.04587 | nan | 31.5 | 21.2 |
| 45 | 0.01180 | 0.04760 | nan | 31.3 | 21.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.03774629533290863,
    "best_epoch": 15,
    "epochs_run": 45,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.037746296340159836,
      "MAE": 0.00986448902588517,
      "MSE": 0.00024388152960668185,
      "RMSE": 0.015616706746516112,
      "SpearmanR": 0.9417890717309563,
      "Wasserstein": 0.4223618126879768,
      "KSstat": 0.28469105326152006,
      "KL_batchmean_rows": 0.03774629533290863
    },
    "val_window_matched": {
      "KL": 0.037670418516958855,
      "MAE": 0.009852064608180824,
      "MSE": 0.0002441466887310979,
      "RMSE": 0.015625194038190307,
      "SpearmanR": 0.9418575421018213,
      "Wasserstein": 0.42125829371542545,
      "KSstat": 0.28555513595166165,
      "KL_batchmean_rows": 0.03767041862010956
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.03957494986029378,
      "MAE": 0.009893150361356438,
      "MSE": 0.00025228675304134467,
      "RMSE": 0.01588353717033283,
      "SpearmanR": 0.932704797847415,
      "Wasserstein": 0.43379964439108093,
      "KSstat": 0.2779038112522686,
      "KL_batchmean_rows": 0.03957495093345642
    },
    "test_window_matched": {
      "KL": 0.03963084642776366,
      "MAE": 0.009894276609777559,
      "MSE": 0.0002527890838779025,
      "RMSE": 0.01589934224670639,
      "SpearmanR": 0.9325100396788413,
      "Wasserstein": 0.43379490380474994,
      "KSstat": 0.2781710405156538,
      "KL_batchmean_rows": 0.03963084891438484
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.037746296340159836,
          "MAE": 0.00986448902588517,
          "MSE": 0.00024388152960668185,
          "RMSE": 0.015616706746516112,
          "SpearmanR": 0.9417890717309563,
          "Wasserstein": 0.4223618126879768,
          "KSstat": 0.28469105326152006,
          "KL_batchmean_rows": 0.03774629533290863
        },
        "window_matched": {
          "KL": 0.037670418516958855,
          "MAE": 0.009852064608180824,
          "MSE": 0.0002441466887310979,
          "RMSE": 0.015625194038190307,
          "SpearmanR": 0.9418575421018213,
          "Wasserstein": 0.42125829371542545,
          "KSstat": 0.28555513595166165,
          "KL_batchmean_rows": 0.03767041862010956
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.03957494986029378,
          "MAE": 0.009893150361356438,
          "MSE": 0.00025228675304134467,
          "RMSE": 0.01588353717033283,
          "SpearmanR": 0.932704797847415,
          "Wasserstein": 0.43379964439108093,
          "KSstat": 0.2779038112522686,
          "KL_batchmean_rows": 0.03957495093345642
        },
        "window_matched": {
          "KL": 0.03963084642776366,
          "MAE": 0.009894276609777559,
          "MSE": 0.0002527890838779025,
          "RMSE": 0.01589934224670639,
          "SpearmanR": 0.9325100396788413,
          "Wasserstein": 0.43379490380474994,
          "KSstat": 0.2781710405156538,
          "KL_batchmean_rows": 0.03963084891438484
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.10056196483755615,
      "val_kl": 0.05131123960018158,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051314543932676315,
      "epoch_sec": 32.44477605819702,
      "ms_per_step": 21.863056642989907,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "mem_rss_mb": 671.6,
      "mem_peak_rss_mb": 671.6,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.054263652101138427,
      "val_kl": 0.057043999433517456,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.057209864258766174,
      "epoch_sec": 31.45247507095337,
      "ms_per_step": 21.19439020953731,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "mem_rss_mb": 747.9,
      "mem_peak_rss_mb": 747.9,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04850585908766227,
      "val_kl": 0.05148299038410187,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05135909095406532,
      "epoch_sec": 31.4997079372406,
      "ms_per_step": 21.22621828655027,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05131123960018158,
      "best_epoch": 1,
      "mem_rss_mb": 770.7,
      "mem_peak_rss_mb": 770.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.044822876660332266,
      "val_kl": 0.044054027646780014,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04398299381136894,
      "epoch_sec": 31.44149112701416,
      "ms_per_step": 21.18698863006345,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "mem_rss_mb": 796.8,
      "mem_peak_rss_mb": 796.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.04204485416107054,
      "val_kl": 0.04415363073348999,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04418063908815384,
      "epoch_sec": 31.571304082870483,
      "ms_per_step": 21.27446366770248,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "mem_rss_mb": 819.7,
      "mem_peak_rss_mb": 819.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.04008859304874049,
      "val_kl": 0.04500052332878113,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04508928954601288,
      "epoch_sec": 31.43000602722168,
      "ms_per_step": 21.179249344489,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.044054027646780014,
      "best_epoch": 4,
      "mem_rss_mb": 849.2,
      "mem_peak_rss_mb": 849.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03849779300865875,
      "val_kl": 0.042367491871118546,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04227966070175171,
      "epoch_sec": 31.339921236038208,
      "ms_per_step": 21.118545307303375,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "mem_rss_mb": 872.6,
      "mem_peak_rss_mb": 872.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.03722911712333177,
      "val_kl": 0.043026868253946304,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04300480708479881,
      "epoch_sec": 31.335862159729004,
      "ms_per_step": 21.11581008067992,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "mem_rss_mb": 895.0,
      "mem_peak_rss_mb": 895.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.034954500058857176,
      "val_kl": 0.04980349913239479,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04958001524209976,
      "epoch_sec": 31.35681915283203,
      "ms_per_step": 21.129932043687354,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "mem_rss_mb": 918.2,
      "mem_peak_rss_mb": 918.2,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03488712055630088,
      "val_kl": 0.046026863157749176,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0460239015519619,
      "epoch_sec": 31.37944197654724,
      "ms_per_step": 21.145176534061484,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042367491871118546,
      "best_epoch": 7,
      "mem_rss_mb": 941.3,
      "mem_peak_rss_mb": 941.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03329884129172119,
      "val_kl": 0.04220682382583618,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042117539793252945,
      "epoch_sec": 31.434575080871582,
      "ms_per_step": 21.182328221611577,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04220682382583618,
      "best_epoch": 11,
      "mem_rss_mb": 964.4,
      "mem_peak_rss_mb": 964.4,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.032422907337952465,
      "val_kl": 0.04149896651506424,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0414675772190094,
      "epoch_sec": 31.419248342514038,
      "ms_per_step": 21.172000230804606,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "mem_rss_mb": 987.0,
      "mem_peak_rss_mb": 987.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03207307147627923,
      "val_kl": 0.04219597950577736,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042033612728118896,
      "epoch_sec": 31.446505308151245,
      "ms_per_step": 21.190367458322942,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "mem_rss_mb": 1008.5,
      "mem_peak_rss_mb": 1008.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.030364833915543267,
      "val_kl": 0.042268816381692886,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0421920120716095,
      "epoch_sec": 31.44123387336731,
      "ms_per_step": 21.1868152785494,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.04149896651506424,
      "best_epoch": 12,
      "mem_rss_mb": 1030.5,
      "mem_peak_rss_mb": 1030.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.028895616920609764,
      "val_kl": 0.03774629533290863,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.03767041862010956,
      "epoch_sec": 31.44017720222473,
      "ms_per_step": 21.18610323600049,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1054.1,
      "mem_peak_rss_mb": 1054.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02830997305895743,
      "val_kl": 0.04033295065164566,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04029404744505882,
      "epoch_sec": 31.404558181762695,
      "ms_per_step": 21.162101200648717,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1076.8,
      "mem_peak_rss_mb": 1076.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.027511058988915905,
      "val_kl": 0.04495706409215927,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044828202575445175,
      "epoch_sec": 31.445446014404297,
      "ms_per_step": 21.189653648520416,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1098.2,
      "mem_peak_rss_mb": 1098.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.02702177396105432,
      "val_kl": 0.04380316287279129,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04370942339301109,
      "epoch_sec": 31.413394927978516,
      "ms_per_step": 21.16805588138714,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1123.0,
      "mem_peak_rss_mb": 1123.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.024751816177119444,
      "val_kl": 0.04362135007977486,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04355486109852791,
      "epoch_sec": 31.430148124694824,
      "ms_per_step": 21.17934509750325,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1145.5,
      "mem_peak_rss_mb": 1145.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023931578341146512,
      "val_kl": 0.04316304251551628,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04311135411262512,
      "epoch_sec": 31.417891025543213,
      "ms_per_step": 21.17108559672723,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1168.1,
      "mem_peak_rss_mb": 1168.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022882498321524374,
      "val_kl": 0.043186575174331665,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04302539676427841,
      "epoch_sec": 31.499197959899902,
      "ms_per_step": 21.22587463605115,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1191.1,
      "mem_peak_rss_mb": 1191.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021948022488477038,
      "val_kl": 0.04704737663269043,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046917788684368134,
      "epoch_sec": 31.44257092475891,
      "ms_per_step": 21.187716256576085,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1213.7,
      "mem_peak_rss_mb": 1213.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020734349573834552,
      "val_kl": 0.04388059675693512,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04370717331767082,
      "epoch_sec": 31.587936878204346,
      "ms_per_step": 21.285671750811552,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1235.8,
      "mem_peak_rss_mb": 1235.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02010568659610213,
      "val_kl": 0.04065301641821861,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04051500931382179,
      "epoch_sec": 31.581547021865845,
      "ms_per_step": 21.281365917699357,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1258.4,
      "mem_peak_rss_mb": 1258.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.019671468834519066,
      "val_kl": 0.045046497136354446,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04470492899417877,
      "epoch_sec": 31.759931325912476,
      "ms_per_step": 21.401570974334554,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1280.4,
      "mem_peak_rss_mb": 1280.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.01864273240825271,
      "val_kl": 0.047702908515930176,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0475931391119957,
      "epoch_sec": 31.58030605316162,
      "ms_per_step": 21.280529685418884,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1303.5,
      "mem_peak_rss_mb": 1303.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.018017629088771133,
      "val_kl": 0.04662704095244408,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046497754752635956,
      "epoch_sec": 31.36253809928894,
      "ms_per_step": 21.133785781192007,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1326.3,
      "mem_peak_rss_mb": 1326.3,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.017192512135312133,
      "val_kl": 0.046504855155944824,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046430494636297226,
      "epoch_sec": 31.440832138061523,
      "ms_per_step": 21.186544567426903,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1347.9,
      "mem_peak_rss_mb": 1347.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.016793072104481967,
      "val_kl": 0.05405469983816147,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.053794022649526596,
      "epoch_sec": 31.56875491142273,
      "ms_per_step": 21.27274589718513,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1370.4,
      "mem_peak_rss_mb": 1370.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.016206643969052664,
      "val_kl": 0.043038398027420044,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04282095655798912,
      "epoch_sec": 31.50472378730774,
      "ms_per_step": 21.2295982394257,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1392.0,
      "mem_peak_rss_mb": 1392.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.015679454019197025,
      "val_kl": 0.04634683206677437,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046148184686899185,
      "epoch_sec": 31.462554931640625,
      "ms_per_step": 21.20118256849099,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1414.5,
      "mem_peak_rss_mb": 1414.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.015074927945056507,
      "val_kl": 0.049064792692661285,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.049013905227184296,
      "epoch_sec": 31.493181228637695,
      "ms_per_step": 21.221820234931062,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1437.9,
      "mem_peak_rss_mb": 1437.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.01539765285395244,
      "val_kl": 0.05029500648379326,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05023816600441933,
      "epoch_sec": 31.474896907806396,
      "ms_per_step": 21.209499264020483,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1460.5,
      "mem_peak_rss_mb": 1460.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.014332613654205588,
      "val_kl": 0.04485461115837097,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044713299721479416,
      "epoch_sec": 31.454548120498657,
      "ms_per_step": 21.195787143193165,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1482.7,
      "mem_peak_rss_mb": 1482.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013908208676803872,
      "val_kl": 0.04724648967385292,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04712119698524475,
      "epoch_sec": 31.425758838653564,
      "ms_per_step": 21.176387357583266,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1505.2,
      "mem_peak_rss_mb": 1505.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013259655788644895,
      "val_kl": 0.04561061039566994,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045494113117456436,
      "epoch_sec": 31.61451530456543,
      "ms_per_step": 21.30358174162091,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1527.2,
      "mem_peak_rss_mb": 1527.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.01300068824543874,
      "val_kl": 0.04989005997776985,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04993700981140137,
      "epoch_sec": 31.59117293357849,
      "ms_per_step": 21.28785238111758,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1549.0,
      "mem_peak_rss_mb": 1549.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013459394408511335,
      "val_kl": 0.04628080502152443,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04618598520755768,
      "epoch_sec": 31.66705012321472,
      "ms_per_step": 21.338982562813154,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1571.8,
      "mem_peak_rss_mb": 1571.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.012392033841107127,
      "val_kl": 0.04603584110736847,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04593353718519211,
      "epoch_sec": 31.501737117767334,
      "ms_per_step": 21.227585658872865,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1594.5,
      "mem_peak_rss_mb": 1594.5,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.011831228443143379,
      "val_kl": 0.044896673411130905,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04479356110095978,
      "epoch_sec": 31.546121835708618,
      "ms_per_step": 21.25749449845594,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1616.7,
      "mem_peak_rss_mb": 1616.7,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011979588217556273,
      "val_kl": 0.04895230755209923,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04881706461310387,
      "epoch_sec": 31.441179752349854,
      "ms_per_step": 21.18677880886109,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1638.2,
      "mem_peak_rss_mb": 1638.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.012109086451136335,
      "val_kl": 0.05086500570178032,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05089578777551651,
      "epoch_sec": 31.406041860580444,
      "ms_per_step": 21.163100984218627,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1660.8,
      "mem_peak_rss_mb": 1660.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 43,
      "train_kl": 0.011323821127540058,
      "val_kl": 0.052991338074207306,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05306224152445793,
      "epoch_sec": 31.455196380615234,
      "ms_per_step": 21.196223976155817,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1682.9,
      "mem_peak_rss_mb": 1682.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 44,
      "train_kl": 0.010798576373046336,
      "val_kl": 0.045874882489442825,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04579520225524902,
      "epoch_sec": 31.4570529460907,
      "ms_per_step": 21.19747503105842,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1705.7,
      "mem_peak_rss_mb": 1705.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 45,
      "train_kl": 0.011801858968966262,
      "val_kl": 0.047601450234651566,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.047656167298555374,
      "epoch_sec": 31.33425807952881,
      "ms_per_step": 21.11472916410297,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.03774629533290863,
      "best_epoch": 15,
      "mem_rss_mb": 1729.0,
      "mem_peak_rss_mb": 1729.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1436.2263097763062,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1729 MB; peak mps_driver_allocated 95 MB"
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
  "run_id": "mh_soffritto_10f_plain_s43",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_10f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 10f (HiC) seed 43: best val(chr6) full-chrom KL 0.03775 at epoch 15 (45/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.03957 (Sp 0.9327), window-matched test KL 0.03963; reload_delta=0.00e+00

