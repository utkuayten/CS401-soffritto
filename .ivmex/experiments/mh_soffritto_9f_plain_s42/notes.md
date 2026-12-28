# Run mh_soffritto_9f_plain_s42

- **created_at:** 2026-12-23T09:19:55+03:00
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
- optimizer: AdamW lr=0.001 weight_decay=0.01 schedule=constant grad_clip=1.0; batch_size=32 epochs=200 patience=30 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch soffritto --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_soffritto_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/train.log`

## Eval protocol

Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence per chromosome in genomic order, zero initial hidden, full-chromosome forward for val chr[6] (all rows) and test chr[9] (all rows). Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] in chunks of 32 bins, hidden carried across chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once with the best-val checkpoint. Also reported: window-matched metrics on rows [seq_len=32:] of each chromosome = exactly the rows the windowed models predict.

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.09480 | 0.06902 | nan | 26.1 | 17.6 |
| 2 | 0.05367 | 0.07539 | nan | 25.0 | 16.9 |
| 3 | 0.04937 | 0.05938 | nan | 25.0 | 16.9 |
| 4 | 0.04537 | 0.05103 | nan | 25.1 | 16.9 |
| 5 | 0.04180 | 0.04389 | nan | 25.2 | 17.0 |
| 6 | 0.03961 | 0.05195 | nan | 25.1 | 16.9 |
| 7 | 0.03872 | 0.05185 | nan | 25.3 | 17.1 |
| 8 | 0.03669 | 0.04930 | nan | 25.2 | 17.0 |
| 9 | 0.03575 | 0.04851 | nan | 25.4 | 17.1 |
| 10 | 0.03463 | 0.04212 | nan | 25.4 | 17.1 |
| 11 | 0.03346 | 0.04840 | nan | 25.2 | 17.0 |
| 12 | 0.03173 | 0.04643 | nan | 25.3 | 17.0 |
| 13 | 0.03111 | 0.04382 | nan | 25.4 | 17.1 |
| 14 | 0.02924 | 0.04879 | nan | 25.5 | 17.2 |
| 15 | 0.02901 | 0.04248 | nan | 25.4 | 17.1 |
| 16 | 0.02788 | 0.04956 | nan | 25.2 | 17.0 |
| 17 | 0.02649 | 0.03821 | nan | 25.2 | 17.0 |
| 18 | 0.02581 | 0.04133 | nan | 25.3 | 17.1 |
| 19 | 0.02431 | 0.04349 | nan | 25.4 | 17.1 |
| 20 | 0.02399 | 0.04593 | nan | 25.5 | 17.2 |
| 21 | 0.02274 | 0.05470 | nan | 25.7 | 17.3 |
| 22 | 0.02150 | 0.05241 | nan | 25.7 | 17.3 |
| 23 | 0.02043 | 0.04557 | nan | 26.0 | 17.5 |
| 24 | 0.01943 | 0.04104 | nan | 26.0 | 17.5 |
| 25 | 0.01882 | 0.04537 | nan | 26.2 | 17.7 |
| 26 | 0.01854 | 0.04357 | nan | 26.3 | 17.7 |
| 27 | 0.01679 | 0.05098 | nan | 26.3 | 17.7 |
| 28 | 0.01655 | 0.04509 | nan | 26.5 | 17.9 |
| 29 | 0.01606 | 0.05073 | nan | 26.8 | 18.0 |
| 30 | 0.01585 | 0.04421 | nan | 26.8 | 18.1 |
| 31 | 0.01483 | 0.04550 | nan | 26.8 | 18.1 |
| 32 | 0.01430 | 0.04587 | nan | 26.9 | 18.1 |
| 33 | 0.01480 | 0.04402 | nan | 26.9 | 18.1 |
| 34 | 0.01362 | 0.04674 | nan | 27.1 | 18.2 |
| 35 | 0.01371 | 0.04917 | nan | 27.0 | 18.2 |
| 36 | 0.01340 | 0.04301 | nan | 27.1 | 18.3 |
| 37 | 0.01296 | 0.04559 | nan | 27.1 | 18.3 |
| 38 | 0.01327 | 0.04458 | nan | 27.3 | 18.4 |
| 39 | 0.01199 | 0.04478 | nan | 27.5 | 18.5 |
| 40 | 0.01203 | 0.04570 | nan | 27.5 | 18.6 |
| 41 | 0.01194 | 0.04249 | nan | 27.6 | 18.6 |
| 42 | 0.01127 | 0.04634 | nan | 27.8 | 18.7 |
| 43 | 0.01145 | 0.04377 | nan | 27.5 | 18.5 |
| 44 | 0.01150 | 0.04214 | nan | 27.8 | 18.7 |
| 45 | 0.01089 | 0.04272 | nan | 27.8 | 18.8 |
| 46 | 0.01060 | 0.04303 | nan | 28.0 | 18.9 |
| 47 | 0.01040 | 0.04308 | nan | 28.1 | 18.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.038209229707717896,
    "best_epoch": 17,
    "epochs_run": 47,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.038209233974986795,
      "MAE": 0.009890786639974376,
      "MSE": 0.00024311643029641155,
      "RMSE": 0.015592191324390922,
      "SpearmanR": 0.939266411789978,
      "Wasserstein": 0.4249586494257337,
      "KSstat": 0.2865611909036505,
      "KL_batchmean_rows": 0.038209229707717896
    },
    "val_window_matched": {
      "KL": 0.0380948050968738,
      "MAE": 0.009865840428361323,
      "MSE": 0.0002429508248975799,
      "RMSE": 0.015586879896168441,
      "SpearmanR": 0.9394330528533265,
      "Wasserstein": 0.4229330202022202,
      "KSstat": 0.28729229607250756,
      "KL_batchmean_rows": 0.03809480369091034
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.04229726656184243,
      "MAE": 0.00996795715083836,
      "MSE": 0.000271598257562457,
      "RMSE": 0.016480238395194927,
      "SpearmanR": 0.9290278530625076,
      "Wasserstein": 0.4414280540715002,
      "KSstat": 0.27900975499092556,
      "KL_batchmean_rows": 0.04229726642370224
    },
    "test_window_matched": {
      "KL": 0.04237938971190781,
      "MAE": 0.009959928818385855,
      "MSE": 0.00027195521819768105,
      "RMSE": 0.016491064798783643,
      "SpearmanR": 0.9288266868089329,
      "Wasserstein": 0.4416673358359121,
      "KSstat": 0.2790918508287293,
      "KL_batchmean_rows": 0.04237939044833183
    },
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "full": {
          "KL": 0.038209233974986795,
          "MAE": 0.009890786639974376,
          "MSE": 0.00024311643029641155,
          "RMSE": 0.015592191324390922,
          "SpearmanR": 0.939266411789978,
          "Wasserstein": 0.4249586494257337,
          "KSstat": 0.2865611909036505,
          "KL_batchmean_rows": 0.038209229707717896
        },
        "window_matched": {
          "KL": 0.0380948050968738,
          "MAE": 0.009865840428361323,
          "MSE": 0.0002429508248975799,
          "RMSE": 0.015586879896168441,
          "SpearmanR": 0.9394330528533265,
          "Wasserstein": 0.4229330202022202,
          "KSstat": 0.28729229607250756,
          "KL_batchmean_rows": 0.03809480369091034
        }
      }
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "full": {
          "KL": 0.04229726656184243,
          "MAE": 0.00996795715083836,
          "MSE": 0.000271598257562457,
          "RMSE": 0.016480238395194927,
          "SpearmanR": 0.9290278530625076,
          "Wasserstein": 0.4414280540715002,
          "KSstat": 0.27900975499092556,
          "KL_batchmean_rows": 0.04229726642370224
        },
        "window_matched": {
          "KL": 0.04237938971190781,
          "MAE": 0.009959928818385855,
          "MSE": 0.00027195521819768105,
          "RMSE": 0.016491064798783643,
          "SpearmanR": 0.9288266868089329,
          "Wasserstein": 0.4416673358359121,
          "KSstat": 0.2790918508287293,
          "KL_batchmean_rows": 0.04237939044833183
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.0947956386260948,
      "val_kl": 0.06901534646749496,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.06883160024881363,
      "epoch_sec": 26.07161784172058,
      "ms_per_step": 17.5684756345826,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "mem_rss_mb": 682.0,
      "mem_peak_rss_mb": 682.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 31.2
    },
    {
      "epoch": 2,
      "train_kl": 0.05367281291882581,
      "val_kl": 0.07539303600788116,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.07563664764165878,
      "epoch_sec": 25.012450218200684,
      "ms_per_step": 16.854750820889947,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.06901534646749496,
      "best_epoch": 1,
      "mem_rss_mb": 762.7,
      "mem_peak_rss_mb": 762.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 3,
      "train_kl": 0.04936774469842472,
      "val_kl": 0.059383902698755264,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.059528399258852005,
      "epoch_sec": 25.006715774536133,
      "ms_per_step": 16.850886640523,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.059383902698755264,
      "best_epoch": 3,
      "mem_rss_mb": 789.3,
      "mem_peak_rss_mb": 789.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 4,
      "train_kl": 0.04536828499508729,
      "val_kl": 0.05102747306227684,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05102278292179108,
      "epoch_sec": 25.078402757644653,
      "ms_per_step": 16.899193232914186,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.05102747306227684,
      "best_epoch": 4,
      "mem_rss_mb": 817.0,
      "mem_peak_rss_mb": 817.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 5,
      "train_kl": 0.041796703662648045,
      "val_kl": 0.0438910610973835,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04396498203277588,
      "epoch_sec": 25.239715814590454,
      "ms_per_step": 17.007894753767154,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "mem_rss_mb": 840.9,
      "mem_peak_rss_mb": 840.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 6,
      "train_kl": 0.03960926109980687,
      "val_kl": 0.051947254687547684,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0517168864607811,
      "epoch_sec": 25.13199806213379,
      "ms_per_step": 16.93530866720606,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "mem_rss_mb": 864.7,
      "mem_peak_rss_mb": 864.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 7,
      "train_kl": 0.03872046108741758,
      "val_kl": 0.05185035243630409,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0519794337451458,
      "epoch_sec": 25.331048011779785,
      "ms_per_step": 17.069439361037592,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "mem_rss_mb": 888.3,
      "mem_peak_rss_mb": 888.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 8,
      "train_kl": 0.0366929347504311,
      "val_kl": 0.04929912090301514,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0490187369287014,
      "epoch_sec": 25.165052890777588,
      "ms_per_step": 16.957582810497026,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "mem_rss_mb": 911.4,
      "mem_peak_rss_mb": 911.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 9,
      "train_kl": 0.035751781937885585,
      "val_kl": 0.04850584268569946,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04859171807765961,
      "epoch_sec": 25.358600854873657,
      "ms_per_step": 17.088005966895995,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.0438910610973835,
      "best_epoch": 5,
      "mem_rss_mb": 937.0,
      "mem_peak_rss_mb": 937.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 10,
      "train_kl": 0.03462547720859399,
      "val_kl": 0.042116936296224594,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04208603501319885,
      "epoch_sec": 25.36459970474243,
      "ms_per_step": 17.09204831855959,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 959.7,
      "mem_peak_rss_mb": 959.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 11,
      "train_kl": 0.03346281085705085,
      "val_kl": 0.0484020859003067,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04844740033149719,
      "epoch_sec": 25.23477816581726,
      "ms_per_step": 17.004567497181444,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 982.7,
      "mem_peak_rss_mb": 982.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 12,
      "train_kl": 0.0317276421939139,
      "val_kl": 0.04642510041594505,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046402912586927414,
      "epoch_sec": 25.262364864349365,
      "ms_per_step": 17.02315691667747,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 1006.0,
      "mem_peak_rss_mb": 1006.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 13,
      "train_kl": 0.03111120064543156,
      "val_kl": 0.043822698295116425,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04375512897968292,
      "epoch_sec": 25.40309715270996,
      "ms_per_step": 17.117989995087576,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 1028.6,
      "mem_peak_rss_mb": 1028.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 14,
      "train_kl": 0.029236594183164336,
      "val_kl": 0.04879074916243553,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04877617955207825,
      "epoch_sec": 25.454369068145752,
      "ms_per_step": 17.15253980333272,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 1051.5,
      "mem_peak_rss_mb": 1051.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 15,
      "train_kl": 0.029006580630489543,
      "val_kl": 0.042478032410144806,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04248841479420662,
      "epoch_sec": 25.438296794891357,
      "ms_per_step": 17.141709430519782,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 1074.0,
      "mem_peak_rss_mb": 1074.0,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 16,
      "train_kl": 0.02788244941893131,
      "val_kl": 0.049564581364393234,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.049621738493442535,
      "epoch_sec": 25.219059944152832,
      "ms_per_step": 16.99397570360703,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.042116936296224594,
      "best_epoch": 10,
      "mem_rss_mb": 1096.6,
      "mem_peak_rss_mb": 1096.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 17,
      "train_kl": 0.026491521567190344,
      "val_kl": 0.038209229707717896,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.03809480369091034,
      "epoch_sec": 25.218978881835938,
      "ms_per_step": 16.99392107940427,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1120.7,
      "mem_peak_rss_mb": 1120.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 18,
      "train_kl": 0.025812466981699707,
      "val_kl": 0.041326627135276794,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04122082144021988,
      "epoch_sec": 25.34911584854126,
      "ms_per_step": 17.08161445319492,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1143.3,
      "mem_peak_rss_mb": 1143.3,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 19,
      "train_kl": 0.0243083707331749,
      "val_kl": 0.04349027946591377,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.0433303527534008,
      "epoch_sec": 25.405118942260742,
      "ms_per_step": 17.119352386968156,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1166.1,
      "mem_peak_rss_mb": 1166.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 20,
      "train_kl": 0.023993972744313054,
      "val_kl": 0.045932888984680176,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04599509760737419,
      "epoch_sec": 25.54994511604309,
      "ms_per_step": 17.216944148277015,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1189.8,
      "mem_peak_rss_mb": 1189.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 21,
      "train_kl": 0.022740681546167776,
      "val_kl": 0.05469685420393944,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05491960048675537,
      "epoch_sec": 25.670641899108887,
      "ms_per_step": 17.298276212337523,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1212.6,
      "mem_peak_rss_mb": 1212.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 22,
      "train_kl": 0.021497161649752895,
      "val_kl": 0.05240669846534729,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.05235867574810982,
      "epoch_sec": 25.732187271118164,
      "ms_per_step": 17.339748834985286,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1235.3,
      "mem_peak_rss_mb": 1235.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 23,
      "train_kl": 0.020432171074365155,
      "val_kl": 0.0455700047314167,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04552968591451645,
      "epoch_sec": 25.9683678150177,
      "ms_per_step": 17.498900144890634,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1258.1,
      "mem_peak_rss_mb": 1258.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 24,
      "train_kl": 0.01942500718643844,
      "val_kl": 0.04103590175509453,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04091806709766388,
      "epoch_sec": 25.951906204223633,
      "ms_per_step": 17.487807415245037,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1280.6,
      "mem_peak_rss_mb": 1280.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 25,
      "train_kl": 0.018824993817392947,
      "val_kl": 0.045368291437625885,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04539532586932182,
      "epoch_sec": 26.22125792503357,
      "ms_per_step": 17.669311270238254,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1303.1,
      "mem_peak_rss_mb": 1303.1,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 26,
      "train_kl": 0.0185430553104686,
      "val_kl": 0.04357435181736946,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043484166264534,
      "epoch_sec": 26.25655198097229,
      "ms_per_step": 17.693094326800736,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1325.4,
      "mem_peak_rss_mb": 1325.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 27,
      "train_kl": 0.01679024123654756,
      "val_kl": 0.05097757652401924,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.051091670989990234,
      "epoch_sec": 26.34062385559082,
      "ms_per_step": 17.749746533416996,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1348.6,
      "mem_peak_rss_mb": 1348.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 28,
      "train_kl": 0.016549293831571256,
      "val_kl": 0.045088399201631546,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04507504403591156,
      "epoch_sec": 26.547691822052002,
      "ms_per_step": 17.889280203539084,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1370.7,
      "mem_peak_rss_mb": 1370.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 29,
      "train_kl": 0.01606257807512003,
      "val_kl": 0.05073089525103569,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.050773393362760544,
      "epoch_sec": 26.750405073165894,
      "ms_per_step": 18.025879429357072,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1393.8,
      "mem_peak_rss_mb": 1393.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 30,
      "train_kl": 0.015848843884060666,
      "val_kl": 0.044213853776454926,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04408922418951988,
      "epoch_sec": 26.84093999862671,
      "ms_per_step": 18.086886791527434,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1416.8,
      "mem_peak_rss_mb": 1416.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 31,
      "train_kl": 0.014827439839707572,
      "val_kl": 0.04550055041909218,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04527509585022926,
      "epoch_sec": 26.83958673477173,
      "ms_per_step": 18.085974888660193,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1440.4,
      "mem_peak_rss_mb": 1440.4,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 32,
      "train_kl": 0.014303356004205325,
      "val_kl": 0.04586741700768471,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045877233147621155,
      "epoch_sec": 26.865396976470947,
      "ms_per_step": 18.1033672348187,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1462.7,
      "mem_peak_rss_mb": 1462.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 33,
      "train_kl": 0.014802822610807113,
      "val_kl": 0.04401637241244316,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04401300847530365,
      "epoch_sec": 26.856827974319458,
      "ms_per_step": 18.097592974608798,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1484.8,
      "mem_peak_rss_mb": 1484.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 34,
      "train_kl": 0.013616308898874737,
      "val_kl": 0.046744685620069504,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046735819429159164,
      "epoch_sec": 27.065562963485718,
      "ms_per_step": 18.238249975394687,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1506.8,
      "mem_peak_rss_mb": 1506.8,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 35,
      "train_kl": 0.013706044943471593,
      "val_kl": 0.049169063568115234,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04918649047613144,
      "epoch_sec": 27.01971197128296,
      "ms_per_step": 18.207353080379352,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1529.3,
      "mem_peak_rss_mb": 1529.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 36,
      "train_kl": 0.013397133143529638,
      "val_kl": 0.04301465302705765,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04299871623516083,
      "epoch_sec": 27.11926579475403,
      "ms_per_step": 18.274437867084924,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1551.7,
      "mem_peak_rss_mb": 1551.7,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 37,
      "train_kl": 0.012955785470383448,
      "val_kl": 0.04558949172496796,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.045508116483688354,
      "epoch_sec": 27.125804901123047,
      "ms_per_step": 18.278844272993968,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1575.3,
      "mem_peak_rss_mb": 1575.3,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 38,
      "train_kl": 0.013265286833330683,
      "val_kl": 0.04458412528038025,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.044546473771333694,
      "epoch_sec": 27.33066177368164,
      "ms_per_step": 18.416887987656093,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1598.5,
      "mem_peak_rss_mb": 1598.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 39,
      "train_kl": 0.011990511602813265,
      "val_kl": 0.044782985001802444,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04479152709245682,
      "epoch_sec": 27.456378936767578,
      "ms_per_step": 18.50160305712101,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1620.6,
      "mem_peak_rss_mb": 1620.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 40,
      "train_kl": 0.01203103877790501,
      "val_kl": 0.045699458569288254,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04557760804891586,
      "epoch_sec": 27.541973114013672,
      "ms_per_step": 18.559281074133203,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1643.5,
      "mem_peak_rss_mb": 1643.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 41,
      "train_kl": 0.011936240180124048,
      "val_kl": 0.04249320179224014,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042333465069532394,
      "epoch_sec": 27.627261877059937,
      "ms_per_step": 18.61675328642853,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1666.2,
      "mem_peak_rss_mb": 1666.2,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 42,
      "train_kl": 0.011274884822764796,
      "val_kl": 0.04634225368499756,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.046366021037101746,
      "epoch_sec": 27.799388885498047,
      "ms_per_step": 18.732741836588982,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1688.6,
      "mem_peak_rss_mb": 1688.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 43,
      "train_kl": 0.01144697398046238,
      "val_kl": 0.04376772418618202,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04364100471138954,
      "epoch_sec": 27.50329279899597,
      "ms_per_step": 18.53321617183017,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1711.0,
      "mem_peak_rss_mb": 1711.0,
      "mem_mps_allocated_mb": 5.6,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 44,
      "train_kl": 0.011495930221559961,
      "val_kl": 0.042143315076828,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04206719994544983,
      "epoch_sec": 27.810622930526733,
      "ms_per_step": 18.740311947794293,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1733.5,
      "mem_peak_rss_mb": 1733.5,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 45,
      "train_kl": 0.010885862459271107,
      "val_kl": 0.04272376373410225,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.042524732649326324,
      "epoch_sec": 27.832371950149536,
      "ms_per_step": 18.754967621394567,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1756.6,
      "mem_peak_rss_mb": 1756.6,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 46,
      "train_kl": 0.010602495675261385,
      "val_kl": 0.043034251779317856,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.043061815202236176,
      "epoch_sec": 27.98449420928955,
      "ms_per_step": 18.857475882270588,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1778.9,
      "mem_peak_rss_mb": 1778.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    },
    {
      "epoch": 47,
      "train_kl": 0.010404498941403852,
      "val_kl": 0.0430772490799427,
      "val_spearman": null,
      "val_mae": null,
      "val_window_matched_kl": 0.04305393621325493,
      "epoch_sec": 28.068822145462036,
      "ms_per_step": 18.914300637103796,
      "steps": 1484,
      "final_lr": 0.001,
      "best_val_kl": 0.038209229707717896,
      "best_epoch": 17,
      "mem_rss_mb": 1801.9,
      "mem_peak_rss_mb": 1801.9,
      "mem_mps_allocated_mb": 5.5,
      "mem_mps_driver_mb": 95.3
    }
  ],
  "duration_seconds": 1254.752332687378,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1802 MB; peak mps_driver_allocated 95 MB"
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
  "run_id": "mh_soffritto_9f_plain_s42",
  "arch": "soffritto",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_soffritto_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

soffritto (full-chrom BiLSTM, hidden 64/layers 4) 9f (no HiC) seed 42: best val(chr6) full-chrom KL 0.03821 at epoch 17 (47/200 epochs run, cap_binding=False); test(chr9) full-chrom KL 0.04230 (Sp 0.9290), window-matched test KL 0.04238; reload_delta=0.00e+00

