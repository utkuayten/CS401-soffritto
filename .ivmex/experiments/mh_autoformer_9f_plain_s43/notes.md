# Run mh_autoformer_9f_plain_s43

- **created_at:** 2026-12-23T23:07:31+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_autoformer_9f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.27987 | 0.23588 | nan | 20.3 | 56.0 |
| 2 | 0.17924 | 0.22759 | nan | 19.9 | 54.7 |
| 3 | 0.15985 | 0.23328 | nan | 19.8 | 54.7 |
| 4 | 0.14660 | 0.21625 | nan | 19.8 | 54.7 |
| 5 | 0.13918 | 0.25059 | nan | 19.8 | 54.6 |
| 6 | 0.13442 | 0.21574 | nan | 19.9 | 54.7 |
| 7 | 0.12699 | 0.22523 | nan | 19.9 | 54.8 |
| 8 | 0.12333 | 0.21349 | nan | 21.1 | 58.2 |
| 9 | 0.11910 | 0.21362 | nan | 19.9 | 54.9 |
| 10 | 0.11893 | 0.20669 | nan | 20.7 | 57.2 |
| 11 | 0.11910 | 0.27014 | nan | 21.2 | 58.3 |
| 12 | 0.11690 | 0.21868 | nan | 20.3 | 56.0 |
| 13 | 0.11749 | 0.19305 | nan | 20.4 | 56.1 |
| 14 | 0.11478 | 0.20547 | nan | 20.3 | 55.9 |
| 15 | 0.11893 | 0.21676 | nan | 20.3 | 56.0 |
| 16 | 0.11885 | 0.26490 | nan | 20.3 | 56.0 |
| 17 | 0.12062 | 0.22980 | nan | 20.3 | 55.8 |
| 18 | 0.12111 | 0.22953 | nan | 20.3 | 55.9 |
| 19 | 0.12732 | 0.21681 | nan | 20.4 | 56.1 |
| 20 | 0.14281 | 0.31509 | nan | 20.4 | 56.3 |
| 21 | 0.19601 | 0.31741 | nan | 20.6 | 56.7 |
| 22 | 0.26991 | 0.36333 | nan | 21.1 | 58.1 |
| 23 | 0.27804 | 0.44099 | nan | 20.2 | 55.8 |
| 24 | 0.30459 | 0.41936 | nan | 19.8 | 54.5 |
| 25 | 0.32577 | 0.45786 | nan | 19.8 | 54.5 |
| 26 | 0.33568 | 0.44662 | nan | 19.7 | 54.4 |
| 27 | 0.38574 | 0.59066 | nan | 19.8 | 54.5 |
| 28 | 0.56477 | 1.03338 | nan | 19.8 | 54.5 |
| 29 | 0.74446 | 0.65641 | nan | 19.8 | 54.5 |
| 30 | 0.95201 | 1.45394 | nan | 19.8 | 54.5 |
| 31 | 1.06912 | 0.75979 | nan | 19.8 | 54.4 |
| 32 | 0.97405 | 1.37688 | nan | 19.8 | 54.5 |
| 33 | 1.28352 | 1.30094 | nan | 19.8 | 54.5 |
| 34 | 1.55588 | 2.59083 | nan | 19.7 | 54.4 |
| 35 | 1.75852 | 1.40736 | nan | 19.8 | 54.4 |
| 36 | 1.87477 | 1.09661 | nan | 19.8 | 54.5 |
| 37 | 1.88095 | 2.04716 | nan | 19.8 | 54.5 |
| 38 | 2.53359 | 2.18336 | nan | 20.0 | 55.0 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.19304826828648317,
    "best_epoch": 13,
    "epochs_run": 38,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.1930481828022181,
      "MAE": 0.02542099854822506,
      "MSE": 0.0014393702851187564,
      "RMSE": 0.03793903379263574,
      "SpearmanR": 0.7947290157763581,
      "Wasserstein": 1.0573684210356216,
      "KSstat": 0.31008308157099695,
      "KL_batchmean_rows": 0.19304826828648317
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.2417913040693216,
      "MAE": 0.02754825842833623,
      "MSE": 0.0017009787366800192,
      "RMSE": 0.04124292347397331,
      "SpearmanR": 0.7478501618729229,
      "Wasserstein": 1.2190671623976366,
      "KSstat": 0.3098238950276243,
      "KL_batchmean_rows": 0.24179138882603654
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.27986506604622874,
      "val_kl": 0.23588434778311462,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.3145489692688,
      "ms_per_step": 55.96294481892231,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.23588434778311462,
      "best_epoch": 1,
      "mem_rss_mb": 739.2,
      "mem_peak_rss_mb": 739.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.17923861499824473,
      "val_kl": 0.22759386275830226,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.858121156692505,
      "ms_per_step": 54.705567924772744,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.22759386275830226,
      "best_epoch": 2,
      "mem_rss_mb": 839.7,
      "mem_peak_rss_mb": 839.7,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.15985493062284695,
      "val_kl": 0.23328020695112983,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84678292274475,
      "ms_per_step": 54.674333120508955,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.22759386275830226,
      "best_epoch": 2,
      "mem_rss_mb": 869.9,
      "mem_peak_rss_mb": 869.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.14659565522979442,
      "val_kl": 0.21624694230693345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84240698814392,
      "ms_per_step": 54.66227820425323,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21624694230693345,
      "best_epoch": 4,
      "mem_rss_mb": 900.2,
      "mem_peak_rss_mb": 900.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.139181782781421,
      "val_kl": 0.25059462342737665,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.83376908302307,
      "ms_per_step": 54.638482322377605,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21624694230693345,
      "best_epoch": 4,
      "mem_rss_mb": 926.1,
      "mem_peak_rss_mb": 926.1,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.13442053134776344,
      "val_kl": 0.21573985292832296,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.870615005493164,
      "ms_per_step": 54.739986241028,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21573985292832296,
      "best_epoch": 6,
      "mem_rss_mb": 959.0,
      "mem_peak_rss_mb": 959.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.1269886032485765,
      "val_kl": 0.2252283989482776,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.87943124771118,
      "ms_per_step": 54.764273409672676,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21573985292832296,
      "best_epoch": 6,
      "mem_rss_mb": 984.2,
      "mem_peak_rss_mb": 984.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.12333056100800674,
      "val_kl": 0.21348954457170655,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.14091205596924,
      "ms_per_step": 58.239427151430405,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21348954457170655,
      "best_epoch": 8,
      "mem_rss_mb": 676.7,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.11909921931169579,
      "val_kl": 0.21361563702724493,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.926897764205933,
      "ms_per_step": 54.895035163101745,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21348954457170655,
      "best_epoch": 8,
      "mem_rss_mb": 576.7,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.11893349941358093,
      "val_kl": 0.20669395095272006,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.74774408340454,
      "ms_per_step": 57.15631978899322,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.20669395095272006,
      "best_epoch": 10,
      "mem_rss_mb": 570.3,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.11909505439609207,
      "val_kl": 0.27014087953596316,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.17555594444275,
      "ms_per_step": 58.334864860723826,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.20669395095272006,
      "best_epoch": 10,
      "mem_rss_mb": 586.1,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.116898828342598,
      "val_kl": 0.21867542756648223,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.320674896240234,
      "ms_per_step": 55.979820650799546,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.20669395095272006,
      "best_epoch": 10,
      "mem_rss_mb": 620.0,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.11748715307430131,
      "val_kl": 0.19304826828648317,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.380470037460327,
      "ms_per_step": 56.14454555774195,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 649.6,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.11477701501412825,
      "val_kl": 0.2054727773291827,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.29065179824829,
      "ms_per_step": 55.89711239186857,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 676.8,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.11893171798591771,
      "val_kl": 0.2167571422196587,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.345103979110718,
      "ms_per_step": 56.04711839975404,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 703.1,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.11885483413113707,
      "val_kl": 0.26489597043962276,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.339590787887573,
      "ms_per_step": 56.03193054514483,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 730.1,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.12061813496278995,
      "val_kl": 0.22980431156216072,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.264732837677002,
      "ms_per_step": 55.82571029663086,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 758.3,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.12111425644027957,
      "val_kl": 0.22952505065595274,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.30019521713257,
      "ms_per_step": 55.923402802018096,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 784.0,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.12732336897987964,
      "val_kl": 0.21681301975538364,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.36233687400818,
      "ms_per_step": 56.09459193941647,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 809.2,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.14280864918609623,
      "val_kl": 0.3150905758952806,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.4496009349823,
      "ms_per_step": 56.33498880160413,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 833.0,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 0.19600933002046317,
      "val_kl": 0.3174136936844656,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.572747945785522,
      "ms_per_step": 56.674236765249375,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 857.7,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 0.2699057443000725,
      "val_kl": 0.3633258796530548,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.100437879562378,
      "ms_per_step": 58.12792804287157,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 883.5,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 0.2780377817630111,
      "val_kl": 0.44098786990808214,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.237348079681396,
      "ms_per_step": 55.75027019195977,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 905.0,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 0.30459427057711547,
      "val_kl": 0.41936458748993194,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.80087900161743,
      "ms_per_step": 54.54787603751359,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 929.2,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 0.3257720173636744,
      "val_kl": 0.4578649780181239,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.776988744735718,
      "ms_per_step": 54.482062657674156,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 953.2,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 0.33568230447854547,
      "val_kl": 0.44661812105207643,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.744444847106934,
      "ms_per_step": 54.39241004712654,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 978.3,
      "mem_peak_rss_mb": 997.0,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 0.38574150475588714,
      "val_kl": 0.5906594682676194,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.765360116958618,
      "ms_per_step": 54.450027870409414,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1002.2,
      "mem_peak_rss_mb": 1002.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 0.5647692836349004,
      "val_kl": 1.03338019149181,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.771599054336548,
      "ms_per_step": 54.46721502572052,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1027.6,
      "mem_peak_rss_mb": 1027.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 0.7444634628033179,
      "val_kl": 0.6564090233194864,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.777018070220947,
      "ms_per_step": 54.48214344413484,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1052.2,
      "mem_peak_rss_mb": 1052.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 30,
      "train_kl": 0.9520072868047667,
      "val_kl": 1.4539406721685588,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.783016204833984,
      "ms_per_step": 54.49866723094762,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1074.3,
      "mem_peak_rss_mb": 1074.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 31,
      "train_kl": 1.0691194639389836,
      "val_kl": 0.7597893003250537,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.764869928359985,
      "ms_per_step": 54.448677488595,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1097.6,
      "mem_peak_rss_mb": 1097.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 32,
      "train_kl": 0.9740455607080591,
      "val_kl": 1.3768842668331642,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.79302406311035,
      "ms_per_step": 54.52623708845827,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1121.8,
      "mem_peak_rss_mb": 1121.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 33,
      "train_kl": 1.2835196394565678,
      "val_kl": 1.3009392430054818,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.7723069190979,
      "ms_per_step": 54.4691650663854,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1145.8,
      "mem_peak_rss_mb": 1145.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 34,
      "train_kl": 1.555875398567557,
      "val_kl": 2.590833870233726,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.744829177856445,
      "ms_per_step": 54.393468809521885,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1171.2,
      "mem_peak_rss_mb": 1171.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 35,
      "train_kl": 1.7585225627442036,
      "val_kl": 1.4073572510318815,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.76001000404358,
      "ms_per_step": 54.43528926733768,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1199.3,
      "mem_peak_rss_mb": 1199.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 36,
      "train_kl": 1.874768617560384,
      "val_kl": 1.0966079020428154,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.77752709388733,
      "ms_per_step": 54.483545713188235,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1217.6,
      "mem_peak_rss_mb": 1217.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 37,
      "train_kl": 1.8809460193000878,
      "val_kl": 2.0471617453768176,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.76971697807312,
      "ms_per_step": 54.46203024262567,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1241.7,
      "mem_peak_rss_mb": 1241.7,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 38,
      "train_kl": 2.5335916444946585,
      "val_kl": 2.1833647022074443,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.954493045806885,
      "ms_per_step": 54.9710552226085,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19304826828648317,
      "best_epoch": 13,
      "mem_rss_mb": 1243.1,
      "mem_peak_rss_mb": 1262.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 794.4848630428314,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1263 MB; peak mps_driver_allocated 1179 MB"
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
  "run_id": "mh_autoformer_9f_plain_s43",
  "arch": "autoformer",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 9f (no HiC) seed 43: best val(chr6) KL 0.19305 at epoch 13 (38/150 epochs run, cap_binding=False); test(chr9) KL 0.24179, Sp 0.7479. reload_delta=0.00e+00

