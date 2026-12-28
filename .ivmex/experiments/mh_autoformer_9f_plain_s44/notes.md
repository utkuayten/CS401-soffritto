# Run mh_autoformer_9f_plain_s44

- **created_at:** 2026-12-23T23:19:22+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_autoformer_9f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.27516 | 0.21897 | nan | 21.2 | 58.3 |
| 2 | 0.17725 | 0.19831 | nan | 20.5 | 56.5 |
| 3 | 0.15856 | 0.18947 | nan | 20.4 | 56.1 |
| 4 | 0.14480 | 0.18819 | nan | 19.9 | 54.7 |
| 5 | 0.13658 | 0.17542 | nan | 20.2 | 55.6 |
| 6 | 0.12921 | 0.17875 | nan | 19.9 | 54.8 |
| 7 | 0.12396 | 0.17327 | nan | 19.9 | 54.7 |
| 8 | 0.11998 | 0.18327 | nan | 19.8 | 54.7 |
| 9 | 0.11757 | 0.16803 | nan | 19.8 | 54.6 |
| 10 | 0.11544 | 0.16986 | nan | 19.8 | 54.6 |
| 11 | 0.11238 | 0.17636 | nan | 19.8 | 54.6 |
| 12 | 0.11182 | 0.18115 | nan | 19.8 | 54.6 |
| 13 | 0.11171 | 0.17529 | nan | 19.8 | 54.6 |
| 14 | 0.11397 | 0.17528 | nan | 19.8 | 54.6 |
| 15 | 0.11684 | 0.17297 | nan | 19.8 | 54.6 |
| 16 | 0.12130 | 0.19575 | nan | 19.9 | 54.8 |
| 17 | 0.12773 | 0.20122 | nan | 19.8 | 54.7 |
| 18 | 0.13340 | 0.22758 | nan | 19.8 | 54.5 |
| 19 | 0.14441 | 0.18540 | nan | 19.8 | 54.7 |
| 20 | 0.15806 | 0.21067 | nan | 19.8 | 54.7 |
| 21 | 0.17624 | 0.24222 | nan | 19.8 | 54.7 |
| 22 | 0.19106 | 0.22360 | nan | 19.9 | 54.7 |
| 23 | 0.20341 | 0.27839 | nan | 19.9 | 54.8 |
| 24 | 0.21790 | 0.24405 | nan | 19.9 | 54.7 |
| 25 | 0.21863 | 0.23293 | nan | 20.5 | 56.5 |
| 26 | 0.21981 | 0.22081 | nan | 19.9 | 54.7 |
| 27 | 0.21579 | 0.26424 | nan | 19.8 | 54.6 |
| 28 | 0.22960 | 0.35978 | nan | 19.9 | 54.7 |
| 29 | 0.24649 | 0.31706 | nan | 19.9 | 54.9 |
| 30 | 0.27905 | 0.32540 | nan | 19.9 | 54.7 |
| 31 | 0.28565 | 0.38729 | nan | 19.9 | 54.7 |
| 32 | 0.33805 | 0.34680 | nan | 19.9 | 54.8 |
| 33 | 0.34559 | 0.55336 | nan | 20.5 | 56.4 |
| 34 | 0.39526 | 0.48143 | nan | 21.3 | 58.7 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.16802859407177145,
    "best_epoch": 9,
    "epochs_run": 34,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.16802850795180066,
      "MAE": 0.022653077666613987,
      "MSE": 0.0012017726603054757,
      "RMSE": 0.03466659285689143,
      "SpearmanR": 0.8138887525965197,
      "Wasserstein": 0.9878779132530867,
      "KSstat": 0.31827794561933537,
      "KL_batchmean_rows": 0.16802859407177145
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.19754089067185307,
      "MAE": 0.02456348389973492,
      "MSE": 0.001340625909749654,
      "RMSE": 0.03661455871302635,
      "SpearmanR": 0.7707379611226435,
      "Wasserstein": 1.137272693621252,
      "KSstat": 0.3191470994475138,
      "KL_batchmean_rows": 0.19754096991888506
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.2751603092043853,
      "val_kl": 0.21896642125985413,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.156371355056763,
      "ms_per_step": 58.28201475222249,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21896642125985413,
      "best_epoch": 1,
      "mem_rss_mb": 735.4,
      "mem_peak_rss_mb": 735.4,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.17724631443496577,
      "val_kl": 0.19830529913081144,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.516998052597046,
      "ms_per_step": 56.52065579227836,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.19830529913081144,
      "best_epoch": 2,
      "mem_rss_mb": 835.8,
      "mem_peak_rss_mb": 835.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.15856348047900135,
      "val_kl": 0.18946527728861554,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.368619918823242,
      "ms_per_step": 56.11190060281885,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18946527728861554,
      "best_epoch": 3,
      "mem_rss_mb": 867.5,
      "mem_peak_rss_mb": 867.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.1447960370048347,
      "val_kl": 0.18818900808466885,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.857301712036133,
      "ms_per_step": 54.70331050147695,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18818900808466885,
      "best_epoch": 4,
      "mem_rss_mb": 899.8,
      "mem_peak_rss_mb": 899.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.13657593515704158,
      "val_kl": 0.17541695217351538,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.180591821670532,
      "ms_per_step": 55.59391686410615,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17541695217351538,
      "best_epoch": 5,
      "mem_rss_mb": 934.8,
      "mem_peak_rss_mb": 934.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.12921274886479392,
      "val_kl": 0.17875435964578587,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.892605304718018,
      "ms_per_step": 54.80056557773558,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17541695217351538,
      "best_epoch": 5,
      "mem_rss_mb": 957.5,
      "mem_peak_rss_mb": 957.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.12396328916809118,
      "val_kl": 0.1732660817955916,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.857975006103516,
      "ms_per_step": 54.70516530607029,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1732660817955916,
      "best_epoch": 7,
      "mem_rss_mb": 982.2,
      "mem_peak_rss_mb": 982.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.1199846863541393,
      "val_kl": 0.1832652077574024,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84348487854004,
      "ms_per_step": 54.66524759928385,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1732660817955916,
      "best_epoch": 7,
      "mem_rss_mb": 1006.5,
      "mem_peak_rss_mb": 1006.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.11756919960673519,
      "val_kl": 0.16802859407177145,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.806450128555298,
      "ms_per_step": 54.56322349464269,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1030.5,
      "mem_peak_rss_mb": 1030.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.11544218168853071,
      "val_kl": 0.1698580638159438,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.810400009155273,
      "ms_per_step": 54.57410470841673,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1054.8,
      "mem_peak_rss_mb": 1054.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.1123825073981088,
      "val_kl": 0.1763599283385493,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.825379133224487,
      "ms_per_step": 54.61536951301512,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1083.3,
      "mem_peak_rss_mb": 1083.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.11181818480416106,
      "val_kl": 0.1811480893829438,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.835367918014526,
      "ms_per_step": 54.6428868264863,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1107.3,
      "mem_peak_rss_mb": 1107.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.1117083310218882,
      "val_kl": 0.17528953955612875,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.82918405532837,
      "ms_per_step": 54.625851392089174,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1131.3,
      "mem_peak_rss_mb": 1131.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.11397141981715998,
      "val_kl": 0.1752770622691359,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.813494205474854,
      "ms_per_step": 54.582628665219985,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1155.5,
      "mem_peak_rss_mb": 1155.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.1168389836782923,
      "val_kl": 0.17297232590413167,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.81510615348816,
      "ms_per_step": 54.58706929335581,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1179.5,
      "mem_peak_rss_mb": 1179.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.12129516790803142,
      "val_kl": 0.1957532686769422,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.893945932388306,
      "ms_per_step": 54.80425876690993,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1203.6,
      "mem_peak_rss_mb": 1203.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.1277338173599611,
      "val_kl": 0.20122160032796715,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84574794769287,
      "ms_per_step": 54.67148194956714,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1229.8,
      "mem_peak_rss_mb": 1229.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.13339954015308833,
      "val_kl": 0.2275769928070714,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.800008058547974,
      "ms_per_step": 54.54547674531122,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1257.9,
      "mem_peak_rss_mb": 1257.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.14440839583716117,
      "val_kl": 0.18539811304328666,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.844501972198486,
      "ms_per_step": 54.668049510188666,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1280.4,
      "mem_peak_rss_mb": 1280.4,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.15805896624060703,
      "val_kl": 0.21067492925868653,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.84571409225464,
      "ms_per_step": 54.67138868389708,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1304.5,
      "mem_peak_rss_mb": 1304.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 0.1762406819451282,
      "val_kl": 0.2422183264418311,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.8490948677063,
      "ms_per_step": 54.680702114893386,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1328.4,
      "mem_peak_rss_mb": 1328.4,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 0.19106382418926754,
      "val_kl": 0.22359816790347373,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.851419925689697,
      "ms_per_step": 54.68710723330495,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1352.6,
      "mem_peak_rss_mb": 1352.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 0.20341383039787125,
      "val_kl": 0.27839190779855966,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.877655029296875,
      "ms_per_step": 54.7593802459969,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1376.4,
      "mem_peak_rss_mb": 1376.4,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 0.2178982830819348,
      "val_kl": 0.24404862510473707,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.850209951400757,
      "ms_per_step": 54.683773970800985,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1400.5,
      "mem_peak_rss_mb": 1400.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 0.2186345983060595,
      "val_kl": 0.23292980309339448,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.525202989578247,
      "ms_per_step": 56.54325892445798,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1426.6,
      "mem_peak_rss_mb": 1426.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 0.21980917897106203,
      "val_kl": 0.22081399237641394,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.85177493095398,
      "ms_per_step": 54.68808520923961,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1450.9,
      "mem_peak_rss_mb": 1450.9,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 0.21578820353532954,
      "val_kl": 0.2642393832480439,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.823989152908325,
      "ms_per_step": 54.611540366138634,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1473.3,
      "mem_peak_rss_mb": 1473.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 0.2296009872816811,
      "val_kl": 0.3597845083277031,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.87212324142456,
      "ms_per_step": 54.744141160949205,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1497.8,
      "mem_peak_rss_mb": 1497.8,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 0.246488284719877,
      "val_kl": 0.3170604325493297,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.93579602241516,
      "ms_per_step": 54.91954827111615,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1521.5,
      "mem_peak_rss_mb": 1521.5,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 30,
      "train_kl": 0.27905298256348643,
      "val_kl": 0.3254032060098792,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.863431215286255,
      "ms_per_step": 54.72019618536159,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1545.3,
      "mem_peak_rss_mb": 1545.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 31,
      "train_kl": 0.2856471990915041,
      "val_kl": 0.3872895946675557,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.87274694442749,
      "ms_per_step": 54.74585935103992,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1569.3,
      "mem_peak_rss_mb": 1569.3,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 32,
      "train_kl": 0.33805196730230136,
      "val_kl": 0.3468002117652547,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.87894082069397,
      "ms_per_step": 54.76292237105777,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1593.6,
      "mem_peak_rss_mb": 1593.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 33,
      "train_kl": 0.3455850307113868,
      "val_kl": 0.5533627593625348,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.47910499572754,
      "ms_per_step": 56.41626720586099,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1617.6,
      "mem_peak_rss_mb": 1617.6,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 34,
      "train_kl": 0.3952645017424234,
      "val_kl": 0.4814275920211008,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.31133222579956,
      "ms_per_step": 58.70890420330458,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16802859407177145,
      "best_epoch": 9,
      "mem_rss_mb": 1649.2,
      "mem_peak_rss_mb": 1649.2,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 707.812835931778,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1649 MB; peak mps_driver_allocated 1179 MB"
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
  "run_id": "mh_autoformer_9f_plain_s44",
  "arch": "autoformer",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 9f (no HiC) seed 44: best val(chr6) KL 0.16803 at epoch 9 (34/150 epochs run, cap_binding=False); test(chr9) KL 0.19754, Sp 0.7707. reload_delta=0.00e+00

