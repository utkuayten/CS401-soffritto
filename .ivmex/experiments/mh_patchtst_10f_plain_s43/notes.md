# Run mh_patchtst_10f_plain_s43

- **created_at:** 2026-12-24T05:28:29+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 43 --device mps --run_id mh_patchtst_10f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.44067 | 0.29949 | nan | 69.1 | 190.4 |
| 2 | 0.23267 | 0.16570 | nan | 69.3 | 190.9 |
| 3 | 0.14090 | 0.10497 | nan | 69.7 | 192.1 |
| 4 | 0.11039 | 0.09233 | nan | 69.9 | 192.6 |
| 5 | 0.10541 | 0.08886 | nan | 70.1 | 193.2 |
| 6 | 0.10098 | 0.10451 | nan | 70.3 | 193.7 |
| 7 | 0.09974 | 0.09207 | nan | 70.5 | 194.2 |
| 8 | 0.09866 | 0.09105 | nan | 70.8 | 195.1 |
| 9 | 0.09754 | 0.08781 | nan | 71.2 | 196.1 |
| 10 | 0.09557 | 0.08554 | nan | 71.8 | 197.8 |
| 11 | 0.09566 | 0.08657 | nan | 72.5 | 199.7 |
| 12 | 0.09373 | 0.08408 | nan | 73.2 | 201.7 |
| 13 | 0.09328 | 0.08526 | nan | 73.5 | 202.6 |
| 14 | 0.09217 | 0.08607 | nan | 73.7 | 203.0 |
| 15 | 0.09036 | 0.08977 | nan | 73.9 | 203.6 |
| 16 | 0.09012 | 0.08973 | nan | 74.0 | 204.0 |
| 17 | 0.08891 | 0.08360 | nan | 74.2 | 204.4 |
| 18 | 0.08818 | 0.08297 | nan | 74.4 | 205.0 |
| 19 | 0.08792 | 0.08703 | nan | 74.7 | 205.9 |
| 20 | 0.08816 | 0.08352 | nan | 75.0 | 206.5 |
| 21 | 0.08751 | 0.08526 | nan | 67.2 | 185.2 |
| 22 | 0.08664 | 0.08549 | nan | 67.3 | 185.4 |
| 23 | 0.08683 | 0.08635 | nan | 67.4 | 185.6 |
| 24 | 0.08701 | 0.08323 | nan | 67.5 | 185.9 |
| 25 | 0.08670 | 0.08740 | nan | 67.9 | 186.9 |
| 26 | 0.08648 | 0.08681 | nan | 68.2 | 187.8 |
| 27 | 0.08580 | 0.08761 | nan | 68.5 | 188.8 |
| 28 | 0.08549 | 0.08418 | nan | 69.2 | 190.6 |
| 29 | 0.08574 | 0.08687 | nan | 69.6 | 191.7 |
| 30 | 0.08624 | 0.08874 | nan | 69.9 | 192.5 |
| 31 | 0.08576 | 0.08403 | nan | 70.2 | 193.3 |
| 32 | 0.08535 | 0.08882 | nan | 70.2 | 193.3 |
| 33 | 0.08555 | 0.08867 | nan | 70.3 | 193.7 |
| 34 | 0.08550 | 0.08703 | nan | 70.4 | 193.9 |
| 35 | 0.08551 | 0.08465 | nan | 67.2 | 185.2 |
| 36 | 0.08578 | 0.09143 | nan | 67.4 | 185.5 |
| 37 | 0.08581 | 0.08872 | nan | 67.4 | 185.6 |
| 38 | 0.08509 | 0.09055 | nan | 67.5 | 186.0 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08297280127188231,
    "best_epoch": 18,
    "epochs_run": 38,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.08297271653322141,
      "MAE": 0.014926354016096243,
      "MSE": 0.0005300488177216462,
      "RMSE": 0.023022789095191013,
      "SpearmanR": 0.8799765853211858,
      "Wasserstein": 0.6420715804758346,
      "KSstat": 0.3074962235649547,
      "KL_batchmean_rows": 0.08297280127188231
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08502529410645099,
      "MAE": 0.014741174366462512,
      "MSE": 0.0004943106855837934,
      "RMSE": 0.02223309887496103,
      "SpearmanR": 0.8538109439310263,
      "Wasserstein": 0.6362824688159618,
      "KSstat": 0.3010186464088398,
      "KL_batchmean_rows": 0.08502537923184109
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.44067052425431813,
      "val_kl": 0.29949458603412366,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.10266280174255,
      "ms_per_step": 190.36546226375359,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.29949458603412366,
      "best_epoch": 1,
      "mem_rss_mb": 611.6,
      "mem_peak_rss_mb": 611.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.3
    },
    {
      "epoch": 2,
      "train_kl": 0.23267234964475816,
      "val_kl": 0.1656969277880343,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.28977513313293,
      "ms_per_step": 190.88092323177116,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1656969277880343,
      "best_epoch": 2,
      "mem_rss_mb": 643.1,
      "mem_peak_rss_mb": 643.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 3,
      "train_kl": 0.14090007122801027,
      "val_kl": 0.10497328248268888,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.72171592712402,
      "ms_per_step": 192.07084277444633,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.10497328248268888,
      "best_epoch": 3,
      "mem_rss_mb": 656.6,
      "mem_peak_rss_mb": 656.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 4,
      "train_kl": 0.1103903191066642,
      "val_kl": 0.09232974081241112,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.92204594612122,
      "ms_per_step": 192.62271610501713,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09232974081241112,
      "best_epoch": 4,
      "mem_rss_mb": 671.9,
      "mem_peak_rss_mb": 671.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 5,
      "train_kl": 0.10540679056125567,
      "val_kl": 0.0888559390410916,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.12439823150635,
      "ms_per_step": 193.18016041737286,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0888559390410916,
      "best_epoch": 5,
      "mem_rss_mb": 683.4,
      "mem_peak_rss_mb": 683.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 6,
      "train_kl": 0.10098253874000439,
      "val_kl": 0.10450934038421539,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.31465101242065,
      "ms_per_step": 193.7042727614894,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0888559390410916,
      "best_epoch": 5,
      "mem_rss_mb": 696.7,
      "mem_peak_rss_mb": 696.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 7,
      "train_kl": 0.09974320555110937,
      "val_kl": 0.09206729497074001,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.47759103775024,
      "ms_per_step": 194.15314335468386,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0888559390410916,
      "best_epoch": 5,
      "mem_rss_mb": 708.4,
      "mem_peak_rss_mb": 708.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 8,
      "train_kl": 0.09866050544602811,
      "val_kl": 0.09105438004807763,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.82546901702881,
      "ms_per_step": 195.11148489539616,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0888559390410916,
      "best_epoch": 5,
      "mem_rss_mb": 720.0,
      "mem_peak_rss_mb": 720.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 9,
      "train_kl": 0.09754171936718886,
      "val_kl": 0.08781289795014073,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.17601823806763,
      "ms_per_step": 196.07718522883644,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08781289795014073,
      "best_epoch": 9,
      "mem_rss_mb": 731.4,
      "mem_peak_rss_mb": 731.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 10,
      "train_kl": 0.09557384870351182,
      "val_kl": 0.08554316532215683,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.78414416313171,
      "ms_per_step": 197.75246325931602,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08554316532215683,
      "best_epoch": 10,
      "mem_rss_mb": 744.0,
      "mem_peak_rss_mb": 744.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 11,
      "train_kl": 0.0956649506880232,
      "val_kl": 0.08657222989822802,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.49508094787598,
      "ms_per_step": 199.7109667985564,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08554316532215683,
      "best_epoch": 10,
      "mem_rss_mb": 755.4,
      "mem_peak_rss_mb": 755.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 12,
      "train_kl": 0.09373170919408483,
      "val_kl": 0.0840783402999002,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.22753930091858,
      "ms_per_step": 201.72875840473438,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0840783402999002,
      "best_epoch": 12,
      "mem_rss_mb": 767.9,
      "mem_peak_rss_mb": 767.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 13,
      "train_kl": 0.09328062362332647,
      "val_kl": 0.08525742504892032,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.54140591621399,
      "ms_per_step": 202.59340472786224,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0840783402999002,
      "best_epoch": 12,
      "mem_rss_mb": 779.2,
      "mem_peak_rss_mb": 779.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 14,
      "train_kl": 0.09216729719858853,
      "val_kl": 0.08606945524763125,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.68636107444763,
      "ms_per_step": 202.9927302326381,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0840783402999002,
      "best_epoch": 12,
      "mem_rss_mb": 791.0,
      "mem_peak_rss_mb": 791.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 15,
      "train_kl": 0.0903576842557957,
      "val_kl": 0.08976776102878536,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.90730595588684,
      "ms_per_step": 203.60139381787008,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0840783402999002,
      "best_epoch": 12,
      "mem_rss_mb": 802.8,
      "mem_peak_rss_mb": 802.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 16,
      "train_kl": 0.0901176981402166,
      "val_kl": 0.08972571882956698,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.04439496994019,
      "ms_per_step": 203.97904950396745,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0840783402999002,
      "best_epoch": 12,
      "mem_rss_mb": 813.6,
      "mem_peak_rss_mb": 813.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 17,
      "train_kl": 0.08891128580350192,
      "val_kl": 0.0836028672417125,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.2130560874939,
      "ms_per_step": 204.44368068180137,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0836028672417125,
      "best_epoch": 17,
      "mem_rss_mb": 825.2,
      "mem_peak_rss_mb": 825.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 18,
      "train_kl": 0.08817536091385794,
      "val_kl": 0.08297280127188231,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.40563797950745,
      "ms_per_step": 204.97420930993786,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 836.7,
      "mem_peak_rss_mb": 836.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 19,
      "train_kl": 0.0879241960641438,
      "val_kl": 0.08702802413179796,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.72453808784485,
      "ms_per_step": 205.85272200508223,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 848.7,
      "mem_peak_rss_mb": 848.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 20,
      "train_kl": 0.0881576257919477,
      "val_kl": 0.08351597685108011,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.96122980117798,
      "ms_per_step": 206.50476529250133,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 860.2,
      "mem_peak_rss_mb": 860.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 21,
      "train_kl": 0.08751357201045538,
      "val_kl": 0.08526395469273686,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.21236419677734,
      "ms_per_step": 185.15802809029572,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 872.1,
      "mem_peak_rss_mb": 872.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 22,
      "train_kl": 0.08663862223221251,
      "val_kl": 0.08549022602530765,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.31421685218811,
      "ms_per_step": 185.4386139178736,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 884.6,
      "mem_peak_rss_mb": 884.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 23,
      "train_kl": 0.08682539506966745,
      "val_kl": 0.08634877493014148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.36165380477905,
      "ms_per_step": 185.56929422804146,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 895.9,
      "mem_peak_rss_mb": 895.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 24,
      "train_kl": 0.08701430070252458,
      "val_kl": 0.08323431490411211,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.48632097244263,
      "ms_per_step": 185.91272995163257,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 907.4,
      "mem_peak_rss_mb": 907.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 25,
      "train_kl": 0.08669677805719954,
      "val_kl": 0.08740295312195746,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.85265302658081,
      "ms_per_step": 186.92190916413446,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 919.5,
      "mem_peak_rss_mb": 919.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 26,
      "train_kl": 0.08648450437615068,
      "val_kl": 0.08681046768257625,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.17533278465271,
      "ms_per_step": 187.81083411750058,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 931.7,
      "mem_peak_rss_mb": 931.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08579879704626796,
      "val_kl": 0.0876140051377864,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.5184121131897,
      "ms_per_step": 188.75595623468237,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 943.5,
      "mem_peak_rss_mb": 943.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 28,
      "train_kl": 0.08548708707504693,
      "val_kl": 0.08418191494898493,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.19246196746826,
      "ms_per_step": 190.6128428855875,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 955.3,
      "mem_peak_rss_mb": 955.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 29,
      "train_kl": 0.08574064305826981,
      "val_kl": 0.08687446859307879,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.60280394554138,
      "ms_per_step": 191.74326155796524,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 967.0,
      "mem_peak_rss_mb": 967.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 30,
      "train_kl": 0.0862366782280696,
      "val_kl": 0.08873505174573455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.86859798431396,
      "ms_per_step": 192.4754765408098,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 979.8,
      "mem_peak_rss_mb": 979.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 31,
      "train_kl": 0.08576290654249427,
      "val_kl": 0.08403183455913808,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.1808168888092,
      "ms_per_step": 193.33558371572784,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 994.0,
      "mem_peak_rss_mb": 994.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 32,
      "train_kl": 0.08534746161423439,
      "val_kl": 0.08882455998677141,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.15396189689636,
      "ms_per_step": 193.26160302175307,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1004.8,
      "mem_peak_rss_mb": 1004.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 33,
      "train_kl": 0.08554548294008928,
      "val_kl": 0.08867388794429353,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.31448912620544,
      "ms_per_step": 193.7038267939544,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1016.0,
      "mem_peak_rss_mb": 1016.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 34,
      "train_kl": 0.08549938110773228,
      "val_kl": 0.08703489289182911,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.37215304374695,
      "ms_per_step": 193.86268056128637,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1028.5,
      "mem_peak_rss_mb": 1028.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 35,
      "train_kl": 0.08551224039934227,
      "val_kl": 0.08465269526686194,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.2398509979248,
      "ms_per_step": 185.233749305578,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1040.2,
      "mem_peak_rss_mb": 1040.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 36,
      "train_kl": 0.08578488158867707,
      "val_kl": 0.09143423774811436,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.35367393493652,
      "ms_per_step": 185.5473111155276,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1052.9,
      "mem_peak_rss_mb": 1052.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 37,
      "train_kl": 0.08581213173828506,
      "val_kl": 0.08871851500427615,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.37151503562927,
      "ms_per_step": 185.59646015324867,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1064.5,
      "mem_peak_rss_mb": 1064.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 38,
      "train_kl": 0.08508501824802275,
      "val_kl": 0.09055034646094745,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.5211431980133,
      "ms_per_step": 186.00865894769507,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08297280127188231,
      "best_epoch": 18,
      "mem_rss_mb": 1075.7,
      "mem_peak_rss_mb": 1075.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    }
  ],
  "duration_seconds": 2731.031399011612,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1076 MB; peak mps_driver_allocated 1229 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=10)",
    "params_total": 601062,
    "params_trainable": 601058,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_ff": 1024,
      "dropout": 0.2474417505,
      "fc_dropout": 0.001834363147,
      "head_dropout": 0.006436888576,
      "patch_len": 8,
      "stride": 2,
      "padding_patch": "None",
      "revin": 0,
      "affine": 0,
      "subtract_last": 0,
      "decomposition": 1,
      "kernel_size": 25,
      "individual": 0
    },
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_patchtst_10f_plain_s43",
  "arch": "patchtst",
  "mode": "plain",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 10f (HiC) seed 43: best val(chr6) KL 0.08297 at epoch 18 (38/100 epochs run, cap_binding=False); test(chr9) KL 0.08503, Sp 0.8538. reload_delta=0.00e+00

