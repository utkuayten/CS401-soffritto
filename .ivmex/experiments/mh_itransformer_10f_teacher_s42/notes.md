# Run mh_itransformer_10f_teacher_s42

- **created_at:** 2026-12-23T12:17:34+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_itransformer_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14111 | 0.08539 | nan | 22.5 | 62.0 |
| 2 | 0.07233 | 0.07168 | nan | 22.0 | 60.5 |
| 3 | 0.06583 | 0.06864 | nan | 22.0 | 60.7 |
| 4 | 0.06317 | 0.06937 | nan | 22.1 | 60.9 |
| 5 | 0.06174 | 0.06462 | nan | 22.1 | 61.0 |
| 6 | 0.06059 | 0.06886 | nan | 22.2 | 61.1 |
| 7 | 0.06024 | 0.06436 | nan | 22.3 | 61.4 |
| 8 | 0.05925 | 0.06301 | nan | 22.3 | 61.4 |
| 9 | 0.05918 | 0.06576 | nan | 22.4 | 61.6 |
| 10 | 0.05850 | 0.06614 | nan | 22.4 | 61.6 |
| 11 | 0.05780 | 0.06405 | nan | 22.4 | 61.8 |
| 12 | 0.05793 | 0.06395 | nan | 22.5 | 61.9 |
| 13 | 0.05746 | 0.06214 | nan | 22.5 | 61.9 |
| 14 | 0.05727 | 0.06475 | nan | 22.5 | 62.1 |
| 15 | 0.05639 | 0.06292 | nan | 22.5 | 62.1 |
| 16 | 0.05617 | 0.06248 | nan | 22.6 | 62.2 |
| 17 | 0.05594 | 0.06526 | nan | 22.6 | 62.2 |
| 18 | 0.05585 | 0.06392 | nan | 22.6 | 62.3 |
| 19 | 0.05500 | 0.06244 | nan | 22.6 | 62.4 |
| 20 | 0.05445 | 0.06301 | nan | 22.6 | 62.4 |
| 21 | 0.05448 | 0.06139 | nan | 22.7 | 62.4 |
| 22 | 0.05395 | 0.06397 | nan | 22.7 | 62.6 |
| 23 | 0.05347 | 0.06418 | nan | 22.7 | 62.5 |
| 24 | 0.05296 | 0.06175 | nan | 22.7 | 62.4 |
| 25 | 0.05226 | 0.06129 | nan | 22.7 | 62.5 |
| 26 | 0.05224 | 0.06337 | nan | 22.7 | 62.4 |
| 27 | 0.05212 | 0.06433 | nan | 22.7 | 62.5 |
| 28 | 0.05160 | 0.06310 | nan | 22.7 | 62.5 |
| 29 | 0.05083 | 0.06114 | nan | 22.7 | 62.6 |
| 30 | 0.05047 | 0.06222 | nan | 22.7 | 62.5 |
| 31 | 0.04979 | 0.06419 | nan | 22.7 | 62.6 |
| 32 | 0.04949 | 0.06358 | nan | 22.7 | 62.6 |
| 33 | 0.04892 | 0.06200 | nan | 22.8 | 62.7 |
| 34 | 0.04809 | 0.06480 | nan | 22.8 | 62.7 |
| 35 | 0.04787 | 0.06250 | nan | 22.8 | 62.8 |
| 36 | 0.04706 | 0.06248 | nan | 22.8 | 62.8 |
| 37 | 0.04691 | 0.06443 | nan | 22.9 | 63.0 |
| 38 | 0.04657 | 0.06315 | nan | 22.9 | 63.2 |
| 39 | 0.04570 | 0.06208 | nan | 22.9 | 63.2 |
| 40 | 0.04532 | 0.06594 | nan | 23.0 | 63.3 |
| 41 | 0.04470 | 0.06374 | nan | 23.0 | 63.3 |
| 42 | 0.04369 | 0.06497 | nan | 23.0 | 63.4 |
| 43 | 0.04346 | 0.06499 | nan | 23.0 | 63.4 |
| 44 | 0.04318 | 0.06633 | nan | 23.1 | 63.6 |
| 45 | 0.04240 | 0.06858 | nan | 23.2 | 63.8 |
| 46 | 0.04220 | 0.06573 | nan | 23.2 | 63.9 |
| 47 | 0.04127 | 0.06651 | nan | 23.2 | 63.9 |
| 48 | 0.04117 | 0.06702 | nan | 23.3 | 64.1 |
| 49 | 0.04099 | 0.06537 | nan | 23.3 | 64.1 |
| 50 | 0.04031 | 0.06711 | nan | 23.3 | 64.2 |
| 51 | 0.03927 | 0.07027 | nan | 23.4 | 64.4 |
| 52 | 0.03915 | 0.06648 | nan | 23.5 | 64.6 |
| 53 | 0.03895 | 0.06565 | nan | 23.5 | 64.9 |
| 54 | 0.03837 | 0.06884 | nan | 23.6 | 65.0 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.06114016328333368,
    "best_epoch": 29,
    "epochs_run": 54,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0611400783632533,
      "MAE": 0.01295821216247232,
      "MSE": 0.0004113340451052588,
      "RMSE": 0.020281371874339732,
      "SpearmanR": 0.9229565794231189,
      "Wasserstein": 0.5576824016630347,
      "KSstat": 0.29901812688821755,
      "KL_batchmean_rows": 0.06114016328333368
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06595424797895506,
      "MAE": 0.013184227252813352,
      "MSE": 0.00043311928752979244,
      "RMSE": 0.020811518145723833,
      "SpearmanR": 0.9038542191349372,
      "Wasserstein": 0.5881905958008674,
      "KSstat": 0.2941701197053407,
      "KL_batchmean_rows": 0.065954333730385
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14110720953993888,
      "val_kl": 0.08539243954546141,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.494270086288452,
      "ms_per_step": 61.96768618812246,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08539243954546141,
      "best_epoch": 1,
      "mem_rss_mb": 727.0,
      "mem_peak_rss_mb": 727.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07233036480864546,
      "val_kl": 0.07168434825908741,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.9600830078125,
      "ms_per_step": 60.496096440254824,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07168434825908741,
      "best_epoch": 2,
      "mem_rss_mb": 793.2,
      "mem_peak_rss_mb": 793.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 3,
      "train_kl": 0.06582670057443876,
      "val_kl": 0.06864071857533066,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.045630931854248,
      "ms_per_step": 60.73176565249104,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06864071857533066,
      "best_epoch": 3,
      "mem_rss_mb": 827.9,
      "mem_peak_rss_mb": 827.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 4,
      "train_kl": 0.0631733724729417,
      "val_kl": 0.06936897799327654,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.105600118637085,
      "ms_per_step": 60.89697002379362,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06864071857533066,
      "best_epoch": 3,
      "mem_rss_mb": 851.0,
      "mem_peak_rss_mb": 851.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 5,
      "train_kl": 0.061741856596440325,
      "val_kl": 0.06462320921284194,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.14984703063965,
      "ms_per_step": 61.01886234335991,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06462320921284194,
      "best_epoch": 5,
      "mem_rss_mb": 867.6,
      "mem_peak_rss_mb": 867.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 6,
      "train_kl": 0.06058940183648393,
      "val_kl": 0.0688582319507426,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.189529180526733,
      "ms_per_step": 61.128179560679705,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06462320921284194,
      "best_epoch": 5,
      "mem_rss_mb": 885.4,
      "mem_peak_rss_mb": 885.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 7,
      "train_kl": 0.060244767195429684,
      "val_kl": 0.06436338395870704,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.290892124176025,
      "ms_per_step": 61.40741632004415,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06436338395870704,
      "best_epoch": 7,
      "mem_rss_mb": 897.6,
      "mem_peak_rss_mb": 897.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 8,
      "train_kl": 0.05925437006534952,
      "val_kl": 0.06301150754139143,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.271686792373657,
      "ms_per_step": 61.35450906989988,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06301150754139143,
      "best_epoch": 8,
      "mem_rss_mb": 913.9,
      "mem_peak_rss_mb": 913.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 9,
      "train_kl": 0.05917554234793364,
      "val_kl": 0.06576468245860673,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.353307008743286,
      "ms_per_step": 61.57935815080795,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06301150754139143,
      "best_epoch": 8,
      "mem_rss_mb": 935.7,
      "mem_peak_rss_mb": 935.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 10,
      "train_kl": 0.05849805050439743,
      "val_kl": 0.0661438923227823,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.353302001953125,
      "ms_per_step": 61.57934435799759,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06301150754139143,
      "best_epoch": 8,
      "mem_rss_mb": 947.6,
      "mem_peak_rss_mb": 947.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 11,
      "train_kl": 0.05780432393810309,
      "val_kl": 0.06405083348023567,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.41902208328247,
      "ms_per_step": 61.7603914140013,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06301150754139143,
      "best_epoch": 8,
      "mem_rss_mb": 969.5,
      "mem_peak_rss_mb": 969.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 12,
      "train_kl": 0.057929308700167444,
      "val_kl": 0.06394515642586791,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.465827226638794,
      "ms_per_step": 61.88933120286169,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06301150754139143,
      "best_epoch": 8,
      "mem_rss_mb": 982.8,
      "mem_peak_rss_mb": 982.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 13,
      "train_kl": 0.05746253284294743,
      "val_kl": 0.06214126085586778,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.474127769470215,
      "ms_per_step": 61.91219771203916,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 998.6,
      "mem_peak_rss_mb": 998.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 14,
      "train_kl": 0.057266030101408315,
      "val_kl": 0.06475112272533405,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.524420022964478,
      "ms_per_step": 62.050743864915916,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1014.0,
      "mem_peak_rss_mb": 1014.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 15,
      "train_kl": 0.056385077792668804,
      "val_kl": 0.0629164664046642,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.547017812728882,
      "ms_per_step": 62.11299672928067,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1033.0,
      "mem_peak_rss_mb": 1033.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 16,
      "train_kl": 0.056169319107676995,
      "val_kl": 0.06248133449035829,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.589455127716064,
      "ms_per_step": 62.22990393310211,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1044.8,
      "mem_peak_rss_mb": 1044.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 17,
      "train_kl": 0.05594249148712014,
      "val_kl": 0.06526306215729959,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.59161615371704,
      "ms_per_step": 62.23585717277422,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1056.7,
      "mem_peak_rss_mb": 1056.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 18,
      "train_kl": 0.05585080833679717,
      "val_kl": 0.0639245851522486,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.620093822479248,
      "ms_per_step": 62.314308050907016,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1070.0,
      "mem_peak_rss_mb": 1070.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 19,
      "train_kl": 0.05499802425134281,
      "val_kl": 0.06244018128271189,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.64788508415222,
      "ms_per_step": 62.390868000419346,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1086.4,
      "mem_peak_rss_mb": 1086.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 20,
      "train_kl": 0.05445310310268205,
      "val_kl": 0.0630122674555937,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.644022941589355,
      "ms_per_step": 62.38022848922687,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06214126085586778,
      "best_epoch": 13,
      "mem_rss_mb": 1097.6,
      "mem_peak_rss_mb": 1097.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 21,
      "train_kl": 0.054483180224238675,
      "val_kl": 0.0613910424385186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.66363286972046,
      "ms_per_step": 62.43425032980843,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0613910424385186,
      "best_epoch": 21,
      "mem_rss_mb": 1109.2,
      "mem_peak_rss_mb": 1109.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 22,
      "train_kl": 0.05395402076856821,
      "val_kl": 0.06397212005453888,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.709113121032715,
      "ms_per_step": 62.55954027832704,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0613910424385186,
      "best_epoch": 21,
      "mem_rss_mb": 1123.0,
      "mem_peak_rss_mb": 1123.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 23,
      "train_kl": 0.05347395671875352,
      "val_kl": 0.06417880850616178,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.67076086997986,
      "ms_per_step": 62.45388669415939,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0613910424385186,
      "best_epoch": 21,
      "mem_rss_mb": 1134.8,
      "mem_peak_rss_mb": 1134.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 24,
      "train_kl": 0.052957968668339996,
      "val_kl": 0.061745835214943326,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.666822910308838,
      "ms_per_step": 62.443038320410025,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0613910424385186,
      "best_epoch": 21,
      "mem_rss_mb": 1146.5,
      "mem_peak_rss_mb": 1146.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 25,
      "train_kl": 0.05226017809768025,
      "val_kl": 0.06129201229245281,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.689860820770264,
      "ms_per_step": 62.506503638485576,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06129201229245281,
      "best_epoch": 25,
      "mem_rss_mb": 1158.8,
      "mem_peak_rss_mb": 1158.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 26,
      "train_kl": 0.05224056660964798,
      "val_kl": 0.06337060726661337,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.658870220184326,
      "ms_per_step": 62.42113008315241,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06129201229245281,
      "best_epoch": 25,
      "mem_rss_mb": 1170.7,
      "mem_peak_rss_mb": 1170.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 27,
      "train_kl": 0.052121441811323166,
      "val_kl": 0.06433290354794965,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.680049180984497,
      "ms_per_step": 62.479474327780984,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06129201229245281,
      "best_epoch": 25,
      "mem_rss_mb": 1184.6,
      "mem_peak_rss_mb": 1184.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 28,
      "train_kl": 0.051595118184145486,
      "val_kl": 0.0631041241556496,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.696608066558838,
      "ms_per_step": 62.52509109244859,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06129201229245281,
      "best_epoch": 25,
      "mem_rss_mb": 1203.5,
      "mem_peak_rss_mb": 1203.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 29,
      "train_kl": 0.05083259803656048,
      "val_kl": 0.06114016328333368,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.71805500984192,
      "ms_per_step": 62.58417358083173,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1214.9,
      "mem_peak_rss_mb": 1214.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 30,
      "train_kl": 0.05046514203110017,
      "val_kl": 0.062219008938423456,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.700072050094604,
      "ms_per_step": 62.53463374681709,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1236.8,
      "mem_peak_rss_mb": 1236.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 31,
      "train_kl": 0.04978842270809428,
      "val_kl": 0.0641925844901278,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.707216262817383,
      "ms_per_step": 62.554314773601604,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1248.5,
      "mem_peak_rss_mb": 1248.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 32,
      "train_kl": 0.0494850757467681,
      "val_kl": 0.06357502937316895,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.715009212493896,
      "ms_per_step": 62.57578295452864,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1269.0,
      "mem_peak_rss_mb": 1269.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 33,
      "train_kl": 0.04891567334491688,
      "val_kl": 0.06200291786309095,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.75678300857544,
      "ms_per_step": 62.690862282576965,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1280.7,
      "mem_peak_rss_mb": 1280.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 34,
      "train_kl": 0.04808790735469377,
      "val_kl": 0.06480122347252606,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.751272916793823,
      "ms_per_step": 62.67568296637417,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1293.7,
      "mem_peak_rss_mb": 1293.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 35,
      "train_kl": 0.04786811604808513,
      "val_kl": 0.062496107942748284,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.784003973007202,
      "ms_per_step": 62.765851165309094,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1305.4,
      "mem_peak_rss_mb": 1305.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 36,
      "train_kl": 0.0470604640803718,
      "val_kl": 0.06247968961825184,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.81318187713623,
      "ms_per_step": 62.846231066490994,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1316.9,
      "mem_peak_rss_mb": 1316.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 37,
      "train_kl": 0.04690569690518471,
      "val_kl": 0.06443404546317016,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.886412143707275,
      "ms_per_step": 63.04796733803657,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1328.5,
      "mem_peak_rss_mb": 1328.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 38,
      "train_kl": 0.046573453041476,
      "val_kl": 0.06315424975311648,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.92563509941101,
      "ms_per_step": 63.15601955760609,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1341.0,
      "mem_peak_rss_mb": 1341.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 39,
      "train_kl": 0.04569788993472239,
      "val_kl": 0.062080605152510446,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.93166995048523,
      "ms_per_step": 63.17264449169485,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1357.8,
      "mem_peak_rss_mb": 1357.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 40,
      "train_kl": 0.045322813083399756,
      "val_kl": 0.06593631545582566,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.971943378448486,
      "ms_per_step": 63.283590574238254,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1369.0,
      "mem_peak_rss_mb": 1369.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 41,
      "train_kl": 0.04470460136362015,
      "val_kl": 0.06374420500233814,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.993666887283325,
      "ms_per_step": 63.343434951193736,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1380.8,
      "mem_peak_rss_mb": 1380.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 42,
      "train_kl": 0.043692396476495365,
      "val_kl": 0.06496567279550604,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.9998939037323,
      "ms_per_step": 63.36058926648016,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1392.5,
      "mem_peak_rss_mb": 1392.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 43,
      "train_kl": 0.04345713086816234,
      "val_kl": 0.06499038751031697,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.008177042007446,
      "ms_per_step": 63.38340782922162,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1406.3,
      "mem_peak_rss_mb": 1406.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 44,
      "train_kl": 0.04318449059219071,
      "val_kl": 0.06633274483176517,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.102649211883545,
      "ms_per_step": 63.64366174072602,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1419.6,
      "mem_peak_rss_mb": 1419.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 45,
      "train_kl": 0.0423989134017101,
      "val_kl": 0.06858297330735313,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.15733289718628,
      "ms_per_step": 63.79430550189058,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1431.6,
      "mem_peak_rss_mb": 1431.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 46,
      "train_kl": 0.04220260615068034,
      "val_kl": 0.06573078409062412,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.189918994903564,
      "ms_per_step": 63.884074366125525,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1443.4,
      "mem_peak_rss_mb": 1443.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 47,
      "train_kl": 0.041265304433823286,
      "val_kl": 0.06650963881224664,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.182400703430176,
      "ms_per_step": 63.86336281936688,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1455.2,
      "mem_peak_rss_mb": 1455.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 48,
      "train_kl": 0.04116629744487361,
      "val_kl": 0.06701615152042077,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.256364107131958,
      "ms_per_step": 64.06711875242964,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1474.4,
      "mem_peak_rss_mb": 1474.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 49,
      "train_kl": 0.04099003147569898,
      "val_kl": 0.06537385462274004,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.25046968460083,
      "ms_per_step": 64.05088067383149,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1486.2,
      "mem_peak_rss_mb": 1486.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 50,
      "train_kl": 0.040307243967803386,
      "val_kl": 0.06711224342761082,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.290251970291138,
      "ms_per_step": 64.16047374735851,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1498.0,
      "mem_peak_rss_mb": 1498.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 51,
      "train_kl": 0.03926674981624627,
      "val_kl": 0.07027056123554887,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.37213706970215,
      "ms_per_step": 64.38605253361473,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1511.8,
      "mem_peak_rss_mb": 1511.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 52,
      "train_kl": 0.03915031141917075,
      "val_kl": 0.06647900944389966,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.459267139434814,
      "ms_per_step": 64.62608027392511,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1532.0,
      "mem_peak_rss_mb": 1532.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 53,
      "train_kl": 0.038952640706760494,
      "val_kl": 0.06565351759919227,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.54117512702942,
      "ms_per_step": 64.8517221130287,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1543.6,
      "mem_peak_rss_mb": 1543.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 54,
      "train_kl": 0.038366920891995275,
      "val_kl": 0.06884411296095373,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.59237003326416,
      "ms_per_step": 64.99275491257345,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06114016328333368,
      "best_epoch": 29,
      "mem_rss_mb": 1559.7,
      "mem_peak_rss_mb": 1559.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    }
  ],
  "duration_seconds": 1264.0348596572876,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1560 MB; peak mps_driver_allocated 1195 MB"
  },
  "model": {
    "name": "itransformer[teacher_history](enc_in=10)",
    "params_total": 3048721,
    "params_trainable": 2710273,
    "arch_hparams": {
      "d_model": 256,
      "n_heads": 2,
      "e_layers": 2,
      "d_ff": 2048,
      "dropout": 0.1572093622,
      "factor": 2,
      "embed": "timeF",
      "freq": "w",
      "use_norm": 0,
      "activation": "gelu"
    },
    "cond_hparams": {
      "d_cond": 64,
      "n_heads": 4,
      "n_layers": 1,
      "d_ff": 128,
      "dropout": 0.0
    },
    "teacher": {
      "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
      "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
      "hidden_dim": 64,
      "num_layers": 4,
      "input_dim": 9,
      "num_classes": 16,
      "n_params": 338448,
      "hp_json_values": {
        "hidden_size": 64,
        "num_layers": 4
      },
      "inferred_from_state_dict": {
        "hidden": 64,
        "layers": 4,
        "input_dim": 9,
        "num_classes": 16
      },
      "cell": "H1",
      "frozen": true,
      "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
    }
  },
  "teacher": {
    "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
    "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
    "hidden_dim": 64,
    "num_layers": 4,
    "input_dim": 9,
    "num_classes": 16,
    "n_params": 338448,
    "hp_json_values": {
      "hidden_size": 64,
      "num_layers": 4
    },
    "inferred_from_state_dict": {
      "hidden": 64,
      "layers": 4,
      "input_dim": 9,
      "num_classes": 16
    },
    "cell": "H1",
    "frozen": true,
    "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
  },
  "run_id": "mh_itransformer_10f_teacher_s42",
  "arch": "itransformer",
  "mode": "teacher_history",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [teacher_history] 10f (HiC) seed 42: best val(chr6) KL 0.06114 at epoch 29 (54/150 epochs run, cap_binding=False); test(chr9) KL 0.06595, Sp 0.9039. reload_delta=0.00e+00

