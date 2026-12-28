# Run mh_patchtst_10f_teacher_s43

- **created_at:** 2026-12-24T07:23:26+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=43
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 43 --device mps --run_id mh_patchtst_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed43`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14393 | 0.07615 | nan | 84.0 | 231.3 |
| 2 | 0.07203 | 0.07821 | nan | 83.4 | 229.7 |
| 3 | 0.06810 | 0.07230 | nan | 83.4 | 229.9 |
| 4 | 0.06524 | 0.07258 | nan | 83.4 | 229.7 |
| 5 | 0.06336 | 0.06738 | nan | 79.7 | 219.5 |
| 6 | 0.06203 | 0.06724 | nan | 72.7 | 200.2 |
| 7 | 0.06062 | 0.06458 | nan | 72.7 | 200.3 |
| 8 | 0.05958 | 0.06337 | nan | 72.9 | 200.8 |
| 9 | 0.05866 | 0.06306 | nan | 72.8 | 200.5 |
| 10 | 0.05779 | 0.06474 | nan | 72.8 | 200.7 |
| 11 | 0.05768 | 0.06850 | nan | 73.0 | 201.1 |
| 12 | 0.05676 | 0.06253 | nan | 73.2 | 201.8 |
| 13 | 0.05657 | 0.06242 | nan | 73.6 | 202.7 |
| 14 | 0.05624 | 0.06175 | nan | 74.1 | 204.0 |
| 15 | 0.05573 | 0.06336 | nan | 74.5 | 205.3 |
| 16 | 0.05565 | 0.06697 | nan | 74.9 | 206.4 |
| 17 | 0.05512 | 0.06112 | nan | 75.3 | 207.3 |
| 18 | 0.05497 | 0.06253 | nan | 75.5 | 208.0 |
| 19 | 0.05467 | 0.06231 | nan | 76.1 | 209.6 |
| 20 | 0.05434 | 0.06073 | nan | 76.5 | 210.7 |
| 21 | 0.05394 | 0.06077 | nan | 76.9 | 211.8 |
| 22 | 0.05347 | 0.06418 | nan | 77.5 | 213.6 |
| 23 | 0.05383 | 0.06297 | nan | 78.3 | 215.8 |
| 24 | 0.05365 | 0.05920 | nan | 79.0 | 217.5 |
| 25 | 0.05343 | 0.06123 | nan | 79.6 | 219.2 |
| 26 | 0.05314 | 0.06131 | nan | 79.9 | 220.0 |
| 27 | 0.05285 | 0.06139 | nan | 80.1 | 220.6 |
| 28 | 0.05272 | 0.06198 | nan | 80.2 | 220.9 |
| 29 | 0.05238 | 0.06292 | nan | 80.4 | 221.4 |
| 30 | 0.05224 | 0.06027 | nan | 80.6 | 222.0 |
| 31 | 0.05227 | 0.06029 | nan | 81.0 | 223.1 |
| 32 | 0.05208 | 0.05924 | nan | 81.5 | 224.6 |
| 33 | 0.05188 | 0.06026 | nan | 81.8 | 225.3 |
| 34 | 0.05162 | 0.05838 | nan | 81.9 | 225.7 |
| 35 | 0.05171 | 0.06175 | nan | 82.4 | 227.1 |
| 36 | 0.05129 | 0.05942 | nan | 82.9 | 228.3 |
| 37 | 0.05133 | 0.06125 | nan | 83.3 | 229.5 |
| 38 | 0.05109 | 0.06058 | nan | 83.6 | 230.2 |
| 39 | 0.05102 | 0.06109 | nan | 83.7 | 230.6 |
| 40 | 0.05111 | 0.05959 | nan | 83.6 | 230.4 |
| 41 | 0.05098 | 0.05943 | nan | 83.5 | 230.2 |
| 42 | 0.05061 | 0.05835 | nan | 83.5 | 230.1 |
| 43 | 0.05018 | 0.05961 | nan | 78.1 | 215.1 |
| 44 | 0.05010 | 0.06155 | nan | 72.7 | 200.3 |
| 45 | 0.04977 | 0.05887 | nan | 72.9 | 200.7 |
| 46 | 0.04968 | 0.06148 | nan | 73.0 | 201.0 |
| 47 | 0.05003 | 0.05941 | nan | 73.1 | 201.5 |
| 48 | 0.04952 | 0.05853 | nan | 73.5 | 202.6 |
| 49 | 0.04910 | 0.06151 | nan | 74.0 | 204.0 |
| 50 | 0.04923 | 0.05953 | nan | 74.6 | 205.6 |
| 51 | 0.04894 | 0.05935 | nan | 75.1 | 207.0 |
| 52 | 0.04910 | 0.06105 | nan | 72.9 | 200.9 |
| 53 | 0.04868 | 0.06156 | nan | 72.9 | 200.8 |
| 54 | 0.04859 | 0.06035 | nan | 72.9 | 200.9 |
| 55 | 0.04833 | 0.05986 | nan | 73.1 | 201.4 |
| 56 | 0.04834 | 0.06080 | nan | 73.5 | 202.6 |
| 57 | 0.04804 | 0.05906 | nan | 73.8 | 203.4 |
| 58 | 0.04765 | 0.06066 | nan | 74.3 | 204.6 |
| 59 | 0.04790 | 0.05929 | nan | 74.8 | 206.1 |
| 60 | 0.04753 | 0.06178 | nan | 75.3 | 207.4 |
| 61 | 0.04760 | 0.06163 | nan | 75.5 | 208.0 |
| 62 | 0.04731 | 0.05993 | nan | 75.8 | 208.7 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.05834857329861275,
    "best_epoch": 42,
    "epochs_run": 62,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05834848843026454,
      "MAE": 0.01260954298189624,
      "MSE": 0.00039228444110425367,
      "RMSE": 0.01980617179326317,
      "SpearmanR": 0.9248574727457967,
      "Wasserstein": 0.5445939290183038,
      "KSstat": 0.29871601208459214,
      "KL_batchmean_rows": 0.05834857329861275
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06523694396532394,
      "MAE": 0.013238637106401857,
      "MSE": 0.0004424389340397357,
      "RMSE": 0.021034232432863714,
      "SpearmanR": 0.902165409500871,
      "Wasserstein": 0.5875021498024602,
      "KSstat": 0.29293278084714547,
      "KL_batchmean_rows": 0.06523702706640816
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14393454305724993,
      "val_kl": 0.07614998414077068,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.97471404075623,
      "ms_per_step": 231.3353003877582,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07614998414077068,
      "best_epoch": 1,
      "mem_rss_mb": 752.2,
      "mem_peak_rss_mb": 752.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07203142903232049,
      "val_kl": 0.07820993982413024,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.3795838356018,
      "ms_per_step": 229.69582323857247,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07614998414077068,
      "best_epoch": 1,
      "mem_rss_mb": 812.8,
      "mem_peak_rss_mb": 812.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 3,
      "train_kl": 0.06810128973083719,
      "val_kl": 0.0723044417055712,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.43826699256897,
      "ms_per_step": 229.8574848280137,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0723044417055712,
      "best_epoch": 3,
      "mem_rss_mb": 833.1,
      "mem_peak_rss_mb": 833.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 4,
      "train_kl": 0.06523599876886228,
      "val_kl": 0.07258236040881753,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.38591885566711,
      "ms_per_step": 229.7132750844824,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0723044417055712,
      "best_epoch": 3,
      "mem_rss_mb": 859.0,
      "mem_peak_rss_mb": 859.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 5,
      "train_kl": 0.06335844872288468,
      "val_kl": 0.06738154938573923,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.69454598426819,
      "ms_per_step": 219.54420381341097,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06738154938573923,
      "best_epoch": 5,
      "mem_rss_mb": 878.8,
      "mem_peak_rss_mb": 878.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 6,
      "train_kl": 0.062025650104215325,
      "val_kl": 0.06723999977111816,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.68582487106323,
      "ms_per_step": 200.23643215168934,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06723999977111816,
      "best_epoch": 6,
      "mem_rss_mb": 895.0,
      "mem_peak_rss_mb": 895.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 7,
      "train_kl": 0.06062188451037263,
      "val_kl": 0.06458258139042695,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.69646573066711,
      "ms_per_step": 200.26574581450996,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06458258139042695,
      "best_epoch": 7,
      "mem_rss_mb": 913.6,
      "mem_peak_rss_mb": 913.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 8,
      "train_kl": 0.059575909692229645,
      "val_kl": 0.06337385148800392,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.88015508651733,
      "ms_per_step": 200.7717770978439,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06337385148800392,
      "best_epoch": 8,
      "mem_rss_mb": 933.3,
      "mem_peak_rss_mb": 933.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 9,
      "train_kl": 0.05865572635135703,
      "val_kl": 0.06306089591403742,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.77148222923279,
      "ms_per_step": 200.47240283535203,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06306089591403742,
      "best_epoch": 9,
      "mem_rss_mb": 951.0,
      "mem_peak_rss_mb": 951.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 10,
      "train_kl": 0.05779466129449445,
      "val_kl": 0.06474485685457997,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.84339594841003,
      "ms_per_step": 200.67051225457308,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06306089591403742,
      "best_epoch": 9,
      "mem_rss_mb": 972.0,
      "mem_peak_rss_mb": 972.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 11,
      "train_kl": 0.05768374012931976,
      "val_kl": 0.0684974723712195,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.00234603881836,
      "ms_per_step": 201.10839129151063,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06306089591403742,
      "best_epoch": 9,
      "mem_rss_mb": 989.6,
      "mem_peak_rss_mb": 989.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 12,
      "train_kl": 0.056756118738372136,
      "val_kl": 0.0625314567024254,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.24455714225769,
      "ms_per_step": 201.77563951035177,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0625314567024254,
      "best_epoch": 12,
      "mem_rss_mb": 1010.1,
      "mem_peak_rss_mb": 1010.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 13,
      "train_kl": 0.05657017776952959,
      "val_kl": 0.062423714122023105,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.57967185974121,
      "ms_per_step": 202.69882055025127,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.062423714122023105,
      "best_epoch": 13,
      "mem_rss_mb": 1034.2,
      "mem_peak_rss_mb": 1034.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 14,
      "train_kl": 0.05623880568532576,
      "val_kl": 0.0617534713802741,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.06875085830688,
      "ms_per_step": 204.04614561517047,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0617534713802741,
      "best_epoch": 14,
      "mem_rss_mb": 1054.5,
      "mem_peak_rss_mb": 1054.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 15,
      "train_kl": 0.05572674782643962,
      "val_kl": 0.063357105572058,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.51812887191772,
      "ms_per_step": 205.2841015755309,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0617534713802741,
      "best_epoch": 14,
      "mem_rss_mb": 1073.4,
      "mem_peak_rss_mb": 1073.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 16,
      "train_kl": 0.05564903341664756,
      "val_kl": 0.0669705778450404,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.91530585289001,
      "ms_per_step": 206.3782530382645,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0617534713802741,
      "best_epoch": 14,
      "mem_rss_mb": 1091.2,
      "mem_peak_rss_mb": 1091.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 17,
      "train_kl": 0.055119140951101445,
      "val_kl": 0.0611233588792046,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.26305890083313,
      "ms_per_step": 207.33625041551826,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0611233588792046,
      "best_epoch": 17,
      "mem_rss_mb": 1110.7,
      "mem_peak_rss_mb": 1110.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 18,
      "train_kl": 0.05497367864797923,
      "val_kl": 0.06253275669593465,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.52062797546387,
      "ms_per_step": 208.04580709494178,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0611233588792046,
      "best_epoch": 17,
      "mem_rss_mb": 1126.4,
      "mem_peak_rss_mb": 1126.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 19,
      "train_kl": 0.05466544767713415,
      "val_kl": 0.06231131107065253,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.08138489723206,
      "ms_per_step": 209.59059200339408,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0611233588792046,
      "best_epoch": 17,
      "mem_rss_mb": 1142.1,
      "mem_peak_rss_mb": 1142.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 20,
      "train_kl": 0.05434164980595762,
      "val_kl": 0.0607304362732118,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.49234199523926,
      "ms_per_step": 210.72270522104478,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0607304362732118,
      "best_epoch": 20,
      "mem_rss_mb": 1159.3,
      "mem_peak_rss_mb": 1159.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 21,
      "train_kl": 0.05394350835853372,
      "val_kl": 0.060772255180105345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.89277291297913,
      "ms_per_step": 211.8258206969122,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0607304362732118,
      "best_epoch": 20,
      "mem_rss_mb": 1177.6,
      "mem_peak_rss_mb": 1177.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 22,
      "train_kl": 0.05346704635656241,
      "val_kl": 0.06417623747511572,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.52424025535583,
      "ms_per_step": 213.5654001524954,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0607304362732118,
      "best_epoch": 20,
      "mem_rss_mb": 1194.4,
      "mem_peak_rss_mb": 1194.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 23,
      "train_kl": 0.05382597687610582,
      "val_kl": 0.0629707118895839,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.33494400978088,
      "ms_per_step": 215.79874382859748,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0607304362732118,
      "best_epoch": 20,
      "mem_rss_mb": 1212.2,
      "mem_peak_rss_mb": 1212.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 24,
      "train_kl": 0.053649494296180975,
      "val_kl": 0.05919765489699257,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.95451807975769,
      "ms_per_step": 217.5055594483683,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1229.6,
      "mem_peak_rss_mb": 1229.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 25,
      "train_kl": 0.05343138554823629,
      "val_kl": 0.06123351013552386,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.58646202087402,
      "ms_per_step": 219.2464518481378,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1247.4,
      "mem_peak_rss_mb": 1247.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 26,
      "train_kl": 0.053135453084529924,
      "val_kl": 0.061306051473243,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.86291193962097,
      "ms_per_step": 220.00802187223408,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1264.5,
      "mem_peak_rss_mb": 1264.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 27,
      "train_kl": 0.05284814735664152,
      "val_kl": 0.06138970916724997,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.09129905700684,
      "ms_per_step": 220.63718748486733,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1282.7,
      "mem_peak_rss_mb": 1282.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 28,
      "train_kl": 0.05271895095377586,
      "val_kl": 0.061983595729954655,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.17543435096741,
      "ms_per_step": 220.8689651541802,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1300.8,
      "mem_peak_rss_mb": 1300.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 29,
      "train_kl": 0.052383326496877616,
      "val_kl": 0.06291564166365793,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.37176704406738,
      "ms_per_step": 221.40982656767875,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1320.5,
      "mem_peak_rss_mb": 1320.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 30,
      "train_kl": 0.05224148016782175,
      "val_kl": 0.06027198651766129,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.58279776573181,
      "ms_per_step": 221.99117841799398,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1336.0,
      "mem_peak_rss_mb": 1336.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 31,
      "train_kl": 0.05226552842528695,
      "val_kl": 0.060291618883069546,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.98609709739685,
      "ms_per_step": 223.1021958605974,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1351.8,
      "mem_peak_rss_mb": 1351.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 32,
      "train_kl": 0.052084922677639756,
      "val_kl": 0.05924079785534262,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.5148549079895,
      "ms_per_step": 224.55882894762948,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1368.9,
      "mem_peak_rss_mb": 1368.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 33,
      "train_kl": 0.05188322460314788,
      "val_kl": 0.06026301067041126,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.76941895484924,
      "ms_per_step": 225.26010731363428,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05919765489699257,
      "best_epoch": 24,
      "mem_rss_mb": 1386.4,
      "mem_peak_rss_mb": 1386.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 34,
      "train_kl": 0.05161718347882108,
      "val_kl": 0.05837625391173579,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.91171002388,
      "ms_per_step": 225.652093729697,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1403.6,
      "mem_peak_rss_mb": 1403.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 35,
      "train_kl": 0.05170620757234655,
      "val_kl": 0.06174882315436879,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 82.44584774971008,
      "ms_per_step": 227.12354751986248,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1422.1,
      "mem_peak_rss_mb": 1422.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 36,
      "train_kl": 0.05129396493646724,
      "val_kl": 0.05942054860901617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 82.86053919792175,
      "ms_per_step": 228.2659482036412,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1439.0,
      "mem_peak_rss_mb": 1439.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 37,
      "train_kl": 0.05132748076779455,
      "val_kl": 0.06125241622463814,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.30012202262878,
      "ms_per_step": 229.4769201725311,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1456.2,
      "mem_peak_rss_mb": 1456.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 38,
      "train_kl": 0.05109396456810068,
      "val_kl": 0.06058006171373442,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.56122612953186,
      "ms_per_step": 230.19621523287014,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1473.6,
      "mem_peak_rss_mb": 1473.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 39,
      "train_kl": 0.05101601118555411,
      "val_kl": 0.06108930989694739,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.71543216705322,
      "ms_per_step": 230.62102525359015,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1492.6,
      "mem_peak_rss_mb": 1492.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 40,
      "train_kl": 0.051109638916887856,
      "val_kl": 0.05958501060923781,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.64359402656555,
      "ms_per_step": 230.4231240401255,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1511.1,
      "mem_peak_rss_mb": 1511.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 41,
      "train_kl": 0.05097771307694682,
      "val_kl": 0.059433829028080594,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.54611706733704,
      "ms_per_step": 230.15459247200286,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05837625391173579,
      "best_epoch": 34,
      "mem_rss_mb": 1530.9,
      "mem_peak_rss_mb": 1530.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 42,
      "train_kl": 0.050606107754894526,
      "val_kl": 0.05834857329861275,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 83.54266881942749,
      "ms_per_step": 230.14509316646692,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1545.9,
      "mem_peak_rss_mb": 1545.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 43,
      "train_kl": 0.05017783737051257,
      "val_kl": 0.05960740092297695,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.06660103797913,
      "ms_per_step": 215.05950699167803,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1562.5,
      "mem_peak_rss_mb": 1562.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 44,
      "train_kl": 0.05010343337888232,
      "val_kl": 0.061553239390209,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.72285389900208,
      "ms_per_step": 200.33844049311867,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1579.5,
      "mem_peak_rss_mb": 1579.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 45,
      "train_kl": 0.049770271236246284,
      "val_kl": 0.05886589983798946,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.85488891601562,
      "ms_per_step": 200.70217332235708,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1596.7,
      "mem_peak_rss_mb": 1596.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 46,
      "train_kl": 0.04968098758337583,
      "val_kl": 0.061482539565901745,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.95831394195557,
      "ms_per_step": 200.9870907491889,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1614.2,
      "mem_peak_rss_mb": 1614.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 47,
      "train_kl": 0.05003239169265285,
      "val_kl": 0.059406666885329876,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.12843871116638,
      "ms_per_step": 201.45575402525174,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1631.6,
      "mem_peak_rss_mb": 1631.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 48,
      "train_kl": 0.04952343980224993,
      "val_kl": 0.05853149833275832,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.52635502815247,
      "ms_per_step": 202.55194222631533,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1649.0,
      "mem_peak_rss_mb": 1649.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 49,
      "train_kl": 0.0490972809801417,
      "val_kl": 0.061511545382957805,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.03688192367554,
      "ms_per_step": 203.95835240681967,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1666.2,
      "mem_peak_rss_mb": 1666.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 50,
      "train_kl": 0.04922864776997527,
      "val_kl": 0.059528245306447194,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.64564895629883,
      "ms_per_step": 205.63539657382597,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1683.7,
      "mem_peak_rss_mb": 1683.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 51,
      "train_kl": 0.04893530347992566,
      "val_kl": 0.05934604042606412,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.14097285270691,
      "ms_per_step": 206.9999252140686,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1703.4,
      "mem_peak_rss_mb": 1703.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 52,
      "train_kl": 0.04910169887682295,
      "val_kl": 0.06105396365831266,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.91894888877869,
      "ms_per_step": 200.8786470765253,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1723.3,
      "mem_peak_rss_mb": 1723.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 53,
      "train_kl": 0.048679464755800476,
      "val_kl": 0.06156347035641396,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.89678120613098,
      "ms_per_step": 200.81757908025062,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1742.5,
      "mem_peak_rss_mb": 1742.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 54,
      "train_kl": 0.04859043637254678,
      "val_kl": 0.06034701677247477,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.93950510025024,
      "ms_per_step": 200.93527575826513,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1758.3,
      "mem_peak_rss_mb": 1758.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 55,
      "train_kl": 0.048334729141932875,
      "val_kl": 0.05985563312772538,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.1132869720459,
      "ms_per_step": 201.41401369709615,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1773.9,
      "mem_peak_rss_mb": 1773.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 56,
      "train_kl": 0.048343022151262634,
      "val_kl": 0.060799075901688406,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.54190802574158,
      "ms_per_step": 202.59478794970133,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1791.3,
      "mem_peak_rss_mb": 1791.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 57,
      "train_kl": 0.04803519949481178,
      "val_kl": 0.05905526527105141,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.81807613372803,
      "ms_per_step": 203.3555816356144,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1808.6,
      "mem_peak_rss_mb": 1808.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 58,
      "train_kl": 0.04765238690885302,
      "val_kl": 0.060657732436304006,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.27457308769226,
      "ms_per_step": 204.61314900190706,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1825.7,
      "mem_peak_rss_mb": 1825.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 59,
      "train_kl": 0.04789726042057857,
      "val_kl": 0.05929342958502179,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.80251717567444,
      "ms_per_step": 206.0675404288552,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1843.1,
      "mem_peak_rss_mb": 1843.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 60,
      "train_kl": 0.04752533576007389,
      "val_kl": 0.0617830757648203,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.28189301490784,
      "ms_per_step": 207.3881350272943,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1860.4,
      "mem_peak_rss_mb": 1860.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 61,
      "train_kl": 0.04760195086030264,
      "val_kl": 0.061630344823047835,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.50359082221985,
      "ms_per_step": 207.99887278848442,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1878.1,
      "mem_peak_rss_mb": 1878.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 62,
      "train_kl": 0.047314092855561866,
      "val_kl": 0.059929468552511626,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.77426600456238,
      "ms_per_step": 208.74453444783023,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05834857329861275,
      "best_epoch": 42,
      "mem_rss_mb": 1895.2,
      "mem_peak_rss_mb": 1895.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    }
  ],
  "duration_seconds": 4895.884562730789,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1895 MB; peak mps_driver_allocated 2279 MB"
  },
  "model": {
    "name": "patchtst[teacher_history](enc_in=10)",
    "params_total": 1100358,
    "params_trainable": 761906,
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
  "run_id": "mh_patchtst_10f_teacher_s43",
  "arch": "patchtst",
  "mode": "teacher_history",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [teacher_history] 10f (HiC) seed 43: best val(chr6) KL 0.05835 at epoch 42 (62/100 epochs run, cap_binding=False); test(chr9) KL 0.06524, Sp 0.9022. reload_delta=0.00e+00

