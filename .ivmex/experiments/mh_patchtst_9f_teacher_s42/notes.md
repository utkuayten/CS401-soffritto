# Run mh_patchtst_9f_teacher_s42

- **created_at:** 2026-12-23T14:01:07+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_patchtst_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14851 | 0.07724 | nan | 63.5 | 174.8 |
| 2 | 0.07217 | 0.07232 | nan | 63.2 | 174.0 |
| 3 | 0.06780 | 0.07085 | nan | 63.4 | 174.7 |
| 4 | 0.06404 | 0.06917 | nan | 63.5 | 175.0 |
| 5 | 0.06223 | 0.06579 | nan | 63.6 | 175.1 |
| 6 | 0.06095 | 0.06772 | nan | 63.7 | 175.4 |
| 7 | 0.06060 | 0.06628 | nan | 63.8 | 175.8 |
| 8 | 0.05966 | 0.06464 | nan | 64.2 | 176.8 |
| 9 | 0.05951 | 0.06544 | nan | 64.3 | 177.1 |
| 10 | 0.05843 | 0.06705 | nan | 64.4 | 177.4 |
| 11 | 0.05775 | 0.06392 | nan | 63.6 | 175.3 |
| 12 | 0.05773 | 0.06492 | nan | 62.8 | 172.9 |
| 13 | 0.05727 | 0.06366 | nan | 63.0 | 173.5 |
| 14 | 0.05675 | 0.06459 | nan | 63.1 | 173.9 |
| 15 | 0.05644 | 0.06202 | nan | 63.4 | 174.6 |
| 16 | 0.05584 | 0.06138 | nan | 63.5 | 174.8 |
| 17 | 0.05589 | 0.06625 | nan | 63.6 | 175.2 |
| 18 | 0.05572 | 0.06262 | nan | 63.7 | 175.6 |
| 19 | 0.05535 | 0.06108 | nan | 63.9 | 176.0 |
| 20 | 0.05493 | 0.06323 | nan | 64.1 | 176.7 |
| 21 | 0.05521 | 0.06166 | nan | 64.3 | 177.1 |
| 22 | 0.05495 | 0.06342 | nan | 64.4 | 177.4 |
| 23 | 0.05485 | 0.06495 | nan | 64.6 | 178.0 |
| 24 | 0.05450 | 0.06135 | nan | 64.9 | 178.7 |
| 25 | 0.05436 | 0.06095 | nan | 64.9 | 178.9 |
| 26 | 0.05446 | 0.06110 | nan | 65.6 | 180.7 |
| 27 | 0.05399 | 0.06271 | nan | 65.9 | 181.7 |
| 28 | 0.05384 | 0.06200 | nan | 66.2 | 182.4 |
| 29 | 0.05395 | 0.06142 | nan | 66.5 | 183.3 |
| 30 | 0.05371 | 0.06102 | nan | 67.0 | 184.5 |
| 31 | 0.05344 | 0.06104 | nan | 67.3 | 185.3 |
| 32 | 0.05342 | 0.06438 | nan | 67.5 | 185.9 |
| 33 | 0.05318 | 0.06026 | nan | 67.7 | 186.4 |
| 34 | 0.05271 | 0.06355 | nan | 67.8 | 186.9 |
| 35 | 0.05278 | 0.06240 | nan | 67.9 | 187.2 |
| 36 | 0.05255 | 0.06175 | nan | 68.2 | 187.8 |
| 37 | 0.05236 | 0.06247 | nan | 68.5 | 188.7 |
| 38 | 0.05275 | 0.06111 | nan | 68.8 | 189.4 |
| 39 | 0.05190 | 0.06041 | nan | 69.1 | 190.3 |
| 40 | 0.05170 | 0.06258 | nan | 69.3 | 191.0 |
| 41 | 0.05165 | 0.06002 | nan | 69.5 | 191.6 |
| 42 | 0.05133 | 0.06049 | nan | 69.7 | 191.9 |
| 43 | 0.05142 | 0.06096 | nan | 69.8 | 192.3 |
| 44 | 0.05143 | 0.06166 | nan | 70.1 | 193.0 |
| 45 | 0.05126 | 0.06220 | nan | 70.2 | 193.5 |
| 46 | 0.05098 | 0.06204 | nan | 69.2 | 190.7 |
| 47 | 0.05093 | 0.06342 | nan | 62.8 | 172.9 |
| 48 | 0.05071 | 0.06208 | nan | 63.0 | 173.6 |
| 49 | 0.05049 | 0.06200 | nan | 63.1 | 173.8 |
| 50 | 0.05029 | 0.06178 | nan | 63.2 | 174.2 |
| 51 | 0.05016 | 0.06396 | nan | 63.6 | 175.1 |
| 52 | 0.04984 | 0.06155 | nan | 63.7 | 175.5 |
| 53 | 0.05014 | 0.06091 | nan | 63.8 | 175.7 |
| 54 | 0.04983 | 0.06219 | nan | 63.0 | 173.6 |
| 55 | 0.04990 | 0.06355 | nan | 63.1 | 173.8 |
| 56 | 0.04949 | 0.06151 | nan | 63.3 | 174.3 |
| 57 | 0.04924 | 0.06416 | nan | 63.4 | 174.5 |
| 58 | 0.04924 | 0.06377 | nan | 63.4 | 174.8 |
| 59 | 0.04899 | 0.06417 | nan | 63.5 | 175.0 |
| 60 | 0.04897 | 0.06124 | nan | 63.7 | 175.6 |
| 61 | 0.04870 | 0.06191 | nan | 63.8 | 175.8 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.060023975804493146,
    "best_epoch": 41,
    "epochs_run": 61,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.060023890216737916,
      "MAE": 0.012763201924424056,
      "MSE": 0.00040361274691566037,
      "RMSE": 0.020090115652122573,
      "SpearmanR": 0.9236982016575715,
      "Wasserstein": 0.5533203636602725,
      "KSstat": 0.29998111782477344,
      "KL_batchmean_rows": 0.060023975804493146
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06391045555058253,
      "MAE": 0.0129486484480042,
      "MSE": 0.00042196545426894603,
      "RMSE": 0.02054179773702745,
      "SpearmanR": 0.9037323279220036,
      "Wasserstein": 0.5800325733448144,
      "KSstat": 0.29221339779005523,
      "KL_batchmean_rows": 0.0639105418329959
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14850996159653362,
      "val_kl": 0.07724411552406149,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.46914887428284,
      "ms_per_step": 174.8461401495395,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07724411552406149,
      "best_epoch": 1,
      "mem_rss_mb": 761.0,
      "mem_peak_rss_mb": 761.0,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07216739091129343,
      "val_kl": 0.07231541011268638,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.17559790611267,
      "ms_per_step": 174.03745979645365,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07231541011268638,
      "best_epoch": 2,
      "mem_rss_mb": 823.1,
      "mem_peak_rss_mb": 823.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 3,
      "train_kl": 0.06779659545618641,
      "val_kl": 0.07085178928432868,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.40485239028931,
      "ms_per_step": 174.66901484928184,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07085178928432868,
      "best_epoch": 3,
      "mem_rss_mb": 848.2,
      "mem_peak_rss_mb": 848.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 4,
      "train_kl": 0.0640391924267137,
      "val_kl": 0.06916685579766679,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.52272367477417,
      "ms_per_step": 174.99372913160929,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06916685579766679,
      "best_epoch": 4,
      "mem_rss_mb": 868.1,
      "mem_peak_rss_mb": 868.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 5,
      "train_kl": 0.062226102453946414,
      "val_kl": 0.06578782044148516,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.56896996498108,
      "ms_per_step": 175.12112938011316,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06578782044148516,
      "best_epoch": 5,
      "mem_rss_mb": 889.5,
      "mem_peak_rss_mb": 889.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 6,
      "train_kl": 0.06095211388486804,
      "val_kl": 0.06771840256866732,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.68342399597168,
      "ms_per_step": 175.4364297409688,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06578782044148516,
      "best_epoch": 5,
      "mem_rss_mb": 906.5,
      "mem_peak_rss_mb": 906.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 7,
      "train_kl": 0.0605955941002231,
      "val_kl": 0.06627960766910426,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.82278895378113,
      "ms_per_step": 175.82035524457612,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06578782044148516,
      "best_epoch": 5,
      "mem_rss_mb": 925.6,
      "mem_peak_rss_mb": 925.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 8,
      "train_kl": 0.05965602153671018,
      "val_kl": 0.06464208447320943,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.19029402732849,
      "ms_per_step": 176.8327659155055,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06464208447320943,
      "best_epoch": 8,
      "mem_rss_mb": 942.4,
      "mem_peak_rss_mb": 942.4,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 9,
      "train_kl": 0.05951190798366365,
      "val_kl": 0.06543659962196004,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.30243277549744,
      "ms_per_step": 177.1416880867698,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06464208447320943,
      "best_epoch": 8,
      "mem_rss_mb": 960.3,
      "mem_peak_rss_mb": 960.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 10,
      "train_kl": 0.058430807372508956,
      "val_kl": 0.0670533566316449,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.40460276603699,
      "ms_per_step": 177.42314811580437,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06464208447320943,
      "best_epoch": 8,
      "mem_rss_mb": 977.7,
      "mem_peak_rss_mb": 977.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 11,
      "train_kl": 0.05774558773751758,
      "val_kl": 0.06391729040808548,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.632631063461304,
      "ms_per_step": 175.29650430705593,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06391729040808548,
      "best_epoch": 11,
      "mem_rss_mb": 998.2,
      "mem_peak_rss_mb": 998.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 12,
      "train_kl": 0.05773273081654688,
      "val_kl": 0.06492112237521169,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.758410930633545,
      "ms_per_step": 172.8881843819106,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06391729040808548,
      "best_epoch": 11,
      "mem_rss_mb": 1017.9,
      "mem_peak_rss_mb": 1017.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 13,
      "train_kl": 0.057273814131405726,
      "val_kl": 0.06365609874898213,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.96590805053711,
      "ms_per_step": 173.45980179211324,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06365609874898213,
      "best_epoch": 13,
      "mem_rss_mb": 1037.6,
      "mem_peak_rss_mb": 1037.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 14,
      "train_kl": 0.056752501512279854,
      "val_kl": 0.06458599589022265,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.127907037734985,
      "ms_per_step": 173.9060799937603,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06365609874898213,
      "best_epoch": 13,
      "mem_rss_mb": 1061.3,
      "mem_peak_rss_mb": 1061.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 15,
      "train_kl": 0.056442765349691566,
      "val_kl": 0.06202450273980547,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.36648607254028,
      "ms_per_step": 174.56332251388508,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06202450273980547,
      "best_epoch": 15,
      "mem_rss_mb": 1078.5,
      "mem_peak_rss_mb": 1078.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 16,
      "train_kl": 0.055843320400672185,
      "val_kl": 0.06137695571807216,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.45687913894653,
      "ms_per_step": 174.81233922574802,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06137695571807216,
      "best_epoch": 16,
      "mem_rss_mb": 1101.8,
      "mem_peak_rss_mb": 1101.8,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 17,
      "train_kl": 0.05588757905585707,
      "val_kl": 0.06625391723886358,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.60648322105408,
      "ms_per_step": 175.22447168334458,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06137695571807216,
      "best_epoch": 16,
      "mem_rss_mb": 1121.6,
      "mem_peak_rss_mb": 1121.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 18,
      "train_kl": 0.05572220675914084,
      "val_kl": 0.06261756268872955,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.73233199119568,
      "ms_per_step": 175.57116251018093,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06137695571807216,
      "best_epoch": 16,
      "mem_rss_mb": 1137.2,
      "mem_peak_rss_mb": 1137.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 19,
      "train_kl": 0.055347077168791094,
      "val_kl": 0.061075727601065735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.873817920684814,
      "ms_per_step": 175.96093091097745,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1152.9,
      "mem_peak_rss_mb": 1152.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 20,
      "train_kl": 0.05492610786079375,
      "val_kl": 0.06322830724572127,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.14547991752625,
      "ms_per_step": 176.7093110675654,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1170.5,
      "mem_peak_rss_mb": 1170.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 21,
      "train_kl": 0.05521228984408799,
      "val_kl": 0.061655912946718336,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.28393387794495,
      "ms_per_step": 177.09072693648744,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1187.5,
      "mem_peak_rss_mb": 1187.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 22,
      "train_kl": 0.05494524333266844,
      "val_kl": 0.06341687271602205,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.3805902004242,
      "ms_per_step": 177.35699779731183,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1204.8,
      "mem_peak_rss_mb": 1204.8,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 23,
      "train_kl": 0.05485028217318301,
      "val_kl": 0.06495461766453307,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.62654900550842,
      "ms_per_step": 178.0345702631086,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1222.5,
      "mem_peak_rss_mb": 1222.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 24,
      "train_kl": 0.05449696490669382,
      "val_kl": 0.061352309287494765,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.85424780845642,
      "ms_per_step": 178.66183969271742,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.061075727601065735,
      "best_epoch": 19,
      "mem_rss_mb": 1240.6,
      "mem_peak_rss_mb": 1240.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 25,
      "train_kl": 0.05435899445997454,
      "val_kl": 0.06094772419540544,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.94949793815613,
      "ms_per_step": 178.92423674423176,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1258.9,
      "mem_peak_rss_mb": 1258.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 26,
      "train_kl": 0.054458807456017194,
      "val_kl": 0.061096411097085725,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.60549592971802,
      "ms_per_step": 180.73139374577966,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1277.0,
      "mem_peak_rss_mb": 1277.0,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 27,
      "train_kl": 0.05399360407154094,
      "val_kl": 0.06270862115473906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.9414050579071,
      "ms_per_step": 181.65676324492316,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1297.2,
      "mem_peak_rss_mb": 1297.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 28,
      "train_kl": 0.05383934969333906,
      "val_kl": 0.06199587680782076,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.19718503952026,
      "ms_per_step": 182.36139129344426,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1317.9,
      "mem_peak_rss_mb": 1317.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 29,
      "train_kl": 0.05395040373746357,
      "val_kl": 0.06141832357446953,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.52664303779602,
      "ms_per_step": 183.26898908483753,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1338.0,
      "mem_peak_rss_mb": 1338.0,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 30,
      "train_kl": 0.053708844851527986,
      "val_kl": 0.06101736086012734,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.98306584358215,
      "ms_per_step": 184.52635218617672,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1354.1,
      "mem_peak_rss_mb": 1354.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 31,
      "train_kl": 0.053435459024896305,
      "val_kl": 0.06103713173880678,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.26420783996582,
      "ms_per_step": 185.30084804398297,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1370.2,
      "mem_peak_rss_mb": 1370.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 32,
      "train_kl": 0.0534246518653779,
      "val_kl": 0.0643792355528771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.47960305213928,
      "ms_per_step": 185.89422328413025,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06094772419540544,
      "best_epoch": 25,
      "mem_rss_mb": 1387.3,
      "mem_peak_rss_mb": 1387.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 33,
      "train_kl": 0.053184211633832655,
      "val_kl": 0.0602631809488164,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.65443301200867,
      "ms_per_step": 186.37584851793022,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1404.7,
      "mem_peak_rss_mb": 1404.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 34,
      "train_kl": 0.05271493165289403,
      "val_kl": 0.0635543598509267,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.83920192718506,
      "ms_per_step": 186.88485379389823,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1422.7,
      "mem_peak_rss_mb": 1422.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 35,
      "train_kl": 0.052777459141965084,
      "val_kl": 0.06240125105820394,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.94555521011353,
      "ms_per_step": 187.1778380443899,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1439.6,
      "mem_peak_rss_mb": 1439.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 36,
      "train_kl": 0.05255328872069183,
      "val_kl": 0.06174696651470265,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.17388677597046,
      "ms_per_step": 187.80685062250816,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1456.9,
      "mem_peak_rss_mb": 1456.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 37,
      "train_kl": 0.052364382030796415,
      "val_kl": 0.06246836740084645,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.48319268226624,
      "ms_per_step": 188.6589330089979,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1474.1,
      "mem_peak_rss_mb": 1474.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 38,
      "train_kl": 0.05275246639512787,
      "val_kl": 0.061105455588718195,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.76357793807983,
      "ms_per_step": 189.43134418203812,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1491.7,
      "mem_peak_rss_mb": 1491.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 39,
      "train_kl": 0.05189948204709807,
      "val_kl": 0.060413185275213235,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.09227800369263,
      "ms_per_step": 190.33685400466288,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1509.7,
      "mem_peak_rss_mb": 1509.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 40,
      "train_kl": 0.05170153154280888,
      "val_kl": 0.06257849330268238,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.32884907722473,
      "ms_per_step": 190.98856495103232,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0602631809488164,
      "best_epoch": 33,
      "mem_rss_mb": 1528.1,
      "mem_peak_rss_mb": 1528.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 41,
      "train_kl": 0.05165498787870749,
      "val_kl": 0.060023975804493146,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.53325390815735,
      "ms_per_step": 191.55166365883568,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1545.8,
      "mem_peak_rss_mb": 1545.8,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 42,
      "train_kl": 0.05132627195727398,
      "val_kl": 0.06048698410887012,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.66617488861084,
      "ms_per_step": 191.91783715870756,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1562.0,
      "mem_peak_rss_mb": 1562.0,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 43,
      "train_kl": 0.05141830827127475,
      "val_kl": 0.060959152080501317,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.80794191360474,
      "ms_per_step": 192.30837992728578,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1577.6,
      "mem_peak_rss_mb": 1577.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 44,
      "train_kl": 0.05142796496262892,
      "val_kl": 0.06165529320247224,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.05505204200745,
      "ms_per_step": 192.98912408266514,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1595.0,
      "mem_peak_rss_mb": 1595.0,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 45,
      "train_kl": 0.051261521136957755,
      "val_kl": 0.06220449061552203,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.2239191532135,
      "ms_per_step": 193.45432273612533,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1613.6,
      "mem_peak_rss_mb": 1613.6,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 46,
      "train_kl": 0.05098402597646411,
      "val_kl": 0.0620354855528771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.2383930683136,
      "ms_per_step": 190.7393748438391,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1632.5,
      "mem_peak_rss_mb": 1632.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 47,
      "train_kl": 0.05093167265543596,
      "val_kl": 0.06342165779851354,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.774770975112915,
      "ms_per_step": 172.9332533749667,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1649.8,
      "mem_peak_rss_mb": 1649.8,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 48,
      "train_kl": 0.0507135583554746,
      "val_kl": 0.062076187277848624,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.01312208175659,
      "ms_per_step": 173.5898679938198,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1667.3,
      "mem_peak_rss_mb": 1667.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 49,
      "train_kl": 0.0504906252129183,
      "val_kl": 0.06200499664260541,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.09040689468384,
      "ms_per_step": 173.80277381455602,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1684.5,
      "mem_peak_rss_mb": 1684.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 50,
      "train_kl": 0.05029321824182492,
      "val_kl": 0.06178006895359189,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.21979856491089,
      "ms_per_step": 174.1592246967242,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1702.3,
      "mem_peak_rss_mb": 1702.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 51,
      "train_kl": 0.050161835114079074,
      "val_kl": 0.06396250494297177,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.57808303833008,
      "ms_per_step": 175.14623426537213,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1719.7,
      "mem_peak_rss_mb": 1719.7,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 52,
      "train_kl": 0.04983839756981072,
      "val_kl": 0.06154644597333003,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.71293902397156,
      "ms_per_step": 175.51773835804838,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1738.1,
      "mem_peak_rss_mb": 1738.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 53,
      "train_kl": 0.05014382636292578,
      "val_kl": 0.060914072025218396,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.77273607254028,
      "ms_per_step": 175.68246851939472,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1758.1,
      "mem_peak_rss_mb": 1758.1,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 54,
      "train_kl": 0.04983054898863982,
      "val_kl": 0.06219476068848209,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.01101803779602,
      "ms_per_step": 173.58407172946562,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1774.2,
      "mem_peak_rss_mb": 1774.2,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 55,
      "train_kl": 0.04990329170604711,
      "val_kl": 0.06355315378425344,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.09901785850525,
      "ms_per_step": 173.8264954779759,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1789.5,
      "mem_peak_rss_mb": 1789.5,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 56,
      "train_kl": 0.0494851754470305,
      "val_kl": 0.06150739185759668,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.27869510650635,
      "ms_per_step": 174.32147412260701,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1806.9,
      "mem_peak_rss_mb": 1806.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 57,
      "train_kl": 0.04923875497515537,
      "val_kl": 0.06415678540025233,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.352384090423584,
      "ms_per_step": 174.5244740783019,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1824.4,
      "mem_peak_rss_mb": 1824.4,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 58,
      "train_kl": 0.049236119676063214,
      "val_kl": 0.06376729904704943,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.43626117706299,
      "ms_per_step": 174.75554043268042,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1841.4,
      "mem_peak_rss_mb": 1841.4,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 59,
      "train_kl": 0.04899031181432327,
      "val_kl": 0.06417238078448707,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.53080177307129,
      "ms_per_step": 175.0159828459264,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1858.9,
      "mem_peak_rss_mb": 1858.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 60,
      "train_kl": 0.04897135239576834,
      "val_kl": 0.06124250060481967,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.73735594749451,
      "ms_per_step": 175.5850026101777,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1876.3,
      "mem_peak_rss_mb": 1876.3,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    },
    {
      "epoch": 61,
      "train_kl": 0.0487034963982657,
      "val_kl": 0.06191311516430443,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.8248929977417,
      "ms_per_step": 175.8261515089303,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060023975804493146,
      "best_epoch": 41,
      "mem_rss_mb": 1893.9,
      "mem_peak_rss_mb": 1893.9,
      "mem_mps_allocated_mb": 14.8,
      "mem_mps_driver_mb": 1249.4
    }
  ],
  "duration_seconds": 4066.549954891205,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1894 MB; peak mps_driver_allocated 1249 MB"
  },
  "model": {
    "name": "patchtst[teacher_history](enc_in=9)",
    "params_total": 1100326,
    "params_trainable": 761874,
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
  "run_id": "mh_patchtst_9f_teacher_s42",
  "arch": "patchtst",
  "mode": "teacher_history",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.06002 at epoch 41 (61/100 epochs run, cap_binding=False); test(chr9) KL 0.06391, Sp 0.9037. reload_delta=0.00e+00

