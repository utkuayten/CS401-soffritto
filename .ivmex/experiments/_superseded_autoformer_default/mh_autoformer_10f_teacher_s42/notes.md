# Run mh_autoformer_10f_teacher_s42

- **created_at:** 2026-12-23T11:01:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_autoformer_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.32788 | 0.90328 | nan | 27.3 | 75.2 |
| 2 | 0.18932 | 0.96252 | nan | 26.7 | 73.4 |
| 3 | 0.15838 | 0.94053 | nan | 26.7 | 73.6 |
| 4 | 0.14534 | 0.77118 | nan | 26.8 | 73.7 |
| 5 | 0.13779 | 0.71587 | nan | 26.8 | 73.9 |
| 6 | 0.13504 | 0.59719 | nan | 26.9 | 74.0 |
| 7 | 0.13334 | 0.61160 | nan | 27.0 | 74.4 |
| 8 | 0.12932 | 0.65375 | nan | 27.1 | 74.7 |
| 9 | 0.12659 | 0.74316 | nan | 27.2 | 74.9 |
| 10 | 0.12646 | 0.68365 | nan | 27.2 | 75.0 |
| 11 | 0.12652 | 0.54712 | nan | 27.3 | 75.1 |
| 12 | 0.12816 | 0.61478 | nan | 27.3 | 75.2 |
| 13 | 0.12853 | 0.69218 | nan | 27.3 | 75.3 |
| 14 | 0.12950 | 0.70294 | nan | 27.3 | 75.3 |
| 15 | 0.13701 | 0.76694 | nan | 27.4 | 75.4 |
| 16 | 0.14699 | 0.89068 | nan | 27.4 | 75.4 |
| 17 | 0.21478 | 0.56307 | nan | 27.4 | 75.4 |
| 18 | 0.25449 | 0.53235 | nan | 27.4 | 75.6 |
| 19 | 0.24975 | 0.41314 | nan | 27.5 | 75.8 |
| 20 | 0.23976 | 0.59794 | nan | 27.3 | 75.1 |
| 21 | 0.22039 | 0.38202 | nan | 25.8 | 71.2 |
| 22 | 0.19822 | 0.39199 | nan | 25.9 | 71.3 |
| 23 | 0.19357 | 0.39339 | nan | 26.0 | 71.5 |
| 24 | 0.19980 | 0.39332 | nan | 26.1 | 71.8 |
| 25 | 0.19027 | 0.39226 | nan | 26.1 | 72.0 |
| 26 | 0.19750 | 0.42628 | nan | 26.2 | 72.1 |
| 27 | 0.19729 | 0.45376 | nan | 26.2 | 72.2 |
| 28 | 0.20678 | 0.50224 | nan | 26.3 | 72.5 |
| 29 | 0.21899 | 0.45834 | nan | 26.3 | 72.5 |
| 30 | 0.24345 | 0.53614 | nan | 26.4 | 72.8 |
| 31 | 0.27882 | 0.65990 | nan | 26.4 | 72.8 |
| 32 | 0.38359 | 0.92605 | nan | 26.5 | 73.0 |
| 33 | 0.59981 | 1.01113 | nan | 26.5 | 73.1 |
| 34 | 1.14572 | 2.84282 | nan | 26.6 | 73.2 |
| 35 | 3.73726 | 7.79252 | nan | 26.6 | 73.2 |
| 36 | 11.74732 | 25.62996 | nan | 26.7 | 73.4 |
| 37 | 31.32248 | 68.82659 | nan | 26.6 | 73.3 |
| 38 | 68.06261 | 117.17609 | nan | 26.5 | 73.1 |
| 39 | 109.66265 | 183.00764 | nan | 25.8 | 71.1 |
| 40 | 168.37387 | 308.90212 | nan | 25.9 | 71.3 |
| 41 | 283.69679 | 411.11779 | nan | 26.0 | 71.6 |
| 42 | 415.42990 | 670.19486 | nan | 26.1 | 71.8 |
| 43 | 620.40649 | 869.12330 | nan | 26.1 | 71.9 |
| 44 | 838.62896 | 944.79693 | nan | 26.2 | 72.2 |
| 45 | 1018.07953 | 891.06999 | nan | 26.2 | 72.2 |
| 46 | 1447.61948 | 1525.77651 | nan | 26.3 | 72.3 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.38202157034974804,
    "best_epoch": 21,
    "epochs_run": 46,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.3820214865602745,
      "MAE": 0.036483072965655575,
      "MSE": 0.002751960584266028,
      "RMSE": 0.052459132515378364,
      "SpearmanR": 0.6678749856335967,
      "Wasserstein": 1.7055116288261158,
      "KSstat": 0.32794561933534744,
      "KL_batchmean_rows": 0.38202157034974804
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.410279952131398,
      "MAE": 0.03737684237633999,
      "MSE": 0.0028114337860594128,
      "RMSE": 0.053022955274667716,
      "SpearmanR": 0.6274892833915721,
      "Wasserstein": 1.8201359003435649,
      "KSstat": 0.33321823204419887,
      "KL_batchmean_rows": 0.41028003271113445
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.32788239460510327,
      "val_kl": 0.9032752613286598,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.284477949142456,
      "ms_per_step": 75.16385109956599,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9032752613286598,
      "best_epoch": 1,
      "mem_rss_mb": 765.5,
      "mem_peak_rss_mb": 765.5,
      "mem_mps_allocated_mb": 40.6,
      "mem_mps_driver_mb": 1253.0
    },
    {
      "epoch": 2,
      "train_kl": 0.18931776744931855,
      "val_kl": 0.9625212767333062,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.65864324569702,
      "ms_per_step": 73.43978855563918,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9032752613286598,
      "best_epoch": 1,
      "mem_rss_mb": 862.9,
      "mem_peak_rss_mb": 862.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 3,
      "train_kl": 0.15838429766909806,
      "val_kl": 0.9405271201695561,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.703006982803345,
      "ms_per_step": 73.56200270744723,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.9032752613286598,
      "best_epoch": 1,
      "mem_rss_mb": 896.1,
      "mem_peak_rss_mb": 896.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 4,
      "train_kl": 0.14534047970512354,
      "val_kl": 0.7711843761432567,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.750943899154663,
      "ms_per_step": 73.69406032824976,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7711843761432567,
      "best_epoch": 4,
      "mem_rss_mb": 922.8,
      "mem_peak_rss_mb": 922.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 5,
      "train_kl": 0.13778883409647902,
      "val_kl": 0.7158740432600961,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.831584930419922,
      "ms_per_step": 73.91621192953147,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7158740432600961,
      "best_epoch": 5,
      "mem_rss_mb": 953.4,
      "mem_peak_rss_mb": 953.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 6,
      "train_kl": 0.13504313496929227,
      "val_kl": 0.5971908407989225,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.8736891746521,
      "ms_per_step": 74.03220158306364,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5971908407989225,
      "best_epoch": 6,
      "mem_rss_mb": 979.6,
      "mem_peak_rss_mb": 979.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 7,
      "train_kl": 0.1333408425497943,
      "val_kl": 0.6115964353624788,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.992461681365967,
      "ms_per_step": 74.35939857125611,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5971908407989225,
      "best_epoch": 6,
      "mem_rss_mb": 1009.3,
      "mem_peak_rss_mb": 1009.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 8,
      "train_kl": 0.1293160036904096,
      "val_kl": 0.6537478184772042,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.104620695114136,
      "ms_per_step": 74.66837657056236,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5971908407989225,
      "best_epoch": 6,
      "mem_rss_mb": 1037.3,
      "mem_peak_rss_mb": 1037.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 9,
      "train_kl": 0.12659310136944796,
      "val_kl": 0.7431629814770286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.202897310256958,
      "ms_per_step": 74.93911104753982,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5971908407989225,
      "best_epoch": 6,
      "mem_rss_mb": 1063.4,
      "mem_peak_rss_mb": 1063.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 10,
      "train_kl": 0.12646435695820932,
      "val_kl": 0.6836515167328526,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.2422878742218,
      "ms_per_step": 75.0476249978562,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5971908407989225,
      "best_epoch": 6,
      "mem_rss_mb": 1088.6,
      "mem_peak_rss_mb": 1088.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 11,
      "train_kl": 0.12651597318488375,
      "val_kl": 0.5471199606120406,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.252068042755127,
      "ms_per_step": 75.07456761089567,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1118.2,
      "mem_peak_rss_mb": 1118.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 12,
      "train_kl": 0.12816110914239542,
      "val_kl": 0.6147826923704579,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.301652908325195,
      "ms_per_step": 75.21116503670852,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1146.0,
      "mem_peak_rss_mb": 1146.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 13,
      "train_kl": 0.12852643762738253,
      "val_kl": 0.6921808121787817,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.347928047180176,
      "ms_per_step": 75.3386447580721,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1173.3,
      "mem_peak_rss_mb": 1173.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 14,
      "train_kl": 0.12950208255656823,
      "val_kl": 0.7029394420612255,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.336797952651978,
      "ms_per_step": 75.30798334063905,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1199.9,
      "mem_peak_rss_mb": 1199.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 15,
      "train_kl": 0.13701349570731486,
      "val_kl": 0.7669353876949437,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.35660481452942,
      "ms_per_step": 75.36254769842814,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1225.7,
      "mem_peak_rss_mb": 1225.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 16,
      "train_kl": 0.1469893740187335,
      "val_kl": 0.8906779908701733,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.359800815582275,
      "ms_per_step": 75.37135210904208,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1253.7,
      "mem_peak_rss_mb": 1253.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 17,
      "train_kl": 0.21478233110806175,
      "val_kl": 0.5630730153570722,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.37720775604248,
      "ms_per_step": 75.41930511306468,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5471199606120406,
      "best_epoch": 11,
      "mem_rss_mb": 1282.7,
      "mem_peak_rss_mb": 1282.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 18,
      "train_kl": 0.2544917327149184,
      "val_kl": 0.5323456997597685,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.434223890304565,
      "ms_per_step": 75.5763743534561,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5323456997597685,
      "best_epoch": 18,
      "mem_rss_mb": 1309.8,
      "mem_peak_rss_mb": 1309.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 19,
      "train_kl": 0.24975398979239555,
      "val_kl": 0.41313702217401693,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.526153087615967,
      "ms_per_step": 75.82962283089797,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.41313702217401693,
      "best_epoch": 19,
      "mem_rss_mb": 1337.6,
      "mem_peak_rss_mb": 1337.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 20,
      "train_kl": 0.23975597884372574,
      "val_kl": 0.5979359116799161,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.276026964187622,
      "ms_per_step": 75.1405701492772,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.41313702217401693,
      "best_epoch": 19,
      "mem_rss_mb": 1362.7,
      "mem_peak_rss_mb": 1362.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 21,
      "train_kl": 0.22038775990324572,
      "val_kl": 0.38202157034974804,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.83323884010315,
      "ms_per_step": 71.16594721791502,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1392.7,
      "mem_peak_rss_mb": 1392.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 22,
      "train_kl": 0.19822483380471378,
      "val_kl": 0.391986345596544,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.882283926010132,
      "ms_per_step": 71.30105764741083,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1418.6,
      "mem_peak_rss_mb": 1418.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 23,
      "train_kl": 0.19356862942049327,
      "val_kl": 0.3933940449510096,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.968815088272095,
      "ms_per_step": 71.53943550488181,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1446.9,
      "mem_peak_rss_mb": 1446.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 24,
      "train_kl": 0.19980466517699322,
      "val_kl": 0.39332351915065616,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.07229995727539,
      "ms_per_step": 71.82451778863744,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1473.2,
      "mem_peak_rss_mb": 1473.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 25,
      "train_kl": 0.19026502548170485,
      "val_kl": 0.3922637150006712,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.133540868759155,
      "ms_per_step": 71.99322553377178,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1500.1,
      "mem_peak_rss_mb": 1500.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 26,
      "train_kl": 0.19750245691330964,
      "val_kl": 0.42627861967979963,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.155421018600464,
      "ms_per_step": 72.05350142865142,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1526.3,
      "mem_peak_rss_mb": 1526.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 27,
      "train_kl": 0.19728904030703973,
      "val_kl": 0.4537626606460064,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.21233582496643,
      "ms_per_step": 72.21029152883314,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1551.7,
      "mem_peak_rss_mb": 1551.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 28,
      "train_kl": 0.206780707663741,
      "val_kl": 0.5022430091466068,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.314399003982544,
      "ms_per_step": 72.49145731124668,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1574.3,
      "mem_peak_rss_mb": 1574.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 29,
      "train_kl": 0.21898667296759025,
      "val_kl": 0.4583396104887533,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.33228898048401,
      "ms_per_step": 72.5407409930689,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1599.6,
      "mem_peak_rss_mb": 1599.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 30,
      "train_kl": 0.24345300471815523,
      "val_kl": 0.5361378096381704,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.415789127349854,
      "ms_per_step": 72.77076894586736,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1625.1,
      "mem_peak_rss_mb": 1625.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 31,
      "train_kl": 0.27882445260841326,
      "val_kl": 0.6599026429329033,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.43741488456726,
      "ms_per_step": 72.83034403462055,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1650.1,
      "mem_peak_rss_mb": 1650.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 32,
      "train_kl": 0.3835852107972153,
      "val_kl": 0.9260460844933086,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.507314920425415,
      "ms_per_step": 73.02290611687442,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1675.0,
      "mem_peak_rss_mb": 1675.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 33,
      "train_kl": 0.5998071909936007,
      "val_kl": 1.0111280562294214,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.53528881072998,
      "ms_per_step": 73.09996917556468,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1699.3,
      "mem_peak_rss_mb": 1699.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 34,
      "train_kl": 1.145716937530796,
      "val_kl": 2.8428240358289276,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.58445692062378,
      "ms_per_step": 73.2354185141151,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1724.2,
      "mem_peak_rss_mb": 1724.2,
      "mem_mps_allocated_mb": 40.2,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 35,
      "train_kl": 3.7372573738912576,
      "val_kl": 7.792523654349981,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.58129096031189,
      "ms_per_step": 73.22669686036333,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1750.1,
      "mem_peak_rss_mb": 1750.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 36,
      "train_kl": 11.747316545691373,
      "val_kl": 25.629964758190145,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.656775951385498,
      "ms_per_step": 73.43464449417493,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1775.2,
      "mem_peak_rss_mb": 1775.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 37,
      "train_kl": 31.32248415303296,
      "val_kl": 68.82659274098376,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.61999487876892,
      "ms_per_step": 73.33331922525873,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1800.9,
      "mem_peak_rss_mb": 1800.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 38,
      "train_kl": 68.06261041604455,
      "val_kl": 117.1760910356873,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.529738903045654,
      "ms_per_step": 73.08468017367949,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1825.5,
      "mem_peak_rss_mb": 1825.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 39,
      "train_kl": 109.66264692154141,
      "val_kl": 183.00763902001512,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.824674129486084,
      "ms_per_step": 71.14235297379086,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1851.1,
      "mem_peak_rss_mb": 1851.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 40,
      "train_kl": 168.3738672766147,
      "val_kl": 308.9021183440332,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.899242162704468,
      "ms_per_step": 71.34777455290487,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1876.2,
      "mem_peak_rss_mb": 1876.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 41,
      "train_kl": 283.6967921401515,
      "val_kl": 411.11779172960723,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.987054109573364,
      "ms_per_step": 71.58968074262634,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1902.0,
      "mem_peak_rss_mb": 1902.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 42,
      "train_kl": 415.4298958686429,
      "val_kl": 670.1948557873867,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.05420684814453,
      "ms_per_step": 71.77467451279485,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1927.5,
      "mem_peak_rss_mb": 1927.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 43,
      "train_kl": 620.4064936362022,
      "val_kl": 869.1233029645015,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.08389401435852,
      "ms_per_step": 71.85645733983064,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1952.0,
      "mem_peak_rss_mb": 1952.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 44,
      "train_kl": 838.6289606435896,
      "val_kl": 944.7969340067975,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.195394039154053,
      "ms_per_step": 72.16361994257315,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 1977.3,
      "mem_peak_rss_mb": 1977.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 45,
      "train_kl": 1018.0795283041709,
      "val_kl": 891.0699867824774,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.22641682624817,
      "ms_per_step": 72.24908216597292,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 2002.8,
      "mem_peak_rss_mb": 2002.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 46,
      "train_kl": 1447.6194846413352,
      "val_kl": 1525.7765105740182,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.257808923721313,
      "ms_per_step": 72.33556177333695,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.38202157034974804,
      "best_epoch": 21,
      "mem_rss_mb": 2028.9,
      "mem_peak_rss_mb": 2028.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    }
  ],
  "duration_seconds": 1275.5233087539673,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 2029 MB; peak mps_driver_allocated 1254 MB"
  },
  "model": {
    "name": "autoformer[teacher_history](enc_in=10)",
    "params_total": 808000,
    "params_trainable": 469552,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_layers": 1,
      "d_ff": 1024,
      "moving_avg": 25,
      "factor": 5,
      "dropout": 0.2474417505,
      "embed_type": 1,
      "embed": "timeF",
      "freq": "w",
      "activation": "gelu"
    },
    "cond_hparams": null,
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
  "run_id": "mh_autoformer_10f_teacher_s42",
  "arch": "autoformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 10f (HiC) seed 42: best val(chr6) KL 0.38202 at epoch 21 (46/150 epochs run, cap_binding=False); test(chr9) KL 0.41028, Sp 0.6275. reload_delta=0.00e+00

