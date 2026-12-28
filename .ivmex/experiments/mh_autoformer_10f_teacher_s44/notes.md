# Run mh_autoformer_10f_teacher_s44

- **created_at:** 2026-12-24T00:14:31+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 44 --device mps --run_id mh_autoformer_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.25273 | 0.22069 | nan | 28.7 | 79.0 |
| 2 | 0.15428 | 0.16315 | nan | 28.0 | 77.1 |
| 3 | 0.13242 | 0.15800 | nan | 28.0 | 77.2 |
| 4 | 0.12301 | 0.17450 | nan | 26.1 | 71.9 |
| 5 | 0.11944 | 0.15641 | nan | 24.8 | 68.4 |
| 6 | 0.12054 | 0.15323 | nan | 25.0 | 68.8 |
| 7 | 0.11993 | 0.18796 | nan | 24.7 | 68.2 |
| 8 | 0.11740 | 0.16035 | nan | 24.8 | 68.3 |
| 9 | 0.12138 | 0.16815 | nan | 24.9 | 68.5 |
| 10 | 0.11798 | 0.16345 | nan | 24.9 | 68.6 |
| 11 | 0.11655 | 0.15699 | nan | 24.9 | 68.7 |
| 12 | 0.11911 | 0.16849 | nan | 25.0 | 68.8 |
| 13 | 0.11516 | 0.17231 | nan | 25.0 | 69.0 |
| 14 | 0.15581 | 0.21529 | nan | 25.1 | 69.0 |
| 15 | 0.18216 | 0.25405 | nan | 25.1 | 69.2 |
| 16 | 0.21698 | 0.22948 | nan | 25.1 | 69.1 |
| 17 | 0.26183 | 0.26156 | nan | 25.2 | 69.3 |
| 18 | 0.27043 | 0.31825 | nan | 25.2 | 69.4 |
| 19 | 0.26525 | 0.29721 | nan | 25.2 | 69.4 |
| 20 | 0.26525 | 0.31312 | nan | 25.2 | 69.5 |
| 21 | 0.29506 | 0.32919 | nan | 25.2 | 69.5 |
| 22 | 0.43091 | 0.71896 | nan | 25.3 | 69.6 |
| 23 | 0.72221 | 0.88841 | nan | 25.3 | 69.7 |
| 24 | 0.85049 | 0.70082 | nan | 25.3 | 69.7 |
| 25 | 0.98041 | 1.06530 | nan | 25.4 | 69.8 |
| 26 | 1.15236 | 2.63749 | nan | 25.4 | 69.9 |
| 27 | 1.27198 | 1.67989 | nan | 25.4 | 70.1 |
| 28 | 1.38017 | 1.84066 | nan | 25.5 | 70.1 |
| 29 | 1.57581 | 1.62864 | nan | 25.6 | 70.4 |
| 30 | 1.95791 | 2.30102 | nan | 25.6 | 70.4 |
| 31 | 2.40666 | 3.05135 | nan | 25.6 | 70.5 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.15323426773901072,
    "best_epoch": 6,
    "epochs_run": 31,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.153234179701305,
      "MAE": 0.021464608430996367,
      "MSE": 0.0010296369668942322,
      "RMSE": 0.03208795672669471,
      "SpearmanR": 0.8396644218856243,
      "Wasserstein": 0.9955596743041064,
      "KSstat": 0.3228851963746224,
      "KL_batchmean_rows": 0.15323426773901072
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.15044115338052952,
      "MAE": 0.021094279238050722,
      "MSE": 0.0009746932376260037,
      "RMSE": 0.031220077476297264,
      "SpearmanR": 0.8283146401272296,
      "Wasserstein": 0.9975012154510764,
      "KSstat": 0.3221397329650092,
      "KL_batchmean_rows": 0.15044124086917435
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.2527276607994863,
      "val_kl": 0.22068585629189483,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 28.667351961135864,
      "ms_per_step": 78.97342138053958,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.22068585629189483,
      "best_epoch": 1,
      "mem_rss_mb": 752.8,
      "mem_peak_rss_mb": 752.8,
      "mem_mps_allocated_mb": 33.6,
      "mem_mps_driver_mb": 1220.9
    },
    {
      "epoch": 2,
      "train_kl": 0.15428035732964182,
      "val_kl": 0.16314866852544227,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.9896502494812,
      "ms_per_step": 77.10647451647714,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16314866852544227,
      "best_epoch": 2,
      "mem_rss_mb": 850.7,
      "mem_peak_rss_mb": 850.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 3,
      "train_kl": 0.13241795793216748,
      "val_kl": 0.15799782312168456,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 28.014503002166748,
      "ms_per_step": 77.1749393999084,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15799782312168456,
      "best_epoch": 3,
      "mem_rss_mb": 884.3,
      "mem_peak_rss_mb": 884.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 4,
      "train_kl": 0.12301389807347753,
      "val_kl": 0.17450175760735917,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.10139298439026,
      "ms_per_step": 71.90466386884368,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15799782312168456,
      "best_epoch": 3,
      "mem_rss_mb": 918.2,
      "mem_peak_rss_mb": 918.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 5,
      "train_kl": 0.11944456390277085,
      "val_kl": 0.1564086453071894,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.822055101394653,
      "ms_per_step": 68.38031708373182,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1564086453071894,
      "best_epoch": 5,
      "mem_rss_mb": 943.8,
      "mem_peak_rss_mb": 943.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 6,
      "train_kl": 0.12054103984402559,
      "val_kl": 0.15323426773901072,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.981348991394043,
      "ms_per_step": 68.81914322698084,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 971.7,
      "mem_peak_rss_mb": 971.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 7,
      "train_kl": 0.11993356196840932,
      "val_kl": 0.18795552124069537,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.748371124267578,
      "ms_per_step": 68.17733092084733,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1001.5,
      "mem_peak_rss_mb": 1001.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 8,
      "train_kl": 0.11740223958718875,
      "val_kl": 0.16035175179426764,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.802175998687744,
      "ms_per_step": 68.32555371539324,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1026.7,
      "mem_peak_rss_mb": 1026.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 9,
      "train_kl": 0.12138282667753125,
      "val_kl": 0.16814685977117533,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.859650135040283,
      "ms_per_step": 68.48388466953246,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1052.0,
      "mem_peak_rss_mb": 1052.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 10,
      "train_kl": 0.11798489968146174,
      "val_kl": 0.1634493856631737,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.897222995758057,
      "ms_per_step": 68.58739117288721,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1078.9,
      "mem_peak_rss_mb": 1078.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 11,
      "train_kl": 0.11654890117238047,
      "val_kl": 0.1569947381033998,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.924623012542725,
      "ms_per_step": 68.66287331278987,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1107.4,
      "mem_peak_rss_mb": 1107.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 12,
      "train_kl": 0.11911328853243967,
      "val_kl": 0.16849150844931243,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.968549013137817,
      "ms_per_step": 68.78388157889206,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1135.8,
      "mem_peak_rss_mb": 1135.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 13,
      "train_kl": 0.1151566654648991,
      "val_kl": 0.17230987231897082,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.036677837371826,
      "ms_per_step": 68.97156429028051,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1161.1,
      "mem_peak_rss_mb": 1161.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 14,
      "train_kl": 0.15580638294870203,
      "val_kl": 0.2152879300074275,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.05228590965271,
      "ms_per_step": 69.01456173458047,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1186.5,
      "mem_peak_rss_mb": 1186.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 15,
      "train_kl": 0.18216431651972542,
      "val_kl": 0.2540460989914632,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.11486506462097,
      "ms_per_step": 69.18695610088422,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1214.1,
      "mem_peak_rss_mb": 1214.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 16,
      "train_kl": 0.2169819511575804,
      "val_kl": 0.2294750616989827,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.098084211349487,
      "ms_per_step": 69.14072785495726,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1241.4,
      "mem_peak_rss_mb": 1241.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 17,
      "train_kl": 0.26183460936073427,
      "val_kl": 0.26155818293822136,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.154356002807617,
      "ms_per_step": 69.29574656420832,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1272.0,
      "mem_peak_rss_mb": 1272.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 18,
      "train_kl": 0.2704276060351984,
      "val_kl": 0.31824590389101887,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.190845012664795,
      "ms_per_step": 69.39626725252009,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1297.2,
      "mem_peak_rss_mb": 1297.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 19,
      "train_kl": 0.2652509380799023,
      "val_kl": 0.2972109382606345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.200320959091187,
      "ms_per_step": 69.42237178813,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1325.1,
      "mem_peak_rss_mb": 1325.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 20,
      "train_kl": 0.26525453886545725,
      "val_kl": 0.3131240983023744,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.21837019920349,
      "ms_per_step": 69.4720942126818,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1351.4,
      "mem_peak_rss_mb": 1351.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 21,
      "train_kl": 0.29505714507306574,
      "val_kl": 0.32918863555816,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.244367122650146,
      "ms_per_step": 69.54371108168084,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1377.0,
      "mem_peak_rss_mb": 1377.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 22,
      "train_kl": 0.43090809142786607,
      "val_kl": 0.718955750479799,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.26305890083313,
      "ms_per_step": 69.59520358356234,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1402.4,
      "mem_peak_rss_mb": 1402.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 23,
      "train_kl": 0.7222089193576624,
      "val_kl": 0.888413187816424,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.293455123901367,
      "ms_per_step": 69.67893973526547,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1427.6,
      "mem_peak_rss_mb": 1427.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 24,
      "train_kl": 0.8504934818291467,
      "val_kl": 0.7008159672025467,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.296658039093018,
      "ms_per_step": 69.68776319309372,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1455.3,
      "mem_peak_rss_mb": 1455.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 25,
      "train_kl": 0.9804130867328854,
      "val_kl": 1.0652966410011684,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.35148811340332,
      "ms_per_step": 69.83881022976121,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1480.8,
      "mem_peak_rss_mb": 1480.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 26,
      "train_kl": 1.1523636586081554,
      "val_kl": 2.63748522986098,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.35899305343628,
      "ms_per_step": 69.85948499569223,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1507.2,
      "mem_peak_rss_mb": 1507.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 27,
      "train_kl": 1.2719766985286365,
      "val_kl": 1.6798894507647282,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.44278883934021,
      "ms_per_step": 70.09032738110251,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1532.7,
      "mem_peak_rss_mb": 1532.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 28,
      "train_kl": 1.3801701246214306,
      "val_kl": 1.8406604271280802,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.462253093719482,
      "ms_per_step": 70.14394791658259,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1557.9,
      "mem_peak_rss_mb": 1557.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 29,
      "train_kl": 1.575813422354128,
      "val_kl": 1.628641904156734,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.567960262298584,
      "ms_per_step": 70.43515223773714,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1583.5,
      "mem_peak_rss_mb": 1583.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 30,
      "train_kl": 1.957907525796864,
      "val_kl": 2.301018355908351,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.555851936340332,
      "ms_per_step": 70.4017959678797,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1612.2,
      "mem_peak_rss_mb": 1612.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 31,
      "train_kl": 2.4066597909638374,
      "val_kl": 3.0513530535280164,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.58245301246643,
      "ms_per_step": 70.47507716932901,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15323426773901072,
      "best_epoch": 6,
      "mem_rss_mb": 1635.8,
      "mem_peak_rss_mb": 1635.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    }
  ],
  "duration_seconds": 826.4837110042572,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1636 MB; peak mps_driver_allocated 1222 MB"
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
      "dropout": 0.0,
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
  "run_id": "mh_autoformer_10f_teacher_s44",
  "arch": "autoformer",
  "mode": "teacher_history",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 10f (HiC) seed 44: best val(chr6) KL 0.15323 at epoch 6 (31/150 epochs run, cap_binding=False); test(chr9) KL 0.15044, Sp 0.8283. reload_delta=0.00e+00

