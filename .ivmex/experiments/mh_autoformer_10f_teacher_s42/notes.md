# Run mh_autoformer_10f_teacher_s42

- **created_at:** 2026-12-23T21:16:11+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 7f4796f94dadd07d5bf7e4fe30dfb9e3a38c1bf1 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_autoformer_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.22818 | 0.16917 | nan | 21.9 | 60.4 |
| 2 | 0.14798 | 0.15593 | nan | 21.5 | 59.3 |
| 3 | 0.12939 | 0.15286 | nan | 22.5 | 62.0 |
| 4 | 0.11859 | 0.15642 | nan | 22.1 | 60.9 |
| 5 | 0.10696 | 0.15599 | nan | 22.8 | 62.9 |
| 6 | 0.10423 | 0.15193 | nan | 21.6 | 59.4 |
| 7 | 0.10279 | 0.14659 | nan | 21.6 | 59.4 |
| 8 | 0.09523 | 0.16852 | nan | 21.5 | 59.3 |
| 9 | 0.09054 | 0.13892 | nan | 21.5 | 59.3 |
| 10 | 0.08837 | 0.16369 | nan | 21.5 | 59.2 |
| 11 | 0.08510 | 0.13318 | nan | 21.5 | 59.3 |
| 12 | 0.08467 | 0.14025 | nan | 21.6 | 59.4 |
| 13 | 0.08392 | 0.13134 | nan | 21.5 | 59.3 |
| 14 | 0.08400 | 0.13603 | nan | 21.5 | 59.3 |
| 15 | 0.08385 | 0.13534 | nan | 22.0 | 60.6 |
| 16 | 0.08489 | 0.13293 | nan | 22.9 | 63.1 |
| 17 | 0.08819 | 0.14947 | nan | 21.5 | 59.3 |
| 18 | 0.08851 | 0.13398 | nan | 21.5 | 59.1 |
| 19 | 0.09046 | 0.14015 | nan | 21.9 | 60.4 |
| 20 | 0.08864 | 0.15092 | nan | 23.6 | 64.9 |
| 21 | 0.08720 | 0.13410 | nan | 22.4 | 61.7 |
| 22 | 0.08857 | 0.13993 | nan | 22.2 | 61.3 |
| 23 | 0.09081 | 0.13629 | nan | 22.3 | 61.5 |
| 24 | 0.09558 | 0.15993 | nan | 22.7 | 62.5 |
| 25 | 0.10151 | 0.15431 | nan | 21.9 | 60.2 |
| 26 | 0.11439 | 0.15721 | nan | 21.9 | 60.4 |
| 27 | 0.12842 | 0.19344 | nan | 22.4 | 61.7 |
| 28 | 0.20833 | 0.27611 | nan | 21.6 | 59.4 |
| 29 | 0.22377 | 0.28154 | nan | 21.6 | 59.4 |
| 30 | 0.30011 | 0.36948 | nan | 21.5 | 59.3 |
| 31 | 0.37957 | 0.34845 | nan | 21.5 | 59.3 |
| 32 | 0.33770 | 0.35157 | nan | 21.5 | 59.3 |
| 33 | 0.28528 | 0.24397 | nan | 21.5 | 59.3 |
| 34 | 0.30533 | 0.33087 | nan | 21.5 | 59.3 |
| 35 | 0.30594 | 0.26866 | nan | 21.5 | 59.2 |
| 36 | 0.31041 | 0.36078 | nan | 21.5 | 59.2 |
| 37 | 0.35534 | 0.33286 | nan | 21.5 | 59.2 |
| 38 | 0.41400 | 0.48135 | nan | 21.5 | 59.2 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.13134116895969541,
    "best_epoch": 13,
    "epochs_run": 38,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.13134108445912807,
      "MAE": 0.020089487885280092,
      "MSE": 0.0009389876017975765,
      "RMSE": 0.03064290459139891,
      "SpearmanR": 0.8496425714416244,
      "Wasserstein": 0.8680249103428404,
      "KSstat": 0.32494335347432024,
      "KL_batchmean_rows": 0.13134116895969541
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.13837205134984878,
      "MAE": 0.020608019812222753,
      "MSE": 0.0009460739226918051,
      "RMSE": 0.030758314691995157,
      "SpearmanR": 0.8388489479186766,
      "Wasserstein": 0.9261779298163874,
      "KSstat": 0.32527624309392267,
      "KL_batchmean_rows": 0.13837213981656518
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.22817839419382005,
      "val_kl": 0.16917132668624832,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.940639972686768,
      "ms_per_step": 60.44253436001864,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16917132668624832,
      "best_epoch": 1,
      "mem_rss_mb": 737.1,
      "mem_peak_rss_mb": 737.1,
      "mem_mps_allocated_mb": 33.6,
      "mem_mps_driver_mb": 1220.9
    },
    {
      "epoch": 2,
      "train_kl": 0.14797673998374913,
      "val_kl": 0.15593003938565442,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.51553201675415,
      "ms_per_step": 59.27143806268361,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15593003938565442,
      "best_epoch": 2,
      "mem_rss_mb": 841.3,
      "mem_peak_rss_mb": 841.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 3,
      "train_kl": 0.1293939376665541,
      "val_kl": 0.1528648128682393,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.514280080795288,
      "ms_per_step": 62.02281013993192,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1528648128682393,
      "best_epoch": 3,
      "mem_rss_mb": 881.6,
      "mem_peak_rss_mb": 881.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 4,
      "train_kl": 0.11859242070066042,
      "val_kl": 0.15641524208276295,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.124114274978638,
      "ms_per_step": 60.94797320930754,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1528648128682393,
      "best_epoch": 3,
      "mem_rss_mb": 915.0,
      "mem_peak_rss_mb": 915.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 5,
      "train_kl": 0.10695982332400382,
      "val_kl": 0.15599488318866833,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.83277201652527,
      "ms_per_step": 62.900198392631594,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1528648128682393,
      "best_epoch": 3,
      "mem_rss_mb": 943.8,
      "mem_peak_rss_mb": 943.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 6,
      "train_kl": 0.10423192878564198,
      "val_kl": 0.15193074851597904,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.57353925704956,
      "ms_per_step": 59.43123762272606,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15193074851597904,
      "best_epoch": 6,
      "mem_rss_mb": 971.2,
      "mem_peak_rss_mb": 971.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 7,
      "train_kl": 0.10278522730202057,
      "val_kl": 0.14659288642629756,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.567363023757935,
      "ms_per_step": 59.41422320594472,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.14659288642629756,
      "best_epoch": 7,
      "mem_rss_mb": 998.5,
      "mem_peak_rss_mb": 998.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 8,
      "train_kl": 0.09522562911195204,
      "val_kl": 0.16851548399449837,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.538794994354248,
      "ms_per_step": 59.335523400424925,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.14659288642629756,
      "best_epoch": 7,
      "mem_rss_mb": 1026.3,
      "mem_peak_rss_mb": 1026.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 9,
      "train_kl": 0.09053640675117819,
      "val_kl": 0.13891974936079043,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.52529788017273,
      "ms_per_step": 59.298341267693466,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13891974936079043,
      "best_epoch": 9,
      "mem_rss_mb": 1054.2,
      "mem_peak_rss_mb": 1054.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 10,
      "train_kl": 0.08836567467566035,
      "val_kl": 0.16369398612630331,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.497148990631104,
      "ms_per_step": 59.220796117441054,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13891974936079043,
      "best_epoch": 9,
      "mem_rss_mb": 1082.4,
      "mem_peak_rss_mb": 1082.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 11,
      "train_kl": 0.08509889928516277,
      "val_kl": 0.13317675748980656,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.51410412788391,
      "ms_per_step": 59.26750448452868,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13317675748980656,
      "best_epoch": 11,
      "mem_rss_mb": 1112.8,
      "mem_peak_rss_mb": 1112.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 12,
      "train_kl": 0.08466606808841722,
      "val_kl": 0.1402500895935243,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.550848960876465,
      "ms_per_step": 59.368729919769876,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13317675748980656,
      "best_epoch": 11,
      "mem_rss_mb": 1138.3,
      "mem_peak_rss_mb": 1138.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 13,
      "train_kl": 0.08392325255085943,
      "val_kl": 0.13134116895969541,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.52740979194641,
      "ms_per_step": 59.30415920646394,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1163.6,
      "mem_peak_rss_mb": 1163.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 14,
      "train_kl": 0.08400218857878168,
      "val_kl": 0.1360276752368201,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.53324604034424,
      "ms_per_step": 59.320237025741704,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1188.3,
      "mem_peak_rss_mb": 1188.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 15,
      "train_kl": 0.0838507050776613,
      "val_kl": 0.1353439074628663,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.995561122894287,
      "ms_per_step": 60.59383229447462,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1216.4,
      "mem_peak_rss_mb": 1216.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 16,
      "train_kl": 0.08489033927725366,
      "val_kl": 0.13293218353363684,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.905386924743652,
      "ms_per_step": 63.10023946210372,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1241.7,
      "mem_peak_rss_mb": 1241.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 17,
      "train_kl": 0.08819439883033435,
      "val_kl": 0.1494676267272396,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.526169061660767,
      "ms_per_step": 59.30074121669632,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1267.2,
      "mem_peak_rss_mb": 1267.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 18,
      "train_kl": 0.08851105881952386,
      "val_kl": 0.13398358065556185,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.4701030254364,
      "ms_per_step": 59.14628932627108,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1292.8,
      "mem_peak_rss_mb": 1292.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 19,
      "train_kl": 0.09045543759732864,
      "val_kl": 0.14014612843262825,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.922336101531982,
      "ms_per_step": 60.3921104725399,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1322.6,
      "mem_peak_rss_mb": 1322.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 20,
      "train_kl": 0.08863546141005088,
      "val_kl": 0.15091682733725925,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.55780577659607,
      "ms_per_step": 64.89753657464482,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1017.3,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 21,
      "train_kl": 0.08720443149407704,
      "val_kl": 0.13410148562981644,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.383408784866333,
      "ms_per_step": 61.66228315390175,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 950.5,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 22,
      "train_kl": 0.08856841897176317,
      "val_kl": 0.13993357286712554,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.234548091888428,
      "ms_per_step": 61.2521986002436,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 978.7,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 23,
      "train_kl": 0.09080991680546568,
      "val_kl": 0.13628941129701735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.320626258850098,
      "ms_per_step": 61.48932853677713,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1009.9,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 24,
      "train_kl": 0.09558331120769512,
      "val_kl": 0.15993327345372688,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.672773838043213,
      "ms_per_step": 62.459432060725106,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 730.9,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 25,
      "train_kl": 0.10151000413273976,
      "val_kl": 0.15430787740517238,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.86332607269287,
      "ms_per_step": 60.22954840962223,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 761.3,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 26,
      "train_kl": 0.11439067550188253,
      "val_kl": 0.15720736598680388,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.917447090148926,
      "ms_per_step": 60.378642121622384,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 781.0,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 27,
      "train_kl": 0.12842224987824102,
      "val_kl": 0.19344220579210725,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.38100290298462,
      "ms_per_step": 61.655655380122916,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 790.9,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 28,
      "train_kl": 0.20833460545326396,
      "val_kl": 0.2761096280146942,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.558111906051636,
      "ms_per_step": 59.3887380332001,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 820.8,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 29,
      "train_kl": 0.22376775487066958,
      "val_kl": 0.2815359766749817,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.57893395423889,
      "ms_per_step": 59.44609904749006,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 853.6,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 30,
      "train_kl": 0.3001073203139397,
      "val_kl": 0.3694839039597987,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.538058042526245,
      "ms_per_step": 59.33349323009985,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 881.3,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 31,
      "train_kl": 0.3795673677251359,
      "val_kl": 0.34845266428598826,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.520482778549194,
      "ms_per_step": 59.28507652492891,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 907.0,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 32,
      "train_kl": 0.3377042875391721,
      "val_kl": 0.35157420455148936,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.521734952926636,
      "ms_per_step": 59.28852604112021,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 933.6,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 33,
      "train_kl": 0.28527985431110237,
      "val_kl": 0.24397330154465044,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.53747582435608,
      "ms_per_step": 59.33188932329498,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 958.8,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 34,
      "train_kl": 0.3053318596657971,
      "val_kl": 0.33087432953526247,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.529038190841675,
      "ms_per_step": 59.308645153833815,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 984.4,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 35,
      "train_kl": 0.30593964950112273,
      "val_kl": 0.26865832567935266,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.505165815353394,
      "ms_per_step": 59.242881034031385,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1010.3,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 36,
      "train_kl": 0.310412107748762,
      "val_kl": 0.36077610430760687,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.50078296661377,
      "ms_per_step": 59.23080707056135,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1035.5,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 37,
      "train_kl": 0.3553415667009091,
      "val_kl": 0.33286469911880723,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.497831106185913,
      "ms_per_step": 59.22267522365265,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1059.1,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 38,
      "train_kl": 0.4140031956362002,
      "val_kl": 0.4813501986131927,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.503308057785034,
      "ms_per_step": 59.23776324458687,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.13134116895969541,
      "best_epoch": 13,
      "mem_rss_mb": 1085.0,
      "mem_peak_rss_mb": 1327.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    }
  ],
  "duration_seconds": 867.4425477981567,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1328 MB; peak mps_driver_allocated 1222 MB"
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

autoformer [teacher_history] 10f (HiC) seed 42: best val(chr6) KL 0.13134 at epoch 13 (38/150 epochs run, cap_binding=False); test(chr9) KL 0.13837, Sp 0.8388. reload_delta=0.00e+00

