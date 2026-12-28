# Run mh_autoformer_9f_teacher_s42

- **created_at:** 2026-12-23T10:20:01+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_autoformer_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.31183 | 0.87400 | nan | 27.3 | 75.1 |
| 2 | 0.18280 | 1.25636 | nan | 26.6 | 73.3 |
| 3 | 0.15269 | 1.19006 | nan | 26.7 | 73.5 |
| 4 | 0.14011 | 1.17862 | nan | 26.7 | 73.7 |
| 5 | 0.13318 | 1.13127 | nan | 26.7 | 73.7 |
| 6 | 0.12793 | 1.18540 | nan | 26.7 | 73.7 |
| 7 | 0.12342 | 0.92655 | nan | 26.8 | 73.7 |
| 8 | 0.12237 | 0.87739 | nan | 26.7 | 73.4 |
| 9 | 0.11855 | 0.87240 | nan | 26.0 | 71.8 |
| 10 | 0.11601 | 0.81046 | nan | 25.9 | 71.3 |
| 11 | 0.11474 | 0.87500 | nan | 25.8 | 71.2 |
| 12 | 0.11460 | 0.97079 | nan | 25.9 | 71.4 |
| 13 | 0.11418 | 0.89965 | nan | 26.0 | 71.6 |
| 14 | 0.11551 | 0.96135 | nan | 26.1 | 71.8 |
| 15 | 0.11726 | 1.03601 | nan | 26.1 | 72.0 |
| 16 | 0.11884 | 0.82137 | nan | 26.2 | 72.3 |
| 17 | 0.12261 | 0.83378 | nan | 26.2 | 72.3 |
| 18 | 0.12616 | 0.88890 | nan | 26.3 | 72.6 |
| 19 | 0.13086 | 0.91338 | nan | 26.4 | 72.7 |
| 20 | 0.13547 | 0.91757 | nan | 26.4 | 72.8 |
| 21 | 0.14340 | 0.82457 | nan | 26.5 | 72.9 |
| 22 | 0.15232 | 0.87155 | nan | 26.5 | 73.1 |
| 23 | 0.15637 | 1.00082 | nan | 26.5 | 73.1 |
| 24 | 0.16368 | 0.82312 | nan | 26.6 | 73.3 |
| 25 | 0.16925 | 0.98721 | nan | 26.6 | 73.3 |
| 26 | 0.17585 | 0.76169 | nan | 26.6 | 73.3 |
| 27 | 0.18982 | 0.99560 | nan | 26.6 | 73.4 |
| 28 | 0.20287 | 0.86099 | nan | 26.7 | 73.5 |
| 29 | 0.21476 | 1.05036 | nan | 26.7 | 73.5 |
| 30 | 0.27451 | 0.96902 | nan | 26.7 | 73.6 |
| 31 | 0.31308 | 0.93508 | nan | 26.7 | 73.6 |
| 32 | 0.42649 | 1.38977 | nan | 26.7 | 73.7 |
| 33 | 0.62646 | 1.47704 | nan | 26.7 | 73.6 |
| 34 | 1.18617 | 1.80289 | nan | 26.7 | 73.5 |
| 35 | 2.79957 | 6.96863 | nan | 26.6 | 73.4 |
| 36 | 7.41334 | 12.05801 | nan | 26.7 | 73.6 |
| 37 | 17.28269 | 31.26329 | nan | 26.7 | 73.6 |
| 38 | 40.46158 | 75.14161 | nan | 26.8 | 73.8 |
| 39 | 71.12678 | 107.76348 | nan | 26.9 | 74.1 |
| 40 | 107.32213 | 175.31179 | nan | 27.0 | 74.4 |
| 41 | 179.92623 | 308.10356 | nan | 27.2 | 74.8 |
| 42 | 256.84465 | 454.03624 | nan | 27.2 | 74.9 |
| 43 | 444.81504 | 649.82376 | nan | 27.2 | 75.0 |
| 44 | 504.41059 | 802.17027 | nan | 27.3 | 75.1 |
| 45 | 595.07528 | 979.65768 | nan | 27.3 | 75.2 |
| 46 | 899.20035 | 1080.53306 | nan | 27.3 | 75.3 |
| 47 | 1151.52547 | 1993.37488 | nan | 27.4 | 75.4 |
| 48 | 1633.45483 | 2371.66597 | nan | 27.3 | 75.3 |
| 49 | 2266.45700 | 3013.48824 | nan | 27.4 | 75.4 |
| 50 | 3407.88957 | 2640.37267 | nan | 27.5 | 75.8 |
| 51 | 5016.41111 | 7841.63083 | nan | 27.4 | 75.5 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.7616902872875018,
    "best_epoch": 26,
    "epochs_run": 51,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.761690202086014,
      "MAE": 0.0445250710432634,
      "MSE": 0.004163445226175387,
      "RMSE": 0.06452476444106857,
      "SpearmanR": 0.5081802057273592,
      "Wasserstein": 2.2636180863648683,
      "KSstat": 0.3380287009063444,
      "KL_batchmean_rows": 0.7616902872875018
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.9583212690577775,
      "MAE": 0.050136344370378394,
      "MSE": 0.0049156889191480126,
      "RMSE": 0.07011197414955603,
      "SpearmanR": 0.3901701439542614,
      "Wasserstein": 2.7017104488739565,
      "KSstat": 0.3515481123388582,
      "KL_batchmean_rows": 0.958321344786586
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.3118314629333407,
      "val_kl": 0.8739984382675493,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.263680934906006,
      "ms_per_step": 75.10655904932784,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 765.5,
      "mem_peak_rss_mb": 765.5,
      "mem_mps_allocated_mb": 40.6,
      "mem_mps_driver_mb": 1253.0
    },
    {
      "epoch": 2,
      "train_kl": 0.18280103839625997,
      "val_kl": 1.2563627467774912,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.621363878250122,
      "ms_per_step": 73.3370905736918,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 861.8,
      "mem_peak_rss_mb": 861.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 3,
      "train_kl": 0.15268680633920612,
      "val_kl": 1.1900591409458494,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.676873922348022,
      "ms_per_step": 73.49001080536645,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 891.4,
      "mem_peak_rss_mb": 891.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 4,
      "train_kl": 0.14010831089715983,
      "val_kl": 1.1786178179738025,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.736881971359253,
      "ms_per_step": 73.65532223514946,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 920.5,
      "mem_peak_rss_mb": 920.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 5,
      "train_kl": 0.13318166522611927,
      "val_kl": 1.1312669702166878,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.746257066726685,
      "ms_per_step": 73.68114894415065,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 953.4,
      "mem_peak_rss_mb": 953.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 6,
      "train_kl": 0.12792812230337422,
      "val_kl": 1.1854039575398148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.735536098480225,
      "ms_per_step": 73.65161459636425,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 980.5,
      "mem_peak_rss_mb": 980.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 7,
      "train_kl": 0.1234160178949025,
      "val_kl": 0.9265454704307717,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.763314723968506,
      "ms_per_step": 73.72813973545043,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 1005.8,
      "mem_peak_rss_mb": 1005.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 8,
      "train_kl": 0.12237328416141925,
      "val_kl": 0.8773891512360817,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.652097940444946,
      "ms_per_step": 73.42175741169407,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8739984382675493,
      "best_epoch": 1,
      "mem_rss_mb": 1031.1,
      "mem_peak_rss_mb": 1031.1,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 9,
      "train_kl": 0.11855335398153825,
      "val_kl": 0.8724001668371103,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.048094034194946,
      "ms_per_step": 71.75783480494475,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8724001668371103,
      "best_epoch": 9,
      "mem_rss_mb": 1061.7,
      "mem_peak_rss_mb": 1061.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 10,
      "train_kl": 0.11600712263961797,
      "val_kl": 0.8104628640719411,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.890964031219482,
      "ms_per_step": 71.32496978297378,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1090.0,
      "mem_peak_rss_mb": 1090.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 11,
      "train_kl": 0.11474178224473618,
      "val_kl": 0.8749950789252797,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.8448588848114,
      "ms_per_step": 71.197958360362,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1115.8,
      "mem_peak_rss_mb": 1115.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 12,
      "train_kl": 0.11460070355125695,
      "val_kl": 0.9707893411918709,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.919999837875366,
      "ms_per_step": 71.40495823106161,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1141.0,
      "mem_peak_rss_mb": 1141.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 13,
      "train_kl": 0.11418415195521572,
      "val_kl": 0.8996489579583943,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.977434158325195,
      "ms_per_step": 71.56317949951844,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1169.8,
      "mem_peak_rss_mb": 1169.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 14,
      "train_kl": 0.11550873351737487,
      "val_kl": 0.9613480588100468,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.077338933944702,
      "ms_per_step": 71.8383992670653,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1201.0,
      "mem_peak_rss_mb": 1201.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 15,
      "train_kl": 0.11726092863263506,
      "val_kl": 1.0360131969624775,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.14364504814148,
      "ms_per_step": 72.02106073868177,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1228.6,
      "mem_peak_rss_mb": 1228.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 16,
      "train_kl": 0.11884086187056601,
      "val_kl": 0.8213733540560904,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.227839946746826,
      "ms_per_step": 72.25300260811798,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1254.2,
      "mem_peak_rss_mb": 1254.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 17,
      "train_kl": 0.12261163751202181,
      "val_kl": 0.8337786285538688,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.232258796691895,
      "ms_per_step": 72.26517574846253,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1279.4,
      "mem_peak_rss_mb": 1279.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 18,
      "train_kl": 0.12616362182562016,
      "val_kl": 0.888895956195013,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.343714237213135,
      "ms_per_step": 72.57221552951277,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1305.2,
      "mem_peak_rss_mb": 1305.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 19,
      "train_kl": 0.1308642470023849,
      "val_kl": 0.9133802788495298,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.402565002441406,
      "ms_per_step": 72.73433884970085,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1330.2,
      "mem_peak_rss_mb": 1330.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 20,
      "train_kl": 0.135470137102709,
      "val_kl": 0.9175688976967803,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.425372838974,
      "ms_per_step": 72.79717035530027,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1355.7,
      "mem_peak_rss_mb": 1355.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 21,
      "train_kl": 0.1434023047569041,
      "val_kl": 0.8245656563796305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.468755960464478,
      "ms_per_step": 72.916683086679,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1383.4,
      "mem_peak_rss_mb": 1383.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 22,
      "train_kl": 0.15232184904912285,
      "val_kl": 0.8715502159833188,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.549572944641113,
      "ms_per_step": 73.13931940672482,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1408.8,
      "mem_peak_rss_mb": 1408.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 23,
      "train_kl": 0.1563684047705214,
      "val_kl": 1.0008179436997704,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.52182102203369,
      "ms_per_step": 73.06286782929392,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1434.2,
      "mem_peak_rss_mb": 1434.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 24,
      "train_kl": 0.163684999236719,
      "val_kl": 0.8231227534775287,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.614946842193604,
      "ms_per_step": 73.31941278841214,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1459.4,
      "mem_peak_rss_mb": 1459.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 25,
      "train_kl": 0.16924510342030485,
      "val_kl": 0.9872060020884719,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.611236810684204,
      "ms_per_step": 73.30919231593445,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.8104628640719411,
      "best_epoch": 10,
      "mem_rss_mb": 1484.9,
      "mem_peak_rss_mb": 1484.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 26,
      "train_kl": 0.17584727244764647,
      "val_kl": 0.7616902872875018,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.599783182144165,
      "ms_per_step": 73.27763962023187,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1510.5,
      "mem_peak_rss_mb": 1510.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 27,
      "train_kl": 0.1898213711980289,
      "val_kl": 0.9956033332110171,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.639164209365845,
      "ms_per_step": 73.38612729852849,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1538.0,
      "mem_peak_rss_mb": 1538.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 28,
      "train_kl": 0.20286663471831434,
      "val_kl": 0.8609948916017469,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.68995690345764,
      "ms_per_step": 73.52605207564089,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1566.7,
      "mem_peak_rss_mb": 1566.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 29,
      "train_kl": 0.21475725549147476,
      "val_kl": 1.0503579615106036,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.695950984954834,
      "ms_per_step": 73.54256469684528,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1593.7,
      "mem_peak_rss_mb": 1593.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 30,
      "train_kl": 0.27450660798832077,
      "val_kl": 0.9690174921041529,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.734463214874268,
      "ms_per_step": 73.64865899414399,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1620.5,
      "mem_peak_rss_mb": 1620.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 31,
      "train_kl": 0.3130792754166054,
      "val_kl": 0.9350842259801767,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.727288961410522,
      "ms_per_step": 73.6288952104973,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1646.9,
      "mem_peak_rss_mb": 1646.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 32,
      "train_kl": 0.42649447137987645,
      "val_kl": 1.389770726783038,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.741459846496582,
      "ms_per_step": 73.66793346142309,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1673.3,
      "mem_peak_rss_mb": 1673.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 33,
      "train_kl": 0.6264590322150343,
      "val_kl": 1.4770447330532477,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.734700918197632,
      "ms_per_step": 73.6493138242359,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1698.2,
      "mem_peak_rss_mb": 1698.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 34,
      "train_kl": 1.1861658001898405,
      "val_kl": 1.8028857182159885,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.677857160568237,
      "ms_per_step": 73.4927194506012,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1725.8,
      "mem_peak_rss_mb": 1725.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 35,
      "train_kl": 2.7995743784365903,
      "val_kl": 6.968634567952228,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.648926258087158,
      "ms_per_step": 73.41301999473046,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1751.4,
      "mem_peak_rss_mb": 1751.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 36,
      "train_kl": 7.413340837173882,
      "val_kl": 12.058005064995987,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.718738079071045,
      "ms_per_step": 73.60533906080178,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1776.6,
      "mem_peak_rss_mb": 1776.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 37,
      "train_kl": 17.28269037924522,
      "val_kl": 31.263291428672584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.705244302749634,
      "ms_per_step": 73.56816612327722,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1800.8,
      "mem_peak_rss_mb": 1800.8,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 38,
      "train_kl": 40.46157696621477,
      "val_kl": 75.14161262627455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.782407999038696,
      "ms_per_step": 73.7807382893628,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1826.3,
      "mem_peak_rss_mb": 1826.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 39,
      "train_kl": 71.12677694483565,
      "val_kl": 107.76348482345166,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.8856098651886,
      "ms_per_step": 74.06504095093278,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1851.6,
      "mem_peak_rss_mb": 1851.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 40,
      "train_kl": 107.32212780198446,
      "val_kl": 175.31179250849698,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 26.99845290184021,
      "ms_per_step": 74.37590331085457,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1877.2,
      "mem_peak_rss_mb": 1877.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 41,
      "train_kl": 179.92622991304424,
      "val_kl": 308.1035628304381,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.150612115859985,
      "ms_per_step": 74.7950746993388,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1902.3,
      "mem_peak_rss_mb": 1902.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 42,
      "train_kl": 256.8446477044056,
      "val_kl": 454.0362372545317,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.171979904174805,
      "ms_per_step": 74.85393912995814,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1926.7,
      "mem_peak_rss_mb": 1926.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 43,
      "train_kl": 444.8150390961282,
      "val_kl": 649.8237584969788,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.242671251296997,
      "ms_per_step": 75.04868113304958,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1952.2,
      "mem_peak_rss_mb": 1952.2,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 44,
      "train_kl": 504.41059139871726,
      "val_kl": 802.1702700151058,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.275213956832886,
      "ms_per_step": 75.13833045959473,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 1977.4,
      "mem_peak_rss_mb": 1977.4,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 45,
      "train_kl": 595.07528425905,
      "val_kl": 979.6576756042296,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.31324601173401,
      "ms_per_step": 75.24310196069975,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2003.3,
      "mem_peak_rss_mb": 2003.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 46,
      "train_kl": 899.2003511791387,
      "val_kl": 1080.5330626888217,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.332841157913208,
      "ms_per_step": 75.2970830796507,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2028.7,
      "mem_peak_rss_mb": 2028.7,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 47,
      "train_kl": 1151.525470323799,
      "val_kl": 1993.374881986405,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.38650608062744,
      "ms_per_step": 75.444920332307,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2053.0,
      "mem_peak_rss_mb": 2053.0,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 48,
      "train_kl": 1633.454829780852,
      "val_kl": 2371.6659743202417,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.330223321914673,
      "ms_per_step": 75.28987141023326,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2078.3,
      "mem_peak_rss_mb": 2078.3,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 49,
      "train_kl": 2266.4570036748883,
      "val_kl": 3013.4882411253775,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.38042902946472,
      "ms_per_step": 75.42817914453092,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2103.9,
      "mem_peak_rss_mb": 2103.9,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 50,
      "train_kl": 3407.889566384728,
      "val_kl": 2640.372672771903,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.525346040725708,
      "ms_per_step": 75.82739956122785,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2129.6,
      "mem_peak_rss_mb": 2129.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    },
    {
      "epoch": 51,
      "train_kl": 5016.41110927277,
      "val_kl": 7841.630834592145,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 27.419270992279053,
      "ms_per_step": 75.53518179691198,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.7616902872875018,
      "best_epoch": 26,
      "mem_rss_mb": 2154.6,
      "mem_peak_rss_mb": 2154.6,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1253.5
    }
  ],
  "duration_seconds": 1416.075455904007,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 2155 MB; peak mps_driver_allocated 1254 MB"
  },
  "model": {
    "name": "autoformer[teacher_history](enc_in=9)",
    "params_total": 807792,
    "params_trainable": 469344,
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
  "run_id": "mh_autoformer_9f_teacher_s42",
  "arch": "autoformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.76169 at epoch 26 (51/150 epochs run, cap_binding=False); test(chr9) KL 0.95832, Sp 0.3902. reload_delta=0.00e+00

