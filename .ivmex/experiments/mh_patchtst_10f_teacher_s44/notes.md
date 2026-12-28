# Run mh_patchtst_10f_teacher_s44

- **created_at:** 2026-12-24T08:57:17+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 44 --device mps --run_id mh_patchtst_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14891 | 0.08133 | nan | 76.6 | 210.9 |
| 2 | 0.07332 | 0.07662 | nan | 76.2 | 210.0 |
| 3 | 0.06974 | 0.07061 | nan | 76.9 | 211.9 |
| 4 | 0.06609 | 0.06862 | nan | 77.6 | 213.8 |
| 5 | 0.06413 | 0.07011 | nan | 78.5 | 216.2 |
| 6 | 0.06252 | 0.06590 | nan | 79.2 | 218.2 |
| 7 | 0.06181 | 0.06619 | nan | 79.5 | 219.1 |
| 8 | 0.06071 | 0.06630 | nan | 79.8 | 219.8 |
| 9 | 0.05978 | 0.06570 | nan | 80.0 | 220.5 |
| 10 | 0.05944 | 0.06453 | nan | 80.1 | 220.6 |
| 11 | 0.05851 | 0.06348 | nan | 80.3 | 221.2 |
| 12 | 0.05780 | 0.06707 | nan | 80.6 | 221.9 |
| 13 | 0.05711 | 0.06579 | nan | 81.0 | 223.1 |
| 14 | 0.05676 | 0.06413 | nan | 81.3 | 224.0 |
| 15 | 0.05611 | 0.06273 | nan | 81.7 | 225.0 |
| 16 | 0.05536 | 0.06076 | nan | 81.9 | 225.6 |
| 17 | 0.05539 | 0.06095 | nan | 75.6 | 208.4 |
| 18 | 0.05548 | 0.06418 | nan | 72.7 | 200.2 |
| 19 | 0.05503 | 0.06072 | nan | 72.8 | 200.5 |
| 20 | 0.05446 | 0.06013 | nan | 72.9 | 200.8 |
| 21 | 0.05425 | 0.06074 | nan | 73.2 | 201.7 |
| 22 | 0.05450 | 0.06023 | nan | 73.7 | 203.0 |
| 23 | 0.05376 | 0.05949 | nan | 74.1 | 204.1 |
| 24 | 0.05378 | 0.05982 | nan | 74.8 | 206.0 |
| 25 | 0.05383 | 0.06099 | nan | 75.3 | 207.3 |
| 26 | 0.05322 | 0.05907 | nan | 75.5 | 208.1 |
| 27 | 0.05295 | 0.05897 | nan | 75.8 | 208.8 |
| 28 | 0.05311 | 0.06221 | nan | 76.2 | 209.9 |
| 29 | 0.05281 | 0.05999 | nan | 76.5 | 210.7 |
| 30 | 0.05270 | 0.06058 | nan | 76.9 | 211.8 |
| 31 | 0.05250 | 0.06148 | nan | 77.5 | 213.5 |
| 32 | 0.05251 | 0.06092 | nan | 78.3 | 215.7 |
| 33 | 0.05252 | 0.06046 | nan | 79.0 | 217.5 |
| 34 | 0.05204 | 0.05890 | nan | 79.5 | 219.0 |
| 35 | 0.05192 | 0.06087 | nan | 79.8 | 219.9 |
| 36 | 0.05201 | 0.06128 | nan | 77.2 | 212.6 |
| 37 | 0.05175 | 0.05868 | nan | 72.7 | 200.2 |
| 38 | 0.05171 | 0.06102 | nan | 72.8 | 200.6 |
| 39 | 0.05126 | 0.06182 | nan | 72.8 | 200.6 |
| 40 | 0.05142 | 0.06147 | nan | 73.2 | 201.6 |
| 41 | 0.05111 | 0.05947 | nan | 73.5 | 202.4 |
| 42 | 0.05080 | 0.05977 | nan | 73.9 | 203.5 |
| 43 | 0.05087 | 0.06005 | nan | 74.8 | 206.1 |
| 44 | 0.05076 | 0.06030 | nan | 74.9 | 206.4 |
| 45 | 0.05043 | 0.06112 | nan | 75.3 | 207.5 |
| 46 | 0.05061 | 0.06109 | nan | 75.6 | 208.2 |
| 47 | 0.05008 | 0.06053 | nan | 76.0 | 209.3 |
| 48 | 0.04991 | 0.06058 | nan | 76.3 | 210.3 |
| 49 | 0.04984 | 0.06125 | nan | 76.7 | 211.3 |
| 50 | 0.04966 | 0.06217 | nan | 77.4 | 213.1 |
| 51 | 0.04962 | 0.05949 | nan | 78.1 | 215.1 |
| 52 | 0.04951 | 0.05867 | nan | 78.8 | 217.1 |
| 53 | 0.04908 | 0.06030 | nan | 77.1 | 212.5 |
| 54 | 0.04963 | 0.05915 | nan | 72.7 | 200.2 |
| 55 | 0.04902 | 0.05966 | nan | 72.8 | 200.4 |
| 56 | 0.04879 | 0.06210 | nan | 72.8 | 200.5 |
| 57 | 0.04839 | 0.06320 | nan | 73.0 | 201.2 |
| 58 | 0.04846 | 0.06078 | nan | 73.4 | 202.1 |
| 59 | 0.04845 | 0.06004 | nan | 74.7 | 205.7 |
| 60 | 0.04813 | 0.05934 | nan | 74.3 | 204.7 |
| 61 | 0.04803 | 0.06132 | nan | 74.5 | 205.4 |
| 62 | 0.04785 | 0.06128 | nan | 74.9 | 206.4 |
| 63 | 0.04766 | 0.06267 | nan | 75.4 | 207.6 |
| 64 | 0.04757 | 0.06178 | nan | 75.9 | 209.0 |
| 65 | 0.04769 | 0.06125 | nan | 76.3 | 210.2 |
| 66 | 0.04748 | 0.06033 | nan | 76.7 | 211.2 |
| 67 | 0.04731 | 0.06092 | nan | 77.5 | 213.4 |
| 68 | 0.04721 | 0.06390 | nan | 78.1 | 215.2 |
| 69 | 0.04653 | 0.06080 | nan | 78.8 | 217.2 |
| 70 | 0.04657 | 0.06177 | nan | 79.5 | 219.0 |
| 71 | 0.04665 | 0.06030 | nan | 79.7 | 219.6 |
| 72 | 0.04629 | 0.06092 | nan | 80.0 | 220.3 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.05867328744640523,
    "best_epoch": 52,
    "epochs_run": 72,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05867320225766909,
      "MAE": 0.012813682311476988,
      "MSE": 0.0003978147118312789,
      "RMSE": 0.019945292974315493,
      "SpearmanR": 0.9222574769456607,
      "Wasserstein": 0.5486309730143386,
      "KSstat": 0.29869712990936553,
      "KL_batchmean_rows": 0.05867328744640523
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06345973734238432,
      "MAE": 0.012955064517528933,
      "MSE": 0.00041844462318623685,
      "RMSE": 0.020455919025705906,
      "SpearmanR": 0.9032654649144446,
      "Wasserstein": 0.5749751545125419,
      "KSstat": 0.2927313535911602,
      "KL_batchmean_rows": 0.06345982358381015
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.1489140016973511,
      "val_kl": 0.08133096579698637,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.55505204200745,
      "ms_per_step": 210.8954601708194,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08133096579698637,
      "best_epoch": 1,
      "mem_rss_mb": 757.2,
      "mem_peak_rss_mb": 757.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.0
    },
    {
      "epoch": 2,
      "train_kl": 0.0733243571927889,
      "val_kl": 0.07661564602232411,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.22247290611267,
      "ms_per_step": 209.97926420416715,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.07661564602232411,
      "best_epoch": 2,
      "mem_rss_mb": 815.2,
      "mem_peak_rss_mb": 815.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 3,
      "train_kl": 0.06974146030740633,
      "val_kl": 0.0706112783841136,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.9128110408783,
      "ms_per_step": 211.88102215117988,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0706112783841136,
      "best_epoch": 3,
      "mem_rss_mb": 836.8,
      "mem_peak_rss_mb": 836.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 4,
      "train_kl": 0.06608501823808864,
      "val_kl": 0.06862352218512682,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.60870027542114,
      "ms_per_step": 213.79807238408029,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06862352218512682,
      "best_epoch": 4,
      "mem_rss_mb": 856.7,
      "mem_peak_rss_mb": 856.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 5,
      "train_kl": 0.06412866342166239,
      "val_kl": 0.07011319849066144,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.49688816070557,
      "ms_per_step": 216.24487096613103,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06862352218512682,
      "best_epoch": 4,
      "mem_rss_mb": 876.9,
      "mem_peak_rss_mb": 876.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 6,
      "train_kl": 0.06251954598244557,
      "val_kl": 0.06589841338442892,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.19295692443848,
      "ms_per_step": 218.16241576980298,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06589841338442892,
      "best_epoch": 6,
      "mem_rss_mb": 892.1,
      "mem_peak_rss_mb": 892.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 7,
      "train_kl": 0.06181193541314648,
      "val_kl": 0.06619279276568364,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.53712606430054,
      "ms_per_step": 219.11054012204005,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06589841338442892,
      "best_epoch": 6,
      "mem_rss_mb": 909.9,
      "mem_peak_rss_mb": 909.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 8,
      "train_kl": 0.06070899478988542,
      "val_kl": 0.0663048198215911,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.77028203010559,
      "ms_per_step": 219.75284305814213,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06589841338442892,
      "best_epoch": 6,
      "mem_rss_mb": 926.9,
      "mem_peak_rss_mb": 926.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 9,
      "train_kl": 0.05978188179330721,
      "val_kl": 0.06569724212600385,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.04050588607788,
      "ms_per_step": 220.49726139415395,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06569724212600385,
      "best_epoch": 9,
      "mem_rss_mb": 944.8,
      "mem_peak_rss_mb": 944.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 10,
      "train_kl": 0.059442449083998185,
      "val_kl": 0.06452665314573536,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.09512329101562,
      "ms_per_step": 220.64772256478133,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06452665314573536,
      "best_epoch": 10,
      "mem_rss_mb": 963.2,
      "mem_peak_rss_mb": 963.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 11,
      "train_kl": 0.05851317802572382,
      "val_kl": 0.06347792256634761,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.28938436508179,
      "ms_per_step": 221.1828770387928,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06347792256634761,
      "best_epoch": 11,
      "mem_rss_mb": 984.0,
      "mem_peak_rss_mb": 984.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 12,
      "train_kl": 0.05780055492952179,
      "val_kl": 0.06706800071854606,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.5653748512268,
      "ms_per_step": 221.94318140833832,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06347792256634761,
      "best_epoch": 11,
      "mem_rss_mb": 1004.1,
      "mem_peak_rss_mb": 1004.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 13,
      "train_kl": 0.05711257054416601,
      "val_kl": 0.06578797905106559,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 80.96720314025879,
      "ms_per_step": 223.0501463918975,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06347792256634761,
      "best_epoch": 11,
      "mem_rss_mb": 1021.9,
      "mem_peak_rss_mb": 1021.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 14,
      "train_kl": 0.05675805960435513,
      "val_kl": 0.06412978532451157,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.31422901153564,
      "ms_per_step": 224.0061405276464,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06347792256634761,
      "best_epoch": 11,
      "mem_rss_mb": 1041.7,
      "mem_peak_rss_mb": 1041.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 15,
      "train_kl": 0.05610963164446439,
      "val_kl": 0.062729220664033,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.66100001335144,
      "ms_per_step": 224.96143254366788,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.062729220664033,
      "best_epoch": 15,
      "mem_rss_mb": 1062.3,
      "mem_peak_rss_mb": 1062.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 16,
      "train_kl": 0.055363536209442725,
      "val_kl": 0.060762270987934214,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 81.88089084625244,
      "ms_per_step": 225.56719241391858,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060762270987934214,
      "best_epoch": 16,
      "mem_rss_mb": 1087.2,
      "mem_peak_rss_mb": 1087.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 17,
      "train_kl": 0.055393212631385844,
      "val_kl": 0.06095451141772314,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.64497995376587,
      "ms_per_step": 208.38837452828062,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060762270987934214,
      "best_epoch": 16,
      "mem_rss_mb": 1108.8,
      "mem_peak_rss_mb": 1108.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 18,
      "train_kl": 0.055484029513170566,
      "val_kl": 0.06417886857900014,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.65592384338379,
      "ms_per_step": 200.15406017461098,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.060762270987934214,
      "best_epoch": 16,
      "mem_rss_mb": 1127.9,
      "mem_peak_rss_mb": 1127.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 19,
      "train_kl": 0.05502930491875354,
      "val_kl": 0.06072005879842983,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.7909927368164,
      "ms_per_step": 200.52615079012784,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06072005879842983,
      "best_epoch": 19,
      "mem_rss_mb": 1143.3,
      "mem_peak_rss_mb": 1143.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 20,
      "train_kl": 0.05445845912598053,
      "val_kl": 0.06013260103784659,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.88067317008972,
      "ms_per_step": 200.77320432531604,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06013260103784659,
      "best_epoch": 20,
      "mem_rss_mb": 1161.0,
      "mem_peak_rss_mb": 1161.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 21,
      "train_kl": 0.05424993741775019,
      "val_kl": 0.0607401942918668,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.20632410049438,
      "ms_per_step": 201.6703143264308,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06013260103784659,
      "best_epoch": 20,
      "mem_rss_mb": 1178.4,
      "mem_peak_rss_mb": 1178.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 22,
      "train_kl": 0.05449941356155826,
      "val_kl": 0.060229084210813584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.69666314125061,
      "ms_per_step": 203.0211105819576,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.06013260103784659,
      "best_epoch": 20,
      "mem_rss_mb": 1197.5,
      "mem_peak_rss_mb": 1197.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 23,
      "train_kl": 0.0537584293685012,
      "val_kl": 0.05948853262241513,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.0951669216156,
      "ms_per_step": 204.11891713943692,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05948853262241513,
      "best_epoch": 23,
      "mem_rss_mb": 1214.8,
      "mem_peak_rss_mb": 1214.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 24,
      "train_kl": 0.05377703597230359,
      "val_kl": 0.059818476852693585,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.77932596206665,
      "ms_per_step": 206.0036527880624,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05948853262241513,
      "best_epoch": 23,
      "mem_rss_mb": 1236.7,
      "mem_peak_rss_mb": 1236.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 25,
      "train_kl": 0.05383430671757575,
      "val_kl": 0.060986189251579906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.25164604187012,
      "ms_per_step": 207.30481003270006,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05948853262241513,
      "best_epoch": 23,
      "mem_rss_mb": 1253.4,
      "mem_peak_rss_mb": 1253.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 26,
      "train_kl": 0.05322257506330151,
      "val_kl": 0.05907491254662459,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.54175996780396,
      "ms_per_step": 208.10402194987316,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05907491254662459,
      "best_epoch": 26,
      "mem_rss_mb": 1270.7,
      "mem_peak_rss_mb": 1270.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 27,
      "train_kl": 0.0529535202304358,
      "val_kl": 0.05896732468619448,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.7781891822815,
      "ms_per_step": 208.75534209994902,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1292.1,
      "mem_peak_rss_mb": 1292.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 28,
      "train_kl": 0.05310659059233574,
      "val_kl": 0.06221048104438897,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.19714617729187,
      "ms_per_step": 209.90949360135502,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1312.6,
      "mem_peak_rss_mb": 1312.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 29,
      "train_kl": 0.05281193928982929,
      "val_kl": 0.05998964554593642,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.46869492530823,
      "ms_per_step": 210.65756177770862,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1329.5,
      "mem_peak_rss_mb": 1329.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 30,
      "train_kl": 0.05269508341907141,
      "val_kl": 0.060580749454094925,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.90080189704895,
      "ms_per_step": 211.84793911032767,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1344.9,
      "mem_peak_rss_mb": 1344.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 31,
      "train_kl": 0.05249763019485579,
      "val_kl": 0.06147599479583095,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.48932218551636,
      "ms_per_step": 213.4692071226346,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1360.7,
      "mem_peak_rss_mb": 1360.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 32,
      "train_kl": 0.0525066656760933,
      "val_kl": 0.060920661741873286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.2947928905487,
      "ms_per_step": 215.68813468470717,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1378.1,
      "mem_peak_rss_mb": 1378.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 33,
      "train_kl": 0.052515009679823865,
      "val_kl": 0.06045501210538282,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.96627402305603,
      "ms_per_step": 217.5379449670965,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05896732468619448,
      "best_epoch": 27,
      "mem_rss_mb": 1395.3,
      "mem_peak_rss_mb": 1395.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 34,
      "train_kl": 0.05203981353765348,
      "val_kl": 0.05889606648701556,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.47909212112427,
      "ms_per_step": 218.95066700034232,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05889606648701556,
      "best_epoch": 34,
      "mem_rss_mb": 1412.7,
      "mem_peak_rss_mb": 1412.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 35,
      "train_kl": 0.05191991211379527,
      "val_kl": 0.060870858765800916,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.82231593132019,
      "ms_per_step": 219.8961871386231,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05889606648701556,
      "best_epoch": 34,
      "mem_rss_mb": 1430.4,
      "mem_peak_rss_mb": 1430.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 36,
      "train_kl": 0.052005396042398844,
      "val_kl": 0.061276637391381394,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.16495180130005,
      "ms_per_step": 212.57562479696983,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05889606648701556,
      "best_epoch": 34,
      "mem_rss_mb": 1448.1,
      "mem_peak_rss_mb": 1448.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 37,
      "train_kl": 0.05175128099880599,
      "val_kl": 0.05868467333813809,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.66309809684753,
      "ms_per_step": 200.17382395825766,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1465.2,
      "mem_peak_rss_mb": 1465.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 38,
      "train_kl": 0.05171278978059114,
      "val_kl": 0.06102053722946305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.82763600349426,
      "ms_per_step": 200.62709642835884,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1484.7,
      "mem_peak_rss_mb": 1484.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 39,
      "train_kl": 0.051256709159980464,
      "val_kl": 0.061816446298558904,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.81936073303223,
      "ms_per_step": 200.60429954003368,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1502.2,
      "mem_peak_rss_mb": 1502.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 40,
      "train_kl": 0.051423569469002,
      "val_kl": 0.06146843426177149,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.16598582267761,
      "ms_per_step": 201.5591895941532,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1519.6,
      "mem_peak_rss_mb": 1519.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 41,
      "train_kl": 0.0511069849810817,
      "val_kl": 0.059466055296699086,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.45409512519836,
      "ms_per_step": 202.35287913277787,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1539.4,
      "mem_peak_rss_mb": 1539.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 42,
      "train_kl": 0.05079776625413212,
      "val_kl": 0.05976914970536246,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.86777806282043,
      "ms_per_step": 203.4925015504695,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1554.3,
      "mem_peak_rss_mb": 1554.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 43,
      "train_kl": 0.05086912600626302,
      "val_kl": 0.06005190290353089,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.80255603790283,
      "ms_per_step": 206.06764748733562,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1570.1,
      "mem_peak_rss_mb": 1570.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 44,
      "train_kl": 0.05076334671663844,
      "val_kl": 0.06030473276927752,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.93903470039368,
      "ms_per_step": 206.4436217641699,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1588.0,
      "mem_peak_rss_mb": 1588.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 45,
      "train_kl": 0.05043157296814538,
      "val_kl": 0.061121337723515905,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.31134510040283,
      "ms_per_step": 207.4692702490436,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1605.4,
      "mem_peak_rss_mb": 1605.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 46,
      "train_kl": 0.050613737960163885,
      "val_kl": 0.061088611136030216,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.58163285255432,
      "ms_per_step": 208.21386460758765,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1622.9,
      "mem_peak_rss_mb": 1622.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 47,
      "train_kl": 0.05007856120624818,
      "val_kl": 0.06052962127408953,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.96330976486206,
      "ms_per_step": 209.2653161566448,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1640.5,
      "mem_peak_rss_mb": 1640.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 48,
      "train_kl": 0.049913606029157793,
      "val_kl": 0.0605752224648467,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.33282089233398,
      "ms_per_step": 210.28325314692557,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1657.7,
      "mem_peak_rss_mb": 1657.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 49,
      "train_kl": 0.049844459581802045,
      "val_kl": 0.061254853712467985,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.71939086914062,
      "ms_per_step": 211.3481842125086,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1675.2,
      "mem_peak_rss_mb": 1675.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 50,
      "train_kl": 0.04966047403117842,
      "val_kl": 0.06217114241101591,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.35150289535522,
      "ms_per_step": 213.08953965662596,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1692.6,
      "mem_peak_rss_mb": 1692.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 51,
      "train_kl": 0.04961525830478707,
      "val_kl": 0.05949249959064034,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.07746028900146,
      "ms_per_step": 215.0894222837506,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05868467333813809,
      "best_epoch": 37,
      "mem_rss_mb": 1710.2,
      "mem_peak_rss_mb": 1710.2,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 52,
      "train_kl": 0.04950729485590924,
      "val_kl": 0.05867328744640523,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.8082811832428,
      "ms_per_step": 217.10270298413994,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1727.5,
      "mem_peak_rss_mb": 1727.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 53,
      "train_kl": 0.0490806106036688,
      "val_kl": 0.060297339776491474,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.14710783958435,
      "ms_per_step": 212.52646787764283,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1745.7,
      "mem_peak_rss_mb": 1745.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 54,
      "train_kl": 0.049634417154654324,
      "val_kl": 0.05914658390863425,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.67579817771912,
      "ms_per_step": 200.2088104069397,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1760.7,
      "mem_peak_rss_mb": 1760.7,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 55,
      "train_kl": 0.04902021138423402,
      "val_kl": 0.05966179882291581,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.76285696029663,
      "ms_per_step": 200.44864176390257,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1776.4,
      "mem_peak_rss_mb": 1776.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 56,
      "train_kl": 0.04878512380988473,
      "val_kl": 0.06210008387839326,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.77602887153625,
      "ms_per_step": 200.48492802076103,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1793.8,
      "mem_peak_rss_mb": 1793.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 57,
      "train_kl": 0.04838521033525467,
      "val_kl": 0.06320456810228053,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.01775789260864,
      "ms_per_step": 201.15084818900453,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1811.1,
      "mem_peak_rss_mb": 1811.1,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 58,
      "train_kl": 0.04846422718042513,
      "val_kl": 0.06078006522533037,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.37495803833008,
      "ms_per_step": 202.13487062900847,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1828.6,
      "mem_peak_rss_mb": 1828.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 59,
      "train_kl": 0.048447525636716324,
      "val_kl": 0.060038402073332914,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.65541410446167,
      "ms_per_step": 205.66229780843435,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1846.0,
      "mem_peak_rss_mb": 1846.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 60,
      "train_kl": 0.0481275903681914,
      "val_kl": 0.059341051787408096,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.30292701721191,
      "ms_per_step": 204.69125900058378,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1863.0,
      "mem_peak_rss_mb": 1863.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 61,
      "train_kl": 0.04803104894671887,
      "val_kl": 0.06131906466181545,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.54903388023376,
      "ms_per_step": 205.36923933948697,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1880.4,
      "mem_peak_rss_mb": 1880.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 62,
      "train_kl": 0.04785155321243052,
      "val_kl": 0.06127525773293302,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.93899703025818,
      "ms_per_step": 206.44351798969194,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1897.9,
      "mem_peak_rss_mb": 1897.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 63,
      "train_kl": 0.04766131721991153,
      "val_kl": 0.06267050184151918,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.36810326576233,
      "ms_per_step": 207.62562883130119,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1915.4,
      "mem_peak_rss_mb": 1915.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 64,
      "train_kl": 0.04756824431053206,
      "val_kl": 0.06177872091621791,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.85178995132446,
      "ms_per_step": 208.95809903946133,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1933.0,
      "mem_peak_rss_mb": 1933.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 65,
      "train_kl": 0.04768927266036183,
      "val_kl": 0.061248896417300865,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.28865385055542,
      "ms_per_step": 210.16158085552456,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1951.5,
      "mem_peak_rss_mb": 1951.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 66,
      "train_kl": 0.04747979957661681,
      "val_kl": 0.06032501145792152,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.67983388900757,
      "ms_per_step": 211.23921181544785,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1966.6,
      "mem_peak_rss_mb": 1966.6,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 67,
      "train_kl": 0.04731428490813114,
      "val_kl": 0.060921544538884,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 77.47929286956787,
      "ms_per_step": 213.44157815307955,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1982.4,
      "mem_peak_rss_mb": 1982.4,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 68,
      "train_kl": 0.047211300653531206,
      "val_kl": 0.06389953232964,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.1248791217804,
      "ms_per_step": 215.220052677081,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 1999.8,
      "mem_peak_rss_mb": 1999.8,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 69,
      "train_kl": 0.0465273160600301,
      "val_kl": 0.06079687351906768,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 78.84145522117615,
      "ms_per_step": 217.1940915183916,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 2017.0,
      "mem_peak_rss_mb": 2017.0,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 70,
      "train_kl": 0.04656762411155976,
      "val_kl": 0.061774802568095685,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.49505805969238,
      "ms_per_step": 218.99465030218286,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 2034.5,
      "mem_peak_rss_mb": 2034.5,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 71,
      "train_kl": 0.046650616559854224,
      "val_kl": 0.060303103455604024,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.70757484436035,
      "ms_per_step": 219.58009598997342,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 2051.9,
      "mem_peak_rss_mb": 2051.9,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    },
    {
      "epoch": 72,
      "train_kl": 0.04629372787910716,
      "val_kl": 0.06092160259488846,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 79.95095682144165,
      "ms_per_step": 220.2505697560376,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.05867328744640523,
      "best_epoch": 52,
      "mem_rss_mb": 2069.3,
      "mem_peak_rss_mb": 2069.3,
      "mem_mps_allocated_mb": 15.1,
      "mem_mps_driver_mb": 2279.4
    }
  ],
  "duration_seconds": 5628.710644245148,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 2069 MB; peak mps_driver_allocated 2279 MB"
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
  "run_id": "mh_patchtst_10f_teacher_s44",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_teacher_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [teacher_history] 10f (HiC) seed 44: best val(chr6) KL 0.05867 at epoch 52 (72/100 epochs run, cap_binding=False); test(chr9) KL 0.06346, Sp 0.9033. reload_delta=0.00e+00

