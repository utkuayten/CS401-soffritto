# Run mh_autoformer_9f_teacher_s42

- **created_at:** 2026-12-23T20:51:30+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 7f4796f94dadd07d5bf7e4fe30dfb9e3a38c1bf1 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --seed 42 --device mps --run_id mh_autoformer_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.22456 | 0.19788 | nan | 22.7 | 62.6 |
| 2 | 0.15993 | 0.21180 | nan | 22.1 | 60.8 |
| 3 | 0.13849 | 0.15666 | nan | 22.1 | 60.8 |
| 4 | 0.12691 | 0.17477 | nan | 22.1 | 61.0 |
| 5 | 0.12168 | 0.17045 | nan | 22.1 | 60.9 |
| 6 | 0.12563 | 0.18200 | nan | 22.1 | 60.9 |
| 7 | 0.12879 | 0.18463 | nan | 22.7 | 62.6 |
| 8 | 0.13098 | 0.19413 | nan | 22.5 | 62.1 |
| 9 | 0.13185 | 0.19239 | nan | 22.1 | 60.9 |
| 10 | 0.13646 | 0.20854 | nan | 22.2 | 61.1 |
| 11 | 0.13395 | 0.19334 | nan | 22.2 | 61.0 |
| 12 | 0.12792 | 0.23800 | nan | 22.1 | 60.9 |
| 13 | 31.54306 | 14.02222 | nan | 22.1 | 61.0 |
| 14 | 10.92396 | 9.71405 | nan | 22.2 | 61.1 |
| 15 | 8.84088 | 12.53900 | nan | 22.1 | 61.0 |
| 16 | 9.34492 | 7.88116 | nan | 22.1 | 61.0 |
| 17 | 10.24976 | 11.64040 | nan | 22.2 | 61.1 |
| 18 | 13.58024 | 16.23647 | nan | 22.2 | 61.0 |
| 19 | 13.80017 | 6.86968 | nan | 22.1 | 60.9 |
| 20 | 12.32242 | 5.38084 | nan | 22.1 | 61.0 |
| 21 | 10.01240 | 10.57059 | nan | 22.2 | 61.1 |
| 22 | 7.69956 | 6.79584 | nan | 22.2 | 61.1 |
| 23 | 5.16173 | 4.10587 | nan | 22.2 | 61.0 |
| 24 | 6.29683 | 7.09355 | nan | 22.2 | 61.1 |
| 25 | 10.48569 | 22.69923 | nan | 22.2 | 61.1 |
| 26 | 23.60929 | 34.23238 | nan | 22.1 | 60.9 |
| 27 | 21.71019 | 14.40832 | nan | 22.1 | 60.9 |
| 28 | 23.11086 | 18.20035 | nan | 22.2 | 61.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.15666150902693365,
    "best_epoch": 3,
    "epochs_run": 28,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.15666142267863706,
      "MAE": 0.022031360967222677,
      "MSE": 0.0010142182485674705,
      "RMSE": 0.031846793379671216,
      "SpearmanR": 0.8302561753758213,
      "Wasserstein": 1.0584302690630392,
      "KSstat": 0.3368391238670695,
      "KL_batchmean_rows": 0.15666150902693365
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.1676153245983476,
      "MAE": 0.022752143362405605,
      "MSE": 0.001060418340726442,
      "RMSE": 0.03256406517507361,
      "SpearmanR": 0.7989525923463597,
      "Wasserstein": 1.1248089826347023,
      "KSstat": 0.3353188305709024,
      "KL_batchmean_rows": 0.1676154101531589
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.2245628855116768,
      "val_kl": 0.1978763093400938,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.73309302330017,
      "ms_per_step": 62.62560061515199,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1978763093400938,
      "best_epoch": 1,
      "mem_rss_mb": 746.6,
      "mem_peak_rss_mb": 746.6,
      "mem_mps_allocated_mb": 33.6,
      "mem_mps_driver_mb": 1220.9
    },
    {
      "epoch": 2,
      "train_kl": 0.1599315340032919,
      "val_kl": 0.2117959676552395,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.064974069595337,
      "ms_per_step": 60.78505253332049,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1978763093400938,
      "best_epoch": 1,
      "mem_rss_mb": 845.5,
      "mem_peak_rss_mb": 845.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 3,
      "train_kl": 0.13849390131875502,
      "val_kl": 0.15666150902693365,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.08511185646057,
      "ms_per_step": 60.84052853019441,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 882.5,
      "mem_peak_rss_mb": 882.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 4,
      "train_kl": 0.12691298552042196,
      "val_kl": 0.17477307564542371,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.147671222686768,
      "ms_per_step": 61.01286838205721,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 913.8,
      "mem_peak_rss_mb": 913.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 5,
      "train_kl": 0.12167787395889766,
      "val_kl": 0.17045377575738913,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.0904860496521,
      "ms_per_step": 60.85533347011598,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 945.2,
      "mem_peak_rss_mb": 945.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 6,
      "train_kl": 0.12562826472865649,
      "val_kl": 0.18199892303374599,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.09477686882019,
      "ms_per_step": 60.86715390859557,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 970.9,
      "mem_peak_rss_mb": 970.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 7,
      "train_kl": 0.128785339166146,
      "val_kl": 0.18462944290068933,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.722734212875366,
      "ms_per_step": 62.59706394731506,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 998.2,
      "mem_peak_rss_mb": 998.2,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 8,
      "train_kl": 0.13097886082308352,
      "val_kl": 0.19413353294764402,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.53980016708374,
      "ms_per_step": 62.09311340794419,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1024.1,
      "mem_peak_rss_mb": 1024.1,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 9,
      "train_kl": 0.1318494946216092,
      "val_kl": 0.19239378955068906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.123578786849976,
      "ms_per_step": 60.94649803539938,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1049.6,
      "mem_peak_rss_mb": 1049.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 10,
      "train_kl": 0.13646440643088548,
      "val_kl": 0.20854442515762192,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.16662311553955,
      "ms_per_step": 61.065077453277,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1075.8,
      "mem_peak_rss_mb": 1075.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 11,
      "train_kl": 0.13394511564950312,
      "val_kl": 0.19334025541461125,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.159626960754395,
      "ms_per_step": 61.045804299598885,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1103.6,
      "mem_peak_rss_mb": 1103.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 12,
      "train_kl": 0.12791519302146165,
      "val_kl": 0.2379988160378263,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.11790704727173,
      "ms_per_step": 60.93087340846206,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1129.0,
      "mem_peak_rss_mb": 1129.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 13,
      "train_kl": 31.54305600432407,
      "val_kl": 14.022222144366031,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.132144927978516,
      "ms_per_step": 60.97009622032649,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1154.8,
      "mem_peak_rss_mb": 1154.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 14,
      "train_kl": 10.923956630643735,
      "val_kl": 9.714047637662858,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.177469968795776,
      "ms_per_step": 61.0949585917239,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1182.9,
      "mem_peak_rss_mb": 1182.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 15,
      "train_kl": 8.840876925418527,
      "val_kl": 12.538999141451095,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.149616718292236,
      "ms_per_step": 61.018227874083294,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1209.5,
      "mem_peak_rss_mb": 1209.5,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 16,
      "train_kl": 9.34491967892187,
      "val_kl": 7.881163979152898,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.148383855819702,
      "ms_per_step": 61.01483155873196,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1236.6,
      "mem_peak_rss_mb": 1236.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 17,
      "train_kl": 10.249758792646004,
      "val_kl": 11.640395574195148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.16739797592163,
      "ms_per_step": 61.06721205488053,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1262.6,
      "mem_peak_rss_mb": 1262.6,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 18,
      "train_kl": 13.58024030480503,
      "val_kl": 16.236469243444343,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.160757064819336,
      "ms_per_step": 61.04891753393756,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1287.8,
      "mem_peak_rss_mb": 1287.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 19,
      "train_kl": 13.80017361496434,
      "val_kl": 6.869680260603522,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.11305809020996,
      "ms_per_step": 60.91751540002744,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1315.7,
      "mem_peak_rss_mb": 1315.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 20,
      "train_kl": 12.322421967162246,
      "val_kl": 5.380837413407525,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.133222818374634,
      "ms_per_step": 60.973065615357115,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1344.4,
      "mem_peak_rss_mb": 1344.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 21,
      "train_kl": 10.012397289932924,
      "val_kl": 10.57059252413378,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.18584108352661,
      "ms_per_step": 61.118019513847415,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1369.8,
      "mem_peak_rss_mb": 1369.8,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 22,
      "train_kl": 7.69955667254025,
      "val_kl": 6.7958385087212045,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.169478178024292,
      "ms_per_step": 61.07294263918538,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1395.4,
      "mem_peak_rss_mb": 1395.4,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 23,
      "train_kl": 5.161726957510326,
      "val_kl": 4.105870420334923,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.153988122940063,
      "ms_per_step": 61.03027031112965,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1421.7,
      "mem_peak_rss_mb": 1421.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 24,
      "train_kl": 6.296831375968029,
      "val_kl": 7.0935494414269025,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.183930158615112,
      "ms_per_step": 61.11275525789287,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1449.7,
      "mem_peak_rss_mb": 1449.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 25,
      "train_kl": 10.485689261728082,
      "val_kl": 22.69923431304286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.17942500114441,
      "ms_per_step": 61.10034435576972,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1475.9,
      "mem_peak_rss_mb": 1475.9,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 26,
      "train_kl": 23.609294870339806,
      "val_kl": 34.23237658728286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.115950107574463,
      "ms_per_step": 60.92548239001229,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1502.0,
      "mem_peak_rss_mb": 1502.0,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 27,
      "train_kl": 21.71018947779968,
      "val_kl": 14.408318040738292,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.11320686340332,
      "ms_per_step": 60.917925243535315,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1527.7,
      "mem_peak_rss_mb": 1527.7,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    },
    {
      "epoch": 28,
      "train_kl": 23.110864704962275,
      "val_kl": 18.20035035286065,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.161618947982788,
      "ms_per_step": 61.051291867721176,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15666150902693365,
      "best_epoch": 3,
      "mem_rss_mb": 1554.3,
      "mem_peak_rss_mb": 1554.3,
      "mem_mps_allocated_mb": 33.1,
      "mem_mps_driver_mb": 1221.5
    }
  ],
  "duration_seconds": 650.0678510665894,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1554 MB; peak mps_driver_allocated 1222 MB"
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

autoformer [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.15666 at epoch 3 (28/150 epochs run, cap_binding=False); test(chr9) KL 0.16762, Sp 0.7990. reload_delta=0.00e+00

