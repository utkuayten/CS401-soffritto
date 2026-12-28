# Run mh_itransformer_9f_plain_s42

- **created_at:** 2026-12-23T11:17:44+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_itransformer_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.30339 | 0.14654 | nan | 18.8 | 51.9 |
| 2 | 0.15650 | 0.11679 | nan | 18.6 | 51.2 |
| 3 | 0.13452 | 0.09897 | nan | 18.5 | 51.0 |
| 4 | 0.11780 | 0.09281 | nan | 18.6 | 51.3 |
| 5 | 0.10520 | 0.08573 | nan | 18.7 | 51.4 |
| 6 | 0.09265 | 0.07823 | nan | 18.5 | 51.1 |
| 7 | 0.08615 | 0.08020 | nan | 18.6 | 51.3 |
| 8 | 0.08453 | 0.07436 | nan | 18.7 | 51.5 |
| 9 | 0.08234 | 0.07352 | nan | 18.6 | 51.3 |
| 10 | 0.08032 | 0.07811 | nan | 18.7 | 51.4 |
| 11 | 0.07921 | 0.07141 | nan | 18.6 | 51.3 |
| 12 | 0.07886 | 0.07431 | nan | 18.6 | 51.2 |
| 13 | 0.07856 | 0.06824 | nan | 18.5 | 51.1 |
| 14 | 0.07710 | 0.07063 | nan | 18.6 | 51.3 |
| 15 | 0.07512 | 0.07237 | nan | 18.6 | 51.2 |
| 16 | 0.07599 | 0.06921 | nan | 18.5 | 50.9 |
| 17 | 0.07471 | 0.07134 | nan | 18.5 | 51.0 |
| 18 | 0.07545 | 0.07046 | nan | 18.5 | 50.9 |
| 19 | 0.07395 | 0.07063 | nan | 18.5 | 51.0 |
| 20 | 0.07303 | 0.07164 | nan | 18.5 | 50.9 |
| 21 | 0.07277 | 0.07141 | nan | 18.4 | 50.7 |
| 22 | 0.07457 | 0.07797 | nan | 18.6 | 51.1 |
| 23 | 0.07315 | 0.07261 | nan | 18.5 | 51.1 |
| 24 | 0.07164 | 0.06969 | nan | 18.6 | 51.2 |
| 25 | 0.06934 | 0.06924 | nan | 18.6 | 51.1 |
| 26 | 0.06965 | 0.06625 | nan | 18.6 | 51.3 |
| 27 | 0.07026 | 0.07213 | nan | 18.7 | 51.6 |
| 28 | 0.06850 | 0.06983 | nan | 18.8 | 51.7 |
| 29 | 0.06760 | 0.06847 | nan | 18.8 | 51.7 |
| 30 | 0.07137 | 0.06825 | nan | 18.9 | 52.0 |
| 31 | 0.06838 | 0.06909 | nan | 18.8 | 51.9 |
| 32 | 0.07029 | 0.07081 | nan | 18.9 | 52.0 |
| 33 | 0.06874 | 0.07181 | nan | 18.9 | 52.0 |
| 34 | 0.06996 | 0.07214 | nan | 18.8 | 51.8 |
| 35 | 0.06953 | 0.07076 | nan | 18.8 | 51.9 |
| 36 | 0.06820 | 0.07061 | nan | 18.8 | 51.9 |
| 37 | 0.06808 | 0.06758 | nan | 18.9 | 52.0 |
| 38 | 0.06647 | 0.06847 | nan | 18.8 | 51.9 |
| 39 | 0.06557 | 0.06983 | nan | 18.8 | 51.8 |
| 40 | 0.06795 | 0.07247 | nan | 19.0 | 52.3 |
| 41 | 0.06747 | 0.06977 | nan | 18.9 | 52.1 |
| 42 | 0.06634 | 0.07095 | nan | 19.0 | 52.3 |
| 43 | 0.06578 | 0.07223 | nan | 19.0 | 52.5 |
| 44 | 0.06757 | 0.06970 | nan | 19.1 | 52.5 |
| 45 | 0.06595 | 0.06931 | nan | 19.1 | 52.5 |
| 46 | 0.06657 | 0.06872 | nan | 19.1 | 52.6 |
| 47 | 0.06601 | 0.06961 | nan | 19.2 | 52.8 |
| 48 | 0.06413 | 0.07104 | nan | 19.1 | 52.6 |
| 49 | 0.06452 | 0.07617 | nan | 19.1 | 52.7 |
| 50 | 0.06661 | 0.06993 | nan | 19.1 | 52.6 |
| 51 | 0.06528 | 0.07578 | nan | 19.2 | 52.8 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.06625205080314706,
    "best_epoch": 26,
    "epochs_run": 51,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06625196378912485,
      "MAE": 0.013650845199175777,
      "MSE": 0.00044238093034708505,
      "RMSE": 0.021032853594961504,
      "SpearmanR": 0.9111735977382712,
      "Wasserstein": 0.5726642572746223,
      "KSstat": 0.29964123867069486,
      "KL_batchmean_rows": 0.06625205080314706
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08205323363195612,
      "MAE": 0.014616519501660454,
      "MSE": 0.0005375575828738885,
      "RMSE": 0.02318528806967661,
      "SpearmanR": 0.8835346376791684,
      "Wasserstein": 0.6290147970406454,
      "KSstat": 0.2947456261510129,
      "KL_batchmean_rows": 0.08205331842763208
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.30339490993784807,
      "val_kl": 0.14653916488601362,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.826964855194092,
      "ms_per_step": 51.864916956457556,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.14653916488601362,
      "best_epoch": 1,
      "mem_rss_mb": 593.3,
      "mem_peak_rss_mb": 593.3,
      "mem_mps_allocated_mb": 95.4,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.15649734031070361,
      "val_kl": 0.11679351207352837,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.59219002723694,
      "ms_per_step": 51.21815434500534,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.11679351207352837,
      "best_epoch": 2,
      "mem_rss_mb": 624.3,
      "mem_peak_rss_mb": 624.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 3,
      "train_kl": 0.13451986967203702,
      "val_kl": 0.09897402996743193,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.50902509689331,
      "ms_per_step": 50.98904985370058,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09897402996743193,
      "best_epoch": 3,
      "mem_rss_mb": 641.0,
      "mem_peak_rss_mb": 641.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 4,
      "train_kl": 0.11779796878086306,
      "val_kl": 0.0928079119621807,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.60503602027893,
      "ms_per_step": 51.25354275558934,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0928079119621807,
      "best_epoch": 4,
      "mem_rss_mb": 660.5,
      "mem_peak_rss_mb": 660.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 5,
      "train_kl": 0.1051990440931202,
      "val_kl": 0.08573422619223235,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.657423973083496,
      "ms_per_step": 51.39786218480302,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08573422619223235,
      "best_epoch": 5,
      "mem_rss_mb": 683.0,
      "mem_peak_rss_mb": 683.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 6,
      "train_kl": 0.09265338282611416,
      "val_kl": 0.0782287601978037,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.547625303268433,
      "ms_per_step": 51.09538651038136,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0782287601978037,
      "best_epoch": 6,
      "mem_rss_mb": 704.7,
      "mem_peak_rss_mb": 704.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 7,
      "train_kl": 0.08615342329561546,
      "val_kl": 0.08019869536431534,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.63727903366089,
      "ms_per_step": 51.3423664839143,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0782287601978037,
      "best_epoch": 6,
      "mem_rss_mb": 728.1,
      "mem_peak_rss_mb": 728.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 8,
      "train_kl": 0.08453091989289302,
      "val_kl": 0.07435739969558947,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.694215059280396,
      "ms_per_step": 51.49921503933993,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07435739969558947,
      "best_epoch": 8,
      "mem_rss_mb": 739.5,
      "mem_peak_rss_mb": 739.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 9,
      "train_kl": 0.08233652248486015,
      "val_kl": 0.07352353799018975,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.607593059539795,
      "ms_per_step": 51.26058694088098,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07352353799018975,
      "best_epoch": 9,
      "mem_rss_mb": 764.1,
      "mem_peak_rss_mb": 764.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 10,
      "train_kl": 0.08031666226500322,
      "val_kl": 0.07811077339771651,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.6635000705719,
      "ms_per_step": 51.414600745377136,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07352353799018975,
      "best_epoch": 9,
      "mem_rss_mb": 770.2,
      "mem_peak_rss_mb": 770.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 11,
      "train_kl": 0.07920900118580863,
      "val_kl": 0.07140992602552892,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.612694025039673,
      "ms_per_step": 51.27463918743712,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07140992602552892,
      "best_epoch": 11,
      "mem_rss_mb": 776.5,
      "mem_peak_rss_mb": 776.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 12,
      "train_kl": 0.07886131684560092,
      "val_kl": 0.07431237503120906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.59261393547058,
      "ms_per_step": 51.21932213628259,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07140992602552892,
      "best_epoch": 11,
      "mem_rss_mb": 788.3,
      "mem_peak_rss_mb": 788.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 13,
      "train_kl": 0.07855901234980786,
      "val_kl": 0.06824255234525282,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.544147968292236,
      "ms_per_step": 51.08580707518522,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 799.0,
      "mem_peak_rss_mb": 799.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 14,
      "train_kl": 0.0770989162308618,
      "val_kl": 0.07063382442624187,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.624435901641846,
      "ms_per_step": 51.306985954936216,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 820.5,
      "mem_peak_rss_mb": 820.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 15,
      "train_kl": 0.07512338142380241,
      "val_kl": 0.07236847171610576,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.575332164764404,
      "ms_per_step": 51.17171395251902,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 832.1,
      "mem_peak_rss_mb": 832.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 16,
      "train_kl": 0.07599033601068925,
      "val_kl": 0.06921490974656765,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.480925798416138,
      "ms_per_step": 50.911641317950796,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 846.7,
      "mem_peak_rss_mb": 846.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 17,
      "train_kl": 0.07471286285843075,
      "val_kl": 0.07134218115100688,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.523006916046143,
      "ms_per_step": 51.0275672618351,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 852.8,
      "mem_peak_rss_mb": 852.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 18,
      "train_kl": 0.07544549547402656,
      "val_kl": 0.07046091534940138,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.478276014328003,
      "ms_per_step": 50.90434163726722,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 858.8,
      "mem_peak_rss_mb": 858.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 19,
      "train_kl": 0.07395021218201017,
      "val_kl": 0.07062898705012849,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.516155242919922,
      "ms_per_step": 51.008692129255984,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 864.8,
      "mem_peak_rss_mb": 864.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 20,
      "train_kl": 0.07303136985328243,
      "val_kl": 0.07164414930199568,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.461439847946167,
      "ms_per_step": 50.857961013625804,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 870.8,
      "mem_peak_rss_mb": 870.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 21,
      "train_kl": 0.0727659013563608,
      "val_kl": 0.07140606105147532,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.409603118896484,
      "ms_per_step": 50.71516010715285,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 878.9,
      "mem_peak_rss_mb": 878.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 22,
      "train_kl": 0.07457209082920689,
      "val_kl": 0.07796598993399352,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.554619789123535,
      "ms_per_step": 51.11465506645602,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 884.9,
      "mem_peak_rss_mb": 884.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 23,
      "train_kl": 0.07315063286706107,
      "val_kl": 0.07261427233946648,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.548490047454834,
      "ms_per_step": 51.09776872577089,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 890.8,
      "mem_peak_rss_mb": 890.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 24,
      "train_kl": 0.07164338634403283,
      "val_kl": 0.06968933232241167,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.577491998672485,
      "ms_per_step": 51.17766390818866,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 897.0,
      "mem_peak_rss_mb": 897.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 25,
      "train_kl": 0.06934493750374836,
      "val_kl": 0.06924059643125967,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.56476593017578,
      "ms_per_step": 51.14260586825284,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06824255234525282,
      "best_epoch": 13,
      "mem_rss_mb": 903.0,
      "mem_peak_rss_mb": 903.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 26,
      "train_kl": 0.06964572651450299,
      "val_kl": 0.06625205080314706,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.63298726081848,
      "ms_per_step": 51.33054341823273,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 908.6,
      "mem_peak_rss_mb": 908.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 27,
      "train_kl": 0.07025629672999224,
      "val_kl": 0.07212925375048128,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.730257749557495,
      "ms_per_step": 51.59850619712809,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 914.8,
      "mem_peak_rss_mb": 914.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 28,
      "train_kl": 0.0684954280100414,
      "val_kl": 0.06982936066803255,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.76282000541687,
      "ms_per_step": 51.68820938131369,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 920.7,
      "mem_peak_rss_mb": 920.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 29,
      "train_kl": 0.06760377634942696,
      "val_kl": 0.06847345015073471,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.78083825111389,
      "ms_per_step": 51.73784642180136,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 926.7,
      "mem_peak_rss_mb": 926.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 30,
      "train_kl": 0.07137343416775553,
      "val_kl": 0.068245810252302,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.88555598258972,
      "ms_per_step": 52.026325020908324,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 932.8,
      "mem_peak_rss_mb": 932.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 31,
      "train_kl": 0.0683751098257451,
      "val_kl": 0.06909129353088195,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.832509756088257,
      "ms_per_step": 51.880192165532385,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 938.9,
      "mem_peak_rss_mb": 938.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 32,
      "train_kl": 0.07028806102834129,
      "val_kl": 0.07080510735871928,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.871942043304443,
      "ms_per_step": 51.988821055935105,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 944.9,
      "mem_peak_rss_mb": 944.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 33,
      "train_kl": 0.06873521324729459,
      "val_kl": 0.07181397276702604,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.893882989883423,
      "ms_per_step": 52.04926443494056,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 950.9,
      "mem_peak_rss_mb": 950.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 34,
      "train_kl": 0.06995988441195042,
      "val_kl": 0.0721421172611663,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.818251132965088,
      "ms_per_step": 51.84091221202504,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 956.9,
      "mem_peak_rss_mb": 956.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 35,
      "train_kl": 0.06952821065161183,
      "val_kl": 0.070760109777537,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.84921884536743,
      "ms_per_step": 51.92622271451083,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 962.7,
      "mem_peak_rss_mb": 962.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 36,
      "train_kl": 0.06819634407389262,
      "val_kl": 0.07061001671044848,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.84615921974182,
      "ms_per_step": 51.91779399377912,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 968.7,
      "mem_peak_rss_mb": 968.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 37,
      "train_kl": 0.06808314406756856,
      "val_kl": 0.06758256289894127,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.86998176574707,
      "ms_per_step": 51.98342084227843,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 974.8,
      "mem_peak_rss_mb": 974.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 38,
      "train_kl": 0.06647170767105973,
      "val_kl": 0.06846800988534427,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.839295864105225,
      "ms_per_step": 51.898886677975824,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 980.9,
      "mem_peak_rss_mb": 980.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 39,
      "train_kl": 0.06556578503906234,
      "val_kl": 0.06983184108561259,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.809798002243042,
      "ms_per_step": 51.8176253505318,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 986.8,
      "mem_peak_rss_mb": 986.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 40,
      "train_kl": 0.06795204083945797,
      "val_kl": 0.07247267749014218,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.96987223625183,
      "ms_per_step": 52.25860120179568,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 992.8,
      "mem_peak_rss_mb": 992.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 41,
      "train_kl": 0.06747333627430203,
      "val_kl": 0.06976819096014938,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.91264009475708,
      "ms_per_step": 52.100936900157244,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 998.8,
      "mem_peak_rss_mb": 998.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 42,
      "train_kl": 0.06633962433241287,
      "val_kl": 0.07094914661073252,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.988614320755005,
      "ms_per_step": 52.31023228858128,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1004.9,
      "mem_peak_rss_mb": 1004.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 43,
      "train_kl": 0.06578211960467426,
      "val_kl": 0.07222501432067317,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.04384684562683,
      "ms_per_step": 52.46238800448163,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1010.9,
      "mem_peak_rss_mb": 1010.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 44,
      "train_kl": 0.06757312963816746,
      "val_kl": 0.06969919593672738,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.06801724433899,
      "ms_per_step": 52.528973124900794,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1016.8,
      "mem_peak_rss_mb": 1016.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 45,
      "train_kl": 0.06595443392341788,
      "val_kl": 0.06931440462878824,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.053313970565796,
      "ms_per_step": 52.48846823847327,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1022.4,
      "mem_peak_rss_mb": 1022.4,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 46,
      "train_kl": 0.06656668535318257,
      "val_kl": 0.06872171217581297,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.08184289932251,
      "ms_per_step": 52.567060328712145,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1028.6,
      "mem_peak_rss_mb": 1028.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 47,
      "train_kl": 0.06601230855569366,
      "val_kl": 0.06960699695114643,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.17600679397583,
      "ms_per_step": 52.8264649971786,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1034.7,
      "mem_peak_rss_mb": 1034.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 48,
      "train_kl": 0.06413077465553586,
      "val_kl": 0.07104220433537693,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.09413194656372,
      "ms_per_step": 52.600914453343584,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1040.6,
      "mem_peak_rss_mb": 1040.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 49,
      "train_kl": 0.06451845264508704,
      "val_kl": 0.07616523327784236,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.122740030288696,
      "ms_per_step": 52.67972460134627,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1046.8,
      "mem_peak_rss_mb": 1046.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 50,
      "train_kl": 0.06660893138693055,
      "val_kl": 0.06993206001120392,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.084224939346313,
      "ms_per_step": 52.57362242244164,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1052.9,
      "mem_peak_rss_mb": 1052.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 51,
      "train_kl": 0.06527703547896432,
      "val_kl": 0.07577769230499729,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.154628038406372,
      "ms_per_step": 52.76757035373656,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06625205080314706,
      "best_epoch": 26,
      "mem_rss_mb": 1058.8,
      "mem_peak_rss_mb": 1058.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    }
  ],
  "duration_seconds": 979.9126648902893,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1059 MB; peak mps_driver_allocated 1138 MB"
  },
  "model": {
    "name": "itransformer[plain](enc_in=9)",
    "params_total": 2639521,
    "params_trainable": 2639521,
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
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_itransformer_9f_plain_s42",
  "arch": "itransformer",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 9f (no HiC) seed 42: best val(chr6) KL 0.06625 at epoch 26 (51/150 epochs run, cap_binding=False); test(chr9) KL 0.08205, Sp 0.8835. reload_delta=0.00e+00

