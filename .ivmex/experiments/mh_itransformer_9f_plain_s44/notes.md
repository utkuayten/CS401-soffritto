# Run mh_itransformer_9f_plain_s44

- **created_at:** 2026-12-24T01:08:23+03:00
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
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_itransformer_9f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.35600 | 0.14592 | nan | 22.2 | 61.1 |
| 2 | 0.13233 | 0.11060 | nan | 21.9 | 60.3 |
| 3 | 0.10087 | 0.07769 | nan | 21.9 | 60.3 |
| 4 | 0.09187 | 0.08067 | nan | 21.6 | 59.5 |
| 5 | 0.08721 | 0.07714 | nan | 19.3 | 53.1 |
| 6 | 0.08351 | 0.07363 | nan | 19.2 | 52.9 |
| 7 | 0.08335 | 0.07848 | nan | 19.2 | 52.8 |
| 8 | 0.07966 | 0.07321 | nan | 19.2 | 53.0 |
| 9 | 0.07836 | 0.07201 | nan | 19.3 | 53.1 |
| 10 | 0.07869 | 0.07241 | nan | 19.2 | 53.0 |
| 11 | 0.07915 | 0.07128 | nan | 19.3 | 53.2 |
| 12 | 0.07651 | 0.08686 | nan | 19.3 | 53.1 |
| 13 | 0.07635 | 0.07461 | nan | 19.4 | 53.3 |
| 14 | 0.07648 | 0.06978 | nan | 19.3 | 53.3 |
| 15 | 0.07649 | 0.07505 | nan | 19.3 | 53.1 |
| 16 | 0.07438 | 0.07197 | nan | 19.3 | 53.1 |
| 17 | 0.07299 | 0.06957 | nan | 19.3 | 53.2 |
| 18 | 0.07360 | 0.07848 | nan | 19.4 | 53.4 |
| 19 | 0.07119 | 0.07129 | nan | 19.3 | 53.1 |
| 20 | 0.07151 | 0.07265 | nan | 19.4 | 53.5 |
| 21 | 0.07209 | 0.07606 | nan | 19.5 | 53.6 |
| 22 | 0.07317 | 0.06856 | nan | 19.5 | 53.7 |
| 23 | 0.07031 | 0.07320 | nan | 19.5 | 53.7 |
| 24 | 0.07025 | 0.06798 | nan | 19.5 | 53.8 |
| 25 | 0.06926 | 0.07170 | nan | 19.7 | 54.2 |
| 26 | 0.07134 | 0.07211 | nan | 19.6 | 54.1 |
| 27 | 0.06958 | 0.06851 | nan | 19.7 | 54.2 |
| 28 | 0.06929 | 0.07489 | nan | 19.7 | 54.1 |
| 29 | 0.07110 | 0.07177 | nan | 19.6 | 54.1 |
| 30 | 0.06943 | 0.07107 | nan | 19.7 | 54.2 |
| 31 | 0.06906 | 0.07259 | nan | 19.7 | 54.2 |
| 32 | 0.06781 | 0.07319 | nan | 19.7 | 54.1 |
| 33 | 0.06803 | 0.07138 | nan | 19.7 | 54.3 |
| 34 | 0.06755 | 0.07104 | nan | 19.7 | 54.2 |
| 35 | 0.06565 | 0.07030 | nan | 19.6 | 54.0 |
| 36 | 0.06699 | 0.06961 | nan | 19.8 | 54.4 |
| 37 | 0.06583 | 0.06969 | nan | 19.9 | 54.8 |
| 38 | 0.06741 | 0.07060 | nan | 19.9 | 54.9 |
| 39 | 0.06796 | 0.06875 | nan | 20.0 | 55.1 |
| 40 | 0.06799 | 0.07174 | nan | 20.1 | 55.5 |
| 41 | 0.06475 | 0.07159 | nan | 20.1 | 55.4 |
| 42 | 0.06662 | 0.07047 | nan | 20.2 | 55.8 |
| 43 | 0.06600 | 0.07140 | nan | 20.2 | 55.6 |
| 44 | 0.06601 | 0.06772 | nan | 20.1 | 55.4 |
| 45 | 0.06338 | 0.07123 | nan | 20.1 | 55.4 |
| 46 | 0.06446 | 0.07085 | nan | 20.2 | 55.6 |
| 47 | 0.06439 | 0.06896 | nan | 20.1 | 55.4 |
| 48 | 0.06402 | 0.06964 | nan | 20.1 | 55.4 |
| 49 | 0.06321 | 0.07205 | nan | 20.1 | 55.4 |
| 50 | 0.06289 | 0.06962 | nan | 20.2 | 55.7 |
| 51 | 0.06372 | 0.07271 | nan | 20.2 | 55.6 |
| 52 | 0.06704 | 0.07160 | nan | 20.3 | 56.1 |
| 53 | 0.06697 | 0.07009 | nan | 20.6 | 56.7 |
| 54 | 0.06262 | 0.07214 | nan | 20.6 | 56.7 |
| 55 | 0.06170 | 0.07121 | nan | 19.2 | 53.0 |
| 56 | 0.06173 | 0.07643 | nan | 19.2 | 52.9 |
| 57 | 0.06382 | 0.07159 | nan | 19.2 | 52.9 |
| 58 | 0.06046 | 0.06884 | nan | 19.3 | 53.1 |
| 59 | 0.06121 | 0.07111 | nan | 19.2 | 53.0 |
| 60 | 0.06050 | 0.07005 | nan | 19.2 | 52.8 |
| 61 | 0.06265 | 0.07139 | nan | 19.3 | 53.1 |
| 62 | 0.06425 | 0.07314 | nan | 19.3 | 53.3 |
| 63 | 0.06180 | 0.07336 | nan | 19.2 | 52.8 |
| 64 | 0.06074 | 0.07043 | nan | 19.2 | 53.0 |
| 65 | 0.05847 | 0.07124 | nan | 19.4 | 53.4 |
| 66 | 0.05895 | 0.07024 | nan | 19.4 | 53.4 |
| 67 | 0.06276 | 0.06991 | nan | 19.4 | 53.5 |
| 68 | 0.06257 | 0.07930 | nan | 19.4 | 53.5 |
| 69 | 0.06267 | 0.07107 | nan | 19.5 | 53.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.0677162701989949,
    "best_epoch": 44,
    "epochs_run": 69,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06771618541630506,
      "MAE": 0.013942890662168006,
      "MSE": 0.00046428221503335006,
      "RMSE": 0.02154720898476993,
      "SpearmanR": 0.9111247706020319,
      "Wasserstein": 0.5915648319701784,
      "KSstat": 0.3033043806646526,
      "KL_batchmean_rows": 0.0677162701989949
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.07855011192523795,
      "MAE": 0.014497565397483923,
      "MSE": 0.0005284868471690914,
      "RMSE": 0.02298884179703474,
      "SpearmanR": 0.886533283395021,
      "Wasserstein": 0.6276123397731606,
      "KSstat": 0.2983425414364641,
      "KL_batchmean_rows": 0.07855019670384585
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.356000742308036,
      "val_kl": 0.14592375568032626,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 22.18243932723999,
      "ms_per_step": 61.108648284407685,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.14592375568032626,
      "best_epoch": 1,
      "mem_rss_mb": 604.9,
      "mem_peak_rss_mb": 604.9,
      "mem_mps_allocated_mb": 95.4,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.132333032602121,
      "val_kl": 0.11059903925639265,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.892968893051147,
      "ms_per_step": 60.31120907176625,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.11059903925639265,
      "best_epoch": 2,
      "mem_rss_mb": 638.6,
      "mem_peak_rss_mb": 638.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 3,
      "train_kl": 0.10086942521583278,
      "val_kl": 0.07769489720508771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.8776593208313,
      "ms_per_step": 60.26903394168402,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07769489720508771,
      "best_epoch": 3,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 4,
      "train_kl": 0.09186546869842803,
      "val_kl": 0.08066933709689138,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 21.582979202270508,
      "ms_per_step": 59.457242981461455,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07769489720508771,
      "best_epoch": 3,
      "mem_rss_mb": 667.3,
      "mem_peak_rss_mb": 667.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 5,
      "train_kl": 0.08720953673247464,
      "val_kl": 0.07713822987144447,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.26053810119629,
      "ms_per_step": 53.05933361211099,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07713822987144447,
      "best_epoch": 5,
      "mem_rss_mb": 673.2,
      "mem_peak_rss_mb": 673.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 6,
      "train_kl": 0.08350557892406282,
      "val_kl": 0.07363459595740741,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.185268878936768,
      "ms_per_step": 52.851980382745914,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07363459595740741,
      "best_epoch": 6,
      "mem_rss_mb": 683.3,
      "mem_peak_rss_mb": 683.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 7,
      "train_kl": 0.08334704033886763,
      "val_kl": 0.07848385482396245,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.182920932769775,
      "ms_per_step": 52.845512211486984,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07363459595740741,
      "best_epoch": 6,
      "mem_rss_mb": 708.5,
      "mem_peak_rss_mb": 708.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 8,
      "train_kl": 0.07966237700962495,
      "val_kl": 0.07320826752308272,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.244648933410645,
      "ms_per_step": 53.015561800029325,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07320826752308272,
      "best_epoch": 8,
      "mem_rss_mb": 724.4,
      "mem_peak_rss_mb": 724.4,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 9,
      "train_kl": 0.07836107046602514,
      "val_kl": 0.07201309290537301,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.2743980884552,
      "ms_per_step": 53.09751539519339,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07201309290537301,
      "best_epoch": 9,
      "mem_rss_mb": 750.6,
      "mem_peak_rss_mb": 750.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 10,
      "train_kl": 0.0786938648311724,
      "val_kl": 0.07241404395089049,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.226590871810913,
      "ms_per_step": 52.96581507385927,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07201309290537301,
      "best_epoch": 9,
      "mem_rss_mb": 774.6,
      "mem_peak_rss_mb": 774.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 11,
      "train_kl": 0.0791466501092451,
      "val_kl": 0.07128266611128055,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.295195817947388,
      "ms_per_step": 53.15480941583302,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07128266611128055,
      "best_epoch": 11,
      "mem_rss_mb": 780.5,
      "mem_peak_rss_mb": 780.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 12,
      "train_kl": 0.07650935324550331,
      "val_kl": 0.08686323079457817,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.262582063674927,
      "ms_per_step": 53.064964362740845,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07128266611128055,
      "best_epoch": 11,
      "mem_rss_mb": 787.1,
      "mem_peak_rss_mb": 787.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 13,
      "train_kl": 0.07635390540949241,
      "val_kl": 0.07460805310943695,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.35715675354004,
      "ms_per_step": 53.32550069845741,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07128266611128055,
      "best_epoch": 11,
      "mem_rss_mb": 793.1,
      "mem_peak_rss_mb": 793.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 14,
      "train_kl": 0.07647638223018528,
      "val_kl": 0.06978120198782838,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.33200693130493,
      "ms_per_step": 53.25621744161138,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06978120198782838,
      "best_epoch": 14,
      "mem_rss_mb": 799.2,
      "mem_peak_rss_mb": 799.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 15,
      "train_kl": 0.07649310684401142,
      "val_kl": 0.0750543863751737,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.26200819015503,
      "ms_per_step": 53.06338344395325,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06978120198782838,
      "best_epoch": 14,
      "mem_rss_mb": 805.3,
      "mem_peak_rss_mb": 805.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 16,
      "train_kl": 0.07438219560325639,
      "val_kl": 0.07197286211111754,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.269764184951782,
      "ms_per_step": 53.08474982080381,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06978120198782838,
      "best_epoch": 14,
      "mem_rss_mb": 811.3,
      "mem_peak_rss_mb": 811.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 17,
      "train_kl": 0.07298889402146182,
      "val_kl": 0.06956600307337828,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.314959049224854,
      "ms_per_step": 53.209253579131826,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06956600307337828,
      "best_epoch": 17,
      "mem_rss_mb": 820.8,
      "mem_peak_rss_mb": 820.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 18,
      "train_kl": 0.0735971215219537,
      "val_kl": 0.0784750964346249,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.37748384475708,
      "ms_per_step": 53.38149819492308,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06956600307337828,
      "best_epoch": 17,
      "mem_rss_mb": 838.5,
      "mem_peak_rss_mb": 838.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 19,
      "train_kl": 0.07118514770277604,
      "val_kl": 0.0712896838289013,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.267987966537476,
      "ms_per_step": 53.07985665712803,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06956600307337828,
      "best_epoch": 17,
      "mem_rss_mb": 844.5,
      "mem_peak_rss_mb": 844.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 20,
      "train_kl": 0.07150948043532937,
      "val_kl": 0.07264704099234498,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.429054975509644,
      "ms_per_step": 53.5235674256464,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06956600307337828,
      "best_epoch": 17,
      "mem_rss_mb": 850.7,
      "mem_peak_rss_mb": 850.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 21,
      "train_kl": 0.07209447930379675,
      "val_kl": 0.07605583415650889,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.45698094367981,
      "ms_per_step": 53.60049846743749,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06956600307337828,
      "best_epoch": 17,
      "mem_rss_mb": 856.7,
      "mem_peak_rss_mb": 856.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 22,
      "train_kl": 0.0731672491088058,
      "val_kl": 0.0685646774545537,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.49055504798889,
      "ms_per_step": 53.692989112917054,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0685646774545537,
      "best_epoch": 22,
      "mem_rss_mb": 862.8,
      "mem_peak_rss_mb": 862.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 23,
      "train_kl": 0.07031244961108715,
      "val_kl": 0.07319832856561483,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.477610111236572,
      "ms_per_step": 53.6573281301283,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0685646774545537,
      "best_epoch": 22,
      "mem_rss_mb": 868.7,
      "mem_peak_rss_mb": 868.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 24,
      "train_kl": 0.07024733581613575,
      "val_kl": 0.06797715011320085,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.516138076782227,
      "ms_per_step": 53.76346577625958,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 875.0,
      "mem_peak_rss_mb": 875.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 25,
      "train_kl": 0.06926115015239427,
      "val_kl": 0.0716978381407585,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.677375078201294,
      "ms_per_step": 54.207644843529735,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 897.0,
      "mem_peak_rss_mb": 897.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 26,
      "train_kl": 0.07134042930668708,
      "val_kl": 0.07210886298349617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.642833948135376,
      "ms_per_step": 54.11249021524897,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 911.9,
      "mem_peak_rss_mb": 911.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 27,
      "train_kl": 0.06957542459087923,
      "val_kl": 0.0685136213043305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.668204069137573,
      "ms_per_step": 54.182380355750894,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 917.8,
      "mem_peak_rss_mb": 917.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 28,
      "train_kl": 0.06929351393513114,
      "val_kl": 0.07489160382135397,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.655949115753174,
      "ms_per_step": 54.14862015359001,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 923.8,
      "mem_peak_rss_mb": 923.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 29,
      "train_kl": 0.07110124375907186,
      "val_kl": 0.07177185709742981,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.639893054962158,
      "ms_per_step": 54.10438858116297,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 929.8,
      "mem_peak_rss_mb": 929.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 30,
      "train_kl": 0.06942964924022185,
      "val_kl": 0.07106642845534125,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.685665130615234,
      "ms_per_step": 54.23048245348549,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 935.9,
      "mem_peak_rss_mb": 935.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 31,
      "train_kl": 0.06906149303412307,
      "val_kl": 0.07258747380305633,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.662031173706055,
      "ms_per_step": 54.16537513417646,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 942.0,
      "mem_peak_rss_mb": 942.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 32,
      "train_kl": 0.06780931075455073,
      "val_kl": 0.0731902655517947,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.653406858444214,
      "ms_per_step": 54.141616689928966,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 948.0,
      "mem_peak_rss_mb": 948.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 33,
      "train_kl": 0.06802901404989324,
      "val_kl": 0.07137862678020743,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.69682502746582,
      "ms_per_step": 54.26122597098022,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 954.0,
      "mem_peak_rss_mb": 954.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 34,
      "train_kl": 0.06754833457801625,
      "val_kl": 0.07104406875425956,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.677992820739746,
      "ms_per_step": 54.20934661360812,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 960.0,
      "mem_peak_rss_mb": 960.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 35,
      "train_kl": 0.06565152803441053,
      "val_kl": 0.07030070598752117,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.61752486228943,
      "ms_per_step": 54.042768215673355,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 966.0,
      "mem_peak_rss_mb": 966.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 36,
      "train_kl": 0.06698573529515056,
      "val_kl": 0.06960931184428697,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.75398874282837,
      "ms_per_step": 54.41870177087705,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 971.8,
      "mem_peak_rss_mb": 971.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 37,
      "train_kl": 0.06582928349369156,
      "val_kl": 0.06968942596112854,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.88993000984192,
      "ms_per_step": 54.79319561939923,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 977.8,
      "mem_peak_rss_mb": 977.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 38,
      "train_kl": 0.06740891949861175,
      "val_kl": 0.07060293949622762,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.91373085975647,
      "ms_per_step": 54.858762699053635,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 983.8,
      "mem_peak_rss_mb": 983.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 39,
      "train_kl": 0.06796373338656649,
      "val_kl": 0.06874911792328711,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.991827964782715,
      "ms_per_step": 55.07390623907084,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 989.8,
      "mem_peak_rss_mb": 989.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 40,
      "train_kl": 0.06799063385148679,
      "val_kl": 0.07173726839601453,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.145992040634155,
      "ms_per_step": 55.49860066290401,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 996.3,
      "mem_peak_rss_mb": 996.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 41,
      "train_kl": 0.06475046658811491,
      "val_kl": 0.07158815695079791,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.115628957748413,
      "ms_per_step": 55.41495580646946,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 1002.8,
      "mem_peak_rss_mb": 1002.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 42,
      "train_kl": 0.06661903201384321,
      "val_kl": 0.07047327335507488,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.24498200416565,
      "ms_per_step": 55.77130028695771,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 1008.8,
      "mem_peak_rss_mb": 1008.8,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 43,
      "train_kl": 0.06599715370530924,
      "val_kl": 0.07140380594305401,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.18048119544983,
      "ms_per_step": 55.59361210867721,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06797715011320085,
      "best_epoch": 24,
      "mem_rss_mb": 1014.9,
      "mem_peak_rss_mb": 1014.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 44,
      "train_kl": 0.06601317764642153,
      "val_kl": 0.0677162701989949,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.105013132095337,
      "ms_per_step": 55.38571110770065,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1020.9,
      "mem_peak_rss_mb": 1020.9,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 45,
      "train_kl": 0.06338039620397176,
      "val_kl": 0.07123213685891419,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.11590886116028,
      "ms_per_step": 55.4157268902487,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1027.5,
      "mem_peak_rss_mb": 1027.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 46,
      "train_kl": 0.06445778351143701,
      "val_kl": 0.0708456254077462,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.17979884147644,
      "ms_per_step": 55.59173234566512,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1033.6,
      "mem_peak_rss_mb": 1033.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 47,
      "train_kl": 0.06438523822415301,
      "val_kl": 0.06896331850495584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.114245176315308,
      "ms_per_step": 55.411143736405805,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1039.5,
      "mem_peak_rss_mb": 1039.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 48,
      "train_kl": 0.06402255830768054,
      "val_kl": 0.06964052162861896,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.12468194961548,
      "ms_per_step": 55.43989517800407,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1045.4,
      "mem_peak_rss_mb": 1045.4,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 49,
      "train_kl": 0.06321060595926174,
      "val_kl": 0.07205195643030264,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.121580839157104,
      "ms_per_step": 55.43135217398651,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1051.5,
      "mem_peak_rss_mb": 1051.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 50,
      "train_kl": 0.0628872325761916,
      "val_kl": 0.06961998449711641,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.220813035964966,
      "ms_per_step": 55.704719107341504,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1057.6,
      "mem_peak_rss_mb": 1057.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 51,
      "train_kl": 0.06372298825706661,
      "val_kl": 0.07271388102874295,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.17826509475708,
      "ms_per_step": 55.58750714809113,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1063.5,
      "mem_peak_rss_mb": 1063.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 52,
      "train_kl": 0.06703769612657137,
      "val_kl": 0.07159912420543658,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.348657846450806,
      "ms_per_step": 56.05690866790856,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1069.5,
      "mem_peak_rss_mb": 1069.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 53,
      "train_kl": 0.06696993386573043,
      "val_kl": 0.07009245232873093,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.573880910873413,
      "ms_per_step": 56.67735788119398,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1075.7,
      "mem_peak_rss_mb": 1075.7,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 54,
      "train_kl": 0.06262401399041011,
      "val_kl": 0.07214233536734682,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.588807106018066,
      "ms_per_step": 56.718476876082825,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1081.5,
      "mem_peak_rss_mb": 1081.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 55,
      "train_kl": 0.06170417102613068,
      "val_kl": 0.07120568557808406,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.249133110046387,
      "ms_per_step": 53.02791490370905,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1087.1,
      "mem_peak_rss_mb": 1087.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 56,
      "train_kl": 0.061729290473888074,
      "val_kl": 0.07643416194397157,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.20494794845581,
      "ms_per_step": 52.90619269547055,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1093.1,
      "mem_peak_rss_mb": 1093.1,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 57,
      "train_kl": 0.06381614192211923,
      "val_kl": 0.0715934445130501,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.21889090538025,
      "ms_per_step": 52.94460304512465,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1099.5,
      "mem_peak_rss_mb": 1099.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 58,
      "train_kl": 0.06045944185173216,
      "val_kl": 0.06884078748996884,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.276801824569702,
      "ms_per_step": 53.104137257767775,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1105.5,
      "mem_peak_rss_mb": 1105.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 59,
      "train_kl": 0.06120623940648126,
      "val_kl": 0.07110650085610565,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.245925188064575,
      "ms_per_step": 53.019077653070454,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1111.3,
      "mem_peak_rss_mb": 1111.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 60,
      "train_kl": 0.060495394895227816,
      "val_kl": 0.07005452000482565,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.16020393371582,
      "ms_per_step": 52.78293094687554,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1117.3,
      "mem_peak_rss_mb": 1117.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 61,
      "train_kl": 0.06264780347874342,
      "val_kl": 0.07138856631391358,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.29301404953003,
      "ms_per_step": 53.148799034517985,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1123.2,
      "mem_peak_rss_mb": 1123.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 62,
      "train_kl": 0.0642511023634393,
      "val_kl": 0.07313915134556705,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.340188026428223,
      "ms_per_step": 53.27875489374166,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1129.2,
      "mem_peak_rss_mb": 1129.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 63,
      "train_kl": 0.06180086732936956,
      "val_kl": 0.07336483261016201,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.156810998916626,
      "ms_per_step": 52.77358401905406,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1135.2,
      "mem_peak_rss_mb": 1135.2,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 64,
      "train_kl": 0.06074155167196736,
      "val_kl": 0.07043433160580177,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.241908073425293,
      "ms_per_step": 53.00801122155728,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1147.0,
      "mem_peak_rss_mb": 1147.0,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 65,
      "train_kl": 0.05847453178206751,
      "val_kl": 0.07124128212021197,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.376969814300537,
      "ms_per_step": 53.38008213305933,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1152.4,
      "mem_peak_rss_mb": 1152.4,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 66,
      "train_kl": 0.05895341148718001,
      "val_kl": 0.07024200214720204,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.393671989440918,
      "ms_per_step": 53.42609363482347,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1160.5,
      "mem_peak_rss_mb": 1160.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 67,
      "train_kl": 0.06276316484102862,
      "val_kl": 0.06990701583216918,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.4092218875885,
      "ms_per_step": 53.468930819803035,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1166.3,
      "mem_peak_rss_mb": 1166.3,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 68,
      "train_kl": 0.06257376813691509,
      "val_kl": 0.07930456230647615,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.408571004867554,
      "ms_per_step": 53.46713775445607,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1172.5,
      "mem_peak_rss_mb": 1172.5,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 69,
      "train_kl": 0.0626722623801921,
      "val_kl": 0.0710671674088769,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.46303081512451,
      "ms_per_step": 53.617164779957335,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0677162701989949,
      "best_epoch": 44,
      "mem_rss_mb": 1178.6,
      "mem_peak_rss_mb": 1178.6,
      "mem_mps_allocated_mb": 95.2,
      "mem_mps_driver_mb": 1138.5
    }
  ],
  "duration_seconds": 1393.4038910865784,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1179 MB; peak mps_driver_allocated 1138 MB"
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
  "run_id": "mh_itransformer_9f_plain_s44",
  "arch": "itransformer",
  "mode": "plain",
  "n_features": 9,
  "hic_col": null,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_9f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 9f (no HiC) seed 44: best val(chr6) KL 0.06772 at epoch 44 (69/150 epochs run, cap_binding=False); test(chr9) KL 0.07855, Sp 0.8865. reload_delta=0.00e+00

