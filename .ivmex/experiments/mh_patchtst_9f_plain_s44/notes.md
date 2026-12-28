# Run mh_patchtst_9f_plain_s44

- **created_at:** 2026-12-24T04:42:55+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_patchtst_9f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.47154 | 0.30943 | nan | 69.2 | 190.7 |
| 2 | 0.24438 | 0.17366 | nan | 69.2 | 190.7 |
| 3 | 0.14301 | 0.10531 | nan | 69.5 | 191.6 |
| 4 | 0.10716 | 0.09239 | nan | 69.7 | 191.9 |
| 5 | 0.09855 | 0.08790 | nan | 68.6 | 189.0 |
| 6 | 0.09513 | 0.08524 | nan | 61.0 | 168.2 |
| 7 | 0.09343 | 0.08519 | nan | 61.1 | 168.3 |
| 8 | 0.09145 | 0.09361 | nan | 61.1 | 168.4 |
| 9 | 0.09193 | 0.08647 | nan | 61.2 | 168.7 |
| 10 | 0.09120 | 0.08442 | nan | 61.4 | 169.3 |
| 11 | 0.09026 | 0.08784 | nan | 61.8 | 170.1 |
| 12 | 0.08960 | 0.08932 | nan | 62.0 | 170.8 |
| 13 | 0.08945 | 0.09053 | nan | 62.5 | 172.0 |
| 14 | 0.08905 | 0.08589 | nan | 62.8 | 173.1 |
| 15 | 0.08907 | 0.08742 | nan | 62.9 | 173.2 |
| 16 | 0.08912 | 0.08974 | nan | 62.9 | 173.4 |
| 17 | 0.08927 | 0.08674 | nan | 63.1 | 173.8 |
| 18 | 0.08935 | 0.08579 | nan | 63.4 | 174.7 |
| 19 | 0.08830 | 0.08998 | nan | 63.5 | 174.9 |
| 20 | 0.08856 | 0.08745 | nan | 63.5 | 175.0 |
| 21 | 0.08843 | 0.09027 | nan | 63.9 | 176.1 |
| 22 | 0.08796 | 0.09037 | nan | 64.4 | 177.4 |
| 23 | 0.08806 | 0.08875 | nan | 64.9 | 178.9 |
| 24 | 0.08780 | 0.09253 | nan | 61.6 | 169.8 |
| 25 | 0.08796 | 0.08872 | nan | 61.0 | 168.1 |
| 26 | 0.08786 | 0.08403 | nan | 61.1 | 168.3 |
| 27 | 0.08771 | 0.08930 | nan | 61.2 | 168.6 |
| 28 | 0.08778 | 0.08622 | nan | 61.3 | 168.9 |
| 29 | 0.08704 | 0.09123 | nan | 61.6 | 169.6 |
| 30 | 0.08783 | 0.08910 | nan | 61.8 | 170.1 |
| 31 | 0.08688 | 0.08626 | nan | 62.1 | 171.0 |
| 32 | 0.08735 | 0.09240 | nan | 62.5 | 172.1 |
| 33 | 0.08707 | 0.09734 | nan | 62.7 | 172.6 |
| 34 | 0.08689 | 0.08778 | nan | 62.8 | 172.9 |
| 35 | 0.08707 | 0.08954 | nan | 63.0 | 173.5 |
| 36 | 0.08655 | 0.08313 | nan | 63.4 | 174.7 |
| 37 | 0.08662 | 0.08309 | nan | 63.5 | 174.8 |
| 38 | 0.08645 | 0.08667 | nan | 63.5 | 174.9 |
| 39 | 0.08691 | 0.08940 | nan | 63.7 | 175.6 |
| 40 | 0.08665 | 0.09299 | nan | 64.4 | 177.3 |
| 41 | 0.08624 | 0.08415 | nan | 64.8 | 178.6 |
| 42 | 0.08651 | 0.09158 | nan | 65.5 | 180.3 |
| 43 | 0.08597 | 0.08803 | nan | 66.2 | 182.5 |
| 44 | 0.08596 | 0.09057 | nan | 66.5 | 183.3 |
| 45 | 0.08617 | 0.08704 | nan | 66.6 | 183.6 |
| 46 | 0.08677 | 0.08753 | nan | 66.7 | 183.8 |
| 47 | 0.08576 | 0.10168 | nan | 66.9 | 184.3 |
| 48 | 0.08598 | 0.08806 | nan | 67.1 | 184.8 |
| 49 | 0.08608 | 0.09073 | nan | 67.2 | 185.2 |
| 50 | 0.08559 | 0.10145 | nan | 66.2 | 182.5 |
| 51 | 0.08607 | 0.09070 | nan | 60.9 | 167.8 |
| 52 | 0.08570 | 0.08975 | nan | 61.0 | 168.1 |
| 53 | 0.08575 | 0.09244 | nan | 61.1 | 168.2 |
| 54 | 0.08569 | 0.09044 | nan | 61.3 | 168.7 |
| 55 | 0.08553 | 0.09117 | nan | 61.4 | 169.0 |
| 56 | 0.08538 | 0.08791 | nan | 61.6 | 169.7 |
| 57 | 0.08573 | 0.09546 | nan | 61.8 | 170.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08308968904155259,
    "best_epoch": 37,
    "epochs_run": 57,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.08308960388793965,
      "MAE": 0.014768509999339647,
      "MSE": 0.0005243821582346312,
      "RMSE": 0.022899392093124027,
      "SpearmanR": 0.879392658062096,
      "Wasserstein": 0.630299036525913,
      "KSstat": 0.306023413897281,
      "KL_batchmean_rows": 0.08308968904155259
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08628132149605165,
      "MAE": 0.014639024891354845,
      "MSE": 0.0004886876863479276,
      "RMSE": 0.022106281603832146,
      "SpearmanR": 0.8524653494735321,
      "Wasserstein": 0.6319879918976147,
      "KSstat": 0.2990906998158379,
      "KL_batchmean_rows": 0.08628140650620997
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.4715367186989009,
      "val_kl": 0.3094251874710498,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.22543978691101,
      "ms_per_step": 190.70369087303308,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.3094251874710498,
      "best_epoch": 1,
      "mem_rss_mb": 619.5,
      "mem_peak_rss_mb": 619.5,
      "mem_mps_allocated_mb": 11.3,
      "mem_mps_driver_mb": 1196.3
    },
    {
      "epoch": 2,
      "train_kl": 0.24437524554814846,
      "val_kl": 0.1736555560477911,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.22655892372131,
      "ms_per_step": 190.70677389454906,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1736555560477911,
      "best_epoch": 2,
      "mem_rss_mb": 651.0,
      "mem_peak_rss_mb": 651.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 3,
      "train_kl": 0.1430109947016745,
      "val_kl": 0.10530596701400158,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.546541929245,
      "ms_per_step": 191.58826977753444,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.10530596701400158,
      "best_epoch": 3,
      "mem_rss_mb": 662.5,
      "mem_peak_rss_mb": 662.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 4,
      "train_kl": 0.10716324623869142,
      "val_kl": 0.0923887051124227,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.65679478645325,
      "ms_per_step": 191.891996656896,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0923887051124227,
      "best_epoch": 4,
      "mem_rss_mb": 675.7,
      "mem_peak_rss_mb": 675.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 5,
      "train_kl": 0.09855072891991329,
      "val_kl": 0.0879014265861396,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.61435413360596,
      "ms_per_step": 189.02025932122854,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0879014265861396,
      "best_epoch": 5,
      "mem_rss_mb": 688.5,
      "mem_peak_rss_mb": 688.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 6,
      "train_kl": 0.09513333821592253,
      "val_kl": 0.08523911882383226,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.04684114456177,
      "ms_per_step": 168.17311610072113,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08523911882383226,
      "best_epoch": 6,
      "mem_rss_mb": 700.1,
      "mem_peak_rss_mb": 700.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 7,
      "train_kl": 0.09342709124170387,
      "val_kl": 0.08518537999640058,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.077221155166626,
      "ms_per_step": 168.2568075899907,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08518537999640058,
      "best_epoch": 7,
      "mem_rss_mb": 712.4,
      "mem_peak_rss_mb": 712.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 8,
      "train_kl": 0.09145375123611824,
      "val_kl": 0.09360603522678156,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.14183688163757,
      "ms_per_step": 168.43481234610903,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08518537999640058,
      "best_epoch": 7,
      "mem_rss_mb": 723.9,
      "mem_peak_rss_mb": 723.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 9,
      "train_kl": 0.09192985222359334,
      "val_kl": 0.0864704856699687,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.22151279449463,
      "ms_per_step": 168.65430521899347,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08518537999640058,
      "best_epoch": 7,
      "mem_rss_mb": 735.9,
      "mem_peak_rss_mb": 735.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 10,
      "train_kl": 0.09119697247654938,
      "val_kl": 0.08442151712146771,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.43787598609924,
      "ms_per_step": 169.2503470691439,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 748.6,
      "mem_peak_rss_mb": 748.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 11,
      "train_kl": 0.09025765971868163,
      "val_kl": 0.08784016208706305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.7523672580719,
      "ms_per_step": 170.11671420956446,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 760.0,
      "mem_peak_rss_mb": 760.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 12,
      "train_kl": 0.08959877384267234,
      "val_kl": 0.08932462185171075,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.98465085029602,
      "ms_per_step": 170.7566139126612,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 771.8,
      "mem_peak_rss_mb": 771.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 13,
      "train_kl": 0.08944728956160138,
      "val_kl": 0.09052719032656391,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.454107999801636,
      "ms_per_step": 172.0498842969742,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 782.0,
      "mem_peak_rss_mb": 782.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 14,
      "train_kl": 0.08905430400831311,
      "val_kl": 0.0858857391103877,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.83441519737244,
      "ms_per_step": 173.0975625271968,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 793.7,
      "mem_peak_rss_mb": 793.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 15,
      "train_kl": 0.08906937392618373,
      "val_kl": 0.08742254983262353,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.8672080039978,
      "ms_per_step": 173.18790083745952,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 805.4,
      "mem_peak_rss_mb": 805.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 16,
      "train_kl": 0.08912205068040485,
      "val_kl": 0.08974481147581717,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.936283826828,
      "ms_per_step": 173.37819236040772,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 816.8,
      "mem_peak_rss_mb": 816.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 17,
      "train_kl": 0.08926891907023332,
      "val_kl": 0.08674080162970321,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.09808421134949,
      "ms_per_step": 173.82392344724377,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 828.5,
      "mem_peak_rss_mb": 828.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 18,
      "train_kl": 0.08934819991841461,
      "val_kl": 0.08579367165118906,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.411656856536865,
      "ms_per_step": 174.68775993536326,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 840.4,
      "mem_peak_rss_mb": 840.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 19,
      "train_kl": 0.08829546496066837,
      "val_kl": 0.08997901559236186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.490025758743286,
      "ms_per_step": 174.90365222794293,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 851.5,
      "mem_peak_rss_mb": 851.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 20,
      "train_kl": 0.08856444643712898,
      "val_kl": 0.08745498873315909,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.529889822006226,
      "ms_per_step": 175.0134705840392,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 863.4,
      "mem_peak_rss_mb": 863.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 21,
      "train_kl": 0.0884330576752664,
      "val_kl": 0.09026743422101992,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.92011499404907,
      "ms_per_step": 176.08847105798642,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 875.1,
      "mem_peak_rss_mb": 875.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 22,
      "train_kl": 0.08795504979070881,
      "val_kl": 0.09037091566356648,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.40577626228333,
      "ms_per_step": 177.42638088783286,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 886.4,
      "mem_peak_rss_mb": 886.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 23,
      "train_kl": 0.08805968240929701,
      "val_kl": 0.08875304752246131,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.93895697593689,
      "ms_per_step": 178.89519828081788,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 898.2,
      "mem_peak_rss_mb": 898.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 24,
      "train_kl": 0.08780091805973657,
      "val_kl": 0.09253260520289672,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.637531757354736,
      "ms_per_step": 169.8003629679194,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 910.3,
      "mem_peak_rss_mb": 910.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 25,
      "train_kl": 0.08795606111979354,
      "val_kl": 0.08871620774629253,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.008163928985596,
      "ms_per_step": 168.066567297481,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08442151712146771,
      "best_epoch": 10,
      "mem_rss_mb": 921.3,
      "mem_peak_rss_mb": 921.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 26,
      "train_kl": 0.08785724970345327,
      "val_kl": 0.08402523533455195,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.10632395744324,
      "ms_per_step": 168.33698059901718,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 933.2,
      "mem_peak_rss_mb": 933.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08771486539321825,
      "val_kl": 0.08929722719682308,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.18907690048218,
      "ms_per_step": 168.56495013906937,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 944.7,
      "mem_peak_rss_mb": 944.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 28,
      "train_kl": 0.08777761379303026,
      "val_kl": 0.0862165502911248,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.29979085922241,
      "ms_per_step": 168.86994727058516,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 956.5,
      "mem_peak_rss_mb": 956.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 29,
      "train_kl": 0.08703697749898454,
      "val_kl": 0.09122602917996778,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.57153511047363,
      "ms_per_step": 169.61855402334334,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 968.3,
      "mem_peak_rss_mb": 968.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 30,
      "train_kl": 0.08782964620544234,
      "val_kl": 0.089104787388597,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.751466035842896,
      "ms_per_step": 170.11423150369944,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 979.7,
      "mem_peak_rss_mb": 979.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 31,
      "train_kl": 0.08687524700706656,
      "val_kl": 0.08626367491177561,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.06361389160156,
      "ms_per_step": 170.97414295207042,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 991.6,
      "mem_peak_rss_mb": 991.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 32,
      "train_kl": 0.08734772204531782,
      "val_kl": 0.09240487810348096,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.45587992668152,
      "ms_per_step": 172.0547656382411,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 1003.5,
      "mem_peak_rss_mb": 1003.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 33,
      "train_kl": 0.08707047766972507,
      "val_kl": 0.09734435715344017,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.66292214393616,
      "ms_per_step": 172.62512987310237,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 1014.6,
      "mem_peak_rss_mb": 1014.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 34,
      "train_kl": 0.08689243590700396,
      "val_kl": 0.08777561908041963,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.75349187850952,
      "ms_per_step": 172.8746332741309,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 1026.5,
      "mem_peak_rss_mb": 1026.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 35,
      "train_kl": 0.08706681676639998,
      "val_kl": 0.08953842626957735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.984288692474365,
      "ms_per_step": 173.51043716935087,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08402523533455195,
      "best_epoch": 26,
      "mem_rss_mb": 1039.2,
      "mem_peak_rss_mb": 1039.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 36,
      "train_kl": 0.08654797099756473,
      "val_kl": 0.08312977952179232,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.408591747283936,
      "ms_per_step": 174.6793161082202,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08312977952179232,
      "best_epoch": 36,
      "mem_rss_mb": 1050.8,
      "mem_peak_rss_mb": 1050.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 37,
      "train_kl": 0.08661959991474782,
      "val_kl": 0.08308968904155259,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.4543821811676,
      "ms_per_step": 174.8054605541807,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1062.8,
      "mem_peak_rss_mb": 1062.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 38,
      "train_kl": 0.08645176214291701,
      "val_kl": 0.08667162019320485,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.502355098724365,
      "ms_per_step": 174.93761735185777,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1074.4,
      "mem_peak_rss_mb": 1074.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 39,
      "train_kl": 0.08691005111151162,
      "val_kl": 0.08940360985493732,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.74661087989807,
      "ms_per_step": 175.61049829173024,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1087.5,
      "mem_peak_rss_mb": 1087.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 40,
      "train_kl": 0.08665400825584559,
      "val_kl": 0.09298706386024498,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.37504315376282,
      "ms_per_step": 177.34171667703257,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1100.0,
      "mem_peak_rss_mb": 1100.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 41,
      "train_kl": 0.08624436689884538,
      "val_kl": 0.08415104586552277,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.82295513153076,
      "ms_per_step": 178.57563397115914,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1111.3,
      "mem_peak_rss_mb": 1111.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 42,
      "train_kl": 0.08650557876413191,
      "val_kl": 0.09158167839050294,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.45433783531189,
      "ms_per_step": 180.3149802625672,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1123.1,
      "mem_peak_rss_mb": 1123.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 43,
      "train_kl": 0.08597477958550466,
      "val_kl": 0.08802864040132735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.2351667881012,
      "ms_per_step": 182.46602420964516,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1135.3,
      "mem_peak_rss_mb": 1135.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 44,
      "train_kl": 0.08596401359916718,
      "val_kl": 0.0905695611256487,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.5224199295044,
      "ms_per_step": 183.25735517769806,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1146.8,
      "mem_peak_rss_mb": 1146.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 45,
      "train_kl": 0.08617348868410121,
      "val_kl": 0.08704105460751813,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.63417863845825,
      "ms_per_step": 183.5652304089759,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1158.3,
      "mem_peak_rss_mb": 1158.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 46,
      "train_kl": 0.08676590163968811,
      "val_kl": 0.08752990892646537,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.72201800346375,
      "ms_per_step": 183.80721213075412,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1170.2,
      "mem_peak_rss_mb": 1170.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 47,
      "train_kl": 0.0857625951985354,
      "val_kl": 0.10168191630314484,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.9098858833313,
      "ms_per_step": 184.32475449953526,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1180.3,
      "mem_peak_rss_mb": 1180.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 48,
      "train_kl": 0.0859784298979218,
      "val_kl": 0.08805941094804746,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.08101606369019,
      "ms_per_step": 184.79618750327876,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1191.2,
      "mem_peak_rss_mb": 1191.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 49,
      "train_kl": 0.08607818209886879,
      "val_kl": 0.09072818597637995,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.2287528514862,
      "ms_per_step": 185.20317589941104,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1202.8,
      "mem_peak_rss_mb": 1202.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 50,
      "train_kl": 0.08558844844746524,
      "val_kl": 0.10145226619755034,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.2494421005249,
      "ms_per_step": 182.50535013918707,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1214.2,
      "mem_peak_rss_mb": 1214.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 51,
      "train_kl": 0.0860746513857165,
      "val_kl": 0.09069862783495393,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.92358708381653,
      "ms_per_step": 167.83357323365433,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1226.0,
      "mem_peak_rss_mb": 1226.0,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 52,
      "train_kl": 0.08570422423033675,
      "val_kl": 0.0897503056194847,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.011927127838135,
      "ms_per_step": 168.0769342364687,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1237.8,
      "mem_peak_rss_mb": 1237.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 53,
      "train_kl": 0.08575112062709062,
      "val_kl": 0.09243657466508111,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.061352014541626,
      "ms_per_step": 168.21309094915048,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1248.9,
      "mem_peak_rss_mb": 1248.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 54,
      "train_kl": 0.08568939851909958,
      "val_kl": 0.09043710080518463,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.25532507896423,
      "ms_per_step": 168.74745200816594,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1260.8,
      "mem_peak_rss_mb": 1260.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 55,
      "train_kl": 0.08553117271461434,
      "val_kl": 0.09116961804761627,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.35981726646423,
      "ms_per_step": 169.03530927400615,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1273.4,
      "mem_peak_rss_mb": 1273.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 56,
      "train_kl": 0.08537820962670749,
      "val_kl": 0.0879069358560614,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.61505937576294,
      "ms_per_step": 169.73845558061416,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1284.5,
      "mem_peak_rss_mb": 1284.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 57,
      "train_kl": 0.0857311169060137,
      "val_kl": 0.09546352109880246,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.8449969291687,
      "ms_per_step": 170.37189236685592,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08308968904155259,
      "best_epoch": 37,
      "mem_rss_mb": 1296.1,
      "mem_peak_rss_mb": 1296.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    }
  ],
  "duration_seconds": 3701.5432410240173,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1296 MB; peak mps_driver_allocated 1197 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=9)",
    "params_total": 601030,
    "params_trainable": 601026,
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
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_patchtst_9f_plain_s44",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 9f (no HiC) seed 44: best val(chr6) KL 0.08309 at epoch 37 (57/100 epochs run, cap_binding=False); test(chr9) KL 0.08628, Sp 0.8525. reload_delta=0.00e+00

