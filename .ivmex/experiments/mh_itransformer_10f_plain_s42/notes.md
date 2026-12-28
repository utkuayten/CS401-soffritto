# Run mh_itransformer_10f_plain_s42

- **created_at:** 2026-12-23T11:56:27+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_itransformer_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.32977 | 0.16096 | nan | 19.2 | 52.9 |
| 2 | 0.16135 | 0.11198 | nan | 18.9 | 52.2 |
| 3 | 0.12294 | 0.09170 | nan | 18.9 | 52.1 |
| 4 | 0.10387 | 0.08557 | nan | 18.9 | 52.0 |
| 5 | 0.09558 | 0.07714 | nan | 18.9 | 52.2 |
| 6 | 0.09052 | 0.07927 | nan | 18.9 | 52.0 |
| 7 | 0.08715 | 0.07905 | nan | 18.9 | 52.0 |
| 8 | 0.08471 | 0.07345 | nan | 18.9 | 52.1 |
| 9 | 0.08237 | 0.07723 | nan | 19.0 | 52.2 |
| 10 | 0.07961 | 0.07764 | nan | 18.9 | 52.2 |
| 11 | 0.07778 | 0.07139 | nan | 19.0 | 52.2 |
| 12 | 0.07812 | 0.07610 | nan | 19.0 | 52.3 |
| 13 | 0.07614 | 0.07176 | nan | 19.0 | 52.3 |
| 14 | 0.07447 | 0.07177 | nan | 19.1 | 52.5 |
| 15 | 0.07357 | 0.06896 | nan | 19.1 | 52.7 |
| 16 | 0.07222 | 0.07299 | nan | 19.2 | 53.0 |
| 17 | 0.07081 | 0.07193 | nan | 19.2 | 52.8 |
| 18 | 0.07066 | 0.07307 | nan | 19.1 | 52.6 |
| 19 | 0.07045 | 0.06902 | nan | 19.2 | 52.8 |
| 20 | 0.07164 | 0.07189 | nan | 19.2 | 52.8 |
| 21 | 0.06898 | 0.07390 | nan | 19.2 | 53.0 |
| 22 | 0.06875 | 0.07525 | nan | 19.2 | 53.0 |
| 23 | 0.06787 | 0.07463 | nan | 19.2 | 53.0 |
| 24 | 0.06702 | 0.06912 | nan | 19.2 | 53.0 |
| 25 | 0.06646 | 0.07188 | nan | 19.2 | 53.0 |
| 26 | 0.06700 | 0.07142 | nan | 19.3 | 53.2 |
| 27 | 0.06624 | 0.06955 | nan | 19.3 | 53.1 |
| 28 | 0.06549 | 0.07250 | nan | 19.3 | 53.3 |
| 29 | 0.06322 | 0.06877 | nan | 19.3 | 53.3 |
| 30 | 0.06350 | 0.06908 | nan | 19.3 | 53.2 |
| 31 | 0.06259 | 0.07222 | nan | 19.4 | 53.4 |
| 32 | 0.06301 | 0.07081 | nan | 19.3 | 53.2 |
| 33 | 0.06229 | 0.07172 | nan | 19.3 | 53.2 |
| 34 | 0.06124 | 0.07187 | nan | 19.4 | 53.4 |
| 35 | 0.06407 | 0.07258 | nan | 19.4 | 53.4 |
| 36 | 0.06266 | 0.07141 | nan | 20.7 | 57.0 |
| 37 | 0.06123 | 0.07225 | nan | 19.1 | 52.7 |
| 38 | 0.06016 | 0.07220 | nan | 18.2 | 50.1 |
| 39 | 0.05838 | 0.07175 | nan | 18.2 | 50.1 |
| 40 | 0.05839 | 0.07511 | nan | 18.2 | 50.1 |
| 41 | 0.05992 | 0.07124 | nan | 18.2 | 50.1 |
| 42 | 0.05803 | 0.07657 | nan | 18.2 | 50.2 |
| 43 | 0.05911 | 0.07249 | nan | 18.4 | 50.6 |
| 44 | 0.05743 | 0.07405 | nan | 18.4 | 50.6 |
| 45 | 0.05646 | 0.07308 | nan | 18.5 | 51.0 |
| 46 | 0.05894 | 0.07383 | nan | 18.5 | 50.8 |
| 47 | 0.05611 | 0.07448 | nan | 18.5 | 50.9 |
| 48 | 0.05594 | 0.07643 | nan | 18.5 | 51.0 |
| 49 | 0.05628 | 0.07243 | nan | 18.5 | 50.9 |
| 50 | 0.05471 | 0.07303 | nan | 18.6 | 51.3 |
| 51 | 0.05463 | 0.07354 | nan | 18.3 | 50.5 |
| 52 | 0.05376 | 0.07462 | nan | 18.2 | 50.2 |
| 53 | 0.05376 | 0.07589 | nan | 18.4 | 50.7 |
| 54 | 0.05328 | 0.07609 | nan | 18.5 | 50.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.06876872918396917,
    "best_epoch": 29,
    "epochs_run": 54,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06876864321701043,
      "MAE": 0.01403578495513538,
      "MSE": 0.0004645958980404869,
      "RMSE": 0.021554486726444843,
      "SpearmanR": 0.9090662796363763,
      "Wasserstein": 0.5846032460936925,
      "KSstat": 0.3020392749244713,
      "KL_batchmean_rows": 0.06876872918396917
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08842634257158079,
      "MAE": 0.015302113607401928,
      "MSE": 0.0006107167644761815,
      "RMSE": 0.024712684283100077,
      "SpearmanR": 0.8770247530738648,
      "Wasserstein": 0.6716367647094784,
      "KSstat": 0.2999539594843462,
      "KL_batchmean_rows": 0.08842642575118204
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.32976666835878177,
      "val_kl": 0.1609646298734083,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.219175100326538,
      "ms_per_step": 52.94538595131278,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.1609646298734083,
      "best_epoch": 1,
      "mem_rss_mb": 594.1,
      "mem_peak_rss_mb": 594.1,
      "mem_mps_allocated_mb": 101.4,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.16134822816067163,
      "val_kl": 0.11198327188405385,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.946817874908447,
      "ms_per_step": 52.19509056448608,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.11198327188405385,
      "best_epoch": 2,
      "mem_rss_mb": 627.7,
      "mem_peak_rss_mb": 627.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 3,
      "train_kl": 0.1229404213096813,
      "val_kl": 0.09170399691763241,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.923764944076538,
      "ms_per_step": 52.131583867979444,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.09170399691763241,
      "best_epoch": 3,
      "mem_rss_mb": 648.0,
      "mem_peak_rss_mb": 648.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 4,
      "train_kl": 0.10386557359833362,
      "val_kl": 0.08556602253294424,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.890969276428223,
      "ms_per_step": 52.0412376761108,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08556602253294424,
      "best_epoch": 4,
      "mem_rss_mb": 663.2,
      "mem_peak_rss_mb": 663.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 5,
      "train_kl": 0.09557743932918412,
      "val_kl": 0.07714304448614667,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.93256402015686,
      "ms_per_step": 52.155823746988595,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07714304448614667,
      "best_epoch": 5,
      "mem_rss_mb": 676.3,
      "mem_peak_rss_mb": 676.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 6,
      "train_kl": 0.09052467342086404,
      "val_kl": 0.07926858112531127,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.86240005493164,
      "ms_per_step": 51.96253458658854,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07714304448614667,
      "best_epoch": 5,
      "mem_rss_mb": 686.6,
      "mem_peak_rss_mb": 686.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 7,
      "train_kl": 0.08715242526132214,
      "val_kl": 0.07904877043202564,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.889445066452026,
      "ms_per_step": 52.03703875055655,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07714304448614667,
      "best_epoch": 5,
      "mem_rss_mb": 702.9,
      "mem_peak_rss_mb": 702.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 8,
      "train_kl": 0.08470773457782985,
      "val_kl": 0.07344552728704816,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.928436994552612,
      "ms_per_step": 52.144454530447966,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07344552728704816,
      "best_epoch": 8,
      "mem_rss_mb": 718.5,
      "mem_peak_rss_mb": 718.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 9,
      "train_kl": 0.0823698084770648,
      "val_kl": 0.07723179871942341,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.96400499343872,
      "ms_per_step": 52.242437998453774,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07344552728704816,
      "best_epoch": 8,
      "mem_rss_mb": 745.0,
      "mem_peak_rss_mb": 745.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 10,
      "train_kl": 0.07960881720766548,
      "val_kl": 0.07763599614722491,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.941956043243408,
      "ms_per_step": 52.18169708882482,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07344552728704816,
      "best_epoch": 8,
      "mem_rss_mb": 759.8,
      "mem_peak_rss_mb": 759.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 11,
      "train_kl": 0.07777545735568382,
      "val_kl": 0.07138537020841754,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.9543559551239,
      "ms_per_step": 52.21585662568568,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07138537020841754,
      "best_epoch": 11,
      "mem_rss_mb": 767.7,
      "mem_peak_rss_mb": 767.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 12,
      "train_kl": 0.07812272270848929,
      "val_kl": 0.0761038906984819,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.971325159072876,
      "ms_per_step": 52.26260374400241,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07138537020841754,
      "best_epoch": 11,
      "mem_rss_mb": 773.6,
      "mem_peak_rss_mb": 773.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 13,
      "train_kl": 0.07614247753354143,
      "val_kl": 0.07175520856574943,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.987241983413696,
      "ms_per_step": 52.30645174494131,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07138537020841754,
      "best_epoch": 11,
      "mem_rss_mb": 781.8,
      "mem_peak_rss_mb": 781.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 14,
      "train_kl": 0.07447284819255519,
      "val_kl": 0.07177486578143255,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.051976919174194,
      "ms_per_step": 52.48478490130632,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.07138537020841754,
      "best_epoch": 11,
      "mem_rss_mb": 794.3,
      "mem_peak_rss_mb": 794.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 15,
      "train_kl": 0.07357342264130096,
      "val_kl": 0.0689572446656011,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.118844032287598,
      "ms_per_step": 52.66899182448374,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 800.6,
      "mem_peak_rss_mb": 800.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 16,
      "train_kl": 0.07222398931863551,
      "val_kl": 0.07298775569189711,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.222269773483276,
      "ms_per_step": 52.953911221717014,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 806.6,
      "mem_peak_rss_mb": 806.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 17,
      "train_kl": 0.07080997559485686,
      "val_kl": 0.07193135134763227,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.159497261047363,
      "ms_per_step": 52.780984190213125,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 812.7,
      "mem_peak_rss_mb": 812.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 18,
      "train_kl": 0.07066281712498547,
      "val_kl": 0.07306577431831475,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.09615993499756,
      "ms_per_step": 52.60650119834038,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 818.3,
      "mem_peak_rss_mb": 818.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 19,
      "train_kl": 0.07044867051575467,
      "val_kl": 0.0690158421899617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.1580491065979,
      "ms_per_step": 52.77699478401625,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 824.3,
      "mem_peak_rss_mb": 824.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 20,
      "train_kl": 0.0716419230438461,
      "val_kl": 0.07188587966642351,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.184504985809326,
      "ms_per_step": 52.849875993965085,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 830.1,
      "mem_peak_rss_mb": 830.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 21,
      "train_kl": 0.06898137974262894,
      "val_kl": 0.07389502626171285,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.238884210586548,
      "ms_per_step": 52.99968102089958,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 836.1,
      "mem_peak_rss_mb": 836.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 22,
      "train_kl": 0.06875241927535737,
      "val_kl": 0.07525004447406873,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.244505167007446,
      "ms_per_step": 53.01516574933181,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 842.1,
      "mem_peak_rss_mb": 842.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 23,
      "train_kl": 0.06786862853144811,
      "val_kl": 0.07462887547887705,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.22783899307251,
      "ms_per_step": 52.96925342444217,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 848.0,
      "mem_peak_rss_mb": 848.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 24,
      "train_kl": 0.06702248129182939,
      "val_kl": 0.06912464533687718,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.249900817871094,
      "ms_per_step": 53.03002980129778,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 854.6,
      "mem_peak_rss_mb": 854.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 25,
      "train_kl": 0.06646187822065078,
      "val_kl": 0.07188313374706626,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.247552156448364,
      "ms_per_step": 53.023559659637364,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 860.6,
      "mem_peak_rss_mb": 860.6,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 26,
      "train_kl": 0.06700271100175283,
      "val_kl": 0.07142272240445693,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.30451774597168,
      "ms_per_step": 53.180489658324184,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 866.5,
      "mem_peak_rss_mb": 866.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 27,
      "train_kl": 0.06623646923784711,
      "val_kl": 0.06954501417108172,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.28225803375244,
      "ms_per_step": 53.11916813705907,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 872.4,
      "mem_peak_rss_mb": 872.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 28,
      "train_kl": 0.06548663139466412,
      "val_kl": 0.0725022651637789,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.334514141082764,
      "ms_per_step": 53.2631243555999,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0689572446656011,
      "best_epoch": 15,
      "mem_rss_mb": 883.9,
      "mem_peak_rss_mb": 883.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 29,
      "train_kl": 0.0632202509103071,
      "val_kl": 0.06876872918396917,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.34540581703186,
      "ms_per_step": 53.29312897253956,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 889.8,
      "mem_peak_rss_mb": 889.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 30,
      "train_kl": 0.06350182830137983,
      "val_kl": 0.06907929293698775,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.324246168136597,
      "ms_per_step": 53.234837928750956,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 895.8,
      "mem_peak_rss_mb": 895.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 31,
      "train_kl": 0.06258678651791959,
      "val_kl": 0.0722247960704331,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.37855100631714,
      "ms_per_step": 53.38443803393151,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 901.8,
      "mem_peak_rss_mb": 901.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 32,
      "train_kl": 0.06300574975195995,
      "val_kl": 0.0708076948125557,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.295143127441406,
      "ms_per_step": 53.15466426292399,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 907.9,
      "mem_peak_rss_mb": 907.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 33,
      "train_kl": 0.06229084502320644,
      "val_kl": 0.0717246077211962,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.311354875564575,
      "ms_per_step": 53.19932472607321,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 913.8,
      "mem_peak_rss_mb": 913.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 34,
      "train_kl": 0.061243255378950395,
      "val_kl": 0.07187204245714263,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.372420072555542,
      "ms_per_step": 53.367548409243916,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 919.7,
      "mem_peak_rss_mb": 919.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 35,
      "train_kl": 0.06407001305669136,
      "val_kl": 0.07258091116959955,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.38446593284607,
      "ms_per_step": 53.40073259737209,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 925.8,
      "mem_peak_rss_mb": 925.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 36,
      "train_kl": 0.06265558769346598,
      "val_kl": 0.07140673193686678,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 20.699568033218384,
      "ms_per_step": 57.02360339729582,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 931.9,
      "mem_peak_rss_mb": 931.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 37,
      "train_kl": 0.06122532787607064,
      "val_kl": 0.07224875144728,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 19.136174201965332,
      "ms_per_step": 52.716733338747474,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 938.8,
      "mem_peak_rss_mb": 938.8,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 38,
      "train_kl": 0.06015759134875513,
      "val_kl": 0.07220496828822572,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.17522406578064,
      "ms_per_step": 50.069487784519666,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 944.7,
      "mem_peak_rss_mb": 944.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 39,
      "train_kl": 0.05837827295926977,
      "val_kl": 0.07175450944468334,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.173970937728882,
      "ms_per_step": 50.0660356411264,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 950.7,
      "mem_peak_rss_mb": 950.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 40,
      "train_kl": 0.058390105918008764,
      "val_kl": 0.07511342212872923,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.169087171554565,
      "ms_per_step": 50.052581739819736,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 956.7,
      "mem_peak_rss_mb": 956.7,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 41,
      "train_kl": 0.059916816251583335,
      "val_kl": 0.07123620589334079,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.199124097824097,
      "ms_per_step": 50.13532809317933,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 962.5,
      "mem_peak_rss_mb": 962.5,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 42,
      "train_kl": 0.05803173188294589,
      "val_kl": 0.07656693256873738,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.229825019836426,
      "ms_per_step": 50.21990363591302,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 968.4,
      "mem_peak_rss_mb": 968.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 43,
      "train_kl": 0.059108920005399,
      "val_kl": 0.07249377242027813,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.36427879333496,
      "ms_per_step": 50.59029970615692,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 974.4,
      "mem_peak_rss_mb": 974.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 44,
      "train_kl": 0.05742728619864493,
      "val_kl": 0.07405012626302206,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.369617223739624,
      "ms_per_step": 50.605006126004476,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 980.4,
      "mem_peak_rss_mb": 980.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 45,
      "train_kl": 0.05646025669599367,
      "val_kl": 0.07308364519539917,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.508813858032227,
      "ms_per_step": 50.988467928463436,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 986.3,
      "mem_peak_rss_mb": 986.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 46,
      "train_kl": 0.0589354684673886,
      "val_kl": 0.07382800024441721,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.45282793045044,
      "ms_per_step": 50.83423672300397,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1002.1,
      "mem_peak_rss_mb": 1002.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 47,
      "train_kl": 0.05611084552466377,
      "val_kl": 0.07447679784722919,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.484771251678467,
      "ms_per_step": 50.922234853108726,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1017.4,
      "mem_peak_rss_mb": 1017.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 48,
      "train_kl": 0.055942931933426004,
      "val_kl": 0.076430120352892,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.52682590484619,
      "ms_per_step": 51.03808789213827,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1023.4,
      "mem_peak_rss_mb": 1023.4,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 49,
      "train_kl": 0.05628046425208244,
      "val_kl": 0.07242529874841973,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.486369132995605,
      "ms_per_step": 50.92663673001544,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1029.3,
      "mem_peak_rss_mb": 1029.3,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 50,
      "train_kl": 0.054707738116753,
      "val_kl": 0.07302696769691305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.60492992401123,
      "ms_per_step": 51.25325047936978,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1035.2,
      "mem_peak_rss_mb": 1035.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 51,
      "train_kl": 0.054631894531328815,
      "val_kl": 0.0735395944370604,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.33652091026306,
      "ms_per_step": 50.51383170871367,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1041.2,
      "mem_peak_rss_mb": 1041.2,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 52,
      "train_kl": 0.05376025412447196,
      "val_kl": 0.0746198612397531,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.206387996673584,
      "ms_per_step": 50.15533883381153,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1047.1,
      "mem_peak_rss_mb": 1047.1,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 53,
      "train_kl": 0.05376050077358225,
      "val_kl": 0.07589409646670985,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.409703969955444,
      "ms_per_step": 50.71543793376156,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1053.0,
      "mem_peak_rss_mb": 1053.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    },
    {
      "epoch": 54,
      "train_kl": 0.0532834334170687,
      "val_kl": 0.07608717892465275,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 18.49005103111267,
      "ms_per_step": 50.936779700034904,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06876872918396917,
      "best_epoch": 29,
      "mem_rss_mb": 1059.0,
      "mem_peak_rss_mb": 1059.0,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.5
    }
  ],
  "duration_seconds": 1046.7846329212189,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1059 MB; peak mps_driver_allocated 1138 MB"
  },
  "model": {
    "name": "itransformer[plain](enc_in=10)",
    "params_total": 2639537,
    "params_trainable": 2639537,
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
  "run_id": "mh_itransformer_10f_plain_s42",
  "arch": "itransformer",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 10f (HiC) seed 42: best val(chr6) KL 0.06877 at epoch 29 (54/150 epochs run, cap_binding=False); test(chr9) KL 0.08843, Sp 0.8770. reload_delta=0.00e+00

