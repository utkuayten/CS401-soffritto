# Run mh_autoformer_10f_plain_s44

- **created_at:** 2026-12-23T23:47:44+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.0, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_autoformer_10f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.29134 | 0.23674 | nan | 23.8 | 65.5 |
| 2 | 0.17791 | 0.21833 | nan | 23.3 | 64.1 |
| 3 | 0.15369 | 0.21426 | nan | 23.4 | 64.3 |
| 4 | 0.13505 | 0.18866 | nan | 23.4 | 64.5 |
| 5 | 0.12224 | 0.17113 | nan | 23.4 | 64.5 |
| 6 | 0.11315 | 0.17692 | nan | 23.5 | 64.7 |
| 7 | 0.10650 | 0.17699 | nan | 23.5 | 64.8 |
| 8 | 0.10032 | 0.16142 | nan | 23.5 | 64.7 |
| 9 | 0.09640 | 0.15607 | nan | 23.5 | 64.7 |
| 10 | 0.09356 | 0.16306 | nan | 23.5 | 64.8 |
| 11 | 0.09195 | 0.16028 | nan | 23.6 | 64.9 |
| 12 | 0.09198 | 0.16313 | nan | 23.7 | 65.4 |
| 13 | 0.09360 | 0.19417 | nan | 23.9 | 65.9 |
| 14 | 0.08958 | 0.15987 | nan | 23.9 | 65.9 |
| 15 | 0.09350 | 0.15989 | nan | 24.0 | 66.1 |
| 16 | 0.09065 | 0.16078 | nan | 24.1 | 66.3 |
| 17 | 0.09163 | 0.16691 | nan | 24.1 | 66.3 |
| 18 | 0.09032 | 0.16947 | nan | 24.1 | 66.5 |
| 19 | 0.09333 | 0.19647 | nan | 24.2 | 66.6 |
| 20 | 0.09503 | 0.16730 | nan | 24.2 | 66.6 |
| 21 | 0.09656 | 0.20766 | nan | 24.2 | 66.7 |
| 22 | 0.09796 | 0.17079 | nan | 24.2 | 66.7 |
| 23 | 0.10255 | 0.18635 | nan | 24.2 | 66.8 |
| 24 | 0.10830 | 0.20432 | nan | 24.4 | 67.2 |
| 25 | 0.11472 | 0.20670 | nan | 24.5 | 67.4 |
| 26 | 0.11651 | 0.20094 | nan | 24.5 | 67.5 |
| 27 | 0.12169 | 0.23040 | nan | 24.6 | 67.6 |
| 28 | 0.13672 | 0.20231 | nan | 24.6 | 67.8 |
| 29 | 0.15004 | 0.27457 | nan | 24.6 | 67.9 |
| 30 | 0.16868 | 0.23318 | nan | 24.7 | 68.0 |
| 31 | 0.18590 | 0.30637 | nan | 24.7 | 68.1 |
| 32 | 0.22371 | 0.35072 | nan | 24.7 | 68.1 |
| 33 | 0.25209 | 0.31008 | nan | 24.8 | 68.3 |
| 34 | 0.33079 | 0.55793 | nan | 24.7 | 68.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.15607307468656326,
    "best_epoch": 9,
    "epochs_run": 34,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.1560729901099645,
      "MAE": 0.021806892384437268,
      "MSE": 0.0011613575243785872,
      "RMSE": 0.03407869604868395,
      "SpearmanR": 0.8320066497553106,
      "Wasserstein": 0.9604535593343081,
      "KSstat": 0.31178247734138975,
      "KL_batchmean_rows": 0.15607307468656326
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.1787177684711364,
      "MAE": 0.023451397190713003,
      "MSE": 0.001244391074259485,
      "RMSE": 0.035275927688148544,
      "SpearmanR": 0.8000194902929028,
      "Wasserstein": 1.0822816843741934,
      "KSstat": 0.31091735727440145,
      "KL_batchmean_rows": 0.17871785207787053
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.29133866682197107,
      "val_kl": 0.23674069718651902,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.78366470336914,
      "ms_per_step": 65.51973747484612,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.23674069718651902,
      "best_epoch": 1,
      "mem_rss_mb": 754.4,
      "mem_peak_rss_mb": 754.4,
      "mem_mps_allocated_mb": 31.9,
      "mem_mps_driver_mb": 1178.8
    },
    {
      "epoch": 2,
      "train_kl": 0.1779139466768454,
      "val_kl": 0.21832542188938292,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.254740238189697,
      "ms_per_step": 64.06264528426914,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21832542188938292,
      "best_epoch": 2,
      "mem_rss_mb": 849.9,
      "mem_peak_rss_mb": 849.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 3,
      "train_kl": 0.15369077049421542,
      "val_kl": 0.21426482733642946,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.353049993515015,
      "ms_per_step": 64.3334710565152,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.21426482733642946,
      "best_epoch": 3,
      "mem_rss_mb": 883.0,
      "mem_peak_rss_mb": 883.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 4,
      "train_kl": 0.13505448310664206,
      "val_kl": 0.18865905168193345,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.398120880126953,
      "ms_per_step": 64.45763327858664,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.18865905168193345,
      "best_epoch": 4,
      "mem_rss_mb": 913.5,
      "mem_peak_rss_mb": 913.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 5,
      "train_kl": 0.12224028019373082,
      "val_kl": 0.17113285324004482,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.41142702102661,
      "ms_per_step": 64.4942893141229,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17113285324004482,
      "best_epoch": 5,
      "mem_rss_mb": 943.4,
      "mem_peak_rss_mb": 943.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 6,
      "train_kl": 0.1131461026049514,
      "val_kl": 0.17691869447598646,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.473695993423462,
      "ms_per_step": 64.66582918298474,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17113285324004482,
      "best_epoch": 5,
      "mem_rss_mb": 970.8,
      "mem_peak_rss_mb": 970.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 7,
      "train_kl": 0.10650419281698127,
      "val_kl": 0.1769908438276308,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.531291246414185,
      "ms_per_step": 64.82449379177461,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.17113285324004482,
      "best_epoch": 5,
      "mem_rss_mb": 995.0,
      "mem_peak_rss_mb": 995.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 8,
      "train_kl": 0.10031920591415452,
      "val_kl": 0.1614151776017019,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.48170304298401,
      "ms_per_step": 64.68788717075485,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1614151776017019,
      "best_epoch": 8,
      "mem_rss_mb": 1018.9,
      "mem_peak_rss_mb": 1018.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 9,
      "train_kl": 0.09640305362046586,
      "val_kl": 0.15607307468656326,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.46984577178955,
      "ms_per_step": 64.65522251181694,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1043.5,
      "mem_peak_rss_mb": 1043.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 10,
      "train_kl": 0.09355738403958065,
      "val_kl": 0.16306484170550667,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.532066822052002,
      "ms_per_step": 64.82663036377961,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1069.8,
      "mem_peak_rss_mb": 1069.8,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 11,
      "train_kl": 0.09194888061646259,
      "val_kl": 0.16028288066207103,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.56862211227417,
      "ms_per_step": 64.92733364262857,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1094.9,
      "mem_peak_rss_mb": 1094.9,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 12,
      "train_kl": 0.09198060547599451,
      "val_kl": 0.16312543488701306,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.743144989013672,
      "ms_per_step": 65.40811291739304,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1119.2,
      "mem_peak_rss_mb": 1119.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 13,
      "train_kl": 0.09360239484421806,
      "val_kl": 0.19417177067782584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.928400993347168,
      "ms_per_step": 65.91846003676906,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1143.0,
      "mem_peak_rss_mb": 1143.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 14,
      "train_kl": 0.08957555181970281,
      "val_kl": 0.15986951096180343,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.911960124969482,
      "ms_per_step": 65.87316838834568,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1167.4,
      "mem_peak_rss_mb": 1167.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 15,
      "train_kl": 0.09350048645961383,
      "val_kl": 0.15989179985760923,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.007513761520386,
      "ms_per_step": 66.13640154688811,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1191.0,
      "mem_peak_rss_mb": 1191.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 16,
      "train_kl": 0.09064805095107102,
      "val_kl": 0.16078268955841526,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.06164789199829,
      "ms_per_step": 66.28553138291541,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1217.2,
      "mem_peak_rss_mb": 1217.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 17,
      "train_kl": 0.09163370260522385,
      "val_kl": 0.1669126576887517,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.058900117874146,
      "ms_per_step": 66.27796175722905,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1242.7,
      "mem_peak_rss_mb": 1242.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 18,
      "train_kl": 0.09031653650536024,
      "val_kl": 0.1694724857987234,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.126673936843872,
      "ms_per_step": 66.46466649268284,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1268.0,
      "mem_peak_rss_mb": 1268.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 19,
      "train_kl": 0.0933341786019073,
      "val_kl": 0.19647066513937406,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.175860166549683,
      "ms_per_step": 66.60016574807075,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1292.2,
      "mem_peak_rss_mb": 1292.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 20,
      "train_kl": 0.09502921481270435,
      "val_kl": 0.16729845842205865,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.191540956497192,
      "ms_per_step": 66.64336351652119,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1316.0,
      "mem_peak_rss_mb": 1316.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 21,
      "train_kl": 0.09655901258067323,
      "val_kl": 0.20765969285071798,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.21957492828369,
      "ms_per_step": 66.72059208893579,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1340.3,
      "mem_peak_rss_mb": 1340.3,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 22,
      "train_kl": 0.09796176694805629,
      "val_kl": 0.17078607075163965,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.226659059524536,
      "ms_per_step": 66.74010760199597,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1364.4,
      "mem_peak_rss_mb": 1364.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 23,
      "train_kl": 0.10255267854892847,
      "val_kl": 0.186348743669216,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.247246742248535,
      "ms_per_step": 66.79682298140092,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1388.2,
      "mem_peak_rss_mb": 1388.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 24,
      "train_kl": 0.10829577734565604,
      "val_kl": 0.20431825055816744,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.379405975341797,
      "ms_per_step": 67.16089800369642,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1413.2,
      "mem_peak_rss_mb": 1413.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 25,
      "train_kl": 0.11472222609214547,
      "val_kl": 0.20670330531647557,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.45955991744995,
      "ms_per_step": 67.38170776157011,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1437.4,
      "mem_peak_rss_mb": 1437.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 26,
      "train_kl": 0.11651293044658403,
      "val_kl": 0.20093528885855774,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.50288486480713,
      "ms_per_step": 67.50106023362845,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1461.6,
      "mem_peak_rss_mb": 1461.6,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 27,
      "train_kl": 0.12169287610316737,
      "val_kl": 0.23040193978393186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.55055522918701,
      "ms_per_step": 67.63238355147936,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1488.0,
      "mem_peak_rss_mb": 1488.0,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 28,
      "train_kl": 0.13671724643999553,
      "val_kl": 0.20230784228921297,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.60617709159851,
      "ms_per_step": 67.78561182258542,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1512.2,
      "mem_peak_rss_mb": 1512.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 29,
      "train_kl": 0.15004019580843034,
      "val_kl": 0.27456785127115396,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.640140056610107,
      "ms_per_step": 67.87917370966971,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1536.1,
      "mem_peak_rss_mb": 1536.1,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 30,
      "train_kl": 0.16867690923374876,
      "val_kl": 0.2331758769977489,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.685916900634766,
      "ms_per_step": 68.00528071800211,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1560.5,
      "mem_peak_rss_mb": 1560.5,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 31,
      "train_kl": 0.18590087626262802,
      "val_kl": 0.3063654741131647,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.709025859832764,
      "ms_per_step": 68.06894176262469,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1584.2,
      "mem_peak_rss_mb": 1584.2,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 32,
      "train_kl": 0.22371250526471573,
      "val_kl": 0.35072240570160557,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.72417402267456,
      "ms_per_step": 68.11067223877289,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1608.4,
      "mem_peak_rss_mb": 1608.4,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 33,
      "train_kl": 0.2520858696341186,
      "val_kl": 0.3100765268608162,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.78094792366028,
      "ms_per_step": 68.26707416986302,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1632.3,
      "mem_peak_rss_mb": 1632.3,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    },
    {
      "epoch": 34,
      "train_kl": 0.33079001500422633,
      "val_kl": 0.5579320314067369,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.709063291549683,
      "ms_per_step": 68.06904488030216,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15607307468656326,
      "best_epoch": 9,
      "mem_rss_mb": 1659.7,
      "mem_peak_rss_mb": 1659.7,
      "mem_mps_allocated_mb": 32.0,
      "mem_mps_driver_mb": 1179.2
    }
  ],
  "duration_seconds": 852.099457025528,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1660 MB; peak mps_driver_allocated 1179 MB"
  },
  "model": {
    "name": "autoformer[plain](enc_in=10)",
    "params_total": 469552,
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
    "teacher": null
  },
  "teacher": null,
  "run_id": "mh_autoformer_10f_plain_s44",
  "arch": "autoformer",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_autoformer_10f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 10f (HiC) seed 44: best val(chr6) KL 0.15607 at epoch 9 (34/150 epochs run, cap_binding=False); test(chr9) KL 0.17872, Sp 0.8000. reload_delta=0.00e+00

