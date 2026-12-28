# Run mh_patchtst_10f_plain_s42

- **created_at:** 2026-12-23T15:16:01+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_patchtst_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.44090 | 0.29227 | nan | 65.0 | 179.0 |
| 2 | 0.23909 | 0.16965 | nan | 64.9 | 178.7 |
| 3 | 0.13788 | 0.11218 | nan | 65.0 | 179.0 |
| 4 | 0.10427 | 0.09307 | nan | 65.1 | 179.2 |
| 5 | 0.09726 | 0.08760 | nan | 65.2 | 179.6 |
| 6 | 0.09562 | 0.08746 | nan | 65.5 | 180.5 |
| 7 | 0.09447 | 0.08569 | nan | 65.8 | 181.2 |
| 8 | 0.09210 | 0.08483 | nan | 66.3 | 182.6 |
| 9 | 0.09155 | 0.08713 | nan | 66.5 | 183.1 |
| 10 | 0.09202 | 0.08469 | nan | 66.9 | 184.3 |
| 11 | 0.09061 | 0.08362 | nan | 67.3 | 185.4 |
| 12 | 0.09064 | 0.08543 | nan | 67.7 | 186.6 |
| 13 | 0.09035 | 0.08690 | nan | 68.0 | 187.3 |
| 14 | 0.08977 | 0.08722 | nan | 68.2 | 187.9 |
| 15 | 0.08998 | 0.08566 | nan | 68.4 | 188.4 |
| 16 | 0.08930 | 0.08999 | nan | 68.7 | 189.3 |
| 17 | 0.08890 | 0.08424 | nan | 68.8 | 189.5 |
| 18 | 0.08842 | 0.08758 | nan | 69.1 | 190.3 |
| 19 | 0.08880 | 0.08619 | nan | 69.4 | 191.3 |
| 20 | 0.08845 | 0.08334 | nan | 69.7 | 192.0 |
| 21 | 0.08839 | 0.08422 | nan | 67.9 | 187.1 |
| 22 | 0.08807 | 0.08716 | nan | 63.4 | 174.6 |
| 23 | 0.08786 | 0.08350 | nan | 63.6 | 175.3 |
| 24 | 0.08788 | 0.08975 | nan | 63.8 | 175.7 |
| 25 | 0.08744 | 0.08819 | nan | 63.9 | 176.1 |
| 26 | 0.08770 | 0.08663 | nan | 64.0 | 176.3 |
| 27 | 0.08672 | 0.08578 | nan | 64.0 | 176.4 |
| 28 | 0.08728 | 0.08765 | nan | 64.2 | 176.8 |
| 29 | 0.08731 | 0.08658 | nan | 64.6 | 177.9 |
| 30 | 0.08761 | 0.09004 | nan | 64.8 | 178.5 |
| 31 | 0.08674 | 0.08865 | nan | 65.0 | 179.0 |
| 32 | 0.08697 | 0.08668 | nan | 65.1 | 179.3 |
| 33 | 0.08639 | 0.08786 | nan | 65.2 | 179.5 |
| 34 | 0.08686 | 0.08282 | nan | 65.2 | 179.7 |
| 35 | 0.08631 | 0.08533 | nan | 65.4 | 180.2 |
| 36 | 0.08644 | 0.08329 | nan | 65.7 | 180.9 |
| 37 | 0.08624 | 0.08528 | nan | 66.3 | 182.5 |
| 38 | 0.08664 | 0.08236 | nan | 66.6 | 183.5 |
| 39 | 0.08602 | 0.08408 | nan | 66.9 | 184.3 |
| 40 | 0.08600 | 0.08333 | nan | 67.3 | 185.3 |
| 41 | 0.08610 | 0.08223 | nan | 67.7 | 186.4 |
| 42 | 0.08601 | 0.08346 | nan | 68.0 | 187.2 |
| 43 | 0.08572 | 0.08678 | nan | 68.2 | 187.9 |
| 44 | 0.08640 | 0.08493 | nan | 68.5 | 188.7 |
| 45 | 0.08557 | 0.08794 | nan | 68.6 | 189.1 |
| 46 | 0.08590 | 0.08471 | nan | 68.8 | 189.6 |
| 47 | 0.08557 | 0.08126 | nan | 65.3 | 180.0 |
| 48 | 0.08555 | 0.08198 | nan | 63.6 | 175.1 |
| 49 | 0.08545 | 0.08385 | nan | 63.7 | 175.6 |
| 50 | 0.08559 | 0.08455 | nan | 63.9 | 176.0 |
| 51 | 0.08556 | 0.09251 | nan | 64.0 | 176.3 |
| 52 | 0.08508 | 0.08687 | nan | 64.1 | 176.5 |
| 53 | 0.08522 | 0.08701 | nan | 64.2 | 176.7 |
| 54 | 0.08482 | 0.08546 | nan | 64.5 | 177.6 |
| 55 | 0.08490 | 0.08473 | nan | 64.7 | 178.4 |
| 56 | 0.08508 | 0.08889 | nan | 64.9 | 178.7 |
| 57 | 0.08449 | 0.08884 | nan | 65.1 | 179.2 |
| 58 | 0.08487 | 0.08600 | nan | 63.9 | 175.9 |
| 59 | 0.08426 | 0.08443 | nan | 63.6 | 175.2 |
| 60 | 0.08419 | 0.08403 | nan | 63.8 | 175.7 |
| 61 | 0.08452 | 0.08518 | nan | 63.9 | 176.2 |
| 62 | 0.08436 | 0.08375 | nan | 64.0 | 176.3 |
| 63 | 0.08428 | 0.08222 | nan | 64.2 | 176.7 |
| 64 | 0.08457 | 0.08241 | nan | 64.3 | 177.1 |
| 65 | 0.08388 | 0.08844 | nan | 64.5 | 177.8 |
| 66 | 0.08472 | 0.08678 | nan | 64.8 | 178.5 |
| 67 | 0.08389 | 0.08781 | nan | 64.9 | 178.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08125966625271247,
    "best_epoch": 47,
    "epochs_run": 67,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.08125958060350343,
      "MAE": 0.01471182059519077,
      "MSE": 0.0005204993664095277,
      "RMSE": 0.02281445520737955,
      "SpearmanR": 0.8811613543254807,
      "Wasserstein": 0.6211066447692782,
      "KSstat": 0.304059667673716,
      "KL_batchmean_rows": 0.08125966625271247
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08420754673224143,
      "MAE": 0.014718939925738065,
      "MSE": 0.0004908003758470414,
      "RMSE": 0.02215401489227272,
      "SpearmanR": 0.8548115698844037,
      "Wasserstein": 0.626072679554531,
      "KSstat": 0.2971052025782689,
      "KL_batchmean_rows": 0.08420763094780853
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.44090310272763256,
      "val_kl": 0.2922714631002835,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.97848916053772,
      "ms_per_step": 179.00410237062732,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.2922714631002835,
      "best_epoch": 1,
      "mem_rss_mb": 613.4,
      "mem_peak_rss_mb": 613.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.3
    },
    {
      "epoch": 2,
      "train_kl": 0.23909253214509035,
      "val_kl": 0.1696516489334337,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.87488579750061,
      "ms_per_step": 178.71869365702648,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.1696516489334337,
      "best_epoch": 2,
      "mem_rss_mb": 645.6,
      "mem_peak_rss_mb": 645.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 3,
      "train_kl": 0.13788036815309,
      "val_kl": 0.11218147450703508,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.97148275375366,
      "ms_per_step": 178.98480097452799,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.11218147450703508,
      "best_epoch": 3,
      "mem_rss_mb": 657.0,
      "mem_peak_rss_mb": 657.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 4,
      "train_kl": 0.10426798967783116,
      "val_kl": 0.09307048630498327,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.06551599502563,
      "ms_per_step": 179.24384571632407,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09307048630498327,
      "best_epoch": 4,
      "mem_rss_mb": 670.9,
      "mem_peak_rss_mb": 670.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 5,
      "train_kl": 0.09726059933503468,
      "val_kl": 0.08759701864236791,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.1807279586792,
      "ms_per_step": 179.5612340459482,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08759701864236791,
      "best_epoch": 5,
      "mem_rss_mb": 684.3,
      "mem_peak_rss_mb": 684.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 6,
      "train_kl": 0.09561873219147858,
      "val_kl": 0.08745501379952329,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.51026105880737,
      "ms_per_step": 180.4690387294969,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08745501379952329,
      "best_epoch": 6,
      "mem_rss_mb": 697.1,
      "mem_peak_rss_mb": 697.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 7,
      "train_kl": 0.09446692273800696,
      "val_kl": 0.08568521511158554,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.77474999427795,
      "ms_per_step": 181.19765838644065,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08568521511158554,
      "best_epoch": 7,
      "mem_rss_mb": 709.1,
      "mem_peak_rss_mb": 709.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 8,
      "train_kl": 0.09210460844447134,
      "val_kl": 0.08483193273630747,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.28940606117249,
      "ms_per_step": 182.61544369469004,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08483193273630747,
      "best_epoch": 8,
      "mem_rss_mb": 720.4,
      "mem_peak_rss_mb": 720.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 9,
      "train_kl": 0.09154962898121721,
      "val_kl": 0.0871343088294084,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.48144006729126,
      "ms_per_step": 183.1444629952927,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08483193273630747,
      "best_epoch": 8,
      "mem_rss_mb": 732.8,
      "mem_peak_rss_mb": 732.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 10,
      "train_kl": 0.09201779134427877,
      "val_kl": 0.08469455739162479,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.89332103729248,
      "ms_per_step": 184.27912131485533,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08469455739162479,
      "best_epoch": 10,
      "mem_rss_mb": 743.8,
      "mem_peak_rss_mb": 743.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 11,
      "train_kl": 0.09060860589433964,
      "val_kl": 0.08362264575554886,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.31539392471313,
      "ms_per_step": 185.44185654190946,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 757.2,
      "mem_peak_rss_mb": 757.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 12,
      "train_kl": 0.09063744898013175,
      "val_kl": 0.08542646079625248,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.74142098426819,
      "ms_per_step": 186.61548480514654,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 768.5,
      "mem_peak_rss_mb": 768.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 13,
      "train_kl": 0.09034973194119687,
      "val_kl": 0.08690247535705567,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.97749900817871,
      "ms_per_step": 187.26583748809563,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 780.2,
      "mem_peak_rss_mb": 780.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 14,
      "train_kl": 0.08976687706452756,
      "val_kl": 0.08722158400313731,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.2218565940857,
      "ms_per_step": 187.93899888177876,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 792.3,
      "mem_peak_rss_mb": 792.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 15,
      "train_kl": 0.089981835879406,
      "val_kl": 0.08566418716914705,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.38945293426514,
      "ms_per_step": 188.4006967886092,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 803.2,
      "mem_peak_rss_mb": 803.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 16,
      "train_kl": 0.08929816592412874,
      "val_kl": 0.089993144090082,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.73276901245117,
      "ms_per_step": 189.3464711086809,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 815.0,
      "mem_peak_rss_mb": 815.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 17,
      "train_kl": 0.08889915332321294,
      "val_kl": 0.084235349378557,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.79115319252014,
      "ms_per_step": 189.50730907030342,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 826.7,
      "mem_peak_rss_mb": 826.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 18,
      "train_kl": 0.08842310081582425,
      "val_kl": 0.08757860105923655,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.07186579704285,
      "ms_per_step": 190.28062203042106,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 837.9,
      "mem_peak_rss_mb": 837.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 19,
      "train_kl": 0.08879617788410712,
      "val_kl": 0.08619232984467935,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.43224787712097,
      "ms_per_step": 191.27341012980983,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08362264575554886,
      "best_epoch": 11,
      "mem_rss_mb": 849.6,
      "mem_peak_rss_mb": 849.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 20,
      "train_kl": 0.08845203893243773,
      "val_kl": 0.08334199078493608,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.7091588973999,
      "ms_per_step": 192.03625040606033,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 861.4,
      "mem_peak_rss_mb": 861.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 21,
      "train_kl": 0.08838604111480976,
      "val_kl": 0.0842233132019504,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.91687607765198,
      "ms_per_step": 187.09883216984016,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 873.0,
      "mem_peak_rss_mb": 873.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 22,
      "train_kl": 0.0880666782068648,
      "val_kl": 0.08716357654675257,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.39031505584717,
      "ms_per_step": 174.6289670959977,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 884.9,
      "mem_peak_rss_mb": 884.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 23,
      "train_kl": 0.08786335041536115,
      "val_kl": 0.0834958953799798,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.64876580238342,
      "ms_per_step": 175.3409526236458,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 897.3,
      "mem_peak_rss_mb": 897.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 24,
      "train_kl": 0.08787582072714144,
      "val_kl": 0.08974587535570035,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.7717981338501,
      "ms_per_step": 175.6798846662537,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 908.6,
      "mem_peak_rss_mb": 908.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 25,
      "train_kl": 0.08743748485467322,
      "val_kl": 0.08818502094810463,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.92325520515442,
      "ms_per_step": 176.0971217772849,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 920.1,
      "mem_peak_rss_mb": 920.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 26,
      "train_kl": 0.0877010882844938,
      "val_kl": 0.08663403289195634,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.98622107505798,
      "ms_per_step": 176.27058147398893,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 932.5,
      "mem_peak_rss_mb": 932.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08672232267038882,
      "val_kl": 0.08577690671938064,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.03332591056824,
      "ms_per_step": 176.40034686106952,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 943.4,
      "mem_peak_rss_mb": 943.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 28,
      "train_kl": 0.0872763497524025,
      "val_kl": 0.087652954666276,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.18041014671326,
      "ms_per_step": 176.8055375942514,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 955.5,
      "mem_peak_rss_mb": 955.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 29,
      "train_kl": 0.08731211827600954,
      "val_kl": 0.08658092533353592,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.5880331993103,
      "ms_per_step": 177.9284661138025,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 967.3,
      "mem_peak_rss_mb": 967.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 30,
      "train_kl": 0.08761079303571344,
      "val_kl": 0.09004020316363101,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.80988907814026,
      "ms_per_step": 178.53963933371972,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 978.7,
      "mem_peak_rss_mb": 978.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 31,
      "train_kl": 0.08674024367710119,
      "val_kl": 0.08865255819706758,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.96205019950867,
      "ms_per_step": 178.9588159766079,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 990.4,
      "mem_peak_rss_mb": 990.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 32,
      "train_kl": 0.08696830354774622,
      "val_kl": 0.08668202014127888,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.07531905174255,
      "ms_per_step": 179.27085138221088,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 1002.9,
      "mem_peak_rss_mb": 1002.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 33,
      "train_kl": 0.08638912295671206,
      "val_kl": 0.08786366569311597,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.15507197380066,
      "ms_per_step": 179.49055640165471,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08334199078493608,
      "best_epoch": 20,
      "mem_rss_mb": 1014.3,
      "mem_peak_rss_mb": 1014.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 34,
      "train_kl": 0.08685605716442601,
      "val_kl": 0.08282017261240057,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.23596596717834,
      "ms_per_step": 179.71340486825991,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08282017261240057,
      "best_epoch": 34,
      "mem_rss_mb": 1026.8,
      "mem_peak_rss_mb": 1026.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 35,
      "train_kl": 0.08631035383821518,
      "val_kl": 0.08533099785312065,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.39450812339783,
      "ms_per_step": 180.15016011955325,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08282017261240057,
      "best_epoch": 34,
      "mem_rss_mb": 1039.2,
      "mem_peak_rss_mb": 1039.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 36,
      "train_kl": 0.08643713371812804,
      "val_kl": 0.08329363431094997,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.67197799682617,
      "ms_per_step": 180.91453993616025,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08282017261240057,
      "best_epoch": 34,
      "mem_rss_mb": 1050.9,
      "mem_peak_rss_mb": 1050.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 37,
      "train_kl": 0.08623732879922082,
      "val_kl": 0.08527761946271914,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.25523591041565,
      "ms_per_step": 182.521311047977,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08282017261240057,
      "best_epoch": 34,
      "mem_rss_mb": 1063.6,
      "mem_peak_rss_mb": 1063.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 38,
      "train_kl": 0.08663791223087915,
      "val_kl": 0.08236194751774076,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.5966260433197,
      "ms_per_step": 183.4617797336631,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08236194751774076,
      "best_epoch": 38,
      "mem_rss_mb": 1075.9,
      "mem_peak_rss_mb": 1075.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 39,
      "train_kl": 0.0860161850275087,
      "val_kl": 0.08408022488712184,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 66.88660192489624,
      "ms_per_step": 184.26061136335053,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08236194751774076,
      "best_epoch": 38,
      "mem_rss_mb": 1088.7,
      "mem_peak_rss_mb": 1088.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 40,
      "train_kl": 0.08600121907910369,
      "val_kl": 0.08332524213185843,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.25576090812683,
      "ms_per_step": 185.27757825930257,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08236194751774076,
      "best_epoch": 38,
      "mem_rss_mb": 1100.1,
      "mem_peak_rss_mb": 1100.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 41,
      "train_kl": 0.08609662902831375,
      "val_kl": 0.08222996705968574,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.65152382850647,
      "ms_per_step": 186.36783423830983,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1111.7,
      "mem_peak_rss_mb": 1111.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 42,
      "train_kl": 0.08601058461285163,
      "val_kl": 0.08346197540306252,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 67.95184803009033,
      "ms_per_step": 187.19517363661248,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1124.7,
      "mem_peak_rss_mb": 1124.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 43,
      "train_kl": 0.08572480450935929,
      "val_kl": 0.08677952484061711,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.19907212257385,
      "ms_per_step": 187.87623174262768,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1137.0,
      "mem_peak_rss_mb": 1137.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 44,
      "train_kl": 0.08640170895774174,
      "val_kl": 0.08493464086711226,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.51543807983398,
      "ms_per_step": 188.7477633053278,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1149.7,
      "mem_peak_rss_mb": 1149.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 45,
      "train_kl": 0.08556798266724122,
      "val_kl": 0.08793777468701504,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.63059711456299,
      "ms_per_step": 189.0650058252424,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1160.5,
      "mem_peak_rss_mb": 1160.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 46,
      "train_kl": 0.08589549243614365,
      "val_kl": 0.0847063361337898,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.8207597732544,
      "ms_per_step": 189.58886989877243,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08222996705968574,
      "best_epoch": 41,
      "mem_rss_mb": 1171.3,
      "mem_peak_rss_mb": 1171.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 47,
      "train_kl": 0.08556652348232006,
      "val_kl": 0.08125966625271247,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.3300371170044,
      "ms_per_step": 179.97255404133443,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1184.0,
      "mem_peak_rss_mb": 1184.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 48,
      "train_kl": 0.08555462717312098,
      "val_kl": 0.0819790952515386,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.55573391914368,
      "ms_per_step": 175.08466644392198,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1195.6,
      "mem_peak_rss_mb": 1195.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 49,
      "train_kl": 0.08544835241988671,
      "val_kl": 0.08385222541601636,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.72870922088623,
      "ms_per_step": 175.56118242668384,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1207.4,
      "mem_peak_rss_mb": 1207.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 50,
      "train_kl": 0.08558758908559468,
      "val_kl": 0.08455452774946784,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.879151821136475,
      "ms_per_step": 175.97562485161563,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1219.1,
      "mem_peak_rss_mb": 1219.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 51,
      "train_kl": 0.08555916232921532,
      "val_kl": 0.09250851498629752,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.98496890068054,
      "ms_per_step": 176.26713195779763,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1230.2,
      "mem_peak_rss_mb": 1230.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 52,
      "train_kl": 0.0850779635231357,
      "val_kl": 0.08686883038984684,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.06272101402283,
      "ms_per_step": 176.4813251075009,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1241.5,
      "mem_peak_rss_mb": 1241.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 53,
      "train_kl": 0.08522419366708472,
      "val_kl": 0.08700880269629718,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.1567919254303,
      "ms_per_step": 176.74047362377493,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1252.7,
      "mem_peak_rss_mb": 1252.7,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 54,
      "train_kl": 0.08482057422645821,
      "val_kl": 0.0854555197712878,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.48006987571716,
      "ms_per_step": 177.63104648957895,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1263.8,
      "mem_peak_rss_mb": 1263.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 55,
      "train_kl": 0.08489623101371707,
      "val_kl": 0.08472716325719551,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.74783301353455,
      "ms_per_step": 178.36868598769848,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1275.5,
      "mem_peak_rss_mb": 1275.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 56,
      "train_kl": 0.08508305912503855,
      "val_kl": 0.0888898463407672,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.8709671497345,
      "ms_per_step": 178.70789848411707,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1287.4,
      "mem_peak_rss_mb": 1287.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 57,
      "train_kl": 0.08449346446958127,
      "val_kl": 0.08883955500277148,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 65.06215405464172,
      "ms_per_step": 179.23458417256674,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1298.5,
      "mem_peak_rss_mb": 1298.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 58,
      "train_kl": 0.0848731471035763,
      "val_kl": 0.08600112635563507,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.861968994140625,
      "ms_per_step": 175.9282892400568,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1310.5,
      "mem_peak_rss_mb": 1310.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 59,
      "train_kl": 0.08425783005750868,
      "val_kl": 0.08443079715048799,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.61468982696533,
      "ms_per_step": 175.24707941312764,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1322.5,
      "mem_peak_rss_mb": 1322.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 60,
      "train_kl": 0.08418738185210005,
      "val_kl": 0.08403312086698872,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.78731679916382,
      "ms_per_step": 175.72263581036864,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1333.8,
      "mem_peak_rss_mb": 1333.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 61,
      "train_kl": 0.08451899017923134,
      "val_kl": 0.08517794969218735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 63.94590497016907,
      "ms_per_step": 176.1595178241572,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1345.4,
      "mem_peak_rss_mb": 1345.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 62,
      "train_kl": 0.08435586080488751,
      "val_kl": 0.08374626269153237,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.01184177398682,
      "ms_per_step": 176.34116191180942,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1357.2,
      "mem_peak_rss_mb": 1357.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 63,
      "train_kl": 0.08428029102316902,
      "val_kl": 0.08221970713750834,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.155935049057,
      "ms_per_step": 176.73811308280168,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1368.4,
      "mem_peak_rss_mb": 1368.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 64,
      "train_kl": 0.08457048679637844,
      "val_kl": 0.08240589504875806,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.27993679046631,
      "ms_per_step": 177.07971567621573,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1380.6,
      "mem_peak_rss_mb": 1380.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 65,
      "train_kl": 0.08388068735312168,
      "val_kl": 0.08844017622334,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.53185677528381,
      "ms_per_step": 177.7737101247488,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1392.2,
      "mem_peak_rss_mb": 1392.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 66,
      "train_kl": 0.08471930025981805,
      "val_kl": 0.08677555441496235,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.79234600067139,
      "ms_per_step": 178.49131129661538,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1403.6,
      "mem_peak_rss_mb": 1403.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 67,
      "train_kl": 0.08389094125058696,
      "val_kl": 0.08781226264746167,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 64.93047666549683,
      "ms_per_step": 178.8718365440684,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08125966625271247,
      "best_epoch": 47,
      "mem_rss_mb": 1415.5,
      "mem_peak_rss_mb": 1415.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    }
  ],
  "duration_seconds": 4491.912250757217,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1416 MB; peak mps_driver_allocated 1229 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=10)",
    "params_total": 601062,
    "params_trainable": 601058,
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
  "run_id": "mh_patchtst_10f_plain_s42",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 10f (HiC) seed 42: best val(chr6) KL 0.08126 at epoch 47 (67/100 epochs run, cap_binding=False); test(chr9) KL 0.08421, Sp 0.8548. reload_delta=0.00e+00

