# Run mh_patchtst_9f_plain_s42

- **created_at:** 2026-12-23T12:53:19+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=42
- device: mps ()
- code: commit 614fd413a925a5ee3946ccd65ee801742c759784 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode plain --seed 42 --device mps --run_id mh_patchtst_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed42`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.39253 | 0.26756 | nan | 61.9 | 170.5 |
| 2 | 0.21887 | 0.16340 | nan | 61.7 | 170.1 |
| 3 | 0.13505 | 0.10983 | nan | 61.9 | 170.5 |
| 4 | 0.10567 | 0.09338 | nan | 62.0 | 170.9 |
| 5 | 0.09863 | 0.09070 | nan | 62.3 | 171.5 |
| 6 | 0.09779 | 0.08813 | nan | 62.6 | 172.5 |
| 7 | 0.09562 | 0.08798 | nan | 60.6 | 167.1 |
| 8 | 0.09483 | 0.08511 | nan | 57.6 | 158.8 |
| 9 | 0.09352 | 0.08883 | nan | 57.8 | 159.3 |
| 10 | 0.09381 | 0.08543 | nan | 57.9 | 159.5 |
| 11 | 0.09170 | 0.08386 | nan | 58.0 | 159.8 |
| 12 | 0.09137 | 0.08687 | nan | 58.2 | 160.4 |
| 13 | 0.09105 | 0.09063 | nan | 58.3 | 160.5 |
| 14 | 0.09093 | 0.08629 | nan | 58.4 | 160.8 |
| 15 | 0.09109 | 0.08349 | nan | 58.6 | 161.5 |
| 16 | 0.09135 | 0.08924 | nan | 58.7 | 161.8 |
| 17 | 0.09049 | 0.08452 | nan | 58.8 | 162.0 |
| 18 | 0.08913 | 0.08762 | nan | 58.8 | 162.1 |
| 19 | 0.08978 | 0.08727 | nan | 58.9 | 162.2 |
| 20 | 0.08982 | 0.08503 | nan | 58.8 | 162.1 |
| 21 | 0.08999 | 0.08845 | nan | 58.9 | 162.3 |
| 22 | 0.08921 | 0.08929 | nan | 59.2 | 163.2 |
| 23 | 0.08944 | 0.08420 | nan | 59.5 | 163.9 |
| 24 | 0.08810 | 0.08928 | nan | 59.9 | 165.0 |
| 25 | 0.08880 | 0.08581 | nan | 60.3 | 166.0 |
| 26 | 0.08834 | 0.08677 | nan | 60.5 | 166.8 |
| 27 | 0.08777 | 0.08697 | nan | 60.9 | 167.7 |
| 28 | 0.08838 | 0.08978 | nan | 61.2 | 168.5 |
| 29 | 0.08804 | 0.08907 | nan | 61.6 | 169.6 |
| 30 | 0.08765 | 0.08888 | nan | 61.7 | 170.0 |
| 31 | 0.08806 | 0.09300 | nan | 61.9 | 170.4 |
| 32 | 0.08772 | 0.08745 | nan | 62.1 | 171.0 |
| 33 | 0.08761 | 0.09032 | nan | 62.2 | 171.3 |
| 34 | 0.08764 | 0.08484 | nan | 58.3 | 160.6 |
| 35 | 0.08763 | 0.08644 | nan | 57.7 | 158.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08348752047720272,
    "best_epoch": 15,
    "epochs_run": 35,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.08348743473894392,
      "MAE": 0.014869218965014934,
      "MSE": 0.0005249200455551968,
      "RMSE": 0.022911133659319367,
      "SpearmanR": 0.8774717116960631,
      "Wasserstein": 0.6357860394711768,
      "KSstat": 0.30547583081570995,
      "KL_batchmean_rows": 0.08348752047720272
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.0864114252097653,
      "MAE": 0.014738347126749722,
      "MSE": 0.0005008786851398936,
      "RMSE": 0.02238031914740926,
      "SpearmanR": 0.8513772611971933,
      "Wasserstein": 0.6322740114284029,
      "KSstat": 0.2968462246777164,
      "KL_batchmean_rows": 0.08641151126137975
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.39253183419382603,
      "val_kl": 0.26755772386072624,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.89743399620056,
      "ms_per_step": 170.51634709697123,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.26755772386072624,
      "best_epoch": 1,
      "mem_rss_mb": 620.8,
      "mem_peak_rss_mb": 620.8,
      "mem_mps_allocated_mb": 11.3,
      "mem_mps_driver_mb": 1196.3
    },
    {
      "epoch": 2,
      "train_kl": 0.21886699147953476,
      "val_kl": 0.16340343152648373,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.7288613319397,
      "ms_per_step": 170.05195959212037,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.16340343152648373,
      "best_epoch": 2,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 3,
      "train_kl": 0.1350543817541159,
      "val_kl": 0.10982984329638525,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.900794982910156,
      "ms_per_step": 170.5256060135266,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.10982984329638525,
      "best_epoch": 3,
      "mem_rss_mb": 664.8,
      "mem_peak_rss_mb": 664.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 4,
      "train_kl": 0.10566941755451775,
      "val_kl": 0.09338309541569735,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.04977202415466,
      "ms_per_step": 170.93601108582553,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09338309541569735,
      "best_epoch": 4,
      "mem_rss_mb": 679.8,
      "mem_peak_rss_mb": 679.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 5,
      "train_kl": 0.0986311343952644,
      "val_kl": 0.09069728462357536,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.27017593383789,
      "ms_per_step": 171.543184390738,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09069728462357536,
      "best_epoch": 5,
      "mem_rss_mb": 691.2,
      "mem_peak_rss_mb": 691.2,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 6,
      "train_kl": 0.09779194916903808,
      "val_kl": 0.08812986457455914,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.61410999298096,
      "ms_per_step": 172.4906611376886,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08812986457455914,
      "best_epoch": 6,
      "mem_rss_mb": 702.6,
      "mem_peak_rss_mb": 702.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 7,
      "train_kl": 0.09562057511208799,
      "val_kl": 0.08797730794485963,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.649749994277954,
      "ms_per_step": 167.07920108616517,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08797730794485963,
      "best_epoch": 7,
      "mem_rss_mb": 714.8,
      "mem_peak_rss_mb": 714.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 8,
      "train_kl": 0.09483197795293877,
      "val_kl": 0.08510892672120984,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 57.635241985321045,
      "ms_per_step": 158.77477130942435,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08510892672120984,
      "best_epoch": 8,
      "mem_rss_mb": 727.6,
      "mem_peak_rss_mb": 727.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 9,
      "train_kl": 0.0935217942785954,
      "val_kl": 0.08882877891517478,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 57.818857192993164,
      "ms_per_step": 159.28059832780485,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08510892672120984,
      "best_epoch": 8,
      "mem_rss_mb": 740.3,
      "mem_peak_rss_mb": 740.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 10,
      "train_kl": 0.09381425549011914,
      "val_kl": 0.08542919418242763,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 57.896300077438354,
      "ms_per_step": 159.4939396072682,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08510892672120984,
      "best_epoch": 8,
      "mem_rss_mb": 751.8,
      "mem_peak_rss_mb": 751.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 11,
      "train_kl": 0.0916986030734275,
      "val_kl": 0.0838610886807168,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 57.99397110939026,
      "ms_per_step": 159.76300581099244,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0838610886807168,
      "best_epoch": 11,
      "mem_rss_mb": 763.4,
      "mem_peak_rss_mb": 763.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 12,
      "train_kl": 0.09137404730579413,
      "val_kl": 0.0868665018110477,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.21134376525879,
      "ms_per_step": 160.36182855443192,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0838610886807168,
      "best_epoch": 11,
      "mem_rss_mb": 774.7,
      "mem_peak_rss_mb": 774.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 13,
      "train_kl": 0.09105074580132796,
      "val_kl": 0.09062795221265349,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.266289949417114,
      "ms_per_step": 160.5131954529397,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0838610886807168,
      "best_epoch": 11,
      "mem_rss_mb": 786.5,
      "mem_peak_rss_mb": 786.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 14,
      "train_kl": 0.09092500709387225,
      "val_kl": 0.08628738639577999,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.37097382545471,
      "ms_per_step": 160.8015807863766,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.0838610886807168,
      "best_epoch": 11,
      "mem_rss_mb": 798.3,
      "mem_peak_rss_mb": 798.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 15,
      "train_kl": 0.09108617811491995,
      "val_kl": 0.08348752047720272,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.61275005340576,
      "ms_per_step": 161.4676310011178,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 809.6,
      "mem_peak_rss_mb": 809.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 16,
      "train_kl": 0.09135191409384252,
      "val_kl": 0.08924454346164115,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.72622895240784,
      "ms_per_step": 161.78024504795548,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 821.8,
      "mem_peak_rss_mb": 821.8,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 17,
      "train_kl": 0.09049193171101826,
      "val_kl": 0.08452418376311795,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.80699014663696,
      "ms_per_step": 162.00272767668585,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 832.9,
      "mem_peak_rss_mb": 832.9,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 18,
      "train_kl": 0.08913271851611859,
      "val_kl": 0.08762249168672591,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.843576192855835,
      "ms_per_step": 162.10351568279845,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 844.7,
      "mem_peak_rss_mb": 844.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 19,
      "train_kl": 0.08977904960964665,
      "val_kl": 0.08726792926154468,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.89443802833557,
      "ms_per_step": 162.24363093205392,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 856.3,
      "mem_peak_rss_mb": 856.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 20,
      "train_kl": 0.08981555367796874,
      "val_kl": 0.08502595619132512,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.82763075828552,
      "ms_per_step": 162.05958886580035,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 867.7,
      "mem_peak_rss_mb": 867.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 21,
      "train_kl": 0.0899931635327904,
      "val_kl": 0.08845408661487959,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.91100096702576,
      "ms_per_step": 162.28925886232992,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 879.3,
      "mem_peak_rss_mb": 879.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 22,
      "train_kl": 0.08921439240663505,
      "val_kl": 0.08929011497612806,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 59.22775602340698,
      "ms_per_step": 163.1618623234352,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 891.3,
      "mem_peak_rss_mb": 891.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 23,
      "train_kl": 0.08944180891040929,
      "val_kl": 0.08419706036317025,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 59.511488914489746,
      "ms_per_step": 163.94349563220317,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 902.6,
      "mem_peak_rss_mb": 902.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 24,
      "train_kl": 0.08810350553391721,
      "val_kl": 0.08927652871860839,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 59.894262075424194,
      "ms_per_step": 164.9979671499289,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 914.4,
      "mem_peak_rss_mb": 914.4,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 25,
      "train_kl": 0.0887985109010347,
      "val_kl": 0.08581165316601895,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.275810956954956,
      "ms_per_step": 166.0490659971211,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 926.5,
      "mem_peak_rss_mb": 926.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 26,
      "train_kl": 0.0883435127902622,
      "val_kl": 0.08676954309745857,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.53380727767944,
      "ms_per_step": 166.75979966302876,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 937.6,
      "mem_peak_rss_mb": 937.6,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08776960665611525,
      "val_kl": 0.08697438009555966,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 60.870542764663696,
      "ms_per_step": 167.68744563268237,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 949.5,
      "mem_peak_rss_mb": 949.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 28,
      "train_kl": 0.0883817587345428,
      "val_kl": 0.08977883013353607,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.1835401058197,
      "ms_per_step": 168.5496972612113,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 961.3,
      "mem_peak_rss_mb": 961.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 29,
      "train_kl": 0.08803965708564136,
      "val_kl": 0.08906541922301324,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.56341314315796,
      "ms_per_step": 169.59617945773542,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 972.7,
      "mem_peak_rss_mb": 972.7,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 30,
      "train_kl": 0.08765288871346098,
      "val_kl": 0.0888763978041911,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.72095203399658,
      "ms_per_step": 170.03017089255258,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 984.5,
      "mem_peak_rss_mb": 984.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 31,
      "train_kl": 0.0880633590142589,
      "val_kl": 0.09300170650655049,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 61.8683819770813,
      "ms_per_step": 170.43631398644985,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 996.3,
      "mem_peak_rss_mb": 996.3,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 32,
      "train_kl": 0.08771595498418677,
      "val_kl": 0.08744677229590286,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.05911707878113,
      "ms_per_step": 170.96175503796454,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 1007.5,
      "mem_peak_rss_mb": 1007.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 33,
      "train_kl": 0.0876080279672113,
      "val_kl": 0.090318783100278,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 62.183002948760986,
      "ms_per_step": 171.30303842633882,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 1019.1,
      "mem_peak_rss_mb": 1019.1,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 34,
      "train_kl": 0.08764093930604701,
      "val_kl": 0.08484168628911598,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 58.294188022613525,
      "ms_per_step": 160.59004964907308,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 1031.5,
      "mem_peak_rss_mb": 1031.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    },
    {
      "epoch": 35,
      "train_kl": 0.08763363005044375,
      "val_kl": 0.08644216946604749,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 57.696826219558716,
      "ms_per_step": 158.94442484726918,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08348752047720272,
      "best_epoch": 15,
      "mem_rss_mb": 1043.5,
      "mem_peak_rss_mb": 1043.5,
      "mem_mps_allocated_mb": 11.2,
      "mem_mps_driver_mb": 1196.6
    }
  ],
  "duration_seconds": 2142.5371367931366,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1044 MB; peak mps_driver_allocated 1197 MB"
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
  "run_id": "mh_patchtst_9f_plain_s42",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 9f (no HiC) seed 42: best val(chr6) KL 0.08349 at epoch 15 (35/100 epochs run, cap_binding=False); test(chr9) KL 0.08641, Sp 0.8514. reload_delta=0.00e+00

