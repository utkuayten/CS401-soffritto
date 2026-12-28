# Run mh_patchtst_10f_plain_s44

- **created_at:** 2026-12-24T06:01:47+03:00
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
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=100 patience=20 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode plain --seed 44 --device mps --run_id mh_patchtst_10f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.43708 | 0.27382 | nan | 68.0 | 187.3 |
| 2 | 0.22413 | 0.15718 | nan | 68.0 | 187.4 |
| 3 | 0.12688 | 0.09759 | nan | 68.5 | 188.7 |
| 4 | 0.10178 | 0.09506 | nan | 69.1 | 190.3 |
| 5 | 0.09633 | 0.08703 | nan | 69.5 | 191.4 |
| 6 | 0.09386 | 0.08401 | nan | 69.7 | 192.0 |
| 7 | 0.09290 | 0.08369 | nan | 70.0 | 192.7 |
| 8 | 0.09116 | 0.09046 | nan | 70.1 | 193.1 |
| 9 | 0.09110 | 0.08680 | nan | 70.4 | 193.8 |
| 10 | 0.09007 | 0.08609 | nan | 70.6 | 194.6 |
| 11 | 0.09015 | 0.08497 | nan | 71.1 | 195.7 |
| 12 | 0.08985 | 0.08716 | nan | 71.4 | 196.7 |
| 13 | 0.08908 | 0.09012 | nan | 72.1 | 198.7 |
| 14 | 0.08878 | 0.08602 | nan | 73.0 | 201.0 |
| 15 | 0.08856 | 0.08456 | nan | 73.3 | 202.0 |
| 16 | 0.08914 | 0.08552 | nan | 73.6 | 202.8 |
| 17 | 0.08839 | 0.09441 | nan | 73.8 | 203.3 |
| 18 | 0.08845 | 0.08771 | nan | 74.0 | 203.8 |
| 19 | 0.08740 | 0.08599 | nan | 74.1 | 204.2 |
| 20 | 0.08779 | 0.08513 | nan | 74.2 | 204.5 |
| 21 | 0.08717 | 0.08722 | nan | 74.6 | 205.4 |
| 22 | 0.08706 | 0.09112 | nan | 74.9 | 206.5 |
| 23 | 0.08753 | 0.08867 | nan | 75.3 | 207.3 |
| 24 | 0.08814 | 0.08739 | nan | 75.4 | 207.8 |
| 25 | 0.08807 | 0.08976 | nan | 75.7 | 208.5 |
| 26 | 0.08711 | 0.08713 | nan | 76.0 | 209.4 |
| 27 | 0.08759 | 0.08659 | nan | 76.5 | 210.7 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.08369184563167145,
    "best_epoch": 7,
    "epochs_run": 27,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0836917602376143,
      "MAE": 0.014973946530254977,
      "MSE": 0.0005210996198803558,
      "RMSE": 0.022827606529821645,
      "SpearmanR": 0.8758172394075985,
      "Wasserstein": 0.6340757462075216,
      "KSstat": 0.3047771903323263,
      "KL_batchmean_rows": 0.08369184563167145
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.08658026228273366,
      "MAE": 0.014753714666600422,
      "MSE": 0.0005062095480568744,
      "RMSE": 0.022499101049972516,
      "SpearmanR": 0.8511306370513401,
      "Wasserstein": 0.6311849278925815,
      "KSstat": 0.29520603130755063,
      "KL_batchmean_rows": 0.08658034608289462
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.4370764511183274,
      "val_kl": 0.27381611561847236,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.00449991226196,
      "ms_per_step": 187.34022014397235,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.27381611561847236,
      "best_epoch": 1,
      "mem_rss_mb": 613.0,
      "mem_peak_rss_mb": 613.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.3
    },
    {
      "epoch": 2,
      "train_kl": 0.22413403206291935,
      "val_kl": 0.15718333541086432,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.0187451839447,
      "ms_per_step": 187.37946331665208,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.15718333541086432,
      "best_epoch": 2,
      "mem_rss_mb": 646.8,
      "mem_peak_rss_mb": 646.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 3,
      "train_kl": 0.1268801382914719,
      "val_kl": 0.09758738765543681,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 68.49853229522705,
      "ms_per_step": 188.7011908959423,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09758738765543681,
      "best_epoch": 3,
      "mem_rss_mb": 662.0,
      "mem_peak_rss_mb": 662.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 4,
      "train_kl": 0.1017823499671027,
      "val_kl": 0.09505531665421685,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.0898449420929,
      "ms_per_step": 190.3301513556278,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.09505531665421685,
      "best_epoch": 4,
      "mem_rss_mb": 677.4,
      "mem_peak_rss_mb": 677.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 5,
      "train_kl": 0.09632687063338671,
      "val_kl": 0.08702539201949658,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.48792004585266,
      "ms_per_step": 191.42677698582,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08702539201949658,
      "best_epoch": 5,
      "mem_rss_mb": 688.8,
      "mem_peak_rss_mb": 688.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 6,
      "train_kl": 0.09386169038117753,
      "val_kl": 0.08401025717352092,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.70620107650757,
      "ms_per_step": 192.0281021391393,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08401025717352092,
      "best_epoch": 6,
      "mem_rss_mb": 700.0,
      "mem_peak_rss_mb": 700.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 7,
      "train_kl": 0.09289651144470394,
      "val_kl": 0.08369184563167145,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 69.95277786254883,
      "ms_per_step": 192.70737703181496,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 712.8,
      "mem_peak_rss_mb": 712.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 8,
      "train_kl": 0.09116085559211815,
      "val_kl": 0.09045504140709822,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.08352780342102,
      "ms_per_step": 193.06756970639398,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 724.0,
      "mem_peak_rss_mb": 724.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 9,
      "train_kl": 0.09109739156711857,
      "val_kl": 0.08680021337872186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.3523359298706,
      "ms_per_step": 193.80808796107604,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 735.9,
      "mem_peak_rss_mb": 735.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 10,
      "train_kl": 0.0900724225628803,
      "val_kl": 0.08609063085112327,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 70.62580394744873,
      "ms_per_step": 194.56144338140146,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 749.2,
      "mem_peak_rss_mb": 749.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 11,
      "train_kl": 0.09014649208912179,
      "val_kl": 0.08497162830433456,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.05701875686646,
      "ms_per_step": 195.74936296657427,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 760.2,
      "mem_peak_rss_mb": 760.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 12,
      "train_kl": 0.08984908730448442,
      "val_kl": 0.08715577096737404,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 71.38674283027649,
      "ms_per_step": 196.65769374731815,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 772.0,
      "mem_peak_rss_mb": 772.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 13,
      "train_kl": 0.0890789171963027,
      "val_kl": 0.0901154349577751,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.14548683166504,
      "ms_per_step": 198.74789760789267,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 784.4,
      "mem_peak_rss_mb": 784.4,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 14,
      "train_kl": 0.08877553341309886,
      "val_kl": 0.08601911363284753,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 72.96551084518433,
      "ms_per_step": 201.00691692888245,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 794.8,
      "mem_peak_rss_mb": 794.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 15,
      "train_kl": 0.08855738946475274,
      "val_kl": 0.08456300695136955,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.3279550075531,
      "ms_per_step": 202.00538569573857,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 806.3,
      "mem_peak_rss_mb": 806.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 16,
      "train_kl": 0.08914105347857988,
      "val_kl": 0.08552308169016305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.60823607444763,
      "ms_per_step": 202.77750984696317,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 818.1,
      "mem_peak_rss_mb": 818.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 17,
      "train_kl": 0.08838634258623622,
      "val_kl": 0.09441397067643365,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.81467795372009,
      "ms_per_step": 203.3462202581821,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 829.6,
      "mem_peak_rss_mb": 829.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 18,
      "train_kl": 0.08844929266484973,
      "val_kl": 0.08770849164519065,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 73.98925614356995,
      "ms_per_step": 203.827151910661,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 841.3,
      "mem_peak_rss_mb": 841.3,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 19,
      "train_kl": 0.08739602235312632,
      "val_kl": 0.08599288168270422,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.121661901474,
      "ms_per_step": 204.19190606466665,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 853.0,
      "mem_peak_rss_mb": 853.0,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 20,
      "train_kl": 0.08778817535021417,
      "val_kl": 0.08513428783128629,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.23689603805542,
      "ms_per_step": 204.5093554767367,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 864.6,
      "mem_peak_rss_mb": 864.6,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 21,
      "train_kl": 0.08716612668405223,
      "val_kl": 0.0872177963890698,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.55457091331482,
      "ms_per_step": 205.3844928741455,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 876.1,
      "mem_peak_rss_mb": 876.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 22,
      "train_kl": 0.08706345049967122,
      "val_kl": 0.09111924272289448,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 74.9457221031189,
      "ms_per_step": 206.46204436120908,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 887.8,
      "mem_peak_rss_mb": 887.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 23,
      "train_kl": 0.08753184076224148,
      "val_kl": 0.08867278718516186,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.26135897636414,
      "ms_per_step": 207.33156742800037,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 899.1,
      "mem_peak_rss_mb": 899.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 24,
      "train_kl": 0.08813899581015275,
      "val_kl": 0.08739192406576565,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.43806505203247,
      "ms_per_step": 207.81836102488285,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 910.9,
      "mem_peak_rss_mb": 910.9,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 25,
      "train_kl": 0.08806896406756945,
      "val_kl": 0.08975795114868718,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 75.70250582695007,
      "ms_per_step": 208.54684800812691,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 923.2,
      "mem_peak_rss_mb": 923.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 26,
      "train_kl": 0.08711144997232874,
      "val_kl": 0.08712880172038007,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.01340794563293,
      "ms_per_step": 209.40332767391993,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 934.5,
      "mem_peak_rss_mb": 934.5,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    },
    {
      "epoch": 27,
      "train_kl": 0.08759194620713058,
      "val_kl": 0.08658684603757369,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 76.49676966667175,
      "ms_per_step": 210.73490266300757,
      "steps": 363,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.08369184563167145,
      "best_epoch": 7,
      "mem_rss_mb": 946.8,
      "mem_peak_rss_mb": 946.8,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.6
    }
  ],
  "duration_seconds": 1995.753555059433,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 947 MB; peak mps_driver_allocated 1229 MB"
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
  "run_id": "mh_patchtst_10f_plain_s44",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_patchtst_10f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 10f (HiC) seed 44: best val(chr6) KL 0.08369 at epoch 7 (27/100 epochs run, cap_binding=False); test(chr9) KL 0.08658, Sp 0.8511. reload_delta=0.00e+00

