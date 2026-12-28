# Run mh_itransformer_10f_teacher_s44

- **created_at:** 2026-12-24T02:51:06+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=150 patience=25 min_delta=1e-05 seed=44
- device: mps ()
- code: commit 2e5cd261bc0e1b9882badf7c0551b441c3141ffd branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --seed 44 --device mps --run_id mh_itransformer_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch suite seed44`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.14357 | 0.08233 | nan | 24.3 | 67.0 |
| 2 | 0.07048 | 0.07362 | nan | 23.6 | 65.0 |
| 3 | 0.06658 | 0.06789 | nan | 23.6 | 65.1 |
| 4 | 0.06361 | 0.06714 | nan | 23.7 | 65.2 |
| 5 | 0.06231 | 0.06977 | nan | 23.7 | 65.2 |
| 6 | 0.06097 | 0.06488 | nan | 23.7 | 65.3 |
| 7 | 0.06067 | 0.06715 | nan | 23.7 | 65.4 |
| 8 | 0.06012 | 0.06578 | nan | 23.8 | 65.5 |
| 9 | 0.05956 | 0.06461 | nan | 23.8 | 65.6 |
| 10 | 0.05975 | 0.06689 | nan | 23.8 | 65.7 |
| 11 | 0.05901 | 0.06412 | nan | 23.8 | 65.5 |
| 12 | 0.05872 | 0.06951 | nan | 23.9 | 65.8 |
| 13 | 0.05849 | 0.06637 | nan | 23.9 | 65.7 |
| 14 | 0.05847 | 0.06588 | nan | 23.9 | 65.7 |
| 15 | 0.05772 | 0.06499 | nan | 23.9 | 65.8 |
| 16 | 0.05711 | 0.06254 | nan | 23.8 | 65.7 |
| 17 | 0.05678 | 0.06254 | nan | 23.9 | 65.9 |
| 18 | 0.05699 | 0.06522 | nan | 24.0 | 66.2 |
| 19 | 0.05623 | 0.06215 | nan | 24.0 | 66.2 |
| 20 | 0.05593 | 0.06156 | nan | 24.0 | 66.2 |
| 21 | 0.05569 | 0.06314 | nan | 24.0 | 66.1 |
| 22 | 0.05572 | 0.06267 | nan | 24.1 | 66.3 |
| 23 | 0.05509 | 0.06067 | nan | 24.2 | 66.6 |
| 24 | 0.05509 | 0.06167 | nan | 24.2 | 66.7 |
| 25 | 0.05513 | 0.06258 | nan | 24.2 | 66.7 |
| 26 | 0.05459 | 0.06019 | nan | 24.2 | 66.7 |
| 27 | 0.05398 | 0.06213 | nan | 24.2 | 66.7 |
| 28 | 0.05437 | 0.06639 | nan | 24.2 | 66.7 |
| 29 | 0.05421 | 0.06191 | nan | 24.2 | 66.8 |
| 30 | 0.05401 | 0.06201 | nan | 24.2 | 66.7 |
| 31 | 0.05371 | 0.06028 | nan | 24.3 | 66.9 |
| 32 | 0.05324 | 0.06102 | nan | 24.3 | 67.0 |
| 33 | 0.05325 | 0.06200 | nan | 24.3 | 67.0 |
| 34 | 0.05284 | 0.05997 | nan | 24.5 | 67.4 |
| 35 | 0.05314 | 0.06098 | nan | 24.6 | 67.8 |
| 36 | 0.05313 | 0.06467 | nan | 24.9 | 68.6 |
| 37 | 0.05289 | 0.06161 | nan | 25.0 | 68.8 |
| 38 | 0.05266 | 0.06317 | nan | 25.0 | 69.0 |
| 39 | 0.05203 | 0.06302 | nan | 25.0 | 69.0 |
| 40 | 0.05213 | 0.06381 | nan | 25.1 | 69.1 |
| 41 | 0.05143 | 0.05963 | nan | 25.1 | 69.1 |
| 42 | 0.05120 | 0.06152 | nan | 25.1 | 69.2 |
| 43 | 0.05136 | 0.06200 | nan | 25.2 | 69.3 |
| 44 | 0.05118 | 0.06075 | nan | 25.2 | 69.3 |
| 45 | 0.05123 | 0.06046 | nan | 25.2 | 69.4 |
| 46 | 0.05091 | 0.06245 | nan | 25.2 | 69.5 |
| 47 | 0.05067 | 0.06225 | nan | 25.2 | 69.5 |
| 48 | 0.04981 | 0.06378 | nan | 25.3 | 69.6 |
| 49 | 0.04992 | 0.06268 | nan | 25.3 | 69.6 |
| 50 | 0.05010 | 0.06192 | nan | 25.3 | 69.7 |
| 51 | 0.04954 | 0.06330 | nan | 25.3 | 69.7 |
| 52 | 0.04934 | 0.06207 | nan | 25.3 | 69.8 |
| 53 | 0.04863 | 0.06164 | nan | 25.3 | 69.7 |
| 54 | 0.04834 | 0.06406 | nan | 25.4 | 69.9 |
| 55 | 0.04842 | 0.06279 | nan | 25.3 | 69.8 |
| 56 | 0.04814 | 0.06816 | nan | 25.3 | 69.8 |
| 57 | 0.04739 | 0.06607 | nan | 25.4 | 69.9 |
| 58 | 0.04792 | 0.06342 | nan | 25.4 | 69.9 |
| 59 | 0.04719 | 0.06322 | nan | 25.4 | 70.0 |
| 60 | 0.04681 | 0.06320 | nan | 25.5 | 70.2 |
| 61 | 0.04693 | 0.06418 | nan | 25.5 | 70.3 |
| 62 | 0.04640 | 0.06250 | nan | 25.5 | 70.4 |
| 63 | 0.04644 | 0.06643 | nan | 25.6 | 70.5 |
| 64 | 0.04665 | 0.06606 | nan | 25.5 | 70.4 |
| 65 | 0.04621 | 0.06277 | nan | 25.6 | 70.5 |
| 66 | 0.04583 | 0.06295 | nan | 25.6 | 70.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.05962811164625462,
    "best_epoch": 41,
    "epochs_run": 66,
    "epochs_cap": 150,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05962802508952958,
      "MAE": 0.01275923382283853,
      "MSE": 0.00040131495028537524,
      "RMSE": 0.020032846784353322,
      "SpearmanR": 0.9237714092631825,
      "Wasserstein": 0.5526282679130413,
      "KSstat": 0.29752643504531723,
      "KL_batchmean_rows": 0.05962811164625462
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.06379154166274842,
      "MAE": 0.013018882782241434,
      "MSE": 0.0004229374300446805,
      "RMSE": 0.02056544261728107,
      "SpearmanR": 0.9038540922833775,
      "Wasserstein": 0.5798253035458547,
      "KSstat": 0.29132136279926335,
      "KL_batchmean_rows": 0.06379162694428726
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.14356616855734963,
      "val_kl": 0.08233314035882403,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.30493712425232,
      "ms_per_step": 66.95574965358766,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.08233314035882403,
      "best_epoch": 1,
      "mem_rss_mb": 748.1,
      "mem_peak_rss_mb": 748.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.0
    },
    {
      "epoch": 2,
      "train_kl": 0.07048328579005787,
      "val_kl": 0.0736164620275584,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.59488606452942,
      "ms_per_step": 64.99968612818022,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0736164620275584,
      "best_epoch": 2,
      "mem_rss_mb": 800.8,
      "mem_peak_rss_mb": 800.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 3,
      "train_kl": 0.06657893326615827,
      "val_kl": 0.06788660493141935,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.622233867645264,
      "ms_per_step": 65.07502442877482,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06788660493141935,
      "best_epoch": 3,
      "mem_rss_mb": 827.2,
      "mem_peak_rss_mb": 827.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 4,
      "train_kl": 0.06360817229575362,
      "val_kl": 0.06714430777327891,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.675334930419922,
      "ms_per_step": 65.22130834826424,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06714430777327891,
      "best_epoch": 4,
      "mem_rss_mb": 849.1,
      "mem_peak_rss_mb": 849.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 5,
      "train_kl": 0.06230695283979424,
      "val_kl": 0.06977244561532472,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.668520212173462,
      "ms_per_step": 65.2025350197616,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06714430777327891,
      "best_epoch": 4,
      "mem_rss_mb": 871.9,
      "mem_peak_rss_mb": 871.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 6,
      "train_kl": 0.0609696538754567,
      "val_kl": 0.06488110450099242,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.68946599960327,
      "ms_per_step": 65.26023691350764,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06488110450099242,
      "best_epoch": 6,
      "mem_rss_mb": 889.7,
      "mem_peak_rss_mb": 889.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 7,
      "train_kl": 0.060668604976956836,
      "val_kl": 0.06715381195898143,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.72482681274414,
      "ms_per_step": 65.35764962188469,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06488110450099242,
      "best_epoch": 6,
      "mem_rss_mb": 903.7,
      "mem_peak_rss_mb": 903.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 8,
      "train_kl": 0.06011754853173721,
      "val_kl": 0.06578242555485751,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.779447078704834,
      "ms_per_step": 65.508118674118,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06488110450099242,
      "best_epoch": 6,
      "mem_rss_mb": 920.9,
      "mem_peak_rss_mb": 920.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 9,
      "train_kl": 0.05955614092100422,
      "val_kl": 0.06460558021176617,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.82259511947632,
      "ms_per_step": 65.62698380021024,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06460558021176617,
      "best_epoch": 9,
      "mem_rss_mb": 937.2,
      "mem_peak_rss_mb": 937.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 10,
      "train_kl": 0.05975222655318,
      "val_kl": 0.06688505169848301,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.841437101364136,
      "ms_per_step": 65.67889008640257,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06460558021176617,
      "best_epoch": 9,
      "mem_rss_mb": 954.7,
      "mem_peak_rss_mb": 954.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 11,
      "train_kl": 0.05900545148358529,
      "val_kl": 0.06412160735115904,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.784615993499756,
      "ms_per_step": 65.52235810881476,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06412160735115904,
      "best_epoch": 11,
      "mem_rss_mb": 968.8,
      "mem_peak_rss_mb": 968.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 12,
      "train_kl": 0.05871969842180076,
      "val_kl": 0.06951426321646238,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.885313987731934,
      "ms_per_step": 65.79976305160312,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06412160735115904,
      "best_epoch": 11,
      "mem_rss_mb": 988.2,
      "mem_peak_rss_mb": 988.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 13,
      "train_kl": 0.058485612057703584,
      "val_kl": 0.06636693873794418,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.857991933822632,
      "ms_per_step": 65.72449568546179,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06412160735115904,
      "best_epoch": 11,
      "mem_rss_mb": 1000.9,
      "mem_peak_rss_mb": 1000.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 14,
      "train_kl": 0.05846531800002106,
      "val_kl": 0.06588474616543404,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.863970041275024,
      "ms_per_step": 65.74096430103313,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06412160735115904,
      "best_epoch": 11,
      "mem_rss_mb": 1023.1,
      "mem_peak_rss_mb": 1023.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 15,
      "train_kl": 0.057716667436617464,
      "val_kl": 0.06498993429892733,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.87568688392639,
      "ms_per_step": 65.77324210448042,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06412160735115904,
      "best_epoch": 11,
      "mem_rss_mb": 1043.4,
      "mem_peak_rss_mb": 1043.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 16,
      "train_kl": 0.05710715173484537,
      "val_kl": 0.0625420583338896,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.83292865753174,
      "ms_per_step": 65.65545084719487,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0625420583338896,
      "best_epoch": 16,
      "mem_rss_mb": 1060.9,
      "mem_peak_rss_mb": 1060.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 17,
      "train_kl": 0.05678310645513298,
      "val_kl": 0.06253625907206463,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 23.928427934646606,
      "ms_per_step": 65.91853425522481,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0625420583338896,
      "best_epoch": 16,
      "mem_rss_mb": 1073.2,
      "mem_peak_rss_mb": 1073.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 18,
      "train_kl": 0.05698656270244561,
      "val_kl": 0.06521571337996653,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.012784004211426,
      "ms_per_step": 66.15092012179456,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.0625420583338896,
      "best_epoch": 16,
      "mem_rss_mb": 1083.6,
      "mem_peak_rss_mb": 1083.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 19,
      "train_kl": 0.05623147137894118,
      "val_kl": 0.062153511249046674,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.029197216033936,
      "ms_per_step": 66.1961355813607,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.062153511249046674,
      "best_epoch": 19,
      "mem_rss_mb": 1095.1,
      "mem_peak_rss_mb": 1095.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 20,
      "train_kl": 0.055933138555731655,
      "val_kl": 0.06156195902752372,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.014514923095703,
      "ms_per_step": 66.15568849337659,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06156195902752372,
      "best_epoch": 20,
      "mem_rss_mb": 1107.0,
      "mem_peak_rss_mb": 1107.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 21,
      "train_kl": 0.05568656061593823,
      "val_kl": 0.0631445811234212,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.00764012336731,
      "ms_per_step": 66.13674965114961,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06156195902752372,
      "best_epoch": 20,
      "mem_rss_mb": 1118.4,
      "mem_peak_rss_mb": 1118.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 22,
      "train_kl": 0.05571978282665747,
      "val_kl": 0.06266597116821843,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.06891703605652,
      "ms_per_step": 66.30555657315846,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06156195902752372,
      "best_epoch": 20,
      "mem_rss_mb": 1130.0,
      "mem_peak_rss_mb": 1130.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 23,
      "train_kl": 0.05508763775147354,
      "val_kl": 0.06067453590404591,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.175923109054565,
      "ms_per_step": 66.600339143401,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06067453590404591,
      "best_epoch": 23,
      "mem_rss_mb": 1141.9,
      "mem_peak_rss_mb": 1141.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 24,
      "train_kl": 0.05508752292427478,
      "val_kl": 0.06167333824757003,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.201456785202026,
      "ms_per_step": 66.67067984904139,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06067453590404591,
      "best_epoch": 23,
      "mem_rss_mb": 1153.5,
      "mem_peak_rss_mb": 1153.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 25,
      "train_kl": 0.05513283498482599,
      "val_kl": 0.06257703023374621,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.227702140808105,
      "ms_per_step": 66.74298110415457,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06067453590404591,
      "best_epoch": 23,
      "mem_rss_mb": 1165.3,
      "mem_peak_rss_mb": 1165.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 26,
      "train_kl": 0.054590355214911714,
      "val_kl": 0.06018705857844511,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.221844911575317,
      "ms_per_step": 66.72684548643338,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1177.1,
      "mem_peak_rss_mb": 1177.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 27,
      "train_kl": 0.05397680513663397,
      "val_kl": 0.062128327620353585,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.213916778564453,
      "ms_per_step": 66.70500489962659,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1188.4,
      "mem_peak_rss_mb": 1188.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 28,
      "train_kl": 0.05436500014106104,
      "val_kl": 0.06638716599732367,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.215813875198364,
      "ms_per_step": 66.71023106115251,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1200.3,
      "mem_peak_rss_mb": 1200.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 29,
      "train_kl": 0.054212777226260216,
      "val_kl": 0.06191145581421175,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.23511004447937,
      "ms_per_step": 66.76338855228477,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1212.0,
      "mem_peak_rss_mb": 1212.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 30,
      "train_kl": 0.054005604514405746,
      "val_kl": 0.06201039527478175,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.217281818389893,
      "ms_per_step": 66.71427498179034,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1223.2,
      "mem_peak_rss_mb": 1223.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 31,
      "train_kl": 0.05371082204678827,
      "val_kl": 0.06028051585229142,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.28316307067871,
      "ms_per_step": 66.89576603492758,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1235.1,
      "mem_peak_rss_mb": 1235.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 32,
      "train_kl": 0.053238470589654835,
      "val_kl": 0.061023521063190936,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.324435234069824,
      "ms_per_step": 67.00946345473781,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1246.9,
      "mem_peak_rss_mb": 1246.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 33,
      "train_kl": 0.05325150711477295,
      "val_kl": 0.061999239590232826,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.31746792793274,
      "ms_per_step": 66.9902697739194,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.06018705857844511,
      "best_epoch": 26,
      "mem_rss_mb": 1265.9,
      "mem_peak_rss_mb": 1265.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 34,
      "train_kl": 0.05283576831960481,
      "val_kl": 0.05997103002496356,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.452080965042114,
      "ms_per_step": 67.36110458689288,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1279.2,
      "mem_peak_rss_mb": 1279.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 35,
      "train_kl": 0.0531425829104484,
      "val_kl": 0.06098259280455436,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.621906042099,
      "ms_per_step": 67.82894226473553,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1291.2,
      "mem_peak_rss_mb": 1291.2,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 36,
      "train_kl": 0.05313345634945496,
      "val_kl": 0.06467061158033297,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.885858058929443,
      "ms_per_step": 68.55608280696816,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1304.9,
      "mem_peak_rss_mb": 1304.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 37,
      "train_kl": 0.05289219704664443,
      "val_kl": 0.061613020147801886,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 24.96747899055481,
      "ms_per_step": 68.7809338582777,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1320.4,
      "mem_peak_rss_mb": 1320.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 38,
      "train_kl": 0.05265854015823238,
      "val_kl": 0.06317058041736799,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.02893090248108,
      "ms_per_step": 68.95022287184871,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1332.1,
      "mem_peak_rss_mb": 1332.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 39,
      "train_kl": 0.05203374626099571,
      "val_kl": 0.06302090065716977,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.044029235839844,
      "ms_per_step": 68.99181607669378,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1343.9,
      "mem_peak_rss_mb": 1343.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 40,
      "train_kl": 0.05213398350910707,
      "val_kl": 0.06380598825990613,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.072438955307007,
      "ms_per_step": 69.07007976668596,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05997103002496356,
      "best_epoch": 34,
      "mem_rss_mb": 1355.7,
      "mem_peak_rss_mb": 1355.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 41,
      "train_kl": 0.05142514047420715,
      "val_kl": 0.05962811164625462,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.09469223022461,
      "ms_per_step": 69.13138355433777,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1369.0,
      "mem_peak_rss_mb": 1369.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 42,
      "train_kl": 0.05119956526956611,
      "val_kl": 0.061516932130220074,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.10172986984253,
      "ms_per_step": 69.15077099130173,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1381.0,
      "mem_peak_rss_mb": 1381.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 43,
      "train_kl": 0.05135991022031826,
      "val_kl": 0.06200385180124703,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.151309967041016,
      "ms_per_step": 69.28735528110472,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1392.8,
      "mem_peak_rss_mb": 1392.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 44,
      "train_kl": 0.05118162174691182,
      "val_kl": 0.06074641744896004,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.151598930358887,
      "ms_per_step": 69.28815132330271,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1404.9,
      "mem_peak_rss_mb": 1404.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 45,
      "train_kl": 0.0512313352225569,
      "val_kl": 0.06046389935600073,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.17783784866333,
      "ms_per_step": 69.36043484480257,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1416.7,
      "mem_peak_rss_mb": 1416.7,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 46,
      "train_kl": 0.05091462304851569,
      "val_kl": 0.06244704665734328,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.214118242263794,
      "ms_per_step": 69.46038083268263,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1428.5,
      "mem_peak_rss_mb": 1428.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 47,
      "train_kl": 0.05066748968128002,
      "val_kl": 0.06225159398738711,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.242135047912598,
      "ms_per_step": 69.5375621154617,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1449.8,
      "mem_peak_rss_mb": 1449.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 48,
      "train_kl": 0.0498096465900253,
      "val_kl": 0.0637766678167614,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.26823902130127,
      "ms_per_step": 69.60947388788229,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1461.9,
      "mem_peak_rss_mb": 1461.9,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 49,
      "train_kl": 0.049917430301343116,
      "val_kl": 0.06267935984804551,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.251529932022095,
      "ms_per_step": 69.56344333890384,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1475.5,
      "mem_peak_rss_mb": 1475.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 50,
      "train_kl": 0.05009855714834426,
      "val_kl": 0.061917765911252115,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.283483028411865,
      "ms_per_step": 69.65146839782884,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1487.6,
      "mem_peak_rss_mb": 1487.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 51,
      "train_kl": 0.04953939512823567,
      "val_kl": 0.06329819572656176,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.297821760177612,
      "ms_per_step": 69.69096903630196,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1501.4,
      "mem_peak_rss_mb": 1501.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 52,
      "train_kl": 0.04933527719547597,
      "val_kl": 0.06206856148480649,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.320355892181396,
      "ms_per_step": 69.75304653493498,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1520.6,
      "mem_peak_rss_mb": 1520.6,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 53,
      "train_kl": 0.04862777249420642,
      "val_kl": 0.06163996497669969,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.301213026046753,
      "ms_per_step": 69.70031136651998,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1532.4,
      "mem_peak_rss_mb": 1532.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 54,
      "train_kl": 0.048341535647545966,
      "val_kl": 0.06405564795087831,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.359512090682983,
      "ms_per_step": 69.86091485036634,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1544.4,
      "mem_peak_rss_mb": 1544.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 55,
      "train_kl": 0.04841791473062242,
      "val_kl": 0.06279411042204797,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.34728717803955,
      "ms_per_step": 69.82723740506763,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1561.4,
      "mem_peak_rss_mb": 1561.4,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 56,
      "train_kl": 0.04813898651355226,
      "val_kl": 0.0681589300898987,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.335615873336792,
      "ms_per_step": 69.79508505051457,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1573.1,
      "mem_peak_rss_mb": 1573.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 57,
      "train_kl": 0.047390697262257586,
      "val_kl": 0.06606904833698561,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.361117839813232,
      "ms_per_step": 69.86533840168934,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1584.8,
      "mem_peak_rss_mb": 1584.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 58,
      "train_kl": 0.047923810585060726,
      "val_kl": 0.06341569661373818,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.36943292617798,
      "ms_per_step": 69.8882449756969,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1598.8,
      "mem_peak_rss_mb": 1598.8,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 59,
      "train_kl": 0.047189019107293166,
      "val_kl": 0.06321624859582262,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.42128586769104,
      "ms_per_step": 70.03109054460342,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1617.3,
      "mem_peak_rss_mb": 1617.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 60,
      "train_kl": 0.04680947152789959,
      "val_kl": 0.06320232048495658,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.477000951766968,
      "ms_per_step": 70.18457562470239,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1635.5,
      "mem_peak_rss_mb": 1635.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 61,
      "train_kl": 0.04693466991432442,
      "val_kl": 0.06418357745398208,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.53421378135681,
      "ms_per_step": 70.34218672550085,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1646.3,
      "mem_peak_rss_mb": 1646.3,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 62,
      "train_kl": 0.046401546852401464,
      "val_kl": 0.06249996463337694,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.549324989318848,
      "ms_per_step": 70.38381539757258,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1658.0,
      "mem_peak_rss_mb": 1658.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 63,
      "train_kl": 0.04644431285662756,
      "val_kl": 0.06642636806222968,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.59666609764099,
      "ms_per_step": 70.51423167394212,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1670.0,
      "mem_peak_rss_mb": 1670.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 64,
      "train_kl": 0.046651740376285944,
      "val_kl": 0.0660648680165455,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.543737173080444,
      "ms_per_step": 70.36842196440894,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1681.5,
      "mem_peak_rss_mb": 1681.5,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 65,
      "train_kl": 0.04620522141620804,
      "val_kl": 0.06276840436134454,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.59716486930847,
      "ms_per_step": 70.5156057005743,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1693.1,
      "mem_peak_rss_mb": 1693.1,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    },
    {
      "epoch": 66,
      "train_kl": 0.045829745363598025,
      "val_kl": 0.06295328846150655,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 25.624356985092163,
      "ms_per_step": 70.59051511044673,
      "steps": 363,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.05962811164625462,
      "best_epoch": 41,
      "mem_rss_mb": 1705.0,
      "mem_peak_rss_mb": 1705.0,
      "mem_mps_allocated_mb": 118.8,
      "mem_mps_driver_mb": 1195.3
    }
  ],
  "duration_seconds": 1670.9095146656036,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 1705 MB; peak mps_driver_allocated 1195 MB"
  },
  "model": {
    "name": "itransformer[teacher_history](enc_in=10)",
    "params_total": 3048721,
    "params_trainable": 2710273,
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
  "run_id": "mh_itransformer_10f_teacher_s44",
  "arch": "itransformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/mh_itransformer_10f_teacher_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [teacher_history] 10f (HiC) seed 44: best val(chr6) KL 0.05963 at epoch 41 (66/150 epochs run, cap_binding=False); test(chr9) KL 0.06379, Sp 0.9039. reload_delta=0.00e+00

