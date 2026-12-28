# Run az_stack_features_only_s42

- **created_at:** 2026-12-27T15:32:49+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Ablation: residual model WITHOUT the teacher (inputs = 9 features only; logits = model output; lam=0)

## What was run

- model: `{"name": "StackResidual[features_only](conv, enc_in=9)", "params_total": 45072, "params_trainable": 45072, "arch_hparams": {"model_type": "conv", "context": 6, "hidden": 64, "layers": 3, "dropout": 0.0, "model_input": "features_only", "in_ch": 9}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_stack_features_only_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.0, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "features_only", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 42, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "runs/archzoo/az_stack_features_only_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_features_only_s42", "runs_root": "runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Ablation: residual model WITHOUT the teacher (inputs = 9 features only; logits = model output; lam=0)", "notes": "features_only ablation: input = 9 base features only, no teacher log-probs, logits = model output, lam=0.", "tags": ["h1", "stack_residual", "option1", "ablation"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/stack_train.py --n_features 9 --hic_col HiC --model_input features_only --model_type conv --context 8 --hidden 64 --layers 3 --dropout 0.0 --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.0 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 42 --device mps --runs_root runs/archzoo --run_id az_stack_features_only_s42 --tags h1 stack_residual option1 ablation --objective 'Ablation: residual model WITHOUT the teacher (inputs = 9 features only; logits = model output; lam=0)' --notes 'features_only ablation: input = 9 base features only, no teacher log-probs, logits = model output, lam=0.'`
- duration: 17.20961904525757 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 660 MB; peak mps_driver_allocated 1238 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.96, "used_gb": 6.59, "percent": 62.7}, "epoch_sec_median": 0.11307716369628906, "epoch_sec_first": 0.3115088939666748, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = features_only with local context k=6 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(delta); loss = KLDiv(batchmean) + 0.0 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.44502 | 0.24960 | 0.3115 | 23.96 | 1238 | 641.2 |
| 2 | 0.17623 | 0.16323 | 0.1066 | 8.197 | 1238 | 644.5 |
| 3 | 0.14307 | 0.13012 | 0.1059 | 8.144 | 1238 | 645 |
| 4 | 0.10921 | 0.10217 | 0.1099 | 8.458 | 1238 | 646.5 |
| 5 | 0.07501 | 0.07325 | 0.1138 | 8.75 | 1238 | 647 |
| 6 | 0.06155 | 0.07151 | 0.1238 | 9.52 | 1238 | 647.2 |
| 7 | 0.05537 | 0.07154 | 0.1132 | 8.705 | 1238 | 647.3 |
| 8 | 0.05335 | 0.06036 | 0.1137 | 8.743 | 1238 | 647.4 |
| 9 | 0.04882 | 0.05752 | 0.1142 | 8.788 | 1238 | 647.6 |
| 10 | 0.04601 | 0.05642 | 0.1155 | 8.883 | 1238 | 647.7 |
| 11 | 0.04500 | 0.05274 | 0.1139 | 8.762 | 1238 | 647.9 |
| 12 | 0.04317 | 0.04795 | 0.1127 | 8.666 | 1238 | 648 |
| 13 | 0.04329 | 0.04933 | 0.1137 | 8.746 | 1238 | 648.1 |
| 14 | 0.04193 | 0.04966 | 0.1148 | 8.827 | 1238 | 648.2 |
| 15 | 0.04031 | 0.04940 | 0.1147 | 8.824 | 1238 | 648.3 |
| 16 | 0.03986 | 0.04810 | 0.1131 | 8.702 | 1238 | 648.4 |
| 17 | 0.03970 | 0.04611 | 0.1123 | 8.636 | 1238 | 648.6 |
| 18 | 0.03897 | 0.05248 | 0.1146 | 8.814 | 1190 | 648.7 |
| 19 | 0.04099 | 0.04763 | 0.1136 | 8.739 | 1190 | 648.8 |
| 20 | 0.03948 | 0.04710 | 0.1139 | 8.762 | 1190 | 649.4 |
| 21 | 0.03784 | 0.05003 | 0.1134 | 8.72 | 1190 | 649.5 |
| 22 | 0.03787 | 0.05213 | 0.1121 | 8.625 | 1190 | 649.6 |
| 23 | 0.03750 | 0.04745 | 0.1133 | 8.718 | 1170 | 649.8 |
| 24 | 0.03893 | 0.04723 | 0.1126 | 8.664 | 1170 | 650 |
| 25 | 0.03665 | 0.04676 | 0.1109 | 8.532 | 1170 | 650.2 |
| 26 | 0.03569 | 0.04736 | 0.1112 | 8.551 | 1170 | 650.3 |
| 27 | 0.03546 | 0.05016 | 0.1121 | 8.622 | 1170 | 650.5 |
| 28 | 0.03559 | 0.04814 | 0.1127 | 8.669 | 1170 | 650.6 |
| 29 | 0.03516 | 0.04913 | 0.1129 | 8.686 | 1170 | 650.8 |
| 30 | 0.03542 | 0.04842 | 0.1121 | 8.626 | 1170 | 650.9 |
| 31 | 0.03568 | 0.05376 | 0.1118 | 8.597 | 1170 | 651 |
| 32 | 0.03758 | 0.04694 | 0.1138 | 8.751 | 1170 | 651.1 |
| 33 | 0.03480 | 0.04970 | 0.1131 | 8.697 | 1156 | 651.2 |
| 34 | 0.03614 | 0.05417 | 0.1135 | 8.728 | 1156 | 651.4 |
| 35 | 0.03572 | 0.04694 | 0.1131 | 8.699 | 1152 | 651.5 |
| 36 | 0.03373 | 0.04548 | 0.1132 | 8.711 | 1132 | 651.7 |
| 37 | 0.03475 | 0.04644 | 0.1143 | 8.789 | 1096 | 651.8 |
| 38 | 0.03387 | 0.04993 | 0.1152 | 8.863 | 1096 | 651.9 |
| 39 | 0.03353 | 0.04744 | 0.1142 | 8.787 | 1096 | 652 |
| 40 | 0.03347 | 0.04729 | 0.1127 | 8.667 | 1096 | 652.2 |
| 41 | 0.03285 | 0.04513 | 0.1128 | 8.675 | 1096 | 652.3 |
| 42 | 0.03365 | 0.05047 | 0.1126 | 8.664 | 1096 | 652.4 |
| 43 | 0.03464 | 0.05449 | 0.1141 | 8.779 | 1096 | 652.5 |
| 44 | 0.03383 | 0.05100 | 0.1124 | 8.645 | 1096 | 652.6 |
| 45 | 0.03324 | 0.05274 | 0.113 | 8.691 | 1096 | 652.8 |
| 46 | 0.03303 | 0.05233 | 0.1139 | 8.762 | 1096 | 653 |
| 47 | 0.03323 | 0.04686 | 0.1131 | 8.7 | 1096 | 653.1 |
| 48 | 0.03303 | 0.04875 | 0.1148 | 8.83 | 1096 | 653.2 |
| 49 | 0.03222 | 0.04698 | 0.113 | 8.69 | 1096 | 653.3 |
| 50 | 0.03125 | 0.04611 | 0.1143 | 8.791 | 1096 | 653.4 |
| 51 | 0.03126 | 0.04499 | 0.1123 | 8.638 | 1096 | 653.5 |
| 52 | 0.03172 | 0.05044 | 0.1121 | 8.626 | 1096 | 653.6 |
| 53 | 0.03185 | 0.04922 | 0.1137 | 8.744 | 1096 | 653.8 |
| 54 | 0.03133 | 0.04931 | 0.1123 | 8.64 | 1096 | 653.9 |
| 55 | 0.03075 | 0.04626 | 0.1122 | 8.633 | 1096 | 654 |
| 56 | 0.03074 | 0.04755 | 0.1134 | 8.719 | 1096 | 654.2 |
| 57 | 0.03067 | 0.04745 | 0.1118 | 8.597 | 1096 | 654.8 |
| 58 | 0.03026 | 0.04778 | 0.1112 | 8.556 | 1096 | 654.9 |
| 59 | 0.03050 | 0.04808 | 0.1118 | 8.602 | 1096 | 655.1 |
| 60 | 0.02974 | 0.05102 | 0.1136 | 8.742 | 1096 | 655.2 |
| 61 | 0.03005 | 0.04468 | 0.1134 | 8.721 | 1096 | 655.4 |
| 62 | 0.02999 | 0.04468 | 0.112 | 8.618 | 1096 | 655.5 |
| 63 | 0.03046 | 0.05048 | 0.112 | 8.618 | 1096 | 655.7 |
| 64 | 0.03043 | 0.04638 | 0.1128 | 8.681 | 1096 | 655.8 |
| 65 | 0.02976 | 0.04775 | 0.1143 | 8.793 | 1096 | 655.9 |
| 66 | 0.03030 | 0.04456 | 0.1116 | 8.588 | 1096 | 656 |
| 67 | 0.03031 | 0.04689 | 0.1124 | 8.642 | 1096 | 656.2 |
| 68 | 0.02943 | 0.04922 | 0.1134 | 8.726 | 1096 | 656.3 |
| 69 | 0.03118 | 0.04527 | 0.1137 | 8.748 | 1096 | 656.5 |
| 70 | 0.03026 | 0.04564 | 0.1121 | 8.625 | 1096 | 656.6 |
| 71 | 0.03022 | 0.04836 | 0.1145 | 8.808 | 1096 | 656.7 |
| 72 | 0.02870 | 0.04595 | 0.1131 | 8.698 | 1096 | 656.9 |
| 73 | 0.02933 | 0.04724 | 0.1136 | 8.742 | 1096 | 657 |
| 74 | 0.02932 | 0.05070 | 0.1125 | 8.652 | 1096 | 657.1 |
| 75 | 0.02921 | 0.04958 | 0.1126 | 8.665 | 1096 | 657.2 |
| 76 | 0.02919 | 0.05257 | 0.1122 | 8.627 | 1096 | 657.3 |
| 77 | 0.02861 | 0.04936 | 0.1117 | 8.59 | 1096 | 657.5 |
| 78 | 0.02808 | 0.04748 | 0.1127 | 8.672 | 1096 | 657.6 |
| 79 | 0.02876 | 0.04930 | 0.1123 | 8.64 | 1096 | 657.8 |
| 80 | 0.02976 | 0.05195 | 0.113 | 8.696 | 1096 | 657.9 |
| 81 | 0.02888 | 0.05174 | 0.1113 | 8.563 | 1096 | 658 |
| 82 | 0.02827 | 0.04702 | 0.1123 | 8.641 | 1096 | 658.1 |
| 83 | 0.02833 | 0.04869 | 0.1135 | 8.734 | 1096 | 658.2 |
| 84 | 0.03033 | 0.05706 | 0.1131 | 8.701 | 1096 | 658.4 |
| 85 | 0.03146 | 0.04854 | 0.1138 | 8.756 | 1096 | 658.5 |
| 86 | 0.02926 | 0.04802 | 0.1134 | 8.725 | 1096 | 658.6 |
| 87 | 0.02939 | 0.04563 | 0.1154 | 8.878 | 1096 | 658.7 |
| 88 | 0.02872 | 0.05095 | 0.115 | 8.846 | 1096 | 658.9 |
| 89 | 0.02795 | 0.04677 | 0.1148 | 8.828 | 1096 | 659 |
| 90 | 0.02711 | 0.04913 | 0.1128 | 8.68 | 1096 | 659.1 |
| 91 | 0.02737 | 0.04587 | 0.113 | 8.689 | 1096 | 659.2 |
| 92 | 0.02707 | 0.04768 | 0.1136 | 8.74 | 1096 | 659.3 |
| 93 | 0.02744 | 0.05080 | 0.1121 | 8.62 | 1096 | 659.4 |
| 94 | 0.02816 | 0.04753 | 0.1145 | 8.805 | 1096 | 659.5 |
| 95 | 0.02959 | 0.05075 | 0.1121 | 8.625 | 1096 | 659.7 |
| 96 | 0.02806 | 0.05131 | 0.1115 | 8.576 | 1096 | 659.8 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.044557277010932955,
    "best_epoch": 66,
    "epochs_run": 96,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.044557277004834604,
      "MAE": 0.010227643058539924,
      "MSE": 0.00028680033213761486,
      "RMSE": 0.016935180310159524,
      "SpearmanR": 0.9355935625323586,
      "Wasserstein": 0.43842333451509663,
      "KSstat": 0.29024536205864754,
      "KL_batchmean_rows": 0.044557277010932955
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.044557277004834604,
          "MAE": 0.010227643058539924,
          "MSE": 0.00028680033213761486,
          "RMSE": 0.016935180310159524,
          "SpearmanR": 0.9355935625323586,
          "Wasserstein": 0.43842333451509663,
          "KSstat": 0.29024536205864754,
          "KL_batchmean_rows": 0.044557277010932955
        },
        "delta_rms": 2.816265821456909
      }
    },
    "test": {
      "KL": 0.04293840715623785,
      "MAE": 0.010289770819254154,
      "MSE": 0.00027579132903658536,
      "RMSE": 0.016606966280347094,
      "SpearmanR": 0.9241543688179019,
      "Wasserstein": 0.45701384510357196,
      "KSstat": 0.28210072595281305,
      "KL_batchmean_rows": 0.0429384069772491
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.04293840715623785,
          "MAE": 0.010289770819254154,
          "MSE": 0.00027579132903658536,
          "RMSE": 0.016606966280347094,
          "SpearmanR": 0.9241543688179019,
          "Wasserstein": 0.45701384510357196,
          "KSstat": 0.28210072595281305,
          "KL_batchmean_rows": 0.0429384069772491
        },
        "delta_rms": 2.7709507942199707
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.4450179644726695,
      "train_reg": 0.0,
      "val_kl": 0.2495973824708292,
      "best_val_kl": 0.2495973824708292,
      "best_epoch": 1,
      "epoch_sec": 0.3115088939666748,
      "ms_per_step": 23.96222261282114,
      "steps": 13,
      "delta_rms_val": 1.8468083143234253,
      "mem_rss_mb": 641.2,
      "mem_peak_rss_mb": 643.6,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 4.1
    },
    {
      "epoch": 2,
      "train_kl": 0.17622926625764393,
      "train_reg": 0.0,
      "val_kl": 0.16322656690920123,
      "best_val_kl": 0.16322656690920123,
      "best_epoch": 2,
      "epoch_sec": 0.10656595230102539,
      "ms_per_step": 8.197380946232723,
      "steps": 13,
      "delta_rms_val": 2.1682662963867188,
      "mem_rss_mb": 644.5,
      "mem_peak_rss_mb": 644.5,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 4.0
    },
    {
      "epoch": 3,
      "train_kl": 0.14307098798709397,
      "train_reg": 0.0,
      "val_kl": 0.1301201293168462,
      "best_val_kl": 0.1301201293168462,
      "best_epoch": 3,
      "epoch_sec": 0.10587501525878906,
      "ms_per_step": 8.144231942983774,
      "steps": 13,
      "delta_rms_val": 2.116809129714966,
      "mem_rss_mb": 645.0,
      "mem_peak_rss_mb": 645.0,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 4,
      "train_kl": 0.10921355654765882,
      "train_reg": 0.0,
      "val_kl": 0.10217440292177105,
      "best_val_kl": 0.10217440292177105,
      "best_epoch": 4,
      "epoch_sec": 0.10994982719421387,
      "ms_per_step": 8.457679014939528,
      "steps": 13,
      "delta_rms_val": 2.1369175910949707,
      "mem_rss_mb": 646.5,
      "mem_peak_rss_mb": 646.5,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 5,
      "train_kl": 0.07501060503399132,
      "train_reg": 0.0,
      "val_kl": 0.07325190293196411,
      "best_val_kl": 0.07325190293196411,
      "best_epoch": 5,
      "epoch_sec": 0.1137537956237793,
      "ms_per_step": 8.750291971059946,
      "steps": 13,
      "delta_rms_val": 2.2609407901763916,
      "mem_rss_mb": 647.0,
      "mem_peak_rss_mb": 647.0,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 6,
      "train_kl": 0.061545742526962814,
      "train_reg": 0.0,
      "val_kl": 0.07151468712789111,
      "best_val_kl": 0.07151468712789111,
      "best_epoch": 6,
      "epoch_sec": 0.12376189231872559,
      "ms_per_step": 9.520145562978891,
      "steps": 13,
      "delta_rms_val": 2.2163162231445312,
      "mem_rss_mb": 647.2,
      "mem_peak_rss_mb": 647.2,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 7,
      "train_kl": 0.05537491611350349,
      "train_reg": 0.0,
      "val_kl": 0.07154310628714118,
      "best_val_kl": 0.07151468712789111,
      "best_epoch": 6,
      "epoch_sec": 0.11316990852355957,
      "ms_per_step": 8.705377578735352,
      "steps": 13,
      "delta_rms_val": 2.371020555496216,
      "mem_rss_mb": 647.3,
      "mem_peak_rss_mb": 647.3,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 8,
      "train_kl": 0.053353390555674826,
      "train_reg": 0.0,
      "val_kl": 0.060358318116430866,
      "best_val_kl": 0.060358318116430866,
      "best_epoch": 8,
      "epoch_sec": 0.11366510391235352,
      "ms_per_step": 8.743469531719501,
      "steps": 13,
      "delta_rms_val": 2.3090431690216064,
      "mem_rss_mb": 647.4,
      "mem_peak_rss_mb": 647.4,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 9,
      "train_kl": 0.04881986713099372,
      "train_reg": 0.0,
      "val_kl": 0.057521174271405635,
      "best_val_kl": 0.057521174271405635,
      "best_epoch": 9,
      "epoch_sec": 0.1142430305480957,
      "ms_per_step": 8.787925426776592,
      "steps": 13,
      "delta_rms_val": 2.3169617652893066,
      "mem_rss_mb": 647.6,
      "mem_peak_rss_mb": 647.6,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 10,
      "train_kl": 0.046010438217534574,
      "train_reg": 0.0,
      "val_kl": 0.0564246407945365,
      "best_val_kl": 0.0564246407945365,
      "best_epoch": 10,
      "epoch_sec": 0.11547589302062988,
      "ms_per_step": 8.882761001586914,
      "steps": 13,
      "delta_rms_val": 2.3923072814941406,
      "mem_rss_mb": 647.7,
      "mem_peak_rss_mb": 647.7,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 11,
      "train_kl": 0.04500083585826523,
      "train_reg": 0.0,
      "val_kl": 0.05273806088496287,
      "best_val_kl": 0.05273806088496287,
      "best_epoch": 11,
      "epoch_sec": 0.11390209197998047,
      "ms_per_step": 8.76169938307542,
      "steps": 13,
      "delta_rms_val": 2.3807637691497803,
      "mem_rss_mb": 647.9,
      "mem_peak_rss_mb": 647.9,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 12,
      "train_kl": 0.043165751604223535,
      "train_reg": 0.0,
      "val_kl": 0.04795424839424657,
      "best_val_kl": 0.04795424839424657,
      "best_epoch": 12,
      "epoch_sec": 0.11265301704406738,
      "ms_per_step": 8.66561669569749,
      "steps": 13,
      "delta_rms_val": 2.464845657348633,
      "mem_rss_mb": 648.0,
      "mem_peak_rss_mb": 648.0,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 13,
      "train_kl": 0.04328922601314156,
      "train_reg": 0.0,
      "val_kl": 0.049326513589677955,
      "best_val_kl": 0.04795424839424657,
      "best_epoch": 12,
      "epoch_sec": 0.11369776725769043,
      "ms_per_step": 8.745982096745418,
      "steps": 13,
      "delta_rms_val": 2.394524097442627,
      "mem_rss_mb": 648.1,
      "mem_peak_rss_mb": 648.1,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 14,
      "train_kl": 0.04193154808248067,
      "train_reg": 0.0,
      "val_kl": 0.04965919526025689,
      "best_val_kl": 0.04795424839424657,
      "best_epoch": 12,
      "epoch_sec": 0.11475372314453125,
      "ms_per_step": 8.82720947265625,
      "steps": 13,
      "delta_rms_val": 2.480846405029297,
      "mem_rss_mb": 648.2,
      "mem_peak_rss_mb": 648.2,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 15,
      "train_kl": 0.040308584770092755,
      "train_reg": 0.0,
      "val_kl": 0.04939987822819606,
      "best_val_kl": 0.04795424839424657,
      "best_epoch": 12,
      "epoch_sec": 0.11471796035766602,
      "ms_per_step": 8.824458489051231,
      "steps": 13,
      "delta_rms_val": 2.5171046257019043,
      "mem_rss_mb": 648.3,
      "mem_peak_rss_mb": 648.3,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 16,
      "train_kl": 0.03986228060156521,
      "train_reg": 0.0,
      "val_kl": 0.04809505480859296,
      "best_val_kl": 0.04795424839424657,
      "best_epoch": 12,
      "epoch_sec": 0.11312294006347656,
      "ms_per_step": 8.701764620267427,
      "steps": 13,
      "delta_rms_val": 2.5050466060638428,
      "mem_rss_mb": 648.4,
      "mem_peak_rss_mb": 648.4,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 17,
      "train_kl": 0.03969822112911362,
      "train_reg": 0.0,
      "val_kl": 0.04611210063484645,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11226177215576172,
      "ms_per_step": 8.635520935058594,
      "steps": 13,
      "delta_rms_val": 2.457592725753784,
      "mem_rss_mb": 648.6,
      "mem_peak_rss_mb": 648.6,
      "mem_mps_driver_mb": 1238.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 18,
      "train_kl": 0.038971387027057124,
      "train_reg": 0.0,
      "val_kl": 0.05248204090153781,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11458778381347656,
      "ms_per_step": 8.814444908728966,
      "steps": 13,
      "delta_rms_val": 2.601041793823242,
      "mem_rss_mb": 648.7,
      "mem_peak_rss_mb": 648.7,
      "mem_mps_driver_mb": 1190.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 19,
      "train_kl": 0.04099073035599275,
      "train_reg": 0.0,
      "val_kl": 0.047631062969445595,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11361289024353027,
      "ms_per_step": 8.739453095656176,
      "steps": 13,
      "delta_rms_val": 2.4554975032806396,
      "mem_rss_mb": 648.8,
      "mem_peak_rss_mb": 648.8,
      "mem_mps_driver_mb": 1190.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 20,
      "train_kl": 0.03948304384338458,
      "train_reg": 0.0,
      "val_kl": 0.047098486571089414,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11391210556030273,
      "ms_per_step": 8.762469658484825,
      "steps": 13,
      "delta_rms_val": 2.469465970993042,
      "mem_rss_mb": 649.4,
      "mem_peak_rss_mb": 649.4,
      "mem_mps_driver_mb": 1190.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 21,
      "train_kl": 0.037835532410141925,
      "train_reg": 0.0,
      "val_kl": 0.05002529372521573,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11336326599121094,
      "ms_per_step": 8.72025123009315,
      "steps": 13,
      "delta_rms_val": 2.522980213165283,
      "mem_rss_mb": 649.5,
      "mem_peak_rss_mb": 649.5,
      "mem_mps_driver_mb": 1190.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 22,
      "train_kl": 0.03787401779935801,
      "train_reg": 0.0,
      "val_kl": 0.05212677087478542,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11212420463562012,
      "ms_per_step": 8.624938818124624,
      "steps": 13,
      "delta_rms_val": 2.614865779876709,
      "mem_rss_mb": 649.6,
      "mem_peak_rss_mb": 649.6,
      "mem_mps_driver_mb": 1190.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 23,
      "train_kl": 0.03750078858635397,
      "train_reg": 0.0,
      "val_kl": 0.0474531272893853,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11334013938903809,
      "ms_per_step": 8.718472260695238,
      "steps": 13,
      "delta_rms_val": 2.574099540710449,
      "mem_rss_mb": 649.8,
      "mem_peak_rss_mb": 649.8,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 24,
      "train_kl": 0.03892676198779944,
      "train_reg": 0.0,
      "val_kl": 0.04722994752855077,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11262893676757812,
      "ms_per_step": 8.663764366736778,
      "steps": 13,
      "delta_rms_val": 2.4984655380249023,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 25,
      "train_kl": 0.036654634014584214,
      "train_reg": 0.0,
      "val_kl": 0.0467637250336316,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11091113090515137,
      "ms_per_step": 8.531625454242413,
      "steps": 13,
      "delta_rms_val": 2.5112743377685547,
      "mem_rss_mb": 650.2,
      "mem_peak_rss_mb": 650.2,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 26,
      "train_kl": 0.035694354002360984,
      "train_reg": 0.0,
      "val_kl": 0.04736469757481181,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11116504669189453,
      "ms_per_step": 8.551157437838041,
      "steps": 13,
      "delta_rms_val": 2.597850799560547,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 650.3,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 27,
      "train_kl": 0.03546355420595132,
      "train_reg": 0.0,
      "val_kl": 0.050162107396967706,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11208224296569824,
      "ms_per_step": 8.621710997361403,
      "steps": 13,
      "delta_rms_val": 2.623013496398926,
      "mem_rss_mb": 650.5,
      "mem_peak_rss_mb": 650.5,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 28,
      "train_kl": 0.03559139590791969,
      "train_reg": 0.0,
      "val_kl": 0.0481386580628641,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11269712448120117,
      "ms_per_step": 8.669009575477013,
      "steps": 13,
      "delta_rms_val": 2.5139596462249756,
      "mem_rss_mb": 650.6,
      "mem_peak_rss_mb": 650.6,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 29,
      "train_kl": 0.035159992500123596,
      "train_reg": 0.0,
      "val_kl": 0.04912799157948584,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11291909217834473,
      "ms_per_step": 8.686084013718824,
      "steps": 13,
      "delta_rms_val": 2.7023110389709473,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 30,
      "train_kl": 0.03542243725238878,
      "train_reg": 0.0,
      "val_kl": 0.048416089028875425,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11214399337768555,
      "ms_per_step": 8.626461029052734,
      "steps": 13,
      "delta_rms_val": 2.6011195182800293,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 31,
      "train_kl": 0.035675566301586595,
      "train_reg": 0.0,
      "val_kl": 0.05375584671805351,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11176586151123047,
      "ms_per_step": 8.597373962402344,
      "steps": 13,
      "delta_rms_val": 2.650787115097046,
      "mem_rss_mb": 651.0,
      "mem_peak_rss_mb": 651.0,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 32,
      "train_kl": 0.037576926395113404,
      "train_reg": 0.0,
      "val_kl": 0.04694493466942405,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11376476287841797,
      "ms_per_step": 8.751135606032152,
      "steps": 13,
      "delta_rms_val": 2.652787685394287,
      "mem_rss_mb": 651.1,
      "mem_peak_rss_mb": 651.1,
      "mem_mps_driver_mb": 1170.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 33,
      "train_kl": 0.03479917021129074,
      "train_reg": 0.0,
      "val_kl": 0.04970131326181935,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11306595802307129,
      "ms_per_step": 8.697381386390099,
      "steps": 13,
      "delta_rms_val": 2.573890209197998,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1156.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 34,
      "train_kl": 0.03613515258073307,
      "train_reg": 0.0,
      "val_kl": 0.05417429990850073,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.1134641170501709,
      "ms_per_step": 8.7280090038593,
      "steps": 13,
      "delta_rms_val": 2.7069754600524902,
      "mem_rss_mb": 651.4,
      "mem_peak_rss_mb": 651.4,
      "mem_mps_driver_mb": 1156.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 35,
      "train_kl": 0.035722228338951084,
      "train_reg": 0.0,
      "val_kl": 0.04693965251074982,
      "best_val_kl": 0.04611210063484645,
      "best_epoch": 17,
      "epoch_sec": 0.11309003829956055,
      "ms_per_step": 8.699233715350811,
      "steps": 13,
      "delta_rms_val": 2.63492488861084,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1152.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 36,
      "train_kl": 0.0337315300838776,
      "train_reg": 0.0,
      "val_kl": 0.04548024471448418,
      "best_val_kl": 0.04548024471448418,
      "best_epoch": 36,
      "epoch_sec": 0.11323881149291992,
      "ms_per_step": 8.710677807147686,
      "steps": 13,
      "delta_rms_val": 2.5639915466308594,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1132.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 37,
      "train_kl": 0.03475144071188616,
      "train_reg": 0.0,
      "val_kl": 0.04644026728029387,
      "best_val_kl": 0.04548024471448418,
      "best_epoch": 36,
      "epoch_sec": 0.11425495147705078,
      "ms_per_step": 8.788842421311598,
      "steps": 13,
      "delta_rms_val": 2.6878421306610107,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 38,
      "train_kl": 0.03386751689548034,
      "train_reg": 0.0,
      "val_kl": 0.049930094811474646,
      "best_val_kl": 0.04548024471448418,
      "best_epoch": 36,
      "epoch_sec": 0.11522102355957031,
      "ms_per_step": 8.863155658428486,
      "steps": 13,
      "delta_rms_val": 2.7729434967041016,
      "mem_rss_mb": 651.9,
      "mem_peak_rss_mb": 651.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 39,
      "train_kl": 0.0335298517170499,
      "train_reg": 0.0,
      "val_kl": 0.047443625249212105,
      "best_val_kl": 0.04548024471448418,
      "best_epoch": 36,
      "epoch_sec": 0.11422991752624512,
      "ms_per_step": 8.786916732788086,
      "steps": 13,
      "delta_rms_val": 2.6149377822875977,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 40,
      "train_kl": 0.03346756720473993,
      "train_reg": 0.0,
      "val_kl": 0.04728763283557249,
      "best_val_kl": 0.04548024471448418,
      "best_epoch": 36,
      "epoch_sec": 0.11266732215881348,
      "ms_per_step": 8.666717089139498,
      "steps": 13,
      "delta_rms_val": 2.740844249725342,
      "mem_rss_mb": 652.2,
      "mem_peak_rss_mb": 652.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 41,
      "train_kl": 0.03284950687482324,
      "train_reg": 0.0,
      "val_kl": 0.04513388325122172,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11277627944946289,
      "ms_per_step": 8.675098419189453,
      "steps": 13,
      "delta_rms_val": 2.598980665206909,
      "mem_rss_mb": 652.3,
      "mem_peak_rss_mb": 652.3,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 42,
      "train_kl": 0.03365415918706898,
      "train_reg": 0.0,
      "val_kl": 0.05047156749749823,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11263680458068848,
      "ms_per_step": 8.664369583129883,
      "steps": 13,
      "delta_rms_val": 2.7360565662384033,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 43,
      "train_kl": 0.03464328624295014,
      "train_reg": 0.0,
      "val_kl": 0.05448938963558978,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11412405967712402,
      "ms_per_step": 8.778773821317232,
      "steps": 13,
      "delta_rms_val": 2.794517993927002,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 44,
      "train_kl": 0.033825684216614374,
      "train_reg": 0.0,
      "val_kl": 0.05099826791952726,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11239099502563477,
      "ms_per_step": 8.645461155818058,
      "steps": 13,
      "delta_rms_val": 2.7629470825195312,
      "mem_rss_mb": 652.6,
      "mem_peak_rss_mb": 652.6,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 45,
      "train_kl": 0.033242806399567046,
      "train_reg": 0.0,
      "val_kl": 0.05273810608393338,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11298012733459473,
      "ms_per_step": 8.690779025738056,
      "steps": 13,
      "delta_rms_val": 2.7816646099090576,
      "mem_rss_mb": 652.8,
      "mem_peak_rss_mb": 652.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 46,
      "train_kl": 0.033026898154515885,
      "train_reg": 0.0,
      "val_kl": 0.05233370079716547,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11391091346740723,
      "ms_per_step": 8.762377959031324,
      "steps": 13,
      "delta_rms_val": 2.851379156112671,
      "mem_rss_mb": 653.0,
      "mem_peak_rss_mb": 653.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 47,
      "train_kl": 0.03322997105458706,
      "train_reg": 0.0,
      "val_kl": 0.046861428500876594,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11309480667114258,
      "ms_per_step": 8.699600513164814,
      "steps": 13,
      "delta_rms_val": 2.7648086547851562,
      "mem_rss_mb": 653.1,
      "mem_peak_rss_mb": 653.1,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 48,
      "train_kl": 0.033027813596407676,
      "train_reg": 0.0,
      "val_kl": 0.04875206169135371,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11478805541992188,
      "ms_per_step": 8.829850416917067,
      "steps": 13,
      "delta_rms_val": 2.7414045333862305,
      "mem_rss_mb": 653.2,
      "mem_peak_rss_mb": 653.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 49,
      "train_kl": 0.032223542534342176,
      "train_reg": 0.0,
      "val_kl": 0.046976084688801656,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11296629905700684,
      "ms_per_step": 8.68971531207745,
      "steps": 13,
      "delta_rms_val": 2.7632663249969482,
      "mem_rss_mb": 653.3,
      "mem_peak_rss_mb": 653.3,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 50,
      "train_kl": 0.031248120669298874,
      "train_reg": 0.0,
      "val_kl": 0.046112920672628906,
      "best_val_kl": 0.04513388325122172,
      "best_epoch": 41,
      "epoch_sec": 0.11428213119506836,
      "ms_per_step": 8.790933168851412,
      "steps": 13,
      "delta_rms_val": 2.681741952896118,
      "mem_rss_mb": 653.4,
      "mem_peak_rss_mb": 653.4,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 51,
      "train_kl": 0.031263718064562025,
      "train_reg": 0.0,
      "val_kl": 0.04498627318915461,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11229085922241211,
      "ms_per_step": 8.637758401724009,
      "steps": 13,
      "delta_rms_val": 2.7300822734832764,
      "mem_rss_mb": 653.5,
      "mem_peak_rss_mb": 653.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 52,
      "train_kl": 0.03172108768128135,
      "train_reg": 0.0,
      "val_kl": 0.050437179856680565,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11213421821594238,
      "ms_per_step": 8.625709093534029,
      "steps": 13,
      "delta_rms_val": 2.8245761394500732,
      "mem_rss_mb": 653.6,
      "mem_peak_rss_mb": 653.6,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 53,
      "train_kl": 0.03185245146493404,
      "train_reg": 0.0,
      "val_kl": 0.04922121135065476,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11366915702819824,
      "ms_per_step": 8.743781309861403,
      "steps": 13,
      "delta_rms_val": 2.878016948699951,
      "mem_rss_mb": 653.8,
      "mem_peak_rss_mb": 653.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 54,
      "train_kl": 0.03132662105974515,
      "train_reg": 0.0,
      "val_kl": 0.04930746072569395,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11232399940490723,
      "ms_per_step": 8.640307646531324,
      "steps": 13,
      "delta_rms_val": 2.7589571475982666,
      "mem_rss_mb": 653.9,
      "mem_peak_rss_mb": 653.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 55,
      "train_kl": 0.030751570551835257,
      "train_reg": 0.0,
      "val_kl": 0.04625829351127769,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11222386360168457,
      "ms_per_step": 8.632604892437275,
      "steps": 13,
      "delta_rms_val": 2.7632827758789062,
      "mem_rss_mb": 654.0,
      "mem_peak_rss_mb": 654.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 56,
      "train_kl": 0.030741722230467703,
      "train_reg": 0.0,
      "val_kl": 0.04754757422403044,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11335086822509766,
      "ms_per_step": 8.719297555776743,
      "steps": 13,
      "delta_rms_val": 2.7492544651031494,
      "mem_rss_mb": 654.2,
      "mem_peak_rss_mb": 654.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 57,
      "train_kl": 0.03067052001341819,
      "train_reg": 0.0,
      "val_kl": 0.04745141393327514,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11175704002380371,
      "ms_per_step": 8.59669538644644,
      "steps": 13,
      "delta_rms_val": 2.7866246700286865,
      "mem_rss_mb": 654.8,
      "mem_peak_rss_mb": 654.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 58,
      "train_kl": 0.03025890281222768,
      "train_reg": 0.0,
      "val_kl": 0.04778407808491783,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11122465133666992,
      "ms_per_step": 8.555742410513071,
      "steps": 13,
      "delta_rms_val": 2.934795618057251,
      "mem_rss_mb": 654.9,
      "mem_peak_rss_mb": 654.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 59,
      "train_kl": 0.03049819018674739,
      "train_reg": 0.0,
      "val_kl": 0.04808067636759609,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11182308197021484,
      "ms_per_step": 8.601775536170372,
      "steps": 13,
      "delta_rms_val": 2.896728038787842,
      "mem_rss_mb": 655.1,
      "mem_peak_rss_mb": 655.1,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 60,
      "train_kl": 0.02974192365560969,
      "train_reg": 0.0,
      "val_kl": 0.05102373848615949,
      "best_val_kl": 0.04498627318915461,
      "best_epoch": 51,
      "epoch_sec": 0.11364412307739258,
      "ms_per_step": 8.74185562133789,
      "steps": 13,
      "delta_rms_val": 2.9288172721862793,
      "mem_rss_mb": 655.2,
      "mem_peak_rss_mb": 655.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 61,
      "train_kl": 0.030054786213357006,
      "train_reg": 0.0,
      "val_kl": 0.044677302154086294,
      "best_val_kl": 0.044677302154086294,
      "best_epoch": 61,
      "epoch_sec": 0.11336874961853027,
      "ms_per_step": 8.720673047579252,
      "steps": 13,
      "delta_rms_val": 2.9099419116973877,
      "mem_rss_mb": 655.4,
      "mem_peak_rss_mb": 655.4,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 62,
      "train_kl": 0.029988835592921897,
      "train_reg": 0.0,
      "val_kl": 0.04467706940771413,
      "best_val_kl": 0.044677302154086294,
      "best_epoch": 61,
      "epoch_sec": 0.11203503608703613,
      "ms_per_step": 8.618079699002779,
      "steps": 13,
      "delta_rms_val": 2.8747341632843018,
      "mem_rss_mb": 655.5,
      "mem_peak_rss_mb": 655.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 63,
      "train_kl": 0.030459738155224556,
      "train_reg": 0.0,
      "val_kl": 0.050476646274620944,
      "best_val_kl": 0.044677302154086294,
      "best_epoch": 61,
      "epoch_sec": 0.1120309829711914,
      "ms_per_step": 8.617767920860878,
      "steps": 13,
      "delta_rms_val": 3.0900416374206543,
      "mem_rss_mb": 655.7,
      "mem_peak_rss_mb": 655.7,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 64,
      "train_kl": 0.03043483308337846,
      "train_reg": 0.0,
      "val_kl": 0.0463780528323602,
      "best_val_kl": 0.044677302154086294,
      "best_epoch": 61,
      "epoch_sec": 0.11284923553466797,
      "ms_per_step": 8.68071042574369,
      "steps": 13,
      "delta_rms_val": 2.948532819747925,
      "mem_rss_mb": 655.8,
      "mem_peak_rss_mb": 655.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 65,
      "train_kl": 0.029755871924006083,
      "train_reg": 0.0,
      "val_kl": 0.047750062998754714,
      "best_val_kl": 0.044677302154086294,
      "best_epoch": 61,
      "epoch_sec": 0.11431503295898438,
      "ms_per_step": 8.793464073768028,
      "steps": 13,
      "delta_rms_val": 2.901451826095581,
      "mem_rss_mb": 655.9,
      "mem_peak_rss_mb": 655.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 66,
      "train_kl": 0.03029996011665401,
      "train_reg": 0.0,
      "val_kl": 0.044557277010932955,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11164474487304688,
      "ms_per_step": 8.588057297926683,
      "steps": 13,
      "delta_rms_val": 2.816265821456909,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 67,
      "train_kl": 0.030307967752119167,
      "train_reg": 0.0,
      "val_kl": 0.046891933983102464,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.1123514175415039,
      "ms_per_step": 8.64241673396184,
      "steps": 13,
      "delta_rms_val": 2.8591482639312744,
      "mem_rss_mb": 656.2,
      "mem_peak_rss_mb": 656.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 68,
      "train_kl": 0.029426467097425107,
      "train_reg": 0.0,
      "val_kl": 0.049218516487178496,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11344003677368164,
      "ms_per_step": 8.726156674898588,
      "steps": 13,
      "delta_rms_val": 2.816624641418457,
      "mem_rss_mb": 656.3,
      "mem_peak_rss_mb": 656.3,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 69,
      "train_kl": 0.03118446502557197,
      "train_reg": 0.0,
      "val_kl": 0.0452710319669043,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11372113227844238,
      "ms_per_step": 8.747779406034029,
      "steps": 13,
      "delta_rms_val": 2.809691905975342,
      "mem_rss_mb": 656.5,
      "mem_peak_rss_mb": 656.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 70,
      "train_kl": 0.030257700454234173,
      "train_reg": 0.0,
      "val_kl": 0.04563613890864009,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11212706565856934,
      "ms_per_step": 8.625158896813026,
      "steps": 13,
      "delta_rms_val": 2.7857918739318848,
      "mem_rss_mb": 656.6,
      "mem_peak_rss_mb": 656.6,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 71,
      "train_kl": 0.030215132595630755,
      "train_reg": 0.0,
      "val_kl": 0.04836072526919512,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11451005935668945,
      "ms_per_step": 8.808466104360727,
      "steps": 13,
      "delta_rms_val": 2.862262725830078,
      "mem_rss_mb": 656.7,
      "mem_peak_rss_mb": 656.7,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 72,
      "train_kl": 0.028702543743930387,
      "train_reg": 0.0,
      "val_kl": 0.045950526245266916,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11307716369628906,
      "ms_per_step": 8.698243361253004,
      "steps": 13,
      "delta_rms_val": 2.858535051345825,
      "mem_rss_mb": 656.9,
      "mem_peak_rss_mb": 656.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 73,
      "train_kl": 0.029326597888405415,
      "train_reg": 0.0,
      "val_kl": 0.0472449509466229,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11364579200744629,
      "ms_per_step": 8.741984000572792,
      "steps": 13,
      "delta_rms_val": 2.790717840194702,
      "mem_rss_mb": 657.0,
      "mem_peak_rss_mb": 657.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 74,
      "train_kl": 0.02931906981042654,
      "train_reg": 0.0,
      "val_kl": 0.05069950804321969,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11247396469116211,
      "ms_per_step": 8.6518434377817,
      "steps": 13,
      "delta_rms_val": 2.8932998180389404,
      "mem_rss_mb": 657.1,
      "mem_peak_rss_mb": 657.1,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 75,
      "train_kl": 0.029212352826169942,
      "train_reg": 0.0,
      "val_kl": 0.04958469217714319,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11264276504516602,
      "ms_per_step": 8.664828080397387,
      "steps": 13,
      "delta_rms_val": 2.954314947128296,
      "mem_rss_mb": 657.2,
      "mem_peak_rss_mb": 657.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 76,
      "train_kl": 0.029193544075698893,
      "train_reg": 0.0,
      "val_kl": 0.052568118047652136,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.1121528148651123,
      "ms_per_step": 8.627139605008638,
      "steps": 13,
      "delta_rms_val": 2.9820303916931152,
      "mem_rss_mb": 657.3,
      "mem_peak_rss_mb": 657.3,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 77,
      "train_kl": 0.02861209394819353,
      "train_reg": 0.0,
      "val_kl": 0.04935972309868716,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11166715621948242,
      "ms_per_step": 8.589781247652494,
      "steps": 13,
      "delta_rms_val": 2.867485284805298,
      "mem_rss_mb": 657.5,
      "mem_peak_rss_mb": 657.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 78,
      "train_kl": 0.02807720846960527,
      "train_reg": 0.0,
      "val_kl": 0.04747558877624891,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11273002624511719,
      "ms_per_step": 8.67154048039363,
      "steps": 13,
      "delta_rms_val": 2.806529998779297,
      "mem_rss_mb": 657.6,
      "mem_peak_rss_mb": 657.6,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 79,
      "train_kl": 0.028764587200123534,
      "train_reg": 0.0,
      "val_kl": 0.049304144454935056,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11232423782348633,
      "ms_per_step": 8.640325986422026,
      "steps": 13,
      "delta_rms_val": 2.802999258041382,
      "mem_rss_mb": 657.8,
      "mem_peak_rss_mb": 657.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 80,
      "train_kl": 0.02975844677198314,
      "train_reg": 0.0,
      "val_kl": 0.05194797297912877,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11304306983947754,
      "ms_per_step": 8.695620756882887,
      "steps": 13,
      "delta_rms_val": 2.850696086883545,
      "mem_rss_mb": 657.9,
      "mem_peak_rss_mb": 657.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 81,
      "train_kl": 0.028875260030263545,
      "train_reg": 0.0,
      "val_kl": 0.05173708543058625,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11131596565246582,
      "ms_per_step": 8.562766588651217,
      "steps": 13,
      "delta_rms_val": 2.9799654483795166,
      "mem_rss_mb": 658.0,
      "mem_peak_rss_mb": 658.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 82,
      "train_kl": 0.02827074471391755,
      "train_reg": 0.0,
      "val_kl": 0.04701680861620937,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11233806610107422,
      "ms_per_step": 8.641389700082632,
      "steps": 13,
      "delta_rms_val": 2.9216232299804688,
      "mem_rss_mb": 658.1,
      "mem_peak_rss_mb": 658.1,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 83,
      "train_kl": 0.028329583628443292,
      "train_reg": 0.0,
      "val_kl": 0.04869074592000174,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.1135408878326416,
      "ms_per_step": 8.733914448664738,
      "steps": 13,
      "delta_rms_val": 2.9135289192199707,
      "mem_rss_mb": 658.2,
      "mem_peak_rss_mb": 658.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 84,
      "train_kl": 0.030330059410090374,
      "train_reg": 0.0,
      "val_kl": 0.05705960269386635,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11311674118041992,
      "ms_per_step": 8.701287783109224,
      "steps": 13,
      "delta_rms_val": 2.9305307865142822,
      "mem_rss_mb": 658.4,
      "mem_peak_rss_mb": 658.4,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 85,
      "train_kl": 0.03146076679176725,
      "train_reg": 0.0,
      "val_kl": 0.04853765018617398,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11383295059204102,
      "ms_per_step": 8.756380814772387,
      "steps": 13,
      "delta_rms_val": 2.65165114402771,
      "mem_rss_mb": 658.5,
      "mem_peak_rss_mb": 658.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 86,
      "train_kl": 0.029255810910944723,
      "train_reg": 0.0,
      "val_kl": 0.048024076461562926,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11342883110046387,
      "ms_per_step": 8.725294700035683,
      "steps": 13,
      "delta_rms_val": 2.9803872108459473,
      "mem_rss_mb": 658.6,
      "mem_peak_rss_mb": 658.6,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 87,
      "train_kl": 0.029393284609605982,
      "train_reg": 0.0,
      "val_kl": 0.04563144716383755,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11541223526000977,
      "ms_per_step": 8.877864250769981,
      "steps": 13,
      "delta_rms_val": 2.973012685775757,
      "mem_rss_mb": 658.7,
      "mem_peak_rss_mb": 658.7,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 88,
      "train_kl": 0.028722016267745416,
      "train_reg": 0.0,
      "val_kl": 0.05095096515202431,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11499190330505371,
      "ms_per_step": 8.84553102346567,
      "steps": 13,
      "delta_rms_val": 2.9539430141448975,
      "mem_rss_mb": 658.9,
      "mem_peak_rss_mb": 658.9,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 89,
      "train_kl": 0.02795486571476294,
      "train_reg": 0.0,
      "val_kl": 0.0467685283395974,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.1147611141204834,
      "ms_per_step": 8.827778009267954,
      "steps": 13,
      "delta_rms_val": 2.9693524837493896,
      "mem_rss_mb": 659.0,
      "mem_peak_rss_mb": 659.0,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 90,
      "train_kl": 0.02711372266064584,
      "train_reg": 0.0,
      "val_kl": 0.049134424422609874,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11284136772155762,
      "ms_per_step": 8.680105209350586,
      "steps": 13,
      "delta_rms_val": 2.8727259635925293,
      "mem_rss_mb": 659.1,
      "mem_peak_rss_mb": 659.1,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 91,
      "train_kl": 0.027369196811482983,
      "train_reg": 0.0,
      "val_kl": 0.04586608352496861,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11295723915100098,
      "ms_per_step": 8.689018396230844,
      "steps": 13,
      "delta_rms_val": 2.9604153633117676,
      "mem_rss_mb": 659.2,
      "mem_peak_rss_mb": 659.2,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 92,
      "train_kl": 0.027069583685786876,
      "train_reg": 0.0,
      "val_kl": 0.0476788646413888,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11361980438232422,
      "ms_per_step": 8.739984952486479,
      "steps": 13,
      "delta_rms_val": 3.0617594718933105,
      "mem_rss_mb": 659.3,
      "mem_peak_rss_mb": 659.3,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 93,
      "train_kl": 0.027443964756594844,
      "train_reg": 0.0,
      "val_kl": 0.05080085170751219,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11205506324768066,
      "ms_per_step": 8.61962024982159,
      "steps": 13,
      "delta_rms_val": 3.1737160682678223,
      "mem_rss_mb": 659.4,
      "mem_peak_rss_mb": 659.4,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 94,
      "train_kl": 0.02816013589847846,
      "train_reg": 0.0,
      "val_kl": 0.047525706387002674,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11446022987365723,
      "ms_per_step": 8.804633067204403,
      "steps": 13,
      "delta_rms_val": 2.8374035358428955,
      "mem_rss_mb": 659.5,
      "mem_peak_rss_mb": 659.5,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    },
    {
      "epoch": 95,
      "train_kl": 0.02958550978247338,
      "train_reg": 0.0,
      "val_kl": 0.050754533641642605,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11212015151977539,
      "ms_per_step": 8.624627039982723,
      "steps": 13,
      "delta_rms_val": 2.9708657264709473,
      "mem_rss_mb": 659.7,
      "mem_peak_rss_mb": 659.7,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.8
    },
    {
      "epoch": 96,
      "train_kl": 0.028059466707506146,
      "train_reg": 0.0,
      "val_kl": 0.05130823758581565,
      "best_val_kl": 0.044557277010932955,
      "best_epoch": 66,
      "epoch_sec": 0.11149072647094727,
      "ms_per_step": 8.576209728534405,
      "steps": 13,
      "delta_rms_val": 3.020777463912964,
      "mem_rss_mb": 659.8,
      "mem_peak_rss_mb": 659.8,
      "mem_mps_driver_mb": 1096.1,
      "mem_mps_alloc_mb": 3.9
    }
  ],
  "duration_seconds": 17.20961904525757,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 660 MB; peak mps_driver_allocated 1238 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.96,
      "used_gb": 6.59,
      "percent": 62.7
    },
    "epoch_sec_median": 0.11307716369628906,
    "epoch_sec_first": 0.3115088939666748,
    "steps_per_epoch": 13,
    "segments": 195
  },
  "model": {
    "name": "StackResidual[features_only](conv, enc_in=9)",
    "params_total": 45072,
    "params_trainable": 45072,
    "arch_hparams": {
      "model_type": "conv",
      "context": 6,
      "hidden": 64,
      "layers": 3,
      "dropout": 0.0,
      "model_input": "features_only",
      "in_ch": 9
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
      "frozen": true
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
    "frozen": true
  },
  "run_id": "az_stack_features_only_s42",
  "arch": "stack_residual",
  "model_input": "features_only",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "full_chrom_rows": {
    "train": {
      "1": 4509,
      "2": 4631,
      "3": 3794,
      "4": 3716,
      "5": 3451,
      "7": 3074,
      "8": 2803,
      "10": 2615,
      "11": 2607,
      "12": 2588,
      "13": 1921,
      "14": 1715,
      "15": 1531,
      "16": 1569,
      "17": 1552,
      "18": 1478,
      "19": 1082,
      "20": 1219,
      "21": 687,
      "22": 682
    },
    "val": {
      "6": 3342
    },
    "test": {
      "9": 2204
    }
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "runs/archzoo/az_stack_features_only_s42/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "runs/archzoo/az_stack_features_only_s42/metrics.json"
  ],
  "predictions": "runs/archzoo/az_stack_features_only_s42/test_predictions.npz",
  "log": "runs/archzoo/az_stack_features_only_s42/train.log"
}
```

## Notes / caveats

features_only ablation: input = 9 base features only, no teacher log-probs, logits = model output, lam=0.

## Conclusion

StackResidual[features_only] conv (ctx 6, hidden 64, layers 3) 9f (no HiC) seed 42: best val(chr6) KL 0.04456 at epoch 66 (96/200 epochs, cap_binding=False); test(chr9) KL 0.04294, Sp 0.9242; reload_delta=0.00e+00

