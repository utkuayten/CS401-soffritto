# Run az_stack_mlp_10f_s42

- **created_at:** 2026-12-27T15:31:08+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 10f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](mlp, enc_in=10)", "params_total": 64272, "params_trainable": 64272, "arch_hparams": {"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "model_input": "stack", "in_ch": 26}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_stack_mlp_10f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 42, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_mlp_10f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 10f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 10 --hic_col HiC --model_input stack --model_type mlp --context 4 --hidden 256 --layers 1 --dropout 0.1 --lr 0.0006254570938720956 --weight_decay 0.002128610880058942 --lam 0.006219189854745831 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 42 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_mlp_10f_s42 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 10f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 20.667606592178345 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 660 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.82, "used_gb": 6.73, "percent": 63.6}, "epoch_sec_median": 0.1161799430847168, "epoch_sec_first": 0.3071739673614502, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=4 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.006219189854745831 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02852 | 0.03684 | 0.3072 | 23.63 | 1246 | 630.8 |
| 2 | 0.02742 | 0.03672 | 0.1004 | 7.723 | 1246 | 634.2 |
| 3 | 0.02714 | 0.03674 | 0.09793 | 7.533 | 1246 | 634.6 |
| 4 | 0.02702 | 0.03701 | 0.09847 | 7.575 | 1246 | 635.1 |
| 5 | 0.02690 | 0.03677 | 0.09978 | 7.675 | 1246 | 635.4 |
| 6 | 0.02678 | 0.03660 | 0.1072 | 8.244 | 1246 | 635.5 |
| 7 | 0.02675 | 0.03710 | 0.1047 | 8.055 | 1246 | 637 |
| 8 | 0.02684 | 0.03673 | 0.1047 | 8.055 | 1246 | 637.1 |
| 9 | 0.02668 | 0.03683 | 0.1044 | 8.032 | 1246 | 637.6 |
| 10 | 0.02665 | 0.03729 | 0.1096 | 8.431 | 1246 | 637.7 |
| 11 | 0.02670 | 0.03651 | 0.1162 | 8.937 | 1246 | 638.2 |
| 12 | 0.02657 | 0.03636 | 0.1058 | 8.141 | 1246 | 638.3 |
| 13 | 0.02662 | 0.03630 | 0.1045 | 8.041 | 1246 | 638.5 |
| 14 | 0.02643 | 0.03635 | 0.1007 | 7.743 | 1246 | 638.6 |
| 15 | 0.02641 | 0.03628 | 0.09685 | 7.45 | 1246 | 638.8 |
| 16 | 0.02643 | 0.03626 | 0.09746 | 7.497 | 1246 | 639.8 |
| 17 | 0.02646 | 0.03629 | 0.09734 | 7.488 | 1246 | 639.9 |
| 18 | 0.02636 | 0.03619 | 0.09772 | 7.517 | 1246 | 640 |
| 19 | 0.02635 | 0.03622 | 0.09762 | 7.509 | 1246 | 640.1 |
| 20 | 0.02636 | 0.03641 | 0.09772 | 7.517 | 1198 | 640.3 |
| 21 | 0.02632 | 0.03687 | 0.09941 | 7.647 | 1198 | 640.5 |
| 22 | 0.02636 | 0.03603 | 0.1058 | 8.136 | 1198 | 640.5 |
| 23 | 0.02621 | 0.03639 | 0.1037 | 7.974 | 1198 | 641 |
| 24 | 0.02622 | 0.03621 | 0.1023 | 7.87 | 1198 | 641.2 |
| 25 | 0.02616 | 0.03666 | 0.1016 | 7.817 | 1178 | 641.3 |
| 26 | 0.02612 | 0.03615 | 0.1069 | 8.222 | 1178 | 641.3 |
| 27 | 0.02612 | 0.03603 | 0.1152 | 8.863 | 1178 | 641.6 |
| 28 | 0.02611 | 0.03599 | 0.1354 | 10.42 | 1178 | 641.7 |
| 29 | 0.02607 | 0.03633 | 0.1057 | 8.13 | 1178 | 641.8 |
| 30 | 0.02609 | 0.03634 | 0.1028 | 7.909 | 1178 | 641.9 |
| 31 | 0.02603 | 0.03604 | 0.1041 | 8.009 | 1178 | 642 |
| 32 | 0.02606 | 0.03593 | 0.1086 | 8.351 | 1178 | 642.1 |
| 33 | 0.02597 | 0.03600 | 0.1022 | 7.862 | 1178 | 642.3 |
| 34 | 0.02589 | 0.03618 | 0.1028 | 7.91 | 1178 | 642.3 |
| 35 | 0.02586 | 0.03639 | 0.1033 | 7.949 | 1178 | 642.4 |
| 36 | 0.02594 | 0.03633 | 0.1051 | 8.085 | 1164 | 642.5 |
| 37 | 0.02584 | 0.03614 | 0.1133 | 8.712 | 1162 | 642.6 |
| 38 | 0.02590 | 0.03645 | 0.1384 | 10.64 | 1160 | 642.7 |
| 39 | 0.02596 | 0.03620 | 0.1565 | 12.04 | 1104 | 642.9 |
| 40 | 0.02583 | 0.03617 | 0.1523 | 11.72 | 1104 | 644 |
| 41 | 0.02585 | 0.03607 | 0.1607 | 12.36 | 1104 | 644.1 |
| 42 | 0.02583 | 0.03642 | 0.1548 | 11.91 | 1104 | 644.2 |
| 43 | 0.02592 | 0.03621 | 0.1594 | 12.26 | 1104 | 644.4 |
| 44 | 0.02578 | 0.03643 | 0.1532 | 11.79 | 1104 | 644.5 |
| 45 | 0.02577 | 0.03637 | 0.1539 | 11.84 | 1104 | 644.6 |
| 46 | 0.02572 | 0.03635 | 0.1574 | 12.11 | 1104 | 644.7 |
| 47 | 0.02575 | 0.03591 | 0.1493 | 11.48 | 1104 | 644.8 |
| 48 | 0.02567 | 0.03614 | 0.1075 | 8.271 | 1104 | 644.9 |
| 49 | 0.02559 | 0.03600 | 0.1051 | 8.086 | 1104 | 645.4 |
| 50 | 0.02560 | 0.03638 | 0.1034 | 7.953 | 1104 | 645.6 |
| 51 | 0.02563 | 0.03590 | 0.1065 | 8.189 | 1104 | 645.8 |
| 52 | 0.02569 | 0.03617 | 0.1116 | 8.586 | 1104 | 645.8 |
| 53 | 0.02564 | 0.03615 | 0.1334 | 10.26 | 1104 | 646 |
| 54 | 0.02562 | 0.03584 | 0.147 | 11.31 | 1104 | 646.1 |
| 55 | 0.02555 | 0.03590 | 0.1078 | 8.292 | 1104 | 646.2 |
| 56 | 0.02561 | 0.03593 | 0.1035 | 7.962 | 1104 | 646.3 |
| 57 | 0.02561 | 0.03594 | 0.1021 | 7.851 | 1104 | 646.4 |
| 58 | 0.02551 | 0.03591 | 0.1073 | 8.256 | 1104 | 646.5 |
| 59 | 0.02548 | 0.03595 | 0.1164 | 8.95 | 1104 | 647 |
| 60 | 0.02544 | 0.03589 | 0.1347 | 10.36 | 1104 | 647.1 |
| 61 | 0.02544 | 0.03613 | 0.1538 | 11.83 | 1104 | 647.2 |
| 62 | 0.02552 | 0.03619 | 0.1616 | 12.43 | 1104 | 647.4 |
| 63 | 0.02556 | 0.03613 | 0.1542 | 11.86 | 1104 | 647.5 |
| 64 | 0.02546 | 0.03625 | 0.1485 | 11.42 | 1104 | 647.6 |
| 65 | 0.02539 | 0.03574 | 0.149 | 11.46 | 1104 | 650 |
| 66 | 0.02533 | 0.03578 | 0.1104 | 8.494 | 1104 | 650.1 |
| 67 | 0.02536 | 0.03573 | 0.1046 | 8.044 | 1104 | 650.2 |
| 68 | 0.02547 | 0.03632 | 0.1038 | 7.984 | 1104 | 650.3 |
| 69 | 0.02545 | 0.03615 | 0.108 | 8.307 | 1104 | 650.4 |
| 70 | 0.02532 | 0.03609 | 0.1141 | 8.781 | 1104 | 650.6 |
| 71 | 0.02530 | 0.03582 | 0.1363 | 10.49 | 1104 | 650.7 |
| 72 | 0.02528 | 0.03617 | 0.1464 | 11.26 | 1104 | 650.8 |
| 73 | 0.02544 | 0.03631 | 0.1514 | 11.65 | 1104 | 650.9 |
| 74 | 0.02536 | 0.03574 | 0.1555 | 11.96 | 1104 | 651 |
| 75 | 0.02534 | 0.03587 | 0.1458 | 11.22 | 1104 | 651.1 |
| 76 | 0.02522 | 0.03602 | 0.1637 | 12.59 | 1104 | 651.2 |
| 77 | 0.02524 | 0.03603 | 0.1505 | 11.58 | 1104 | 651.3 |
| 78 | 0.02516 | 0.03562 | 0.1551 | 11.93 | 1104 | 651.4 |
| 79 | 0.02531 | 0.03572 | 0.1091 | 8.396 | 1104 | 651.5 |
| 80 | 0.02536 | 0.03549 | 0.1032 | 7.938 | 1104 | 651.7 |
| 81 | 0.02522 | 0.03618 | 0.1003 | 7.713 | 1104 | 651.8 |
| 82 | 0.02528 | 0.03610 | 0.09742 | 7.494 | 1104 | 651.9 |
| 83 | 0.02539 | 0.03603 | 0.09897 | 7.613 | 1104 | 652 |
| 84 | 0.02525 | 0.03608 | 0.1047 | 8.056 | 1104 | 652 |
| 85 | 0.02525 | 0.03577 | 0.1138 | 8.755 | 1104 | 652.1 |
| 86 | 0.02523 | 0.03614 | 0.1362 | 10.47 | 1104 | 652.3 |
| 87 | 0.02521 | 0.03589 | 0.1614 | 12.41 | 1104 | 652.4 |
| 88 | 0.02510 | 0.03602 | 0.1496 | 11.51 | 1104 | 652.5 |
| 89 | 0.02505 | 0.03606 | 0.1617 | 12.44 | 1104 | 652.6 |
| 90 | 0.02524 | 0.03643 | 0.152 | 11.69 | 1104 | 652.8 |
| 91 | 0.02515 | 0.03616 | 0.1541 | 11.86 | 1104 | 653.7 |
| 92 | 0.02517 | 0.03579 | 0.1573 | 12.1 | 1104 | 653.8 |
| 93 | 0.02522 | 0.03565 | 0.1536 | 11.82 | 1104 | 654 |
| 94 | 0.02509 | 0.03590 | 0.1468 | 11.29 | 1104 | 654.1 |
| 95 | 0.02500 | 0.03596 | 0.1514 | 11.65 | 1104 | 654.1 |
| 96 | 0.02520 | 0.03582 | 0.1571 | 12.08 | 1104 | 655.2 |
| 97 | 0.02512 | 0.03611 | 0.1511 | 11.62 | 1104 | 655.3 |
| 98 | 0.02502 | 0.03571 | 0.158 | 12.15 | 1104 | 655.4 |
| 99 | 0.02503 | 0.03561 | 0.149 | 11.46 | 1104 | 655.5 |
| 100 | 0.02497 | 0.03559 | 0.1539 | 11.84 | 1104 | 655.6 |
| 101 | 0.02506 | 0.03582 | 0.1556 | 11.97 | 1104 | 655.8 |
| 102 | 0.02500 | 0.03625 | 0.1498 | 11.53 | 1104 | 655.9 |
| 103 | 0.02494 | 0.03633 | 0.1582 | 12.17 | 1104 | 656 |
| 104 | 0.02488 | 0.03592 | 0.1502 | 11.55 | 1104 | 656.5 |
| 105 | 0.02496 | 0.03604 | 0.1572 | 12.09 | 1104 | 659.1 |
| 106 | 0.02513 | 0.03637 | 0.157 | 12.08 | 1104 | 659.2 |
| 107 | 0.02506 | 0.03611 | 0.1543 | 11.87 | 1104 | 659.4 |
| 108 | 0.02501 | 0.03609 | 0.1612 | 12.4 | 1104 | 659.5 |
| 109 | 0.02500 | 0.03594 | 0.1608 | 12.37 | 1104 | 659.6 |
| 110 | 0.02488 | 0.03631 | 0.1544 | 11.88 | 1104 | 659.6 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.03549181724742093,
    "best_epoch": 80,
    "epochs_run": 110,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03549181726292256,
      "MAE": 0.009398925213266877,
      "MSE": 0.00022368118822606786,
      "RMSE": 0.014955975000850592,
      "SpearmanR": 0.942489726251748,
      "Wasserstein": 0.40727167677318715,
      "KSstat": 0.2865424895272292,
      "KL_batchmean_rows": 0.03549181724742093
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03549181726292256,
          "MAE": 0.009398925213266877,
          "MSE": 0.00022368118822606786,
          "RMSE": 0.014955975000850592,
          "SpearmanR": 0.942489726251748,
          "Wasserstein": 0.40727167677318715,
          "KSstat": 0.2865424895272292,
          "KL_batchmean_rows": 0.03549181724742093
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.07545367628335953
      }
    },
    "test": {
      "KL": 0.037483284002068476,
      "MAE": 0.009444698138303021,
      "MSE": 0.00023808665108914138,
      "RMSE": 0.015430056742900895,
      "SpearmanR": 0.9315825714358228,
      "Wasserstein": 0.4206744716914381,
      "KSstat": 0.2798888384754991,
      "KL_batchmean_rows": 0.037483283831193134
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.037483284002068476,
          "MAE": 0.009444698138303021,
          "MSE": 0.00023808665108914138,
          "RMSE": 0.015430056742900895,
          "SpearmanR": 0.9315825714358228,
          "Wasserstein": 0.4206744716914381,
          "KSstat": 0.2798888384754991,
          "KL_batchmean_rows": 0.037483283831193134
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.07214866578578949
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.02851939638507037,
      "train_reg": 0.039769868781673705,
      "val_kl": 0.03684289728089581,
      "best_val_kl": 0.03684289728089581,
      "best_epoch": 1,
      "epoch_sec": 0.3071739673614502,
      "ms_per_step": 23.628766720111553,
      "steps": 13,
      "delta_rms_val": 0.026688016951084137,
      "mem_rss_mb": 630.8,
      "mem_peak_rss_mb": 633.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.02741853205019972,
      "train_reg": 0.018520120991242936,
      "val_kl": 0.03671690776642527,
      "best_val_kl": 0.03671690776642527,
      "best_epoch": 2,
      "epoch_sec": 0.10039377212524414,
      "ms_per_step": 7.722597855788011,
      "steps": 13,
      "delta_rms_val": 0.035318855196237564,
      "mem_rss_mb": 634.2,
      "mem_peak_rss_mb": 634.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.027135448749381473,
      "train_reg": 0.025457401238449705,
      "val_kl": 0.03674013422976006,
      "best_val_kl": 0.03671690776642527,
      "best_epoch": 2,
      "epoch_sec": 0.09792590141296387,
      "ms_per_step": 7.532761647151067,
      "steps": 13,
      "delta_rms_val": 0.04202866926789284,
      "mem_rss_mb": 634.6,
      "mem_peak_rss_mb": 634.6,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.027017609964580976,
      "train_reg": 0.030688238441768996,
      "val_kl": 0.03701468730092273,
      "best_val_kl": 0.03671690776642527,
      "best_epoch": 2,
      "epoch_sec": 0.09847283363342285,
      "ms_per_step": 7.574833356417143,
      "steps": 13,
      "delta_rms_val": 0.04197237268090248,
      "mem_rss_mb": 635.1,
      "mem_peak_rss_mb": 635.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.02689841658596562,
      "train_reg": 0.030568344755001666,
      "val_kl": 0.03677120589618383,
      "best_val_kl": 0.03671690776642527,
      "best_epoch": 2,
      "epoch_sec": 0.09977912902832031,
      "ms_per_step": 7.675317617563101,
      "steps": 13,
      "delta_rms_val": 0.04862218722701073,
      "mem_rss_mb": 635.4,
      "mem_peak_rss_mb": 635.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.026777055037199855,
      "train_reg": 0.03719356620852134,
      "val_kl": 0.036600720610368044,
      "best_val_kl": 0.036600720610368044,
      "best_epoch": 6,
      "epoch_sec": 0.1071779727935791,
      "ms_per_step": 8.244459445659931,
      "steps": 13,
      "delta_rms_val": 0.046064991503953934,
      "mem_rss_mb": 635.5,
      "mem_peak_rss_mb": 635.5,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.02674561388566257,
      "train_reg": 0.03896640859900524,
      "val_kl": 0.03709693921941224,
      "best_val_kl": 0.036600720610368044,
      "best_epoch": 6,
      "epoch_sec": 0.1047201156616211,
      "ms_per_step": 8.055393512432392,
      "steps": 13,
      "delta_rms_val": 0.04888340085744858,
      "mem_rss_mb": 637.0,
      "mem_peak_rss_mb": 637.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.02683652910066593,
      "train_reg": 0.03882308817862538,
      "val_kl": 0.03672900672627086,
      "best_val_kl": 0.036600720610368044,
      "best_epoch": 6,
      "epoch_sec": 0.10471487045288086,
      "ms_per_step": 8.054990034836988,
      "steps": 13,
      "delta_rms_val": 0.04595602676272392,
      "mem_rss_mb": 637.1,
      "mem_peak_rss_mb": 637.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.026675945831691195,
      "train_reg": 0.04262358087621277,
      "val_kl": 0.03682738980346558,
      "best_val_kl": 0.036600720610368044,
      "best_epoch": 6,
      "epoch_sec": 0.10441899299621582,
      "ms_per_step": 8.03223023047814,
      "steps": 13,
      "delta_rms_val": 0.04705888777971268,
      "mem_rss_mb": 637.6,
      "mem_peak_rss_mb": 637.6,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.026650415177905264,
      "train_reg": 0.03869817960255893,
      "val_kl": 0.03729393506346232,
      "best_val_kl": 0.036600720610368044,
      "best_epoch": 6,
      "epoch_sec": 0.10960197448730469,
      "ms_per_step": 8.430921114408052,
      "steps": 13,
      "delta_rms_val": 0.05019566789269447,
      "mem_rss_mb": 637.7,
      "mem_peak_rss_mb": 637.7,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.026703527413348693,
      "train_reg": 0.04514575545195955,
      "val_kl": 0.03650532549240639,
      "best_val_kl": 0.03650532549240639,
      "best_epoch": 11,
      "epoch_sec": 0.1161799430847168,
      "ms_per_step": 8.93691869882437,
      "steps": 13,
      "delta_rms_val": 0.041930072009563446,
      "mem_rss_mb": 638.2,
      "mem_peak_rss_mb": 638.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.026566139964813433,
      "train_reg": 0.04756769904924874,
      "val_kl": 0.036355097915674275,
      "best_val_kl": 0.036355097915674275,
      "best_epoch": 12,
      "epoch_sec": 0.10583019256591797,
      "ms_per_step": 8.140784043532152,
      "steps": 13,
      "delta_rms_val": 0.04298992455005646,
      "mem_rss_mb": 638.3,
      "mem_peak_rss_mb": 638.3,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.026618964597535485,
      "train_reg": 0.035100077675311855,
      "val_kl": 0.03629595963303557,
      "best_val_kl": 0.03629595963303557,
      "best_epoch": 13,
      "epoch_sec": 0.10453510284423828,
      "ms_per_step": 8.041161757249098,
      "steps": 13,
      "delta_rms_val": 0.055278219282627106,
      "mem_rss_mb": 638.5,
      "mem_peak_rss_mb": 638.5,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.026426685642958754,
      "train_reg": 0.04978775538120109,
      "val_kl": 0.03634938508109777,
      "best_val_kl": 0.03629595963303557,
      "best_epoch": 13,
      "epoch_sec": 0.1006619930267334,
      "ms_per_step": 7.743230232825646,
      "steps": 13,
      "delta_rms_val": 0.050630152225494385,
      "mem_rss_mb": 638.6,
      "mem_peak_rss_mb": 638.6,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.02640604095659865,
      "train_reg": 0.047250225922613756,
      "val_kl": 0.03628170736966813,
      "best_val_kl": 0.03628170736966813,
      "best_epoch": 15,
      "epoch_sec": 0.09685182571411133,
      "ms_per_step": 7.450140439547026,
      "steps": 13,
      "delta_rms_val": 0.04785386472940445,
      "mem_rss_mb": 638.8,
      "mem_peak_rss_mb": 638.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.026432159116369244,
      "train_reg": 0.04625812875396914,
      "val_kl": 0.03625981256850106,
      "best_val_kl": 0.03625981256850106,
      "best_epoch": 16,
      "epoch_sec": 0.09745621681213379,
      "ms_per_step": 7.49663206247183,
      "steps": 13,
      "delta_rms_val": 0.046102434396743774,
      "mem_rss_mb": 639.8,
      "mem_peak_rss_mb": 639.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026461002475205147,
      "train_reg": 0.044413061795638524,
      "val_kl": 0.03629383078764093,
      "best_val_kl": 0.03625981256850106,
      "best_epoch": 16,
      "epoch_sec": 0.09733891487121582,
      "ms_per_step": 7.487608836247371,
      "steps": 13,
      "delta_rms_val": 0.052431344985961914,
      "mem_rss_mb": 639.9,
      "mem_peak_rss_mb": 639.9,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.026363173462863865,
      "train_reg": 0.049570665449439194,
      "val_kl": 0.03619364213361946,
      "best_val_kl": 0.03619364213361946,
      "best_epoch": 18,
      "epoch_sec": 0.09772181510925293,
      "ms_per_step": 7.517062700711763,
      "steps": 13,
      "delta_rms_val": 0.051702916622161865,
      "mem_rss_mb": 640.0,
      "mem_peak_rss_mb": 640.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.02634613945074102,
      "train_reg": 0.05111684920050124,
      "val_kl": 0.03622249081103527,
      "best_val_kl": 0.03619364213361946,
      "best_epoch": 18,
      "epoch_sec": 0.09761595726013184,
      "ms_per_step": 7.5089197892409105,
      "steps": 13,
      "delta_rms_val": 0.053527846932411194,
      "mem_rss_mb": 640.1,
      "mem_peak_rss_mb": 640.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.02635876838025226,
      "train_reg": 0.04621139577792349,
      "val_kl": 0.03640898869241383,
      "best_val_kl": 0.03619364213361946,
      "best_epoch": 18,
      "epoch_sec": 0.09771990776062012,
      "ms_per_step": 7.516915981586163,
      "steps": 13,
      "delta_rms_val": 0.05484748259186745,
      "mem_rss_mb": 640.3,
      "mem_peak_rss_mb": 640.3,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.02632023689691902,
      "train_reg": 0.04693992349599835,
      "val_kl": 0.036872784932925076,
      "best_val_kl": 0.03619364213361946,
      "best_epoch": 18,
      "epoch_sec": 0.09940505027770996,
      "ms_per_step": 7.646542329054612,
      "steps": 13,
      "delta_rms_val": 0.05298693850636482,
      "mem_rss_mb": 640.5,
      "mem_peak_rss_mb": 640.5,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.02635728186210193,
      "train_reg": 0.04536745433032818,
      "val_kl": 0.036028627277998604,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.10577011108398438,
      "ms_per_step": 8.136162391075722,
      "steps": 13,
      "delta_rms_val": 0.058268871158361435,
      "mem_rss_mb": 640.5,
      "mem_peak_rss_mb": 640.5,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.026213568097364467,
      "train_reg": 0.05709810677474684,
      "val_kl": 0.03638559927355482,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.10366511344909668,
      "ms_per_step": 7.97423949608436,
      "steps": 13,
      "delta_rms_val": 0.048736948519945145,
      "mem_rss_mb": 641.0,
      "mem_peak_rss_mb": 641.0,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.026221588307853733,
      "train_reg": 0.05070193477617724,
      "val_kl": 0.03620862687867887,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.10230708122253418,
      "ms_per_step": 7.869775478656475,
      "steps": 13,
      "delta_rms_val": 0.05280574411153793,
      "mem_rss_mb": 641.2,
      "mem_peak_rss_mb": 641.2,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.026161574834003835,
      "train_reg": 0.054470787253723056,
      "val_kl": 0.03665550071375835,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.10162615776062012,
      "ms_per_step": 7.817396750816932,
      "steps": 13,
      "delta_rms_val": 0.05226720869541168,
      "mem_rss_mb": 641.3,
      "mem_peak_rss_mb": 641.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.026117974882950153,
      "train_reg": 0.05087134178081635,
      "val_kl": 0.03615392794919906,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.10688304901123047,
      "ms_per_step": 8.221773000863882,
      "steps": 13,
      "delta_rms_val": 0.05850568041205406,
      "mem_rss_mb": 641.3,
      "mem_peak_rss_mb": 641.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.02612050502034393,
      "train_reg": 0.058233596410163097,
      "val_kl": 0.03603105569862837,
      "best_val_kl": 0.036028627277998604,
      "best_epoch": 22,
      "epoch_sec": 0.11521697044372559,
      "ms_per_step": 8.862843880286583,
      "steps": 13,
      "delta_rms_val": 0.05913335084915161,
      "mem_rss_mb": 641.6,
      "mem_peak_rss_mb": 641.6,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.026109095000746003,
      "train_reg": 0.055031165662602625,
      "val_kl": 0.03598556393491806,
      "best_val_kl": 0.03598556393491806,
      "best_epoch": 28,
      "epoch_sec": 0.13543415069580078,
      "ms_per_step": 10.418011591984676,
      "steps": 13,
      "delta_rms_val": 0.05666761472821236,
      "mem_rss_mb": 641.7,
      "mem_peak_rss_mb": 641.7,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.026068298383850202,
      "train_reg": 0.060546503018120194,
      "val_kl": 0.03632587255386459,
      "best_val_kl": 0.03598556393491806,
      "best_epoch": 28,
      "epoch_sec": 0.10568499565124512,
      "ms_per_step": 8.129615050095778,
      "steps": 13,
      "delta_rms_val": 0.05676829442381859,
      "mem_rss_mb": 641.8,
      "mem_peak_rss_mb": 641.8,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.026091387062948043,
      "train_reg": 0.05503163186496579,
      "val_kl": 0.03633950286845511,
      "best_val_kl": 0.03598556393491806,
      "best_epoch": 28,
      "epoch_sec": 0.1028127670288086,
      "ms_per_step": 7.90867438683143,
      "steps": 13,
      "delta_rms_val": 0.055855270475149155,
      "mem_rss_mb": 641.9,
      "mem_peak_rss_mb": 641.9,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.026031220043974203,
      "train_reg": 0.061885607359113935,
      "val_kl": 0.03604460030037808,
      "best_val_kl": 0.03598556393491806,
      "best_epoch": 28,
      "epoch_sec": 0.10411596298217773,
      "ms_per_step": 8.008920229398287,
      "steps": 13,
      "delta_rms_val": 0.061048269271850586,
      "mem_rss_mb": 642.0,
      "mem_peak_rss_mb": 642.0,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.026055862067443057,
      "train_reg": 0.058011542015849245,
      "val_kl": 0.03592856956308146,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.10856008529663086,
      "ms_per_step": 8.350775792048527,
      "steps": 13,
      "delta_rms_val": 0.0622284971177578,
      "mem_rss_mb": 642.1,
      "mem_peak_rss_mb": 642.1,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.025967948468889224,
      "train_reg": 0.055508596297872886,
      "val_kl": 0.036003045819749134,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.1022031307220459,
      "ms_per_step": 7.861779286311223,
      "steps": 13,
      "delta_rms_val": 0.0656622052192688,
      "mem_rss_mb": 642.3,
      "mem_peak_rss_mb": 642.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.025891018389513885,
      "train_reg": 0.06411032115890074,
      "val_kl": 0.03618499273760471,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.1028280258178711,
      "ms_per_step": 7.909848139836238,
      "steps": 13,
      "delta_rms_val": 0.062391504645347595,
      "mem_rss_mb": 642.3,
      "mem_peak_rss_mb": 642.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.025855131496973657,
      "train_reg": 0.06540807039493812,
      "val_kl": 0.036386017293179335,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.10334205627441406,
      "ms_per_step": 7.9493889441856975,
      "steps": 13,
      "delta_rms_val": 0.05729047209024429,
      "mem_rss_mb": 642.4,
      "mem_peak_rss_mb": 642.4,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.025938847722541198,
      "train_reg": 0.054933332004298015,
      "val_kl": 0.03633118926999704,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.10511112213134766,
      "ms_per_step": 8.08547093318059,
      "steps": 13,
      "delta_rms_val": 0.06161161884665489,
      "mem_rss_mb": 642.5,
      "mem_peak_rss_mb": 642.5,
      "mem_mps_driver_mb": 1164.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.025835019302381353,
      "train_reg": 0.06384777281463005,
      "val_kl": 0.036137834212488465,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.11325287818908691,
      "ms_per_step": 8.711759860698994,
      "steps": 13,
      "delta_rms_val": 0.06544427573680878,
      "mem_rss_mb": 642.6,
      "mem_peak_rss_mb": 642.6,
      "mem_mps_driver_mb": 1162.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.02590208795608256,
      "train_reg": 0.0652581529340617,
      "val_kl": 0.03645324018915607,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.1383659839630127,
      "ms_per_step": 10.643537227924053,
      "steps": 13,
      "delta_rms_val": 0.06061115488409996,
      "mem_rss_mb": 642.7,
      "mem_peak_rss_mb": 642.7,
      "mem_mps_driver_mb": 1160.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.025964771582674493,
      "train_reg": 0.057650908882922666,
      "val_kl": 0.036199727615351,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.15646004676818848,
      "ms_per_step": 12.035388212937574,
      "steps": 13,
      "delta_rms_val": 0.05774307623505592,
      "mem_rss_mb": 642.9,
      "mem_peak_rss_mb": 642.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.02583198589948057,
      "train_reg": 0.06797027084995368,
      "val_kl": 0.036165372045878406,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.15233302116394043,
      "ms_per_step": 11.717924704918495,
      "steps": 13,
      "delta_rms_val": 0.06110077723860741,
      "mem_rss_mb": 644.0,
      "mem_peak_rss_mb": 644.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.025850085541803163,
      "train_reg": 0.06322121716718335,
      "val_kl": 0.03607122360655262,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.16069293022155762,
      "ms_per_step": 12.36099463242751,
      "steps": 13,
      "delta_rms_val": 0.060226209461688995,
      "mem_rss_mb": 644.1,
      "mem_peak_rss_mb": 644.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.025825024511211988,
      "train_reg": 0.06331541639933018,
      "val_kl": 0.03641540291330134,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.15477991104125977,
      "ms_per_step": 11.906147003173828,
      "steps": 13,
      "delta_rms_val": 0.05581783875823021,
      "mem_rss_mb": 644.2,
      "mem_peak_rss_mb": 644.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.025915080932299203,
      "train_reg": 0.06073026942463433,
      "val_kl": 0.03621360515716077,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.1593761444091797,
      "ms_per_step": 12.259703416090746,
      "steps": 13,
      "delta_rms_val": 0.05506198853254318,
      "mem_rss_mb": 644.4,
      "mem_peak_rss_mb": 644.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.02578174926219254,
      "train_reg": 0.06339762572769607,
      "val_kl": 0.03643136182114306,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.15323901176452637,
      "ms_per_step": 11.787616289578951,
      "steps": 13,
      "delta_rms_val": 0.05972742289304733,
      "mem_rss_mb": 644.5,
      "mem_peak_rss_mb": 644.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.025769861278714376,
      "train_reg": 0.061238638878716826,
      "val_kl": 0.036367170428671214,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.1538829803466797,
      "ms_per_step": 11.837152334359976,
      "steps": 13,
      "delta_rms_val": 0.06789282709360123,
      "mem_rss_mb": 644.6,
      "mem_peak_rss_mb": 644.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.025724531686277096,
      "train_reg": 0.0719140500043868,
      "val_kl": 0.03635072391734585,
      "best_val_kl": 0.03592856956308146,
      "best_epoch": 32,
      "epoch_sec": 0.15743017196655273,
      "ms_per_step": 12.110013228196363,
      "steps": 13,
      "delta_rms_val": 0.061353206634521484,
      "mem_rss_mb": 644.7,
      "mem_peak_rss_mb": 644.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.02575430421170662,
      "train_reg": 0.063209138900643,
      "val_kl": 0.035907557894482994,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.14927411079406738,
      "ms_per_step": 11.482623907235952,
      "steps": 13,
      "delta_rms_val": 0.0636671781539917,
      "mem_rss_mb": 644.8,
      "mem_peak_rss_mb": 644.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.02567180549382265,
      "train_reg": 0.06909667040343981,
      "val_kl": 0.03613954988392773,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.10752272605895996,
      "ms_per_step": 8.270978927612305,
      "steps": 13,
      "delta_rms_val": 0.06453333795070648,
      "mem_rss_mb": 644.9,
      "mem_peak_rss_mb": 644.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.025588419840280006,
      "train_reg": 0.07105811511696662,
      "val_kl": 0.036000688683972513,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.10511207580566406,
      "ms_per_step": 8.08554429274339,
      "steps": 13,
      "delta_rms_val": 0.06559401005506516,
      "mem_rss_mb": 645.4,
      "mem_peak_rss_mb": 645.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.02560023151316959,
      "train_reg": 0.07034505387375616,
      "val_kl": 0.03638322203628019,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.1033940315246582,
      "ms_per_step": 7.953387040358323,
      "steps": 13,
      "delta_rms_val": 0.06017346307635307,
      "mem_rss_mb": 645.6,
      "mem_peak_rss_mb": 645.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025632733100807183,
      "train_reg": 0.0683830842103127,
      "val_kl": 0.035897924272285026,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.10645914077758789,
      "ms_per_step": 8.189164675199068,
      "steps": 13,
      "delta_rms_val": 0.06601224094629288,
      "mem_rss_mb": 645.8,
      "mem_peak_rss_mb": 645.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.025688341051548675,
      "train_reg": 0.07443167285006995,
      "val_kl": 0.036167628068997745,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.11161398887634277,
      "ms_per_step": 8.585691452026367,
      "steps": 13,
      "delta_rms_val": 0.06162504106760025,
      "mem_rss_mb": 645.8,
      "mem_peak_rss_mb": 645.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.025644988450533316,
      "train_reg": 0.06624022045852902,
      "val_kl": 0.036145690288382666,
      "best_val_kl": 0.035907557894482994,
      "best_epoch": 47,
      "epoch_sec": 0.13339996337890625,
      "ms_per_step": 10.26153564453125,
      "steps": 13,
      "delta_rms_val": 0.06575272977352142,
      "mem_rss_mb": 646.0,
      "mem_peak_rss_mb": 646.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.025620092775807728,
      "train_reg": 0.07129629072784499,
      "val_kl": 0.03583776013815758,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.14699482917785645,
      "ms_per_step": 11.307294552142803,
      "steps": 13,
      "delta_rms_val": 0.0633913055062294,
      "mem_rss_mb": 646.1,
      "mem_peak_rss_mb": 646.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025554290737097855,
      "train_reg": 0.0713164178872591,
      "val_kl": 0.03590274363147758,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.10779380798339844,
      "ms_per_step": 8.29183138333834,
      "steps": 13,
      "delta_rms_val": 0.05905960872769356,
      "mem_rss_mb": 646.2,
      "mem_peak_rss_mb": 646.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.02560940082579398,
      "train_reg": 0.06726666377987016,
      "val_kl": 0.035933950209886545,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.10351085662841797,
      "ms_per_step": 7.962373586801382,
      "steps": 13,
      "delta_rms_val": 0.0683591216802597,
      "mem_rss_mb": 646.3,
      "mem_peak_rss_mb": 646.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.025606562451038376,
      "train_reg": 0.07493071008474265,
      "val_kl": 0.03594485243966204,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.10206007957458496,
      "ms_per_step": 7.8507753518911505,
      "steps": 13,
      "delta_rms_val": 0.056479111313819885,
      "mem_rss_mb": 646.4,
      "mem_peak_rss_mb": 646.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 58,
      "train_kl": 0.0255104000135444,
      "train_reg": 0.07490298019450106,
      "val_kl": 0.03590638549910118,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.1073300838470459,
      "ms_per_step": 8.256160295926607,
      "steps": 13,
      "delta_rms_val": 0.06214383617043495,
      "mem_rss_mb": 646.5,
      "mem_peak_rss_mb": 646.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 59,
      "train_kl": 0.025475803487600486,
      "train_reg": 0.07080652599986412,
      "val_kl": 0.03594825305095519,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.11635589599609375,
      "ms_per_step": 8.950453538161058,
      "steps": 13,
      "delta_rms_val": 0.06552761793136597,
      "mem_rss_mb": 647.0,
      "mem_peak_rss_mb": 647.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 60,
      "train_kl": 0.025440938411881307,
      "train_reg": 0.07735816719395118,
      "val_kl": 0.03589384903989103,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.13470196723937988,
      "ms_per_step": 10.361689787644606,
      "steps": 13,
      "delta_rms_val": 0.0643031969666481,
      "mem_rss_mb": 647.1,
      "mem_peak_rss_mb": 647.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 61,
      "train_kl": 0.025440937794444257,
      "train_reg": 0.07506944965407084,
      "val_kl": 0.03613144748830712,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.1538410186767578,
      "ms_per_step": 11.833924513596754,
      "steps": 13,
      "delta_rms_val": 0.06079802289605141,
      "mem_rss_mb": 647.2,
      "mem_peak_rss_mb": 647.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 62,
      "train_kl": 0.025520419834619324,
      "train_reg": 0.07431358047645062,
      "val_kl": 0.03618964601778437,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.16158080101013184,
      "ms_per_step": 12.429292385394756,
      "steps": 13,
      "delta_rms_val": 0.06268956512212753,
      "mem_rss_mb": 647.4,
      "mem_peak_rss_mb": 647.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 63,
      "train_kl": 0.025555329145281476,
      "train_reg": 0.07021308149990971,
      "val_kl": 0.036134967429957705,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.15415692329406738,
      "ms_per_step": 11.858224868774414,
      "steps": 13,
      "delta_rms_val": 0.06563366949558258,
      "mem_rss_mb": 647.5,
      "mem_peak_rss_mb": 647.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 64,
      "train_kl": 0.025457801071497182,
      "train_reg": 0.07345310394471856,
      "val_kl": 0.0362543906911998,
      "best_val_kl": 0.03583776013815758,
      "best_epoch": 54,
      "epoch_sec": 0.1484689712524414,
      "ms_per_step": 11.420690096341646,
      "steps": 13,
      "delta_rms_val": 0.06719440221786499,
      "mem_rss_mb": 647.6,
      "mem_peak_rss_mb": 647.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 65,
      "train_kl": 0.025393798785934493,
      "train_reg": 0.07532369526547737,
      "val_kl": 0.035741167473369154,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.14901399612426758,
      "ms_per_step": 11.46261508648212,
      "steps": 13,
      "delta_rms_val": 0.06866733729839325,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 66,
      "train_kl": 0.025326780252036843,
      "train_reg": 0.0818461699055657,
      "val_kl": 0.035779682862270804,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.1104269027709961,
      "ms_per_step": 8.494377136230469,
      "steps": 13,
      "delta_rms_val": 0.06781216710805893,
      "mem_rss_mb": 650.1,
      "mem_peak_rss_mb": 650.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 67,
      "train_kl": 0.025358924539693493,
      "train_reg": 0.0856916714297469,
      "val_kl": 0.035733183163148004,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.10457420349121094,
      "ms_per_step": 8.044169499323917,
      "steps": 13,
      "delta_rms_val": 0.06150286644697189,
      "mem_rss_mb": 650.2,
      "mem_peak_rss_mb": 650.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 68,
      "train_kl": 0.025474369551271123,
      "train_reg": 0.07154509190029168,
      "val_kl": 0.03631879142434889,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.10378885269165039,
      "ms_per_step": 7.983757899357722,
      "steps": 13,
      "delta_rms_val": 0.07090787589550018,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 650.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 69,
      "train_kl": 0.025452377241894957,
      "train_reg": 0.07756471371064545,
      "val_kl": 0.03615117357528139,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.1079859733581543,
      "ms_per_step": 8.306613335242638,
      "steps": 13,
      "delta_rms_val": 0.07161115854978561,
      "mem_rss_mb": 650.4,
      "mem_peak_rss_mb": 650.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 70,
      "train_kl": 0.025321493756148145,
      "train_reg": 0.08411122873260139,
      "val_kl": 0.03609447193988196,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.11414885520935059,
      "ms_per_step": 8.780681169950045,
      "steps": 13,
      "delta_rms_val": 0.06776369363069534,
      "mem_rss_mb": 650.6,
      "mem_peak_rss_mb": 650.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 71,
      "train_kl": 0.025300849716373287,
      "train_reg": 0.07862874712430884,
      "val_kl": 0.03582264946388846,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.13631486892700195,
      "ms_per_step": 10.485759148230919,
      "steps": 13,
      "delta_rms_val": 0.07588406652212143,
      "mem_rss_mb": 650.7,
      "mem_peak_rss_mb": 650.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 72,
      "train_kl": 0.025275251271399426,
      "train_reg": 0.08270617527611125,
      "val_kl": 0.03616520209377636,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.14636492729187012,
      "ms_per_step": 11.258840560913086,
      "steps": 13,
      "delta_rms_val": 0.06516876071691513,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 73,
      "train_kl": 0.025437571355055713,
      "train_reg": 0.073516429747295,
      "val_kl": 0.03631151891936046,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.15142393112182617,
      "ms_per_step": 11.647994701678936,
      "steps": 13,
      "delta_rms_val": 0.06859488040208817,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 74,
      "train_kl": 0.025357347273955846,
      "train_reg": 0.08021006830255627,
      "val_kl": 0.03573931786596133,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.1554853916168213,
      "ms_per_step": 11.960414739755484,
      "steps": 13,
      "delta_rms_val": 0.07655705511569977,
      "mem_rss_mb": 651.0,
      "mem_peak_rss_mb": 651.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 75,
      "train_kl": 0.025341350984067486,
      "train_reg": 0.08305160196044602,
      "val_kl": 0.03586629187079726,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.1458117961883545,
      "ms_per_step": 11.216292014488808,
      "steps": 13,
      "delta_rms_val": 0.07323484867811203,
      "mem_rss_mb": 651.1,
      "mem_peak_rss_mb": 651.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 76,
      "train_kl": 0.025223802682809063,
      "train_reg": 0.08379800271292713,
      "val_kl": 0.03602394377927218,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.16371989250183105,
      "ms_per_step": 12.593837884756235,
      "steps": 13,
      "delta_rms_val": 0.07145179808139801,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 77,
      "train_kl": 0.025240715436354044,
      "train_reg": 0.07855922222789362,
      "val_kl": 0.036029125264054045,
      "best_val_kl": 0.035741167473369154,
      "best_epoch": 65,
      "epoch_sec": 0.15047502517700195,
      "ms_per_step": 11.575001936692457,
      "steps": 13,
      "delta_rms_val": 0.07096020132303238,
      "mem_rss_mb": 651.3,
      "mem_peak_rss_mb": 651.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 78,
      "train_kl": 0.025164961058447018,
      "train_reg": 0.08218074295708921,
      "val_kl": 0.03561814281187021,
      "best_val_kl": 0.03561814281187021,
      "best_epoch": 78,
      "epoch_sec": 0.15509390830993652,
      "ms_per_step": 11.930300639225887,
      "steps": 13,
      "delta_rms_val": 0.07368980348110199,
      "mem_rss_mb": 651.4,
      "mem_peak_rss_mb": 651.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 79,
      "train_kl": 0.02531396847272864,
      "train_reg": 0.08602632879459886,
      "val_kl": 0.03571691987877136,
      "best_val_kl": 0.03561814281187021,
      "best_epoch": 78,
      "epoch_sec": 0.10914897918701172,
      "ms_per_step": 8.396075322077824,
      "steps": 13,
      "delta_rms_val": 0.0644124299287796,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 80,
      "train_kl": 0.025358288006745968,
      "train_reg": 0.07297005149092971,
      "val_kl": 0.03549181724742093,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.10319995880126953,
      "ms_per_step": 7.938458369328425,
      "steps": 13,
      "delta_rms_val": 0.07545367628335953,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 81,
      "train_kl": 0.025219519345420167,
      "train_reg": 0.09545340088743406,
      "val_kl": 0.036182105662372184,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.10026288032531738,
      "ms_per_step": 7.712529255793645,
      "steps": 13,
      "delta_rms_val": 0.06834496557712555,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 82,
      "train_kl": 0.025276032741245135,
      "train_reg": 0.08130670100682123,
      "val_kl": 0.036101167447614615,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.09742283821105957,
      "ms_per_step": 7.494064477773813,
      "steps": 13,
      "delta_rms_val": 0.07020840793848038,
      "mem_rss_mb": 651.9,
      "mem_peak_rss_mb": 651.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 83,
      "train_kl": 0.025388405647024062,
      "train_reg": 0.07726524552945997,
      "val_kl": 0.03602684927677573,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.09897327423095703,
      "ms_per_step": 7.613328786996695,
      "steps": 13,
      "delta_rms_val": 0.07171888649463654,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 84,
      "train_kl": 0.025252523242708786,
      "train_reg": 0.08725417272996977,
      "val_kl": 0.03608209188665626,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.10473394393920898,
      "ms_per_step": 8.056457226092999,
      "steps": 13,
      "delta_rms_val": 0.06639747321605682,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 85,
      "train_kl": 0.025253841586768508,
      "train_reg": 0.07938332668332534,
      "val_kl": 0.035774112429352446,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.11381721496582031,
      "ms_per_step": 8.755170381986177,
      "steps": 13,
      "delta_rms_val": 0.07468394190073013,
      "mem_rss_mb": 652.1,
      "mem_peak_rss_mb": 652.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 86,
      "train_kl": 0.025225686573448848,
      "train_reg": 0.08238788025525315,
      "val_kl": 0.03614287596120794,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1361532211303711,
      "ms_per_step": 10.473324702336239,
      "steps": 13,
      "delta_rms_val": 0.07195337116718292,
      "mem_rss_mb": 652.3,
      "mem_peak_rss_mb": 652.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 87,
      "train_kl": 0.025212787398517855,
      "train_reg": 0.08196885405888037,
      "val_kl": 0.035886359360911155,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.16136598587036133,
      "ms_per_step": 12.412768143873949,
      "steps": 13,
      "delta_rms_val": 0.07187695056200027,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 88,
      "train_kl": 0.02509926246773712,
      "train_reg": 0.08429115815029778,
      "val_kl": 0.03602139888409332,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.14959192276000977,
      "ms_per_step": 11.507070981539213,
      "steps": 13,
      "delta_rms_val": 0.07692393660545349,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 89,
      "train_kl": 0.02504558950790723,
      "train_reg": 0.0894504922618684,
      "val_kl": 0.036063551953901006,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.16174697875976562,
      "ms_per_step": 12.44207528921274,
      "steps": 13,
      "delta_rms_val": 0.07274079322814941,
      "mem_rss_mb": 652.6,
      "mem_peak_rss_mb": 652.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 90,
      "train_kl": 0.02524460612913944,
      "train_reg": 0.07759485656246302,
      "val_kl": 0.036431343240280065,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1519942283630371,
      "ms_per_step": 11.691863720233624,
      "steps": 13,
      "delta_rms_val": 0.07777780294418335,
      "mem_rss_mb": 652.8,
      "mem_peak_rss_mb": 652.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 91,
      "train_kl": 0.02514649673707262,
      "train_reg": 0.0937985302244589,
      "val_kl": 0.03616255549221939,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15411996841430664,
      "ms_per_step": 11.855382185715895,
      "steps": 13,
      "delta_rms_val": 0.07061093300580978,
      "mem_rss_mb": 653.7,
      "mem_peak_rss_mb": 653.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 92,
      "train_kl": 0.025171097402593243,
      "train_reg": 0.08580824020554555,
      "val_kl": 0.03578876889574388,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1573200225830078,
      "ms_per_step": 12.10154019869291,
      "steps": 13,
      "delta_rms_val": 0.06969710439443588,
      "mem_rss_mb": 653.8,
      "mem_peak_rss_mb": 653.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 93,
      "train_kl": 0.025224592706015642,
      "train_reg": 0.08173606104819997,
      "val_kl": 0.035650015730854044,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1536390781402588,
      "ms_per_step": 11.818390626173754,
      "steps": 13,
      "delta_rms_val": 0.07247692346572876,
      "mem_rss_mb": 654.0,
      "mem_peak_rss_mb": 654.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 94,
      "train_kl": 0.02509483681856329,
      "train_reg": 0.08440522294678962,
      "val_kl": 0.03589644558845145,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1468191146850586,
      "ms_per_step": 11.293778052696815,
      "steps": 13,
      "delta_rms_val": 0.07684125006198883,
      "mem_rss_mb": 654.1,
      "mem_peak_rss_mb": 654.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 95,
      "train_kl": 0.025000436073289018,
      "train_reg": 0.09528354227599044,
      "val_kl": 0.035955295151466574,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1514279842376709,
      "ms_per_step": 11.648306479820839,
      "steps": 13,
      "delta_rms_val": 0.06827624887228012,
      "mem_rss_mb": 654.1,
      "mem_peak_rss_mb": 654.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 96,
      "train_kl": 0.02520141987672463,
      "train_reg": 0.08055213672509214,
      "val_kl": 0.03582284255625769,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15708208084106445,
      "ms_per_step": 12.083236987774189,
      "steps": 13,
      "delta_rms_val": 0.07846207916736603,
      "mem_rss_mb": 655.2,
      "mem_peak_rss_mb": 655.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 97,
      "train_kl": 0.02512263015095462,
      "train_reg": 0.0852601462443456,
      "val_kl": 0.03611493877976255,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15111303329467773,
      "ms_per_step": 11.62407948420598,
      "steps": 13,
      "delta_rms_val": 0.07324597239494324,
      "mem_rss_mb": 655.3,
      "mem_peak_rss_mb": 655.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 98,
      "train_kl": 0.025022355914906338,
      "train_reg": 0.0863550654681112,
      "val_kl": 0.035709820956692055,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15796518325805664,
      "ms_per_step": 12.151167942927433,
      "steps": 13,
      "delta_rms_val": 0.07635350525379181,
      "mem_rss_mb": 655.4,
      "mem_peak_rss_mb": 655.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 99,
      "train_kl": 0.025030805885404607,
      "train_reg": 0.08963529103582776,
      "val_kl": 0.03561110545642536,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.14896893501281738,
      "ms_per_step": 11.459148847139799,
      "steps": 13,
      "delta_rms_val": 0.0751761794090271,
      "mem_rss_mb": 655.5,
      "mem_peak_rss_mb": 655.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 100,
      "train_kl": 0.024969334266044852,
      "train_reg": 0.09232792262143802,
      "val_kl": 0.03558613108413997,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1538989543914795,
      "ms_per_step": 11.838381107036884,
      "steps": 13,
      "delta_rms_val": 0.07628778368234634,
      "mem_rss_mb": 655.6,
      "mem_peak_rss_mb": 655.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 101,
      "train_kl": 0.025062279696695413,
      "train_reg": 0.08567445552727236,
      "val_kl": 0.03581730147305713,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15563011169433594,
      "ms_per_step": 11.971547053410458,
      "steps": 13,
      "delta_rms_val": 0.07686366140842438,
      "mem_rss_mb": 655.8,
      "mem_peak_rss_mb": 655.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 102,
      "train_kl": 0.025000424478496514,
      "train_reg": 0.09167583366357739,
      "val_kl": 0.03625264327198609,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.14984798431396484,
      "ms_per_step": 11.526768024151142,
      "steps": 13,
      "delta_rms_val": 0.07327470183372498,
      "mem_rss_mb": 655.9,
      "mem_peak_rss_mb": 655.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 103,
      "train_kl": 0.024944759957915494,
      "train_reg": 0.09175237766418914,
      "val_kl": 0.03633376983203022,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1581737995147705,
      "ms_per_step": 12.167215347290039,
      "steps": 13,
      "delta_rms_val": 0.07250623404979706,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 104,
      "train_kl": 0.02487975012351824,
      "train_reg": 0.09012467285415292,
      "val_kl": 0.035924447829470886,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1501908302307129,
      "ms_per_step": 11.553140786977915,
      "steps": 13,
      "delta_rms_val": 0.0786873921751976,
      "mem_rss_mb": 656.5,
      "mem_peak_rss_mb": 656.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 105,
      "train_kl": 0.024955047072474163,
      "train_reg": 0.0881491826191499,
      "val_kl": 0.036035470200795935,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15717291831970215,
      "ms_per_step": 12.090224486130934,
      "steps": 13,
      "delta_rms_val": 0.08296552300453186,
      "mem_rss_mb": 659.1,
      "mem_peak_rss_mb": 659.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 106,
      "train_kl": 0.02512527932795517,
      "train_reg": 0.09302422777701794,
      "val_kl": 0.03636590875460918,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15697526931762695,
      "ms_per_step": 12.075020716740536,
      "steps": 13,
      "delta_rms_val": 0.07328709214925766,
      "mem_rss_mb": 659.2,
      "mem_peak_rss_mb": 659.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 107,
      "train_kl": 0.025061941114870392,
      "train_reg": 0.08942151333024123,
      "val_kl": 0.03611190643134005,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.15426206588745117,
      "ms_per_step": 11.866312760573168,
      "steps": 13,
      "delta_rms_val": 0.06965979933738708,
      "mem_rss_mb": 659.4,
      "mem_peak_rss_mb": 659.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 108,
      "train_kl": 0.02500590635589812,
      "train_reg": 0.08798904689816137,
      "val_kl": 0.036089553244568376,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.16116571426391602,
      "ms_per_step": 12.397362635685848,
      "steps": 13,
      "delta_rms_val": 0.07796286791563034,
      "mem_rss_mb": 659.5,
      "mem_peak_rss_mb": 659.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 109,
      "train_kl": 0.024995238136545243,
      "train_reg": 0.08936192662703316,
      "val_kl": 0.03593899014404166,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.16077971458435059,
      "ms_per_step": 12.367670352642353,
      "steps": 13,
      "delta_rms_val": 0.07899294048547745,
      "mem_rss_mb": 659.6,
      "mem_peak_rss_mb": 659.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 110,
      "train_kl": 0.02488239464891515,
      "train_reg": 0.09354447011537528,
      "val_kl": 0.036312778362965696,
      "best_val_kl": 0.03549181724742093,
      "best_epoch": 80,
      "epoch_sec": 0.1544051170349121,
      "ms_per_step": 11.877316694993238,
      "steps": 13,
      "delta_rms_val": 0.07443012297153473,
      "mem_rss_mb": 659.6,
      "mem_peak_rss_mb": 659.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 20.667606592178345,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 660 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.82,
      "used_gb": 6.73,
      "percent": 63.6
    },
    "epoch_sec_median": 0.1161799430847168,
    "epoch_sec_first": 0.3071739673614502,
    "steps_per_epoch": 13,
    "segments": 195
  },
  "model": {
    "name": "StackResidual[stack](mlp, enc_in=10)",
    "params_total": 64272,
    "params_trainable": 64272,
    "arch_hparams": {
      "model_type": "mlp",
      "context": 4,
      "hidden": 256,
      "layers": 1,
      "dropout": 0.1,
      "model_input": "stack",
      "in_ch": 26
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
  "run_id": "az_stack_mlp_10f_s42",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s42/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] mlp (ctx 4, hidden 256, layers 1) 10f (HiC) seed 42: best val(chr6) KL 0.03549 at epoch 80 (110/200 epochs, cap_binding=False); test(chr9) KL 0.03748, Sp 0.9316; reload_delta=0.00e+00

