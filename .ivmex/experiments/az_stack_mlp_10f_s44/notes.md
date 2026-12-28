# Run az_stack_mlp_10f_s44

- **created_at:** 2026-12-27T15:31:50+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 10f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](mlp, enc_in=10)", "params_total": 64272, "params_trainable": 64272, "arch_hparams": {"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "model_input": "stack", "in_ch": 26}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_stack_mlp_10f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 44, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_mlp_10f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 10f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 44
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 10 --hic_col HiC --model_input stack --model_type mlp --context 4 --hidden 256 --layers 1 --dropout 0.1 --lr 0.0006254570938720956 --weight_decay 0.002128610880058942 --lam 0.006219189854745831 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 44 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_mlp_10f_s44 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 10f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 17.591514110565186 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 666 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.84, "used_gb": 6.71, "percent": 63.5}, "epoch_sec_median": 0.14751076698303223, "epoch_sec_first": 0.3139209747314453, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=4 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.006219189854745831 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02828 | 0.03680 | 0.3139 | 24.15 | 1246 | 638.9 |
| 2 | 0.02735 | 0.03698 | 0.1 | 7.696 | 1246 | 641.1 |
| 3 | 0.02706 | 0.03653 | 0.09826 | 7.558 | 1246 | 642.1 |
| 4 | 0.02698 | 0.03636 | 0.09731 | 7.485 | 1246 | 643.5 |
| 5 | 0.02681 | 0.03663 | 0.09783 | 7.525 | 1246 | 644.9 |
| 6 | 0.02686 | 0.03630 | 0.09828 | 7.56 | 1246 | 645.5 |
| 7 | 0.02672 | 0.03649 | 0.0975 | 7.5 | 1246 | 646.9 |
| 8 | 0.02683 | 0.03632 | 0.09688 | 7.452 | 1246 | 647 |
| 9 | 0.02673 | 0.03671 | 0.09879 | 7.6 | 1246 | 647.1 |
| 10 | 0.02665 | 0.03644 | 0.1038 | 7.987 | 1246 | 647.2 |
| 11 | 0.02654 | 0.03650 | 0.11 | 8.462 | 1246 | 647.4 |
| 12 | 0.02651 | 0.03633 | 0.1185 | 9.119 | 1246 | 647.9 |
| 13 | 0.02656 | 0.03644 | 0.1486 | 11.43 | 1246 | 648.1 |
| 14 | 0.02644 | 0.03646 | 0.1533 | 11.79 | 1246 | 648.7 |
| 15 | 0.02637 | 0.03641 | 0.1613 | 12.41 | 1246 | 649.8 |
| 16 | 0.02653 | 0.03638 | 0.1525 | 11.73 | 1246 | 649.8 |
| 17 | 0.02649 | 0.03624 | 0.1511 | 11.62 | 1198 | 650 |
| 18 | 0.02631 | 0.03627 | 0.1075 | 8.269 | 1198 | 650.1 |
| 19 | 0.02624 | 0.03624 | 0.1056 | 8.12 | 1198 | 650.2 |
| 20 | 0.02630 | 0.03617 | 0.103 | 7.922 | 1198 | 650.3 |
| 21 | 0.02637 | 0.03645 | 0.1027 | 7.9 | 1198 | 650.5 |
| 22 | 0.02617 | 0.03617 | 0.1013 | 7.796 | 1178 | 650.6 |
| 23 | 0.02610 | 0.03605 | 0.0993 | 7.639 | 1178 | 650.8 |
| 24 | 0.02611 | 0.03604 | 0.099 | 7.615 | 1178 | 650.9 |
| 25 | 0.02607 | 0.03623 | 0.09702 | 7.463 | 1178 | 650.9 |
| 26 | 0.02603 | 0.03603 | 0.09962 | 7.663 | 1178 | 651 |
| 27 | 0.02614 | 0.03686 | 0.098 | 7.539 | 1178 | 651.2 |
| 28 | 0.02617 | 0.03614 | 0.09717 | 7.474 | 1178 | 651.3 |
| 29 | 0.02610 | 0.03607 | 0.09891 | 7.608 | 1178 | 651.5 |
| 30 | 0.02603 | 0.03608 | 0.1039 | 7.992 | 1178 | 651.5 |
| 31 | 0.02596 | 0.03635 | 0.1114 | 8.571 | 1178 | 651.6 |
| 32 | 0.02590 | 0.03592 | 0.1293 | 9.95 | 1178 | 651.7 |
| 33 | 0.02594 | 0.03616 | 0.1086 | 8.354 | 1164 | 651.8 |
| 34 | 0.02591 | 0.03616 | 0.103 | 7.922 | 1164 | 652 |
| 35 | 0.02593 | 0.03590 | 0.1034 | 7.956 | 1160 | 652.1 |
| 36 | 0.02586 | 0.03587 | 0.1008 | 7.755 | 1160 | 652.2 |
| 37 | 0.02593 | 0.03604 | 0.09788 | 7.529 | 1140 | 652.3 |
| 38 | 0.02583 | 0.03631 | 0.09713 | 7.472 | 1104 | 652.4 |
| 39 | 0.02587 | 0.03638 | 0.1002 | 7.706 | 1104 | 652.5 |
| 40 | 0.02595 | 0.03618 | 0.1061 | 8.165 | 1104 | 652.6 |
| 41 | 0.02574 | 0.03622 | 0.1126 | 8.664 | 1104 | 652.7 |
| 42 | 0.02572 | 0.03639 | 0.1346 | 10.35 | 1104 | 652.8 |
| 43 | 0.02577 | 0.03619 | 0.1516 | 11.66 | 1104 | 652.9 |
| 44 | 0.02575 | 0.03662 | 0.1521 | 11.7 | 1104 | 653 |
| 45 | 0.02571 | 0.03612 | 0.1544 | 11.88 | 1104 | 653.2 |
| 46 | 0.02573 | 0.03599 | 0.1475 | 11.35 | 1104 | 655 |
| 47 | 0.02565 | 0.03621 | 0.1546 | 11.89 | 1104 | 655.1 |
| 48 | 0.02575 | 0.03609 | 0.1591 | 12.24 | 1104 | 655.2 |
| 49 | 0.02562 | 0.03597 | 0.1667 | 12.82 | 1104 | 655.3 |
| 50 | 0.02564 | 0.03626 | 0.1595 | 12.27 | 1104 | 656.8 |
| 51 | 0.02560 | 0.03620 | 0.1586 | 12.2 | 1104 | 656.9 |
| 52 | 0.02561 | 0.03609 | 0.1516 | 11.66 | 1104 | 657 |
| 53 | 0.02577 | 0.03626 | 0.1607 | 12.36 | 1104 | 657.5 |
| 54 | 0.02576 | 0.03641 | 0.1551 | 11.93 | 1104 | 657.7 |
| 55 | 0.02570 | 0.03583 | 0.1589 | 12.22 | 1104 | 657.8 |
| 56 | 0.02559 | 0.03635 | 0.1124 | 8.644 | 1104 | 657.9 |
| 57 | 0.02567 | 0.03620 | 0.1034 | 7.956 | 1104 | 658.1 |
| 58 | 0.02555 | 0.03620 | 0.1045 | 8.036 | 1104 | 658.2 |
| 59 | 0.02545 | 0.03600 | 0.109 | 8.384 | 1104 | 658.3 |
| 60 | 0.02553 | 0.03621 | 0.1152 | 8.863 | 1104 | 658.4 |
| 61 | 0.02553 | 0.03625 | 0.1394 | 10.73 | 1104 | 658.5 |
| 62 | 0.02559 | 0.03636 | 0.1494 | 11.49 | 1104 | 658.6 |
| 63 | 0.02551 | 0.03615 | 0.154 | 11.85 | 1104 | 659.2 |
| 64 | 0.02554 | 0.03624 | 0.1593 | 12.25 | 1104 | 660.1 |
| 65 | 0.02543 | 0.03646 | 0.1539 | 11.84 | 1104 | 660.3 |
| 66 | 0.02549 | 0.03621 | 0.1492 | 11.48 | 1104 | 660.4 |
| 67 | 0.02547 | 0.03625 | 0.1484 | 11.41 | 1104 | 662.2 |
| 68 | 0.02535 | 0.03643 | 0.1535 | 11.81 | 1104 | 662.7 |
| 69 | 0.02539 | 0.03626 | 0.1636 | 12.58 | 1104 | 662.8 |
| 70 | 0.02533 | 0.03631 | 0.157 | 12.07 | 1104 | 663 |
| 71 | 0.02528 | 0.03609 | 0.1576 | 12.12 | 1104 | 663.1 |
| 72 | 0.02529 | 0.03637 | 0.1605 | 12.34 | 1104 | 664 |
| 73 | 0.02526 | 0.03637 | 0.1555 | 11.96 | 1104 | 664.2 |
| 74 | 0.02531 | 0.03609 | 0.1538 | 11.83 | 1104 | 664.2 |
| 75 | 0.02538 | 0.03606 | 0.1492 | 11.47 | 1104 | 664.4 |
| 76 | 0.02531 | 0.03609 | 0.1607 | 12.36 | 1104 | 664.5 |
| 77 | 0.02534 | 0.03623 | 0.1528 | 11.75 | 1104 | 664.6 |
| 78 | 0.02535 | 0.03621 | 0.1492 | 11.47 | 1104 | 664.7 |
| 79 | 0.02532 | 0.03627 | 0.1488 | 11.44 | 1104 | 664.8 |
| 80 | 0.02519 | 0.03608 | 0.1608 | 12.37 | 1104 | 665 |
| 81 | 0.02524 | 0.03665 | 0.1531 | 11.78 | 1104 | 665.1 |
| 82 | 0.02524 | 0.03626 | 0.1597 | 12.29 | 1104 | 665.2 |
| 83 | 0.02506 | 0.03602 | 0.156 | 12 | 1104 | 665.3 |
| 84 | 0.02519 | 0.03656 | 0.1561 | 12.01 | 1104 | 665.5 |
| 85 | 0.02520 | 0.03646 | 0.1489 | 11.45 | 1104 | 665.6 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.03582983663914147,
    "best_epoch": 55,
    "epochs_run": 85,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03582983665487105,
      "MAE": 0.00951502568214511,
      "MSE": 0.00022712302366269976,
      "RMSE": 0.015070601303952665,
      "SpearmanR": 0.9415937062690144,
      "Wasserstein": 0.41144692356353413,
      "KSstat": 0.2873840514661879,
      "KL_batchmean_rows": 0.03582983663914147
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03582983665487105,
          "MAE": 0.00951502568214511,
          "MSE": 0.00022712302366269976,
          "RMSE": 0.015070601303952665,
          "SpearmanR": 0.9415937062690144,
          "Wasserstein": 0.41144692356353413,
          "KSstat": 0.2873840514661879,
          "KL_batchmean_rows": 0.03582983663914147
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.0699692964553833
      }
    },
    "test": {
      "KL": 0.03691496517177164,
      "MAE": 0.009386748733909187,
      "MSE": 0.0002326369705415503,
      "RMSE": 0.015252441461666074,
      "SpearmanR": 0.9320529195134187,
      "Wasserstein": 0.41930102716836726,
      "KSstat": 0.27994555353901995,
      "KL_batchmean_rows": 0.03691496500030206
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.03691496517177164,
          "MAE": 0.009386748733909187,
          "MSE": 0.0002326369705415503,
          "RMSE": 0.015252441461666074,
          "SpearmanR": 0.9320529195134187,
          "Wasserstein": 0.41930102716836726,
          "KSstat": 0.27994555353901995,
          "KL_batchmean_rows": 0.03691496500030206
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.06696268916130066
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.028279766737947763,
      "train_reg": 0.030835353829393862,
      "val_kl": 0.036799885532428966,
      "best_val_kl": 0.036799885532428966,
      "best_epoch": 1,
      "epoch_sec": 0.3139209747314453,
      "ms_per_step": 24.147767287034256,
      "steps": 13,
      "delta_rms_val": 0.023339364677667618,
      "mem_rss_mb": 638.9,
      "mem_peak_rss_mb": 641.3,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.027346049944327284,
      "train_reg": 0.01939116866877181,
      "val_kl": 0.03697641618215452,
      "best_val_kl": 0.036799885532428966,
      "best_epoch": 1,
      "epoch_sec": 0.10004615783691406,
      "ms_per_step": 7.695858295147236,
      "steps": 13,
      "delta_rms_val": 0.041807278990745544,
      "mem_rss_mb": 641.1,
      "mem_peak_rss_mb": 641.3,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.02706270967361691,
      "train_reg": 0.030637768096393552,
      "val_kl": 0.03653065682067773,
      "best_val_kl": 0.03653065682067773,
      "best_epoch": 3,
      "epoch_sec": 0.09825897216796875,
      "ms_per_step": 7.558382474459135,
      "steps": 13,
      "delta_rms_val": 0.04182533174753189,
      "mem_rss_mb": 642.1,
      "mem_peak_rss_mb": 642.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.026979405627589576,
      "train_reg": 0.02838812700665095,
      "val_kl": 0.03635695095038377,
      "best_val_kl": 0.03635695095038377,
      "best_epoch": 4,
      "epoch_sec": 0.09730720520019531,
      "ms_per_step": 7.485169630784255,
      "steps": 13,
      "delta_rms_val": 0.049078039824962616,
      "mem_rss_mb": 643.5,
      "mem_peak_rss_mb": 643.5,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.026807138385227813,
      "train_reg": 0.03727599729010913,
      "val_kl": 0.03662615530472258,
      "best_val_kl": 0.03635695095038377,
      "best_epoch": 4,
      "epoch_sec": 0.09783005714416504,
      "ms_per_step": 7.525389011089619,
      "steps": 13,
      "delta_rms_val": 0.045694150030612946,
      "mem_rss_mb": 644.9,
      "mem_peak_rss_mb": 644.9,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.026857471857778443,
      "train_reg": 0.035771825398625647,
      "val_kl": 0.03630470112342562,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.09828305244445801,
      "ms_per_step": 7.5602348034198465,
      "steps": 13,
      "delta_rms_val": 0.04875607043504715,
      "mem_rss_mb": 645.5,
      "mem_peak_rss_mb": 645.5,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.02672272895128494,
      "train_reg": 0.04284588782910043,
      "val_kl": 0.03648901068512745,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.09749794006347656,
      "ms_per_step": 7.499841543344351,
      "steps": 13,
      "delta_rms_val": 0.04746028035879135,
      "mem_rss_mb": 646.9,
      "mem_peak_rss_mb": 646.9,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.026831740042418444,
      "train_reg": 0.03523822162906505,
      "val_kl": 0.03631610048782868,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.09687995910644531,
      "ms_per_step": 7.452304546649639,
      "steps": 13,
      "delta_rms_val": 0.05045072361826897,
      "mem_rss_mb": 647.0,
      "mem_peak_rss_mb": 647.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.026725463520610233,
      "train_reg": 0.04318847720118881,
      "val_kl": 0.03671221784485045,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.09879493713378906,
      "ms_per_step": 7.599610548753005,
      "steps": 13,
      "delta_rms_val": 0.04806811735033989,
      "mem_rss_mb": 647.1,
      "mem_peak_rss_mb": 647.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.026652506713996976,
      "train_reg": 0.039273193384363414,
      "val_kl": 0.03644024091823515,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.10382485389709473,
      "ms_per_step": 7.98652722285344,
      "steps": 13,
      "delta_rms_val": 0.053478650748729706,
      "mem_rss_mb": 647.2,
      "mem_peak_rss_mb": 647.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.026538139971106607,
      "train_reg": 0.04840015590758232,
      "val_kl": 0.03649986968935591,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.1100008487701416,
      "ms_per_step": 8.461603751549355,
      "steps": 13,
      "delta_rms_val": 0.04551597684621811,
      "mem_rss_mb": 647.4,
      "mem_peak_rss_mb": 647.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.026508610354499477,
      "train_reg": 0.039970011609225746,
      "val_kl": 0.03632566935984383,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.11854982376098633,
      "ms_per_step": 9.119217212383564,
      "steps": 13,
      "delta_rms_val": 0.0531366690993309,
      "mem_rss_mb": 647.9,
      "mem_peak_rss_mb": 647.9,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.026559394055251085,
      "train_reg": 0.04493192658981637,
      "val_kl": 0.03644262389426484,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.14860796928405762,
      "ms_per_step": 11.431382252619816,
      "steps": 13,
      "delta_rms_val": 0.055289655923843384,
      "mem_rss_mb": 648.1,
      "mem_peak_rss_mb": 648.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.026435072917682732,
      "train_reg": 0.048668607622375556,
      "val_kl": 0.036457337981024664,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.15327787399291992,
      "ms_per_step": 11.790605691763071,
      "steps": 13,
      "delta_rms_val": 0.05033625289797783,
      "mem_rss_mb": 648.7,
      "mem_peak_rss_mb": 648.7,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.026374901340702934,
      "train_reg": 0.048852825949895276,
      "val_kl": 0.03640737725719484,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.16128826141357422,
      "ms_per_step": 12.406789339505709,
      "steps": 13,
      "delta_rms_val": 0.04855330288410187,
      "mem_rss_mb": 649.8,
      "mem_peak_rss_mb": 649.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.02652877750651106,
      "train_reg": 0.05021547863191123,
      "val_kl": 0.03637969364779771,
      "best_val_kl": 0.03630470112342562,
      "best_epoch": 6,
      "epoch_sec": 0.15254497528076172,
      "ms_per_step": 11.734228867750902,
      "steps": 13,
      "delta_rms_val": 0.0505702868103981,
      "mem_rss_mb": 649.8,
      "mem_peak_rss_mb": 649.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026487028926128798,
      "train_reg": 0.039212693425536585,
      "val_kl": 0.03623952502956974,
      "best_val_kl": 0.03623952502956974,
      "best_epoch": 17,
      "epoch_sec": 0.15105509757995605,
      "ms_per_step": 11.61962289076585,
      "steps": 13,
      "delta_rms_val": 0.053001705557107925,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.026310816781318302,
      "train_reg": 0.05070198104530194,
      "val_kl": 0.03626817024770304,
      "best_val_kl": 0.03623952502956974,
      "best_epoch": 17,
      "epoch_sec": 0.10749483108520508,
      "ms_per_step": 8.26883316040039,
      "steps": 13,
      "delta_rms_val": 0.054537609219551086,
      "mem_rss_mb": 650.1,
      "mem_peak_rss_mb": 650.1,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.02624282782724436,
      "train_reg": 0.05178541930932908,
      "val_kl": 0.036243671417070446,
      "best_val_kl": 0.03623952502956974,
      "best_epoch": 17,
      "epoch_sec": 0.1055610179901123,
      "ms_per_step": 8.120078306931715,
      "steps": 13,
      "delta_rms_val": 0.046826109290122986,
      "mem_rss_mb": 650.2,
      "mem_peak_rss_mb": 650.2,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.02630270150504778,
      "train_reg": 0.04844322372658622,
      "val_kl": 0.03616969007780962,
      "best_val_kl": 0.03616969007780962,
      "best_epoch": 20,
      "epoch_sec": 0.10299205780029297,
      "ms_per_step": 7.92246598463792,
      "steps": 13,
      "delta_rms_val": 0.055257268249988556,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 650.3,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.026368861063000924,
      "train_reg": 0.045910257868836055,
      "val_kl": 0.03644796467267932,
      "best_val_kl": 0.03616969007780962,
      "best_epoch": 20,
      "epoch_sec": 0.10269403457641602,
      "ms_per_step": 7.899541121262771,
      "steps": 13,
      "delta_rms_val": 0.05767598748207092,
      "mem_rss_mb": 650.5,
      "mem_peak_rss_mb": 650.5,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.026174725621395025,
      "train_reg": 0.05709294140841872,
      "val_kl": 0.03616816100125265,
      "best_val_kl": 0.03616969007780962,
      "best_epoch": 20,
      "epoch_sec": 0.10134387016296387,
      "ms_per_step": 7.79568232022799,
      "steps": 13,
      "delta_rms_val": 0.05450020357966423,
      "mem_rss_mb": 650.6,
      "mem_peak_rss_mb": 650.6,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.026099225176405526,
      "train_reg": 0.05399650235285037,
      "val_kl": 0.03605116391882113,
      "best_val_kl": 0.03605116391882113,
      "best_epoch": 23,
      "epoch_sec": 0.09930205345153809,
      "ms_per_step": 7.6386194962721605,
      "steps": 13,
      "delta_rms_val": 0.057463016360998154,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.026105198297277598,
      "train_reg": 0.05518671867044653,
      "val_kl": 0.036043720898293684,
      "best_val_kl": 0.03605116391882113,
      "best_epoch": 23,
      "epoch_sec": 0.0989990234375,
      "ms_per_step": 7.6153094951923075,
      "steps": 13,
      "delta_rms_val": 0.05698860436677933,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.026068437488346675,
      "train_reg": 0.05330385666832204,
      "val_kl": 0.03622687473912018,
      "best_val_kl": 0.03605116391882113,
      "best_epoch": 23,
      "epoch_sec": 0.09701704978942871,
      "ms_per_step": 7.462849983802209,
      "steps": 13,
      "delta_rms_val": 0.053858332335948944,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.026033688186333857,
      "train_reg": 0.05902730766328832,
      "val_kl": 0.03602640279623179,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.09961795806884766,
      "ms_per_step": 7.66291985144982,
      "steps": 13,
      "delta_rms_val": 0.06260401755571365,
      "mem_rss_mb": 651.0,
      "mem_peak_rss_mb": 651.0,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.02614212313021025,
      "train_reg": 0.059692134255394734,
      "val_kl": 0.03685544937507371,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.09800481796264648,
      "ms_per_step": 7.538832150972807,
      "steps": 13,
      "delta_rms_val": 0.05588146299123764,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.026171897879067898,
      "train_reg": 0.0643767073058512,
      "val_kl": 0.0361408594118878,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.09716582298278809,
      "ms_per_step": 7.474294075599084,
      "steps": 13,
      "delta_rms_val": 0.05443789064884186,
      "mem_rss_mb": 651.3,
      "mem_peak_rss_mb": 651.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.02610317024893146,
      "train_reg": 0.0501115486035592,
      "val_kl": 0.03607145645439245,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.09890580177307129,
      "ms_per_step": 7.60813859792856,
      "steps": 13,
      "delta_rms_val": 0.05791809782385826,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.026027302651552668,
      "train_reg": 0.058585945213430975,
      "val_kl": 0.03607967646094803,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.10390114784240723,
      "ms_per_step": 7.992395987877479,
      "steps": 13,
      "delta_rms_val": 0.05698264017701149,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.025964179375033314,
      "train_reg": 0.06263286330418949,
      "val_kl": 0.03634647903362759,
      "best_val_kl": 0.03602640279623179,
      "best_epoch": 26,
      "epoch_sec": 0.11142086982727051,
      "ms_per_step": 8.570836140559269,
      "steps": 13,
      "delta_rms_val": 0.058515455573797226,
      "mem_rss_mb": 651.6,
      "mem_peak_rss_mb": 651.6,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.025899229945416772,
      "train_reg": 0.061171258307170476,
      "val_kl": 0.035915299407741394,
      "best_val_kl": 0.035915299407741394,
      "best_epoch": 32,
      "epoch_sec": 0.1293478012084961,
      "ms_per_step": 9.949830862192007,
      "steps": 13,
      "delta_rms_val": 0.06120046600699425,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.02594479839953318,
      "train_reg": 0.06282677056131228,
      "val_kl": 0.036164302553255326,
      "best_val_kl": 0.035915299407741394,
      "best_epoch": 32,
      "epoch_sec": 0.10859918594360352,
      "ms_per_step": 8.353783534123348,
      "steps": 13,
      "delta_rms_val": 0.05186724662780762,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1164.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.025905559929322836,
      "train_reg": 0.056548453380080646,
      "val_kl": 0.036164649770381634,
      "best_val_kl": 0.035915299407741394,
      "best_epoch": 32,
      "epoch_sec": 0.10298800468444824,
      "ms_per_step": 7.922154206496018,
      "steps": 13,
      "delta_rms_val": 0.06579834222793579,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1164.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.025933432378418844,
      "train_reg": 0.06181961928023959,
      "val_kl": 0.035900885279938205,
      "best_val_kl": 0.035900885279938205,
      "best_epoch": 35,
      "epoch_sec": 0.1034250259399414,
      "ms_per_step": 7.955771226149339,
      "steps": 13,
      "delta_rms_val": 0.057319484651088715,
      "mem_rss_mb": 652.1,
      "mem_peak_rss_mb": 652.1,
      "mem_mps_driver_mb": 1160.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.025858891713446377,
      "train_reg": 0.06511136358976174,
      "val_kl": 0.03587438380089685,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.10081315040588379,
      "ms_per_step": 7.754857723529522,
      "steps": 13,
      "delta_rms_val": 0.061213307082653046,
      "mem_rss_mb": 652.2,
      "mem_peak_rss_mb": 652.2,
      "mem_mps_driver_mb": 1160.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.025927978139312306,
      "train_reg": 0.06647316496358566,
      "val_kl": 0.03603956699100366,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.09788298606872559,
      "ms_per_step": 7.529460466825045,
      "steps": 13,
      "delta_rms_val": 0.052838604897260666,
      "mem_rss_mb": 652.3,
      "mem_peak_rss_mb": 652.3,
      "mem_mps_driver_mb": 1140.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.025829386404389997,
      "train_reg": 0.06422452590857904,
      "val_kl": 0.03630736698673604,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.09713006019592285,
      "ms_per_step": 7.471543091994065,
      "steps": 13,
      "delta_rms_val": 0.06378905475139618,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.025869216326518132,
      "train_reg": 0.06491674253659951,
      "val_kl": 0.03638476823852829,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.10017609596252441,
      "ms_per_step": 7.705853535578801,
      "steps": 13,
      "delta_rms_val": 0.05820733308792114,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.025947651834325437,
      "train_reg": 0.058022731080349624,
      "val_kl": 0.036178022156529974,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.10614585876464844,
      "ms_per_step": 8.16506605881911,
      "steps": 13,
      "delta_rms_val": 0.061786212027072906,
      "mem_rss_mb": 652.6,
      "mem_peak_rss_mb": 652.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.02573835281612594,
      "train_reg": 0.06636475892881079,
      "val_kl": 0.03622334687256417,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.11263680458068848,
      "ms_per_step": 8.664369583129883,
      "steps": 13,
      "delta_rms_val": 0.06173299252986908,
      "mem_rss_mb": 652.7,
      "mem_peak_rss_mb": 652.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.025715316194930816,
      "train_reg": 0.06878095500522383,
      "val_kl": 0.03639366774529956,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.13457584381103516,
      "ms_per_step": 10.351987985464243,
      "steps": 13,
      "delta_rms_val": 0.06328608095645905,
      "mem_rss_mb": 652.8,
      "mem_peak_rss_mb": 652.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.025766879901373243,
      "train_reg": 0.07063937855599814,
      "val_kl": 0.0361903961878181,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.1516420841217041,
      "ms_per_step": 11.664775701669546,
      "steps": 13,
      "delta_rms_val": 0.05499822646379471,
      "mem_rss_mb": 652.9,
      "mem_peak_rss_mb": 652.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.025746136664148017,
      "train_reg": 0.06599198045692145,
      "val_kl": 0.036621125090802974,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15206694602966309,
      "ms_per_step": 11.69745738689716,
      "steps": 13,
      "delta_rms_val": 0.058401357382535934,
      "mem_rss_mb": 653.0,
      "mem_peak_rss_mb": 653.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.02571116693825282,
      "train_reg": 0.06784274604611065,
      "val_kl": 0.03612486971972015,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15438389778137207,
      "ms_per_step": 11.875684444720928,
      "steps": 13,
      "delta_rms_val": 0.0626879334449768,
      "mem_rss_mb": 653.2,
      "mem_peak_rss_mb": 653.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.02573486007058997,
      "train_reg": 0.06364616974427799,
      "val_kl": 0.03599186731319472,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.14751076698303223,
      "ms_per_step": 11.346982075617863,
      "steps": 13,
      "delta_rms_val": 0.06662338227033615,
      "mem_rss_mb": 655.0,
      "mem_peak_rss_mb": 655.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.025648970046902163,
      "train_reg": 0.06905987423466142,
      "val_kl": 0.03621374043194099,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15460610389709473,
      "ms_per_step": 11.892777222853441,
      "steps": 13,
      "delta_rms_val": 0.062025461345911026,
      "mem_rss_mb": 655.1,
      "mem_peak_rss_mb": 655.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.02575484049333253,
      "train_reg": 0.06724027598564825,
      "val_kl": 0.03609375330416214,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15906095504760742,
      "ms_per_step": 12.235458080585186,
      "steps": 13,
      "delta_rms_val": 0.06531421095132828,
      "mem_rss_mb": 655.2,
      "mem_peak_rss_mb": 655.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.025615105653426534,
      "train_reg": 0.0680330526066353,
      "val_kl": 0.03596928081596481,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.1666576862335205,
      "ms_per_step": 12.819822017963116,
      "steps": 13,
      "delta_rms_val": 0.0721765011548996,
      "mem_rss_mb": 655.3,
      "mem_peak_rss_mb": 655.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.025635539060117757,
      "train_reg": 0.07302317723780795,
      "val_kl": 0.03626110607810116,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.1594560146331787,
      "ms_per_step": 12.265847279475285,
      "steps": 13,
      "delta_rms_val": 0.06347422301769257,
      "mem_rss_mb": 656.8,
      "mem_peak_rss_mb": 656.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025600460959071782,
      "train_reg": 0.06966632901303257,
      "val_kl": 0.03620274590601463,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15855884552001953,
      "ms_per_step": 12.196834270770733,
      "steps": 13,
      "delta_rms_val": 0.06571970880031586,
      "mem_rss_mb": 656.9,
      "mem_peak_rss_mb": 656.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.025613205039685342,
      "train_reg": 0.07415483069818958,
      "val_kl": 0.03609065389395188,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.15155291557312012,
      "ms_per_step": 11.657916582547701,
      "steps": 13,
      "delta_rms_val": 0.060122642666101456,
      "mem_rss_mb": 657.0,
      "mem_peak_rss_mb": 657.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.025766571707398458,
      "train_reg": 0.06701294686323417,
      "val_kl": 0.03626085520871127,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.16067886352539062,
      "ms_per_step": 12.359912578876202,
      "steps": 13,
      "delta_rms_val": 0.06293702125549316,
      "mem_rss_mb": 657.5,
      "mem_peak_rss_mb": 657.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.025756737822990195,
      "train_reg": 0.06818868245143149,
      "val_kl": 0.0364056901262219,
      "best_val_kl": 0.03587438380089685,
      "best_epoch": 36,
      "epoch_sec": 0.1550891399383545,
      "ms_per_step": 11.929933841411884,
      "steps": 13,
      "delta_rms_val": 0.06459259241819382,
      "mem_rss_mb": 657.7,
      "mem_peak_rss_mb": 657.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025703882786916897,
      "train_reg": 0.06585936858844912,
      "val_kl": 0.03582983663914147,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15889310836791992,
      "ms_per_step": 12.222546797532301,
      "steps": 13,
      "delta_rms_val": 0.0699692964553833,
      "mem_rss_mb": 657.8,
      "mem_peak_rss_mb": 657.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.025585163084595422,
      "train_reg": 0.0740914848567951,
      "val_kl": 0.036346706838413526,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.11237406730651855,
      "ms_per_step": 8.64415902357835,
      "steps": 13,
      "delta_rms_val": 0.06942193955183029,
      "mem_rss_mb": 657.9,
      "mem_peak_rss_mb": 657.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.025674420056365117,
      "train_reg": 0.07482913547791395,
      "val_kl": 0.03619606540949682,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.103424072265625,
      "ms_per_step": 7.955697866586538,
      "steps": 13,
      "delta_rms_val": 0.061944738030433655,
      "mem_rss_mb": 658.1,
      "mem_peak_rss_mb": 658.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 58,
      "train_kl": 0.02554922992943854,
      "train_reg": 0.06864632563843791,
      "val_kl": 0.03619658789961379,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1044621467590332,
      "ms_per_step": 8.035549750694862,
      "steps": 13,
      "delta_rms_val": 0.0723617821931839,
      "mem_rss_mb": 658.2,
      "mem_peak_rss_mb": 658.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 59,
      "train_kl": 0.0254510605278864,
      "train_reg": 0.07913276031389314,
      "val_kl": 0.036001850638096834,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.10899710655212402,
      "ms_per_step": 8.384392811701847,
      "steps": 13,
      "delta_rms_val": 0.07224598526954651,
      "mem_rss_mb": 658.3,
      "mem_peak_rss_mb": 658.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 60,
      "train_kl": 0.025526079833734727,
      "train_reg": 0.07425965432487219,
      "val_kl": 0.03621407114126447,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.11522316932678223,
      "ms_per_step": 8.863320717444786,
      "steps": 13,
      "delta_rms_val": 0.06951586157083511,
      "mem_rss_mb": 658.4,
      "mem_peak_rss_mb": 658.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 61,
      "train_kl": 0.025533189473119295,
      "train_reg": 0.07796257587981824,
      "val_kl": 0.03625365223528317,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.13944506645202637,
      "ms_per_step": 10.726543573232798,
      "steps": 13,
      "delta_rms_val": 0.06699054688215256,
      "mem_rss_mb": 658.5,
      "mem_peak_rss_mb": 658.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 62,
      "train_kl": 0.025587909733228147,
      "train_reg": 0.07240441840949169,
      "val_kl": 0.03635738219553852,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.14938902854919434,
      "ms_per_step": 11.49146373455341,
      "steps": 13,
      "delta_rms_val": 0.06937306374311447,
      "mem_rss_mb": 658.6,
      "mem_peak_rss_mb": 658.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 63,
      "train_kl": 0.025510304004726064,
      "train_reg": 0.07374076882710795,
      "val_kl": 0.0361461618211618,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15402793884277344,
      "ms_per_step": 11.84830298790565,
      "steps": 13,
      "delta_rms_val": 0.06841724365949631,
      "mem_rss_mb": 659.2,
      "mem_peak_rss_mb": 659.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 64,
      "train_kl": 0.02554012633749356,
      "train_reg": 0.07739031338547067,
      "val_kl": 0.03624432317898323,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1593019962310791,
      "ms_per_step": 12.253999710083008,
      "steps": 13,
      "delta_rms_val": 0.06866536289453506,
      "mem_rss_mb": 660.1,
      "mem_peak_rss_mb": 660.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 65,
      "train_kl": 0.02542680490511297,
      "train_reg": 0.07683652408017777,
      "val_kl": 0.03645788206717115,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.153914213180542,
      "ms_per_step": 11.83955486004169,
      "steps": 13,
      "delta_rms_val": 0.07243786752223969,
      "mem_rss_mb": 660.3,
      "mem_peak_rss_mb": 660.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 66,
      "train_kl": 0.025486655109619567,
      "train_reg": 0.078918667190981,
      "val_kl": 0.03620876658472736,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1492159366607666,
      "ms_per_step": 11.478148973905123,
      "steps": 13,
      "delta_rms_val": 0.06831661611795425,
      "mem_rss_mb": 660.4,
      "mem_peak_rss_mb": 660.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 67,
      "train_kl": 0.025467069200318174,
      "train_reg": 0.07529545560549845,
      "val_kl": 0.03624787495847098,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.14835596084594727,
      "ms_per_step": 11.41199698814979,
      "steps": 13,
      "delta_rms_val": 0.06938958913087845,
      "mem_rss_mb": 662.2,
      "mem_peak_rss_mb": 662.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 68,
      "train_kl": 0.025346802206670224,
      "train_reg": 0.07996390140456844,
      "val_kl": 0.036434481019642584,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1535344123840332,
      "ms_per_step": 11.8103394141564,
      "steps": 13,
      "delta_rms_val": 0.07485613971948624,
      "mem_rss_mb": 662.7,
      "mem_peak_rss_mb": 662.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 69,
      "train_kl": 0.025386250088263985,
      "train_reg": 0.07685894081402174,
      "val_kl": 0.03626177405224483,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.16360092163085938,
      "ms_per_step": 12.584686279296875,
      "steps": 13,
      "delta_rms_val": 0.07458696514368057,
      "mem_rss_mb": 662.8,
      "mem_peak_rss_mb": 662.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 70,
      "train_kl": 0.025332672480372617,
      "train_reg": 0.07866491111935411,
      "val_kl": 0.0363118667596614,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15695905685424805,
      "ms_per_step": 12.073773604172926,
      "steps": 13,
      "delta_rms_val": 0.07311146706342697,
      "mem_rss_mb": 663.0,
      "mem_peak_rss_mb": 663.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 71,
      "train_kl": 0.025276901350769525,
      "train_reg": 0.08406649022763076,
      "val_kl": 0.03608531057474652,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1575629711151123,
      "ms_per_step": 12.120228547316332,
      "steps": 13,
      "delta_rms_val": 0.06902886182069778,
      "mem_rss_mb": 663.1,
      "mem_peak_rss_mb": 663.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 72,
      "train_kl": 0.02528664973371492,
      "train_reg": 0.07675602195278636,
      "val_kl": 0.03636831340068468,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.16045379638671875,
      "ms_per_step": 12.342599722055288,
      "steps": 13,
      "delta_rms_val": 0.07276298850774765,
      "mem_rss_mb": 664.0,
      "mem_peak_rss_mb": 664.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 73,
      "train_kl": 0.025256257321723104,
      "train_reg": 0.08626869353969814,
      "val_kl": 0.03636920032347551,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15549421310424805,
      "ms_per_step": 11.961093315711388,
      "steps": 13,
      "delta_rms_val": 0.06886148452758789,
      "mem_rss_mb": 664.2,
      "mem_peak_rss_mb": 664.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 74,
      "train_kl": 0.02530932272085486,
      "train_reg": 0.0785890998132306,
      "val_kl": 0.03609424076013491,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15381407737731934,
      "ms_per_step": 11.831852105947641,
      "steps": 13,
      "delta_rms_val": 0.08012285083532333,
      "mem_rss_mb": 664.2,
      "mem_peak_rss_mb": 664.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 75,
      "train_kl": 0.0253811859722244,
      "train_reg": 0.08039122016845811,
      "val_kl": 0.03606155441201815,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.14915204048156738,
      "ms_per_step": 11.47323388319749,
      "steps": 13,
      "delta_rms_val": 0.07061848044395447,
      "mem_rss_mb": 664.4,
      "mem_peak_rss_mb": 664.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 76,
      "train_kl": 0.025311231671889457,
      "train_reg": 0.07931012033519429,
      "val_kl": 0.036090916670615536,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.16071081161499023,
      "ms_per_step": 12.362370124230019,
      "steps": 13,
      "delta_rms_val": 0.07468568533658981,
      "mem_rss_mb": 664.5,
      "mem_peak_rss_mb": 664.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 77,
      "train_kl": 0.02533791964247636,
      "train_reg": 0.0814914375833262,
      "val_kl": 0.03622686995327228,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1527690887451172,
      "ms_per_step": 11.751468365009014,
      "steps": 13,
      "delta_rms_val": 0.07314411550760269,
      "mem_rss_mb": 664.6,
      "mem_peak_rss_mb": 664.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 78,
      "train_kl": 0.025350039329166175,
      "train_reg": 0.07662126030293301,
      "val_kl": 0.03621189579990573,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.14916396141052246,
      "ms_per_step": 11.474150877732496,
      "steps": 13,
      "delta_rms_val": 0.07793939113616943,
      "mem_rss_mb": 664.7,
      "mem_peak_rss_mb": 664.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 79,
      "train_kl": 0.0253242817490819,
      "train_reg": 0.07958785473969697,
      "val_kl": 0.03626981023942389,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.14878487586975098,
      "ms_per_step": 11.444990451519306,
      "steps": 13,
      "delta_rms_val": 0.07496070116758347,
      "mem_rss_mb": 664.8,
      "mem_peak_rss_mb": 664.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 80,
      "train_kl": 0.02518880354546928,
      "train_reg": 0.08437987672981975,
      "val_kl": 0.036082032223621795,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.16077303886413574,
      "ms_per_step": 12.36715683570275,
      "steps": 13,
      "delta_rms_val": 0.07038839906454086,
      "mem_rss_mb": 665.0,
      "mem_peak_rss_mb": 665.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 81,
      "train_kl": 0.025241152605015988,
      "train_reg": 0.0802900482650058,
      "val_kl": 0.036652801657480555,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15313291549682617,
      "ms_per_step": 11.779455038217398,
      "steps": 13,
      "delta_rms_val": 0.07593008875846863,
      "mem_rss_mb": 665.1,
      "mem_peak_rss_mb": 665.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 82,
      "train_kl": 0.025242393747830043,
      "train_reg": 0.08022685526432692,
      "val_kl": 0.03626011185878886,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15973305702209473,
      "ms_per_step": 12.287158232468824,
      "steps": 13,
      "delta_rms_val": 0.07879440486431122,
      "mem_rss_mb": 665.2,
      "mem_peak_rss_mb": 665.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 83,
      "train_kl": 0.02506280319460554,
      "train_reg": 0.088253454162291,
      "val_kl": 0.03602178742200479,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.15596890449523926,
      "ms_per_step": 11.997608038095327,
      "steps": 13,
      "delta_rms_val": 0.07334650307893753,
      "mem_rss_mb": 665.3,
      "mem_peak_rss_mb": 665.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 84,
      "train_kl": 0.025186105325137122,
      "train_reg": 0.08730344775689924,
      "val_kl": 0.03655589776713114,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1560988426208496,
      "ms_per_step": 12.007603278526894,
      "steps": 13,
      "delta_rms_val": 0.07202357053756714,
      "mem_rss_mb": 665.5,
      "mem_peak_rss_mb": 665.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 85,
      "train_kl": 0.02519604698891319,
      "train_reg": 0.07880656235629994,
      "val_kl": 0.036458364338537566,
      "best_val_kl": 0.03582983663914147,
      "best_epoch": 55,
      "epoch_sec": 0.1488938331604004,
      "ms_per_step": 11.453371781569262,
      "steps": 13,
      "delta_rms_val": 0.08021251112222672,
      "mem_rss_mb": 665.6,
      "mem_peak_rss_mb": 665.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 17.591514110565186,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 666 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.84,
      "used_gb": 6.71,
      "percent": 63.5
    },
    "epoch_sec_median": 0.14751076698303223,
    "epoch_sec_first": 0.3139209747314453,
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
  "run_id": "az_stack_mlp_10f_s44",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s44/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] mlp (ctx 4, hidden 256, layers 1) 10f (HiC) seed 44: best val(chr6) KL 0.03583 at epoch 55 (85/200 epochs, cap_binding=False); test(chr9) KL 0.03691, Sp 0.9321; reload_delta=0.00e+00

