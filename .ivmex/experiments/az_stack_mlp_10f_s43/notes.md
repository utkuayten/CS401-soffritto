# Run az_stack_mlp_10f_s43

- **created_at:** 2026-12-27T15:31:28+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 10f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](mlp, enc_in=10)", "params_total": 64272, "params_trainable": 64272, "arch_hparams": {"model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "model_input": "stack", "in_ch": 26}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC"}`
- hyperparameters: `{"run_id": "az_stack_mlp_10f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "mlp", "context": 4, "hidden": 256, "layers": 1, "dropout": 0.1, "lr": 0.0006254570938720956, "weight_decay": 0.002128610880058942, "lam": 0.006219189854745831, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 43, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_mlp_10f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 10f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 43
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 10 --hic_col HiC --model_input stack --model_type mlp --context 4 --hidden 256 --layers 1 --dropout 0.1 --lr 0.0006254570938720956 --weight_decay 0.002128610880058942 --lam 0.006219189854745831 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 43 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_mlp_10f_s43 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 10f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 14.972485065460205 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 663 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.78, "used_gb": 6.77, "percent": 63.9}, "epoch_sec_median": 0.13893485069274902, "epoch_sec_first": 0.30769920349121094, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=4 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.006219189854745831 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02880 | 0.03649 | 0.3077 | 23.67 | 1246 | 644 |
| 2 | 0.02753 | 0.03681 | 0.09839 | 7.568 | 1246 | 644.6 |
| 3 | 0.02724 | 0.03690 | 0.09761 | 7.508 | 1246 | 646.8 |
| 4 | 0.02707 | 0.03691 | 0.09943 | 7.648 | 1246 | 647 |
| 5 | 0.02690 | 0.03659 | 0.1098 | 8.449 | 1246 | 647.1 |
| 6 | 0.02683 | 0.03672 | 0.114 | 8.768 | 1246 | 647.2 |
| 7 | 0.02676 | 0.03629 | 0.1378 | 10.6 | 1246 | 647.4 |
| 8 | 0.02675 | 0.03668 | 0.1072 | 8.243 | 1246 | 648.8 |
| 9 | 0.02676 | 0.03627 | 0.1032 | 7.936 | 1246 | 649 |
| 10 | 0.02667 | 0.03675 | 0.1011 | 7.779 | 1246 | 649.1 |
| 11 | 0.02667 | 0.03652 | 0.09794 | 7.534 | 1246 | 649.2 |
| 12 | 0.02667 | 0.03643 | 0.09914 | 7.626 | 1246 | 649.3 |
| 13 | 0.02653 | 0.03634 | 0.106 | 8.151 | 1246 | 649.3 |
| 14 | 0.02650 | 0.03665 | 0.1121 | 8.622 | 1246 | 649.4 |
| 15 | 0.02649 | 0.03642 | 0.13 | 10 | 1246 | 649.5 |
| 16 | 0.02652 | 0.03645 | 0.1514 | 11.65 | 1246 | 649.7 |
| 17 | 0.02644 | 0.03620 | 0.1569 | 12.07 | 1246 | 650 |
| 18 | 0.02635 | 0.03626 | 0.1082 | 8.32 | 1198 | 650 |
| 19 | 0.02638 | 0.03622 | 0.1031 | 7.928 | 1198 | 650.6 |
| 20 | 0.02653 | 0.03644 | 0.1046 | 8.043 | 1198 | 650.7 |
| 21 | 0.02641 | 0.03649 | 0.1088 | 8.368 | 1198 | 650.8 |
| 22 | 0.02631 | 0.03644 | 0.1154 | 8.874 | 1198 | 650.9 |
| 23 | 0.02625 | 0.03636 | 0.1389 | 10.69 | 1178 | 651.1 |
| 24 | 0.02627 | 0.03643 | 0.1476 | 11.36 | 1178 | 652.7 |
| 25 | 0.02619 | 0.03681 | 0.1426 | 10.97 | 1178 | 652.9 |
| 26 | 0.02623 | 0.03624 | 0.151 | 11.61 | 1178 | 655.7 |
| 27 | 0.02615 | 0.03650 | 0.1636 | 12.59 | 1178 | 656.3 |
| 28 | 0.02613 | 0.03614 | 0.1596 | 12.28 | 1178 | 657.4 |
| 29 | 0.02606 | 0.03621 | 0.1082 | 8.324 | 1178 | 657.5 |
| 30 | 0.02608 | 0.03606 | 0.1029 | 7.918 | 1178 | 657.6 |
| 31 | 0.02611 | 0.03639 | 0.1001 | 7.701 | 1164 | 658.5 |
| 32 | 0.02612 | 0.03630 | 0.09731 | 7.485 | 1164 | 658.6 |
| 33 | 0.02600 | 0.03637 | 0.09888 | 7.606 | 1160 | 658.7 |
| 34 | 0.02608 | 0.03647 | 0.1061 | 8.159 | 1160 | 658.8 |
| 35 | 0.02591 | 0.03626 | 0.1147 | 8.823 | 1140 | 658.9 |
| 36 | 0.02591 | 0.03592 | 0.1363 | 10.49 | 1104 | 659 |
| 37 | 0.02600 | 0.03596 | 0.1054 | 8.106 | 1104 | 659.1 |
| 38 | 0.02592 | 0.03609 | 0.1028 | 7.904 | 1104 | 659.2 |
| 39 | 0.02592 | 0.03618 | 0.1032 | 7.939 | 1104 | 659.3 |
| 40 | 0.02598 | 0.03674 | 0.1089 | 8.378 | 1104 | 659.4 |
| 41 | 0.02607 | 0.03605 | 0.1138 | 8.751 | 1104 | 659.5 |
| 42 | 0.02593 | 0.03606 | 0.137 | 10.54 | 1104 | 659.7 |
| 43 | 0.02587 | 0.03632 | 0.1534 | 11.8 | 1104 | 659.7 |
| 44 | 0.02599 | 0.03686 | 0.1613 | 12.4 | 1104 | 659.8 |
| 45 | 0.02587 | 0.03649 | 0.1599 | 12.3 | 1104 | 660 |
| 46 | 0.02589 | 0.03615 | 0.1502 | 11.55 | 1104 | 660.1 |
| 47 | 0.02584 | 0.03640 | 0.148 | 11.38 | 1104 | 660.2 |
| 48 | 0.02591 | 0.03614 | 0.1511 | 11.62 | 1104 | 660.3 |
| 49 | 0.02580 | 0.03604 | 0.1443 | 11.1 | 1104 | 660.4 |
| 50 | 0.02573 | 0.03645 | 0.156 | 12 | 1104 | 660.6 |
| 51 | 0.02575 | 0.03670 | 0.1668 | 12.83 | 1104 | 660.7 |
| 52 | 0.02598 | 0.03614 | 0.1502 | 11.56 | 1104 | 660.8 |
| 53 | 0.02584 | 0.03626 | 0.1597 | 12.29 | 1104 | 660.9 |
| 54 | 0.02569 | 0.03660 | 0.1507 | 11.6 | 1104 | 661 |
| 55 | 0.02569 | 0.03598 | 0.1651 | 12.7 | 1104 | 661.1 |
| 56 | 0.02570 | 0.03604 | 0.1546 | 11.89 | 1104 | 661.9 |
| 57 | 0.02563 | 0.03611 | 0.1564 | 12.03 | 1104 | 662 |
| 58 | 0.02565 | 0.03626 | 0.1441 | 11.08 | 1104 | 662.1 |
| 59 | 0.02567 | 0.03608 | 0.1556 | 11.97 | 1104 | 662.2 |
| 60 | 0.02564 | 0.03653 | 0.1656 | 12.74 | 1104 | 662.4 |
| 61 | 0.02560 | 0.03605 | 0.1474 | 11.34 | 1104 | 662.5 |
| 62 | 0.02560 | 0.03649 | 0.1507 | 11.59 | 1104 | 662.5 |
| 63 | 0.02552 | 0.03618 | 0.1557 | 11.98 | 1104 | 662.7 |
| 64 | 0.02554 | 0.03661 | 0.1628 | 12.52 | 1104 | 663.2 |
| 65 | 0.02569 | 0.03624 | 0.1571 | 12.09 | 1104 | 663.3 |
| 66 | 0.02553 | 0.03598 | 0.1592 | 12.25 | 1104 | 663.4 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.03591868723247276,
    "best_epoch": 36,
    "epochs_run": 66,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03591868724917494,
      "MAE": 0.009503174475574045,
      "MSE": 0.0002265531106192335,
      "RMSE": 0.015051681322006306,
      "SpearmanR": 0.9418333366974824,
      "Wasserstein": 0.41205385325069455,
      "KSstat": 0.2864489826451227,
      "KL_batchmean_rows": 0.03591868723247276
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03591868724917494,
          "MAE": 0.009503174475574045,
          "MSE": 0.0002265531106192335,
          "RMSE": 0.015051681322006306,
          "SpearmanR": 0.9418333366974824,
          "Wasserstein": 0.41205385325069455,
          "KSstat": 0.2864489826451227,
          "KL_batchmean_rows": 0.03591868723247276
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.05819141864776611
      }
    },
    "test": {
      "KL": 0.03739681944142853,
      "MAE": 0.009422426539928041,
      "MSE": 0.00023703506499898414,
      "RMSE": 0.015395943134442402,
      "SpearmanR": 0.9313337006268009,
      "Wasserstein": 0.4196855506791796,
      "KSstat": 0.2796619782214156,
      "KL_batchmean_rows": 0.03739681927044242
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.03739681944142853,
          "MAE": 0.009422426539928041,
          "MSE": 0.00023703506499898414,
          "RMSE": 0.015395943134442402,
          "SpearmanR": 0.9313337006268009,
          "Wasserstein": 0.4196855506791796,
          "KSstat": 0.2796619782214156,
          "KL_batchmean_rows": 0.03739681927044242
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.05746915191411972
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.028800056656349566,
      "train_reg": 0.04905023024516934,
      "val_kl": 0.03648589551713599,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.30769920349121094,
      "ms_per_step": 23.669169499323917,
      "steps": 13,
      "delta_rms_val": 0.02177313156425953,
      "mem_rss_mb": 644.0,
      "mem_peak_rss_mb": 646.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.027531259930256378,
      "train_reg": 0.012769938895134352,
      "val_kl": 0.036810343123986344,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.09838676452636719,
      "ms_per_step": 7.568212655874399,
      "steps": 13,
      "delta_rms_val": 0.03751764073967934,
      "mem_rss_mb": 644.6,
      "mem_peak_rss_mb": 646.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.027240333210494842,
      "train_reg": 0.024498449708339046,
      "val_kl": 0.036899754460037855,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.09760594367980957,
      "ms_per_step": 7.508149513831506,
      "steps": 13,
      "delta_rms_val": 0.03622686117887497,
      "mem_rss_mb": 646.8,
      "mem_peak_rss_mb": 646.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.02706894253677364,
      "train_reg": 0.024814357618527877,
      "val_kl": 0.03690914190934949,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.09942984580993652,
      "ms_per_step": 7.648449677687425,
      "steps": 13,
      "delta_rms_val": 0.0442550852894783,
      "mem_rss_mb": 647.0,
      "mem_peak_rss_mb": 647.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.02689846553420072,
      "train_reg": 0.03135201159460613,
      "val_kl": 0.03659461719171107,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.10983395576477051,
      "ms_per_step": 8.448765828059269,
      "steps": 13,
      "delta_rms_val": 0.044802360236644745,
      "mem_rss_mb": 647.1,
      "mem_peak_rss_mb": 647.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.02683453533892961,
      "train_reg": 0.03636578494907258,
      "val_kl": 0.03672382363157442,
      "best_val_kl": 0.03648589551713599,
      "best_epoch": 1,
      "epoch_sec": 0.11398983001708984,
      "ms_per_step": 8.768448462853065,
      "steps": 13,
      "delta_rms_val": 0.047270700335502625,
      "mem_rss_mb": 647.2,
      "mem_peak_rss_mb": 647.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.02675874192921144,
      "train_reg": 0.03708291659005429,
      "val_kl": 0.03628951703920434,
      "best_val_kl": 0.03628951703920434,
      "best_epoch": 7,
      "epoch_sec": 0.1378023624420166,
      "ms_per_step": 10.60018172630897,
      "steps": 13,
      "delta_rms_val": 0.051200464367866516,
      "mem_rss_mb": 647.4,
      "mem_peak_rss_mb": 647.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.026752374770972382,
      "train_reg": 0.04113688051048051,
      "val_kl": 0.036682772084474825,
      "best_val_kl": 0.03628951703920434,
      "best_epoch": 7,
      "epoch_sec": 0.10716485977172852,
      "ms_per_step": 8.243450751671425,
      "steps": 13,
      "delta_rms_val": 0.042368218302726746,
      "mem_rss_mb": 648.8,
      "mem_peak_rss_mb": 648.8,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.026755924029076984,
      "train_reg": 0.03293518595544673,
      "val_kl": 0.0362709377180945,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.10316300392150879,
      "ms_per_step": 7.935615686269907,
      "steps": 13,
      "delta_rms_val": 0.049132466316223145,
      "mem_rss_mb": 649.0,
      "mem_peak_rss_mb": 649.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.026674309423341324,
      "train_reg": 0.03770307922149217,
      "val_kl": 0.036746206259118876,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.10113310813903809,
      "ms_per_step": 7.779469856849084,
      "steps": 13,
      "delta_rms_val": 0.051628753542900085,
      "mem_rss_mb": 649.1,
      "mem_peak_rss_mb": 649.1,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.02666764776695721,
      "train_reg": 0.03890909172478428,
      "val_kl": 0.03651525837004053,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.09794116020202637,
      "ms_per_step": 7.533935400155874,
      "steps": 13,
      "delta_rms_val": 0.052116282284259796,
      "mem_rss_mb": 649.2,
      "mem_peak_rss_mb": 649.2,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.026666347663085982,
      "train_reg": 0.037843930965496785,
      "val_kl": 0.03642607490396399,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.09914016723632812,
      "ms_per_step": 7.626166710486779,
      "steps": 13,
      "delta_rms_val": 0.04639973118901253,
      "mem_rss_mb": 649.3,
      "mem_peak_rss_mb": 649.3,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.026527134185343255,
      "train_reg": 0.042975646210400516,
      "val_kl": 0.036342056987961675,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.10595989227294922,
      "ms_per_step": 8.150760944073017,
      "steps": 13,
      "delta_rms_val": 0.05123404413461685,
      "mem_rss_mb": 649.3,
      "mem_peak_rss_mb": 649.3,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.026504356295672486,
      "train_reg": 0.04617791320855978,
      "val_kl": 0.036646915747779674,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.11208820343017578,
      "ms_per_step": 8.622169494628906,
      "steps": 13,
      "delta_rms_val": 0.046304360032081604,
      "mem_rss_mb": 649.4,
      "mem_peak_rss_mb": 649.4,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.0264881214941201,
      "train_reg": 0.04281936226303476,
      "val_kl": 0.0364166907943988,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.13004302978515625,
      "ms_per_step": 10.003309983473558,
      "steps": 13,
      "delta_rms_val": 0.05139787867665291,
      "mem_rss_mb": 649.5,
      "mem_peak_rss_mb": 649.5,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.026515204491614083,
      "train_reg": 0.043006750256613255,
      "val_kl": 0.03645323961376047,
      "best_val_kl": 0.0362709377180945,
      "best_epoch": 9,
      "epoch_sec": 0.15144014358520508,
      "ms_per_step": 11.649241814246544,
      "steps": 13,
      "delta_rms_val": 0.04820303991436958,
      "mem_rss_mb": 649.7,
      "mem_peak_rss_mb": 649.7,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026438894197433133,
      "train_reg": 0.046677286637823584,
      "val_kl": 0.03620008213214651,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.15686702728271484,
      "ms_per_step": 12.06669440636268,
      "steps": 13,
      "delta_rms_val": 0.04871894419193268,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1246.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.02635170531871093,
      "train_reg": 0.045399638900447174,
      "val_kl": 0.036260162973693305,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.10816097259521484,
      "ms_per_step": 8.320074815016527,
      "steps": 13,
      "delta_rms_val": 0.05568208172917366,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.026380491564422657,
      "train_reg": 0.049969484042799106,
      "val_kl": 0.03621523566377971,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.10306406021118164,
      "ms_per_step": 7.928004631629357,
      "steps": 13,
      "delta_rms_val": 0.052098412066698074,
      "mem_rss_mb": 650.6,
      "mem_peak_rss_mb": 650.6,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.02652865241662074,
      "train_reg": 0.0475671885179505,
      "val_kl": 0.03643900882704577,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.10455703735351562,
      "ms_per_step": 8.04284902719351,
      "steps": 13,
      "delta_rms_val": 0.04135496914386749,
      "mem_rss_mb": 650.7,
      "mem_peak_rss_mb": 650.7,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.026406931735363154,
      "train_reg": 0.04366163052351871,
      "val_kl": 0.03649082317327329,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.1087801456451416,
      "ms_per_step": 8.367703511164738,
      "steps": 13,
      "delta_rms_val": 0.05482841655611992,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.02630765324367919,
      "train_reg": 0.046917354234772106,
      "val_kl": 0.03644270406747663,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.11536502838134766,
      "ms_per_step": 8.874232952411358,
      "steps": 13,
      "delta_rms_val": 0.054998792707920074,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1198.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.026248742908797244,
      "train_reg": 0.05335602739659554,
      "val_kl": 0.03635574296218635,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.13893485069274902,
      "ms_per_step": 10.68729620713454,
      "steps": 13,
      "delta_rms_val": 0.04966912418603897,
      "mem_rss_mb": 651.1,
      "mem_peak_rss_mb": 651.1,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.026265774333711342,
      "train_reg": 0.04643459447304409,
      "val_kl": 0.036425982983549654,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.14764118194580078,
      "ms_per_step": 11.35701399583083,
      "steps": 13,
      "delta_rms_val": 0.052616316825151443,
      "mem_rss_mb": 652.7,
      "mem_peak_rss_mb": 652.7,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.02618714399272445,
      "train_reg": 0.05583658008504102,
      "val_kl": 0.03680881870651803,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.14263296127319336,
      "ms_per_step": 10.971766251784105,
      "steps": 13,
      "delta_rms_val": 0.05404277145862579,
      "mem_rss_mb": 652.9,
      "mem_peak_rss_mb": 652.9,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.026229051216444726,
      "train_reg": 0.04816968476864573,
      "val_kl": 0.03623560065695614,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.1509549617767334,
      "ms_per_step": 11.6119201366718,
      "steps": 13,
      "delta_rms_val": 0.05583023652434349,
      "mem_rss_mb": 655.7,
      "mem_peak_rss_mb": 655.7,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.026152084253508456,
      "train_reg": 0.055983067304069496,
      "val_kl": 0.03650303190105144,
      "best_val_kl": 0.03620008213214651,
      "best_epoch": 17,
      "epoch_sec": 0.16361117362976074,
      "ms_per_step": 12.585474894596981,
      "steps": 13,
      "delta_rms_val": 0.05305821821093559,
      "mem_rss_mb": 656.3,
      "mem_peak_rss_mb": 656.3,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.026125159903848963,
      "train_reg": 0.05411298079012262,
      "val_kl": 0.036136717300663104,
      "best_val_kl": 0.036136717300663104,
      "best_epoch": 28,
      "epoch_sec": 0.15959763526916504,
      "ms_per_step": 12.276741174551157,
      "steps": 13,
      "delta_rms_val": 0.0546390563249588,
      "mem_rss_mb": 657.4,
      "mem_peak_rss_mb": 657.4,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.02605715344018487,
      "train_reg": 0.05559289112301203,
      "val_kl": 0.036207690493736344,
      "best_val_kl": 0.036136717300663104,
      "best_epoch": 28,
      "epoch_sec": 0.10820722579956055,
      "ms_per_step": 8.32363275381235,
      "steps": 13,
      "delta_rms_val": 0.0541958287358284,
      "mem_rss_mb": 657.5,
      "mem_peak_rss_mb": 657.5,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.02607976143132733,
      "train_reg": 0.05427487821875299,
      "val_kl": 0.03606230796459882,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.10293793678283691,
      "ms_per_step": 7.918302829448994,
      "steps": 13,
      "delta_rms_val": 0.05762717127799988,
      "mem_rss_mb": 657.6,
      "mem_peak_rss_mb": 657.6,
      "mem_mps_driver_mb": 1178.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.02610844140612037,
      "train_reg": 0.060193162879084765,
      "val_kl": 0.0363870697385934,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.10011482238769531,
      "ms_per_step": 7.70114018366887,
      "steps": 13,
      "delta_rms_val": 0.051041439175605774,
      "mem_rss_mb": 658.5,
      "mem_peak_rss_mb": 658.5,
      "mem_mps_driver_mb": 1164.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.026120004554287195,
      "train_reg": 0.04876096085934768,
      "val_kl": 0.03630427455860585,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.0973060131072998,
      "ms_per_step": 7.485077931330754,
      "steps": 13,
      "delta_rms_val": 0.05751616880297661,
      "mem_rss_mb": 658.6,
      "mem_peak_rss_mb": 658.6,
      "mem_mps_driver_mb": 1164.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.026004171235350867,
      "train_reg": 0.05711094444657387,
      "val_kl": 0.03636958939453011,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.09888100624084473,
      "ms_per_step": 7.606231249295748,
      "steps": 13,
      "delta_rms_val": 0.05778934806585312,
      "mem_rss_mb": 658.7,
      "mem_peak_rss_mb": 658.7,
      "mem_mps_driver_mb": 1160.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.02607860976825234,
      "train_reg": 0.053259950838702226,
      "val_kl": 0.03647290207889452,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.10606789588928223,
      "ms_per_step": 8.159068914560171,
      "steps": 13,
      "delta_rms_val": 0.06273335218429565,
      "mem_rss_mb": 658.8,
      "mem_peak_rss_mb": 658.8,
      "mem_mps_driver_mb": 1160.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.025908696153280838,
      "train_reg": 0.0619955262067164,
      "val_kl": 0.03626101220882594,
      "best_val_kl": 0.03606230796459882,
      "best_epoch": 30,
      "epoch_sec": 0.11469793319702148,
      "ms_per_step": 8.822917938232422,
      "steps": 13,
      "delta_rms_val": 0.06010667234659195,
      "mem_rss_mb": 658.9,
      "mem_peak_rss_mb": 658.9,
      "mem_mps_driver_mb": 1140.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.025912347763862607,
      "train_reg": 0.06472979388628095,
      "val_kl": 0.03591868723247276,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.136307954788208,
      "ms_per_step": 10.485227291400616,
      "steps": 13,
      "delta_rms_val": 0.05819141864776611,
      "mem_rss_mb": 659.0,
      "mem_peak_rss_mb": 659.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.025999831157848024,
      "train_reg": 0.0615397227767747,
      "val_kl": 0.035960904280673014,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.10537886619567871,
      "ms_per_step": 8.106066630436825,
      "steps": 13,
      "delta_rms_val": 0.058518312871456146,
      "mem_rss_mb": 659.1,
      "mem_peak_rss_mb": 659.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.025924346600877706,
      "train_reg": 0.05757513718490853,
      "val_kl": 0.03609283456066372,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.1027519702911377,
      "ms_per_step": 7.9039977147029,
      "steps": 13,
      "delta_rms_val": 0.05716172233223915,
      "mem_rss_mb": 659.2,
      "mem_peak_rss_mb": 659.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.025923863939758547,
      "train_reg": 0.06398734266040006,
      "val_kl": 0.03618408291246844,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.10320210456848145,
      "ms_per_step": 7.938623428344727,
      "steps": 13,
      "delta_rms_val": 0.05600970610976219,
      "mem_rss_mb": 659.3,
      "mem_peak_rss_mb": 659.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.025980860191431605,
      "train_reg": 0.06207335082722275,
      "val_kl": 0.036740844756143684,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.10891270637512207,
      "ms_per_step": 8.377900490394005,
      "steps": 13,
      "delta_rms_val": 0.04942487180233002,
      "mem_rss_mb": 659.4,
      "mem_peak_rss_mb": 659.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.026067313404954804,
      "train_reg": 0.04935594672159209,
      "val_kl": 0.036046426979458354,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.11375999450683594,
      "ms_per_step": 8.75076880821815,
      "steps": 13,
      "delta_rms_val": 0.06318827718496323,
      "mem_rss_mb": 659.5,
      "mem_peak_rss_mb": 659.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.025926651966928622,
      "train_reg": 0.07133708174201431,
      "val_kl": 0.03606336482235873,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.13704609870910645,
      "ms_per_step": 10.542007593008188,
      "steps": 13,
      "delta_rms_val": 0.05923756957054138,
      "mem_rss_mb": 659.7,
      "mem_peak_rss_mb": 659.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.025874576067622022,
      "train_reg": 0.06626494284122854,
      "val_kl": 0.03631762939910378,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15338397026062012,
      "ms_per_step": 11.798766943124624,
      "steps": 13,
      "delta_rms_val": 0.05535811558365822,
      "mem_rss_mb": 659.7,
      "mem_peak_rss_mb": 659.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.02598967633858404,
      "train_reg": 0.05064723715874001,
      "val_kl": 0.036855802468191805,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.16126108169555664,
      "ms_per_step": 12.404698591965895,
      "steps": 13,
      "delta_rms_val": 0.061457544565200806,
      "mem_rss_mb": 659.8,
      "mem_peak_rss_mb": 659.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.02586871340889632,
      "train_reg": 0.07085926333545198,
      "val_kl": 0.036488704259977064,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15994596481323242,
      "ms_per_step": 12.303535754864033,
      "steps": 13,
      "delta_rms_val": 0.0589887835085392,
      "mem_rss_mb": 660.0,
      "mem_peak_rss_mb": 660.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.02589256572651508,
      "train_reg": 0.05989146404930422,
      "val_kl": 0.0361466653633907,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15021276473999023,
      "ms_per_step": 11.554828056922325,
      "steps": 13,
      "delta_rms_val": 0.05906114727258682,
      "mem_rss_mb": 660.1,
      "mem_peak_rss_mb": 660.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.025844231071474426,
      "train_reg": 0.0662956518630191,
      "val_kl": 0.036400233909025664,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.1479809284210205,
      "ms_per_step": 11.3831483400785,
      "steps": 13,
      "delta_rms_val": 0.056529540568590164,
      "mem_rss_mb": 660.2,
      "mem_peak_rss_mb": 660.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.025908054061269968,
      "train_reg": 0.05945001196284393,
      "val_kl": 0.036142513497484055,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15111184120178223,
      "ms_per_step": 11.62398778475248,
      "steps": 13,
      "delta_rms_val": 0.062130339443683624,
      "mem_rss_mb": 660.3,
      "mem_peak_rss_mb": 660.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.02579942476849226,
      "train_reg": 0.0649842420176704,
      "val_kl": 0.03603509751560548,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.14430689811706543,
      "ms_per_step": 11.100530624389648,
      "steps": 13,
      "delta_rms_val": 0.06348956376314163,
      "mem_rss_mb": 660.4,
      "mem_peak_rss_mb": 660.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.025726302765835502,
      "train_reg": 0.06735923557669901,
      "val_kl": 0.0364503724167429,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15604901313781738,
      "ms_per_step": 12.003770241370567,
      "steps": 13,
      "delta_rms_val": 0.06597920507192612,
      "mem_rss_mb": 660.6,
      "mem_peak_rss_mb": 660.6,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025746642592791094,
      "train_reg": 0.07367051195059185,
      "val_kl": 0.03669590305830091,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.16683411598205566,
      "ms_per_step": 12.833393537081205,
      "steps": 13,
      "delta_rms_val": 0.06061050295829773,
      "mem_rss_mb": 660.7,
      "mem_peak_rss_mb": 660.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.025984729791369954,
      "train_reg": 0.05875395473178622,
      "val_kl": 0.03614002843776138,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15021800994873047,
      "ms_per_step": 11.555231534517729,
      "steps": 13,
      "delta_rms_val": 0.05999644845724106,
      "mem_rss_mb": 660.8,
      "mem_peak_rss_mb": 660.8,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.025844599323685786,
      "train_reg": 0.06142175440387316,
      "val_kl": 0.03626256601753006,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15972566604614258,
      "ms_per_step": 12.28658969585712,
      "steps": 13,
      "delta_rms_val": 0.06067335233092308,
      "mem_rss_mb": 660.9,
      "mem_peak_rss_mb": 660.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.025694616010075576,
      "train_reg": 0.06982998883907984,
      "val_kl": 0.036601667059084984,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15074777603149414,
      "ms_per_step": 11.595982771653395,
      "steps": 13,
      "delta_rms_val": 0.061345554888248444,
      "mem_rss_mb": 661.0,
      "mem_peak_rss_mb": 661.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025692062198660742,
      "train_reg": 0.06370935553363609,
      "val_kl": 0.0359814047640294,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.16509795188903809,
      "ms_per_step": 12.69984245300293,
      "steps": 13,
      "delta_rms_val": 0.06062886491417885,
      "mem_rss_mb": 661.1,
      "mem_peak_rss_mb": 661.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.025697967713489225,
      "train_reg": 0.06805508649124989,
      "val_kl": 0.03604149894567945,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15460610389709473,
      "ms_per_step": 11.892777222853441,
      "steps": 13,
      "delta_rms_val": 0.06127277389168739,
      "mem_rss_mb": 661.9,
      "mem_peak_rss_mb": 661.9,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.025625623979779442,
      "train_reg": 0.07270107049145992,
      "val_kl": 0.036112069033241746,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.1563708782196045,
      "ms_per_step": 12.028529093815731,
      "steps": 13,
      "delta_rms_val": 0.06084144115447998,
      "mem_rss_mb": 662.0,
      "mem_peak_rss_mb": 662.0,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 58,
      "train_kl": 0.02565420155014919,
      "train_reg": 0.06924834285414516,
      "val_kl": 0.03626232633347917,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.14409971237182617,
      "ms_per_step": 11.084593259371244,
      "steps": 13,
      "delta_rms_val": 0.0663275346159935,
      "mem_rss_mb": 662.1,
      "mem_peak_rss_mb": 662.1,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 59,
      "train_kl": 0.025666103953074056,
      "train_reg": 0.06629676120073315,
      "val_kl": 0.036076523491033095,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15564680099487305,
      "ms_per_step": 11.972830845759464,
      "steps": 13,
      "delta_rms_val": 0.0652381032705307,
      "mem_rss_mb": 662.2,
      "mem_peak_rss_mb": 662.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 60,
      "train_kl": 0.025639612052315765,
      "train_reg": 0.07338664204731972,
      "val_kl": 0.03652888613943628,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.16560816764831543,
      "ms_per_step": 12.739089819101187,
      "steps": 13,
      "delta_rms_val": 0.06441899389028549,
      "mem_rss_mb": 662.4,
      "mem_peak_rss_mb": 662.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 61,
      "train_kl": 0.02559931879626013,
      "train_reg": 0.07091661216762134,
      "val_kl": 0.036054544248722634,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.14744997024536133,
      "ms_per_step": 11.342305403489332,
      "steps": 13,
      "delta_rms_val": 0.062260307371616364,
      "mem_rss_mb": 662.5,
      "mem_peak_rss_mb": 662.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 62,
      "train_kl": 0.02559573608556298,
      "train_reg": 0.06882766654696641,
      "val_kl": 0.0364912194366954,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.1507248878479004,
      "ms_per_step": 11.594222142146183,
      "steps": 13,
      "delta_rms_val": 0.06453591585159302,
      "mem_rss_mb": 662.5,
      "mem_peak_rss_mb": 662.5,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 63,
      "train_kl": 0.025524698009423554,
      "train_reg": 0.07653193108116797,
      "val_kl": 0.03618171074745681,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.1557009220123291,
      "ms_per_step": 11.976994000948393,
      "steps": 13,
      "delta_rms_val": 0.06580828875303268,
      "mem_rss_mb": 662.7,
      "mem_peak_rss_mb": 662.7,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 64,
      "train_kl": 0.02553530891899063,
      "train_reg": 0.07737179712081423,
      "val_kl": 0.03661489780649481,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.16276884078979492,
      "ms_per_step": 12.520680060753456,
      "steps": 13,
      "delta_rms_val": 0.06162967160344124,
      "mem_rss_mb": 663.2,
      "mem_peak_rss_mb": 663.2,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 65,
      "train_kl": 0.025692837761400144,
      "train_reg": 0.0625291420615403,
      "val_kl": 0.03623617849418568,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15714597702026367,
      "ms_per_step": 12.088152078481821,
      "steps": 13,
      "delta_rms_val": 0.06812794506549835,
      "mem_rss_mb": 663.3,
      "mem_peak_rss_mb": 663.3,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 66,
      "train_kl": 0.025530898836732426,
      "train_reg": 0.0785267998286282,
      "val_kl": 0.03597972163349426,
      "best_val_kl": 0.03591868723247276,
      "best_epoch": 36,
      "epoch_sec": 0.15923500061035156,
      "ms_per_step": 12.248846200796274,
      "steps": 13,
      "delta_rms_val": 0.06638304889202118,
      "mem_rss_mb": 663.4,
      "mem_peak_rss_mb": 663.4,
      "mem_mps_driver_mb": 1104.2,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 14.972485065460205,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 663 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.78,
      "used_gb": 6.77,
      "percent": 63.9
    },
    "epoch_sec_median": 0.13893485069274902,
    "epoch_sec_first": 0.30769920349121094,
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
  "run_id": "az_stack_mlp_10f_s43",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 10,
  "hic_col": "HiC",
  "seed": 43,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s43/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_mlp_10f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] mlp (ctx 4, hidden 256, layers 1) 10f (HiC) seed 43: best val(chr6) KL 0.03592 at epoch 36 (66/200 epochs, cap_binding=False); test(chr9) KL 0.03740, Sp 0.9313; reload_delta=0.00e+00

