# Run fp_stack_intra_H1_mlp64c4l2_t11_9f_s44

- **created_at:** 2026-12-28T22:26:54+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_mlp: mlp64c4l2_t11 (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 19664, "params_trainable": 19664, "family": "stack", "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.002813438837287213, "weight_decay": 0.0007644457600399752, "grad_clip": 1.0, "lam": 0.02182888220365576, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 44, "val_only": false}`
- seed: 44
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"mlp","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.002813438837287213 --weight_decay 0.0007644457600399752 --lam 0.02182888220365576 --epochs 300 --patience 60 --seed 44 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_mlp64c4l2_t11_9f_s44 --tags h1 stack final extended matchedpair_mlp --objective 'Stack residual matchedpair_mlp: mlp64c4l2_t11 (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 15.352550268173218 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 584 MB; peak mps_driver 167 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.21, "used_gb": 8.33, "percent": 61.2}, "epoch_sec_median": 0.06566786766052246, "steps_per_epoch": 13, "peak_rss_mb": 584.2, "peak_mps_driver_mb": 167.0}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02798 | 0.03662 | 0.2579 | 19.84 | 167 | 561.8 |
| 2 | 0.02749 | 0.03700 | 0.06913 | 5.318 | 167 | 564.9 |
| 3 | 0.02729 | 0.03650 | 0.06572 | 5.055 | 166.9 | 565.3 |
| 4 | 0.02733 | 0.03686 | 0.06601 | 5.078 | 166.9 | 565.5 |
| 5 | 0.02723 | 0.03663 | 0.06261 | 4.816 | 166.9 | 566.9 |
| 6 | 0.02716 | 0.03667 | 0.06436 | 4.951 | 166.9 | 567.3 |
| 7 | 0.02710 | 0.03663 | 0.0627 | 4.823 | 166.9 | 567.4 |
| 8 | 0.02723 | 0.03653 | 0.06457 | 4.967 | 166.9 | 567.6 |
| 9 | 0.02710 | 0.03675 | 0.06444 | 4.957 | 166.9 | 568.1 |
| 10 | 0.02701 | 0.03660 | 0.07082 | 5.447 | 166.9 | 569.8 |
| 11 | 0.02694 | 0.03676 | 0.06314 | 4.857 | 166.9 | 569.9 |
| 12 | 0.02692 | 0.03644 | 0.06356 | 4.89 | 166.9 | 570 |
| 13 | 0.02701 | 0.03662 | 0.0645 | 4.962 | 166.9 | 570.2 |
| 14 | 0.02686 | 0.03683 | 0.06953 | 5.349 | 166.9 | 570.3 |
| 15 | 0.02688 | 0.03661 | 0.06196 | 4.766 | 166.9 | 570.4 |
| 16 | 0.02701 | 0.03669 | 0.06139 | 4.722 | 166.9 | 570.5 |
| 17 | 0.02705 | 0.03670 | 0.06583 | 5.064 | 166.9 | 570.6 |
| 18 | 0.02695 | 0.03675 | 0.06334 | 4.872 | 166.9 | 570.7 |
| 19 | 0.02683 | 0.03649 | 0.06638 | 5.106 | 166.9 | 570.9 |
| 20 | 0.02696 | 0.03644 | 0.06534 | 5.026 | 166.9 | 571 |
| 21 | 0.02683 | 0.03642 | 0.06511 | 5.009 | 166.9 | 571.6 |
| 22 | 0.02675 | 0.03654 | 0.06605 | 5.081 | 166.9 | 571.7 |
| 23 | 0.02672 | 0.03660 | 0.06434 | 4.949 | 166.9 | 571.8 |
| 24 | 0.02666 | 0.03652 | 0.06195 | 4.766 | 166.9 | 571.9 |
| 25 | 0.02670 | 0.03657 | 0.06357 | 4.89 | 166.9 | 572 |
| 26 | 0.02663 | 0.03661 | 0.06572 | 5.055 | 166.9 | 572.2 |
| 27 | 0.02670 | 0.03717 | 0.06625 | 5.096 | 166.9 | 572.3 |
| 28 | 0.02683 | 0.03675 | 0.07098 | 5.46 | 166.9 | 572.4 |
| 29 | 0.02684 | 0.03666 | 0.06647 | 5.113 | 166.9 | 572.5 |
| 30 | 0.02668 | 0.03659 | 0.06486 | 4.989 | 166.9 | 572.6 |
| 31 | 0.02657 | 0.03697 | 0.06701 | 5.154 | 166.9 | 572.7 |
| 32 | 0.02669 | 0.03665 | 0.06629 | 5.099 | 166.9 | 573 |
| 33 | 0.02661 | 0.03663 | 0.06966 | 5.358 | 166.9 | 573.2 |
| 34 | 0.02654 | 0.03663 | 0.07146 | 5.497 | 166.9 | 573.3 |
| 35 | 0.02669 | 0.03623 | 0.06622 | 5.094 | 166.9 | 573.4 |
| 36 | 0.02653 | 0.03622 | 0.06713 | 5.164 | 166.9 | 573.6 |
| 37 | 0.02656 | 0.03650 | 0.06585 | 5.065 | 166.9 | 573.7 |
| 38 | 0.02649 | 0.03677 | 0.06567 | 5.051 | 166.9 | 573.8 |
| 39 | 0.02663 | 0.03684 | 0.06543 | 5.033 | 166.9 | 574 |
| 40 | 0.02678 | 0.03664 | 0.06595 | 5.073 | 166.9 | 574.1 |
| 41 | 0.02652 | 0.03670 | 0.06134 | 4.719 | 166.9 | 574.1 |
| 42 | 0.02648 | 0.03676 | 0.06372 | 4.902 | 166.9 | 574.2 |
| 43 | 0.02652 | 0.03660 | 0.06512 | 5.01 | 166.9 | 574.4 |
| 44 | 0.02643 | 0.03666 | 0.06388 | 4.914 | 166.9 | 574.5 |
| 45 | 0.02651 | 0.03641 | 0.06375 | 4.904 | 166.9 | 574.6 |
| 46 | 0.02663 | 0.03646 | 0.06796 | 5.228 | 166.9 | 574.7 |
| 47 | 0.02647 | 0.03668 | 0.07563 | 5.818 | 166.9 | 574.9 |
| 48 | 0.02653 | 0.03627 | 0.08032 | 6.178 | 166.9 | 575.1 |
| 49 | 0.02654 | 0.03626 | 0.07338 | 5.644 | 166.9 | 576.5 |
| 50 | 0.02643 | 0.03654 | 0.08022 | 6.171 | 166.9 | 576.6 |
| 51 | 0.02638 | 0.03654 | 0.08525 | 6.558 | 166.9 | 576.7 |
| 52 | 0.02644 | 0.03656 | 0.06631 | 5.101 | 166.9 | 576.9 |
| 53 | 0.02664 | 0.03650 | 0.06584 | 5.065 | 166.9 | 577 |
| 54 | 0.02648 | 0.03663 | 0.06605 | 5.081 | 166.9 | 577.1 |
| 55 | 0.02639 | 0.03641 | 0.06479 | 4.984 | 166.9 | 577.2 |
| 56 | 0.02653 | 0.03670 | 0.07544 | 5.803 | 166.9 | 577.3 |
| 57 | 0.02648 | 0.03665 | 0.06156 | 4.735 | 166.9 | 577.5 |
| 58 | 0.02650 | 0.03680 | 0.06318 | 4.86 | 166.9 | 577.6 |
| 59 | 0.02644 | 0.03639 | 0.06606 | 5.081 | 166.9 | 577.7 |
| 60 | 0.02644 | 0.03664 | 0.06567 | 5.052 | 166.9 | 577.8 |
| 61 | 0.02638 | 0.03676 | 0.067 | 5.154 | 166.9 | 577.9 |
| 62 | 0.02644 | 0.03690 | 0.06539 | 5.03 | 166.9 | 578 |
| 63 | 0.02658 | 0.03674 | 0.06595 | 5.073 | 166.9 | 578.2 |
| 64 | 0.02643 | 0.03676 | 0.0662 | 5.092 | 98.9 | 578.2 |
| 65 | 0.02627 | 0.03712 | 0.06374 | 4.903 | 98.9 | 578.4 |
| 66 | 0.02629 | 0.03657 | 0.06172 | 4.748 | 98.9 | 578.5 |
| 67 | 0.02636 | 0.03653 | 0.1015 | 7.81 | 98.9 | 580.9 |
| 68 | 0.02626 | 0.03664 | 0.07345 | 5.65 | 98.9 | 581 |
| 69 | 0.02630 | 0.03643 | 0.06557 | 5.044 | 98.9 | 581.2 |
| 70 | 0.02634 | 0.03659 | 0.06574 | 5.057 | 98.9 | 581.2 |
| 71 | 0.02632 | 0.03653 | 0.065 | 5 | 98.9 | 581.4 |
| 72 | 0.02624 | 0.03679 | 0.06582 | 5.063 | 98.9 | 581.5 |
| 73 | 0.02625 | 0.03687 | 0.06478 | 4.983 | 98.9 | 581.6 |
| 74 | 0.02622 | 0.03683 | 0.06263 | 4.818 | 98.9 | 581.7 |
| 75 | 0.02626 | 0.03649 | 0.06579 | 5.061 | 98.9 | 581.9 |
| 76 | 0.02628 | 0.03685 | 0.07154 | 5.503 | 98.9 | 581.9 |
| 77 | 0.02629 | 0.03677 | 0.06467 | 4.975 | 98.9 | 582.1 |
| 78 | 0.02626 | 0.03656 | 0.06563 | 5.049 | 98.9 | 582.2 |
| 79 | 0.02624 | 0.03658 | 0.06593 | 5.071 | 98.9 | 582.3 |
| 80 | 0.02617 | 0.03678 | 0.06416 | 4.935 | 98.9 | 582.4 |
| 81 | 0.02620 | 0.03706 | 0.0648 | 4.985 | 98.9 | 582.5 |
| 82 | 0.02628 | 0.03654 | 0.0664 | 5.108 | 98.9 | 582.6 |
| 83 | 0.02618 | 0.03651 | 0.06231 | 4.793 | 98.9 | 582.8 |
| 84 | 0.02626 | 0.03699 | 0.06632 | 5.102 | 98.9 | 582.9 |
| 85 | 0.02607 | 0.03676 | 0.06401 | 4.924 | 98.9 | 583 |
| 86 | 0.02629 | 0.03637 | 0.06559 | 5.046 | 98.9 | 583.2 |
| 87 | 0.02620 | 0.03674 | 0.06428 | 4.945 | 98.9 | 583.3 |
| 88 | 0.02619 | 0.03671 | 0.06543 | 5.033 | 98.9 | 583.4 |
| 89 | 0.02612 | 0.03673 | 0.06541 | 5.031 | 98.9 | 583.5 |
| 90 | 0.02609 | 0.03681 | 0.06774 | 5.211 | 98.9 | 583.6 |
| 91 | 0.02607 | 0.03685 | 0.06113 | 4.702 | 98.9 | 583.8 |
| 92 | 0.02602 | 0.03652 | 0.06405 | 4.927 | 98.9 | 583.9 |
| 93 | 0.02605 | 0.03641 | 0.06485 | 4.989 | 98.9 | 584 |
| 94 | 0.02622 | 0.03687 | 0.06519 | 5.015 | 98.9 | 584.1 |
| 95 | 0.02614 | 0.03658 | 0.07059 | 5.43 | 98.9 | 584.2 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03622743434121388,
      "best_epoch": 35,
      "val": {
        "KL": 0.03622743435877765,
        "MAE": 0.009570583127698451,
        "MSE": 0.00022779692454290634,
        "RMSE": 0.015092942872180572,
        "SpearmanR": 0.9410638962320564,
        "Wasserstein": 0.41470302246455143,
        "KSstat": 0.287327947336924,
        "KL_batchmean_rows": 0.03622743434121388
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03782850577028524,
        "MAE": 0.009512491266839033,
        "MSE": 0.00023925674504766725,
        "RMSE": 0.015467926333147157,
        "SpearmanR": 0.9310762100675024,
        "Wasserstein": 0.42440047832243416,
        "KSstat": 0.2799739110707804,
        "KL_batchmean_rows": 0.03782850559892101
      }
    }
  },
  "epochs_run": 95,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s44",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s44/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s44/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s44/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[mlp_c4_h64_l2_do0] intra_H1 9f seed 44: raw val 0.03623@ep35 test 0.03783 | run 95/300 ep, stop=early_stop, cap_binding=False, primary=raw

