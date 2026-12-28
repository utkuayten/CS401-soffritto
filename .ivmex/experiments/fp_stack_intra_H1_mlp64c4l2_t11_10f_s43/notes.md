# Run fp_stack_intra_H1_mlp64c4l2_t11_10f_s43

- **created_at:** 2026-12-28T22:27:15+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_mlp: mlp64c4l2_t11 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 20240, "params_trainable": 20240, "family": "stack", "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.002813438837287213, "weight_decay": 0.0007644457600399752, "grad_clip": 1.0, "lam": 0.02182888220365576, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 43, "val_only": false}`
- seed: 43
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"mlp","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.002813438837287213 --weight_decay 0.0007644457600399752 --lam 0.02182888220365576 --epochs 300 --patience 60 --seed 43 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_mlp64c4l2_t11_10f_s43 --tags h1 stack final extended matchedpair_mlp --objective 'Stack residual matchedpair_mlp: mlp64c4l2_t11 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 13.64730978012085 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 610 MB; peak mps_driver 167 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.59, "used_gb": 7.93, "percent": 58.8}, "epoch_sec_median": 0.08238506317138672, "steps_per_epoch": 13, "peak_rss_mb": 610.5, "peak_mps_driver_mb": 166.9}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02798 | 0.03700 | 0.3469 | 26.69 | 166.9 | 595.5 |
| 2 | 0.02755 | 0.03653 | 0.08186 | 6.297 | 166.9 | 597.3 |
| 3 | 0.02737 | 0.03688 | 0.09384 | 7.219 | 166.9 | 599 |
| 4 | 0.02726 | 0.03652 | 0.1047 | 8.056 | 166.9 | 599.1 |
| 5 | 0.02720 | 0.03662 | 0.1013 | 7.793 | 166.9 | 599.2 |
| 6 | 0.02712 | 0.03645 | 0.1045 | 8.035 | 166.9 | 599.4 |
| 7 | 0.02705 | 0.03635 | 0.1 | 7.694 | 166.9 | 599.5 |
| 8 | 0.02706 | 0.03667 | 0.1033 | 7.949 | 166.9 | 599.7 |
| 9 | 0.02694 | 0.03687 | 0.1008 | 7.758 | 166.9 | 599.7 |
| 10 | 0.02721 | 0.03636 | 0.07949 | 6.115 | 166.9 | 601.1 |
| 11 | 0.02713 | 0.03637 | 0.08037 | 6.182 | 166.9 | 601.2 |
| 12 | 0.02706 | 0.03639 | 0.08239 | 6.338 | 166.9 | 601.4 |
| 13 | 0.02692 | 0.03647 | 0.07942 | 6.11 | 166.9 | 601.5 |
| 14 | 0.02692 | 0.03640 | 0.08244 | 6.342 | 166.9 | 601.6 |
| 15 | 0.02683 | 0.03629 | 0.08717 | 6.706 | 166.9 | 601.8 |
| 16 | 0.02691 | 0.03640 | 0.09511 | 7.316 | 166.9 | 602 |
| 17 | 0.02695 | 0.03605 | 0.1195 | 9.195 | 166.9 | 603 |
| 18 | 0.02682 | 0.03626 | 0.1096 | 8.429 | 166.9 | 603.2 |
| 19 | 0.02689 | 0.03623 | 0.1018 | 7.829 | 166.9 | 603.3 |
| 20 | 0.02697 | 0.03641 | 0.0978 | 7.523 | 166.9 | 603.4 |
| 21 | 0.02733 | 0.03665 | 0.07984 | 6.142 | 166.9 | 603.6 |
| 22 | 0.02705 | 0.03659 | 0.07491 | 5.763 | 166.9 | 603.7 |
| 23 | 0.02685 | 0.03668 | 0.08369 | 6.437 | 166.9 | 603.8 |
| 24 | 0.02686 | 0.03656 | 0.08417 | 6.474 | 166.9 | 603.8 |
| 25 | 0.02679 | 0.03661 | 0.08572 | 6.594 | 166.9 | 604 |
| 26 | 0.02682 | 0.03650 | 0.09593 | 7.379 | 166.9 | 604.2 |
| 27 | 0.02676 | 0.03696 | 0.09867 | 7.59 | 166.9 | 604.5 |
| 28 | 0.02678 | 0.03635 | 0.1038 | 7.986 | 166.9 | 604.6 |
| 29 | 0.02668 | 0.03639 | 0.1018 | 7.827 | 166.9 | 604.7 |
| 30 | 0.02670 | 0.03624 | 0.09978 | 7.675 | 166.9 | 604.8 |
| 31 | 0.02685 | 0.03650 | 0.09201 | 7.077 | 166.9 | 604.9 |
| 32 | 0.02682 | 0.03637 | 0.07478 | 5.753 | 166.9 | 605.1 |
| 33 | 0.02668 | 0.03657 | 0.07502 | 5.771 | 166.9 | 605.2 |
| 34 | 0.02672 | 0.03686 | 0.07871 | 6.055 | 166.9 | 605.2 |
| 35 | 0.02667 | 0.03648 | 0.08006 | 6.158 | 166.9 | 605.4 |
| 36 | 0.02659 | 0.03637 | 0.08568 | 6.591 | 166.9 | 605.4 |
| 37 | 0.02659 | 0.03626 | 0.09538 | 7.337 | 166.9 | 605.7 |
| 38 | 0.02658 | 0.03611 | 0.07671 | 5.901 | 166.9 | 605.8 |
| 39 | 0.02660 | 0.03618 | 0.07529 | 5.791 | 166.9 | 605.9 |
| 40 | 0.02665 | 0.03655 | 0.08235 | 6.334 | 166.9 | 606.1 |
| 41 | 0.02662 | 0.03646 | 0.08239 | 6.337 | 166.9 | 606.2 |
| 42 | 0.02659 | 0.03609 | 0.0865 | 6.654 | 166.9 | 606.4 |
| 43 | 0.02657 | 0.03646 | 0.08969 | 6.899 | 166.9 | 606.5 |
| 44 | 0.02663 | 0.03678 | 0.09666 | 7.436 | 166.9 | 606.7 |
| 45 | 0.02664 | 0.03653 | 0.0839 | 6.454 | 166.9 | 606.7 |
| 46 | 0.02659 | 0.03637 | 0.07696 | 5.92 | 98.9 | 606.8 |
| 47 | 0.02653 | 0.03670 | 0.08129 | 6.253 | 98.9 | 606.9 |
| 48 | 0.02660 | 0.03649 | 0.07511 | 5.777 | 98.9 | 607.1 |
| 49 | 0.02651 | 0.03632 | 0.07657 | 5.89 | 98.9 | 607.2 |
| 50 | 0.02645 | 0.03647 | 0.08403 | 6.463 | 98.9 | 607.3 |
| 51 | 0.02643 | 0.03666 | 0.09005 | 6.927 | 98.9 | 607.5 |
| 52 | 0.02658 | 0.03642 | 0.09718 | 7.476 | 98.9 | 607.6 |
| 53 | 0.02677 | 0.03669 | 0.07188 | 5.529 | 98.9 | 607.7 |
| 54 | 0.02652 | 0.03653 | 0.07446 | 5.728 | 98.9 | 607.8 |
| 55 | 0.02645 | 0.03635 | 0.07457 | 5.736 | 98.9 | 607.9 |
| 56 | 0.02657 | 0.03611 | 0.08288 | 6.376 | 98.9 | 608 |
| 57 | 0.02651 | 0.03610 | 0.08011 | 6.162 | 98.9 | 608.1 |
| 58 | 0.02652 | 0.03649 | 0.09251 | 7.116 | 98.9 | 608.3 |
| 59 | 0.02653 | 0.03626 | 0.0881 | 6.777 | 98.9 | 608.3 |
| 60 | 0.02647 | 0.03649 | 0.07844 | 6.033 | 98.9 | 608.4 |
| 61 | 0.02640 | 0.03630 | 0.07518 | 5.783 | 98.9 | 608.6 |
| 62 | 0.02638 | 0.03682 | 0.07864 | 6.05 | 98.9 | 608.8 |
| 63 | 0.02652 | 0.03628 | 0.07914 | 6.088 | 98.9 | 608.8 |
| 64 | 0.02642 | 0.03659 | 0.07918 | 6.091 | 98.9 | 609 |
| 65 | 0.02637 | 0.03644 | 0.07972 | 6.132 | 98.9 | 609.1 |
| 66 | 0.02638 | 0.03641 | 0.08182 | 6.294 | 98.9 | 609.2 |
| 67 | 0.02645 | 0.03667 | 0.08258 | 6.353 | 98.9 | 609.4 |
| 68 | 0.02645 | 0.03655 | 0.07915 | 6.088 | 98.9 | 609.5 |
| 69 | 0.02640 | 0.03642 | 0.08113 | 6.24 | 98.9 | 609.6 |
| 70 | 0.02632 | 0.03644 | 0.07846 | 6.035 | 98.9 | 609.7 |
| 71 | 0.02642 | 0.03653 | 0.07904 | 6.08 | 98.9 | 609.8 |
| 72 | 0.02633 | 0.03631 | 0.07892 | 6.071 | 98.9 | 610 |
| 73 | 0.02632 | 0.03623 | 0.08076 | 6.212 | 98.9 | 610.1 |
| 74 | 0.02632 | 0.03626 | 0.07891 | 6.07 | 98.9 | 610.1 |
| 75 | 0.02633 | 0.03623 | 0.07965 | 6.127 | 98.9 | 610.3 |
| 76 | 0.02629 | 0.03641 | 0.08066 | 6.204 | 98.9 | 610.4 |
| 77 | 0.02631 | 0.03647 | 0.07981 | 6.14 | 98.9 | 610.5 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.036051961148001535,
      "best_epoch": 17,
      "val": {
        "KL": 0.03605196116517913,
        "MAE": 0.009552895443582116,
        "MSE": 0.00022675117272040932,
        "RMSE": 0.015058259285867319,
        "SpearmanR": 0.9415885333387521,
        "Wasserstein": 0.4128133971105546,
        "KSstat": 0.2868043087971275,
        "KL_batchmean_rows": 0.036051961148001535
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03808932686049875,
        "MAE": 0.0095650767633664,
        "MSE": 0.00024200449553770715,
        "RMSE": 0.015556493677487454,
        "SpearmanR": 0.9309856082011277,
        "Wasserstein": 0.4245597180896621,
        "KSstat": 0.2799739110707804,
        "KL_batchmean_rows": 0.0380893266890537
      }
    }
  },
  "epochs_run": 77,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_10f_s43",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_10f_s43/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_10f_s43/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_10f_s43/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_10f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[mlp_c4_h64_l2_do0] intra_H1 10f seed 43: raw val 0.03605@ep17 test 0.03809 | run 77/300 ep, stop=early_stop, cap_binding=False, primary=raw

