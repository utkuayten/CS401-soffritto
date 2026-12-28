# Run fp_stack_intra_H1_conv256c4l2_t41_9f_s43

- **created_at:** 2026-12-28T22:17:46+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: conv256c4l2_t41 (9f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 364304, "params_trainable": 364304, "family": "stack", "model_config": {"model_type": "conv", "context": 4, "hidden": 256, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "conv", "context": 4, "hidden": 256, "layers": 2, "dropout": 0.0}, "lr": 0.0004233316258579012, "weight_decay": 0.00029279116853707675, "grad_clip": 1.0, "lam": 0.005683758143625921, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 43, "val_only": false}`
- seed: 43
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"conv","context":4,"hidden":256,"layers":2,"dropout":0.0}' --lr 0.0004233316258579012 --weight_decay 0.00029279116853707675 --lam 0.005683758143625921 --epochs 300 --patience 60 --seed 43 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_conv256c4l2_t41_9f_s43 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: conv256c4l2_t41 (9f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 19.205413103103638 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 592 MB; peak mps_driver 170 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.09, "used_gb": 6.11, "percent": 49.4}, "epoch_sec_median": 0.15869379043579102, "steps_per_epoch": 13, "peak_rss_mb": 591.9, "peak_mps_driver_mb": 170.0}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02780 | 0.03684 | 0.3582 | 27.55 | 170 | 571.1 |
| 2 | 0.02732 | 0.03656 | 0.1604 | 12.34 | 170 | 575 |
| 3 | 0.02710 | 0.03671 | 0.1547 | 11.9 | 170 | 575.9 |
| 4 | 0.02689 | 0.03682 | 0.1505 | 11.58 | 170 | 576.2 |
| 5 | 0.02676 | 0.03659 | 0.1851 | 14.24 | 170 | 576.4 |
| 6 | 0.02668 | 0.03687 | 0.1746 | 13.43 | 170 | 576.5 |
| 7 | 0.02659 | 0.03638 | 0.1776 | 13.66 | 170 | 577.5 |
| 8 | 0.02657 | 0.03688 | 0.158 | 12.15 | 170 | 578.1 |
| 9 | 0.02657 | 0.03650 | 0.155 | 11.92 | 170 | 578.3 |
| 10 | 0.02650 | 0.03681 | 0.1585 | 12.19 | 170 | 578.5 |
| 11 | 0.02649 | 0.03677 | 0.1695 | 13.04 | 170 | 579.4 |
| 12 | 0.02645 | 0.03654 | 0.1692 | 13.01 | 170 | 579.6 |
| 13 | 0.02627 | 0.03636 | 0.1634 | 12.57 | 170 | 581.4 |
| 14 | 0.02624 | 0.03649 | 0.161 | 12.38 | 170 | 581.6 |
| 15 | 0.02619 | 0.03647 | 0.1545 | 11.88 | 170 | 581.7 |
| 16 | 0.02624 | 0.03635 | 0.1585 | 12.19 | 170 | 581.9 |
| 17 | 0.02608 | 0.03601 | 0.1543 | 11.87 | 170 | 583.2 |
| 18 | 0.02600 | 0.03612 | 0.1581 | 12.16 | 170 | 584.2 |
| 19 | 0.02606 | 0.03623 | 0.1731 | 13.32 | 170 | 584.4 |
| 20 | 0.02625 | 0.03640 | 0.1505 | 11.58 | 170 | 584.5 |
| 21 | 0.02609 | 0.03642 | 0.1542 | 11.86 | 170 | 584.6 |
| 22 | 0.02596 | 0.03681 | 0.1626 | 12.51 | 170 | 584.7 |
| 23 | 0.02584 | 0.03660 | 0.1587 | 12.21 | 170 | 584.9 |
| 24 | 0.02583 | 0.03636 | 0.1553 | 11.94 | 170 | 585.1 |
| 25 | 0.02567 | 0.03686 | 0.171 | 13.16 | 170 | 585.2 |
| 26 | 0.02574 | 0.03631 | 0.1506 | 11.59 | 170 | 585.3 |
| 27 | 0.02562 | 0.03665 | 0.1551 | 11.93 | 110 | 585.5 |
| 28 | 0.02561 | 0.03617 | 0.1729 | 13.3 | 110 | 585.6 |
| 29 | 0.02552 | 0.03639 | 0.1541 | 11.85 | 110 | 585.8 |
| 30 | 0.02546 | 0.03628 | 0.1565 | 12.04 | 110 | 585.8 |
| 31 | 0.02548 | 0.03624 | 0.1552 | 11.94 | 110 | 586 |
| 32 | 0.02546 | 0.03627 | 0.1548 | 11.91 | 110 | 586.1 |
| 33 | 0.02535 | 0.03644 | 0.1598 | 12.29 | 110 | 586.2 |
| 34 | 0.02548 | 0.03678 | 0.159 | 12.23 | 110 | 586.3 |
| 35 | 0.02523 | 0.03627 | 0.1621 | 12.47 | 110 | 586.5 |
| 36 | 0.02522 | 0.03623 | 0.1684 | 12.95 | 110 | 586.6 |
| 37 | 0.02533 | 0.03625 | 0.1532 | 11.78 | 110 | 586.8 |
| 38 | 0.02514 | 0.03616 | 0.161 | 12.39 | 110 | 586.9 |
| 39 | 0.02514 | 0.03621 | 0.1594 | 12.26 | 110 | 587 |
| 40 | 0.02506 | 0.03647 | 0.1611 | 12.39 | 110 | 587.2 |
| 41 | 0.02517 | 0.03648 | 0.1676 | 12.89 | 110 | 587.3 |
| 42 | 0.02496 | 0.03626 | 0.171 | 13.15 | 110 | 587.4 |
| 43 | 0.02495 | 0.03667 | 0.1492 | 11.47 | 110 | 587.6 |
| 44 | 0.02491 | 0.03663 | 0.1569 | 12.07 | 110 | 587.8 |
| 45 | 0.02493 | 0.03640 | 0.1586 | 12.2 | 110 | 587.9 |
| 46 | 0.02485 | 0.03642 | 0.1564 | 12.03 | 110 | 588 |
| 47 | 0.02480 | 0.03652 | 0.1597 | 12.29 | 110 | 588.1 |
| 48 | 0.02480 | 0.03613 | 0.1682 | 12.94 | 110 | 588.3 |
| 49 | 0.02457 | 0.03622 | 0.1561 | 12.01 | 110 | 588.4 |
| 50 | 0.02449 | 0.03674 | 0.1617 | 12.44 | 110 | 588.5 |
| 51 | 0.02443 | 0.03658 | 0.1535 | 11.81 | 110 | 588.6 |
| 52 | 0.02473 | 0.03669 | 0.1714 | 13.19 | 110 | 588.7 |
| 53 | 0.02448 | 0.03657 | 0.1687 | 12.98 | 110 | 588.8 |
| 54 | 0.02417 | 0.03670 | 0.1549 | 11.91 | 110 | 589 |
| 55 | 0.02418 | 0.03622 | 0.1539 | 11.84 | 110 | 589.2 |
| 56 | 0.02421 | 0.03638 | 0.1581 | 12.16 | 110 | 589.3 |
| 57 | 0.02406 | 0.03665 | 0.1624 | 12.49 | 110 | 589.5 |
| 58 | 0.02406 | 0.03664 | 0.1601 | 12.31 | 110 | 589.5 |
| 59 | 0.02387 | 0.03640 | 0.1555 | 11.96 | 110 | 589.7 |
| 60 | 0.02391 | 0.03694 | 0.1507 | 11.59 | 110 | 589.8 |
| 61 | 0.02381 | 0.03654 | 0.1656 | 12.74 | 110 | 590 |
| 62 | 0.02371 | 0.03685 | 0.1559 | 11.99 | 110 | 590.1 |
| 63 | 0.02372 | 0.03663 | 0.1569 | 12.07 | 110 | 590.2 |
| 64 | 0.02368 | 0.03617 | 0.1607 | 12.36 | 110 | 590.3 |
| 65 | 0.02366 | 0.03637 | 0.1612 | 12.4 | 110 | 590.5 |
| 66 | 0.02353 | 0.03630 | 0.1551 | 11.93 | 110 | 590.6 |
| 67 | 0.02338 | 0.03673 | 0.1709 | 13.15 | 110 | 590.8 |
| 68 | 0.02334 | 0.03672 | 0.1571 | 12.08 | 110 | 590.9 |
| 69 | 0.02322 | 0.03669 | 0.1602 | 12.32 | 110 | 591 |
| 70 | 0.02316 | 0.03645 | 0.1655 | 12.73 | 110 | 591.1 |
| 71 | 0.02300 | 0.03679 | 0.1673 | 12.87 | 110 | 591.2 |
| 72 | 0.02292 | 0.03671 | 0.1529 | 11.76 | 110 | 591.4 |
| 73 | 0.02278 | 0.03625 | 0.1566 | 12.05 | 110 | 591.5 |
| 74 | 0.02279 | 0.03671 | 0.1668 | 12.83 | 110 | 591.5 |
| 75 | 0.02276 | 0.03663 | 0.1574 | 12.11 | 110 | 591.7 |
| 76 | 0.02256 | 0.03661 | 0.1777 | 13.67 | 110 | 591.8 |
| 77 | 0.02264 | 0.03696 | 0.1543 | 11.87 | 110 | 591.9 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03601343454278444,
      "best_epoch": 17,
      "val": {
        "KL": 0.03601343456023433,
        "MAE": 0.00956866466023128,
        "MSE": 0.00022774260665592923,
        "RMSE": 0.015091143318381454,
        "SpearmanR": 0.9416212611971028,
        "Wasserstein": 0.4141501932183013,
        "KSstat": 0.2869352184320766,
        "KL_batchmean_rows": 0.03601343454278444
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03744939360370328,
        "MAE": 0.009467795261795834,
        "MSE": 0.0002368422572950818,
        "RMSE": 0.015389680220689506,
        "SpearmanR": 0.9313609864223489,
        "Wasserstein": 0.42196599751907443,
        "KSstat": 0.2797186932849365,
        "KL_batchmean_rows": 0.03744939343201511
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s43",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s43/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s43/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s43/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[conv_c4_h256_l2_do0] intra_H1 9f seed 43: raw val 0.03601@ep17 test 0.03745 | run 77/300 ep, stop=early_stop, cap_binding=False, primary=raw

