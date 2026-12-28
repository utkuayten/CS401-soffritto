# Run fp_stack_intra_H1_conv256c4l2_t41_9f_s42

- **created_at:** 2026-12-28T22:17:25+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: conv256c4l2_t41 (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 364304, "params_trainable": 364304, "family": "stack", "model_config": {"model_type": "conv", "context": 4, "hidden": 256, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "conv", "context": 4, "hidden": 256, "layers": 2, "dropout": 0.0}, "lr": 0.0004233316258579012, "weight_decay": 0.00029279116853707675, "grad_clip": 1.0, "lam": 0.005683758143625921, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 42, "val_only": false}`
- seed: 42
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"conv","context":4,"hidden":256,"layers":2,"dropout":0.0}' --lr 0.0004233316258579012 --weight_decay 0.00029279116853707675 --lam 0.005683758143625921 --epochs 300 --patience 60 --seed 42 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_conv256c4l2_t41_9f_s42 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: conv256c4l2_t41 (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 20.79685401916504 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 586 MB; peak mps_driver 170 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.04, "used_gb": 6.16, "percent": 49.7}, "epoch_sec_median": 0.15906906127929688, "steps_per_epoch": 13, "peak_rss_mb": 586.0, "peak_mps_driver_mb": 170.0}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02766 | 0.03724 | 0.4269 | 32.84 | 170 | 567.8 |
| 2 | 0.02730 | 0.03648 | 0.1539 | 11.84 | 170 | 571.9 |
| 3 | 0.02704 | 0.03659 | 0.1585 | 12.19 | 170 | 572 |
| 4 | 0.02697 | 0.03692 | 0.1752 | 13.48 | 170 | 572.7 |
| 5 | 0.02683 | 0.03656 | 0.1734 | 13.34 | 170 | 572.8 |
| 6 | 0.02672 | 0.03677 | 0.1818 | 13.99 | 170 | 572.9 |
| 7 | 0.02656 | 0.03708 | 0.1657 | 12.75 | 170 | 573.1 |
| 8 | 0.02671 | 0.03696 | 0.1726 | 13.28 | 170 | 573.3 |
| 9 | 0.02654 | 0.03678 | 0.1701 | 13.08 | 170 | 574 |
| 10 | 0.02647 | 0.03727 | 0.156 | 12 | 170 | 574.1 |
| 11 | 0.02652 | 0.03638 | 0.1737 | 13.36 | 170 | 575.5 |
| 12 | 0.02629 | 0.03649 | 0.1549 | 11.91 | 170 | 575.6 |
| 13 | 0.02640 | 0.03660 | 0.1541 | 11.86 | 170 | 575.8 |
| 14 | 0.02619 | 0.03643 | 0.1686 | 12.97 | 170 | 576 |
| 15 | 0.02616 | 0.03627 | 0.1593 | 12.25 | 170 | 576.1 |
| 16 | 0.02609 | 0.03621 | 0.1709 | 13.14 | 170 | 576.2 |
| 17 | 0.02617 | 0.03610 | 0.1591 | 12.24 | 170 | 576.4 |
| 18 | 0.02599 | 0.03611 | 0.1516 | 11.66 | 170 | 576.4 |
| 19 | 0.02595 | 0.03649 | 0.1683 | 12.95 | 170 | 576.6 |
| 20 | 0.02597 | 0.03652 | 0.1585 | 12.19 | 170 | 576.8 |
| 21 | 0.02597 | 0.03679 | 0.1669 | 12.84 | 170 | 576.9 |
| 22 | 0.02587 | 0.03624 | 0.1735 | 13.34 | 170 | 577.1 |
| 23 | 0.02579 | 0.03650 | 0.155 | 11.93 | 170 | 577.2 |
| 24 | 0.02582 | 0.03613 | 0.1533 | 11.79 | 170 | 577.3 |
| 25 | 0.02567 | 0.03659 | 0.1669 | 12.83 | 170 | 577.5 |
| 26 | 0.02560 | 0.03631 | 0.16 | 12.3 | 110 | 577.6 |
| 27 | 0.02561 | 0.03581 | 0.1624 | 12.49 | 110 | 577.8 |
| 28 | 0.02552 | 0.03603 | 0.1535 | 11.81 | 110 | 577.9 |
| 29 | 0.02558 | 0.03642 | 0.1529 | 11.76 | 110 | 578 |
| 30 | 0.02546 | 0.03637 | 0.1636 | 12.58 | 110 | 578.2 |
| 31 | 0.02549 | 0.03607 | 0.1519 | 11.69 | 110 | 578.4 |
| 32 | 0.02539 | 0.03613 | 0.1551 | 11.93 | 110 | 578.4 |
| 33 | 0.02528 | 0.03601 | 0.1562 | 12.02 | 110 | 578.6 |
| 34 | 0.02520 | 0.03666 | 0.1765 | 13.58 | 110 | 578.7 |
| 35 | 0.02516 | 0.03647 | 0.154 | 11.85 | 110 | 578.8 |
| 36 | 0.02527 | 0.03682 | 0.1566 | 12.04 | 110 | 579.4 |
| 37 | 0.02507 | 0.03627 | 0.1603 | 12.33 | 110 | 579.5 |
| 38 | 0.02530 | 0.03696 | 0.1661 | 12.78 | 110 | 579.7 |
| 39 | 0.02526 | 0.03603 | 0.1588 | 12.21 | 110 | 579.8 |
| 40 | 0.02504 | 0.03610 | 0.1638 | 12.6 | 110 | 579.9 |
| 41 | 0.02496 | 0.03623 | 0.1504 | 11.57 | 110 | 580.1 |
| 42 | 0.02510 | 0.03606 | 0.1584 | 12.18 | 110 | 580.2 |
| 43 | 0.02499 | 0.03658 | 0.1693 | 13.03 | 110 | 580.3 |
| 44 | 0.02479 | 0.03682 | 0.1592 | 12.24 | 110 | 580.4 |
| 45 | 0.02488 | 0.03649 | 0.1613 | 12.41 | 110 | 580.5 |
| 46 | 0.02477 | 0.03620 | 0.1654 | 12.73 | 110 | 580.7 |
| 47 | 0.02475 | 0.03606 | 0.1531 | 11.78 | 110 | 580.9 |
| 48 | 0.02451 | 0.03638 | 0.1609 | 12.38 | 110 | 581 |
| 49 | 0.02443 | 0.03628 | 0.1573 | 12.1 | 110 | 581.1 |
| 50 | 0.02458 | 0.03662 | 0.1683 | 12.95 | 110 | 581.2 |
| 51 | 0.02450 | 0.03629 | 0.1615 | 12.43 | 110 | 581.3 |
| 52 | 0.02448 | 0.03626 | 0.1505 | 11.58 | 110 | 581.5 |
| 53 | 0.02426 | 0.03608 | 0.155 | 11.93 | 110 | 581.6 |
| 54 | 0.02421 | 0.03612 | 0.1612 | 12.4 | 110 | 581.8 |
| 55 | 0.02419 | 0.03630 | 0.1544 | 11.88 | 110 | 581.9 |
| 56 | 0.02404 | 0.03670 | 0.1573 | 12.1 | 110 | 582 |
| 57 | 0.02411 | 0.03636 | 0.158 | 12.15 | 110 | 582.1 |
| 58 | 0.02390 | 0.03631 | 0.1535 | 11.81 | 110 | 582.2 |
| 59 | 0.02381 | 0.03678 | 0.1592 | 12.25 | 110 | 582.3 |
| 60 | 0.02381 | 0.03631 | 0.1557 | 11.98 | 110 | 582.4 |
| 61 | 0.02373 | 0.03620 | 0.1664 | 12.8 | 110 | 582.6 |
| 62 | 0.02368 | 0.03671 | 0.1671 | 12.86 | 110 | 582.7 |
| 63 | 0.02373 | 0.03613 | 0.155 | 11.93 | 110 | 582.8 |
| 64 | 0.02364 | 0.03636 | 0.1563 | 12.03 | 110 | 582.9 |
| 65 | 0.02369 | 0.03623 | 0.1595 | 12.27 | 110 | 583 |
| 66 | 0.02355 | 0.03638 | 0.1566 | 12.04 | 110 | 583.1 |
| 67 | 0.02341 | 0.03635 | 0.1667 | 12.82 | 110 | 583.2 |
| 68 | 0.02338 | 0.03687 | 0.1589 | 12.22 | 110 | 583.4 |
| 69 | 0.02327 | 0.03637 | 0.1573 | 12.1 | 110 | 583.6 |
| 70 | 0.02314 | 0.03595 | 0.153 | 11.77 | 110 | 583.8 |
| 71 | 0.02315 | 0.03637 | 0.1633 | 12.56 | 110 | 583.9 |
| 72 | 0.02299 | 0.03676 | 0.1675 | 12.89 | 110 | 584.1 |
| 73 | 0.02304 | 0.03696 | 0.1669 | 12.84 | 110 | 584.2 |
| 74 | 0.02290 | 0.03639 | 0.1603 | 12.33 | 110 | 584.3 |
| 75 | 0.02271 | 0.03653 | 0.1539 | 11.84 | 110 | 584.4 |
| 76 | 0.02262 | 0.03694 | 0.1546 | 11.89 | 110 | 584.6 |
| 77 | 0.02272 | 0.03670 | 0.1593 | 12.25 | 110 | 584.7 |
| 78 | 0.02247 | 0.03618 | 0.1573 | 12.1 | 110 | 584.8 |
| 79 | 0.02259 | 0.03753 | 0.166 | 12.77 | 110 | 584.9 |
| 80 | 0.02258 | 0.03609 | 0.1558 | 11.99 | 110 | 585.1 |
| 81 | 0.02239 | 0.03703 | 0.1538 | 11.83 | 110 | 585.2 |
| 82 | 0.02240 | 0.03663 | 0.1577 | 12.13 | 110 | 585.3 |
| 83 | 0.02243 | 0.03685 | 0.1579 | 12.15 | 110 | 585.5 |
| 84 | 0.02211 | 0.03672 | 0.1719 | 13.22 | 110 | 585.6 |
| 85 | 0.02198 | 0.03698 | 0.1611 | 12.39 | 110 | 585.7 |
| 86 | 0.02189 | 0.03685 | 0.1539 | 11.84 | 110 | 585.9 |
| 87 | 0.02188 | 0.03670 | 0.1563 | 12.02 | 110 | 586 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03580574097442375,
      "best_epoch": 27,
      "val": {
        "KL": 0.03580574099168542,
        "MAE": 0.009495302431767529,
        "MSE": 0.00022607863147962591,
        "RMSE": 0.015035911395044396,
        "SpearmanR": 0.9416575110341147,
        "Wasserstein": 0.4121766888165339,
        "KSstat": 0.28710353081986834,
        "KL_batchmean_rows": 0.03580574097442375
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.037265550959470754,
        "MAE": 0.009436675622058131,
        "MSE": 0.00023520118843246802,
        "RMSE": 0.015336270356004683,
        "SpearmanR": 0.9309924444836728,
        "Wasserstein": 0.42225498093622355,
        "KSstat": 0.2793500453720508,
        "KL_batchmean_rows": 0.03726555078848024
      }
    }
  },
  "epochs_run": 87,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s42",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s42/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s42/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s42/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv256c4l2_t41_9f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[conv_c4_h256_l2_do0] intra_H1 9f seed 42: raw val 0.03581@ep27 test 0.03727 | run 87/300 ep, stop=early_stop, cap_binding=False, primary=raw

