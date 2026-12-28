# Run fp_stack_intra_H1_bil64c4l2_t34_10f_s42

- **created_at:** 2026-12-28T22:25:50+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 148496, "params_trainable": 148496, "family": "stack", "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "grad_clip": 1.0, "lam": 0.008769668637784785, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 42, "val_only": false}`
- seed: 42
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.0004129306646244419 --weight_decay 0.0015885793163931549 --lam 0.008769668637784785 --epochs 300 --patience 60 --seed 42 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil64c4l2_t34_10f_s42 --tags h1 stack final extended matchedpair_bilstm --objective 'Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 59.96735095977783 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 643 MB; peak mps_driver 194 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.95, "used_gb": 7.3, "percent": 56.6}, "epoch_sec_median": 0.48524904251098633, "steps_per_epoch": 13, "peak_rss_mb": 643.0, "peak_mps_driver_mb": 194.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02791 | 0.03684 | 0.9449 | 72.68 | 194.5 | 612.6 |
| 2 | 0.02756 | 0.03673 | 0.7889 | 60.69 | 194.5 | 617.2 |
| 3 | 0.02740 | 0.03676 | 0.7689 | 59.14 | 194.5 | 619.8 |
| 4 | 0.02721 | 0.03684 | 0.6544 | 50.34 | 194.5 | 621.3 |
| 5 | 0.02706 | 0.03686 | 0.4875 | 37.5 | 194.5 | 622.9 |
| 6 | 0.02690 | 0.03671 | 0.4488 | 34.53 | 170.5 | 623.2 |
| 7 | 0.02679 | 0.03755 | 0.4696 | 36.12 | 170.5 | 623.3 |
| 8 | 0.02688 | 0.03657 | 0.5177 | 39.82 | 170.5 | 623.5 |
| 9 | 0.02675 | 0.03692 | 0.4471 | 34.39 | 170.5 | 623.7 |
| 10 | 0.02668 | 0.03696 | 0.4834 | 37.18 | 170.5 | 624.3 |
| 11 | 0.02660 | 0.03662 | 0.4957 | 38.13 | 170.5 | 624.4 |
| 12 | 0.02650 | 0.03670 | 0.4896 | 37.67 | 170.5 | 624.6 |
| 13 | 0.02657 | 0.03650 | 0.4935 | 37.96 | 170.5 | 624.8 |
| 14 | 0.02636 | 0.03641 | 0.4934 | 37.95 | 170.5 | 625 |
| 15 | 0.02632 | 0.03646 | 0.6261 | 48.16 | 170.5 | 627.1 |
| 16 | 0.02629 | 0.03639 | 0.4988 | 38.37 | 170.5 | 627.3 |
| 17 | 0.02635 | 0.03651 | 0.4656 | 35.82 | 170.5 | 627.7 |
| 18 | 0.02623 | 0.03633 | 0.452 | 34.77 | 170.5 | 627.9 |
| 19 | 0.02605 | 0.03616 | 0.4938 | 37.99 | 170.5 | 628.1 |
| 20 | 0.02612 | 0.03635 | 0.4737 | 36.44 | 170.5 | 628.3 |
| 21 | 0.02615 | 0.03648 | 0.4771 | 36.7 | 170.5 | 628.5 |
| 22 | 0.02602 | 0.03600 | 0.4787 | 36.83 | 170.5 | 628.7 |
| 23 | 0.02586 | 0.03631 | 0.4984 | 38.34 | 170.5 | 628.8 |
| 24 | 0.02587 | 0.03636 | 0.4807 | 36.98 | 170.5 | 629 |
| 25 | 0.02571 | 0.03688 | 0.4808 | 36.99 | 170.5 | 629.3 |
| 26 | 0.02561 | 0.03633 | 0.4751 | 36.55 | 170.5 | 629.4 |
| 27 | 0.02563 | 0.03581 | 0.481 | 37 | 170.5 | 629.6 |
| 28 | 0.02571 | 0.03620 | 0.476 | 36.61 | 170.5 | 629.9 |
| 29 | 0.02554 | 0.03650 | 0.4889 | 37.61 | 170.5 | 630 |
| 30 | 0.02548 | 0.03621 | 0.4859 | 37.37 | 170.5 | 630.1 |
| 31 | 0.02545 | 0.03611 | 0.4824 | 37.11 | 170.5 | 630.3 |
| 32 | 0.02547 | 0.03585 | 0.4913 | 37.79 | 170.5 | 631.8 |
| 33 | 0.02532 | 0.03604 | 0.5087 | 39.13 | 170.5 | 632 |
| 34 | 0.02533 | 0.03635 | 0.5046 | 38.82 | 170.5 | 632.1 |
| 35 | 0.02511 | 0.03640 | 0.4833 | 37.17 | 170.5 | 632.3 |
| 36 | 0.02508 | 0.03641 | 0.4797 | 36.9 | 170.5 | 632.5 |
| 37 | 0.02484 | 0.03596 | 0.4842 | 37.24 | 170.5 | 632.7 |
| 38 | 0.02488 | 0.03751 | 0.5115 | 39.34 | 170.5 | 632.9 |
| 39 | 0.02500 | 0.03650 | 0.4874 | 37.49 | 170.5 | 633 |
| 40 | 0.02483 | 0.03672 | 0.4863 | 37.41 | 170.5 | 633.3 |
| 41 | 0.02464 | 0.03598 | 0.4796 | 36.89 | 170.5 | 633.4 |
| 42 | 0.02500 | 0.03628 | 0.4852 | 37.33 | 170.5 | 633.6 |
| 43 | 0.02501 | 0.03667 | 0.4817 | 37.05 | 170.5 | 633.8 |
| 44 | 0.02442 | 0.03719 | 0.4806 | 36.97 | 170.5 | 634 |
| 45 | 0.02445 | 0.03671 | 0.541 | 41.62 | 170.5 | 634.1 |
| 46 | 0.02412 | 0.03701 | 0.4897 | 37.67 | 170.5 | 634.7 |
| 47 | 0.02399 | 0.03609 | 0.483 | 37.15 | 170.5 | 634.9 |
| 48 | 0.02414 | 0.03744 | 0.486 | 37.39 | 170.5 | 635.6 |
| 49 | 0.02405 | 0.03675 | 0.4821 | 37.08 | 170.5 | 635.7 |
| 50 | 0.02401 | 0.03771 | 0.4802 | 36.94 | 170.5 | 635.9 |
| 51 | 0.02375 | 0.03696 | 0.4849 | 37.3 | 170.5 | 636 |
| 52 | 0.02357 | 0.03695 | 0.4906 | 37.73 | 170.5 | 636.2 |
| 53 | 0.02348 | 0.03706 | 0.4898 | 37.67 | 170.5 | 636.3 |
| 54 | 0.02318 | 0.03666 | 0.4899 | 37.69 | 170.5 | 636.5 |
| 55 | 0.02290 | 0.03755 | 0.483 | 37.16 | 170.5 | 636.7 |
| 56 | 0.02299 | 0.03694 | 0.4799 | 36.92 | 170.5 | 636.9 |
| 57 | 0.02282 | 0.03737 | 0.4845 | 37.27 | 170.5 | 637.1 |
| 58 | 0.02298 | 0.03750 | 0.4812 | 37.02 | 170.5 | 637.3 |
| 59 | 0.02299 | 0.03768 | 0.4941 | 38.01 | 170.5 | 637.4 |
| 60 | 0.02258 | 0.03685 | 0.5067 | 38.98 | 170.5 | 637.5 |
| 61 | 0.02251 | 0.03816 | 0.4856 | 37.36 | 170.5 | 637.8 |
| 62 | 0.02235 | 0.03743 | 0.4863 | 37.41 | 170.5 | 637.9 |
| 63 | 0.02244 | 0.03748 | 0.4821 | 37.08 | 170.5 | 638.3 |
| 64 | 0.02216 | 0.03819 | 0.4908 | 37.75 | 170.5 | 638.4 |
| 65 | 0.02216 | 0.03735 | 0.4809 | 36.99 | 170.5 | 638.6 |
| 66 | 0.02167 | 0.03814 | 0.5015 | 38.58 | 170.5 | 639 |
| 67 | 0.02158 | 0.03795 | 0.4985 | 38.35 | 170.5 | 639.2 |
| 68 | 0.02148 | 0.03807 | 0.4891 | 37.62 | 170.5 | 639.3 |
| 69 | 0.02126 | 0.03823 | 0.5163 | 39.72 | 170.5 | 639.7 |
| 70 | 0.02145 | 0.03795 | 0.477 | 36.69 | 170.5 | 639.8 |
| 71 | 0.02109 | 0.03845 | 0.498 | 38.31 | 170.5 | 640 |
| 72 | 0.02094 | 0.03851 | 0.4776 | 36.74 | 170.5 | 640.2 |
| 73 | 0.02067 | 0.03812 | 0.4931 | 37.93 | 170.5 | 640.4 |
| 74 | 0.02044 | 0.03824 | 0.4833 | 37.17 | 170.5 | 640.5 |
| 75 | 0.02039 | 0.03879 | 0.4804 | 36.96 | 170.5 | 640.8 |
| 76 | 0.02027 | 0.03886 | 0.4816 | 37.05 | 170.5 | 641 |
| 77 | 0.02017 | 0.03831 | 0.4901 | 37.7 | 170.5 | 641.1 |
| 78 | 0.01998 | 0.03864 | 0.481 | 37 | 170.5 | 641.4 |
| 79 | 0.01974 | 0.03824 | 0.4749 | 36.53 | 170.5 | 641.5 |
| 80 | 0.01980 | 0.03860 | 0.4792 | 36.86 | 170.5 | 641.7 |
| 81 | 0.01956 | 0.03862 | 0.4762 | 36.63 | 170.5 | 641.9 |
| 82 | 0.01943 | 0.03876 | 0.4766 | 36.66 | 170.5 | 642.1 |
| 83 | 0.01942 | 0.03932 | 0.4876 | 37.51 | 170.5 | 642.2 |
| 84 | 0.01946 | 0.03953 | 0.4896 | 37.66 | 170.5 | 642.4 |
| 85 | 0.02046 | 0.03829 | 0.483 | 37.15 | 170.5 | 642.5 |
| 86 | 0.01983 | 0.03816 | 0.4942 | 38.02 | 170.5 | 642.8 |
| 87 | 0.01921 | 0.03891 | 0.4841 | 37.24 | 170.5 | 643 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03581116683034005,
      "best_epoch": 27,
      "val": {
        "KL": 0.035811166848040456,
        "MAE": 0.009489482501358467,
        "MSE": 0.00022599695950248033,
        "RMSE": 0.015033195252589528,
        "SpearmanR": 0.9416835470189492,
        "Wasserstein": 0.4113446957048039,
        "KSstat": 0.2865798922800718,
        "KL_batchmean_rows": 0.03581116683034005
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03719126323603309,
        "MAE": 0.009438118460978175,
        "MSE": 0.00023576552972585926,
        "RMSE": 0.015354658241910148,
        "SpearmanR": 0.9310405667286074,
        "Wasserstein": 0.41884608510325516,
        "KSstat": 0.2800589836660617,
        "KL_batchmean_rows": 0.03719126306373824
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s42",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s42/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s42/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s42/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c4_h64_l2_do0] intra_H1 10f seed 42: raw val 0.03581@ep27 test 0.03719 | run 87/300 ep, stop=early_stop, cap_binding=False, primary=raw

