# Run fp_stack_intra_H1_bil64c4l2_t34_10f_s44

- **created_at:** 2026-12-28T22:26:59+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 148496, "params_trainable": 148496, "family": "stack", "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "grad_clip": 1.0, "lam": 0.008769668637784785, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 44, "val_only": false}`
- seed: 44
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.0004129306646244419 --weight_decay 0.0015885793163931549 --lam 0.008769668637784785 --epochs 300 --patience 60 --seed 44 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil64c4l2_t34_10f_s44 --tags h1 stack final extended matchedpair_bilstm --objective 'Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 66.3273458480835 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 602 MB; peak mps_driver 194 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.14, "used_gb": 8.4, "percent": 61.6}, "epoch_sec_median": 0.48046207427978516, "steps_per_epoch": 13, "peak_rss_mb": 601.7, "peak_mps_driver_mb": 194.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02789 | 0.03677 | 0.6947 | 53.44 | 194.5 | 572.9 |
| 2 | 0.02752 | 0.03668 | 0.4838 | 37.22 | 194.5 | 576.2 |
| 3 | 0.02730 | 0.03667 | 0.4865 | 37.42 | 194.5 | 577 |
| 4 | 0.02712 | 0.03657 | 0.5095 | 39.19 | 194.5 | 577.8 |
| 5 | 0.02693 | 0.03665 | 0.4759 | 36.61 | 194.5 | 578.1 |
| 6 | 0.02691 | 0.03641 | 0.4835 | 37.2 | 194.5 | 578.3 |
| 7 | 0.02685 | 0.03646 | 0.4831 | 37.16 | 194.5 | 578.4 |
| 8 | 0.02691 | 0.03650 | 0.4816 | 37.04 | 170.5 | 579.3 |
| 9 | 0.02676 | 0.03678 | 0.4821 | 37.09 | 170.5 | 579.5 |
| 10 | 0.02664 | 0.03657 | 0.4848 | 37.29 | 170.5 | 579.7 |
| 11 | 0.02655 | 0.03674 | 0.4835 | 37.19 | 170.5 | 579.9 |
| 12 | 0.02651 | 0.03673 | 0.4787 | 36.82 | 170.5 | 580.1 |
| 13 | 0.02655 | 0.03659 | 0.476 | 36.61 | 170.5 | 581.2 |
| 14 | 0.02647 | 0.03694 | 0.4413 | 33.95 | 170.5 | 581.3 |
| 15 | 0.02644 | 0.03678 | 0.4444 | 34.18 | 170.5 | 581.5 |
| 16 | 0.02637 | 0.03655 | 0.4846 | 37.28 | 170.5 | 581.8 |
| 17 | 0.02628 | 0.03650 | 0.524 | 40.31 | 170.5 | 582 |
| 18 | 0.02625 | 0.03658 | 0.4448 | 34.21 | 170.5 | 582.2 |
| 19 | 0.02615 | 0.03686 | 0.4637 | 35.67 | 170.5 | 582.5 |
| 20 | 0.02618 | 0.03654 | 0.4582 | 35.25 | 170.5 | 582.7 |
| 21 | 0.02611 | 0.03635 | 0.535 | 41.15 | 170.5 | 582.9 |
| 22 | 0.02601 | 0.03631 | 0.4481 | 34.47 | 170.5 | 583 |
| 23 | 0.02597 | 0.03627 | 0.4609 | 35.45 | 170.5 | 583.2 |
| 24 | 0.02589 | 0.03625 | 0.6175 | 47.5 | 170.5 | 586.1 |
| 25 | 0.02590 | 0.03661 | 0.5029 | 38.69 | 170.5 | 586.2 |
| 26 | 0.02577 | 0.03626 | 0.4554 | 35.03 | 170.5 | 586.4 |
| 27 | 0.02588 | 0.03729 | 0.4979 | 38.3 | 170.5 | 586.9 |
| 28 | 0.02581 | 0.03653 | 0.4713 | 36.25 | 170.5 | 587 |
| 29 | 0.02574 | 0.03638 | 0.4873 | 37.49 | 170.5 | 587.2 |
| 30 | 0.02555 | 0.03678 | 0.4831 | 37.16 | 170.5 | 587.5 |
| 31 | 0.02555 | 0.03661 | 0.4839 | 37.22 | 170.5 | 587.6 |
| 32 | 0.02550 | 0.03610 | 0.497 | 38.23 | 170.5 | 587.8 |
| 33 | 0.02535 | 0.03629 | 0.4809 | 36.99 | 170.5 | 588 |
| 34 | 0.02539 | 0.03635 | 0.4838 | 37.21 | 170.5 | 588.2 |
| 35 | 0.02529 | 0.03658 | 0.4833 | 37.18 | 170.5 | 588.3 |
| 36 | 0.02517 | 0.03593 | 0.4775 | 36.73 | 170.5 | 588.5 |
| 37 | 0.02524 | 0.03623 | 0.4787 | 36.83 | 170.5 | 588.7 |
| 38 | 0.02508 | 0.03650 | 0.4753 | 36.56 | 170.5 | 588.9 |
| 39 | 0.02501 | 0.03681 | 0.4792 | 36.86 | 170.5 | 589 |
| 40 | 0.02504 | 0.03640 | 0.4596 | 35.35 | 170.5 | 589.1 |
| 41 | 0.02482 | 0.03680 | 0.485 | 37.31 | 170.5 | 589.3 |
| 42 | 0.02480 | 0.03677 | 0.4628 | 35.6 | 170.5 | 589.6 |
| 43 | 0.02485 | 0.03625 | 0.4724 | 36.34 | 170.5 | 589.8 |
| 44 | 0.02483 | 0.03676 | 0.5165 | 39.73 | 170.5 | 589.9 |
| 45 | 0.02472 | 0.03638 | 0.4558 | 35.06 | 170.5 | 590.2 |
| 46 | 0.02459 | 0.03653 | 0.4843 | 37.25 | 170.5 | 590.3 |
| 47 | 0.02459 | 0.03679 | 0.4487 | 34.52 | 170.5 | 591 |
| 48 | 0.02447 | 0.03653 | 0.4885 | 37.58 | 170.5 | 591.1 |
| 49 | 0.02423 | 0.03618 | 0.5273 | 40.56 | 170.5 | 591.5 |
| 50 | 0.02414 | 0.03642 | 0.6155 | 47.34 | 170.5 | 593.2 |
| 51 | 0.02402 | 0.03661 | 0.4568 | 35.14 | 170.5 | 593.5 |
| 52 | 0.02391 | 0.03651 | 0.4693 | 36.1 | 170.5 | 593.7 |
| 53 | 0.02421 | 0.03646 | 0.455 | 35 | 170.5 | 593.8 |
| 54 | 0.02407 | 0.03681 | 0.472 | 36.31 | 170.5 | 594 |
| 55 | 0.02373 | 0.03660 | 0.4773 | 36.71 | 170.5 | 594.2 |
| 56 | 0.02374 | 0.03686 | 0.4822 | 37.1 | 170.5 | 594.3 |
| 57 | 0.02364 | 0.03637 | 0.4779 | 36.76 | 170.5 | 594.5 |
| 58 | 0.02384 | 0.03668 | 0.4758 | 36.6 | 170.5 | 594.6 |
| 59 | 0.02366 | 0.03680 | 0.4825 | 37.12 | 170.5 | 594.8 |
| 60 | 0.02337 | 0.03677 | 0.4806 | 36.97 | 170.5 | 595 |
| 61 | 0.02315 | 0.03657 | 0.4823 | 37.1 | 170.5 | 595.2 |
| 62 | 0.02293 | 0.03636 | 0.4764 | 36.64 | 170.5 | 595.3 |
| 63 | 0.02300 | 0.03732 | 0.4793 | 36.87 | 170.5 | 595.5 |
| 64 | 0.02297 | 0.03649 | 0.4814 | 37.03 | 170.5 | 595.7 |
| 65 | 0.02279 | 0.03703 | 0.4778 | 36.76 | 170.5 | 595.9 |
| 66 | 0.02253 | 0.03664 | 0.4459 | 34.3 | 170.5 | 596 |
| 67 | 0.02240 | 0.03665 | 0.462 | 35.54 | 170.5 | 596.3 |
| 68 | 0.02219 | 0.03657 | 0.4622 | 35.55 | 170.5 | 596.5 |
| 69 | 0.02213 | 0.03674 | 0.4792 | 36.86 | 170.5 | 596.6 |
| 70 | 0.02227 | 0.03694 | 0.5169 | 39.76 | 170.5 | 596.7 |
| 71 | 0.02183 | 0.03609 | 0.4815 | 37.04 | 170.5 | 596.9 |
| 72 | 0.02177 | 0.03738 | 0.4856 | 37.35 | 170.5 | 597 |
| 73 | 0.02172 | 0.03721 | 0.4662 | 35.86 | 170.5 | 597.3 |
| 74 | 0.02148 | 0.03701 | 0.4546 | 34.97 | 170.5 | 597.5 |
| 75 | 0.02130 | 0.03696 | 0.466 | 35.85 | 170.5 | 597.8 |
| 76 | 0.02108 | 0.03721 | 0.649 | 49.92 | 170.5 | 598.3 |
| 77 | 0.02099 | 0.03756 | 0.468 | 36 | 170.5 | 598.4 |
| 78 | 0.02103 | 0.03752 | 0.4721 | 36.32 | 170.5 | 598.6 |
| 79 | 0.02087 | 0.03719 | 0.453 | 34.84 | 170.5 | 598.7 |
| 80 | 0.02073 | 0.03763 | 0.4786 | 36.81 | 170.5 | 598.9 |
| 81 | 0.02070 | 0.03664 | 0.4767 | 36.67 | 170.5 | 599.1 |
| 82 | 0.02057 | 0.03735 | 0.4835 | 37.19 | 170.5 | 599.3 |
| 83 | 0.02047 | 0.03722 | 0.4815 | 37.04 | 170.5 | 599.5 |
| 84 | 0.02040 | 0.03785 | 0.4784 | 36.8 | 170.5 | 599.6 |
| 85 | 0.02003 | 0.03798 | 0.4915 | 37.81 | 170.5 | 599.8 |
| 86 | 0.01989 | 0.03707 | 0.4805 | 36.96 | 170.5 | 600 |
| 87 | 0.01990 | 0.03768 | 0.4829 | 37.15 | 170.5 | 600.2 |
| 88 | 0.01989 | 0.03754 | 0.4964 | 38.19 | 170.5 | 600.3 |
| 89 | 0.01963 | 0.03769 | 0.4795 | 36.88 | 170.5 | 600.5 |
| 90 | 0.01953 | 0.03724 | 0.4847 | 37.29 | 170.5 | 600.7 |
| 91 | 0.01961 | 0.03761 | 0.4748 | 36.52 | 170.5 | 600.8 |
| 92 | 0.01934 | 0.03798 | 0.4731 | 36.39 | 170.5 | 601 |
| 93 | 0.01917 | 0.03794 | 0.5361 | 41.24 | 170.5 | 601.2 |
| 94 | 0.01941 | 0.03830 | 0.4445 | 34.19 | 170.5 | 601.4 |
| 95 | 0.01939 | 0.03766 | 0.4987 | 38.36 | 170.5 | 601.5 |
| 96 | 0.01919 | 0.03741 | 0.9424 | 72.5 | 170.5 | 601.7 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.035930142627160246,
      "best_epoch": 36,
      "val": {
        "KL": 0.03593014264458551,
        "MAE": 0.009494753206112608,
        "MSE": 0.000228404065125306,
        "RMSE": 0.015113042881078119,
        "SpearmanR": 0.9419628199943241,
        "Wasserstein": 0.41032841861657393,
        "KSstat": 0.2870287253141831,
        "KL_batchmean_rows": 0.035930142627160246
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03717914539251965,
        "MAE": 0.0094677492121464,
        "MSE": 0.00023643427925704597,
        "RMSE": 0.01537641958509997,
        "SpearmanR": 0.9317901034977948,
        "Wasserstein": 0.42103123612988985,
        "KSstat": 0.27940676043557167,
        "KL_batchmean_rows": 0.037179145220358686
      }
    }
  },
  "epochs_run": 96,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s44",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s44/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s44/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s44/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c4_h64_l2_do0] intra_H1 10f seed 44: raw val 0.03593@ep36 test 0.03718 | run 96/300 ep, stop=early_stop, cap_binding=False, primary=raw

