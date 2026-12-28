# Run fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44

- **created_at:** 2026-12-28T22:18:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: conv64c8l3_oldfinal (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 50192, "params_trainable": 50192, "family": "stack", "model_config": {"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0}, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "grad_clip": 1.0, "lam": 0.02836913478687428, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 44, "val_only": false}`
- seed: 44
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"conv","context":8,"hidden":64,"layers":3,"dropout":0.0}' --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 300 --patience 60 --seed 44 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: conv64c8l3_oldfinal (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 16.969707012176514 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 599 MB; peak mps_driver 160 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.08, "used_gb": 6.13, "percent": 49.5}, "epoch_sec_median": 0.09995532035827637, "steps_per_epoch": 13, "peak_rss_mb": 599.1, "peak_mps_driver_mb": 160.0}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02795 | 0.03679 | 0.441 | 33.92 | 160 | 576.1 |
| 2 | 0.02751 | 0.03682 | 0.09495 | 7.304 | 160 | 580.1 |
| 3 | 0.02734 | 0.03648 | 0.09415 | 7.242 | 160 | 581.7 |
| 4 | 0.02739 | 0.03681 | 0.09467 | 7.282 | 160 | 581.9 |
| 5 | 0.02728 | 0.03666 | 0.09652 | 7.424 | 160 | 582.3 |
| 6 | 0.02725 | 0.03656 | 0.1023 | 7.866 | 160 | 582.5 |
| 7 | 0.02710 | 0.03658 | 0.1104 | 8.493 | 160 | 583 |
| 8 | 0.02726 | 0.03660 | 0.09123 | 7.018 | 160 | 583.1 |
| 9 | 0.02703 | 0.03660 | 0.09569 | 7.361 | 160 | 584.6 |
| 10 | 0.02701 | 0.03652 | 0.09266 | 7.128 | 160 | 584.7 |
| 11 | 0.02697 | 0.03702 | 0.1257 | 9.671 | 160 | 584.9 |
| 12 | 0.02698 | 0.03657 | 0.09513 | 7.318 | 160 | 585 |
| 13 | 0.02700 | 0.03648 | 0.08395 | 6.458 | 160 | 585.1 |
| 14 | 0.02682 | 0.03656 | 0.08163 | 6.279 | 160 | 585.3 |
| 15 | 0.02678 | 0.03639 | 0.08474 | 6.519 | 160 | 585.4 |
| 16 | 0.02683 | 0.03652 | 0.09148 | 7.037 | 160 | 585.5 |
| 17 | 0.02697 | 0.03653 | 0.1029 | 7.914 | 160 | 585.7 |
| 18 | 0.02682 | 0.03659 | 0.1166 | 8.969 | 160 | 585.8 |
| 19 | 0.02665 | 0.03648 | 0.1337 | 10.28 | 160 | 586 |
| 20 | 0.02683 | 0.03642 | 0.1275 | 9.809 | 160 | 586.1 |
| 21 | 0.02676 | 0.03666 | 0.09001 | 6.924 | 160 | 586.3 |
| 22 | 0.02664 | 0.03652 | 0.09207 | 7.083 | 160 | 586.4 |
| 23 | 0.02655 | 0.03641 | 0.08364 | 6.434 | 160 | 586.6 |
| 24 | 0.02650 | 0.03650 | 0.08399 | 6.461 | 160 | 586.7 |
| 25 | 0.02661 | 0.03639 | 0.08769 | 6.746 | 160 | 587 |
| 26 | 0.02654 | 0.03639 | 0.08464 | 6.511 | 160 | 587.2 |
| 27 | 0.02659 | 0.03682 | 0.08668 | 6.668 | 160 | 587.3 |
| 28 | 0.02657 | 0.03638 | 0.08805 | 6.773 | 160 | 587.4 |
| 29 | 0.02656 | 0.03652 | 0.08574 | 6.595 | 160 | 587.5 |
| 30 | 0.02647 | 0.03647 | 0.08891 | 6.84 | 160 | 587.7 |
| 31 | 0.02635 | 0.03673 | 0.09034 | 6.949 | 160 | 587.8 |
| 32 | 0.02636 | 0.03647 | 0.09352 | 7.194 | 160 | 588 |
| 33 | 0.02634 | 0.03638 | 0.08913 | 6.856 | 160 | 588.2 |
| 34 | 0.02639 | 0.03673 | 0.08509 | 6.546 | 160 | 588.2 |
| 35 | 0.02650 | 0.03619 | 0.1041 | 8.01 | 160 | 588.4 |
| 36 | 0.02634 | 0.03610 | 0.1061 | 8.163 | 160 | 588.5 |
| 37 | 0.02625 | 0.03638 | 0.1087 | 8.359 | 160 | 588.7 |
| 38 | 0.02618 | 0.03663 | 0.09914 | 7.626 | 160 | 588.8 |
| 39 | 0.02625 | 0.03691 | 0.1028 | 7.907 | 160 | 589 |
| 40 | 0.02628 | 0.03662 | 0.104 | 7.998 | 160 | 589 |
| 41 | 0.02616 | 0.03662 | 0.1068 | 8.217 | 160 | 589.3 |
| 42 | 0.02618 | 0.03677 | 0.1127 | 8.671 | 100 | 589.4 |
| 43 | 0.02602 | 0.03626 | 0.1146 | 8.816 | 100 | 589.6 |
| 44 | 0.02600 | 0.03654 | 0.1264 | 9.72 | 100 | 589.8 |
| 45 | 0.02589 | 0.03621 | 0.1346 | 10.36 | 100 | 589.8 |
| 46 | 0.02598 | 0.03645 | 0.08878 | 6.829 | 100 | 590 |
| 47 | 0.02591 | 0.03647 | 0.08745 | 6.727 | 100 | 590.1 |
| 48 | 0.02586 | 0.03629 | 0.09044 | 6.957 | 100 | 590.2 |
| 49 | 0.02568 | 0.03642 | 0.09412 | 7.24 | 100 | 590.3 |
| 50 | 0.02568 | 0.03647 | 0.1042 | 8.017 | 100 | 590.5 |
| 51 | 0.02565 | 0.03613 | 0.1177 | 9.052 | 100 | 590.7 |
| 52 | 0.02554 | 0.03679 | 0.1208 | 9.295 | 100 | 590.9 |
| 53 | 0.02574 | 0.03625 | 0.105 | 8.08 | 100 | 591 |
| 54 | 0.02593 | 0.03665 | 0.1037 | 7.977 | 100 | 591.1 |
| 55 | 0.02569 | 0.03649 | 0.1079 | 8.3 | 100 | 591.2 |
| 56 | 0.02575 | 0.03665 | 0.1156 | 8.892 | 100 | 591.4 |
| 57 | 0.02564 | 0.03661 | 0.1224 | 9.416 | 100 | 591.5 |
| 58 | 0.02561 | 0.03664 | 0.1342 | 10.32 | 100 | 591.7 |
| 59 | 0.02541 | 0.03656 | 0.09594 | 7.38 | 100 | 591.8 |
| 60 | 0.02551 | 0.03665 | 0.08835 | 6.796 | 100 | 592 |
| 61 | 0.02550 | 0.03684 | 0.08707 | 6.698 | 100 | 592.1 |
| 62 | 0.02526 | 0.03650 | 0.09248 | 7.114 | 100 | 592.2 |
| 63 | 0.02538 | 0.03684 | 0.0953 | 7.33 | 100 | 592.4 |
| 64 | 0.02529 | 0.03676 | 0.1067 | 8.211 | 100 | 593 |
| 65 | 0.02549 | 0.03673 | 0.1174 | 9.027 | 100 | 593.1 |
| 66 | 0.02520 | 0.03653 | 0.1268 | 9.757 | 100 | 593.3 |
| 67 | 0.02515 | 0.03672 | 0.1129 | 8.687 | 100 | 593.4 |
| 68 | 0.02510 | 0.03690 | 0.08837 | 6.797 | 100 | 593.5 |
| 69 | 0.02504 | 0.03670 | 0.08569 | 6.592 | 100 | 593.7 |
| 70 | 0.02514 | 0.03691 | 0.0903 | 6.946 | 100 | 593.8 |
| 71 | 0.02500 | 0.03695 | 0.09867 | 7.59 | 100 | 593.9 |
| 72 | 0.02490 | 0.03698 | 0.1015 | 7.805 | 100 | 594.1 |
| 73 | 0.02480 | 0.03700 | 0.09996 | 7.689 | 100 | 594.3 |
| 74 | 0.02472 | 0.03688 | 0.09983 | 7.679 | 100 | 594.4 |
| 75 | 0.02478 | 0.03676 | 0.1015 | 7.808 | 100 | 594.5 |
| 76 | 0.02460 | 0.03707 | 0.1046 | 8.048 | 100 | 594.6 |
| 77 | 0.02479 | 0.03699 | 0.108 | 8.308 | 100 | 594.8 |
| 78 | 0.02467 | 0.03687 | 0.118 | 9.076 | 100 | 595 |
| 79 | 0.02444 | 0.03685 | 0.1319 | 10.15 | 100 | 595.2 |
| 80 | 0.02445 | 0.03700 | 0.1276 | 9.813 | 100 | 595.4 |
| 81 | 0.02434 | 0.03746 | 0.106 | 8.153 | 100 | 595.5 |
| 82 | 0.02431 | 0.03694 | 0.1023 | 7.871 | 100 | 595.7 |
| 83 | 0.02421 | 0.03702 | 0.09686 | 7.451 | 100 | 595.8 |
| 84 | 0.02423 | 0.03701 | 0.1002 | 7.707 | 100 | 596 |
| 85 | 0.02412 | 0.03709 | 0.09994 | 7.688 | 100 | 596.1 |
| 86 | 0.02403 | 0.03711 | 0.1074 | 8.263 | 100 | 596.3 |
| 87 | 0.02407 | 0.03736 | 0.1143 | 8.792 | 100 | 596.4 |
| 88 | 0.02379 | 0.03753 | 0.1238 | 9.521 | 100 | 596.5 |
| 89 | 0.02389 | 0.03722 | 0.1159 | 8.916 | 100 | 596.8 |
| 90 | 0.02385 | 0.03701 | 0.1028 | 7.909 | 100 | 597.2 |
| 91 | 0.02384 | 0.03719 | 0.1042 | 8.016 | 100 | 597.4 |
| 92 | 0.02364 | 0.03721 | 0.09882 | 7.601 | 100 | 597.9 |
| 93 | 0.02362 | 0.03814 | 0.0962 | 7.4 | 100 | 598.5 |
| 94 | 0.02384 | 0.03747 | 0.09685 | 7.45 | 100 | 598.7 |
| 95 | 0.02375 | 0.03694 | 0.09353 | 7.194 | 100 | 598.9 |
| 96 | 0.02346 | 0.03748 | 0.09296 | 7.151 | 100 | 599.1 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "val": {
        "KL": 0.03609891515690613,
        "MAE": 0.0095604302605213,
        "MSE": 0.0002268043751485827,
        "RMSE": 0.015060025735322722,
        "SpearmanR": 0.9414108177059952,
        "Wasserstein": 0.41379641103180975,
        "KSstat": 0.28719703770197486,
        "KL_batchmean_rows": 0.03609891513896054
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.037958126902671835,
        "MAE": 0.009544828425317958,
        "MSE": 0.00024143306361240613,
        "RMSE": 0.01553811647569956,
        "SpearmanR": 0.931062575393457,
        "Wasserstein": 0.4245398291068535,
        "KSstat": 0.2793500453720508,
        "KL_batchmean_rows": 0.03795812673112527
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[conv_c8_h64_l3_do0] intra_H1 9f seed 44: raw val 0.03610@ep36 test 0.03796 | run 96/300 ep, stop=early_stop, cap_binding=False, primary=raw

