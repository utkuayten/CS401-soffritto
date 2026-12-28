# Run fp_stack_intra_H1_bil64c4l2_t34_9f_s43

- **created_at:** 2026-12-28T22:14:55+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: bil64c4l2_t34 (9f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 147984, "params_trainable": 147984, "family": "stack", "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "grad_clip": 1.0, "lam": 0.008769668637784785, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 43, "val_only": false}`
- seed: 43
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"bilstm","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.0004129306646244419 --weight_decay 0.0015885793163931549 --lam 0.008769668637784785 --epochs 300 --patience 60 --seed 43 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil64c4l2_t34_9f_s43 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: bil64c4l2_t34 (9f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 64.99563503265381 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 617 MB; peak mps_driver 194 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.02, "used_gb": 6.17, "percent": 49.9}, "epoch_sec_median": 0.5031278133392334, "steps_per_epoch": 13, "peak_rss_mb": 617.2, "peak_mps_driver_mb": 194.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02792 | 0.03685 | 0.8347 | 64.2 | 194.5 | 590.2 |
| 2 | 0.02752 | 0.03671 | 0.5049 | 38.84 | 194.5 | 595.2 |
| 3 | 0.02732 | 0.03676 | 0.5027 | 38.67 | 194.5 | 596.4 |
| 4 | 0.02712 | 0.03686 | 0.5008 | 38.53 | 194.5 | 596.5 |
| 5 | 0.02696 | 0.03666 | 0.507 | 39 | 194.5 | 596.9 |
| 6 | 0.02695 | 0.03693 | 0.4952 | 38.1 | 194.5 | 598.4 |
| 7 | 0.02683 | 0.03661 | 0.5166 | 39.74 | 170.5 | 599.7 |
| 8 | 0.02675 | 0.03710 | 0.5027 | 38.67 | 170.5 | 600 |
| 9 | 0.02670 | 0.03655 | 0.503 | 38.69 | 170.5 | 600.1 |
| 10 | 0.02660 | 0.03707 | 0.4971 | 38.24 | 170.5 | 600.3 |
| 11 | 0.02670 | 0.03663 | 0.4951 | 38.08 | 170.5 | 600.6 |
| 12 | 0.02664 | 0.03670 | 0.5003 | 38.48 | 170.5 | 600.6 |
| 13 | 0.02654 | 0.03687 | 0.5042 | 38.79 | 170.5 | 600.7 |
| 14 | 0.02646 | 0.03713 | 0.5087 | 39.13 | 170.5 | 601.1 |
| 15 | 0.02640 | 0.03719 | 0.522 | 40.15 | 170.5 | 601.3 |
| 16 | 0.02637 | 0.03676 | 0.5307 | 40.82 | 170.5 | 601.4 |
| 17 | 0.02630 | 0.03670 | 0.5141 | 39.55 | 170.5 | 601.6 |
| 18 | 0.02622 | 0.03676 | 0.5085 | 39.11 | 170.5 | 601.8 |
| 19 | 0.02625 | 0.03696 | 0.4894 | 37.64 | 170.5 | 602 |
| 20 | 0.02635 | 0.03675 | 0.4817 | 37.05 | 170.5 | 602.2 |
| 21 | 0.02617 | 0.03713 | 0.5025 | 38.65 | 170.5 | 602.3 |
| 22 | 0.02611 | 0.03684 | 0.5034 | 38.73 | 170.5 | 602.5 |
| 23 | 0.02600 | 0.03699 | 0.5028 | 38.68 | 170.5 | 602.7 |
| 24 | 0.02604 | 0.03697 | 0.5013 | 38.56 | 170.5 | 602.9 |
| 25 | 0.02596 | 0.03762 | 0.4973 | 38.25 | 170.5 | 603.1 |
| 26 | 0.02595 | 0.03687 | 0.5042 | 38.78 | 170.5 | 603.3 |
| 27 | 0.02595 | 0.03688 | 0.5 | 38.46 | 170.5 | 603.4 |
| 28 | 0.02585 | 0.03657 | 0.5039 | 38.76 | 170.5 | 603.6 |
| 29 | 0.02576 | 0.03635 | 0.5034 | 38.72 | 170.5 | 603.8 |
| 30 | 0.02574 | 0.03641 | 0.5055 | 38.88 | 170.5 | 604 |
| 31 | 0.02569 | 0.03652 | 0.5034 | 38.72 | 170.5 | 604.2 |
| 32 | 0.02567 | 0.03653 | 0.5059 | 38.91 | 170.5 | 604.4 |
| 33 | 0.02559 | 0.03664 | 0.5068 | 38.99 | 170.5 | 604.5 |
| 34 | 0.02553 | 0.03707 | 0.4975 | 38.27 | 170.5 | 605.1 |
| 35 | 0.02546 | 0.03677 | 0.5004 | 38.49 | 170.5 | 605.3 |
| 36 | 0.02531 | 0.03629 | 0.5019 | 38.6 | 170.5 | 605.5 |
| 37 | 0.02545 | 0.03641 | 0.4958 | 38.14 | 170.5 | 605.7 |
| 38 | 0.02542 | 0.03648 | 0.5046 | 38.81 | 170.5 | 605.8 |
| 39 | 0.02525 | 0.03685 | 0.5048 | 38.83 | 170.5 | 605.9 |
| 40 | 0.02531 | 0.03671 | 0.5043 | 38.79 | 170.5 | 606.2 |
| 41 | 0.02532 | 0.03686 | 0.5016 | 38.59 | 170.5 | 606.8 |
| 42 | 0.02506 | 0.03639 | 0.5054 | 38.88 | 170.5 | 607 |
| 43 | 0.02489 | 0.03653 | 0.496 | 38.15 | 170.5 | 607.1 |
| 44 | 0.02481 | 0.03665 | 0.5056 | 38.89 | 170.5 | 607.2 |
| 45 | 0.02469 | 0.03665 | 0.5025 | 38.65 | 170.5 | 607.5 |
| 46 | 0.02462 | 0.03649 | 0.505 | 38.85 | 170.5 | 607.7 |
| 47 | 0.02457 | 0.03704 | 0.4991 | 38.39 | 170.5 | 607.9 |
| 48 | 0.02446 | 0.03725 | 0.5046 | 38.82 | 170.5 | 608.4 |
| 49 | 0.02445 | 0.03721 | 0.5016 | 38.58 | 170.5 | 608.6 |
| 50 | 0.02480 | 0.03714 | 0.4988 | 38.37 | 170.5 | 608.8 |
| 51 | 0.02467 | 0.03797 | 0.501 | 38.54 | 170.5 | 609 |
| 52 | 0.02476 | 0.03739 | 0.5005 | 38.5 | 170.5 | 609.1 |
| 53 | 0.02440 | 0.03725 | 0.4973 | 38.26 | 170.5 | 609.2 |
| 54 | 0.02408 | 0.03739 | 0.4983 | 38.33 | 170.5 | 609.5 |
| 55 | 0.02398 | 0.03684 | 0.4974 | 38.26 | 170.5 | 609.6 |
| 56 | 0.02387 | 0.03664 | 0.5017 | 38.6 | 170.5 | 609.8 |
| 57 | 0.02368 | 0.03698 | 0.5023 | 38.64 | 170.5 | 610 |
| 58 | 0.02360 | 0.03699 | 0.5083 | 39.1 | 170.5 | 610.2 |
| 59 | 0.02356 | 0.03743 | 0.5041 | 38.77 | 170.5 | 610.3 |
| 60 | 0.02351 | 0.03738 | 0.4998 | 38.45 | 170.5 | 610.5 |
| 61 | 0.02333 | 0.03736 | 0.4992 | 38.4 | 170.5 | 610.6 |
| 62 | 0.02305 | 0.03767 | 0.5043 | 38.8 | 170.5 | 610.8 |
| 63 | 0.02289 | 0.03796 | 0.5047 | 38.82 | 170.5 | 611 |
| 64 | 0.02289 | 0.03773 | 0.5056 | 38.89 | 170.5 | 611.2 |
| 65 | 0.02281 | 0.03785 | 0.5042 | 38.78 | 170.5 | 611.3 |
| 66 | 0.02265 | 0.03791 | 0.5045 | 38.81 | 170.5 | 611.5 |
| 67 | 0.02264 | 0.03772 | 0.5001 | 38.47 | 170.5 | 611.8 |
| 68 | 0.02250 | 0.03796 | 0.4976 | 38.28 | 170.5 | 611.9 |
| 69 | 0.02208 | 0.03813 | 0.5062 | 38.94 | 170.5 | 612.1 |
| 70 | 0.02198 | 0.03884 | 0.5028 | 38.68 | 170.5 | 612.3 |
| 71 | 0.02205 | 0.03832 | 0.5053 | 38.87 | 170.5 | 612.4 |
| 72 | 0.02201 | 0.03834 | 0.505 | 38.85 | 170.5 | 612.6 |
| 73 | 0.02189 | 0.03834 | 0.4978 | 38.29 | 170.5 | 612.8 |
| 74 | 0.02148 | 0.03951 | 0.4973 | 38.25 | 170.5 | 613 |
| 75 | 0.02183 | 0.03797 | 0.5027 | 38.67 | 170.5 | 613.1 |
| 76 | 0.02197 | 0.03915 | 0.4985 | 38.34 | 170.5 | 613.3 |
| 77 | 0.02170 | 0.03877 | 0.4983 | 38.33 | 170.5 | 613.5 |
| 78 | 0.02121 | 0.03866 | 0.5084 | 39.11 | 170.5 | 613.6 |
| 79 | 0.02118 | 0.03945 | 0.5149 | 39.6 | 170.5 | 613.9 |
| 80 | 0.02083 | 0.03914 | 0.5102 | 39.24 | 170.5 | 614.2 |
| 81 | 0.02079 | 0.03919 | 0.5006 | 38.51 | 170.5 | 614.4 |
| 82 | 0.02074 | 0.03939 | 0.5163 | 39.71 | 170.5 | 614.6 |
| 83 | 0.02040 | 0.03926 | 0.527 | 40.54 | 170.5 | 614.7 |
| 84 | 0.02019 | 0.03926 | 0.5107 | 39.28 | 170.5 | 615 |
| 85 | 0.02021 | 0.03947 | 0.4988 | 38.37 | 170.5 | 615.2 |
| 86 | 0.02001 | 0.03983 | 0.5031 | 38.7 | 170.5 | 615.4 |
| 87 | 0.01997 | 0.04030 | 0.5028 | 38.67 | 170.5 | 615.6 |
| 88 | 0.02000 | 0.03971 | 0.5041 | 38.78 | 170.5 | 615.8 |
| 89 | 0.01981 | 0.04032 | 0.5036 | 38.74 | 170.5 | 615.9 |
| 90 | 0.01976 | 0.04033 | 0.5047 | 38.82 | 170.5 | 616.1 |
| 91 | 0.02017 | 0.04011 | 0.5063 | 38.95 | 170.5 | 616.3 |
| 92 | 0.01962 | 0.04041 | 0.4965 | 38.19 | 170.5 | 616.5 |
| 93 | 0.01929 | 0.04061 | 0.4999 | 38.45 | 170.5 | 616.6 |
| 94 | 0.01907 | 0.04002 | 0.5029 | 38.69 | 170.5 | 616.9 |
| 95 | 0.01892 | 0.04093 | 0.5046 | 38.82 | 170.5 | 617 |
| 96 | 0.01875 | 0.04116 | 0.5038 | 38.75 | 170.5 | 617.2 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03629320928425344,
      "best_epoch": 36,
      "val": {
        "KL": 0.03629320930305464,
        "MAE": 0.009576745575024168,
        "MSE": 0.0002315707882456178,
        "RMSE": 0.015217450122987681,
        "SpearmanR": 0.9413573697129956,
        "Wasserstein": 0.4143935816422277,
        "KSstat": 0.2877954817474566,
        "KL_batchmean_rows": 0.03629320928425344
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03801186177594414,
        "MAE": 0.009619741647533812,
        "MSE": 0.0002439504900261744,
        "RMSE": 0.015618914495770004,
        "SpearmanR": 0.9304400827672491,
        "Wasserstein": 0.4275538538821841,
        "KSstat": 0.2799171960072595,
        "KL_batchmean_rows": 0.03801186160286698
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s43",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s43/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s43/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s43/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c4_h64_l2_do0] intra_H1 9f seed 43: raw val 0.03629@ep36 test 0.03801 | run 96/300 ep, stop=early_stop, cap_binding=False, primary=raw

