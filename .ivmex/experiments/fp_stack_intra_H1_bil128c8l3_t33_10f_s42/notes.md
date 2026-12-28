# Run fp_stack_intra_H1_bil128c8l3_t33_10f_s42

- **created_at:** 2026-12-28T22:20:39+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm10f: bil128c8l3_t33 (10f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 954384, "params_trainable": 954384, "family": "stack", "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "lr": 0.0007581837818173038, "weight_decay": 0.00032721966395480966, "grad_clip": 1.0, "lam": 0.007655964010801867, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 42, "val_only": false}`
- seed: 42
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":8,"hidden":128,"layers":3,"dropout":0.0}' --lr 0.0007581837818173038 --weight_decay 0.00032721966395480966 --lam 0.007655964010801867 --epochs 300 --patience 60 --seed 42 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil128c8l3_t33_10f_s42 --tags h1 stack final extended confirm10f --objective 'Stack residual confirm10f: bil128c8l3_t33 (10f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 125.40225505828857 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 627 MB; peak mps_driver 1346 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.09, "used_gb": 7.13, "percent": 55.7}, "epoch_sec_median": 1.0072648525238037, "steps_per_epoch": 13, "peak_rss_mb": 626.8, "peak_mps_driver_mb": 1346.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02781 | 0.03694 | 1.164 | 89.54 | 1346 | 592.2 |
| 2 | 0.02741 | 0.03690 | 0.8417 | 64.74 | 1346 | 597.9 |
| 3 | 0.02712 | 0.03700 | 0.9344 | 71.88 | 1346 | 600.3 |
| 4 | 0.02718 | 0.03722 | 0.8484 | 65.26 | 1346 | 602 |
| 5 | 0.02693 | 0.03707 | 0.977 | 75.15 | 1330 | 602.2 |
| 6 | 0.02677 | 0.03689 | 0.9794 | 75.34 | 1330 | 602.7 |
| 7 | 0.02656 | 0.03730 | 0.9961 | 76.62 | 1330 | 602.8 |
| 8 | 0.02676 | 0.03704 | 1.003 | 77.14 | 1330 | 603.1 |
| 9 | 0.02651 | 0.03732 | 1 | 76.94 | 1330 | 603.3 |
| 10 | 0.02659 | 0.03768 | 1.018 | 78.3 | 1330 | 603.4 |
| 11 | 0.02655 | 0.03659 | 1.009 | 77.65 | 1330 | 603.6 |
| 12 | 0.02631 | 0.03669 | 1 | 76.92 | 1330 | 603.8 |
| 13 | 0.02636 | 0.03641 | 1.017 | 78.2 | 1330 | 604.4 |
| 14 | 0.02616 | 0.03658 | 1.008 | 77.53 | 1330 | 604.7 |
| 15 | 0.02606 | 0.03680 | 1.002 | 77.04 | 1330 | 605.8 |
| 16 | 0.02607 | 0.03615 | 1.016 | 78.17 | 1330 | 606 |
| 17 | 0.02610 | 0.03639 | 1.015 | 78.07 | 1330 | 606.2 |
| 18 | 0.02592 | 0.03629 | 1.007 | 77.47 | 1330 | 606.4 |
| 19 | 0.02574 | 0.03639 | 1.004 | 77.25 | 1330 | 606.6 |
| 20 | 0.02561 | 0.03686 | 1.003 | 77.12 | 1330 | 606.8 |
| 21 | 0.02592 | 0.03659 | 1.011 | 77.78 | 1330 | 607.1 |
| 22 | 0.02595 | 0.03617 | 1.003 | 77.15 | 1330 | 607.3 |
| 23 | 0.02557 | 0.03630 | 1.022 | 78.58 | 1330 | 607.5 |
| 24 | 0.02549 | 0.03658 | 1.014 | 77.97 | 1330 | 608.1 |
| 25 | 0.02503 | 0.03616 | 1.002 | 77.08 | 1330 | 608.3 |
| 26 | 0.02477 | 0.03660 | 0.9988 | 76.83 | 1330 | 608.6 |
| 27 | 0.02475 | 0.03579 | 1.009 | 77.61 | 1330 | 608.9 |
| 28 | 0.02462 | 0.03585 | 1.027 | 78.99 | 1330 | 609.1 |
| 29 | 0.02457 | 0.03677 | 1.006 | 77.38 | 1330 | 609.3 |
| 30 | 0.02469 | 0.03628 | 1.034 | 79.51 | 1330 | 609.5 |
| 31 | 0.02444 | 0.03630 | 1.01 | 77.7 | 1330 | 610.5 |
| 32 | 0.02425 | 0.03575 | 0.9946 | 76.51 | 1330 | 610.7 |
| 33 | 0.02373 | 0.03638 | 1.014 | 78 | 1330 | 610.9 |
| 34 | 0.02320 | 0.03628 | 1.019 | 78.39 | 1330 | 611.7 |
| 35 | 0.02290 | 0.03570 | 1.009 | 77.6 | 1330 | 611.8 |
| 36 | 0.02256 | 0.03585 | 1.013 | 77.92 | 1330 | 612 |
| 37 | 0.02238 | 0.03589 | 1.021 | 78.51 | 1330 | 612.2 |
| 38 | 0.02191 | 0.03675 | 1.009 | 77.59 | 1330 | 612.4 |
| 39 | 0.02190 | 0.03582 | 1.001 | 76.96 | 1330 | 612.6 |
| 40 | 0.02120 | 0.03571 | 1.001 | 76.98 | 1330 | 612.9 |
| 41 | 0.02076 | 0.03546 | 0.9948 | 76.52 | 1330 | 613.1 |
| 42 | 0.02093 | 0.03637 | 1.02 | 78.46 | 1330 | 613.3 |
| 43 | 0.02077 | 0.03568 | 1.024 | 78.77 | 1330 | 613.8 |
| 44 | 0.02003 | 0.03630 | 1.02 | 78.47 | 1330 | 614 |
| 45 | 0.01990 | 0.03576 | 1.007 | 77.45 | 1330 | 614.1 |
| 46 | 0.01906 | 0.03666 | 1.012 | 77.85 | 1330 | 614.4 |
| 47 | 0.01855 | 0.03625 | 0.9972 | 76.71 | 1330 | 614.6 |
| 48 | 0.01821 | 0.03667 | 0.983 | 75.62 | 1330 | 614.8 |
| 49 | 0.01791 | 0.03775 | 1.012 | 77.85 | 1330 | 615 |
| 50 | 0.01752 | 0.03705 | 1.007 | 77.49 | 1330 | 615.2 |
| 51 | 0.01702 | 0.03765 | 1.024 | 78.76 | 1330 | 615.4 |
| 52 | 0.01645 | 0.03826 | 1.016 | 78.12 | 1330 | 615.6 |
| 53 | 0.01591 | 0.03747 | 1.006 | 77.41 | 1330 | 615.8 |
| 54 | 0.01540 | 0.03798 | 1.002 | 77.08 | 1330 | 616 |
| 55 | 0.01494 | 0.03751 | 1.002 | 77.1 | 1330 | 616.3 |
| 56 | 0.01460 | 0.03815 | 1 | 76.95 | 1330 | 616.4 |
| 57 | 0.01411 | 0.03802 | 1.005 | 77.34 | 1330 | 616.7 |
| 58 | 0.01379 | 0.03807 | 1.007 | 77.47 | 1330 | 616.9 |
| 59 | 0.01340 | 0.03838 | 1.017 | 78.26 | 1330 | 617.2 |
| 60 | 0.01303 | 0.03863 | 1.009 | 77.65 | 1330 | 617.4 |
| 61 | 0.01272 | 0.03823 | 1.004 | 77.25 | 1330 | 617.6 |
| 62 | 0.01251 | 0.03869 | 1.011 | 77.74 | 1330 | 617.8 |
| 63 | 0.01232 | 0.03869 | 1.007 | 77.43 | 1330 | 618.1 |
| 64 | 0.01215 | 0.03920 | 1 | 76.95 | 1330 | 618.2 |
| 65 | 0.01203 | 0.03899 | 1.016 | 78.12 | 1330 | 618.5 |
| 66 | 0.01195 | 0.03914 | 0.9912 | 76.25 | 1330 | 618.6 |
| 67 | 0.01175 | 0.03929 | 1.023 | 78.68 | 1330 | 618.9 |
| 68 | 0.01163 | 0.03872 | 1.006 | 77.41 | 1330 | 619.1 |
| 69 | 0.01145 | 0.03896 | 1.012 | 77.83 | 1330 | 619.3 |
| 70 | 0.01126 | 0.03940 | 1.016 | 78.15 | 1330 | 619.5 |
| 71 | 0.01116 | 0.03942 | 1.008 | 77.52 | 1330 | 619.7 |
| 72 | 0.01107 | 0.03924 | 1.008 | 77.53 | 1330 | 620 |
| 73 | 0.01092 | 0.03949 | 1 | 76.96 | 1330 | 620.2 |
| 74 | 0.01082 | 0.03911 | 1.001 | 77.01 | 1330 | 620.3 |
| 75 | 0.01083 | 0.03976 | 1.021 | 78.53 | 1330 | 620.8 |
| 76 | 0.01068 | 0.03936 | 0.9992 | 76.86 | 1330 | 621.1 |
| 77 | 0.01046 | 0.03904 | 1.002 | 77.05 | 1330 | 621.8 |
| 78 | 0.01029 | 0.03909 | 1.001 | 77 | 1330 | 621.9 |
| 79 | 0.01014 | 0.03901 | 1.006 | 77.4 | 1330 | 622.1 |
| 80 | 0.01005 | 0.03929 | 1.003 | 77.14 | 1330 | 622.3 |
| 81 | 0.00992 | 0.03925 | 1 | 76.94 | 1330 | 622.5 |
| 82 | 0.00978 | 0.03932 | 1.007 | 77.47 | 1330 | 622.8 |
| 83 | 0.00982 | 0.03968 | 1.007 | 77.48 | 1330 | 623 |
| 84 | 0.00982 | 0.03936 | 1.007 | 77.49 | 1330 | 623.2 |
| 85 | 0.00978 | 0.03930 | 1.007 | 77.5 | 1330 | 623.4 |
| 86 | 0.00962 | 0.03961 | 1.019 | 78.4 | 1330 | 623.6 |
| 87 | 0.00953 | 0.03939 | 1.004 | 77.24 | 1330 | 623.8 |
| 88 | 0.00947 | 0.03928 | 1.007 | 77.44 | 1330 | 624 |
| 89 | 0.00950 | 0.03948 | 1.018 | 78.32 | 1330 | 624.2 |
| 90 | 0.00944 | 0.03909 | 1.018 | 78.3 | 1330 | 624.4 |
| 91 | 0.00943 | 0.03945 | 1.026 | 78.92 | 1330 | 624.6 |
| 92 | 0.00935 | 0.03950 | 1.007 | 77.47 | 1330 | 624.8 |
| 93 | 0.00928 | 0.03939 | 0.9888 | 76.06 | 1330 | 625.1 |
| 94 | 0.00922 | 0.03910 | 1.013 | 77.91 | 1330 | 625.3 |
| 95 | 0.00917 | 0.03931 | 1.001 | 76.98 | 1330 | 625.5 |
| 96 | 0.00921 | 0.03934 | 1.013 | 77.91 | 1330 | 625.7 |
| 97 | 0.00916 | 0.03950 | 1.019 | 78.38 | 1330 | 626 |
| 98 | 0.00906 | 0.03947 | 1.009 | 77.6 | 1330 | 626.1 |
| 99 | 0.00900 | 0.03976 | 1.014 | 78 | 1330 | 626.3 |
| 100 | 0.00895 | 0.03952 | 1.02 | 78.42 | 1330 | 626.6 |
| 101 | 0.00893 | 0.03939 | 0.9992 | 76.86 | 1330 | 626.8 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03546316866412015,
      "best_epoch": 41,
      "val": {
        "KL": 0.03546316868300365,
        "MAE": 0.009485122711032,
        "MSE": 0.0002258789027770803,
        "RMSE": 0.01502926820497526,
        "SpearmanR": 0.9421195597796488,
        "Wasserstein": 0.4080106801265977,
        "KSstat": 0.28710353081986834,
        "KL_batchmean_rows": 0.03546316866412015
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.038880406749697984,
        "MAE": 0.009712829660171143,
        "MSE": 0.0002528165419640468,
        "RMSE": 0.015900205720808986,
        "SpearmanR": 0.9308038293603196,
        "Wasserstein": 0.42815883251383113,
        "KSstat": 0.27946347549909256,
        "KL_batchmean_rows": 0.038880406573359706
      }
    }
  },
  "epochs_run": 101,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s42",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s42/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s42/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s42/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c8_h128_l3_do0] intra_H1 10f seed 42: raw val 0.03546@ep41 test 0.03888 | run 101/300 ep, stop=early_stop, cap_binding=False, primary=raw

