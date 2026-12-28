# Run fp_stack_intra_H1_bil128c8l3_t33_10f_s43

- **created_at:** 2026-12-28T22:20:40+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm10f: bil128c8l3_t33 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 954384, "params_trainable": 954384, "family": "stack", "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "lr": 0.0007581837818173038, "weight_decay": 0.00032721966395480966, "grad_clip": 1.0, "lam": 0.007655964010801867, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 43, "val_only": false}`
- seed: 43
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":8,"hidden":128,"layers":3,"dropout":0.0}' --lr 0.0007581837818173038 --weight_decay 0.00032721966395480966 --lam 0.007655964010801867 --epochs 300 --patience 60 --seed 43 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil128c8l3_t33_10f_s43 --tags h1 stack final extended confirm10f --objective 'Stack residual confirm10f: bil128c8l3_t33 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 121.27880716323853 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 622 MB; peak mps_driver 1346 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.15, "used_gb": 7.07, "percent": 55.3}, "epoch_sec_median": 1.0087358951568604, "steps_per_epoch": 13, "peak_rss_mb": 621.8, "peak_mps_driver_mb": 1346.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02785 | 0.03686 | 1.228 | 94.49 | 1346 | 586.9 |
| 2 | 0.02743 | 0.03689 | 1.008 | 77.57 | 1346 | 593 |
| 3 | 0.02717 | 0.03693 | 1.007 | 77.49 | 1346 | 593.5 |
| 4 | 0.02700 | 0.03697 | 1.014 | 77.98 | 1330 | 595.1 |
| 5 | 0.02691 | 0.03660 | 0.9992 | 76.86 | 1330 | 595.9 |
| 6 | 0.02673 | 0.03681 | 1 | 76.95 | 1330 | 597 |
| 7 | 0.02664 | 0.03631 | 1.019 | 78.4 | 1330 | 597.6 |
| 8 | 0.02665 | 0.03697 | 0.9998 | 76.91 | 1330 | 597.8 |
| 9 | 0.02669 | 0.03653 | 1.006 | 77.38 | 1330 | 598.4 |
| 10 | 0.02650 | 0.03664 | 1.002 | 77.05 | 1330 | 599 |
| 11 | 0.02648 | 0.03657 | 1.013 | 77.95 | 1330 | 599.7 |
| 12 | 0.02644 | 0.03655 | 1.009 | 77.65 | 1330 | 600.8 |
| 13 | 0.02611 | 0.03648 | 1.019 | 78.39 | 1330 | 601 |
| 14 | 0.02611 | 0.03666 | 1 | 76.95 | 1330 | 601.2 |
| 15 | 0.02592 | 0.03679 | 1.001 | 77 | 1330 | 601.4 |
| 16 | 0.02613 | 0.03604 | 1.003 | 77.17 | 1330 | 601.5 |
| 17 | 0.02599 | 0.03611 | 1.009 | 77.58 | 1330 | 601.8 |
| 18 | 0.02581 | 0.03627 | 1.017 | 78.24 | 1330 | 603.5 |
| 19 | 0.02568 | 0.03629 | 0.9978 | 76.76 | 1330 | 603.7 |
| 20 | 0.02601 | 0.03607 | 1.021 | 78.5 | 1330 | 603.8 |
| 21 | 0.02573 | 0.03658 | 1.011 | 77.77 | 1330 | 604 |
| 22 | 0.02539 | 0.03598 | 1.001 | 76.97 | 1330 | 604.2 |
| 23 | 0.02554 | 0.03652 | 1.024 | 78.78 | 1330 | 604.5 |
| 24 | 0.02516 | 0.03665 | 0.9951 | 76.54 | 1330 | 604.7 |
| 25 | 0.02510 | 0.03663 | 1.023 | 78.72 | 1330 | 604.9 |
| 26 | 0.02505 | 0.03659 | 1.016 | 78.19 | 1330 | 605.1 |
| 27 | 0.02487 | 0.03713 | 1.008 | 77.53 | 1330 | 605.9 |
| 28 | 0.02464 | 0.03608 | 1.012 | 77.87 | 1330 | 606 |
| 29 | 0.02426 | 0.03591 | 1.01 | 77.68 | 1330 | 606.2 |
| 30 | 0.02420 | 0.03705 | 1.01 | 77.66 | 1330 | 606.4 |
| 31 | 0.02411 | 0.03716 | 1.015 | 78.11 | 1330 | 606.6 |
| 32 | 0.02395 | 0.03641 | 1.006 | 77.38 | 1330 | 606.8 |
| 33 | 0.02348 | 0.03688 | 1.012 | 77.84 | 1330 | 606.9 |
| 34 | 0.02345 | 0.03694 | 1.007 | 77.46 | 1330 | 607.1 |
| 35 | 0.02312 | 0.03641 | 1 | 76.95 | 1330 | 607.2 |
| 36 | 0.02397 | 0.03644 | 1.011 | 77.74 | 1330 | 607.5 |
| 37 | 0.02382 | 0.03582 | 1.013 | 77.9 | 1330 | 607.9 |
| 38 | 0.02283 | 0.03633 | 1.029 | 79.16 | 1330 | 608 |
| 39 | 0.02228 | 0.03688 | 1.017 | 78.24 | 1330 | 608.2 |
| 40 | 0.02223 | 0.03671 | 0.9971 | 76.7 | 1330 | 608.4 |
| 41 | 0.02195 | 0.03722 | 1.016 | 78.19 | 1330 | 608.5 |
| 42 | 0.02125 | 0.03648 | 1.014 | 78.03 | 1330 | 608.7 |
| 43 | 0.02101 | 0.03683 | 1.001 | 77.01 | 1330 | 609 |
| 44 | 0.02049 | 0.03717 | 0.9917 | 76.28 | 1330 | 609.2 |
| 45 | 0.01980 | 0.03715 | 1.009 | 77.59 | 1330 | 609.4 |
| 46 | 0.01952 | 0.03735 | 1.018 | 78.29 | 1330 | 609.6 |
| 47 | 0.01900 | 0.03748 | 1.009 | 77.6 | 1330 | 609.8 |
| 48 | 0.01836 | 0.03799 | 1.013 | 77.93 | 1330 | 609.9 |
| 49 | 0.01786 | 0.03867 | 1.002 | 77.08 | 1330 | 610.5 |
| 50 | 0.01814 | 0.03820 | 0.9988 | 76.83 | 1330 | 610.6 |
| 51 | 0.01731 | 0.03821 | 0.9986 | 76.81 | 1330 | 611.3 |
| 52 | 0.01685 | 0.03830 | 1.013 | 77.92 | 1330 | 611.5 |
| 53 | 0.01641 | 0.03832 | 1.007 | 77.42 | 1330 | 611.7 |
| 54 | 0.01584 | 0.03830 | 1.009 | 77.6 | 1330 | 611.9 |
| 55 | 0.01526 | 0.03805 | 1.003 | 77.18 | 1330 | 612 |
| 56 | 0.01468 | 0.03889 | 1.014 | 78 | 1330 | 612.5 |
| 57 | 0.01436 | 0.03920 | 1.001 | 76.99 | 1330 | 612.8 |
| 58 | 0.01397 | 0.03914 | 1.012 | 77.87 | 1330 | 612.9 |
| 59 | 0.01369 | 0.03881 | 1.017 | 78.2 | 1330 | 613.1 |
| 60 | 0.01345 | 0.03924 | 0.9969 | 76.68 | 1330 | 613.4 |
| 61 | 0.01308 | 0.03960 | 1.012 | 77.84 | 1330 | 613.6 |
| 62 | 0.01294 | 0.03883 | 0.9977 | 76.74 | 1330 | 613.7 |
| 63 | 0.01270 | 0.03913 | 1.027 | 79.03 | 1330 | 613.9 |
| 64 | 0.01236 | 0.03891 | 1.024 | 78.77 | 1330 | 614.1 |
| 65 | 0.01221 | 0.03983 | 1.025 | 78.85 | 1330 | 614.3 |
| 66 | 0.01221 | 0.03917 | 0.9967 | 76.67 | 1330 | 614.5 |
| 67 | 0.01193 | 0.03971 | 1.015 | 78.04 | 1330 | 615 |
| 68 | 0.01165 | 0.03938 | 1.02 | 78.48 | 1330 | 615.2 |
| 69 | 0.01141 | 0.03992 | 1.006 | 77.39 | 1330 | 615.5 |
| 70 | 0.01123 | 0.03977 | 0.9971 | 76.7 | 1330 | 615.6 |
| 71 | 0.01115 | 0.03991 | 1.01 | 77.66 | 1330 | 615.9 |
| 72 | 0.01104 | 0.03910 | 0.9888 | 76.06 | 1330 | 616 |
| 73 | 0.01084 | 0.03966 | 0.9982 | 76.78 | 1330 | 616.5 |
| 74 | 0.01065 | 0.03991 | 1.012 | 77.88 | 1330 | 616.7 |
| 75 | 0.01059 | 0.03956 | 0.9983 | 76.79 | 1330 | 616.9 |
| 76 | 0.01047 | 0.03983 | 1.006 | 77.38 | 1330 | 617.1 |
| 77 | 0.01042 | 0.03982 | 0.9969 | 76.68 | 1330 | 617.3 |
| 78 | 0.01034 | 0.03938 | 1.017 | 78.21 | 1330 | 617.5 |
| 79 | 0.01044 | 0.03956 | 1.003 | 77.19 | 1330 | 617.7 |
| 80 | 0.01030 | 0.04008 | 1.017 | 78.24 | 1330 | 618.1 |
| 81 | 0.01014 | 0.03951 | 1.014 | 77.97 | 1330 | 618.2 |
| 82 | 0.01006 | 0.03979 | 0.9958 | 76.6 | 1330 | 618.4 |
| 83 | 0.00995 | 0.03950 | 1.003 | 77.19 | 1330 | 618.6 |
| 84 | 0.00985 | 0.03971 | 1.011 | 77.75 | 1330 | 618.8 |
| 85 | 0.00977 | 0.03976 | 1.01 | 77.72 | 1330 | 619.1 |
| 86 | 0.00973 | 0.04001 | 1.026 | 78.91 | 1330 | 619.2 |
| 87 | 0.00963 | 0.03978 | 1.011 | 77.75 | 1330 | 619.4 |
| 88 | 0.00957 | 0.03972 | 1.006 | 77.35 | 1330 | 619.7 |
| 89 | 0.00956 | 0.03979 | 1.009 | 77.61 | 1330 | 619.8 |
| 90 | 0.00951 | 0.04021 | 1.004 | 77.21 | 1330 | 620.1 |
| 91 | 0.00942 | 0.03938 | 1 | 76.95 | 1330 | 620.3 |
| 92 | 0.00939 | 0.03983 | 1.018 | 78.32 | 1330 | 620.5 |
| 93 | 0.00933 | 0.03978 | 1.007 | 77.43 | 1330 | 620.8 |
| 94 | 0.00927 | 0.03986 | 1.006 | 77.41 | 1330 | 620.9 |
| 95 | 0.00922 | 0.04027 | 1.018 | 78.34 | 1330 | 621.1 |
| 96 | 0.00915 | 0.03974 | 0.9966 | 76.66 | 1330 | 621.3 |
| 97 | 0.00912 | 0.04008 | 0.9661 | 74.32 | 1330 | 621.8 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03581685496020596,
      "best_epoch": 37,
      "val": {
        "KL": 0.035816854979971995,
        "MAE": 0.009501518159833891,
        "MSE": 0.00022792924177916215,
        "RMSE": 0.015097325649901116,
        "SpearmanR": 0.9412885752568331,
        "Wasserstein": 0.40940446749578374,
        "KSstat": 0.2873840514661879,
        "KL_batchmean_rows": 0.03581685496020596
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.0372782682365769,
        "MAE": 0.009537228062798764,
        "MSE": 0.00024010520779460344,
        "RMSE": 0.015495328579756011,
        "SpearmanR": 0.9325799373001377,
        "Wasserstein": 0.42237815080703034,
        "KSstat": 0.2797186932849365,
        "KL_batchmean_rows": 0.03727826806495462
      }
    }
  },
  "epochs_run": 97,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s43",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s43/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s43/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s43/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c8_h128_l3_do0] intra_H1 10f seed 43: raw val 0.03582@ep37 test 0.03728 | run 97/300 ep, stop=early_stop, cap_binding=False, primary=raw

