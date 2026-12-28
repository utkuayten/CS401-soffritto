# Run fp_stack_intra_H1_bil128c8l3_t33_10f_s44

- **created_at:** 2026-12-28T22:23:02+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm10f: bil128c8l3_t33 (10f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 954384, "params_trainable": 954384, "family": "stack", "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 8, "hidden": 128, "layers": 3, "dropout": 0.0}, "lr": 0.0007581837818173038, "weight_decay": 0.00032721966395480966, "grad_clip": 1.0, "lam": 0.007655964010801867, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 44, "val_only": false}`
- seed: 44
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":8,"hidden":128,"layers":3,"dropout":0.0}' --lr 0.0007581837818173038 --weight_decay 0.00032721966395480966 --lam 0.007655964010801867 --epochs 300 --patience 60 --seed 44 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil128c8l3_t33_10f_s44 --tags h1 stack final extended confirm10f --objective 'Stack residual confirm10f: bil128c8l3_t33 (10f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 140.2436101436615 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 629 MB; peak mps_driver 1346 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.22, "used_gb": 7.0, "percent": 54.9}, "epoch_sec_median": 1.6584761142730713, "steps_per_epoch": 13, "peak_rss_mb": 628.8, "peak_mps_driver_mb": 1346.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02782 | 0.03690 | 1.254 | 96.48 | 1346 | 591.9 |
| 2 | 0.02738 | 0.03689 | 1.716 | 132 | 1346 | 598.7 |
| 3 | 0.02710 | 0.03633 | 1.811 | 139.3 | 1330 | 600.8 |
| 4 | 0.02720 | 0.03660 | 1.735 | 133.4 | 1330 | 601.4 |
| 5 | 0.02687 | 0.03667 | 1.817 | 139.7 | 1330 | 602 |
| 6 | 0.02696 | 0.03639 | 1.734 | 133.4 | 1330 | 602.5 |
| 7 | 0.02681 | 0.03635 | 1.688 | 129.8 | 1330 | 602.7 |
| 8 | 0.02698 | 0.03666 | 1.73 | 133.1 | 1330 | 602.9 |
| 9 | 0.02675 | 0.03663 | 1.742 | 134 | 1330 | 603.1 |
| 10 | 0.02660 | 0.03633 | 1.801 | 138.5 | 1330 | 603.3 |
| 11 | 0.02635 | 0.03666 | 1.658 | 127.6 | 1330 | 603.5 |
| 12 | 0.02657 | 0.03641 | 1.737 | 133.6 | 1330 | 603.8 |
| 13 | 0.02647 | 0.03682 | 1.76 | 135.4 | 1330 | 603.9 |
| 14 | 0.02628 | 0.03654 | 1.765 | 135.8 | 1330 | 604 |
| 15 | 0.02615 | 0.03623 | 0.8655 | 66.58 | 1330 | 604.9 |
| 16 | 0.02619 | 0.03621 | 0.8517 | 65.52 | 1330 | 605.2 |
| 17 | 0.02609 | 0.03618 | 0.8723 | 67.1 | 1330 | 605.6 |
| 18 | 0.02597 | 0.03624 | 0.853 | 65.61 | 1330 | 606.3 |
| 19 | 0.02574 | 0.03615 | 0.8389 | 64.53 | 1330 | 607.2 |
| 20 | 0.02573 | 0.03601 | 0.8439 | 64.92 | 1330 | 608.6 |
| 21 | 0.02595 | 0.03632 | 0.9468 | 72.83 | 1330 | 610.6 |
| 22 | 0.02559 | 0.03590 | 0.8511 | 65.47 | 1330 | 611.2 |
| 23 | 0.02526 | 0.03617 | 0.8873 | 68.25 | 1330 | 611.7 |
| 24 | 0.02535 | 0.03630 | 1.719 | 132.3 | 1330 | 611.9 |
| 25 | 0.02538 | 0.03640 | 1.771 | 136.2 | 1330 | 612.2 |
| 26 | 0.02522 | 0.03614 | 1.82 | 140 | 1330 | 612.6 |
| 27 | 0.02491 | 0.03685 | 1.727 | 132.8 | 1330 | 612.8 |
| 28 | 0.02521 | 0.03602 | 1.817 | 139.8 | 1330 | 613 |
| 29 | 0.02480 | 0.03646 | 1.658 | 127.6 | 1330 | 613.4 |
| 30 | 0.02457 | 0.03597 | 1.77 | 136.1 | 1330 | 613.6 |
| 31 | 0.02424 | 0.03673 | 1.747 | 134.4 | 1330 | 614.2 |
| 32 | 0.02414 | 0.03658 | 1.821 | 140.1 | 1330 | 614.4 |
| 33 | 0.02392 | 0.03641 | 1.826 | 140.5 | 1330 | 614.6 |
| 34 | 0.02352 | 0.03653 | 1.731 | 133.2 | 1330 | 614.8 |
| 35 | 0.02342 | 0.03774 | 1.809 | 139.2 | 1330 | 615.3 |
| 36 | 0.02331 | 0.03754 | 1.744 | 134.1 | 1330 | 615.6 |
| 37 | 0.02331 | 0.03645 | 1.789 | 137.6 | 1330 | 615.8 |
| 38 | 0.02285 | 0.03742 | 1.81 | 139.3 | 1330 | 616.3 |
| 39 | 0.02230 | 0.03657 | 1.756 | 135.1 | 1330 | 616.5 |
| 40 | 0.02186 | 0.03655 | 0.9085 | 69.88 | 1330 | 616.6 |
| 41 | 0.02127 | 0.03690 | 0.8439 | 64.92 | 1330 | 616.9 |
| 42 | 0.02084 | 0.03716 | 0.8577 | 65.97 | 1330 | 617.1 |
| 43 | 0.02076 | 0.03712 | 0.8499 | 65.38 | 1330 | 617.3 |
| 44 | 0.02026 | 0.03704 | 0.848 | 65.23 | 1330 | 617.5 |
| 45 | 0.01958 | 0.03738 | 0.8457 | 65.05 | 1330 | 617.8 |
| 46 | 0.01899 | 0.03663 | 0.9006 | 69.28 | 1330 | 618.2 |
| 47 | 0.01861 | 0.03861 | 0.8538 | 65.68 | 1330 | 618.5 |
| 48 | 0.01825 | 0.03815 | 0.8627 | 66.36 | 1330 | 618.7 |
| 49 | 0.01760 | 0.03726 | 1.704 | 131.1 | 1330 | 618.8 |
| 50 | 0.01706 | 0.03829 | 1.817 | 139.8 | 1330 | 619.2 |
| 51 | 0.01638 | 0.03820 | 1.702 | 131 | 1330 | 619.3 |
| 52 | 0.01615 | 0.03791 | 1.756 | 135.1 | 1330 | 619.4 |
| 53 | 0.01572 | 0.03822 | 1.77 | 136.1 | 1330 | 619.7 |
| 54 | 0.01561 | 0.03827 | 1.748 | 134.4 | 1330 | 619.9 |
| 55 | 0.01503 | 0.03817 | 1.85 | 142.3 | 1330 | 622.2 |
| 56 | 0.01468 | 0.03862 | 1.722 | 132.4 | 1330 | 623.1 |
| 57 | 0.01447 | 0.03844 | 1.833 | 141 | 1330 | 623.4 |
| 58 | 0.01407 | 0.03778 | 1.776 | 136.6 | 1330 | 623.5 |
| 59 | 0.01402 | 0.03850 | 1.766 | 135.9 | 1330 | 623.7 |
| 60 | 0.01341 | 0.03841 | 1.747 | 134.4 | 1330 | 623.9 |
| 61 | 0.01311 | 0.03895 | 1.672 | 128.6 | 1330 | 624.1 |
| 62 | 0.01268 | 0.03829 | 1.628 | 125.2 | 1330 | 624.4 |
| 63 | 0.01230 | 0.03913 | 0.8397 | 64.59 | 1330 | 624.5 |
| 64 | 0.01202 | 0.03868 | 0.835 | 64.23 | 1330 | 624.8 |
| 65 | 0.01182 | 0.03849 | 0.8409 | 64.68 | 1330 | 624.9 |
| 66 | 0.01161 | 0.03905 | 0.8417 | 64.74 | 1330 | 625.1 |
| 67 | 0.01146 | 0.03912 | 0.8429 | 64.84 | 1330 | 625.3 |
| 68 | 0.01121 | 0.03898 | 0.8596 | 66.13 | 1330 | 625.5 |
| 69 | 0.01101 | 0.03875 | 0.976 | 75.07 | 1330 | 625.8 |
| 70 | 0.01091 | 0.03891 | 0.8609 | 66.23 | 1330 | 625.9 |
| 71 | 0.01076 | 0.03875 | 0.9024 | 69.42 | 1330 | 626.2 |
| 72 | 0.01071 | 0.03918 | 1.221 | 93.95 | 1330 | 626.4 |
| 73 | 0.01057 | 0.03961 | 1.229 | 94.53 | 1330 | 626.7 |
| 74 | 0.01050 | 0.03922 | 1.203 | 92.55 | 1330 | 626.9 |
| 75 | 0.01036 | 0.03957 | 1.224 | 94.19 | 1330 | 627 |
| 76 | 0.01028 | 0.03907 | 1.204 | 92.62 | 1330 | 627.5 |
| 77 | 0.01026 | 0.03925 | 1.206 | 92.79 | 1330 | 627.8 |
| 78 | 0.01009 | 0.03965 | 1.202 | 92.44 | 1330 | 628 |
| 79 | 0.01002 | 0.03911 | 1.19 | 91.55 | 1330 | 628.2 |
| 80 | 0.00998 | 0.03940 | 1.217 | 93.62 | 1330 | 628.3 |
| 81 | 0.00994 | 0.03975 | 1.083 | 83.3 | 1330 | 628.6 |
| 82 | 0.00986 | 0.03937 | 0.8336 | 64.12 | 1330 | 628.8 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03590073043760544,
      "best_epoch": 22,
      "val": {
        "KL": 0.035900730455195415,
        "MAE": 0.00953221522145813,
        "MSE": 0.0002272636362630906,
        "RMSE": 0.015075265711193636,
        "SpearmanR": 0.942084072364647,
        "Wasserstein": 0.41096647744511017,
        "KSstat": 0.286897815679234,
        "KL_batchmean_rows": 0.03590073043760544
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03659778363151542,
        "MAE": 0.009424352523927015,
        "MSE": 0.0002318169485723618,
        "RMSE": 0.015225536068472656,
        "SpearmanR": 0.9324389661541163,
        "Wasserstein": 0.4185464305108996,
        "KSstat": 0.2793216878402904,
        "KL_batchmean_rows": 0.036597783458401416
      }
    }
  },
  "epochs_run": 82,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s44",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s44/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s44/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s44/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil128c8l3_t33_10f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c8_h128_l3_do0] intra_H1 10f seed 44: raw val 0.03590@ep22 test 0.03660 | run 82/300 ep, stop=early_stop, cap_binding=False, primary=raw

