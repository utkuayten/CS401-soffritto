# Run fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42

- **created_at:** 2026-12-28T22:18:10+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: conv64c8l3_oldfinal (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 50192, "params_trainable": 50192, "family": "stack", "model_config": {"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0}, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "grad_clip": 1.0, "lam": 0.02836913478687428, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 42, "val_only": false}`
- seed: 42
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"conv","context":8,"hidden":64,"layers":3,"dropout":0.0}' --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 300 --patience 60 --seed 42 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: conv64c8l3_oldfinal (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 19.46099090576172 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 634 MB; peak mps_driver 160 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.03, "used_gb": 6.17, "percent": 49.8}, "epoch_sec_median": 0.1398320198059082, "steps_per_epoch": 13, "peak_rss_mb": 634.5, "peak_mps_driver_mb": 160.0}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02791 | 0.03679 | 0.4287 | 32.98 | 160 | 615.3 |
| 2 | 0.02761 | 0.03655 | 0.1367 | 10.51 | 160 | 616.6 |
| 3 | 0.02731 | 0.03676 | 0.1398 | 10.76 | 160 | 618.1 |
| 4 | 0.02734 | 0.03692 | 0.1356 | 10.43 | 160 | 618.7 |
| 5 | 0.02725 | 0.03651 | 0.1345 | 10.34 | 160 | 620 |
| 6 | 0.02715 | 0.03652 | 0.1387 | 10.67 | 160 | 620.3 |
| 7 | 0.02703 | 0.03699 | 0.1347 | 10.36 | 160 | 620.4 |
| 8 | 0.02713 | 0.03680 | 0.134 | 10.31 | 160 | 620.7 |
| 9 | 0.02698 | 0.03658 | 0.1352 | 10.4 | 160 | 622 |
| 10 | 0.02710 | 0.03719 | 0.1576 | 12.12 | 160 | 622.6 |
| 11 | 0.02702 | 0.03650 | 0.1313 | 10.1 | 160 | 623.1 |
| 12 | 0.02681 | 0.03644 | 0.1385 | 10.66 | 160 | 623.3 |
| 13 | 0.02685 | 0.03643 | 0.1331 | 10.24 | 160 | 623.4 |
| 14 | 0.02680 | 0.03666 | 0.1311 | 10.08 | 160 | 623.5 |
| 15 | 0.02682 | 0.03657 | 0.1454 | 11.19 | 160 | 623.7 |
| 16 | 0.02674 | 0.03647 | 0.1351 | 10.39 | 160 | 623.8 |
| 17 | 0.02671 | 0.03656 | 0.1365 | 10.5 | 160 | 624 |
| 18 | 0.02671 | 0.03625 | 0.1357 | 10.44 | 160 | 624.1 |
| 19 | 0.02671 | 0.03637 | 0.1415 | 10.88 | 160 | 624.2 |
| 20 | 0.02671 | 0.03652 | 0.1381 | 10.62 | 160 | 624.3 |
| 21 | 0.02677 | 0.03657 | 0.1338 | 10.29 | 160 | 625 |
| 22 | 0.02669 | 0.03649 | 0.1321 | 10.16 | 160 | 625.2 |
| 23 | 0.02660 | 0.03681 | 0.1343 | 10.33 | 160 | 625.4 |
| 24 | 0.02669 | 0.03648 | 0.1398 | 10.76 | 160 | 625.4 |
| 25 | 0.02656 | 0.03635 | 0.1461 | 11.24 | 160 | 625.7 |
| 26 | 0.02647 | 0.03642 | 0.14 | 10.77 | 160 | 625.9 |
| 27 | 0.02645 | 0.03603 | 0.1411 | 10.85 | 160 | 626 |
| 28 | 0.02649 | 0.03621 | 0.1414 | 10.88 | 160 | 626.2 |
| 29 | 0.02649 | 0.03656 | 0.1385 | 10.66 | 160 | 626.3 |
| 30 | 0.02642 | 0.03655 | 0.1406 | 10.81 | 100 | 626.4 |
| 31 | 0.02634 | 0.03631 | 0.1362 | 10.48 | 100 | 626.5 |
| 32 | 0.02632 | 0.03621 | 0.1384 | 10.65 | 100 | 626.7 |
| 33 | 0.02619 | 0.03630 | 0.1395 | 10.73 | 100 | 626.8 |
| 34 | 0.02612 | 0.03639 | 0.142 | 10.93 | 100 | 627 |
| 35 | 0.02616 | 0.03675 | 0.1398 | 10.75 | 100 | 627 |
| 36 | 0.02620 | 0.03650 | 0.1407 | 10.82 | 100 | 627.2 |
| 37 | 0.02606 | 0.03643 | 0.1412 | 10.86 | 100 | 627.3 |
| 38 | 0.02607 | 0.03673 | 0.1392 | 10.71 | 100 | 627.5 |
| 39 | 0.02612 | 0.03620 | 0.1451 | 11.16 | 100 | 627.6 |
| 40 | 0.02603 | 0.03622 | 0.1379 | 10.61 | 100 | 627.7 |
| 41 | 0.02603 | 0.03633 | 0.1348 | 10.37 | 100 | 627.9 |
| 42 | 0.02636 | 0.03657 | 0.1349 | 10.38 | 100 | 628.1 |
| 43 | 0.02622 | 0.03675 | 0.1345 | 10.35 | 100 | 628.2 |
| 44 | 0.02600 | 0.03696 | 0.138 | 10.62 | 100 | 628.4 |
| 45 | 0.02625 | 0.03659 | 0.1404 | 10.8 | 100 | 628.5 |
| 46 | 0.02603 | 0.03658 | 0.1331 | 10.24 | 100 | 628.7 |
| 47 | 0.02592 | 0.03653 | 0.1304 | 10.03 | 100 | 628.8 |
| 48 | 0.02572 | 0.03663 | 0.1382 | 10.63 | 100 | 628.9 |
| 49 | 0.02588 | 0.03645 | 0.1416 | 10.89 | 100 | 629 |
| 50 | 0.02570 | 0.03657 | 0.1358 | 10.44 | 100 | 629.1 |
| 51 | 0.02564 | 0.03654 | 0.1303 | 10.02 | 100 | 629.2 |
| 52 | 0.02563 | 0.03638 | 0.1387 | 10.67 | 100 | 629.5 |
| 53 | 0.02558 | 0.03626 | 0.1371 | 10.54 | 100 | 629.6 |
| 54 | 0.02552 | 0.03666 | 0.1309 | 10.07 | 100 | 629.8 |
| 55 | 0.02545 | 0.03657 | 0.1403 | 10.79 | 100 | 629.9 |
| 56 | 0.02548 | 0.03666 | 0.136 | 10.46 | 100 | 630.1 |
| 57 | 0.02552 | 0.03660 | 0.1371 | 10.55 | 100 | 630.2 |
| 58 | 0.02527 | 0.03667 | 0.1385 | 10.65 | 100 | 630.4 |
| 59 | 0.02535 | 0.03660 | 0.1358 | 10.45 | 100 | 630.5 |
| 60 | 0.02503 | 0.03658 | 0.1345 | 10.34 | 100 | 630.7 |
| 61 | 0.02496 | 0.03671 | 0.1423 | 10.95 | 100 | 630.8 |
| 62 | 0.02494 | 0.03663 | 0.1423 | 10.95 | 100 | 630.9 |
| 63 | 0.02493 | 0.03659 | 0.1467 | 11.29 | 100 | 631 |
| 64 | 0.02512 | 0.03679 | 0.1405 | 10.81 | 100 | 631.1 |
| 65 | 0.02498 | 0.03649 | 0.144 | 11.07 | 100 | 631.2 |
| 66 | 0.02477 | 0.03667 | 0.1418 | 10.91 | 100 | 631.5 |
| 67 | 0.02466 | 0.03678 | 0.1391 | 10.7 | 100 | 631.6 |
| 68 | 0.02471 | 0.03688 | 0.1414 | 10.88 | 100 | 631.8 |
| 69 | 0.02456 | 0.03662 | 0.1444 | 11.11 | 100 | 631.9 |
| 70 | 0.02458 | 0.03647 | 0.1458 | 11.22 | 100 | 632 |
| 71 | 0.02449 | 0.03623 | 0.1418 | 10.91 | 100 | 632.2 |
| 72 | 0.02439 | 0.03643 | 0.1435 | 11.04 | 100 | 632.3 |
| 73 | 0.02435 | 0.03691 | 0.1431 | 11 | 100 | 632.4 |
| 74 | 0.02445 | 0.03627 | 0.1459 | 11.22 | 100 | 632.5 |
| 75 | 0.02420 | 0.03657 | 0.1442 | 11.09 | 100 | 632.6 |
| 76 | 0.02393 | 0.03635 | 0.1451 | 11.16 | 100 | 632.8 |
| 77 | 0.02419 | 0.03655 | 0.1448 | 11.14 | 100 | 632.9 |
| 78 | 0.02399 | 0.03651 | 0.1445 | 11.11 | 100 | 633.1 |
| 79 | 0.02378 | 0.03664 | 0.1473 | 11.33 | 100 | 633.3 |
| 80 | 0.02396 | 0.03629 | 0.1464 | 11.26 | 100 | 633.4 |
| 81 | 0.02373 | 0.03636 | 0.1449 | 11.15 | 100 | 633.6 |
| 82 | 0.02370 | 0.03627 | 0.1404 | 10.8 | 100 | 633.7 |
| 83 | 0.02372 | 0.03657 | 0.1459 | 11.22 | 100 | 633.9 |
| 84 | 0.02402 | 0.03650 | 0.1433 | 11.02 | 100 | 634 |
| 85 | 0.02397 | 0.03667 | 0.145 | 11.15 | 100 | 634.1 |
| 86 | 0.02342 | 0.03675 | 0.1445 | 11.12 | 100 | 634.3 |
| 87 | 0.02339 | 0.03658 | 0.1437 | 11.05 | 100 | 634.5 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "val": {
        "KL": 0.03602767048386368,
        "MAE": 0.009556632997721297,
        "MSE": 0.0002261778245040935,
        "RMSE": 0.015039209570455939,
        "SpearmanR": 0.9417070520015609,
        "Wasserstein": 0.41361047580810073,
        "KSstat": 0.2872718432076601,
        "KL_batchmean_rows": 0.03602767046533092
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03762947102727569,
        "MAE": 0.009486572668924501,
        "MSE": 0.00023868339326935318,
        "RMSE": 0.015449381646828237,
        "SpearmanR": 0.9316929161519493,
        "Wasserstein": 0.423532341716642,
        "KSstat": 0.279491833030853,
        "KL_batchmean_rows": 0.03762947085579823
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_conv64c8l3_oldfinal_9f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[conv_c8_h64_l3_do0] intra_H1 9f seed 42: raw val 0.03603@ep27 test 0.03763 | run 87/300 ep, stop=early_stop, cap_binding=False, primary=raw

