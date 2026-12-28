# Run fp_stack_intra_H1_bil64c4l2_t34_9f_s44

- **created_at:** 2026-12-28T22:15:44+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual confirm9f: bil64c4l2_t34 (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 147984, "params_trainable": 147984, "family": "stack", "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "grad_clip": 1.0, "lam": 0.008769668637784785, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 44, "val_only": false}`
- seed: 44
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"bilstm","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.0004129306646244419 --weight_decay 0.0015885793163931549 --lam 0.008769668637784785 --epochs 300 --patience 60 --seed 44 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil64c4l2_t34_9f_s44 --tags h1 stack final extended confirm9f --objective 'Stack residual confirm9f: bil64c4l2_t34 (9f, seed 44), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 47.06703996658325 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 599 MB; peak mps_driver 194 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.05, "used_gb": 6.15, "percent": 49.7}, "epoch_sec_median": 0.49825286865234375, "steps_per_epoch": 13, "peak_rss_mb": 599.1, "peak_mps_driver_mb": 194.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02790 | 0.03678 | 0.706 | 54.3 | 194.5 | 577.3 |
| 2 | 0.02748 | 0.03679 | 0.5029 | 38.68 | 194.5 | 581.3 |
| 3 | 0.02731 | 0.03674 | 0.5023 | 38.64 | 194.5 | 581.9 |
| 4 | 0.02718 | 0.03657 | 0.4988 | 38.37 | 194.5 | 582 |
| 5 | 0.02701 | 0.03668 | 0.5011 | 38.55 | 194.5 | 582.5 |
| 6 | 0.02701 | 0.03647 | 0.4993 | 38.41 | 194.5 | 582.6 |
| 7 | 0.02693 | 0.03649 | 0.4402 | 33.86 | 194.5 | 583.7 |
| 8 | 0.02695 | 0.03642 | 0.44 | 33.85 | 170.5 | 583.9 |
| 9 | 0.02687 | 0.03676 | 0.4909 | 37.76 | 170.5 | 585 |
| 10 | 0.02679 | 0.03655 | 0.4501 | 34.62 | 170.5 | 585.4 |
| 11 | 0.02670 | 0.03671 | 0.4757 | 36.59 | 170.5 | 585.6 |
| 12 | 0.02672 | 0.03675 | 0.4491 | 34.54 | 170.5 | 585.8 |
| 13 | 0.02666 | 0.03671 | 0.4392 | 33.78 | 170.5 | 585.9 |
| 14 | 0.02654 | 0.03698 | 0.4853 | 37.33 | 170.5 | 586.1 |
| 15 | 0.02654 | 0.03665 | 0.4448 | 34.22 | 170.5 | 586.5 |
| 16 | 0.02651 | 0.03656 | 0.4794 | 36.88 | 170.5 | 586.6 |
| 17 | 0.02642 | 0.03647 | 0.4915 | 37.81 | 170.5 | 586.8 |
| 18 | 0.02644 | 0.03664 | 0.6582 | 50.63 | 170.5 | 588.6 |
| 19 | 0.02632 | 0.03670 | 0.4493 | 34.56 | 170.5 | 588.7 |
| 20 | 0.02630 | 0.03648 | 0.4552 | 35.02 | 170.5 | 589 |
| 21 | 0.02628 | 0.03660 | 0.4564 | 35.11 | 170.5 | 589.1 |
| 22 | 0.02615 | 0.03675 | 0.4766 | 36.66 | 170.5 | 589.3 |
| 23 | 0.02610 | 0.03662 | 0.4817 | 37.05 | 170.5 | 589.4 |
| 24 | 0.02604 | 0.03660 | 0.4901 | 37.7 | 170.5 | 589.6 |
| 25 | 0.02603 | 0.03653 | 0.4981 | 38.31 | 170.5 | 589.8 |
| 26 | 0.02593 | 0.03662 | 0.497 | 38.23 | 170.5 | 590 |
| 27 | 0.02596 | 0.03766 | 0.4962 | 38.17 | 170.5 | 590.1 |
| 28 | 0.02603 | 0.03682 | 0.4985 | 38.35 | 170.5 | 590.3 |
| 29 | 0.02592 | 0.03675 | 0.4988 | 38.37 | 170.5 | 590.5 |
| 30 | 0.02576 | 0.03690 | 0.4992 | 38.4 | 170.5 | 590.6 |
| 31 | 0.02574 | 0.03716 | 0.4972 | 38.24 | 170.5 | 590.8 |
| 32 | 0.02565 | 0.03654 | 0.5041 | 38.78 | 170.5 | 591 |
| 33 | 0.02559 | 0.03656 | 0.5003 | 38.48 | 170.5 | 592.5 |
| 34 | 0.02565 | 0.03671 | 0.4992 | 38.4 | 170.5 | 592.7 |
| 35 | 0.02554 | 0.03673 | 0.5006 | 38.51 | 170.5 | 592.9 |
| 36 | 0.02544 | 0.03646 | 0.5001 | 38.47 | 170.5 | 593.1 |
| 37 | 0.02540 | 0.03681 | 0.4989 | 38.38 | 170.5 | 593.2 |
| 38 | 0.02531 | 0.03700 | 0.4991 | 38.4 | 170.5 | 593.3 |
| 39 | 0.02525 | 0.03727 | 0.5006 | 38.51 | 170.5 | 593.5 |
| 40 | 0.02543 | 0.03652 | 0.4837 | 37.21 | 170.5 | 593.7 |
| 41 | 0.02510 | 0.03686 | 0.501 | 38.54 | 170.5 | 593.9 |
| 42 | 0.02502 | 0.03749 | 0.5153 | 39.64 | 170.5 | 594.1 |
| 43 | 0.02510 | 0.03682 | 0.4823 | 37.1 | 170.5 | 594.3 |
| 44 | 0.02495 | 0.03697 | 0.4983 | 38.33 | 170.5 | 594.5 |
| 45 | 0.02482 | 0.03682 | 0.5131 | 39.47 | 170.5 | 594.7 |
| 46 | 0.02473 | 0.03691 | 0.4991 | 38.39 | 170.5 | 594.9 |
| 47 | 0.02463 | 0.03696 | 0.4927 | 37.9 | 170.5 | 595.1 |
| 48 | 0.02454 | 0.03725 | 0.4994 | 38.42 | 170.5 | 595.3 |
| 49 | 0.02451 | 0.03688 | 0.4883 | 37.56 | 170.5 | 595.8 |
| 50 | 0.02438 | 0.03684 | 0.4986 | 38.36 | 170.5 | 595.9 |
| 51 | 0.02431 | 0.03719 | 0.4951 | 38.08 | 170.5 | 596.1 |
| 52 | 0.02405 | 0.03685 | 0.4964 | 38.19 | 170.5 | 596.3 |
| 53 | 0.02457 | 0.03729 | 0.4812 | 37.02 | 170.5 | 596.4 |
| 54 | 0.02455 | 0.03767 | 0.4945 | 38.04 | 170.5 | 596.6 |
| 55 | 0.02414 | 0.03734 | 0.4986 | 38.36 | 170.5 | 596.8 |
| 56 | 0.02394 | 0.03785 | 0.4991 | 38.4 | 170.5 | 597 |
| 57 | 0.02400 | 0.03713 | 0.4957 | 38.13 | 170.5 | 597.2 |
| 58 | 0.02385 | 0.03694 | 0.5022 | 38.63 | 170.5 | 597.4 |
| 59 | 0.02369 | 0.03741 | 0.5001 | 38.47 | 170.5 | 597.5 |
| 60 | 0.02357 | 0.03811 | 0.4969 | 38.22 | 170.5 | 597.7 |
| 61 | 0.02357 | 0.03829 | 0.5036 | 38.74 | 170.5 | 597.8 |
| 62 | 0.02334 | 0.03762 | 0.5071 | 39.01 | 170.5 | 598 |
| 63 | 0.02317 | 0.03785 | 0.5035 | 38.73 | 170.5 | 598.2 |
| 64 | 0.02309 | 0.03789 | 0.5231 | 40.24 | 170.5 | 598.3 |
| 65 | 0.02288 | 0.03803 | 0.5058 | 38.91 | 170.5 | 598.5 |
| 66 | 0.02279 | 0.03750 | 0.4954 | 38.11 | 170.5 | 598.8 |
| 67 | 0.02265 | 0.03780 | 0.494 | 38 | 170.5 | 598.9 |
| 68 | 0.02259 | 0.03803 | 0.4977 | 38.28 | 170.5 | 599.1 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03641517046454774,
      "best_epoch": 8,
      "val": {
        "KL": 0.036415170482224146,
        "MAE": 0.00963987115151409,
        "MSE": 0.00023128854667914725,
        "RMSE": 0.015208173679937617,
        "SpearmanR": 0.9412830172863125,
        "Wasserstein": 0.4159607731350218,
        "KSstat": 0.2868230101735488,
        "KL_batchmean_rows": 0.03641517046454774
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.03816226456673669,
        "MAE": 0.009590497855147897,
        "MSE": 0.00024241399279177126,
        "RMSE": 0.015569649732468976,
        "SpearmanR": 0.9304980575895612,
        "Wasserstein": 0.42621693880751715,
        "KSstat": 0.2801156987295826,
        "KL_batchmean_rows": 0.03816226439466105
      }
    }
  },
  "epochs_run": 68,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s44",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s44/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s44/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s44/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_9f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c4_h64_l2_do0] intra_H1 9f seed 44: raw val 0.03642@ep8 test 0.03816 | run 68/300 ep, stop=early_stop, cap_binding=False, primary=raw

