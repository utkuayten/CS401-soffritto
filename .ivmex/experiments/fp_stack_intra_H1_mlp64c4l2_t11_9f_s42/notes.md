# Run fp_stack_intra_H1_mlp64c4l2_t11_9f_s42

- **created_at:** 2026-12-28T22:26:21+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_mlp: mlp64c4l2_t11 (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=9)", "params_total": 19664, "params_trainable": 19664, "family": "stack", "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 9, "hic_col": null, "data_id": "2c62ef6911226ac2", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "mlp", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.002813438837287213, "weight_decay": 0.0007644457600399752, "grad_clip": 1.0, "lam": 0.02182888220365576, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 9, "hic_col": null, "seed": 42, "val_only": false}`
- seed: 42
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 9 --config '{"model_type":"mlp","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.002813438837287213 --weight_decay 0.0007644457600399752 --lam 0.02182888220365576 --epochs 300 --patience 60 --seed 42 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_mlp64c4l2_t11_9f_s42 --tags h1 stack final extended matchedpair_mlp --objective 'Stack residual matchedpair_mlp: mlp64c4l2_t11 (9f, seed 42), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_10f_s42 trial.'`
- duration: 13.086100101470947 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 586 MB; peak mps_driver 167 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.89, "used_gb": 7.56, "percent": 56.9}, "epoch_sec_median": 0.0652008056640625, "steps_per_epoch": 13, "peak_rss_mb": 585.8, "peak_mps_driver_mb": 166.9}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02799 | 0.03727 | 0.2823 | 21.71 | 166.9 | 565.8 |
| 2 | 0.02760 | 0.03675 | 0.08097 | 6.229 | 166.9 | 569.2 |
| 3 | 0.02743 | 0.03687 | 0.07234 | 5.564 | 166.9 | 570.2 |
| 4 | 0.02738 | 0.03666 | 0.06649 | 5.115 | 166.9 | 571.7 |
| 5 | 0.02732 | 0.03652 | 0.0764 | 5.877 | 166.9 | 571.8 |
| 6 | 0.02721 | 0.03652 | 0.06857 | 5.274 | 166.9 | 572 |
| 7 | 0.02711 | 0.03686 | 0.06481 | 4.985 | 166.9 | 572 |
| 8 | 0.02719 | 0.03658 | 0.0647 | 4.977 | 166.9 | 572.6 |
| 9 | 0.02708 | 0.03665 | 0.0651 | 5.007 | 166.9 | 573.2 |
| 10 | 0.02710 | 0.03699 | 0.06383 | 4.91 | 166.9 | 573.7 |
| 11 | 0.02714 | 0.03656 | 0.06585 | 5.065 | 166.9 | 574.4 |
| 12 | 0.02703 | 0.03653 | 0.06067 | 4.667 | 166.9 | 574.5 |
| 13 | 0.02705 | 0.03655 | 0.0647 | 4.977 | 166.9 | 574.7 |
| 14 | 0.02705 | 0.03678 | 0.06467 | 4.975 | 166.9 | 574.9 |
| 15 | 0.02700 | 0.03655 | 0.0641 | 4.93 | 166.9 | 574.9 |
| 16 | 0.02693 | 0.03654 | 0.06756 | 5.197 | 166.9 | 575.1 |
| 17 | 0.02694 | 0.03672 | 0.06546 | 5.035 | 166.9 | 575.3 |
| 18 | 0.02690 | 0.03656 | 0.06559 | 5.045 | 166.9 | 575.4 |
| 19 | 0.02682 | 0.03652 | 0.06542 | 5.032 | 166.9 | 575.5 |
| 20 | 0.02690 | 0.03654 | 0.06246 | 4.805 | 166.9 | 575.6 |
| 21 | 0.02683 | 0.03670 | 0.06073 | 4.672 | 166.9 | 575.7 |
| 22 | 0.02681 | 0.03665 | 0.06386 | 4.912 | 166.9 | 575.8 |
| 23 | 0.02678 | 0.03691 | 0.06561 | 5.047 | 166.9 | 576 |
| 24 | 0.02695 | 0.03680 | 0.06405 | 4.927 | 166.9 | 576.1 |
| 25 | 0.02686 | 0.03662 | 0.06431 | 4.947 | 166.9 | 576.2 |
| 26 | 0.02678 | 0.03652 | 0.06494 | 4.995 | 166.9 | 576.4 |
| 27 | 0.02683 | 0.03629 | 0.0652 | 5.015 | 166.9 | 576.5 |
| 28 | 0.02674 | 0.03648 | 0.06414 | 4.934 | 166.9 | 576.6 |
| 29 | 0.02677 | 0.03657 | 0.06504 | 5.003 | 166.9 | 576.8 |
| 30 | 0.02675 | 0.03674 | 0.06007 | 4.621 | 166.9 | 576.9 |
| 31 | 0.02674 | 0.03652 | 0.06632 | 5.101 | 166.9 | 577 |
| 32 | 0.02668 | 0.03626 | 0.08936 | 6.874 | 166.9 | 577.8 |
| 33 | 0.02667 | 0.03654 | 0.08668 | 6.667 | 166.9 | 577.8 |
| 34 | 0.02664 | 0.03651 | 0.0889 | 6.838 | 166.9 | 578 |
| 35 | 0.02660 | 0.03655 | 0.08366 | 6.436 | 166.9 | 578.6 |
| 36 | 0.02666 | 0.03674 | 0.07988 | 6.145 | 166.9 | 578.7 |
| 37 | 0.02656 | 0.03645 | 0.0726 | 5.585 | 166.9 | 578.8 |
| 38 | 0.02661 | 0.03663 | 0.07434 | 5.719 | 166.9 | 579.4 |
| 39 | 0.02672 | 0.03643 | 0.0846 | 6.508 | 166.9 | 579.5 |
| 40 | 0.02666 | 0.03648 | 0.06663 | 5.125 | 166.9 | 579.6 |
| 41 | 0.02664 | 0.03635 | 0.07247 | 5.575 | 166.9 | 579.7 |
| 42 | 0.02672 | 0.03656 | 0.07195 | 5.534 | 166.9 | 579.9 |
| 43 | 0.02674 | 0.03649 | 0.06518 | 5.014 | 166.9 | 580.1 |
| 44 | 0.02657 | 0.03694 | 0.06339 | 4.876 | 166.9 | 580.1 |
| 45 | 0.02681 | 0.03661 | 0.06168 | 4.744 | 166.9 | 580.3 |
| 46 | 0.02654 | 0.03676 | 0.06387 | 4.913 | 166.9 | 580.4 |
| 47 | 0.02654 | 0.03641 | 0.06358 | 4.891 | 166.9 | 580.5 |
| 48 | 0.02650 | 0.03655 | 0.06594 | 5.072 | 166.9 | 580.6 |
| 49 | 0.02647 | 0.03649 | 0.06306 | 4.851 | 166.9 | 580.7 |
| 50 | 0.02653 | 0.03669 | 0.06585 | 5.065 | 166.9 | 580.8 |
| 51 | 0.02654 | 0.03659 | 0.06448 | 4.96 | 166.9 | 580.9 |
| 52 | 0.02660 | 0.03651 | 0.06411 | 4.931 | 166.9 | 581 |
| 53 | 0.02646 | 0.03646 | 0.06498 | 4.998 | 166.9 | 581.2 |
| 54 | 0.02642 | 0.03645 | 0.06169 | 4.746 | 166.9 | 581.3 |
| 55 | 0.02647 | 0.03631 | 0.06547 | 5.036 | 166.9 | 581.4 |
| 56 | 0.02645 | 0.03650 | 0.06573 | 5.056 | 166.9 | 581.5 |
| 57 | 0.02658 | 0.03644 | 0.06347 | 4.882 | 166.9 | 581.6 |
| 58 | 0.02649 | 0.03647 | 0.067 | 5.154 | 166.9 | 581.8 |
| 59 | 0.02641 | 0.03664 | 0.07542 | 5.802 | 166.9 | 581.9 |
| 60 | 0.02638 | 0.03653 | 0.07433 | 5.717 | 166.9 | 581.9 |
| 61 | 0.02640 | 0.03654 | 0.06558 | 5.045 | 98.9 | 582.1 |
| 62 | 0.02641 | 0.03666 | 0.0604 | 4.646 | 98.9 | 582.2 |
| 63 | 0.02639 | 0.03667 | 0.06477 | 4.983 | 98.9 | 582.3 |
| 64 | 0.02639 | 0.03668 | 0.06563 | 5.049 | 98.9 | 582.5 |
| 65 | 0.02641 | 0.03657 | 0.06974 | 5.365 | 98.9 | 582.6 |
| 66 | 0.02630 | 0.03657 | 0.07154 | 5.503 | 98.9 | 582.7 |
| 67 | 0.02640 | 0.03659 | 0.0647 | 4.977 | 98.9 | 582.9 |
| 68 | 0.02643 | 0.03654 | 0.064 | 4.923 | 98.9 | 582.9 |
| 69 | 0.02632 | 0.03666 | 0.06892 | 5.302 | 98.9 | 583 |
| 70 | 0.02623 | 0.03667 | 0.06044 | 4.649 | 98.9 | 583.2 |
| 71 | 0.02635 | 0.03647 | 0.06399 | 4.922 | 98.9 | 583.3 |
| 72 | 0.02635 | 0.03708 | 0.06434 | 4.95 | 98.9 | 583.4 |
| 73 | 0.02645 | 0.03713 | 0.06498 | 4.998 | 98.9 | 583.4 |
| 74 | 0.02641 | 0.03668 | 0.06469 | 4.976 | 98.9 | 583.6 |
| 75 | 0.02633 | 0.03685 | 0.07128 | 5.483 | 98.9 | 583.8 |
| 76 | 0.02622 | 0.03693 | 0.06554 | 5.041 | 98.9 | 583.9 |
| 77 | 0.02624 | 0.03675 | 0.06403 | 4.925 | 98.9 | 584 |
| 78 | 0.02620 | 0.03663 | 0.06395 | 4.919 | 98.9 | 584.1 |
| 79 | 0.02633 | 0.03652 | 0.06447 | 4.959 | 98.9 | 584.2 |
| 80 | 0.02633 | 0.03660 | 0.07716 | 5.935 | 98.9 | 584.3 |
| 81 | 0.02627 | 0.03681 | 0.07106 | 5.467 | 98.9 | 584.5 |
| 82 | 0.02632 | 0.03673 | 0.06313 | 4.856 | 98.9 | 584.5 |
| 83 | 0.02635 | 0.03665 | 0.0636 | 4.892 | 98.9 | 584.6 |
| 84 | 0.02635 | 0.03673 | 0.06915 | 5.32 | 98.9 | 584.8 |
| 85 | 0.02626 | 0.03667 | 0.06372 | 4.902 | 98.9 | 584.9 |
| 86 | 0.02624 | 0.03693 | 0.06118 | 4.706 | 98.9 | 585.1 |
| 87 | 0.02621 | 0.03657 | 0.05877 | 4.521 | 98.9 | 585.2 |
| 88 | 0.02608 | 0.03697 | 0.08256 | 6.35 | 98.9 | 585.2 |
| 89 | 0.02607 | 0.03679 | 0.07632 | 5.871 | 98.9 | 585.4 |
| 90 | 0.02618 | 0.03715 | 0.07048 | 5.422 | 98.9 | 585.6 |
| 91 | 0.02626 | 0.03689 | 0.07349 | 5.653 | 98.9 | 585.6 |
| 92 | 0.02622 | 0.03662 | 0.0633 | 4.869 | 98.9 | 585.8 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03626258219888911,
      "best_epoch": 32,
      "val": {
        "KL": 0.036262582216185724,
        "MAE": 0.009590609975544086,
        "MSE": 0.00022884625016055964,
        "RMSE": 0.015127665059769126,
        "SpearmanR": 0.9411761498380872,
        "Wasserstein": 0.41522220145616434,
        "KSstat": 0.28730924596050267,
        "KL_batchmean_rows": 0.03626258219888911
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.037669467031382936,
        "MAE": 0.009509800091189131,
        "MSE": 0.0002389175058429664,
        "RMSE": 0.01545695655175903,
        "SpearmanR": 0.9314654913754757,
        "Wasserstein": 0.4235696150711027,
        "KSstat": 0.28000226860254085,
        "KL_batchmean_rows": 0.03766946685955434
      }
    }
  },
  "epochs_run": 92,
  "cap_binding": false,
  "stop_reason": "early_stop",
  "primary_arm": "raw"
}
```

## Artifacts

```json
{
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s42",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s42/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s42/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s42/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_mlp64c4l2_t11_9f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[mlp_c4_h64_l2_do0] intra_H1 9f seed 42: raw val 0.03626@ep32 test 0.03767 | run 92/300 ep, stop=early_stop, cap_binding=False, primary=raw

