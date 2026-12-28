# Run fp_stack_intra_H1_bil64c4l2_t34_10f_s43

- **created_at:** 2026-12-28T22:26:06+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.

## What was run

- model: `{"name": "StackResidual(nf=10)", "params_total": 148496, "params_trainable": 148496, "family": "stack", "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "teacher": {"kind": "official_intra", "registry": "intra", "cell": "H1", "ckpt": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/official/H1_intra_cell_line_model.pth", "hidden": 64, "layers": 4, "fold": null, "sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e", "params": 338448, "strict_load": true, "frozen": true}, "averaging": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": {"H1": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab"}, "split": "protocol=intra_H1; train keys=20; val keys=['H1:6']; test keys=['H1:9']", "rows": 52770, "n_features": 10, "hic_col": "HiC", "data_id": "d83283ee4c03288c", "scaler_fit_rule": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})"}`
- hyperparameters: `{"family": "stack", "protocol": "intra", "protocol_tag": "intra_H1", "cell": "H1", "fold": null, "model_config": {"model_type": "bilstm", "context": 4, "hidden": 64, "layers": 2, "dropout": 0.0}, "lr": 0.0004129306646244419, "weight_decay": 0.0015885793163931549, "grad_clip": 1.0, "lam": 0.008769668637784785, "batch_size": null, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 300, "patience": 60, "min_delta": 1e-05, "ema_decays": [], "ema_warmup_epochs": 1.0, "swa_windows": [], "early_stop_criterion": "raw-arm patience", "n_features": 10, "hic_col": "HiC", "seed": 43, "val_only": false}`
- seed: 43
- code: commit dcdbb9de44aee09338e7d97b90ad08017b972669 branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/final_pipeline/train.py' --model stack --protocol intra --cell H1 --n_features 10 --config '{"model_type":"bilstm","context":4,"hidden":64,"layers":2,"dropout":0.0}' --lr 0.0004129306646244419 --weight_decay 0.0015885793163931549 --lam 0.008769668637784785 --epochs 300 --patience 60 --seed 43 --runs_root runs/final_pipeline/h1/stack --run_id fp_stack_intra_H1_bil64c4l2_t34_10f_s43 --tags h1 stack final extended matchedpair_bilstm --objective 'Stack residual matchedpair_bilstm: bil64c4l2_t34 (10f, seed 43), cap 300 ep / patience 60 (non-binding), val chr6 selection, test chr9 once. HPO study h1_stack_9f_s42 trial.'`
- duration: 63.83379077911377 s
- hardware: `{"device": "mps", "peak_memory": "peak RSS 603 MB; peak mps_driver 194 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.95, "used_gb": 7.3, "percent": 56.6}, "epoch_sec_median": 0.48503875732421875, "steps_per_epoch": 13, "peak_rss_mb": 602.6, "peak_mps_driver_mb": 194.5}`

## Eval protocol

train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint (final mode only); intra: train all cell chroms \ {6,9}, val chr6, test chr9; loclo: pooled 4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \ {t, v(t)}, test = t

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02793 | 0.03684 | 0.7295 | 56.12 | 194.5 | 573.3 |
| 2 | 0.02756 | 0.03677 | 0.4821 | 37.09 | 194.5 | 575.6 |
| 3 | 0.02741 | 0.03679 | 0.4762 | 36.63 | 194.5 | 575.9 |
| 4 | 0.02722 | 0.03688 | 0.4772 | 36.71 | 194.5 | 576.2 |
| 5 | 0.02704 | 0.03660 | 0.4839 | 37.22 | 194.5 | 577.7 |
| 6 | 0.02697 | 0.03695 | 0.4779 | 36.76 | 194.5 | 577.8 |
| 7 | 0.02687 | 0.03653 | 0.4755 | 36.58 | 194.5 | 578.1 |
| 8 | 0.02678 | 0.03688 | 0.4963 | 38.17 | 170.5 | 578.2 |
| 9 | 0.02672 | 0.03644 | 0.483 | 37.15 | 170.5 | 578.9 |
| 10 | 0.02661 | 0.03680 | 0.4808 | 36.99 | 170.5 | 580.3 |
| 11 | 0.02662 | 0.03641 | 0.4882 | 37.55 | 170.5 | 581 |
| 12 | 0.02660 | 0.03641 | 0.4763 | 36.64 | 170.5 | 581.3 |
| 13 | 0.02642 | 0.03639 | 0.4935 | 37.96 | 170.5 | 581.5 |
| 14 | 0.02637 | 0.03673 | 0.4855 | 37.34 | 170.5 | 581.8 |
| 15 | 0.02630 | 0.03663 | 0.4922 | 37.86 | 170.5 | 581.9 |
| 16 | 0.02634 | 0.03646 | 0.4933 | 37.95 | 170.5 | 582.2 |
| 17 | 0.02617 | 0.03616 | 0.481 | 37 | 170.5 | 582.6 |
| 18 | 0.02615 | 0.03635 | 0.4763 | 36.64 | 170.5 | 583.2 |
| 19 | 0.02618 | 0.03633 | 0.4836 | 37.2 | 170.5 | 583.5 |
| 20 | 0.02629 | 0.03637 | 0.5043 | 38.79 | 170.5 | 585.5 |
| 21 | 0.02604 | 0.03659 | 0.4845 | 37.27 | 170.5 | 585.7 |
| 22 | 0.02604 | 0.03647 | 0.4847 | 37.28 | 170.5 | 586 |
| 23 | 0.02592 | 0.03647 | 0.4937 | 37.98 | 170.5 | 586.1 |
| 24 | 0.02592 | 0.03626 | 0.4846 | 37.28 | 170.5 | 586.2 |
| 25 | 0.02581 | 0.03680 | 0.4795 | 36.89 | 170.5 | 586.4 |
| 26 | 0.02579 | 0.03636 | 0.4809 | 37 | 170.5 | 586.8 |
| 27 | 0.02571 | 0.03619 | 0.5529 | 42.53 | 170.5 | 587.9 |
| 28 | 0.02558 | 0.03584 | 0.4845 | 37.27 | 170.5 | 588.1 |
| 29 | 0.02557 | 0.03587 | 0.494 | 38 | 170.5 | 588.3 |
| 30 | 0.02549 | 0.03593 | 0.4865 | 37.42 | 170.5 | 589 |
| 31 | 0.02545 | 0.03590 | 0.4807 | 36.97 | 170.5 | 589.2 |
| 32 | 0.02540 | 0.03594 | 0.4791 | 36.86 | 170.5 | 589.4 |
| 33 | 0.02532 | 0.03624 | 0.4865 | 37.43 | 170.5 | 589.5 |
| 34 | 0.02524 | 0.03614 | 0.4897 | 37.67 | 170.5 | 589.7 |
| 35 | 0.02499 | 0.03594 | 0.502 | 38.62 | 170.5 | 589.8 |
| 36 | 0.02504 | 0.03572 | 0.4984 | 38.34 | 170.5 | 590 |
| 37 | 0.02511 | 0.03589 | 0.4867 | 37.44 | 170.5 | 590.2 |
| 38 | 0.02498 | 0.03582 | 0.4852 | 37.32 | 170.5 | 590.5 |
| 39 | 0.02475 | 0.03630 | 0.488 | 37.54 | 170.5 | 590.7 |
| 40 | 0.02475 | 0.03617 | 0.4858 | 37.37 | 170.5 | 590.9 |
| 41 | 0.02477 | 0.03623 | 0.5141 | 39.55 | 170.5 | 591.7 |
| 42 | 0.02460 | 0.03572 | 0.4871 | 37.47 | 170.5 | 591.9 |
| 43 | 0.02441 | 0.03613 | 0.4999 | 38.46 | 170.5 | 592 |
| 44 | 0.02431 | 0.03664 | 0.4899 | 37.69 | 170.5 | 592.6 |
| 45 | 0.02405 | 0.03636 | 0.4931 | 37.93 | 170.5 | 592.6 |
| 46 | 0.02392 | 0.03651 | 0.4925 | 37.88 | 170.5 | 592.8 |
| 47 | 0.02399 | 0.03656 | 0.4786 | 36.81 | 170.5 | 593 |
| 48 | 0.02386 | 0.03644 | 0.5189 | 39.92 | 170.5 | 593.2 |
| 49 | 0.02378 | 0.03667 | 0.4918 | 37.83 | 170.5 | 593.4 |
| 50 | 0.02370 | 0.03643 | 0.4931 | 37.93 | 170.5 | 593.6 |
| 51 | 0.02347 | 0.03735 | 0.4831 | 37.16 | 170.5 | 593.9 |
| 52 | 0.02338 | 0.03700 | 0.479 | 36.85 | 170.5 | 594 |
| 53 | 0.02330 | 0.03701 | 0.4919 | 37.84 | 170.5 | 594.2 |
| 54 | 0.02290 | 0.03686 | 0.4828 | 37.14 | 170.5 | 594.4 |
| 55 | 0.02276 | 0.03691 | 0.4869 | 37.46 | 170.5 | 594.5 |
| 56 | 0.02255 | 0.03735 | 0.4815 | 37.04 | 170.5 | 594.7 |
| 57 | 0.02245 | 0.03704 | 0.4862 | 37.4 | 170.5 | 594.9 |
| 58 | 0.02219 | 0.03742 | 0.485 | 37.31 | 170.5 | 595 |
| 59 | 0.02240 | 0.03700 | 0.4873 | 37.48 | 170.5 | 595.2 |
| 60 | 0.02215 | 0.03676 | 0.4825 | 37.11 | 170.5 | 595.4 |
| 61 | 0.02194 | 0.03751 | 0.48 | 36.93 | 170.5 | 595.6 |
| 62 | 0.02179 | 0.03762 | 0.4788 | 36.83 | 170.5 | 595.7 |
| 63 | 0.02134 | 0.03750 | 0.4771 | 36.7 | 170.5 | 595.9 |
| 64 | 0.02126 | 0.03685 | 0.4841 | 37.24 | 170.5 | 596.1 |
| 65 | 0.02142 | 0.03648 | 0.5011 | 38.55 | 170.5 | 596.2 |
| 66 | 0.02146 | 0.03733 | 0.4862 | 37.4 | 170.5 | 596.4 |
| 67 | 0.02105 | 0.03743 | 0.479 | 36.84 | 170.5 | 596.6 |
| 68 | 0.02087 | 0.03767 | 0.4861 | 37.39 | 170.5 | 596.8 |
| 69 | 0.02070 | 0.03764 | 0.4824 | 37.11 | 170.5 | 596.9 |
| 70 | 0.02052 | 0.03745 | 0.4434 | 34.11 | 170.5 | 597.1 |
| 71 | 0.02051 | 0.03833 | 0.4451 | 34.24 | 170.5 | 597.2 |
| 72 | 0.02051 | 0.03768 | 0.4816 | 37.05 | 170.5 | 597.5 |
| 73 | 0.02061 | 0.03743 | 0.4835 | 37.19 | 170.5 | 597.6 |
| 74 | 0.02032 | 0.03763 | 0.4431 | 34.08 | 170.5 | 597.8 |
| 75 | 0.02008 | 0.03676 | 0.4743 | 36.48 | 170.5 | 598 |
| 76 | 0.02012 | 0.03754 | 0.4575 | 35.19 | 170.5 | 598.2 |
| 77 | 0.01998 | 0.03730 | 0.4855 | 37.35 | 170.5 | 598.4 |
| 78 | 0.01973 | 0.03790 | 0.4794 | 36.87 | 170.5 | 598.6 |
| 79 | 0.01982 | 0.03691 | 0.4966 | 38.2 | 170.5 | 598.9 |
| 80 | 0.01948 | 0.03701 | 0.6676 | 51.35 | 170.5 | 599.8 |
| 81 | 0.01927 | 0.03815 | 0.4914 | 37.8 | 170.5 | 600 |
| 82 | 0.01915 | 0.03762 | 0.5067 | 38.98 | 170.5 | 600.1 |
| 83 | 0.01908 | 0.03736 | 0.4575 | 35.19 | 170.5 | 600.3 |
| 84 | 0.01895 | 0.03804 | 0.4887 | 37.6 | 170.5 | 600.5 |
| 85 | 0.01893 | 0.03776 | 0.4945 | 38.04 | 170.5 | 600.7 |
| 86 | 0.01875 | 0.03818 | 0.4841 | 37.24 | 170.5 | 600.8 |
| 87 | 0.01865 | 0.03799 | 0.4945 | 38.04 | 170.5 | 601 |
| 88 | 0.01881 | 0.03770 | 0.4755 | 36.58 | 170.5 | 601.1 |
| 89 | 0.01864 | 0.03785 | 0.484 | 37.23 | 170.5 | 601.4 |
| 90 | 0.01845 | 0.03809 | 0.4817 | 37.05 | 170.5 | 601.5 |
| 91 | 0.01845 | 0.03742 | 0.4777 | 36.75 | 170.5 | 601.7 |
| 92 | 0.01824 | 0.03765 | 0.4864 | 37.42 | 170.5 | 601.8 |
| 93 | 0.01807 | 0.03762 | 0.4964 | 38.18 | 170.5 | 602 |
| 94 | 0.01796 | 0.03824 | 0.4869 | 37.45 | 170.5 | 602.2 |
| 95 | 0.01784 | 0.03752 | 0.4779 | 36.76 | 170.5 | 602.4 |
| 96 | 0.01774 | 0.03815 | 0.4814 | 37.03 | 170.5 | 602.6 |

## Metrics

```json
{
  "final": {
    "raw": {
      "best_val_kl": 0.03572203170014713,
      "best_epoch": 36,
      "val": {
        "KL": 0.03572203171748439,
        "MAE": 0.009498642745056657,
        "MSE": 0.00022666783822381976,
        "RMSE": 0.01505549196219837,
        "SpearmanR": 0.9415754457451219,
        "Wasserstein": 0.40941089579410117,
        "KSstat": 0.2873466487133453,
        "KL_batchmean_rows": 0.03572203170014713
      },
      "val_reload_check_abs_delta": 0.0,
      "test": {
        "KL": 0.037058963280419,
        "MAE": 0.009410219137718239,
        "MSE": 0.0002351158858118126,
        "RMSE": 0.015333489029304863,
        "SpearmanR": 0.9318648990097761,
        "Wasserstein": 0.41848698546801233,
        "KSstat": 0.2796336206896552,
        "KL_batchmean_rows": 0.03705896310777026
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
  "run_dir": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s43",
  "metrics_json": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s43/metrics.json",
  "predictions": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s43/predictions.npz",
  "checkpoints": {
    "raw": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s43/best_model.pt"
  },
  "train_log": "runs/final_pipeline/h1/stack/fp_stack_intra_H1_bil64c4l2_t34_10f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

stack[bilstm_c4_h64_l2_do0] intra_H1 10f seed 43: raw val 0.03572@ep36 test 0.03706 | run 96/300 ep, stop=early_stop, cap_binding=False, primary=raw

