# Run az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43

- **created_at:** 2026-12-28T07:53:03+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 613216, "params_trainable": 613216, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 9 --seed 43 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 9f`
- duration: 431.6131110191345 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1036 MB; peak mps_driver_allocated 105 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.24, "used_gb": 8.93, "percent": 61.0}, "epoch_sec_median": 14.304338932037354, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08880 | 0.07028 | 16.11 | 44.37 | 104.4 | 798 |
| 2 | 0.06259 | 0.06631 | 14.5 | 39.93 | 104.7 | 836.8 |
| 3 | 0.05966 | 0.07226 | 14.5 | 39.94 | 104.7 | 845 |
| 4 | 0.05743 | 0.06782 | 14.45 | 39.81 | 104.7 | 852.4 |
| 5 | 0.05701 | 0.06515 | 14.6 | 40.22 | 104.7 | 859.4 |
| 6 | 0.05531 | 0.06323 | 14.19 | 39.08 | 104.7 | 867.5 |
| 7 | 0.05396 | 0.06359 | 14.15 | 38.97 | 104.7 | 875.7 |
| 8 | 0.05315 | 0.06255 | 13.79 | 37.99 | 104.7 | 883.1 |
| 9 | 0.05140 | 0.06244 | 13.92 | 38.34 | 104.7 | 891.7 |
| 10 | 0.05004 | 0.06277 | 14.01 | 38.6 | 104.7 | 899.1 |
| 11 | 0.04967 | 0.06814 | 14.09 | 38.82 | 104.7 | 907 |
| 12 | 0.04748 | 0.06312 | 14.14 | 38.95 | 104.7 | 914.4 |
| 13 | 0.04635 | 0.06523 | 13.95 | 38.42 | 104.7 | 921.3 |
| 14 | 0.04444 | 0.06617 | 14.04 | 38.67 | 104.7 | 928.7 |
| 15 | 0.04253 | 0.06997 | 14.14 | 38.96 | 104.7 | 935.8 |
| 16 | 0.04103 | 0.07176 | 14.15 | 38.98 | 104.7 | 943.2 |
| 17 | 0.03891 | 0.06809 | 14.19 | 39.08 | 104.7 | 950 |
| 18 | 0.03641 | 0.07078 | 14.26 | 39.28 | 104.7 | 957.2 |
| 19 | 0.03482 | 0.07208 | 14.3 | 39.41 | 104.7 | 964.5 |
| 20 | 0.03325 | 0.07164 | 14.03 | 38.65 | 104.7 | 971.5 |
| 21 | 0.03066 | 0.07950 | 14.76 | 40.65 | 104.7 | 978.9 |
| 22 | 0.02807 | 0.07479 | 14.56 | 40.11 | 104.7 | 985.8 |
| 23 | 0.02650 | 0.07583 | 14.82 | 40.82 | 104.7 | 993 |
| 24 | 0.02463 | 0.07387 | 14.8 | 40.77 | 104.7 | 1000 |
| 25 | 0.02297 | 0.07753 | 14.56 | 40.11 | 104.7 | 1007 |
| 26 | 0.02153 | 0.08159 | 14.36 | 39.57 | 104.7 | 1014 |
| 27 | 0.02002 | 0.07542 | 14.91 | 41.07 | 104.7 | 1022 |
| 28 | 0.01870 | 0.07872 | 14.91 | 41.09 | 104.7 | 1029 |
| 29 | 0.01754 | 0.07961 | 14.92 | 41.11 | 104.7 | 1036 |

## Metrics

```json
{
  "best_val_kl": 0.062436918333577965,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.062436918333577965,
    "best_epoch": 9,
    "epochs_run": 29,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.062436833517355975,
      "MAE": 0.013182531432300242,
      "MSE": 0.0004238925558249977,
      "RMSE": 0.020588651141466206,
      "SpearmanR": 0.921316351186062,
      "Wasserstein": 0.5688251057526291,
      "KSstat": 0.295392749244713,
      "KL_batchmean_rows": 0.062436918333577965
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06609950849670909,
      "MAE": 0.013288193429636923,
      "MSE": 0.00044157473316365226,
      "RMSE": 0.021013679667389342,
      "SpearmanR": 0.9002590950740064,
      "Wasserstein": 0.58576237261676,
      "KSstat": 0.28763812154696133,
      "KL_batchmean_rows": 0.0660995932134695
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s43/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 9f seed 43: best val(chr6) KL 0.06244 @ep9 (run 29/100, cap_binding=False); test(chr9) KL 0.06610, Sp 0.9003; reload_delta=0.00e+00

