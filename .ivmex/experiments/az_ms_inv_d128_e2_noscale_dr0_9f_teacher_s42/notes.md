# Run az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42

- **created_at:** 2026-12-28T07:42:41+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 613216, "params_trainable": 613216, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 9 --seed 42 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 9f`
- duration: 396.09588503837585 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1019 MB; peak mps_driver_allocated 105 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.2, "used_gb": 8.97, "percent": 61.3}, "epoch_sec_median": 14.187473058700562, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08588 | 0.06889 | 14.25 | 39.27 | 104.4 | 793.3 |
| 2 | 0.06177 | 0.06585 | 14.11 | 38.88 | 104.7 | 837.2 |
| 3 | 0.05908 | 0.06545 | 13.96 | 38.45 | 104.7 | 845.8 |
| 4 | 0.05704 | 0.06162 | 14.11 | 38.88 | 104.7 | 853.1 |
| 5 | 0.05513 | 0.06434 | 14.34 | 39.51 | 104.7 | 860.8 |
| 6 | 0.05428 | 0.06783 | 14.26 | 39.29 | 104.7 | 867.6 |
| 7 | 0.05320 | 0.06000 | 14.29 | 39.37 | 104.7 | 874.8 |
| 8 | 0.05143 | 0.06468 | 14.03 | 38.65 | 104.7 | 883.4 |
| 9 | 0.05035 | 0.06264 | 14.12 | 38.89 | 104.7 | 889.7 |
| 10 | 0.04859 | 0.06554 | 14.19 | 39.08 | 104.7 | 897.1 |
| 11 | 0.04702 | 0.06674 | 13.9 | 38.29 | 104.7 | 903.9 |
| 12 | 0.04634 | 0.06603 | 13.95 | 38.44 | 104.7 | 911.2 |
| 13 | 0.04437 | 0.06610 | 13.95 | 38.42 | 104.7 | 918.5 |
| 14 | 0.04298 | 0.06823 | 13.96 | 38.47 | 104.7 | 925.7 |
| 15 | 0.04150 | 0.06882 | 14.08 | 38.79 | 104.7 | 932.7 |
| 16 | 0.04023 | 0.07023 | 14.15 | 38.99 | 104.7 | 939.7 |
| 17 | 0.03785 | 0.06916 | 14.1 | 38.84 | 104.7 | 946.6 |
| 18 | 0.03535 | 0.07051 | 14.38 | 39.62 | 104.7 | 954.8 |
| 19 | 0.03345 | 0.07162 | 14.17 | 39.03 | 104.7 | 961.8 |
| 20 | 0.03202 | 0.07152 | 14.35 | 39.54 | 104.7 | 969.1 |
| 21 | 0.03006 | 0.07553 | 14.29 | 39.36 | 104.7 | 976 |
| 22 | 0.02796 | 0.07490 | 14.3 | 39.41 | 104.7 | 983.1 |
| 23 | 0.02665 | 0.07850 | 14.37 | 39.59 | 104.7 | 990.8 |
| 24 | 0.02441 | 0.07575 | 14.36 | 39.55 | 104.7 | 997.8 |
| 25 | 0.02340 | 0.07997 | 14.54 | 40.05 | 104.7 | 1005 |
| 26 | 0.02216 | 0.07850 | 14.4 | 39.67 | 104.7 | 1012 |
| 27 | 0.02154 | 0.07815 | 14.42 | 39.72 | 104.7 | 1019 |

## Metrics

```json
{
  "best_val_kl": 0.060004866879512175,
  "best_epoch": 7,
  "final": {
    "best_val_kl": 0.060004866879512175,
    "best_epoch": 7,
    "epochs_run": 27,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.060004781702473545,
      "MAE": 0.012878034511046625,
      "MSE": 0.00040121066977652226,
      "RMSE": 0.020030243877110488,
      "SpearmanR": 0.9234846760303647,
      "Wasserstein": 0.5567933457892,
      "KSstat": 0.29983006042296073,
      "KL_batchmean_rows": 0.060004866879512175
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06569858965573644,
      "MAE": 0.013405304458568253,
      "MSE": 0.00043789325798203956,
      "RMSE": 0.020925899215614118,
      "SpearmanR": 0.9003086099738385,
      "Wasserstein": 0.5968923405013408,
      "KSstat": 0.2912062615101289,
      "KL_batchmean_rows": 0.06569867459010902
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s42/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 9f seed 42: best val(chr6) KL 0.06000 @ep7 (run 27/100, cap_binding=False); test(chr9) KL 0.06570, Sp 0.9003; reload_delta=0.00e+00

