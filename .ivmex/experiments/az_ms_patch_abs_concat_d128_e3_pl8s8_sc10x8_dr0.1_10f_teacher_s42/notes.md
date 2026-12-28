# Run az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42

- **created_at:** 2026-12-28T07:45:48+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 673248, "params_trainable": 673248, "arch_hparams": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 42 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch_abs_sc10x8, 10f teacher_history' --tags opt6 ms_window patch_abs_sc10x8 10f`
- duration: 583.3450491428375 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1178 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.21, "used_gb": 8.96, "percent": 61.2}, "epoch_sec_median": 19.41955876350403, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10382 | 0.07244 | 19.67 | 54.19 | 176.5 | 864.9 |
| 2 | 0.06579 | 0.06622 | 19.57 | 53.92 | 176.8 | 914.3 |
| 3 | 0.06160 | 0.06917 | 19.35 | 53.29 | 176.8 | 925 |
| 4 | 0.05843 | 0.06294 | 19.48 | 53.67 | 176.8 | 935.2 |
| 5 | 0.05732 | 0.06184 | 19.36 | 53.34 | 176.8 | 945.5 |
| 6 | 0.05609 | 0.06305 | 19.24 | 53 | 176.8 | 955.1 |
| 7 | 0.05570 | 0.06042 | 19.33 | 53.26 | 176.8 | 965 |
| 8 | 0.05426 | 0.06162 | 19.22 | 52.95 | 176.8 | 975.5 |
| 9 | 0.05386 | 0.06009 | 19.16 | 52.78 | 176.8 | 985.7 |
| 10 | 0.05294 | 0.06580 | 19.04 | 52.46 | 176.8 | 995.2 |
| 11 | 0.05185 | 0.06396 | 19.19 | 52.86 | 176.8 | 1005 |
| 12 | 0.05221 | 0.06110 | 19.21 | 52.92 | 176.8 | 1014 |
| 13 | 0.05107 | 0.06139 | 19.24 | 53 | 176.8 | 1024 |
| 14 | 0.04995 | 0.06623 | 19.42 | 53.5 | 176.8 | 1034 |
| 15 | 0.04969 | 0.06465 | 19.38 | 53.38 | 176.8 | 1043 |
| 16 | 0.04860 | 0.06127 | 19.22 | 52.93 | 176.8 | 1053 |
| 17 | 0.04794 | 0.06465 | 19.34 | 53.27 | 176.8 | 1062 |
| 18 | 0.04734 | 0.06683 | 19.45 | 53.57 | 176.8 | 1072 |
| 19 | 0.04616 | 0.06482 | 19.49 | 53.69 | 176.8 | 1081 |
| 20 | 0.04551 | 0.06423 | 19.37 | 53.36 | 176.8 | 1091 |
| 21 | 0.04475 | 0.06446 | 19.58 | 53.95 | 176.8 | 1101 |
| 22 | 0.04355 | 0.06737 | 19.46 | 53.61 | 176.8 | 1111 |
| 23 | 0.04268 | 0.06720 | 19.97 | 55.02 | 176.8 | 1121 |
| 24 | 0.04210 | 0.06573 | 20.09 | 55.33 | 176.8 | 1130 |
| 25 | 0.04115 | 0.06525 | 20.08 | 55.31 | 176.8 | 1140 |
| 26 | 0.04051 | 0.06600 | 20.17 | 55.56 | 176.8 | 1149 |
| 27 | 0.03904 | 0.06653 | 20.21 | 55.68 | 176.8 | 1159 |
| 28 | 0.03840 | 0.06926 | 20.2 | 55.65 | 176.8 | 1169 |
| 29 | 0.03756 | 0.07040 | 20.26 | 55.82 | 176.8 | 1178 |

## Metrics

```json
{
  "best_val_kl": 0.060090903501136064,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.060090903501136064,
    "best_epoch": 9,
    "epochs_run": 29,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.060090817739909916,
      "MAE": 0.01267646803839964,
      "MSE": 0.00040668037476883454,
      "RMSE": 0.020166317828717133,
      "SpearmanR": 0.9210589255122072,
      "Wasserstein": 0.5507321257025175,
      "KSstat": 0.2962424471299094,
      "KL_batchmean_rows": 0.060090903501136064
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06317565367746501,
      "MAE": 0.012807440246159502,
      "MSE": 0.0004093601687147256,
      "RMSE": 0.02023265105503294,
      "SpearmanR": 0.9006578595783998,
      "Wasserstein": 0.5683941761637492,
      "KSstat": 0.2924436003683241,
      "KL_batchmean_rows": 0.06317574016297062
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/train.log"
}
```

## Notes / caveats

Option 6 final: patch_abs_sc10x8, 10f teacher_history

## Conclusion

MSWindowTransformer[patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 42: best val(chr6) KL 0.06009 @ep9 (run 29/100, cap_binding=False); test(chr9) KL 0.06318, Sp 0.9007; reload_delta=0.00e+00

