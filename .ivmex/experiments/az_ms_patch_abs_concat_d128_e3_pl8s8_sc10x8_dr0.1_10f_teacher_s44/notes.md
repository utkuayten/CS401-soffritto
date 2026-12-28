# Run az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44

- **created_at:** 2026-12-28T08:08:01+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 673248, "params_trainable": 673248, "arch_hparams": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 44 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch_abs_sc10x8, 10f teacher_history' --tags opt6 ms_window patch_abs_sc10x8 10f`
- duration: 489.66834688186646 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1137 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.75, "used_gb": 8.41, "percent": 57.8}, "epoch_sec_median": 19.07962393760681, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10521 | 0.07203 | 20.53 | 56.54 | 176.5 | 850.9 |
| 2 | 0.06645 | 0.06765 | 19.52 | 53.79 | 176.8 | 901.6 |
| 3 | 0.06289 | 0.06464 | 19.52 | 53.78 | 176.8 | 913 |
| 4 | 0.05942 | 0.06501 | 19.73 | 54.36 | 176.8 | 923 |
| 5 | 0.05763 | 0.06388 | 19.75 | 54.4 | 176.8 | 932.6 |
| 6 | 0.05601 | 0.06153 | 18.95 | 52.2 | 176.8 | 944.6 |
| 7 | 0.05583 | 0.06235 | 19.76 | 54.44 | 176.8 | 954.6 |
| 8 | 0.05468 | 0.06176 | 19.25 | 53.04 | 176.8 | 963.9 |
| 9 | 0.05337 | 0.06238 | 19.95 | 54.96 | 176.8 | 973.6 |
| 10 | 0.05307 | 0.06225 | 19.89 | 54.79 | 176.8 | 983.3 |
| 11 | 0.05205 | 0.06188 | 19.91 | 54.86 | 176.8 | 992.7 |
| 12 | 0.05160 | 0.06212 | 19.83 | 54.62 | 176.8 | 1003 |
| 13 | 0.05073 | 0.06159 | 19.76 | 54.44 | 176.8 | 1012 |
| 14 | 0.05005 | 0.06477 | 19.08 | 52.56 | 176.8 | 1022 |
| 15 | 0.04871 | 0.06558 | 16.63 | 45.82 | 176.8 | 1031 |
| 16 | 0.04829 | 0.06316 | 16.57 | 45.66 | 176.8 | 1041 |
| 17 | 0.04739 | 0.06572 | 16.6 | 45.72 | 176.8 | 1050 |
| 18 | 0.04667 | 0.06537 | 16.76 | 46.18 | 176.8 | 1060 |
| 19 | 0.04570 | 0.06336 | 16.68 | 45.96 | 176.8 | 1070 |
| 20 | 0.04495 | 0.06502 | 16.67 | 45.92 | 176.8 | 1079 |
| 21 | 0.04436 | 0.06529 | 16.66 | 45.9 | 176.8 | 1089 |
| 22 | 0.04350 | 0.06449 | 16.68 | 45.96 | 176.8 | 1098 |
| 23 | 0.04240 | 0.06432 | 16.8 | 46.28 | 176.8 | 1108 |
| 24 | 0.04168 | 0.06513 | 16.77 | 46.2 | 176.8 | 1118 |
| 25 | 0.04038 | 0.06509 | 16.78 | 46.24 | 176.8 | 1127 |
| 26 | 0.03992 | 0.06557 | 16.74 | 46.1 | 176.8 | 1137 |

## Metrics

```json
{
  "best_val_kl": 0.06153195113213761,
  "best_epoch": 6,
  "final": {
    "best_val_kl": 0.06153195113213761,
    "best_epoch": 6,
    "epochs_run": 26,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0615318665250563,
      "MAE": 0.012826959900517739,
      "MSE": 0.0004137525651478225,
      "RMSE": 0.02034090866082001,
      "SpearmanR": 0.9208494665326703,
      "Wasserstein": 0.5580245171447552,
      "KSstat": 0.2957703927492447,
      "KL_batchmean_rows": 0.06153195113213761
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06317399363193864,
      "MAE": 0.01275007195239947,
      "MSE": 0.0004091412560189846,
      "RMSE": 0.020227240444978763,
      "SpearmanR": 0.9027702036598976,
      "Wasserstein": 0.5671970106087206,
      "KSstat": 0.2906595303867403,
      "KL_batchmean_rows": 0.06317407781906549
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/train.log"
}
```

## Notes / caveats

Option 6 final: patch_abs_sc10x8, 10f teacher_history

## Conclusion

MSWindowTransformer[patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 44: best val(chr6) KL 0.06153 @ep6 (run 26/100, cap_binding=False); test(chr9) KL 0.06317, Sp 0.9028; reload_delta=0.00e+00

