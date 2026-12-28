# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42

- **created_at:** 2026-12-28T07:51:59+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 670572, "params_trainable": 670572, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 9 --seed 42 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 9f`
- duration: 555.4760859012604 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1176 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.21, "used_gb": 8.96, "percent": 61.2}, "epoch_sec_median": 20.111363887786865, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10291 | 0.07246 | 21.62 | 59.56 | 176.5 | 856.4 |
| 2 | 0.06615 | 0.06636 | 20.18 | 55.59 | 176.8 | 908.3 |
| 3 | 0.06195 | 0.06828 | 20.52 | 56.52 | 176.8 | 920.4 |
| 4 | 0.05976 | 0.06615 | 20.66 | 56.91 | 176.8 | 930.8 |
| 5 | 0.05863 | 0.06262 | 20.58 | 56.71 | 176.8 | 942 |
| 6 | 0.05694 | 0.06615 | 20.65 | 56.9 | 176.8 | 954 |
| 7 | 0.05702 | 0.06185 | 20.78 | 57.24 | 176.8 | 964.5 |
| 8 | 0.05544 | 0.06398 | 20.73 | 57.11 | 176.8 | 976.1 |
| 9 | 0.05538 | 0.06251 | 20.11 | 55.4 | 176.8 | 986.3 |
| 10 | 0.05399 | 0.06620 | 20.25 | 55.79 | 176.8 | 996.7 |
| 11 | 0.05313 | 0.06326 | 20.08 | 55.33 | 176.8 | 1007 |
| 12 | 0.05362 | 0.06346 | 20.27 | 55.85 | 176.8 | 1018 |
| 13 | 0.05244 | 0.06226 | 20.01 | 55.14 | 176.8 | 1028 |
| 14 | 0.05131 | 0.06459 | 19.22 | 52.95 | 176.8 | 1039 |
| 15 | 0.05064 | 0.06670 | 19.08 | 52.57 | 176.8 | 1049 |
| 16 | 0.05008 | 0.06334 | 18.91 | 52.1 | 176.8 | 1060 |
| 17 | 0.04917 | 0.06877 | 19.2 | 52.89 | 176.8 | 1070 |
| 18 | 0.04842 | 0.06587 | 19.26 | 53.07 | 176.8 | 1080 |
| 19 | 0.04741 | 0.06324 | 19.06 | 52.51 | 176.8 | 1091 |
| 20 | 0.04690 | 0.06552 | 19.37 | 53.36 | 176.8 | 1102 |
| 21 | 0.04597 | 0.06440 | 19.37 | 53.37 | 176.8 | 1112 |
| 22 | 0.04473 | 0.06640 | 19.27 | 53.08 | 176.8 | 1122 |
| 23 | 0.04415 | 0.06632 | 19.58 | 53.95 | 176.8 | 1133 |
| 24 | 0.04330 | 0.06750 | 19.75 | 54.4 | 176.8 | 1144 |
| 25 | 0.04226 | 0.06737 | 20.12 | 55.42 | 176.8 | 1155 |
| 26 | 0.04135 | 0.06565 | 20.21 | 55.69 | 176.8 | 1165 |
| 27 | 0.04035 | 0.06683 | 20.34 | 56.04 | 176.8 | 1176 |

## Metrics

```json
{
  "best_val_kl": 0.0618505985715238,
  "best_epoch": 7,
  "final": {
    "best_val_kl": 0.0618505985715238,
    "best_epoch": 7,
    "epochs_run": 27,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.061850512963220576,
      "MAE": 0.013046010599259047,
      "MSE": 0.0004111468640964927,
      "RMSE": 0.02027675674501454,
      "SpearmanR": 0.9192231717207274,
      "Wasserstein": 0.5647509824940755,
      "KSstat": 0.3045506042296072,
      "KL_batchmean_rows": 0.0618505985715238
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06573723337035364,
      "MAE": 0.013201914405927306,
      "MSE": 0.0004268338731105649,
      "RMSE": 0.020659958206892988,
      "SpearmanR": 0.8986884285736334,
      "Wasserstein": 0.5920042155680557,
      "KSstat": 0.29675989871086556,
      "KL_batchmean_rows": 0.06573731859744583
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s42/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 9f seed 42: best val(chr6) KL 0.06185 @ep7 (run 27/100, cap_binding=False); test(chr9) KL 0.06574, Sp 0.8987; reload_delta=0.00e+00

