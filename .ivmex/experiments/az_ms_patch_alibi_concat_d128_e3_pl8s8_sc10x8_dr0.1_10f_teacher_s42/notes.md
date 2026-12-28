# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42

- **created_at:** 2026-12-28T07:47:17+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 671724, "params_trainable": 671724, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 42 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 10f`
- duration: 673.1995222568512 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1244 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.34, "used_gb": 8.83, "percent": 60.4}, "epoch_sec_median": 19.665142059326172, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10089 | 0.07105 | 19.38 | 53.38 | 176.5 | 865.5 |
| 2 | 0.06400 | 0.06519 | 19.53 | 53.79 | 176.8 | 915.1 |
| 3 | 0.06006 | 0.06723 | 19.39 | 53.41 | 176.8 | 926.4 |
| 4 | 0.05768 | 0.06260 | 19.49 | 53.69 | 176.8 | 936.6 |
| 5 | 0.05648 | 0.05997 | 19.53 | 53.79 | 176.8 | 948.3 |
| 6 | 0.05528 | 0.06300 | 19.29 | 53.15 | 176.8 | 960.3 |
| 7 | 0.05484 | 0.05953 | 19.38 | 53.38 | 176.8 | 970.6 |
| 8 | 0.05386 | 0.05987 | 19.38 | 53.4 | 176.8 | 981.5 |
| 9 | 0.05280 | 0.05857 | 19.2 | 52.89 | 176.8 | 991.8 |
| 10 | 0.05194 | 0.06373 | 19.23 | 52.97 | 176.8 | 1003 |
| 11 | 0.05098 | 0.06193 | 19.24 | 53 | 176.8 | 1013 |
| 12 | 0.05129 | 0.06015 | 19.43 | 53.53 | 176.8 | 1023 |
| 13 | 0.04996 | 0.05838 | 19.6 | 53.99 | 176.8 | 1034 |
| 14 | 0.04931 | 0.06439 | 19.75 | 54.39 | 176.8 | 1045 |
| 15 | 0.04839 | 0.06389 | 19.59 | 53.97 | 176.8 | 1056 |
| 16 | 0.04721 | 0.06091 | 19.36 | 53.34 | 176.8 | 1066 |
| 17 | 0.04665 | 0.06582 | 19.67 | 54.17 | 176.8 | 1077 |
| 18 | 0.04569 | 0.06687 | 19.75 | 54.41 | 176.8 | 1087 |
| 19 | 0.04454 | 0.06214 | 19.69 | 54.24 | 176.8 | 1097 |
| 20 | 0.04365 | 0.06457 | 19.62 | 54.05 | 176.8 | 1108 |
| 21 | 0.04297 | 0.06397 | 20.14 | 55.49 | 176.8 | 1119 |
| 22 | 0.04182 | 0.06706 | 20.13 | 55.44 | 176.8 | 1130 |
| 23 | 0.04081 | 0.06555 | 20.53 | 56.57 | 176.8 | 1140 |
| 24 | 0.03989 | 0.06355 | 20.55 | 56.6 | 176.8 | 1151 |
| 25 | 0.03861 | 0.06792 | 20.64 | 56.85 | 176.8 | 1162 |
| 26 | 0.03757 | 0.06599 | 20.63 | 56.84 | 176.8 | 1172 |
| 27 | 0.03632 | 0.07022 | 20.75 | 57.15 | 176.8 | 1182 |
| 28 | 0.03564 | 0.06923 | 20.78 | 57.24 | 176.8 | 1193 |
| 29 | 0.03515 | 0.06872 | 20.38 | 56.15 | 176.8 | 1203 |
| 30 | 0.03413 | 0.06277 | 20.06 | 55.27 | 176.8 | 1213 |
| 31 | 0.03291 | 0.06922 | 20.17 | 55.57 | 176.8 | 1224 |
| 32 | 0.03238 | 0.06818 | 20.14 | 55.49 | 176.8 | 1234 |
| 33 | 0.03137 | 0.06938 | 20.38 | 56.13 | 176.8 | 1244 |

## Metrics

```json
{
  "best_val_kl": 0.05837994428559733,
  "best_epoch": 13,
  "final": {
    "best_val_kl": 0.05837994428559733,
    "best_epoch": 13,
    "epochs_run": 33,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05837985901876224,
      "MAE": 0.012511840453450955,
      "MSE": 0.00039461583728856516,
      "RMSE": 0.01986493990145868,
      "SpearmanR": 0.924357956201499,
      "Wasserstein": 0.538195560908815,
      "KSstat": 0.2967333836858006,
      "KL_batchmean_rows": 0.05837994428559733
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06285226397693143,
      "MAE": 0.012803150296101072,
      "MSE": 0.00041024050816572876,
      "RMSE": 0.020254394786458785,
      "SpearmanR": 0.9029631553288023,
      "Wasserstein": 0.5762611317395636,
      "KSstat": 0.293191758747698,
      "KL_batchmean_rows": 0.06285234841193942
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s42/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 42: best val(chr6) KL 0.05838 @ep13 (run 33/100, cap_binding=False); test(chr9) KL 0.06285, Sp 0.9030; reload_delta=0.00e+00

