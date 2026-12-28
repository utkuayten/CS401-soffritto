# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44

- **created_at:** 2026-12-28T08:10:23+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 670572, "params_trainable": 670572, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 9 --seed 44 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 9f`
- duration: 468.26931595802307 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1177 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.34, "used_gb": 7.82, "percent": 54.1}, "epoch_sec_median": 16.97595524787903, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09692 | 0.07171 | 21.77 | 59.97 | 176.5 | 858.5 |
| 2 | 0.06501 | 0.06758 | 20.29 | 55.9 | 176.8 | 909.5 |
| 3 | 0.06190 | 0.06408 | 20.25 | 55.77 | 176.8 | 920.9 |
| 4 | 0.05941 | 0.06425 | 20.35 | 56.07 | 176.8 | 933.4 |
| 5 | 0.05800 | 0.06533 | 20.35 | 56.07 | 176.8 | 944 |
| 6 | 0.05651 | 0.06300 | 18.41 | 50.72 | 176.8 | 954.4 |
| 7 | 0.05650 | 0.06236 | 16.9 | 46.57 | 176.8 | 966.3 |
| 8 | 0.05569 | 0.06324 | 16.89 | 46.53 | 176.8 | 977.9 |
| 9 | 0.05483 | 0.06399 | 16.91 | 46.59 | 176.8 | 988.3 |
| 10 | 0.05447 | 0.06508 | 17.07 | 47.03 | 176.8 | 998.6 |
| 11 | 0.05349 | 0.06295 | 16.98 | 46.77 | 176.8 | 1009 |
| 12 | 0.05337 | 0.06546 | 17.06 | 47 | 176.8 | 1020 |
| 13 | 0.05250 | 0.06288 | 17.04 | 46.95 | 176.8 | 1030 |
| 14 | 0.05232 | 0.06754 | 17 | 46.84 | 176.8 | 1041 |
| 15 | 0.05085 | 0.06643 | 17.15 | 47.25 | 176.8 | 1052 |
| 16 | 0.05040 | 0.06463 | 17.22 | 47.44 | 176.8 | 1062 |
| 17 | 0.05036 | 0.06632 | 17.15 | 47.24 | 176.8 | 1072 |
| 18 | 0.04960 | 0.06628 | 16.22 | 44.68 | 176.8 | 1083 |
| 19 | 0.04854 | 0.06493 | 13.99 | 38.54 | 176.8 | 1093 |
| 20 | 0.04755 | 0.06830 | 14.26 | 39.29 | 176.8 | 1104 |
| 21 | 0.04680 | 0.06515 | 14.63 | 40.3 | 176.8 | 1115 |
| 22 | 0.04636 | 0.06648 | 15.05 | 41.45 | 176.8 | 1125 |
| 23 | 0.04493 | 0.06588 | 14.73 | 40.57 | 176.8 | 1135 |
| 24 | 0.04491 | 0.06715 | 14.3 | 39.39 | 176.8 | 1146 |
| 25 | 0.04420 | 0.07050 | 14.36 | 39.56 | 176.8 | 1157 |
| 26 | 0.04308 | 0.06969 | 14.8 | 40.78 | 176.8 | 1167 |
| 27 | 0.04166 | 0.06910 | 14.13 | 38.92 | 176.8 | 1177 |

## Metrics

```json
{
  "best_val_kl": 0.062360369258776895,
  "best_epoch": 7,
  "final": {
    "best_val_kl": 0.062360369258776895,
    "best_epoch": 7,
    "epochs_run": 27,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.062360285013961764,
      "MAE": 0.013120815243792843,
      "MSE": 0.00042230201279720047,
      "RMSE": 0.020549988145913866,
      "SpearmanR": 0.9184303378000316,
      "Wasserstein": 0.5643325939157543,
      "KSstat": 0.30103851963746225,
      "KL_batchmean_rows": 0.062360369258776895
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06469624936173256,
      "MAE": 0.012959225452353755,
      "MSE": 0.0004183647598377124,
      "RMSE": 0.020453966848455397,
      "SpearmanR": 0.9015499709207175,
      "Wasserstein": 0.5755336271527485,
      "KSstat": 0.29376726519337015,
      "KL_batchmean_rows": 0.06469633500220368
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s44/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 9f seed 44: best val(chr6) KL 0.06236 @ep7 (run 27/100, cap_binding=False); test(chr9) KL 0.06470, Sp 0.9015; reload_delta=0.00e+00

