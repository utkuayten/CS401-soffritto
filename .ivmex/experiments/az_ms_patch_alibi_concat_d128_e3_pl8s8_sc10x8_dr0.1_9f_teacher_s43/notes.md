# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43

- **created_at:** 2026-12-28T08:02:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 670572, "params_trainable": 670572, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 9 --seed 43 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (9f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 9f`
- duration: 629.5399169921875 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1210 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.36, "used_gb": 8.81, "percent": 60.3}, "epoch_sec_median": 20.702708959579468, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10055 | 0.07725 | 21.58 | 59.46 | 176.5 | 856.8 |
| 2 | 0.06785 | 0.06921 | 20.57 | 56.66 | 176.8 | 909.9 |
| 3 | 0.06355 | 0.07070 | 20.37 | 56.11 | 176.8 | 922.3 |
| 4 | 0.06102 | 0.06615 | 20.7 | 57.03 | 176.8 | 933.3 |
| 5 | 0.06025 | 0.06568 | 20.75 | 57.16 | 176.8 | 945 |
| 6 | 0.05849 | 0.06583 | 20.71 | 57.04 | 176.8 | 956.8 |
| 7 | 0.05714 | 0.06488 | 20.78 | 57.24 | 176.8 | 967 |
| 8 | 0.05691 | 0.06337 | 20.92 | 57.64 | 176.8 | 979 |
| 9 | 0.05545 | 0.06339 | 20.87 | 57.49 | 176.8 | 989.6 |
| 10 | 0.05489 | 0.06215 | 21.02 | 57.92 | 176.8 | 1000 |
| 11 | 0.05458 | 0.07066 | 20.95 | 57.72 | 176.8 | 1011 |
| 12 | 0.05315 | 0.06402 | 21.03 | 57.94 | 176.8 | 1021 |
| 13 | 0.05320 | 0.06403 | 21.03 | 57.94 | 176.8 | 1031 |
| 14 | 0.05220 | 0.06422 | 21.12 | 58.19 | 176.8 | 1041 |
| 15 | 0.05172 | 0.06343 | 21.26 | 58.57 | 176.8 | 1052 |
| 16 | 0.05095 | 0.07187 | 21.29 | 58.66 | 176.8 | 1062 |
| 17 | 0.05005 | 0.06265 | 21.37 | 58.86 | 176.8 | 1073 |
| 18 | 0.04901 | 0.06934 | 19.91 | 54.84 | 176.8 | 1083 |
| 19 | 0.04861 | 0.06541 | 19.12 | 52.66 | 176.8 | 1094 |
| 20 | 0.04772 | 0.06504 | 19.19 | 52.85 | 176.8 | 1105 |
| 21 | 0.04644 | 0.06613 | 19.14 | 52.72 | 176.8 | 1115 |
| 22 | 0.04605 | 0.06415 | 19.15 | 52.76 | 176.8 | 1125 |
| 23 | 0.04485 | 0.06674 | 19.5 | 53.71 | 176.8 | 1136 |
| 24 | 0.04429 | 0.06759 | 19.81 | 54.56 | 176.8 | 1147 |
| 25 | 0.04356 | 0.06780 | 19.9 | 54.83 | 176.8 | 1157 |
| 26 | 0.04261 | 0.07025 | 20.04 | 55.22 | 176.8 | 1167 |
| 27 | 0.04180 | 0.06587 | 20 | 55.1 | 176.8 | 1179 |
| 28 | 0.04060 | 0.07119 | 19.81 | 54.58 | 176.8 | 1189 |
| 29 | 0.03941 | 0.07030 | 19.74 | 54.37 | 176.8 | 1200 |
| 30 | 0.03902 | 0.06878 | 20.21 | 55.68 | 176.8 | 1210 |

## Metrics

```json
{
  "best_val_kl": 0.06214801307171133,
  "best_epoch": 10,
  "final": {
    "best_val_kl": 0.06214801307171133,
    "best_epoch": 10,
    "epochs_run": 30,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06214792813792587,
      "MAE": 0.012992146514500832,
      "MSE": 0.00041594519645472513,
      "RMSE": 0.02039473452768447,
      "SpearmanR": 0.9203854670070004,
      "Wasserstein": 0.5593490331539183,
      "KSstat": 0.2971676737160121,
      "KL_batchmean_rows": 0.06214801307171133
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06503001272179455,
      "MAE": 0.01297442363432551,
      "MSE": 0.0004236785281454193,
      "RMSE": 0.020583452775115727,
      "SpearmanR": 0.9013816335012287,
      "Wasserstein": 0.5750972798442985,
      "KSstat": 0.2911487108655617,
      "KL_batchmean_rows": 0.0650300992786555
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_9f_teacher_s43/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 9f seed 43: best val(chr6) KL 0.06215 @ep10 (run 30/100, cap_binding=False); test(chr9) KL 0.06503, Sp 0.9014; reload_delta=0.00e+00

