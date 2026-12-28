# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43

- **created_at:** 2026-12-28T08:01:48+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 671724, "params_trainable": 671724, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 43 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 10f`
- duration: 670.9213898181915 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1242 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.2, "used_gb": 8.96, "percent": 61.2}, "epoch_sec_median": 20.464415073394775, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09830 | 0.07222 | 21.78 | 59.99 | 176.5 | 870.1 |
| 2 | 0.06531 | 0.06745 | 20.2 | 55.64 | 176.8 | 919.5 |
| 3 | 0.06109 | 0.07269 | 20.33 | 55.99 | 176.8 | 931.8 |
| 4 | 0.05828 | 0.06538 | 20.03 | 55.17 | 176.8 | 942.3 |
| 5 | 0.05751 | 0.06310 | 20.26 | 55.81 | 176.8 | 954.3 |
| 6 | 0.05619 | 0.06287 | 20.46 | 56.38 | 176.8 | 965.5 |
| 7 | 0.05456 | 0.06123 | 20.37 | 56.11 | 176.8 | 975.9 |
| 8 | 0.05416 | 0.06347 | 20.5 | 56.47 | 176.8 | 987.6 |
| 9 | 0.05316 | 0.06138 | 20.62 | 56.79 | 176.8 | 998.9 |
| 10 | 0.05212 | 0.06049 | 20.72 | 57.09 | 176.8 | 1010 |
| 11 | 0.05171 | 0.06950 | 20.81 | 57.32 | 176.8 | 1020 |
| 12 | 0.05035 | 0.06036 | 20.9 | 57.59 | 176.8 | 1032 |
| 13 | 0.05000 | 0.06378 | 20.82 | 57.35 | 176.8 | 1042 |
| 14 | 0.04909 | 0.06217 | 20.99 | 57.81 | 176.8 | 1053 |
| 15 | 0.04841 | 0.06294 | 20.97 | 57.76 | 176.8 | 1063 |
| 16 | 0.04753 | 0.06866 | 20.96 | 57.75 | 176.8 | 1074 |
| 17 | 0.04672 | 0.06492 | 20.99 | 57.82 | 176.8 | 1084 |
| 18 | 0.04598 | 0.06596 | 21.08 | 58.07 | 176.8 | 1095 |
| 19 | 0.04483 | 0.06403 | 21.04 | 57.97 | 176.8 | 1105 |
| 20 | 0.04385 | 0.06309 | 21.26 | 58.56 | 176.8 | 1116 |
| 21 | 0.04330 | 0.06866 | 21.27 | 58.6 | 176.8 | 1126 |
| 22 | 0.04189 | 0.06457 | 20.17 | 55.55 | 176.8 | 1136 |
| 23 | 0.04129 | 0.06320 | 19.22 | 52.96 | 176.8 | 1147 |
| 24 | 0.04064 | 0.06709 | 19.18 | 52.83 | 176.8 | 1157 |
| 25 | 0.03955 | 0.06522 | 19.13 | 52.69 | 176.8 | 1168 |
| 26 | 0.03854 | 0.06931 | 19.2 | 52.89 | 176.8 | 1179 |
| 27 | 0.03789 | 0.06719 | 19.3 | 53.15 | 176.8 | 1190 |
| 28 | 0.03656 | 0.06906 | 19.89 | 54.79 | 176.8 | 1200 |
| 29 | 0.03576 | 0.06895 | 19.89 | 54.79 | 176.8 | 1211 |
| 30 | 0.03507 | 0.07065 | 20.02 | 55.15 | 176.8 | 1221 |
| 31 | 0.03417 | 0.07044 | 20.05 | 55.25 | 176.8 | 1232 |
| 32 | 0.03360 | 0.06775 | 20.07 | 55.29 | 176.8 | 1242 |

## Metrics

```json
{
  "best_val_kl": 0.060356129908489674,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.060356129908489674,
    "best_epoch": 12,
    "epochs_run": 32,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06035604348530444,
      "MAE": 0.013059028282141037,
      "MSE": 0.00041719655018535083,
      "RMSE": 0.02042538984169827,
      "SpearmanR": 0.9212364060410909,
      "Wasserstein": 0.5565428256292264,
      "KSstat": 0.29767749244712993,
      "KL_batchmean_rows": 0.060356129908489674
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06315564922213646,
      "MAE": 0.013121967034539607,
      "MSE": 0.0004252354546700572,
      "RMSE": 0.02062123795192852,
      "SpearmanR": 0.9014477552100734,
      "Wasserstein": 0.578574821596956,
      "KSstat": 0.29402624309392267,
      "KL_batchmean_rows": 0.06315573473661644
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 43: best val(chr6) KL 0.06036 @ep12 (run 32/100, cap_binding=False); test(chr9) KL 0.06316, Sp 0.9014; reload_delta=0.00e+00

