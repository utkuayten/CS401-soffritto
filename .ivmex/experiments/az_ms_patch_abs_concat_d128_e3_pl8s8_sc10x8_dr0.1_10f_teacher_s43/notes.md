# Run az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43

- **created_at:** 2026-12-28T07:58:13+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 673248, "params_trainable": 673248, "arch_hparams": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 43 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_abs_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch_abs_sc10x8, 10f teacher_history' --tags opt6 ms_window patch_abs_sc10x8 10f`
- duration: 652.2318019866943 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1204 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.22, "used_gb": 8.95, "percent": 61.1}, "epoch_sec_median": 19.93017578125, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10023 | 0.07108 | 20.04 | 55.19 | 176.5 | 862.3 |
| 2 | 0.06693 | 0.06706 | 18.88 | 52.02 | 176.8 | 911.9 |
| 3 | 0.06221 | 0.07020 | 18.86 | 51.96 | 176.8 | 922.4 |
| 4 | 0.05928 | 0.06530 | 19.05 | 52.47 | 176.8 | 932.1 |
| 5 | 0.05850 | 0.06268 | 19.1 | 52.61 | 176.8 | 942.3 |
| 6 | 0.05710 | 0.06320 | 19.13 | 52.71 | 176.8 | 952.4 |
| 7 | 0.05564 | 0.06104 | 19.26 | 53.06 | 176.8 | 962.2 |
| 8 | 0.05485 | 0.06186 | 19.27 | 53.08 | 176.8 | 972.4 |
| 9 | 0.05361 | 0.06197 | 19.25 | 53.04 | 176.8 | 982.2 |
| 10 | 0.05276 | 0.06056 | 18.87 | 51.97 | 176.8 | 992.7 |
| 11 | 0.05253 | 0.07291 | 19.66 | 54.15 | 176.8 | 1002 |
| 12 | 0.05110 | 0.06050 | 19.71 | 54.29 | 176.8 | 1012 |
| 13 | 0.05199 | 0.06163 | 19.68 | 54.2 | 176.8 | 1022 |
| 14 | 0.05028 | 0.06122 | 19.48 | 53.66 | 176.8 | 1032 |
| 15 | 0.04938 | 0.06303 | 19.44 | 53.56 | 176.8 | 1042 |
| 16 | 0.04857 | 0.07101 | 19.7 | 54.27 | 176.8 | 1051 |
| 17 | 0.04776 | 0.06213 | 19.93 | 54.9 | 176.8 | 1061 |
| 18 | 0.04667 | 0.06557 | 19.47 | 53.64 | 176.8 | 1071 |
| 19 | 0.04633 | 0.06559 | 20.24 | 55.77 | 176.8 | 1080 |
| 20 | 0.04540 | 0.06327 | 20.21 | 55.68 | 176.8 | 1090 |
| 21 | 0.04435 | 0.06578 | 20.19 | 55.61 | 176.8 | 1100 |
| 22 | 0.04336 | 0.06704 | 20.41 | 56.21 | 176.8 | 1110 |
| 23 | 0.04244 | 0.06597 | 20.35 | 56.06 | 176.8 | 1119 |
| 24 | 0.04204 | 0.06753 | 20.26 | 55.81 | 176.8 | 1128 |
| 25 | 0.04094 | 0.06824 | 20.36 | 56.08 | 176.8 | 1138 |
| 26 | 0.04005 | 0.06752 | 20.43 | 56.28 | 176.8 | 1148 |
| 27 | 0.03902 | 0.06470 | 20.27 | 55.85 | 176.8 | 1157 |
| 28 | 0.03821 | 0.07165 | 20.53 | 56.56 | 176.8 | 1166 |
| 29 | 0.03746 | 0.06826 | 20.51 | 56.5 | 176.8 | 1176 |
| 30 | 0.03694 | 0.06753 | 20.58 | 56.68 | 176.8 | 1185 |
| 31 | 0.03565 | 0.07186 | 20.67 | 56.95 | 176.8 | 1195 |
| 32 | 0.03472 | 0.06864 | 20.64 | 56.87 | 176.8 | 1204 |

## Metrics

```json
{
  "best_val_kl": 0.06049621198832809,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.06049621198832809,
    "best_epoch": 12,
    "epochs_run": 32,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.060496126748963715,
      "MAE": 0.012966982529913502,
      "MSE": 0.00041263035220212216,
      "RMSE": 0.020313304807493097,
      "SpearmanR": 0.9212709575607346,
      "Wasserstein": 0.5562088323213743,
      "KSstat": 0.29869712990936553,
      "KL_batchmean_rows": 0.06049621198832809
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06291692388668807,
      "MAE": 0.013070886673218337,
      "MSE": 0.00042068611344816875,
      "RMSE": 0.020510634155192976,
      "SpearmanR": 0.9014632798662352,
      "Wasserstein": 0.5762721355407531,
      "KSstat": 0.2947744014732965,
      "KL_batchmean_rows": 0.06291700880391382
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_abs_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s43/train.log"
}
```

## Notes / caveats

Option 6 final: patch_abs_sc10x8, 10f teacher_history

## Conclusion

MSWindowTransformer[patch_abs_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 43: best val(chr6) KL 0.06050 @ep12 (run 32/100, cap_binding=False); test(chr9) KL 0.06292, Sp 0.9015; reload_delta=0.00e+00

