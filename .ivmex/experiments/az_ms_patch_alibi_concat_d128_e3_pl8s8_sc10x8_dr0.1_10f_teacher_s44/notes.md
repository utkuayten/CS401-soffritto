# Run az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44

- **created_at:** 2026-12-28T08:10:46+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 671724, "params_trainable": 671724, "arch_hparams": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}, "mode": "teacher_history", "scales": [[10, 8]], "lr": 0.000888761547323652, "weight_decay": 0.0021188670092819975, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat", "d_model": 128, "e_layers": 3, "n_heads": 4, "d_ff": 512, "patch_len": 8, "patch_stride": 8, "scales": [[10, 8]], "seq_len": 32, "dropout": 0.1}' --mode teacher_history --n_features 10 --seed 44 --epochs 100 --patience 20 --lr 0.000888761547323652 --weight_decay 0.0021188670092819975 --batch_size 128 --device mps --run_id az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: patch_alibi_sc10x8 (10f, teacher_history)' --notes 'Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history' --tags opt6 ms_window patch_alibi_sc10x8 10f`
- duration: 535.4076669216156 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1223 MB; peak mps_driver_allocated 177 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.16, "used_gb": 7.01, "percent": 49.0}, "epoch_sec_median": 16.97455406188965, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [[10, 8]] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10473 | 0.07043 | 21.36 | 58.85 | 176.5 | 862.7 |
| 2 | 0.06445 | 0.06800 | 19.98 | 55.05 | 176.8 | 915 |
| 3 | 0.06122 | 0.06398 | 20.4 | 56.19 | 176.8 | 926.6 |
| 4 | 0.05845 | 0.06386 | 20.18 | 55.58 | 176.8 | 938.4 |
| 5 | 0.05735 | 0.06361 | 20.33 | 56 | 176.8 | 949.4 |
| 6 | 0.05575 | 0.06250 | 20.35 | 56.06 | 176.8 | 960.1 |
| 7 | 0.05566 | 0.06179 | 20.4 | 56.21 | 176.8 | 970.5 |
| 8 | 0.05438 | 0.06136 | 18.97 | 52.27 | 176.8 | 981.7 |
| 9 | 0.05341 | 0.06194 | 16.85 | 46.43 | 176.8 | 992.4 |
| 10 | 0.05319 | 0.06367 | 16.97 | 46.76 | 176.8 | 1003 |
| 11 | 0.05224 | 0.06129 | 16.88 | 46.5 | 176.8 | 1013 |
| 12 | 0.05163 | 0.06579 | 16.95 | 46.68 | 176.8 | 1024 |
| 13 | 0.05059 | 0.06194 | 17.01 | 46.86 | 176.8 | 1035 |
| 14 | 0.05040 | 0.06374 | 17.03 | 46.93 | 176.8 | 1045 |
| 15 | 0.04908 | 0.06436 | 17.06 | 47.01 | 176.8 | 1056 |
| 16 | 0.04853 | 0.06238 | 17.01 | 46.87 | 176.8 | 1067 |
| 17 | 0.04802 | 0.06423 | 17.07 | 47.01 | 176.8 | 1077 |
| 18 | 0.04719 | 0.06447 | 17.27 | 47.59 | 176.8 | 1087 |
| 19 | 0.04628 | 0.06363 | 17.11 | 47.15 | 176.8 | 1098 |
| 20 | 0.04538 | 0.06512 | 16.74 | 46.1 | 176.8 | 1109 |
| 21 | 0.04457 | 0.06498 | 13.96 | 38.45 | 176.8 | 1119 |
| 22 | 0.04388 | 0.06462 | 13.98 | 38.52 | 176.8 | 1129 |
| 23 | 0.04298 | 0.06600 | 14.69 | 40.48 | 176.8 | 1140 |
| 24 | 0.04219 | 0.06423 | 15.26 | 42.03 | 176.8 | 1150 |
| 25 | 0.04103 | 0.06798 | 14.69 | 40.48 | 176.8 | 1161 |
| 26 | 0.04038 | 0.06640 | 14.03 | 38.66 | 176.8 | 1171 |
| 27 | 0.03901 | 0.06658 | 14.38 | 39.63 | 176.8 | 1182 |
| 28 | 0.03863 | 0.06816 | 15.11 | 41.63 | 176.8 | 1192 |
| 29 | 0.03778 | 0.06597 | 14.15 | 38.98 | 176.8 | 1203 |
| 30 | 0.03728 | 0.06723 | 12.93 | 35.63 | 176.8 | 1213 |
| 31 | 0.03624 | 0.06693 | 12.32 | 33.94 | 176.8 | 1223 |

## Metrics

```json
{
  "best_val_kl": 0.06129247436350566,
  "best_epoch": 11,
  "final": {
    "best_val_kl": 0.06129247436350566,
    "best_epoch": 11,
    "epochs_run": 31,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06129238925615932,
      "MAE": 0.01306519874058762,
      "MSE": 0.00041995001050540356,
      "RMSE": 0.0204926818768409,
      "SpearmanR": 0.920607675899097,
      "Wasserstein": 0.5629322376027933,
      "KSstat": 0.2990370090634441,
      "KL_batchmean_rows": 0.06129247436350566
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.0653327528908982,
      "MAE": 0.0134485189303576,
      "MSE": 0.0004457557741145088,
      "RMSE": 0.02111292907472833,
      "SpearmanR": 0.898110408832228,
      "Wasserstein": 0.5926086874216451,
      "KSstat": 0.29316298342541436,
      "KL_batchmean_rows": 0.06533283752631087
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_patch_alibi_concat_d128_e3_pl8s8_sc10x8_dr0.1_10f_teacher_s44/train.log"
}
```

## Notes / caveats

Option 6 final: patch family with ALiBi relative position bias + coarse tokens (val matched-ablation best RPE), teacher_history

## Conclusion

MSWindowTransformer[patch_alibi_concat_d128_e3_h4_pl8s8_sc10x8_dr0.1][teacher_history] 10f seed 44: best val(chr6) KL 0.06129 @ep11 (run 31/100, cap_binding=False); test(chr9) KL 0.06533, Sp 0.8981; reload_delta=0.00e+00

