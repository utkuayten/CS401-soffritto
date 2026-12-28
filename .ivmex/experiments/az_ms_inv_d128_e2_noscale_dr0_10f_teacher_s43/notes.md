# Run az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43

- **created_at:** 2026-12-28T07:50:34+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 629600, "params_trainable": 629600, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 43
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 10 --seed 43 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 10f`
- duration: 435.80104184150696 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1049 MB; peak mps_driver_allocated 113 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.3, "used_gb": 8.87, "percent": 60.6}, "epoch_sec_median": 14.388817071914673, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08924 | 0.06358 | 16.03 | 44.16 | 112.4 | 808.8 |
| 2 | 0.06174 | 0.06381 | 15.12 | 41.65 | 112.7 | 851.9 |
| 3 | 0.05880 | 0.06884 | 15.04 | 41.43 | 112.7 | 858.8 |
| 4 | 0.05600 | 0.06367 | 15.17 | 41.8 | 112.7 | 866.2 |
| 5 | 0.05517 | 0.06131 | 15.1 | 41.6 | 112.7 | 873.9 |
| 6 | 0.05336 | 0.06176 | 15.26 | 42.03 | 112.7 | 883 |
| 7 | 0.05172 | 0.06056 | 15.35 | 42.27 | 112.7 | 890.3 |
| 8 | 0.05052 | 0.06264 | 15.13 | 41.68 | 112.7 | 897.8 |
| 9 | 0.04851 | 0.05991 | 15.19 | 41.84 | 112.7 | 904.8 |
| 10 | 0.04775 | 0.06195 | 14.39 | 39.64 | 112.7 | 912.5 |
| 11 | 0.04648 | 0.06407 | 14.52 | 39.99 | 112.7 | 919.6 |
| 12 | 0.04406 | 0.06120 | 14.5 | 39.94 | 112.7 | 926.4 |
| 13 | 0.04356 | 0.06336 | 14.6 | 40.21 | 112.7 | 933.6 |
| 14 | 0.04165 | 0.06552 | 14.54 | 40.06 | 112.7 | 940.8 |
| 15 | 0.03965 | 0.06395 | 14.64 | 40.34 | 112.7 | 947.7 |
| 16 | 0.03798 | 0.06771 | 14.13 | 38.92 | 112.7 | 955.7 |
| 17 | 0.03572 | 0.06711 | 14.07 | 38.76 | 112.7 | 962.8 |
| 18 | 0.03314 | 0.06765 | 13.95 | 38.43 | 112.7 | 970.2 |
| 19 | 0.03174 | 0.06950 | 14 | 38.56 | 112.7 | 977.2 |
| 20 | 0.02969 | 0.07233 | 14.02 | 38.63 | 112.7 | 984.2 |
| 21 | 0.02745 | 0.07329 | 14.05 | 38.72 | 112.7 | 991.7 |
| 22 | 0.02556 | 0.07373 | 14.13 | 38.92 | 112.7 | 998.8 |
| 23 | 0.02357 | 0.07139 | 14.08 | 38.78 | 112.7 | 1006 |
| 24 | 0.02244 | 0.07348 | 14.07 | 38.77 | 112.7 | 1013 |
| 25 | 0.02065 | 0.07197 | 14.18 | 39.05 | 112.7 | 1020 |
| 26 | 0.01938 | 0.07689 | 14.34 | 39.49 | 112.7 | 1027 |
| 27 | 0.01804 | 0.07439 | 14.23 | 39.19 | 112.7 | 1034 |
| 28 | 0.01717 | 0.07431 | 14.3 | 39.38 | 112.7 | 1042 |
| 29 | 0.01636 | 0.07466 | 14.39 | 39.64 | 112.7 | 1049 |

## Metrics

```json
{
  "best_val_kl": 0.05991482821115914,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.05991482821115914,
    "best_epoch": 9,
    "epochs_run": 29,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05991474238215757,
      "MAE": 0.012963085765944226,
      "MSE": 0.0004130537934442825,
      "RMSE": 0.020323724890981044,
      "SpearmanR": 0.9246000713065421,
      "Wasserstein": 0.5550027042984987,
      "KSstat": 0.29439199395770393,
      "KL_batchmean_rows": 0.05991482821115914
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06382782455290331,
      "MAE": 0.013124417915618306,
      "MSE": 0.00043329974198945,
      "RMSE": 0.020815853141042527,
      "SpearmanR": 0.9027856959647222,
      "Wasserstein": 0.5798470224494608,
      "KSstat": 0.28809852670349906,
      "KL_batchmean_rows": 0.06382791025642971
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s43/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 10f seed 43: best val(chr6) KL 0.05991 @ep9 (run 29/100, cap_binding=False); test(chr9) KL 0.06383, Sp 0.9028; reload_delta=0.00e+00

