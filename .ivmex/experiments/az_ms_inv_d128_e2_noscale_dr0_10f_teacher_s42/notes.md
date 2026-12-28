# Run az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42

- **created_at:** 2026-12-28T07:43:15+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 629600, "params_trainable": 629600, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 42
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 10 --seed 42 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 10f`
- duration: 430.33623027801514 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1042 MB; peak mps_driver_allocated 113 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.17, "used_gb": 8.99, "percent": 61.4}, "epoch_sec_median": 14.332587003707886, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08958 | 0.06688 | 14.73 | 40.58 | 112.4 | 802.5 |
| 2 | 0.06118 | 0.06187 | 14.31 | 39.43 | 112.7 | 844.9 |
| 3 | 0.05810 | 0.06608 | 14.12 | 38.91 | 112.7 | 854.1 |
| 4 | 0.05557 | 0.05884 | 14.2 | 39.11 | 112.7 | 861.2 |
| 5 | 0.05389 | 0.05968 | 14.47 | 39.85 | 112.7 | 868.3 |
| 6 | 0.05316 | 0.06245 | 14.26 | 39.29 | 112.7 | 876.1 |
| 7 | 0.05127 | 0.05848 | 14.32 | 39.44 | 112.7 | 883.3 |
| 8 | 0.04946 | 0.06655 | 14.1 | 38.85 | 112.7 | 890.6 |
| 9 | 0.04852 | 0.05832 | 14.24 | 39.24 | 112.7 | 897.9 |
| 10 | 0.04619 | 0.06295 | 14.33 | 39.48 | 112.7 | 906.1 |
| 11 | 0.04481 | 0.06265 | 13.99 | 38.54 | 112.7 | 913.2 |
| 12 | 0.04352 | 0.06591 | 14.11 | 38.86 | 112.7 | 920.6 |
| 13 | 0.04117 | 0.06309 | 14.07 | 38.76 | 112.7 | 927.6 |
| 14 | 0.03940 | 0.06458 | 14.16 | 39.02 | 112.7 | 934.8 |
| 15 | 0.03703 | 0.06778 | 14.29 | 39.35 | 112.7 | 941.6 |
| 16 | 0.03564 | 0.06662 | 14.15 | 38.99 | 112.7 | 949.1 |
| 17 | 0.03263 | 0.06547 | 14.29 | 39.37 | 112.7 | 956.1 |
| 18 | 0.03112 | 0.06642 | 14.55 | 40.1 | 112.7 | 963.1 |
| 19 | 0.02883 | 0.06892 | 14.48 | 39.89 | 112.7 | 970.5 |
| 20 | 0.02699 | 0.07039 | 14.35 | 39.52 | 112.7 | 977.3 |
| 21 | 0.02549 | 0.07125 | 14.37 | 39.6 | 112.7 | 984.4 |
| 22 | 0.02358 | 0.07160 | 14.37 | 39.58 | 112.7 | 991.6 |
| 23 | 0.02161 | 0.07160 | 14.5 | 39.94 | 112.7 | 998.6 |
| 24 | 0.02033 | 0.07508 | 14.46 | 39.84 | 112.7 | 1006 |
| 25 | 0.01877 | 0.08031 | 14.65 | 40.35 | 112.7 | 1013 |
| 26 | 0.01756 | 0.07382 | 14.53 | 40.03 | 112.7 | 1020 |
| 27 | 0.01657 | 0.08082 | 14.37 | 39.6 | 112.7 | 1027 |
| 28 | 0.01534 | 0.07717 | 14.77 | 40.68 | 112.7 | 1034 |
| 29 | 0.01448 | 0.07614 | 15.11 | 41.64 | 112.7 | 1042 |

## Metrics

```json
{
  "best_val_kl": 0.058321153289241735,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.058321153289241735,
    "best_epoch": 9,
    "epochs_run": 29,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05832106725667619,
      "MAE": 0.012590417870041214,
      "MSE": 0.00039310113749754295,
      "RMSE": 0.019826778293448054,
      "SpearmanR": 0.9245833427292562,
      "Wasserstein": 0.5398358527422731,
      "KSstat": 0.2938821752265861,
      "KL_batchmean_rows": 0.058321153289241735
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06541565247896698,
      "MAE": 0.0131566585696616,
      "MSE": 0.0004402228100735687,
      "RMSE": 0.020981487317956484,
      "SpearmanR": 0.9005616999971944,
      "Wasserstein": 0.5803418002949436,
      "KSstat": 0.2879258747697974,
      "KL_batchmean_rows": 0.06541573891543112
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 10f seed 42: best val(chr6) KL 0.05832 @ep9 (run 29/100, cap_binding=False); test(chr9) KL 0.06542, Sp 0.9006; reload_delta=0.00e+00

