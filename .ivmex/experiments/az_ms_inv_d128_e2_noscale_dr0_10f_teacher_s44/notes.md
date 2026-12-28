# Run az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44

- **created_at:** 2026-12-28T07:59:48+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=10)", "params_total": 629600, "params_trainable": 629600, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 10 --seed 44 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (10f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 10f`
- duration: 402.4505159854889 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1018 MB; peak mps_driver_allocated 113 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.3, "used_gb": 8.87, "percent": 60.6}, "epoch_sec_median": 15.292414903640747, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08613 | 0.06676 | 16.21 | 44.67 | 112.4 | 796.5 |
| 2 | 0.06101 | 0.06447 | 15.05 | 41.45 | 112.7 | 838.8 |
| 3 | 0.05877 | 0.06206 | 15.08 | 41.55 | 112.7 | 848.2 |
| 4 | 0.05657 | 0.06277 | 15.13 | 41.68 | 112.7 | 857.6 |
| 5 | 0.05432 | 0.05891 | 15.23 | 41.95 | 112.7 | 864.9 |
| 6 | 0.05274 | 0.05853 | 15.37 | 42.33 | 112.7 | 873.1 |
| 7 | 0.05139 | 0.06047 | 15.29 | 42.13 | 112.7 | 881.4 |
| 8 | 0.05003 | 0.06259 | 15.33 | 42.24 | 112.7 | 888.4 |
| 9 | 0.04849 | 0.06063 | 15.24 | 41.98 | 112.7 | 895.5 |
| 10 | 0.04721 | 0.06686 | 15.46 | 42.6 | 112.7 | 902.6 |
| 11 | 0.04582 | 0.06049 | 15.22 | 41.92 | 112.7 | 909.6 |
| 12 | 0.04433 | 0.06629 | 15.31 | 42.18 | 112.7 | 916.8 |
| 13 | 0.04226 | 0.06310 | 15.36 | 42.32 | 112.7 | 924.3 |
| 14 | 0.04054 | 0.06483 | 15.4 | 42.43 | 112.7 | 931.6 |
| 15 | 0.03851 | 0.06615 | 15.38 | 42.38 | 112.7 | 938.8 |
| 16 | 0.03618 | 0.06622 | 15.32 | 42.22 | 112.7 | 945.6 |
| 17 | 0.03445 | 0.06849 | 15.5 | 42.71 | 112.7 | 952.8 |
| 18 | 0.03247 | 0.06778 | 15.62 | 43.03 | 112.7 | 960.5 |
| 19 | 0.03023 | 0.06902 | 15.58 | 42.91 | 112.7 | 967.5 |
| 20 | 0.02798 | 0.07324 | 14.59 | 40.21 | 112.7 | 974.8 |
| 21 | 0.02584 | 0.07126 | 13.94 | 38.39 | 112.7 | 982.1 |
| 22 | 0.02439 | 0.07128 | 13.76 | 37.91 | 112.7 | 989.2 |
| 23 | 0.02254 | 0.07190 | 13.86 | 38.17 | 112.7 | 996.5 |
| 24 | 0.02128 | 0.07476 | 13.76 | 37.91 | 112.7 | 1003 |
| 25 | 0.01967 | 0.07200 | 13.96 | 38.45 | 112.7 | 1010 |
| 26 | 0.01822 | 0.07629 | 13.84 | 38.12 | 112.7 | 1018 |

## Metrics

```json
{
  "best_val_kl": 0.0585287676837149,
  "best_epoch": 6,
  "final": {
    "best_val_kl": 0.0585287676837149,
    "best_epoch": 6,
    "epochs_run": 26,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05852868279076326,
      "MAE": 0.012557003351898932,
      "MSE": 0.0003921350710194385,
      "RMSE": 0.01980240063778729,
      "SpearmanR": 0.9245146599108465,
      "Wasserstein": 0.5457405348582328,
      "KSstat": 0.29420317220543807,
      "KL_batchmean_rows": 0.0585287676837149
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06392497307488475,
      "MAE": 0.012897802822610317,
      "MSE": 0.00042564363965466037,
      "RMSE": 0.020631132776817183,
      "SpearmanR": 0.901978594860682,
      "Wasserstein": 0.5758971329941026,
      "KSstat": 0.28671731123388583,
      "KL_batchmean_rows": 0.06392505858265014
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s44/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 10f seed 44: best val(chr6) KL 0.05853 @ep6 (run 26/100, cap_binding=False); test(chr9) KL 0.06392, Sp 0.9020; reload_delta=0.00e+00

