# Run az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44

- **created_at:** 2026-12-28T08:04:30+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)

## What was run

- model: `{"name": "MSWindowTransformer[teacher_history](enc_in=9)", "params_total": 613216, "params_trainable": 613216, "arch_hparams": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}, "mode": "teacher_history", "scales": [], "lr": 0.0024036888356863883, "weight_decay": 0.0004236814527087084, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 128, "epochs": 100, "patience": 20, "min_delta": 1e-05, "tag": "inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16, "pred_len": 1}`
- seed: 44
- code: commit 5b3d1bcf59bde23c346a5f667cf82ac6a80c4f72 branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/train_ms_window.py --arch_config '{"fine_mode": "inv", "d_model": 128, "e_layers": 2, "n_heads": 4, "d_ff": 512, "dropout": 0.0, "scales": [], "seq_len": 32, "pos_enc": "abs", "fusion": "concat"}' --mode teacher_history --n_features 9 --seed 44 --epochs 100 --patience 20 --lr 0.0024036888356863883 --weight_decay 0.0004236814527087084 --batch_size 128 --device mps --run_id az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 6 multi-scale windowed transformer final: inv_noscale (9f, teacher_history)' --notes 'Option 6 final: inv_noscale, 10f teacher_history' --tags opt6 ms_window inv_noscale 9f`
- duration: 374.01317524909973 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 1009 MB; peak mps_driver_allocated 105 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.36, "used_gb": 8.82, "percent": 60.3}, "epoch_sec_median": 14.565491914749146, "steps_per_epoch": 363}`

## Eval protocol

Multi-scale windowed protocol (same windows as multiarch_hic): seq_len=32, label_len=16, pred_len=1; val chr6 = 3310 windows (target rows [seq_len:] of chr6), test chr9 = 2172 windows; coarse scales [] (avg-pooled blocks of the same chromosome, zero+mask when a block starts before the chromosome); scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.08537 | 0.07619 | 15.41 | 42.45 | 104.4 | 798.6 |
| 2 | 0.06202 | 0.06840 | 13.8 | 38.01 | 104.7 | 838.2 |
| 3 | 0.05984 | 0.06411 | 13.75 | 37.88 | 104.7 | 849.9 |
| 4 | 0.05724 | 0.06388 | 13.76 | 37.91 | 104.7 | 857.3 |
| 5 | 0.05530 | 0.06157 | 13.91 | 38.32 | 104.7 | 865.9 |
| 6 | 0.05420 | 0.06182 | 13.83 | 38.09 | 104.7 | 872.8 |
| 7 | 0.05256 | 0.06428 | 13.81 | 38.04 | 104.7 | 880.8 |
| 8 | 0.05151 | 0.06616 | 14.4 | 39.66 | 104.7 | 887.5 |
| 9 | 0.04976 | 0.06291 | 14.44 | 39.77 | 104.7 | 894.7 |
| 10 | 0.04866 | 0.06762 | 14.57 | 40.13 | 104.7 | 902 |
| 11 | 0.04707 | 0.06377 | 14.5 | 39.96 | 104.7 | 909.2 |
| 12 | 0.04574 | 0.07273 | 14.58 | 40.17 | 104.7 | 916.5 |
| 13 | 0.04336 | 0.06571 | 14.48 | 39.89 | 104.7 | 923.5 |
| 14 | 0.04194 | 0.06783 | 14.59 | 40.2 | 104.7 | 930.6 |
| 15 | 0.04008 | 0.06949 | 14.03 | 38.64 | 104.7 | 937.7 |
| 16 | 0.03871 | 0.06799 | 14.66 | 40.39 | 104.7 | 945.2 |
| 17 | 0.03673 | 0.07033 | 14.63 | 40.3 | 104.7 | 952 |
| 18 | 0.03471 | 0.07013 | 14.32 | 39.45 | 104.7 | 959 |
| 19 | 0.03267 | 0.07014 | 14.75 | 40.64 | 104.7 | 966.3 |
| 20 | 0.03083 | 0.07543 | 14.76 | 40.67 | 104.7 | 973.4 |
| 21 | 0.02946 | 0.07121 | 14.71 | 40.52 | 104.7 | 980.9 |
| 22 | 0.02757 | 0.07340 | 14.79 | 40.74 | 104.7 | 987.6 |
| 23 | 0.02614 | 0.07262 | 14.94 | 41.15 | 104.7 | 995 |
| 24 | 0.02480 | 0.07464 | 14.98 | 41.26 | 104.7 | 1002 |
| 25 | 0.02294 | 0.07323 | 15.01 | 41.34 | 104.7 | 1009 |

## Metrics

```json
{
  "best_val_kl": 0.061573681730518165,
  "best_epoch": 5,
  "final": {
    "best_val_kl": 0.061573681730518165,
    "best_epoch": 5,
    "epochs_run": 25,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06157359634332315,
      "MAE": 0.013215519697161273,
      "MSE": 0.00041566504725354625,
      "RMSE": 0.020387865196080393,
      "SpearmanR": 0.9212567976052336,
      "Wasserstein": 0.5733570846170396,
      "KSstat": 0.2981117824773414,
      "KL_batchmean_rows": 0.061573681730518165
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06537374847739716,
      "MAE": 0.01332725619267957,
      "MSE": 0.00043017444828014463,
      "RMSE": 0.020740647248341713,
      "SpearmanR": 0.8994720106069136,
      "Wasserstein": 0.5898582623694777,
      "KSstat": 0.2911774861878453,
      "KL_batchmean_rows": 0.06537383454500202
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_ms_inv_d128_e2_noscale_dr0_9f_teacher_s44/train.log"
}
```

## Notes / caveats

Option 6 final: inv_noscale, 10f teacher_history

## Conclusion

MSWindowTransformer[inv_abs_concat_d128_e2_h4_pl8s4_scnoscale_dr0][teacher_history] 9f seed 44: best val(chr6) KL 0.06157 @ep5 (run 25/100, cap_binding=False); test(chr9) KL 0.06537, Sp 0.8995; reload_delta=0.00e+00

