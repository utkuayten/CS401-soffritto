# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42

- **created_at:** 2026-12-28T15:12:08+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 42 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f scratch`
- duration: 175.1549551486969 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 921 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.26, "used_gb": 5.72, "percent": 42.1}, "epoch_sec_median": 7.620258092880249, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.16827 | 0.08032 | 8.306 | 45.89 | 144.4 | 797.6 |
| 2 | 0.07092 | 0.07296 | 7.525 | 41.57 | 152.6 | 837 |
| 3 | 0.06467 | 0.06970 | 7.751 | 42.82 | 152.6 | 841 |
| 4 | 0.06215 | 0.06889 | 7.572 | 41.84 | 152.6 | 845 |
| 5 | 0.05894 | 0.06530 | 7.719 | 42.65 | 152.6 | 850.6 |
| 6 | 0.05682 | 0.06761 | 7.834 | 43.28 | 152.6 | 855.1 |
| 7 | 0.05560 | 0.06467 | 7.886 | 43.57 | 152.6 | 860.2 |
| 8 | 0.05424 | 0.06610 | 7.811 | 43.15 | 152.6 | 864.7 |
| 9 | 0.05295 | 0.06521 | 7.705 | 42.57 | 152.6 | 868.5 |
| 10 | 0.05139 | 0.06704 | 7.617 | 42.08 | 152.6 | 872.4 |
| 11 | 0.05024 | 0.07019 | 7.623 | 42.12 | 152.6 | 876.2 |
| 12 | 0.04897 | 0.06698 | 7.62 | 42.1 | 152.6 | 880.5 |
| 13 | 0.04760 | 0.06752 | 7.752 | 42.83 | 152.6 | 884.7 |
| 14 | 0.04633 | 0.07165 | 7.589 | 41.93 | 152.6 | 888.6 |
| 15 | 0.04515 | 0.07016 | 7.777 | 42.97 | 152.6 | 893 |
| 16 | 0.04354 | 0.07144 | 7.396 | 40.86 | 152.6 | 896.5 |
| 17 | 0.04228 | 0.07349 | 7.453 | 41.18 | 152.6 | 900.4 |
| 18 | 0.04090 | 0.07447 | 7.35 | 40.61 | 152.6 | 904.2 |
| 19 | 0.03940 | 0.07630 | 7.342 | 40.56 | 152.6 | 909.5 |
| 20 | 0.03806 | 0.07585 | 7.358 | 40.65 | 152.6 | 913.1 |
| 21 | 0.03712 | 0.07911 | 7.494 | 41.4 | 152.6 | 916.9 |
| 22 | 0.03605 | 0.07763 | 7.214 | 39.86 | 152.6 | 920.9 |

## Metrics

```json
{
  "best_val_kl": 0.06466631442758612,
  "best_epoch": 7,
  "final": {
    "best_val_kl": 0.06466631442758612,
    "best_epoch": 7,
    "epochs_run": 22,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06466622920171831,
      "MAE": 0.013290726603903971,
      "MSE": 0.0004377890243588473,
      "RMSE": 0.02092340852630965,
      "SpearmanR": 0.9184948003397307,
      "Wasserstein": 0.5726117370962021,
      "KSstat": 0.30060422960725075,
      "KL_batchmean_rows": 0.06466631442758612
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06641608404705306,
      "MAE": 0.01323963156779904,
      "MSE": 0.00043006325920482466,
      "RMSE": 0.020737966612106036,
      "SpearmanR": 0.8978968744385554,
      "Wasserstein": 0.5843082277762262,
      "KSstat": 0.29405501841620624,
      "KL_batchmean_rows": 0.06641616917885909
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 42 from-scratch: best val(chr6) KL 0.06467 @ep7 (run 22/60, cap_binding=False); test(chr9) KL 0.06642, Sp 0.8979; reload_delta=0.00e+00

