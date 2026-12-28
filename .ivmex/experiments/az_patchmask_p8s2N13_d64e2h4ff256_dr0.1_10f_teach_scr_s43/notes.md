# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43

- **created_at:** 2026-12-28T15:07:59+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 43 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f scratch`
- duration: 184.696928024292 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 937 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.63, "used_gb": 6.35, "percent": 46.0}, "epoch_sec_median": 7.6667609214782715, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.17614 | 0.08007 | 8.598 | 47.51 | 144.4 | 812.2 |
| 2 | 0.07249 | 0.07298 | 7.546 | 41.69 | 152.6 | 850.2 |
| 3 | 0.06662 | 0.07047 | 7.725 | 42.68 | 152.6 | 853.9 |
| 4 | 0.06339 | 0.06763 | 7.467 | 41.26 | 152.6 | 859.7 |
| 5 | 0.06054 | 0.06517 | 7.524 | 41.57 | 152.6 | 864.6 |
| 6 | 0.05845 | 0.06457 | 6.694 | 36.98 | 152.6 | 868.9 |
| 7 | 0.05625 | 0.06397 | 7.622 | 42.11 | 152.6 | 872.8 |
| 8 | 0.05485 | 0.06344 | 7.564 | 41.79 | 152.6 | 877.1 |
| 9 | 0.05330 | 0.06378 | 8.085 | 44.67 | 152.6 | 881.7 |
| 10 | 0.05172 | 0.06794 | 8.008 | 44.24 | 152.6 | 886.4 |
| 11 | 0.05082 | 0.06481 | 7.528 | 41.59 | 152.6 | 890 |
| 12 | 0.04929 | 0.06469 | 7.718 | 42.64 | 152.6 | 893.9 |
| 13 | 0.04800 | 0.06599 | 7.701 | 42.55 | 152.6 | 898.2 |
| 14 | 0.04692 | 0.06449 | 7.764 | 42.89 | 152.6 | 902.2 |
| 15 | 0.04558 | 0.06583 | 7.583 | 41.9 | 152.6 | 905.9 |
| 16 | 0.04437 | 0.06606 | 7.993 | 44.16 | 152.6 | 909.9 |
| 17 | 0.04287 | 0.06896 | 7.63 | 42.15 | 152.6 | 914 |
| 18 | 0.04188 | 0.06834 | 7.601 | 41.99 | 152.6 | 917.8 |
| 19 | 0.04106 | 0.06760 | 7.694 | 42.51 | 152.6 | 921.8 |
| 20 | 0.03950 | 0.06840 | 7.611 | 42.05 | 152.6 | 925.7 |
| 21 | 0.03858 | 0.06848 | 7.848 | 43.36 | 152.6 | 929.5 |
| 22 | 0.03738 | 0.06884 | 7.683 | 42.45 | 152.6 | 933.3 |
| 23 | 0.03632 | 0.06897 | 7.667 | 42.36 | 152.6 | 937.4 |

## Metrics

```json
{
  "best_val_kl": 0.06344285601935717,
  "best_epoch": 8,
  "final": {
    "best_val_kl": 0.06344285601935717,
    "best_epoch": 8,
    "epochs_run": 23,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06344276999273123,
      "MAE": 0.013169160982753487,
      "MSE": 0.0004236195999462624,
      "RMSE": 0.020582021279414282,
      "SpearmanR": 0.9185479576165622,
      "Wasserstein": 0.5723558107183208,
      "KSstat": 0.3020581570996979,
      "KL_batchmean_rows": 0.06344285601935717
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06824983060025257,
      "MAE": 0.013546618934355872,
      "MSE": 0.0004433492353716514,
      "RMSE": 0.02105585988202931,
      "SpearmanR": 0.8958410798889985,
      "Wasserstein": 0.6019727388691718,
      "KSstat": 0.29722030386740333,
      "KL_batchmean_rows": 0.06824991562528944
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 43 from-scratch: best val(chr6) KL 0.06344 @ep8 (run 23/60, cap_binding=False); test(chr9) KL 0.06825, Sp 0.8958; reload_delta=0.00e+00

