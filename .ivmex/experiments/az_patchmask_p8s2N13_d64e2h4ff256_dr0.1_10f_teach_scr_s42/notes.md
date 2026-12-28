# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42

- **created_at:** 2026-12-28T15:05:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 42 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f scratch`
- duration: 198.96448302268982 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 956 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.7, "used_gb": 6.27, "percent": 45.6}, "epoch_sec_median": 7.582996845245361, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.17801 | 0.07956 | 8.619 | 47.62 | 144.4 | 820 |
| 2 | 0.07182 | 0.07527 | 7.446 | 41.14 | 152.6 | 860.7 |
| 3 | 0.06539 | 0.06789 | 7.881 | 43.54 | 152.6 | 865.1 |
| 4 | 0.06188 | 0.06515 | 7.522 | 41.56 | 152.6 | 869.6 |
| 5 | 0.05845 | 0.06475 | 7.583 | 41.9 | 152.6 | 874 |
| 6 | 0.05630 | 0.06625 | 7.621 | 42.11 | 152.6 | 878.2 |
| 7 | 0.05483 | 0.06255 | 7.696 | 42.52 | 152.6 | 884 |
| 8 | 0.05362 | 0.06441 | 7.466 | 41.25 | 152.6 | 887.8 |
| 9 | 0.05241 | 0.06238 | 7.639 | 42.21 | 152.6 | 892.1 |
| 10 | 0.05070 | 0.06122 | 7.563 | 41.78 | 152.6 | 896.4 |
| 11 | 0.04962 | 0.06278 | 7.577 | 41.86 | 152.6 | 900.2 |
| 12 | 0.04820 | 0.06192 | 7.562 | 41.78 | 152.6 | 904.3 |
| 13 | 0.04696 | 0.06231 | 7.576 | 41.86 | 152.6 | 908.2 |
| 14 | 0.04586 | 0.06293 | 7.617 | 42.08 | 152.6 | 912.1 |
| 15 | 0.04472 | 0.06381 | 7.967 | 44.01 | 152.6 | 916.2 |
| 16 | 0.04273 | 0.06424 | 7.561 | 41.77 | 152.6 | 920.3 |
| 17 | 0.04191 | 0.06304 | 7.596 | 41.96 | 152.6 | 924.2 |
| 18 | 0.04048 | 0.06415 | 7.647 | 42.25 | 152.6 | 928 |
| 19 | 0.03894 | 0.06498 | 7.691 | 42.49 | 152.6 | 931.9 |
| 20 | 0.03796 | 0.06734 | 7.553 | 41.73 | 152.6 | 936 |
| 21 | 0.03714 | 0.06697 | 7.577 | 41.86 | 152.6 | 939.8 |
| 22 | 0.03605 | 0.06707 | 7.202 | 39.79 | 152.6 | 943.9 |
| 23 | 0.03486 | 0.06684 | 7.61 | 42.04 | 152.6 | 947.9 |
| 24 | 0.03393 | 0.06963 | 7.522 | 41.56 | 152.6 | 951.6 |
| 25 | 0.03289 | 0.06867 | 7.788 | 43.03 | 152.6 | 955.7 |

## Metrics

```json
{
  "best_val_kl": 0.06121771947854955,
  "best_epoch": 10,
  "final": {
    "best_val_kl": 0.06121771947854955,
    "best_epoch": 10,
    "epochs_run": 25,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06121763345128248,
      "MAE": 0.012895410371132012,
      "MSE": 0.0004126100797663808,
      "RMSE": 0.020312805807332003,
      "SpearmanR": 0.9211776183868261,
      "Wasserstein": 0.5558520065352194,
      "KSstat": 0.29856495468277944,
      "KL_batchmean_rows": 0.06121771947854955
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.0652135894552401,
      "MAE": 0.013131666125565931,
      "MSE": 0.00042943935929078185,
      "RMSE": 0.02072291869623538,
      "SpearmanR": 0.9002878526235732,
      "Wasserstein": 0.5773513703211982,
      "KSstat": 0.2926450276243094,
      "KL_batchmean_rows": 0.06521367412026197
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 42 from-scratch: best val(chr6) KL 0.06122 @ep10 (run 25/60, cap_binding=False); test(chr9) KL 0.06521, Sp 0.9003; reload_delta=0.00e+00

