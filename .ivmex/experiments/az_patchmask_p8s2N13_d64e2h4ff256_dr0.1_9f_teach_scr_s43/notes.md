# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43

- **created_at:** 2026-12-28T15:14:46+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 43 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f scratch`
- duration: 187.0245909690857 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 932 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.6, "used_gb": 6.37, "percent": 46.2}, "epoch_sec_median": 7.509588956832886, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.17341 | 0.08112 | 8.261 | 45.64 | 144.4 | 798.5 |
| 2 | 0.07254 | 0.07468 | 7.386 | 40.81 | 152.6 | 840.2 |
| 3 | 0.06645 | 0.07032 | 7.444 | 41.13 | 152.6 | 843.9 |
| 4 | 0.06331 | 0.06856 | 5.695 | 31.46 | 152.6 | 851.6 |
| 5 | 0.06070 | 0.06665 | 7.068 | 39.05 | 152.6 | 854.9 |
| 6 | 0.05854 | 0.06484 | 7.315 | 40.42 | 152.6 | 860.5 |
| 7 | 0.05660 | 0.06559 | 7.467 | 41.25 | 152.6 | 863.5 |
| 8 | 0.05506 | 0.06410 | 7.368 | 40.71 | 152.6 | 868.3 |
| 9 | 0.05338 | 0.06294 | 7.667 | 42.36 | 152.6 | 873.1 |
| 10 | 0.05211 | 0.06647 | 7.677 | 42.42 | 152.6 | 877.4 |
| 11 | 0.05093 | 0.06532 | 7.435 | 41.08 | 152.6 | 881 |
| 12 | 0.04972 | 0.06589 | 7.43 | 41.05 | 152.6 | 884.8 |
| 13 | 0.04821 | 0.06719 | 7.586 | 41.91 | 152.6 | 888.7 |
| 14 | 0.04716 | 0.06544 | 7.662 | 42.33 | 152.6 | 892.7 |
| 15 | 0.04566 | 0.06545 | 7.434 | 41.07 | 152.6 | 896.5 |
| 16 | 0.04417 | 0.06684 | 7.509 | 41.48 | 152.6 | 900.3 |
| 17 | 0.04257 | 0.06947 | 7.49 | 41.38 | 152.6 | 904.4 |
| 18 | 0.04182 | 0.06842 | 7.554 | 41.74 | 152.6 | 908.5 |
| 19 | 0.04059 | 0.06887 | 7.511 | 41.5 | 152.6 | 912.2 |
| 20 | 0.03918 | 0.07163 | 7.534 | 41.62 | 152.6 | 916.1 |
| 21 | 0.03773 | 0.07078 | 7.584 | 41.9 | 152.6 | 920.5 |
| 22 | 0.03669 | 0.07122 | 8.117 | 44.84 | 152.6 | 924.3 |
| 23 | 0.03555 | 0.07266 | 7.51 | 41.49 | 152.6 | 928.1 |
| 24 | 0.03495 | 0.07102 | 7.543 | 41.68 | 152.6 | 932 |

## Metrics

```json
{
  "best_val_kl": 0.06294400684783105,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.06294400684783105,
    "best_epoch": 9,
    "epochs_run": 24,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06294392286511016,
      "MAE": 0.01311005959047252,
      "MSE": 0.0004244611398380184,
      "RMSE": 0.020602454704185577,
      "SpearmanR": 0.9206040537467747,
      "Wasserstein": 0.566481651871385,
      "KSstat": 0.2993957703927492,
      "KL_batchmean_rows": 0.06294400684783105
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06741306755946032,
      "MAE": 0.013262700192853489,
      "MSE": 0.00043690659257187827,
      "RMSE": 0.020902310699343226,
      "SpearmanR": 0.8979829564715064,
      "Wasserstein": 0.5886034089341783,
      "KSstat": 0.2939686924493554,
      "KL_batchmean_rows": 0.06741315269118954
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 43 from-scratch: best val(chr6) KL 0.06294 @ep9 (run 24/60, cap_binding=False); test(chr9) KL 0.06741, Sp 0.8980; reload_delta=0.00e+00

