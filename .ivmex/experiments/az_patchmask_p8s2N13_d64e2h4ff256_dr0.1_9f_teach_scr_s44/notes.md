# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44

- **created_at:** 2026-12-28T15:15:09+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 44 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 9f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f scratch`
- duration: 178.89021396636963 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 942 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.27, "used_gb": 5.71, "percent": 42.1}, "epoch_sec_median": 7.524660348892212, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.17270 | 0.08096 | 8.303 | 45.87 | 144.4 | 813 |
| 2 | 0.07211 | 0.07359 | 7.387 | 40.81 | 152.6 | 853.7 |
| 3 | 0.06673 | 0.07185 | 7.496 | 41.41 | 152.6 | 858.2 |
| 4 | 0.06297 | 0.06832 | 7.426 | 41.03 | 152.6 | 863.6 |
| 5 | 0.06047 | 0.06880 | 7.74 | 42.76 | 152.6 | 868.2 |
| 6 | 0.05804 | 0.06719 | 7.525 | 41.57 | 152.6 | 873 |
| 7 | 0.05667 | 0.06556 | 7.555 | 41.74 | 152.6 | 878.1 |
| 8 | 0.05522 | 0.06517 | 7.449 | 41.15 | 152.6 | 882.5 |
| 9 | 0.05349 | 0.06567 | 7.532 | 41.61 | 152.6 | 886.3 |
| 10 | 0.05252 | 0.06673 | 7.666 | 42.36 | 152.6 | 890.2 |
| 11 | 0.05114 | 0.06610 | 7.517 | 41.53 | 152.6 | 894.2 |
| 12 | 0.04964 | 0.06575 | 7.44 | 41.11 | 152.6 | 898 |
| 13 | 0.04872 | 0.06605 | 7.552 | 41.72 | 152.6 | 902.1 |
| 14 | 0.04717 | 0.06802 | 7.569 | 41.82 | 152.6 | 906.4 |
| 15 | 0.04580 | 0.06908 | 7.554 | 41.73 | 152.6 | 910.4 |
| 16 | 0.04429 | 0.07057 | 7.486 | 41.36 | 152.6 | 914 |
| 17 | 0.04367 | 0.06887 | 7.686 | 42.46 | 152.6 | 918 |
| 18 | 0.04238 | 0.07280 | 8.059 | 44.52 | 152.6 | 922.2 |
| 19 | 0.04106 | 0.06942 | 7.531 | 41.61 | 152.6 | 926.1 |
| 20 | 0.03966 | 0.07026 | 7.276 | 40.2 | 152.6 | 929.9 |
| 21 | 0.03854 | 0.06959 | 6.856 | 37.88 | 152.6 | 933.7 |
| 22 | 0.03759 | 0.07074 | 6.737 | 37.22 | 152.6 | 937.7 |
| 23 | 0.03662 | 0.07323 | 6.268 | 34.63 | 152.6 | 941.6 |

## Metrics

```json
{
  "best_val_kl": 0.06516662637992927,
  "best_epoch": 8,
  "final": {
    "best_val_kl": 0.06516662637992927,
    "best_epoch": 8,
    "epochs_run": 23,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06516653949803095,
      "MAE": 0.013380790170902167,
      "MSE": 0.0004407417822207887,
      "RMSE": 0.020993851057411757,
      "SpearmanR": 0.9185020340564545,
      "Wasserstein": 0.5781632832019894,
      "KSstat": 0.3020959214501511,
      "KL_batchmean_rows": 0.06516662637992927
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06602003187770122,
      "MAE": 0.013072700521643024,
      "MSE": 0.0004248577394977419,
      "RMSE": 0.020612077515324404,
      "SpearmanR": 0.900226213387704,
      "Wasserstein": 0.5808436697796713,
      "KSstat": 0.2950621546961326,
      "KL_batchmean_rows": 0.06602011749977126
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_scr_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 44 from-scratch: best val(chr6) KL 0.06517 @ep8 (run 23/60, cap_binding=False); test(chr9) KL 0.06602, Sp 0.9002; reload_delta=0.00e+00

