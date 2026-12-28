# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44

- **created_at:** 2026-12-28T15:09:10+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": null, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": null, "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 44 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10B honest final: masked-patch scratch (teacher_history, 10f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f scratch`
- duration: 209.42746806144714 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 957 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.67, "used_gb": 6.3, "percent": 45.8}, "epoch_sec_median": 7.696393966674805, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.16973 | 0.07899 | 8.539 | 47.18 | 144.4 | 818.5 |
| 2 | 0.07056 | 0.07190 | 7.637 | 42.19 | 152.6 | 857.8 |
| 3 | 0.06565 | 0.06892 | 8.047 | 44.46 | 152.6 | 863.3 |
| 4 | 0.06140 | 0.06711 | 8.089 | 44.69 | 152.6 | 868.8 |
| 5 | 0.05908 | 0.06475 | 7.65 | 42.27 | 152.6 | 872.2 |
| 6 | 0.05650 | 0.06369 | 7.812 | 43.16 | 152.6 | 877.3 |
| 7 | 0.05511 | 0.06391 | 7.727 | 42.69 | 152.6 | 880.4 |
| 8 | 0.05327 | 0.06398 | 7.635 | 42.18 | 152.6 | 885.2 |
| 9 | 0.05168 | 0.06275 | 7.711 | 42.6 | 152.6 | 889.5 |
| 10 | 0.05042 | 0.06344 | 8.052 | 44.49 | 152.6 | 893.4 |
| 11 | 0.04918 | 0.06204 | 7.528 | 41.59 | 152.6 | 897.1 |
| 12 | 0.04775 | 0.06274 | 7.534 | 41.63 | 152.6 | 902 |
| 13 | 0.04671 | 0.06277 | 7.816 | 43.18 | 152.6 | 905.8 |
| 14 | 0.04522 | 0.06296 | 7.831 | 43.26 | 152.6 | 910.1 |
| 15 | 0.04368 | 0.06380 | 7.567 | 41.8 | 152.6 | 913.7 |
| 16 | 0.04229 | 0.06698 | 7.58 | 41.88 | 152.6 | 917.5 |
| 17 | 0.04125 | 0.06538 | 7.498 | 41.43 | 152.6 | 921.7 |
| 18 | 0.03981 | 0.06677 | 7.249 | 40.05 | 152.6 | 925.9 |
| 19 | 0.03856 | 0.06443 | 7.61 | 42.04 | 152.6 | 929.8 |
| 20 | 0.03750 | 0.06754 | 7.574 | 41.85 | 152.6 | 933.7 |
| 21 | 0.03633 | 0.06597 | 7.692 | 42.5 | 152.6 | 937.3 |
| 22 | 0.03528 | 0.06698 | 7.833 | 43.27 | 152.6 | 941.4 |
| 23 | 0.03455 | 0.06934 | 7.94 | 43.87 | 152.6 | 945.2 |
| 24 | 0.03356 | 0.06789 | 7.551 | 41.72 | 152.6 | 949 |
| 25 | 0.03258 | 0.06861 | 7.696 | 42.52 | 152.6 | 953.1 |
| 26 | 0.03149 | 0.06758 | 7.712 | 42.61 | 152.6 | 957.2 |

## Metrics

```json
{
  "best_val_kl": 0.06204288229121182,
  "best_epoch": 11,
  "final": {
    "best_val_kl": 0.06204288229121182,
    "best_epoch": 11,
    "epochs_run": 26,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06204279619535617,
      "MAE": 0.013055313950625428,
      "MSE": 0.0004269503136451658,
      "RMSE": 0.020662776039176482,
      "SpearmanR": 0.9217622272969047,
      "Wasserstein": 0.5596437398962176,
      "KSstat": 0.29669561933534744,
      "KL_batchmean_rows": 0.06204288229121182
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06650274315291192,
      "MAE": 0.013250093257497424,
      "MSE": 0.0004392334063449379,
      "RMSE": 0.020957896038126964,
      "SpearmanR": 0.8994170458834061,
      "Wasserstein": 0.5809971988072962,
      "KSstat": 0.29126381215469616,
      "KL_batchmean_rows": 0.06650282774621391
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_scr_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 44 from-scratch: best val(chr6) KL 0.06204 @ep11 (run 26/60, cap_binding=False); test(chr9) KL 0.06650, Sp 0.8994; reload_delta=0.00e+00

