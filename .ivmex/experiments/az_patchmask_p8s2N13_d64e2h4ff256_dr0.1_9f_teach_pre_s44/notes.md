# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44

- **created_at:** 2026-12-28T15:15:27+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 44 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f pretrained`
- duration: 198.77907419204712 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 953 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.87, "used_gb": 5.1, "percent": 38.3}, "epoch_sec_median": 7.5027642250061035, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15320 | 0.07246 | 7.989 | 44.14 | 144.4 | 814.6 |
| 2 | 0.06780 | 0.06753 | 7.347 | 40.59 | 152.6 | 851.3 |
| 3 | 0.06264 | 0.06735 | 7.504 | 41.46 | 152.6 | 857.5 |
| 4 | 0.06040 | 0.06371 | 7.418 | 40.98 | 152.6 | 861.4 |
| 5 | 0.05803 | 0.06291 | 7.634 | 42.18 | 152.6 | 866.7 |
| 6 | 0.05594 | 0.06272 | 7.611 | 42.05 | 152.6 | 871 |
| 7 | 0.05544 | 0.06455 | 7.512 | 41.5 | 152.6 | 874.6 |
| 8 | 0.05445 | 0.06174 | 7.439 | 41.1 | 152.6 | 878.8 |
| 9 | 0.05326 | 0.06304 | 7.513 | 41.51 | 152.6 | 882.6 |
| 10 | 0.05227 | 0.06294 | 7.615 | 42.07 | 152.6 | 886.7 |
| 11 | 0.05153 | 0.06170 | 7.462 | 41.23 | 152.6 | 890.4 |
| 12 | 0.05113 | 0.06144 | 7.503 | 41.45 | 152.6 | 894.4 |
| 13 | 0.05025 | 0.06192 | 7.554 | 41.73 | 152.6 | 898.1 |
| 14 | 0.04937 | 0.06184 | 7.602 | 42 | 152.6 | 902.3 |
| 15 | 0.04878 | 0.06357 | 7.468 | 41.26 | 152.6 | 905.9 |
| 16 | 0.04785 | 0.06697 | 7.545 | 41.68 | 152.6 | 910.1 |
| 17 | 0.04748 | 0.06331 | 7.608 | 42.03 | 152.6 | 913.8 |
| 18 | 0.04666 | 0.06670 | 8.019 | 44.31 | 152.6 | 917.9 |
| 19 | 0.04566 | 0.06192 | 7.526 | 41.58 | 152.6 | 921.6 |
| 20 | 0.04484 | 0.06295 | 7.34 | 40.55 | 152.6 | 925.5 |
| 21 | 0.04393 | 0.06499 | 7.145 | 39.48 | 152.6 | 929.9 |
| 22 | 0.04322 | 0.06284 | 6.746 | 37.27 | 152.6 | 933.7 |
| 23 | 0.04248 | 0.06837 | 5.982 | 33.05 | 152.6 | 937.6 |
| 24 | 0.04190 | 0.06403 | 5.564 | 30.74 | 152.6 | 941.2 |
| 25 | 0.04105 | 0.06599 | 4.912 | 27.14 | 152.6 | 945.2 |
| 26 | 0.04022 | 0.06486 | 4.849 | 26.79 | 152.6 | 949 |
| 27 | 0.03923 | 0.06734 | 4.817 | 26.61 | 152.6 | 952.8 |

## Metrics

```json
{
  "best_val_kl": 0.06143793036930511,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.06143793036930511,
    "best_epoch": 12,
    "epochs_run": 27,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.061437843721087744,
      "MAE": 0.0128878570541805,
      "MSE": 0.0004209978085766702,
      "RMSE": 0.02051823112689469,
      "SpearmanR": 0.9207299504819652,
      "Wasserstein": 0.5610870503463916,
      "KSstat": 0.2969977341389728,
      "KL_batchmean_rows": 0.06143793036930511
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06284763739046288,
      "MAE": 0.01282382778374553,
      "MSE": 0.0004136993654205295,
      "RMSE": 0.020339600915960213,
      "SpearmanR": 0.9025310793546292,
      "Wasserstein": 0.5736633322991607,
      "KSstat": 0.2915227900552486,
      "KL_batchmean_rows": 0.06284772383793502
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 44 pretrained: best val(chr6) KL 0.06144 @ep12 (run 27/60, cap_binding=False); test(chr9) KL 0.06285, Sp 0.9025; reload_delta=0.00e+00

