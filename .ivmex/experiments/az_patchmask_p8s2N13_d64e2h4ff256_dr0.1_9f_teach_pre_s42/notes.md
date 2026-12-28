# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42

- **created_at:** 2026-12-28T15:11:37+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 42 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f pretrained`
- duration: 215.2277069091797 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 946 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.7, "used_gb": 6.28, "percent": 45.6}, "epoch_sec_median": 7.637874126434326, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15435 | 0.07178 | 8.631 | 47.68 | 144.4 | 803.1 |
| 2 | 0.06763 | 0.06630 | 7.586 | 41.91 | 152.6 | 842.2 |
| 3 | 0.06167 | 0.06366 | 7.658 | 42.31 | 152.6 | 849 |
| 4 | 0.05948 | 0.06179 | 7.723 | 42.67 | 152.6 | 853.6 |
| 5 | 0.05716 | 0.06191 | 7.98 | 44.09 | 152.6 | 857.7 |
| 6 | 0.05575 | 0.06261 | 7.566 | 41.8 | 152.6 | 861.8 |
| 7 | 0.05503 | 0.06202 | 7.679 | 42.43 | 152.6 | 865.4 |
| 8 | 0.05423 | 0.06208 | 7.606 | 42.02 | 152.6 | 869.5 |
| 9 | 0.05331 | 0.06106 | 7.157 | 39.54 | 152.6 | 873.8 |
| 10 | 0.05211 | 0.06109 | 7.325 | 40.47 | 152.6 | 878.2 |
| 11 | 0.05147 | 0.06308 | 7.535 | 41.63 | 152.6 | 882 |
| 12 | 0.05093 | 0.06095 | 7.603 | 42.01 | 152.6 | 885.9 |
| 13 | 0.05032 | 0.06131 | 7.717 | 42.63 | 152.6 | 889.8 |
| 14 | 0.04942 | 0.06214 | 7.725 | 42.68 | 152.6 | 893.8 |
| 15 | 0.04883 | 0.06108 | 7.741 | 42.77 | 152.6 | 897.9 |
| 16 | 0.04813 | 0.06581 | 7.595 | 41.96 | 152.6 | 902 |
| 17 | 0.04726 | 0.06246 | 8.058 | 44.52 | 152.6 | 906.1 |
| 18 | 0.04654 | 0.06437 | 7.785 | 43.01 | 152.6 | 910 |
| 19 | 0.04538 | 0.06447 | 7.638 | 42.2 | 152.6 | 913.8 |
| 20 | 0.04515 | 0.06412 | 7.607 | 42.03 | 152.6 | 917.5 |
| 21 | 0.04412 | 0.06570 | 7.722 | 42.66 | 152.6 | 922.1 |
| 22 | 0.04312 | 0.06597 | 7.738 | 42.75 | 152.6 | 926 |
| 23 | 0.04275 | 0.06609 | 7.605 | 42.02 | 152.6 | 930.1 |
| 24 | 0.04185 | 0.06598 | 7.752 | 42.83 | 152.6 | 934 |
| 25 | 0.04101 | 0.06797 | 7.492 | 41.39 | 152.6 | 938 |
| 26 | 0.04041 | 0.06918 | 7.45 | 41.16 | 152.6 | 942 |
| 27 | 0.03931 | 0.06864 | 7.409 | 40.93 | 152.6 | 945.8 |

## Metrics

```json
{
  "best_val_kl": 0.060954850822056886,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.060954850822056886,
    "best_epoch": 12,
    "epochs_run": 27,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06095476645619447,
      "MAE": 0.012973286099023006,
      "MSE": 0.0004179707834859716,
      "RMSE": 0.020444333774568727,
      "SpearmanR": 0.9225426433349257,
      "Wasserstein": 0.5580948480441733,
      "KSstat": 0.29669561933534744,
      "KL_batchmean_rows": 0.060954850822056886
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06327794110512659,
      "MAE": 0.012831280242132913,
      "MSE": 0.00041127566096795735,
      "RMSE": 0.02027993246951176,
      "SpearmanR": 0.9019553706589409,
      "Wasserstein": 0.5725874634020502,
      "KSstat": 0.29034300184162065,
      "KL_batchmean_rows": 0.06327802678278577
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 42 pretrained: best val(chr6) KL 0.06095 @ep12 (run 27/60, cap_binding=False); test(chr9) KL 0.06328, Sp 0.9020; reload_delta=0.00e+00

