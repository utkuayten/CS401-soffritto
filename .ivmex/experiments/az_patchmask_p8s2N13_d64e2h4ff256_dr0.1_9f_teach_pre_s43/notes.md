# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43

- **created_at:** 2026-12-28T15:12:06+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=9)", "params_total": 320864, "params_trainable": 320864, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 43 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 9f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 9f pretrained`
- duration: 167.67000603675842 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 931 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.82, "used_gb": 6.16, "percent": 44.9}, "epoch_sec_median": 7.630664110183716, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15151 | 0.07494 | 8.497 | 46.95 | 144.4 | 812.2 |
| 2 | 0.06814 | 0.06873 | 7.592 | 41.94 | 152.6 | 851.5 |
| 3 | 0.06345 | 0.06847 | 7.722 | 42.66 | 152.6 | 857.5 |
| 4 | 0.06054 | 0.06477 | 7.638 | 42.2 | 152.6 | 862.3 |
| 5 | 0.05857 | 0.06434 | 7.869 | 43.47 | 152.6 | 866.3 |
| 6 | 0.05715 | 0.06129 | 7.579 | 41.87 | 152.6 | 870.5 |
| 7 | 0.05595 | 0.06283 | 7.993 | 44.16 | 152.6 | 874.6 |
| 8 | 0.05496 | 0.06210 | 7.646 | 42.24 | 152.6 | 878.8 |
| 9 | 0.05390 | 0.06237 | 7.741 | 42.77 | 152.6 | 882.8 |
| 10 | 0.05336 | 0.06310 | 7.58 | 41.88 | 152.6 | 886.5 |
| 11 | 0.05234 | 0.06363 | 7.631 | 42.16 | 152.6 | 890.5 |
| 12 | 0.05202 | 0.06213 | 7.652 | 42.28 | 152.6 | 894.5 |
| 13 | 0.05107 | 0.06429 | 7.666 | 42.35 | 152.6 | 898.6 |
| 14 | 0.05070 | 0.06232 | 7.794 | 43.06 | 152.6 | 903 |
| 15 | 0.04968 | 0.06327 | 7.419 | 40.99 | 152.6 | 906.6 |
| 16 | 0.04874 | 0.06397 | 7.359 | 40.66 | 152.6 | 910.5 |
| 17 | 0.04820 | 0.06415 | 7.475 | 41.3 | 152.6 | 914.4 |
| 18 | 0.04765 | 0.06302 | 7.281 | 40.23 | 152.6 | 919 |
| 19 | 0.04680 | 0.06534 | 7.317 | 40.43 | 152.6 | 923 |
| 20 | 0.04619 | 0.06720 | 7.397 | 40.87 | 152.6 | 926.7 |
| 21 | 0.04514 | 0.06439 | 7.524 | 41.57 | 152.6 | 930.9 |

## Metrics

```json
{
  "best_val_kl": 0.06128609562208285,
  "best_epoch": 6,
  "final": {
    "best_val_kl": 0.06128609562208285,
    "best_epoch": 6,
    "epochs_run": 21,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.061286011007176504,
      "MAE": 0.013020332862313775,
      "MSE": 0.0004151397536259274,
      "RMSE": 0.020374978616575955,
      "SpearmanR": 0.9204916323280767,
      "Wasserstein": 0.5641504293883778,
      "KSstat": 0.29873489425981875,
      "KL_batchmean_rows": 0.06128609562208285
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.0652922683161873,
      "MAE": 0.013220348452926963,
      "MSE": 0.0004269013547449943,
      "RMSE": 0.020661591292661714,
      "SpearmanR": 0.8979459809645685,
      "Wasserstein": 0.5897959518488831,
      "KSstat": 0.292817679558011,
      "KL_batchmean_rows": 0.06529235115367404
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_9f_teach_pre_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 9f seed 43 pretrained: best val(chr6) KL 0.06129 @ep6 (run 21/60, cap_binding=False); test(chr9) KL 0.06529, Sp 0.8979; reload_delta=0.00e+00

