# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43

- **created_at:** 2026-12-28T15:04:51+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 43 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 43; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f pretrained`
- duration: 168.22542524337769 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 944 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.65, "used_gb": 6.33, "percent": 45.9}, "epoch_sec_median": 7.590970993041992, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15518 | 0.07453 | 8.641 | 47.74 | 144.4 | 828.1 |
| 2 | 0.06633 | 0.06660 | 7.447 | 41.14 | 152.6 | 864.3 |
| 3 | 0.06154 | 0.06611 | 7.859 | 43.42 | 152.6 | 870.4 |
| 4 | 0.05850 | 0.06283 | 7.532 | 41.61 | 152.6 | 874.7 |
| 5 | 0.05681 | 0.05982 | 7.564 | 41.79 | 152.6 | 878.9 |
| 6 | 0.05566 | 0.05898 | 7.608 | 42.03 | 152.6 | 883.6 |
| 7 | 0.05412 | 0.06083 | 7.694 | 42.51 | 152.6 | 887.6 |
| 8 | 0.05336 | 0.06014 | 7.47 | 41.27 | 152.6 | 891.6 |
| 9 | 0.05212 | 0.05901 | 7.647 | 42.25 | 152.6 | 895.6 |
| 10 | 0.05139 | 0.06180 | 7.546 | 41.69 | 152.6 | 900.2 |
| 11 | 0.05079 | 0.06046 | 7.532 | 41.61 | 152.6 | 904.2 |
| 12 | 0.05000 | 0.06137 | 7.55 | 41.71 | 152.6 | 908.1 |
| 13 | 0.04956 | 0.06067 | 7.591 | 41.94 | 152.6 | 912 |
| 14 | 0.04894 | 0.06034 | 7.637 | 42.19 | 152.6 | 916 |
| 15 | 0.04779 | 0.06016 | 7.996 | 44.18 | 152.6 | 920.1 |
| 16 | 0.04717 | 0.06169 | 7.586 | 41.91 | 152.6 | 923.8 |
| 17 | 0.04628 | 0.06233 | 7.608 | 42.03 | 152.6 | 927.9 |
| 18 | 0.04587 | 0.06207 | 7.674 | 42.4 | 152.6 | 932 |
| 19 | 0.04513 | 0.06163 | 7.663 | 42.34 | 152.6 | 935.8 |
| 20 | 0.04454 | 0.06100 | 7.522 | 41.56 | 152.6 | 939.6 |
| 21 | 0.04333 | 0.06073 | 7.58 | 41.88 | 152.6 | 943.5 |

## Metrics

```json
{
  "best_val_kl": 0.058976269344548804,
  "best_epoch": 6,
  "final": {
    "best_val_kl": 0.058976269344548804,
    "best_epoch": 6,
    "epochs_run": 21,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05897618302006921,
      "MAE": 0.012672663723212775,
      "MSE": 0.0003990756112573508,
      "RMSE": 0.0199768769145067,
      "SpearmanR": 0.9225984628092917,
      "Wasserstein": 0.5482317234896807,
      "KSstat": 0.29529833836858005,
      "KL_batchmean_rows": 0.058976269344548804
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06299568807867664,
      "MAE": 0.012899475040735105,
      "MSE": 0.00041435889765571975,
      "RMSE": 0.020355807467543993,
      "SpearmanR": 0.9001866445346592,
      "Wasserstein": 0.5709552895194915,
      "KSstat": 0.2906595303867403,
      "KL_batchmean_rows": 0.06299577288425649
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 43 pretrained: best val(chr6) KL 0.05898 @ep6 (run 21/60, cap_binding=False); test(chr9) KL 0.06300, Sp 0.9002; reload_delta=0.00e+00

