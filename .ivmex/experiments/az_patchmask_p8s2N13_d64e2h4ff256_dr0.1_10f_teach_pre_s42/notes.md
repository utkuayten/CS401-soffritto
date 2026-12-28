# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42

- **created_at:** 2026-12-28T15:05:38+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 42 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 42; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f pretrained`
- duration: 214.65317726135254 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 961 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.68, "used_gb": 6.3, "percent": 45.8}, "epoch_sec_median": 7.600706100463867, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15599 | 0.07052 | 8.622 | 47.63 | 144.4 | 819 |
| 2 | 0.06628 | 0.06518 | 7.441 | 41.11 | 152.6 | 857.3 |
| 3 | 0.06068 | 0.06291 | 7.938 | 43.86 | 152.6 | 863.7 |
| 4 | 0.05858 | 0.05984 | 7.508 | 41.48 | 152.6 | 867.8 |
| 5 | 0.05599 | 0.05919 | 7.568 | 41.81 | 152.6 | 872 |
| 6 | 0.05464 | 0.06142 | 7.59 | 41.93 | 152.6 | 876.5 |
| 7 | 0.05368 | 0.06040 | 7.688 | 42.48 | 152.6 | 880.5 |
| 8 | 0.05286 | 0.05952 | 7.492 | 41.39 | 152.6 | 884.7 |
| 9 | 0.05214 | 0.05855 | 7.659 | 42.32 | 152.6 | 888.6 |
| 10 | 0.05105 | 0.05804 | 7.541 | 41.66 | 152.6 | 892.8 |
| 11 | 0.05028 | 0.05755 | 7.601 | 41.99 | 152.6 | 896.7 |
| 12 | 0.04948 | 0.05637 | 7.575 | 41.85 | 152.6 | 901.2 |
| 13 | 0.04920 | 0.05725 | 7.614 | 42.07 | 152.6 | 905.3 |
| 14 | 0.04831 | 0.05786 | 7.644 | 42.23 | 152.6 | 909.4 |
| 15 | 0.04813 | 0.05684 | 7.999 | 44.19 | 152.6 | 913.2 |
| 16 | 0.04716 | 0.06016 | 7.648 | 42.25 | 152.6 | 916.9 |
| 17 | 0.04649 | 0.05833 | 7.655 | 42.29 | 152.6 | 920.9 |
| 18 | 0.04566 | 0.05970 | 7.624 | 42.12 | 152.6 | 924.8 |
| 19 | 0.04500 | 0.05923 | 7.656 | 42.3 | 152.6 | 928.6 |
| 20 | 0.04436 | 0.06083 | 7.564 | 41.79 | 152.6 | 932.6 |
| 21 | 0.04353 | 0.06048 | 7.517 | 41.53 | 152.6 | 936.5 |
| 22 | 0.04319 | 0.05903 | 7.196 | 39.76 | 152.6 | 941.2 |
| 23 | 0.04260 | 0.06070 | 7.679 | 42.43 | 152.6 | 945.2 |
| 24 | 0.04155 | 0.05987 | 7.535 | 41.63 | 152.6 | 948.9 |
| 25 | 0.04082 | 0.06160 | 7.827 | 43.25 | 152.6 | 952.7 |
| 26 | 0.04034 | 0.06113 | 7.512 | 41.5 | 152.6 | 957 |
| 27 | 0.03955 | 0.06230 | 7.475 | 41.3 | 152.6 | 961.1 |

## Metrics

```json
{
  "best_val_kl": 0.05637067869710778,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.05637067869710778,
    "best_epoch": 12,
    "epochs_run": 27,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05637059378299173,
      "MAE": 0.012323169560176256,
      "MSE": 0.00037718305716950243,
      "RMSE": 0.019421201228798965,
      "SpearmanR": 0.9254256260574214,
      "Wasserstein": 0.5334829913308566,
      "KSstat": 0.2939010574018127,
      "KL_batchmean_rows": 0.05637067869710778
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06202736991359087,
      "MAE": 0.012670629739909409,
      "MSE": 0.0004017744051114021,
      "RMSE": 0.02004431104107602,
      "SpearmanR": 0.9023781752638805,
      "Wasserstein": 0.5658500775084734,
      "KSstat": 0.28924953959484345,
      "KL_batchmean_rows": 0.062027456571603565
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 42 pretrained: best val(chr6) KL 0.05637 @ep12 (run 27/60, cap_binding=False); test(chr9) KL 0.06203, Sp 0.9024; reload_delta=0.00e+00

