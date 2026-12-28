# Run az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44

- **created_at:** 2026-12-28T15:09:16+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15

## What was run

- model: `{"name": "PatchMaskFinetune[teacher_history](enc_in=10)", "params_total": 321376, "params_trainable": 321376, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13, "init_from": {"loaded_keys": 28, "fresh_head_cond_keys": 27, "unexpected": [], "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "pretrain_epoch": 40, "pretrain_run_id": "opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42"}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "mode": "teacher_history", "init_from": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt", "lr": 0.0003, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 60, "patience": 15, "min_delta": 1e-05, "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage finetune --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.0003 --weight_decay 0.01 --batch_size 256 --epochs 60 --patience 15 --min_delta 1e-05 --seed 44 --run_id az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --init_from '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt' --objective 'Option 10B honest final: masked-patch pretrained (teacher_history, 10f) seed 44; arch/lr chosen on val chr6 only; budget 60 ep / patience 15' --tags opt10b patch_mask teacher_history 10f pretrained`
- duration: 230.8933482170105 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 966 MB; peak mps_driver_allocated 153 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.74, "used_gb": 6.24, "percent": 45.4}, "epoch_sec_median": 7.638549089431763, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.15286 | 0.07358 | 8.477 | 46.84 | 144.4 | 815.9 |
| 2 | 0.06600 | 0.06509 | 6.662 | 36.81 | 152.6 | 855.5 |
| 3 | 0.06090 | 0.06314 | 7.553 | 41.73 | 152.6 | 862.2 |
| 4 | 0.05834 | 0.06053 | 7.55 | 41.71 | 152.6 | 866.2 |
| 5 | 0.05627 | 0.06039 | 7.925 | 43.78 | 152.6 | 870.6 |
| 6 | 0.05434 | 0.05990 | 7.94 | 43.87 | 152.6 | 874.5 |
| 7 | 0.05386 | 0.06189 | 7.651 | 42.27 | 152.6 | 878.5 |
| 8 | 0.05265 | 0.06049 | 7.682 | 42.44 | 152.6 | 882.9 |
| 9 | 0.05173 | 0.06063 | 7.795 | 43.07 | 152.6 | 886.8 |
| 10 | 0.05071 | 0.05894 | 7.719 | 42.65 | 152.6 | 890.7 |
| 11 | 0.04992 | 0.05844 | 7.579 | 41.87 | 152.6 | 894.5 |
| 12 | 0.04963 | 0.05841 | 7.979 | 44.08 | 152.6 | 899.1 |
| 13 | 0.04863 | 0.05944 | 7.678 | 42.42 | 152.6 | 902.8 |
| 14 | 0.04766 | 0.05825 | 7.63 | 42.15 | 152.6 | 906.5 |
| 15 | 0.04679 | 0.06020 | 7.642 | 42.22 | 152.6 | 910.5 |
| 16 | 0.04626 | 0.06161 | 7.639 | 42.2 | 152.6 | 914.3 |
| 17 | 0.04571 | 0.05846 | 7.844 | 43.34 | 152.6 | 918.2 |
| 18 | 0.04484 | 0.06104 | 7.683 | 42.45 | 152.6 | 922.1 |
| 19 | 0.04376 | 0.05922 | 7.574 | 41.85 | 152.6 | 926.4 |
| 20 | 0.04298 | 0.06055 | 7.054 | 38.97 | 152.6 | 930.7 |
| 21 | 0.04225 | 0.06102 | 7.56 | 41.77 | 152.6 | 934.3 |
| 22 | 0.04189 | 0.06051 | 7.728 | 42.7 | 152.6 | 938.2 |
| 23 | 0.04100 | 0.06228 | 7.594 | 41.96 | 152.6 | 942.2 |
| 24 | 0.04047 | 0.06176 | 7.59 | 41.93 | 152.6 | 945.9 |
| 25 | 0.03988 | 0.06387 | 8.154 | 45.05 | 152.6 | 950.1 |
| 26 | 0.03906 | 0.06177 | 7.623 | 42.12 | 152.6 | 953.7 |
| 27 | 0.03820 | 0.06355 | 7.616 | 42.08 | 152.6 | 957.6 |
| 28 | 0.03759 | 0.06274 | 7.571 | 41.83 | 152.6 | 961.5 |
| 29 | 0.03779 | 0.06441 | 7.513 | 41.51 | 152.6 | 965.5 |

## Metrics

```json
{
  "best_val_kl": 0.05825086489905043,
  "best_epoch": 14,
  "final": {
    "best_val_kl": 0.05825086489905043,
    "best_epoch": 14,
    "epochs_run": 29,
    "epochs_cap": 60,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05825077852008028,
      "MAE": 0.012531269951971628,
      "MSE": 0.0003980076300518565,
      "RMSE": 0.019950128572313926,
      "SpearmanR": 0.9257971598527471,
      "Wasserstein": 0.5391020209234701,
      "KSstat": 0.29418429003021146,
      "KL_batchmean_rows": 0.05825086489905043
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.060453678277558834,
      "MAE": 0.012538026820310669,
      "MSE": 0.00040017348327098766,
      "RMSE": 0.020004336611619683,
      "SpearmanR": 0.9058528204982101,
      "Wasserstein": 0.5580362714263126,
      "KSstat": 0.28714894106814,
      "KL_batchmean_rows": 0.06045376156794652
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_patchmask_p8s2N13_d64e2h4ff256_dr0.1_10f_teach_pre_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

PatchMaskFinetune[p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5][teacher_history] 10f seed 44 pretrained: best val(chr6) KL 0.05825 @ep14 (run 29/60, cap_binding=False); test(chr9) KL 0.06045, Sp 0.9059; reload_delta=0.00e+00

