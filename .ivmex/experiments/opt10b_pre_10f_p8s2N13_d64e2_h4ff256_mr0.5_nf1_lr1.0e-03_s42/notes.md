# Run opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:36:31+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.5_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 111248, "params_trainable": 111248, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.5_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 556.4638261795044 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 818 MB; mps_driver ~136 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.2, "used_gb": 8.78, "percent": 61.2}, "epoch_sec_median": 14.465601921081543}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 15.77 | 87.12 | 136.2 | 717.3 |
| 2 | 14.93 | 82.5 | 136.2 | 719.8 |
| 3 | 14.47 | 79.92 | 136.2 | 723.3 |
| 4 | 12.63 | 69.79 | 136.2 | 726.8 |
| 5 | 14.46 | 79.89 | 136.2 | 729.4 |
| 6 | 14.88 | 82.24 | 136.2 | 731.9 |
| 7 | 14.66 | 80.99 | 136.2 | 734.5 |
| 8 | 14.68 | 81.1 | 136.2 | 737 |
| 9 | 14.65 | 80.94 | 136.2 | 739.5 |
| 10 | 14.68 | 81.11 | 136.2 | 742 |
| 11 | 14.88 | 82.21 | 136.2 | 745 |
| 12 | 14.67 | 81.07 | 136.2 | 747.5 |
| 13 | 14.85 | 82.05 | 136.2 | 749.9 |
| 14 | 14.71 | 81.27 | 136.2 | 752.4 |
| 15 | 14.68 | 81.11 | 136.2 | 754.9 |
| 16 | 14.77 | 81.62 | 136.2 | 757.5 |
| 17 | 14.43 | 79.75 | 136.2 | 760 |
| 18 | 14.65 | 80.96 | 136.2 | 762.6 |
| 19 | 14.72 | 81.34 | 136.2 | 765.2 |
| 20 | 14.89 | 82.25 | 136.2 | 767.7 |
| 21 | 14.8 | 81.77 | 136.2 | 770.1 |
| 22 | 12.76 | 70.48 | 136.2 | 772.5 |
| 23 | 14.39 | 79.51 | 136.2 | 775 |
| 24 | 14.37 | 79.4 | 136.2 | 777.7 |
| 25 | 14.54 | 80.33 | 136.2 | 780.1 |
| 26 | 13.36 | 73.81 | 136.2 | 782.7 |
| 27 | 11.45 | 63.23 | 136.2 | 785.2 |
| 28 | 10.27 | 56.72 | 136.2 | 787.9 |
| 29 | 12.35 | 68.21 | 136.2 | 790.3 |
| 30 | 12.19 | 67.37 | 136.2 | 792.8 |
| 31 | 12.43 | 68.69 | 136.2 | 795.3 |
| 32 | 12.49 | 68.99 | 136.2 | 797.9 |
| 33 | 12.28 | 67.85 | 136.2 | 800.4 |
| 34 | 12.46 | 68.86 | 136.2 | 802.8 |
| 35 | 12.41 | 68.59 | 136.2 | 805.4 |
| 36 | 12.44 | 68.72 | 136.2 | 807.9 |
| 37 | 12.36 | 68.29 | 136.2 | 810.5 |
| 38 | 12.38 | 68.4 | 136.2 | 812.8 |
| 39 | 13.59 | 75.1 | 136.2 | 815.6 |
| 40 | 18.64 | 103 | 136.2 | 818.3 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6401546832935586,
    "last_train_mse": 0.17555211072797933
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42: 10f p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.64015 -> 0.17555; duration 556s

