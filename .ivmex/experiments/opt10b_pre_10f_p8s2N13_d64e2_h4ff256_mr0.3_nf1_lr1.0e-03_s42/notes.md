# Run opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:27:36+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.3_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 111248, "params_trainable": 111248, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.3, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.3}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.3}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.3_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 666.9365389347076 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 816 MB; mps_driver ~136 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.08, "used_gb": 7.89, "percent": 55.8}, "epoch_sec_median": 16.93616509437561}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 17.92 | 99.01 | 136.2 | 712.5 |
| 2 | 17.12 | 94.56 | 136.2 | 716 |
| 3 | 17.08 | 94.34 | 136.2 | 718.8 |
| 4 | 16.93 | 93.55 | 136.2 | 722.1 |
| 5 | 17.21 | 95.1 | 136.2 | 724.9 |
| 6 | 17.04 | 94.16 | 136.2 | 727.9 |
| 7 | 17.22 | 95.13 | 136.2 | 730.4 |
| 8 | 17.1 | 94.45 | 136.2 | 733.1 |
| 9 | 17.35 | 95.87 | 136.2 | 735.7 |
| 10 | 17.3 | 95.58 | 136.2 | 738.4 |
| 11 | 17.24 | 95.24 | 136.2 | 741 |
| 12 | 17.06 | 94.28 | 136.2 | 743.5 |
| 13 | 17.03 | 94.11 | 136.2 | 746.7 |
| 14 | 17.43 | 96.27 | 136.2 | 749.5 |
| 15 | 17.36 | 95.9 | 136.2 | 752 |
| 16 | 17.05 | 94.19 | 136.2 | 754.6 |
| 17 | 16.94 | 93.57 | 136.2 | 757.3 |
| 18 | 17.26 | 95.37 | 136.2 | 759.8 |
| 19 | 17.13 | 94.67 | 136.2 | 762.3 |
| 20 | 17.02 | 94.04 | 136.2 | 764.7 |
| 21 | 16.89 | 93.33 | 136.2 | 767.3 |
| 22 | 17 | 93.95 | 136.2 | 769.8 |
| 23 | 16.86 | 93.14 | 136.2 | 772.4 |
| 24 | 16.77 | 92.65 | 136.2 | 775 |
| 25 | 15.78 | 87.16 | 136.2 | 777.7 |
| 26 | 16.15 | 89.23 | 136.2 | 780.1 |
| 27 | 16 | 88.42 | 136.2 | 782.9 |
| 28 | 16.05 | 88.67 | 136.2 | 785.3 |
| 29 | 16.2 | 89.52 | 136.2 | 787.9 |
| 30 | 14.55 | 80.4 | 136.2 | 790.7 |
| 31 | 15.75 | 87.02 | 136.2 | 793.1 |
| 32 | 16.26 | 89.81 | 136.2 | 795.7 |
| 33 | 16.39 | 90.54 | 136.2 | 798.2 |
| 34 | 16.12 | 89.07 | 136.2 | 800.6 |
| 35 | 16.36 | 90.39 | 136.2 | 803.2 |
| 36 | 16.28 | 89.94 | 136.2 | 805.7 |
| 37 | 16.03 | 88.54 | 136.2 | 808.2 |
| 38 | 16.03 | 88.59 | 136.2 | 810.7 |
| 39 | 14.48 | 80 | 136.2 | 813.2 |
| 40 | 15.91 | 87.89 | 136.2 | 816.5 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6344882821180544,
    "last_train_mse": 0.14233048214932173
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.3_nf1_lr1.0e-03_s42: 10f p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.3 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.63449 -> 0.14233; duration 667s

