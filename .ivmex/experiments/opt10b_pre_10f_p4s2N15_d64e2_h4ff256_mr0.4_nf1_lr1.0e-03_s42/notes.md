# Run opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:27:11+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p4s2N15_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 106216, "params_trainable": 106216, "arch_hparams": {"patch_len": 4, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4, "seq_len": 32}, "n_patches": 15}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 4, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 4, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p4s2N15_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 699.7172749042511 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 828 MB; mps_driver ~152 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.85, "used_gb": 8.12, "percent": 57.2}, "epoch_sec_median": 17.806257009506226}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 18.41 | 101.7 | 152.2 | 726.7 |
| 2 | 17.22 | 95.11 | 152.2 | 729.2 |
| 3 | 18.02 | 99.58 | 152.2 | 732.3 |
| 4 | 17.61 | 97.28 | 152.2 | 735.1 |
| 5 | 17.98 | 99.35 | 152.2 | 737.8 |
| 6 | 17.85 | 98.63 | 152.2 | 740.5 |
| 7 | 17.72 | 97.88 | 152.2 | 743.2 |
| 8 | 17.87 | 98.73 | 152.2 | 745.7 |
| 9 | 17.88 | 98.77 | 152.2 | 748.3 |
| 10 | 17.98 | 99.34 | 152.2 | 750.9 |
| 11 | 17.92 | 99.01 | 152.2 | 753.6 |
| 12 | 17.92 | 99 | 152.2 | 756.3 |
| 13 | 18.1 | 100 | 152.2 | 758.9 |
| 14 | 17.97 | 99.31 | 152.2 | 761.8 |
| 15 | 18.17 | 100.4 | 152.2 | 764.3 |
| 16 | 17.81 | 98.38 | 152.2 | 766.8 |
| 17 | 18.02 | 99.56 | 152.2 | 769.4 |
| 18 | 17.82 | 98.43 | 152.2 | 772 |
| 19 | 17.95 | 99.16 | 152.2 | 774.5 |
| 20 | 17.67 | 97.65 | 152.2 | 777 |
| 21 | 17.94 | 99.11 | 152.2 | 779.5 |
| 22 | 17.98 | 99.32 | 152.2 | 782.1 |
| 23 | 17.64 | 97.47 | 152.2 | 784.4 |
| 24 | 17.57 | 97.08 | 152.2 | 787 |
| 25 | 17.82 | 98.43 | 152.2 | 789.5 |
| 26 | 17.9 | 98.92 | 152.2 | 792 |
| 27 | 16.8 | 92.84 | 152.2 | 794.5 |
| 28 | 16.55 | 91.45 | 152.2 | 797.3 |
| 29 | 16.75 | 92.54 | 152.2 | 799.8 |
| 30 | 16.65 | 92 | 152.2 | 802.2 |
| 31 | 16.84 | 93.05 | 152.2 | 805 |
| 32 | 15.48 | 85.51 | 152.2 | 807.5 |
| 33 | 16.3 | 90.08 | 152.2 | 810.1 |
| 34 | 16.69 | 92.2 | 152.2 | 812.6 |
| 35 | 17.09 | 94.4 | 152.2 | 815 |
| 36 | 16.86 | 93.16 | 152.2 | 817.6 |
| 37 | 16.89 | 93.31 | 152.2 | 820.1 |
| 38 | 16.89 | 93.3 | 152.2 | 822.6 |
| 39 | 17.15 | 94.78 | 152.2 | 825.2 |
| 40 | 16.72 | 92.37 | 152.2 | 827.6 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6620592333335245,
    "last_train_mse": 0.22731974531603122
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p4s2N15_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42: 10f p4s2N15_d64_e2_h4_ff256_dr0.1_nf1_mr0.4 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.66206 -> 0.22732; duration 700s

