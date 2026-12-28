# Run opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:33:36+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.6_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 111248, "params_trainable": 111248, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.6, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.6}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.6}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.6_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 607.1272521018982 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 818 MB; mps_driver ~136 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.85, "used_gb": 7.13, "percent": 50.9}, "epoch_sec_median": 14.918987035751343}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 16.97 | 93.76 | 136.2 | 716.4 |
| 2 | 16.06 | 88.72 | 136.2 | 720 |
| 3 | 16.37 | 90.42 | 136.2 | 723 |
| 4 | 16.16 | 89.27 | 136.2 | 725.7 |
| 5 | 15.7 | 86.72 | 136.2 | 728.6 |
| 6 | 14.75 | 81.5 | 136.2 | 731.2 |
| 7 | 16.51 | 91.23 | 136.2 | 733.7 |
| 8 | 16.37 | 90.42 | 136.2 | 736.2 |
| 9 | 16.55 | 91.42 | 136.2 | 738.7 |
| 10 | 16.49 | 91.12 | 136.2 | 741.3 |
| 11 | 16.48 | 91.07 | 136.2 | 743.8 |
| 12 | 16.25 | 89.8 | 136.2 | 746.4 |
| 13 | 16.17 | 89.35 | 136.2 | 749 |
| 14 | 15.41 | 85.11 | 136.2 | 751.8 |
| 15 | 15.02 | 83.01 | 136.2 | 754.5 |
| 16 | 15.14 | 83.66 | 136.2 | 757 |
| 17 | 14.82 | 81.87 | 136.2 | 759.8 |
| 18 | 12.89 | 71.24 | 136.2 | 762.2 |
| 19 | 14.66 | 80.98 | 136.2 | 764.9 |
| 20 | 14.88 | 82.2 | 136.2 | 767.3 |
| 21 | 14.67 | 81.07 | 136.2 | 770 |
| 22 | 14.96 | 82.67 | 136.2 | 772.4 |
| 23 | 14.67 | 81.04 | 136.2 | 775 |
| 24 | 14.83 | 81.96 | 136.2 | 777.5 |
| 25 | 14.74 | 81.44 | 136.2 | 780 |
| 26 | 14.88 | 82.19 | 136.2 | 782.4 |
| 27 | 14.83 | 81.93 | 136.2 | 785.3 |
| 28 | 14.99 | 82.83 | 136.2 | 787.8 |
| 29 | 14.7 | 81.24 | 136.2 | 790.4 |
| 30 | 14.84 | 81.99 | 136.2 | 792.8 |
| 31 | 15 | 82.85 | 136.2 | 795.3 |
| 32 | 14.92 | 82.43 | 136.2 | 797.9 |
| 33 | 14.72 | 81.34 | 136.2 | 800.4 |
| 34 | 14.77 | 81.62 | 136.2 | 802.9 |
| 35 | 15.11 | 83.47 | 136.2 | 805.6 |
| 36 | 12.72 | 70.27 | 136.2 | 808 |
| 37 | 14.76 | 81.56 | 136.2 | 810.5 |
| 38 | 14.49 | 80.05 | 136.2 | 813 |
| 39 | 14.71 | 81.26 | 136.2 | 815.6 |
| 40 | 12.94 | 71.48 | 136.2 | 818.1 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6526528761531767,
    "last_train_mse": 0.24735456408716697
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.6_nf1_lr1.0e-03_s42: 10f p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.6 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.65265 -> 0.24735; duration 607s

