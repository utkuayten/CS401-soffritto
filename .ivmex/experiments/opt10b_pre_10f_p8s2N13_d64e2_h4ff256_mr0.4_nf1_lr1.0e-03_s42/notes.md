# Run opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:16:26+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 111248, "params_trainable": 111248, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2N13_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 314.0274250507355 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 823 MB; mps_driver ~136 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.75, "used_gb": 8.22, "percent": 57.8}, "epoch_sec_median": 6.865489959716797}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 12.25 | 67.68 | 136.2 | 721.5 |
| 2 | 7.986 | 44.12 | 136.2 | 724 |
| 3 | 6.793 | 37.53 | 136.2 | 726.8 |
| 4 | 6.818 | 37.67 | 136.2 | 729.3 |
| 5 | 6.8 | 37.57 | 136.2 | 731.9 |
| 6 | 6.867 | 37.94 | 136.2 | 734.6 |
| 7 | 6.896 | 38.1 | 136.2 | 737.1 |
| 8 | 6.813 | 37.64 | 136.2 | 739.6 |
| 9 | 6.725 | 37.16 | 136.2 | 742.3 |
| 10 | 6.833 | 37.75 | 136.2 | 744.9 |
| 11 | 6.839 | 37.78 | 136.2 | 747.4 |
| 12 | 6.768 | 37.39 | 136.2 | 750.2 |
| 13 | 6.783 | 37.48 | 136.2 | 752.7 |
| 14 | 6.85 | 37.85 | 136.2 | 755.2 |
| 15 | 6.871 | 37.96 | 136.2 | 757.8 |
| 16 | 6.768 | 37.39 | 136.2 | 760.5 |
| 17 | 6.876 | 37.99 | 136.2 | 763.1 |
| 18 | 6.865 | 37.93 | 136.2 | 765.6 |
| 19 | 6.842 | 37.8 | 136.2 | 768.2 |
| 20 | 6.895 | 38.09 | 136.2 | 770.7 |
| 21 | 6.819 | 37.68 | 136.2 | 773.1 |
| 22 | 6.905 | 38.15 | 136.2 | 775.8 |
| 23 | 6.807 | 37.61 | 136.2 | 778.2 |
| 24 | 6.92 | 38.23 | 136.2 | 780.8 |
| 25 | 6.864 | 37.92 | 136.2 | 783.4 |
| 26 | 6.898 | 38.11 | 136.2 | 785.9 |
| 27 | 6.849 | 37.84 | 136.2 | 788.5 |
| 28 | 6.933 | 38.3 | 136.2 | 790.9 |
| 29 | 6.833 | 37.75 | 136.2 | 793.3 |
| 30 | 6.856 | 37.88 | 136.2 | 796 |
| 31 | 7.013 | 38.74 | 136.2 | 798.7 |
| 32 | 6.963 | 38.47 | 136.2 | 801.3 |
| 33 | 6.846 | 37.83 | 136.2 | 803.7 |
| 34 | 6.875 | 37.98 | 136.2 | 806.3 |
| 35 | 6.885 | 38.04 | 136.2 | 808.8 |
| 36 | 6.844 | 37.81 | 136.2 | 811.3 |
| 37 | 8.831 | 48.79 | 136.2 | 815.2 |
| 38 | 16.73 | 92.44 | 136.2 | 817.8 |
| 39 | 16.84 | 93.03 | 136.2 | 820.6 |
| 40 | 17.23 | 95.21 | 136.2 | 823 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6358899055923546,
    "last_train_mse": 0.15699495934979033
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s2N13_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42: 10f p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.4 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.63589 -> 0.15699; duration 314s

