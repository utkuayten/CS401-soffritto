# Run opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T15:01:24+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2 d64 e2 mask 0.5, 9f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 110216, "params_trainable": 110216, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 9, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.5}' --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2 d64 e2 mask 0.5, 9f, 40 epochs' --tags opt10b_pretrain`
- duration: 227.0650761127472 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 814 MB; mps_driver ~112 MB", "system_memory": {"total_gb": 16.0, "available_gb": 9.97, "used_gb": 5.0, "percent": 37.7}, "epoch_sec_median": 6.349663019180298}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 6.879 | 38 | 112.2 | 711.9 |
| 2 | 6.188 | 34.19 | 112.2 | 716.2 |
| 3 | 6.381 | 35.25 | 112.2 | 718.8 |
| 4 | 6.347 | 35.07 | 112.2 | 721.9 |
| 5 | 6.398 | 35.35 | 112.2 | 724.5 |
| 6 | 6.439 | 35.57 | 112.2 | 727 |
| 7 | 6.48 | 35.8 | 112.2 | 729.4 |
| 8 | 6.299 | 34.8 | 112.2 | 732.4 |
| 9 | 6.343 | 35.05 | 112.2 | 735 |
| 10 | 6.347 | 35.07 | 112.2 | 737.3 |
| 11 | 6.384 | 35.27 | 112.2 | 740 |
| 12 | 6.315 | 34.89 | 112.2 | 742.6 |
| 13 | 6.362 | 35.15 | 112.2 | 745.1 |
| 14 | 6.407 | 35.4 | 112.2 | 747.7 |
| 15 | 6.364 | 35.16 | 112.2 | 750.1 |
| 16 | 6.375 | 35.22 | 112.2 | 753 |
| 17 | 6.327 | 34.96 | 112.2 | 755.4 |
| 18 | 6.437 | 35.56 | 112.2 | 757.9 |
| 19 | 6.35 | 35.08 | 112.2 | 760.5 |
| 20 | 6.37 | 35.2 | 112.2 | 762.9 |
| 21 | 6.366 | 35.17 | 112.2 | 765.6 |
| 22 | 6.44 | 35.58 | 112.2 | 768 |
| 23 | 6.352 | 35.1 | 112.2 | 770.5 |
| 24 | 6.455 | 35.66 | 112.2 | 773.1 |
| 25 | 6.324 | 34.94 | 112.2 | 775.6 |
| 26 | 6.388 | 35.29 | 112.2 | 778.1 |
| 27 | 6.359 | 35.13 | 112.2 | 780.7 |
| 28 | 6.435 | 35.55 | 112.2 | 783.5 |
| 29 | 4.649 | 25.68 | 112.2 | 785.9 |
| 30 | 3.861 | 21.33 | 112.2 | 788.4 |
| 31 | 3.864 | 21.35 | 112.2 | 790.8 |
| 32 | 3.912 | 21.62 | 112.2 | 793.4 |
| 33 | 3.813 | 21.07 | 112.2 | 796.1 |
| 34 | 3.826 | 21.14 | 112.2 | 798.6 |
| 35 | 3.852 | 21.28 | 112.2 | 801.1 |
| 36 | 3.888 | 21.48 | 112.2 | 803.5 |
| 37 | 3.873 | 21.4 | 112.2 | 806 |
| 38 | 4.025 | 22.24 | 112.2 | 808.8 |
| 39 | 3.92 | 21.66 | 112.2 | 811.6 |
| 40 | 3.958 | 21.87 | 112.2 | 814 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.681829206192691,
    "last_train_mse": 0.1925941234794111
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_9f_p8s2N13_d64e2_h4ff256_mr0.5_nf1_lr1.0e-03_s42: 9f p8s2N13_d64_e2_h4_ff256_dr0.1_nf1_mr0.5 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.68183 -> 0.19259; duration 227s

