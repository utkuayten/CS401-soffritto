# Run opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:15:28+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s4N7_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 110864, "params_trainable": 110864, "arch_hparams": {"patch_len": 8, "stride": 4, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4, "seq_len": 32}, "n_patches": 7}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 4, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 4, "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s4N7_d64e2_h4ff256_mr0.4_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 255.7352020740509 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 820 MB; mps_driver ~86 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.89, "used_gb": 6.08, "percent": 44.4}, "epoch_sec_median": 6.202441930770874}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 11.71 | 64.68 | 86.2 | 720.3 |
| 2 | 7.473 | 41.29 | 86.2 | 723.3 |
| 3 | 6.111 | 33.76 | 86.2 | 725.9 |
| 4 | 6.223 | 34.38 | 86.2 | 728.5 |
| 5 | 6.096 | 33.68 | 86.2 | 731 |
| 6 | 6.26 | 34.59 | 86.2 | 733.9 |
| 7 | 6.319 | 34.91 | 86.2 | 736.3 |
| 8 | 6.111 | 33.76 | 86.2 | 738.9 |
| 9 | 6.162 | 34.04 | 86.2 | 741.5 |
| 10 | 6.076 | 33.57 | 86.2 | 744.1 |
| 11 | 6.16 | 34.03 | 86.2 | 747 |
| 12 | 6.097 | 33.68 | 86.2 | 749.5 |
| 13 | 6.102 | 33.71 | 86.2 | 752 |
| 14 | 6.21 | 34.31 | 86.2 | 754.5 |
| 15 | 6.178 | 34.13 | 86.2 | 757.5 |
| 16 | 6.172 | 34.1 | 86.2 | 759.9 |
| 17 | 6.037 | 33.36 | 86.2 | 762.4 |
| 18 | 6.149 | 33.97 | 86.2 | 765 |
| 19 | 6.213 | 34.33 | 86.2 | 767.4 |
| 20 | 6.246 | 34.51 | 86.2 | 770 |
| 21 | 6.109 | 33.75 | 86.2 | 772.5 |
| 22 | 6.202 | 34.27 | 86.2 | 775 |
| 23 | 6.186 | 34.18 | 86.2 | 777.6 |
| 24 | 6.341 | 35.04 | 86.2 | 780.1 |
| 25 | 6.146 | 33.96 | 86.2 | 782.7 |
| 26 | 6.197 | 34.24 | 86.2 | 785.1 |
| 27 | 6.196 | 34.23 | 86.2 | 787.7 |
| 28 | 6.296 | 34.78 | 86.2 | 790.3 |
| 29 | 6.194 | 34.22 | 86.2 | 792.8 |
| 30 | 6.221 | 34.37 | 86.2 | 795.1 |
| 31 | 6.227 | 34.4 | 86.2 | 797.8 |
| 32 | 6.288 | 34.74 | 86.2 | 800.2 |
| 33 | 6.175 | 34.12 | 86.2 | 802.8 |
| 34 | 6.257 | 34.57 | 86.2 | 805.2 |
| 35 | 6.307 | 34.84 | 86.2 | 807.7 |
| 36 | 6.357 | 35.12 | 86.2 | 810.2 |
| 37 | 6.224 | 34.39 | 86.2 | 812.8 |
| 38 | 6.215 | 34.33 | 86.2 | 815.3 |
| 39 | 6.306 | 34.84 | 86.2 | 818 |
| 40 | 6.193 | 34.22 | 86.2 | 820.4 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6811277951983458,
    "last_train_mse": 0.2961899405190958
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s4N7_d64e2_h4ff256_mr0.4_nf1_lr1.0e-03_s42: 10f p8s4N7_d64_e2_h4_ff256_dr0.1_nf1_mr0.4 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.68113 -> 0.29619; duration 256s

