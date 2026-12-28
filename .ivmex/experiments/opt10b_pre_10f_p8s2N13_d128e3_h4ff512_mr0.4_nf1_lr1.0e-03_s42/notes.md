# Run opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42

- **created_at:** 2026-12-28T14:23:26+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10B masked-patch pretraining (train chroms only) p8s2N13_d128e3_h4ff512_mr0.4_nf1, 10f, 40 epochs

## What was run

- model: `{"name": "PatchMaskPretrainer", "params_total": 617296, "params_trainable": 617296, "arch_hparams": {"patch_len": 8, "stride": 2, "d_model": 128, "n_heads": 4, "n_layers": 3, "d_ff": 512, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4, "seq_len": 32}, "n_patches": 13}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (no val/test chrom loaded)", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"patch_len": 8, "stride": 2, "d_model": 128, "n_heads": 4, "n_layers": 3, "d_ff": 512, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "optimizer": "AdamW", "batch_size": 256, "epochs": 40, "n_features": 10, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_patch_mask.py' --stage pretrain --arch_config '{"patch_len": 8, "stride": 2, "d_model": 128, "n_heads": 4, "n_layers": 3, "d_ff": 512, "dropout": 0.1, "norm_first": true, "mask_ratio": 0.4}' --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 40 --ckpt_epochs 10,20 --seed 42 --run_id opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain' --objective 'Option 10B masked-patch pretraining (train chroms only) p8s2N13_d128e3_h4ff512_mr0.4_nf1, 10f, 40 epochs' --tags opt10b_pretrain`
- duration: 733.2180368900299 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 863 MB; mps_driver ~224 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.62, "used_gb": 8.35, "percent": 58.7}, "epoch_sec_median": 10.843833208084106}`

## Eval protocol

Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train chromosomes only; mask_ratio random patches per window replaced by a learned mask token; no chromosome 6 / 9 window and no Hi-C target is used.

## Training history

| epoch | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|
| 1 | 16.59 | 91.66 | 224.2 | 726.7 |
| 2 | 10.9 | 60.2 | 224.2 | 729.8 |
| 3 | 10.73 | 59.27 | 224.2 | 733.7 |
| 4 | 10.71 | 59.15 | 224.2 | 737.4 |
| 5 | 10.84 | 59.86 | 224.2 | 740.8 |
| 6 | 10.71 | 59.14 | 224.2 | 744.2 |
| 7 | 10.68 | 59.03 | 224.2 | 747.7 |
| 8 | 10.71 | 59.18 | 224.2 | 751.3 |
| 9 | 10.74 | 59.34 | 224.2 | 754.8 |
| 10 | 10.79 | 59.62 | 224.2 | 758.4 |
| 11 | 10.75 | 59.39 | 224.2 | 761.8 |
| 12 | 10.79 | 59.6 | 224.2 | 765.2 |
| 13 | 10.81 | 59.7 | 224.2 | 768.8 |
| 14 | 10.82 | 59.78 | 224.2 | 772.5 |
| 15 | 10.76 | 59.44 | 224.2 | 775.8 |
| 16 | 10.8 | 59.65 | 224.2 | 779.2 |
| 17 | 10.8 | 59.68 | 224.2 | 782.5 |
| 18 | 10.73 | 59.26 | 224.2 | 786.2 |
| 19 | 10.84 | 59.91 | 224.2 | 789.5 |
| 20 | 10.79 | 59.6 | 224.2 | 792.9 |
| 21 | 10.83 | 59.84 | 224.2 | 796.6 |
| 22 | 10.83 | 59.84 | 224.2 | 799.9 |
| 23 | 10.77 | 59.48 | 224.2 | 803.3 |
| 24 | 18.16 | 100.3 | 224.2 | 808.9 |
| 25 | 28.32 | 156.5 | 224.2 | 812.4 |
| 26 | 28.6 | 158 | 224.2 | 815.9 |
| 27 | 29.11 | 160.8 | 224.2 | 819.8 |
| 28 | 28.59 | 158 | 224.2 | 823 |
| 29 | 29.26 | 161.6 | 224.2 | 826.5 |
| 30 | 29.05 | 160.5 | 224.2 | 829.8 |
| 31 | 28.69 | 158.5 | 224.2 | 833.2 |
| 32 | 29.02 | 160.3 | 224.2 | 836.5 |
| 33 | 28.81 | 159.1 | 224.2 | 840 |
| 34 | 28.5 | 157.4 | 224.2 | 843.3 |
| 35 | 28.75 | 158.9 | 224.2 | 846.7 |
| 36 | 28.84 | 159.4 | 224.2 | 849.8 |
| 37 | 28.7 | 158.6 | 224.2 | 853.2 |
| 38 | 28.77 | 159 | 224.2 | 856.7 |
| 39 | 28.61 | 158.1 | 224.2 | 859.9 |
| 40 | 28.54 | 157.7 | 224.2 | 863.3 |

## Metrics

```json
{
  "final": {
    "epochs_run": 40,
    "first_train_mse": 0.6106493988419106,
    "last_train_mse": 0.08896706277988234
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42",
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep10.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep20.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/pretrain_ep40.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/pretrain_last.pt"
  ],
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/metrics.json",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt10b_pretrain/opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

Option 10B masked-patch pretraining opt10b_pre_10f_p8s2N13_d128e3_h4ff512_mr0.4_nf1_lr1.0e-03_s42: 10f p8s2N13_d128_e3_h4_ff512_dr0.1_nf1_mr0.4 seed 42, 40 epochs on train chroms only (46584 windows); masked-patch MSE 0.61065 -> 0.08897; duration 733s

