# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42

- **created_at:** 2026-12-28T14:32:31+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=10)", "params_total": 143824, "params_trainable": 143824, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 42 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 10f`
- duration: 454.3133330345154 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 802 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.81, "used_gb": 7.17, "percent": 51.2}, "epoch_sec_median": 15.279648065567017, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11540 | 0.07705 | 17.79 | 98.26 | 200.1 | 723.1 |
| 2 | 0.06787 | 0.06243 | 17.16 | 94.8 | 200.2 | 742.1 |
| 3 | 0.06209 | 0.06340 | 17.33 | 95.75 | 200.2 | 744.3 |
| 4 | 0.06005 | 0.06473 | 17.14 | 94.71 | 200.2 | 746.6 |
| 5 | 0.05738 | 0.05999 | 17.52 | 96.82 | 200.2 | 749 |
| 6 | 0.05611 | 0.06073 | 17.18 | 94.94 | 200.2 | 751.7 |
| 7 | 0.05521 | 0.05924 | 17.41 | 96.21 | 200.2 | 754 |
| 8 | 0.05443 | 0.06421 | 15.36 | 84.85 | 200.2 | 756.9 |
| 9 | 0.05332 | 0.06451 | 16.28 | 89.92 | 200.2 | 759.3 |
| 10 | 0.05210 | 0.06196 | 15.28 | 84.42 | 200.2 | 761.5 |
| 11 | 0.05149 | 0.06069 | 14.99 | 82.8 | 200.2 | 763.9 |
| 12 | 0.05113 | 0.05831 | 12.64 | 69.81 | 200.2 | 766.2 |
| 13 | 0.05037 | 0.05867 | 15.12 | 83.52 | 200.2 | 768.4 |
| 14 | 0.04955 | 0.06038 | 15.07 | 83.24 | 200.2 | 770.5 |
| 15 | 0.04927 | 0.05968 | 15.03 | 83.04 | 200.2 | 772.9 |
| 16 | 0.04884 | 0.06127 | 15.22 | 84.1 | 200.2 | 775.3 |
| 17 | 0.04818 | 0.05929 | 15.21 | 84.06 | 200.2 | 777.4 |
| 18 | 0.04730 | 0.06087 | 15.25 | 84.25 | 200.2 | 779.7 |
| 19 | 0.04716 | 0.06410 | 15.37 | 84.94 | 200.2 | 781.8 |
| 20 | 0.04646 | 0.06302 | 15.28 | 84.41 | 200.2 | 783.9 |
| 21 | 0.04636 | 0.06095 | 15.33 | 84.71 | 200.2 | 786.2 |
| 22 | 0.04589 | 0.06102 | 15.2 | 84 | 200.2 | 788.3 |
| 23 | 0.04565 | 0.06183 | 15.23 | 84.15 | 200.2 | 790.5 |
| 24 | 0.04494 | 0.06352 | 15.31 | 84.6 | 200.2 | 792.9 |
| 25 | 0.04420 | 0.06389 | 15.36 | 84.86 | 200.2 | 795 |
| 26 | 0.04439 | 0.06059 | 15.2 | 83.95 | 200.2 | 797.2 |
| 27 | 0.04395 | 0.06580 | 15.09 | 83.39 | 200.2 | 799.2 |
| 28 | 0.04374 | 0.06451 | 15.07 | 83.26 | 200.2 | 801.5 |

## Metrics

```json
{
  "best_val_kl": 0.05831409350622817,
  "best_epoch": 12,
  "final": {
    "best_val_kl": 0.05831409350622817,
    "best_epoch": 12,
    "epochs_run": 28,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05831400878551499,
      "MAE": 0.012433682125298261,
      "MSE": 0.0003913006609473787,
      "RMSE": 0.019781321011180693,
      "SpearmanR": 0.9251579925583071,
      "Wasserstein": 0.5388635510086477,
      "KSstat": 0.2929380664652568,
      "KL_batchmean_rows": 0.05831409350622817
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06399133345881544,
      "MAE": 0.01272320665408815,
      "MSE": 0.0004226852669805618,
      "RMSE": 0.020559310955879862,
      "SpearmanR": 0.9024626788579089,
      "Wasserstein": 0.5722781669578993,
      "KSstat": 0.28749424493554326,
      "KL_batchmean_rows": 0.06399141907911494
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 10f seed 42: best val(chr6) KL 0.05831 @ep12 (run 28/100, cap_binding=False); test(chr9) KL 0.06399, Sp 0.9025; reload_delta=0.00e+00

