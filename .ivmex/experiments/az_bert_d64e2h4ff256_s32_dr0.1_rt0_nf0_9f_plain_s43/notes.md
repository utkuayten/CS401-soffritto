# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43

- **created_at:** 2026-12-28T14:51:27+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=9)", "params_total": 143760, "params_trainable": 143760, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 43 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 9f`
- duration: 471.7920551300049 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 785 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.9, "used_gb": 8.08, "percent": 56.9}, "epoch_sec_median": 19.049466848373413, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11203 | 0.07605 | 20.16 | 111.4 | 200.1 | 714.7 |
| 2 | 0.06729 | 0.07184 | 16.37 | 90.42 | 200.2 | 734.4 |
| 3 | 0.06367 | 0.06762 | 19.2 | 106.1 | 200.2 | 736.8 |
| 4 | 0.06130 | 0.06460 | 18.97 | 104.8 | 200.2 | 739 |
| 5 | 0.05947 | 0.06906 | 19.05 | 105.2 | 200.2 | 741.5 |
| 6 | 0.05823 | 0.06332 | 19.04 | 105.2 | 200.2 | 744 |
| 7 | 0.05733 | 0.06634 | 19.26 | 106.4 | 200.2 | 746.9 |
| 8 | 0.05604 | 0.06255 | 18.91 | 104.5 | 200.2 | 749 |
| 9 | 0.05500 | 0.06358 | 19.22 | 106.2 | 200.2 | 751.8 |
| 10 | 0.05379 | 0.06613 | 17.93 | 99.04 | 200.2 | 754.1 |
| 11 | 0.05320 | 0.06337 | 18.62 | 102.9 | 200.2 | 756.2 |
| 12 | 0.05266 | 0.06770 | 18.11 | 100 | 200.2 | 758.6 |
| 13 | 0.05243 | 0.06478 | 18.69 | 103.3 | 200.2 | 760.7 |
| 14 | 0.05161 | 0.06463 | 18.62 | 102.9 | 200.2 | 762.9 |
| 15 | 0.05068 | 0.06359 | 18.62 | 102.9 | 200.2 | 765.1 |
| 16 | 0.05021 | 0.06395 | 18.19 | 100.5 | 200.2 | 767.3 |
| 17 | 0.04978 | 0.06873 | 18.91 | 104.5 | 200.2 | 769.8 |
| 18 | 0.04936 | 0.06468 | 19.77 | 109.2 | 200.2 | 772.1 |
| 19 | 0.04919 | 0.06376 | 19.75 | 109.1 | 200.2 | 774.2 |
| 20 | 0.04833 | 0.06489 | 19.45 | 107.5 | 200.2 | 776.5 |
| 21 | 0.04745 | 0.06343 | 19.84 | 109.6 | 200.2 | 778.6 |
| 22 | 0.04731 | 0.06817 | 19.73 | 109 | 200.2 | 780.9 |
| 23 | 0.04679 | 0.06287 | 19.61 | 108.3 | 200.2 | 782.9 |
| 24 | 0.04670 | 0.06623 | 19.34 | 106.9 | 200.2 | 785.2 |

## Metrics

```json
{
  "best_val_kl": 0.06255345358949413,
  "best_epoch": 8,
  "final": {
    "best_val_kl": 0.06255345358949413,
    "best_epoch": 8,
    "epochs_run": 24,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06255336726909358,
      "MAE": 0.013160525534087706,
      "MSE": 0.00042578417493090696,
      "RMSE": 0.020634538398784378,
      "SpearmanR": 0.92131952785109,
      "Wasserstein": 0.5735876119425793,
      "KSstat": 0.2982439577039275,
      "KL_batchmean_rows": 0.06255345358949413
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.0648921054969111,
      "MAE": 0.013252593542119462,
      "MSE": 0.00042562433740418704,
      "RMSE": 0.02063066497726593,
      "SpearmanR": 0.9020172500343928,
      "Wasserstein": 0.5895419735473918,
      "KSstat": 0.29109116022099446,
      "KL_batchmean_rows": 0.06489219213278474
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 9f seed 43: best val(chr6) KL 0.06255 @ep8 (run 24/100, cap_binding=False); test(chr9) KL 0.06489, Sp 0.9020; reload_delta=0.00e+00

