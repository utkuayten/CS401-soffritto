# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43

- **created_at:** 2026-12-28T14:33:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=10)", "params_total": 143824, "params_trainable": 143824, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 43 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 10f`
- duration: 370.9357671737671 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 803 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.66, "used_gb": 7.31, "percent": 52.1}, "epoch_sec_median": 15.013854026794434, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11627 | 0.07382 | 17.25 | 95.31 | 200.1 | 732 |
| 2 | 0.06693 | 0.06746 | 14.73 | 81.39 | 200.2 | 752 |
| 3 | 0.06272 | 0.06589 | 13.95 | 77.06 | 200.2 | 754.8 |
| 4 | 0.05959 | 0.06319 | 13.47 | 74.45 | 200.2 | 757.9 |
| 5 | 0.05761 | 0.06417 | 14.92 | 82.42 | 200.2 | 760 |
| 6 | 0.05625 | 0.06217 | 14.88 | 82.19 | 200.2 | 762.3 |
| 7 | 0.05508 | 0.06417 | 15.12 | 83.56 | 200.2 | 764.5 |
| 8 | 0.05392 | 0.06157 | 14.92 | 82.44 | 200.2 | 766.7 |
| 9 | 0.05309 | 0.06320 | 15.01 | 82.95 | 200.2 | 768.9 |
| 10 | 0.05198 | 0.06594 | 15.11 | 83.46 | 200.2 | 771.5 |
| 11 | 0.05114 | 0.06436 | 15.25 | 84.27 | 200.2 | 773.5 |
| 12 | 0.05107 | 0.06341 | 15.14 | 83.66 | 200.2 | 775.7 |
| 13 | 0.05023 | 0.06162 | 15.09 | 83.38 | 200.2 | 777.9 |
| 14 | 0.04971 | 0.06425 | 15.04 | 83.09 | 200.2 | 780.2 |
| 15 | 0.04892 | 0.06357 | 15.14 | 83.64 | 200.2 | 782.4 |
| 16 | 0.04853 | 0.06553 | 14.94 | 82.52 | 200.2 | 784.5 |
| 17 | 0.04785 | 0.06498 | 15.07 | 83.27 | 200.2 | 786.8 |
| 18 | 0.04710 | 0.06437 | 15.18 | 83.89 | 200.2 | 788.9 |
| 19 | 0.04708 | 0.06416 | 15.1 | 83.45 | 200.2 | 791.1 |
| 20 | 0.04636 | 0.06439 | 14.79 | 81.71 | 200.2 | 793.9 |
| 21 | 0.04548 | 0.06475 | 13.24 | 73.18 | 200.2 | 796.3 |
| 22 | 0.04564 | 0.06537 | 14.87 | 82.13 | 200.2 | 798.4 |
| 23 | 0.04443 | 0.06360 | 14.98 | 82.76 | 200.2 | 800.5 |
| 24 | 0.04431 | 0.06580 | 14.68 | 81.11 | 200.2 | 802.8 |

## Metrics

```json
{
  "best_val_kl": 0.06157428735692696,
  "best_epoch": 8,
  "final": {
    "best_val_kl": 0.06157428735692696,
    "best_epoch": 8,
    "epochs_run": 24,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06157420246824741,
      "MAE": 0.012800769527897125,
      "MSE": 0.00041284234155670947,
      "RMSE": 0.020318522130231557,
      "SpearmanR": 0.922361167625661,
      "Wasserstein": 0.5577118918672159,
      "KSstat": 0.2944108761329305,
      "KL_batchmean_rows": 0.06157428735692696
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06161846960173786,
      "MAE": 0.012774553614957145,
      "MSE": 0.00040289195002245925,
      "RMSE": 0.020072168543096167,
      "SpearmanR": 0.9028267260723047,
      "Wasserstein": 0.5721410317795422,
      "KSstat": 0.28988259668508287,
      "KL_batchmean_rows": 0.06161855531660891
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 10f seed 43: best val(chr6) KL 0.06157 @ep8 (run 24/100, cap_binding=False); test(chr9) KL 0.06162, Sp 0.9028; reload_delta=0.00e+00

