# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44

- **created_at:** 2026-12-28T14:33:46+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=10)", "params_total": 143824, "params_trainable": 143824, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 44 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 10f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 10f`
- duration: 333.259104013443 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 788 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.15, "used_gb": 6.82, "percent": 49.1}, "epoch_sec_median": 14.87824296951294, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11844 | 0.07732 | 15.47 | 85.48 | 200.1 | 719.6 |
| 2 | 0.06897 | 0.06714 | 14.82 | 81.87 | 200.2 | 739.8 |
| 3 | 0.06280 | 0.06899 | 14.88 | 82.2 | 200.2 | 742.6 |
| 4 | 0.06020 | 0.06480 | 14.8 | 81.78 | 200.2 | 744.9 |
| 5 | 0.05802 | 0.06149 | 14.96 | 82.64 | 200.2 | 747.7 |
| 6 | 0.05681 | 0.05940 | 14.79 | 81.69 | 200.2 | 749.8 |
| 7 | 0.05525 | 0.06281 | 14.91 | 82.35 | 200.2 | 752.6 |
| 8 | 0.05410 | 0.06550 | 14.92 | 82.46 | 200.2 | 755.5 |
| 9 | 0.05304 | 0.06418 | 15.03 | 83.02 | 200.2 | 757.8 |
| 10 | 0.05256 | 0.06415 | 14.89 | 82.27 | 200.2 | 759.9 |
| 11 | 0.05212 | 0.06331 | 14.82 | 81.86 | 200.2 | 762.3 |
| 12 | 0.05101 | 0.06136 | 14.89 | 82.28 | 200.2 | 764.5 |
| 13 | 0.05091 | 0.06458 | 14.89 | 82.29 | 200.2 | 766.7 |
| 14 | 0.05009 | 0.06157 | 14.8 | 81.78 | 200.2 | 769.2 |
| 15 | 0.04951 | 0.06439 | 14.89 | 82.27 | 200.2 | 771.4 |
| 16 | 0.04900 | 0.06268 | 14.97 | 82.69 | 200.2 | 773.6 |
| 17 | 0.04838 | 0.06111 | 13.65 | 75.41 | 200.2 | 775.7 |
| 18 | 0.04776 | 0.06622 | 13.78 | 76.15 | 200.2 | 778.4 |
| 19 | 0.04721 | 0.05961 | 14.62 | 80.78 | 200.2 | 781 |
| 20 | 0.04689 | 0.06479 | 14.72 | 81.31 | 200.2 | 783 |
| 21 | 0.04619 | 0.06392 | 14.17 | 78.28 | 200.2 | 785.1 |
| 22 | 0.04593 | 0.06484 | 11.84 | 65.39 | 200.2 | 787.8 |

## Metrics

```json
{
  "best_val_kl": 0.059399531038866304,
  "best_epoch": 6,
  "final": {
    "best_val_kl": 0.059399531038866304,
    "best_epoch": 6,
    "epochs_run": 22,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.059399444953321036,
      "MAE": 0.01268237081318308,
      "MSE": 0.0004009670248285861,
      "RMSE": 0.02002416102683421,
      "SpearmanR": 0.9245634117673788,
      "Wasserstein": 0.5482391199072518,
      "KSstat": 0.2965256797583082,
      "KL_batchmean_rows": 0.059399531038866304
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.060808629792427675,
      "MAE": 0.012599416131084593,
      "MSE": 0.00039220196118822424,
      "RMSE": 0.019804089506670692,
      "SpearmanR": 0.9038714079710506,
      "Wasserstein": 0.5609491299367972,
      "KSstat": 0.2906019797421731,
      "KL_batchmean_rows": 0.06080871611888457
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 10f seed 44: best val(chr6) KL 0.05940 @ep6 (run 22/100, cap_binding=False); test(chr9) KL 0.06081, Sp 0.9039; reload_delta=0.00e+00

