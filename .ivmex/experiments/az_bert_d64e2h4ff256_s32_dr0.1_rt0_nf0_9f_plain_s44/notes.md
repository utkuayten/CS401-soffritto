# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44

- **created_at:** 2026-12-28T14:53:58+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=9)", "params_total": 143760, "params_trainable": 143760, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 44 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 9f`
- duration: 587.2597126960754 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 819 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 8.06, "used_gb": 6.91, "percent": 49.6}, "epoch_sec_median": 17.758439779281616, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11129 | 0.07546 | 18.67 | 103.1 | 200.1 | 723.7 |
| 2 | 0.06883 | 0.06932 | 18.14 | 100.2 | 200.2 | 743.4 |
| 3 | 0.06321 | 0.06913 | 18.39 | 101.6 | 200.2 | 745.7 |
| 4 | 0.06109 | 0.06520 | 18.22 | 100.6 | 200.2 | 748.7 |
| 5 | 0.05867 | 0.06460 | 18.51 | 102.3 | 200.2 | 751.3 |
| 6 | 0.05745 | 0.06253 | 18.16 | 100.3 | 200.2 | 753.5 |
| 7 | 0.05650 | 0.06375 | 18.29 | 101 | 200.2 | 756.5 |
| 8 | 0.05537 | 0.06794 | 17.14 | 94.68 | 200.2 | 758.8 |
| 9 | 0.05465 | 0.06675 | 18 | 99.43 | 200.2 | 760.9 |
| 10 | 0.05407 | 0.06427 | 17.16 | 94.82 | 200.2 | 763.1 |
| 11 | 0.05316 | 0.06606 | 17.73 | 97.98 | 200.2 | 765.3 |
| 12 | 0.05265 | 0.06596 | 17.65 | 97.52 | 200.2 | 767.6 |
| 13 | 0.05230 | 0.06652 | 17.83 | 98.49 | 200.2 | 769.8 |
| 14 | 0.05161 | 0.06341 | 17.76 | 98.11 | 200.2 | 772.8 |
| 15 | 0.05115 | 0.06426 | 16.62 | 91.81 | 200.2 | 775 |
| 16 | 0.05032 | 0.06485 | 18.48 | 102.1 | 200.2 | 777.3 |
| 17 | 0.04993 | 0.06394 | 18.69 | 103.3 | 200.2 | 779.4 |
| 18 | 0.04924 | 0.06578 | 18.89 | 104.3 | 200.2 | 781.6 |
| 19 | 0.04895 | 0.06155 | 18.77 | 103.7 | 200.2 | 783.9 |
| 20 | 0.04827 | 0.06464 | 18.7 | 103.3 | 200.2 | 786 |
| 21 | 0.04796 | 0.06184 | 18.8 | 103.9 | 200.2 | 788.2 |
| 22 | 0.04797 | 0.06651 | 18.72 | 103.4 | 200.2 | 790.4 |
| 23 | 0.04712 | 0.06916 | 18.68 | 103.2 | 200.2 | 792.7 |
| 24 | 0.04672 | 0.06527 | 15.77 | 87.13 | 200.2 | 794.8 |
| 25 | 0.04655 | 0.06324 | 14.16 | 78.21 | 200.2 | 797.1 |
| 26 | 0.04602 | 0.06543 | 15.44 | 85.33 | 200.2 | 799.1 |
| 27 | 0.04518 | 0.06701 | 11.94 | 65.96 | 200.2 | 801.4 |
| 28 | 0.04467 | 0.06400 | 11.86 | 65.53 | 200.2 | 803.6 |
| 29 | 0.04483 | 0.06614 | 11.9 | 65.75 | 200.2 | 805.7 |
| 30 | 0.04411 | 0.06413 | 11.98 | 66.18 | 200.2 | 808.1 |
| 31 | 0.04388 | 0.06468 | 10.55 | 58.29 | 200.2 | 810.3 |
| 32 | 0.04341 | 0.06464 | 11.93 | 65.9 | 200.2 | 812.5 |
| 33 | 0.04283 | 0.06457 | 12.07 | 66.68 | 200.2 | 814.8 |
| 34 | 0.04256 | 0.06494 | 11.99 | 66.25 | 200.2 | 816.9 |
| 35 | 0.04219 | 0.06919 | 11.94 | 65.95 | 200.2 | 818.9 |

## Metrics

```json
{
  "best_val_kl": 0.06154791494870834,
  "best_epoch": 19,
  "final": {
    "best_val_kl": 0.06154791494870834,
    "best_epoch": 19,
    "epochs_run": 35,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06154782797281097,
      "MAE": 0.012665749948286632,
      "MSE": 0.0004077045110678826,
      "RMSE": 0.020191694110893287,
      "SpearmanR": 0.9233415598916319,
      "Wasserstein": 0.5552155897355052,
      "KSstat": 0.29410876132930514,
      "KL_batchmean_rows": 0.06154791494870834
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.0646029513750386,
      "MAE": 0.012871025105642827,
      "MSE": 0.0004203347425625393,
      "RMSE": 0.02050206678758362,
      "SpearmanR": 0.9024961604018287,
      "Wasserstein": 0.5772341545809636,
      "KSstat": 0.28712016574585636,
      "KL_batchmean_rows": 0.06460303671891299
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 9f seed 44: best val(chr6) KL 0.06155 @ep19 (run 35/100, cap_binding=False); test(chr9) KL 0.06460, Sp 0.9025; reload_delta=0.00e+00

