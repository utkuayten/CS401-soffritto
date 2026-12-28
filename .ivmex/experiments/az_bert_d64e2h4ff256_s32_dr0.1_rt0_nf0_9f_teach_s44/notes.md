# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44

- **created_at:** 2026-12-28T14:44:07+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=9)", "params_total": 201248, "params_trainable": 201248, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 44 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 9f`
- duration: 618.3971650600433 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 938 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.0, "used_gb": 7.98, "percent": 56.2}, "epoch_sec_median": 22.63701581954956, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10815 | 0.06749 | 16.64 | 91.96 | 240.3 | 792.1 |
| 2 | 0.06297 | 0.07128 | 15.87 | 87.67 | 240.6 | 829.3 |
| 3 | 0.05923 | 0.06759 | 15.75 | 87.02 | 240.6 | 833.5 |
| 4 | 0.05776 | 0.06682 | 15.85 | 87.55 | 240.6 | 837.8 |
| 5 | 0.05668 | 0.06484 | 15.8 | 87.27 | 240.6 | 841.5 |
| 6 | 0.05478 | 0.06187 | 15.91 | 87.9 | 240.6 | 845.8 |
| 7 | 0.05485 | 0.06154 | 15.81 | 87.34 | 240.6 | 849.9 |
| 8 | 0.05369 | 0.06425 | 15.92 | 87.97 | 240.6 | 853.8 |
| 9 | 0.05266 | 0.06319 | 19.64 | 108.5 | 240.6 | 859.3 |
| 10 | 0.05251 | 0.06216 | 24.03 | 132.7 | 240.6 | 863 |
| 11 | 0.05182 | 0.06177 | 23.02 | 127.2 | 240.6 | 867 |
| 12 | 0.05138 | 0.06279 | 23.11 | 127.7 | 240.6 | 870.8 |
| 13 | 0.05090 | 0.06128 | 22.99 | 127 | 240.6 | 874.6 |
| 14 | 0.05061 | 0.06147 | 23.11 | 127.7 | 240.6 | 878.7 |
| 15 | 0.05006 | 0.06235 | 22.89 | 126.5 | 240.6 | 882.3 |
| 16 | 0.04905 | 0.06232 | 23.05 | 127.4 | 240.6 | 886 |
| 17 | 0.04913 | 0.06253 | 23.15 | 127.9 | 240.6 | 890.2 |
| 18 | 0.04889 | 0.06213 | 23.23 | 128.3 | 240.6 | 893.8 |
| 19 | 0.04797 | 0.06170 | 22.94 | 126.7 | 240.6 | 897.7 |
| 20 | 0.04755 | 0.06255 | 22.93 | 126.7 | 240.6 | 901.4 |
| 21 | 0.04671 | 0.06257 | 22.94 | 126.7 | 240.6 | 905.3 |
| 22 | 0.04659 | 0.06200 | 21.55 | 119.1 | 240.6 | 909.4 |
| 23 | 0.04645 | 0.06455 | 21.69 | 119.9 | 240.6 | 913.5 |
| 24 | 0.04596 | 0.06622 | 21.65 | 119.6 | 240.6 | 917.3 |
| 25 | 0.04532 | 0.06377 | 20.82 | 115.1 | 240.6 | 921.1 |
| 26 | 0.04480 | 0.06313 | 22.64 | 125.1 | 240.6 | 925.3 |
| 27 | 0.04412 | 0.06641 | 22.89 | 126.5 | 240.6 | 929 |
| 28 | 0.04365 | 0.06249 | 21.06 | 116.3 | 240.6 | 933.6 |
| 29 | 0.04398 | 0.06722 | 22.96 | 126.9 | 240.6 | 937.5 |

## Metrics

```json
{
  "best_val_kl": 0.061281098483912534,
  "best_epoch": 13,
  "final": {
    "best_val_kl": 0.061281098483912534,
    "best_epoch": 13,
    "epochs_run": 29,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.061281013132539135,
      "MAE": 0.012800587335797383,
      "MSE": 0.00041000836095709273,
      "RMSE": 0.02024866318938346,
      "SpearmanR": 0.9232110242106724,
      "Wasserstein": 0.5583807484424724,
      "KSstat": 0.29516616314199395,
      "KL_batchmean_rows": 0.061281098483912534
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06321080759067417,
      "MAE": 0.012996281186108788,
      "MSE": 0.00041770493315997266,
      "RMSE": 0.02043783093089804,
      "SpearmanR": 0.90332276236074,
      "Wasserstein": 0.5779852092927592,
      "KSstat": 0.2884438305709024,
      "KL_batchmean_rows": 0.06321089417016748
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 9f seed 44: best val(chr6) KL 0.06128 @ep13 (run 29/100, cap_binding=False); test(chr9) KL 0.06321, Sp 0.9033; reload_delta=0.00e+00

