# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43

- **created_at:** 2026-12-28T14:42:21+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=9)", "params_total": 201248, "params_trainable": 201248, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 43 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 9f`
- duration: 526.2652940750122 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 934 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.79, "used_gb": 8.19, "percent": 57.6}, "epoch_sec_median": 23.030733108520508, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10736 | 0.06986 | 14.72 | 81.35 | 240.3 | 805.2 |
| 2 | 0.06246 | 0.06794 | 15.86 | 87.6 | 240.6 | 842.8 |
| 3 | 0.05897 | 0.06359 | 15.81 | 87.36 | 240.6 | 846.5 |
| 4 | 0.05678 | 0.06216 | 16.07 | 88.76 | 240.6 | 850.8 |
| 5 | 0.05614 | 0.06347 | 15.81 | 87.37 | 240.6 | 854.7 |
| 6 | 0.05513 | 0.06105 | 15.87 | 87.66 | 240.6 | 858.6 |
| 7 | 0.05387 | 0.06197 | 15.89 | 87.79 | 240.6 | 862.6 |
| 8 | 0.05356 | 0.06077 | 15.94 | 88.08 | 240.6 | 866.6 |
| 9 | 0.05236 | 0.06035 | 15.97 | 88.24 | 240.6 | 870.4 |
| 10 | 0.05216 | 0.06417 | 20.13 | 111.2 | 240.6 | 875 |
| 11 | 0.05164 | 0.06114 | 24.1 | 133.1 | 240.6 | 879.2 |
| 12 | 0.05108 | 0.06203 | 23.42 | 129.4 | 240.6 | 883.1 |
| 13 | 0.05105 | 0.06247 | 23.61 | 130.5 | 240.6 | 887 |
| 14 | 0.05010 | 0.06155 | 23.39 | 129.2 | 240.6 | 890.9 |
| 15 | 0.04927 | 0.06119 | 23.29 | 128.7 | 240.6 | 894.6 |
| 16 | 0.04906 | 0.06262 | 23.44 | 129.5 | 240.6 | 898.8 |
| 17 | 0.04838 | 0.06277 | 23.33 | 128.9 | 240.6 | 902.5 |
| 18 | 0.04820 | 0.06103 | 23.18 | 128.1 | 240.6 | 906.4 |
| 19 | 0.04728 | 0.06104 | 23.11 | 127.7 | 240.6 | 910.2 |
| 20 | 0.04723 | 0.06240 | 23.61 | 130.4 | 240.6 | 914 |
| 21 | 0.04625 | 0.06076 | 23.33 | 128.9 | 240.6 | 917.8 |
| 22 | 0.04577 | 0.06226 | 23.44 | 129.5 | 240.6 | 921.8 |
| 23 | 0.04533 | 0.06262 | 20.74 | 114.6 | 240.6 | 925.9 |
| 24 | 0.04497 | 0.06247 | 23.03 | 127.2 | 240.6 | 929.9 |
| 25 | 0.04407 | 0.06094 | 22.23 | 122.8 | 240.6 | 933.6 |

## Metrics

```json
{
  "best_val_kl": 0.06034897576646142,
  "best_epoch": 9,
  "final": {
    "best_val_kl": 0.06034897576646142,
    "best_epoch": 9,
    "epochs_run": 25,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.06034889000287934,
      "MAE": 0.012938759758170191,
      "MSE": 0.000409727834197786,
      "RMSE": 0.020241734960170437,
      "SpearmanR": 0.922392435218193,
      "Wasserstein": 0.5602845763509301,
      "KSstat": 0.29801737160120845,
      "KL_batchmean_rows": 0.06034897576646142
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06382701569006542,
      "MAE": 0.013067374637074428,
      "MSE": 0.0004234325667561901,
      "RMSE": 0.02057747717180583,
      "SpearmanR": 0.9006489457979353,
      "Wasserstein": 0.5794681433814793,
      "KSstat": 0.29063075506445674,
      "KL_batchmean_rows": 0.06382710169692066
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 9f seed 43: best val(chr6) KL 0.06035 @ep9 (run 25/100, cap_binding=False); test(chr9) KL 0.06383, Sp 0.9006; reload_delta=0.00e+00

