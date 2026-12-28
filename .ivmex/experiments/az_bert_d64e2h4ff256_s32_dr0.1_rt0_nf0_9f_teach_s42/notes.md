# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42

- **created_at:** 2026-12-28T14:43:32+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=9)", "params_total": 201248, "params_trainable": 201248, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 42 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 9f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 9f`
- duration: 657.866644859314 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 937 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.88, "used_gb": 8.1, "percent": 57.0}, "epoch_sec_median": 22.205578088760376, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10576 | 0.07248 | 20.4 | 112.7 | 240.3 | 782.4 |
| 2 | 0.06239 | 0.06482 | 19.59 | 108.2 | 240.6 | 820.2 |
| 3 | 0.05853 | 0.06530 | 17.85 | 98.62 | 240.6 | 825.4 |
| 4 | 0.05695 | 0.06336 | 14.16 | 78.24 | 240.6 | 829.5 |
| 5 | 0.05505 | 0.05952 | 15.26 | 84.31 | 240.6 | 834.4 |
| 6 | 0.05403 | 0.06372 | 15.88 | 87.73 | 240.6 | 838.2 |
| 7 | 0.05353 | 0.06459 | 15.82 | 87.4 | 240.6 | 842.2 |
| 8 | 0.05326 | 0.06315 | 15.87 | 87.66 | 240.6 | 845.9 |
| 9 | 0.05224 | 0.06163 | 15.77 | 87.13 | 240.6 | 850.3 |
| 10 | 0.05173 | 0.06075 | 16 | 88.4 | 240.6 | 854.5 |
| 11 | 0.05092 | 0.06126 | 15.85 | 87.59 | 240.6 | 858.4 |
| 12 | 0.05084 | 0.06174 | 15.93 | 88.04 | 240.6 | 862.3 |
| 13 | 0.05014 | 0.06245 | 17.99 | 99.39 | 240.6 | 866.8 |
| 14 | 0.04949 | 0.06470 | 25.12 | 138.8 | 240.6 | 871.6 |
| 15 | 0.04920 | 0.05877 | 24.06 | 132.9 | 240.6 | 875.5 |
| 16 | 0.04884 | 0.06216 | 24.01 | 132.7 | 240.6 | 879.3 |
| 17 | 0.04859 | 0.06078 | 23.67 | 130.8 | 240.6 | 883.1 |
| 18 | 0.04758 | 0.06506 | 23.88 | 131.9 | 240.6 | 887 |
| 19 | 0.04699 | 0.06557 | 23.54 | 130 | 240.6 | 891.1 |
| 20 | 0.04688 | 0.06357 | 23.73 | 131.1 | 240.6 | 894.7 |
| 21 | 0.04592 | 0.06386 | 23.98 | 132.5 | 240.6 | 898.8 |
| 22 | 0.04584 | 0.06353 | 23.73 | 131.1 | 240.6 | 902.5 |
| 23 | 0.04530 | 0.06270 | 23.53 | 130 | 240.6 | 906.3 |
| 24 | 0.04481 | 0.06395 | 23.58 | 130.3 | 240.6 | 910.2 |
| 25 | 0.04406 | 0.06237 | 23.65 | 130.7 | 240.6 | 913.9 |
| 26 | 0.04399 | 0.06360 | 20.91 | 115.5 | 240.6 | 917.7 |
| 27 | 0.04343 | 0.06281 | 23.4 | 129.3 | 240.6 | 921.6 |
| 28 | 0.04328 | 0.06732 | 22.21 | 122.7 | 240.6 | 925.6 |
| 29 | 0.04259 | 0.06585 | 21.65 | 119.6 | 240.6 | 929.5 |
| 30 | 0.04180 | 0.06382 | 23.5 | 129.8 | 240.6 | 933.3 |
| 31 | 0.04152 | 0.06821 | 23.5 | 129.8 | 240.6 | 936.9 |

## Metrics

```json
{
  "best_val_kl": 0.05877104842770856,
  "best_epoch": 15,
  "final": {
    "best_val_kl": 0.05877104842770856,
    "best_epoch": 15,
    "epochs_run": 31,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05877096263004847,
      "MAE": 0.012729831152884391,
      "MSE": 0.00039337387415439945,
      "RMSE": 0.019833655088117255,
      "SpearmanR": 0.9245808933337182,
      "Wasserstein": 0.5530335261357999,
      "KSstat": 0.29858383685800605,
      "KL_batchmean_rows": 0.05877104842770856
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06256885074888442,
      "MAE": 0.012814899976991008,
      "MSE": 0.00041471602580796187,
      "RMSE": 0.020364577722308947,
      "SpearmanR": 0.9032374450621017,
      "Wasserstein": 0.5788356238369357,
      "KSstat": 0.2895948434622468,
      "KL_batchmean_rows": 0.06256893611964161
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_teach_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 9f seed 42: best val(chr6) KL 0.05877 @ep15 (run 31/100, cap_binding=False); test(chr9) KL 0.06257, Sp 0.9032; reload_delta=0.00e+00

