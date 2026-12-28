# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44

- **created_at:** 2026-12-28T14:28:10+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=10)", "params_total": 201312, "params_trainable": 201312, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 44
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 44 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 44; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 10f`
- duration: 758.6207489967346 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 975 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.71, "used_gb": 7.26, "percent": 51.8}, "epoch_sec_median": 22.527332067489624, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10719 | 0.06897 | 27.43 | 151.6 | 240.3 | 812.6 |
| 2 | 0.06180 | 0.06740 | 23.19 | 128.1 | 240.6 | 853.6 |
| 3 | 0.05777 | 0.06550 | 22.43 | 123.9 | 240.6 | 857.7 |
| 4 | 0.05601 | 0.06218 | 22.82 | 126.1 | 240.6 | 861.6 |
| 5 | 0.05481 | 0.06060 | 23.08 | 127.5 | 240.6 | 866 |
| 6 | 0.05368 | 0.05874 | 23.08 | 127.5 | 240.6 | 869.9 |
| 7 | 0.05321 | 0.05897 | 22.79 | 125.9 | 240.6 | 874.1 |
| 8 | 0.05207 | 0.06369 | 22.82 | 126.1 | 240.6 | 878 |
| 9 | 0.05120 | 0.06011 | 22.81 | 126 | 240.6 | 881.9 |
| 10 | 0.05079 | 0.05915 | 22.98 | 127 | 240.6 | 885.8 |
| 11 | 0.05017 | 0.05814 | 22.97 | 126.9 | 240.6 | 889.6 |
| 12 | 0.04942 | 0.05908 | 23.32 | 128.9 | 240.6 | 893.4 |
| 13 | 0.04907 | 0.05861 | 22.93 | 126.7 | 240.6 | 897.1 |
| 14 | 0.04851 | 0.05856 | 23.05 | 127.3 | 240.6 | 901.1 |
| 15 | 0.04779 | 0.05922 | 22.91 | 126.6 | 240.6 | 905 |
| 16 | 0.04701 | 0.05760 | 22.81 | 126 | 240.6 | 908.8 |
| 17 | 0.04638 | 0.05652 | 22.88 | 126.4 | 240.6 | 912.7 |
| 18 | 0.04611 | 0.05879 | 22.49 | 124.3 | 240.6 | 916.5 |
| 19 | 0.04547 | 0.05682 | 22.53 | 124.5 | 240.6 | 920.4 |
| 20 | 0.04489 | 0.06061 | 22.37 | 123.6 | 240.6 | 924.3 |
| 21 | 0.04447 | 0.05912 | 21.21 | 117.2 | 240.6 | 928.5 |
| 22 | 0.04380 | 0.05825 | 21.33 | 117.9 | 240.6 | 932.2 |
| 23 | 0.04327 | 0.05920 | 21.48 | 118.7 | 240.6 | 936.1 |
| 24 | 0.04321 | 0.05894 | 20.67 | 114.2 | 240.6 | 939.9 |
| 25 | 0.04278 | 0.06125 | 20.44 | 112.9 | 240.6 | 943.8 |
| 26 | 0.04182 | 0.05804 | 21.6 | 119.3 | 240.6 | 947.7 |
| 27 | 0.04136 | 0.05989 | 22.33 | 123.4 | 240.6 | 951.6 |
| 28 | 0.04080 | 0.05997 | 21.68 | 119.8 | 240.6 | 955.3 |
| 29 | 0.04088 | 0.06059 | 21.71 | 120 | 240.6 | 959.5 |
| 30 | 0.03957 | 0.06251 | 21.76 | 120.2 | 240.6 | 963.2 |
| 31 | 0.03966 | 0.05985 | 19.28 | 106.5 | 240.6 | 967.2 |
| 32 | 0.03918 | 0.06142 | 20.89 | 115.4 | 240.6 | 971 |
| 33 | 0.03856 | 0.06274 | 19.22 | 106.2 | 240.6 | 975 |

## Metrics

```json
{
  "best_val_kl": 0.05651951498855637,
  "best_epoch": 17,
  "final": {
    "best_val_kl": 0.05651951498855637,
    "best_epoch": 17,
    "epochs_run": 33,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05651942952135443,
      "MAE": 0.012364713984481595,
      "MSE": 0.00038080253102188105,
      "RMSE": 0.019514162319246017,
      "SpearmanR": 0.9252568626093509,
      "Wasserstein": 0.5363631897745159,
      "KSstat": 0.29297583081571,
      "KL_batchmean_rows": 0.05651951498855637
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.061141114325634176,
      "MAE": 0.012541639135806285,
      "MSE": 0.00039818061245654743,
      "RMSE": 0.019954463472029196,
      "SpearmanR": 0.9064250806300146,
      "Wasserstein": 0.5564951414537124,
      "KSstat": 0.28686118784530384,
      "KL_batchmean_rows": 0.06114119982851144
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 10f seed 44: best val(chr6) KL 0.05652 @ep17 (run 33/100, cap_binding=False); test(chr9) KL 0.06114, Sp 0.9064; reload_delta=0.00e+00

