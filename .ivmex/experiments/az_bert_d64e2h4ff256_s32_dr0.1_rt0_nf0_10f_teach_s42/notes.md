# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42

- **created_at:** 2026-12-28T14:27:18+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=10)", "params_total": 201312, "params_trainable": 201312, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 42 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 10f`
- duration: 706.504380941391 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 952 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.07, "used_gb": 7.9, "percent": 55.8}, "epoch_sec_median": 22.4692542552948, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10605 | 0.06503 | 22.55 | 124.6 | 240.3 | 802.2 |
| 2 | 0.06189 | 0.06319 | 22.49 | 124.3 | 240.6 | 838 |
| 3 | 0.05750 | 0.06133 | 22.43 | 123.9 | 240.6 | 842.4 |
| 4 | 0.05642 | 0.06136 | 22.97 | 126.9 | 240.6 | 846.4 |
| 5 | 0.05411 | 0.05911 | 22.94 | 126.8 | 240.6 | 850.4 |
| 6 | 0.05343 | 0.06038 | 22.66 | 125.2 | 240.6 | 854.6 |
| 7 | 0.05262 | 0.06035 | 22.76 | 125.7 | 240.6 | 858.3 |
| 8 | 0.05224 | 0.06179 | 22.87 | 126.4 | 240.6 | 862.1 |
| 9 | 0.05091 | 0.05859 | 22.6 | 124.9 | 240.6 | 866.2 |
| 10 | 0.05014 | 0.05984 | 22.47 | 124.1 | 240.6 | 870.1 |
| 11 | 0.04958 | 0.05871 | 22.67 | 125.2 | 240.6 | 873.8 |
| 12 | 0.04933 | 0.05839 | 22.72 | 125.5 | 240.6 | 878 |
| 13 | 0.04838 | 0.05849 | 22.88 | 126.4 | 240.6 | 881.9 |
| 14 | 0.04775 | 0.06133 | 22.61 | 124.9 | 240.6 | 886 |
| 15 | 0.04751 | 0.05648 | 22.57 | 124.7 | 240.6 | 889.8 |
| 16 | 0.04674 | 0.05855 | 22.56 | 124.6 | 240.6 | 893.8 |
| 17 | 0.04652 | 0.05842 | 22.8 | 126 | 240.6 | 897.4 |
| 18 | 0.04570 | 0.06266 | 22.39 | 123.7 | 240.6 | 901.4 |
| 19 | 0.04485 | 0.06180 | 22.42 | 123.9 | 240.6 | 905.3 |
| 20 | 0.04505 | 0.06349 | 22.26 | 123 | 240.6 | 909.2 |
| 21 | 0.04396 | 0.05938 | 21.3 | 117.7 | 240.6 | 913 |
| 22 | 0.04389 | 0.06025 | 20.97 | 115.8 | 240.6 | 916.9 |
| 23 | 0.04291 | 0.06029 | 20.88 | 115.4 | 240.6 | 920.8 |
| 24 | 0.04265 | 0.06194 | 21.18 | 117 | 240.6 | 924.8 |
| 25 | 0.04197 | 0.06037 | 19.43 | 107.4 | 240.6 | 928.8 |
| 26 | 0.04156 | 0.06139 | 21.24 | 117.3 | 240.6 | 932.5 |
| 27 | 0.04093 | 0.06186 | 21.41 | 118.3 | 240.6 | 936.3 |
| 28 | 0.04082 | 0.06124 | 21.46 | 118.5 | 240.6 | 940.4 |
| 29 | 0.04023 | 0.06214 | 21.52 | 118.9 | 240.6 | 944.1 |
| 30 | 0.03961 | 0.06164 | 21.36 | 118 | 240.6 | 947.8 |
| 31 | 0.03931 | 0.06398 | 21.23 | 117.3 | 240.6 | 952 |

## Metrics

```json
{
  "best_val_kl": 0.056478706083268916,
  "best_epoch": 15,
  "final": {
    "best_val_kl": 0.056478706083268916,
    "best_epoch": 15,
    "epochs_run": 31,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0564786195623839,
      "MAE": 0.012398636503427006,
      "MSE": 0.00037892272263403883,
      "RMSE": 0.019465937496921097,
      "SpearmanR": 0.9263226638173689,
      "Wasserstein": 0.5358851335951769,
      "KSstat": 0.295392749244713,
      "KL_batchmean_rows": 0.056478706083268916
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06053629828531619,
      "MAE": 0.012543572539601621,
      "MSE": 0.0003987304624719895,
      "RMSE": 0.019968236338545012,
      "SpearmanR": 0.9070061323336771,
      "Wasserstein": 0.5613928817830455,
      "KSstat": 0.2885301565377532,
      "KL_batchmean_rows": 0.060536382826213236
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 10f seed 42: best val(chr6) KL 0.05648 @ep15 (run 31/100, cap_binding=False); test(chr9) KL 0.06054, Sp 0.9070; reload_delta=0.00e+00

