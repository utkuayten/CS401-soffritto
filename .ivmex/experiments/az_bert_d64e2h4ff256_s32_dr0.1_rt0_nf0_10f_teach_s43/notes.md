# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43

- **created_at:** 2026-12-28T14:24:54+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[teacher_history](enc_in=10)", "params_total": 201312, "params_trainable": 201312, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": {"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": 64}, "teacher": {"cell": "H1", "frozen": true, "history": "precomputed offline (ms_data)"}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 10, "hic_col": "HiC", "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage", "HiC"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "teacher_history", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 10, "hic_col": "HiC", "seq_len": 32, "label_len": 16}`
- seed: 43
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode teacher_history --n_features 10 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 43 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (teacher_history, 10f) seed 43; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert teacher_history 10f`
- duration: 562.3441061973572 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 925 MB; peak mps_driver_allocated 241 MB", "system_memory": {"total_gb": 16.0, "available_gb": 6.89, "used_gb": 8.08, "percent": 56.9}, "epoch_sec_median": 22.746145009994507, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (teacher_history).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.10792 | 0.07003 | 26.97 | 149 | 240.3 | 793.1 |
| 2 | 0.06263 | 0.06164 | 22.76 | 125.8 | 240.6 | 838.9 |
| 3 | 0.05804 | 0.06272 | 22.42 | 123.9 | 240.6 | 843.1 |
| 4 | 0.05547 | 0.05969 | 22.65 | 125.1 | 240.6 | 847.4 |
| 5 | 0.05476 | 0.06001 | 23.06 | 127.4 | 240.6 | 851.2 |
| 6 | 0.05364 | 0.05999 | 22.71 | 125.5 | 240.6 | 855 |
| 7 | 0.05234 | 0.06186 | 22.81 | 126 | 240.6 | 859.2 |
| 8 | 0.05167 | 0.05842 | 22.82 | 126.1 | 240.6 | 863.4 |
| 9 | 0.05060 | 0.05968 | 22.99 | 127 | 240.6 | 867.1 |
| 10 | 0.05021 | 0.06319 | 22.91 | 126.6 | 240.6 | 871 |
| 11 | 0.04973 | 0.05965 | 22.83 | 126.2 | 240.6 | 874.8 |
| 12 | 0.04923 | 0.05947 | 22.8 | 126 | 240.6 | 878.7 |
| 13 | 0.04868 | 0.06044 | 22.94 | 126.7 | 240.6 | 882.6 |
| 14 | 0.04827 | 0.05975 | 22.69 | 125.4 | 240.6 | 886.3 |
| 15 | 0.04738 | 0.06008 | 22.7 | 125.4 | 240.6 | 890.2 |
| 16 | 0.04672 | 0.06292 | 22.75 | 125.7 | 240.6 | 894.2 |
| 17 | 0.04659 | 0.06008 | 22.84 | 126.2 | 240.6 | 897.9 |
| 18 | 0.04632 | 0.05996 | 22.43 | 123.9 | 240.6 | 901.8 |
| 19 | 0.04554 | 0.06175 | 22.27 | 123 | 240.6 | 905.7 |
| 20 | 0.04538 | 0.05884 | 22.5 | 124.3 | 240.6 | 909.6 |
| 21 | 0.04458 | 0.05950 | 20.94 | 115.7 | 240.6 | 913.6 |
| 22 | 0.04431 | 0.05862 | 21.37 | 118.1 | 240.6 | 917.3 |
| 23 | 0.04372 | 0.05906 | 21.31 | 117.8 | 240.6 | 921.1 |
| 24 | 0.04354 | 0.05973 | 21.22 | 117.2 | 240.6 | 925.1 |

## Metrics

```json
{
  "best_val_kl": 0.05842404178262117,
  "best_epoch": 8,
  "final": {
    "best_val_kl": 0.05842404178262117,
    "best_epoch": 8,
    "epochs_run": 24,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.0584239563676882,
      "MAE": 0.012498197427638118,
      "MSE": 0.00038916236450019915,
      "RMSE": 0.0197271985973731,
      "SpearmanR": 0.924666778722252,
      "Wasserstein": 0.545889984820605,
      "KSstat": 0.29495845921450153,
      "KL_batchmean_rows": 0.05842404178262117
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06225735565514451,
      "MAE": 0.012808872388394638,
      "MSE": 0.00041147216578861273,
      "RMSE": 0.020284776700486815,
      "SpearmanR": 0.9022363334599739,
      "Wasserstein": 0.5759404021770003,
      "KSstat": 0.2890768876611418,
      "KL_batchmean_rows": 0.062257440050662555
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_10f_teach_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][teacher_history] 10f seed 43: best val(chr6) KL 0.05842 @ep8 (run 24/100, cap_binding=False); test(chr9) KL 0.06226, Sp 0.9022; reload_delta=0.00e+00

