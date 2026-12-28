# Run az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42

- **created_at:** 2026-12-28T14:52:08+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16

## What was run

- model: `{"name": "GenomicBERTWindow[plain](enc_in=9)", "params_total": 143760, "params_trainable": 143760, "arch_hparams": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false, "seq_len": 32}, "cond_hparams": null, "teacher": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"]}`
- hyperparameters: `{"arch_config": {"d_model": 64, "n_heads": 4, "num_layers": 2, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}, "mode": "plain", "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": 256, "epochs": 100, "patience": 16, "min_delta": 1e-05, "tag": "d64_e2_h4_ff256_dr0.1_rt0_nf0", "n_features": 9, "hic_col": null, "seq_len": 32, "label_len": 16}`
- seed: 42
- code: commit e628af0bd1b9eb626de3b8709c74c64b4e67313b branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/train_bert_window.py' --arch_config '{"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": false, "norm_first": false}' --mode plain --n_features 9 --seq_len 32 --lr 0.001 --weight_decay 0.01 --batch_size 256 --epochs 100 --patience 16 --min_delta 1e-05 --seed 42 --run_id az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --objective 'Option 10A honest final: GenomicBERT windowed (plain, 9f) seed 42; arch/optim from val-chr6 HPO+confirm; budget 100 ep / patience 16' --tags opt10a genomicbert plain 9f`
- duration: 583.7359659671783 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 799 MB; peak mps_driver_allocated 200 MB", "system_memory": {"total_gb": 16.0, "available_gb": 7.46, "used_gb": 7.52, "percent": 53.4}, "epoch_sec_median": 18.5325608253479, "steps_per_epoch": 181}`

## Eval protocol

Windowed protocol (same windows as multiarch_hic): seq_len=32, pred_len=1; val chr6 = 3310 windows, test chr9 = 2172 windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history is never an input (plain).

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.11719 | 0.07909 | 19.39 | 107.1 | 200.1 | 711.9 |
| 2 | 0.07006 | 0.06788 | 18.65 | 103 | 200.2 | 731.4 |
| 3 | 0.06388 | 0.06723 | 18.85 | 104.1 | 200.2 | 733.8 |
| 4 | 0.06220 | 0.07039 | 16.3 | 90.07 | 200.2 | 737.6 |
| 5 | 0.05946 | 0.06408 | 18.44 | 101.9 | 200.2 | 740 |
| 6 | 0.05858 | 0.06316 | 16.29 | 89.99 | 200.2 | 742.2 |
| 7 | 0.05759 | 0.06531 | 18.71 | 103.4 | 200.2 | 744.5 |
| 8 | 0.05692 | 0.06667 | 18.44 | 101.9 | 200.2 | 746.6 |
| 9 | 0.05563 | 0.06631 | 18.6 | 102.7 | 200.2 | 749.1 |
| 10 | 0.05463 | 0.06374 | 18.79 | 103.8 | 200.2 | 751.6 |
| 11 | 0.05383 | 0.06414 | 18.53 | 102.4 | 200.2 | 753.8 |
| 12 | 0.05377 | 0.06077 | 18.83 | 104 | 200.2 | 756 |
| 13 | 0.05255 | 0.06197 | 19.02 | 105.1 | 200.2 | 758.2 |
| 14 | 0.05190 | 0.06046 | 17.85 | 98.62 | 200.2 | 760.5 |
| 15 | 0.05158 | 0.05891 | 18.3 | 101.1 | 200.2 | 762.7 |
| 16 | 0.05114 | 0.06332 | 17.63 | 97.41 | 200.2 | 765.7 |
| 17 | 0.05068 | 0.06166 | 18.17 | 100.4 | 200.2 | 767.9 |
| 18 | 0.04975 | 0.06526 | 18.34 | 101.3 | 200.2 | 770.1 |
| 19 | 0.04896 | 0.06573 | 18.15 | 100.3 | 200.2 | 772.4 |
| 20 | 0.04863 | 0.06517 | 17.74 | 98.01 | 200.2 | 774.5 |
| 21 | 0.04827 | 0.06252 | 17.78 | 98.26 | 200.2 | 776.7 |
| 22 | 0.04800 | 0.06326 | 19.43 | 107.3 | 200.2 | 779 |
| 23 | 0.04765 | 0.06529 | 19.18 | 106 | 200.2 | 781.2 |
| 24 | 0.04725 | 0.06687 | 19.25 | 106.3 | 200.2 | 783.2 |
| 25 | 0.04661 | 0.07054 | 19.53 | 107.9 | 200.2 | 785.5 |
| 26 | 0.04616 | 0.06689 | 19.4 | 107.2 | 200.2 | 787.7 |
| 27 | 0.04537 | 0.07023 | 19.11 | 105.6 | 200.2 | 790.2 |
| 28 | 0.04546 | 0.06898 | 19.31 | 106.7 | 200.2 | 792.5 |
| 29 | 0.04489 | 0.06516 | 16.74 | 92.48 | 200.2 | 794.5 |
| 30 | 0.04447 | 0.06385 | 14.49 | 80.08 | 200.2 | 796.9 |
| 31 | 0.04424 | 0.06965 | 15.76 | 87.1 | 200.2 | 799 |

## Metrics

```json
{
  "best_val_kl": 0.05890860773645499,
  "best_epoch": 15,
  "final": {
    "best_val_kl": 0.05890860773645499,
    "best_epoch": 15,
    "epochs_run": 31,
    "epochs_cap": 100,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.05890852347790313,
      "MAE": 0.012777779912323891,
      "MSE": 0.00039755665283097274,
      "RMSE": 0.019938822754389806,
      "SpearmanR": 0.9246397561353019,
      "Wasserstein": 0.5558252505185896,
      "KSstat": 0.29724320241691843,
      "KL_batchmean_rows": 0.05890860773645499
    },
    "val_reload_check_abs_delta": 0.0,
    "val_windows": 3310,
    "test": {
      "KL": 0.06245115293788322,
      "MAE": 0.012925377457336244,
      "MSE": 0.00041347505429161966,
      "RMSE": 0.020334086020562116,
      "SpearmanR": 0.9027390372064963,
      "Wasserstein": 0.581193420781103,
      "KSstat": 0.28942219152854515,
      "KL_batchmean_rows": 0.06245123857073143
    },
    "test_windows": 2172
  }
}
```

## Artifacts

```json
{
  "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42",
  "best_model": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42/best_model.pt",
  "metrics_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42/metrics.json",
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42/test_predictions.npz",
  "train_log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_bert_d64e2h4ff256_s32_dr0.1_rt0_nf0_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

GenomicBERT[d64_e2_h4_ff256_dr0.1_rt0_nf0][s32][plain] 9f seed 42: best val(chr6) KL 0.05891 @ep15 (run 31/100, cap_binding=False); test(chr9) KL 0.06245, Sp 0.9027; reload_delta=0.00e+00

