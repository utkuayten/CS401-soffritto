# Run multiarch_smoke_autoformer_9f_teacher_s42

- **created_at:** 2026-12-23T08:43:58+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_autoformer_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.69892 | 0.49979 | nan | 0.8 | 201.8 |
| 2 | 0.65286 | 0.48346 | nan | 0.3 | 73.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.48346027731895447,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.48346017811036013,
      "MAE": 0.048280230183414714,
      "MSE": 0.0032761830347598463,
      "RMSE": 0.05723795100071146,
      "SpearmanR": 0.327160267928287,
      "Wasserstein": 2.790955245821695,
      "KSstat": 0.431396484375,
      "KL_batchmean_rows": 0.48346027731895447
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5496361382130659,
      "MAE": 0.051441976578190524,
      "MSE": 0.0037635386314786995,
      "RMSE": 0.06134768643949582,
      "SpearmanR": 0.1967756889468933,
      "Wasserstein": 3.166962137339792,
      "KSstat": 0.435546875,
      "KL_batchmean_rows": 0.5496362447738647
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.6989181339740753,
      "val_kl": 0.499785453081131,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.807135820388794,
      "ms_per_step": 201.7839550971985,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.499785453081131,
      "best_epoch": 1,
      "mem_rss_mb": 738.0,
      "mem_peak_rss_mb": 738.0,
      "mem_mps_allocated_mb": 40.4,
      "mem_mps_driver_mb": 1253.0
    },
    {
      "epoch": 2,
      "train_kl": 0.6528614312410355,
      "val_kl": 0.48346027731895447,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.293626070022583,
      "ms_per_step": 73.40651750564575,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.48346027731895447,
      "best_epoch": 2,
      "mem_rss_mb": 762.5,
      "mem_peak_rss_mb": 762.5,
      "mem_mps_allocated_mb": 40.8,
      "mem_mps_driver_mb": 1271.1
    }
  ],
  "duration_seconds": 2.5435609817504883,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 762 MB; peak mps_driver_allocated 1271 MB"
  },
  "model": {
    "name": "autoformer[teacher_history](enc_in=9)",
    "params_total": 807792,
    "params_trainable": 469344,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_layers": 1,
      "d_ff": 1024,
      "moving_avg": 25,
      "factor": 5,
      "dropout": 0.2474417505,
      "embed_type": 1,
      "embed": "timeF",
      "freq": "w",
      "activation": "gelu"
    },
    "cond_hparams": null,
    "teacher": {
      "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
      "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
      "hidden_dim": 64,
      "num_layers": 4,
      "input_dim": 9,
      "num_classes": 16,
      "n_params": 338448,
      "hp_json_values": {
        "hidden_size": 64,
        "num_layers": 4
      },
      "inferred_from_state_dict": {
        "hidden": 64,
        "layers": 4,
        "input_dim": 9,
        "num_classes": 16
      },
      "cell": "H1",
      "frozen": true,
      "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
    }
  },
  "teacher": {
    "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
    "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
    "hidden_dim": 64,
    "num_layers": 4,
    "input_dim": 9,
    "num_classes": 16,
    "n_params": 338448,
    "hp_json_values": {
      "hidden_size": 64,
      "num_layers": 4
    },
    "inferred_from_state_dict": {
      "hidden": 64,
      "layers": 4,
      "input_dim": 9,
      "num_classes": 16
    },
    "cell": "H1",
    "frozen": true,
    "ckpt_sha256": "8cb05dd731dbf15f0929e5fb4a51c5d858c8264d6b7844b2d586706417c8db3e"
  },
  "run_id": "multiarch_smoke_autoformer_9f_teacher_s42",
  "arch": "autoformer",
  "mode": "teacher_history",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "num_windows": {
    "train": 46584,
    "val": 3310,
    "test": 2172
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.48346 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.54964, Sp 0.1968. reload_delta=0.00e+00

