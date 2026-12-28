# Run multiarch_smoke_autoformer_10f_teacher_s42

- **created_at:** 2026-12-23T08:44:07+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (teacher_history, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `teacher_history`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode teacher_history --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_autoformer_10f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.69293 | 0.51863 | nan | 0.8 | 197.4 |
| 2 | 0.65966 | 0.49832 | nan | 0.3 | 72.9 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.49832238256931305,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.4983223032797843,
      "MAE": 0.04915370309764004,
      "MSE": 0.0033813368219989858,
      "RMSE": 0.058149263297130306,
      "SpearmanR": 0.29580305424512976,
      "Wasserstein": 2.8480473966729134,
      "KSstat": 0.4375,
      "KL_batchmean_rows": 0.49832238256931305
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5456248875186023,
      "MAE": 0.051365473187634465,
      "MSE": 0.0037728280261533514,
      "RMSE": 0.06142335082160002,
      "SpearmanR": 0.2015919308234569,
      "Wasserstein": 3.1596549027044722,
      "KSstat": 0.432861328125,
      "KL_batchmean_rows": 0.5456249862909317
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.6929264217615128,
      "val_kl": 0.5186327993869781,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.7895228862762451,
      "ms_per_step": 197.38072156906128,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5186327993869781,
      "best_epoch": 1,
      "mem_rss_mb": 736.4,
      "mem_peak_rss_mb": 736.4,
      "mem_mps_allocated_mb": 40.4,
      "mem_mps_driver_mb": 1253.0
    },
    {
      "epoch": 2,
      "train_kl": 0.6596602201461792,
      "val_kl": 0.49832238256931305,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.2917208671569824,
      "ms_per_step": 72.9302167892456,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.49832238256931305,
      "best_epoch": 2,
      "mem_rss_mb": 760.5,
      "mem_peak_rss_mb": 760.5,
      "mem_mps_allocated_mb": 40.8,
      "mem_mps_driver_mb": 1271.1
    }
  ],
  "duration_seconds": 2.5145370960235596,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 760 MB; peak mps_driver_allocated 1271 MB"
  },
  "model": {
    "name": "autoformer[teacher_history](enc_in=10)",
    "params_total": 808000,
    "params_trainable": 469552,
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
  "run_id": "multiarch_smoke_autoformer_10f_teacher_s42",
  "arch": "autoformer",
  "mode": "teacher_history",
  "n_features": 10,
  "hic_col": "HiC",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [teacher_history] 10f (HiC) seed 42: best val(chr6) KL 0.49832 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.54562, Sp 0.2016. reload_delta=0.00e+00

