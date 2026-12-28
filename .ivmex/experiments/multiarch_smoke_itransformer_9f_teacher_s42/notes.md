# Run multiarch_smoke_itransformer_9f_teacher_s42

- **created_at:** 2026-12-23T08:44:16+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_itransformer_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.73227 | 0.61127 | nan | 0.8 | 209.5 |
| 2 | 0.63365 | 0.56758 | nan | 0.3 | 62.5 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.5675757825374603,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.5675757265992087,
      "MAE": 0.052385347959652565,
      "MSE": 0.003915284456141828,
      "RMSE": 0.06257223390723579,
      "SpearmanR": 0.1730388753570921,
      "Wasserstein": 3.1530511414146987,
      "KSstat": 0.458251953125,
      "KL_batchmean_rows": 0.5675757825374603
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5475132252087918,
      "MAE": 0.051664978328627834,
      "MSE": 0.003746743884533954,
      "RMSE": 0.061210651724466665,
      "SpearmanR": 0.21208688104276577,
      "Wasserstein": 3.0577387443410693,
      "KSstat": 0.468505859375,
      "KL_batchmean_rows": 0.5475133061408997
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.732266828417778,
      "val_kl": 0.6112720370292664,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.8378279209136963,
      "ms_per_step": 209.45698022842407,
      "steps": 4,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.6112720370292664,
      "best_epoch": 1,
      "mem_rss_mb": 724.4,
      "mem_peak_rss_mb": 724.4,
      "mem_mps_allocated_mb": 112.5,
      "mem_mps_driver_mb": 1195.0
    },
    {
      "epoch": 2,
      "train_kl": 0.6336475908756256,
      "val_kl": 0.5675757825374603,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.25006794929504395,
      "ms_per_step": 62.516987323760986,
      "steps": 4,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.5675757825374603,
      "best_epoch": 2,
      "mem_rss_mb": 738.2,
      "mem_peak_rss_mb": 738.2,
      "mem_mps_allocated_mb": 112.5,
      "mem_mps_driver_mb": 1195.0
    }
  ],
  "duration_seconds": 2.354556083679199,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 738 MB; peak mps_driver_allocated 1195 MB"
  },
  "model": {
    "name": "itransformer[teacher_history](enc_in=9)",
    "params_total": 3048705,
    "params_trainable": 2710257,
    "arch_hparams": {
      "d_model": 256,
      "n_heads": 2,
      "e_layers": 2,
      "d_ff": 2048,
      "dropout": 0.1572093622,
      "factor": 2,
      "embed": "timeF",
      "freq": "w",
      "use_norm": 0,
      "activation": "gelu"
    },
    "cond_hparams": {
      "d_cond": 64,
      "n_heads": 4,
      "n_layers": 1,
      "d_ff": 128,
      "dropout": 0.0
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
  "run_id": "multiarch_smoke_itransformer_9f_teacher_s42",
  "arch": "itransformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.56758 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.54751, Sp 0.2121. reload_delta=0.00e+00

