# Run multiarch_smoke_patchtst_9f_teacher_s42

- **created_at:** 2026-12-23T08:44:34+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (teacher_history, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `teacher_history`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode teacher_history --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_patchtst_9f_teacher_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (teacher_history).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.70725 | 0.55661 | nan | 1.2 | 309.8 |
| 2 | 0.66873 | 0.53487 | nan | 0.7 | 178.0 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.5348652005195618,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.5348651331296983,
      "MAE": 0.05197490102121049,
      "MSE": 0.0036781292749011644,
      "RMSE": 0.06064758259733989,
      "SpearmanR": 0.2778431122810966,
      "Wasserstein": 3.1269221417265776,
      "KSstat": 0.49560546875,
      "KL_batchmean_rows": 0.5348652005195618
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5678301763443157,
      "MAE": 0.05382227046094336,
      "MSE": 0.0039657572423175925,
      "RMSE": 0.06297425856901843,
      "SpearmanR": 0.12114522951620804,
      "Wasserstein": 3.214760015036315,
      "KSstat": 0.49755859375,
      "KL_batchmean_rows": 0.5678302496671677
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.7072504311800003,
      "val_kl": 0.5566146075725555,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 1.2390108108520508,
      "ms_per_step": 309.7527027130127,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5566146075725555,
      "best_epoch": 1,
      "mem_rss_mb": 718.8,
      "mem_peak_rss_mb": 718.8,
      "mem_mps_allocated_mb": 15.2,
      "mem_mps_driver_mb": 1251.0
    },
    {
      "epoch": 2,
      "train_kl": 0.6687345951795578,
      "val_kl": 0.5348652005195618,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.7119841575622559,
      "ms_per_step": 177.99603939056396,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5348652005195618,
      "best_epoch": 2,
      "mem_rss_mb": 732.1,
      "mem_peak_rss_mb": 732.1,
      "mem_mps_allocated_mb": 15.2,
      "mem_mps_driver_mb": 1251.0
    }
  ],
  "duration_seconds": 3.4676618576049805,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 732 MB; peak mps_driver_allocated 1251 MB"
  },
  "model": {
    "name": "patchtst[teacher_history](enc_in=9)",
    "params_total": 1100326,
    "params_trainable": 761874,
    "arch_hparams": {
      "d_model": 64,
      "n_heads": 8,
      "e_layers": 2,
      "d_ff": 1024,
      "dropout": 0.2474417505,
      "fc_dropout": 0.001834363147,
      "head_dropout": 0.006436888576,
      "patch_len": 8,
      "stride": 2,
      "padding_patch": "None",
      "revin": 0,
      "affine": 0,
      "subtract_last": 0,
      "decomposition": 1,
      "kernel_size": 25,
      "individual": 0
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
  "run_id": "multiarch_smoke_patchtst_9f_teacher_s42",
  "arch": "patchtst",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_teacher_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [teacher_history] 9f (no HiC) seed 42: best val(chr6) KL 0.53487 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.56783, Sp 0.1211. reload_delta=0.00e+00

