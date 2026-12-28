# Run multiarch_smoke_patchtst_10f_plain_s42

- **created_at:** 2026-12-23T08:44:39+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_patchtst_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.70380 | 0.62080 | nan | 1.0 | 243.4 |
| 2 | 0.68992 | 0.62298 | nan | 0.7 | 179.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.6207975149154663,
    "best_epoch": 1,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.620797429028082,
      "MAE": 0.057146384822631666,
      "MSE": 0.004311303290327999,
      "RMSE": 0.0656605154588966,
      "SpearmanR": -0.13803900362812194,
      "Wasserstein": 3.4166760201886586,
      "KSstat": 0.48779296875,
      "KL_batchmean_rows": 0.6207975149154663
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5855706798395599,
      "MAE": 0.05519973634789529,
      "MSE": 0.004069436529860024,
      "RMSE": 0.06379213532920829,
      "SpearmanR": -0.06311640923006238,
      "Wasserstein": 3.2720045456999216,
      "KSstat": 0.483154296875,
      "KL_batchmean_rows": 0.5855707228183746
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.7037950754165649,
      "val_kl": 0.6207975149154663,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.9737548828125,
      "ms_per_step": 243.438720703125,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.6207975149154663,
      "best_epoch": 1,
      "mem_rss_mb": 614.2,
      "mem_peak_rss_mb": 614.2,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.3
    },
    {
      "epoch": 2,
      "train_kl": 0.6899173110723495,
      "val_kl": 0.6229785978794098,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.7182767391204834,
      "ms_per_step": 179.56918478012085,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.6207975149154663,
      "best_epoch": 1,
      "mem_rss_mb": 621.1,
      "mem_peak_rss_mb": 621.1,
      "mem_mps_allocated_mb": 10.8,
      "mem_mps_driver_mb": 1228.3
    }
  ],
  "duration_seconds": 3.0393199920654297,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 621 MB; peak mps_driver_allocated 1228 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=10)",
    "params_total": 601062,
    "params_trainable": 601058,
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
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "multiarch_smoke_patchtst_10f_plain_s42",
  "arch": "patchtst",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 10f (HiC) seed 42: best val(chr6) KL 0.62080 at epoch 1 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.58557, Sp -0.0631. reload_delta=0.00e+00

