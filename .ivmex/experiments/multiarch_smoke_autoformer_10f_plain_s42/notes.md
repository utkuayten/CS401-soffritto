# Run multiarch_smoke_autoformer_10f_plain_s42

- **created_at:** 2026-12-23T08:44:03+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train autoformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `autoformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_layers": 1, "d_ff": 1024, "moving_avg": 25, "factor": 5, "dropout": 0.2474417505, "embed_type": 1, "embed": "timeF", "freq": "w", "activation": "gelu"}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch autoformer --cell H1 --n_features 10 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_autoformer_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.82522 | 0.61399 | nan | 0.8 | 209.0 |
| 2 | 0.77020 | 0.60728 | nan | 0.3 | 68.1 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.6072830259799957,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.6072829523150878,
      "MAE": 0.05386727997325931,
      "MSE": 0.004302995785030312,
      "RMSE": 0.06559722391252783,
      "SpearmanR": 0.10631392928613051,
      "Wasserstein": 3.0856143618584113,
      "KSstat": 0.424560546875,
      "KL_batchmean_rows": 0.6072830259799957
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.6689705982327363,
      "MAE": 0.05546244105932665,
      "MSE": 0.004634951453374723,
      "RMSE": 0.06808047776987705,
      "SpearmanR": 0.08012983511459246,
      "Wasserstein": 3.201675114395777,
      "KSstat": 0.4150390625,
      "KL_batchmean_rows": 0.6689706742763519
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.8252248167991638,
      "val_kl": 0.6139861345291138,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.8361139297485352,
      "ms_per_step": 209.0284824371338,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.6139861345291138,
      "best_epoch": 1,
      "mem_rss_mb": 736.5,
      "mem_peak_rss_mb": 736.5,
      "mem_mps_allocated_mb": 40.2,
      "mem_mps_driver_mb": 1198.8
    },
    {
      "epoch": 2,
      "train_kl": 0.7702012360095978,
      "val_kl": 0.6072830259799957,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.27226781845092773,
      "ms_per_step": 68.06695461273193,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.6072830259799957,
      "best_epoch": 2,
      "mem_rss_mb": 758.5,
      "mem_peak_rss_mb": 758.5,
      "mem_mps_allocated_mb": 40.3,
      "mem_mps_driver_mb": 1228.9
    }
  ],
  "duration_seconds": 2.434422016143799,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 758 MB; peak mps_driver_allocated 1229 MB"
  },
  "model": {
    "name": "autoformer[plain](enc_in=10)",
    "params_total": 469552,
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
    "teacher": null
  },
  "teacher": null,
  "run_id": "multiarch_smoke_autoformer_10f_plain_s42",
  "arch": "autoformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_autoformer_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

autoformer [plain] 10f (HiC) seed 42: best val(chr6) KL 0.60728 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.66897, Sp 0.0801. reload_delta=0.00e+00

