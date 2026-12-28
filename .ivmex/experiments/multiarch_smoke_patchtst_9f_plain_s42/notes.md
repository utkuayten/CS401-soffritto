# Run multiarch_smoke_patchtst_9f_plain_s42

- **created_at:** 2026-12-23T08:44:29+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train patchtst (plain, 9 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `patchtst`; mode: `plain`; features: 9f (hic_col=none)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 64, "n_heads": 8, "e_layers": 2, "d_ff": 1024, "dropout": 0.2474417505, "fc_dropout": 0.001834363147, "head_dropout": 0.006436888576, "patch_len": 8, "stride": 2, "padding_patch": "None", "revin": 0, "affine": 0, "subtract_last": 0, "decomposition": 1, "kernel_size": 25, "individual": 0}`
- optimizer: AdamW lr=0.0004894470598 weight_decay=0.00555477304 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch patchtst --cell H1 --n_features 9 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_patchtst_9f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.67414 | 0.53843 | nan | 0.9 | 226.8 |
| 2 | 0.61459 | 0.52949 | nan | 0.7 | 163.6 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.5294943451881409,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.529494247214787,
      "MAE": 0.05086636193313948,
      "MSE": 0.0035831128057589793,
      "RMSE": 0.059859107959933544,
      "SpearmanR": 0.2068859491219659,
      "Wasserstein": 2.8634851655148603,
      "KSstat": 0.470458984375,
      "KL_batchmean_rows": 0.5294943451881409
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.544155698438769,
      "MAE": 0.052180735063142164,
      "MSE": 0.003675481245767366,
      "RMSE": 0.06062574738316523,
      "SpearmanR": 0.12566465393772705,
      "Wasserstein": 2.9673423360288815,
      "KSstat": 0.473388671875,
      "KL_batchmean_rows": 0.5441558063030243
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.6741411089897156,
      "val_kl": 0.538426548242569,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.9073150157928467,
      "ms_per_step": 226.82875394821167,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.538426548242569,
      "best_epoch": 1,
      "mem_rss_mb": 602.8,
      "mem_peak_rss_mb": 602.8,
      "mem_mps_allocated_mb": 11.6,
      "mem_mps_driver_mb": 1196.3
    },
    {
      "epoch": 2,
      "train_kl": 0.6145888566970825,
      "val_kl": 0.5294943451881409,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.6545960903167725,
      "ms_per_step": 163.64902257919312,
      "steps": 4,
      "final_lr": 0.0004894470598,
      "best_val_kl": 0.5294943451881409,
      "best_epoch": 2,
      "mem_rss_mb": 609.9,
      "mem_peak_rss_mb": 609.9,
      "mem_mps_allocated_mb": 11.6,
      "mem_mps_driver_mb": 1196.3
    }
  ],
  "duration_seconds": 2.884568214416504,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 610 MB; peak mps_driver_allocated 1196 MB"
  },
  "model": {
    "name": "patchtst[plain](enc_in=9)",
    "params_total": 601030,
    "params_trainable": 601026,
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
  "run_id": "multiarch_smoke_patchtst_9f_plain_s42",
  "arch": "patchtst",
  "mode": "plain",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_patchtst_9f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

patchtst [plain] 9f (no HiC) seed 42: best val(chr6) KL 0.52949 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.54416, Sp 0.1257. reload_delta=0.00e+00

