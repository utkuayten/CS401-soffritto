# Run multiarch_smoke_itransformer_10f_plain_s42

- **created_at:** 2026-12-23T08:44:19+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train itransformer (plain, 10 features) for H1 under the honest protocol; select on val chr6 KL, single test eval on chr9.

## What was run

- architecture: `itransformer`; mode: `plain`; features: 10f (hic_col=HiC)
- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols: ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- geometry: seq_len=32 label_len=16 pred_len=1
- arch_hyperparams: `{"d_model": 256, "n_heads": 2, "e_layers": 2, "d_ff": 2048, "dropout": 0.1572093622, "factor": 2, "embed": "timeF", "freq": "w", "use_norm": 0, "activation": "gelu"}`
- optimizer: AdamW lr=0.0004952468083 weight_decay=0.0 schedule=constant grad_clip=1.0; batch_size=128 epochs=2 patience=35 min_delta=1e-05 seed=42
- device: mps ()
- code: commit a84ffeb666b7f8c1ae682f6b877a25e888ad7212 branch hic-integration dirty=False
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/multiarch_hic/train_multiarch.py' --arch itransformer --cell H1 --n_features 10 --hic_col HiC --mode plain --epochs 2 --patience 35 --seed 42 --device mps --log_every 2 --run_id multiarch_smoke_itransformer_10f_plain_s42 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke' --exp_root '/Users/ozgun/ivmeX/Default Project/.ivmex/experiments' --tags multiarch smoke --max_steps_per_epoch 4 --max_val_batches 2 --max_test_batches 2`
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/train.log`

## Eval protocol

Windowed protocol (identical to hic_hybrid): windows seq_len=32 label_len=16 pred_len=1, never crossing chromosome boundaries; train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (optimal windows 46584), val chr[6] (3310 windows), test chr[9] (2172 windows). Scalers fit on train chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is never an input to any model (plain).

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |
|---|---|---|---|---|---|
| 1 | 0.81620 | 0.68733 | nan | 0.5 | 126.5 |
| 2 | 0.65486 | 0.61165 | nan | 0.2 | 49.4 |

## Final metrics

```json
{
  "final": {
    "best_val_kl": 0.6116461753845215,
    "best_epoch": 2,
    "epochs_run": 2,
    "epochs_cap": 2,
    "cap_binding": true,
    "best_epoch_is_last": true,
    "val": {
      "KL": 0.611646075602911,
      "MAE": 0.0548740821212751,
      "MSE": 0.004354034528000162,
      "RMSE": 0.0659851083806048,
      "SpearmanR": 0.11735548090239831,
      "Wasserstein": 3.0914385393648454,
      "KSstat": 0.4501953125,
      "KL_batchmean_rows": 0.6116461753845215
    },
    "val_reload_check_abs_delta": 0.0,
    "test": {
      "KL": 0.5925060159102005,
      "MAE": 0.054733566051190445,
      "MSE": 0.004138708935900322,
      "RMSE": 0.06433279829061007,
      "SpearmanR": 0.03411011470940632,
      "Wasserstein": 3.1999622906513583,
      "KSstat": 0.480712890625,
      "KL_batchmean_rows": 0.5925061106681824
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.8162024766206741,
      "val_kl": 0.6873299777507782,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.5058331489562988,
      "ms_per_step": 126.4582872390747,
      "steps": 4,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.6873299777507782,
      "best_epoch": 1,
      "mem_rss_mb": 574.9,
      "mem_peak_rss_mb": 574.9,
      "mem_mps_allocated_mb": 101.3,
      "mem_mps_driver_mb": 1138.3
    },
    {
      "epoch": 2,
      "train_kl": 0.6548642516136169,
      "val_kl": 0.6116461753845215,
      "val_spearman": null,
      "val_mae": null,
      "epoch_sec": 0.1975858211517334,
      "ms_per_step": 49.39645528793335,
      "steps": 4,
      "final_lr": 0.0004952468083,
      "best_val_kl": 0.6116461753845215,
      "best_epoch": 2,
      "mem_rss_mb": 594.7,
      "mem_peak_rss_mb": 594.7,
      "mem_mps_allocated_mb": 101.5,
      "mem_mps_driver_mb": 1138.3
    }
  ],
  "duration_seconds": 1.7753798961639404,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 595 MB; peak mps_driver_allocated 1138 MB"
  },
  "model": {
    "name": "itransformer[plain](enc_in=10)",
    "params_total": 2639537,
    "params_trainable": 2639537,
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
    "cond_hparams": null,
    "teacher": null
  },
  "teacher": null,
  "run_id": "multiarch_smoke_itransformer_10f_plain_s42",
  "arch": "itransformer",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/last_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/multiarch_hic/_smoke/multiarch_smoke_itransformer_10f_plain_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

itransformer [plain] 10f (HiC) seed 42: best val(chr6) KL 0.61165 at epoch 2 (2/2 epochs run, cap_binding=True); test(chr9) KL 0.59251, Sp 0.0341. reload_delta=0.00e+00

