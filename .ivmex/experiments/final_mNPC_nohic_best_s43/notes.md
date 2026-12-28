# Run final_mNPC_nohic_best_s43

- **created_at:** 2026-12-22T04:22:48+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mNPC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mNPC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/mNPC_genomic.csv` (sha256 `7aa25f8d342a087e0880d1792e02f916e1e46e348f2c62ba38daa971aa45d86e`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mNPC_intra_cell_line_model.pth` (hidden=16, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.16987 | 0.10368 | 0.8871 | 23.1 | 78.4 | 60.0 | 621.3 |
| 2 | 0.09443 | 0.08369 | 0.9022 | 22.8 | 77.4 | 60.0 | 699.1 |
| 3 | 0.08667 | 0.08453 | 0.9029 | 22.9 | 77.7 | 60.0 | 712.3 |
| 4 | 0.08299 | 0.08139 | 0.9043 | 22.9 | 77.7 | 60.0 | 728.8 |
| 5 | 0.08006 | 0.08363 | 0.9044 | 22.9 | 77.7 | 60.0 | 769.2 |
| 6 | 0.07715 | 0.08881 | 0.8980 | 22.9 | 77.8 | 60.0 | 779.9 |
| 7 | 0.07620 | 0.08277 | 0.9080 | 23.0 | 77.9 | 60.0 | 789.7 |

## Final metrics

```json
{
  "best_val_kl": 0.08138916504278558,
  "best_epoch": 4,
  "epochs_run": 7,
  "val": {
    "KL": 0.08138907939990844,
    "MAE": 0.014977526967139864,
    "MSE": 0.0005362400797622618,
    "RMSE": 0.02315685815827056,
    "SpearmanR": 0.9042811566803525,
    "Wasserstein": 0.6647106054852171,
    "KSstat": 0.3283930613800991,
    "KL_batchmean_rows": 0.08138916504278558
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.07794773038168865,
    "MAE": 0.014805401674786226,
    "MSE": 0.0005160486891828341,
    "RMSE": 0.022716705068799792,
    "SpearmanR": 0.9065782881299643,
    "Wasserstein": 0.6387690783121287,
    "KSstat": 0.33884322865554467,
    "KL_batchmean_rows": 0.07794781568824835
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.08139 at epoch 4; test KL 0.07795, test Spearman 0.9066.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.08139** (Sp 0.9043, MAE 0.01498) at epoch 4 of 7 run; test KL **0.07795** (Sp 0.9066, MAE 0.01481, Wasserstein 0.6388, KS 0.3388); seed 43; input dim 9 (nohic).
* group mNPC/nohic over seeds [42, 43, 44]: val KL 0.08168 ± 0.00322, test KL 0.07740 ± 0.00398 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mNPC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00058, -0.00335, -0.00628] (mean -0.00340); test Δ per seed [0.0092, 0.00304, -0.00034] (mean +0.00396). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.05116, chr9 KL 0.05115. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.59x, test 1.52x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
