# Run final_h1_nohic_best_s43

- **created_at:** 2026-12-22T03:29:38+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/H1_genomic.csv` (sha256 `3c8eecaa9a1fdd9ad910a84c0950bfdbff6a706322246401c600e7a599da58e4`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15429 | 0.08160 | 0.8998 | 29.3 | 80.7 | 61.0 | 628.0 |
| 2 | 0.07771 | 0.07484 | 0.9064 | 29.1 | 80.1 | 60.9 | 692.2 |
| 3 | 0.06921 | 0.06915 | 0.9131 | 29.1 | 80.2 | 60.9 | 707.2 |
| 4 | 0.06507 | 0.06967 | 0.9147 | 29.2 | 80.4 | 60.9 | 728.6 |
| 5 | 0.06269 | 0.06692 | 0.9173 | 29.2 | 80.4 | 60.9 | 741.5 |
| 6 | 0.06074 | 0.06504 | 0.9172 | 29.2 | 80.4 | 60.9 | 761.7 |
| 7 | 0.05919 | 0.06282 | 0.9197 | 29.2 | 80.6 | 60.9 | 788.2 |
| 8 | 0.05824 | 0.06582 | 0.9160 | 29.2 | 80.4 | 60.9 | 815.1 |
| 9 | 0.05752 | 0.06344 | 0.9193 | 29.2 | 80.6 | 60.9 | 825.8 |
| 10 | 0.05571 | 0.06182 | 0.9219 | 29.3 | 80.6 | 60.9 | 837.2 |
| 11 | 0.05468 | 0.06688 | 0.9151 | 29.2 | 80.6 | 60.9 | 848.5 |
| 12 | 0.05380 | 0.06555 | 0.9205 | 29.3 | 80.6 | 60.9 | 859.5 |
| 13 | 0.05316 | 0.06383 | 0.9218 | 29.2 | 80.5 | 60.9 | 870.9 |

## Final metrics

```json
{
  "best_val_kl": 0.0618215313850933,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.06182144700090293,
    "MAE": 0.01277597347106351,
    "MSE": 0.00041117194820305226,
    "RMSE": 0.020277375278942102,
    "SpearmanR": 0.9218566501033086,
    "Wasserstein": 0.5572511215558471,
    "KSstat": 0.2994712990936556,
    "KL_batchmean_rows": 0.0618215313850933
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06673709045074348,
    "MAE": 0.01300545100824518,
    "MSE": 0.00042817558223242854,
    "RMSE": 0.02069240397422273,
    "SpearmanR": 0.9003333296502859,
    "Wasserstein": 0.5789075608360708,
    "KSstat": 0.29316298342541436,
    "KL_batchmean_rows": 0.06673717718317583
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06182 at epoch 10; test KL 0.06674, test Spearman 0.9003.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06182** (Sp 0.9219, MAE 0.01278) at epoch 10 of 13 run; test KL **0.06674** (Sp 0.9003, MAE 0.01301, Wasserstein 0.5789, KS 0.2932); seed 43; input dim 9 (nohic).
* group H1/nohic over seeds [42, 43, 44]: val KL 0.06210 ± 0.00064, test KL 0.06401 ± 0.00238 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.68x, test 1.72x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
