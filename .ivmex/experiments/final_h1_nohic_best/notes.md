# Run final_h1_nohic_best

- **created_at:** 2026-12-22T02:29:21+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15421 | 0.08473 | 0.8962 | 29.2 | 80.5 | 61.0 | 627.2 |
| 2 | 0.07713 | 0.07473 | 0.9070 | 28.9 | 79.7 | 60.9 | 692.6 |
| 3 | 0.06913 | 0.06759 | 0.9128 | 29.0 | 79.9 | 60.9 | 730.4 |
| 4 | 0.06515 | 0.07045 | 0.9128 | 29.0 | 80.0 | 60.9 | 755.8 |
| 5 | 0.06307 | 0.06622 | 0.9164 | 29.1 | 80.1 | 60.9 | 768.7 |
| 6 | 0.06111 | 0.06521 | 0.9176 | 29.1 | 80.1 | 60.9 | 789.4 |
| 7 | 0.05976 | 0.06635 | 0.9180 | 29.1 | 80.3 | 60.9 | 803.8 |
| 8 | 0.05895 | 0.06510 | 0.9163 | 29.2 | 80.4 | 60.9 | 817.1 |
| 9 | 0.05750 | 0.06468 | 0.9175 | 29.2 | 80.4 | 60.9 | 833.2 |
| 10 | 0.05699 | 0.06470 | 0.9199 | 29.1 | 80.3 | 60.9 | 844.4 |
| 11 | 0.05562 | 0.06259 | 0.9196 | 29.2 | 80.5 | 60.9 | 856.1 |
| 12 | 0.05567 | 0.06205 | 0.9195 | 29.2 | 80.5 | 60.9 | 887.8 |
| 13 | 0.05481 | 0.06204 | 0.9195 | 29.2 | 80.4 | 60.9 | 899.1 |
| 14 | 0.05387 | 0.06192 | 0.9202 | 29.2 | 80.5 | 60.9 | 912.3 |
| 15 | 0.05338 | 0.06166 | 0.9194 | 29.2 | 80.5 | 60.9 | 929.6 |

## Final metrics

```json
{
  "best_val_kl": 0.06165590725636554,
  "best_epoch": 15,
  "epochs_run": 15,
  "val": {
    "KL": 0.061655821689388,
    "MAE": 0.012996273058304477,
    "MSE": 0.0004141288577836411,
    "RMSE": 0.020350156210300722,
    "SpearmanR": 0.9193735616812166,
    "Wasserstein": 0.5634710701816955,
    "KSstat": 0.30007552870090637,
    "KL_batchmean_rows": 0.06165590725636554
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06232965698871777,
    "MAE": 0.012757362060570177,
    "MSE": 0.0004032814511515012,
    "RMSE": 0.02008186871661851,
    "SpearmanR": 0.9033382071825783,
    "Wasserstein": 0.5659932925011336,
    "KSstat": 0.2918968692449355,
    "KL_batchmean_rows": 0.06232974037500596
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06166 at epoch 15; test KL 0.06233, test Spearman 0.9033.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06166** (Sp 0.9194, MAE 0.01300) at epoch 15 of 15 run; test KL **0.06233** (Sp 0.9033, MAE 0.01276, Wasserstein 0.5660, KS 0.2919); seed 42; input dim 9 (nohic).
* group H1/nohic over seeds [42, 43, 44]: val KL 0.06210 ± 0.00064, test KL 0.06401 ± 0.00238 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.67x, test 1.61x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
