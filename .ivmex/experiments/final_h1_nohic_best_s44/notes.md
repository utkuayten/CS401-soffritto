# Run final_h1_nohic_best_s44

- **created_at:** 2026-12-22T03:41:24+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15101 | 0.07917 | 0.8980 | 29.4 | 81.0 | 61.0 | 628.1 |
| 2 | 0.07474 | 0.07162 | 0.9075 | 29.1 | 80.2 | 60.9 | 693.5 |
| 3 | 0.06815 | 0.06842 | 0.9132 | 29.2 | 80.4 | 60.9 | 711.9 |
| 4 | 0.06426 | 0.06889 | 0.9150 | 29.2 | 80.5 | 60.9 | 725.6 |
| 5 | 0.06215 | 0.06497 | 0.9158 | 29.3 | 80.7 | 60.9 | 740.2 |
| 6 | 0.06035 | 0.06468 | 0.9175 | 29.2 | 80.6 | 60.9 | 762.5 |
| 7 | 0.05934 | 0.06421 | 0.9170 | 29.3 | 80.7 | 60.9 | 777.6 |
| 8 | 0.05787 | 0.06462 | 0.9182 | 29.3 | 80.6 | 60.9 | 794.0 |
| 9 | 0.05689 | 0.06284 | 0.9192 | 29.3 | 80.7 | 60.9 | 805.2 |
| 10 | 0.05605 | 0.06546 | 0.9184 | 29.3 | 80.6 | 60.9 | 817.6 |
| 11 | 0.05531 | 0.06639 | 0.9181 | 29.3 | 80.8 | 60.9 | 829.5 |
| 12 | 0.05466 | 0.06933 | 0.9147 | 29.3 | 80.8 | 60.9 | 840.6 |

## Final metrics

```json
{
  "best_val_kl": 0.06283587991651092,
  "best_epoch": 9,
  "epochs_run": 12,
  "val": {
    "KL": 0.06283579459254095,
    "MAE": 0.013093600710268176,
    "MSE": 0.0004206572999792424,
    "RMSE": 0.02050993173999471,
    "SpearmanR": 0.9192240089505684,
    "Wasserstein": 0.5718514729262227,
    "KSstat": 0.3030211480362538,
    "KL_batchmean_rows": 0.06283587991651092
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06296880184308724,
    "MAE": 0.012812394475747892,
    "MSE": 0.000402733613000245,
    "RMSE": 0.020068223962280394,
    "SpearmanR": 0.9022195181987005,
    "Wasserstein": 0.5751808446832071,
    "KSstat": 0.29486072744014735,
    "KL_batchmean_rows": 0.06296888789638849
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_nohic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06284 at epoch 9; test KL 0.06297, test Spearman 0.9022.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06284** (Sp 0.9192, MAE 0.01309) at epoch 9 of 12 run; test KL **0.06297** (Sp 0.9022, MAE 0.01281, Wasserstein 0.5752, KS 0.2949); seed 44; input dim 9 (nohic).
* group H1/nohic over seeds [42, 43, 44]: val KL 0.06210 ± 0.00064, test KL 0.06401 ± 0.00238 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.70x, test 1.62x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
