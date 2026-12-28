# Run final_h1_hic_locoe50_s43

- **created_at:** 2026-12-22T04:34:34+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_locoe50.csv` (sha256 `84f640739b3babe022542c76f32ed12006a772786062eeba139a807423ca4576`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15550 | 0.08209 | 0.8994 | 29.3 | 80.7 | 61.1 | 632.0 |
| 2 | 0.07583 | 0.07182 | 0.9099 | 29.1 | 80.1 | 60.9 | 715.4 |
| 3 | 0.06708 | 0.06594 | 0.9145 | 29.1 | 80.2 | 60.9 | 733.3 |
| 4 | 0.06283 | 0.06697 | 0.9175 | 29.2 | 80.4 | 60.9 | 747.8 |
| 5 | 0.06011 | 0.06450 | 0.9178 | 29.3 | 80.6 | 60.9 | 762.2 |
| 6 | 0.05858 | 0.06280 | 0.9178 | 29.2 | 80.4 | 60.9 | 789.9 |
| 7 | 0.05735 | 0.06111 | 0.9198 | 29.2 | 80.5 | 60.9 | 800.8 |
| 8 | 0.05610 | 0.06435 | 0.9166 | 29.2 | 80.5 | 60.9 | 819.3 |
| 9 | 0.05500 | 0.06143 | 0.9207 | 29.3 | 80.6 | 60.9 | 830.9 |
| 10 | 0.05382 | 0.06157 | 0.9223 | 29.2 | 80.5 | 60.9 | 846.7 |

## Final metrics

```json
{
  "best_val_kl": 0.06110670408093317,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.06110661987545316,
    "MAE": 0.012861711909942822,
    "MSE": 0.00040791100736541053,
    "RMSE": 0.02019680686062553,
    "SpearmanR": 0.9198261074964096,
    "Wasserstein": 0.5613582511272207,
    "KSstat": 0.3020959214501511,
    "KL_batchmean_rows": 0.06110670408093317
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06641941538106379,
    "MAE": 0.01302641061486518,
    "MSE": 0.0004262797857295759,
    "RMSE": 0.020646544159485285,
    "SpearmanR": 0.8991109627501451,
    "Wasserstein": 0.5809337294746119,
    "KSstat": 0.29606929097605894,
    "KL_batchmean_rows": 0.06641950133097106
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06111 at epoch 7; test KL 0.06642, test Spearman 0.8991.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06111** (Sp 0.9198, MAE 0.01286) at epoch 7 of 10 run; test KL **0.06642** (Sp 0.8991, MAE 0.01303, Wasserstein 0.5809, KS 0.2961); seed 43; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.66x, test 1.71x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
