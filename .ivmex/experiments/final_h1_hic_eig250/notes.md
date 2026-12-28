# Run final_h1_hic_eig250

- **created_at:** 2026-12-22T03:12:54+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_eig250.csv` (sha256 `885957a20e166129122bd7d1e4a5003c76c5fe1d28b9c98a8479d5e83ccf8f56`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.14875 | 0.07959 | 0.8978 | 29.3 | 80.8 | 61.1 | 634.3 |
| 2 | 0.07444 | 0.06712 | 0.9134 | 29.2 | 80.3 | 60.9 | 697.3 |
| 3 | 0.06684 | 0.06234 | 0.9158 | 29.2 | 80.5 | 60.9 | 725.7 |
| 4 | 0.06337 | 0.06531 | 0.9163 | 29.2 | 80.6 | 60.9 | 751.3 |
| 5 | 0.06127 | 0.05980 | 0.9207 | 29.3 | 80.7 | 60.9 | 763.4 |
| 6 | 0.05916 | 0.06049 | 0.9217 | 29.3 | 80.7 | 60.9 | 789.5 |
| 7 | 0.05809 | 0.06082 | 0.9215 | 29.3 | 80.8 | 60.9 | 801.3 |
| 8 | 0.05686 | 0.06055 | 0.9204 | 29.3 | 80.7 | 60.9 | 812.2 |

## Final metrics

```json
{
  "best_val_kl": 0.05979736132203992,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.05979727565251642,
    "MAE": 0.012827088512233121,
    "MSE": 0.0004005700267047943,
    "RMSE": 0.02001424559419601,
    "SpearmanR": 0.920702161716569,
    "Wasserstein": 0.5547519293774883,
    "KSstat": 0.30234138972809665,
    "KL_batchmean_rows": 0.05979736132203992
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06452011319086116,
    "MAE": 0.01287536666023408,
    "MSE": 0.0004097109249385316,
    "RMSE": 0.020241317272809388,
    "SpearmanR": 0.9006285119650599,
    "Wasserstein": 0.5709896202157406,
    "KSstat": 0.2981123388581952,
    "KL_batchmean_rows": 0.06452019899589581
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.05980 at epoch 5; test KL 0.06452, test Spearman 0.9006.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.05980** (Sp 0.9207, MAE 0.01283) at epoch 5 of 8 run; test KL **0.06452** (Sp 0.9006, MAE 0.01288, Wasserstein 0.5710, KS 0.2981); seed 42; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.62x, test 1.66x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
