# Run final_h1_hic_eig250_s43

- **created_at:** 2026-12-22T04:29:13+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15696 | 0.07696 | 0.9029 | 29.3 | 80.8 | 61.1 | 634.1 |
| 2 | 0.07445 | 0.06954 | 0.9122 | 29.1 | 80.1 | 60.9 | 697.3 |
| 3 | 0.06684 | 0.06425 | 0.9165 | 29.2 | 80.3 | 60.9 | 731.2 |
| 4 | 0.06306 | 0.06428 | 0.9193 | 29.3 | 80.6 | 60.9 | 743.0 |
| 5 | 0.06075 | 0.06338 | 0.9185 | 29.3 | 80.6 | 60.9 | 754.6 |
| 6 | 0.05931 | 0.06113 | 0.9196 | 29.2 | 80.5 | 60.9 | 788.1 |
| 7 | 0.05798 | 0.06054 | 0.9208 | 29.3 | 80.6 | 60.9 | 804.9 |
| 8 | 0.05695 | 0.06344 | 0.9177 | 29.3 | 80.6 | 60.9 | 816.4 |
| 9 | 0.05613 | 0.06040 | 0.9222 | 29.3 | 80.6 | 60.9 | 827.4 |
| 10 | 0.05469 | 0.06052 | 0.9242 | 29.2 | 80.6 | 60.9 | 841.0 |
| 11 | 0.05390 | 0.06290 | 0.9192 | 29.2 | 80.5 | 60.9 | 854.8 |
| 12 | 0.05312 | 0.06358 | 0.9219 | 29.2 | 80.6 | 60.9 | 865.9 |

## Final metrics

```json
{
  "best_val_kl": 0.06039515405983363,
  "best_epoch": 9,
  "epochs_run": 12,
  "val": {
    "KL": 0.060395068352294266,
    "MAE": 0.012775494741414685,
    "MSE": 0.0004086019047310859,
    "RMSE": 0.02021390374794255,
    "SpearmanR": 0.9221653880377417,
    "Wasserstein": 0.554985726650433,
    "KSstat": 0.2979229607250755,
    "KL_batchmean_rows": 0.06039515405983363
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06670085753850354,
    "MAE": 0.013104751763271956,
    "MSE": 0.00043321790440728047,
    "RMSE": 0.02081388729688139,
    "SpearmanR": 0.9004403703513386,
    "Wasserstein": 0.5860217654334998,
    "KSstat": 0.2935946132596685,
    "KL_batchmean_rows": 0.06670094194991813
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06040 at epoch 9; test KL 0.06670, test Spearman 0.9004.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06040** (Sp 0.9222, MAE 0.01278) at epoch 9 of 12 run; test KL **0.06670** (Sp 0.9004, MAE 0.01310, Wasserstein 0.5860, KS 0.2936); seed 43; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.64x, test 1.72x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
