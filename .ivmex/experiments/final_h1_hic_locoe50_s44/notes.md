# Run final_h1_hic_locoe50_s44

- **created_at:** 2026-12-22T05:26:46+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.14983 | 0.08027 | 0.8974 | 29.3 | 80.7 | 61.1 | 633.8 |
| 2 | 0.07240 | 0.07135 | 0.9078 | 29.1 | 80.1 | 60.9 | 705.6 |
| 3 | 0.06586 | 0.06664 | 0.9143 | 29.1 | 80.2 | 60.9 | 737.4 |
| 4 | 0.06199 | 0.06625 | 0.9181 | 29.2 | 80.5 | 60.9 | 751.5 |
| 5 | 0.06000 | 0.06471 | 0.9167 | 29.2 | 80.4 | 60.9 | 774.2 |
| 6 | 0.05827 | 0.06242 | 0.9192 | 29.2 | 80.5 | 60.9 | 785.4 |
| 7 | 0.05721 | 0.06108 | 0.9194 | 29.2 | 80.6 | 60.9 | 796.4 |
| 8 | 0.05593 | 0.06311 | 0.9186 | 29.1 | 80.3 | 60.9 | 808.0 |
| 9 | 0.05487 | 0.06325 | 0.9187 | 29.3 | 80.6 | 60.9 | 818.9 |
| 10 | 0.05410 | 0.06242 | 0.9197 | 29.3 | 80.6 | 60.9 | 830.6 |

## Final metrics

```json
{
  "best_val_kl": 0.061083401942181086,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.06108331654195328,
    "MAE": 0.012891752748127648,
    "MSE": 0.0004066622997991484,
    "RMSE": 0.020165869676241302,
    "SpearmanR": 0.9194329310319408,
    "Wasserstein": 0.5621031886219027,
    "KSstat": 0.30109516616314197,
    "KL_batchmean_rows": 0.061083401942181086
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06412658170613549,
    "MAE": 0.012813157961991164,
    "MSE": 0.0004064680823146275,
    "RMSE": 0.020161053601303366,
    "SpearmanR": 0.9018197018709171,
    "Wasserstein": 0.5697835163134468,
    "KSstat": 0.2942852209944751,
    "KL_batchmean_rows": 0.06412666695772175
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06108 at epoch 7; test KL 0.06413, test Spearman 0.9018.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06108** (Sp 0.9194, MAE 0.01289) at epoch 7 of 10 run; test KL **0.06413** (Sp 0.9018, MAE 0.01281, Wasserstein 0.5698, KS 0.2943); seed 44; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.66x, test 1.65x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
