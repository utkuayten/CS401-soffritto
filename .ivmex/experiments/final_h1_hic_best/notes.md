# Run final_h1_hic_best

- **created_at:** 2026-12-22T02:21:23+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `b9c97a7763a1a0b801553cf36ceaedc9655642c5e85e3b69447f5415f1a44312`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.14985 | 0.08026 | 0.8976 | 28.6 | 78.8 | 61.1 | 633.5 |
| 2 | 0.07465 | 0.06755 | 0.9130 | 28.9 | 79.5 | 60.9 | 700.8 |
| 3 | 0.06704 | 0.06290 | 0.9154 | 28.8 | 79.3 | 60.9 | 727.7 |
| 4 | 0.06364 | 0.06515 | 0.9167 | 28.8 | 79.4 | 60.9 | 746.1 |
| 5 | 0.06150 | 0.06057 | 0.9199 | 28.9 | 79.5 | 60.9 | 773.3 |
| 6 | 0.05954 | 0.06117 | 0.9213 | 28.9 | 79.6 | 60.9 | 802.3 |
| 7 | 0.05827 | 0.06078 | 0.9216 | 29.0 | 80.0 | 60.9 | 813.4 |
| 8 | 0.05704 | 0.06067 | 0.9200 | 29.0 | 80.0 | 60.9 | 824.5 |

## Final metrics

```json
{
  "best_val_kl": 0.06057439138521961,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.06057430587287942,
    "MAE": 0.012892707580366654,
    "MSE": 0.00040530302523495343,
    "RMSE": 0.020132139112249186,
    "SpearmanR": 0.9199477329485825,
    "Wasserstein": 0.5588886178454296,
    "KSstat": 0.3021525679758308,
    "KL_batchmean_rows": 0.06057439138521961
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06468568534832868,
    "MAE": 0.01284369139845675,
    "MSE": 0.00041282374627989643,
    "RMSE": 0.020318064530852747,
    "SpearmanR": 0.9003928440445041,
    "Wasserstein": 0.5669227386384499,
    "KSstat": 0.2965584714548803,
    "KL_batchmean_rows": 0.06468577081985895
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06057 at epoch 5; test KL 0.06469, test Spearman 0.9004.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06057** (Sp 0.9199, MAE 0.01289) at epoch 5 of 8 run; test KL **0.06469** (Sp 0.9004, MAE 0.01284, Wasserstein 0.5669, KS 0.2966); seed 42; input dim 10 (hic).
* group H1/hic over seeds [42, 43, 44]: val KL 0.06027 ± 0.00027, test KL 0.06473 ± 0.00035 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.64x, test 1.67x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
