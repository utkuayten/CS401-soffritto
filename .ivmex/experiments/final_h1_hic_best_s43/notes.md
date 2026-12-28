# Run final_h1_hic_best_s43

- **created_at:** 2026-12-22T03:22:42+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15739 | 0.07791 | 0.9023 | 29.0 | 79.8 | 61.1 | 636.7 |
| 2 | 0.07487 | 0.07013 | 0.9121 | 29.2 | 80.5 | 60.9 | 705.8 |
| 3 | 0.06711 | 0.06503 | 0.9156 | 29.0 | 80.0 | 60.9 | 736.4 |
| 4 | 0.06332 | 0.06513 | 0.9184 | 29.2 | 80.3 | 60.9 | 767.8 |
| 5 | 0.06095 | 0.06410 | 0.9183 | 29.2 | 80.4 | 60.9 | 779.0 |
| 6 | 0.05938 | 0.06129 | 0.9194 | 29.2 | 80.5 | 60.9 | 792.9 |
| 7 | 0.05822 | 0.06007 | 0.9211 | 29.3 | 80.6 | 60.9 | 820.5 |
| 8 | 0.05717 | 0.06383 | 0.9174 | 29.3 | 80.7 | 60.9 | 831.6 |
| 9 | 0.05631 | 0.06072 | 0.9214 | 29.3 | 80.6 | 60.9 | 842.7 |
| 10 | 0.05496 | 0.06015 | 0.9237 | 29.3 | 80.7 | 60.9 | 854.0 |

## Final metrics

```json
{
  "best_val_kl": 0.06006942090671228,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.06006933541774542,
    "MAE": 0.012793064015124745,
    "MSE": 0.0004018846971411183,
    "RMSE": 0.020047062057596328,
    "SpearmanR": 0.9211319768017134,
    "Wasserstein": 0.5534944059869142,
    "KSstat": 0.30222809667673717,
    "KL_batchmean_rows": 0.06006942090671228
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06509748111418222,
    "MAE": 0.012974500992194403,
    "MSE": 0.00041775345508879367,
    "RMSE": 0.020439017958032955,
    "SpearmanR": 0.8995362149082624,
    "Wasserstein": 0.5781302738629194,
    "KSstat": 0.29491827808471455,
    "KL_batchmean_rows": 0.06509756482108522
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06007 at epoch 7; test KL 0.06510, test Spearman 0.8995.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06007** (Sp 0.9211, MAE 0.01279) at epoch 7 of 10 run; test KL **0.06510** (Sp 0.8995, MAE 0.01297, Wasserstein 0.5781, KS 0.2949); seed 43; input dim 10 (hic).
* group H1/hic over seeds [42, 43, 44]: val KL 0.06027 ± 0.00027, test KL 0.06473 ± 0.00035 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.63x, test 1.68x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
