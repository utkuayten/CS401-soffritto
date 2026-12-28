# Run final_mNPC_hic_best_s44

- **created_at:** 2026-12-22T05:13:30+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mNPC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mNPC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/mNPC_genomic_hic.csv` (sha256 `c17b07d1836339e4c8373469e3829a7733784cd578d8b10fe1451361652394db`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mNPC_intra_cell_line_model.pth` (hidden=16, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.16520 | 0.09592 | 0.8888 | 23.2 | 78.7 | 60.0 | 615.7 |
| 2 | 0.09195 | 0.08772 | 0.8982 | 22.9 | 77.5 | 60.0 | 672.0 |
| 3 | 0.08412 | 0.07875 | 0.9071 | 22.9 | 77.5 | 60.0 | 718.8 |
| 4 | 0.07914 | 0.08186 | 0.9023 | 22.9 | 77.6 | 60.0 | 729.6 |
| 5 | 0.07621 | 0.09686 | 0.8906 | 22.9 | 77.8 | 60.0 | 740.9 |
| 6 | 0.07390 | 0.09330 | 0.8941 | 23.0 | 77.9 | 60.0 | 749.9 |

## Final metrics

```json
{
  "best_val_kl": 0.07875337793406212,
  "best_epoch": 3,
  "epochs_run": 6,
  "val": {
    "KL": 0.0787532928080925,
    "MAE": 0.014610165174147535,
    "MSE": 0.000523450767438793,
    "RMSE": 0.022879046471363115,
    "SpearmanR": 0.9071023982644587,
    "Wasserstein": 0.6377805473620516,
    "KSstat": 0.3256290507052993,
    "KL_batchmean_rows": 0.07875337793406212
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.0807257651788448,
    "MAE": 0.015035698087060373,
    "MSE": 0.0005419920957077815,
    "RMSE": 0.02328072369381548,
    "SpearmanR": 0.9083096915393962,
    "Wasserstein": 0.6481948280923849,
    "KSstat": 0.3388738959764475,
    "KL_batchmean_rows": 0.08072584651052309
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07875 at epoch 3; test KL 0.08073, test Spearman 0.9083.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07875** (Sp 0.9071, MAE 0.01461) at epoch 3 of 6 run; test KL **0.08073** (Sp 0.9083, MAE 0.01504, Wasserstein 0.6482, KS 0.3389); seed 44; input dim 10 (hic).
* group mNPC/hic over seeds [42, 43, 44]: val KL 0.07828 ± 0.00041, test KL 0.08136 ± 0.00088 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mNPC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00058, -0.00335, -0.00628] (mean -0.00340); test Δ per seed [0.0092, 0.00304, -0.00034] (mean +0.00396). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.05116, chr9 KL 0.05115. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.54x, test 1.58x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
