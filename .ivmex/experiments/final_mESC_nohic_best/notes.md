# Run final_mESC_nohic_best

- **created_at:** 2026-12-22T03:04:47+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mESC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mESC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/mESC_genomic.csv` (sha256 `c92f73750d12596761f893229c3310274ec8175d0f935cd899bbfeca9b895912`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mESC_intra_cell_line_model.pth` (hidden=32, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.22817 | 0.14672 | 0.8612 | 23.2 | 78.8 | 60.4 | 623.4 |
| 2 | 0.11937 | 0.11049 | 0.8869 | 22.9 | 77.8 | 60.4 | 692.9 |
| 3 | 0.10767 | 0.10515 | 0.8898 | 23.0 | 78.1 | 60.4 | 729.4 |
| 4 | 0.10044 | 0.11064 | 0.8834 | 23.1 | 78.2 | 60.4 | 738.3 |
| 5 | 0.09626 | 0.10854 | 0.8877 | 23.1 | 78.2 | 60.4 | 748.7 |
| 6 | 0.09406 | 0.09844 | 0.8950 | 23.1 | 78.3 | 60.4 | 757.7 |
| 7 | 0.09125 | 0.09783 | 0.8968 | 23.1 | 78.2 | 60.4 | 767.6 |
| 8 | 0.08971 | 0.09833 | 0.8967 | 23.1 | 78.4 | 60.4 | 776.7 |
| 9 | 0.08789 | 0.10172 | 0.8923 | 23.1 | 78.5 | 60.4 | 785.6 |
| 10 | 0.08703 | 0.09561 | 0.8993 | 23.1 | 78.4 | 60.4 | 794.6 |
| 11 | 0.08516 | 0.09590 | 0.8980 | 23.2 | 78.6 | 60.4 | 803.9 |
| 12 | 0.08413 | 0.10063 | 0.8950 | 23.1 | 78.5 | 60.4 | 814.5 |
| 13 | 0.08334 | 0.10008 | 0.8952 | 23.1 | 78.4 | 60.4 | 825.0 |

## Final metrics

```json
{
  "best_val_kl": 0.09560901792368451,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.09560893616321657,
    "MAE": 0.016217900659776296,
    "MSE": 0.0007407939845573193,
    "RMSE": 0.027217530831383643,
    "SpearmanR": 0.8992912013523261,
    "Wasserstein": 0.6894693827595917,
    "KSstat": 0.34304708349218455,
    "KL_batchmean_rows": 0.09560901792368451
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09011836405872017,
    "MAE": 0.015619540340569253,
    "MSE": 0.000717236011410895,
    "RMSE": 0.02678126231922041,
    "SpearmanR": 0.9111149610165217,
    "Wasserstein": 0.6338826815910665,
    "KSstat": 0.36208905789990187,
    "KL_batchmean_rows": 0.09011844610676564
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.09561 at epoch 10; test KL 0.09012, test Spearman 0.9111.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.09561** (Sp 0.8993, MAE 0.01622) at epoch 10 of 13 run; test KL **0.09012** (Sp 0.9111, MAE 0.01562, Wasserstein 0.6339, KS 0.3621); seed 42; input dim 9 (nohic).
* group mESC/nohic over seeds [42, 43, 44]: val KL 0.10056 ± 0.00665, test KL 0.09108 ± 0.00354 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.03x, test 2.33x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
