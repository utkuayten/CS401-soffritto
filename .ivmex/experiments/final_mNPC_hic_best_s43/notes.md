# Run final_mNPC_hic_best_s43

- **created_at:** 2026-12-22T04:19:50+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.16639 | 0.10428 | 0.8838 | 23.1 | 78.5 | 60.0 | 616.2 |
| 2 | 0.09207 | 0.08066 | 0.9040 | 22.8 | 77.4 | 60.0 | 697.4 |
| 3 | 0.08306 | 0.07985 | 0.9075 | 22.9 | 77.7 | 60.0 | 707.6 |
| 4 | 0.07891 | 0.07843 | 0.9056 | 23.0 | 77.9 | 60.0 | 716.8 |
| 5 | 0.07563 | 0.07955 | 0.9076 | 23.0 | 77.9 | 60.0 | 737.7 |
| 6 | 0.07328 | 0.08887 | 0.8983 | 23.0 | 78.1 | 60.0 | 748.8 |
| 7 | 0.07144 | 0.07804 | 0.9110 | 23.0 | 77.9 | 60.0 | 758.1 |
| 8 | 0.06961 | 0.08998 | 0.8997 | 23.0 | 78.0 | 60.0 | 767.3 |
| 9 | 0.06813 | 0.08269 | 0.9036 | 23.0 | 78.1 | 60.0 | 776.1 |
| 10 | 0.06700 | 0.09422 | 0.8935 | 23.0 | 77.9 | 60.0 | 785.1 |

## Final metrics

```json
{
  "best_val_kl": 0.07803860285152155,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.07803851804990627,
    "MAE": 0.014534435730855886,
    "MSE": 0.0005393992204468234,
    "RMSE": 0.023224969762021725,
    "SpearmanR": 0.9110071609730417,
    "Wasserstein": 0.6349163891291953,
    "KSstat": 0.31971978650400307,
    "KL_batchmean_rows": 0.07803860285152155
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08098332885800236,
    "MAE": 0.014852563776228487,
    "MSE": 0.0005424278715108345,
    "RMSE": 0.023290080968318562,
    "SpearmanR": 0.9093094676148006,
    "Wasserstein": 0.6460915605085704,
    "KSstat": 0.33316977428851813,
    "KL_batchmean_rows": 0.08098341157555697
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_hic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07804 at epoch 7; test KL 0.08098, test Spearman 0.9093.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07804** (Sp 0.9110, MAE 0.01453) at epoch 7 of 10 run; test KL **0.08098** (Sp 0.9093, MAE 0.01485, Wasserstein 0.6461, KS 0.3332); seed 43; input dim 10 (hic).
* group mNPC/hic over seeds [42, 43, 44]: val KL 0.07828 ± 0.00041, test KL 0.08136 ± 0.00088 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mNPC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00058, -0.00335, -0.00628] (mean -0.00340); test Δ per seed [0.0092, 0.00304, -0.00034] (mean +0.00396). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.05116, chr9 KL 0.05115. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.53x, test 1.58x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
