# Run final_mESC_nohic_best_s44

- **created_at:** 2026-12-22T05:10:56+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.23132 | 0.12558 | 0.8739 | 23.2 | 78.8 | 60.4 | 624.8 |
| 2 | 0.11599 | 0.11857 | 0.8813 | 23.0 | 77.8 | 60.4 | 693.8 |
| 3 | 0.10484 | 0.10812 | 0.8842 | 23.0 | 78.0 | 60.4 | 705.0 |
| 4 | 0.09827 | 0.11417 | 0.8807 | 23.0 | 77.9 | 60.4 | 723.9 |
| 5 | 0.09568 | 0.11254 | 0.8828 | 23.1 | 78.2 | 60.4 | 732.7 |
| 6 | 0.09274 | 0.11449 | 0.8795 | 23.0 | 78.1 | 60.4 | 741.7 |

## Final metrics

```json
{
  "best_val_kl": 0.10811697795924638,
  "best_epoch": 3,
  "epochs_run": 6,
  "val": {
    "KL": 0.10811689979357181,
    "MAE": 0.017607400237255016,
    "MSE": 0.0008416907335917723,
    "RMSE": 0.029011906755533532,
    "SpearmanR": 0.88422063902704,
    "Wasserstein": 0.7422621203826649,
    "KSstat": 0.3532929851315288,
    "KL_batchmean_rows": 0.10811697795924638
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09501002630253912,
    "MAE": 0.01637094402976691,
    "MSE": 0.0007497747734677382,
    "RMSE": 0.027382015511421692,
    "SpearmanR": 0.9069050257205038,
    "Wasserstein": 0.6695253082011781,
    "KSstat": 0.3692652109911678,
    "KL_batchmean_rows": 0.09501010817096324
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10812 at epoch 3; test KL 0.09501, test Spearman 0.9069.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10812** (Sp 0.8842, MAE 0.01761) at epoch 3 of 6 run; test KL **0.09501** (Sp 0.9069, MAE 0.01637, Wasserstein 0.6695, KS 0.3693); seed 44; input dim 9 (nohic).
* group mESC/nohic over seeds [42, 43, 44]: val KL 0.10056 ± 0.00665, test KL 0.09108 ± 0.00354 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.30x, test 2.45x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
