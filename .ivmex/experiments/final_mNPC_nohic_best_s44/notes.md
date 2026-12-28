# Run final_mNPC_nohic_best_s44

- **created_at:** 2026-12-22T05:16:03+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mNPC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mNPC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/mNPC_genomic.csv` (sha256 `7aa25f8d342a087e0880d1792e02f916e1e46e348f2c62ba38daa971aa45d86e`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mNPC_intra_cell_line_model.pth` (hidden=16, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17272 | 0.10557 | 0.8832 | 23.1 | 78.3 | 60.0 | 623.2 |
| 2 | 0.09679 | 0.09013 | 0.8985 | 22.8 | 77.2 | 60.0 | 682.5 |
| 3 | 0.08905 | 0.08503 | 0.9040 | 22.8 | 77.4 | 60.0 | 700.2 |
| 4 | 0.08440 | 0.08839 | 0.8985 | 22.9 | 77.6 | 60.0 | 731.3 |
| 5 | 0.08140 | 0.09000 | 0.8993 | 22.9 | 77.7 | 60.0 | 740.0 |
| 6 | 0.07906 | 0.09921 | 0.8910 | 22.9 | 77.7 | 60.0 | 748.6 |

## Final metrics

```json
{
  "best_val_kl": 0.08502980801971005,
  "best_epoch": 3,
  "epochs_run": 6,
  "val": {
    "KL": 0.08502972198910919,
    "MAE": 0.015341696984118984,
    "MSE": 0.000569718604026825,
    "RMSE": 0.023868778854956633,
    "SpearmanR": 0.9040244736605756,
    "Wasserstein": 0.6746131591659406,
    "KSstat": 0.3276544033549371,
    "KL_batchmean_rows": 0.08502980801971005
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08106993536247609,
    "MAE": 0.015057337711989586,
    "MSE": 0.0005376505321661126,
    "RMSE": 0.02318729247165595,
    "SpearmanR": 0.9077645146669242,
    "Wasserstein": 0.6454180049259817,
    "KSstat": 0.3399472522080471,
    "KL_batchmean_rows": 0.08107001999058597
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.08503 at epoch 3; test KL 0.08107, test Spearman 0.9078.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.08503** (Sp 0.9040, MAE 0.01534) at epoch 3 of 6 run; test KL **0.08107** (Sp 0.9078, MAE 0.01506, Wasserstein 0.6454, KS 0.3399); seed 44; input dim 9 (nohic).
* group mNPC/nohic over seeds [42, 43, 44]: val KL 0.08168 ± 0.00322, test KL 0.07740 ± 0.00398 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mNPC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00058, -0.00335, -0.00628] (mean -0.00340); test Δ per seed [0.0092, 0.00304, -0.00034] (mean +0.00396). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.05116, chr9 KL 0.05115. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.66x, test 1.59x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
