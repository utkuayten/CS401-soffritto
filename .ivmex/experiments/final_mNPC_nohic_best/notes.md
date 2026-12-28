# Run final_mNPC_nohic_best

- **created_at:** 2026-12-22T03:08:35+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17174 | 0.09960 | 0.8860 | 23.1 | 78.3 | 60.0 | 623.9 |
| 2 | 0.09473 | 0.08408 | 0.9024 | 22.9 | 77.5 | 60.0 | 687.9 |
| 3 | 0.08695 | 0.08144 | 0.9061 | 22.9 | 77.6 | 60.0 | 704.7 |
| 4 | 0.08240 | 0.08167 | 0.9065 | 22.9 | 77.6 | 60.0 | 714.6 |
| 5 | 0.07968 | 0.09229 | 0.8957 | 23.0 | 77.8 | 60.0 | 725.4 |
| 6 | 0.07821 | 0.07862 | 0.9081 | 23.0 | 77.9 | 60.0 | 734.4 |
| 7 | 0.07525 | 0.08475 | 0.9039 | 23.0 | 77.8 | 60.0 | 760.2 |
| 8 | 0.07350 | 0.07869 | 0.9096 | 23.0 | 77.9 | 60.0 | 768.8 |
| 9 | 0.07272 | 0.08313 | 0.9048 | 23.0 | 78.1 | 60.0 | 777.6 |

## Final metrics

```json
{
  "best_val_kl": 0.07861543710659898,
  "best_epoch": 6,
  "epochs_run": 9,
  "val": {
    "KL": 0.07861535127931318,
    "MAE": 0.014837322042811464,
    "MSE": 0.0005305238802111834,
    "RMSE": 0.023033104007301825,
    "SpearmanR": 0.9081467964606421,
    "Wasserstein": 0.6512535318023039,
    "KSstat": 0.3245091498284407,
    "KL_batchmean_rows": 0.07861543710659898
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.07317086419417826,
    "MAE": 0.01432995515392934,
    "MSE": 0.0004905863525170421,
    "RMSE": 0.022149184014700004,
    "SpearmanR": 0.9158740718337433,
    "Wasserstein": 0.6065271101814178,
    "KSstat": 0.33556182531894013,
    "KL_batchmean_rows": 0.07317094713946672
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mNPC_nohic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07862 at epoch 6; test KL 0.07317, test Spearman 0.9159.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07862** (Sp 0.9081, MAE 0.01484) at epoch 6 of 9 run; test KL **0.07317** (Sp 0.9159, MAE 0.01433, Wasserstein 0.6065, KS 0.3356); seed 42; input dim 9 (nohic).
* group mNPC/nohic over seeds [42, 43, 44]: val KL 0.08168 ± 0.00322, test KL 0.07740 ± 0.00398 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mNPC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00058, -0.00335, -0.00628] (mean -0.00340); test Δ per seed [0.0092, 0.00304, -0.00034] (mean +0.00396). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.05116, chr9 KL 0.05115. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.54x, test 1.43x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
