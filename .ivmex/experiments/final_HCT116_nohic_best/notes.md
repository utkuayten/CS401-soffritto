# Run final_HCT116_nohic_best

- **created_at:** 2026-12-22T02:59:18+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for HCT116 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: HCT116, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/HCT116_genomic.csv` (sha256 `c340ce2435e9f7be757cc672efec7bc6974b7a138bac99de66546689da1ee627`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/HCT116_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18027 | 0.12889 | 0.8976 | 29.4 | 80.9 | 61.0 | 626.0 |
| 2 | 0.09236 | 0.11346 | 0.9051 | 29.1 | 80.2 | 60.9 | 698.6 |
| 3 | 0.08313 | 0.10483 | 0.9049 | 29.1 | 80.3 | 60.9 | 709.5 |
| 4 | 0.07823 | 0.10582 | 0.9094 | 29.2 | 80.4 | 60.9 | 733.8 |
| 5 | 0.07492 | 0.10305 | 0.9113 | 29.3 | 80.7 | 60.9 | 745.3 |
| 6 | 0.07233 | 0.10602 | 0.9106 | 29.2 | 80.5 | 60.9 | 759.2 |
| 7 | 0.07061 | 0.10341 | 0.9119 | 29.3 | 80.8 | 60.9 | 789.3 |
| 8 | 0.06877 | 0.10941 | 0.9122 | 29.3 | 80.7 | 60.9 | 803.9 |

## Final metrics

```json
{
  "best_val_kl": 0.10305367411099947,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.10305358924566121,
    "MAE": 0.012947526606264236,
    "MSE": 0.0006745016307051144,
    "RMSE": 0.02597116922098646,
    "SpearmanR": 0.9113334152851384,
    "Wasserstein": 0.5199392541335804,
    "KSstat": 0.4016923076923077,
    "KL_batchmean_rows": 0.10305367411099947
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06420138240167646,
    "MAE": 0.011859273689707012,
    "MSE": 0.0004395843385069448,
    "RMSE": 0.020966266680240066,
    "SpearmanR": 0.9060407445323848,
    "Wasserstein": 0.45104354846602007,
    "KSstat": 0.4449884792626728,
    "KL_batchmean_rows": 0.06420146111519107
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10305 at epoch 5; test KL 0.06420, test Spearman 0.9060.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10305** (Sp 0.9113, MAE 0.01295) at epoch 5 of 8 run; test KL **0.06420** (Sp 0.9060, MAE 0.01186, Wasserstein 0.4510, KS 0.4450); seed 42; input dim 9 (nohic).
* group HCT116/nohic over seeds [42, 43, 44]: val KL 0.10330 ± 0.00096, test KL 0.06337 ± 0.00095 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.62x, test 1.27x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
