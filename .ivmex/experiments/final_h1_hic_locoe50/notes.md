# Run final_h1_hic_locoe50

- **created_at:** 2026-12-22T03:17:13+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15222 | 0.08348 | 0.8941 | 29.3 | 80.8 | 61.1 | 633.1 |
| 2 | 0.07406 | 0.06884 | 0.9112 | 29.1 | 80.1 | 60.9 | 695.1 |
| 3 | 0.06645 | 0.06579 | 0.9127 | 29.1 | 80.3 | 60.9 | 713.9 |
| 4 | 0.06303 | 0.06515 | 0.9161 | 29.2 | 80.4 | 60.9 | 724.8 |
| 5 | 0.06099 | 0.06152 | 0.9183 | 29.2 | 80.5 | 60.9 | 771.7 |
| 6 | 0.05895 | 0.06238 | 0.9201 | 29.3 | 80.6 | 60.9 | 792.3 |
| 7 | 0.05794 | 0.06200 | 0.9196 | 29.3 | 80.7 | 60.9 | 804.7 |
| 8 | 0.05703 | 0.06218 | 0.9186 | 29.2 | 80.6 | 60.9 | 815.5 |

## Final metrics

```json
{
  "best_val_kl": 0.06152355080284741,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.06152346620687587,
    "MAE": 0.012935855049491176,
    "MSE": 0.0004101279306423151,
    "RMSE": 0.02025161550697413,
    "SpearmanR": 0.9183196740372735,
    "Wasserstein": 0.564134544136593,
    "KSstat": 0.30320996978851966,
    "KL_batchmean_rows": 0.06152355080284741
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06591575029187466,
    "MAE": 0.012953054977990474,
    "MSE": 0.0004199642071069161,
    "RMSE": 0.020493028256139113,
    "SpearmanR": 0.8994716909536373,
    "Wasserstein": 0.571659928978551,
    "KSstat": 0.29647214548802947,
    "KL_batchmean_rows": 0.06591583549647041
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_locoe50/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06152 at epoch 5; test KL 0.06592, test Spearman 0.8995.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06152** (Sp 0.9183, MAE 0.01294) at epoch 5 of 8 run; test KL **0.06592** (Sp 0.8995, MAE 0.01295, Wasserstein 0.5717, KS 0.2965); seed 42; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.67x, test 1.70x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
