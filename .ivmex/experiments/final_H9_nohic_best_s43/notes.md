# Run final_H9_nohic_best_s43

- **created_at:** 2026-12-22T03:50:41+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H9 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H9, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/H9_genomic.csv` (sha256 `f5de2d1e8b351614cd5ca36fe86b88e47491a5d0afc0dd7a83152fb3fbef0fef`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/H9_intra_cell_line_model.pth` (hidden=128, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.19013 | 0.09815 | 0.9077 | 31.7 | 87.4 | 65.7 | 627.2 |
| 2 | 0.09947 | 0.09554 | 0.9115 | 31.4 | 86.6 | 65.5 | 700.4 |
| 3 | 0.09015 | 0.08799 | 0.9149 | 31.5 | 86.7 | 65.5 | 732.3 |
| 4 | 0.08612 | 0.07810 | 0.9212 | 31.5 | 86.8 | 65.5 | 742.8 |
| 5 | 0.08315 | 0.07887 | 0.9217 | 31.5 | 86.9 | 65.5 | 775.7 |
| 6 | 0.08107 | 0.07337 | 0.9241 | 31.6 | 86.9 | 65.5 | 786.5 |
| 7 | 0.07978 | 0.08067 | 0.9212 | 31.6 | 87.0 | 65.5 | 797.8 |
| 8 | 0.07787 | 0.07446 | 0.9239 | 31.6 | 87.2 | 65.5 | 808.9 |
| 9 | 0.07626 | 0.07551 | 0.9235 | 31.6 | 87.1 | 65.5 | 820.1 |

## Final metrics

```json
{
  "best_val_kl": 0.07336915266837958,
  "best_epoch": 6,
  "epochs_run": 9,
  "val": {
    "KL": 0.0733690672907084,
    "MAE": 0.014089479663581832,
    "MSE": 0.0005510905801526621,
    "RMSE": 0.023475318531441955,
    "SpearmanR": 0.9240532981581489,
    "Wasserstein": 0.5686257919413857,
    "KSstat": 0.34575151057401815,
    "KL_batchmean_rows": 0.07336915266837958
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09287096904196095,
    "MAE": 0.015784688958165018,
    "MSE": 0.0006987889947301855,
    "RMSE": 0.02643461735547132,
    "SpearmanR": 0.9016354441099116,
    "Wasserstein": 0.6469113076929788,
    "KSstat": 0.3647847605893186,
    "KL_batchmean_rows": 0.09287105234507917
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07337 at epoch 6; test KL 0.09287, test Spearman 0.9016.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07337** (Sp 0.9241, MAE 0.01409) at epoch 6 of 9 run; test KL **0.09287** (Sp 0.9016, MAE 0.01578, Wasserstein 0.6469, KS 0.3648); seed 43; input dim 9 (nohic).
* group H9/nohic over seeds [42, 43, 44]: val KL 0.07247 ± 0.00131, test KL 0.09290 ± 0.00006 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.68x, test 1.53x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
