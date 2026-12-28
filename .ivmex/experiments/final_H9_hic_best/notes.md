# Run final_H9_hic_best

- **created_at:** 2026-12-22T02:36:50+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H9 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H9, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H9_genomic_hic.csv` (sha256 `be297734740ab63b52189822fbef0e2c0858aa7bea565b90a0ed82f9b0de3064`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/H9_intra_cell_line_model.pth` (hidden=128, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18365 | 0.08963 | 0.9124 | 31.6 | 87.0 | 65.7 | 631.5 |
| 2 | 0.09286 | 0.08081 | 0.9202 | 31.4 | 86.4 | 65.5 | 701.1 |
| 3 | 0.08566 | 0.07641 | 0.9218 | 31.5 | 86.8 | 65.5 | 720.2 |
| 4 | 0.08170 | 0.07746 | 0.9220 | 31.5 | 86.7 | 65.5 | 743.4 |
| 5 | 0.07899 | 0.07411 | 0.9224 | 31.5 | 86.9 | 65.5 | 763.3 |
| 6 | 0.07691 | 0.07313 | 0.9228 | 31.5 | 86.9 | 65.5 | 786.9 |
| 7 | 0.07455 | 0.07477 | 0.9239 | 31.6 | 87.0 | 65.5 | 799.1 |
| 8 | 0.07318 | 0.07198 | 0.9242 | 31.6 | 87.0 | 65.5 | 810.0 |
| 9 | 0.07224 | 0.07367 | 0.9243 | 31.6 | 87.0 | 65.5 | 834.4 |
| 10 | 0.07052 | 0.07102 | 0.9256 | 31.7 | 87.2 | 65.5 | 848.6 |
| 11 | 0.06968 | 0.07476 | 0.9236 | 31.6 | 87.0 | 65.5 | 860.0 |
| 12 | 0.06851 | 0.07526 | 0.9241 | 31.7 | 87.2 | 65.5 | 871.0 |
| 13 | 0.06776 | 0.07409 | 0.9229 | 31.7 | 87.2 | 65.5 | 882.5 |

## Final metrics

```json
{
  "best_val_kl": 0.07101908421588449,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.07101899957057156,
    "MAE": 0.013810605492390916,
    "MSE": 0.0005372238765521763,
    "RMSE": 0.023178090442315915,
    "SpearmanR": 0.9255524802032216,
    "Wasserstein": 0.5604090761561872,
    "KSstat": 0.3432590634441088,
    "KL_batchmean_rows": 0.07101908421588449
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.10739739207203626,
    "MAE": 0.017304478389655466,
    "MSE": 0.0008686130930217061,
    "RMSE": 0.029472242755204534,
    "SpearmanR": 0.8959138281860003,
    "Wasserstein": 0.715747765159925,
    "KSstat": 0.3619647790055249,
    "KL_batchmean_rows": 0.10739747397807421
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07102 at epoch 10; test KL 0.10740, test Spearman 0.8959.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07102** (Sp 0.9256, MAE 0.01381) at epoch 10 of 13 run; test KL **0.10740** (Sp 0.8959, MAE 0.01730, Wasserstein 0.7157, KS 0.3620); seed 42; input dim 10 (hic).
* group H9/hic over seeds [42, 43, 44]: val KL 0.07130 ± 0.00171, test KL 0.10453 ± 0.00273 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.62x, test 1.77x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
