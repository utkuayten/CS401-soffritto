# Run final_mESC_hic_best

- **created_at:** 2026-12-22T02:44:57+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mESC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mESC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/mESC_genomic_hic.csv` (sha256 `56c3d226675c9c55b9931e37e4099be67fba52c8776d0722a5406fcf5a02d9e2`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mESC_intra_cell_line_model.pth` (hidden=32, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.22723 | 0.14286 | 0.8636 | 23.2 | 78.6 | 60.5 | 618.1 |
| 2 | 0.11771 | 0.11349 | 0.8842 | 22.9 | 77.7 | 60.4 | 699.6 |
| 3 | 0.10648 | 0.10873 | 0.8874 | 23.0 | 78.0 | 60.4 | 710.0 |
| 4 | 0.09986 | 0.11808 | 0.8797 | 23.0 | 78.0 | 60.4 | 719.9 |
| 5 | 0.09562 | 0.10332 | 0.8920 | 23.1 | 78.3 | 60.4 | 728.6 |
| 6 | 0.09254 | 0.10099 | 0.8925 | 23.1 | 78.3 | 60.4 | 738.0 |
| 7 | 0.09076 | 0.10306 | 0.8916 | 23.1 | 78.3 | 60.4 | 765.8 |
| 8 | 0.08862 | 0.10148 | 0.8933 | 23.1 | 78.4 | 60.4 | 777.0 |
| 9 | 0.08619 | 0.10134 | 0.8935 | 23.1 | 78.5 | 60.4 | 785.9 |

## Final metrics

```json
{
  "best_val_kl": 0.1009865132534363,
  "best_epoch": 6,
  "epochs_run": 9,
  "val": {
    "KL": 0.10098643447530947,
    "MAE": 0.016718563601220163,
    "MSE": 0.0007887091264906457,
    "RMSE": 0.028083965647512206,
    "SpearmanR": 0.8924993513253732,
    "Wasserstein": 0.7102108185405888,
    "KSstat": 0.3479079298513153,
    "KL_batchmean_rows": 0.1009865132534363
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.0879613738629328,
    "MAE": 0.015615444163798587,
    "MSE": 0.0006984144026342272,
    "RMSE": 0.026427531149054148,
    "SpearmanR": 0.9088828152859731,
    "Wasserstein": 0.6377677782532128,
    "KSstat": 0.36583047105004907,
    "KL_batchmean_rows": 0.08796145590762512
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10099 at epoch 6; test KL 0.08796, test Spearman 0.9089.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10099** (Sp 0.8925, MAE 0.01672) at epoch 6 of 9 run; test KL **0.08796** (Sp 0.9089, MAE 0.01562, Wasserstein 0.6378, KS 0.3658); seed 42; input dim 10 (hic).
* group mESC/hic over seeds [42, 43, 44]: val KL 0.09885 ± 0.00193, test KL 0.08709 ± 0.00088 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.15x, test 2.27x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
