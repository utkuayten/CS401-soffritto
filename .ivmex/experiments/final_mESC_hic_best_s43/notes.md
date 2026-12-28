# Run final_mESC_hic_best_s43

- **created_at:** 2026-12-22T04:09:17+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.23426 | 0.13278 | 0.8684 | 23.2 | 78.8 | 60.5 | 612.7 |
| 2 | 0.11951 | 0.11862 | 0.8776 | 22.9 | 77.8 | 60.4 | 694.2 |
| 3 | 0.10659 | 0.10873 | 0.8854 | 23.0 | 78.0 | 60.4 | 703.6 |
| 4 | 0.09874 | 0.10498 | 0.8925 | 23.1 | 78.2 | 60.4 | 714.5 |
| 5 | 0.09502 | 0.11774 | 0.8779 | 23.1 | 78.2 | 60.4 | 724.2 |
| 6 | 0.09239 | 0.10194 | 0.8922 | 23.1 | 78.3 | 60.4 | 733.1 |
| 7 | 0.08917 | 0.10365 | 0.8913 | 23.1 | 78.2 | 60.4 | 747.8 |
| 8 | 0.08711 | 0.10368 | 0.8908 | 23.1 | 78.4 | 60.4 | 757.0 |
| 9 | 0.08617 | 0.09966 | 0.8938 | 23.1 | 78.3 | 60.4 | 765.6 |
| 10 | 0.08462 | 0.11151 | 0.8854 | 23.1 | 78.4 | 60.4 | 775.3 |
| 11 | 0.08292 | 0.10573 | 0.8900 | 23.2 | 78.5 | 60.4 | 783.8 |
| 12 | 0.08218 | 0.09724 | 0.8974 | 23.1 | 78.4 | 60.4 | 792.9 |
| 13 | 0.08071 | 0.10385 | 0.8919 | 23.1 | 78.3 | 60.4 | 802.5 |
| 14 | 0.07891 | 0.10048 | 0.8965 | 23.2 | 78.6 | 60.4 | 811.9 |
| 15 | 0.07824 | 0.10770 | 0.8875 | 23.2 | 78.7 | 60.4 | 821.0 |

## Final metrics

```json
{
  "best_val_kl": 0.0972403232895869,
  "best_epoch": 12,
  "epochs_run": 15,
  "val": {
    "KL": 0.09724024287614493,
    "MAE": 0.01628417704463192,
    "MSE": 0.0007571587923213412,
    "RMSE": 0.02751651853562404,
    "SpearmanR": 0.8974253508615572,
    "Wasserstein": 0.6929713135131943,
    "KSstat": 0.3424037361799466,
    "KL_batchmean_rows": 0.0972403232895869
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08710583564235548,
    "MAE": 0.015229502589554144,
    "MSE": 0.0006828802712407626,
    "RMSE": 0.02613197794352281,
    "SpearmanR": 0.9113936851497174,
    "Wasserstein": 0.618165536031303,
    "KSstat": 0.360463689892051,
    "KL_batchmean_rows": 0.08710591692451874
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.09724 at epoch 12; test KL 0.08711, test Spearman 0.9114.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.09724** (Sp 0.8974, MAE 0.01628) at epoch 12 of 15 run; test KL **0.08711** (Sp 0.9114, MAE 0.01523, Wasserstein 0.6182, KS 0.3605); seed 43; input dim 10 (hic).
* group mESC/hic over seeds [42, 43, 44]: val KL 0.09885 ± 0.00193, test KL 0.08709 ± 0.00088 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.07x, test 2.25x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
