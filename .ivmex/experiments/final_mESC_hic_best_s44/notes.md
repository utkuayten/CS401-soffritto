# Run final_mESC_hic_best_s44

- **created_at:** 2026-12-22T05:08:21+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.22541 | 0.12830 | 0.8715 | 23.2 | 78.7 | 60.5 | 619.7 |
| 2 | 0.11703 | 0.11820 | 0.8805 | 23.0 | 77.9 | 60.4 | 684.2 |
| 3 | 0.10558 | 0.11408 | 0.8800 | 23.0 | 78.1 | 60.4 | 710.1 |
| 4 | 0.09920 | 0.11700 | 0.8786 | 23.1 | 78.2 | 60.4 | 721.9 |
| 5 | 0.09535 | 0.11136 | 0.8836 | 23.1 | 78.3 | 60.4 | 730.5 |
| 6 | 0.09269 | 0.11080 | 0.8834 | 23.2 | 78.5 | 60.4 | 740.0 |
| 7 | 0.09032 | 0.10142 | 0.8923 | 23.1 | 78.3 | 60.4 | 759.5 |
| 8 | 0.08779 | 0.10174 | 0.8936 | 23.1 | 78.3 | 60.4 | 773.8 |
| 9 | 0.08644 | 0.10648 | 0.8884 | 23.1 | 78.5 | 60.4 | 782.9 |
| 10 | 0.08496 | 0.09861 | 0.8975 | 23.2 | 78.5 | 60.4 | 791.8 |
| 11 | 0.08353 | 0.10150 | 0.8934 | 23.1 | 78.5 | 60.4 | 801.0 |
| 12 | 0.08262 | 0.09833 | 0.8963 | 23.2 | 78.6 | 60.4 | 815.0 |
| 13 | 0.08101 | 0.10390 | 0.8915 | 23.2 | 78.6 | 60.4 | 824.7 |
| 14 | 0.07975 | 0.09840 | 0.9001 | 23.2 | 78.7 | 60.4 | 833.3 |
| 15 | 0.07860 | 0.10392 | 0.8910 | 23.2 | 78.7 | 60.4 | 842.2 |

## Final metrics

```json
{
  "best_val_kl": 0.09832856421519726,
  "best_epoch": 12,
  "epochs_run": 15,
  "val": {
    "KL": 0.09832848420252344,
    "MAE": 0.016494602292062573,
    "MSE": 0.0007738675453077234,
    "RMSE": 0.02781847489183624,
    "SpearmanR": 0.8962749537812931,
    "Wasserstein": 0.69673983535661,
    "KSstat": 0.34042603888677087,
    "KL_batchmean_rows": 0.09832856421519726
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08619438353954133,
    "MAE": 0.01528388293335802,
    "MSE": 0.000674409777638631,
    "RMSE": 0.02596940079475518,
    "SpearmanR": 0.9117945966908574,
    "Wasserstein": 0.6254027116722253,
    "KSstat": 0.359881010794897,
    "KL_batchmean_rows": 0.08619446422213778
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_hic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.09833 at epoch 12; test KL 0.08619, test Spearman 0.9118.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.09833** (Sp 0.8963, MAE 0.01649) at epoch 12 of 15 run; test KL **0.08619** (Sp 0.9118, MAE 0.01528, Wasserstein 0.6254, KS 0.3599); seed 44; input dim 10 (hic).
* group mESC/hic over seeds [42, 43, 44]: val KL 0.09885 ± 0.00193, test KL 0.08709 ± 0.00088 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.09x, test 2.22x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
