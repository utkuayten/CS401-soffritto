# Run final_H9_nohic_best_s44

- **created_at:** 2026-12-22T04:50:16+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18812 | 0.09447 | 0.9102 | 31.8 | 87.5 | 65.7 | 629.2 |
| 2 | 0.09878 | 0.08320 | 0.9189 | 31.5 | 86.8 | 65.5 | 711.2 |
| 3 | 0.08992 | 0.07869 | 0.9208 | 31.5 | 86.8 | 65.5 | 732.2 |
| 4 | 0.08545 | 0.07625 | 0.9222 | 31.6 | 87.0 | 65.5 | 746.6 |
| 5 | 0.08248 | 0.07457 | 0.9230 | 31.6 | 86.9 | 65.5 | 764.4 |
| 6 | 0.08013 | 0.07576 | 0.9230 | 31.6 | 87.0 | 65.5 | 779.3 |
| 7 | 0.07846 | 0.07415 | 0.9243 | 31.6 | 87.2 | 65.5 | 793.4 |
| 8 | 0.07711 | 0.07683 | 0.9217 | 31.6 | 87.0 | 65.5 | 806.7 |
| 9 | 0.07583 | 0.07220 | 0.9250 | 31.6 | 87.0 | 65.5 | 820.0 |
| 10 | 0.07449 | 0.07096 | 0.9253 | 31.6 | 87.2 | 65.5 | 851.9 |
| 11 | 0.07361 | 0.07116 | 0.9258 | 31.6 | 87.1 | 65.5 | 864.7 |
| 12 | 0.07197 | 0.07337 | 0.9247 | 31.6 | 87.1 | 65.5 | 875.9 |
| 13 | 0.07125 | 0.07607 | 0.9241 | 31.6 | 87.1 | 65.5 | 887.2 |

## Final metrics

```json
{
  "best_val_kl": 0.0709648689834733,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.07096478445748218,
    "MAE": 0.014025717481647309,
    "MSE": 0.0005296503551693095,
    "RMSE": 0.023014133813144252,
    "SpearmanR": 0.9253451256106197,
    "Wasserstein": 0.5635114540479921,
    "KSstat": 0.3456948640483384,
    "KL_batchmean_rows": 0.0709648689834733
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09285860953188996,
    "MAE": 0.01597295045968405,
    "MSE": 0.0007107512244814175,
    "RMSE": 0.02665991793838491,
    "SpearmanR": 0.9018508890079434,
    "Wasserstein": 0.6544493882424691,
    "KSstat": 0.3638063996316759,
    "KL_batchmean_rows": 0.0928586934372426
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07096 at epoch 10; test KL 0.09286, test Spearman 0.9019.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07096** (Sp 0.9253, MAE 0.01403) at epoch 10 of 13 run; test KL **0.09286** (Sp 0.9019, MAE 0.01597, Wasserstein 0.6544, KS 0.3638); seed 44; input dim 9 (nohic).
* group H9/nohic over seeds [42, 43, 44]: val KL 0.07247 ± 0.00131, test KL 0.09290 ± 0.00006 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.62x, test 1.53x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
