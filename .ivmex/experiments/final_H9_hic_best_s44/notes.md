# Run final_H9_hic_best_s44

- **created_at:** 2026-12-22T04:42:47+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18780 | 0.09545 | 0.9099 | 30.9 | 85.2 | 65.7 | 633.4 |
| 2 | 0.09676 | 0.08182 | 0.9197 | 31.1 | 85.6 | 65.5 | 705.8 |
| 3 | 0.08764 | 0.07699 | 0.9212 | 31.2 | 86.0 | 65.5 | 718.1 |
| 4 | 0.08316 | 0.07351 | 0.9233 | 31.3 | 86.3 | 65.5 | 751.0 |
| 5 | 0.07993 | 0.07287 | 0.9236 | 31.4 | 86.6 | 65.5 | 775.9 |
| 6 | 0.07800 | 0.07577 | 0.9228 | 31.5 | 86.6 | 65.5 | 803.5 |
| 7 | 0.07579 | 0.06976 | 0.9247 | 31.5 | 86.8 | 65.5 | 814.7 |
| 8 | 0.07461 | 0.07613 | 0.9225 | 31.5 | 86.8 | 65.5 | 825.7 |
| 9 | 0.07316 | 0.06976 | 0.9254 | 31.5 | 86.9 | 65.5 | 836.8 |
| 10 | 0.07197 | 0.06975 | 0.9250 | 31.6 | 87.0 | 65.5 | 848.0 |
| 11 | 0.07028 | 0.07083 | 0.9252 | 31.5 | 86.9 | 65.5 | 864.5 |
| 12 | 0.06903 | 0.07073 | 0.9248 | 31.6 | 86.9 | 65.5 | 875.6 |
| 13 | 0.06838 | 0.07322 | 0.9243 | 31.5 | 86.8 | 65.5 | 887.1 |

## Final metrics

```json
{
  "best_val_kl": 0.06975041847574746,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.06975033568292026,
    "MAE": 0.014074275087160212,
    "MSE": 0.0005298749669156385,
    "RMSE": 0.023019013161203035,
    "SpearmanR": 0.925003396159453,
    "Wasserstein": 0.563032166003815,
    "KSstat": 0.3452228096676737,
    "KL_batchmean_rows": 0.06975041847574746
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.10422544389837997,
    "MAE": 0.016973091452124788,
    "MSE": 0.0008077976999279538,
    "RMSE": 0.028421782138492894,
    "SpearmanR": 0.8952720743185272,
    "Wasserstein": 0.706240416277216,
    "KSstat": 0.3645833333333333,
    "KL_batchmean_rows": 0.10422552883295723
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06975 at epoch 10; test KL 0.10423, test Spearman 0.8953.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06975** (Sp 0.9250, MAE 0.01407) at epoch 10 of 13 run; test KL **0.10423** (Sp 0.8953, MAE 0.01697, Wasserstein 0.7062, KS 0.3646); seed 44; input dim 10 (hic).
* group H9/hic over seeds [42, 43, 44]: val KL 0.07130 ± 0.00171, test KL 0.10453 ± 0.00273 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.59x, test 1.71x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
