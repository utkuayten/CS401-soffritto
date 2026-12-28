# Run final_H9_nohic_best

- **created_at:** 2026-12-22T02:55:00+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17945 | 0.09465 | 0.9101 | 31.6 | 87.1 | 65.7 | 627.0 |
| 2 | 0.09709 | 0.08497 | 0.9192 | 31.3 | 86.4 | 65.5 | 706.5 |
| 3 | 0.08910 | 0.07866 | 0.9217 | 31.4 | 86.6 | 65.5 | 737.3 |
| 4 | 0.08519 | 0.08057 | 0.9213 | 31.5 | 86.7 | 65.5 | 751.7 |
| 5 | 0.08286 | 0.07968 | 0.9195 | 31.5 | 86.8 | 65.5 | 765.3 |
| 6 | 0.08040 | 0.07799 | 0.9209 | 31.5 | 86.9 | 65.5 | 784.9 |
| 7 | 0.07881 | 0.08249 | 0.9206 | 31.6 | 87.0 | 65.5 | 798.9 |
| 8 | 0.07741 | 0.07759 | 0.9217 | 31.5 | 86.9 | 65.5 | 810.2 |
| 9 | 0.07611 | 0.07904 | 0.9214 | 31.5 | 86.8 | 65.5 | 821.3 |
| 10 | 0.07474 | 0.07307 | 0.9253 | 31.6 | 87.1 | 65.5 | 832.5 |
| 11 | 0.07325 | 0.07758 | 0.9235 | 31.6 | 87.0 | 65.5 | 845.0 |
| 12 | 0.07231 | 0.07905 | 0.9223 | 31.6 | 87.1 | 65.5 | 855.8 |
| 13 | 0.07122 | 0.07816 | 0.9222 | 31.6 | 87.1 | 65.5 | 867.4 |

## Final metrics

```json
{
  "best_val_kl": 0.07306769131893838,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.07306760605621336,
    "MAE": 0.01393073292118186,
    "MSE": 0.0005418388714713087,
    "RMSE": 0.023277432664950592,
    "SpearmanR": 0.9253474685635218,
    "Wasserstein": 0.5649284467172027,
    "KSstat": 0.3433534743202417,
    "KL_batchmean_rows": 0.07306769131893838
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.09296963561455318,
    "MAE": 0.01572371934502524,
    "MSE": 0.0007190925682429193,
    "RMSE": 0.026815901406496093,
    "SpearmanR": 0.9034721825508346,
    "Wasserstein": 0.6413343894292544,
    "KSstat": 0.36104396869244937,
    "KL_batchmean_rows": 0.09296971965670366
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_nohic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07307 at epoch 10; test KL 0.09297, test Spearman 0.9035.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07307** (Sp 0.9253, MAE 0.01393) at epoch 10 of 13 run; test KL **0.09297** (Sp 0.9035, MAE 0.01572, Wasserstein 0.6413, KS 0.3610); seed 42; input dim 9 (nohic).
* group H9/nohic over seeds [42, 43, 44]: val KL 0.07247 ± 0.00131, test KL 0.09290 ± 0.00006 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.67x, test 1.53x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
