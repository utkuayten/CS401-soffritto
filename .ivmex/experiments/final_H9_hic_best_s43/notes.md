# Run final_H9_hic_best_s43

- **created_at:** 2026-12-22T03:45:28+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18399 | 0.09731 | 0.9085 | 31.7 | 87.3 | 65.7 | 631.3 |
| 2 | 0.09532 | 0.08528 | 0.9167 | 31.5 | 86.6 | 65.5 | 701.1 |
| 3 | 0.08608 | 0.07730 | 0.9208 | 31.5 | 86.9 | 65.5 | 731.5 |
| 4 | 0.08172 | 0.07313 | 0.9233 | 31.6 | 87.0 | 65.5 | 747.5 |
| 5 | 0.07884 | 0.07665 | 0.9212 | 31.6 | 87.1 | 65.5 | 768.5 |
| 6 | 0.07687 | 0.07375 | 0.9221 | 31.6 | 87.1 | 65.5 | 781.0 |
| 7 | 0.07495 | 0.07720 | 0.9220 | 31.7 | 87.2 | 65.5 | 792.1 |

## Final metrics

```json
{
  "best_val_kl": 0.07312935932885484,
  "best_epoch": 4,
  "epochs_run": 7,
  "val": {
    "KL": 0.07312927423238628,
    "MAE": 0.014213649047392592,
    "MSE": 0.0005503991330851483,
    "RMSE": 0.023460586801807584,
    "SpearmanR": 0.9233189925495362,
    "Wasserstein": 0.5710313179074592,
    "KSstat": 0.34922583081570996,
    "KL_batchmean_rows": 0.07312935932885484
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.1019612214598138,
    "MAE": 0.01699469122917503,
    "MSE": 0.0007844181623395472,
    "RMSE": 0.028007466189206534,
    "SpearmanR": 0.8955037676007984,
    "Wasserstein": 0.7032073967725372,
    "KSstat": 0.36728821362799263,
    "KL_batchmean_rows": 0.10196130425012354
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_H9_hic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.07313 at epoch 4; test KL 0.10196, test Spearman 0.8955.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.07313** (Sp 0.9233, MAE 0.01421) at epoch 4 of 7 run; test KL **0.10196** (Sp 0.8955, MAE 0.01699, Wasserstein 0.7032, KS 0.3673); seed 43; input dim 10 (hic).
* group H9/hic over seeds [42, 43, 44]: val KL 0.07130 ± 0.00171, test KL 0.10453 ± 0.00273 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H9, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00205, -0.00024, -0.00121] (mean -0.00117); test Δ per seed [0.01443, 0.00909, 0.01137] (mean +0.01163). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04379, chr9 KL 0.06082. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.67x, test 1.68x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
