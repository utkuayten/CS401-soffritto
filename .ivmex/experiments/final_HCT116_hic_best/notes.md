# Run final_HCT116_hic_best

- **created_at:** 2026-12-22T02:41:08+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for HCT116 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: HCT116, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/HCT116_genomic_hic.csv` (sha256 `9cd39321ed0cfbb191457cd59ebd86555b875b09be28f9ecb6c53169e41f6387`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/HCT116_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=42
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17915 | 0.13058 | 0.8983 | 29.3 | 80.7 | 61.1 | 643.7 |
| 2 | 0.09064 | 0.11496 | 0.9057 | 29.1 | 80.1 | 60.9 | 696.0 |
| 3 | 0.08067 | 0.11258 | 0.9009 | 29.1 | 80.2 | 60.9 | 728.4 |
| 4 | 0.07595 | 0.11186 | 0.9080 | 29.2 | 80.3 | 60.9 | 751.5 |
| 5 | 0.07270 | 0.10849 | 0.9107 | 29.2 | 80.5 | 60.9 | 763.5 |
| 6 | 0.07006 | 0.11352 | 0.9101 | 29.2 | 80.6 | 60.9 | 781.0 |
| 7 | 0.06819 | 0.11304 | 0.9105 | 29.2 | 80.6 | 60.9 | 791.5 |
| 8 | 0.06623 | 0.11982 | 0.9094 | 29.2 | 80.6 | 60.9 | 802.7 |

## Final metrics

```json
{
  "best_val_kl": 0.1084931185062115,
  "best_epoch": 5,
  "epochs_run": 8,
  "val": {
    "KL": 0.10849303407281655,
    "MAE": 0.012848715550462955,
    "MSE": 0.0006853146526063127,
    "RMSE": 0.026178515095518932,
    "SpearmanR": 0.9107419342464966,
    "Wasserstein": 0.517440066941426,
    "KSstat": 0.4013846153846154,
    "KL_batchmean_rows": 0.1084931185062115
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06330902537353991,
    "MAE": 0.011752979535478178,
    "MSE": 0.00042881933496641673,
    "RMSE": 0.020707953422934307,
    "SpearmanR": 0.9068182060383779,
    "Wasserstein": 0.4458300068418164,
    "KSstat": 0.44524769585253454,
    "KL_batchmean_rows": 0.06330910498096097
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10849 at epoch 5; test KL 0.06331, test Spearman 0.9068.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10849** (Sp 0.9107, MAE 0.01285) at epoch 5 of 8 run; test KL **0.06331** (Sp 0.9068, MAE 0.01175, Wasserstein 0.4458, KS 0.4452); seed 42; input dim 10 (hic).
* group HCT116/hic over seeds [42, 43, 44]: val KL 0.10533 ± 0.00541, test KL 0.06312 ± 0.00027 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.70x, test 1.26x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
