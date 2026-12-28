# Run final_HCT116_hic_best_s44

- **created_at:** 2026-12-22T04:56:09+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17441 | 0.12716 | 0.8989 | 29.4 | 81.0 | 61.1 | 631.0 |
| 2 | 0.09060 | 0.11480 | 0.9059 | 29.1 | 80.2 | 60.9 | 709.2 |
| 3 | 0.08123 | 0.11261 | 0.9069 | 29.2 | 80.5 | 60.9 | 723.5 |
| 4 | 0.07504 | 0.11297 | 0.9072 | 29.2 | 80.5 | 60.9 | 744.3 |
| 5 | 0.07257 | 0.11179 | 0.9108 | 29.3 | 80.6 | 60.9 | 758.2 |
| 6 | 0.06995 | 0.12142 | 0.9097 | 29.2 | 80.5 | 60.9 | 769.7 |
| 7 | 0.06780 | 0.11165 | 0.9105 | 29.3 | 80.7 | 60.9 | 780.6 |
| 8 | 0.06619 | 0.10842 | 0.9128 | 29.3 | 80.6 | 60.9 | 792.2 |
| 9 | 0.06433 | 0.11585 | 0.9115 | 29.3 | 80.7 | 60.9 | 803.3 |
| 10 | 0.06309 | 0.12038 | 0.9116 | 29.3 | 80.8 | 60.9 | 816.8 |
| 11 | 0.06131 | 0.11434 | 0.9121 | 29.4 | 81.0 | 60.9 | 828.1 |

## Final metrics

```json
{
  "best_val_kl": 0.10841798327519343,
  "best_epoch": 8,
  "epochs_run": 11,
  "val": {
    "KL": 0.10841790429536884,
    "MAE": 0.01229543536602411,
    "MSE": 0.0006595747351941471,
    "RMSE": 0.025682187118587604,
    "SpearmanR": 0.9127803034281142,
    "Wasserstein": 0.5001251442990258,
    "KSstat": 0.40107692307692305,
    "KL_batchmean_rows": 0.10841798327519343
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.062810842206987,
    "MAE": 0.011498213303187017,
    "MSE": 0.00042995169065590067,
    "RMSE": 0.020735276478887392,
    "SpearmanR": 0.9073938462705625,
    "Wasserstein": 0.44024817949372635,
    "KSstat": 0.44484447004608296,
    "KL_batchmean_rows": 0.06281092002095165
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10842 at epoch 8; test KL 0.06281, test Spearman 0.9074.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10842** (Sp 0.9128, MAE 0.01230) at epoch 8 of 11 run; test KL **0.06281** (Sp 0.9074, MAE 0.01150, Wasserstein 0.4402, KS 0.4448); seed 44; input dim 10 (hic).
* group HCT116/hic over seeds [42, 43, 44]: val KL 0.10533 ± 0.00541, test KL 0.06312 ± 0.00027 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.70x, test 1.25x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
