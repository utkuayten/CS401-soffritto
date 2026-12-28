# Run final_HCT116_hic_best_s43

- **created_at:** 2026-12-22T03:57:37+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18401 | 0.13050 | 0.8965 | 29.4 | 80.9 | 61.1 | 628.9 |
| 2 | 0.09045 | 0.11684 | 0.9061 | 29.1 | 80.2 | 60.9 | 697.2 |
| 3 | 0.08115 | 0.11727 | 0.9081 | 29.2 | 80.5 | 60.9 | 741.8 |
| 4 | 0.07566 | 0.10948 | 0.9073 | 29.3 | 80.6 | 60.9 | 755.4 |
| 5 | 0.07236 | 0.10617 | 0.9103 | 29.3 | 80.6 | 60.9 | 766.9 |
| 6 | 0.06992 | 0.10912 | 0.9096 | 29.3 | 80.7 | 60.9 | 778.0 |
| 7 | 0.06818 | 0.10025 | 0.9128 | 29.3 | 80.8 | 60.9 | 789.0 |
| 8 | 0.06604 | 0.10933 | 0.9111 | 29.3 | 80.7 | 60.9 | 800.5 |
| 9 | 0.06456 | 0.10863 | 0.9103 | 29.3 | 80.7 | 60.9 | 811.6 |
| 10 | 0.06234 | 0.09909 | 0.9138 | 29.3 | 80.7 | 60.9 | 823.1 |
| 11 | 0.06123 | 0.10501 | 0.9122 | 29.3 | 80.6 | 60.9 | 836.2 |
| 12 | 0.06017 | 0.11294 | 0.9126 | 29.3 | 80.8 | 60.9 | 847.2 |
| 13 | 0.05910 | 0.11899 | 0.9095 | 29.3 | 80.8 | 60.9 | 875.3 |

## Final metrics

```json
{
  "best_val_kl": 0.09908568396935097,
  "best_epoch": 10,
  "epochs_run": 13,
  "val": {
    "KL": 0.09908559977289572,
    "MAE": 0.012424282413543934,
    "MSE": 0.0006378757420558097,
    "RMSE": 0.025256202051294443,
    "SpearmanR": 0.9138242864533459,
    "Wasserstein": 0.4987103362340637,
    "KSstat": 0.40057692307692305,
    "KL_batchmean_rows": 0.09908568396935097
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06324209424209945,
    "MAE": 0.011546493669444628,
    "MSE": 0.0004432490749526349,
    "RMSE": 0.02105348130245055,
    "SpearmanR": 0.9072171920373505,
    "Wasserstein": 0.45497087524687047,
    "KSstat": 0.4444700460829493,
    "KL_batchmean_rows": 0.06324217418371807
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_hic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.09909 at epoch 10; test KL 0.06324, test Spearman 0.9072.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.09909** (Sp 0.9138, MAE 0.01242) at epoch 10 of 13 run; test KL **0.06324** (Sp 0.9072, MAE 0.01155, Wasserstein 0.4550, KS 0.4445); seed 43; input dim 10 (hic).
* group HCT116/hic over seeds [42, 43, 44]: val KL 0.10533 ± 0.00541, test KL 0.06312 ± 0.00027 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.55x, test 1.25x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
