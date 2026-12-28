# Run final_HCT116_nohic_best_s43

- **created_at:** 2026-12-22T04:02:58+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for HCT116 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: HCT116, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/HCT116_genomic.csv` (sha256 `c340ce2435e9f7be757cc672efec7bc6974b7a138bac99de66546689da1ee627`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/HCT116_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.18169 | 0.12940 | 0.8981 | 29.3 | 80.8 | 61.0 | 627.5 |
| 2 | 0.09214 | 0.11581 | 0.9056 | 29.1 | 80.1 | 60.9 | 692.9 |
| 3 | 0.08264 | 0.11775 | 0.9075 | 29.1 | 80.3 | 60.9 | 708.2 |
| 4 | 0.07735 | 0.10531 | 0.9078 | 29.2 | 80.4 | 60.9 | 719.6 |
| 5 | 0.07431 | 0.10338 | 0.9104 | 29.2 | 80.4 | 60.9 | 740.1 |
| 6 | 0.07184 | 0.10598 | 0.9113 | 29.2 | 80.5 | 60.9 | 751.6 |
| 7 | 0.07012 | 0.10250 | 0.9123 | 29.3 | 80.7 | 60.9 | 762.9 |
| 8 | 0.06818 | 0.10278 | 0.9132 | 29.2 | 80.6 | 60.9 | 784.2 |
| 9 | 0.06757 | 0.10318 | 0.9124 | 29.3 | 80.7 | 60.9 | 794.9 |
| 10 | 0.06573 | 0.10623 | 0.9117 | 29.3 | 80.6 | 60.9 | 814.0 |

## Final metrics

```json
{
  "best_val_kl": 0.10249607988504263,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.10249599471152845,
    "MAE": 0.012628432282820162,
    "MSE": 0.0006740776455165772,
    "RMSE": 0.025963005325204114,
    "SpearmanR": 0.9122838308087413,
    "Wasserstein": 0.506483557558659,
    "KSstat": 0.4015,
    "KL_batchmean_rows": 0.10249607988504263
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06355759688016933,
    "MAE": 0.011997510726402452,
    "MSE": 0.0004504802567505083,
    "RMSE": 0.021224520177156144,
    "SpearmanR": 0.9077672153158017,
    "Wasserstein": 0.4538249402477273,
    "KSstat": 0.44484447004608296,
    "KL_batchmean_rows": 0.06355767491775724
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10250 at epoch 7; test KL 0.06356, test Spearman 0.9078.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10250** (Sp 0.9123, MAE 0.01263) at epoch 7 of 10 run; test KL **0.06356** (Sp 0.9078, MAE 0.01200, Wasserstein 0.4538, KS 0.4448); seed 43; input dim 9 (nohic).
* group HCT116/nohic over seeds [42, 43, 44]: val KL 0.10330 ± 0.00096, test KL 0.06337 ± 0.00095 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.61x, test 1.26x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
