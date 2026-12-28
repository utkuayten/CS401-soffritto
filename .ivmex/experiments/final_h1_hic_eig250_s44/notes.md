# Run final_h1_hic_eig250_s44

- **created_at:** 2026-12-22T05:21:25+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_eig250.csv` (sha256 `885957a20e166129122bd7d1e4a5003c76c5fe1d28b9c98a8479d5e83ccf8f56`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15093 | 0.07729 | 0.9002 | 29.4 | 80.9 | 61.1 | 633.9 |
| 2 | 0.07295 | 0.06705 | 0.9119 | 29.1 | 80.2 | 60.9 | 709.6 |
| 3 | 0.06614 | 0.06329 | 0.9174 | 29.1 | 80.3 | 60.9 | 731.8 |
| 4 | 0.06226 | 0.06421 | 0.9198 | 29.2 | 80.6 | 60.9 | 742.6 |
| 5 | 0.05999 | 0.06141 | 0.9197 | 29.3 | 80.6 | 60.9 | 776.0 |
| 6 | 0.05837 | 0.06029 | 0.9211 | 29.3 | 80.6 | 60.9 | 796.6 |
| 7 | 0.05723 | 0.05939 | 0.9220 | 29.2 | 80.6 | 60.9 | 810.8 |
| 8 | 0.05620 | 0.06093 | 0.9197 | 29.2 | 80.6 | 60.9 | 822.3 |
| 9 | 0.05473 | 0.06117 | 0.9211 | 29.3 | 80.7 | 60.9 | 833.6 |
| 10 | 0.05416 | 0.06281 | 0.9198 | 29.3 | 80.8 | 60.9 | 844.8 |

## Final metrics

```json
{
  "best_val_kl": 0.05939325321116837,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.05939316691906318,
    "MAE": 0.01270004727300196,
    "MSE": 0.00040096428097136143,
    "RMSE": 0.020024092513054405,
    "SpearmanR": 0.922000751098342,
    "Wasserstein": 0.5501520703101641,
    "KSstat": 0.2984138972809668,
    "KL_batchmean_rows": 0.05939325321116837
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06569220994914743,
    "MAE": 0.012934552372615557,
    "MSE": 0.0004186043089939736,
    "RMSE": 0.02045982182214629,
    "SpearmanR": 0.9004712670598428,
    "Wasserstein": 0.5798144422406768,
    "KSstat": 0.29517725598526706,
    "KL_batchmean_rows": 0.06569229480750434
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_eig250_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.05939 at epoch 7; test KL 0.06569, test Spearman 0.9005.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.05939** (Sp 0.9220, MAE 0.01270) at epoch 7 of 10 run; test KL **0.06569** (Sp 0.9005, MAE 0.01293, Wasserstein 0.5798, KS 0.2952); seed 44; input dim 10 (alt).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.61x, test 1.69x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
