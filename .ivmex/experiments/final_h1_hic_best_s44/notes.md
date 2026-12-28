# Run final_h1_hic_best_s44

- **created_at:** 2026-12-22T03:34:59+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=10, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for H1 with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: H1, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv` (sha256 `b9c97a7763a1a0b801553cf36ceaedc9655642c5e85e3b69447f5415f1a44312`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]
- selected_cols (10): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage', 'HiC']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth` (hidden=64, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.15177 | 0.07766 | 0.8994 | 29.3 | 80.7 | 61.1 | 633.0 |
| 2 | 0.07325 | 0.06771 | 0.9113 | 29.1 | 80.1 | 60.9 | 698.8 |
| 3 | 0.06642 | 0.06399 | 0.9166 | 29.1 | 80.1 | 60.9 | 712.4 |
| 4 | 0.06257 | 0.06496 | 0.9187 | 29.2 | 80.4 | 60.9 | 737.4 |
| 5 | 0.06020 | 0.06210 | 0.9186 | 29.3 | 80.6 | 60.9 | 753.7 |
| 6 | 0.05847 | 0.06151 | 0.9199 | 29.2 | 80.5 | 60.9 | 773.9 |
| 7 | 0.05731 | 0.06015 | 0.9212 | 29.2 | 80.5 | 60.9 | 789.0 |
| 8 | 0.05632 | 0.06202 | 0.9187 | 29.2 | 80.4 | 60.9 | 800.1 |
| 9 | 0.05500 | 0.06095 | 0.9212 | 29.2 | 80.5 | 60.9 | 817.5 |
| 10 | 0.05427 | 0.06298 | 0.9193 | 29.2 | 80.5 | 60.9 | 831.6 |

## Final metrics

```json
{
  "best_val_kl": 0.06015364763599868,
  "best_epoch": 7,
  "epochs_run": 10,
  "val": {
    "KL": 0.060153561334381725,
    "MAE": 0.012753795985580714,
    "MSE": 0.0004050195137326341,
    "RMSE": 0.020125096614243474,
    "SpearmanR": 0.9212377421073574,
    "Wasserstein": 0.5546024912808399,
    "KSstat": 0.29871601208459214,
    "KL_batchmean_rows": 0.06015364763599868
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.06439227679567457,
    "MAE": 0.012826487763280436,
    "MSE": 0.00041264059423702854,
    "RMSE": 0.020313556907568614,
    "SpearmanR": 0.9009100666641355,
    "Wasserstein": 0.5703656279290257,
    "KSstat": 0.2939111418047882,
    "KL_batchmean_rows": 0.0643923625103018
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_h1_hic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.06015 at epoch 7; test KL 0.06439, test Spearman 0.9009.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.06015** (Sp 0.9212, MAE 0.01275) at epoch 7 of 10 run; test KL **0.06439** (Sp 0.9009, MAE 0.01283, Wasserstein 0.5704, KS 0.2939); seed 44; input dim 10 (hic).
* group H1/hic over seeds [42, 43, 44]: val KL 0.06027 ± 0.00027, test KL 0.06473 ± 0.00035 (mean ± sample sd).
* paired HiC vs no-HiC ablation (H1, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [-0.00108, -0.00175, -0.00268] (mean -0.00184); test Δ per seed [0.00236, -0.00164, 0.00142] (mean +0.00071). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.03687, chr9 KL 0.03883. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.63x, test 1.66x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
