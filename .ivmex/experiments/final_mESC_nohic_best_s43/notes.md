# Run final_mESC_nohic_best_s43

- **created_at:** 2026-12-22T04:15:36+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Train HiCHybrid (Informer enc_in=9, dec_in=16, c_out=16; decoding_mode=lstm-teacher) for mESC with frozen Soffritto teacher; evaluate KL on val chroms [6] / test chroms [9].

## What was run

- cell: mESC, data_csv: `/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/data/mESC_genomic.csv` (sha256 `c92f73750d12596761f893229c3310274ec8175d0f935cd899bbfeca9b895912`)
- split: train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] val=[6] test=[9]
- selected_cols (9): ['H3K27ac', 'H3K27me3', 'H3K36me3', 'H3K4me1', 'H3K4me3', 'H3K9me3', 'GC_content', 'gene_density', '2-stage']
- decoding_mode: `lstm-teacher`; teacher: `/Users/ozgun/Downloads/Soffritto-main 2/trained_models/mESC_intra_cell_line_model.pth` (hidden=32, layers=4)
- teacher_scaling: `standard`
- seq_len=32 label_len=16 pred_len=1; d_model=256 n_heads=2 e_layers=1 d_layers=1 d_ff=2048 dropout=0.027276656148897557 attn=full factor=5 activation=relu
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=43
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.22909 | 0.13523 | 0.8680 | 23.2 | 78.8 | 60.4 | 623.6 |
| 2 | 0.12061 | 0.11869 | 0.8772 | 23.0 | 77.9 | 60.4 | 685.6 |
| 3 | 0.10695 | 0.11121 | 0.8845 | 23.1 | 78.2 | 60.4 | 714.1 |
| 4 | 0.10042 | 0.10422 | 0.8922 | 23.0 | 78.1 | 60.4 | 723.8 |
| 5 | 0.09731 | 0.11400 | 0.8824 | 23.1 | 78.2 | 60.4 | 743.3 |
| 6 | 0.09466 | 0.10298 | 0.8927 | 23.1 | 78.2 | 60.4 | 751.8 |
| 7 | 0.09198 | 0.10210 | 0.8951 | 23.1 | 78.3 | 60.4 | 766.4 |
| 8 | 0.08998 | 0.10321 | 0.8921 | 23.1 | 78.5 | 60.4 | 776.2 |
| 9 | 0.08944 | 0.10011 | 0.8961 | 23.2 | 78.5 | 60.4 | 784.6 |
| 10 | 0.08769 | 0.10813 | 0.8881 | 23.1 | 78.3 | 60.4 | 825.2 |
| 11 | 0.08627 | 0.10216 | 0.8933 | 23.2 | 78.6 | 60.4 | 834.2 |
| 12 | 0.08577 | 0.09795 | 0.9001 | 23.2 | 78.6 | 60.4 | 843.6 |
| 13 | 0.08440 | 0.10001 | 0.8979 | 23.1 | 78.5 | 60.4 | 853.0 |
| 14 | 0.08370 | 0.10031 | 0.8985 | 23.2 | 78.6 | 60.4 | 861.6 |
| 15 | 0.08182 | 0.10600 | 0.8902 | 23.2 | 78.7 | 60.4 | 870.5 |

## Final metrics

```json
{
  "best_val_kl": 0.09795375621096124,
  "best_epoch": 12,
  "epochs_run": 15,
  "val": {
    "KL": 0.09795367653471934,
    "MAE": 0.016386531919324317,
    "MSE": 0.0007584177173701047,
    "RMSE": 0.02753938484008139,
    "SpearmanR": 0.9000864529832189,
    "Wasserstein": 0.6967484212511594,
    "KSstat": 0.34123617994662603,
    "KL_batchmean_rows": 0.09795375621096124
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.08812419735563286,
    "MAE": 0.015434852211150481,
    "MSE": 0.000688635094003798,
    "RMSE": 0.026241857670595614,
    "SpearmanR": 0.9128298499954728,
    "Wasserstein": 0.6260070468692347,
    "KSstat": 0.3589609911678116,
    "KL_batchmean_rows": 0.08812427895108897
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_mESC_nohic_best_s43/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.09795 at epoch 12; test KL 0.08812, test Spearman 0.9128.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.09795** (Sp 0.9001, MAE 0.01639) at epoch 12 of 15 run; test KL **0.08812** (Sp 0.9128, MAE 0.01543, Wasserstein 0.6260, KS 0.3590); seed 43; input dim 9 (nohic).
* group mESC/nohic over seeds [42, 43, 44]: val KL 0.10056 ± 0.00665, test KL 0.09108 ± 0.00354 (mean ± sample sd).
* paired HiC vs no-HiC ablation (mESC, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00538, -0.00071, -0.00979] (mean -0.00171); test Δ per seed [-0.00216, -0.00102, -0.00882] (mean -0.00400). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.04706, chr9 KL 0.03875. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 2.08x, test 2.27x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
