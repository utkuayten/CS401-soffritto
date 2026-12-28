# Run final_HCT116_nohic_best_s44

- **created_at:** 2026-12-22T05:02:02+03:00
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
- optimizer: AdamW lr=5.353079234673615e-05 wd=0.0004399859474086945 schedule=constant grad_clip=1.0; batch_size=128 epochs=15 patience=3 seed=44
- device: mps ()
- code: commit 7276868a56cc09f33e0ad3a7577a22670dcbfdae branch hic-integration dirty=False
- log: `/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/train.log`

## Training history

| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |
|---|---|---|---|---|---|---|---|
| 1 | 0.17486 | 0.12671 | 0.8979 | 29.3 | 80.7 | 61.0 | 628.5 |
| 2 | 0.09146 | 0.11485 | 0.9053 | 29.1 | 80.1 | 60.9 | 690.6 |
| 3 | 0.08174 | 0.11022 | 0.9074 | 29.1 | 80.3 | 60.9 | 713.8 |
| 4 | 0.07615 | 0.11048 | 0.9079 | 29.2 | 80.4 | 60.9 | 734.6 |
| 5 | 0.07364 | 0.10580 | 0.9102 | 29.2 | 80.6 | 60.9 | 753.2 |
| 6 | 0.07103 | 0.11808 | 0.9100 | 29.2 | 80.6 | 60.9 | 767.0 |
| 7 | 0.06950 | 0.10458 | 0.9123 | 29.3 | 80.6 | 60.9 | 778.7 |
| 8 | 0.06715 | 0.10436 | 0.9127 | 29.2 | 80.5 | 60.9 | 792.3 |
| 9 | 0.06532 | 0.11613 | 0.9103 | 29.3 | 80.6 | 60.9 | 803.4 |
| 10 | 0.06425 | 0.11216 | 0.9120 | 29.3 | 80.6 | 60.9 | 815.0 |
| 11 | 0.06251 | 0.10962 | 0.9125 | 29.3 | 80.6 | 60.9 | 826.0 |

## Final metrics

```json
{
  "best_val_kl": 0.1043637082026555,
  "best_epoch": 8,
  "epochs_run": 11,
  "val": {
    "KL": 0.10436362505712651,
    "MAE": 0.01259962553078011,
    "MSE": 0.0006685392556329484,
    "RMSE": 0.02585612607551542,
    "SpearmanR": 0.9127128067893773,
    "Wasserstein": 0.5096496273687379,
    "KSstat": 0.4015,
    "KL_batchmean_rows": 0.1043637082026555
  },
  "val_reload_check_abs_delta": 0.0,
  "test": {
    "KL": 0.062337337830382915,
    "MAE": 0.011375437274136568,
    "MSE": 0.0004264707810880798,
    "RMSE": 0.020651169000521007,
    "SpearmanR": 0.9077822343967784,
    "Wasserstein": 0.43135323603725195,
    "KSstat": 0.44478686635944703,
    "KL_batchmean_rows": 0.06233741654778406
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/best_model.pth",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/last_model.pth"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/test_predictions.npz",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/config.json",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/train.log",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/final_HCT116_nohic_best_s44/scaler_stats.json"
  ]
}
```

## Notes / caveats

(none)

## Conclusion

Best val KL 0.10436 at epoch 8; test KL 0.06234, test Spearman 0.9078.

<!-- NIGHT_CONTEXT_BEGIN -->

## Night summary context (added by ml-trainer after the night runs)

* result: best val KL **0.10436** (Sp 0.9127, MAE 0.01260) at epoch 8 of 11 run; test KL **0.06234** (Sp 0.9078, MAE 0.01138, Wasserstein 0.4314, KS 0.4448); seed 44; input dim 9 (nohic).
* group HCT116/nohic over seeds [42, 43, 44]: val KL 0.10330 ± 0.00096, test KL 0.06337 ± 0.00095 (mean ± sample sd).
* paired HiC vs no-HiC ablation (HCT116, seeds [42, 43, 44]): val Δ(hic−nohic) per seed [0.00544, -0.00341, 0.00405] (mean +0.00203); test Δ per seed [-0.00089, -0.00032, 0.00047] (mean -0.00024). Negative = HiC better.
* frozen Soffritto teacher reference (full-chromosome forward, standardized 9-col input): chr6 KL 0.06374, chr9 KL 0.05044. NOT a like-for-like protocol (teacher sees the whole chromosome as one sequence; the hybrid sees seq_len=32 windows) — ratio hybrid/teacher: val 1.64x, test 1.24x.
* caveats: single seed per config unless stated; hyperparameters were HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch budget) and then applied unchanged to every cell/mode; test chr9 was not used for selection but is reported for the best-val checkpoint, so it is an optimistic-but-unbiased-on-selection proxy only for H1; other cells use the H1 config (not tuned for them). H9 chr21 HiC eig100 is unreliable (kept as-is). H9/HCT116 Hi-C is KR-normalized, H1/mESC/mNPC are ICE-balanced — not re-normalized.
* details and cross-run tables: `runs/NIGHT_SUMMARY.md`, `runs/night_final_table.md`, `runs/night_stats.json`, `runs/optuna_hic_hybrid/STUDY_SUMMARY.md`.

<!-- NIGHT_CONTEXT_END -->
