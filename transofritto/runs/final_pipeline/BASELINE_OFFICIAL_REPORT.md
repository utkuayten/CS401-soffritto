# Official Soffritto baselines — intra & LOCLO (recomputed under the correct protocol scalers)

- **Generated:** 2026-12-28T21:09:14+03:00 · code `transofritto/final_pipeline/evaluate_official.py` · device `mps`
- **Metric:** KL(q‖p) = `F.kl_div(logp, y, reduction='batchmean')` over the full chromosome (lower better); 9 features in fixed Soffritto order, full-chromosome forward (batch 1, zero initial hidden).
- **intra protocol:** per-cell StandardScaler fit on the cell's train chroms (all \ {6,9}); val = chr6 (model selection chromosome for all new runs), test = chr9 (the published baseline chromosome).
- **LOCLO protocol (leave-one-cell-line-out, Soffritto repo naming):** for held-out cell h, the inputs of h are z-scored by the **pooled 4-cell global** StandardScaler fit on the concatenated training rows of the other 4 cells (their train chroms \ {6,9}) — exactly `utils.load_data_leave_one_cell_line_out_prediction`. val = chr6 of the 4 training cells (aggregate, early-stop reference); test = held-out cell chr9.
- **Note:** the earlier `teacher_validation` H1/H9 left-out refs (0.1915 / 0.1339) used the *per-cell* train-chrom scaler and are NOT the official LOCLO numbers. Official LOCLO numbers are below.

## Intra-cell-line (official `{cell}_intra_cell_line_model.pth`)

| cell | hidden/layers | params | val chr6 KL | test chr9 KL | test Spearman | test MAE | teacher_validation chr9 ref | |Δ| |
|---|---|---|---|---|---|---|---|---|
| H1 | 64/4 | 338448 | 0.03687 | 0.03883 | 0.9308 | 0.00977 | 0.03883 | 7.70e-08 |
| H9 | 128/4 | 1332240 | 0.04379 | 0.06082 | 0.9182 | 0.01319 | 0.06082 | 7.47e-08 |
| HCT116 | 64/4 | 338448 | 0.06374 | 0.05044 | 0.9104 | 0.01079 | 0.05044 | 8.06e-08 |
| mESC | 32/4 | 87312 | 0.04706 | 0.03875 | 0.9407 | 0.01000 | 0.03875 | 6.89e-08 |
| mNPC | 16/4 | 23184 | 0.05116 | 0.05115 | 0.9270 | 0.01155 | 0.05115 | 7.68e-08 |

## LOCLO (official `{held_out}_left_out_model.pth`, pooled 4-cell scaler)

| held-out cell | hidden/layers | params | val KL (4-cell chr6, aggregate) | test chr9 KL (held-out) | test Spearman | test MAE |
|---|---|---|---|---|---|---|
| H1 | 32/3 | 62224 | 0.05330 | 0.25287 | 0.7853 | 0.02842 |
| H9 | 64/4 | 338448 | 0.05520 | 0.14850 | 0.8599 | 0.02308 |
| HCT116 | 32/3 | 62224 | 0.04686 | 0.26788 | 0.8567 | 0.02720 |
| mESC | 32/3 | 62224 | 0.05253 | 0.19167 | 0.8768 | 0.02489 |
| mNPC | 64/3 | 239120 | 0.05245 | 0.12624 | 0.8882 | 0.02138 |

## Verification

- All 10 official checkpoints strict-load into `multiarch_hic.models.SoffrittoBiLSTM` (state-dict keys/shapes) and reproduce the `teacher_validation` intra chr6/chr9 KLs (|Δ| ≤ 1e-6, float32 F.kl_div).
- Predictions saved per (protocol, cell): `runs/final_pipeline/baseline_official/{intra,loclo}/{cell}/preds.npz` (`val_logp`, `val_y`, `val_row_indices`, `test_logp`, `test_y`, `test_row_indices`; rows in canonical (cell index, chrom) order) + `metrics.json` (incl. scalers).
- Machine-readable table: `runs/final_pipeline/baseline_official/table.json`.
