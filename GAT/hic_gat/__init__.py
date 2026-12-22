"""GATxSoffritto (GAT + BiLSTM) with optional 10th Hi-C node feature.

Faithful re-implementation of ``repo/GAT/train_intra_cell.py`` (classes
``LocalGATEncoder`` / ``GATxSoffritto``) with:
  * optional 10th input channel (Hi-C),
  * a protocol-honest training loop: scaler fit on train chroms only, best
    checkpoint selected on a VALIDATION chromosome (chr6), TEST chromosome
    (chr9) evaluated only once after training with the best checkpoint,
  * MPS support (device moved tensors, per-chromosome hidden reset, detach),
  * metrics (KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS)
    computed exactly like ``repo/transofritto/hic_hybrid/exp.py``,
  * checkpoint / predictions / metrics / run metadata / .ivmex record saving.
"""
