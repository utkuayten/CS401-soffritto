"""Metrics — imported directly from ``hic_hybrid.exp`` so they are case-identical.

``compute_metrics_from_logp`` = KL (``KLDivLoss(batchmean)`` on log-probs vs target
probabilities), MAE, MSE, RMSE, mean per-row Spearman, mean Wasserstein, mean KS statistic.
The training/validation objective is ``F.kl_div(logp, y, reduction='batchmean')`` over all
(batch * pred_len) predicted rows — identical to hic_hybrid's ``_kl_loss``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.exp import compute_metrics_from_logp  # noqa: F401  (re-exported)

METRIC_KEYS = ("KL", "MAE", "MSE", "RMSE", "SpearmanR", "Wasserstein", "KSstat", "KL_batchmean_rows")


def kl_loss(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """KLDivLoss(batchmean) over all (batch * pred_len) predicted rows.

    Identical to ``hic_hybrid.exp._kl_loss`` (which is private there; kept local so a
    refactor of hic_hybrid internals cannot silently change the objective).
    """
    c = logp.shape[-1]
    return F.kl_div(logp.reshape(-1, c), y.reshape(-1, c), reduction="batchmean")


__all__ = ["compute_metrics_from_logp", "kl_loss", "METRIC_KEYS"]
