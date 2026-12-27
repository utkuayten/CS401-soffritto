#!/usr/bin/env python
"""Option 7 — distribution-aware auxiliary losses for the Soffritto BiLSTM.

All losses take ``logp`` [..., 16] (log-probabilities from ``LogSoftmax``) and ``y`` [..., 16]
(target probability distributions over the 16 Hi-C fraction classes) and are averaged with
``KLDivLoss(batchmean)``-equivalent row means over all (chunk * bins) rows.

Variants (``variant``):

* ``none``            baseline: ``KLDivLoss(batchmean)(logp, y)`` — bit-identical to
                      ``multiarch_hic.metrics.kl_loss``.
* ``label_uniform``   label smoothing, uniform eps-mix: target = (1-eps) y + eps/16.
* ``label_ordinal``   label smoothing, ordinal/neighbour mixing on the 16-class fraction
                      index: target = (1-eps) y + eps * D(y), where D moves half of every
                      class's mass to each adjacent fraction (a 1-step diffusion on the
                      fraction axis; boundary mass is reflected to the same class, so D(y)
                      stays a probability vector).
* ``cdf_bce``         CORAL/CORN-like ordinal CDF loss: p = exp(logp), CDF_p = cumsum(p),
                      CDF_y = cumsum(y); soft-target BCE over the 15 interior thresholds
                      (CDF(15) = 1 is excluded).  loss = KL + lam * BCE_CDF.
* ``wasserstein``     exact 1-D Wasserstein / EMD: W1 = mean_k |CDF_p(k) - CDF_y(k)| over the
                      15 interior thresholds.  loss = KL + lam * W1.
* ``sinkhorn``        entropic OT on the 16x16 cost |i-j|/15 (log-stabilised linear-domain
                      Sinkhorn, ``iters`` sweeps, temperature ``tau``).  loss = KL +
                      lam * OT_tau(p, y).  (As tau -> 0, OT_tau -> W1; kept for completeness.)
* ``entropy``         confidence regulariser: loss = KL + lam * H(p), H(p) = -sum_c p_c log p_c
                      (lam > 0 encourages sharper predictions, lam < 0 is a confidence penalty).
* ``tv``              total variation: loss = KL + lam * 0.5 * sum_c |p_c - y_c|.

Invariants (``smoke_opt7_opt8.py``): ``variant='none'`` equals ``kl_loss`` exactly;
``lam == 0`` for every aux variant and ``eps == 0`` for both label-smoothing variants reduce to
``kl_loss`` exactly; smoothed targets are valid probability vectors; all variants give finite
losses and gradients.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

NUM_CLASSES = 16
LOSS_VARIANTS: Tuple[str, ...] = ("none", "label_uniform", "label_ordinal", "cdf_bce",
                                  "wasserstein", "sinkhorn", "entropy", "tv")
AUX_VARIANTS: Tuple[str, ...] = ("cdf_bce", "wasserstein", "sinkhorn", "entropy", "tv")
LABEL_VARIANTS: Tuple[str, ...] = ("label_uniform", "label_ordinal")


def kl_batchmean(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """KLDivLoss(batchmean) over all (rows * 16) — identical to ``multiarch_hic.metrics.kl_loss``."""
    return F.kl_div(logp.reshape(-1, logp.shape[-1]), y.reshape(-1, logp.shape[-1]), reduction="batchmean")


# ---------------------------------------------------------------------------
# label smoothing (target transforms; no parameters, no target leakage into the forward)
# ---------------------------------------------------------------------------
def smooth_uniform(y: torch.Tensor, eps: float) -> torch.Tensor:
    """(1-eps) y + eps/C.  y: [..., C] probability vectors."""
    eps = float(eps)
    if eps == 0.0:
        return y
    return (1.0 - eps) * y + eps / float(y.shape[-1])


def ordinal_diffuse(y: torch.Tensor) -> torch.Tensor:
    """1-step neighbour diffusion along the fraction axis (row-stochastic, mass preserving).

    D(y)_c = 0.5 * y_{c-1} + 0.5 * y_{c+1} for interior c; boundary classes receive their own
    reflected mass: D(y)_0 = 0.5 y_0 + 0.5 y_1, D(y)_{C-1} = 0.5 y_{C-1} + 0.5 y_{C-2}.
    """
    out = torch.zeros_like(y)
    out[..., 1:] += 0.5 * y[..., :-1]
    out[..., :-1] += 0.5 * y[..., 1:]
    out[..., 0] += 0.5 * y[..., 0]
    out[..., -1] += 0.5 * y[..., -1]
    return out


def smooth_ordinal(y: torch.Tensor, eps: float) -> torch.Tensor:
    """(1-eps) y + eps * D(y): mass spread to the adjacent fractions."""
    eps = float(eps)
    if eps == 0.0:
        return y
    return (1.0 - eps) * y + eps * ordinal_diffuse(y)


# ---------------------------------------------------------------------------
# auxiliary terms on the predicted distribution p = exp(logp)
# ---------------------------------------------------------------------------
def _probs(logp: torch.Tensor) -> torch.Tensor:
    return torch.exp(logp.reshape(-1, logp.shape[-1]))


def _flat(y: torch.Tensor) -> torch.Tensor:
    return y.reshape(-1, y.shape[-1])


def cdf_bce_loss(logp: torch.Tensor, y: torch.Tensor, eps_clip: float = 1e-6) -> torch.Tensor:
    """Soft-target BCE between predicted and target CDFs over the 15 interior thresholds."""
    p = _probs(logp)
    yy = _flat(y)
    cdf_p = torch.cumsum(p, dim=-1)[:, :-1].clamp(eps_clip, 1.0 - eps_clip)
    cdf_y = torch.cumsum(yy, dim=-1)[:, :-1].clamp(0.0, 1.0)
    return -(cdf_y * torch.log(cdf_p) + (1.0 - cdf_y) * torch.log(1.0 - cdf_p)).mean()


def wasserstein1_loss(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact 1-D W1 (EMD) between p and y on the ordered 16 classes (mean over 15 thresholds)."""
    p = _probs(logp)
    yy = _flat(y)
    cdf_p = torch.cumsum(p, dim=-1)[:, :-1]
    cdf_y = torch.cumsum(yy, dim=-1)[:, :-1]
    return (cdf_p - cdf_y).abs().mean()


def sinkhorn_ot_loss(logp: torch.Tensor, y: torch.Tensor, tau: float = 0.1, iters: int = 40,
                     eps_den: float = 1e-12) -> torch.Tensor:
    """Entropic OT cost on the 16x16 ground cost C_ij = |i - j| / 15 (linear-domain Sinkhorn)."""
    p = _probs(logp)
    yy = _flat(y)
    c = p.shape[-1]
    idx = torch.arange(c, dtype=p.dtype, device=p.device)
    cost = (idx[:, None] - idx[None, :]).abs() / float(c - 1)        # [C, C] in [0, 1]
    k_mat = torch.exp(-cost / float(tau))                           # [C, C] strictly positive
    u = torch.ones_like(p)
    v = torch.ones_like(yy)
    for _ in range(int(iters)):
        u = p / (v @ k_mat.t()).clamp_min(eps_den)                 # [N, C]
        v = yy / (u @ k_mat).clamp_min(eps_den)                    # [N, C]
    # transport plan P_n = diag(u_n) K diag(v_n); cost = sum_ij u_i K_ij v_j C_ij
    ot = torch.einsum("ni,ij,nj->n", u, k_mat * cost, v)
    return ot.mean()


def entropy_loss(logp: torch.Tensor) -> torch.Tensor:
    """Mean predictive entropy H(p) = -sum_c p_c log p_c (nats)."""
    lp = logp.reshape(-1, logp.shape[-1])
    p = torch.exp(lp)
    return -(p * lp).sum(dim=-1).mean()


def tv_loss(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean total variation 0.5 * ||p - y||_1."""
    return 0.5 * (_probs(logp) - _flat(y)).abs().sum(dim=-1).mean()


def aux_term(logp: torch.Tensor, y: torch.Tensor, variant: str, tau: float = 0.1,
             iters: int = 40) -> torch.Tensor:
    if variant == "cdf_bce":
        return cdf_bce_loss(logp, y)
    if variant == "wasserstein":
        return wasserstein1_loss(logp, y)
    if variant == "sinkhorn":
        return sinkhorn_ot_loss(logp, y, tau=tau, iters=iters)
    if variant == "entropy":
        return entropy_loss(logp)
    if variant == "tv":
        return tv_loss(logp, y)
    raise ValueError(f"no auxiliary term for variant {variant!r}")


def compute_loss(logp: torch.Tensor, y: torch.Tensor, variant: str = "none", eps: float = 0.0,
                 lam: float = 0.0, tau: float = 0.1, iters: int = 40
                 ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """Total training loss (differentiable) + a dict of detached *tensor* components.

    logp: [..., 16] log-probs; y: [..., 16] target probabilities.  ``tau``/``iters`` are the
    Sinkhorn temperature / sweep count (ignored by the other variants).

    ``parts`` holds detached 0-dim tensors: ``kl`` (plain KL vs y — the reported metric),
    ``aux`` (auxiliary term value, or None for the baseline / label-smoothing variants) and
    ``total``.  Tensors (not Python floats) so a training loop can accumulate them without a
    device synchronisation on every step; use :func:`parts_float` for Python floats.
    """
    if variant not in LOSS_VARIANTS:
        raise ValueError(f"unknown loss variant {variant!r}; choices {LOSS_VARIANTS}")
    kl = kl_batchmean(logp, y)
    if variant == "none":
        return kl, {"kl": kl.detach(), "aux": None, "total": kl.detach()}
    if variant in LABEL_VARIANTS:
        ys = smooth_uniform(y, eps) if variant == "label_uniform" else smooth_ordinal(y, eps)
        l_s = kl_batchmean(logp, ys)
        return l_s, {"kl": kl.detach(), "aux": None, "total": l_s.detach()}
    aux = aux_term(logp, y, variant, tau=tau, iters=iters)
    total = kl + float(lam) * aux
    return total, {"kl": kl.detach(), "aux": aux.detach(), "total": total.detach()}


def parts_float(parts: Dict[str, Optional[torch.Tensor]]) -> Dict[str, Optional[float]]:
    """Detached tensor components -> Python floats (None stays None)."""
    return {k: (None if v is None else float(v)) for k, v in parts.items()}


def variant_tag(variant: str, eps: float = 0.0, lam: float = 0.0, tau: float = 0.1) -> str:
    """Short filesystem-safe tag for run ids."""
    if variant in LABEL_VARIANTS:
        return f"{variant}_e{eps:g}"
    if variant in AUX_VARIANTS:
        base = f"{variant}_l{lam:g}"
        return base + (f"_t{tau:g}" if variant == "sinkhorn" else "")
    return "kl"


__all__ = ["LOSS_VARIANTS", "AUX_VARIANTS", "LABEL_VARIANTS", "kl_batchmean", "smooth_uniform",
           "smooth_ordinal", "ordinal_diffuse", "cdf_bce_loss", "wasserstein1_loss",
           "sinkhorn_ot_loss", "entropy_loss", "tv_loss", "aux_term", "compute_loss", "variant_tag"]
