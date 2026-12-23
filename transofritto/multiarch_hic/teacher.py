"""Frozen Soffritto teacher loading + teacher-history tensor construction.

The teacher is the validated ``hic_hybrid.model.SoffrittoTeacher`` (BiLSTM, 9 standardized
feature columns, 16-class LogSoftmax) loaded strictly from the frozen per-cell checkpoint in
``hic_hybrid.paths.TEACHER_REGISTRY`` (H1: hidden 64 / layers 4).  It is frozen
(``requires_grad=False``) and kept in ``eval()`` mode at all times.

Teacher-history semantics (identical to Informer's ``lstm-teacher`` decoding mode in
hic_hybrid):
    teacher_probs = exp(teacher(x_teacher))                  # [B, seq_len, 16]
    history       = teacher_probs[:, -label_len:, :]         # last 16 window steps
    teacher_hist  = concat([history, zeros(B, pred_len, 16)], dim=1)   # [B, 17, 16]
``x_teacher`` is the 9-column teacher input window (train-chrom z-scored,
``teacher_scaling='standard'``), NOT the 10-column encoder input.  No ground-truth target
ever enters this tensor.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from transofritto.hic_hybrid.model import SoffrittoTeacher, load_teacher
from transofritto.hic_hybrid.paths import TEACHER_REGISTRY


def teacher_registry_entry(cell: str, ckpt: Optional[str] = None,
                           hidden: Optional[int] = None,
                           layers: Optional[int] = None) -> Dict[str, object]:
    reg = TEACHER_REGISTRY.get(cell)
    if reg is None and ckpt is None:
        raise KeyError(f"No teacher registry entry for cell {cell!r}; "
                       f"known: {sorted(TEACHER_REGISTRY)}. Pass --teacher_ckpt/--teacher_hidden/--teacher_layers.")
    entry = dict(reg) if reg is not None else {}
    if ckpt is not None:
        entry["ckpt"] = ckpt
    if hidden is not None:
        entry["hidden"] = int(hidden)
    if layers is not None:
        entry["layers"] = int(layers)
    return entry


def load_frozen_teacher(cell: str, device: Optional[torch.device] = None,
                        ckpt: Optional[str] = None, hidden: Optional[int] = None,
                        layers: Optional[int] = None) -> Tuple[SoffrittoTeacher, Dict[str, object]]:
    entry = teacher_registry_entry(cell, ckpt=ckpt, hidden=hidden, layers=layers)
    teacher, info = load_teacher(str(entry["ckpt"]), entry.get("hidden"), entry.get("layers"),
                                 device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    info["cell"] = cell
    info["frozen"] = True
    return teacher, info


@torch.no_grad()
def teacher_prob_history(teacher: SoffrittoTeacher,
                         x_teacher: torch.Tensor,
                         label_len: int = 16,
                         pred_len: int = 1,
                         dec_in: int = 16) -> torch.Tensor:
    """[B, seq_len, 9] teacher input -> [B, label_len + pred_len, 16] teacher prob history."""
    if teacher is None:
        raise ValueError("teacher_prob_history requires a loaded frozen teacher")
    if teacher.training:
        teacher.eval()
    logp = teacher(x_teacher.float())                    # [B, seq_len, 16] log-probs, no grad
    probs = torch.exp(logp)
    if probs.shape[-1] != int(dec_in):
        raise ValueError(f"teacher output dim {probs.shape[-1]} != dec_in {dec_in}")
    hist = probs[:, -int(label_len):, :]                 # [B, label_len, 16]
    pad = torch.zeros(hist.shape[0], int(pred_len), int(dec_in),
                      device=hist.device, dtype=hist.dtype)
    return torch.cat([hist, pad], dim=1)                 # [B, label_len + pred_len, 16]


@torch.no_grad()
def teacher_ref_metrics(teacher: SoffrittoTeacher, arrays: Dict[int, Dict[str, "np.ndarray"]],
                        chrom: int) -> Dict[str, float]:
    """Reference: frozen teacher full-chromosome forward metrics on one chromosome."""
    from .metrics import compute_metrics_from_logp

    entry = arrays["test"].get(chrom) or arrays["val"].get(chrom)
    if entry is None:
        raise KeyError(f"chrom {chrom} not in arrays")
    x = torch.from_numpy(entry["T"][None].astype("float32"))
    logp = teacher(x)[0].cpu().numpy()
    y = entry["Y"].astype("float64")
    return compute_metrics_from_logp(logp, y)
