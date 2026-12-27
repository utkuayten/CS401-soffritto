"""Data helpers for the teacher-stacked residual corrector.

Reuses ``multiarch_hic.data.build_full_chrom_arrays`` verbatim (same CSV, same train-chrom
scalers, same feature order 9f / 10f(+HiC), same splits train 1..22\\{6,9} / val 6 / test 9)
and ``multiarch_hic.teacher.load_frozen_teacher`` for the frozen H1 Soffritto teacher.

The frozen teacher consumes the 9 teacher columns ``T`` (train-chrom z-scored, 2-stage
included) and produces per-bin log-probs ``teacher_logp`` [L, 16] (no grad, full chromosome,
zero initial hidden).  The residual model input is ``concat([teacher_logp, X], dim=-1)``
[L, 16 + nf] where ``X`` is the (z-scored) feature matrix: 9 base features or 10 with ``HiC``.

Segment protocol (train and eval use the SAME halo convention):
  * a chromosome input is zero-padded by ``context`` bins on both sides;
  * a segment covering output rows [s, s+t) reads padded rows [s, s+t + 2*context);
  * the model returns delta for the t centre rows only.
Eval covers every bin of the chromosome exactly once (segments of ``eval_len``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, build_full_chrom_arrays,
                                             feature_cols)
from transofritto.multiarch_hic.teacher import load_frozen_teacher

TEACHER_T_COLS = 9
N_CLASSES = 16


def resolve_nf(in_ch: int) -> int:
    return int(in_ch) - N_CLASSES


@torch.no_grad()
def compute_teacher_logp(teacher, T: np.ndarray, device: torch.device) -> np.ndarray:
    """Full-chromosome frozen teacher forward on teacher columns T [L, 9] -> logp [L, 16]."""
    x = torch.from_numpy(np.ascontiguousarray(T[None], dtype=np.float32)).to(device)
    out = teacher(x)[0].float().cpu().numpy().astype(np.float32)
    return out


def build_stack_data(csv_path: str, n_features: int = 9, hic_col: str = DEFAULT_HIC_COL,
                     train_chroms: Optional[Sequence[int]] = None,
                     val_chroms: Optional[Sequence[int]] = None,
                     test_chroms: Optional[Sequence[int]] = None,
                     teacher: Any = None, device: Optional[torch.device] = None,
                     teacher_scaling: str = "standard",
                     verbose: bool = False) -> Dict[str, Any]:
    """Full-chromosome arrays + frozen-teacher log-probs + residual-model inputs."""
    kw: Dict[str, Any] = dict(n_features=int(n_features), hic_col=hic_col,
                              teacher_scaling=teacher_scaling)
    if train_chroms is not None:
        kw["train_chroms"] = [int(c) for c in train_chroms]
    if val_chroms is not None:
        kw["val_chroms"] = [int(c) for c in val_chroms]
    if test_chroms is not None:
        kw["test_chroms"] = [int(c) for c in test_chroms]
    arrays, meta = build_full_chrom_arrays(csv_path, **kw)
    if teacher is None:
        raise ValueError("build_stack_data requires a frozen teacher")
    device = device or torch.device("cpu")
    teacher_logp: Dict[str, Dict[int, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    inp: Dict[str, Dict[int, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    for split in ("train", "val", "test"):
        for c, e in arrays[split].items():
            lp = compute_teacher_logp(teacher, e["T"], device)
            teacher_logp[split][int(c)] = lp
            inp[split][int(c)] = np.ascontiguousarray(
                np.concatenate([lp, e["X"].astype(np.float32)], axis=-1), dtype=np.float32)
    meta["selected_cols"] = feature_cols(int(n_features), hic_col)
    meta["stack_in_ch"] = N_CLASSES + int(n_features)
    meta["teacher_logp_rows"] = {sp: {int(c): int(v.shape[0]) for c, v in d.items()}
                                 for sp, d in teacher_logp.items()}
    if verbose:
        print(f"[stack_data] nf={n_features} hic_col={hic_col if n_features == 10 else None} "
              f"train rows={sum(e['X'].shape[0] for e in arrays['train'].values())} "
              f"in_ch={meta['stack_in_ch']}", flush=True)
    return {"arrays": arrays, "teacher_logp": teacher_logp, "inp": inp, "meta": meta}


def load_stack_teacher(cell: str = "H1", device: Optional[torch.device] = None,
                       ckpt: Optional[str] = None, hidden: Optional[int] = None,
                       layers: Optional[int] = None):
    return load_frozen_teacher(cell, device=device, ckpt=ckpt, hidden=hidden, layers=layers)


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------
class SegmentIndex:
    """All segments of a set of chromosomes for segment length T (outputs) + halo k."""

    def __init__(self, inp: Dict[int, np.ndarray], chroms: Sequence[int], T: int, k: int):
        self.T = int(T)
        self.k = int(k)
        self.chroms = [int(c) for c in chroms]
        self.padded = {c: np.ascontiguousarray(np.pad(inp[c], ((self.k, self.k), (0, 0))))
                       for c in self.chroms}
        self.lengths = {c: int(inp[c].shape[0]) for c in self.chroms}
        self.items: List[Tuple[int, int, int]] = []   # (chrom, start, t_valid)
        for c in self.chroms:
            L = self.lengths[c]
            for s in range(0, L, self.T):
                self.items.append((c, s, min(self.T, L - s)))

    def __len__(self) -> int:
        return len(self.items)

    def batch(self, idx: Sequence[int], device: torch.device):
        """Stack inputs [B, T+2k, C] (tail-padded with zeros) + targets [B, T, 16] + mask [B, T]."""
        B = len(idx)
        T, k = self.T, self.k
        C = self.padded[self.chroms[0]].shape[1]
        x = np.zeros((B, T + 2 * k, C), dtype=np.float32)
        y = np.zeros((B, T, N_CLASSES), dtype=np.float32)
        t = np.zeros((B, T, N_CLASSES), dtype=np.float32)
        mask = np.zeros((B, T), dtype=np.float32)
        for b, i in enumerate(idx):
            c, s, tv = self.items[i]
            p = self.padded[c]
            chunk = p[s:s + T + 2 * k]
            x[b, :chunk.shape[0]] = chunk       # tail segments stay zero-padded past chrom end
            y[b, :tv] = self.arrays_y[c][s:s + tv]
            if C >= N_CLASSES:      # features_only input has no teacher channels (targets unused)
                t[b, :tv] = p[s + k:s + k + tv, :N_CLASSES]
            mask[b, :tv] = 1.0
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
                torch.from_numpy(t).to(device), torch.from_numpy(mask).to(device))

    def bind_targets(self, arrays_y: Dict[int, np.ndarray]) -> "SegmentIndex":
        self.arrays_y = {c: np.ascontiguousarray(arrays_y[c], dtype=np.float32) for c in self.chroms}
        return self


@torch.no_grad()
def predict_chrom(model, inp_chrom: np.ndarray, device: torch.device,
                  eval_len: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Full-chromosome coverage: every bin predicted exactly once.

    Returns (delta [L, 16], teacher_logp [L, 16]).
    """
    was_training = model.training
    model.eval()
    k = model.context
    L, C = inp_chrom.shape
    padded = np.pad(inp_chrom, ((k, k), (0, 0))).astype(np.float32)
    delta = np.zeros((L, N_CLASSES), dtype=np.float32)
    for s in range(0, L, int(eval_len)):
        t = min(int(eval_len), L - s)
        x = torch.from_numpy(np.ascontiguousarray(padded[s:s + t + 2 * k][None])).to(device)
        d = model(x)[0].float().cpu().numpy()
        delta[s:s + t] = d
    if C >= N_CLASSES:
        t_logp = inp_chrom[:, :N_CLASSES].astype(np.float32).copy()
    else:  # features_only: no teacher channels
        t_logp = np.zeros((L, N_CLASSES), dtype=np.float32)
    if was_training:
        model.train()
    return delta, t_logp


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return (z - np.log(np.exp(z).sum(axis=-1, keepdims=True))).astype(np.float32)


@torch.no_grad()
def evaluate_stack_chrom(model, inp_chrom: np.ndarray, device: torch.device,
                         eval_len: int = 1024) -> Dict[str, Any]:
    """Returns delta, teacher_logp, final logp [L, 16] (float32)."""
    delta, t_logp = predict_chrom(model, inp_chrom, device, eval_len=eval_len)
    if inp_chrom.shape[1] >= N_CLASSES:
        logp = log_softmax_np(t_logp.astype(np.float64) + delta.astype(np.float64))
    else:  # features_only: delta is the logit vector itself
        logp = log_softmax_np(delta.astype(np.float64))
    return {"delta": delta, "teacher_logp": t_logp, "logp": logp, "features_only": inp_chrom.shape[1] < N_CLASSES}


def kl_batchmean_np(logp: np.ndarray, y: np.ndarray) -> float:
    """KL(q || p) batchmean over rows (float64) — identical to F.kl_div(...,'batchmean')."""
    logp = np.asarray(logp, dtype=np.float64)
    q = np.asarray(y, dtype=np.float64)
    # F.kl_div: y * (log y - logp), with 0*log0 = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(q > 0, q * (np.log(np.clip(q, 1e-300, None)) - logp), 0.0)
    return float(term.sum(axis=-1).mean())
