"""Data pipeline for the multi-architecture Hi-C experiments.

Reuses ``transofritto.hic_hybrid.data`` verbatim for the windowed models (same
chromosome-boundary-aware windows, same train-only scalers, same 5-tuple batches, same
teacher scaling), and builds matching per-chromosome full-sequence arrays for the
full-chromosome Soffritto protocol (same CSV, same train-chrom scaler, same feature order).

Feature sets (fixed order):
  * ``n_features=9``  : ``SOFFRITTO_TEACHER_COLS`` =
        [H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, gene_density, 2-stage]
  * ``n_features=10`` : the 9 base columns + ``hic_col`` as the 10th input channel
        (default ``HiC`` = hic_eig100; alternatives ``HiC_eig50``, ``HiC_eig250``,
        ``HiC_locoe50``).  The 10th column is z-scored with the same train-chrom scaler.

Splits (H1 default, identical to hic_hybrid): train = chroms 1..22 except 6 and 9 (mouse
cells: whatever the CSV has except 6 and 9), val = chr6, test = chr9.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from transofritto.hic_hybrid import data as hh_data
from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS, SOFFRITTO_TEACHER_COLS,
                                          TARGET_COLS, apply_scaler, build_datasets,
                                          build_dataloaders, file_sha256, fit_scaler,
                                          load_dataframe)

BASE_FEATURE_COLS: List[str] = list(SOFFRITTO_TEACHER_COLS)
HIC_COL_CHOICES: Tuple[str, ...] = ("HiC", "HiC_eig50", "HiC_eig250", "HiC_locoe50")
DEFAULT_HIC_COL: str = "HiC"
DEFAULT_SEQ_LEN: int = 32
DEFAULT_LABEL_LEN: int = 16
DEFAULT_PRED_LEN: int = 1


def feature_cols(n_features: int, hic_col: str = DEFAULT_HIC_COL) -> List[str]:
    """Return the ordered encoder input columns for 9f / 10f."""
    n_features = int(n_features)
    if n_features == 9:
        return list(BASE_FEATURE_COLS)
    if n_features == 10:
        if hic_col not in HIC_COL_CHOICES:
            raise ValueError(f"hic_col must be one of {HIC_COL_CHOICES}, got {hic_col!r}")
        return list(BASE_FEATURE_COLS) + [hic_col]
    raise ValueError(f"n_features must be 9 or 10, got {n_features}")


def build_window_data(csv_path: str,
                      n_features: int = 10,
                      hic_col: str = DEFAULT_HIC_COL,
                      train_chroms: Sequence[int] = DEFAULT_TRAIN_CHROMS,
                      val_chroms: Sequence[int] = DEFAULT_VAL_CHROMS,
                      test_chroms: Sequence[int] = DEFAULT_TEST_CHROMS,
                      seq_len: int = DEFAULT_SEQ_LEN,
                      label_len: int = DEFAULT_LABEL_LEN,
                      pred_len: int = DEFAULT_PRED_LEN,
                      teacher_scaling: str = "standard",
                      verbose: bool = False):
    """Windowed datasets identical to hic_hybrid's, with 9 or 10 input columns."""
    selected = feature_cols(n_features, hic_col)
    datasets, meta = build_datasets(
        csv_path, train_chroms=train_chroms, val_chroms=val_chroms, test_chroms=test_chroms,
        selected_cols=selected, teacher_cols=list(SOFFRITTO_TEACHER_COLS), target_cols=list(TARGET_COLS),
        seq_len=int(seq_len), label_len=int(label_len), pred_len=int(pred_len),
        scale_x=True, teacher_scaling=teacher_scaling, rt2_col="2-stage",
        allow_missing_hic=False, verbose=verbose)
    meta["n_features"] = int(n_features)
    meta["hic_col"] = (hic_col if int(n_features) == 10 else None)
    meta["base_feature_cols"] = list(BASE_FEATURE_COLS)
    return datasets, meta


def build_window_loaders(datasets, batch_size: int = 128, num_workers: int = 0,
                         seed: int = 42, drop_last_train: bool = True) -> Dict[str, DataLoader]:
    return build_dataloaders(datasets, batch_size=int(batch_size), num_workers=int(num_workers),
                             seed=int(seed), drop_last_train=bool(drop_last_train))


# ---------------------------------------------------------------------------
# Full-chromosome arrays (Soffritto protocol)
# ---------------------------------------------------------------------------
def build_full_chrom_arrays(csv_path: str,
                            n_features: int = 10,
                            hic_col: str = DEFAULT_HIC_COL,
                            train_chroms: Sequence[int] = DEFAULT_TRAIN_CHROMS,
                            val_chroms: Sequence[int] = DEFAULT_VAL_CHROMS,
                            test_chroms: Sequence[int] = DEFAULT_TEST_CHROMS,
                            teacher_scaling: str = "standard") -> Tuple[Dict[str, Dict[int, Dict[str, np.ndarray]]], Dict[str, object]]:
    """Per-chromosome full-sequence arrays, scaled exactly like ``build_window_data``.

    Returns ``arrays[split][chrom] = {"X": [L, n_features] float32 (train-chrom z-scored),
    "T": [L, 9] float32 (teacher cols, train-chrom z-scored), "Y": [L, 16] float32 targets,
    "row_idx": [L] int64 CSV row indices}`` and a metadata dict (scaler stats, counts).
    Memory: H1 train rows ~47k x 10 floats -> ~2 MB.
    """
    selected = feature_cols(n_features, hic_col)
    teacher_cols = list(SOFFRITTO_TEACHER_COLS)
    target_cols = list(TARGET_COLS)
    df = load_dataframe(csv_path, selected, teacher_cols, target_cols, allow_missing_hic=False)

    chrom_all = df["chrom"].astype(np.int64).to_numpy()
    train_chroms = [int(c) for c in train_chroms]
    val_chroms = [int(c) for c in val_chroms]
    test_chroms = [int(c) for c in test_chroms]
    avail = set(int(c) for c in np.unique(chrom_all))
    for name, cl in (("train", train_chroms), ("val", val_chroms), ("test", test_chroms)):
        absent = [c for c in cl if c not in avail]
        if absent:
            raise ValueError(f"{name} chroms not present in {csv_path}: {absent}")

    m_train = np.isin(chrom_all, train_chroms)
    X_raw = df[selected].to_numpy(dtype=np.float64)
    T_raw = df[teacher_cols].to_numpy(dtype=np.float64)
    scaler_x = fit_scaler(X_raw[m_train])
    X_all = apply_scaler(X_raw, scaler_x)
    if teacher_scaling == "standard":
        scaler_t = fit_scaler(T_raw[m_train])
        T_all = apply_scaler(T_raw, scaler_t)
    elif teacher_scaling == "raw":
        scaler_t = None
        T_all = T_raw.astype(np.float32)
    else:
        raise ValueError(f"teacher_scaling must be 'standard' or 'raw', got {teacher_scaling!r}")
    Y_all = df[target_cols].to_numpy(dtype=np.float32)
    row_idx_all = np.arange(len(df), dtype=np.int64)

    arrays: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {"train": {}, "val": {}, "test": {}}
    for split, cl in (("train", train_chroms), ("val", val_chroms), ("test", test_chroms)):
        for c in cl:
            m = chrom_all == c
            if not m.any():
                continue
            arrays[split][int(c)] = {
                "X": np.ascontiguousarray(X_all[m], dtype=np.float32),
                "T": np.ascontiguousarray(T_all[m], dtype=np.float32),
                "Y": np.ascontiguousarray(Y_all[m], dtype=np.float32),
                "row_idx": np.ascontiguousarray(row_idx_all[m], dtype=np.int64),
            }
    meta: Dict[str, object] = {
        "csv_path": os.path.abspath(csv_path),
        "csv_sha256": file_sha256(csv_path),
        "csv_rows": int(len(df)),
        "train_chroms": train_chroms, "val_chroms": val_chroms, "test_chroms": test_chroms,
        "selected_cols": selected, "n_features": int(n_features),
        "hic_col": (hic_col if int(n_features) == 10 else None),
        "teacher_cols": teacher_cols, "target_cols": target_cols,
        "scaler_x": scaler_x, "scaler_teacher": scaler_t, "teacher_scaling": teacher_scaling,
        "rows": {sp: {int(c): int(v["X"].shape[0]) for c, v in d.items()}
                 for sp, d in arrays.items()},
    }
    return arrays, meta


def window_target_slice(seq_len: int, pred_len: int) -> slice:
    """Row offsets (within a chromosome) that windowed models predict for ``pred_len=1``.

    A window starting at ``s`` (valid for ``s <= L - seq_len - pred_len``) predicts the row
    ``s + seq_len``; so the set of predicted rows is ``[seq_len, L - pred_len]``.
    For ``pred_len=1``: ``slice(seq_len, L)``.  Used to compute the Soffritto
    "window-matched" metrics on exactly the same target rows as the windowed models.
    """
    if int(pred_len) != 1:
        raise NotImplementedError("window_target_slice implemented for pred_len=1 only")
    return slice(int(seq_len), None)
