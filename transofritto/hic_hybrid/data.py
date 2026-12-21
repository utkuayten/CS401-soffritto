"""Data pipeline for the Hi-C + Informer + frozen-Soffritto-teacher hybrid.

Expected CSV columns (repo/transofritto/data/<cell>_genomic.csv or the augmented
transofritto/data/<cell>_genomic_hic.csv produced by the data-scientist agent):

    chrom, date, H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3,
    GC_content, gene_density, 2-stage, [HiC], target_1, ..., target_16

Design notes
------------
* Encoder input ``seq_x``: the 10 ``selected_cols`` (the 9 Soffritto features in fixed
  order + ``HiC``), standardized per column with a StandardScaler fit on TRAIN chroms only.
* Teacher input ``seq_x_teacher``: the 9 ``SOFFRITTO_TEACHER_COLS`` in fixed order.
  Empirical teacher validation on chr9 (see ``validate_teachers.py``) shows the published
  Soffritto checkpoints expect *standardized* inputs (KL is 4-20x lower than with raw
  inputs), matching how Soffritto was trained (``sklearn.StandardScaler`` fit on the
  concatenated training chromosomes).  Hence a second StandardScaler fit on TRAIN chroms
  only is applied by default (``teacher_scaling='standard'``); ``'raw'`` is kept for
  ablations.
* Windows never cross chromosome boundaries.  Row order in the CSV is (chrom, position);
  contiguous runs of equal ``chrom`` are detected by run-length encoding.
* ``__getitem__`` returns the 5-tuple
  ``(seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_teacher)``, all float32.
  - seq_x:         [seq_len, enc_in]
  - seq_y:         [label_len + pred_len, 16]  (history part = first label_len rows)
  - seq_x_mark:    [seq_len, 2]  -> [chrom_norm, date_norm]
  - seq_y_mark:    [label_len + pred_len, 2]
  - seq_x_teacher: [seq_len, 9]  (scaled for the teacher unless teacher_scaling='raw')
* The window starting at ``s_begin`` covers input rows ``[s_begin, s_begin+seq_len)``;
  the target rows are ``[s_begin+seq_len-label_len, s_begin+seq_len-label_len+label_len+pred_len)``.
  So ``seq_y[:, :label_len]`` = the last ``label_len`` input bins and ``seq_y[:, label_len:]``
  = the ``pred_len`` future bins.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Column definitions (fixed order!)
# ---------------------------------------------------------------------------
SOFFRITTO_TEACHER_COLS: List[str] = [
    "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3",
    "GC_content", "gene_density", "2-stage",
]
HIC_COL: str = "HiC"
DEFAULT_SELECTED_COLS: List[str] = SOFFRITTO_TEACHER_COLS + [HIC_COL]  # enc_in = 10
TARGET_COLS: List[str] = [f"target_{i}" for i in range(1, 17)]
RT2_COL: str = "2-stage"

DEFAULT_TRAIN_CHROMS: List[int] = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14,
                                   15, 16, 17, 18, 19, 20, 21, 22]
DEFAULT_VAL_CHROMS: List[int] = [6]
DEFAULT_TEST_CHROMS: List[int] = [9]

REQUIRED_BASE_COLS = ["chrom", "date"]


# ---------------------------------------------------------------------------
# Scaling helpers (mirror sklearn StandardScaler semantics, JSON serialisable)
# ---------------------------------------------------------------------------
def fit_scaler(x: np.ndarray) -> Dict[str, List[float]]:
    """Fit a per-column z-score scaler (ddof=0, zero-variance -> scale 1)."""
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    return {"mean": [float(v) for v in mean], "scale": [float(v) for v in scale]}


def apply_scaler(x: np.ndarray, scaler: Dict[str, Sequence[float]]) -> np.ndarray:
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    scale = np.asarray(scaler["scale"], dtype=np.float64)
    return ((np.asarray(x, dtype=np.float64) - mean) / scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class HiCHybridDataset(Dataset):
    """Chromosome-boundary-aware sliding-window dataset returning 5 tensors."""

    def __init__(self,
                 data_x: np.ndarray,
                 data_y: np.ndarray,
                 data_stamp: np.ndarray,
                 data_teacher: np.ndarray,
                 chrom_ids: np.ndarray,
                 seq_len: int,
                 label_len: int,
                 pred_len: int,
                 selected_cols: Sequence[str],
                 teacher_cols: Sequence[str] = SOFFRITTO_TEACHER_COLS,
                 rt2_col: str = RT2_COL,
                 split: str = "train",
                 row_indices: Optional[np.ndarray] = None):
        self.split = split
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        if self.label_len > self.seq_len:
            raise ValueError(f"label_len ({label_len}) must be <= seq_len ({seq_len})")
        if self.pred_len < 1:
            raise ValueError("pred_len must be >= 1")

        self.data_x = np.ascontiguousarray(data_x, dtype=np.float32)
        self.data_y = np.ascontiguousarray(data_y, dtype=np.float32)
        self.data_stamp = np.ascontiguousarray(data_stamp, dtype=np.float32)
        self.data_teacher = np.ascontiguousarray(data_teacher, dtype=np.float32)
        self.chrom_ids = np.asarray(chrom_ids)

        self.selected_cols = list(selected_cols)
        self.teacher_cols = list(teacher_cols)
        self.rt2_col = rt2_col
        self.rt2_idx = (self.selected_cols.index(rt2_col)
                        if rt2_col in self.selected_cols else None)

        self.valid_starts, self.window_chroms = build_valid_starts(
            self.chrom_ids, self.seq_len, self.pred_len)
        # CSV row indices (within the full CSV) if provided, for mapping predictions back
        self.row_indices = row_indices

    # -- window index construction -----------------------------------------
    def __len__(self) -> int:
        return int(self.valid_starts.shape[0])

    def __getitem__(self, index: int):
        s_begin = int(self.valid_starts[index])
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        seq_x_teacher = self.data_teacher[s_begin:s_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_teacher

    def target_row_indices(self) -> np.ndarray:
        """CSV-level row index of the first predicted (future) bin for every window."""
        base = self.valid_starts + self.seq_len  # first future bin (row index inside split)
        if self.row_indices is not None:
            return self.row_indices[base]
        return base

    def summary(self) -> Dict[str, object]:
        return {
            "split": self.split,
            "rows_in_split": int(self.chrom_ids.shape[0]),
            "num_windows": int(len(self)),
            "seq_len": self.seq_len,
            "label_len": self.label_len,
            "pred_len": self.pred_len,
            "chroms": sorted(int(c) for c in np.unique(self.chrom_ids)),
            "windows_per_chrom": {int(c): int(n) for c, n in
                                  zip(*np.unique(self.window_chroms, return_counts=True))},
            "rt2_idx": self.rt2_idx,
        }


def build_valid_starts(chrom_ids: np.ndarray, seq_len: int, pred_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return start offsets of all windows fully contained in one chromosome segment.

    A window starting at ``s`` uses rows ``[s, s + seq_len + pred_len)``.  Windows are only
    created inside contiguous runs of identical chromosome ids (run-length encoded).
    """
    chrom_ids = np.asarray(chrom_ids)
    n = chrom_ids.shape[0]
    span = seq_len + pred_len
    starts: List[np.ndarray] = []
    wchrom: List[np.ndarray] = []
    if n >= span:
        # boundaries where chrom id changes
        change = np.flatnonzero(chrom_ids[1:] != chrom_ids[:-1]) + 1
        seg_begin = np.concatenate(([0], change))
        seg_end = np.concatenate((change, [n]))
        for b, e in zip(seg_begin, seg_end):
            L = int(e - b)
            cnt = L - span + 1
            if cnt > 0:
                starts.append(np.arange(b, b + cnt, dtype=np.int64))
                wchrom.append(np.full(cnt, chrom_ids[b], dtype=np.int64))
    if starts:
        return np.concatenate(starts), np.concatenate(wchrom)
    return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)


# ---------------------------------------------------------------------------
# CSV loading / split building
# ---------------------------------------------------------------------------
def _normalise_chrom_list(x: Optional[Iterable[int]]) -> List[int]:
    if x is None:
        return []
    return [int(c) for c in x]


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataframe(csv_path: str,
                   selected_cols: Sequence[str],
                   teacher_cols: Sequence[str] = SOFFRITTO_TEACHER_COLS,
                   target_cols: Sequence[str] = TARGET_COLS,
                   allow_missing_hic: bool = False) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"CSV not found: {csv_path}.  For the real run the augmented CSV "
            f"<project>/data/<cell>_genomic_hic.csv must exist (Hi-C column added by the "
            f"data-scientist agent); for smoke tests generate a placeholder with "
            f"`python -m transofritto.hic_hybrid.make_placeholder_csv`.")
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_BASE_COLS + list(selected_cols) + list(teacher_cols) + list(target_cols)
               if c not in df.columns]
    if missing:
        if allow_missing_hic and set(missing) == {HIC_COL}:
            warnings.warn(f"[data] column '{HIC_COL}' missing in {csv_path}; filling with 0.0 (placeholder)")
            df[HIC_COL] = 0.0
        else:
            raise ValueError(f"CSV {csv_path} is missing required columns: {missing}. "
                             f"Available: {list(df.columns)}")
    if df[["chrom"] + list(selected_cols) + list(teacher_cols) + list(target_cols)].isna().any().any():
        raise ValueError(f"CSV {csv_path} contains NaNs in required columns")
    return df


def build_datasets(csv_path: str,
                   train_chroms: Sequence[int] = DEFAULT_TRAIN_CHROMS,
                   val_chroms: Sequence[int] = DEFAULT_VAL_CHROMS,
                   test_chroms: Sequence[int] = DEFAULT_TEST_CHROMS,
                   selected_cols: Sequence[str] = DEFAULT_SELECTED_COLS,
                   teacher_cols: Sequence[str] = SOFFRITTO_TEACHER_COLS,
                   target_cols: Sequence[str] = TARGET_COLS,
                   seq_len: int = 32,
                   label_len: int = 16,
                   pred_len: int = 1,
                   scale_x: bool = True,
                   teacher_scaling: str = "standard",
                   rt2_col: str = RT2_COL,
                   allow_missing_hic: bool = False,
                   verbose: bool = False) -> Tuple[Dict[str, HiCHybridDataset], Dict[str, object]]:
    """Load the CSV once, fit scalers on TRAIN chroms only and return ``{split: Dataset}``."""
    selected_cols = list(selected_cols)
    teacher_cols = list(teacher_cols)
    target_cols = list(target_cols)
    train_chroms = _normalise_chrom_list(train_chroms)
    val_chroms = _normalise_chrom_list(val_chroms)
    test_chroms = _normalise_chrom_list(test_chroms)
    if teacher_scaling not in ("standard", "raw"):
        raise ValueError(f"teacher_scaling must be 'standard' or 'raw', got {teacher_scaling!r}")

    df = load_dataframe(csv_path, selected_cols, teacher_cols, target_cols,
                        allow_missing_hic=allow_missing_hic)

    chrom_all = df["chrom"].astype(np.int64).to_numpy()
    avail = sorted(set(int(c) for c in np.unique(chrom_all)))
    for name, cl in (("train", train_chroms), ("val", val_chroms), ("test", test_chroms)):
        absent = [c for c in cl if c not in avail]
        if absent:
            raise ValueError(f"{name} chroms not present in {csv_path}: {absent}")

    m_train = np.isin(chrom_all, train_chroms)
    m_val = np.isin(chrom_all, val_chroms) if val_chroms else np.zeros(len(df), dtype=bool)
    m_test = np.isin(chrom_all, test_chroms) if test_chroms else np.zeros(len(df), dtype=bool)
    if m_train.sum() == 0:
        raise ValueError("train split is empty")

    # ---- scaling: fit on TRAIN rows only ---------------------------------
    X_raw = df[selected_cols].to_numpy(dtype=np.float64)
    T_raw = df[teacher_cols].to_numpy(dtype=np.float64)
    if scale_x:
        scaler_x = fit_scaler(X_raw[m_train])
        X_all = apply_scaler(X_raw, scaler_x)
    else:
        scaler_x = None
        X_all = X_raw.astype(np.float32)

    if teacher_scaling == "standard":
        scaler_teacher = fit_scaler(T_raw[m_train])
        T_all = apply_scaler(T_raw, scaler_teacher)
    else:
        scaler_teacher = None
        T_all = T_raw.astype(np.float32)

    Y_all = df[target_cols].to_numpy(dtype=np.float32)

    # ---- stamp features [chrom_norm, date_norm] (train-only range) -------
    date_all = df["date"].to_numpy(dtype=np.float64)
    d_min = float(date_all[m_train].min())
    d_max = float(date_all[m_train].max())
    d_denom = (d_max - d_min) if (d_max - d_min) != 0 else 1.0
    stamp_all = np.stack([
        ((chrom_all.astype(np.float64) - 1.0) / 23.0) - 0.5,
        (date_all - d_min) / d_denom - 0.5,
    ], axis=1).astype(np.float32)

    row_idx_all = np.arange(len(df), dtype=np.int64)

    datasets: Dict[str, HiCHybridDataset] = {}
    for split, mask in (("train", m_train), ("val", m_val), ("test", m_test)):
        if int(mask.sum()) == 0:
            continue
        datasets[split] = HiCHybridDataset(
            data_x=X_all[mask], data_y=Y_all[mask], data_stamp=stamp_all[mask],
            data_teacher=T_all[mask], chrom_ids=chrom_all[mask],
            seq_len=seq_len, label_len=label_len, pred_len=pred_len,
            selected_cols=selected_cols, teacher_cols=teacher_cols,
            rt2_col=rt2_col, split=split, row_indices=row_idx_all[mask],
        )

    meta: Dict[str, object] = {
        "csv_path": os.path.abspath(csv_path),
        "csv_sha256": file_sha256(csv_path),
        "csv_rows": int(len(df)),
        "train_chroms": train_chroms, "val_chroms": val_chroms, "test_chroms": test_chroms,
        "selected_cols": selected_cols,
        "teacher_cols": teacher_cols,
        "target_cols": target_cols,
        "enc_in": len(selected_cols),
        "teacher_dim": len(teacher_cols),
        "seq_len": int(seq_len), "label_len": int(label_len), "pred_len": int(pred_len),
        "scale_x": bool(scale_x),
        "teacher_scaling": teacher_scaling,
        "scaler_x": scaler_x,
        "scaler_teacher": scaler_teacher,
        "date_min": d_min, "date_max": d_max,
        "rt2_idx": datasets[next(iter(datasets))].rt2_idx,
        "splits": {k: v.summary() for k, v in datasets.items()},
    }
    if verbose:
        print(f"[data] {os.path.basename(csv_path)} rows={len(df)} "
              f"windows: " + ", ".join(f"{k}={len(v)}" for k, v in datasets.items()),
              flush=True)
    return datasets, meta


def build_dataloaders(datasets: Dict[str, HiCHybridDataset],
                      batch_size: int = 128,
                      num_workers: int = 0,
                      seed: int = 42,
                      drop_last_train: bool = True) -> Dict[str, DataLoader]:
    """Train loader is shuffled (seeded generator); val/test preserve genomic order."""
    loaders: Dict[str, DataLoader] = {}
    for split, ds in datasets.items():
        if split == "train":
            g = torch.Generator()
            g.manual_seed(int(seed))
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=True, drop_last=drop_last_train,
                num_workers=num_workers, generator=g,
                pin_memory=False, persistent_workers=False)
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False, drop_last=False,
                num_workers=num_workers, pin_memory=False)
    return loaders
