"""Protocol data builder: all 5 cell lines x {intra, loclo, loco} x {9f, 10f}.

Protocols (exact definitions; see README):

* ``intra``  — one cell. train chroms = all cell chroms \\ {6, 9}; per-cell StandardScaler
  fit on those train rows; val = chr6; test = chr9.
* ``loclo``  — leave-one-cell-line-out (Soffritto repo naming). Held-out cell ``h``:
  training cells = the other 4; each contributes chroms \\ {6, 9}; **one global scaler fit on
  the concatenated training rows of the 4 training cells**; val = chr6 of the 4 training
  cells (aggregate); test = chr9 of held-out cell ``h``.
* ``loco``   — leave-one-chromosome-out. Outer fold t: val chrom v(t) = 6 if t != 6 else 5;
  train chroms = all cell chroms \\ {t, v(t)}; scaler fit on fold train rows; val = v(t);
  test = t (evaluated once).

Splits are dicts keyed by string ``"<cell>:<chrom>"`` -> entry
``{"X": [L,nf] float32 scaled, "T": [L,9] float32 scaled (teacher cols), "Y": [L,16] float32,
"row_idx": [L] int64 CSV row indices, "cell": str, "chrom": int}``.
Canonical key order = (cell index in CELLS, chrom ascending).  No test leakage: scalers are fit
on protocol training rows only (``fit_rows`` counts them) and test rows never enter the fit.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from transofritto.hic_hybrid.data import apply_scaler, file_sha256, fit_scaler

from .cells import (BASE_FEATURE_COLS, CELLS, LOCO_VAL_CHROM_FOR_FOLD6, N_CLASSES, TARGET_COLS,
                    TEST_CHROM, VAL_CHROM, cell_chroms, cell_csv, cell_index, feature_cols)

PROTOCOLS: Tuple[str, ...] = ("intra", "loclo", "loco")

_RAW_CACHE: Dict[Tuple[str, int, str], Dict[str, Any]] = {}


def key_of(cell: str, chrom: int) -> str:
    return f"{cell}:{int(chrom)}"


def key_order(key: str) -> Tuple[int, int]:
    cell, chrom = key.rsplit(":", 1)
    return (cell_index(cell), int(chrom))


# ---------------------------------------------------------------------------
# Raw per-(cell, nf, hic_col) arrays from the CSV
# ---------------------------------------------------------------------------
def load_cell_raw(cell: str, n_features: int, hic_col: str = "HiC") -> Dict[str, Any]:
    """Per-chromosome raw (unscaled) arrays of one cell: X_raw [L,nf], T_raw [L,9], Y, row_idx."""
    nf = int(n_features)
    cache_key = (cell, nf, hic_col if nf == 10 else "-")
    if cache_key in _RAW_CACHE:
        return _RAW_CACHE[cache_key]
    csv_path = cell_csv(cell)
    xcols = feature_cols(nf, hic_col)
    usecols = ["chrom"] + list(BASE_FEATURE_COLS) + [c for c in xcols if c not in BASE_FEATURE_COLS] + TARGET_COLS
    df = pd.read_csv(csv_path, usecols=usecols)
    if df.isna().any().any():
        raise ValueError(f"CSV {csv_path} has NaNs in required columns")
    chrom_all = df["chrom"].astype(np.int64).to_numpy()
    raw = {
        "csv_path": csv_path, "csv_sha256": file_sha256(csv_path), "csv_rows": int(len(df)),
        "n_features": nf, "hic_col": (hic_col if nf == 10 else None), "selected_cols": xcols,
        "chroms": {}, "avail": sorted(int(c) for c in np.unique(chrom_all)),
    }
    X_raw = df[xcols].to_numpy(dtype=np.float64)
    T_raw = df[list(BASE_FEATURE_COLS)].to_numpy(dtype=np.float64)
    Y_all = df[TARGET_COLS].to_numpy(dtype=np.float32)
    rows = np.arange(len(df), dtype=np.int64)
    for c in raw["avail"]:
        m = chrom_all == c
        raw["chroms"][int(c)] = {
            "X_raw": np.ascontiguousarray(X_raw[m], dtype=np.float64),
            "T_raw": np.ascontiguousarray(T_raw[m], dtype=np.float64),
            "Y": np.ascontiguousarray(Y_all[m], dtype=np.float32),
            "row_idx": np.ascontiguousarray(rows[m], dtype=np.int64),
        }
    _RAW_CACHE[cache_key] = raw
    return raw


# ---------------------------------------------------------------------------
# Protocol split definitions
# ---------------------------------------------------------------------------
def loco_val_chrom(fold: int) -> int:
    """Pre-registered LOCO validation chromosome for outer test chromosome ``fold``."""
    t = int(fold)
    return LOCO_VAL_CHROM_FOR_FOLD6 if t == VAL_CHROM else VAL_CHROM


def resolve_splits(protocol: str, cell: Optional[str] = None, held_out: Optional[str] = None,
                   fold: Optional[int] = None) -> Dict[str, Any]:
    """Resolve the (cell, chrom) items of train / val / test for a protocol spec."""
    p = str(protocol).lower()
    if p == "intra":
        cell = cell or held_out
        if cell not in CELLS:
            raise ValueError(f"intra: cell must be one of {CELLS}, got {cell!r}")
        chroms = cell_chroms(cell)
        train_pairs = [(cell, c) for c in chroms if c not in (VAL_CHROM, TEST_CHROM)]
        val_pairs = [(cell, VAL_CHROM)]
        test_pairs = [(cell, TEST_CHROM)]
        return {"protocol": "intra", "cell": cell, "held_out": cell, "fold": None,
                "train_cells": [cell], "train_pairs": train_pairs, "val_pairs": val_pairs,
                "test_pairs": test_pairs, "val_chrom": VAL_CHROM, "test_chrom": TEST_CHROM,
                "train_chroms": [c for _, c in train_pairs]}
    if p == "loclo":
        h = held_out or cell
        if h not in CELLS:
            raise ValueError(f"loclo: held_out must be one of {CELLS}, got {h!r}")
        train_cells = [c for c in CELLS if c != h]
        train_pairs = [(c, ch) for c in train_cells for ch in cell_chroms(c)
                       if ch not in (VAL_CHROM, TEST_CHROM)]
        val_pairs = [(c, VAL_CHROM) for c in train_cells]
        test_pairs = [(h, TEST_CHROM)]
        return {"protocol": "loclo", "cell": h, "held_out": h, "fold": None,
                "train_cells": train_cells, "train_pairs": train_pairs, "val_pairs": val_pairs,
                "test_pairs": test_pairs, "val_chrom": VAL_CHROM, "test_chrom": TEST_CHROM,
                "train_chroms": sorted({ch for _, ch in train_pairs})}
    if p == "loco":
        if cell not in CELLS:
            raise ValueError(f"loco: cell must be one of {CELLS}, got {cell!r}")
        if fold is None:
            raise ValueError("loco requires --fold (outer test chromosome)")
        t = int(fold)
        chroms = cell_chroms(cell)
        if t not in chroms:
            raise ValueError(f"loco: fold {t} not a chromosome of {cell} ({chroms[0]}..{chroms[-1]})")
        v = loco_val_chrom(t)
        assert v != t and v in chroms
        train_pairs = [(cell, c) for c in chroms if c not in (t, v)]
        val_pairs = [(cell, v)]
        test_pairs = [(cell, t)]
        return {"protocol": "loco", "cell": cell, "held_out": cell, "fold": t,
                "train_cells": [cell], "train_pairs": train_pairs, "val_pairs": val_pairs,
                "test_pairs": test_pairs, "val_chrom": v, "test_chrom": t,
                "train_chroms": [c for _, c in train_pairs]}
    raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")


def protocol_tag(protocol: str, cell: Optional[str] = None, fold: Optional[int] = None) -> str:
    """Short canonical tag: intra_H1, loclo_H1, loco_H1_f05."""
    p = protocol.lower()
    if p == "intra":
        return f"intra_{cell}"
    if p == "loclo":
        return f"loclo_{cell}"
    return f"loco_{cell}_f{int(fold):02d}"


# ---------------------------------------------------------------------------
# Data build
# ---------------------------------------------------------------------------
def build_protocol_data(protocol: str, cell: Optional[str] = None, held_out: Optional[str] = None,
                        fold: Optional[int] = None, n_features: int = 9, hic_col: str = "HiC",
                        include_test: bool = True, max_train_rows: Optional[int] = None
                        ) -> Dict[str, Any]:
    """Build the split arrays + protocol scalers for one protocol spec.

    ``include_test=False`` never touches the test chromosomes (HPO / val-only runs).
    ``max_train_rows`` (smoke only) subsamples training rows per chromosome.
    """
    spec = resolve_splits(protocol, cell=cell, held_out=held_out, fold=fold)
    nf = int(n_features)
    hc = hic_col if nf == 10 else "HiC"
    cells_used = sorted({c for sp in ("train_pairs", "val_pairs", "test_pairs") for c, _ in spec[sp]})
    raws = {c: load_cell_raw(c, nf, hc) for c in cells_used}

    # ---- scaler fit rows: protocol TRAINING rows only ----
    fit_X, fit_T = [], []
    for (c, ch) in spec["train_pairs"]:
        e = raws[c]["chroms"][ch]
        if max_train_rows is not None and e["X_raw"].shape[0] > int(max_train_rows):
            sl = slice(0, int(max_train_rows))
        else:
            sl = slice(None)
        fit_X.append(e["X_raw"][sl])
        fit_T.append(e["T_raw"][sl])
    fit_X = np.concatenate(fit_X, axis=0)
    fit_T = np.concatenate(fit_T, axis=0)
    scaler_x = fit_scaler(fit_X)
    scaler_t = fit_scaler(fit_T)

    def _entries(pairs, limit=None):
        out: Dict[str, Any] = {}
        for (c, ch) in sorted(pairs, key=lambda p: (cell_index(p[0]), p[1])):
            e = raws[c]["chroms"][ch]
            sl = slice(0, int(limit)) if (limit is not None and e["X_raw"].shape[0] > int(limit)) else slice(None)
            out[key_of(c, ch)] = {
                "X": apply_scaler(e["X_raw"][sl], scaler_x),
                "T": apply_scaler(e["T_raw"][sl], scaler_t),
                "Y": np.ascontiguousarray(e["Y"][sl], dtype=np.float32),
                "row_idx": np.ascontiguousarray(e["row_idx"][sl], dtype=np.int64),
                "cell": c, "chrom": int(ch),
            }
        return out

    splits: Dict[str, Dict[str, Any]] = {
        "train": _entries(spec["train_pairs"], limit=max_train_rows),
        "val": _entries(spec["val_pairs"]),
        "test": _entries(spec["test_pairs"]) if include_test else {},
    }
    csv_sha = {c: raws[c]["csv_sha256"] for c in cells_used}
    n_rows = {sp: {k: int(v["Y"].shape[0]) for k, v in splits[sp].items()} for sp in splits}
    meta: Dict[str, Any] = {
        "protocol": spec["protocol"], "cell": spec["cell"], "held_out": spec["held_out"],
        "fold": spec["fold"], "tag": protocol_tag(spec["protocol"], spec["cell"], spec["fold"]),
        "n_features": nf, "hic_col": (hc if nf == 10 else None),
        "selected_cols": feature_cols(nf, hc),
        "teacher_cols": list(BASE_FEATURE_COLS), "target_cols": list(TARGET_COLS),
        "train_cells": spec["train_cells"], "val_chrom": spec["val_chrom"], "test_chrom": spec["test_chrom"],
        "train_keys": list(splits["train"].keys()), "val_keys": list(splits["val"].keys()),
        "test_keys": list(splits["test"].keys()),
        "train_chroms": spec["train_chroms"],
        "scaler_x": scaler_x, "scaler_t": scaler_t,
        "scaler_fit_rows": int(fit_X.shape[0]),
        "scaler_fit_rule": {
            "intra": "per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9})",
            "loclo": "one global StandardScaler fit on the concatenated train rows of the 4 training cells",
            "loco": "fold StandardScaler fit on the cell's train chroms (all \\ {t, v(t)})",
        }[spec["protocol"]],
        "rows": n_rows, "include_test": bool(include_test),
        "csv_sha256": csv_sha,
        "data_id": data_id(spec, nf, hc, scaler_x, scaler_t, csv_sha, include_test),
    }
    return {"spec": spec, "splits": splits, "scaler_x": scaler_x, "scaler_t": scaler_t,
            "meta": meta, "raws": raws}


def data_id(spec: Dict[str, Any], nf: int, hc: str, scaler_x: Dict[str, Any],
            scaler_t: Dict[str, Any], csv_sha: Dict[str, str], include_test: bool) -> str:
    """Stable hash of everything that defines the protocol data (splits, scalers, CSV bytes)."""
    h = hashlib.sha256()
    payload = {
        "protocol": spec["protocol"], "cell": spec["cell"], "fold": spec["fold"],
        "train": [key_of(c, ch) for c, ch in spec["train_pairs"]],
        "val": [key_of(c, ch) for c, ch in spec["val_pairs"]],
        "test": ([key_of(c, ch) for c, ch in spec["test_pairs"]] if include_test else []),
        "nf": int(nf), "hic_col": hc if int(nf) == 10 else None,
        "scaler_x": [round(v, 9) for v in scaler_x["mean"] + scaler_x["scale"]],
        "scaler_t": [round(v, 9) for v in scaler_t["mean"] + scaler_t["scale"]],
        "csv_sha256": {c: csv_sha[c] for c in sorted(csv_sha)},
    }
    h.update(repr(payload).encode())
    return h.hexdigest()[:16]


def scaler_rows(scaler: Dict[str, Any]) -> np.ndarray:
    return np.asarray(list(scaler["mean"]) + list(scaler["scale"]), dtype=np.float64)
