"""Option 6 — multi-scale windowed data pipeline (aligned to the multiarch_hic windows).

For every prediction bin ``p`` of the existing windowed protocol (window start
``s = p - seq_len``; valid windows never cross chromosome boundaries; targets
``p = seq_len .. L-1`` -> the SAME val chr6 / test chr9 windows as ``multiarch_hic``:
3,310 / 2,172 for H1, seq_len=32, pred_len=1) this builds:

  * ``fine``        : ``x[p - seq_len : p]``  -> ``[seq_len, C]``  (identical to the
                      ``seq_x`` tensor of the multiarch_hic window at the same start);
  * ``teacher_fine``: ``T[p - seq_len : p]``  -> ``[seq_len, 9]``  (train-z-scored teacher
                      columns; the frozen teacher's prob history is computed from this in the
                      model exactly as in multiarch_hic);
  * ``coarse``      : for every coarse scale ``(pool=P, n_tokens=N)`` the N average-pooled
                      feature blocks of size P bins that END at bin p:
                      token j (0 = oldest .. N-1 = newest) = mean of ``X[p-(N-j)*P :
                      p-(N-j-1)*P]`` (all bins strictly before p, same chromosome, from the
                      train-z-scored features).  A block is valid only if it lies completely
                      inside the chromosome (``p-(N-j)*P >= 0``); otherwise the token is
                      zero-filled and its mask is 0 (no padding/borrowing across chromosomes).
                      Example: scales [[10, 8], [100, 8]] = 8 tokens of 10-bin (0.5 Mb) blocks
                      covering 80 bins = 4 Mb + 8 tokens of 100-bin (5 Mb) blocks covering 800
                      bins = 40 Mb before the target bin;
  * ``teacher_hist``: the frozen teacher's 16-step probability history for the same fine
                      window + one zero pad step ``[17, 16]`` — precomputed offline with
                      the frozen teacher in batches (functionally identical to calling
                      ``multiarch_hic.teacher.teacher_prob_history(teacher, x_teacher)`` at
                      training time; the trainer's invariant check verifies the equality).
                      Computing it once removes the frozen BiLSTM from every optimizer step
                      (it was >50% of step time).  Only used in ``teacher_history`` mode;
                      no ground-truth target is involved.
  * ``target``      : ``Y[p]`` (16 fractions) — used in the loss only.

Scaling: identical to ``build_full_chrom_arrays`` (``multiarch_hic.data``): feature columns
``feature_cols(n_features, hic_col)`` (9 base, or 9 + ``HiC`` as 10th), z-score scaler fit
on TRAIN chromosomes only; teacher columns z-scored with train-chrom statistics.  Coarse
blocks are averages of the same train-z-scored features.  No target ever enters any input.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, DEFAULT_LABEL_LEN,
                                             DEFAULT_PRED_LEN, DEFAULT_SEQ_LEN, feature_cols)

DEFAULT_SCALES: List[Tuple[int, int]] = [(10, 8), (100, 8)]
COARSE_SCALE_CHOICES = {
    "none": [],
    "10x4": [(10, 4)],
    "10x8": [(10, 8)],
    "10x8,100x4": [(10, 8), (100, 4)],
    "10x8,100x8": [(10, 8), (100, 8)],
    "10x16,100x8": [(10, 16), (100, 8)],
    "10x8,100x8,1000x4": [(10, 8), (100, 8), (1000, 4)],
}


def parse_scales(spec: Any) -> List[Tuple[int, int]]:
    """Accept a preset name, a list of [pool, n] pairs, or a '10x8,100x8' string."""
    if spec is None:
        return list(DEFAULT_SCALES)
    if isinstance(spec, str):
        if spec in COARSE_SCALE_CHOICES:
            return list(COARSE_SCALE_CHOICES[spec])
        out = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            p, n = part.lower().split("x")
            out.append((int(p), int(n)))
        return out
    return [(int(p), int(n)) for p, n in spec]


class MSWindowDataset(Dataset):
    """Pre-materialised multi-scale windows for one split (chromosome-major order)."""

    def __init__(self, arrays_split: Dict[int, Dict[str, np.ndarray]], seq_len: int,
                 scales: Sequence[Tuple[int, int]], label_len: int = DEFAULT_LABEL_LEN,
                 pred_len: int = DEFAULT_PRED_LEN,
                 teacher_hist: Optional[Dict[int, np.ndarray]] = None):
        if int(pred_len) != 1:
            raise NotImplementedError("MSWindowDataset is implemented for pred_len=1")
        if int(label_len) > int(seq_len):
            raise ValueError("label_len must be <= seq_len")
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.scales = [(int(p), int(n)) for p, n in scales]
        self.chunks: List[Dict[str, np.ndarray]] = []
        self.chroms: List[int] = []
        n_total = 0
        for c in sorted(arrays_split.keys()):
            e = arrays_split[c]
            X = np.ascontiguousarray(e["X"], dtype=np.float32)
            T = np.ascontiguousarray(e["T"], dtype=np.float32)
            Y = np.ascontiguousarray(e["Y"], dtype=np.float32)
            ridx = np.ascontiguousarray(e["row_idx"], dtype=np.int64)
            L = int(X.shape[0])
            n = L - self.seq_len
            if n <= 0:
                continue
            C = X.shape[1]
            # fine windows: target p = seq_len + t  ->  x[p-seq_len:p] = x[t:t+seq_len]
            fine = np.lib.stride_tricks.sliding_window_view(X, self.seq_len, axis=0)  # [n, C, L?] no: [L-seq+1, C, seq]
            # np sliding_window_view(X, seq_len, axis=0): shape [L - seq_len + 1, C, seq_len]
            fine = np.ascontiguousarray(fine[:n].transpose(0, 2, 1), dtype=np.float32)   # [n, seq, C]
            tt = np.lib.stride_tricks.sliding_window_view(T, self.seq_len, axis=0)[:n].transpose(0, 2, 1)
            teacher_fine = np.ascontiguousarray(tt, dtype=np.float32)                     # [n, seq, 9]
            # coarse pooled blocks (same chromosome, strictly before p, full blocks only)
            ntoks = sum(N for _, N in self.scales)
            coarse = np.zeros((n, ntoks, C), dtype=np.float32)
            cmask = np.zeros((n, ntoks), dtype=np.float32)
            if ntoks:
                cs = np.concatenate([np.zeros((1, C), dtype=np.float64), np.cumsum(X.astype(np.float64), axis=0)], axis=0)
                p = (self.seq_len + np.arange(n, dtype=np.int64))                          # target bin per window
                o = 0
                for P, N in self.scales:
                    for j in range(N):
                        k = N - 1 - j                                                      # blocks from the end
                        b = p - k * P                                                      # block right edge (exclusive)
                        a = b - P
                        valid = a >= 0
                        a_c = np.clip(a, 0, L)
                        b_c = np.clip(b, 0, L)
                        mean = (cs[b_c] - cs[a_c]) / float(P)                              # [n, C]
                        mean = np.where(valid[:, None], mean, 0.0).astype(np.float32)
                        coarse[:, o + j, :] = mean
                        cmask[:, o + j] = valid.astype(np.float32)
                    o += N
            if teacher_hist is not None and int(c) in teacher_hist:
                th = np.ascontiguousarray(teacher_hist[int(c)], dtype=np.float32)
                if th.shape != (n, self.label_len + self.pred_len, 16):
                    raise ValueError(f"teacher_hist for chrom {c}: shape {th.shape}, expected "
                                     f"{(n, self.label_len + self.pred_len, 16)}")
            else:
                th = np.zeros((n, self.label_len + self.pred_len, 16), dtype=np.float32)
            self.chunks.append({
                "fine": fine, "teacher": teacher_fine, "coarse": coarse, "coarse_mask": cmask,
                "thist": th,
                "y": np.ascontiguousarray(Y[self.seq_len:], dtype=np.float32),
                "row_idx": np.ascontiguousarray(ridx[self.seq_len:], dtype=np.int64),
            })
            self.chroms.append(int(c))
            n_total += n
        self.n_total = int(n_total)
        if self.chunks:
            self._offsets = np.cumsum([0] + [int(ch["y"].shape[0]) for ch in self.chunks])

    def __len__(self) -> int:
        return self.n_total

    def locate(self, index: int) -> Tuple[int, int]:
        """Global index -> (chunk index, local index)."""
        ci = int(np.searchsorted(self._offsets, index, side="right") - 1)
        return ci, int(index - self._offsets[ci])

    def __getitem__(self, index: int):
        ci, li = self.locate(int(index))
        ch = self.chunks[ci]
        return (torch.from_numpy(ch["fine"][li]), torch.from_numpy(ch["coarse"][li]),
                torch.from_numpy(ch["coarse_mask"][li]), torch.from_numpy(ch["thist"][li]),
                torch.from_numpy(ch["y"][li]))

    def target_row_indices(self) -> np.ndarray:
        return np.concatenate([ch["row_idx"] for ch in self.chunks]) if self.chunks else np.zeros((0,), np.int64)

    def windows_per_chrom(self) -> Dict[int, int]:
        return {int(c): int(ch["y"].shape[0]) for c, ch in zip(self.chroms, self.chunks)}

    def summary(self) -> Dict[str, Any]:
        return {"rows": self.n_total, "seq_len": self.seq_len, "scales": self.scales,
                "windows_per_chrom": self.windows_per_chrom(),
                "n_coarse_tokens": sum(N for _, N in self.scales)}


@torch.no_grad()
def compute_teacher_hist_for_split(arrays_split: Dict[int, Dict[str, np.ndarray]],
                                   teacher: torch.nn.Module, seq_len: int, label_len: int,
                                   pred_len: int, device: str = "cpu", batch: int = 512
                                   ) -> Dict[int, np.ndarray]:
    """Frozen-teacher prob history ``[n_windows, label_len+pred_len, 16]`` per chromosome.

    ``hist[t] = exp(teacher(x_teacher[p-seq_len:p]))[-label_len:]`` + zero pad (pred_len) —
    the exact tensor ``multiarch_hic.teacher.teacher_prob_history`` returns for the fine
    window of target bin p, computed offline in batches of windows (same frozen teacher,
    same teacher-scaled 9-column window; no target involved).
    """
    from transofritto.multiarch_hic.teacher import teacher_prob_history

    teacher.eval()
    out: Dict[int, np.ndarray] = {}
    for c in sorted(arrays_split.keys()):
        T = np.ascontiguousarray(arrays_split[c]["T"], dtype=np.float32)
        L = int(T.shape[0])
        n = L - int(seq_len)
        if n <= 0:
            continue
        win = np.lib.stride_tricks.sliding_window_view(T, int(seq_len), axis=0)[:n].transpose(0, 2, 1)
        win = np.ascontiguousarray(win, dtype=np.float32)            # [n, seq, 9]
        hist = np.zeros((n, int(label_len) + int(pred_len), 16), dtype=np.float32)
        for b0 in range(0, n, int(batch)):
            xb = torch.from_numpy(win[b0:b0 + int(batch)]).to(device)
            h = teacher_prob_history(teacher, xb, int(label_len), int(pred_len), 16)
            hist[b0:b0 + int(batch)] = h.float().cpu().numpy()
        out[int(c)] = hist
    return out


def teacher_hist_cache_key(csv_path: str, csv_sha256: str, seq_len: int, label_len: int, pred_len: int) -> Dict[str, Any]:
    return {"csv_sha256": csv_sha256, "seq_len": int(seq_len), "label_len": int(label_len),
            "pred_len": int(pred_len), "teacher": "H1 frozen Soffritto BiLSTM h64 L4 (9 cols)",
            "format": "thist_v1"}


def build_ms_datasets(csv_path: str, n_features: int = 10, hic_col: str = DEFAULT_HIC_COL,
                      train_chroms: Sequence[int] = None, val_chroms: Sequence[int] = None,
                      test_chroms: Sequence[int] = None, seq_len: int = DEFAULT_SEQ_LEN,
                      label_len: int = DEFAULT_LABEL_LEN, pred_len: int = DEFAULT_PRED_LEN,
                      scales: Any = None, teacher_scaling: str = "standard",
                      teacher: Optional[torch.nn.Module] = None, teacher_hist_path: Optional[str] = None,
                      require_teacher_hist: bool = False, device: str = "cpu", cache_batch: int = 512):
    """Build ``{split: MSWindowDataset}`` + meta, using the multiarch_hic full-chrom arrays
    (same CSV, same feature columns, same train-only scalers, same window starts).

    Teacher history: if ``teacher_hist_path`` exists with a matching key it is loaded; else
    if ``teacher`` is given it is computed offline (batched) and saved there; otherwise zeros.
    """
    from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                              DEFAULT_VAL_CHROMS)
    from transofritto.multiarch_hic.data import build_full_chrom_arrays

    tc = list(train_chroms) if train_chroms is not None else list(DEFAULT_TRAIN_CHROMS)
    vc = list(val_chroms) if val_chroms is not None else list(DEFAULT_VAL_CHROMS)
    sc = list(test_chroms) if test_chroms is not None else list(DEFAULT_TEST_CHROMS)
    arrays, meta = build_full_chrom_arrays(csv_path, n_features=n_features, hic_col=hic_col,
                                           train_chroms=tc, val_chroms=vc, test_chroms=sc,
                                           teacher_scaling=teacher_scaling)
    key = teacher_hist_cache_key(csv_path, meta["csv_sha256"], int(seq_len), int(label_len), int(pred_len))
    key["split_sig"] = json.dumps({"train": tc, "val": vc, "test": sc}, sort_keys=True)
    cache: Optional[Dict[str, Dict[int, np.ndarray]]] = None
    if teacher_hist_path:
        loaded = load_teacher_hist_cache(teacher_hist_path, key)
        if loaded is not None:
            cache = loaded
            meta["teacher_hist_cache"] = {"path": teacher_hist_path, "status": "loaded"}
    if cache is None and teacher is not None:
        cache = {}
        for split in ("train", "val", "test"):
            if arrays.get(split):
                cache[split] = compute_teacher_hist_for_split(arrays[split], teacher, int(seq_len),
                                                              int(label_len), int(pred_len),
                                                              device=device, batch=int(cache_batch))
        if teacher_hist_path:
            save_teacher_hist_cache(teacher_hist_path, key, cache)
            meta["teacher_hist_cache"] = {"path": teacher_hist_path, "status": "computed+saved"}
    if require_teacher_hist and cache is None:
        raise RuntimeError("teacher_history mode requires the frozen-teacher probability history")
    sc_list = parse_scales(scales)
    ds: Dict[str, MSWindowDataset] = {}
    for split in ("train", "val", "test"):
        if arrays.get(split):
            ds[split] = MSWindowDataset(arrays[split], seq_len=seq_len, scales=sc_list,
                                        label_len=label_len, pred_len=pred_len,
                                        teacher_hist=(cache.get(split) if cache else None))
    meta = dict(meta)
    meta["scales"] = sc_list
    meta["seq_len"] = int(seq_len)
    meta["split_summaries"] = {k: v.summary() for k, v in ds.items()}
    return ds, meta


def save_teacher_hist_cache(path: str, key: Dict[str, Any], hist: Dict[str, Dict[int, np.ndarray]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: Dict[str, Any] = {"__key__": np.array(json.dumps(key))}
    for split, d in hist.items():
        for c, arr in d.items():
            payload[f"{split}__{int(c)}"] = arr
    tmp = path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, path)


def load_teacher_hist_cache(path: str, key: Dict[str, Any]) -> Optional[Dict[str, Dict[int, np.ndarray]]]:
    if not path or not os.path.exists(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        k = json.loads(str(z["__key__"]))
        if k != key:
            return None
        out: Dict[str, Dict[int, np.ndarray]] = {}
        for name in z.files:
            if name == "__key__" or "__" not in name:
                continue
            split, c = name.split("__")
            out.setdefault(split, {})[int(c)] = z[name]
        return out
    except Exception:
        return None


def build_ms_loaders(datasets: Dict[str, MSWindowDataset], batch_size: int = 128,
                     num_workers: int = 0, seed: int = 42, drop_last_train: bool = True) -> Dict[str, DataLoader]:
    loaders: Dict[str, DataLoader] = {}
    for split, d in datasets.items():
        shuffle = (split == "train")
        gen = torch.Generator()
        gen.manual_seed(int(seed) + (0 if split == "train" else 1))
        loaders[split] = DataLoader(d, batch_size=int(batch_size), shuffle=shuffle,
                                    num_workers=int(num_workers), drop_last=(bool(drop_last_train) and split == "train"),
                                    generator=gen, pin_memory=False)
    return loaders
