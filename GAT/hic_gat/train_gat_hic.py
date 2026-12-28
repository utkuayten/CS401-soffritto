#!/usr/bin/env python
"""Train GATxSoffritto (GATv2 + BiLSTM per-chromosome model) with optional Hi-C channel.

Protocol-honest by default:
  * train chroms = all chroms in the features file except val & test
    (human 1-22 except 6, 9; mouse 1-19 except 6, 9),
  * StandardScaler fit on concatenated TRAIN-chrom features only (labels never scaled),
  * best checkpoint (and early stopping) selected on VAL chromosome (chr6) KL,
  * TEST chromosome (chr9) forwarded ONCE after training with the best checkpoint.

`--protocol legacy` reproduces the old repo behaviour (chr6 included in training,
checkpoint selected / early-stopped on the TEST chromosome chr9) for comparison only.

Architecture is identical to `repo/GAT/train_intra_cell.py`:
  LocalGATEncoder = GATv2Conv(in_dim, gat_hidden, heads, dropout) -> ELU ->
                    LayerNorm(residual + proj if dims differ)
  GATxSoffritto   = GAT -> BiLSTM(lstm_hidden, layers, bidirectional) ->
                    Linear(2*lstm_hidden, 16) -> LogSoftmax
  Loss = KLDivLoss(reduction="batchmean"), one AdamW step per epoch accumulated over
  all training chromosomes (gradient per chromosome = that chromosome's full-chrom KL).

GAT layer backend (`--gat_impl`):
  auto  : torch_geometric GATv2Conv if importable, else pure-PyTorch TorchGATv2Conv
  pyg   : force torch_geometric GATv2Conv
  torch : force the pure-PyTorch fallback (same math, no PyG dependency)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.preprocessing import StandardScaler

try:
    from torch_geometric.nn import GATv2Conv as _PyGGATv2
except Exception:  # pragma: no cover
    _PyGGATv2 = None
try:
    import torch_geometric as _pyg_pkg
except Exception:  # pragma: no cover
    _pyg_pkg = None

BASE_COLS: List[str] = [
    "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1",
    "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage",
]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def find_project_root() -> Path:
    env = os.environ.get("TRANSOFRITTO_PROJECT_DIR")
    if env:
        return Path(env)
    # repo/GAT/hic_gat/train_gat_hic.py -> project = parents[3]
    return Path(__file__).resolve().parents[3]


def find_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Pure-PyTorch GATv2 fallback (same math as torch_geometric GATv2Conv)
# ---------------------------------------------------------------------------
class TorchGATv2Conv(nn.Module):
    """Minimal GATv2Conv replacement: forward(x, edge_index) -> [N, heads*out] (concat).

    Matches torch_geometric.nn.GATv2Conv (fully-connected attention, concat heads):
      alpha_ij = softmax_{j in N(i)+{i}}( LeakyReLU(a^T [W_r x_i + W_l x_j]) )
      out_i     = sum_j alpha_ij * W_l x_j   (+ bias)
      self-loops are assumed present in edge_index (build_full_edges adds them).
    """

    def __init__(self, in_channels: int, out_channels: int, heads: int = 1,
                 concat: bool = True, negative_slope: float = 0.2,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        assert concat, "fallback only implements concat=True"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=bias)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=bias)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.empty(heads * out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_l.weight)
        nn.init.xavier_uniform_(self.lin_r.weight)
        nn.init.zeros_(self.lin_l.bias)
        nn.init.zeros_(self.lin_r.bias)
        nn.init.xavier_uniform_(self.att)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        H, C = self.heads, self.out_channels
        n = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        x_l = self.lin_l(x).view(n, H, C)
        x_r = self.lin_r(x).view(n, H, C)
        xj = x_l[src]                                  # [E,H,C] neighbour value
        xi = x_r[dst]                                  # [E,H,C] target value
        alpha = F.leaky_relu(xi + xj, self.negative_slope)
        alpha = (alpha * self.att).sum(dim=-1)         # [E,H]
        if edge_attr is not None:                      # additive scalar bias on attention logits
            alpha = alpha + edge_attr.view(-1, 1).to(alpha.dtype)
        # softmax per (destination node, head) on flattened [n*H] arrays
        flat_idx = (dst.unsqueeze(-1) * H + torch.arange(H, device=x.device)).reshape(-1)  # [E*H]
        a_flat = alpha.reshape(-1)
        mx = torch.full((n * H,), float("-inf"), device=x.device, dtype=alpha.dtype)
        mx = mx.scatter_reduce(0, flat_idx, a_flat, reduce="amax", include_self=True)
        alpha = torch.exp(alpha - mx[flat_idx].view(-1, H))  # [E,H]
        denom = torch.zeros(n * H, device=x.device, dtype=alpha.dtype)
        denom = denom.index_add_(0, flat_idx, alpha.reshape(-1))
        alpha = alpha / denom[flat_idx].view(-1, H).clamp_min(1e-16)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        msg = x_l[src] * alpha.unsqueeze(-1)
        out = torch.zeros((n, H, C), device=x.device, dtype=x.dtype)
        out = out.index_add_(0, dst, msg)
        out = out.reshape(n, H * C)
        if self.bias is not None:
            out = out + self.bias
        return out


if _PyGGATv2 is not None:
    class BiasGATv2Conv(_PyGGATv2):  # type: ignore[misc,valid-type]
        """PyG GATv2Conv + additive scalar edge bias on the attention logits (Option 8B).

        alpha_ij = softmax_j( LeakyReLU(a^T [W_r x_i + W_l x_j]) + b_ij ),  b_ij = edge_attr[e].

        With ``edge_attr=None`` this is *exactly* ``GATv2Conv`` (same __init__ / RNG stream,
        same forward: ``propagate(edge_index, x=(x_l, x_r), alpha=alpha)`` ignores edge_attr
        in the message step).  Self-loop edges dropped/re-added by ``add_self_loops`` receive
        ``fill_value=0.0`` (no bias), so the bias only acts on the band-hop edges.
        """

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("fill_value", 0.0)
            super().__init__(*args, **kwargs)

        def edge_update(self, x_j, x_i, edge_attr, index, ptr, dim_size):
            from torch_geometric.utils import softmax as _pyg_softmax
            x = x_i + x_j
            x = F.leaky_relu(x, self.negative_slope)
            alpha = (x * self.att).sum(dim=-1)                 # [E, heads]
            if edge_attr is not None:
                ea = edge_attr.view(-1, 1) if edge_attr.dim() == 1 else edge_attr
                alpha = alpha + ea.to(alpha.dtype)             # broadcast over heads
            alpha = _pyg_softmax(alpha, index, ptr, dim_size)
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            return alpha
else:  # pragma: no cover
    BiasGATv2Conv = None


def make_gat_layer(gat_impl: str, edge_bias: bool = False):
    """Return (class, label) for the requested GAT implementation."""
    if gat_impl == "pyg":
        if _PyGGATv2 is None:
            raise RuntimeError("--gat_impl pyg requested but torch_geometric is not importable")
        return (BiasGATv2Conv if edge_bias else _PyGGATv2), ("pyg:GATv2Conv+edgebias" if edge_bias else "pyg:GATv2Conv")
    if gat_impl == "torch":
        return TorchGATv2Conv, ("torch:TorchGATv2Conv+edgebias" if edge_bias else "torch:TorchGATv2Conv")
    if _PyGGATv2 is not None:
        return ((BiasGATv2Conv if edge_bias else _PyGGATv2),
                ("pyg:GATv2Conv+edgebias" if edge_bias else "pyg:GATv2Conv"))
    return TorchGATv2Conv, ("torch:TorchGATv2Conv+edgebias" if edge_bias else "torch:TorchGATv2Conv")


# ---------------------------------------------------------------------------
# Graph / model (faithful to repo/GAT/train_intra_cell.py)
# ---------------------------------------------------------------------------
def build_full_edges(n: int, hop_list: Sequence[int] = (1, 2, 4), device=None) -> torch.Tensor:
    """Undirected multi-hop edges over the ENTIRE chromosome of length n (+ self loops)."""
    device = device or "cpu"
    src_chunks, dst_chunks = [], []
    for hop in hop_list:
        hop = int(hop)
        if hop <= 0 or hop >= n:
            continue
        i = torch.arange(0, n - hop, device=device, dtype=torch.long)
        j = i + hop
        src_chunks.append(torch.cat([i, j], 0))
        dst_chunks.append(torch.cat([j, i], 0))
    idx = torch.arange(n, device=device, dtype=torch.long)
    src_chunks.append(idx)
    dst_chunks.append(idx)
    src = torch.cat(src_chunks, 0)
    dst = torch.cat(dst_chunks, 0)
    return torch.stack([src, dst], 0)


class LocalGATEncoder(nn.Module):
    """GAT applied over the whole chromosome graph (identical to train_intra_cell.py).

    Option 8B: with ``edge_bias=True`` the GAT layer is :class:`BiasGATv2Conv`
    (GATv2Conv + additive scalar edge bias b_ij on the attention logits); with
    ``edge_bias=False`` it is the unmodified GATv2Conv and ``edge_attr`` is never passed.
    """

    def __init__(self, in_dim: int, hidden_dim: int, heads: int, dropout: float,
                 gat_impl: str = "auto", edge_bias: bool = False):
        super().__init__()
        self.dropout = dropout
        self.edge_bias = bool(edge_bias)
        gat_cls, label = make_gat_layer(gat_impl, edge_bias=self.edge_bias)
        self.gat_impl_label = label
        self.gat = gat_cls(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)
        self.out_dim = hidden_dim * heads
        self.norm = nn.LayerNorm(self.out_dim)
        self.proj = nn.Linear(in_dim, self.out_dim) if in_dim != self.out_dim else nn.Identity()

    def forward(self, x, edge_index, edge_attr=None):
        h0 = self.proj(x)
        h = F.dropout(x, p=self.dropout, training=self.training)
        if edge_attr is None:
            h = self.gat(h, edge_index)
        else:
            h = self.gat(h, edge_index, edge_attr=edge_attr)
        h = F.elu(h)
        return self.norm(h + h0)


class GatStackEncoder(nn.Module):
    """Option 9: ``n_layers >= 2`` stacked GATv2 layers over the full-chromosome graph.

    Layer i: ``h <- LayerNorm( ELU( GATv2_i(dropout(h)) ) + proj_i(h) )`` with
    ``out = gat_hidden * gat_heads`` for every layer (first layer ``in_dim -> out``, later
    layers ``out -> out``, residual projection only when dims differ).  Same edge_index
    (band hops + self-loops) and, with ``edge_bias=True``, the same Hi-C scalar edge bias
    (Option 8B) on every layer.  Only used when ``gat_layers > 1``; the default
    ``gat_layers == 1`` path builds the untouched :class:`LocalGATEncoder` (module names
    and RNG stream identical to the previous code).
    """

    def __init__(self, in_dim: int, hidden_dim: int, heads: int, dropout: float,
                 n_layers: int = 2, gat_impl: str = "auto", edge_bias: bool = False):
        super().__init__()
        self.dropout = float(dropout)
        self.edge_bias = bool(edge_bias)
        self.n_layers = int(n_layers)
        if self.n_layers < 2:
            raise ValueError("GatStackEncoder is for n_layers >= 2")
        gat_cls, label = make_gat_layer(gat_impl, edge_bias=self.edge_bias)
        self.gat_impl_label = label
        self.out_dim = int(hidden_dim) * int(heads)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.projs = nn.ModuleList()
        for i in range(self.n_layers):
            din = int(in_dim) if i == 0 else self.out_dim
            self.layers.append(gat_cls(din, int(hidden_dim), heads=int(heads), dropout=float(dropout),
                                       concat=True))
            self.norms.append(nn.LayerNorm(self.out_dim))
            self.projs.append(nn.Linear(din, self.out_dim) if din != self.out_dim else nn.Identity())

    def forward(self, x, edge_index, edge_attr=None):
        h = x
        for gat, norm, proj in zip(self.layers, self.norms, self.projs):
            h0 = proj(h)
            hd = F.dropout(h, p=self.dropout, training=self.training)
            if edge_attr is None:
                h = gat(hd, edge_index)
            else:
                h = gat(hd, edge_index, edge_attr=edge_attr)
            h = norm(F.elu(h) + h0)
        return h


class GATxSoffritto(nn.Module):
    """x [N,F] -> GAT over full graph -> z [N,D] -> BiLSTM -> fc -> log_softmax."""

    def __init__(self, in_dim: int, gat_hidden: int, gat_heads: int, lstm_hidden: int,
                 lstm_layers: int, out_dim: int, dropout: float = 0.1,
                 gat_impl: str = "auto", edge_bias: bool = False, gat_layers: int = 1):
        super().__init__()
        if int(gat_layers) <= 1:
            # default path — unchanged (identical module names / parameter init order)
            self.gat = LocalGATEncoder(in_dim, gat_hidden, gat_heads, dropout, gat_impl=gat_impl,
                                       edge_bias=edge_bias)
        else:
            self.gat = GatStackEncoder(in_dim, gat_hidden, gat_heads, dropout, n_layers=int(gat_layers),
                                       gat_impl=gat_impl, edge_bias=edge_bias)
        d = self.gat.out_dim
        self.lstm = nn.LSTM(d, lstm_hidden, lstm_layers, bidirectional=True)
        self.fc = nn.Linear(2 * lstm_hidden, out_dim)
        self.log_softmax = nn.LogSoftmax(dim=-1)
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.hidden = None

    def init_hidden(self, device):
        h0 = torch.zeros(2 * self.lstm_layers, self.lstm_hidden, device=device)
        c0 = torch.zeros(2 * self.lstm_layers, self.lstm_hidden, device=device)
        return (h0, c0)

    def reset_hidden(self, device):
        self.hidden = self.init_hidden(device)

    def forward_full(self, x: torch.Tensor, edge_index: torch.Tensor,
                     edge_attr: Optional[torch.Tensor] = None):
        if self.hidden is None:
            self.hidden = self.init_hidden(x.device)
        z = self.gat(x, edge_index, edge_attr)        # [N, D]
        out, self.hidden = self.lstm(z, self.hidden)  # [N, 2H]
        self.hidden = (self.hidden[0].detach(), self.hidden[1].detach())
        logits = self.fc(out)                         # [N, C]
        return self.log_softmax(logits)


# ---------------------------------------------------------------------------
# Metrics (identical formulas to repo/transofritto/hic_hybrid/exp.py)
# ---------------------------------------------------------------------------
def compute_metrics_from_logp(logp: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> Dict[str, float]:
    """logp: [N,16] log-probs; y: [N,16] target probabilities summing to 1."""
    logp = np.asarray(logp, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if logp.shape[0] == 0:
        return {}
    q = np.clip(y, 0.0, None)
    q = q / np.clip(q.sum(axis=1, keepdims=True), eps, None)
    p_raw = np.exp(logp)
    p = p_raw / np.clip(p_raw.sum(axis=1, keepdims=True), eps, None)

    kl = F.kl_div(torch.from_numpy(logp), torch.from_numpy(q), reduction="batchmean").item()
    diff = p - q
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    rmse = float(math.sqrt(mse))
    rho = []
    for pi, qi in zip(p, q):
        if np.std(pi) < 1e-12 or np.std(qi) < 1e-12:
            continue
        c = spearmanr(pi, qi).correlation
        if not np.isnan(c):
            rho.append(c)
    spearman = float(np.mean(rho)) if rho else float("nan")
    support = np.arange(p.shape[1], dtype=np.float64)
    wass = float(np.mean([wasserstein_distance(support, support, pi / pi.sum(), qi / qi.sum())
                          for pi, qi in zip(p, q)]))
    ks = float(np.mean([ks_2samp(pi, qi).statistic for pi, qi in zip(p, q)]))
    return {"KL": float(kl), "MAE": mae, "MSE": mse, "RMSE": rmse,
            "SpearmanR": spearman, "Wasserstein": wass, "KSstat": ks}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _get_chrom_key(npz_obj, chrom) -> str:
    c = str(chrom)
    candidates = [c, f"chr{c}", c.replace("chr", ""), f"chr{c.replace('chr', '')}"]
    for k in candidates:
        if k in npz_obj:
            return k
    raise KeyError(f"Chromosome key {chrom!r} not found. Available: {list(npz_obj.keys())[:12]}")


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def resolve_device(device: str) -> torch.device:
    if device in (None, "auto"):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(device)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_info(repo_root: Path) -> dict:
    info = {"git_commit": None, "dirty": None, "branch": None}
    try:
        info["git_commit"] = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
        info["branch"] = subprocess.run(
            ["git", "-C", str(repo_root), "branch", "--show-current"],
            capture_output=True, text=True, check=True).stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True, text=True, check=True).stdout.strip()
        info["dirty"] = bool(st)
    except Exception as e:  # pragma: no cover
        info["error"] = repr(e)
    return info


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _proc_mem_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:
        return None


def _mps_mem_mb() -> Optional[float]:
    try:
        if torch.backends.mps.is_available() and torch.mps.is_allocated():
            return round(torch.mps.current_allocated_memory() / 1e6, 1)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class GATHiCTrainer:
    def __init__(
        self,
        cell: str,
        features_file: str,
        labels_file: str,
        train_chroms: Sequence[str],
        val_chromosome: str,
        test_chromosome: str,
        selected_cols: Sequence[str],
        n_features_file: int,
        hop_list: Sequence[int] = (1, 2, 4),
        gat_hidden: int = 8,
        gat_heads: int = 2,
        gat_layers: int = 1,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.10,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        epochs: int = 100,
        grad_clip: float = 1.0,
        patience: int = 20,
        min_delta: float = 1e-5,
        seed: int = 42,
        device: str = "auto",
        protocol: str = "honest",
        gat_impl: str = "auto",
        hic_edge_mode: str = "none",
        hic_edge_kernel: str = "laplace",
        hic_edge_temp: float = 0.5,
        hic_edge_scale: float = 1.0,
        hic_edge_features_file: Optional[str] = None,
        hic_edge_col: int = 9,
        val_only: bool = False,
        log=print,
    ):
        self.cell = cell
        self.features_file = str(features_file)
        self.labels_file = str(labels_file)
        self.train_chroms = [str(c) for c in train_chroms]
        self.val_chromosome = str(val_chromosome)
        self.test_chromosome = str(test_chromosome)
        self.selected_cols = list(selected_cols)
        self.n_features_file = int(n_features_file)
        self.hop_list = tuple(int(h) for h in hop_list)
        self.gat_hidden = int(gat_hidden)
        self.gat_heads = int(gat_heads)
        self.gat_layers = int(gat_layers)
        assert self.gat_layers >= 1, "gat_layers must be >= 1"
        self.lstm_hidden = int(lstm_hidden)
        self.lstm_layers = int(lstm_layers)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.grad_clip = float(grad_clip)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.protocol = protocol
        self.gat_impl = gat_impl
        # ---- Option 8B: Hi-C edge bias (structure, not a node feature) ----
        assert hic_edge_mode in ("none", "similarity"), f"unknown hic_edge_mode {hic_edge_mode}"
        self.hic_edge_mode = hic_edge_mode
        self.hic_edge_kernel = str(hic_edge_kernel)
        self.hic_edge_temp = float(hic_edge_temp)
        self.hic_edge_scale = float(hic_edge_scale)
        self.hic_edge_features_file = (str(hic_edge_features_file) if hic_edge_features_file else None)
        self.hic_edge_col = int(hic_edge_col)
        self.val_only = bool(val_only)
        self._edge_attr_cache: Dict[str, torch.Tensor] = {}
        self.log = log

        assert protocol in ("honest", "legacy"), f"unknown protocol {protocol}"
        # column indices into the npz rows: [0..8] = base 9, [9] = Hi-C channel
        if len(selected_cols) == 9:
            assert selected_cols == BASE_COLS, f"9-feature selection must be the base 9 in order, got {selected_cols}"
            self.col_idx = list(range(9))
        else:
            # 10 columns: first 9 base + configurable 10th (named anything not in BASE_COLS)
            assert selected_cols[:9] == BASE_COLS, "selected_cols[0:9] must be the base 9 features in order"
            self.col_idx = list(range(10))
        self.in_dim = len(self.col_idx)

        self.model: Optional[GATxSoffritto] = None
        self.gat_impl_label: Optional[str] = None
        self.data: Dict[str, dict] = {}
        self._edge_cache: Dict[int, torch.Tensor] = {}
        self.scaler: Optional[StandardScaler] = None
        self.best_state = None
        self.best_sel_kl = float("inf")
        self.best_epoch = 0
        self.history: List[dict] = []
        self.duration_seconds = 0.0

    # -- data ---------------------------------------------------------------
    def prepare_data(self):
        F = np.load(self.features_file, allow_pickle=False)
        Y = np.load(self.labels_file, allow_pickle=False)
        all_keys = [str(k) for k in F.files]
        for k in all_keys:
            assert int(F[k].shape[1]) >= self.n_features_file, (
                f"features file {self.features_file} has {F[k].shape[1]} cols on chr{k}, need {self.n_features_file}")
        # scaler on TRAIN chroms only
        X_train = np.concatenate([F[_get_chrom_key(F, c)][:, self.col_idx] for c in self.train_chroms], axis=0)
        scaler = StandardScaler()
        scaler.fit(X_train)
        self.scaler = scaler

        needed = [(c, "train") for c in self.train_chroms]
        if self.val_chromosome not in self.train_chroms:
            needed.append((self.val_chromosome, "val"))
        if self.test_chromosome not in self.train_chroms and not self.val_only:
            needed.append((self.test_chromosome, "test"))
        for chrom, _role in needed:
            ck = _get_chrom_key(F, chrom)
            yk = _get_chrom_key(Y, chrom)
            xc = scaler.transform(F[ck][:, self.col_idx]).astype(np.float32)
            yc = np.ascontiguousarray(Y[yk]).astype(np.float32)
            assert xc.shape[0] == yc.shape[0], f"row mismatch chr{chrom}"
            x = torch.from_numpy(xc).to(self.device)
            y = torch.from_numpy(yc).to(self.device)
            self.data[str(chrom)] = {"x": x, "y": y, "n": int(x.size(0)), "role": _role}
        # ---- Option 8B: raw Hi-C eigenvector per bin (edge bias signal; never a node feature here) ----
        if self.hic_edge_mode != "none":
            assert self.hic_edge_features_file, "hic_edge_mode != none requires an edge features file"
            FE = np.load(self.hic_edge_features_file, allow_pickle=False)
            for chrom, _role in needed:
                ck = _get_chrom_key(FE, chrom)
                e = np.ascontiguousarray(FE[ck][:, self.hic_edge_col]).astype(np.float32)
                assert e.shape[0] == self.data[str(chrom)]["n"], (
                    f"Hi-C edge column row mismatch chr{chrom}: {e.shape[0]} vs {self.data[str(chrom)]['n']}")
                valid = np.isfinite(e) & (e != 0.0)      # masked Hi-C bins are stored as 0.0
                self.data[str(chrom)]["eig"] = torch.from_numpy(e).to(self.device)
                self.data[str(chrom)]["valid"] = torch.from_numpy(valid).to(self.device)
            self.data[self.train_chroms[0]]["eig"]  # sanity: present
        in_dim = int(self.data[self.train_chroms[0]]["x"].shape[1])
        out_dim = int(self.data[self.train_chroms[0]]["y"].shape[1])
        assert in_dim == self.in_dim, f"in_dim {in_dim} != selected cols {self.in_dim}"
        return in_dim, out_dim

    def _edges(self, n: int) -> torch.Tensor:
        ei = self._edge_cache.get(n)
        if ei is None:
            ei = build_full_edges(n, hop_list=self.hop_list, device="cpu").to(self.device)
            self._edge_cache[n] = ei
        return ei

    def _edge_attr(self, chrom: str) -> Optional[torch.Tensor]:
        """Option 8B: scalar Hi-C edge bias per band-hop edge, b_ij = s * (k_ij - 1) <= 0.

        k_ij = exp(-|eig_i - eig_j| / tau)        (kernel='laplace')
             = exp(-(eig_i - eig_j)^2 / (2 tau^2)) (kernel='gauss')
        multiplied by valid_i * valid_j (masked Hi-C bins, raw 0.0, are excluded) and mapped to
        [-s, 0]: edges between Hi-C-similar valid bins keep bias ~0; dissimilar / masked edges are
        penalised by up to s attention logits.  self-loops re-added by PyG get bias 0.
        Computed per chromosome from that chromosome's edge_index only (never crosses chroms).
        """
        if self.hic_edge_mode == "none":
            return None
        ca = self._edge_attr_cache.get(chrom)
        if ca is None:
            d = self.data[chrom]
            ei = self._edges(d["n"])
            eig, valid = d["eig"], d["valid"]
            src, dst = ei[0], ei[1]
            de = (eig[src] - eig[dst]).abs()
            if self.hic_edge_kernel == "laplace":
                k = torch.exp(-de / max(self.hic_edge_temp, 1e-8))
            elif self.hic_edge_kernel == "gauss":
                k = torch.exp(-(de * de) / (2.0 * max(self.hic_edge_temp, 1e-8) ** 2))
            else:
                raise ValueError(f"unknown hic_edge_kernel {self.hic_edge_kernel!r}")
            k = k * (valid[src] & valid[dst]).float()
            bias = self.hic_edge_scale * (k - 1.0)
            ca = bias.view(-1, 1).to(self.device).contiguous()
            self._edge_attr_cache[chrom] = ca
        return ca

    # -- model / training ---------------------------------------------------
    def build_model(self, in_dim: int, out_dim: int):
        set_seeds(self.seed)
        self.model = GATxSoffritto(
            in_dim=in_dim,
            gat_hidden=self.gat_hidden,
            gat_heads=self.gat_heads,
            lstm_hidden=self.lstm_hidden,
            lstm_layers=self.lstm_layers,
            out_dim=out_dim,
            dropout=self.dropout,
            gat_impl=self.gat_impl,
            edge_bias=(self.hic_edge_mode != "none"),
            gat_layers=self.gat_layers,
        ).to(self.device)
        self.gat_impl_label = self.model.gat.gat_impl_label

    def _chrom_kl(self, chrom: str, train: bool) -> float:
        assert self.model is not None
        d = self.data[chrom]
        x, y = d["x"], d["y"]
        self.model.reset_hidden(x.device)
        ei = self._edges(d["n"])
        log_q = self.model.forward_full(x, ei, self._edge_attr(chrom))
        loss = F.kl_div(log_q, y, reduction="batchmean")
        if train:
            loss.backward()
        return float(loss.detach())

    @torch.no_grad()
    def _predict_logp(self, chrom: str) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        d = self.data[chrom]
        x = d["x"]
        self.model.reset_hidden(x.device)
        ei = self._edges(d["n"])
        log_q = self.model.forward_full(x, ei, self._edge_attr(chrom))
        return log_q.detach().cpu().numpy().astype(np.float64)

    def _save_best(self):
        assert self.model is not None
        self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def fit(self) -> "GATHiCTrainer":
        t_start = time.time()
        # everything that consumes RNG happens after set_seeds()
        set_seeds(self.seed)
        in_dim, out_dim = self.prepare_data()
        self.build_model(in_dim, out_dim)
        assert self.model is not None
        self.log(f"[train] device={self.device} gat_impl={self.gat_impl_label} in_dim={in_dim} out_dim={out_dim} "
                 f"seed={self.seed} protocol={self.protocol}")
        self.log(f"[train] features={self.features_file} labels={self.labels_file}")
        self.log(f"[train] train_chroms={self.train_chroms} val={self.val_chromosome} test={self.test_chromosome}")
        self.log(f"[train] selected_cols={self.selected_cols}")

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        selection_split = "val" if self.protocol == "honest" else "test"
        bad_epochs = 0
        self.best_sel_kl = float("inf")
        self.best_epoch = 0
        self.history = []
        epochs_run = 0

        for ep in range(1, self.epochs + 1):
            epochs_run = ep
            t_ep = time.time()
            self.model.train()
            opt.zero_grad(set_to_none=True)
            train_loss = 0.0
            for k in self.train_chroms:
                train_loss += self._chrom_kl(k, train=True)
            train_loss /= max(1, len(self.train_chroms))
            if self.grad_clip and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            opt.step()
            if self.device.type == "mps":
                torch.mps.synchronize()
            t_train = time.time() - t_ep

            # --- validation / selection evaluation (no grad) ---
            t_v = time.time()
            val_kl = None
            test_kl = None
            with torch.no_grad():
                self.model.eval()
                if self.val_chromosome not in self.train_chroms:
                    val_kl = self._chrom_kl(self.val_chromosome, train=False)
                if self.protocol == "legacy":
                    # old behaviour: selection on test chr9; val only logged for info
                    test_kl = self._chrom_kl(self.test_chromosome, train=False)
                    sel_kl = test_kl
                else:
                    sel_kl = val_kl
            t_val = time.time() - t_v

            improved = (self.best_sel_kl - sel_kl) > self.min_delta
            if improved:
                self.best_sel_kl = sel_kl
                self.best_epoch = ep
                self._save_best()
                bad_epochs = 0
            else:
                bad_epochs += 1

            rec = {
                "epoch": ep,
                "train_kl": train_loss,
                "val_kl": val_kl,
                "sel_kl": sel_kl,
                "sel_split": selection_split,
                "best_sel_kl": self.best_sel_kl,
                "best_epoch": self.best_epoch,
                "improved": bool(improved),
                "train_sec": round(t_train, 4),
                "eval_sec": round(t_val, 4),
                "epoch_sec": round(time.time() - t_ep, 4),
                "mem_rss_mb": _proc_mem_mb(),
            }
            if test_kl is not None:
                rec["test_kl_during_training"] = test_kl
            self.history.append(rec)

            test_note = f" | test_KL={test_kl:.6f}" if test_kl is not None else ""
            self.log(f"epoch {ep:03d} | train_KL={train_loss:.6f} | val_KL={'n/a' if val_kl is None else f'{val_kl:.6f}'}"
                     f"{test_note} | best_{selection_split}={self.best_sel_kl:.6f}@{self.best_epoch:03d} "
                     f"| {rec['epoch_sec']:.3f}s")

            if bad_epochs >= self.patience:
                self.log(f"Early stop at epoch {ep:03d} (best {selection_split}_KL={self.best_sel_kl:.6f} @ epoch {self.best_epoch})")
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        if self.device.type == "mps":
            torch.mps.synchronize()
        self.duration_seconds = time.time() - t_start
        self.epochs_run = epochs_run
        self.selection_split = selection_split
        return self

    # -- final evaluation (best checkpoint restored) ------------------------
    def final_eval(self) -> dict:
        assert self.model is not None
        self.model.eval()
        out = {"best_epoch": self.best_epoch, "epochs_run": self.epochs_run,
               "selection_split": self.selection_split, "best_sel_kl": float(self.best_sel_kl)}
        preds = {}
        splits = [("val", self.val_chromosome)] + ([] if self.val_only else [("test", self.test_chromosome)])
        for split, chrom in splits:
            if chrom not in self.data:          # val_only: test chrom is never loaded
                continue
            d = self.data[chrom]
            logp = self._predict_logp(chrom)
            y = d["y"].detach().cpu().numpy().astype(np.float64)
            m = compute_metrics_from_logp(logp, y)
            kl32 = float(F.kl_div(torch.from_numpy(logp), torch.from_numpy(y), reduction="batchmean").item())
            m["KL_batchmean_rows"] = kl32
            out[split] = m
            preds[split] = (logp, y)
        out["_preds"] = preds
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train GATxSoffritto (GATv2 + BiLSTM) with optional Hi-C 10th feature.")
    ap.add_argument("--cell", type=str, default="H1")
    ap.add_argument("--features_file", type=str, default=None,
                    help="Default: <project>/data/gat_hic/<cell>_features_hic.npz for n_features=10, "
                         "<project>/repo/GAT/data/<cell>_features.npz for n_features=9.")
    ap.add_argument("--labels_file", type=str, default=None,
                    help="Default: <project>/repo/GAT/data/<cell>_labels.npz")
    ap.add_argument("--train_chroms", "--train_chromosomes", dest="train_chroms", nargs="+", type=str, default=None,
                    help="Default: all chroms in features file except val/test.")
    ap.add_argument("--val_chromosome", type=str, default="6")
    ap.add_argument("--test_chromosome", type=str, default="9")
    ap.add_argument("--n_features", type=int, choices=[9, 10], default=10,
                    help="9 = base 9 features only; 10 = base 9 + 10th Hi-C column (default 10).")
    ap.add_argument("--hic_col_name", type=str, default="HiC",
                    help="Name of the 10th feature column (metadata only; default 'HiC').")
    ap.add_argument("--selected_cols", nargs="+", type=str, default=None,
                    help="Optional explicit ordered feature names (base 9 + optional 10th == --hic_col_name).")
    ap.add_argument("--hop_list", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--gat_hidden", type=int, default=8)
    ap.add_argument("--gat_heads", type=int, default=2)
    ap.add_argument("--gat_layers", type=int, default=1, help="GATv2 layers stacked (default 1 = original model)")
    ap.add_argument("--lstm_hidden", type=int, default=64)
    ap.add_argument("--lstm_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--min_delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto", help="auto | mps | cpu | cuda")
    ap.add_argument("--gat_impl", type=str, default="auto", choices=["auto", "pyg", "torch"])
    ap.add_argument("--protocol", type=str, default="honest", choices=["honest", "legacy"],
                    help="honest: select/early-stop on val chr6, test chr9 only after training. "
                         "legacy: add chr6 to train, select/early-stop on test chr9 (old repo behaviour).")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--model_out", type=str, default=None)
    ap.add_argument("--pred_out", type=str, default=None)
    ap.add_argument("--metrics_out", type=str, default=None)
    ap.add_argument("--run_meta_out", type=str, default=None)
    ap.add_argument("--run_id", type=str, default=None)
    ap.add_argument("--record_root", type=str, default=None,
                    help=".ivmex/experiments root; default <project>/../.ivmex/experiments")
    # ---- Option 8B: Hi-C edge bias (Hi-C eigenvector used as graph structure, not a node feature) ----
    ap.add_argument("--hic_edge_mode", type=str, default="none", choices=["none", "similarity"],
                    help="none: unchanged GATxSoffritto. similarity: add a scalar Hi-C-similarity bias to the GATv2 attention logits of the band-hop edges.")
    ap.add_argument("--hic_edge_kernel", type=str, default="laplace", choices=["laplace", "gauss"])
    ap.add_argument("--hic_edge_temp", type=float, default=0.5, help="kernel temperature tau (eig100 units, ~N(0,1))")
    ap.add_argument("--hic_edge_scale", type=float, default=1.0, help="bias scale s: b_ij = s * (k_ij - 1) in [-s, 0]")
    ap.add_argument("--hic_edge_features_file", type=str, default=None,
                    help="npz with the raw Hi-C column for edge bias (default: <project>/data/gat_hic/<cell>_features_hic.npz; for H1 candidates pass the matching candidate file)")
    ap.add_argument("--hic_edge_col", type=int, default=9, help="column index of the raw Hi-C eigenvector in the edge features file")
    ap.add_argument("--val_only", action="store_true",
                    help="HPO/tuning mode: do not load the test chromosome at all; final_eval only on val (test is never built).")
    ap.add_argument("--no_record", action="store_true", help="Do not write a .ivmex experiment record.")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--objective", type=str, default=None)
    return ap.parse_args(argv)


def build_record(record_root: Path, run_id: str, meta: dict, metrics_payload: dict, out_dir: Path,
                 objective: str, tags: Sequence[str], conclusion: str, record_dir: Optional[Path] = None):
    """Write .ivmex/experiments/<run_id>/{run.json, notes.md, config/, logs/} per experiment-tracking skill."""
    rdir = Path(record_dir) if record_dir else Path(record_root) / run_id
    (rdir / "config").mkdir(parents=True, exist_ok=True)
    (rdir / "logs").mkdir(parents=True, exist_ok=True)
    (rdir / "artifacts").mkdir(parents=True, exist_ok=True)

    fin = metrics_payload["final"]
    run = {
        "run_id": run_id,
        "created_at": meta["created_at"],
        "owner_agent": "ml-trainer",
        "objective": objective,
        "status": "completed",
        "model": {
            "name": "GATxSoffritto (GATv2 + BiLSTM, per-chromosome full graph)",
            "params_total": meta["params_total"],
            "gat_impl": meta["gat_impl"],
            "in_dim": meta["hyperparameters"]["n_features"],
        },
        "dataset": {
            "name": Path(meta["features_file"]).name,
            "version_or_hash": meta["features_sha256"],
            "labels_file": meta["labels_file"],
            "labels_sha256": meta["labels_sha256"],
            "split": f"train={meta['split']['train']} val={meta['split']['val']} test={meta['split']['test']}",
            "rows": meta["rows_total"],
            "rows_per_split": meta["rows_per_split"],
            "selected_cols": meta["selected_cols"],
        },
        "seed": meta["seed"],
        "code": {
            "git_commit": meta["code"].get("git_commit"),
            "dirty": meta["code"].get("dirty"),
            "branch": meta["code"].get("branch"),
            "entrypoint": "transofritto/repo/GAT/hic_gat/train_gat_hic.py",
        },
        "environment": meta["environment"],
        "hyperparameters": meta["hyperparameters"],
        "metrics": {
            "best_epoch": fin["best_epoch"],
            "epochs_run": fin["epochs_run"],
            "selection_split": fin["selection_split"],
            "best_sel_kl": fin["best_sel_kl"],
            "val": fin["val"],
            "test": fin.get("test"),
            "test_reload_check_abs_delta": fin.get("test_reload_check_abs_delta"),
        },
        "history": metrics_payload["history"],
        "eval_protocol": meta["eval_protocol"],
        "artifacts": {
            "checkpoints": [meta["outputs"]["model_out"]],
            "predictions": [meta["outputs"]["pred_out"], meta["outputs"]["preds_val_out"]],
            "figures": [],
            "reports": [meta["outputs"]["metrics_out"], meta["outputs"]["run_meta_out"]],
            "run_dir": str(out_dir),
        },
        "hardware": {
            "device": meta["device"],
            "gpu_count": 1 if meta["device"] == "mps" else 0,
            "device_name": meta["environment"]["device_name"],
            "peak_memory": meta.get("peak_memory_note"),
        },
        "duration_seconds": meta["duration_seconds"],
        "cost_note": f"local Apple Silicon ({meta['environment']['device_name']}), {meta['duration_seconds']:.1f}s",
        "parent_run": None,
        "tags": list(tags),
        "conclusion": conclusion,
    }
    (rdir / "run.json").write_text(json.dumps(run, indent=2, default=str))
    (rdir / "config" / "resolved_config.json").write_text(json.dumps(meta, indent=2, default=str))
    (rdir / "config" / "command.txt").write_text(meta.get("command", "") + "\n")

    # copy log if exists
    log_src = out_dir / "train.log"
    if log_src.exists():
        (rdir / "logs" / "train.log").write_text(log_src.read_text())

    # notes.md
    lines = []
    lines.append(f"# Run {run_id}\n")
    lines.append(f"- **created_at:** {meta['created_at']}")
    lines.append("- **owner:** ml-trainer")
    lines.append("- **status:** completed")
    lines.append(f"- **objective:** {objective}\n")
    lines.append("## What was run\n")
    lines.append(f"- cell: {meta['cell']}; protocol: **{meta['protocol']}**; device: `{meta['device']}`; GAT impl: `{meta['gat_impl']}`")
    lines.append(f"- features: `{meta['features_file']}` (sha256 `{meta['features_sha256'][:16]}…`), n_features={meta['hyperparameters']['n_features']}")
    lines.append(f"- selected_cols ({len(meta['selected_cols'])}): {meta['selected_cols']}")
    lines.append(f"- split: train={meta['split']['train']} val={meta['split']['val']} test={meta['split']['test']}")
    lines.append(f"- rows: {meta['rows_per_split']}")
    lines.append(f"- hyperparameters: {json.dumps(meta['hyperparameters'])}")
    lines.append(f"- seed: {meta['seed']}")
    lines.append(f"- code: commit {meta['code'].get('git_commit')} branch {meta['code'].get('branch')} dirty={meta['code'].get('dirty')}")
    lines.append(f"- log: `{out_dir / 'train.log'}`")
    lines.append(f"- artifacts: `{meta['outputs']}`\n")
    lines.append("## Eval protocol\n")
    lines.append(meta["eval_protocol"] + "\n")
    lines.append("## Training history\n")
    lines.append("| epoch | train KL | val KL | sel KL | best sel KL | best epoch | epoch sec |")
    lines.append("|---|---|---|---|---|---|---|")
    for h in metrics_payload["history"]:
        v = h.get("val_kl")
        lines.append(
            f"| {h['epoch']} | {h['train_kl']:.5f} | {'n/a' if v is None else f'{v:.5f}'} | {h['sel_kl']:.5f} | "
            f"{h['best_sel_kl']:.5f} | {h['best_epoch']} | {h['epoch_sec']:.3f} |")
    lines.append("")
    lines.append("## Final metrics (best checkpoint)\n")
    lines.append("```json")
    lines.append(json.dumps({"best_epoch": fin["best_epoch"], "epochs_run": fin["epochs_run"],
                             "val": fin["val"], "test": fin.get("test"),
                             "test_reload_check_abs_delta": fin.get("test_reload_check_abs_delta")}, indent=2))
    lines.append("```\n")
    lines.append("## Notes\n")
    lines.append(conclusion + "\n")
    lines.append("## Next step\n")
    lines.append(f"- Compare against paired runs in `transofritto/runs/GAT_HIC_SUMMARY.md` (same protocol).\n")
    (rdir / "notes.md").write_text("\n".join(lines))
    return rdir


def main(argv=None):
    args = parse_args(argv)
    project = find_project_root()
    repo = find_repo_root()
    if args.out_dir is None:
        args.out_dir = str(project / "runs" / "gat_hic" / (args.run_id or f"{args.cell}_{args.n_features}f_seed{args.seed}"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = Path(args.model_out) if args.model_out else out_dir / "best_model.pt"
    pred_out = Path(args.pred_out) if args.pred_out else out_dir / "preds_test.npy"
    metrics_out = Path(args.metrics_out) if args.metrics_out else out_dir / "metrics.json"
    run_meta_out = Path(args.run_meta_out) if args.run_meta_out else out_dir / "run_meta.json"
    preds_val_out = out_dir / "preds_val.npy"
    for p in (model_out, pred_out, metrics_out, run_meta_out, preds_val_out):
        p.parent.mkdir(parents=True, exist_ok=True)

    # log tee (restore original streams before exit to avoid shutdown flush errors)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    log_file = open(out_dir / "train.log", "w")
    sys.stdout = Tee(orig_stdout, log_file)  # type: ignore[assignment]
    sys.stderr = Tee(orig_stderr, log_file)  # type: ignore[assignment]
    log = print
    t_wall = time.time()
    created_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # features file default
    if args.features_file is None:
        if args.n_features == 10:
            args.features_file = str(project / "data" / "gat_hic" / f"{args.cell}_features_hic.npz")
        else:
            args.features_file = str(project / "repo" / "GAT" / "data" / f"{args.cell}_features.npz")
    if args.labels_file is None:
        args.labels_file = str(project / "repo" / "GAT" / "data" / f"{args.cell}_labels.npz")
    if args.hic_edge_features_file is None:
        args.hic_edge_features_file = str(project / "data" / "gat_hic" / f"{args.cell}_features_hic.npz")

    # selected cols
    if args.selected_cols is not None:
        selected_cols = list(args.selected_cols)
        n_features = len(selected_cols)
        assert n_features in (9, 10), "selected_cols must have 9 or 10 entries"
    else:
        n_features = args.n_features
        selected_cols = BASE_COLS + ([args.hic_col_name] if n_features == 10 else [])

    # train chroms default from features keys
    F = np.load(args.features_file, allow_pickle=False)
    all_chroms = [str(k) for k in F.files]
    if args.train_chroms is None:
        train_chroms = [c for c in all_chroms if c not in (str(args.val_chromosome), str(args.test_chromosome))]
    else:
        train_chroms = [str(c) for c in args.train_chroms]
    if args.protocol == "legacy":
        # old repo behaviour: chr6 (val) is part of training, selection on test chr9
        if str(args.val_chromosome) not in train_chroms and str(args.val_chromosome) in all_chroms:
            train_chroms = sorted(set(train_chroms) | {str(args.val_chromosome)}, key=lambda s: int(s))
        assert str(args.test_chromosome) not in train_chroms, "legacy protocol still requires test chrom held out of training"

    run_id = args.run_id or out_dir.name
    log(f"=== train_gat_hic run_id={run_id} ===")
    log(f"cmd: {' '.join([sys.executable] + sys.argv)}")

    tr = GATHiCTrainer(
        cell=args.cell,
        features_file=args.features_file,
        labels_file=args.labels_file,
        train_chroms=train_chroms,
        val_chromosome=args.val_chromosome,
        test_chromosome=args.test_chromosome,
        selected_cols=selected_cols,
        n_features_file=n_features,
        hop_list=args.hop_list,
        gat_hidden=args.gat_hidden,
        gat_heads=args.gat_heads,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        grad_clip=args.grad_clip,
        patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
        device=args.device,
        protocol=args.protocol,
        gat_impl=args.gat_impl,
        hic_edge_mode=args.hic_edge_mode,
        hic_edge_kernel=args.hic_edge_kernel,
        hic_edge_temp=args.hic_edge_temp,
        hic_edge_scale=args.hic_edge_scale,
        hic_edge_features_file=args.hic_edge_features_file if args.hic_edge_mode != "none" else None,
        hic_edge_col=args.hic_edge_col,
        val_only=bool(args.val_only),
        log=log,
    )
    log(f"[train] hic_edge_mode={args.hic_edge_mode} kernel={args.hic_edge_kernel} temp={args.hic_edge_temp} "
        f"scale={args.hic_edge_scale} val_only={bool(args.val_only)}")
    tr.fit()
    fin = tr.final_eval()
    preds = fin.pop("_preds")
    val_logp, val_y = preds["val"]
    test_logp, test_y = preds["test"] if "test" in preds else (None, None)
    test_y = test_y if test_y is not None else np.zeros((0, 16), dtype=np.float64)

    # --- save checkpoint (best state) ---
    n_params = int(sum(p.numel() for p in tr.model.parameters()))
    ckpt = {
        "state_dict": tr.best_state if tr.best_state is not None else tr.model.state_dict(),
        "config": {
            "cell": args.cell, "n_features": n_features, "selected_cols": selected_cols,
            "hop_list": list(tr.hop_list), "gat_hidden": tr.gat_hidden, "gat_heads": tr.gat_heads,
            "gat_layers": tr.gat_layers,
            "lstm_hidden": tr.lstm_hidden, "lstm_layers": tr.lstm_layers, "dropout": tr.dropout,
            "gat_impl": tr.gat_impl_label, "protocol": tr.protocol, "seed": tr.seed,
            "hic_edge_mode": tr.hic_edge_mode, "hic_edge_kernel": tr.hic_edge_kernel,
            "hic_edge_temp": tr.hic_edge_temp, "hic_edge_scale": tr.hic_edge_scale,
        },
        "best_epoch": tr.best_epoch, "best_sel_kl": tr.best_sel_kl, "selection_split": tr.selection_split,
        "train_chroms": tr.train_chroms, "val_chromosome": tr.val_chromosome, "test_chromosome": tr.test_chromosome,
    }
    torch.save(ckpt, model_out)

    # --- reload check: fresh model from saved checkpoint, recompute selected-split KL ---
    reload_delta = None
    try:
        ck = torch.load(model_out, map_location="cpu", weights_only=False)
        reloaded = GATxSoffritto(
            in_dim=tr.in_dim, gat_hidden=tr.gat_hidden, gat_heads=tr.gat_heads, gat_layers=tr.gat_layers,
            lstm_hidden=tr.lstm_hidden, lstm_layers=tr.lstm_layers,
            out_dim=int(tr.data[tr.val_chromosome]["y"].shape[1]), dropout=tr.dropout,
            gat_impl=tr.gat_impl, edge_bias=(tr.hic_edge_mode != "none"),
        ).to(tr.device)
        reloaded.load_state_dict(ck["state_dict"])
        old_model = tr.model
        tr.model = reloaded
        if args.val_only:
            logp_re = tr._predict_logp(tr.val_chromosome)
            tr.model = old_model
            kl_re = compute_metrics_from_logp(logp_re, val_y)["KL"]
            reload_delta = float(abs(kl_re - fin["val"]["KL"]))
            log(f"[reload-check] val KL reloaded={kl_re:.8f} vs trained={fin['val']['KL']:.8f} | delta={reload_delta:.2e}")
        else:
            logp_re = tr._predict_logp(tr.test_chromosome)
            tr.model = old_model
            kl_re = compute_metrics_from_logp(logp_re, test_y)["KL"]
            reload_delta = float(abs(kl_re - fin["test"]["KL"]))
            log(f"[reload-check] test KL reloaded={kl_re:.8f} vs trained={fin['test']['KL']:.8f} | delta={reload_delta:.2e}")
    except Exception as e:  # pragma: no cover
        log(f"[reload-check] FAILED: {e!r}")
        reload_delta = None
    fin["test_reload_check_abs_delta"] = reload_delta

    # --- save predictions ---
    np.save(preds_val_out, np.exp(val_logp).astype(np.float32))
    if test_logp is not None:
        np.save(pred_out, np.exp(test_logp).astype(np.float32))
        np.savez_compressed(out_dir / "preds_logp.npz", val_logp=val_logp, val_y=val_y,
                            test_logp=test_logp, test_y=test_y)
    else:
        np.savez_compressed(out_dir / "preds_logp.npz", val_logp=val_logp, val_y=val_y)

    # --- hardware / env info ---
    device_type = tr.device.type
    peak_mem_note = f"peak RSS {max([h['mem_rss_mb'] for h in tr.history if h.get('mem_rss_mb')] or [0])} MB"
    try:
        if device_type == "mps":
            peak_mem_note += f"; mps driver allocated at end {torch.mps.driver_allocated_memory()/1e6:.1f} MB"
    except Exception:
        pass
    try:
        import psutil
        total_ram_gb = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        total_ram_gb = None
    try:
        import optuna as _optuna
        optuna_ver = _optuna.__version__
    except Exception:
        optuna_ver = None
    env = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": device_type,
        "device_name": "Apple MPS (unified memory)" if device_type == "mps" else (
            torch.cuda.get_device_name(0) if device_type == "cuda" else platform.processor()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "key_packages": {
            "torch_geometric": getattr(_pyg_pkg, "__version__", None),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "sklearn": __import__("sklearn").__version__,
            "optuna": optuna_ver,
        },
    }
    eval_protocol = (
        ("HONEST: " if tr.protocol == "honest" else "LEGACY (test-selected, for reference only): ")
        + f"scaler StandardScaler fit on concatenated train chroms only {tr.train_chroms}; "
        + (f"val chrom {tr.val_chromosome} drives checkpoint selection & early stopping; "
           if tr.protocol == "honest" else
           f"val chrom {tr.val_chromosome} only logged; TEST chrom {tr.test_chromosome} drives checkpoint selection & early stopping; ")
        + f"test chrom {tr.test_chromosome} evaluated after training with best checkpoint (reload-verified). "
        + "Model input = standardized node features (labels never scaled); output LogSoftmax over 16 classes; "
        + "loss KLDivLoss(batchmean) per full chromosome, one AdamW step per epoch over all train chroms. "
        + "Metrics on prob space: KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS (same formulas as hic_hybrid/exp.py)."
    )
    duration = time.time() - t_wall
    rows_per_split = {"train": int(sum(tr.data[c]["n"] for c in tr.train_chroms)),
                      "val": int(tr.data[tr.val_chromosome]["n"]),
                      "test": int(tr.data[tr.test_chromosome]["n"]) if tr.test_chromosome in tr.data else 0}
    meta = {
        "run_id": run_id,
        "created_at": created_at,
        "cell": args.cell,
        "protocol": tr.protocol,
        "features_file": str(Path(args.features_file).resolve()),
        "features_sha256": sha256_file(Path(args.features_file)),
        "labels_file": str(Path(args.labels_file).resolve()),
        "labels_sha256": sha256_file(Path(args.labels_file)),
        "selected_cols": selected_cols,
        "split": {"train": tr.train_chroms, "val": [tr.val_chromosome],
                  "test": ([] if tr.val_only else [tr.test_chromosome])},
        "rows_total": int(sum(len(F[k]) for k in F.files)),
        "rows_per_split": rows_per_split,
        "seed": tr.seed,
        "device": str(tr.device),
        "gat_impl": tr.gat_impl_label,
        "params_total": n_params,
        "hyperparameters": {
            "n_features": n_features,
            "hop_list": list(tr.hop_list),
            "gat_hidden": tr.gat_hidden, "gat_heads": tr.gat_heads, "gat_layers": tr.gat_layers,
            "lstm_hidden": tr.lstm_hidden, "lstm_layers": tr.lstm_layers,
            "dropout": tr.dropout, "lr": tr.lr, "weight_decay": tr.weight_decay,
            "epochs": tr.epochs, "grad_clip": tr.grad_clip,
            "patience": tr.patience, "min_delta": tr.min_delta,
            "optimizer": "AdamW", "grad_accum": "sum over all train chroms, one step/epoch",
            "loss": "KLDivLoss(batchmean)",
            "seed": tr.seed, "protocol": tr.protocol,
            "hic_edge_mode": tr.hic_edge_mode, "hic_edge_kernel": tr.hic_edge_kernel,
            "hic_edge_temp": tr.hic_edge_temp, "hic_edge_scale": tr.hic_edge_scale,
            "hic_edge_features_file": (str(Path(tr.hic_edge_features_file).resolve()) if tr.hic_edge_features_file else None),
            "hic_edge_col": tr.hic_edge_col, "val_only": tr.val_only,
        },
        "eval_protocol": eval_protocol,
        "code": git_info(repo),
        "environment": env,
        "duration_seconds": duration,
        "train_duration_seconds": tr.duration_seconds,
        "peak_memory_note": peak_mem_note,
        "outputs": {
            "out_dir": str(out_dir),
            "model_out": str(model_out),
            "pred_out": str(pred_out),
            "preds_val_out": str(preds_val_out),
            "preds_logp_npz": str(out_dir / "preds_logp.npz"),
            "metrics_out": str(metrics_out),
            "run_meta_out": str(run_meta_out),
        },
        "command": " ".join([sys.executable] + sys.argv),
        "tags": list(args.tags),
    }
    metrics_payload = {
        "final": {
            "best_epoch": fin["best_epoch"],
            "epochs_run": fin["epochs_run"],
            "selection_split": fin["selection_split"],
            "best_sel_kl": fin["best_sel_kl"],
            "val": fin["val"],
            "test": fin.get("test"),
            "test_reload_check_abs_delta": reload_delta,
        },
        "history": tr.history,
        "duration_seconds": duration,
        "train_duration_seconds": tr.duration_seconds,
        "hardware": {"device": str(tr.device), "peak_memory": peak_mem_note},
        "model": {"name": "GATxSoffritto", "params_total": n_params, "gat_impl": tr.gat_impl_label},
    }
    metrics_out.write_text(json.dumps(metrics_payload, indent=2, default=str))
    run_meta_out.write_text(json.dumps(meta, indent=2, default=str))

    objective = args.objective or (
        f"{tr.protocol.upper()} GATxSoffritto (GATv2+BiLSTM) on {args.cell} with {n_features} node features "
        f"({selected_cols[-1] if n_features == 10 else 'no Hi-C'}), seed {tr.seed}: "
        f"val chr{tr.val_chromosome} / test chr{tr.test_chromosome} KL.")
    conclusion = (
        f"[{tr.protocol}] best epoch {fin['best_epoch']} ({fin['epochs_run']} epochs run, {duration:.1f}s on {tr.device}, "
        f"{tr.gat_impl_label}). VAL chr{tr.val_chromosome}: KL {fin['val']['KL']:.5f}, Sp {fin['val']['SpearmanR']:.4f}. "
        + (f"TEST chr{tr.test_chromosome}: KL {fin['test']['KL']:.5f}, Sp {fin['test']['SpearmanR']:.4f}"
           if "test" in fin else "TEST: not built/evaluated (--val_only)")
        + ("" if tr.protocol == "honest" else " (LEGACY: test used for selection — optimistic, not like-for-like)")
        + f". Reload delta {reload_delta:.2e}."
    )
    log(f"[final] VAL  : {json.dumps(fin['val'])}")
    log(f"[final] TEST : {json.dumps(fin['test']) if 'test' in fin else 'not evaluated (--val_only)'}")
    log(f"[final] best_epoch={fin['best_epoch']} epochs_run={fin['epochs_run']} duration={duration:.1f}s")
    log(f"[final] {conclusion}")

    if not args.no_record:
        record_root = Path(args.record_root) if args.record_root else (project.parent / ".ivmex" / "experiments")
        rdir = build_record(record_root, run_id, meta, metrics_payload, out_dir, objective,
                            args.tags, conclusion)
        log(f"[record] wrote {rdir}")

    log(f"=== done run_id={run_id} duration={duration:.1f}s ===")
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout, sys.stderr = orig_stdout, orig_stderr
    log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
