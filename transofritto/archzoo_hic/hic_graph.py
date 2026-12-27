#!/usr/bin/env python
"""Option 8A — Hi-C as topology: Soffritto BiLSTM + Hi-C-guided local graph smoothing.

The Hi-C eigenvector column (``HiC`` = hic_eig100 by default, raw un-z-scored value) is used as a
**structure** signal, not as an input channel: bins whose eigenvector values are similar are
connected with larger weight, and hidden states are smoothed over their local Hi-C neighbourhood.

Edge weights (computed per sequence, NEVER across chromosomes — each forward call is one
chromosome at eval / one chunk at train):

    alpha_ij ∝ [ |i - j| <= K ] * valid_i * valid_j * sim(eig_i, eig_j)

with ``valid = (raw HiC != 0)`` (H1: 1,109 masked bins are stored as exactly 0.0 in the CSV) and
``sim`` one of

* ``gauss``   exp(-(eig_i - eig_j)^2 / (2 tau^2))          (tau = bandwidth, eigenvectors ~ N(0,1))
* ``laplace`` exp(-|eig_i - eig_j| / tau)                  (the prompt's softmax(-|Δeig|/tau) form)
* ``cosine3`` exp(cos(E_i, E_j) / tau) with the multi-scale local Hi-C embedding
              E_i = [eig_i, mean(eig over same-chrom bins i±4), mean(eig over i±16)] (valid bins only)

Rows are normalised over the valid neighbours inside the window (self included when valid);
masked source bins have an all-zero row and are left untouched by the residual.

Two modes (``graph_mode``):

* ``hidden`` (design A, main): residual message passing on the BiLSTM output features
      h'_i = h_i + g * sum_j alpha_ij (W h_j + b)      (repeated ``graph_layers`` times)
  followed by Linear(2*hidden, 16) -> LogSoftmax.  ``W`` is a learned dxd matrix initialised to
  the identity, ``b`` zero, gate g fixed (or learnable sigmoid gate initialised at g).
  Train: Soffritto chunks of 32 bins with carried (detached) BiLSTM hidden state — the graph
  window is restricted to the chunk (positions within K of a chunk edge use the truncated
  window, rows re-normalised).  Eval: one sequence = the whole chromosome, zero initial hidden.
  With K = 0 or g = 0 the graph layer is the identity -> the model is exactly SoffrittoBiLSTM
  (same parameter stream, same outputs).
* ``input`` (parameter-free graph diffusion / SGC-like, pre-computed per chromosome):
      X'_i = X_i + g * (sum_j alpha_ij X_j - X_i)        for valid i;  X'_i = X_i for masked i
  computed on the full chromosome (exact, no chunk-boundary mismatch), then the unmodified
  Soffritto baseline loop is run on X'.  With g = 0, X' = X exactly.

This module NEVER reads the targets (Y) — ``Y`` only enters the loss in the trainer.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GRAPH_KERNELS: Tuple[str, ...] = ("gauss", "laplace", "cosine3")
GRAPH_MODES: Tuple[str, ...] = ("hidden", "input")
_EMB_WINDOWS: Tuple[int, int] = (4, 16)


# ---------------------------------------------------------------------------
# Hi-C topology: edge weights from the per-bin Hi-C eigenvector column
# ---------------------------------------------------------------------------
def _masked_local_mean(v: torch.Tensor, valid: torch.Tensor, w: int) -> torch.Tensor:
    """Mean of v over valid same-sequence bins in [i-w, i+w] (zeros where no valid bin)."""
    t = v.shape[0]
    vv = torch.where(valid, v, torch.zeros_like(v))
    vv = torch.cat([torch.zeros(w, dtype=v.dtype, device=v.device), vv,
                    torch.zeros(w, dtype=v.dtype, device=v.device)])
    vm = torch.cat([torch.zeros(w, dtype=v.dtype, device=v.device),
                    valid.to(v.dtype), torch.zeros(w, dtype=v.dtype, device=v.device)])
    cs = torch.cumsum(vv, dim=0)
    cs = torch.cat([torch.zeros(1, dtype=v.dtype, device=v.device), cs])
    cm = torch.cumsum(vm, dim=0)
    cm = torch.cat([torch.zeros(1, dtype=v.dtype, device=v.device), cm])
    idx = torch.arange(t, device=v.device)
    s = cs[idx + 2 * w + 1] - cs[idx]
    c = cm[idx + 2 * w + 1] - cm[idx]
    return torch.where(c > 0, s / c.clamp_min(1.0), torch.zeros_like(s))


def hic_embedding(eig: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[T, 3] multi-scale Hi-C embedding: [eig, local mean ±4, local mean ±16]."""
    e0 = torch.where(valid, eig, torch.zeros_like(eig))
    cols = [e0] + [_masked_local_mean(eig, valid, w) for w in _EMB_WINDOWS]
    return torch.stack(cols, dim=-1)


def hic_edge_weights(eig: torch.Tensor, valid: torch.Tensor, K: int, kernel: str = "gauss",
                     tau: float = 0.5) -> torch.Tensor:
    """Row-normalised Hi-C-similarity adjacency A [T, T] over local neighbours |i-j| <= K.

    eig: [T] raw Hi-C eigenvector values (masked bins stored as 0); valid: [T] bool mask
    (raw value != 0).  Only valid-valid pairs are connected; rows of masked bins and rows
    without any neighbour in the window are all-zero.  Never crosses the sequence (= chromosome).
    """
    eps = 1e-8
    t = eig.shape[0]
    eig = eig.float()
    valid = valid.bool()
    if int(K) <= 0 or t == 0:
        return torch.zeros((t, t), dtype=eig.dtype, device=eig.device)
    idx = torch.arange(t, device=eig.device)
    in_win = (idx[:, None] - idx[None, :]).abs() <= int(K)
    pair_mask = in_win & valid[:, None] & valid[None, :]
    if kernel == "gauss":
        d = eig[:, None] - eig[None, :]
        s = torch.exp(-(d * d) / (2.0 * float(tau) ** 2))
    elif kernel == "laplace":
        s = torch.exp(-(eig[:, None] - eig[None, :]).abs() / max(float(tau), eps))
    elif kernel == "cosine3":
        emb = hic_embedding(eig, valid)                               # [T, 3]
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(eps)
        s = torch.exp((emb @ emb.t()) / max(float(tau), eps))
    else:
        raise ValueError(f"unknown graph kernel {kernel!r}; choices {GRAPH_KERNELS}")
    a = torch.where(pair_mask, s, torch.zeros_like(s))
    denom = a.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0, a / denom.clamp_min(eps), torch.zeros_like(a))


class HiCGraphLayer(nn.Module):
    """Residual Hi-C-guided message passing: h' = h + g * (A (W h + b)).  Single sequence (B=1)."""

    def __init__(self, dim: int, K: int = 8, kernel: str = "gauss", tau: float = 0.5,
                 gate: float = 0.5, learn_gate: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.K = int(K)
        self.kernel = str(kernel)
        self.tau = float(tau)
        # identity-initialised linear map, created WITHOUT consuming RNG (keeps the fc
        # initialisation stream identical to the unmodified SoffrittoBiLSTM when g = 0)
        self.W = nn.Parameter(torch.eye(self.dim))
        self.b = nn.Parameter(torch.zeros(self.dim))
        self.learn_gate = bool(learn_gate)
        if self.learn_gate:
            g0 = min(max(float(gate), 1e-4), 1.0 - 1e-4)
            self.gate_logit = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(g0 / (1.0 - g0))))))
        else:
            self.register_buffer("gate_value", torch.tensor(float(gate)))
            self.gate_logit = None

    def gate(self) -> torch.Tensor:
        if self.gate_logit is not None:
            return torch.sigmoid(self.gate_logit)
        return self.gate_value

    def forward(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # h: [T, D]; a: [T, T] row-normalised adjacency
        return h + self.gate() * (a @ F.linear(h, self.W, self.b))


class SoffrittoHiCGraph(nn.Module):
    """Soffritto BiLSTM + Hi-C-guided graph smoothing of the BiLSTM features (Option 8A)."""

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64, num_layers: int = 4,
                 num_classes: int = 16, K: int = 8, kernel: str = "gauss", tau: float = 0.5,
                 gate: float = 0.5, graph_layers: int = 1, learn_gate: bool = False):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_classes = int(num_classes)
        self.K = int(K)
        self.kernel = str(kernel)
        self.tau = float(tau)
        self.graph_layers_n = int(graph_layers)
        # identical creation order to SoffrittoBiLSTM (lstm -> fc draws the same RNG stream)
        self.lstm = nn.LSTM(input_size=self.input_dim, hidden_size=self.hidden_dim,
                            num_layers=self.num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(self.hidden_dim * 2, self.num_classes)
        self.graph = nn.ModuleList([
            HiCGraphLayer(self.hidden_dim * 2, K=K, kernel=kernel, tau=tau, gate=gate,
                          learn_gate=learn_gate) for _ in range(int(graph_layers))])
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def init_hidden(self, batch_size: int, device=None, dtype=torch.float32):
        d = 2 * self.num_layers
        return (torch.zeros(d, batch_size, self.hidden_dim, device=device, dtype=dtype),
                torch.zeros(d, batch_size, self.hidden_dim, device=device, dtype=dtype))

    def edge_weights(self, eig: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return hic_edge_weights(eig, valid, self.K, self.kernel, self.tau)

    def forward_with_state(self, x: torch.Tensor, hx=None, eig: Optional[torch.Tensor] = None,
                           valid: Optional[torch.Tensor] = None):
        """x [1, T, nf]; eig [T] raw Hi-C eigenvector; valid [T] bool.  Returns (logp [1,T,16], hx)."""
        out, hx = self.lstm(x, hx)
        if eig is not None and self.graph_layers_n > 0:
            a = self.edge_weights(eig.to(out.device), valid.to(out.device))
            h = out[0]                                   # [T, 2H]
            for layer in self.graph:
                h = layer(h, a)
            out = h.unsqueeze(0)
        out = self.fc(out)
        return self.log_softmax(out), hx

    def forward(self, x: torch.Tensor, eig: Optional[torch.Tensor] = None,
                valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward_with_state(x, None, eig=eig, valid=valid)[0]


def build_soffritto_graph(input_dim: int, hidden_dim: int = 64, num_layers: int = 4,
                          K: int = 8, kernel: str = "gauss", tau: float = 0.5, gate: float = 0.5,
                          graph_layers: int = 1, learn_gate: bool = False) -> SoffrittoHiCGraph:
    return SoffrittoHiCGraph(input_dim=int(input_dim), hidden_dim=int(hidden_dim),
                             num_layers=int(num_layers), K=K, kernel=kernel, tau=tau, gate=gate,
                             graph_layers=graph_layers, learn_gate=learn_gate)


def diffuse_inputs(X: torch.Tensor, eig: torch.Tensor, valid: torch.Tensor, K: int,
                   kernel: str = "gauss", tau: float = 0.5, gate: float = 0.5) -> torch.Tensor:
    """Parameter-free Hi-C-guided graph diffusion of input features (full chromosome).

    X: [T, nf] (already scaled); returns X' = X + g * (A X - X) for valid rows, X for masked rows.
    """
    a = hic_edge_weights(eig, valid, K, kernel, tau)                 # [T, T]
    has = a.sum(dim=-1, keepdim=True) > 0
    ax = a @ X
    return torch.where(has, X + float(gate) * (ax - X), X)


def count_graph_params(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    graph = sum(p.numel() for n, p in model.named_parameters() if n.startswith("graph."))
    return {"params_total": int(total), "params_graph": int(graph)}


__all__ = ["GRAPH_KERNELS", "GRAPH_MODES", "hic_embedding", "hic_edge_weights", "HiCGraphLayer",
           "SoffrittoHiCGraph", "build_soffritto_graph", "diffuse_inputs", "count_graph_params"]
