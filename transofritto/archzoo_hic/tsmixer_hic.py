"""Option 5 — TSMixer all-MLP sequence-labeling backbone (pure PyTorch).

Faithful adaptation of the TSMixer all-MLP block structure (Chen et al., 2023,
"TSMixer: An All-MLP Architecture for Time Series Forecasting"; TSLib reference
``thuml/Time-Series-Library/models/TSMixer.py`` ``ResBlock``) to per-bin 16-class
sequence labeling on fixed-length tiles:

  * ``ResBlock`` (TSLib): alternating **time-mixing** and **feature-mixing** MLPs with
    residual connections::

        x = x + Dropout(Linear_L2(ReLU(Linear_L1(x^T))))^T        # temporal:   L -> d_model -> L
        x = x + Dropout(Linear_C2(ReLU(Linear_C1(x))))            # channel:    C -> d_model -> C

    Both MLPs are shared across the other axis (time-mixing shared over channels,
    feature-mixing shared over time) - exactly the TSLib ``ResBlock`` - and there are
    ``e_layers`` blocks.
  * Optional pre-normalisation (``norm='layer'``): LayerNorm over the time axis before the
    temporal MLP and over the feature axis before the channel MLP (the original Google
    TSMixer uses normalisation; the TSLib ``ResBlock`` has none - both are selectable and
    tuned on val chr6 only; ``norm='none'`` is the TSLib default).
  * Output head for per-bin labeling: the official ``projection = Linear(seq_len, pred_len)``
    is replaced by a shared per-position ``Linear(n_features -> 16)`` + LogSoftmax ->
    ``[B, L, 16]`` (documented deviation: forecasting maps L -> pred_len, labeling maps each
    bin's C-dim representation -> 16 class logits).

Variable chromosome lengths / tiles: the time-mixing linear layers have fixed L-dependent
shapes (``seq_len`` = tile length), so the model runs on fixed-length segments of
``seg_len`` bins.  The trainer trains on random crops of ``seg_len`` bins (chromosomes
shorter than ``seg_len`` zero-padded, padded rows masked out of the loss) and evaluates with
exact full coverage: non-overlapping tiles of ``seg_len`` bins, last tile right-aligned to
the chromosome end, only previously uncovered bins kept (same tiling kernel as TimeMixer,
``predict_chrom_timemixer`` in ``train_fullchrom_seq.py``).  No attention, no state: output
at a bin depends only on the bins of its tile; no cross-chromosome information ever enters
the forward pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


@dataclass
class TSMixerConfig:
    e_layers: int = 4                 # number of alternating time/feature mixing blocks
    d_model: int = 128                # hidden width of both MLPs (official configs ~seq_len)
    dropout: float = 0.1
    norm: str = "none"                # "none" (TSLib ResBlock) | "layer" (pre-norm variant)
    seg_len: int = 256                # tile length L (time-mixing MLP input/output width)
    num_classes: int = 16

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TSMixerBlock(nn.Module):
    """TSLib ``ResBlock``: temporal MLP (L -> d -> L) + channel MLP (C -> d -> C), residual."""

    def __init__(self, seq_len: int, n_features: int, d_model: int, dropout: float, norm: str = "none"):
        super().__init__()
        self.norm = str(norm)
        if self.norm not in ("none", "layer"):
            raise ValueError(f"norm must be 'none' or 'layer', got {self.norm!r}")
        self.temporal = nn.Sequential(
            nn.Linear(int(seq_len), int(d_model)),
            nn.ReLU(),
            nn.Linear(int(d_model), int(seq_len)),
            nn.Dropout(float(dropout)),
        )
        self.channel = nn.Sequential(
            nn.Linear(int(n_features), int(d_model)),
            nn.ReLU(),
            nn.Linear(int(d_model), int(n_features)),
            nn.Dropout(float(dropout)),
        )
        if self.norm == "layer":
            self.norm_t = nn.LayerNorm(int(seq_len))
            self.norm_c = nn.LayerNorm(int(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        xt = x.transpose(1, 2)                     # [B, C, L]
        if self.norm == "layer":
            xt = self.norm_t(xt)
        x = x + self.temporal(xt).transpose(1, 2)
        h = self.norm_c(x) if self.norm == "layer" else x
        x = x + self.channel(h)
        return x


class TSMixerHiCModel(nn.Module):
    """Alternating time/feature mixing MLP blocks + shared per-bin 16-class head."""

    def __init__(self, n_features: int, cfg: TSMixerConfig):
        super().__init__()
        self.cfg = cfg
        self.n_features = int(n_features)
        self.seg_len = int(cfg.seg_len)
        self.num_classes = int(cfg.num_classes)
        self.blocks = nn.ModuleList([
            TSMixerBlock(self.seg_len, self.n_features, int(cfg.d_model), float(cfg.dropout), cfg.norm)
            for _ in range(int(cfg.e_layers))
        ])
        self.head_dropout = nn.Dropout(float(cfg.dropout))
        self.head = nn.Linear(self.n_features, self.num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, seg_len, C] -> log-probs [B, seg_len, 16]."""
        if x.size(1) != self.seg_len:
            raise ValueError(f"TSMixerHiCModel expects segments of length {self.seg_len}, got {x.size(1)}")
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.head_dropout(x))         # [B, L, 16] per-bin head
        return self.log_softmax(logits)


def build_tsmixer_hic(n_features: int, arch_config: Optional[Dict[str, Any]] = None) -> TSMixerHiCModel:
    kw = dict(arch_config or {})
    valid = set(TSMixerConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown TSMixer config keys: {bad}")
    return TSMixerHiCModel(n_features, TSMixerConfig(**kw))


def tsmixer_config_dict(model: TSMixerHiCModel) -> Dict[str, Any]:
    return model.cfg.to_dict()
