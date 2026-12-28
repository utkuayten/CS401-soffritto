"""Option 5 — DLinear-style decomposition-linear sequence-labeling backbone (pure PyTorch).

Adaptation of the DLinear decomposition-linear forecaster (Zeng et al., 2023, "Are
Transformers Effective for Time Series Forecasting?"; reference TSLib ``models/DLinear.py``
and this repo's ``PatchTST/PatchTST_supervised/models/DLinear.py``: moving-average
trend/seasonal decomposition with replicate padding + per-channel linear temporal maps,
``individual`` = separate Linear per channel vs one shared Linear across channels) to
per-bin 16-class sequence labeling on long-context tiles:

  * decomposition: ``trend = moving_avg(x, kernel_size=K)`` (``nn.AvgPool1d(kernel_size=K,
    stride=1)``, replicate padding of ``(K-1)//2`` bins on both ends, exact official
    ``moving_avg``), ``seasonal = x - trend``;
  * temporal linear map per channel: ``Linear(K_tile -> K_tile)`` applied over the time axis
    of ``seasonal`` and of ``trend`` (transposed to ``[B, C, L]``), separate seasonal/trend
    maps, shared across channels by default (official ``individual=False``) or one map per
    channel (``individual=True``);
  * ``x_out = seasonal_out + trend_out`` -> back to ``[B, L, C]``;
  * per-bin 16-class head: ``Linear(C -> 16)`` + LogSoftmax at every bin -> ``[B, L, 16]``.

Documented deviation from the standard DLinear forecast model: official DLinear maps
``seq_len -> pred_len`` (e.g. 512 -> 96) and the ``Linear`` maps *output horizon* positions;
for sequence labeling the temporal linear maps are ``L -> L`` (one output per input bin,
``pred_len`` would be 1 and lose per-bin coverage) and a per-bin classification head maps
the C-channel output to 16 class log-probabilities.  This is the DLinear analogue of a
``Linear(L -> L)`` filter bank per channel (seasonal high-pass + trend low-pass) plus a
pointwise classifier; the model is linear in the inputs except for the decomposition and the
final softmax.  The tile length ``seg_len`` is therefore the linear filter's context length
(tuned: 128/256/512): the model runs on fixed ``seg_len`` segments, trained on random crops
and evaluated with exact non-overlapping tiling (last tile right-aligned, only uncovered bins
kept; chromosomes shorter than ``seg_len`` zero-padded) - the same coverage kernel as
TimeMixer/TSMixer.  No state and no cross-chromosome information: each output bin depends
only on features of its own tile (all within the same chromosome).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class DLinearConfig:
    seg_len: int = 256                # tile / context length (linear map width)
    moving_avg: int = 25              # decomposition kernel (odd, <= seg_len)
    individual: bool = False          # False: one shared Linear per branch across channels
    num_classes: int = 16

    def __post_init__(self):
        if int(self.moving_avg) % 2 == 0:
            raise ValueError(f"moving_avg kernel must be odd, got {self.moving_avg}")
        if int(self.moving_avg) > int(self.seg_len):
            raise ValueError(f"moving_avg ({self.moving_avg}) must be <= seg_len ({self.seg_len})")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _MovingAvgTrend(nn.Module):
    """Exact official ``moving_avg`` (replicate pad both ends, AvgPool1d stride 1)."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.pad = (self.kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        front = x[:, :1, :].repeat(1, self.pad, 1)
        end = x[:, -1:, :].repeat(1, self.pad, 1)
        y = torch.cat([front, x, end], dim=1)
        return self.avg(y.permute(0, 2, 1)).permute(0, 2, 1)


class DLinearHiCModel(nn.Module):
    """DLinear decomposition + shared/individual seasonal & trend linear maps + per-bin head."""

    def __init__(self, n_features: int, cfg: DLinearConfig):
        super().__init__()
        self.cfg = cfg
        self.n_features = int(n_features)
        self.seg_len = int(cfg.seg_len)
        self.individual = bool(cfg.individual)
        self.num_classes = int(cfg.num_classes)
        self.decomposition = _MovingAvgTrend(int(cfg.moving_avg))
        if self.individual:
            self.Linear_Seasonal = nn.ModuleList(
                [nn.Linear(self.seg_len, self.seg_len) for _ in range(self.n_features)])
            self.Linear_Trend = nn.ModuleList(
                [nn.Linear(self.seg_len, self.seg_len) for _ in range(self.n_features)])
        else:
            self.Linear_Seasonal = nn.Linear(self.seg_len, self.seg_len)
            self.Linear_Trend = nn.Linear(self.seg_len, self.seg_len)
        self.head = nn.Linear(self.n_features, self.num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, seg_len, C] -> log-probs [B, seg_len, 16]."""
        if x.size(1) != self.seg_len:
            raise ValueError(f"DLinearHiCModel expects segments of length {self.seg_len}, got {x.size(1)}")
        trend = self.decomposition(x)
        seasonal = x - trend
        s_t = seasonal.transpose(1, 2)                     # [B, C, L]
        t_t = trend.transpose(1, 2)
        if self.individual:
            s_out = torch.stack([self.Linear_Seasonal[i](s_t[:, i, :]) for i in range(self.n_features)], dim=1)
            t_out = torch.stack([self.Linear_Trend[i](t_t[:, i, :]) for i in range(self.n_features)], dim=1)
        else:
            s_out = self.Linear_Seasonal(s_t)              # shared over channels
            t_out = self.Linear_Trend(t_t)
        out = (s_out + t_out).transpose(1, 2)              # [B, L, C]
        logits = self.head(out)                            # [B, L, 16]
        return self.log_softmax(logits)


def build_dlinear_hic(n_features: int, arch_config: Optional[Dict[str, Any]] = None) -> DLinearHiCModel:
    kw = dict(arch_config or {})
    valid = set(DLinearConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown DLinear config keys: {bad}")
    return DLinearHiCModel(n_features, DLinearConfig(**kw))


def dlinear_config_dict(model: DLinearHiCModel) -> Dict[str, Any]:
    return model.cfg.to_dict()
