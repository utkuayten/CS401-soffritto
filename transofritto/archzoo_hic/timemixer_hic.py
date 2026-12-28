"""Option 4 — TimeMixer full-chromosome multi-scale sequence-labeling backbone (pure PyTorch).

A faithful re-implementation of the ICLR 2024 TimeMixer encoder core (``kwuking/TimeMixer``,
``models/TimeMixer.py``: ``series_decomp`` / ``PastDecomposableMixing`` /
``MultiScaleSeasonMixing`` / ``MultiScaleTrendMixing``, ``channel_independence=0`` path)
adapted from fixed-length forecasting to per-bin 16-class labeling on full chromosomes:

  * multi-scale inputs: scale 0 = raw standardised features [L, C]; scale i+1 = average
    pooling (kernel = stride = ``downsample_window``) of scale i  -> length floor(L / w^i);
  * per-scale linear embedding (``DataEmbedding_wo_pos`` = Linear(C -> d_model));
  * ``e_layers`` Past-Decomposable-Mixing (PDM) blocks:
      - decompose every scale with a moving-average filter (replicate boundary padding,
        ``moving_avg`` kernel, odd) into seasonal = x - trend and trend;
      - cross-layer MLP (d -> d_ff -> d -> GELU) applied to season and trend
        (``channel_independence = 0``);
      - bottom-up *season* mixing: ``MultiScaleSeasonMixing`` — linear layers over the time
        axis map the finer scale's mixed season (length L_i) to the next coarser length
        L_{i+1}, added to that scale's season (Linear(L_i, L_{i+1}) -> GELU -> Linear);
      - top-down *trend* mixing: ``MultiScaleTrendMixing`` — linear layers map the coarser
        mixed trend (L_{i+1}) back to the finer length L_i, added to that scale's trend;
      - out_i = mixed_season_i + mixed_trend_i (official ``channel_independence=0`` path;
        optional ``residual=True`` adds ``ori + out_cross_layer(out)``, the official
        ``channel_independence=1`` residual path);
  * output head: Linear(d_model -> 16) + LogSoftmax at every original bin.  ``head_mode``:
      - ``"finest"``: head on the scale-0 representation only;
      - ``"sum"``: "multi-predictor mixing" analogue of the official
        ``future_multi_mixing`` — a head per scale, each up-sampled (nearest) to the
        original bin grid and summed before LogSoftmax.

Variable chromosome lengths / padding / masking: TimeMixer's time-mixing layers have
fixed S-dependent shapes, so the model runs on fixed-length segments ``seg_len`` (divisible
by ``w ** (n_scales - 1)``).  Chromosome coverage is exact and complete: evaluation tiles
each chromosome with non-overlapping segments of ``seg_len`` bins; the last tile is
right-aligned to the chromosome end and only its not-yet-covered bins are kept (no padding
for L >= seg_len; shorter chromosomes are zero-padded to seg_len and only their first L
bins are used).  Training samples random crops of ``seg_len`` bins; chromosomes shorter
than ``seg_len`` are zero-padded and the padded rows get zero loss weight (masked
batchmean KL).  Batch = segments (no attention across batch), so there is no cross-bin or
cross-chromosome leakage and no target ever enters the forward pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TimeMixerConfig:
    d_model: int = 64
    d_ff_factor: float = 2.0          # cross-layer hidden = round(d_ff_factor * d_model)
    e_layers: int = 2
    n_scales: int = 3                 # down_sampling_layers + 1
    downsample_window: int = 2        # official down_sampling_window
    moving_avg: int = 25              # official moving_avg (odd)
    dropout: float = 0.0
    seg_len: int = 512                # segment length (must be divisible by w ** (n_scales-1))
    residual: bool = False            # False = official channel_independence=0 path
    head_mode: str = "sum"            # "sum" = official multi-predictor-mixing analogue | "finest"
    layer_norm: bool = False          # apply LayerNorm at the PDM input (official code declares it unused)
    num_classes: int = 16

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MovingAvg(nn.Module):
    """Official ``moving_avg`` (``Autoformer_EncDec``): replicate-pad both ends, AvgPool1d."""

    def __init__(self, kernel_size: int):
        super().__init__()
        k = int(kernel_size)
        if k % 2 == 0:
            raise ValueError(f"moving_avg kernel must be odd, got {k}")
        self.kernel_size = k
        self.pad = (k - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=k, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        front = x[:, :1, :].repeat(1, self.pad, 1)
        end = x[:, -1:, :].repeat(1, self.pad, 1)
        y = torch.cat([front, x, end], dim=1)
        y = self.avg(y.permute(0, 2, 1))
        return y.permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """Official ``series_decomp``: returns (seasonal = x - trend, trend)."""

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        return x - trend, trend


class MultiScaleSeasonMixing(nn.Module):
    """Official ``MultiScaleSeasonMixing`` (bottom-up high -> low scale mixing).

    Operates on tensors permuted to [B, d_model, L_i]; ``lengths`` = [L_0, ..., L_{M-1}].
    """

    def __init__(self, lengths: List[int]):
        super().__init__()
        self.lengths = list(lengths)
        self.down_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.lengths[i], self.lengths[i + 1]),
                nn.GELU(),
                nn.Linear(self.lengths[i + 1], self.lengths[i + 1]),
            )
            for i in range(len(self.lengths) - 1)
        ])

    def forward(self, season_list: List[torch.Tensor]) -> List[torch.Tensor]:
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]
        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))
        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """Official ``MultiScaleTrendMixing`` (top-down low -> high scale mixing)."""

    def __init__(self, lengths: List[int]):
        super().__init__()
        self.lengths = list(lengths)
        self.up_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.lengths[i + 1], self.lengths[i]),
                nn.GELU(),
                nn.Linear(self.lengths[i], self.lengths[i]),
            )
            for i in reversed(range(len(self.lengths) - 1))
        ])

    def forward(self, trend_list: List[torch.Tensor]) -> List[torch.Tensor]:
        trend_list_reverse = list(trend_list)
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]
        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))
        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    """Official ``PastDecomposableMixing`` block (channel_independence=0 path)."""

    def __init__(self, lengths: List[int], cfg: TimeMixerConfig):
        super().__init__()
        d = int(cfg.d_model)
        d_ff = int(round(float(cfg.d_ff_factor) * d))
        self.lengths = list(lengths)
        self.residual = bool(cfg.residual)
        self.use_ln = bool(cfg.layer_norm)
        # modules that the official code declares but never uses on the ci=0 path are only
        # created when the corresponding option is enabled (keeps every parameter trainable)
        self.layer_norm = nn.LayerNorm(d) if self.use_ln else None
        self.dropout = nn.Dropout(float(cfg.dropout))
        self.decomposition = SeriesDecomp(int(cfg.moving_avg))
        self.cross_layer = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(self.lengths)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(self.lengths)
        self.out_cross_layer = (nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))
                                if self.residual else None)

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        lengths = [x.size(1) for x in x_list]
        season_list, trend_list = [], []
        for x in x_list:
            if self.use_ln:
                x = self.layer_norm(x)
            season, trend = self.decomposition(x)
            season = self.cross_layer(season)
            trend = self.cross_layer(trend)
            season_list.append(self.dropout(season).permute(0, 2, 1))
            trend_list.append(self.dropout(trend).permute(0, 2, 1))
        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)
        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, lengths):
            out = out_season + out_trend
            if self.residual:
                out = ori + self.out_cross_layer(out)  # official channel_independence=1 residual path
            out = self.dropout(out)
            out_list.append(out[:, :length, :])
        return out_list


class TimeMixerHiCModel(nn.Module):
    """Multi-scale TimeMixer encoder + per-bin 16-class log-prob head."""

    def __init__(self, n_features: int, cfg: TimeMixerConfig):
        super().__init__()
        self.cfg = cfg
        self.n_features = int(n_features)
        self.seg_len = int(cfg.seg_len)
        w = int(cfg.downsample_window)
        m = int(cfg.n_scales)
        if m < 2:
            raise ValueError("n_scales must be >= 2")
        self.downsample_window = w
        self.n_scales = m
        if self.seg_len % (w ** (m - 1)) != 0:
            raise ValueError(f"seg_len {self.seg_len} must be divisible by w**(n_scales-1) = {w ** (m - 1)}")
        self.scale_lengths = [self.seg_len // (w ** i) for i in range(m)]
        d = int(cfg.d_model)
        self.embed = nn.Linear(self.n_features, d)
        self.dropout = nn.Dropout(float(cfg.dropout))
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(self.scale_lengths, cfg) for _ in range(int(cfg.e_layers))])
        self.head_mode = str(cfg.head_mode)
        if self.head_mode not in ("finest", "sum"):
            raise ValueError(f"head_mode must be 'finest' or 'sum', got {self.head_mode!r}")
        if self.head_mode == "finest":
            self.heads = nn.ModuleList([nn.Linear(d, int(cfg.num_classes))])
        else:
            self.heads = nn.ModuleList([nn.Linear(d, int(cfg.num_classes)) for _ in range(m)])
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, seg_len, C] -> log-probs [B, seg_len, 16]."""
        if x.size(1) != self.seg_len:
            raise ValueError(f"TimeMixerHiCModel expects segments of length {self.seg_len}, got {x.size(1)}")
        B = x.size(0)
        # multi-scale inputs: repeated average pooling (official __multi_scale_process_inputs, avg)
        x_list = [x]
        cur = x
        for _ in range(self.n_scales - 1):
            cur = F.avg_pool1d(cur.transpose(1, 2), kernel_size=self.downsample_window,
                               stride=self.downsample_window).transpose(1, 2)
            x_list.append(cur)
        enc = [self.dropout(self.embed(xi)) for xi in x_list]     # [B, L_i, d]
        for blk in self.pdm_blocks:
            enc = blk(enc)
        if self.head_mode == "finest":
            logits = self.heads[0](enc[0])                         # [B, seg_len, 16]
        else:
            # multi-predictor mixing: per-scale head, nearest-upsampled to the bin grid, summed
            logits = self.heads[0](enc[0])
            for i in range(1, self.n_scales):
                li = enc[i].size(1)
                up = F.interpolate(self.heads[i](enc[i]).transpose(1, 2), size=self.seg_len,
                                   mode="nearest").transpose(1, 2)
                logits = logits + up
        return self.log_softmax(logits)


def build_timemixer_hic(n_features: int, arch_config: Optional[Dict[str, Any]] = None) -> TimeMixerHiCModel:
    kw = dict(arch_config or {})
    valid = set(TimeMixerConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown TimeMixer config keys: {bad}")
    cfg = TimeMixerConfig(**kw)
    return TimeMixerHiCModel(n_features, cfg)


def timemixer_config_dict(model: TimeMixerHiCModel) -> Dict[str, Any]:
    return model.cfg.to_dict()
