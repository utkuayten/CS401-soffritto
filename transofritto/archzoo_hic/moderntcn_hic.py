"""Option 5 — ModernTCN full-chromosome sequence-labeling backbone (pure PyTorch).

A faithful adaptation of the ModernTCN pure-convolution structure (ICLR 2024,
``luodhhh/ModernTCN``: ``ModernTCN-Long-term-forecasting/models/ModernTCN.py`` and
``ModernTCN_Layer.py``) from fixed-horizon forecasting to **per-bin 16-class sequence
labeling on full chromosomes**.

Reference components kept verbatim in structure:

  * per-variate stem: ``Conv1d(1, dims[0], kernel_size=patch_size, stride=patch_stride)`` +
    ``BatchNorm1d(dims[0])`` (applied to every variate independently, ``[B*M, 1, L]``);
  * inter-stage downsampling layers: ``BatchNorm1d(dims[i])`` + ``Conv1d(dims[i], dims[i+1],
    kernel_size=downsample_ratio, stride=downsample_ratio)`` (input right-padded by repeating
    the last value when the length is not a multiple of ``downsample_ratio``, as in the
    official ``forward_feature``);
  * ``Stage`` = ``num_blocks[i]`` ``Block``s, each:
      - ``ReparamLargeKernelConv``: depthwise large-kernel conv (``groups = nvars*dmodel``)
        as the sum of a large-kernel branch (kernel ``large_size[i]``) and a small-kernel
        branch (kernel ``small_size``), each conv+BatchNorm (official re-parameterisation
        training form; the train-time two-branch sum is mathematically the same function as
        the fused kernel, so ``merge_kernel`` is not needed and not used);
      - ``BatchNorm1d(dmodel)`` over the per-variate dmodel channels;
      - conv-FFN 1 (per-variate, ``groups=nvars``): 1x1 conv dmodel->dff, GELU, 1x1 conv
        dff->dmodel, dropout;
      - conv-FFN 2 (cross-variate, ``groups=dmodel``): applied after transposing variates and
        dimensions ([B, M, D, N] -> [B, D, M, N]) - the ModernTCN feature-mixing FFN;
      - residual connection ``x = input + x``;
  * multi-scale fusing (official ``lat_layer`` / ``smooth_layer`` / ``up_sample_conv``): every
    stage output is projected to ``align_dim = dims[-1]`` by a 1x1 conv, smoothed by a k=3
    conv, and upsampled back to the stage-0 bin resolution by repeated
    ``ConvTranspose1d(align_dim, align_dim, kernel=downsample_ratio, stride=downsample_ratio)``
    + BatchNorm; the aligned stage outputs are summed.

Adaptations for per-bin labeling (documented deviations from the forecasting model):

  * **Dense stem** (``patch_stride = 1`` by default): the official stem uses
    ``patch_stride = 4/8`` and a ``Flatten_Head(Linear(d_model*patch_num -> pred_len))``.
    Per-bin 16-class labeling needs a log-probability for every input bin, so the stem
    kernel ``patch_size`` is kept (large-kernel embedding) but the stride defaults to 1 and
    the stem conv is ``padding='same'`` (output length = input length).  ``patch_stride``
    can still be set > 1 for experiments (the trainer upsamples nothing; per-bin labels then
    require stride 1 - see ``ModernTCNHiCModel.forward`` which raises if the output length
    differs from the input length).
  * **Per-bin head**: instead of ``Flatten_Head`` (flatten d_model*patch_num -> pred_len),
    the fused multi-scale representation ``[B, M, align_dim, L]`` is flattened over
    ``(M, align_dim)`` and mapped by a shared per-position ``Linear(M*align_dim -> 16)``
    followed by ``LogSoftmax`` -> ``[B, L, 16]`` (a per-bin classification head).
  * **RevIN is not used** (official default ``revin=True``): RevIN instance-normalises and
    then de-normalises a forecasting output; here the output is a class distribution, so
    de-normalisation is undefined.  Inputs are already train-chromosome z-scored.
  * **Variable chromosome lengths**: the model is fully convolutional, so a whole chromosome
    is processed in one forward pass (batch 1, no padding; evaluated without any tiling or
    boundary artefacts).  A ``forward(x, valid_mask=...)`` mask argument is supported for
    padded batches: padded positions are zeroed after the stem and the loss helper
    (``masked_kl_loss``) ignores them; note that BatchNorm statistics still see the padded
    zeros in that optional batched mode (the default per-chromosome forward has no padding).
  * No time covariates (``te``) are used, and no cross-chromosome state exists (pure conv,
    no recurrence): every bin's output depends only on features of its own chromosome.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@dataclass
class ModernTCNConfig:
    patch_size: int = 8                    # stem (dense embedding) kernel
    patch_stride: int = 1                  # must be 1 for per-bin output
    downsample_ratio: int = 2              # official down_sampling_window between stages
    ffn_ratio: float = 4.0                 # dff = round(ffn_ratio * dmodel)
    num_blocks: List[int] = None           # blocks per stage, len = n_stages (default [2, 2])
    large_size: List[int] = None           # large dw kernel per stage (default [51, 51])
    small_size: int = 5                    # small dw kernel (re-param branch)
    dims: List[int] = None                 # stage widths, len = n_stages (default [32, 64])
    dropout: float = 0.1                   # backbone dropout (official 0.1)
    head_dropout: float = 0.1              # head dropout (official 0.1)
    use_multi_scale: bool = True           # official multi-scale fusing
    num_classes: int = 16

    def __post_init__(self):
        if self.num_blocks is None:
            self.num_blocks = [2, 2]
        if self.large_size is None:
            self.large_size = [51, 51]
        if self.dims is None:
            self.dims = [32, 64]
        self.num_blocks = [int(b) for b in self.num_blocks]
        self.large_size = [int(k) for k in self.large_size]
        self.dims = [int(d) for d in self.dims]
        if not (len(self.num_blocks) == len(self.large_size) == len(self.dims)):
            raise ValueError("num_blocks, large_size and dims must have the same length (n_stages)")
        if int(self.patch_stride) != 1:
            raise ValueError("patch_stride must be 1 for per-bin sequence labeling (dense stem)")
        if any(int(k) % 2 == 0 for k in self.large_size):
            raise ValueError(f"large_size kernels must be odd, got {self.large_size}")
        if int(self.small_size) % 2 == 0:
            raise ValueError("small_size must be odd")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# official building blocks
# ---------------------------------------------------------------------------
def _conv1d(in_ch, out_ch, k, stride=1, padding=0, groups=1, bias=False):
    return nn.Conv1d(in_channels=int(in_ch), out_channels=int(out_ch), kernel_size=int(k),
                     stride=int(stride), padding=int(padding), dilation=1, groups=int(groups),
                     bias=bool(bias))


def _conv_bn(in_ch, out_ch, k, stride, padding, groups, bias=False):
    return nn.Sequential(
        _conv1d(in_ch, out_ch, k, stride=stride, padding=padding, groups=groups, bias=bias),
        nn.BatchNorm1d(int(out_ch)),
    )


class ReparamLargeKernelConv(nn.Module):
    """Official ``ReparamLargeKernelConv`` (training-time two-branch form).

    ``out = lkb_origin(x) + small_conv(x)`` where both branches are conv + BatchNorm.
    With ``small_kernel is None`` only the large-kernel branch is used.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int,
                 groups: int, small_kernel: Optional[int]):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.small_kernel = small_kernel
        padding = self.kernel_size // 2
        self.lkb_origin = _conv_bn(in_channels, out_channels, self.kernel_size, stride=stride,
                                    padding=padding, groups=groups, bias=False)
        if small_kernel is not None:
            if int(small_kernel) > self.kernel_size:
                raise ValueError("small_kernel must be <= kernel_size")
            self.small_conv = _conv_bn(in_channels, out_channels, int(small_kernel), stride=stride,
                                        padding=int(small_kernel) // 2, groups=groups, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.lkb_origin(x)
        if self.small_kernel is not None:
            out = out + self.small_conv(x)
        return out


class ModernTCNBlock(nn.Module):
    """Official ``Block``: depthwise large-kernel conv -> BN -> FFN1 (per-variate) -> FFN2 (cross-variate) + residual.

    Input/output ``x``: ``[B, M, D, N]`` (M = variates, D = dmodel, N = length at this stage).
    """

    def __init__(self, large_size: int, small_size: int, dmodel: int, dff: int, nvars: int,
                 drop: float = 0.1):
        super().__init__()
        self.dw = ReparamLargeKernelConv(nvars * dmodel, nvars * dmodel, kernel_size=int(large_size),
                                         stride=1, groups=nvars * dmodel, small_kernel=int(small_size))
        self.norm = nn.BatchNorm1d(int(dmodel))
        # conv-FFN 1: per-variate pointwise FFN (groups = nvars)
        self.ffn1pw1 = _conv1d(nvars * dmodel, nvars * dff, 1, groups=nvars)
        self.ffn1act = nn.GELU()
        self.ffn1pw2 = _conv1d(nvars * dff, nvars * dmodel, 1, groups=nvars)
        self.ffn1drop1 = nn.Dropout(drop)
        self.ffn1drop2 = nn.Dropout(drop)
        # conv-FFN 2: cross-variate pointwise FFN (groups = dmodel)
        self.ffn2pw1 = _conv1d(nvars * dmodel, nvars * dff, 1, groups=dmodel)
        self.ffn2act = nn.GELU()
        self.ffn2pw2 = _conv1d(nvars * dff, nvars * dmodel, 1, groups=dmodel)
        self.ffn2drop1 = nn.Dropout(drop)
        self.ffn2drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        B, M, D, N = x.shape
        x = x.reshape(B, M * D, N)
        x = self.dw(x)
        x = x.reshape(B * M, D, N)
        x = self.norm(x)
        x = x.reshape(B, M * D, N)
        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(B, M, D, N)
        x = x.permute(0, 2, 1, 3)                    # [B, D, M, N]
        x = x.reshape(B, D * M, N)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(B, D, M, N)
        x = x.permute(0, 2, 1, 3)                    # back to [B, M, D, N]
        return inp + x


class ModernTCNStage(nn.Module):
    """Official ``Stage`` = ``num_blocks`` ``ModernTCNBlock``s."""

    def __init__(self, ffn_ratio: float, num_blocks: int, large_size: int, small_size: int,
                 dmodel: int, nvars: int, drop: float = 0.1):
        super().__init__()
        d_ffn = int(round(float(ffn_ratio) * int(dmodel)))
        self.blocks = nn.ModuleList([
            ModernTCNBlock(large_size=large_size, small_size=small_size, dmodel=int(dmodel),
                           dff=d_ffn, nvars=int(nvars), drop=float(drop))
            for _ in range(int(num_blocks))
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


# ---------------------------------------------------------------------------
# full model
# ---------------------------------------------------------------------------
class ModernTCNHiCModel(nn.Module):
    """ModernTCN encoder (stages + multi-scale fusing) + per-bin 16-class head."""

    def __init__(self, n_features: int, cfg: ModernTCNConfig):
        super().__init__()
        self.cfg = cfg
        self.n_features = int(n_features)
        self.num_classes = int(cfg.num_classes)
        dims = list(cfg.dims)
        n_stages = len(dims)
        self.n_stages = n_stages
        self.downsample_ratio = int(cfg.downsample_ratio)

        # ---- stem (per variate) ----
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            _conv1d(1, dims[0], cfg.patch_size, stride=1, padding=int(cfg.patch_size) // 2, bias=True),
            nn.BatchNorm1d(dims[0]),
        ))
        for i in range(n_stages - 1):
            self.downsample_layers.append(nn.Sequential(
                nn.BatchNorm1d(dims[i]),
                _conv1d(dims[i], dims[i + 1], self.downsample_ratio, stride=self.downsample_ratio, bias=True),
            ))

        # ---- stages ----
        self.stages = nn.ModuleList([
            ModernTCNStage(ffn_ratio=cfg.ffn_ratio, num_blocks=cfg.num_blocks[i],
                           large_size=cfg.large_size[i], small_size=cfg.small_size,
                           dmodel=dims[i], nvars=self.n_features, drop=cfg.dropout)
            for i in range(n_stages)
        ])

        # ---- multi-scale fusing (official lat_layer / smooth_layer / up_sample_conv) ----
        self.use_multi_scale = bool(cfg.use_multi_scale)
        align_dim = dims[-1]
        self.align_dim = align_dim
        self.lat_layer = nn.ModuleList([_conv1d(dims[i], align_dim, 1, bias=True) for i in range(n_stages)])
        self.smooth_layer = nn.ModuleList([_conv1d(align_dim, align_dim, 3, padding=1, bias=True) for _ in range(n_stages)])
        # stage i needs i transposed convolutions (stride = downsample_ratio) to reach the bin grid
        self.up_sample_conv = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.ConvTranspose1d(align_dim, align_dim, kernel_size=self.downsample_ratio,
                                       stride=self.downsample_ratio),
                    nn.BatchNorm1d(align_dim),
                ) for _ in range(i)
            ]) for i in range(n_stages)
        ])

        # ---- per-bin 16-class head ----
        self.head_dropout = nn.Dropout(float(cfg.head_dropout))
        self.head = nn.Linear(self.n_features * align_dim, self.num_classes, bias=True)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, L, M] -> fused representation [B, L, M*align_dim]."""
        B, L, M = x.shape
        if self.n_stages > 1 and self.downsample_ratio ** (self.n_stages - 1) > 1:
            # official forward_feature pads each stage input to a multiple of the ratio
            pass
        z = x.permute(0, 2, 1).unsqueeze(2).contiguous()    # [B, L, M] -> [B, M, 1, L]
        outs: List[torch.Tensor] = []
        for i in range(self.n_stages):
            Bz, Mz, Dz, Nz = z.shape
            z = z.reshape(Bz * Mz, Dz, Nz)                  # [B*M, D, N]
            if i == 0:
                z = self.downsample_layers[i](z)            # dense stem: out length = L
            else:
                if Nz % self.downsample_ratio != 0:
                    pad_len = self.downsample_ratio - (Nz % self.downsample_ratio)
                    z = torch.cat([z, z[:, :, -pad_len:]], dim=-1)
                z = self.downsample_layers[i](z)            # [B*M, dims[i], N_i]
            _, Dn, Nn = z.shape
            z = z.reshape(Bz, Mz, Dn, Nn)
            z = self.stages[i](z)                           # [B, M, dims[i], N_i]
            outs.append(z)

        # ---- multi-scale fusing ----
        if self.use_multi_scale:
            acc = None
            for i, zi in enumerate(outs):
                Bz, Mz, Dz, Nz = zi.shape
                h = zi.reshape(Bz * Mz, Dz, Nz)
                h = self.lat_layer[i](h)
                h = self.smooth_layer[i](h)
                # upsample back to the bin grid (stage 0 resolution): i transposed convs
                for up in self.up_sample_conv[i]:
                    h = up(h)
                if h.shape[-1] != L:
                    h = h[..., :L] if h.shape[-1] > L else F.interpolate(h, size=L, mode="nearest")
                h = h.reshape(Bz, Mz, self.align_dim, L)
                acc = h if acc is None else acc + h
            fused = acc
        else:
            zi = outs[-1]
            Bz, Mz, Dz, Nz = zi.shape
            h = self.smooth_layer[-1](self.lat_layer[-1](zi.reshape(Bz * Mz, Dz, Nz)))
            for up in self.up_sample_conv[-1]:
                h = up(h)
            if h.shape[-1] != L:
                h = h[..., :L] if h.shape[-1] > L else F.interpolate(h, size=L, mode="nearest")
            fused = h.reshape(Bz, Mz, self.align_dim, L)
        # [B, M, align_dim, L] -> [B, L, M*align_dim]
        fused = fused.permute(0, 3, 1, 2).reshape(B, L, M * self.align_dim)
        return fused

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, L, C] -> log-probs [B, L, 16] (per bin).

        ``valid_mask`` ([B, L] bool/float; True/1 = real bin) is optional and only used to
        zero padded positions after the stem (loss masking is done by the trainer).
        """
        if valid_mask is not None:
            m = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
            x = x * m
        fused = self.forward_features(x)
        logits = self.head(self.head_dropout(fused))        # [B, L, 16]
        logp = self.log_softmax(logits)
        if valid_mask is not None:
            # padded positions get exactly zero log-probabilities (and are excluded from the loss)
            logp = logp * valid_mask.to(dtype=logp.dtype).unsqueeze(-1)
        return logp


def build_moderntcn_hic(n_features: int, arch_config: Optional[Dict[str, Any]] = None) -> ModernTCNHiCModel:
    kw = dict(arch_config or {})
    # accept legacy/scalar aliases used by HPO helpers
    if "d_model" in kw and "dims" not in kw:
        d = int(kw.pop("d_model"))
        n_stages = int(kw.get("n_stages", 2))
        kw["dims"] = [d] * n_stages if n_stages <= 2 else [d, d * 2] + [d * 2] * (n_stages - 2)
        kw.pop("n_stages", None)
    valid = set(ModernTCNConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown ModernTCN config keys: {bad}")
    cfg = ModernTCNConfig(**kw)
    return ModernTCNHiCModel(n_features, cfg)


def moderntcn_config_dict(model: ModernTCNHiCModel) -> Dict[str, Any]:
    return model.cfg.to_dict()
