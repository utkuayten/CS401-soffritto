"""Option 3 — xLSTM (mLSTM) full-chromosome sequence-labeling backbone (pure PyTorch).

A faithful, MPS-friendly re-implementation of the xLSTM *mLSTM* block stack from
``NX-AI/xlstm`` (Beck et al., "xLSTM: Extended Long Short-Term Memory", arXiv:2405.04517;
official repo files ``xlstm/blocks/xlstm_block.py``, ``xlstm/blocks/mlstm/{layer,cell}.py``,
``xlstm/blocks/mlstm/backends.py``, ``xlstm/components/{conv,feedforward,init,linear_headwise,ln}.py``)
adapted to per-bin 16-class output on variable-length full chromosomes:

  * ``mLSTMLayer``: up-projection ``d -> 2 * inner`` (``inner = round(proj_factor * d)``),
    split into ``x_mlstm`` and output-gate branch ``z``; causal depthwise conv1d
    (kernel ``conv_kernel``, SiLU) on ``x_mlstm``; headwise q/k/v projections
    (``LinearHeadwiseExpand``, block size ``qkv_proj_blocksize``); stabilised mLSTM cell;
    learnable skip ``h_tilde + skip * conv_act``; multiply by ``SiLU(z)``; down-projection.
  * ``mLSTMCell``: input gate ``i~ = exp(w_i [q,k,v]^T + b_i)``, forget gate
    ``f~ = sigmoid(w_f [q,k,v]^T + b_f)`` (bias linspace 3..6, weights 0), matrix memory
    ``C_t = f_t C_{t-1} + i_t k_t v_t^T``, normaliser state ``n_t``, read-out
    ``h_t = o~ * (C_t q_t) / max(|n_t^T q_t|, exp(-m_t))`` with the log-space stabiliser
    ``m_t = max(log f_t + m_{t-1}, log i_t)``; multi-head (``num_heads``) + MultiHeadLayerNorm
    (group norm over heads, official ``LayerNorm`` with residual weight ``1 + w``).
  * ``xLSTMBlock``: pre-norm residual ``x + mLSTM(norm(x))`` and (optional)
    ``x + GatedFeedForward(norm(x))`` with GELU gating and ``proj_factor`` = ``ffn_factor``.
  * Official initialisation: ``small_init`` (proj_up / qkv), ``wang_init`` (proj_down, FFN
    down with ``num_blocks``), zero forget-gate weights, linspace 3..6 forget bias,
    N(0, 0.1) input-gate bias, zero (residual) LayerNorm weights, ones learnable skip.

Chunking / state carry (training = truncated BPTT; evaluation = full chromosome):

  * The mLSTM recurrence is evaluated with the official *chunkwise-parallel* form
    (``chunkwise_simple`` with a single parallel chunk = the carried chunk): within a chunk
    all positions are processed in parallel (S x S gate-decay matrix), the recurrent state
    ``(C, n, m)`` and the 3-bin causal-conv state are carried across consecutive chunks of
    the same chromosome and reset to zero at every chromosome boundary.
  * Training: chunks of ``chunk_len`` bins, state detached between chunks (truncated BPTT,
    exactly the Soffritto chunk protocol), one AdamW step per chunk.
  * Evaluation: the same chunkwise kernel run over the whole chromosome with the state
    carried across chunks -> identical to the sequential recurrence (verified against the
    official recurrent step in ``smoke_opt34.py``: max abs diff < 1e-4).
  * ``bidirectional=True`` adds a second mLSTM branch that reads every chunk in reverse
    order (chunk-local bidirectional mLSTM, the exact mLSTM analogue of the Soffritto
    ``nn.LSTM(bidirectional=True)`` chunk protocol): its state is carried across chunks in
    forward processing order like the BiLSTM backward-direction state.  The two branch
    outputs are concatenated before the linear 16-class head.

No padding is needed: every chunk can have an arbitrary length (the last chunk of a
chromosome is shorter); batch = 1 chromosome, state reset at chromosome start, so nothing
leaks across chromosomes.  The model input is only the standardised feature matrix ``X``
(9 or 10 columns); targets never enter the forward pass.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass
class XLSTMConfig:
    d_model: int = 128
    num_blocks: int = 4
    num_heads: int = 4
    proj_factor: float = 2.0          # mLSTM inner up-projection factor (official 2.0)
    qkv_proj_blocksize: int = 4       # official qkv_proj_blocksize
    conv_kernel: int = 4              # official conv1d_kernel_size
    ffn_factor: float = 1.3           # GatedFeedForward proj factor (official 1.3); 0 -> no FFN
    dropout: float = 0.0
    bidirectional: bool = False       # chunk-local bidirectional mLSTM (2 branches)
    chunk_len: int = 128              # training chunk = parallel chunk length
    bias: bool = False                # official blocks use bias=False
    embed_bias: bool = True
    head_hidden: int = 0              # 0 -> linear head; >0 -> Linear(d, h) GELU Linear(h, 16)
    num_classes: int = 16

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# official components
# ---------------------------------------------------------------------------


class ResLayerNorm(nn.Module):
    """Official ``xlstm.components.ln.LayerNorm`` (weight = residual ``1 + w``, no bias)."""

    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim))
        self.eps = float(eps)
        self.ndim = int(ndim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.ndim,), weight=1.0 + self.weight, bias=None, eps=self.eps)


class MultiHeadLayerNorm(nn.Module):
    """Official ``MultiHeadLayerNorm``: group norm over heads, residual weight ``1 + w``."""

    def __init__(self, ndim: int, num_heads: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(ndim))
        self.num_heads = int(num_heads)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, NH, S, DH]
        B, NH, S, DH = x.shape
        y = x.transpose(1, 2).reshape(B * S, NH * DH)
        y = F.group_norm(y, num_groups=NH, weight=1.0 + self.weight, bias=None, eps=self.eps)
        return y.view(B, S, NH, DH).transpose(1, 2)


class CausalConv1d(nn.Module):
    """Official causal depthwise conv1d (``xlstm.components.conv.CausalConv1d``) with
    optional carried state (last ``kernel_size - 1`` inputs of the same sequence)."""

    def __init__(self, feature_dim: int, kernel_size: int = 4, bias: bool = True):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.kernel_size = int(kernel_size)
        self.pad = max(0, self.kernel_size - 1)
        if self.kernel_size == 0:
            self.conv = None
        else:
            self.conv = nn.Conv1d(self.feature_dim, self.feature_dim, kernel_size=self.kernel_size,
                                  padding=0, groups=self.feature_dim, bias=bias)

    def forward(self, x: torch.Tensor, conv_state: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x: [B, S, F]; conv_state: [B, pad, F] or None. Returns (y [B, S, F], new_state)."""
        if self.kernel_size == 0:
            return x, None
        B, S, Fdim = x.shape
        if self.pad == 0:
            y = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return y, None
        if conv_state is None:
            conv_state = x.new_zeros(B, self.pad, Fdim)
        inp = torch.cat([conv_state, x], dim=1)                      # [B, pad + S, F]
        y = self.conv(inp.transpose(1, 2)).transpose(1, 2)           # [B, pad + S - (K-1), F] = [B, S, F]
        new_state = inp[:, -self.pad:, :].contiguous()               # last K-1 inputs
        return y, new_state


class LinearHeadwiseExpand(nn.Module):
    """Official ``LinearHeadwiseExpand`` (block-diagonal headwise linear, expand factor 1)."""

    def __init__(self, in_features: int, num_heads: int, bias: bool = False):
        super().__init__()
        if in_features % num_heads != 0:
            raise ValueError(f"in_features {in_features} not divisible by num_heads {num_heads}")
        self.in_features = int(in_features)
        self.num_heads = int(num_heads)
        self.in_per_head = self.in_features // self.num_heads
        self.weight = nn.Parameter(torch.empty(self.num_heads, self.in_per_head, self.in_per_head))
        self.bias = nn.Parameter(torch.empty(self.in_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight.data, mean=0.0, std=math.sqrt(2 / 5 / self.weight.shape[-1]))
        if self.bias is not None:
            nn.init.zeros_(self.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.view(*shape[:-1], self.num_heads, self.in_per_head)
        x = torch.einsum("...hd,hod->...ho", x, self.weight)
        x = x.reshape(*shape[:-1], -1)
        if self.bias is not None:
            x = x + self.bias
        return x


def _bias_linspace_init_(param: torch.Tensor, start: float = 3.0, end: float = 6.0) -> None:
    with torch.no_grad():
        param.copy_(torch.linspace(start, end, param.shape[0]))


def _small_init_(param: torch.Tensor, dim: int) -> None:
    nn.init.normal_(param, mean=0.0, std=math.sqrt(2.0 / (5.0 * dim)))


def _wang_init_(param: torch.Tensor, dim: int, num_blocks: int) -> None:
    nn.init.normal_(param, mean=0.0, std=2.0 / max(1, num_blocks) / math.sqrt(dim))


# ---------------------------------------------------------------------------
# stabilised mLSTM cell (chunkwise-parallel, state carry)
# ---------------------------------------------------------------------------


def mlstm_chunk_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        igate_preact: torch.Tensor, fgate_preact: torch.Tensor,
                        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                        eps: float = 1e-6
                        ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Official ``chunkwise_simple`` with NS=1 (one parallel chunk) + initial state.

    q, k, v : [B, NH, S, DH]      (v already projected; q is scaled here by 1/sqrt(DH))
    igate_preact, fgate_preact : [B, NH, S, 1]   (input-gate pre-activation, forget pre-activation)
    state : (C [B,NH,DH,DH], n [B,NH,DH,1], m [B,NH,1,1]) or None

    Returns h [B, NH, S, DH] and the new state.  Works for any S >= 1.
    """
    B, NH, S, DH = q.shape
    _dtype, _device = q.dtype, q.device
    if state is None:
        C0 = torch.zeros((B, NH, DH, DH), dtype=_dtype, device=_device)
        n0 = torch.zeros((B, NH, DH, 1), dtype=_dtype, device=_device)
        m0 = torch.zeros((B, NH, 1, 1), dtype=_dtype, device=_device)
    else:
        C0, n0, m0 = state
        C0 = C0.to(device=_device, dtype=_dtype)
        n0 = n0.to(device=_device, dtype=_dtype)
        m0 = m0.to(device=_device, dtype=_dtype)

    qs = q * (1.0 / math.sqrt(DH))
    log_fgates = F.logsigmoid(fgate_preact)                     # [B,NH,S,1]
    log_fg_acc = torch.cumsum(log_fgates, dim=-2)               # Lambda_t
    lam_end = log_fg_acc[:, :, -1:, :]                          # Lambda_S [B,NH,1,1]

    # chunk summary (kv, ksum) with the per-chunk max-log stabiliser m_loc
    logg = igate_preact - log_fg_acc                            # a_t - Lambda_t  [B,NH,S,1]
    m_loc = logg.max(dim=-2, keepdim=True).values + lam_end     # [B,NH,1,1]
    logg_stab = logg + lam_end - m_loc                          # <= 0
    w = torch.exp(logg_stab)                                    # [B,NH,S,1]
    kw = k * w                                                  # [B,NH,S,DH]
    kv = kw.transpose(-1, -2) @ v                               # [B,NH,DH,DH]
    ksum = kw.sum(dim=-2).unsqueeze(-1)                         # [B,NH,DH,1]

    m_new = torch.maximum(lam_end + m0, m_loc)                  # [B,NH,1,1]
    fg_act = torch.exp(lam_end + m0 - m_new)                    # [B,NH,1,1]
    ig_act = torch.exp(m_loc - m_new)                           # [B,NH,1,1]
    C_new = fg_act * C0 + ig_act * kv                           # [B,NH,DH,DH]
    n_new = fg_act * n0 + ig_act * ksum                         # [B,NH,DH,1]

    # intra-chunk parallel form (official parallel_stabilized_simple structure with the
    # state-dependent stabiliser stab = max(D_max, m_old + Lambda_t))
    lam = log_fg_acc[..., 0]                                    # [B,NH,S]
    log_fg_matrix = lam.unsqueeze(-1) - lam.unsqueeze(-2)       # [B,NH,S,S]  (row t, col s)
    causal = torch.tril(torch.ones((S, S), dtype=torch.bool, device=_device))
    log_fg_matrix = log_fg_matrix.masked_fill(~causal, float("-inf"))
    log_D = log_fg_matrix + igate_preact.transpose(-1, -2)      # + a_s
    D_max = log_D.max(dim=-1, keepdim=True).values              # [B,NH,S,1]
    stab = torch.maximum(D_max, m0 + log_fg_acc)                # [B,NH,S,1]
    D = torch.exp(log_D - stab)                                 # [B,NH,S,S]
    qk = qs @ k.transpose(-1, -2)                               # [B,NH,S,S]
    E = qk * D
    inter_q = qs * torch.exp(m0 + log_fg_acc - stab)            # [B,NH,S,DH]
    inter_C = inter_q @ C0                                      # [B,NH,S,DH]
    inter_n = inter_q @ n0                                      # [B,NH,S,1]
    numer = E @ v + inter_C
    normalizer = torch.maximum((E.sum(dim=-1, keepdim=True) + inter_n).abs(),
                               torch.exp(-stab)) + eps
    h = numer / normalizer
    return h, (C_new, n_new, m_new)


def mlstm_recurrent_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                              igate_preact: torch.Tensor, fgate_preact: torch.Tensor,
                              state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                              eps: float = 1e-6):
    """Official ``recurrent_step_stabilized_simple`` applied step by step (reference only,
    used by the smoke tests to verify the chunkwise kernel).  Inputs as in
    :func:`mlstm_chunk_forward`; returns h [B,NH,S,DH] and the final state."""
    B, NH, S, DH = q.shape
    if state is None:
        C = torch.zeros((B, NH, DH, DH), dtype=q.dtype, device=q.device)
        n = torch.zeros((B, NH, DH, 1), dtype=q.dtype, device=q.device)
        m = torch.zeros((B, NH, 1, 1), dtype=q.dtype, device=q.device)
    else:
        C, n, m = state
    hs = []
    for t in range(S):
        qt = q[:, :, t, :]                       # [B,NH,DH]
        kt = k[:, :, t, :]
        vt = v[:, :, t, :]
        a_t = igate_preact[:, :, t, :]           # [B,NH,1]
        f_t = fgate_preact[:, :, t, :]
        log_fg = F.logsigmoid(f_t)               # [B,NH,1]
        m_new = torch.maximum(log_fg + m[:, :, 0, :], a_t)          # [B,NH,1]
        fg = torch.exp(log_fg + m[:, :, 0, :] - m_new)              # [B,NH,1]
        ig = torch.exp(a_t - m_new)                                 # [B,NH,1]
        k_s = kt / math.sqrt(DH)
        C = fg.unsqueeze(-1) * C + ig.unsqueeze(-1) * (k_s.unsqueeze(-1) @ vt.unsqueeze(-2))
        n = fg.unsqueeze(-1) * n + ig.unsqueeze(-1) * k_s.unsqueeze(-1)
        h_num = (qt.unsqueeze(-2) @ C).squeeze(-2)                  # [B,NH,DH]
        qn = (qt.unsqueeze(-2) @ n).squeeze(-1)                     # [B,NH,1]
        denom = torch.maximum(qn.abs(), torch.exp(-m_new)) + eps
        hs.append(h_num / denom)
        m = m_new.unsqueeze(-1)
    return torch.stack(hs, dim=2), (C, n, m)


class mLSTMCell(nn.Module):
    """Official ``mLSTMCell`` (igate/fgate linear over concat[q,k,v] + MultiHeadLayerNorm)."""

    def __init__(self, inner_dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.inner_dim = int(inner_dim)
        self.num_heads = int(num_heads)
        if self.inner_dim % self.num_heads != 0:
            raise ValueError(f"inner dim {inner_dim} not divisible by num_heads {num_heads}")
        self.head_dim = self.inner_dim // self.num_heads
        self.igate = nn.Linear(3 * self.inner_dim, self.num_heads, bias=True)
        self.fgate = nn.Linear(3 * self.inner_dim, self.num_heads, bias=True)
        self.outnorm = MultiHeadLayerNorm(self.inner_dim, self.num_heads)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.outnorm.weight.data.zero_()
        nn.init.zeros_(self.fgate.weight)
        _bias_linspace_init_(self.fgate.bias, start=3.0, end=6.0)
        nn.init.zeros_(self.igate.weight)
        nn.init.normal_(self.igate.bias, mean=0.0, std=0.1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """q,k,v: [B, S, inner]; returns h [B, S, inner] and the new (C, n, m) state."""
        B, S, _ = q.shape
        head_dim = self.head_dim
        if_gate_input = torch.cat([q, k, v], dim=-1)            # [B,S,3*inner]
        ig = self.igate(if_gate_input).transpose(1, 2).unsqueeze(-1)   # [B,NH,S,1]
        fg = self.fgate(if_gate_input).transpose(1, 2).unsqueeze(-1)   # [B,NH,S,1]
        qh = q.view(B, S, self.num_heads, head_dim).transpose(1, 2)
        kh = k.view(B, S, self.num_heads, head_dim).transpose(1, 2)
        vh = v.view(B, S, self.num_heads, head_dim).transpose(1, 2)
        h, new_state = mlstm_chunk_forward(qh, kh, vh, ig, fg, state)
        h = self.outnorm(h)                                     # [B,NH,S,DH]
        h = h.transpose(1, 2).reshape(B, S, self.inner_dim)
        return h, new_state


class mLSTMLayer(nn.Module):
    """Official ``mLSTMLayer`` + carried state (conv state, mLSTM state)."""

    def __init__(self, cfg: XLSTMConfig, num_blocks: int):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        inner = int(round(float(cfg.proj_factor) * d))
        # qkv block size must divide inner and num_proj_heads = inner // blocksize must be >= 1;
        # every block-diagonal head has in_per_head = blocksize
        blocksize = int(cfg.qkv_proj_blocksize)
        if inner % blocksize != 0:
            raise ValueError(f"inner dim {inner} not divisible by qkv_proj_blocksize {blocksize}")
        if inner % int(cfg.num_heads) != 0:
            raise ValueError(f"inner dim {inner} not divisible by num_heads {cfg.num_heads}")
        self.inner = inner
        self.qkv_proj_blocksize = blocksize
        num_proj_heads = inner // blocksize
        self.proj_up = nn.Linear(d, 2 * inner, bias=bool(cfg.bias))
        self.q_proj = LinearHeadwiseExpand(inner, num_proj_heads, bias=bool(cfg.bias))
        self.k_proj = LinearHeadwiseExpand(inner, num_proj_heads, bias=bool(cfg.bias))
        self.v_proj = LinearHeadwiseExpand(inner, num_proj_heads, bias=bool(cfg.bias))
        self.conv1d = CausalConv1d(inner, kernel_size=int(cfg.conv_kernel), bias=True)
        self.mlstm_cell = mLSTMCell(inner, int(cfg.num_heads), bias=bool(cfg.bias))
        self.learnable_skip = nn.Parameter(torch.ones(inner))
        self.proj_down = nn.Linear(inner, d, bias=bool(cfg.bias))
        self.dropout = nn.Dropout(float(cfg.dropout))
        self.num_blocks = int(num_blocks)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        d = self.cfg.d_model
        _small_init_(self.proj_up.weight, dim=d)
        if self.proj_up.bias is not None:
            nn.init.zeros_(self.proj_up.bias)
        _wang_init_(self.proj_down.weight, dim=d, num_blocks=self.num_blocks)
        if self.proj_down.bias is not None:
            nn.init.zeros_(self.proj_down.bias)
        nn.init.ones_(self.learnable_skip)
        for p in (self.q_proj, self.k_proj, self.v_proj):
            _small_init_(p.weight, dim=d)
            if p.bias is not None:
                nn.init.zeros_(p.bias)
        self.mlstm_cell.reset_parameters()

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x: [B, S, d]; state: {"mlstm": (C,n,m) | None, "conv": [B,pad,inner] | None}."""
        state = state or {}
        x_inner = self.proj_up(x)
        x_mlstm, z = torch.split(x_inner, [self.inner, self.inner], dim=-1)
        x_conv, conv_state = self.conv1d(x_mlstm, state.get("conv"))
        x_conv_act = F.silu(x_conv)
        q = self.q_proj(x_conv_act)
        k = self.k_proj(x_conv_act)
        v = self.v_proj(x_mlstm)
        h_tilde, mlstm_state = self.mlstm_cell(q, k, v, state.get("mlstm"))
        h_tilde = h_tilde + self.learnable_skip * x_conv_act
        h = h_tilde * F.silu(z)
        y = self.dropout(self.proj_down(h))
        return y, {"mlstm": mlstm_state, "conv": conv_state}


class GatedFeedForward(nn.Module):
    """Official ``GatedFeedForward`` (ffn_gated, GELU gate, proj_factor = ffn_factor)."""

    def __init__(self, cfg: XLSTMConfig, num_blocks: int):
        super().__init__()
        d = int(cfg.d_model)
        hidden = int(round(float(cfg.ffn_factor) * d))
        self.hidden = hidden
        self.d_model = d
        self.proj_up = nn.Linear(d, 2 * hidden, bias=bool(cfg.bias))
        self.proj_down = nn.Linear(hidden, d, bias=bool(cfg.bias))
        self.dropout = nn.Dropout(float(cfg.dropout))
        self.num_blocks = int(num_blocks)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        d = self.d_model
        _small_init_(self.proj_up.weight, dim=d)
        if self.proj_up.bias is not None:
            nn.init.zeros_(self.proj_up.bias)
        _wang_init_(self.proj_down.weight, dim=d, num_blocks=self.num_blocks)
        if self.proj_down.bias is not None:
            nn.init.zeros_(self.proj_down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_preact, up_proj = self.proj_up(x).split(self.hidden, dim=-1)
        return self.dropout(self.proj_down(F.gelu(gate_preact) * up_proj))


class xLSTMBlock(nn.Module):
    """Official ``xLSTMBlock``: pre-norm residual mLSTM + optional pre-norm residual FFN."""

    def __init__(self, cfg: XLSTMConfig, num_blocks: int):
        super().__init__()
        d = int(cfg.d_model)
        self.xlstm_norm = ResLayerNorm(d)
        self.xlstm = mLSTMLayer(cfg, num_blocks)
        if float(cfg.ffn_factor) > 0.0:
            self.ffn_norm = ResLayerNorm(d)
            self.ffn = GatedFeedForward(cfg, num_blocks)
        else:
            self.ffn_norm = None
            self.ffn = None

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, Any]] = None
                ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        state = state or {}
        y, new_state = self.xlstm(self.xlstm_norm(x), state.get("xlstm"))
        x = x + y
        if self.ffn is not None:
            x = x + self.ffn(self.ffn_norm(x))
        return x, {"xlstm": new_state}


class _xLSTMStream(nn.Module):
    """One directional stream: input embedding + blocks + post-blocks norm."""

    def __init__(self, n_features: int, cfg: XLSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(int(n_features), int(cfg.d_model), bias=bool(cfg.embed_bias))
        self.blocks = nn.ModuleList([xLSTMBlock(cfg, int(cfg.num_blocks)) for _ in range(int(cfg.num_blocks))])
        self.post_blocks_norm = ResLayerNorm(int(cfg.d_model))

    def forward(self, x: torch.Tensor, state: Optional[List[Any]] = None
                ) -> Tuple[torch.Tensor, List[Any]]:
        h = self.embed(x)
        if state is None:
            state = [None] * len(self.blocks)
        new_state: List[Any] = []
        for i, blk in enumerate(self.blocks):
            h, st = blk(h, state[i])
            new_state.append(st)
        return self.post_blocks_norm(h), new_state


# ---------------------------------------------------------------------------
# full model
# ---------------------------------------------------------------------------


class XLSTMHiCModel(nn.Module):
    """xLSTM (mLSTM) backbone + 16-class linear head -> log-probs, per bin.

    ``forward_chunk(x, state)`` processes an arbitrary-length chunk [B, S, C] (B = 1
    chromosome) and returns (logp [B, S, 16], new_state).  ``forward(x)`` processes a
    complete chromosome by carrying the state across consecutive ``chunk_len`` chunks
    (used for evaluation; identical chunking to training, but without detaching).
    """

    def __init__(self, n_features: int, cfg: XLSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.n_features = int(n_features)
        self.chunk_len = int(cfg.chunk_len)
        self.bidirectional = bool(cfg.bidirectional)
        self.fwd = _xLSTMStream(n_features, cfg)
        if self.bidirectional:
            self.bwd = _xLSTMStream(n_features, cfg)
        else:
            self.bwd = None
        head_in = int(cfg.d_model) * (2 if self.bidirectional else 1)
        if int(cfg.head_hidden) > 0:
            self.head = nn.Sequential(nn.Linear(head_in, int(cfg.head_hidden)), nn.GELU(),
                                      nn.Linear(int(cfg.head_hidden), int(cfg.num_classes)))
        else:
            self.head = nn.Linear(head_in, int(cfg.num_classes))
        self.log_softmax = nn.LogSoftmax(dim=-1)

    # ---- state helpers ----
    def init_state(self, batch_size: int = 1, device=None, dtype=torch.float32):
        if self.bidirectional:
            return {"fwd": None, "bwd": None}
        return {"fwd": None}

    def detach_state(self, state):
        def _d(s):
            if s is None:
                return None
            # nested list over blocks -> dicts {"xlstm": {"mlstm": (C,n,m), "conv": tensor}}
            out = []
            for blk in s:
                xl = blk["xlstm"]
                ml = xl["mlstm"]
                out.append({"xlstm": {
                    "mlstm": tuple(t.detach() for t in ml),
                    "conv": (xl["conv"].detach() if xl["conv"] is not None else None)}})
            return out
        return {k: _d(v) for k, v in state.items()}

    def _run_branch(self, stream: _xLSTMStream, x: torch.Tensor, state):
        h, new_state = stream(x, state)
        return h, new_state

    def forward_chunk(self, x: torch.Tensor, state: Optional[Dict[str, Any]] = None
                      ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """x: [B, S, C] -> (log-probs [B, S, 16], new state)."""
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        h_f, st_f = self._run_branch(self.fwd, x, state.get("fwd"))
        if self.bidirectional:
            # chunk-local backward stream: reads the chunk in reverse, state carried forward
            x_rev = torch.flip(x, dims=[1])
            h_b_rev, st_b = self._run_branch(self.bwd, x_rev, state.get("bwd"))
            h_b = torch.flip(h_b_rev, dims=[1])
            h = torch.cat([h_f, h_b], dim=-1)
            new_state = {"fwd": st_f, "bwd": st_b}
        else:
            h = h_f
            new_state = {"fwd": st_f}
        logp = self.log_softmax(self.head(h))
        return logp, new_state

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, Any]] = None
                ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Full-sequence forward: chunked with carried state (default chunk_len)."""
        B, L, _ = x.shape
        cl = max(1, int(self.chunk_len))
        outs = []
        st = state
        for s in range(0, L, cl):
            e = min(L, s + cl)
            logp, st = self.forward_chunk(x[:, s:e, :], st)
            outs.append(logp)
        return torch.cat(outs, dim=1), st


def build_xlstm_hic(n_features: int, arch_config: Optional[Dict[str, Any]] = None) -> XLSTMHiCModel:
    """Build from a plain dict (unknown keys rejected)."""
    kw = dict(arch_config or {})
    valid = set(XLSTMConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown xLSTM config keys: {bad}")
    cfg = XLSTMConfig(**kw)
    return XLSTMHiCModel(n_features, cfg)


def xlstm_config_dict(model: XLSTMHiCModel) -> Dict[str, Any]:
    return model.cfg.to_dict()
