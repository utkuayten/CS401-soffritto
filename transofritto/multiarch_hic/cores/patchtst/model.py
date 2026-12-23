"""Genomic PatchTST (vendored from repo/PatchTST/PatchTST_supervised/models/PatchTST.py)
with an optional teacher-history conditioning head.

Plain mode (``mode='plain'``) is structurally identical to the repo ``Model``: same
submodules (``decomp_module``/``model_res``/``model_trend`` for ``decomposition=1``, or
``model`` otherwise), same names, same forward math incl. ``log_softmax`` over ``c_out=16``.
Given the same state_dict it produces the same output as the repo ``Model`` (verified in
``smoke_test.py``).

Teacher-history mode adds a ``cond.TeacherHistoryConditioner``.  The *query* is the pooled
per-bin backbone representation (mean over the variate axis of the flattened encoder output;
concatenated over the residual/trend branches when ``decomposition=1``).  It cross-attends
the 17 teacher-history tokens and its zero-initialised projection is added as a residual
correction to the 16 logits before ``log_softmax``.  Patches / RevIN / decomposition / head
of the plain model are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...cond import TeacherHistoryConditioner
from .PatchTST_backbone import PatchTST_backbone
from .PatchTST_layers import series_decomp


@dataclass
class PatchTSTConfigs:
    seq_len: int = 32
    label_len: int = 16
    pred_len: int = 1
    enc_in: int = 10
    dec_in: int = 16
    c_out: int = 16
    e_layers: int = 2
    n_heads: int = 8
    d_model: int = 64
    d_ff: int = 1024
    dropout: float = 0.2474417505
    fc_dropout: float = 0.001834363147
    head_dropout: float = 0.006436888576
    patch_len: int = 8
    stride: int = 2
    padding_patch: str = "None"   # repo default is the string 'None' (= no padding)
    revin: int = 0
    affine: int = 0
    subtract_last: int = 0
    decomposition: int = 1
    kernel_size: int = 25
    individual: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PatchTSTHIC(nn.Module):
    def __init__(self, configs: PatchTSTConfigs, mode: str = "plain",
                 cond_kwargs: Optional[Dict[str, Any]] = None,
                 norm: str = "BatchNorm", attn_dropout: float = 0.0, act: str = "gelu",
                 key_padding_mask: Any = "auto", padding_var: Optional[int] = None,
                 attn_mask: Optional[torch.Tensor] = None, res_attention: bool = True,
                 pre_norm: bool = False, store_attn: bool = False, pe: str = "zeros",
                 learn_pe: bool = True, pretrain_head: bool = False, head_type: str = "flatten",
                 verbose: bool = False):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.mode = mode
        self.configs = configs

        c_in = int(configs.enc_in)
        context_window = int(configs.seq_len)
        target_window = int(configs.pred_len)
        n_layers = int(configs.e_layers)
        n_heads = int(configs.n_heads)
        d_model = int(configs.d_model)
        d_ff = int(configs.d_ff)
        dropout = float(configs.dropout)
        fc_dropout = float(configs.fc_dropout)
        head_dropout = float(configs.head_dropout)
        individual = int(configs.individual)
        patch_len = int(configs.patch_len)
        stride = int(configs.stride)
        padding_patch = configs.padding_patch
        revin = int(configs.revin)
        affine = int(configs.affine)
        subtract_last = int(configs.subtract_last)
        decomposition = int(configs.decomposition)
        kernel_size = int(configs.kernel_size)
        c_out = int(configs.c_out)

        self.decomposition = decomposition
        backbone_kwargs = dict(
            c_in=c_in, context_window=context_window, target_window=target_window,
            patch_len=patch_len, stride=stride, c_out=c_out, max_seq_len=1024,
            n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=None, d_v=None,
            d_ff=d_ff, norm=norm, attn_dropout=attn_dropout, dropout=dropout, act=act,
            key_padding_mask=key_padding_mask, padding_var=padding_var, attn_mask=attn_mask,
            res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
            pe=pe, learn_pe=learn_pe, fc_dropout=fc_dropout, head_dropout=head_dropout,
            padding_patch=padding_patch, pretrain_head=pretrain_head, head_type=head_type,
            individual=individual, revin=revin, affine=affine, subtract_last=subtract_last,
            verbose=verbose)
        if decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_backbone(**backbone_kwargs)
            self.model_res = PatchTST_backbone(**backbone_kwargs)
        else:
            self.model = PatchTST_backbone(**backbone_kwargs)

        # number of patches and flatten-head dimension (query dim for the conditioning head)
        patch_num = int((context_window - patch_len) / stride + 1)
        if padding_patch == "end":
            patch_num += 1
        head_nf = d_model * patch_num
        self.head_nf = head_nf
        self.patch_num = patch_num

        self.log_softmax = nn.LogSoftmax(dim=-1)

        self.cond: Optional[TeacherHistoryConditioner] = None
        if mode == "teacher_history":
            ck = dict(cond_kwargs or {})
            ck.setdefault("c_out", c_out)
            # query = pooled backbone repr; concatenated over res/trend branches if decomposed
            ck.setdefault("d_query", head_nf * (2 if decomposition else 1))
            self.cond = TeacherHistoryConditioner(**ck)

    def forward(self, x, x_mark=None, x_dec=None, x_mark_dec=None,
                teacher_hist: Optional[torch.Tensor] = None):  # x: [B, seq_len, C]
        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)              # [B, L, C] each
            res_init = res_init.permute(0, 2, 1)                       # [B, C, L]
            trend_init = trend_init.permute(0, 2, 1)                   # [B, C, L]
            res, repr_res = self.model_res.forward_with_repr(res_init)       # [B, pred_len, c_out]
            trend, repr_trend = self.model_trend.forward_with_repr(trend_init)
            logits = res + trend
            query = torch.cat([repr_res, repr_trend], dim=-1) if self.cond is not None else None
        else:
            logits, repr_vec = self.model.forward_with_repr(x.permute(0, 2, 1))  # [B, C, L]
            query = repr_vec if self.cond is not None else None

        if self.cond is not None:
            if teacher_hist is None:
                raise ValueError("teacher_history mode requires teacher_hist")
            delta = self.cond(query, teacher_hist)                     # [B, c_out]
            logits = logits + delta.unsqueeze(1)

        return self.log_softmax(logits)                                # [B, pred_len, c_out]
