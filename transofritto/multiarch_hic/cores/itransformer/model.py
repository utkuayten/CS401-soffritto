"""Genomic iTransformer (vendored from repo/iTransformer/model/iTransformer.py) with an
optional teacher-history conditioning head.

Plain mode (``mode='plain'``) is structurally identical to the repo model:
same submodules, same names, same forward math (inverted variate tokens, encoder-only,
``projector`` -> ``feature_projection`` (LazyLinear) -> LogSoftmax on the last dim).
Given the same state_dict it produces the same output as the repo ``Model`` (verified in
``smoke_test.py``; the unused WaveletTokenizer code path of the repo model is omitted since
``use_wavelet=False`` in every genomic run).

Teacher-history mode (``mode='teacher_history'``) additionally builds a
``cond.TeacherHistoryConditioner``: a bin-level query (mean over the encoder's variate tokens)
cross-attends the 17 teacher-history tokens and adds a zero-initialised residual correction
to the 16 logits before the LogSoftmax.  ``x_dec`` / ``x_mark_dec`` are accepted for interface
parity only and are *never* used (no ground-truth target history is fed anywhere).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...cond import TeacherHistoryConditioner
from .layers import AttentionLayer, DataEmbedding_inverted, Encoder, EncoderLayer, FullAttention


@dataclass
class ITConfigs:
    seq_len: int = 32
    pred_len: int = 1
    enc_in: int = 10
    dec_in: int = 16
    c_out: int = 16
    d_model: int = 256
    n_heads: int = 2
    e_layers: int = 2
    d_ff: int = 2048
    dropout: float = 0.1572093622
    factor: int = 2
    activation: str = "gelu"
    embed: str = "timeF"
    freq: str = "w"
    use_norm: int = 0
    output_attention: bool = False
    class_strategy: str = "projection"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class iTransformerHIC(nn.Module):
    def __init__(self, configs: ITConfigs, mode: str = "plain",
                 cond_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.output_attention = bool(configs.output_attention)
        self.use_norm = bool(configs.use_norm)
        self.c_out = int(configs.c_out)
        self.mode = mode
        self.configs = configs

        # Embedding (inverted: B L N -> B (N+2) E; the 2 mark channels are extra tokens)
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)

        self.class_strategy = configs.class_strategy

        # Encoder-only architecture
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model, configs.d_ff, dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model))

        # Project to prediction horizon (token-wise): B N E -> B N S
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # Final head maps token-dim (N at runtime) -> c_out (lazy: materialised by a dry
        # forward in models.build_window_model BEFORE the optimizer is created)
        self.feature_projection = nn.LazyLinear(self.c_out)
        self.log_softmax = nn.LogSoftmax(dim=-1)

        self.cond: Optional[TeacherHistoryConditioner] = None
        if mode == "teacher_history":
            ck = dict(cond_kwargs or {})
            ck.setdefault("d_query", int(configs.d_model))
            ck.setdefault("c_out", self.c_out)
            self.cond = TeacherHistoryConditioner(**ck)

    def forward_core(self, x_enc: torch.Tensor, x_mark_enc: torch.Tensor,
                     teacher_hist: Optional[torch.Tensor] = None):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        _, _, N = x_enc.shape  # variate/token count at runtime (enc_in)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)                 # B N+2 E
        enc_out, attns = self.encoder(enc_out, attn_mask=None)          # B N+2 E

        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]    # B S N
        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        logits = self.feature_projection(dec_out)                       # B S c_out (pre-softmax)
        if self.cond is not None:
            if teacher_hist is None:
                raise ValueError("teacher_history mode requires teacher_hist")
            query = enc_out.mean(dim=1)                                 # [B, d_model] bin context
            delta = self.cond(query, teacher_hist)                      # [B, c_out]
            logits = logits + delta.unsqueeze(1)
        out = self.log_softmax(logits)
        return out[:, -self.pred_len:, :], attns

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None,
                teacher_hist: Optional[torch.Tensor] = None):
        # x_dec / x_mark_dec are IGNORED (encoder-only); never ground-truth targets.
        dec_out, attns = self.forward_core(x_enc, x_mark_enc, teacher_hist=teacher_hist)
        if self.output_attention:
            return dec_out, attns
        return dec_out
