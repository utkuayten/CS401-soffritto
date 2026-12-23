"""Genomic Autoformer (vendored from repo/PatchTST/PatchTST_supervised/models/Autoformer.py)
with 16-class log-prob output, channel reconciliation and optional teacher-history decoder
initialisation.

Repo bugs found and fixed in this copy (marked ``[multiarch_hic]`` below):

1. **Channel mismatch for enc_in != dec_in.**  The repo ``Model.forward`` decomposes the
   encoder input ``x_enc`` ([B, seq_len, enc_in]) and feeds the resulting trend/seasonal
   initialisations (enc_in channels) into the decoder, which works in ``dec_in`` channels.
   With the genomic task's ``enc_in=9/10`` and ``dec_in=c_out=16`` the decoder's
   ``trend = trend + residual_trend`` fails with a shape error ([B,17,10] + [B,17,16]).
   Fix: in *plain* mode a bias-free ``enc2dec = Linear(enc_in, dec_in)`` maps the encoder
   decomposition into decoder channel space (``None`` when ``enc_in == dec_in``, in which
   case the computation is identical to the repo code).
2. **Missing LogSoftmax.**  The repo Autoformer returns raw decoder outputs while its
   training code uses ``KLDivLoss`` (which expects log-probabilities).  Fix: apply
   ``LogSoftmax(dim=-1)`` to the ``[B, pred_len, c_out=16]`` output (same as the repo
   PatchTST/iTransformer genomic adaptations).
3. **Hard-coded CUDA in AutoCorrelation inference** (``.cuda()`` in
   ``time_delay_agg_inference``) — fixed in the vendored ``AutoCorrelation.py`` to use
   ``values.device`` so MPS/CPU eval works.

Teacher-history mode (``mode='teacher_history'``) replaces the decoder's *history series*
(same role the last ``label_len`` steps of the encoder's decomposition play in the original
Autoformer) with the frozen teacher's probability trajectory: the last ``label_len=16``
teacher-probability steps (16-dim = ``dec_in``) are decomposed with the same
``series_decomp`` (``moving_avg`` kernel); for the ``pred_len=1`` future step the trend is
padded with the last history trend step and the seasonal part with zeros.  The encoder still
sees the 10/9 input features; the teacher probabilities flow only through the decoder
initialisation — no ground-truth target history is used.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from .Autoformer_EncDec import (Decoder, DecoderLayer, Encoder, EncoderLayer,
                                my_Layernorm, series_decomp)
from .Embed import (DataEmbedding, DataEmbedding_wo_pos, DataEmbedding_wo_pos_temp,
                    DataEmbedding_wo_temp)


@dataclass
class AutoformerConfigs:
    seq_len: int = 32
    label_len: int = 16
    pred_len: int = 1
    enc_in: int = 10
    dec_in: int = 16
    c_out: int = 16
    d_model: int = 64
    n_heads: int = 8
    e_layers: int = 2
    d_layers: int = 1
    d_ff: int = 1024
    moving_avg: int = 25
    factor: int = 5
    dropout: float = 0.2474417505
    embed_type: int = 1
    embed: str = "timeF"
    freq: str = "w"
    activation: str = "gelu"
    output_attention: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AutoformerHIC(nn.Module):
    def __init__(self, configs: AutoformerConfigs, mode: str = "plain",
                 cond_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.configs = configs
        self.mode = mode
        self.seq_len = int(configs.seq_len)
        self.label_len = int(configs.label_len)
        self.pred_len = int(configs.pred_len)
        self.output_attention = bool(configs.output_attention)
        self.enc_in = int(configs.enc_in)
        self.dec_in = int(configs.dec_in)
        self.c_out = int(configs.c_out)

        # Decomp (encoder / plain decoder initialisation)
        kernel_size = int(configs.moving_avg)
        self.decomp = series_decomp(kernel_size)

        # Embedding (repo code path; embed_type 1 = value + temporal + positional)
        if configs.embed_type == 0:
            emb_cls = DataEmbedding_wo_pos
        elif configs.embed_type == 1:
            emb_cls = DataEmbedding
        elif configs.embed_type == 2:
            emb_cls = DataEmbedding_wo_pos
        elif configs.embed_type == 3:
            emb_cls = DataEmbedding_wo_temp
        elif configs.embed_type == 4:
            emb_cls = DataEmbedding_wo_pos_temp
        else:
            raise ValueError(f"Unknown embed_type {configs.embed_type}")
        self.enc_embedding = emb_cls(configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.dec_embedding = emb_cls(configs.dec_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model, configs.d_ff, moving_avg=configs.moving_avg,
                    dropout=configs.dropout, activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model))

        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(True, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model, configs.c_out, configs.d_ff,
                    moving_avg=configs.moving_avg, dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.d_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True))

        # [multiarch_hic] channel reconciliation enc_in -> dec_in (None when equal)
        self.enc2dec = (nn.Linear(self.enc_in, self.dec_in, bias=False)
                        if self.enc_in != self.dec_in else None)

        # [multiarch_hic] log-probs over the 16 classes
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def _decoder_init(self, x_enc: torch.Tensor, teacher_hist: Optional[torch.Tensor]):
        B = x_enc.shape[0]
        dev, dtype = x_enc.device, x_enc.dtype
        if self.mode == "teacher_history":
            if teacher_hist is None:
                raise ValueError("teacher_history mode requires teacher_hist")
            if teacher_hist.shape[-1] != self.dec_in:
                raise ValueError(f"teacher_hist last dim {teacher_hist.shape[-1]} != dec_in {self.dec_in}")
            hist = teacher_hist[:, :self.label_len, :]                 # [B, label_len, 16]
            seasonal_h, trend_h = self.decomp(hist)                    # [B, label_len, 16]
            pad_trend = trend_h[:, -1:, :].repeat(1, self.pred_len, 1)
            pad_seasonal = torch.zeros(B, self.pred_len, hist.shape[-1], device=dev, dtype=dtype)
            trend_init = torch.cat([trend_h, pad_trend], dim=1)
            seasonal_init = torch.cat([seasonal_h, pad_seasonal], dim=1)
            return seasonal_init, trend_init

        # plain mode: native Autoformer decoder initialisation from the encoder input
        seasonal_x, trend_x = self.decomp(x_enc)                       # [B, seq_len, enc_in]
        x_dec_space = self.enc2dec(x_enc) if self.enc2dec is not None else x_enc
        if self.enc2dec is not None:
            seasonal_x = self.enc2dec(seasonal_x)
            trend_x = self.enc2dec(trend_x)
        mean = x_dec_space.mean(dim=1, keepdim=True).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(B, self.pred_len, x_dec_space.shape[-1], device=dev, dtype=dtype)
        trend_init = torch.cat([trend_x[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_x[:, -self.label_len:, :], zeros], dim=1)
        return seasonal_init, trend_init

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None,
                teacher_hist: Optional[torch.Tensor] = None):
        # x_dec is accepted for interface parity and IGNORED (never ground-truth targets).
        seasonal_init, trend_init = self._decoder_init(x_enc, teacher_hist)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.dec_embedding(seasonal_init, x_mark_dec)
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None,
                                                 trend=trend_init)
        dec_out = seasonal_part + trend_part
        out = self.log_softmax(dec_out[:, -self.pred_len:, :])
        if self.output_attention:
            return out, attns
        return out
