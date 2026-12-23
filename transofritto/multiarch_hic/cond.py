"""Teacher-history conditioning head shared by iTransformer and PatchTST.

Design (identical principle for both encoder-only architectures, inspired by Informer's
``lstm-teacher`` decoder history):

1. The *history tokens* are the frozen Soffritto teacher's probability trajectories for the
   last ``label_len=16`` window steps plus one zero pad step for ``pred_len=1``:
   ``teacher_hist[b, t, :] = exp(teacher(x_teacher)[b, -label_len + t, :])`` for t<label_len
   and zeros for t=label_len.  Shape ``[B, 17, 16]``; the teacher is frozen and the tensor is
   computed with ``torch.no_grad``.  No ground-truth target is ever used.
2. ``TeacherHistoryConditioner.forward(query, teacher_hist)`` embeds each of the 17 history
   steps (Linear 16 -> d_cond + learned positional embedding), applies a small Transformer
   encoder layer over the history sequence, then cross-attends a single *query* token from
   the model's own bin representation to those 17 history tokens.  The attention output is
   projected to a residual logit correction ``delta`` of size ``c_out=16``.  The projection
   is initialised small (normal std 0.02, zero bias) so the conditioning is active from
   step 0: perturbing the teacher history changes the prediction immediately (a zero-init
   correction would make a freshly built teacher_history model output the same logits as
   the plain model until its first optimizer step).
3. The architecture then computes ``log_softmax(base_logits + delta)`` at the predicted bin.

The base (plain) head of each architecture is left unchanged; only this additive
teacher-conditioned residual is added in ``teacher_history`` mode.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class TeacherHistoryConditioner(nn.Module):
    def __init__(self,
                 c_out: int = 16,
                 d_cond: int = 64,
                 d_query: int = 64,
                 n_heads: int = 4,
                 n_layers: int = 1,
                 d_ff: Optional[int] = None,
                 max_len: int = 32,
                 dropout: float = 0.0):
        super().__init__()
        if d_cond % n_heads != 0:
            raise ValueError(f"d_cond ({d_cond}) must be divisible by cond n_heads ({n_heads})")
        self.c_out = int(c_out)
        self.d_cond = int(d_cond)
        self.max_len = int(max_len)

        # history-token embedding + learned positional embedding
        self.in_proj = nn.Linear(self.c_out, self.d_cond)
        self.pos = nn.Parameter(torch.zeros(1, self.max_len, self.d_cond))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)

        # small self-attention encoder over the 17 history tokens
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_cond, nhead=int(n_heads), dim_feedforward=int(d_ff or 2 * self.d_cond),
            dropout=float(dropout), activation="gelu", batch_first=True, norm_first=True)
        self.hist_encoder = nn.TransformerEncoder(enc_layer, num_layers=int(max(1, n_layers)),
                                                  enable_nested_tensor=False)

        # query projection + cross-attention (query = model bin representation)
        self.q_proj = nn.Linear(int(d_query), self.d_cond)
        self.cross_attn = nn.MultiheadAttention(self.d_cond, int(n_heads), dropout=float(dropout),
                                                batch_first=True)
        # residual logit correction (small random init: active from step 0, see docstring)
        self.out_proj = nn.Linear(self.d_cond, self.c_out)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def encode_history(self, teacher_hist: torch.Tensor) -> torch.Tensor:
        """[B, L, 16] -> [B, L, d_cond] history tokens."""
        L = teacher_hist.shape[1]
        if L > self.max_len:
            raise ValueError(f"teacher history length {L} exceeds max_len {self.max_len}")
        tok = self.in_proj(teacher_hist) + self.pos[:, :L, :]
        return self.hist_encoder(tok)

    def forward(self, query: torch.Tensor, teacher_hist: torch.Tensor,
                return_weights: bool = False):
        """query: [B, d_query]; teacher_hist: [B, L, 16] -> delta [B, c_out] (+ attn weights)."""
        tokens = self.encode_history(teacher_hist)              # [B, L, d_cond]
        q = self.q_proj(query).unsqueeze(1)                     # [B, 1, d_cond]
        ctx, weights = self.cross_attn(q, tokens, tokens, need_weights=bool(return_weights),
                                       average_attn_weights=True)
        delta = self.out_proj(ctx.squeeze(1))                   # [B, c_out]
        if return_weights:
            return delta, weights
        return delta
