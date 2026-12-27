"""Teacher-stacked residual corrector (Option 1).

Frozen H1 Soffritto teacher outputs per-bin log-probs ``t_logp`` [L, 16].  A small residual
network reads the *inputs* ``concat([t_logp, features])`` [L, 16 + nf] and predicts a
correction ``delta`` [L, 16].  The corrected distribution is

    final_logp = log_softmax(t_logp + delta)          # == log_softmax(teacher_logits + delta)

(``t_logp`` differs from the teacher logits by a per-row additive constant, so adding
``delta`` to the log-probs is equivalent to adding it to the logits).

Leak-free by construction: the forward signature takes ONLY the stacked input tensor
(teacher log-probs + features); targets are never passed.  The output head is zero-initialised
so at initialisation ``delta == 0`` and the model reproduces the frozen teacher exactly.

All networks share one interface for "local context with halo":
    forward(inp: [B, T + 2*context, 16 + nf]) -> delta [B, T, 16]
i.e. the first/last ``context`` positions are halo context that is consumed but not
predicted.  For a single chromosome the caller zero-pads ``context`` bins on both sides;
segments then use exactly the same convention as the full-chromosome forward.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_TYPES = ("mlp", "conv", "bilstm")


class StackResidual(nn.Module):
    """Residual corrector over frozen teacher log-probs + input features."""

    def __init__(self, in_ch: int, model_type: str = "conv", context: int = 16,
                 hidden: int = 64, layers: int = 2, dropout: float = 0.0,
                 n_classes: int = 16):
        super().__init__()
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {model_type!r}")
        self.in_ch = int(in_ch)
        self.model_type = str(model_type)
        self.context = int(context)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.n_classes = int(n_classes)
        k = self.context

        if model_type == "mlp":
            # per-bin MLP over the flattened (2k+1) neighbourhood (k=0 => plain per-bin MLP)
            width = 2 * k + 1
            dims = [self.in_ch * width] + [self.hidden] * self.layers
            mods = []
            for i in range(len(dims) - 1):
                mods += [nn.Linear(dims[i], dims[i + 1]), nn.GELU()]
                if self.dropout > 0:
                    mods.append(nn.Dropout(self.dropout))
            self.body = nn.Sequential(*mods)
            feat = self.hidden
        elif model_type == "conv":
            self.body = None      # built in _conv_setup() (kernel depends on layers)
            feat = self.hidden
        else:  # bilstm: context = halo bins on each side consumed as warm-up/cooldown
            self.body = nn.LSTM(self.in_ch, self.hidden, num_layers=self.layers,
                                batch_first=True, bidirectional=True,
                                dropout=(self.dropout if self.layers > 1 else 0.0))
            feat = 2 * self.hidden

        self.head = nn.Linear(feat, self.n_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._conv_setup()
        if self.model_type == "mlp":
            self.zero_pad = nn.ConstantPad1d((self.context, self.context), 0.0)

    def _conv_setup(self):
        """For ``conv``: ``context`` is the total halo (receptive field per side); each of the
        ``layers`` conv layers uses radius ``context // layers`` (kernel 2r+1) so that the
        centre outputs depend only on the provided halo (segment == full-chromosome outputs)."""
        if self.model_type != "conv":
            return
        k = self.context
        r = 0 if k <= 0 else max(1, k // self.layers)
        self.radius = int(r)
        self.kernel = int(2 * r + 1)
        self.context = int(self.layers * r)          # actual halo consumed
        mods = []
        c_in = self.in_ch
        for i in range(self.layers):
            mods += [nn.Conv1d(c_in, self.hidden, self.kernel, padding=self.radius), nn.GELU()]
            if self.dropout > 0:
                mods.append(nn.Dropout(self.dropout))
            c_in = self.hidden
        self.body = nn.Sequential(*mods)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        """inp: [B, T + 2*context, in_ch] -> delta [B, T, 16]."""
        k = self.context
        T = inp.shape[1] - 2 * k
        if T <= 0:
            raise ValueError(f"input length {inp.shape[1]} too short for context {k}")
        if self.model_type == "mlp":
            width = 2 * k + 1
            # sliding windows over time: [B, C, N] -> [B, C, N, width] -> [B, N, C*width]
            x = self.zero_pad(inp.transpose(1, 2))
            w = x.unfold(2, width, 1)                                 # [B, C, N, width]
            Bz, Cz, Nz, _ = w.shape
            flat = w.permute(0, 2, 1, 3).reshape(Bz, Nz, Cz * width)
            h = self.body(flat)                                       # [B, N, hidden]
            out = self.head(h)                                        # [B, N, 16]
            return out[:, k:k + T, :]
        if self.model_type == "conv":
            h = self.body(inp.transpose(1, 2))                        # [B, hidden, N]
            out = self.head(h.transpose(1, 2))                        # [B, N, 16]
            return out[:, k:k + T, :]
        out, _ = self.body(inp)                                       # [B, N, 2*hidden]
        out = self.head(out)                                          # [B, N, 16]
        return out[:, k:k + T, :]

    # ------------------------------------------------------------------
    def config(self) -> Dict[str, Any]:
        out = {"model_type": self.model_type, "context": self.context, "hidden": self.hidden,
               "layers": self.layers, "dropout": self.dropout, "in_ch": self.in_ch,
               "n_classes": self.n_classes}
        if self.model_type == "conv":
            out["radius"] = self.radius
            out["kernel"] = self.kernel
        return out

    def num_params(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"params_total": int(total), "params_trainable": int(trainable)}


def build_stack_model(in_ch: int, **kw) -> StackResidual:
    return StackResidual(in_ch=int(in_ch), **kw)


def corrected_logp(t_logp: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """final log-probs = log_softmax(teacher log-probs + delta)."""
    return F.log_softmax(t_logp + delta, dim=-1)


def kl_rows(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-row KL(q || p) = sum_c y * (log y - logp) (F.kl_div 'none' summed over classes).

    Mean over rows equals F.kl_div(logp.reshape(-1,16), y.reshape(-1,16), 'batchmean')
    because every target row sums to 1.
    """
    return F.kl_div(logp, y, reduction="none").sum(dim=-1)
