"""Option 10A — honest GenomicBERT windowed model (port of ``repo/GenomicBert/bert_genomic.py``).

Faithful port of the untrained prototype ``GenomicBERT`` (``repo/GenomicBert/bert_genomic.py``):

    x [B, L, C] -> Linear(C -> d_model) + learned positional embedding (zero-initialised,
                   as in the prototype)
                -> nn.TransformerEncoder(num_layers, n_heads, d_ff, dropout, gelu,
                                         batch_first=True, norm_first=configurable)
                -> last-token hidden state h_last [B, d_model]
                -> head: Linear(d_model [+1] -> head_hidden 128) -> GELU -> Linear(128 -> 16)
                -> LogSoftmax -> log-probs [B, 16]   (the prototype returns [B, 1, 16])

The prototype concatenates the *raw* ``2-stage`` value of the last window step to the
last-token representation before the head (``rt2_idx=8``).  With the windowed protocol the
input window is z-scored with the train-chromosome scaler, so ``rt2`` is the z-scored
``2-stage`` value of the last step (the same tensor the prototype saw after ``scale=True``).
``rt2_concat=False`` drops that concatenation (ablation on val chr6 only).

Teacher-history conditioning (``mode='teacher_history'``) reuses the shared
``multiarch_hic.cond.TeacherHistoryConditioner`` (identical to the iTransformer / PatchTST /
Option 6 conditioning): the query is the last-token representation ``h_last``, the history is
the frozen 9-feature Soffritto teacher's last ``label_len=16`` probability steps of the
window + one zero pad step ``[B, 17, 16]`` (precomputed offline, identical to
``multiarch_hic.teacher.teacher_prob_history``), and its small-init projection is added as a
residual correction to the 16 logits before ``log_softmax``.  In ``plain`` mode the
conditioner does not exist and the teacher history is ignored entirely (never an input).

No ground-truth target (``batch_y`` / target history) is an argument of ``forward``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transofritto.multiarch_hic.cond import TeacherHistoryConditioner

COND_DEFAULTS_OPT10: Dict[str, Any] = dict(d_cond=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.0)


@dataclass
class GenomicBERTConfigs:
    seq_len: int = 32
    enc_in: int = 10
    c_out: int = 16
    d_model: int = 256
    n_heads: int = 4
    num_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    head_hidden: int = 128
    rt2_idx: int = 8
    rt2_concat: bool = True
    norm_first: bool = False
    max_len: int = 512

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GenomicBERT(nn.Module):
    """Port of ``repo/GenomicBert/bert_genomic.py::GenomicBERT`` (module names unchanged:
    ``feat_proj``, ``pos_embed``, ``encoder``, ``head``)."""

    def __init__(self, cfg: GenomicBERTConfigs):
        super().__init__()
        if int(cfg.d_model) % int(cfg.n_heads) != 0:
            raise ValueError(f"d_model {cfg.d_model} not divisible by n_heads {cfg.n_heads}")
        self.cfg = cfg
        self.enc_in = int(cfg.enc_in)
        self.c_out = int(cfg.c_out)
        self.d_model = int(cfg.d_model)
        self.rt2_idx = int(cfg.rt2_idx)
        self.rt2_concat = bool(cfg.rt2_concat)

        self.feat_proj = nn.Linear(self.enc_in, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, int(cfg.max_len), self.d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(cfg.n_heads),
            dim_feedforward=int(cfg.d_ff),
            dropout=float(cfg.dropout),
            batch_first=True,
            activation="gelu",
            norm_first=bool(cfg.norm_first),
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(cfg.num_layers),
                                             enable_nested_tensor=False)

        hidden_head = int(cfg.head_hidden)
        self.head = nn.Sequential(
            nn.Linear(self.d_model + (1 if self.rt2_concat else 0), hidden_head),
            nn.GELU(),
            nn.Linear(hidden_head, self.c_out),
        )

    def forward_logits(self, x: torch.Tensor):
        """x [B, L, C] -> (base logits [B, 16], last-token hidden state [B, d_model])."""
        B, L, C = x.shape
        if C != self.enc_in:
            raise ValueError(f"Expected enc_in={self.enc_in}, got {C}")
        if L > int(self.cfg.max_len):
            raise ValueError(f"window length {L} exceeds max_len {self.cfg.max_len}")
        rt2 = x[:, -1, self.rt2_idx:self.rt2_idx + 1]           # [B, 1]  (z-scored 2-stage, last step)
        h = self.feat_proj(x)                                  # [B, L, D]
        h = h + self.pos_embed[:, :L, :]                       # [B, L, D]
        h_enc = self.encoder(h)                                # [B, L, D]
        h_last = h_enc[:, -1, :]                               # [B, D]
        h_cat = torch.cat([h_last, rt2], dim=-1) if self.rt2_concat else h_last
        return self.head(h_cat), h_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Prototype signature: [B, L, C] -> log-probs [B, 1, 16]."""
        logits, _ = self.forward_logits(x)
        return F.log_softmax(logits, dim=-1).unsqueeze(1)


class GenomicBERTWindow(nn.Module):
    """Windowed wrapper with the Option 6 trainer interface: ``forward(bx, bc, bm, bxt)``.

    bx  : [B, seq_len, C]  fine window (train-z-scored features)             -> used
    bc  : coarse tokens of MSWindowDataset (always empty for Option 10)     -> ignored
    bm  : coarse mask                                                       -> ignored
    bxt : [B, label_len+pred_len, 16] teacher probability history           -> used iff teacher_history
    Returns log-probs [B, 16].  Ground-truth targets are never an argument.
    """

    def __init__(self, n_features: int = 10, mode: str = "plain",
                 arch_hparams: Optional[Dict[str, Any]] = None,
                 cond_hparams: Optional[Dict[str, Any]] = None,
                 seq_len: int = 32, label_len: int = 16, pred_len: int = 1):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.mode = mode
        self.n_features = int(n_features)
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        hp = {k: v for k, v in (arch_hparams or {}).items() if v is not None}
        for k in ("enc_in", "c_out", "seq_len", "max_len"):
            if k in hp:
                raise ValueError(f"arch_hparams may not override {k!r}")
        self.cfg = GenomicBERTConfigs(seq_len=self.seq_len, enc_in=self.n_features, c_out=16,
                                      max_len=max(512, self.seq_len), **hp)
        self.net = GenomicBERT(self.cfg)

        self.cond: Optional[TeacherHistoryConditioner] = None
        if mode == "teacher_history":
            ck = dict(COND_DEFAULTS_OPT10)
            ck.update(cond_hparams or {})
            ck.setdefault("c_out", 16)
            ck.setdefault("d_query", self.cfg.d_model)
            ck.setdefault("max_len", self.label_len + self.pred_len)
            self.cond = TeacherHistoryConditioner(**ck)
        self.arch_config = self.cfg

    def forward(self, bx: torch.Tensor, bc: Optional[torch.Tensor] = None,
                bm: Optional[torch.Tensor] = None,
                bxt: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits, h_last = self.net.forward_logits(bx)
        if self.cond is not None:
            if bxt is None:
                raise ValueError("teacher_history mode requires the teacher history tensor bxt")
            logits = logits + self.cond(h_last, bxt)            # [B, 16]
        return F.log_softmax(logits, dim=-1)

    def forward_batch(self, batch) -> torch.Tensor:
        """5-tuple MSWindowDataset batch: (fine, coarse, coarse_mask, teacher_hist, target).
        The target (last element) is deliberately dropped."""
        bx, _bc, _bm, bxt, _y = batch
        return self.forward(bx, None, None, bxt)


def build_bert_window_model(n_features: int = 10, mode: str = "plain",
                            arch_hparams: Optional[Dict[str, Any]] = None,
                            cond_hparams: Optional[Dict[str, Any]] = None,
                            seq_len: int = 32, label_len: int = 16,
                            pred_len: int = 1) -> GenomicBERTWindow:
    return GenomicBERTWindow(n_features=n_features, mode=mode, arch_hparams=arch_hparams,
                             cond_hparams=cond_hparams, seq_len=seq_len, label_len=label_len,
                             pred_len=pred_len)


def count_params(model: nn.Module) -> Dict[str, int]:
    return {"params_total": int(sum(p.numel() for p in model.parameters())),
            "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
