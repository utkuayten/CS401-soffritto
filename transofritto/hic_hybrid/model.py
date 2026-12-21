"""Models: frozen Soffritto BiLSTM teacher + Informer hybrid (enc_in=10, dec_in=16, c_out=16).

Decoder input modes (``decoding_mode``):
  * ``lstm-teacher``  : dec_inp = [teacher_probs[:, -label_len:, :] (16 dims)] + [zeros(pred_len)]
                        teacher = frozen Soffritto BiLSTM over the 9-dim teacher window.
  * ``teacher-forced``: dec_inp = [batch_y[:, :label_len, :]] + [pad(pred_len)]
  * ``cost-aware-1``  : dec_inp = [proj(batch_x[:, -label_len:, :] (enc_in dims))] + [pad]
  * ``cost-aware-2``  : dec_inp = [proj(batch_x[:, -label_len:, rt2_idx:rt2_idx+1])] + [pad]
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .informer_core import Informer

DECODING_MODES = ("lstm-teacher", "teacher-forced", "cost-aware-1", "cost-aware-2")


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------
class SoffrittoTeacher(nn.Module):
    """Soffritto BiLSTM: input (B,S,9) -> log-probs (B,S,16) via LogSoftmax.

    Matches ``soffritto/train_intra_cell_line.py::Soffritto`` (bidirectional LSTM with
    batch_first=True + Linear(2*hidden, 16) + LogSoftmax; key names ``lstm.*``, ``fc.*``).
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64, num_layers: int = 2,
                 num_classes: int = 16):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_classes = int(num_classes)
        self.lstm = nn.LSTM(input_size=self.input_dim, hidden_size=self.hidden_dim,
                            num_layers=self.num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(self.hidden_dim * 2, self.num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.fc(out)
        return self.log_softmax(out)


def _extract_state_dict(ckpt) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unrecognised teacher checkpoint object: {type(ckpt)}")
    state = {}
    for k, v in ckpt.items():
        nk = k[7:] if k.startswith("module.") else k
        state[nk] = v
    return state


def load_teacher(ckpt_path: str,
                 hidden_dim: Optional[int] = None,
                 num_layers: Optional[int] = None,
                 hparams_json: Optional[str] = None,
                 device: Optional[torch.device] = None,
                 input_dim: int = 9,
                 num_classes: int = 16) -> Tuple[SoffrittoTeacher, Dict[str, object]]:
    """Load a frozen Soffritto teacher checkpoint.

    Hidden size / num layers resolution order: explicit args > ``hparams_json`` >
    ``<ckpt>_hyperparameters.json`` next to the checkpoint (Soffritto convention:
    ``<name>.pth`` + ``<name>_hyperparameters.json`` with keys ``hidden_size`` /
    ``num_layers``) > infer from state_dict shapes.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    hp_path = hparams_json
    if hp_path is None:
        base, _ = os.path.splitext(ckpt_path)
        cand = base + "_hyperparameters.json"
        if os.path.isfile(cand):
            hp_path = cand
    hp: Dict[str, object] = {}
    if hp_path and os.path.isfile(hp_path):
        with open(hp_path, "r") as f:
            hp = json.load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = _extract_state_dict(ckpt)

    # infer from shapes as a fallback / cross-check
    w_ih0 = state.get("lstm.weight_ih_l0")
    w_hh0 = state.get("lstm.weight_hh_l0")
    fc_w = state.get("fc.weight")
    inferred_hidden = int(w_hh0.shape[1]) if w_hh0 is not None else None
    inferred_layers = sum(1 for k in state
                          if k.startswith("lstm.weight_hh_l") and not k.endswith("_reverse")) if state else None
    inferred_in = int(w_ih0.shape[1]) if w_ih0 is not None else None
    inferred_out = int(fc_w.shape[0]) if fc_w is not None else None

    if hidden_dim is None:
        hidden_dim = hp.get("hidden_size", hp.get("num_hiddens", inferred_hidden))
        if hidden_dim is None:
            raise ValueError(f"Cannot determine teacher hidden size from {ckpt_path}")
    if num_layers is None:
        num_layers = hp.get("num_layers", inferred_layers)
        if num_layers is None:
            raise ValueError(f"Cannot determine teacher num layers from {ckpt_path}")
    hidden_dim, num_layers = int(hidden_dim), int(num_layers)

    if inferred_hidden is not None and inferred_hidden != hidden_dim:
        raise ValueError(f"Teacher hidden mismatch for {ckpt_path}: ckpt has {inferred_hidden}, "
                         f"requested {hidden_dim}")
    if inferred_layers is not None and inferred_layers != num_layers:
        raise ValueError(f"Teacher num_layers mismatch for {ckpt_path}: ckpt has {inferred_layers}, "
                         f"requested {num_layers}")
    if inferred_in is not None and inferred_in != input_dim:
        raise ValueError(f"Teacher input_dim mismatch: ckpt {inferred_in} vs {input_dim}")
    if inferred_out is not None and inferred_out != num_classes:
        raise ValueError(f"Teacher output dim mismatch: ckpt {inferred_out} vs {num_classes}")

    teacher = SoffrittoTeacher(input_dim=input_dim, hidden_dim=hidden_dim,
                               num_layers=num_layers, num_classes=num_classes)
    teacher.load_state_dict(state, strict=True)  # strict: catch key/shape mismatch loudly
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if device is not None:
        teacher.to(device)

    info = {
        "ckpt_path": os.path.abspath(ckpt_path),
        "hparams_json": os.path.abspath(hp_path) if hp_path and os.path.isfile(hp_path) else None,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "n_params": int(sum(p.numel() for p in teacher.parameters())),
        "hp_json_values": hp,
        "inferred_from_state_dict": {"hidden": inferred_hidden, "layers": inferred_layers,
                                      "input_dim": inferred_in, "num_classes": inferred_out},
    }
    return teacher, info


# ---------------------------------------------------------------------------
# Hybrid model
# ---------------------------------------------------------------------------
class HiCHybrid(nn.Module):
    """Informer (enc_in, dec_in=16, c_out=16) with selectable decoder-history modes."""

    def __init__(self,
                 enc_in: int = 10,
                 dec_in: int = 16,
                 c_out: int = 16,
                 seq_len: int = 32,
                 label_len: int = 16,
                 pred_len: int = 1,
                 factor: int = 5,
                 d_model: int = 128,
                 n_heads: int = 4,
                 e_layers: int = 2,
                 d_layers: int = 2,
                 d_ff: int = 1024,
                 dropout: float = 0.1,
                 attn: str = "prob",
                 embed: str = "timeF",
                 freq: str = "w",
                 activation: str = "gelu",
                 output_attention: bool = False,
                 distil: bool = False,
                 mix: bool = False,
                 decoding_mode: str = "lstm-teacher",
                 teacher: Optional[SoffrittoTeacher] = None,
                 padding_mode: int = 0):
        super().__init__()
        if decoding_mode not in DECODING_MODES:
            raise ValueError(f"decoding_mode must be one of {DECODING_MODES}, got {decoding_mode!r}")
        self.enc_in = int(enc_in)
        self.dec_in = int(dec_in)
        self.c_out = int(c_out)
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.decoding_mode = decoding_mode
        self.padding_mode = int(padding_mode)
        self.rt2_idx: Optional[int] = None  # set by Exp from dataset

        self.informer = Informer(
            enc_in=enc_in, dec_in=dec_in, c_out=c_out,
            seq_len=seq_len, label_len=label_len, out_len=pred_len,
            factor=factor, d_model=d_model, n_heads=n_heads,
            e_layers=e_layers, d_layers=d_layers, d_ff=d_ff,
            dropout=dropout, attn=attn, embed=embed, freq=freq,
            activation=activation, output_attention=output_attention,
            distil=distil, mix=mix,
        )

        self.teacher: Optional[SoffrittoTeacher] = None
        if decoding_mode == "lstm-teacher":
            if teacher is None:
                raise ValueError("decoding_mode='lstm-teacher' requires a loaded teacher")
            self.teacher = teacher
            for p in self.teacher.parameters():
                p.requires_grad_(False)

        # Optional trainable projections used only by the cost-aware modes.
        if decoding_mode == "cost-aware-1" and enc_in != dec_in:
            self.dec_proj = nn.Linear(enc_in, dec_in)
        if decoding_mode == "cost-aware-2":
            self.dec_proj_rt2 = nn.Linear(1, dec_in)

    # keep the teacher frozen & in eval mode even after model.train()
    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def teacher_log_probs(self, batch_x_teacher: torch.Tensor) -> torch.Tensor:
        """[B, seq_len, 9] -> [B, seq_len, 16] log-probs (no grad)."""
        if self.teacher is None:
            raise RuntimeError("No teacher attached")
        with torch.no_grad():
            return self.teacher(batch_x_teacher)

    def build_decoder_input(self,
                            batch_x: torch.Tensor,
                            batch_y: torch.Tensor,
                            batch_x_teacher: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = batch_x.size(0)
        label_len, pred_len = self.label_len, self.pred_len
        mode = self.decoding_mode

        if mode == "lstm-teacher":
            if batch_x_teacher is None:
                raise ValueError("decoding_mode='lstm-teacher' requires batch_x_teacher (seq_x_teacher)")
            teacher_logp = self.teacher_log_probs(batch_x_teacher.float())
            teacher_probs = torch.exp(teacher_logp)               # [B, S, 16]
            dec_hist = teacher_probs[:, -label_len:, :]           # [B, label_len, 16]
            pad = torch.zeros(B, pred_len, self.dec_in, device=batch_x.device, dtype=batch_x.dtype)
            return torch.cat([dec_hist.to(batch_x.dtype), pad], dim=1)

        if mode == "teacher-forced":
            dec_hist = batch_y[:, :label_len, :self.dec_in]
            if self.padding_mode == 1:
                pad = torch.ones(B, pred_len, self.dec_in, device=batch_x.device, dtype=batch_x.dtype)
            else:
                pad = torch.zeros(B, pred_len, self.dec_in, device=batch_x.device, dtype=batch_x.dtype)
            return torch.cat([dec_hist.to(batch_x.dtype), pad], dim=1)

        if mode == "cost-aware-1":
            x_hist = batch_x[:, -label_len:, :]
            dec_hist = x_hist if self.enc_in == self.dec_in else self.dec_proj(x_hist)
            pad = torch.zeros(B, pred_len, self.dec_in, device=batch_x.device, dtype=batch_x.dtype)
            return torch.cat([dec_hist, pad], dim=1)

        if mode == "cost-aware-2":
            if self.rt2_idx is None:
                raise RuntimeError("cost-aware-2 needs self.rt2_idx (set from dataset.rt2_idx)")
            x_rt2 = batch_x[:, -label_len:, self.rt2_idx:self.rt2_idx + 1]
            dec_hist = self.dec_proj_rt2(x_rt2)
            pad = torch.zeros(B, pred_len, self.dec_in, device=batch_x.device, dtype=batch_x.dtype)
            return torch.cat([dec_hist, pad], dim=1)

        raise ValueError(f"Unknown decoding_mode {mode!r}")

    def forward(self, batch_x, batch_x_mark, batch_y, batch_y_mark,
                batch_x_teacher: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return predicted log-probs [B, pred_len, c_out]."""
        dec_inp = self.build_decoder_input(batch_x, batch_y, batch_x_teacher)
        out = self.informer(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if isinstance(out, tuple):
            out = out[0]
        return out

    def num_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}
