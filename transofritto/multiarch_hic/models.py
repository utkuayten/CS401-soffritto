"""Model registry: Soffritto BiLSTM (full-chromosome) + the 3 windowed architectures
(Autoformer, iTransformer, PatchTST) with plain / teacher-history modes.

Every windowed model is wrapped in :class:`WindowedMultiArch`, whose ``forward`` takes
``(batch_x, batch_x_mark, batch_x_teacher, batch_x_mark_dec)`` and returns log-probs
``[B, pred_len, 16]``.  ``batch_y`` (the 16-fraction target history) is **not** an argument
anywhere — ground-truth target history cannot leak into any decoder or head in either mode.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .config import ARCH_DEFAULTS, COND_DEFAULTS
from .cores.autoformer import AutoformerConfigs, AutoformerHIC
from .cores.itransformer import ITConfigs, iTransformerHIC
from .cores.patchtst import PatchTSTConfigs, PatchTSTHIC
from .teacher import teacher_prob_history


# ---------------------------------------------------------------------------
# Soffritto (full-chromosome bidirectional LSTM)
# ---------------------------------------------------------------------------
class SoffrittoBiLSTM(nn.Module):
    """Faithful Soffritto: ``nn.LSTM(input_dim, hidden, num_layers, batch_first=True,
    bidirectional=True) -> Linear(2*hidden, 16) -> LogSoftmax``.

    Module/parameter names (``lstm.*``, ``fc.*``) match
    ``hic_hybrid.model.SoffrittoTeacher`` exactly, so frozen teacher checkpoints load
    strictly into this class and retrained weights are drop-in compatible.
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64, num_layers: int = 4,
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

    def init_hidden(self, batch_size: int, device=None, dtype=torch.float32):
        d = 2 * self.num_layers
        return (torch.zeros(d, batch_size, self.hidden_dim, device=device, dtype=dtype),
                torch.zeros(d, batch_size, self.hidden_dim, device=device, dtype=dtype))

    def forward_with_state(self, x: torch.Tensor, hx: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        """x: [B, T, input_dim] (batch_first=True). Returns (log_probs [B, T, 16], hx)."""
        out, hx = self.lstm(x, hx)
        out = self.fc(out)
        return self.log_softmax(out), hx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, input_dim] -> log-probs [B, T, 16] (zero initial hidden = fresh sequence)."""
        return self.forward_with_state(x, None)[0]


# ---------------------------------------------------------------------------
# Windowed wrapper
# ---------------------------------------------------------------------------
class WindowedMultiArch(nn.Module):
    """Common interface for Autoformer / iTransformer / PatchTST high-C variants."""

    def __init__(self, arch: str, n_features: int, mode: str,
                 teacher: Optional[nn.Module] = None,
                 seq_len: int = 32, label_len: int = 16, pred_len: int = 1,
                 arch_hparams: Optional[Dict[str, Any]] = None,
                 cond_hparams: Optional[Dict[str, Any]] = None):
        super().__init__()
        if arch not in ("autoformer", "itransformer", "patchtst"):
            raise ValueError(f"WindowedMultiArch: unknown arch {arch!r}")
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        if mode == "teacher_history" and teacher is None:
            raise ValueError("teacher_history mode requires a frozen teacher")
        self.arch = arch
        self.n_features = int(n_features)
        self.mode = mode
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.dec_in = 16
        self.c_out = 16

        self.teacher = teacher
        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

        hp = dict(arch_hparams or {})
        ck = dict(COND_DEFAULTS)
        ck.update(cond_hparams or {})
        if arch == "autoformer":
            cfg = AutoformerConfigs(seq_len=self.seq_len, label_len=self.label_len,
                                    pred_len=self.pred_len, enc_in=self.n_features,
                                    dec_in=self.dec_in, c_out=self.c_out, **hp)
            self.net = AutoformerHIC(cfg, mode=mode, cond_kwargs=ck)
        elif arch == "itransformer":
            cfg = ITConfigs(seq_len=self.seq_len, pred_len=self.pred_len,
                            enc_in=self.n_features, dec_in=self.dec_in, c_out=self.c_out, **hp)
            self.net = iTransformerHIC(cfg, mode=mode, cond_kwargs=ck)
        else:  # patchtst
            cfg = PatchTSTConfigs(seq_len=self.seq_len, label_len=self.label_len,
                                  pred_len=self.pred_len, enc_in=self.n_features,
                                  dec_in=self.dec_in, c_out=self.c_out, **hp)
            self.net = PatchTSTHIC(cfg, mode=mode, cond_kwargs=ck)
        self.arch_config = cfg

    # keep the frozen teacher in eval() even after model.train()
    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    @torch.no_grad()
    def teacher_prob_history(self, batch_x_teacher: torch.Tensor) -> torch.Tensor:
        return teacher_prob_history(self.teacher, batch_x_teacher, self.label_len,
                                    self.pred_len, self.dec_in)

    def forward(self, batch_x: torch.Tensor, batch_x_mark: torch.Tensor,
                batch_x_teacher: Optional[torch.Tensor] = None,
                batch_x_mark_dec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return predicted log-probs [B, pred_len, 16].

        ``batch_y`` (target history) is NOT accepted.  ``batch_x_mark_dec`` is the
        input-feature stamp (chrom_norm, date_norm) for the decoder rows
        (``seq_y_mark``, last label_len+pred_len rows of the window) — metadata only.
        """
        teacher_hist = None
        if self.mode == "teacher_history":
            if batch_x_teacher is None:
                raise ValueError("teacher_history mode requires batch_x_teacher")
            teacher_hist = self.teacher_prob_history(batch_x_teacher)
        B = batch_x.shape[0]
        if batch_x_mark_dec is None:
            batch_x_mark_dec = batch_x_mark[:, -(self.label_len + self.pred_len):, :]
        if teacher_hist is not None:
            x_dec = teacher_hist
        else:
            # placeholder decoder input (never ground-truth targets); ignored by iTransformer
            # and PatchTST, unused by Autoformer (it builds its own initialisation)
            x_dec = torch.zeros(B, self.label_len + self.pred_len, self.dec_in,
                                device=batch_x.device, dtype=batch_x.dtype)
        out = self.net(batch_x, batch_x_mark, x_dec, batch_x_mark_dec, teacher_hist=teacher_hist)
        if isinstance(out, tuple):
            out = out[0]
        return out

    def forward_batch(self, batch) -> torch.Tensor:
        """5-tuple batch ``(seq_x, seq_y, seq_x_mark, seq_y_mark, seq_x_teacher)``.

        ``seq_y`` (the target/GT history tensor) is deliberately dropped and never used.
        """
        bx, _by, bxm, bym, bxt = batch
        return self.forward(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=bym)


def build_window_model(arch: str, n_features: int, mode: str,
                       teacher: Optional[nn.Module] = None,
                       seq_len: int = 32, label_len: int = 16, pred_len: int = 1,
                       arch_hparams: Optional[Dict[str, Any]] = None,
                       cond_hparams: Optional[Dict[str, Any]] = None) -> WindowedMultiArch:
    return WindowedMultiArch(arch=arch, n_features=n_features, mode=mode, teacher=teacher,
                             seq_len=seq_len, label_len=label_len, pred_len=pred_len,
                             arch_hparams=arch_hparams, cond_hparams=cond_hparams)


def build_soffritto(n_features: int, hidden_dim: int = 64, num_layers: int = 4,
                    num_classes: int = 16) -> SoffrittoBiLSTM:
    return SoffrittoBiLSTM(input_dim=int(n_features), hidden_dim=int(hidden_dim),
                           num_layers=int(num_layers), num_classes=int(num_classes))


@torch.no_grad()
def materialize_window_model(model: WindowedMultiArch, dataset, device: torch.device,
                             n_items: int = 2) -> None:
    """Move model to device and run one dry eval forward on real items to materialise
    ``nn.LazyLinear`` (iTransformer head) BEFORE the optimizer is constructed.

    nn.LazyLinear creates its weight on first forward; if that happened after
    ``AdamW(model.parameters())`` the head would be missing from the optimizer.  Uses real
    dataset items (eval mode, no grad) so BatchNorm running stats are not updated.
    """
    from torch.utils.data import default_collate
    items = [dataset[i] for i in range(min(int(n_items), len(dataset)))]
    batch = default_collate(items)
    was_training = model.training
    model.eval()
    model.to(device)
    bx, _by, bxm, _bym, bxt = [t.float().to(device) for t in batch]
    _ = model(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=_bym)
    if was_training:
        model.train()


def count_params(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": int(total), "params_trainable": int(trainable)}
