"""Option 10B — masked-patch self-supervised pretraining + supervised fine-tuning.

Adaptation of the PatchTST self-supervised idea (``repo/PatchTST/PatchTST_self_supervised``:
mask a random subset of patches, reconstruct the masked patches) to the genomic feature
windows used by every windowed model of this project:

    x [B, seq_len, C]  (C = 9 base features or 10 = 9 + Hi-C, train-chrom z-scored)
      -> patches      : unfold along time, patch_len P, stride S -> N patches, each P*C values
      -> token embed  : Linear(P*C -> d_model) + learned positional embedding [N, d_model]
      -> masking      : a random subset (mask_ratio * N) of patch tokens is replaced by a
                        learned mask-token embedding (position embedding kept)
      -> encoder      : nn.TransformerEncoder(n_layers, n_heads, d_ff, dropout, gelu)

Pretraining objective (``PatchMaskPretrainer``): every token is decoded back to its P*C patch
values by ``Linear(d_model -> P*C)``; loss = MSE between reconstructed and true values of the
MASKED patches only (masked-patch reconstruction).  Training windows come from the TRAIN
chromosomes only (chr1-22 except 6, 9) - no val/test chromosome is loaded during pretraining
and no target column is used.

Fine-tuning (``PatchMaskFinetune``): same patch embedding + encoder (initialised from the
pretrained checkpoint, or from scratch for the control), then the PatchTST-style flatten head
``Linear(d_model*N -> head_hidden) -> GELU -> Linear(head_hidden -> 16)`` and, in
``teacher_history`` mode, the shared ``multiarch_hic.cond.TeacherHistoryConditioner`` on the
flattened representation (query = flattened encoder output, history = frozen teacher's last
16 prob steps + zero pad).  Output = log-softmax over the 16 target bins.  The ground-truth
target is never an input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transofritto.multiarch_hic.cond import TeacherHistoryConditioner

COND_DEFAULTS_OPT10B: Dict[str, Any] = dict(d_cond=64, n_heads=4, n_layers=1, d_ff=128, dropout=0.0)


def n_patches_of(seq_len: int, patch_len: int, stride: int) -> int:
    if patch_len > seq_len:
        raise ValueError(f"patch_len {patch_len} > seq_len {seq_len}")
    return (int(seq_len) - int(patch_len)) // int(stride) + 1


@dataclass
class PatchMaskConfigs:
    seq_len: int = 32
    enc_in: int = 10
    c_out: int = 16
    patch_len: int = 8
    stride: int = 2
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    head_hidden: int = 128
    norm_first: bool = True
    mask_ratio: float = 0.4

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def n_patches(self) -> int:
        return n_patches_of(self.seq_len, self.patch_len, self.stride)


class PatchEmbed(nn.Module):
    """[B, L, C] -> patch tokens [B, N, d_model] (+ learned pos emb, learned mask token)."""

    def __init__(self, cfg: PatchMaskConfigs):
        super().__init__()
        self.patch_len = int(cfg.patch_len)
        self.stride = int(cfg.stride)
        self.enc_in = int(cfg.enc_in)
        self.d_model = int(cfg.d_model)
        self.n_patches = cfg.n_patches
        if self.n_patches < 1:
            raise ValueError("no patches for this seq_len / patch_len / stride")
        self.in_proj = nn.Linear(self.patch_len * self.enc_in, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, self.d_model))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, L, C] -> [B, N, P*C] (time-ordered, channel-minor flatten inside a patch)."""
        B, L, C = x.shape
        if C != self.enc_in:
            raise ValueError(f"Expected enc_in={self.enc_in}, got {C}")
        p = x.unfold(1, self.patch_len, self.stride)          # [B, N, C, P]
        p = p.permute(0, 1, 3, 2).reshape(B, p.size(1), self.patch_len * C)
        return p

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok = self.in_proj(self.patches(x))                   # [B, N, D]
        if mask is not None:
            mt = self.mask_token.expand_as(tok)
            tok = torch.where(mask.unsqueeze(-1), mt, tok)
        return tok + self.pos_embed[:, : tok.size(1), :]


def make_encoder(cfg: PatchMaskConfigs) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=int(cfg.d_model), nhead=int(cfg.n_heads), dim_feedforward=int(cfg.d_ff),
        dropout=float(cfg.dropout), activation="gelu", batch_first=True,
        norm_first=bool(cfg.norm_first))
    return nn.TransformerEncoder(layer, num_layers=int(cfg.n_layers), enable_nested_tensor=False)


class PatchMaskPretrainer(nn.Module):
    """Masked-patch reconstruction model (pretraining stage)."""

    def __init__(self, cfg: PatchMaskConfigs):
        super().__init__()
        if int(cfg.d_model) % int(cfg.n_heads) != 0:
            raise ValueError(f"d_model {cfg.d_model} not divisible by n_heads {cfg.n_heads}")
        self.cfg = cfg
        self.embed = PatchEmbed(cfg)
        self.encoder = make_encoder(cfg)
        self.recon_head = nn.Linear(int(cfg.d_model), int(cfg.patch_len) * int(cfg.enc_in))

    @staticmethod
    def random_mask(B: int, N: int, ratio: float, generator: Optional[torch.Generator] = None,
                    device=None) -> torch.Tensor:
        """Bool mask [B, N]: exactly max(1, round(ratio*N)) randomly chosen patches per window."""
        k = int(max(1, min(N, round(float(ratio) * N))))
        scores = torch.rand(B, N, generator=generator, device=device)
        idx = scores.topk(k, dim=1).indices
        mask = torch.zeros(B, N, dtype=torch.bool, device=scores.device)
        mask.scatter_(1, idx, True)
        return mask

    def reconstruct(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok = self.embed(x, mask)
        h = self.encoder(tok)
        return self.recon_head(h)                              # [B, N, P*C]

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """Returns (reconstruction [B,N,P*C], target patches [B,N,P*C], mask [B,N])."""
        target = self.embed.patches(x)
        rec = self.reconstruct(x, mask)
        return rec, target, mask

    def masked_mse(self, x: torch.Tensor, ratio: float, generator: Optional[torch.Generator] = None):
        B, L, _C = x.shape
        N = self.embed.n_patches
        mask = self.random_mask(B, N, ratio, generator=generator, device=x.device)
        rec, target, mask = self.forward(x, mask)
        err = (rec - target) ** 2
        m = mask.unsqueeze(-1).expand_as(err)
        loss = err[m].mean()
        return loss, mask


class PatchMaskFinetune(nn.Module):
    """Patch encoder + flatten head (+ teacher-history conditioner) -> log-probs [B, 16]."""

    def __init__(self, cfg: PatchMaskConfigs, mode: str = "teacher_history",
                 cond_hparams: Optional[Dict[str, Any]] = None, label_len: int = 16, pred_len: int = 1):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.embed = PatchEmbed(cfg)
        self.encoder = make_encoder(cfg)
        self.flat_dim = int(cfg.d_model) * cfg.n_patches
        self.head = nn.Sequential(
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(self.flat_dim, int(cfg.head_hidden)),
            nn.GELU(),
            nn.Linear(int(cfg.head_hidden), int(cfg.c_out)),
        )
        self.cond: Optional[TeacherHistoryConditioner] = None
        if mode == "teacher_history":
            ck = dict(COND_DEFAULTS_OPT10B)
            ck.update(cond_hparams or {})
            ck.setdefault("c_out", int(cfg.c_out))
            ck.setdefault("d_query", self.flat_dim)
            ck.setdefault("max_len", int(label_len) + int(pred_len))
            self.cond = TeacherHistoryConditioner(**ck)

    def forward(self, bx: torch.Tensor, bc: Optional[torch.Tensor] = None,
                bm: Optional[torch.Tensor] = None, bxt: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok = self.embed(bx)                                   # [B, N, D]
        h = self.encoder(tok)                                  # [B, N, D]
        flat = h.reshape(h.size(0), -1)                        # [B, D*N]
        logits = self.head(flat)                               # [B, 16]
        if self.cond is not None:
            if bxt is None:
                raise ValueError("teacher_history mode requires the teacher history tensor bxt")
            logits = logits + self.cond(flat, bxt)
        return F.log_softmax(logits, dim=-1)

    def forward_batch(self, batch) -> torch.Tensor:
        bx, _bc, _bm, bxt, _y = batch
        return self.forward(bx, None, None, bxt)

    def load_pretrained(self, pretrain_state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Copy the pretrained patch embedding + encoder weights; returns a key report."""
        pre = {k: v for k, v in pretrain_state.items() if k.startswith(("embed.", "encoder."))}
        own = self.state_dict()
        shape_bad = [k for k, v in pre.items() if k not in own or tuple(own[k].shape) != tuple(v.shape)]
        if shape_bad:
            raise ValueError(f"pretrained keys incompatible: {shape_bad[:5]}")
        missing, unexpected = self.load_state_dict(pre, strict=False)
        allowed_missing = [k for k in missing if k.startswith(("head.", "cond."))]
        if len(allowed_missing) != len(missing):
            raise ValueError(f"unexpected missing keys after pretrained load: {set(missing) - set(allowed_missing)}")
        return {"loaded_keys": len(pre), "fresh_head_cond_keys": len(allowed_missing),
                "unexpected": list(unexpected)}


def build_patch_pretrainer(arch_hparams: Optional[Dict[str, Any]] = None, n_features: int = 10,
                           seq_len: int = 32) -> PatchMaskPretrainer:
    hp = {k: v for k, v in (arch_hparams or {}).items() if v is not None and k not in ("enc_in", "seq_len")}
    return PatchMaskPretrainer(PatchMaskConfigs(seq_len=int(seq_len), enc_in=int(n_features), **hp))


def build_patch_finetune(arch_hparams: Optional[Dict[str, Any]] = None, n_features: int = 10,
                         mode: str = "teacher_history", cond_hparams: Optional[Dict[str, Any]] = None,
                         seq_len: int = 32, label_len: int = 16, pred_len: int = 1) -> PatchMaskFinetune:
    hp = {k: v for k, v in (arch_hparams or {}).items() if v is not None and k not in ("enc_in", "seq_len")}
    return PatchMaskFinetune(PatchMaskConfigs(seq_len=int(seq_len), enc_in=int(n_features), **hp),
                             mode=mode, cond_hparams=cond_hparams, label_len=label_len, pred_len=pred_len)


def count_params(model: nn.Module) -> Dict[str, int]:
    return {"params_total": int(sum(p.numel() for p in model.parameters())),
            "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
