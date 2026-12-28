"""Option 6 — multi-scale windowed transformer with relative position encoding (RoPE / ALiBi)
and teacher-history conditioning (pure PyTorch).

Design
------
Every sample is one prediction bin ``p`` (same windows as ``multiarch_hic``: seq_len=32,
label_len=16, pred_len=1) with:

  * fine window ``x_fine`` ``[seq_len, C]`` (bins ``p-seq_len .. p-1``);
  * coarse context tokens ``coarse`` ``[sum_k N_k, C]``: average-pooled feature blocks of the
    same chromosome at several scales (pool sizes ``P_k`` bins, ``N_k`` tokens per scale,
    ending at bin ``p``; zero-padded + masked when a block would start before the
    chromosome start).  See ``ms_data.py``;
  * teacher history: the frozen 9-feature Soffritto teacher's probability trajectory for the
    last ``label_len=16`` steps of the fine window + one zero pad step (``[B, 17, 16]``),
    computed with the frozen teacher exactly as in ``multiarch_hic`` (bit-equal to
    ``teacher_prob_history(teacher, x_teacher)``; precomputed offline by ``ms_data`` because
    the teacher is frozen — invariant D4) and passed to the model as ``teacher_hist``; no
    ground-truth target is ever an input.

Two fine-encoder families (``fine_mode``):

  * ``"patch"`` (time tokens; the primary multi-scale model): the fine window is split into
    ``n_fine = (seq_len - patch_len)/patch_stride + 1`` patches; each patch (``patch_len``
    bins x C features, flattened) is linearly embedded to ``d_model``.  Coarse pooled
    vectors are linearly embedded to one token each, plus a token-type embedding
    (fine / scale 1 / scale 2 ...).  Every token has a position in bin coordinates
    relative to the target bin ``p`` (fine patch: its right-edge offset; coarse token j of
    scale P: ``-(N-1-j)*P``).
      - ``fusion="concat"``: one transformer encoder over the joint sequence
        ``[fine tokens ; coarse tokens]``; invalid coarse tokens are masked as attention
        keys; readout = the last fine token's representation (the patch adjacent to p).
      - ``fusion="gate"`` (gated hierarchical encoder): the fine tokens are encoded by a
        fine encoder; the coarse tokens by a coarse encoder (same width); the fine readout
        queries the coarse tokens by single-query cross-attention and the attended context
        is added through a sigmoid gate ``g = sigmoid(W [h_fine, ctx])``:
        ``out = h_fine + g * W_o ctx``.
  * ``"inv"`` (multi-scale iTransformer-style, variate tokens): each variate becomes one
    token from its concatenated multi-scale series ``[fine series (seq_len) ; coarse pooled
    values (sum N_k) ; coarse validity mask (sum N_k)]`` -> ``Linear(seq_len + 2*sum N_k ->
    d_model)``; a transformer encoder runs over the C variate tokens (no position encoding:
    variates are unordered); readout = flattened encoder output projected to ``d_model``.

Relative position encoding (``pos_enc``, patch family only; validated on val chr6 against
the learned absolute baseline):

  * ``"abs"``  : learned absolute positional embedding per token index (baseline);
  * ``"rope"`` : rotary position embedding applied to q/k in every encoder self-attention
    layer, using the token's bin-offset position (relative: depends only on ``pos_i-pos_j``);
  * ``"alibi"``: per-head attention bias ``-softplus(slope_h) * |pos_i - pos_j| / alibi_scale``
    (learnable slopes initialised at the ALiBi geometric sequence 2^{-8h/H}; distances in
    units of ``alibi_scale`` bins, default 10 bins = 0.5 Mb).

Head: ``Linear(d_model -> 16)`` + LogSoftmax on the readout.  In ``teacher_history`` mode a
``multiarch_hic.cond.TeacherHistoryConditioner`` cross-attends the 17 history tokens from
the readout and adds its residual logit correction (identical conditioning design and
semantics to the multiarch_hic PatchTST/iTransformer teacher-history models).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transofritto.multiarch_hic.cond import TeacherHistoryConditioner


@dataclass
class MSConfig:
    seq_len: int = 32
    label_len: int = 16
    pred_len: int = 1
    enc_in: int = 10
    c_out: int = 16
    fine_mode: str = "patch"             # "patch" (time tokens) | "inv" (variate tokens)
    patch_len: int = 8
    patch_stride: int = 4
    scales: List[List[int]] = field(default_factory=lambda: [[10, 8], [100, 8]])
    d_model: int = 64
    n_heads: int = 4
    e_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    pos_enc: str = "abs"                 # "abs" | "rope" | "alibi" (patch family)
    fusion: str = "concat"               # "concat" | "gate" (patch family)
    alibi_scale: float = 10.0            # bins per ALiBi distance unit
    rope_base: float = 10000.0
    num_classes: int = 16

    def __post_init__(self):
        if self.fine_mode not in ("patch", "inv"):
            raise ValueError(f"fine_mode must be 'patch' or 'inv', got {self.fine_mode!r}")
        if self.pos_enc not in ("abs", "rope", "alibi"):
            raise ValueError(f"pos_enc must be 'abs', 'rope' or 'alibi', got {self.pos_enc!r}")
        if self.fusion not in ("concat", "gate"):
            raise ValueError(f"fusion must be 'concat' or 'gate', got {self.fusion!r}")
        self.scales = [[int(p), int(n)] for p, n in (self.scales or [])]
        if self.fine_mode == "patch":
            if self.seq_len < self.patch_len:
                raise ValueError("patch_len must be <= seq_len")
            if (self.seq_len - self.patch_len) % self.patch_stride != 0:
                raise ValueError("seq_len - patch_len must be divisible by patch_stride")
        elif self.pos_enc != "abs":
            # variate tokens are unordered; relative time PE is not applicable
            raise ValueError("pos_enc rope/alibi is only defined for fine_mode='patch'")
        if int(self.d_model) % int(self.n_heads) != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if int(self.d_model) % 2 != 0:
            raise ValueError("d_model must be even for RoPE")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# attention with RoPE / ALiBi
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


class RelSelfAttention(nn.Module):
    """Multi-head self-attention with optional RoPE (on q/k) or ALiBi-style bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, pos_enc: str = "abs",
                 alibi_scale: float = 10.0, rope_base: float = 10000.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.pos_enc = str(pos_enc)
        self.alibi_scale = float(alibi_scale)
        self.rope_base = float(rope_base)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=True)
        self.out = nn.Linear(self.d_model, self.d_model, bias=True)
        self.attn_dropout = nn.Dropout(float(dropout))
        if self.pos_enc == "alibi":
            # ALiBi slopes initialised as the geometric sequence 2^{-8h/H}, h=1..H (learnable)
            h = torch.arange(1, self.n_heads + 1, dtype=torch.float32)
            init = 2.0 ** (-8.0 * h / float(self.n_heads))
            # softplus^{-1}(init) = log(exp(init) - 1)
            self.alibi_raw = nn.Parameter(torch.log(torch.expm1(init)))
        else:
            self.alibi_raw = None

    def _rope_cos_sin(self, pos: torch.Tensor, dtype: torch.dtype, device: torch.device):
        dh = self.head_dim
        idx = torch.arange(0, dh, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (self.rope_base ** (idx / float(dh)))
        ang = pos.to(torch.float32)[:, None] * inv_freq[None, :]          # [N, dh/2]
        emb = torch.cat([ang, ang], dim=-1)                               # [N, dh]
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def forward(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None,
                key_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, N, d]; pos: [N] bin-offset positions; key_valid: [B, N] bool (True=valid)."""
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)                       # [B, H, N, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # [B, H, N, N]
        if self.pos_enc == "rope":
            if pos is None:
                raise ValueError("rope attention requires pos")
            cos, sin = self._rope_cos_sin(pos, q.dtype, q.device)      # [N, Dh]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        elif self.pos_enc == "alibi":
            if pos is None:
                raise ValueError("alibi attention requires pos")
            slopes = F.softplus(self.alibi_raw)                        # [H]
            dist = (pos[:, None] - pos[None, :]).abs().to(scores.dtype) / self.alibi_scale  # [N, N]
            bias = -slopes[:, None, None] * dist[None, :, :]           # [H, N, N]
            scores = scores + bias[None]
        if key_valid is not None:
            # invalid keys get -inf (no NaN: every row has at least the fine tokens as valid keys)
            scores = scores.masked_fill(~key_valid[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)                                     # [B, H, N, Dh]
        out = out.transpose(1, 2).reshape(B, N, self.d_model)
        return self.out(out)


class RelEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, pos_enc: str = "abs",
                 alibi_scale: float = 10.0, rope_base: float = 10000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RelSelfAttention(d_model, n_heads, dropout=dropout, pos_enc=pos_enc,
                                     alibi_scale=alibi_scale, rope_base=rope_base)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None,
                key_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.attn(h, pos, key_valid))
        x = x + self.ff(self.norm2(x))
        return x


class RelEncoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 pos_enc: str = "abs", alibi_scale: float = 10.0, rope_base: float = 10000.0):
        super().__init__()
        self.layers = nn.ModuleList([
            RelEncoderLayer(d_model, n_heads, d_ff, dropout=dropout, pos_enc=pos_enc,
                            alibi_scale=alibi_scale, rope_base=rope_base) for _ in range(int(n_layers))
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None,
                key_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, pos, key_valid)
        return self.norm(x)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class MSWindowTransformer(nn.Module):
    def __init__(self, n_features: int, cfg: MSConfig, teacher: Optional[nn.Module] = None,
                 mode: str = "plain", cond_hparams: Optional[Dict[str, Any]] = None):
        super().__init__()
        if mode not in ("plain", "teacher_history"):
            raise ValueError(f"mode must be 'plain' or 'teacher_history', got {mode!r}")
        self.cfg = cfg
        self.n_features = int(n_features)
        self.mode = mode
        self.seq_len = int(cfg.seq_len)
        self.label_len = int(cfg.label_len)
        self.pred_len = int(cfg.pred_len)
        self.num_classes = int(cfg.num_classes)
        self.fine_mode = cfg.fine_mode
        self.scales = [tuple(s) for s in cfg.scales]
        self.ntok_coarse = sum(n for _, n in self.scales)
        d = int(cfg.d_model)
        self.d_model = d

        # the frozen teacher is applied offline by ms_data to produce teacher_hist; the
        # model only consumes the [B, label_len+pred_len, 16] probability history
        self.teacher = None

        if self.fine_mode == "patch":
            self.n_fine = (self.seq_len - int(cfg.patch_len)) // int(cfg.patch_stride) + 1
            self.fine_proj = nn.Linear(int(cfg.patch_len) * self.n_features, d)
            self.coarse_proj = nn.Linear(self.n_features, d) if self.ntok_coarse > 0 else None
            n_types = 1 + len(self.scales)
            self.type_emb = nn.Embedding(n_types, d)
            # positions (bin-offset relative to the target bin p) and token types
            fine_pos = [j * int(cfg.patch_stride) + int(cfg.patch_len) - self.seq_len for j in range(self.n_fine)]
            coarse_pos: List[int] = []
            coarse_type: List[int] = []
            for si, (P, N) in enumerate(self.scales):
                for j in range(N):
                    coarse_pos.append(-(N - 1 - j) * P)
                    coarse_type.append(1 + si)
            pos = torch.tensor(fine_pos + coarse_pos, dtype=torch.float32)
            ttype = torch.tensor([0] * self.n_fine + coarse_type, dtype=torch.long)
            self.register_buffer("tok_pos", pos, persistent=False)
            self.register_buffer("tok_type", ttype, persistent=False)
            self.n_tok = len(fine_pos) + len(coarse_pos)
            if cfg.pos_enc == "abs":
                self.pos_emb = nn.Embedding(self.n_tok, d)
            else:
                self.pos_emb = None
            self.dropout = nn.Dropout(float(cfg.dropout))
            if cfg.fusion == "concat":
                self.encoder = RelEncoder(int(cfg.e_layers), d, int(cfg.n_heads), int(cfg.d_ff),
                                          dropout=float(cfg.dropout), pos_enc=cfg.pos_enc,
                                          alibi_scale=float(cfg.alibi_scale), rope_base=float(cfg.rope_base))
                self.coarse_encoder = None
                self.cross_attn = None
                self.gate = None
            else:  # gate: fine encoder + coarse encoder + single-query cross-attention + sigmoid gate
                self.encoder = RelEncoder(int(cfg.e_layers), d, int(cfg.n_heads), int(cfg.d_ff),
                                          dropout=float(cfg.dropout), pos_enc=cfg.pos_enc,
                                          alibi_scale=float(cfg.alibi_scale), rope_base=float(cfg.rope_base))
                self.coarse_encoder = (RelEncoder(int(cfg.e_layers), d, int(cfg.n_heads), int(cfg.d_ff),
                                                  dropout=float(cfg.dropout), pos_enc=cfg.pos_enc,
                                                  alibi_scale=float(cfg.alibi_scale), rope_base=float(cfg.rope_base))
                                       if self.ntok_coarse > 0 else None)
                self.cross_attn = (nn.MultiheadAttention(d, int(cfg.n_heads), dropout=float(cfg.dropout),
                                                         batch_first=True) if self.ntok_coarse > 0 else None)
                self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid()) if self.ntok_coarse > 0 else None
                self.ctx_proj = nn.Linear(d, d) if self.ntok_coarse > 0 else None
        else:  # inv (multi-scale iTransformer-style variate tokens)
            d_in = self.seq_len + 2 * self.ntok_coarse
            self.value_embedding = nn.Linear(d_in, d)
            self.dropout = nn.Dropout(float(cfg.dropout))
            self.encoder = RelEncoder(int(cfg.e_layers), d, int(cfg.n_heads), int(cfg.d_ff),
                                      dropout=float(cfg.dropout), pos_enc="abs")
            self.readout = nn.Sequential(nn.Linear(self.n_features * d, d), nn.GELU())
            self.pos_emb = None

        self.head = nn.Linear(d, self.num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

        self.cond: Optional[TeacherHistoryConditioner] = None
        if mode == "teacher_history":
            ck = dict(cond_hparams or {})
            ck.setdefault("c_out", self.num_classes)
            ck.setdefault("d_query", d)
            ck.setdefault("d_cond", 64)
            ck.setdefault("n_heads", 4)
            ck.setdefault("n_layers", 1)
            ck.setdefault("d_ff", 128)
            ck.setdefault("dropout", 0.0)
            self.cond = TeacherHistoryConditioner(**ck)


    def _forward_patch(self, x_fine: torch.Tensor, coarse: torch.Tensor, coarse_mask: torch.Tensor):
        B = x_fine.shape[0]
        p = int(self.cfg.patch_len)
        s = int(self.cfg.patch_stride)
        # [B, n_fine, C, patch_len] -> [B, n_fine, C*patch_len]
        patches = x_fine.unfold(1, p, s).permute(0, 1, 3, 2).reshape(B, self.n_fine, p * self.n_features)
        h_fine = self.fine_proj(patches) + self.type_emb.weight[0].unsqueeze(0).unsqueeze(0)
        if self.ntok_coarse > 0:
            h_coarse = self.coarse_proj(coarse) + self.type_emb(self.tok_type[self.n_fine:]).unsqueeze(0)
            h = torch.cat([h_fine, h_coarse], dim=1)
            valid = torch.cat([torch.ones(B, self.n_fine, dtype=torch.bool, device=x_fine.device),
                               coarse_mask > 0.5], dim=1)
        else:
            h = h_fine
            valid = None
        if self.pos_emb is not None:
            h = h + self.pos_emb.weight.unsqueeze(0)
        h = self.dropout(h)
        pos = self.tok_pos.to(device=h.device, dtype=h.dtype)
        if self.cfg.fusion == "concat" or self.ntok_coarse == 0:
            h = self.encoder(h, pos=pos, key_valid=valid)
            return h[:, self.n_fine - 1]
        # gate: fine encoder (fine tokens), coarse encoder (coarse tokens), cross-attn + gate
        hf = self.encoder(h[:, : self.n_fine], pos=pos[: self.n_fine], key_valid=None)
        q = hf[:, self.n_fine - 1: self.n_fine]                      # [B, 1, d] target token
        # coarse invalid tokens are zero-filled; key_padding_mask=True means "ignore"
        pad = (coarse_mask <= 0.5)
        all_padded = pad.all(dim=1)                                  # [B] (no valid coarse token at all)
        pad_safe = pad.clone()
        # avoid all-keys-masked NaN: if every coarse token is padded, unmask token 0 (it is zero-filled)
        if all_padded.any():
            pad_safe[all_padded, 0] = False
        hc = self.coarse_encoder(h[:, self.n_fine:], pos=pos[self.n_fine:], key_valid=None)
        ctx, _ = self.cross_attn(q, hc, hc, key_padding_mask=pad_safe, need_weights=False)
        ctx = self.ctx_proj(ctx.squeeze(1))
        ctx = torch.where(all_padded[:, None], torch.zeros_like(ctx), ctx)
        g = self.gate(torch.cat([hf[:, self.n_fine - 1], ctx], dim=-1))
        return hf[:, self.n_fine - 1] + g * ctx

    def _forward_inv(self, x_fine: torch.Tensor, coarse: torch.Tensor, coarse_mask: torch.Tensor):
        B = x_fine.shape[0]
        parts = [x_fine.transpose(1, 2)]                               # [B, C, seq]
        if self.ntok_coarse > 0:
            parts.append(coarse.transpose(1, 2))                       # [B, C, ntok]
            parts.append((coarse_mask > 0.5).to(x_fine.dtype).unsqueeze(1).expand(B, self.n_features, self.ntok_coarse))
        tok = torch.cat(parts, dim=-1)                                 # [B, C, d_in]
        h = self.dropout(self.value_embedding(tok))                    # [B, C, d]
        h = self.encoder(h, pos=None, key_valid=None)
        return self.readout(h.reshape(B, -1))

    def forward(self, x_fine: torch.Tensor, coarse: torch.Tensor, coarse_mask: torch.Tensor,
                teacher_hist: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns log-probs [B, 16] for the target bin (pred_len=1).

        ``batch_y`` / targets are NOT accepted: only the fine window, coarse context,
        coarse validity mask and the precomputed frozen-teacher probability history
        ``[B, label_len+pred_len, 16]`` (used in teacher_history mode only).
        """
        if self.fine_mode == "patch":
            readout = self._forward_patch(x_fine, coarse, coarse_mask)
        else:
            readout = self._forward_inv(x_fine, coarse, coarse_mask)
        logits = self.head(readout)                                    # [B, 16]
        if self.cond is not None:
            if teacher_hist is None:
                raise ValueError("teacher_history mode requires teacher_hist")
            delta = self.cond(readout, teacher_hist)
            logits = logits + delta
        return self.log_softmax(logits)


def build_ms_window_model(n_features: int, arch_config: Optional[Dict[str, Any]] = None,
                          teacher: Optional[nn.Module] = None, mode: str = "plain",
                          cond_hparams: Optional[Dict[str, Any]] = None) -> MSWindowTransformer:
    kw = dict(arch_config or {})
    if isinstance(kw.get("scales"), str):
        from transofritto.archzoo_hic.ms_data import parse_scales
        kw["scales"] = [list(x) for x in parse_scales(kw["scales"])]
    valid = set(MSConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    bad = sorted(set(kw) - valid)
    if bad:
        raise ValueError(f"Unknown MS config keys: {bad}")
    cfg = MSConfig(**kw)
    return MSWindowTransformer(n_features, cfg, teacher=teacher, mode=mode, cond_hparams=cond_hparams)
