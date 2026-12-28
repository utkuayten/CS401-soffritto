"""Unified model registry for the three beating families (imports existing model classes).

* ``soffritto`` — ``multiarch_hic.models.SoffrittoBiLSTM`` (hidden, layers);
* ``stack``     — ``archzoo_hic.stack_model.StackResidual`` over frozen teacher log-probs
                  [16] + features [nf] (model_type conv|mlp|bilstm, context, hidden, layers,
                  dropout; zero-init residual head => at init the model == the teacher);
* ``timemixer`` — ``archzoo_hic.timemixer_hic.TimeMixerHiCModel`` (pure-PyTorch TimeMixer).

``normalize_model_config`` fills defaults so every run records a complete config.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

import torch.nn as nn

from transofritto.archzoo_hic.stack_model import StackResidual
from transofritto.archzoo_hic.timemixer_hic import TimeMixerConfig, build_timemixer_hic
from transofritto.multiarch_hic.models import SoffrittoBiLSTM

FAMILIES = ("soffritto", "stack", "timemixer")
N_CLASSES = 16

MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "soffritto": {"hidden": 64, "layers": 4},
    "stack": {"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0},
    "timemixer": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512,
                  "d_ff_factor": 4.0, "residual": True, "head_mode": "finest", "dropout": 0.1,
                  "downsample_window": 2, "layer_norm": False},
}

# per-family training defaults (differ because the model classes have different protocols)
TRAIN_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "soffritto": {"lr": 1e-3, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200,
                  "patience": 30, "batch_size": 32, "seg_len": None, "seg_batch": None, "eval_len": None},
    "stack": {"lr": 1e-3, "weight_decay": 1e-2, "grad_clip": 1.0, "epochs": 200, "patience": 30,
              "batch_size": None, "seg_len": 256, "seg_batch": 16, "eval_len": 1024,
              "lam": 1e-2},
    "timemixer": {"lr": 1e-3, "weight_decay": 0.01, "grad_clip": 1.0, "epochs": 200, "patience": 30,
                  "batch_size": 8, "seg_len": None, "seg_batch": None, "eval_len": None},
}
MIN_DELTA_DEFAULT = 1e-5


def normalize_model_config(family: str, cfg: Dict[str, Any] | None) -> Dict[str, Any]:
    if family not in FAMILIES:
        raise ValueError(f"model family must be one of {FAMILIES}, got {family!r}")
    out = copy.deepcopy(MODEL_DEFAULTS[family])
    given = dict(cfg or {})
    if family == "timemixer":
        valid = set(TimeMixerConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
        bad = sorted(set(given) - valid)
        if bad:
            raise ValueError(f"unknown timemixer config keys: {bad}")
        defaults = TimeMixerConfig()
        for k in valid:
            out[k] = getattr(defaults, k)
        out.update(given)
        return out
    if family == "stack":
        allowed = set(MODEL_DEFAULTS["stack"])
    else:
        allowed = set(MODEL_DEFAULTS["soffritto"])
    bad = sorted(set(given) - allowed)
    if bad:
        raise ValueError(f"unknown {family} config keys: {bad}")
    out.update(given)
    return out


def build_model(family: str, n_features: int, model_config: Dict[str, Any] | None = None) -> nn.Module:
    cfg = normalize_model_config(family, model_config)
    nf = int(n_features)
    if family == "soffritto":
        return SoffrittoBiLSTM(input_dim=nf, hidden_dim=int(cfg["hidden"]), num_layers=int(cfg["layers"]),
                               num_classes=N_CLASSES)
    if family == "stack":
        m = StackResidual(in_ch=N_CLASSES + nf, model_type=str(cfg["model_type"]),
                          context=int(cfg["context"]), hidden=int(cfg["hidden"]),
                          layers=int(cfg["layers"]), dropout=float(cfg["dropout"]),
                          n_classes=N_CLASSES)
        return m
    return build_timemixer_hic(nf, cfg)


def param_counts(model: nn.Module) -> Dict[str, int]:
    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {"params_total": total, "params_trainable": trainable}


def family_tag(family: str, cfg: Dict[str, Any]) -> str:
    """Compact deterministic tag of a normalized model config (for run ids)."""
    c = normalize_model_config(family, cfg)
    if family == "soffritto":
        return f"h{int(c['hidden'])}_l{int(c['layers'])}"
    if family == "stack":
        return (f"{c['model_type']}_c{int(c['context'])}_h{int(c['hidden'])}_l{int(c['layers'])}"
                f"_do{float(c['dropout']):g}")
    return (f"d{int(c['d_model'])}_e{int(c['e_layers'])}_sc{int(c['n_scales'])}_ma{int(c['moving_avg'])}"
            f"_S{int(c['seg_len'])}_ff{float(c['d_ff_factor']):g}_hd{c['head_mode']}"
            f"_res{int(bool(c['residual']))}_do{float(c['dropout']):g}")
