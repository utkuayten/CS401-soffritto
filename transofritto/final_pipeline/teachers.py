"""Frozen Soffritto teacher resolution + cached per-bin log-probabilities.

Teacher for each protocol (matches the protocol; the teacher never saw the evaluation rows):

* ``intra``  -> official ``{cell}_intra_cell_line_model.pth``;
* ``loclo``  -> official ``{held_out}_left_out_model.pth`` (trained without the held-out cell);
* ``loco``   -> per-fold raw Soffritto model trained on that fold's train chroms
                (``<FINAL_RUNS_DIR>/loco_teachers/{cell}_loco_fold{t}/best_model.pt``; it never
                saw the outer test chromosome t).  No intra teacher may be used for LOCO.

The teacher consumes the 9 teacher columns ``T`` z-scored by the **protocol teacher scaler**
(per-cell train scaler for intra, pooled 4-cell scaler for loclo, fold scaler for loco) and
produces per-bin log-probs ``teacher_logp`` [L, 16] (full chromosome, zero initial hidden,
no grad).  Only ``T`` is passed to the teacher — targets never enter the computation.
Log-probs are cached per (protocol data + teacher weights + teacher scaler) under
``FINAL_RUNS_DIR/_teacher_cache``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from transofritto.hic_hybrid.data import file_sha256
from transofritto.hic_hybrid.model import load_teacher
from transofritto.multiarch_hic.models import SoffrittoBiLSTM

from .cells import OFFICIAL_TEACHERS, official_teacher_path
from .paths import LOCO_TEACHERS_DIR, TEACHER_CACHE_DIR

_CACHE_LOCK = threading.Lock()


def _scaler_t_hash(scaler_t: Dict[str, Any]) -> str:
    s = repr([round(float(v), 9) for v in list(scaler_t["mean"]) + list(scaler_t["scale"])])
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def loco_teacher_dir(cell: str, fold: int) -> str:
    return str(LOCO_TEACHERS_DIR / f"{cell}_loco_fold{int(fold)}")


def resolve_teacher(meta: Dict[str, Any], deviceless: bool = True) -> Dict[str, Any]:
    """Teacher descriptor for a protocol data meta (no loading)."""
    p = meta["protocol"]
    if p == "intra":
        kind, cell = "intra", meta["cell"]
        e = OFFICIAL_TEACHERS[(kind, cell)]
        ckpt = official_teacher_path(kind, cell)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"official teacher copy missing: {ckpt} "
                                    f"(run: python -m transofritto.final_pipeline.setup_official_teachers)")
        return {"kind": "official_intra", "registry": "intra", "cell": cell, "ckpt": ckpt,
                "hidden": int(e["hidden"]), "layers": int(e["layers"]), "fold": None}
    if p == "loclo":
        kind, cell = "left_out", meta["held_out"]
        e = OFFICIAL_TEACHERS[(kind, cell)]
        ckpt = official_teacher_path(kind, cell)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"official teacher copy missing: {ckpt}")
        return {"kind": "official_left_out", "registry": "left_out", "cell": cell, "ckpt": ckpt,
                "hidden": int(e["hidden"]), "layers": int(e["layers"]), "fold": None}
    if p == "loco":
        cell, t = meta["cell"], int(meta["fold"])
        d = loco_teacher_dir(cell, t)
        ckpt = os.path.join(d, "best_model.pt")
        cfg_path = os.path.join(d, "config.json")
        if not (os.path.isfile(ckpt) and os.path.isfile(cfg_path)):
            raise FileNotFoundError(
                f"LOCO fold teacher not found for {cell} fold {t}: {ckpt}. Train it first with "
                f"`train.py --model soffritto --protocol loco --cell {cell} --fold {t} `"
                f"`--runs_root {LOCO_TEACHERS_DIR} --run_id {cell}_loco_fold{t}` "
                f"(the intra teacher saw every chromosome and must not be used for LOCO).")
        with open(cfg_path) as f:
            cfg = json.load(f)
        mc = cfg.get("model_config", {})
        return {"kind": "loco_fold_teacher", "registry": None, "cell": cell, "ckpt": ckpt,
                "hidden": int(mc.get("hidden", 64)), "layers": int(mc.get("layers", 4)), "fold": t,
                "run_dir": d}
    raise ValueError(f"unknown protocol {p!r}")


def load_frozen_teacher(desc: Dict[str, Any], device: torch.device
                        ) -> Tuple[SoffrittoBiLSTM, Dict[str, Any]]:
    """Strict-load the teacher into SoffrittoBiLSTM (eval, no grad); returns (model, info)."""
    model, info = load_teacher(desc["ckpt"], hidden_dim=int(desc["hidden"]),
                               num_layers=int(desc["layers"]), device=device)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    n_params = int(sum(p.numel() for p in model.parameters()))
    out = dict(desc)
    out.update({"sha256": file_sha256(desc["ckpt"]), "params": n_params,
                "strict_load": True, "frozen": True})
    # cross-check: strict state-dict reload into our SoffrittoBiLSTM class.  The construction
    # consumes RNG, so it runs inside fork_rng to leave the global RNG state untouched (this keeps
    # single-cell trajectories bit-identical to the original archzoo_hic trainers).
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        chk = SoffrittoBiLSTM(input_dim=9, hidden_dim=int(desc["hidden"]), num_layers=int(desc["layers"]),
                              num_classes=16)
        chk.load_state_dict(sd, strict=True)
    return model, out


@torch.no_grad()
def compute_teacher_logp(model: SoffrittoBiLSTM, T: np.ndarray, device: torch.device) -> np.ndarray:
    """Full-chromosome teacher forward on scaled teacher columns T [L, 9] -> logp [L, 16]."""
    if T.ndim != 2 or T.shape[1] != 9:
        raise ValueError(f"teacher input must be [L, 9], got {T.shape}")
    x = torch.from_numpy(np.ascontiguousarray(T[None], dtype=np.float32)).to(device)
    out = model(x)[0].float().cpu().numpy().astype(np.float32)
    return np.ascontiguousarray(out)


def teacher_cache_path(meta: Dict[str, Any], teacher_info: Dict[str, Any],
                       cache_dir: Optional[str] = None) -> str:
    tag = f"{meta['data_id']}_{teacher_info['sha256'][:16]}_{_scaler_t_hash(meta['scaler_t'])}"
    return os.path.join(str(cache_dir or TEACHER_CACHE_DIR), f"teacher_{meta['tag']}_{tag}.npz")


def teacher_logp_for_data(data: Dict[str, Any], teacher: SoffrittoBiLSTM,
                          teacher_info: Dict[str, Any], device: torch.device,
                          cache_dir: Optional[str] = None, use_cache: bool = True,
                          verify_keys: Tuple[str, ...] = ()) -> Dict[str, Dict[str, np.ndarray]]:
    """Teacher log-probs for every split/key of ``data`` (train, val, and test if built).

    Cached on disk keyed by (protocol data_id, teacher sha256, teacher scaler).  ``verify_keys``
    recomputes those keys from T and asserts exact equality with the (cached or fresh) value.
    """
    meta = data["meta"]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    keys_by_split = {sp: list(data["splits"][sp].keys()) for sp in ("train", "val", "test")}

    def _npz_key(sp: str, k: str) -> str:
        return f"{sp}__{k.replace(':', '_')}"

    cache_path = teacher_cache_path(meta, teacher_info, cache_dir)
    cached: Dict[str, np.ndarray] = {}
    if use_cache and os.path.isfile(cache_path):
        try:
            z = np.load(cache_path)
            want = {_npz_key(sp, k) for sp in keys_by_split for k in keys_by_split[sp]}
            if want.issubset(set(z.files)):
                cached = {kk: z[kk] for kk in want}
        except Exception:  # noqa: BLE001  (corrupt cache -> recompute)
            cached = {}
    new_arrays: Dict[str, np.ndarray] = {}
    for sp in ("train", "val", "test"):
        out[sp] = {}
        for k in keys_by_split[sp]:
            nk = _npz_key(sp, k)
            lp = cached.get(nk)
            if lp is None:
                lp = compute_teacher_logp(teacher, data["splits"][sp][k]["T"], device)
                new_arrays[nk] = lp
            elif lp.shape[0] != data["splits"][sp][k]["T"].shape[0]:
                lp = compute_teacher_logp(teacher, data["splits"][sp][k]["T"], device)
                new_arrays[nk] = lp
            if k in verify_keys:
                re_lp = compute_teacher_logp(teacher, data["splits"][sp][k]["T"], device)
                # tolerance: a cached forward may come from another device (MPS vs CPU float32)
                if not np.allclose(re_lp, lp, atol=1e-5, rtol=0):
                    raise AssertionError(f"teacher log-prob non-determinism / cache mismatch on {sp}:{k}")
            out[sp][k] = lp
    if new_arrays and use_cache:
        with _CACHE_LOCK:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            # merge with any existing cache content
            merged = dict(cached)
            merged.update(new_arrays)
            tmp = f"{cache_path}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **merged)
            os.replace(tmp, cache_path)
    return out
