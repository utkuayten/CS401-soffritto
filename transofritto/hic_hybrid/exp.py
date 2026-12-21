"""Training / evaluation engine for the Hi-C hybrid (Informer + frozen Soffritto teacher).

Used by ``train_hic_hybrid.py`` (single run) and ``optuna_search.py`` (one trial per call).
Everything is driven by a plain ``dict`` config (``DEFAULT_CFG`` + overrides), which is
written to disk with every run so results are reproducible.

Training objective: KLDivLoss(reduction='batchmean') between the model's LogSoftmax
outputs [B, pred_len, 16] and the 16-bin target distributions [B, pred_len, 16].
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance

from .data import (DEFAULT_SELECTED_COLS, DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                   DEFAULT_VAL_CHROMS, SOFFRITTO_TEACHER_COLS, TARGET_COLS,
                   build_dataloaders, build_datasets, HIC_COL)
from .model import DECODING_MODES, HiCHybrid, load_teacher
from .paths import (EXP_ROOT_DEFAULT, PROJECT_DIR, PROJECT_RUNS_DIR, REPO_DIR,
                    TEACHER_REGISTRY, default_data_csv)


class TrainingDiverged(RuntimeError):
    """Raised when the loss becomes NaN/Inf (caught by Optuna to fail a trial)."""


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------
DEFAULT_CFG: Dict[str, Any] = {
    # identity
    "cell": "H1",
    "run_slug": "hic-hybrid",
    "run_id": None,
    "objective": None,
    "notes": "",
    "tags": [],
    # data
    "data_csv": None,
    "train_chroms": list(DEFAULT_TRAIN_CHROMS),
    "val_chroms": list(DEFAULT_VAL_CHROMS),
    "test_chroms": list(DEFAULT_TEST_CHROMS),
    "selected_cols": list(DEFAULT_SELECTED_COLS),
    "teacher_cols": list(SOFFRITTO_TEACHER_COLS),
    "teacher_scaling": "standard",      # 'standard' (train-chrom z-score, what Soffritto was trained on) | 'raw'
    "scale_x": True,
    "allow_missing_hic": False,
    "seq_len": 32,
    "label_len": 16,
    "pred_len": 1,
    # architecture
    "enc_in": None,                      # derived = len(selected_cols)
    "dec_in": 16,
    "c_out": 16,
    "d_model": 128,
    "n_heads": 4,
    "e_layers": 2,
    "d_layers": 2,
    "d_ff": 1024,
    "dropout": 0.1,
    "factor": 5,
    "activation": "gelu",
    "attn": "prob",
    "embed": "timeF",
    "freq": "w",
    "distil": False,
    "mix": False,
    "output_attention": False,
    "decoding_mode": "lstm-teacher",
    "teacher_ckpt": None,
    "teacher_hidden": None,
    "teacher_layers": None,
    "teacher_hparams_json": None,
    # optimisation
    "lr": 2.5e-4,
    "weight_decay": 5e-3,
    "epochs": 10,
    "batch_size": 128,
    "patience": 3,
    "grad_clip": 1.0,
    "seed": 42,
    "lr_schedule": "constant",           # constant | cosine | warmup_cosine | step
    "warmup_ratio": 0.05,
    "min_lr_ratio": 0.05,
    "step_gamma": 0.9,
    # runtime
    "num_workers": 0,
    "device": "auto",                    # auto (cuda->mps->cpu) | cpu | mps | cuda
    "max_steps_per_epoch": None,         # cap optimizer steps / epoch (smoke tests)
    "max_val_batches": None,
    "max_test_batches": None,
    "log_every": 25,
    "eval_test_each_epoch": False,
    # outputs
    "runs_root": None,
    "exp_root": None,
    "run_dir": None,
    "exp_dir": None,
    "write_record": True,
}

# keys passed to HiCHybrid.__init__
_MODEL_KEYS = ["enc_in", "dec_in", "c_out", "seq_len", "label_len", "pred_len", "factor",
               "d_model", "n_heads", "e_layers", "d_layers", "d_ff", "dropout", "attn",
               "embed", "freq", "activation", "output_attention", "distil", "mix",
               "decoding_mode"]


def resolve_cfg(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fill defaults, derive paths and dependent fields.  Returns a new dict."""
    cfg = copy.deepcopy(DEFAULT_CFG)
    if overrides:
        for k, v in overrides.items():
            if k not in cfg and not k.startswith("_"):
                # keep unknown keys (e.g. callback hooks) out of the config but don't crash
                pass
            if v is not None or k not in cfg:
                cfg[k] = v
    cfg["train_chroms"] = [int(c) for c in cfg["train_chroms"]]
    cfg["val_chroms"] = [int(c) for c in cfg["val_chroms"]]
    cfg["test_chroms"] = [int(c) for c in cfg["test_chroms"]]
    cfg["selected_cols"] = list(cfg["selected_cols"])
    cfg["teacher_cols"] = list(cfg["teacher_cols"])
    cfg["enc_in"] = len(cfg["selected_cols"])
    if int(cfg["dec_in"]) != 16 or int(cfg["c_out"]) != 16:
        raise ValueError("This hybrid expects dec_in=16 and c_out=16 (16 S-phase fractions)")
    if cfg["decoding_mode"] == "lstm-teacher":
        if cfg["teacher_ckpt"] is None:
            reg = TEACHER_REGISTRY.get(cfg["cell"])
            if reg is None:
                raise ValueError(f"No teacher registered for cell {cfg['cell']!r}; pass --teacher_ckpt")
            cfg["teacher_ckpt"] = reg["ckpt"]
            if cfg["teacher_hidden"] is None:
                cfg["teacher_hidden"] = reg["hidden"]
            if cfg["teacher_layers"] is None:
                cfg["teacher_layers"] = reg["layers"]
        if not os.path.isfile(cfg["teacher_ckpt"]):
            raise FileNotFoundError(f"Teacher checkpoint not found: {cfg['teacher_ckpt']}")
    if cfg["data_csv"] is None:
        cfg["data_csv"] = default_data_csv(cfg["cell"])
    cfg["data_csv"] = os.path.abspath(cfg["data_csv"])
    if cfg["runs_root"] is None:
        cfg["runs_root"] = str(PROJECT_RUNS_DIR)
    if cfg["exp_root"] is None:
        cfg["exp_root"] = str(EXP_ROOT_DEFAULT)
    if cfg["run_id"] is None:
        cfg["run_id"] = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + str(cfg["run_slug"])
    if cfg["run_dir"] is None:
        cfg["run_dir"] = os.path.join(str(cfg["runs_root"]), cfg["run_id"])
    if cfg["exp_dir"] is None:
        cfg["exp_dir"] = os.path.join(str(cfg["exp_root"]), cfg["run_id"])
    if cfg["max_steps_per_epoch"] is not None:
        cfg["max_steps_per_epoch"] = int(cfg["max_steps_per_epoch"])
    return cfg


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Logger:
    """Timestamped logger that prints (for nohup logs) and appends to a file."""

    def __init__(self, log_path: Optional[str] = None, prefix: str = ""):
        self.log_path = log_path
        self.prefix = prefix
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"[{now_ts()}]{(' ' + self.prefix) if self.prefix else ''} {msg}"
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")


def set_seed(seed: int) -> None:
    import random
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def select_device(prefer: str = "auto") -> torch.device:
    prefer = str(prefer).lower()
    if prefer not in ("auto", "cpu", "mps", "cuda"):
        raise ValueError(f"Unknown device preference {prefer!r}")
    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device=cuda requested but CUDA is not available")
        return torch.device("cuda")
    if prefer == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device=mps requested but MPS is not available")
        return torch.device("mps")
    return torch.device("cpu")


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    except Exception:
        return float("nan")


def _peak_rss_mb() -> float:
    # macOS: bytes; Linux: KB
    v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return v / 1024 ** 2
    return v / 1024.0


def mem_stats(device: Optional[torch.device] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"rss_mb": round(_rss_mb(), 1), "peak_rss_mb": round(_peak_rss_mb(), 1)}
    if device is not None and torch.device(device).type == "mps":
        try:
            out["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 1024 ** 2, 1)
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
        except Exception:
            pass
    if device is not None and torch.device(device).type == "cuda":
        out["cuda_allocated_mb"] = round(torch.cuda.memory_allocated() / 1024 ** 2, 1)
        out["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / 1024 ** 2, 1)
    return out


def system_memory_info() -> Dict[str, float]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 1024 ** 3, 2), "available_gb": round(vm.available / 1024 ** 3, 2),
                "used_gb": round(vm.used / 1024 ** 3, 2), "percent": vm.percent}
    except Exception:
        return {}


def git_info(path: Optional[str] = None) -> Dict[str, Any]:
    path = path or str(REPO_DIR)
    try:
        def _run(*args):
            return subprocess.check_output(["git", "-C", path, *args], stderr=subprocess.DEVNULL,
                                           text=True, timeout=10).strip()
        return {"git_commit": _run("rev-parse", "HEAD"), "branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_run("status", "--porcelain"))}
    except Exception as e:  # pragma: no cover
        return {"git_commit": None, "dirty": None, "branch": None, "error": str(e)}


def environment_info(device: torch.device) -> Dict[str, Any]:
    pkgs = {}
    for name in ("transformers", "optuna", "pandas", "numpy", "sklearn", "scipy", "psutil"):
        try:
            pkgs[name] = __import__(name).__version__
        except Exception:
            pkgs[name] = None
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": str(device),
        "device_name": "Apple MPS (unified memory)" if device.type == "mps" else (
            torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
        "total_ram_gb": round(system_memory_info().get("total_gb", float("nan")), 2),
        "key_packages": pkgs,
    }


# ---------------------------------------------------------------------------
# Metrics (log-probs -> probability space), compatible with repo utils/metrics.py
# ---------------------------------------------------------------------------
def compute_metrics_from_logp(logp: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> Dict[str, float]:
    """logp: [N, 16] log-probs; y: [N, 16] target probabilities summing to 1."""
    logp = np.asarray(logp, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if logp.shape[0] == 0:
        return {}
    q = np.clip(y, 0.0, None)
    q = q / np.clip(q.sum(axis=1, keepdims=True), eps, None)
    p_raw = np.exp(logp)
    p = p_raw / np.clip(p_raw.sum(axis=1, keepdims=True), eps, None)

    # KL(q || p) == KLDivLoss(reduction='batchmean') on log-probs
    kl = F.kl_div(torch.from_numpy(logp), torch.from_numpy(q), reduction="batchmean").item()

    diff = p - q
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    rmse = float(math.sqrt(mse))

    rho = []
    for pi, qi in zip(p, q):
        if np.std(pi) < 1e-12 or np.std(qi) < 1e-12:
            continue
        c = spearmanr(pi, qi).correlation
        if not np.isnan(c):
            rho.append(c)
    spearman = float(np.mean(rho)) if rho else float("nan")

    support = np.arange(p.shape[1], dtype=np.float64)
    wass = float(np.mean([wasserstein_distance(support, support, pi / pi.sum(), qi / qi.sum())
                          for pi, qi in zip(p, q)]))
    ks = float(np.mean([ks_2samp(pi, qi).statistic for pi, qi in zip(p, q)]))
    return {"KL": float(kl), "MAE": mae, "MSE": mse, "RMSE": rmse,
            "SpearmanR": spearman, "Wasserstein": wass, "KSstat": ks}


# ---------------------------------------------------------------------------
# Batch transfer helper
# ---------------------------------------------------------------------------
def _batch_to_device(batch, device):
    bx, by, bxm, bym, bxt = batch
    return (bx.float().to(device), by.float().to(device), bxm.float().to(device),
            bym.float().to(device), bxt.float().to(device))


def _kl_loss(logp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """KLDivLoss(batchmean) over all (batch * pred_len) predicted rows."""
    c = logp.shape[-1]
    return F.kl_div(logp.reshape(-1, c), y.reshape(-1, c), reduction="batchmean")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: HiCHybrid, loader, device: torch.device,
             max_batches: Optional[int] = None, eval_seed: int = 1234) -> Dict[str, Any]:
    """Return mean KL (weighted per predicted row), full metrics and predictions.

    ProbAttention draws a random subset of keys during *training* and also when called
    with ``model.eval()`` (Informer's ProbAttention uses ``torch.randint`` which is not
    gated by ``self.training``).  To make validation/test numbers comparable across epochs
    and after checkpoint reload, evaluation runs with a fixed RNG seed and restores the
    caller's RNG state afterwards (training dropout / shuffling stay unaffected).
    """
    was_training = model.training
    model.eval()
    cpu_state = torch.random.get_rng_state()
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    cuda_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    kl_sum, n_rows = 0.0, 0
    logps, ys = [], []
    t0 = time.time()
    try:
        torch.manual_seed(int(eval_seed))
        if device.type == "mps":
            torch.mps.manual_seed(int(eval_seed))
        elif device.type == "cuda":
            torch.cuda.manual_seed_all(int(eval_seed))
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            bx, by, bxm, bym, bxt = _batch_to_device(batch, device)
            logp = model(bx, bxm, by, bym, bxt)
            y = by[:, -model.pred_len:, :]
            kl_sum += F.kl_div(logp.reshape(-1, logp.shape[-1]), y.reshape(-1, y.shape[-1]),
                               reduction="sum").item()
            n_rows += int(logp.shape[0] * logp.shape[1])
            logps.append(logp.reshape(-1, logp.shape[-1]).float().cpu().numpy())
            ys.append(y.reshape(-1, y.shape[-1]).float().cpu().numpy())
    finally:
        torch.random.set_rng_state(cpu_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if was_training:
            model.train()
    sec = time.time() - t0
    if n_rows == 0:
        return {"kl": float("nan"), "metrics": {}, "logp": np.zeros((0, 16), np.float32),
                "y": np.zeros((0, 16), np.float32), "n_rows": 0, "sec": sec}
    logp_all = np.concatenate(logps, axis=0)
    y_all = np.concatenate(ys, axis=0)
    metrics = compute_metrics_from_logp(logp_all, y_all)
    # use the accumulated learning-objective KL (mean per predicted row) as primary number
    metrics["KL_batchmean_rows"] = float(kl_sum / n_rows)
    return {"kl": float(kl_sum / n_rows), "metrics": metrics, "logp": logp_all, "y": y_all,
            "n_rows": n_rows, "sec": sec}


# ---------------------------------------------------------------------------
# Optimizer / scheduler
# ---------------------------------------------------------------------------
def build_optimizer(model: HiCHybrid, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))


def build_scheduler(optimizer, cfg: Dict[str, Any], steps_per_epoch: int):
    """Returns (scheduler_or_None, per_step: bool)."""
    kind = str(cfg["lr_schedule"]).lower()
    epochs = int(cfg["epochs"])
    total_steps = max(1, steps_per_epoch * epochs)
    lr = float(cfg["lr"])
    if kind == "constant":
        return None, False
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=float(cfg["step_gamma"])), False
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=lr * float(cfg["min_lr_ratio"])), False
    if kind == "warmup_cosine":
        warmup_steps = max(1, int(float(cfg["warmup_ratio"]) * total_steps))
        min_ratio = float(cfg["min_lr_ratio"])

        def lam(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            prog = min(1.0, max(0.0, prog))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lam), True
    raise ValueError(f"Unknown lr_schedule {kind!r}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _move_optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


def train_one_epoch(model: HiCHybrid, loader, optimizer, scheduler, device: torch.device,
                    cfg: Dict[str, Any], log: Logger, epoch: int) -> Dict[str, Any]:
    model.train()
    max_steps = cfg.get("max_steps_per_epoch")
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    last_grad_norm = float("nan")
    t_epoch = time.time()
    t_data = 0.0
    t_last = time.time()
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        t_b0 = time.time()
        bx, by, bxm, bym, bxt = _batch_to_device(batch, device)
        t_data += time.time() - t_b0

        logp = model(bx, bxm, by, bym, bxt)          # [B, pred_len, 16] log-probs
        y = by[:, -model.pred_len:, :]
        loss = _kl_loss(logp, y)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise TrainingDiverged(f"non-finite training loss ({loss_val}) at epoch {epoch+1} step {step+1}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"] not in (None, 0, 0.0):
            last_grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(cfg["grad_clip"])))
        else:
            sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    sq += float(p.grad.detach().pow(2).sum().item())
            last_grad_norm = math.sqrt(sq)
        optimizer.step()
        if scheduler is not None and getattr(scheduler, "_hich_per_step", False):
            scheduler.step()

        rows = int(logp.shape[0] * logp.shape[1])
        loss_sum += float(loss.detach().item()) * rows
        n_rows += rows
        n_steps += 1

        if cfg["log_every"] and ((step + 1) % int(cfg["log_every"]) == 0 or step == 0):
            now = time.time()
            ms = 1000.0 * (now - t_last) / max(1, (1 if step == 0 else int(cfg["log_every"])))
            t_last = now
            lr_now = optimizer.param_groups[0]["lr"]
            m = mem_stats(device)
            mem_s = f" mps_alloc={m.get('mps_allocated_mb', 'n/a')}MB mps_drv={m.get('mps_driver_mb', 'n/a')}MB" \
                if "mps_allocated_mb" in m else ""
            log(f"  epoch {epoch+1} step {step+1}/{len(loader)} loss={loss_val:.5f} lr={lr_now:.3e} "
                f"grad_norm={last_grad_norm:.3f} {ms:.1f} ms/step rss={m['rss_mb']:.0f}MB{mem_s}")
            t_last = now
    if scheduler is not None and not getattr(scheduler, "_hich_per_step", False):
        scheduler.step()
    sec = time.time() - t_epoch
    return {
        "train_kl": float(loss_sum / n_rows) if n_rows else float("nan"),
        "steps": n_steps,
        "rows": n_rows,
        "epoch_sec": sec,
        "sec_per_step": sec / max(1, n_steps),
        "ms_per_step": 1000.0 * sec / max(1, n_steps),
        "data_sec": t_data,
        "last_grad_norm": last_grad_norm,
        "final_lr": optimizer.param_groups[0]["lr"],
        **{f"mem_{k}": v for k, v in mem_stats(device).items()},
    }


def _save_checkpoint(path: str, model: HiCHybrid, cfg: Dict[str, Any], meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, type(None), dict))},
        "meta": meta,
        "format_version": 1,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, device: Optional[torch.device] = None) -> Tuple[HiCHybrid, Dict[str, Any]]:
    """Rebuild a HiCHybrid from a checkpoint written by ``_save_checkpoint``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["cfg"]
    meta = payload.get("meta", {})
    teacher = None
    if cfg.get("decoding_mode") == "lstm-teacher":
        teacher, _ = load_teacher(cfg["teacher_ckpt"], cfg.get("teacher_hidden"), cfg.get("teacher_layers"),
                                  hparams_json=cfg.get("teacher_hparams_json"), device=None)
    kw = {k: cfg[k] for k in _MODEL_KEYS if k in cfg}
    extra = meta.get("model_extra", {})
    model = HiCHybrid(**kw, teacher=teacher, padding_mode=int(extra.get("padding_mode", 0)))
    model.rt2_idx = extra.get("rt2_idx", None)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if device is not None:
        model.to(device)
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# Run record helpers
# ---------------------------------------------------------------------------
def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def _jsonable_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(cfg, default=str))


def make_run_json(cfg: Dict[str, Any], *, status: str, env: Dict[str, Any], data_meta: Dict[str, Any],
                  model_info: Dict[str, Any], git: Dict[str, Any], history: List[Dict[str, Any]],
                  metrics: Dict[str, Any], artifacts: Dict[str, Any], duration: Optional[float],
                  hardware: Dict[str, Any], conclusion: str = "") -> Dict[str, Any]:
    objective = cfg.get("objective") or (
        f"Train HiCHybrid (Informer enc_in={cfg['enc_in']}, dec_in=16, c_out=16; decoding_mode="
        f"{cfg['decoding_mode']}) for {cfg['cell']} with frozen Soffritto teacher; "
        f"evaluate KL on val chroms {cfg['val_chroms']} / test chroms {cfg['test_chroms']}.")
    return {
        "run_id": cfg["run_id"],
        "created_at": now_iso(),
        "owner_agent": "ml-trainer",
        "objective": objective,
        "status": status,
        "model": model_info,
        "dataset": {
            "name": os.path.basename(cfg["data_csv"]),
            "version_or_hash": data_meta.get("csv_sha256"),
            "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
            "rows": data_meta.get("csv_rows"),
            "num_windows": {k: v.get("num_windows") for k, v in data_meta.get("splits", {}).items()},
        },
        "seed": cfg["seed"],
        "code": {"git_commit": git.get("git_commit"), "dirty": git.get("dirty"),
                 "branch": git.get("branch"),
                 "entrypoint": "transofritto/hic_hybrid/train_hic_hybrid.py"},
        "environment": env,
        "hyperparameters": _jsonable_cfg(cfg),
        "metrics": metrics,
        "history": history,
        "eval_protocol": (
            f"Train on chroms {cfg['train_chroms']}; early-stop on val KL (chroms {cfg['val_chroms']}); "
            f"report on val and test (chroms {cfg['test_chroms']}). Objective = KLDivLoss(batchmean) "
            f"between model LogSoftmax outputs [B,pred_len,16] and target probabilities "
            f"[B,pred_len,16]. Metrics on flattened predicted future bins: KL, MAE, MSE, RMSE, "
            f"mean per-row Spearman, Wasserstein, KS. Windows never cross chromosome boundaries; "
            f"scalers fit on train chroms only; teacher inputs are "
            f"{cfg['teacher_scaling']} (fixed 9-col order)."),
        "artifacts": artifacts,
        "hardware": hardware,
        "duration_seconds": duration,
        "cost_note": "local Apple M3 8-core / 16 GB unified memory; no cloud cost",
        "parent_run": None,
        "tags": list(cfg.get("tags") or []) + [cfg["cell"], cfg["decoding_mode"]],
        "conclusion": conclusion,
    }


def _write_notes(exp_dir: str, run_json: Dict[str, Any], cfg: Dict[str, Any], log_rel: str) -> None:
    rj = run_json
    lines = [f"# Run {rj['run_id']}", "",
             f"- **created_at:** {rj['created_at']}",
             f"- **owner:** {rj['owner_agent']}",
             f"- **status:** {rj['status']}",
             f"- **objective:** {rj['objective']}", "",
             "## What was run", "",
             f"- cell: {cfg['cell']}, data_csv: `{cfg['data_csv']}` (sha256 `{rj['dataset']['version_or_hash']}`)",
             f"- split: train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
             f"- selected_cols ({len(cfg['selected_cols'])}): {cfg['selected_cols']}",
             f"- decoding_mode: `{cfg['decoding_mode']}`; teacher: `{cfg.get('teacher_ckpt')}` "
             f"(hidden={cfg.get('teacher_hidden')}, layers={cfg.get('teacher_layers')})",
             f"- teacher_scaling: `{cfg['teacher_scaling']}`",
             f"- seq_len={cfg['seq_len']} label_len={cfg['label_len']} pred_len={cfg['pred_len']}; "
             f"d_model={cfg['d_model']} n_heads={cfg['n_heads']} e_layers={cfg['e_layers']} "
             f"d_layers={cfg['d_layers']} d_ff={cfg['d_ff']} dropout={cfg['dropout']} "
             f"attn={cfg['attn']} factor={cfg['factor']} activation={cfg['activation']}",
             f"- optimizer: AdamW lr={cfg['lr']} wd={cfg['weight_decay']} schedule={cfg['lr_schedule']} "
             f"grad_clip={cfg['grad_clip']}; batch_size={cfg['batch_size']} epochs={cfg['epochs']} "
             f"patience={cfg['patience']} seed={cfg['seed']}",
             f"- device: {rj['hardware'].get('device')} ({rj['hardware'].get('device_name', '')})",
             f"- code: commit {rj['code'].get('git_commit')} branch {rj['code'].get('branch')} dirty={rj['code'].get('dirty')}",
             f"- log: `{log_rel}`", ""]
    hist = rj.get("history") or []
    if hist:
        lines += ["## Training history", "",
                  "| epoch | train KL | val KL | val Spearman | epoch sec | ms/step | mps alloc MB | peak RSS MB |",
                  "|---|---|---|---|---|---|---|---|"]
        for h in hist:
            vm = h.get("val_metrics") or {}
            lines.append(
                f"| {h.get('epoch')} | {h.get('train_kl', float('nan')):.5f} | {h.get('val_kl', float('nan')):.5f} | "
                f"{(vm.get('SpearmanR', float('nan')) if vm else float('nan')):.4f} | "
                f"{h.get('epoch_sec', float('nan')):.1f} | {h.get('ms_per_step', float('nan')):.1f} | "
                f"{h.get('mem_mps_allocated_mb', float('nan'))} | {h.get('mem_peak_rss_mb', float('nan'))} |")
        lines.append("")
    m = rj.get("metrics") or {}
    if m:
        lines += ["## Final metrics", "", "```json", json.dumps(m, indent=2, default=str), "```", ""]
    lines += ["## Artifacts", "", "```json", json.dumps(rj.get("artifacts", {}), indent=2, default=str), "```", ""]
    lines += ["## Notes / caveats", "", cfg.get("notes") or "(none)", "",
              "## Conclusion", "", rj.get("conclusion") or "(pending)", ""]
    with open(os.path.join(exp_dir, "notes.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main entry: run_training
# ---------------------------------------------------------------------------
def run_training(overrides: Dict[str, Any],
                 epoch_hook: Optional[Callable[[int, Dict[str, Any]], None]] = None,
                 log: Optional[Logger] = None,
                 write_record: Optional[bool] = None) -> Dict[str, Any]:
    """Train one HiCHybrid run.

    ``epoch_hook(epoch_idx, epoch_record)`` is called after each validation pass (used by
    Optuna for intermediate reporting / pruning; may raise optuna.TrialPruned to stop).
    Returns a result dict with keys: status, run_id, run_dir, best_val_kl, best_epoch,
    history, val_metrics, test_metrics, config, ...
    """
    t_start = time.time()
    cfg = resolve_cfg(overrides)
    if write_record is not None:
        cfg["write_record"] = bool(write_record)
    run_id, run_dir, exp_dir = cfg["run_id"], cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(exp_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")
    if log is None:
        log = Logger(log_path, prefix=f"[{run_id}]")
    else:
        log.log_path = log_path

    device = select_device(cfg["device"])
    set_seed(int(cfg["seed"]))
    git = git_info()
    env = environment_info(device)
    log(f"=== START run_id={run_id} cell={cfg['cell']} device={device} ===")
    log(f"data_csv={cfg['data_csv']} teacher_ckpt={cfg.get('teacher_ckpt')} decoding_mode={cfg['decoding_mode']}")
    log(f"config: seq_len={cfg['seq_len']} label_len={cfg['label_len']} pred_len={cfg['pred_len']} "
        f"enc_in={cfg['enc_in']} d_model={cfg['d_model']} n_heads={cfg['n_heads']} e_layers={cfg['e_layers']} "
        f"d_layers={cfg['d_layers']} d_ff={cfg['d_ff']} dropout={cfg['dropout']} attn={cfg['attn']} "
        f"lr={cfg['lr']} wd={cfg['weight_decay']} batch={cfg['batch_size']} epochs={cfg['epochs']} "
        f"patience={cfg['patience']} seed={cfg['seed']} sched={cfg['lr_schedule']}")
    log(f"system memory: {system_memory_info()}")

    # write resolved config early (reproducibility even if the run crashes)
    _write_json(os.path.join(run_dir, "config.json"), _jsonable_cfg(cfg))
    _write_json(os.path.join(exp_dir, "config", "resolved_config.json"), _jsonable_cfg(cfg))

    history: List[Dict[str, Any]] = []
    artifacts: Dict[str, Any] = {"checkpoints": [], "figures": [], "reports": []}
    model_info: Dict[str, Any] = {}
    data_meta: Dict[str, Any] = {}
    hardware: Dict[str, Any] = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                                "peak_memory": ""}
    result: Dict[str, Any] = {"run_id": run_id, "run_dir": run_dir, "exp_dir": exp_dir, "status": "running"}
    best_val = float("inf")
    best_epoch = -1

    try:
        # ---------------- data ----------------
        datasets, data_meta = build_datasets(
            cfg["data_csv"], train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
            test_chroms=cfg["test_chroms"], selected_cols=cfg["selected_cols"],
            teacher_cols=cfg["teacher_cols"], target_cols=TARGET_COLS,
            seq_len=cfg["seq_len"], label_len=cfg["label_len"], pred_len=cfg["pred_len"],
            scale_x=cfg["scale_x"], teacher_scaling=cfg["teacher_scaling"],
            allow_missing_hic=cfg["allow_missing_hic"], verbose=False)
        for sp in ("train", "val"):
            if sp not in datasets:
                raise ValueError(f"Dataset split '{sp}' is empty (check chrom lists vs CSV)")
        if "test" not in datasets:
            log("[warn] test split empty; test evaluation will be skipped")
        log("data: " + json.dumps({k: {"rows": v["rows_in_split"], "windows": v["num_windows"]}
                                   for k, v in data_meta["splits"].items()}))
        log(f"data: selected_cols={data_meta['selected_cols']} rt2_idx={data_meta['rt2_idx']} "
            f"teacher_scaling={cfg['teacher_scaling']}")
        loaders = build_dataloaders(datasets, batch_size=int(cfg["batch_size"]),
                                    num_workers=int(cfg["num_workers"]), seed=int(cfg["seed"]))
        _write_json(os.path.join(run_dir, "scaler_stats.json"),
                    {"scaler_x": data_meta["scaler_x"], "scaler_teacher": data_meta["scaler_teacher"],
                     "selected_cols": data_meta["selected_cols"], "teacher_cols": data_meta["teacher_cols"],
                     "date_min": data_meta["date_min"], "date_max": data_meta["date_max"]})
        _write_json(os.path.join(run_dir, "data_meta.json"),
                    {k: v for k, v in data_meta.items() if k not in ("scaler_x", "scaler_teacher")})

        # ---------------- model ----------------
        teacher, teacher_info = None, None
        if cfg["decoding_mode"] == "lstm-teacher":
            teacher, teacher_info = load_teacher(cfg["teacher_ckpt"], cfg["teacher_hidden"],
                                                 cfg["teacher_layers"],
                                                 hparams_json=cfg.get("teacher_hparams_json"), device=None)
            log(f"teacher loaded: hidden={teacher_info['hidden_dim']} layers={teacher_info['num_layers']} "
                f"params={teacher_info['n_params']} ckpt={teacher_info['ckpt_path']}")
        kw = {k: cfg[k] for k in _MODEL_KEYS}
        model = HiCHybrid(**kw, teacher=teacher)
        model.rt2_idx = data_meta.get("rt2_idx")
        model.to(device)
        nparams = model.num_parameters()
        model_info = {"name": f"HiCHybrid(Informer+{cfg['decoding_mode']})", "params_total": nparams["total"],
                      "params_trainable": nparams["trainable"], "teacher": teacher_info}
        log(f"model: {model_info['name']} total_params={nparams['total']} trainable={nparams['trainable']} "
            f"enc_in={cfg['enc_in']} dec_in={cfg['dec_in']} c_out={cfg['c_out']}")

        optimizer = build_optimizer(model, cfg)
        steps_per_epoch = len(loaders["train"]) if cfg["max_steps_per_epoch"] is None else \
            min(len(loaders["train"]), int(cfg["max_steps_per_epoch"]))
        scheduler, per_step = build_scheduler(optimizer, cfg, max(1, steps_per_epoch))
        if scheduler is not None:
            scheduler._hich_per_step = per_step

        best_ckpt = os.path.join(run_dir, "best_model.pth")
        last_ckpt = os.path.join(run_dir, "last_model.pth")
        no_improve = 0
        epochs = int(cfg["epochs"])
        for epoch in range(epochs):
            ep = train_one_epoch(model, loaders["train"], optimizer, scheduler, device, cfg, log, epoch)
            val = evaluate(model, loaders["val"], device, max_batches=cfg.get("max_val_batches"),
                           eval_seed=int(cfg["seed"]) * 10 + 1)
            rec: Dict[str, Any] = {
                "epoch": epoch + 1,
                "train_kl": ep["train_kl"],
                "val_kl": val["kl"],
                "val_metrics": val["metrics"],
                "steps": ep["steps"],
                "epoch_sec": ep["epoch_sec"],
                "sec_per_step": ep["sec_per_step"],
                "ms_per_step": ep["ms_per_step"],
                "final_lr": ep["final_lr"],
                "last_grad_norm": ep["last_grad_norm"],
                **{f"mem_{k}": v for k, v in ep.items() if k.startswith("mem_")},
                "val_sec": val["sec"],
            }
            if not math.isfinite(val["kl"]):
                raise TrainingDiverged(f"non-finite validation KL at epoch {epoch+1}")
            if cfg["eval_test_each_epoch"] and "test" in loaders:
                te = evaluate(model, loaders["test"], device, max_batches=cfg.get("max_test_batches"),
                              eval_seed=int(cfg["seed"]) * 10 + 2)
                rec["test_kl"] = te["kl"]
            improved = val["kl"] < best_val - 1e-9
            if improved:
                best_val, best_epoch, no_improve = val["kl"], epoch + 1, 0
                _save_checkpoint(best_ckpt, model, cfg, {
                    "epoch": epoch + 1, "val_kl": val["kl"], "val_metrics": val["metrics"],
                    "model_extra": {"rt2_idx": data_meta.get("rt2_idx")},
                    "selected_cols": cfg["selected_cols"], "teacher_cols": cfg["teacher_cols"],
                    "scaler_x": data_meta["scaler_x"], "scaler_teacher": data_meta["scaler_teacher"],
                    "data_csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"]})
            else:
                no_improve += 1
            _save_checkpoint(last_ckpt, model, cfg, {
                "epoch": epoch + 1, "val_kl": val["kl"],
                "model_extra": {"rt2_idx": data_meta.get("rt2_idx")}})
            rec["improved"] = improved
            rec["best_val_kl"] = best_val
            history.append(rec)
            vm = val["metrics"]
            log(f"[epoch {epoch+1}/{epochs}] train_kl={ep['train_kl']:.5f} val_kl={val['kl']:.5f} "
                f"val_spearman={vm.get('SpearmanR', float('nan')):.4f} best={best_val:.5f}@{best_epoch} "
                f"time={ep['epoch_sec']:.1f}s ({ep['ms_per_step']:.1f} ms/step, {ep['steps']} steps) "
                f"lr={ep['final_lr']:.2e} mem={mem_stats(device)} improved={improved}")
            if epoch_hook is not None:
                epoch_hook(epoch, dict(rec))
            if no_improve >= int(cfg["patience"]):
                log(f"early stopping: no val improvement for {no_improve} epochs (patience={cfg['patience']})")
                break

        # ---------------- final evaluation with the best checkpoint ----------------
        log(f"loading best checkpoint {best_ckpt} (epoch {best_epoch}, val_kl={best_val:.5f}) for final eval")
        best_model, payload = load_checkpoint(best_ckpt, device=device)
        best_model.rt2_idx = data_meta.get("rt2_idx")
        val_eval = evaluate(best_model, loaders["val"], device, max_batches=cfg.get("max_val_batches"),
                            eval_seed=int(cfg["seed"]) * 10 + 1)
        test_eval = None
        if "test" in loaders:
            test_eval = evaluate(best_model, loaders["test"], device, max_batches=cfg.get("max_test_batches"),
                                 eval_seed=int(cfg["seed"]) * 10 + 2)
        final_metrics: Dict[str, Any] = {
            "best_val_kl": best_val,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "val": val_eval["metrics"],
            "val_reload_check_abs_delta": abs(val_eval["kl"] - best_val),
        }
        if test_eval is not None:
            final_metrics["test"] = test_eval["metrics"]
            np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"),
                                logp=test_eval["logp"].astype(np.float32),
                                y=test_eval["y"].astype(np.float32),
                                target_row_indices=datasets["test"].target_row_indices())
            artifacts["reports"].append(os.path.join(run_dir, "test_predictions.npz"))
        test_str = ""
        if test_eval is not None:
            tm = test_eval["metrics"]
            test_str = (f" | TEST KL={tm['KL']:.5f} MAE={tm['MAE']:.5f} Spearman={tm['SpearmanR']:.4f} "
                        f"Wasserstein={tm['Wasserstein']:.4f} KS={tm['KSstat']:.4f}")
        log(f"FINAL best_val_kl={best_val:.5f}@epoch{best_epoch} val_spearman={val_eval['metrics'].get('SpearmanR', float('nan')):.4f}"
            + test_str)

        artifacts["checkpoints"] = [best_ckpt, last_ckpt]
        artifacts["reports"] += [os.path.join(run_dir, "config.json"), os.path.join(run_dir, "train.log"),
                                 os.path.join(run_dir, "scaler_stats.json")]
        # drop temporary last checkpoint? keep it (cheap) — useful to resume/inspect
        hardware["peak_memory"] = (f"peak RSS {_peak_rss_mb():.0f} MB; "
                                   f"mps_driver_allocated at epoch end "
                                   f"{history[-1].get('mem_mps_driver_mb', 'n/a')} MB"
                                   if device.type == "mps" else f"peak RSS {_peak_rss_mb():.0f} MB")
        duration = time.time() - t_start
        conclusion = (f"Best val KL {best_val:.5f} at epoch {best_epoch}; "
                      + (f"test KL {test_eval['metrics']['KL']:.5f}, test Spearman {test_eval['metrics']['SpearmanR']:.4f}."
                         if test_eval is not None else "no test split evaluated."))
        cfg_final = dict(cfg)
        _write_json(os.path.join(run_dir, "metrics.json"),
                    {"final": final_metrics, "history": history,
                     "duration_seconds": duration,
                     "hardware": hardware, "model": model_info, "teacher": teacher_info})
        result.update({"status": "completed", "best_val_kl": best_val, "best_epoch": best_epoch,
                       "history": history, "val_metrics": val_eval["metrics"],
                       "test_metrics": test_eval["metrics"] if test_eval is not None else None,
                       "model_info": model_info, "teacher_info": teacher_info,
                       "duration_seconds": duration, "config": cfg_final,
                       "artifacts": artifacts})
        if cfg["write_record"]:
            rj = make_run_json(cfg_final, status="completed", env=env, data_meta=data_meta,
                               model_info=model_info, git=git, history=history, metrics=final_metrics,
                               artifacts=artifacts, duration=duration, hardware=hardware,
                               conclusion=conclusion)
            _write_json(os.path.join(exp_dir, "run.json"), rj)
            _write_json(os.path.join(run_dir, "run.json"), rj)
            _write_notes(exp_dir, rj, cfg_final, os.path.join(run_dir, "train.log"))
        log(f"=== DONE run_id={run_id} status=completed duration={duration:.1f}s ===")
        return result

    except BaseException as e:  # noqa: BLE001 - record failures (incl. KeyboardInterrupt / TrialPruned) honestly
        try:
            import optuna
            pruned_types: Tuple[type, ...] = (optuna.TrialPruned,)
        except Exception:  # pragma: no cover
            pruned_types = ()
        is_pruned = bool(pruned_types) and isinstance(e, pruned_types)
        status = "pruned" if is_pruned else ("failed" if not isinstance(e, KeyboardInterrupt) else "aborted")
        duration = time.time() - t_start
        log(f"=== STOP run_id={run_id} status={status} duration={duration:.1f}s error={type(e).__name__}: {e} ===")
        if status == "failed":
            log(traceback.format_exc())
        if cfg["write_record"]:
            try:
                rj = make_run_json(cfg, status=("failed" if status == "pruned" else status), env=env,
                                   data_meta=data_meta, model_info=model_info, git=git, history=history,
                                   metrics={"best_val_kl": best_val if math.isfinite(best_val) else None,
                                            "best_epoch": best_epoch},
                                   artifacts=artifacts, duration=duration, hardware=hardware,
                                   conclusion=f"Run ended with status {status}: {type(e).__name__}: {e}")
                _write_json(os.path.join(exp_dir, "run.json"), rj)
                _write_json(os.path.join(run_dir, "run.json"), rj)
                _write_notes(exp_dir, rj, cfg, os.path.join(run_dir, "train.log"))
            except Exception as rec_e:  # pragma: no cover
                log(f"[warn] could not write failure record: {rec_e}")
        result.update({"status": status, "error": f"{type(e).__name__}: {e}", "history": history,
                       "best_val_kl": best_val if math.isfinite(best_val) else None,
                       "best_epoch": best_epoch, "duration_seconds": duration})
        if is_pruned:
            raise
        if isinstance(e, KeyboardInterrupt):
            raise
        # return the failed result (callers decide whether to raise)
        result["exception"] = e
        return result
