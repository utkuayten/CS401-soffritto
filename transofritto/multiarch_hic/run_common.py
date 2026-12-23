"""Shared training/evaluation helpers for ``train_multiarch.py`` (windowed + Soffritto paths)."""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.exp import (Logger, environment_info, git_info, mem_stats,
                                         now_iso, select_device, set_seed, system_memory_info)

from .metrics import compute_metrics_from_logp, kl_loss


# ---------------------------------------------------------------------------
# TrainingDiverged
# ---------------------------------------------------------------------------
class TrainingDiverged(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
def make_scheduler(optimizer, cfg: Dict[str, Any], steps_per_epoch: int):
    """Returns (scheduler_or_None, per_step: bool). Same semantics as hic_hybrid.exp."""
    kind = str(cfg["lr_schedule"]).lower()
    epochs = int(cfg["epochs"])
    total_steps = max(1, int(steps_per_epoch) * epochs)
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
# Windowed models: train / eval
# ---------------------------------------------------------------------------
def train_one_epoch_windowed(model, loader, optimizer, scheduler, sched_per_step: bool,
                             device: torch.device, cfg: Dict[str, Any], log: Logger,
                             epoch: int) -> Dict[str, Any]:
    model.train()
    max_steps = cfg.get("max_steps_per_epoch")
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    grad_norm = float("nan")
    t_epoch = time.time()
    t_last = time.time()
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= int(max_steps):
            break
        bx, by, bxm, bym, bxt = [t.float().to(device) for t in batch]
        logp = model(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=bym)   # [B, 1, 16]
        y = by[:, -model.pred_len:, :]
        loss = kl_loss(logp, y)
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise TrainingDiverged(f"non-finite training loss ({loss_val}) at epoch {epoch+1} step {step+1}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"] not in (None, 0, 0.0):
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(cfg["grad_clip"])))
        optimizer.step()
        if scheduler is not None and sched_per_step:
            scheduler.step()

        rows = int(logp.shape[0] * logp.shape[1])
        loss_sum += loss_val * rows
        n_rows += rows
        n_steps += 1
        if cfg["log_every"] and ((step + 1) % int(cfg["log_every"]) == 0 or step == 0):
            now = time.time()
            ms = 1000.0 * (now - t_last) / max(1, (1 if step == 0 else int(cfg["log_every"])))
            m = mem_stats(device)
            log(f"  epoch {epoch+1} step {step+1}/{len(loader)} loss={loss_val:.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e} grad_norm={grad_norm:.3f} {ms:.1f} ms/step "
                f"rss={m['rss_mb']:.0f}MB" + (f" mps_alloc={m['mps_allocated_mb']:.0f}MB" if "mps_allocated_mb" in m else ""))
            t_last = now
    if scheduler is not None and not sched_per_step:
        scheduler.step()
    sec = time.time() - t_epoch
    return {
        "train_kl": float(loss_sum / n_rows) if n_rows else float("nan"),
        "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
        "sec_per_step": sec / max(1, n_steps), "ms_per_step": 1000.0 * sec / max(1, n_steps),
        "last_grad_norm": grad_norm, "final_lr": optimizer.param_groups[0]["lr"],
        **{f"mem_{k}": v for k, v in mem_stats(device).items()},
    }


@torch.no_grad()
def evaluate_windowed(model, loader, device: torch.device,
                      max_batches: Optional[int] = None,
                      compute_metrics: bool = True) -> Dict[str, Any]:
    """Accumulated per-row KL objective + (optional) hic_hybrid metrics + predictions.

    ``compute_metrics=False`` skips the scipy-based metrics (Spearman/Wasserstein/KS on every
    predicted row) and only accumulates the selection KL — used for the per-epoch validation
    pass; the full metrics are computed once on the reloaded best checkpoint at the end.
    """
    was_training = model.training
    model.eval()
    kl_sum, n_rows = 0.0, 0
    logps, ys = [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= int(max_batches):
            break
        bx, by, bxm, bym, bxt = [t.float().to(device) for t in batch]
        logp = model(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=bym)
        y = by[:, -model.pred_len:, :]
        kl_sum += F.kl_div(logp.reshape(-1, 16), y.reshape(-1, 16), reduction="sum").item()
        n_rows += int(logp.shape[0] * logp.shape[1])
        if compute_metrics:
            logps.append(logp.reshape(-1, 16).float().cpu().numpy())
            ys.append(y.reshape(-1, 16).float().cpu().numpy())
    if was_training:
        model.train()
    sec = time.time() - t0
    if n_rows == 0:
        return {"kl": float("nan"), "metrics": {}, "logp": np.zeros((0, 16), np.float32),
                "y": np.zeros((0, 16), np.float32), "n_rows": 0, "sec": sec}
    if not compute_metrics:
        kl = float(kl_sum / n_rows)
        return {"kl": kl, "metrics": {"KL": kl, "KL_batchmean_rows": kl},
                "logp": np.zeros((0, 16), np.float32), "y": np.zeros((0, 16), np.float32),
                "n_rows": n_rows, "sec": sec}
    logp_all = np.concatenate(logps, axis=0)
    y_all = np.concatenate(ys, axis=0)
    metrics = compute_metrics_from_logp(logp_all, y_all)
    metrics["KL_batchmean_rows"] = float(kl_sum / n_rows)
    return {"kl": float(kl_sum / n_rows), "metrics": metrics, "logp": logp_all, "y": y_all,
            "n_rows": n_rows, "sec": sec}


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, model: torch.nn.Module, cfg: Dict[str, Any], meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": json.loads(json.dumps(cfg, default=str)),
        "meta": meta,
        "format_version": 1,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_model_state(path: str) -> Dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Soffritto: full-chromosome training/evaluation
# ---------------------------------------------------------------------------
def train_one_epoch_soffritto(model, train_arrays: Dict[int, Dict[str, np.ndarray]],
                              optimizer, device: torch.device, cfg: Dict[str, Any],
                              log: Logger, epoch: int, seed: int = 0) -> Dict[str, Any]:
    """One pass over the training chromosomes in random chromosome order.

    Exact Soffritto semantics (``repo/soffritto/train_intra_cell_line.py``):
      * one chromosome at a time, rows in genomic order, chunks of ``batch_size`` bins;
      * the BiLSTM hidden state is carried across consecutive chunks of the same chromosome
        (detached between chunks: truncated BPTT) and reset to zeros at every chromosome;
      * every chunk is an unbatched sequence of length ``batch_size`` (the LSTM sees
        ``batch_first=True`` with batch 1 = the original unbatched 2-D forward);
      * loss = KLDivLoss(batchmean) between the chunk's 16-class log-probs and target probs;
      * one AdamW step per chunk.
    """
    model.train()
    chunk_len = int(cfg["batch_size"])
    max_chunks = cfg.get("max_chunks_per_epoch")
    rng = random.Random(int(seed) * 100003 + int(epoch))
    chroms = list(train_arrays.keys())
    rng.shuffle(chroms)
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    grad_norm = float("nan")
    t_epoch = time.time()
    t_last = time.time()
    for chrom in chroms:
        if max_chunks is not None and n_steps >= int(max_chunks):
            break
        X = train_arrays[chrom]["X"]           # [L, n_features] float32 (train-chrom z-scored)
        Y = train_arrays[chrom]["Y"]           # [L, 16] float32 targets
        L = int(X.shape[0])
        hx = model.init_hidden(1, device=device)   # [(2*num_layers, 1, hidden), ...] zeros
        for s in range(0, L, chunk_len):
            if max_chunks is not None and n_steps >= int(max_chunks):
                break
            e = min(L, s + chunk_len)
            if e - s < 2:                      # skip a 1-bin tail (cannot form a chunk)
                continue
            xb = torch.from_numpy(X[s:e]).unsqueeze(0).to(device)     # [1, t, nf]
            yb = torch.from_numpy(Y[s:e]).unsqueeze(0).to(device)     # [1, t, 16]
            logp, hx = model.forward_with_state(xb, hx)               # [1, t, 16]
            loss = kl_loss(logp, yb)
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise TrainingDiverged(f"non-finite Soffritto loss ({loss_val}) epoch {epoch+1} chrom {chrom} chunk {s}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"] not in (None, 0, 0.0):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"])))
            optimizer.step()
            hx = (hx[0].detach(), hx[1].detach())     # truncated BPTT: carry, detach
            t = e - s
            loss_sum += loss_val * t
            n_rows += t
            n_steps += 1
            if cfg["log_every"] and (n_steps % int(cfg["log_every"]) == 0):
                now = time.time()
                ms = 1000.0 * (now - t_last) / int(cfg["log_every"])
                m = mem_stats(device)
                log(f"  epoch {epoch+1} chunk {n_steps} chrom {chrom} loss={loss_val:.5f} "
                    f"grad_norm={grad_norm:.3f} {ms:.1f} ms/step rss={m['rss_mb']:.0f}MB")
                t_last = now
    sec = time.time() - t_epoch
    return {
        "train_kl": float(loss_sum / n_rows) if n_rows else float("nan"),
        "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
        "sec_per_step": sec / max(1, n_steps), "ms_per_step": 1000.0 * sec / max(1, n_steps),
        "last_grad_norm": grad_norm, "final_lr": optimizer.param_groups[0]["lr"],
        **{f"mem_{k}": v for k, v in mem_stats(device).items()},
    }


@torch.no_grad()
def evaluate_soffritto_full_chrom(model, arrays_split: Dict[int, Dict[str, np.ndarray]],
                                  device: torch.device, seq_len: int = 32,
                                  pred_len: int = 1, compute_metrics: bool = True) -> Dict[str, Any]:
    """Full-chromosome forward (one sequence per chromosome, zero initial hidden) — the
    frozen-teacher validation / Soffritto prediction protocol.  Also computes
    "window_matched" metrics restricted to the rows the windowed models predict
    (rows ``[seq_len:]`` of each chromosome for pred_len=1).

    ``compute_metrics=False`` returns only the accumulated KL (fast; used per epoch for
    selection — the scipy metrics on all chromosome rows cost ~6 s per chromosome).
    """
    was_training = model.training
    model.eval()
    per_chrom: Dict[str, Any] = {}
    logps_all, ys_all, wm_logps, wm_ys = [], [], [], []
    kl_sum, n_rows = 0.0, 0
    klw_sum, nw_rows = 0.0, 0
    t0 = time.time()
    sl = slice(int(seq_len), None) if int(pred_len) == 1 else slice(None)
    for chrom in sorted(arrays_split.keys()):
        entry = arrays_split[chrom]
        X = torch.from_numpy(entry["X"][None]).float().to(device)      # [1, L, nf]
        logp_t = model(X)[0].float().cpu()                             # [L, 16]
        y = entry["Y"].astype(np.float32)
        kl = float(F.kl_div(logp_t, torch.from_numpy(y), reduction="batchmean").item())
        klw = float(F.kl_div(logp_t[sl], torch.from_numpy(y[sl]), reduction="batchmean").item())
        kl_sum += kl * len(y); n_rows += len(y)
        klw_sum += klw * len(y[sl]); nw_rows += len(y[sl])
        if not compute_metrics:
            per_chrom[str(int(chrom))] = {"rows": int(len(y)),
                                          "full": {"KL": kl, "KL_batchmean_rows": kl},
                                          "window_matched": {"KL": klw, "KL_batchmean_rows": klw}}
            continue
        logp = logp_t.numpy()
        m = compute_metrics_from_logp(logp, y.astype(np.float64))
        m["KL_batchmean_rows"] = kl
        mw = compute_metrics_from_logp(logp[sl], y[sl].astype(np.float64))
        mw["KL_batchmean_rows"] = klw
        per_chrom[str(int(chrom))] = {"rows": int(len(y)), "full": m, "window_matched": mw}
        logps_all.append(logp); ys_all.append(y.astype(np.float64))
        wm_logps.append(logp[sl]); wm_ys.append(y[sl].astype(np.float64))
    if was_training:
        model.train()
    if n_rows == 0:
        return {"kl": float("nan"), "metrics": {}, "window_matched_metrics": {}, "per_chrom": {},
                "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)), "n_rows": 0, "sec": 0.0,
                "window_matched_rows": 0}
    kl_mean = float(kl_sum / n_rows)
    if not compute_metrics:
        klw_mean = float(klw_sum / max(1, nw_rows))
        return {"kl": kl_mean,
                "metrics": {"KL": kl_mean, "KL_batchmean_rows": kl_mean},
                "window_matched_metrics": {"KL": klw_mean, "KL_batchmean_rows": klw_mean},
                "per_chrom": per_chrom, "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)),
                "n_rows": n_rows, "sec": time.time() - t0, "window_matched_rows": int(nw_rows)}
    logp_all = np.concatenate(logps_all); y_all = np.concatenate(ys_all)
    metrics = compute_metrics_from_logp(logp_all, y_all)
    metrics["KL_batchmean_rows"] = kl_mean
    wm_metrics = compute_metrics_from_logp(np.concatenate(wm_logps), np.concatenate(wm_ys))
    wm_metrics["KL_batchmean_rows"] = float(klw_sum / max(1, nw_rows))
    return {"kl": kl_mean, "metrics": metrics,
            "window_matched_metrics": wm_metrics, "per_chrom": per_chrom,
            "logp": logp_all, "y": y_all, "n_rows": n_rows, "sec": time.time() - t0,
            "window_matched_rows": int(nw_rows)}


# ---------------------------------------------------------------------------
# environment helper
# ---------------------------------------------------------------------------
def collect_env(device: torch.device) -> Dict[str, Any]:
    env = environment_info(device)
    env["created_at"] = now_iso()
    env["system_memory"] = system_memory_info()
    return env
