#!/usr/bin/env python
"""Teacher-stacked residual corrector — train / select on val chr6 / test chr9 once.

Honest protocol (identical to hic_hybrid / multiarch_hic):
  * train chromosomes 1..22 except 6 and 9; val = chr6; test = chr9;
  * scalers (features X and teacher columns T) fit on the training chromosomes only;
  * frozen H1 Soffritto teacher (hidden 64 / layers 4, 9 teacher cols, train-only z-score,
    full-chromosome forward, no grad) gives per-bin log-probs for every bin;
  * the residual corrector reads concat([teacher_logp, X]) (+/- local context halo k) and
    predicts delta; final logp = log_softmax(teacher_logp + delta);
  * loss = KLDiv(logp, target) batchmean + lam * mean_rows sum_c delta^2;
  * select / early-stop on val chr6 full-chromosome KL; the test chr9 split is built and
    evaluated ONCE at the end with the best-val checkpoint.

Examples::

    PYTHONPATH=repo /opt/anaconda3/envs/sago/bin/python \
        repo/transofritto/archzoo_hic/stack_train.py --n_features 9 --model_type conv \
        --context 16 --hidden 64 --layers 2 --lr 1e-3 --lam 0.01 --seed 42 \
        --run_id az_stack_conv_9f_s42

    # validation-only (no test split built; used for HPO)
    ... stack_train.py --val_only --n_features 10 ... --run_id az_stack_trial_x
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.exp import (Logger, git_info, mem_stats, now_iso, select_device,
                                         set_seed, system_memory_info, environment_info)
from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.multiarch_hic.data import DEFAULT_HIC_COL, HIC_COL_CHOICES, feature_cols
from transofritto.multiarch_hic.metrics import compute_metrics_from_logp
from transofritto.multiarch_hic.run_common import TrainingDiverged, collect_env

from transofritto.multiarch_hic.record import format_command
from .paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from .record import jsonable, write_experiment_record, write_json
from .stack_data import (N_CLASSES, SegmentIndex, build_stack_data, evaluate_stack_chrom,
                         kl_batchmean_np, load_stack_teacher, log_softmax_np)
from .stack_model import MODEL_TYPES, StackResidual, kl_rows

MODEL_INPUTS = ("stack", "features_only", "teacher_only")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--model_type", type=str, default="conv", choices=list(MODEL_TYPES))
    p.add_argument("--context", type=int, default=16, help="halo / local-context bins k per side")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--lam", type=float, default=1e-2, help="residual L2 penalty weight on delta")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seg_len", type=int, default=256, help="training segment length (bins)")
    p.add_argument("--seg_batch", type=int, default=16, help="segments per optimizer step")
    p.add_argument("--eval_len", type=int, default=1024, help="segment length for full-chrom eval")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--model_input", type=str, default="stack", choices=list(MODEL_INPUTS),
                   help="stack = [teacher_logp, X]; teacher_only = [teacher_logp]; "
                        "features_only = X only (no teacher; logits = model output)")
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--val_only", action="store_true",
                   help="no test split built; no test eval (HPO / ablations)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--teacher_hidden", type=int, default=None)
    p.add_argument("--teacher_layers", type=int, default=None)
    p.add_argument("--log_every", type=int, default=0,
                   help="0 = log nothing per step; >0 log every N steps")
    p.add_argument("--quiet_epochs", action="store_true", help="do not log a line per epoch")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=str(ARCHZOO_RUNS_DIR))
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--no_checkpoint", action="store_true", help="do not write best_model.pt")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    cell = a.cell
    data_csv = a.data_csv or default_data_csv(cell)
    seed = int(a.seed)
    run_id = a.run_id or f"az_stack_{a.model_input}_{a.model_type}_{a.n_features}f_s{seed}"
    run_dir = os.path.join(a.runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    nf = int(a.n_features)
    cfg: Dict[str, Any] = {
        "run_id": run_id, "cell": cell, "data_csv": os.path.abspath(data_csv),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "selected_cols": feature_cols(nf, a.hic_col),
        "train_chroms": [int(c) for c in a.train_chroms],
        "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": ([] if a.val_only else [int(c) for c in a.test_chroms]),
        "val_only": bool(a.val_only),
        "model_type": a.model_type, "context": int(a.context), "hidden": int(a.hidden),
        "layers": int(a.layers), "dropout": float(a.dropout),
        "lr": float(a.lr), "weight_decay": float(a.weight_decay), "lam": float(a.lam),
        "grad_clip": float(a.grad_clip),
        "seg_len": int(a.seg_len), "seg_batch": int(a.seg_batch), "eval_len": int(a.eval_len),
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "model_input": a.model_input,
        "teacher_ckpt": a.teacher_ckpt, "teacher_hidden": a.teacher_hidden,
        "teacher_layers": a.teacher_layers, "teacher_scaling": "standard",
        "seed": seed, "device": a.device, "log_every": int(a.log_every),
        "log_epochs": (not bool(a.quiet_epochs)),
        "run_id": run_id, "run_dir": run_dir, "exp_dir": exp_dir,
        "runs_root": a.runs_root, "exp_root": a.exp_root,
        "write_record": not a.no_record, "no_checkpoint": bool(a.no_checkpoint),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "protocol": ("honest: train chroms excl. val/test; scalers fit on train chroms only; "
                     "frozen teacher outputs only (no targets in forward); select/early-stop on "
                     "val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the "
                     "best-val checkpoint"),
    }
    return cfg


def model_in_channels(cfg: Dict[str, Any]) -> Tuple[int, int]:
    """Returns (in_ch, nf_used) for the residual model input assembly."""
    nf = int(cfg["n_features"])
    if cfg["model_input"] == "stack":
        return N_CLASSES + nf, nf
    if cfg["model_input"] == "features_only":
        return nf, nf
    return N_CLASSES, nf  # teacher_only


def select_inp(inp_chrom: np.ndarray, model_input: str, nf: int) -> np.ndarray:
    """Pick the model input columns from concat([teacher_logp(16), X(nf)])."""
    if model_input == "stack":
        return inp_chrom
    if model_input == "teacher_only":
        return np.ascontiguousarray(inp_chrom[:, :N_CLASSES])
    if model_input == "features_only":
        return np.ascontiguousarray(inp_chrom[:, N_CLASSES:N_CLASSES + nf])
    raise ValueError(model_input)


# ---------------------------------------------------------------------------
# Core fit (shared by HPO and final runs)
# ---------------------------------------------------------------------------
def fit_stack(cfg: Dict[str, Any], device: torch.device, log: Logger,
              data: Optional[Dict[str, Any]] = None, teacher: Any = None,
              log_prefix: str = "", epoch_callback: Optional[Any] = None) -> Dict[str, Any]:
    """Train the residual corrector; select/early-stop on val chr6 full-chrom KL."""
    t_start = time.time()
    nf = int(cfg["n_features"])
    if data is None:
        teacher_t = teacher or load_stack_teacher(cfg["cell"], device=device,
                                                  ckpt=cfg.get("teacher_ckpt"),
                                                  hidden=cfg.get("teacher_hidden"),
                                                  layers=cfg.get("teacher_layers"))[0]
        data = build_stack_data(cfg["data_csv"], n_features=nf,
                                hic_col=cfg.get("hic_col") or DEFAULT_HIC_COL,
                                train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
                                test_chroms=cfg["test_chroms"], teacher=teacher_t, device=device,
                                teacher_scaling=cfg["teacher_scaling"], verbose=True)
    in_ch, _ = model_in_channels(cfg)
    train_inp = {c: select_inp(v, cfg["model_input"], nf) for c, v in data["inp"]["train"].items()}
    val_inp = {c: select_inp(v, cfg["model_input"], nf) for c, v in data["inp"]["val"].items()}
    train_y = {c: data["arrays"]["train"][c]["Y"] for c in data["arrays"]["train"]}
    val_y = {c: data["arrays"]["val"][c]["Y"] for c in data["arrays"]["val"]}

    k = int(cfg["context"])
    if cfg["model_type"] == "bilstm" and k > int(cfg["seg_len"]) // 2:
        k = max(1, int(cfg["seg_len"]) // 2)

    model = StackResidual(in_ch=in_ch, model_type=cfg["model_type"], context=k,
                          hidden=int(cfg["hidden"]), layers=int(cfg["layers"]),
                          dropout=float(cfg["dropout"]), n_classes=N_CLASSES).to(device)
    k = int(model.context)          # authoritative halo (conv: layers * (context // layers))
    seg = SegmentIndex(train_inp, list(train_inp.keys()), T=int(cfg["seg_len"]), k=k)
    seg.bind_targets(train_y)
    params = model.num_params()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    rng = np.random.default_rng(int(cfg["seed"]) * 100003)
    log(f"{log_prefix}model: input={cfg['model_input']} type={cfg['model_type']} in_ch={in_ch} "
        f"ctx={k} hidden={cfg['hidden']} layers={cfg['layers']} dropout={cfg['dropout']} "
        f"params={params['params_total']} lr={cfg['lr']} wd={cfg['weight_decay']} lam={cfg['lam']} "
        f"seg_len={cfg['seg_len']} seg_batch={cfg['seg_batch']} segments={len(seg)} "
        f"steps/epoch={math.ceil(len(seg) / int(cfg['seg_batch']))}")

    val_chrom = int(cfg["val_chroms"][0])
    best_val = float("inf")
    best_epoch = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []
    bad_epochs = 0
    epochs_run = 0
    diverged: Optional[str] = None
    batch_size = int(cfg["seg_batch"])
    eval_len = int(cfg.get("eval_len", 1024))
    two_k = 2 * k

    for epoch in range(int(cfg["epochs"])):
        model.train()
        t_ep = time.time()
        order = rng.permutation(len(seg))
        kl_sum, reg_sum, nrows, nsteps = 0.0, 0.0, 0, 0
        for b0 in range(0, len(order), batch_size):
            idx = order[b0:b0 + batch_size]
            x, y, t, mask = seg.batch(idx, device)
            delta = model(x)                                   # [B, T, 16]
            if cfg["model_input"] == "features_only":
                logp = F.log_softmax(delta, dim=-1)
            else:
                logp = F.log_softmax(t + delta, dim=-1)
            per_row = kl_rows(logp, y) * mask                   # [B, T] masked
            n_valid = mask.sum().clamp(min=1.0)
            kl = per_row.sum() / n_valid
            if cfg["lam"] > 0:
                reg = ((delta ** 2).sum(dim=-1) * mask).sum() / n_valid
            else:
                reg = torch.zeros((), device=device)
            loss = kl + float(cfg["lam"]) * reg
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} step {nsteps}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"] not in (None, 0, 0.0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            kl_sum += float(kl.detach().item()) * float(n_valid.item())
            reg_sum += float(reg.detach().item()) * float(n_valid.item())
            nrows += int(n_valid.item())
            nsteps += 1
            if cfg["log_every"] and (nsteps % int(cfg["log_every"]) == 0):
                log(f"  epoch {epoch + 1} step {nsteps} kl={float(kl.detach()):.5f} "
                    f"reg={float(reg.detach()):.5f} delta_rms="
                    f"{float(delta.detach().pow(2).mean().sqrt()):.4f}")
        train_kl = kl_sum / max(1, nrows)
        train_reg = reg_sum / max(1, nrows)
        epoch_sec = time.time() - t_ep

        ev = evaluate_stack_chrom(model, val_inp[val_chrom], device, eval_len=eval_len)
        if cfg["model_input"] == "features_only":
            val_logp = ev["logp"]
        else:
            val_logp = ev["logp"]
        val_kl = kl_batchmean_np(val_logp, val_y[val_chrom])
        if not np.isfinite(val_kl):
            raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
        epochs_run = epoch + 1
        improved = val_kl < (best_val - float(cfg["min_delta"]))
        if improved:
            best_val, best_epoch = val_kl, epoch + 1
            bad_epochs = 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        ms = mem_stats(device)
        rec = {"epoch": epoch + 1, "train_kl": train_kl, "train_reg": train_reg,
               "val_kl": val_kl, "best_val_kl": best_val, "best_epoch": best_epoch,
               "epoch_sec": epoch_sec, "ms_per_step": 1000.0 * epoch_sec / max(1, nsteps),
               "steps": nsteps, "delta_rms_val": float(np.sqrt((ev["delta"] ** 2).mean())),
               "mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
               "mem_mps_driver_mb": ms.get("mps_driver_mb"), "mem_mps_alloc_mb": ms.get("mps_allocated_mb")}
        history.append(rec)
        if cfg.get("log_epochs", True):
            log(f"{log_prefix}epoch {epoch + 1}/{cfg['epochs']} train_kl={train_kl:.5f} "
                f"reg={train_reg:.5f} val_kl={val_kl:.5f} best={best_val:.5f}@{best_epoch} "
                f"ep_sec={epoch_sec:.2f} d_rms={rec['delta_rms_val']:.4f} "
                f"mps_drv={rec['mem_mps_driver_mb']}MB rss={rec['mem_rss_mb']}MB")
        if epoch_callback is not None:
            # may raise optuna.TrialPruned (propagates out of fit_stack)
            epoch_callback(epoch + 1, float(best_val))
        if bad_epochs >= int(cfg["patience"]):
            log(f"{log_prefix}early stop at epoch {epoch + 1} (no val improvement > "
                f"{cfg['min_delta']} for {cfg['patience']} epochs)")
            break

    return {"model": model, "best_state": best_state, "best_val_kl": float(best_val),
            "best_epoch": int(best_epoch), "epochs_run": int(epochs_run), "history": history,
            "params": params, "context": k, "in_ch": in_ch, "duration_train": time.time() - t_start,
            "data": data, "segment_count": len(seg)}


# ---------------------------------------------------------------------------
# Final run: fit, reload best, val + test (once), save artifacts + record
# ---------------------------------------------------------------------------
def run_final(cfg: Dict[str, Any], device: torch.device, log: Logger, command: str,
              data: Optional[Dict[str, Any]] = None, teacher: Any = None,
              teacher_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    t_start = time.time()
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    nf = int(cfg["n_features"])
    if teacher is None:
        teacher, teacher_info = load_stack_teacher(cfg["cell"], device=device,
                                                   ckpt=cfg.get("teacher_ckpt"),
                                                   hidden=cfg.get("teacher_hidden"),
                                                   layers=cfg.get("teacher_layers"))
    fit = fit_stack(cfg, device, log, data=data, teacher=teacher)
    data = fit["data"]
    hist = fit["history"]
    k = fit["context"]
    in_ch, _ = model_in_channels(cfg)

    best_path = os.path.join(run_dir, "best_model.pt")
    if not cfg.get("no_checkpoint"):
        payload = {"model_state_dict": fit["best_state"],
                   "cfg": jsonable(cfg), "meta": {"epoch": fit["best_epoch"],
                                                  "val_kl": fit["best_val_kl"]},
                   "format_version": 1}
        tmp = best_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, best_path)
    # reload best checkpoint strictly (verifies save/load)
    model_eval = StackResidual(in_ch=in_ch, model_type=cfg["model_type"], context=k,
                               hidden=int(cfg["hidden"]), layers=int(cfg["layers"]),
                               dropout=float(cfg["dropout"]), n_classes=N_CLASSES).to(device)
    if not cfg.get("no_checkpoint"):
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        model_eval.load_state_dict(payload["model_state_dict"], strict=True)
    else:
        model_eval.load_state_dict(fit["best_state"], strict=True)
    model_eval.eval()

    def _eval_split(split: str):
        per_chrom = {}
        logps, ys, idxs = [], [], []
        for c in sorted(data["arrays"][split].keys()):
            inp_c = select_inp(data["inp"][split][c], cfg["model_input"], nf)
            ev = evaluate_stack_chrom(model_eval, inp_c, device, eval_len=int(cfg["eval_len"]))
            y = data["arrays"][split][c]["Y"].astype(np.float64)
            kl = kl_batchmean_np(ev["logp"], y)
            m = compute_metrics_from_logp(ev["logp"], y)
            m["KL_batchmean_rows"] = kl
            per_chrom[str(int(c))] = {"rows": int(len(y)), "metrics": m}
            logps.append(ev["logp"].astype(np.float32)); ys.append(y.astype(np.float64))
            idxs.append(data["arrays"][split][c]["row_idx"])
            # teacher-only reference on the same chromosome (delta = 0)
            if cfg["model_input"] != "features_only":
                kl_t = kl_batchmean_np(ev["teacher_logp"], y)
                per_chrom[str(int(c))]["teacher_kl"] = kl_t
            per_chrom[str(int(c))]["delta_rms"] = float(np.sqrt((ev["delta"] ** 2).mean()))
        logp_all = np.concatenate(logps, axis=0); y_all = np.concatenate(ys, axis=0)
        idx_all = np.concatenate(idxs, axis=0)
        mm = compute_metrics_from_logp(logp_all, y_all)
        mm["KL_batchmean_rows"] = float(np.mean([per_chrom[c]["metrics"]["KL_batchmean_rows"]
                                                 * per_chrom[c]["rows"] for c in per_chrom]) /
                                         sum(per_chrom[c]["rows"] for c in per_chrom))
        return {"metrics": mm, "per_chrom": per_chrom, "logp": logp_all, "y": y_all,
                "row_idx": idx_all}

    val_eval = _eval_split("val")
    val_kl_full = float(val_eval["metrics"]["KL_batchmean_rows"])
    reload_delta = abs(val_kl_full - fit["best_val_kl"])
    test_eval = None
    if "test" in data["arrays"] and data["arrays"]["test"]:
        test_eval = _eval_split("test")
        log(f"TEST (once, best@{fit['best_epoch']}): KL={test_eval['metrics']['KL']:.5f} "
            f"Sp={test_eval['metrics']['SpearmanR']:.4f} MAE={test_eval['metrics']['MAE']:.5f} "
            f"| per-chrom KL={json.dumps({c: round(v['metrics']['KL'], 5) for c, v in test_eval['per_chrom'].items()})}")

    duration = time.time() - t_start
    cap_binding = bool(fit["epochs_run"] >= int(cfg["epochs"]))
    final_block: Dict[str, Any] = {
        "best_val_kl": fit["best_val_kl"], "best_epoch": fit["best_epoch"],
        "epochs_run": fit["epochs_run"], "epochs_cap": int(cfg["epochs"]),
        "cap_binding": cap_binding, "best_epoch_is_last": bool(fit["best_epoch"] == fit["epochs_run"]),
        "val": val_eval["metrics"], "val_reload_check_abs_delta": float(reload_delta),
        "val_per_chrom": val_eval["per_chrom"],
    }
    if test_eval is not None:
        final_block["test"] = test_eval["metrics"]
        final_block["test_per_chrom"] = test_eval["per_chrom"]

    pred_path = os.path.join(run_dir, "test_predictions.npz")
    npz: Dict[str, Any] = {"val_logp": val_eval["logp"], "val_y": val_eval["y"].astype(np.float32),
                           "val_row_indices": val_eval["row_idx"]}
    if test_eval is not None:
        npz.update({"test_logp": test_eval["logp"], "test_y": test_eval["y"].astype(np.float32),
                    "test_row_indices": test_eval["row_idx"]})
    if not cfg.get("no_checkpoint"):
        np.savez_compressed(pred_path, **npz)

    peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in hist) if hist else 0
    peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in hist) if hist else 0
    epoch_secs = sorted(h["epoch_sec"] for h in hist)
    ep_med = epoch_secs[len(epoch_secs) // 2] if epoch_secs else float("nan")
    hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                "system_memory": system_memory_info(),
                "epoch_sec_median": ep_med, "epoch_sec_first": hist[0]["epoch_sec"] if hist else None,
                "steps_per_epoch": math.ceil(fit["segment_count"] / int(cfg["seg_batch"])),
                "segments": fit["segment_count"]}
    model_info = {"name": f"StackResidual[{cfg['model_input']}]({cfg['model_type']}, enc_in={cfg['n_features']})",
                  **fit["params"], "arch_hparams": {
                      "model_type": cfg["model_type"], "context": k, "hidden": cfg["hidden"],
                      "layers": cfg["layers"], "dropout": cfg["dropout"],
                      "model_input": cfg["model_input"], "in_ch": in_ch},
                  "teacher": teacher_info}
    metrics_json = {
        "final": final_block, "history": hist, "duration_seconds": duration,
        "hardware": hardware, "model": model_info, "teacher": teacher_info,
        "run_id": cfg["run_id"], "arch": "stack_residual", "model_input": cfg["model_input"],
        "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"],
        "cell": cfg["cell"], "data_csv": cfg["data_csv"],
        "csv_sha256": data["meta"]["csv_sha256"],
        "full_chrom_rows": {sp: {str(c): int(v["X"].shape[0]) for c, v in data["arrays"][sp].items()}
                            for sp in ("train", "val", "test")},
    }
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
    write_json(os.path.join(run_dir, "run_meta.json"), {
        "run_id": cfg["run_id"], "arch": "stack_residual", "model_input": cfg["model_input"],
        "seed": cfg["seed"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
        "epochs_run": fit["epochs_run"], "best_epoch": fit["best_epoch"],
        "best_val_kl": fit["best_val_kl"], "cap_binding": cap_binding,
        "duration_seconds": duration, "params": fit["params"], "device": str(device),
        "command": command})
    write_json(os.path.join(run_dir, "scaler_stats.json"), {
        "scaler_x": data["meta"]["scaler_x"], "scaler_teacher": data["meta"]["scaler_teacher"]})

    status = "completed"
    concl = (f"StackResidual[{cfg['model_input']}] {cfg['model_type']} (ctx {k}, hidden {cfg['hidden']}, "
             f"layers {cfg['layers']}) {cfg['n_features']}f ({cfg['hic_col'] or 'no HiC'}) seed {cfg['seed']}: "
             f"best val(chr6) KL {fit['best_val_kl']:.5f} at epoch {fit['best_epoch']} "
             f"({fit['epochs_run']}/{cfg['epochs']} epochs, cap_binding={cap_binding}); "
             + (f"test(chr9) KL {test_eval['metrics']['KL']:.5f}, Sp {test_eval['metrics']['SpearmanR']:.4f}; "
                if test_eval is not None else "val-only (no test split); ")
             + f"reload_delta={reload_delta:.2e}")
    artifacts = {"checkpoints": ([best_path] if not cfg.get("no_checkpoint") else []),
                 "figures": [], "reports": [os.path.join(run_dir, "metrics.json")],
                 "predictions": (pred_path if not cfg.get("no_checkpoint") else None),
                 "log": os.path.join(run_dir, "train.log")}
    eval_protocol = (
        f"Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher "
        f"(hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome "
        f"(zero initial hidden) -> per-bin log-probs t_logp; residual model input = "
        f"{'concat([t_logp, X])' if cfg['model_input'] == 'stack' else cfg['model_input']} with local "
        f"context k={k} bins per side (zero-padded chromosome ends; train segments {cfg['seg_len']} bins, "
        f"eval segments {cfg['eval_len']} bins covering each bin exactly once); final logp = "
        f"log_softmax({'t_logp + delta' if cfg['model_input'] != 'features_only' else 'delta'}); "
        f"loss = KLDiv(batchmean) + {cfg['lam']} * mean_rows sum_c delta^2. Train chroms "
        f"{cfg['train_chroms']} (scalers fit on train only); select/early-stop on val chr6 full-chrom "
        f"KL; test chr9 evaluated once with the best-val checkpoint.")
    objective = cfg.get("objective") or (
        f"Teacher-stacked residual corrector ({cfg['model_type']}, {cfg['n_features']}f) over the frozen "
        f"H1 Soffritto teacher; select on val chr6, single test eval on chr9.")

    if cfg["write_record"]:
        env = collect_env(device)
        env["created_at"] = now_iso()
        dataset = {"name": os.path.basename(cfg["data_csv"]), "version_or_hash": data["meta"]["csv_sha256"],
                   "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                   "rows": data["meta"]["csv_rows"], "n_features": cfg["n_features"],
                   "hic_col": cfg["hic_col"]}
        write_experiment_record(
            exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
            objective=objective, status=status, model_info=model_info, dataset=dataset,
            seed=cfg["seed"], code={"git_commit": git_info().get("git_commit"),
                                    "branch": git_info().get("branch"), "dirty": git_info().get("dirty"),
                                    "entrypoint": "transofritto/archzoo_hic/stack_train.py"},
            environment=env, hyperparameters=cfg, metrics=metrics_json, eval_protocol=eval_protocol,
            artifacts=artifacts, hardware=hardware, duration_seconds=duration,
            tags=list(cfg.get("tags") or []) + [cfg["cell"], "stack_residual", f"{cfg['n_features']}f",
                                                cfg["model_input"]],
            conclusion=concl, notes=cfg.get("notes") or "", command=command, history=hist,
            teacher=teacher_info)
    log(f"done: val KL {val_kl_full:.5f} (best {fit['best_val_kl']:.5f} @ep{fit['best_epoch']}, "
        f"{fit['epochs_run']} ep, cap_binding={cap_binding}); duration {duration:.1f}s")
    return {"status": status, "run_id": cfg["run_id"], "run_dir": run_dir, "exp_dir": exp_dir,
            "best_val_kl": fit["best_val_kl"], "best_epoch": fit["best_epoch"],
            "epochs_run": fit["epochs_run"], "cap_binding": cap_binding,
            "val_metrics": val_eval["metrics"],
            "test_metrics": (test_eval["metrics"] if test_eval is not None else None),
            "duration_seconds": duration, "model_info": model_info, "hardware": hardware}


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]")
    command = format_command()
    device = torch.device("cpu")
    try:
        device = select_device(cfg["device"])
        set_seed(cfg["seed"])
        log(f"=== START run_id={cfg['run_id']} arch=stack_residual input={cfg['model_input']} "
            f"type={cfg['model_type']} nf={cfg['n_features']} hic_col={cfg['hic_col']} "
            f"device={device} seed={cfg['seed']} val_only={cfg['val_only']} ===")
        log("config: " + json.dumps({k: cfg[k] for k in (
            "epochs", "patience", "lr", "weight_decay", "lam", "context", "hidden", "layers",
            "dropout", "seg_len", "seg_batch", "eval_len", "model_input", "model_type")}))
        t0 = time.time()
        teacher, teacher_info = load_stack_teacher(cfg["cell"], device=device,
                                                   ckpt=cfg.get("teacher_ckpt"),
                                                   hidden=cfg.get("teacher_hidden"),
                                                   layers=cfg.get("teacher_layers"))
        data = build_stack_data(cfg["data_csv"], n_features=cfg["n_features"],
                                hic_col=cfg.get("hic_col") or DEFAULT_HIC_COL,
                                train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
                                test_chroms=cfg["test_chroms"], teacher=teacher, device=device,
                                teacher_scaling=cfg["teacher_scaling"], verbose=True)
        log(f"data ready in {time.time() - t0:.1f}s; rows=" + json.dumps(
            {sp: {str(c): int(v['X'].shape[0]) for c, v in data['arrays'][sp].items()}
             for sp in ('train', 'val', 'test')}))
        # frozen-teacher reference (delta = 0): val (and test once at the end of a final run)
        for sp in ("val", "test"):
            for c, e in data["arrays"][sp].items():
                kl_t = kl_batchmean_np(data["teacher_logp"][sp][c], e["Y"])
                log(f"teacher-only (delta=0) {sp} chr{c} KL={kl_t:.5f}")
        res = run_final(cfg, device, log, command, data=data, teacher=teacher, teacher_info=teacher_info)
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        print(f"[result] status=failed run_id={cfg['run_id']} error={type(e).__name__}: {e}")
        return 1
    print(f"\n[result] status={res['status']} run_id={res['run_id']} run_dir={res['run_dir']}")
    print(f"[result] best_val_kl={res['best_val_kl']:.5f} @epoch {res['best_epoch']} "
          f"epochs_run={res['epochs_run']} cap_binding={res['cap_binding']} "
          f"duration={res['duration_seconds']:.1f}s")
    if res.get("test_metrics"):
        print("[result] test: " + " ".join(f"{k}={v:.5f}" for k, v in res["test_metrics"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
