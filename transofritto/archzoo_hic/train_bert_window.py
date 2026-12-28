#!/usr/bin/env python
"""Option 10A — honest trainer for the windowed GenomicBERT (``bert_window.GenomicBERTWindow``).

Protocol (identical to ``multiarch_hic`` / Option 6):
  * windows = the same chromosome-boundary-aware windows as the multiarch windowed models
    (``ms_data.MSWindowDataset`` with ``scales=[]``: fine window ``x[p-seq_len:p]``, target
    ``Y[p]``; val chr6 / test chr9 = 3,310 / 2,172 windows at seq_len=32);
  * scalers fit on the TRAIN chromosomes only (``multiarch_hic.data.build_full_chrom_arrays``);
  * loss = ``F.kl_div(logp, y, reduction='batchmean')`` on LogSoftmax outputs [B, 16];
  * select / early-stop on val chr6 KL; test chr9 is built + evaluated ONCE at the end of a
    final run with the best-val checkpoint; ``--val_only`` never builds the test split;
  * ``--mode teacher_history``: frozen 9-feature Soffritto teacher's last ``label_len=16``
    probability steps of the window + zero pad step, precomputed offline with the same frozen
    teacher (``ms_data.compute_teacher_hist_for_split`` ==
    ``multiarch_hic.teacher.teacher_prob_history(teacher, x_teacher)``; cached under
    ``runs/archzoo/_opt10_cache/``) and fed to the ``multiarch_hic.cond``
    ``TeacherHistoryConditioner``; in ``plain`` mode the teacher history is never built/used;
  * ground-truth targets are never an input to the model.

Run directory ``<runs_root>/<run_id>/``: best_model.pt, last_model.pt, metrics.json,
config.json, run_meta.json, train.log, test_predictions.npz (+ ``.ivmex`` record for finals).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import (Logger, compute_metrics_from_logp, environment_info,
                                         git_info, mem_stats, now_iso, select_device, set_seed,
                                         system_memory_info)
from transofritto.multiarch_hic.data import DEFAULT_HIC_COL, HIC_COL_CHOICES, feature_cols
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import TrainingDiverged, load_model_state, save_checkpoint
from transofritto.multiarch_hic.teacher import load_frozen_teacher
from transofritto.archzoo_hic.ms_data import build_ms_datasets, build_ms_loaders
from transofritto.archzoo_hic.bert_window import (GenomicBERTConfigs, build_bert_window_model,
                                                  count_params)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json

OPT10_HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt10_hpo")
OPT10_CACHE_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt10_cache")

ALLOWED_ARCH_KEYS = [k for k in GenomicBERTConfigs.__dataclass_fields__
                     if k not in ("enc_in", "c_out", "seq_len", "max_len")]


def bert_tag(cfg: GenomicBERTConfigs) -> str:
    return (f"d{cfg.d_model}_e{cfg.num_layers}_h{cfg.n_heads}_ff{cfg.d_ff}_dr{cfg.dropout:g}"
            f"_rt{int(bool(cfg.rt2_concat))}_nf{int(bool(cfg.norm_first))}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch_config", type=str, default="{}", help="JSON dict of GenomicBERTConfigs fields")
    p.add_argument("--mode", type=str, default="teacher_history", choices=["plain", "teacher_history"])
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=10, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--label_len", type=int, default=16)
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--val_only", action="store_true", help="never build / touch the test split")
    p.add_argument("--max_steps_per_epoch", type=int, default=None, help="smoke only")
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--cache_dir", type=str, default=OPT10_CACHE_DIR)
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def resolve_config(a) -> Dict[str, Any]:
    arch_cfg = json.loads(a.arch_config) if a.arch_config.strip() else {}
    if not isinstance(arch_cfg, dict):
        raise ValueError("--arch_config must be a JSON object")
    bad = [k for k in arch_cfg if k not in ALLOWED_ARCH_KEYS]
    if bad:
        raise ValueError(f"unknown arch_config keys {bad}; allowed {ALLOWED_ARCH_KEYS}")
    arch_cfg = {k: (bool(v) if k in ("rt2_concat", "norm_first") else v) for k, v in arch_cfg.items()}
    arch_cfg.setdefault("rt2_concat", True)
    arch_cfg.setdefault("norm_first", False)
    cfg = GenomicBERTConfigs(seq_len=int(a.seq_len), enc_in=int(a.n_features), c_out=16,
                             max_len=max(512, int(a.seq_len)), **{
                                 k: v for k, v in arch_cfg.items() if k in ALLOWED_ARCH_KEYS})
    # normalise types in the stored config
    arch_cfg = {k: getattr(cfg, k) for k in ALLOWED_ARCH_KEYS if k in arch_cfg}
    tag = bert_tag(cfg)
    seed = int(a.seed)
    run_id = a.run_id or f"az_bert_{tag}_s{int(a.seq_len)}_{a.n_features}f_{a.mode[:7]}_s{seed}"
    runs_root = a.runs_root or (OPT10_HPO_DIR if a.val_only else str(ARCHZOO_RUNS_DIR))
    run_dir = os.path.join(runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    return {
        "run_id": run_id, "arch": "genomicbert_window", "cell": a.cell,
        "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": int(a.n_features), "hic_col": (a.hic_col if int(a.n_features) == 10 else None),
        "selected_cols": feature_cols(int(a.n_features), a.hic_col),
        "mode": a.mode, "seq_len": cfg.seq_len, "label_len": int(a.label_len), "pred_len": 1,
        "train_chroms": [int(c) for c in a.train_chroms], "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": ([] if a.val_only else [int(c) for c in a.test_chroms]),
        "val_only": bool(a.val_only),
        "arch_config": jsonable(arch_cfg), "configs": jsonable(cfg.to_dict()), "tag": tag,
        "lr": float(a.lr), "weight_decay": float(a.weight_decay), "grad_clip": float(a.grad_clip),
        "lr_schedule": "constant", "optimizer": "AdamW", "batch_size": int(a.batch_size),
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "seed": seed, "device": a.device, "log_every": int(a.log_every),
        "max_steps_per_epoch": a.max_steps_per_epoch, "cache_dir": a.cache_dir,
        "run_dir": run_dir, "exp_dir": exp_dir, "runs_root": runs_root, "exp_root": a.exp_root,
        "write_record": (not a.no_record and not a.val_only),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "protocol": ("honest multiarch protocol: same val chr6 / test chr9 windows as the windowed "
                     "models (seq_len config, pred_len=1); train chroms excl. val/test; scalers fit on "
                     "train only; select/early-stop on val chr6 KL; test chr9 built+evaluated once at the "
                     "end of a final run with the best-val checkpoint"),
    }


def batch_to_device(batch, device):
    bx, bc, bm, bxt, by = batch
    return (bx.float().to(device), bc.float().to(device), bm.float().to(device),
            bxt.float().to(device), by.float().to(device))


def train_one_epoch(model, loader, opt, device, cfg, epoch: int) -> Dict[str, Any]:
    model.train()
    max_steps = cfg.get("max_steps_per_epoch")
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    gn = float("nan")
    t0 = time.time()
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= int(max_steps):
            break
        bx, bc, bm, bxt, by = batch_to_device(batch, device)
        logp = model(bx, bc, bm, bxt)                       # [B, 16]
        loss = F.kl_div(logp, by, reduction="batchmean")
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            raise TrainingDiverged(f"non-finite training loss ({lv}) at epoch {epoch+1} step {step+1}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg["grad_clip"]:
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                      float(cfg["grad_clip"])))
        opt.step()
        n = int(logp.shape[0])
        loss_sum += lv * n
        n_rows += n
        n_steps += 1
    sec = time.time() - t0
    ms = mem_stats(device)
    return {"train_kl": loss_sum / max(1, n_rows), "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
            "ms_per_step": 1000.0 * sec / max(1, n_steps), "last_grad_norm": gn,
            "mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
            "mem_mps_driver_mb": ms.get("mps_driver_mb")}


@torch.no_grad()
def evaluate(model, loader, device, max_batches: Optional[int] = None, compute_metrics: bool = True) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    kl_sum, n_rows = 0.0, 0
    logps, ys = [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= int(max_batches):
            break
        bx, bc, bm, bxt, by = batch_to_device(batch, device)
        logp = model(bx, bc, bm, bxt)
        kl_sum += F.kl_div(logp, by, reduction="sum").item()
        n_rows += int(logp.shape[0])
        if compute_metrics:
            logps.append(logp.float().cpu().numpy())
            ys.append(by.float().cpu().numpy())
    if was_training:
        model.train()
    sec = time.time() - t0
    if n_rows == 0:
        return {"kl": float("nan"), "metrics": {}, "logp": np.zeros((0, 16), np.float32),
                "y": np.zeros((0, 16), np.float32), "n_rows": 0, "sec": sec}
    kl = float(kl_sum / n_rows)
    if not compute_metrics:
        return {"kl": kl, "metrics": {"KL": kl, "KL_batchmean_rows": kl},
                "logp": np.zeros((0, 16), np.float32), "y": np.zeros((0, 16), np.float32), "n_rows": n_rows, "sec": sec}
    lp = np.concatenate(logps, axis=0)
    yy = np.concatenate(ys, axis=0)
    m = compute_metrics_from_logp(lp, yy)
    m["KL_batchmean_rows"] = kl
    return {"kl": kl, "metrics": m, "logp": lp, "y": yy, "n_rows": n_rows, "sec": sec}


def build_teacher_for(cfg) -> Optional[torch.nn.Module]:
    if cfg["mode"] != "teacher_history":
        return None
    teacher, _info = load_frozen_teacher(cfg["cell"], device=None)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]")
    command = format_command()
    t_start = time.time()
    device = select_device(cfg["device"])
    try:
        set_seed(cfg["seed"])
        log(f"=== START {cfg['run_id']} mode={cfg['mode']} nf={cfg['n_features']} seed={cfg['seed']} "
            f"val_only={cfg['val_only']} device={device} seq_len={cfg['seq_len']} arch_config={json.dumps(cfg['arch_config'])} "
            f"lr={cfg['lr']} wd={cfg['weight_decay']} batch={cfg['batch_size']} ===")
        write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
        teacher = build_teacher_for(cfg)
        os.makedirs(cfg["cache_dir"], exist_ok=True)
        th_path = (os.path.join(cfg["cache_dir"], f"thist_{'trainval' if cfg['val_only'] else 'all'}_{cfg['n_features']}f"
                                                    f"_s{cfg['seq_len']}_l{cfg['label_len']}_p1.npz")
                   if cfg["mode"] == "teacher_history" else None)
        datasets, meta = build_ms_datasets(
            cfg["data_csv"], n_features=cfg["n_features"], hic_col=(cfg["hic_col"] or DEFAULT_HIC_COL),
            train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
            test_chroms=(cfg["test_chroms"] if len(cfg["test_chroms"]) else []),
            seq_len=cfg["seq_len"], label_len=cfg["label_len"], pred_len=1,
            scales=[], teacher_scaling="standard", teacher=teacher,
            teacher_hist_path=th_path, require_teacher_hist=(cfg["mode"] == "teacher_history"),
            device="cpu", cache_batch=512)
        if cfg["val_only"]:
            assert "test" not in datasets, "val_only must not build the test split"
        log("windows: " + json.dumps({k: v["rows"] for k, v in meta["split_summaries"].items()})
            + " teacher_hist_cache=" + json.dumps(meta.get("teacher_hist_cache")))
        loaders = build_ms_loaders(datasets, batch_size=cfg["batch_size"], num_workers=0, seed=cfg["seed"])

        model = build_bert_window_model(n_features=cfg["n_features"], mode=cfg["mode"],
                                        arch_hparams=cfg["arch_config"], seq_len=cfg["seq_len"],
                                        label_len=cfg["label_len"], pred_len=1).to(device)
        params = count_params(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                                weight_decay=cfg["weight_decay"])
        log(f"model: GenomicBERTWindow params_total={params['params_total']} trainable={params['params_trainable']} "
            f"arch_config={json.dumps(cfg['arch_config'])} steps/epoch={len(loaders['train'])}")

        history: List[Dict[str, Any]] = []
        best_val, best_epoch = float("inf"), -1
        best_state: Optional[Dict[str, torch.Tensor]] = None
        bad_epochs, epochs_run = 0, 0
        best_path = os.path.join(run_dir, "best_model.pt")
        last_path = os.path.join(run_dir, "last_model.pt")
        val_loader = loaders["val"]
        for epoch in range(cfg["epochs"]):
            tr = train_one_epoch(model, loaders["train"], opt, device, cfg, epoch)
            ev = evaluate(model, val_loader, device, compute_metrics=False)
            vkl = float(ev["kl"])
            if not math.isfinite(vkl):
                raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
            epochs_run = epoch + 1
            if vkl < best_val - cfg["min_delta"]:
                best_val, best_epoch, bad_epochs = vkl, epochs_run, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_checkpoint(best_path, model, jsonable(cfg), {"epoch": best_epoch, "val_kl": best_val,
                                                                  "mode": cfg["mode"]})
            else:
                bad_epochs += 1
            rec = {"epoch": epochs_run, "train_kl": tr["train_kl"], "val_kl": vkl, "best_val_kl": best_val,
                   "best_epoch": best_epoch, "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
                   "steps": tr["steps"], "grad_norm": tr["last_grad_norm"],
                   "mem_rss_mb": tr["mem_rss_mb"], "mem_peak_rss_mb": tr["mem_peak_rss_mb"],
                   "mem_mps_driver_mb": tr["mem_mps_driver_mb"]}
            if device.type == "mps":
                try:
                    rec["mem_mps_driver_peak_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
                except Exception:
                    pass
            history.append(rec)
            if cfg["log_every"] and (epochs_run % int(cfg["log_every"]) == 0 or epochs_run == 1):
                log(f"epoch {epochs_run}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={vkl:.5f} "
                    f"best={best_val:.5f}@{best_epoch} ep_sec={tr['epoch_sec']:.2f} ms/step={tr['ms_per_step']:.1f} "
                    f"rss={tr['mem_rss_mb']}MB")
            else:
                log(f"epoch {epochs_run:03d} train_kl={tr['train_kl']:.5f} val_kl={vkl:.5f} "
                    f"best={best_val:.5f}@{best_epoch} {tr['epoch_sec']:.2f}s")
            if bad_epochs >= cfg["patience"]:
                log(f"early stop at epoch {epochs_run} (val no improvement for {cfg['patience']} epochs)")
                break
        if best_state is None:
            raise TrainingDiverged("no finite val KL reached")
        save_checkpoint(last_path, model, jsonable(cfg), {"epoch": epochs_run, "val_kl": float(history[-1]["val_kl"])})

        # ---- reload best-val checkpoint (fresh model), verify, eval val + test ONCE ----
        payload = load_model_state(best_path)
        model_best = build_bert_window_model(n_features=cfg["n_features"], mode=cfg["mode"],
                                             arch_hparams=cfg["arch_config"], seq_len=cfg["seq_len"],
                                             label_len=cfg["label_len"], pred_len=1).to(device)
        model_best.load_state_dict(payload["model_state_dict"], strict=True)
        model_best.eval()
        ve = evaluate(model_best, val_loader, device)
        reload_delta = abs(float(ve["kl"]) - float(best_val))
        log(f"VAL @ep{best_epoch}: KL={ve['metrics']['KL']:.5f} Sp={ve['metrics']['SpearmanR']:.4f} "
            f"(reload delta {reload_delta:.2e})")
        test_eval = None
        if "test" in loaders:
            test_eval = evaluate(model_best, loaders["test"], device)
            log(f"TEST (once) @ep{best_epoch}: KL={test_eval['metrics']['KL']:.5f} "
                f"Sp={test_eval['metrics']['SpearmanR']:.4f} MAE={test_eval['metrics']['MAE']:.5f} "
                f"Wass={test_eval['metrics']['Wasserstein']:.4f} KS={test_eval['metrics']['KSstat']:.4f}")

        duration = time.time() - t_start
        cap_binding = bool(epochs_run >= cfg["epochs"])
        final: Dict[str, Any] = {
            "best_val_kl": float(best_val), "best_epoch": int(best_epoch), "epochs_run": int(epochs_run),
            "epochs_cap": int(cfg["epochs"]), "cap_binding": cap_binding,
            "best_epoch_is_last": bool(best_epoch == epochs_run),
            "val": ve["metrics"], "val_reload_check_abs_delta": float(reload_delta),
            "val_windows": int(datasets["val"].n_total),
        }
        if test_eval is not None:
            final["test"] = test_eval["metrics"]
            final["test_windows"] = int(datasets["test"].n_total)
        pred_path = os.path.join(run_dir, "test_predictions.npz")
        npz = {"val_logp": ve["logp"], "val_y": ve["y"],
               "val_row_indices": datasets["val"].target_row_indices()[: len(ve["logp"])]}
        if test_eval is not None:
            npz.update({"test_logp": test_eval["logp"], "test_y": test_eval["y"],
                        "test_row_indices": datasets["test"].target_row_indices()[: len(test_eval["logp"])]})
        np.savez_compressed(pred_path, **npz)

        peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
        peak_mps = max((h.get("mem_mps_driver_peak_mb") or h.get("mem_mps_driver_mb") or 0) for h in history)
        ep_secs = sorted(h["epoch_sec"] for h in history)
        tr_med = ep_secs[len(ep_secs) // 2]
        hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                    "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                    "system_memory": system_memory_info(), "epoch_sec_median": tr_med,
                    "steps_per_epoch": (history[0]["steps"] if history else None)}
        model_info = {"name": f"GenomicBERTWindow[{cfg['mode']}](enc_in={cfg['n_features']})", **params,
                      "arch_hparams": {**cfg["arch_config"], "seq_len": cfg["seq_len"]},
                      "cond_hparams": ({"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128, "d_query": cfg["arch_config"].get("d_model")}
                                       if cfg["mode"] == "teacher_history" else None),
                      "teacher": ({"cell": cfg["cell"], "frozen": True, "history": "precomputed offline (ms_data)"}
                                  if cfg["mode"] == "teacher_history" else None)}
        metrics_json = {"final": final, "history": history, "duration_seconds": duration,
                        "hardware": hardware, "model": model_info, "run_id": cfg["run_id"],
                        "arch": "genomicbert_window", "mode": cfg["mode"],
                        "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"],
                        "cell": cfg["cell"], "data_csv": cfg["data_csv"], "csv_sha256": meta["csv_sha256"],
                        "tag": cfg["tag"], "arch_config": cfg["arch_config"], "seq_len": cfg["seq_len"],
                        "num_windows": {k: v["rows"] for k, v in meta["split_summaries"].items()},
                        "val_only": cfg["val_only"], "lr": cfg["lr"], "weight_decay": cfg["weight_decay"],
                        "batch_size": cfg["batch_size"]}
        write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
        env = environment_info(device)
        env["created_at"] = now_iso()
        env["system_memory"] = system_memory_info()
        git = git_info()
        meta_out = {"run_id": cfg["run_id"], "created_at": env["created_at"], "git": git, "environment": env,
                    "command": command, "config": jsonable(cfg),
                    "data": {"csv": cfg["data_csv"], "csv_sha256": meta["csv_sha256"], "rows": meta["csv_rows"],
                             "selected_cols": cfg["selected_cols"], "train_chroms": cfg["train_chroms"],
                             "val_chroms": cfg["val_chroms"], "test_chroms": cfg["test_chroms"]},
                    "status": "completed", "duration_seconds": duration}
        write_json(os.path.join(run_dir, "run_meta.json"), jsonable(meta_out))

        concl = (f"GenomicBERT[{cfg['tag']}][s{cfg['seq_len']}][{cfg['mode']}] {cfg['n_features']}f seed {cfg['seed']}: "
                 f"best val(chr6) KL {best_val:.5f} @ep{best_epoch} (run {epochs_run}/{cfg['epochs']}, "
                 f"cap_binding={cap_binding}); "
                 + (f"test(chr9) KL {test_eval['metrics']['KL']:.5f}, Sp {test_eval['metrics']['SpearmanR']:.4f}; "
                    if test_eval else "no test split; ")
                 + f"reload_delta={reload_delta:.2e}")
        artifacts = {"checkpoints": [best_path, last_path], "figures": [],
                     "reports": [os.path.join(run_dir, "metrics.json")], "predictions": pred_path,
                     "log": os.path.join(run_dir, "train.log")}
        eval_protocol = (
            f"Windowed protocol (same windows as multiarch_hic): seq_len={cfg['seq_len']}, pred_len=1; "
            f"val chr6 = {datasets['val'].n_total} windows, test chr9 = "
            f"{(datasets['test'].n_total if 'test' in datasets else 'not built')} windows; scalers fit on train "
            f"chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on val chr6 KL; test chr9 "
            f"evaluated once with the best-val checkpoint; GT target history is never an input ({cfg['mode']}).")
        if cfg["write_record"]:
            write_experiment_record(
                exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
                objective=cfg.get("objective") or f"Option 10A faithful GenomicBERT windowed ({cfg['mode']})",
                status="completed", model_info=model_info,
                dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": meta["csv_sha256"],
                         "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                         "rows": meta["csv_rows"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                         "selected_cols": cfg["selected_cols"]},
                seed=cfg["seed"],
                code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                      "entrypoint": "transofritto/archzoo_hic/train_bert_window.py"},
                environment=env,
                hyperparameters={k: cfg[k] for k in ("arch_config", "mode", "lr", "weight_decay",
                                                     "grad_clip", "lr_schedule", "optimizer", "batch_size",
                                                     "epochs", "patience", "min_delta", "tag", "n_features",
                                                     "hic_col", "seq_len", "label_len")},
                metrics={"best_val_kl": best_val, "best_epoch": best_epoch, "final": final},
                eval_protocol=eval_protocol,
                artifacts={"run_dir": run_dir, "best_model": best_path,
                           "metrics_json": os.path.join(run_dir, "metrics.json"), "predictions": pred_path,
                           "train_log": os.path.join(run_dir, "train.log")},
                hardware=hardware, duration_seconds=duration,
                tags=(cfg["tags"] or ["genomicbert"]) + [cfg["mode"], f"{cfg['n_features']}f"],
                conclusion=concl, notes=cfg["notes"], history=history, command=command)
        log(f"=== DONE {cfg['run_id']} duration={duration:.1f}s {concl} ===")
        return 0
    except Exception as e:  # noqa: BLE001
        log(f"!!! FAILED {cfg['run_id']}: {type(e).__name__}: {e}")
        try:
            write_json(os.path.join(run_dir, "failure.json"),
                       {"run_id": cfg["run_id"], "error": f"{type(e).__name__}: {e}", "config": jsonable(cfg)})
        except Exception:
            pass
        raise


if __name__ == "__main__":
    sys.exit(main())
