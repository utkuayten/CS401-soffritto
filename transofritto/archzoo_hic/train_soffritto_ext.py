#!/usr/bin/env python
"""Extended Soffritto full-chromosome trainer: Option 7 (distribution-aware losses) and
Option 8A (Hi-C as topology / graph smoothing).

The backbone, data pipeline, optimiser and honest protocol are identical to the
``multiarch_hic`` Soffritto baseline / ``train_ema_soffritto.py``:

* Soffritto BiLSTM hidden 64 / layers 4, chunk 32, BiLSTM hidden carried (detached) across
  chunks of a chromosome, reset at chromosome start, one AdamW step per chunk (lr 1e-3,
  wd 0.01, grad clip 1.0, constant LR);
* train = chr1..22 \\ {6, 9}; scaler fit on train chroms only; select / early-stop on
  **val chr6** full-chromosome KL; test chr9 built + evaluated ONCE at the end (final mode)
  with the best-val checkpoint; ``--val_only`` never builds the test split;
* with ``--variant none`` and ``--graph_mode none`` this trainer reproduces the baseline
  Soffritto trajectory bit-for-bit (same seed) — verified in ``smoke_opt7_opt8.py``.

Option 7 (``--variant``): ``none | label_uniform | label_ordinal | cdf_bce | wasserstein |
sinkhorn | entropy | tv`` with ``--eps`` (label smoothing strength), ``--lam`` (auxiliary
weight), ``--sinkhorn_tau`` / ``--sinkhorn_iters``.  Selection / early stopping is ALWAYS on
the plain val KL (the reported metric), never on the auxiliary loss.

Option 8A (``--graph_mode``): ``none | hidden | input`` with ``--K`` (half-window in bins),
``--graph_kernel {gauss,laplace,cosine3}``, ``--graph_tau``, ``--gate`` (residual gate g),
``--graph_layers`` (1|2), ``--learn_gate``.  Uses the raw per-bin Hi-C column (``--topo_hic_col``,
default ``HiC`` = eig100) as topology only; edges never cross chromosomes; masked Hi-C bins
(raw == 0.0) are isolated from the graph.  See ``hic_graph.py`` for the formulas.

Optional ``--ema_decay d`` additionally tracks an EMA arm (``EMAAdamW`` from
``train_ema_soffritto.py``) with its own best-val checkpoint (``ema_<d>_best_model.pt``);
the raw arm is unaffected (EMA bookkeeping consumes no RNG, saves no grads).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import (Logger, compute_metrics_from_logp, environment_info,
                                         git_info, mem_stats, now_iso, select_device, set_seed,
                                         system_memory_info)
from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, HIC_COL_CHOICES,
                                             build_full_chrom_arrays, feature_cols)
from transofritto.multiarch_hic.models import build_soffritto, count_params
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import (TrainingDiverged, evaluate_soffritto_full_chrom,
                                                   load_model_state, save_checkpoint)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json
from transofritto.archzoo_hic.losses_opt7 import (LOSS_VARIANTS, compute_loss, variant_tag)
from transofritto.archzoo_hic.hic_graph import (GRAPH_KERNELS, GRAPH_MODES, build_soffritto_graph,
                                                count_graph_params, diffuse_inputs)
from transofritto.archzoo_hic.train_ema_soffritto import EMAAdamW

EXT_HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt78_hpo")


# ---------------------------------------------------------------------------
# data: attach raw Hi-C topology columns (eig + valid mask) aligned by CSV row index
# ---------------------------------------------------------------------------
def attach_topology(arrays: Dict[str, Dict[int, Dict[str, np.ndarray]]], data_csv: str,
                    topo_col: str) -> Dict[str, Any]:
    df = pd.read_csv(data_csv, usecols=["chrom", topo_col])
    eig_all = df[topo_col].to_numpy(dtype=np.float32)
    valid_all = np.isfinite(eig_all) & (eig_all != 0.0)     # masked Hi-C bins are stored as 0.0
    stats = {"topo_col": topo_col, "rows": int(len(eig_all)), "masked_bins": int((~valid_all).sum())}
    for split in arrays:
        for c in arrays[split]:
            ridx = arrays[split][c]["row_idx"]
            arrays[split][c]["EIG"] = np.ascontiguousarray(eig_all[ridx], dtype=np.float32)
            arrays[split][c]["VALID"] = np.ascontiguousarray(valid_all[ridx])
    return stats


def diffuse_split(arrays: Dict[str, Dict[int, Dict[str, np.ndarray]]], K: int, kernel: str,
                  tau: float, gate: float) -> None:
    """Input graph diffusion (Option 8A 'input' mode), full chromosome, in place."""
    for split in arrays:
        for c in arrays[split]:
            a = arrays[split][c]
            x = torch.from_numpy(a["X"]).float()
            eig = torch.from_numpy(a["EIG"]).float()
            valid = torch.from_numpy(a["VALID"]).bool()
            xp = diffuse_inputs(x, eig, valid, K, kernel, tau, gate)
            a["X"] = np.ascontiguousarray(xp.numpy(), dtype=np.float32)


# ---------------------------------------------------------------------------
# evaluation for graph models (mirrors run_common.evaluate_soffritto_full_chrom)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_graph_full_chrom(model, arrays_split: Dict[int, Dict[str, np.ndarray]],
                              device: torch.device, seq_len: int = 32, pred_len: int = 1,
                              compute_metrics: bool = True) -> Dict[str, Any]:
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
        X = torch.from_numpy(entry["X"][None]).float().to(device)
        eig = torch.from_numpy(entry["EIG"]).to(device)
        valid = torch.from_numpy(entry["VALID"]).to(device)
        logp_t = model(X, eig, valid)[0].float().cpu()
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
        logps_all.append(logp); ys_all.append(y.astype(np.float64))
        wm_logps.append(logp[sl]); wm_ys.append(y[sl].astype(np.float64))
        per_chrom[str(int(chrom))] = {"rows": int(len(y)), "full": m,
                                      "window_matched": {"KL": klw}}
    if was_training:
        model.train()
    if n_rows == 0:
        return {"kl": float("nan"), "metrics": {}, "window_matched_metrics": {}, "per_chrom": {},
                "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)), "n_rows": 0, "sec": 0.0,
                "window_matched_rows": 0}
    kl_mean = float(kl_sum / n_rows)
    if not compute_metrics:
        return {"kl": kl_mean, "metrics": {"KL": kl_mean, "KL_batchmean_rows": kl_mean},
                "window_matched_metrics": {"KL": float(klw_sum / max(1, nw_rows))},
                "per_chrom": per_chrom, "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)),
                "n_rows": n_rows, "sec": time.time() - t0, "window_matched_rows": int(nw_rows)}
    logp_all = np.concatenate(logps_all); y_all = np.concatenate(ys_all)
    metrics = compute_metrics_from_logp(logp_all, y_all)
    metrics["KL_batchmean_rows"] = kl_mean
    wm_metrics = compute_metrics_from_logp(np.concatenate(wm_logps), np.concatenate(wm_ys))
    wm_metrics["KL_batchmean_rows"] = float(klw_sum / max(1, nw_rows))
    return {"kl": kl_mean, "metrics": metrics, "window_matched_metrics": wm_metrics,
            "per_chrom": per_chrom, "logp": logp_all, "y": y_all, "n_rows": n_rows,
            "sec": time.time() - t0, "window_matched_rows": int(nw_rows)}


# ---------------------------------------------------------------------------
# training epoch (mirrors run_common.train_one_epoch_soffritto + pluggable loss/graph)
# ---------------------------------------------------------------------------
def train_one_epoch_ext(model, train_arrays, optimizer, device: torch.device, tcfg: Dict[str, Any],
                        log: Logger, epoch: int, seed: int, loss_cfg: Dict[str, Any],
                        graph_mode: str) -> Dict[str, Any]:
    model.train()
    chunk_len = int(tcfg["batch_size"])
    max_chunks = tcfg.get("max_chunks_per_epoch")
    rng = random.Random(int(seed) * 100003 + int(epoch))
    chroms = list(train_arrays.keys())
    rng.shuffle(chroms)
    loss_sum, kl_sum, aux_sum, n_rows, n_steps = 0.0, None, None, 0, 0
    grad_norm = float("nan")
    t_epoch = time.time()
    use_graph = graph_mode == "hidden"
    for chrom in chroms:
        if max_chunks is not None and n_steps >= int(max_chunks):
            break
        X = train_arrays[chrom]["X"]
        Y = train_arrays[chrom]["Y"]
        L = int(X.shape[0])
        if use_graph:
            eig_t = torch.from_numpy(train_arrays[chrom]["EIG"]).to(device)
            val_t = torch.from_numpy(train_arrays[chrom]["VALID"]).to(device)
        hx = model.init_hidden(1, device=device)
        for s in range(0, L, chunk_len):
            if max_chunks is not None and n_steps >= int(max_chunks):
                break
            e = min(L, s + chunk_len)
            if e - s < 2:
                continue
            xb = torch.from_numpy(X[s:e]).unsqueeze(0).to(device)
            yb = torch.from_numpy(Y[s:e]).unsqueeze(0).to(device)
            if use_graph:
                logp, hx = model.forward_with_state(xb, hx, eig_t[s:e], val_t[s:e])
            else:
                logp, hx = model.forward_with_state(xb, hx)
            loss, parts = compute_loss(logp, yb, **loss_cfg)
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise TrainingDiverged(f"non-finite loss ({loss_val}) at epoch {epoch+1} chrom {chrom} chunk {s}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg["grad_clip"] not in (None, 0, 0.0):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"])))
            optimizer.step()
            hx = (hx[0].detach(), hx[1].detach())
            t = e - s
            loss_sum += loss_val * t
            kl_sum = (parts["kl"] * t) if kl_sum is None else (kl_sum + parts["kl"] * t)
            if parts["aux"] is not None:
                aux_sum = (parts["aux"] * t) if aux_sum is None else (aux_sum + parts["aux"] * t)
            n_rows += t
            n_steps += 1
    sec = time.time() - t_epoch
    return {
        "train_loss": float(loss_sum / n_rows) if n_rows else float("nan"),
        "train_kl": float(kl_sum / n_rows) if (n_rows and kl_sum is not None) else float("nan"),
        "train_aux": float(aux_sum / n_rows) if (n_rows and aux_sum is not None) else float("nan"),
        "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
        "sec_per_step": sec / max(1, n_steps), "ms_per_step": 1000.0 * sec / max(1, n_steps),
        "last_grad_norm": grad_norm, "final_lr": optimizer.param_groups[0]["lr"],
        **{f"mem_{k}": v for k, v in mem_stats(device).items()},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--val_only", action="store_true", help="never build / touch the test split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="smoke only")
    # ---- Option 7: loss variants ----
    p.add_argument("--variant", type=str, default="none", choices=list(LOSS_VARIANTS))
    p.add_argument("--eps", type=float, default=0.0, help="label-smoothing strength (label_* variants)")
    p.add_argument("--lam", type=float, default=0.0, help="auxiliary-loss weight (aux variants)")
    p.add_argument("--sinkhorn_tau", type=float, default=0.1)
    p.add_argument("--sinkhorn_iters", type=int, default=40)
    # ---- Option 8A: Hi-C graph topology ----
    p.add_argument("--graph_mode", type=str, default="none", choices=["none"] + list(GRAPH_MODES))
    p.add_argument("--K", type=int, default=8, help="graph half-window in bins (0 -> no edges)")
    p.add_argument("--graph_kernel", type=str, default="gauss", choices=list(GRAPH_KERNELS))
    p.add_argument("--graph_tau", type=float, default=0.5)
    p.add_argument("--gate", type=float, default=0.5)
    p.add_argument("--graph_layers", type=int, default=1, choices=[1, 2])
    p.add_argument("--learn_gate", action="store_true")
    p.add_argument("--topo_hic_col", type=str, default="HiC", help="raw CSV column used as Hi-C topology")
    # ---- optional EMA arm ----
    p.add_argument("--ema_decay", type=float, default=None)
    p.add_argument("--ema_warmup_epochs", type=float, default=1.0)
    # ---- bookkeeping ----
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def ext_tag(variant: str, eps: float, lam: float, tau: float, graph_mode: str, K: int,
            kernel: str, gtau: float, gate: float, graph_layers: int, learn_gate: bool,
            sinkhorn_tau: float) -> str:
    parts = []
    if variant != "none":
        parts.append(variant_tag(variant, eps=eps, lam=lam, tau=sinkhorn_tau))
    if graph_mode != "none":
        parts.append(f"g{graph_mode[0]}_{kernel}_K{K}_t{gtau:g}_g{gate:g}_L{graph_layers}" + ("_lg" if learn_gate else ""))
    return "__".join(parts) if parts else "kl"


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    nf = int(a.n_features)
    seed = int(a.seed)
    tag = ext_tag(a.variant, a.eps, a.lam, a.sinkhorn_tau, a.graph_mode, a.K, a.graph_kernel,
                  a.graph_tau, a.gate, a.graph_layers, a.learn_gate, a.sinkhorn_tau)
    run_id = a.run_id or f"az_soffritto_{tag}_{nf}f_s{seed}"
    runs_root = a.runs_root or (EXT_HPO_DIR if a.val_only else str(ARCHZOO_RUNS_DIR))
    run_dir = os.path.join(runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    uses_topo = (a.graph_mode != "none")
    return {
        "run_id": run_id, "cell": a.cell, "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "selected_cols": feature_cols(nf, a.hic_col),
        "arch": "soffritto_ext", "mode": "plain",
        "train_chroms": [int(c) for c in a.train_chroms], "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": ([] if a.val_only else [int(c) for c in a.test_chroms]), "val_only": bool(a.val_only),
        "arch_hparams": {"hidden_dim": int(a.hidden_dim), "num_layers": int(a.num_layers)},
        "batch_size": int(a.batch_size), "lr": float(a.lr), "weight_decay": float(a.weight_decay),
        "grad_clip": float(a.grad_clip), "lr_schedule": "constant",
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "loss": {"variant": a.variant, "eps": float(a.eps), "lam": float(a.lam),
                 "sinkhorn_tau": float(a.sinkhorn_tau), "sinkhorn_iters": int(a.sinkhorn_iters)},
        "graph": {"mode": a.graph_mode, "K": int(a.K), "kernel": a.graph_kernel, "tau": float(a.graph_tau),
                  "gate": float(a.gate), "layers": int(a.graph_layers), "learn_gate": bool(a.learn_gate),
                  "topo_hic_col": (a.topo_hic_col if uses_topo else None)},
        "ema": ({"decay": float(a.ema_decay), "warmup_epochs": float(a.ema_warmup_epochs)}
                if a.ema_decay is not None else None),
        "tag": tag, "seed": seed, "device": a.device, "log_every": int(a.log_every),
        "max_chunks_per_epoch": a.max_chunks_per_epoch,
        "run_id": run_id, "run_dir": run_dir, "exp_dir": exp_dir, "runs_root": runs_root,
        "exp_root": a.exp_root, "write_record": (not a.no_record and not a.val_only),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "protocol": ("honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; "
                     "select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 "
                     "built+evaluated once at the end (final mode only) with the best-val checkpoint"),
    }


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
        log(f"=== START {cfg['run_id']} soffritto_ext nf={cfg['n_features']} seed={cfg['seed']} "
            f"val_only={cfg['val_only']} loss={cfg['loss']} graph={cfg['graph']} ema={cfg['ema']} ===")
        write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
        arrays, data_meta = build_full_chrom_arrays(
            cfg["data_csv"], n_features=cfg["n_features"], hic_col=cfg.get("hic_col") or DEFAULT_HIC_COL,
            train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
            test_chroms=(cfg["test_chroms"] if len(cfg["test_chroms"]) else [6]),
            teacher_scaling="standard")
        if cfg["val_only"]:
            arrays["test"] = {}
        topo_stats = None
        g = cfg["graph"]
        if g["mode"] != "none":
            topo_stats = attach_topology(arrays, cfg["data_csv"], g["topo_hic_col"])
            log(f"topology: {topo_stats}")
            if g["mode"] == "input":
                diffuse_split(arrays, g["K"], g["kernel"], g["tau"], g["gate"])
        log("data rows: " + json.dumps({sp: {str(c): int(v["X"].shape[0]) for c, v in d.items()}
                                        for sp, d in arrays.items()}))
        hp = cfg["arch_hparams"]
        if g["mode"] == "hidden":
            model = build_soffritto_graph(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                          num_layers=hp["num_layers"], K=g["K"], kernel=g["kernel"],
                                          tau=g["tau"], gate=g["gate"], graph_layers=g["layers"],
                                          learn_gate=g["learn_gate"]).to(device)
            params = count_graph_params(model)
        else:
            model = build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                    num_layers=hp["num_layers"]).to(device)
            params = dict(count_params(model), params_graph=0)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        steps_per_epoch_est = sum(max(1, int(v["X"].shape[0]) // int(cfg["batch_size"]))
                                  for v in arrays["train"].values())
        ema = cfg["ema"]
        if ema is not None:
            warmup_steps = int(round(ema["warmup_epochs"] * steps_per_epoch_est))
            opt = EMAAdamW(named, [ema["decay"]], warmup_steps=warmup_steps, lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
        else:
            opt = torch.optim.AdamW([p for _, p in named], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        log(f"model: {type(model).__name__} hidden={hp['hidden_dim']} layers={hp['num_layers']} "
            f"params={params['params_total']} (graph {params['params_graph']}) chunk={cfg['batch_size']} "
            f"steps/epoch~{steps_per_epoch_est}")
        tcfg = {"batch_size": cfg["batch_size"], "max_chunks_per_epoch": cfg["max_chunks_per_epoch"],
                "grad_clip": cfg["grad_clip"], "log_every": cfg["log_every"]}
        loss_cfg = {"variant": cfg["loss"]["variant"], "eps": cfg["loss"]["eps"], "lam": cfg["loss"]["lam"],
                    "tau": cfg["loss"]["sinkhorn_tau"], "iters": cfg["loss"]["sinkhorn_iters"]}
        val_chrom = int(cfg["val_chroms"][0])
        val_arrays = {val_chrom: arrays["val"][val_chrom]}
        eval_model = build_soffritto_graph(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                           num_layers=hp["num_layers"], K=g["K"], kernel=g["kernel"],
                                           tau=g["tau"], gate=g["gate"], graph_layers=g["layers"],
                                           learn_gate=g["learn_gate"]).to(device) if g["mode"] == "hidden" else \
            build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"], num_layers=hp["num_layers"]).to(device)

        def eval_val(state: Dict[str, torch.Tensor]) -> float:
            eval_model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
            eval_model.eval()
            if g["mode"] == "hidden":
                return float(evaluate_graph_full_chrom(eval_model, val_arrays, device, compute_metrics=False)["kl"])
            return float(evaluate_soffritto_full_chrom(eval_model, val_arrays, device, compute_metrics=False)["kl"])

        arms = ["raw"] + ([f"ema{ema['decay']}"] if ema is not None else [])
        best: Dict[str, Dict[str, Any]] = {arm: {"val": float("inf"), "epoch": -1, "state": None} for arm in arms}
        history: List[Dict[str, Any]] = []
        best_raw = float("inf"); best_raw_epoch = -1
        bad_epochs = 0; epochs_run = 0
        for epoch in range(cfg["epochs"]):
            tr = train_one_epoch_ext(model, arrays["train"], opt, device, tcfg, log, epoch, cfg["seed"],
                                     loss_cfg, g["mode"])
            raw_kl = eval_val(model.state_dict())
            if not np.isfinite(raw_kl):
                raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
            epochs_run = epoch + 1
            if raw_kl < (best_raw - cfg["min_delta"]):
                best_raw, best_raw_epoch, bad_epochs = raw_kl, epochs_run, 0
                best["raw"] = {"val": raw_kl, "epoch": epochs_run,
                               "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            else:
                bad_epochs += 1
            rec: Dict[str, Any] = {"epoch": epochs_run, "train_kl": tr["train_kl"], "train_loss": tr["train_loss"],
                                   "train_aux": tr["train_aux"], "val_kl": raw_kl, "best_val_kl": best_raw,
                                   "best_epoch": best_raw_epoch, "epoch_sec": tr["epoch_sec"],
                                   "ms_per_step": tr["ms_per_step"], "steps": tr["steps"]}
            if ema is not None:
                st = opt.shadow_state(ema["decay"])
                ekl = eval_val(st)
                rec[f"ema{ema['decay']}_val_kl"] = ekl
                if ekl < best[f"ema{ema['decay']}"]["val"] - cfg["min_delta"]:
                    best[f"ema{ema['decay']}"] = {"val": ekl, "epoch": epochs_run, "state": st}
            ms = mem_stats(device)
            rec.update({"mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
                        "mem_mps_driver_mb": ms.get("mps_driver_mb")})
            history.append(rec)
            ema_note = ""
            if ema is not None:
                ema_key = "ema%s_val_kl" % ema["decay"]
                ema_note = " | ema%s=%.5f" % (ema["decay"], rec[ema_key])
            log(f"epoch {epochs_run}/{cfg['epochs']} loss={tr['train_loss']:.5f} train_kl={tr['train_kl']:.5f} "
                f"aux={tr['train_aux']:.5f} val_kl={raw_kl:.5f} best={best_raw:.5f}@{best_raw_epoch} "
                f"ep_sec={tr['epoch_sec']:.1f}{ema_note}")
            if bad_epochs >= cfg["patience"]:
                log(f"early stop at epoch {epochs_run} (raw val no improvement for {cfg['patience']} epochs)")
                break

        # ---- persist best checkpoints per arm (reload-verified) ----
        arm_paths: Dict[str, str] = {}
        for arm, b in best.items():
            if b["state"] is None:
                continue
            fname = "best_model.pt" if arm == "raw" else f"ema_{arm[3:]}_best_model.pt"
            pth = os.path.join(run_dir, fname)
            eval_model.load_state_dict({k: v.to(device) for k, v in b["state"].items()}, strict=True)
            save_checkpoint(pth, eval_model, cfg, {"arm": arm, "epoch": b["epoch"], "val_kl": b["val"]})
            arm_paths[arm] = pth

        def full_eval(state: Dict[str, torch.Tensor], split: str):
            eval_model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
            eval_model.eval()
            out = {"metrics": {}, "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)),
                   "row_idx": np.zeros((0,), np.int64)}
            if split == "test" and not arrays.get(split):
                return out
            per = {}
            logps, ys, idxs = [], [], []
            kl_sum, n = 0.0, 0
            for c in sorted(arrays[split].keys()):
                if g["mode"] == "hidden":
                    ev = evaluate_graph_full_chrom(eval_model, {c: arrays[split][c]}, device, compute_metrics=True)
                else:
                    ev = evaluate_soffritto_full_chrom(eval_model, {c: arrays[split][c]}, device, compute_metrics=True)
                per[str(int(c))] = {"rows": ev["n_rows"], "metrics": ev["metrics"],
                                    "window_matched_kl": ev["window_matched_metrics"]["KL_batchmean_rows"]}
                logps.append(ev["logp"]); ys.append(ev["y"]); idxs.append(arrays[split][c]["row_idx"])
                kl_sum += ev["metrics"]["KL_batchmean_rows"] * ev["n_rows"]; n += ev["n_rows"]
            lp = np.concatenate(logps); yy = np.concatenate(ys)
            mm = compute_metrics_from_logp(lp, yy)
            mm["KL_batchmean_rows"] = float(kl_sum / n)
            return {"metrics": mm, "per_chrom": per, "logp": lp, "y": yy, "row_idx": np.concatenate(idxs)}

        final: Dict[str, Any] = {"best_epoch": best_raw_epoch, "epochs_run": epochs_run,
                                 "epochs_cap": cfg["epochs"], "cap_binding": bool(epochs_run >= cfg["epochs"]),
                                 "arms": {}}
        preds: Dict[str, Any] = {}
        for arm, b in best.items():
            if b["state"] is None:
                continue
            payload = load_model_state(arm_paths[arm])
            state = payload["model_state_dict"]
            ve = full_eval(state, "val")
            te = full_eval(state, "test")
            rd = abs(float(ve["metrics"]["KL_batchmean_rows"]) - float(b["val"]))
            final["arms"][arm] = {"best_val_kl": b["val"], "best_epoch": b["epoch"], "val": ve["metrics"],
                                  "val_per_chrom": ve["per_chrom"], "val_reload_check_abs_delta": rd}
            if te["metrics"]:
                final["arms"][arm]["test"] = te["metrics"]
                final["arms"][arm]["test_per_chrom"] = te["per_chrom"]
                log(f"TEST (once) arm {arm} @ep{b['epoch']}: KL={te['metrics']['KL']:.5f} Sp={te['metrics']['SpearmanR']:.4f}")
            log(f"VAL arm {arm} @ep{b['epoch']}: KL={ve['metrics']['KL']:.5f} (reload delta {rd:.2e})")
            preds[f"{arm}_val_logp"] = ve["logp"]; preds[f"{arm}_val_y"] = ve["y"].astype(np.float32)
            preds[f"{arm}_val_row_indices"] = ve["row_idx"]
            if te["metrics"]:
                preds[f"{arm}_test_logp"] = te["logp"]; preds[f"{arm}_test_y"] = te["y"].astype(np.float32)
                preds[f"{arm}_test_row_indices"] = te["row_idx"]

        duration = time.time() - t_start
        if len(arms) > 1:
            np.savez_compressed(os.path.join(run_dir, "predictions_all_arms.npz"), **preds)
        npz = {"val_logp": preds["raw_val_logp"], "val_y": preds["raw_val_y"],
               "val_row_indices": preds["raw_val_row_indices"]}
        if "raw_test_logp" in preds:
            npz.update({"test_logp": preds["raw_test_logp"], "test_y": preds["raw_test_y"],
                        "test_row_indices": preds["raw_test_row_indices"]})
        np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"), **npz)
        peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
        peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in history)
        ep_med = sorted(h["epoch_sec"] for h in history)[len(history) // 2]
        hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                    "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                    "system_memory": system_memory_info(), "epoch_sec_median": ep_med,
                    "steps_per_epoch": history[0]["steps"] if history else None}
        model_info = {"name": f"{type(model).__name__}(enc_in={cfg['n_features']})", **params,
                      "arch_hparams": hp, "loss": cfg["loss"], "graph": cfg["graph"],
                      "ema": cfg["ema"], "topology_stats": topo_stats}
        metrics_json = {"final": final, "history": history, "duration_seconds": duration,
                        "hardware": hardware, "model": model_info, "run_id": cfg["run_id"],
                        "arch": "soffritto_ext", "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                        "seed": cfg["seed"], "cell": cfg["cell"], "data_csv": cfg["data_csv"],
                        "csv_sha256": data_meta["csv_sha256"], "tag": cfg["tag"],
                        "loss": cfg["loss"], "graph": cfg["graph"], "primary_arm": "raw",
                        "val_only": cfg["val_only"]}
        write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
        concl = (f"soffritto_ext[{cfg['tag']}] {cfg['n_features']}f seed {cfg['seed']}: raw best val "
                 f"{best['raw']['val']:.5f}@ep{best['raw']['epoch']}")
        for arm, b in best.items():
            if arm == "raw" or b["state"] is None:
                continue
            a_ = final["arms"][arm]
            concl += (f"; {arm} val {b['val']:.5f}@ep{b['epoch']}"
                      + (f" test {a_['test']['KL']:.5f}" if "test" in a_ else ""))
        if cfg["write_record"]:
            env = environment_info(device); env["created_at"] = now_iso()
            env["system_memory"] = system_memory_info()
            git = git_info()
            write_experiment_record(
                exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
                objective=cfg.get("objective") or f"Extended Soffritto ({cfg['tag']})",
                status="completed", model_info=model_info,
                dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": data_meta["csv_sha256"],
                         "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                         "rows": data_meta["csv_rows"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"]},
                seed=cfg["seed"], code={"git_commit": git.get("git_commit"), "branch": git.get("branch"),
                                        "dirty": git.get("dirty"), "entrypoint": "transofritto/archzoo_hic/train_soffritto_ext.py"},
                environment=env, hyperparameters=cfg, metrics=metrics_json, eval_protocol=cfg["protocol"],
                artifacts={"checkpoints": sorted(arm_paths.values()),
                           "predictions": os.path.join(run_dir, "test_predictions.npz"),
                           "reports": [os.path.join(run_dir, "metrics.json")],
                           "log": os.path.join(run_dir, "train.log")},
                hardware=hardware, duration_seconds=duration,
                tags=list(cfg.get("tags") or []) + ["H1", "soffritto", "soffritto_ext", f"{cfg['n_features']}f"],
                conclusion=concl, notes=cfg.get("notes") or "", command=command, history=history)
        write_json(os.path.join(run_dir, "run_meta.json"), {
            "run_id": cfg["run_id"], "arch": "soffritto_ext", "seed": cfg["seed"],
            "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "epochs_run": epochs_run,
            "best_epoch_raw": best_raw_epoch, "best_val_kl_raw": best_raw, "cap_binding": final["cap_binding"],
            "arms": {k: {"val": v["val"], "epoch": v["epoch"]} for k, v in best.items() if v["state"] is not None},
            "duration_seconds": duration, "params": params, "device": str(device), "command": command,
            "tag": cfg["tag"], "loss": cfg["loss"], "graph": cfg["graph"], "val_only": cfg["val_only"]})
        print(f"[result] status=completed run_id={cfg['run_id']} raw_val={best['raw']['val']:.6f}@ep{best['raw']['epoch']} "
              + " ".join(f"{k}={v['val']:.6f}@{v['epoch']}" for k, v in best.items() if k != 'raw' and v['state'] is not None)
              + f" epochs_run={epochs_run} duration={duration:.1f}s")
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        print(f"[result] status=failed run_id={cfg['run_id']} error={type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
