#!/usr/bin/env python
"""Unified trainer for the final pipeline: soffritto | stack | timemixer x intra | loclo | loco.

One command trains (and evaluates) any of the three beating families under any protocol with
identical bookkeeping: deterministic seeding, train-only protocol scalers, val-only model
selection / early stopping, optional EMA / SWA weight-averaging arms tracked inside the same
run, a single test evaluation at the end with each arm's best-val checkpoint, strict reload
verification, and full run records.

Examples (PYTHONPATH=repo, from the project dir)::

    # H1 intra, stack residual, 9f, seed 42
    python -m transofritto.final_pipeline.train --model stack --protocol intra --cell H1 \
        --n_features 9 --config '{"model_type":"conv","context":8,"hidden":64,"layers":3,"dropout":0.0}' \
        --lr 2.449e-3 --weight_decay 2.726e-4 --lam 0.02837 --epochs 200 --patience 30 --seed 42

    # H1 intra, Soffritto + EMA/SWA decay sweep in one run (val-only = no test split)
    python -m transofritto.final_pipeline.train --model soffritto --protocol intra --cell H1 \
        --n_features 9 --ema_decays 0.999 0.9995 0.9999 0.99995 0.99999 --swa_windows 3 5 8 \
        --epochs 300 --patience 60 --seed 42 --val_only --run_id fp_soffritto_tune_9f_s42

    # LOCLO fold (held-out cell HCT116), TimeMixer 10f, seed 42
    python -m transofritto.final_pipeline.train --model timemixer --protocol loclo --cell HCT116 \
        --n_features 10 --config '{"d_model":64,"e_layers":4,"n_scales":3,"moving_avg":7,"seg_len":512,"d_ff_factor":4,"residual":true,"head_mode":"finest","dropout":0.1}' \
        --lr 1.8e-3 --weight_decay 0.0939 --epochs 1500 --patience 150 --seed 42
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import numpy as np
import torch

from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json
from transofritto.archzoo_hic.stack_data import kl_batchmean_np
from transofritto.archzoo_hic.train_ema_soffritto import EMAAdamW, mean_state
from transofritto.hic_hybrid.exp import (Logger, environment_info, git_info, now_iso, select_device,
                                         set_seed, system_memory_info)
from transofritto.multiarch_hic.record import format_command

from .cells import CELLS, DEFAULT_HIC_COL, HIC_COL_CHOICES, N_CLASSES
from .core import (StackSegments, evaluate_split, mem_row, prepare_stack_inputs, prepare_tensors,
                   train_epoch_soffritto, train_epoch_stack, train_epoch_timemixer)
from .data import PROTOCOLS, build_protocol_data, protocol_tag
from .models import (FAMILIES, MODEL_DEFAULTS, TRAIN_DEFAULTS, build_model, family_tag,
                     normalize_model_config, param_counts)
from .paths import EXP_ROOT_DEFAULT, FINAL_RUNS_DIR, HPO_DIR
from .teachers import load_frozen_teacher, resolve_teacher, teacher_logp_for_data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=str, required=True, choices=list(FAMILIES))
    p.add_argument("--protocol", type=str, required=True, choices=list(PROTOCOLS))
    p.add_argument("--cell", type=str, required=True, choices=list(CELLS),
                   help="intra/loco: target cell; loclo: the held-out cell")
    p.add_argument("--fold", type=int, default=None, help="loco: outer test chromosome t")
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--config", type=str, default="{}", help="JSON dict (or @path) of model hyperparameters")
    for k, v in (("lr", 1e-3), ("weight_decay", 0.01), ("grad_clip", 1.0), ("min_delta", 1e-5)):
        p.add_argument(f"--{k}", type=float, default=v)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=None,
                   help="soffritto: chunk length; timemixer: segments per batch (defaults by family)")
    p.add_argument("--seg_len", type=int, default=None, help="stack: training segment length")
    p.add_argument("--seg_batch", type=int, default=None, help="stack: segments per step")
    p.add_argument("--eval_len", type=int, default=None, help="stack: eval segment length")
    p.add_argument("--lam", type=float, default=None, help="stack: residual L2 penalty weight on delta")
    p.add_argument("--ema_decays", nargs="*", type=float, default=[])
    p.add_argument("--ema_warmup_epochs", type=float, default=1.0)
    p.add_argument("--swa_windows", nargs="*", type=int, default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_only", action="store_true", help="never build/evaluate the test split (HPO)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="smoke only")
    p.add_argument("--max_train_rows", type=int, default=None, help="smoke only (subsample train rows)")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--save_checkpoints", type=int, default=None,
                   help="write best checkpoints (default: on for final runs, off for --val_only)")
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--primary_arm", type=str, default=None)
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def _load_config_arg(s: str) -> Dict[str, Any]:
    s = (s or "").strip()
    if not s:
        return {}
    if s.startswith("@"):
        with open(s[1:]) as f:
            return json.load(f)
    cfg = json.loads(s)
    if not isinstance(cfg, dict):
        raise ValueError("--config must be a JSON object")
    return cfg


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    family = a.model
    nf = int(a.n_features)
    tdef = TRAIN_DEFAULTS[family]
    mcfg = normalize_model_config(family, _load_config_arg(a.config))
    seed = int(a.seed)
    ptag = protocol_tag(a.protocol, a.cell, a.fold)
    batch_size = int(a.batch_size if a.batch_size is not None else tdef["batch_size"]) if tdef["batch_size"] else None
    seg_len = int(a.seg_len if a.seg_len is not None else (tdef["seg_len"] or 0)) or None
    seg_batch = int(a.seg_batch if a.seg_batch is not None else (tdef["seg_batch"] or 0)) or None
    eval_len = int(a.eval_len if a.eval_len is not None else (tdef["eval_len"] or 0)) or None
    lam = float(a.lam if a.lam is not None else tdef.get("lam", 0.0))
    decays = [float(d) for d in (a.ema_decays or [])]
    windows = [int(w) for w in (a.swa_windows or [])]
    ema_tag = ("_ema" if (decays or windows) else "")
    auto_id = (f"fp_{family}_{ptag}_{family_tag(family, mcfg)}{ema_tag}_{nf}f_s{seed}")
    run_id = a.run_id or auto_id
    runs_root = a.runs_root or str(FINAL_RUNS_DIR)
    run_dir = os.path.join(runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    save_ckpt = (not a.val_only) if a.save_checkpoints is None else bool(int(a.save_checkpoints))
    cfg: Dict[str, Any] = {
        "run_id": run_id, "family": family, "protocol": a.protocol, "protocol_tag": ptag,
        "cell": a.cell, "fold": (int(a.fold) if a.fold is not None else None),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "model_config": mcfg, "tag": family_tag(family, mcfg),
        "lr": float(a.lr), "weight_decay": float(a.weight_decay), "grad_clip": float(a.grad_clip),
        "optimizer": ("AdamW+EMA/SWA" if (decays or windows) else "AdamW"), "lr_schedule": "constant",
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "batch_size": batch_size, "seg_len": seg_len, "seg_batch": seg_batch, "eval_len": eval_len,
        "lam": (lam if family == "stack" else None),
        "ema_decays": decays, "ema_warmup_epochs": float(a.ema_warmup_epochs), "swa_windows": windows,
        "early_stop_criterion": ("raw-arm patience" if not (decays or windows)
                                 else "any-arm patience (stop when every tracked arm has gone `patience` epochs without its own best)"),
        "seed": seed, "device": a.device, "val_only": bool(a.val_only),
        "log_every": int(a.log_every), "max_chunks_per_epoch": a.max_chunks_per_epoch,
        "max_train_rows": a.max_train_rows, "save_checkpoints": save_ckpt,
        "primary_arm": a.primary_arm, "run_dir": run_dir, "runs_root": runs_root,
        "exp_dir": exp_dir, "exp_root": a.exp_root,
        "write_record": bool((not a.no_record) and (not a.val_only) and a.max_train_rows is None),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "protocol_description": (
            "train chroms excl. val/test; protocol scalers fit on training rows only; select/early-stop "
            "on val split full-coverage KL; test evaluated once at the end with the best-val checkpoint "
            "(final mode only); intra: train all cell chroms \\ {6,9}, val chr6, test chr9; loclo: pooled "
            "4-cell train rows + one global scaler, val = chr6 of the 4 training cells (aggregate), test = "
            "held-out cell chr9; loco: fold t, val = chr6 (or chr5 if t==6), train = all \\ {t, v(t)}, test = t"),
    }
    return cfg


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _steps_estimate(family: str, cfg: Dict[str, Any], train_in: Dict[str, Any], model=None) -> int:
    if family == "soffritto":
        return sum(max(1, int(e["X"].shape[0]) // int(cfg["batch_size"])) for e in train_in.values())
    if family == "timemixer":
        S = int(model.seg_len)
        n = sum(max(1, int(round(int(e["X"].shape[0]) / float(S)))) for e in train_in.values())
        return int(math.ceil(n / max(1, int(cfg["batch_size"]))))
    k = int(model.context)
    n = 0
    for e in train_in.values():
        L = int(e["inp"].shape[0])
        n += int(math.ceil(L / float(cfg["seg_len"])))
    return int(math.ceil(n / max(1, int(cfg["seg_batch"]))))


def _save_ckpt(path: str, model: torch.nn.Module, cfg: Dict[str, Any], meta: Dict[str, Any]) -> None:
    payload = {"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "cfg": jsonable(cfg), "meta": jsonable(meta), "format_version": 2}
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_ckpt_state(path: str) -> Dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload["model_state_dict"]


def run_experiment(cfg: Dict[str, Any], device: Optional[torch.device] = None,
                   log=None, command: Optional[str] = None, echo: bool = False,
                   epoch_callback: Optional[Any] = None) -> Dict[str, Any]:
    """Train + select on val + evaluate once + persist.  Returns a result dict."""
    t_start = time.time()
    family = cfg["family"]
    nf = int(cfg["n_features"])
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    if log is None:
        log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]", echo=echo)
    command = command or format_command()
    if device is None:
        device = select_device(cfg.get("device", "auto"))
    set_seed(int(cfg["seed"]))
    write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
    include_test = not bool(cfg["val_only"])
    try:
        log(f"=== START {cfg['run_id']} family={family} protocol={cfg['protocol_tag']} nf={nf} "
            f"seed={cfg['seed']} val_only={cfg['val_only']} device={device} "
            f"model_config={json.dumps(cfg['model_config'])} lr={cfg['lr']} wd={cfg['weight_decay']} "
            f"epochs={cfg['epochs']} patience={cfg['patience']} ema={cfg['ema_decays']} swa={cfg['swa_windows']} ===")
        data = build_protocol_data(cfg["protocol"], cell=cfg["cell"], fold=cfg["fold"], n_features=nf,
                                   hic_col=(cfg.get("hic_col") or DEFAULT_HIC_COL),
                                   include_test=include_test, max_train_rows=cfg.get("max_train_rows"))
        if cfg["val_only"]:
            assert data["splits"]["test"] == {}, "val_only must not build the test split"
        meta = data["meta"]
        log("data rows: " + json.dumps({sp: {k: int(v["Y"].shape[0]) for k, v in data["splits"][sp].items()}
                                        for sp in ("train", "val", "test")}) +
            f" scaler_fit_rows={meta['scaler_fit_rows']} data_id={meta['data_id']}")

        teacher_info = None
        if family == "stack":
            desc = resolve_teacher(meta)
            teacher, teacher_info = load_frozen_teacher(desc, device)
            tlogp = teacher_logp_for_data(data, teacher, teacher_info, device,
                                          verify_keys=tuple(data["splits"]["val"].keys())[:1])
            sp_keys = ["train", "val"] + (["test"] if include_test else [])
            stack_in = prepare_stack_inputs(data["splits"], tlogp, nf, keys=sp_keys)
            train_in, val_in = stack_in["train"], stack_in["val"]
            test_in = stack_in.get("test", {})
        else:
            tens = prepare_tensors(data["splits"], keys=("train", "val", "test"))
            train_in, val_in, test_in = tens["train"], tens["val"], tens["test"]

        model = build_model(family, nf, cfg["model_config"]).to(device)
        params = param_counts(model)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        decays = [float(d) for d in cfg["ema_decays"]]
        windows = [int(w) for w in cfg["swa_windows"]]
        steps_est = _steps_estimate(family, cfg, train_in, model)
        if decays:
            warmup_steps = int(round(float(cfg["ema_warmup_epochs"]) * steps_est))
            opt = EMAAdamW(named, decays, warmup_steps=warmup_steps, lr=float(cfg["lr"]),
                           weight_decay=float(cfg["weight_decay"]))
        else:
            warmup_steps = 0
            opt = torch.optim.AdamW([p for _, p in named], lr=float(cfg["lr"]),
                                    weight_decay=float(cfg["weight_decay"]))
        log(f"model: {type(model).__name__} params={params['params_total']} config={json.dumps(cfg['model_config'])} "
            f"steps/epoch~{steps_est} ema_warmup_steps={warmup_steps}")
        eval_model = None
        if decays or windows:
            eval_model = build_model(family, nf, cfg["model_config"]).to(device)
            eval_model.eval()

        # ---- training loop with per-arm best-val tracking ----
        arms: Dict[str, Dict[str, Any]] = {"raw": {"val": float("inf"), "epoch": -1, "state": None}}
        for d in decays:
            arms[f"ema{d}"] = {"val": float("inf"), "epoch": -1, "state": None}
        for W in windows:
            arms[f"swa{W}"] = {"val": float("inf"), "epoch": -1, "state": None}
        swa_buf: collections.deque = collections.deque(maxlen=max(windows) if windows else 1)
        rng_stack = np.random.default_rng(int(cfg["seed"]) * 100003) if family == "stack" else None
        seg_stack = None
        if family == "stack":
            k = int(model.context)
            seg_stack = StackSegments({kk: v["inp"] for kk, v in train_in.items()},
                                      {kk: v["Y"] for kk, v in train_in.items()},
                                      T=int(cfg["seg_len"]), k=k)
            log(f"stack segments: {len(seg_stack)} (seg_len={cfg['seg_len']}, halo k={k}, "
                f"seg_batch={cfg['seg_batch']}, steps/epoch={math.ceil(len(seg_stack) / int(cfg['seg_batch']))}, "
                f"lam={cfg['lam']})")
        eval_kw = {"eval_len": int(cfg["eval_len"] or 1024)}

        history: List[Dict[str, Any]] = []
        epochs_run = 0
        stop_reason = "cap"
        min_delta = float(cfg["min_delta"])
        for epoch in range(int(cfg["epochs"])):
            if family == "soffritto":
                tr = train_epoch_soffritto(model, train_in, opt, device, int(cfg["batch_size"]),
                                           float(cfg["grad_clip"]), int(cfg["seed"]), epoch,
                                           cfg.get("max_chunks_per_epoch"))
            elif family == "timemixer":
                tr = train_epoch_timemixer(model, train_in, opt, device, int(cfg["batch_size"]),
                                           float(cfg["grad_clip"]), int(cfg["seed"]), epoch,
                                           cfg.get("max_chunks_per_epoch"))
            else:
                tr = train_epoch_stack(model, seg_stack, opt, device, int(cfg["seg_len"]),
                                       int(cfg["seg_batch"]), float(cfg["lam"]), float(cfg["grad_clip"]),
                                       rng_stack, epoch, cfg.get("max_chunks_per_epoch"))
            ev = evaluate_split(family, model, val_in, device, compute_metrics=False, **eval_kw)
            vkl = float(ev["kl"])
            if not math.isfinite(vkl):
                raise RuntimeError(f"non-finite val KL at epoch {epoch + 1}")
            epochs_run = epoch + 1
            if vkl < arms["raw"]["val"] - min_delta:
                arms["raw"] = {"val": vkl, "epoch": epochs_run,
                               "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            rec: Dict[str, Any] = {"epoch": epochs_run, "train_kl": tr["train_kl"], "val_kl": vkl,
                                   "best_val_kl": arms["raw"]["val"], "best_epoch": arms["raw"]["epoch"],
                                   "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
                                   "steps": tr["steps"], "rows": tr["rows"], **mem_row(device)}
            if "train_reg" in tr:
                rec["train_reg"] = tr["train_reg"]
            # EMA arms
            for d in decays:
                st = opt.shadow_state(d)
                eval_model.load_state_dict({kk: v.to(device) for kk, v in st.items()}, strict=True)
                ee = evaluate_split(family, eval_model, val_in, device, compute_metrics=False, **eval_kw)
                a = arms[f"ema{d}"]
                rec[f"ema{d}_val_kl"] = float(ee["kl"])
                if float(ee["kl"]) < a["val"] - min_delta:
                    arms[f"ema{d}"] = {"val": float(ee["kl"]), "epoch": epochs_run, "state": st}
                rec[f"ema{d}_best_val_kl"] = arms[f"ema{d}"]["val"]
                rec[f"ema{d}_best_epoch"] = arms[f"ema{d}"]["epoch"]
            # SWA arms (epoch-end weight snapshots)
            if windows:
                swa_buf.append({kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()})
                for W in windows:
                    if len(swa_buf) >= W:
                        st = mean_state(list(swa_buf)[-W:])
                        eval_model.load_state_dict({kk: v.to(device) for kk, v in st.items()}, strict=True)
                        ee = evaluate_split(family, eval_model, val_in, device, compute_metrics=False, **eval_kw)
                        a = arms[f"swa{W}"]
                        rec[f"swa{W}_val_kl"] = float(ee["kl"])
                        if float(ee["kl"]) < a["val"] - min_delta:
                            arms[f"swa{W}"] = {"val": float(ee["kl"]), "epoch": epochs_run, "state": st}
                        rec[f"swa{W}_best_val_kl"] = arms[f"swa{W}"]["val"]
                        rec[f"swa{W}_best_epoch"] = arms[f"swa{W}"]["epoch"]
            history.append(rec)
            if cfg.get("log_every") and (epochs_run % int(cfg["log_every"]) == 0 or epochs_run == 1):
                log(f"epoch {epochs_run}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={vkl:.5f} "
                    f"best={arms['raw']['val']:.5f}@{arms['raw']['epoch']} ep_sec={tr['epoch_sec']:.2f}"
                    + "".join(f" ema{d}={rec[f'ema{d}_val_kl']:.5f}" for d in decays if f"ema{d}_val_kl" in rec)
                    + "".join(f" swa{W}={rec.get(f'swa{W}_val_kl', float('nan')):.5f}" for W in windows))
            if epoch_callback is not None:
                epoch_callback(epochs_run, float(arms["raw"]["val"]))   # may raise (e.g. optuna.TrialPruned)
            # any-arm early stopping: every tracked arm has gone `patience` epochs without its own best
            max_best_epoch = max(a["epoch"] for a in arms.values() if a["state"] is not None)
            if epochs_run - max_best_epoch >= int(cfg["patience"]):
                stop_reason = "early_stop"
                log(f"early stop at epoch {epochs_run} (patience {cfg['patience']} satisfied for all arms; "
                    f"last arm improvement at epoch {max_best_epoch})")
                break
        if arms["raw"]["state"] is None:
            raise RuntimeError("no finite val KL reached")

        # ---- primary arm ----
        if cfg.get("primary_arm"):
            primary = cfg["primary_arm"]
        elif decays or windows:
            cand = [(a["val"], name) for name, a in arms.items() if name != "raw" and a["state"] is not None]
            primary = min(cand)[1] if cand else "raw"
        else:
            primary = "raw"

        # ---- persist checkpoints (per arm) ----
        ckpt_paths: Dict[str, str] = {}
        if cfg.get("save_checkpoints", True):
            for name, a in arms.items():
                if a["state"] is None:
                    continue
                fname = "best_model.pt" if name == "raw" else f"{name}_best_model.pt"
                pth = os.path.join(run_dir, fname)
                model.load_state_dict({kk: v.to(device) for kk, v in a["state"].items()}, strict=True)
                _save_ckpt(pth, model, cfg, {"arm": name, "epoch": a["epoch"], "val_kl": a["val"]})
                ckpt_paths[name] = pth

        # ---- final evaluation: val (+ test once) from the (reloaded) best-val checkpoints ----
        final_arms: Dict[str, Any] = {}
        preds: Dict[str, Any] = {}
        eval_model = eval_model or build_model(family, nf, cfg["model_config"]).to(device)
        for name, a in arms.items():
            if a["state"] is None:          # arm never reached a finite val (e.g. SWA window > epochs run)
                continue
            if cfg.get("save_checkpoints", True):
                state = _load_ckpt_state(ckpt_paths[name])     # strict reload from disk
            else:
                state = a["state"]
            eval_model.load_state_dict({kk: v.to(device) for kk, v in state.items()}, strict=True)
            eval_model.eval()
            ve = evaluate_split(family, eval_model, val_in, device, compute_metrics=True, **eval_kw)
            rd = abs(float(ve["metrics"]["KL_batchmean_rows"]) - float(a["val"]))
            fa: Dict[str, Any] = {"best_val_kl": float(a["val"]), "best_epoch": int(a["epoch"]),
                                  "val": ve["metrics"], "val_per_key": ve["per_key"],
                                  "val_reload_check_abs_delta": float(rd)}
            if rd > 1e-9:
                raise AssertionError(f"reload check failed for arm {name}: delta {rd}")
            arm_preds = {"val_logp": ve["logp"], "val_y": ve["y"].astype(np.float32),
                         "val_row_indices": ve["row_idx"]}
            if family == "stack":
                for kk, e in val_in.items():
                    ve["per_key"][kk]["teacher_kl"] = kl_batchmean_np(e["inp"][:, :N_CLASSES], e["Y"])
            log(f"VAL [{name}] @ep{a['epoch']}: KL={ve['metrics']['KL']:.5f} Sp={ve['metrics']['SpearmanR']:.4f} "
                f"(reload delta {rd:.2e})")
            if include_test and test_in:
                te = evaluate_split(family, eval_model, test_in, device, compute_metrics=True, **eval_kw)
                fa["test"] = te["metrics"]
                fa["test_per_key"] = te["per_key"]
                arm_preds.update({"test_logp": te["logp"], "test_y": te["y"].astype(np.float32),
                                  "test_row_indices": te["row_idx"]})
                if family == "stack":
                    for kk, e in test_in.items():
                        te["per_key"][kk]["teacher_kl"] = kl_batchmean_np(e["inp"][:, :N_CLASSES], e["Y"])
                log(f"TEST (once) [{name}] @ep{a['epoch']}: KL={te['metrics']['KL']:.5f} "
                    f"Sp={te['metrics']['SpearmanR']:.4f}")
            for kk, vv in arm_preds.items():
                preds[f"{name}_{kk}"] = vv
            final_arms[name] = fa
            a["state"] = None
        for kk, vv in list(preds.items()):
            if kk.startswith(f"{primary}_"):
                preds[kk[len(primary) + 1:]] = vv
        if cfg.get("save_checkpoints", True):
            np.savez_compressed(os.path.join(run_dir, "predictions.npz"), **preds)
        duration = time.time() - t_start
        raw_arm = final_arms["raw"]
        final: Dict[str, Any] = {
            "best_epoch": raw_arm["best_epoch"], "epochs_run": epochs_run, "epochs_cap": int(cfg["epochs"]),
            "cap_binding": bool(epochs_run >= int(cfg["epochs"])), "stop_reason": stop_reason,
            "primary_arm": primary, "arms": final_arms,
            "arm_best_epochs": {n: a["epoch"] for n, a in arms.items()},
            "arm_best_val": {n: a["val"] for n, a in arms.items()},
        }
        peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
        peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in history)
        ep_med = sorted(h["epoch_sec"] for h in history)[len(history) // 2]
        hardware = {"device": str(device), "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver {peak_mps:.0f} MB",
                    "system_memory": system_memory_info(), "epoch_sec_median": ep_med,
                    "steps_per_epoch": history[0]["steps"] if history else None,
                    "peak_rss_mb": peak_rss, "peak_mps_driver_mb": peak_mps}
        model_info = {"name": f"{type(model).__name__}(nf={nf})", **params, "family": family,
                      "model_config": cfg["model_config"], "teacher": teacher_info,
                      "averaging": ({"ema_decays": decays, "swa_windows": windows,
                                     "ema_warmup_epochs": cfg["ema_warmup_epochs"]} if (decays or windows) else None)}
        metrics_json = {"run_id": cfg["run_id"], "family": family, "protocol_tag": cfg["protocol_tag"],
                        "protocol": cfg["protocol"], "cell": cfg["cell"], "fold": cfg["fold"],
                        "n_features": nf, "hic_col": cfg["hic_col"], "seed": cfg["seed"],
                        "final": final, "history": history, "duration_seconds": duration,
                        "hardware": hardware, "model": model_info, "teacher": teacher_info,
                        "config": cfg, "data": {k: meta[k] for k in (
                            "protocol", "cell", "held_out", "fold", "tag", "n_features", "hic_col",
                            "selected_cols", "train_cells", "val_chrom", "test_chrom", "train_keys",
                            "val_keys", "test_keys", "train_chroms", "scaler_x", "scaler_t",
                            "scaler_fit_rows", "scaler_fit_rule", "rows", "csv_sha256", "data_id")},
                        "val_only": bool(cfg["val_only"])}
        write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
        env = environment_info(device)
        env["created_at"] = now_iso()
        env["system_memory"] = system_memory_info()
        git = git_info()
        write_json(os.path.join(run_dir, "run_meta.json"), jsonable({
            "run_id": cfg["run_id"], "created_at": env["created_at"], "git": git, "environment": env,
            "command": command, "config": cfg, "status": "completed", "duration_seconds": duration,
            "data_id": meta["data_id"]}))

        # ---- conclusion + experiment record ----
        parts = []
        for name, fa in final_arms.items():
            s = f"{name} val {fa['val']['KL']:.5f}@ep{fa['best_epoch']}"
            if "test" in fa:
                s += f" test {fa['test']['KL']:.5f}"
            parts.append(s)
        concl = (f"{family}[{cfg['tag']}] {cfg['protocol_tag']} {nf}f seed {cfg['seed']}: " + "; ".join(parts) +
                 f" | run {epochs_run}/{cfg['epochs']} ep, stop={stop_reason}, cap_binding={final['cap_binding']}, "
                 f"primary={primary}")
        if cfg["write_record"]:
            write_experiment_record(
                exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
                objective=cfg.get("objective") or f"{family} final-pipeline run ({cfg['protocol_tag']})",
                status="completed", model_info=model_info,
                dataset={"name": f"{cfg['cell']}_genomic_hic.csv", "version_or_hash": meta["csv_sha256"],
                         "split": f"protocol={cfg['protocol_tag']}; train keys={len(meta['train_keys'])}; "
                                  f"val keys={meta['val_keys']}; test keys={meta['test_keys']}",
                         "rows": sum(sum(v.values()) for v in meta["rows"].values()),
                         "n_features": nf, "hic_col": cfg["hic_col"], "data_id": meta["data_id"],
                         "scaler_fit_rule": meta["scaler_fit_rule"]},
                seed=cfg["seed"],
                code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                      "entrypoint": "transofritto/final_pipeline/train.py"},
                environment=env,
                hyperparameters={k: cfg[k] for k in ("family", "protocol", "protocol_tag", "cell", "fold",
                                                     "model_config", "lr", "weight_decay", "grad_clip", "lam",
                                                     "batch_size", "seg_len", "seg_batch", "eval_len", "epochs",
                                                     "patience", "min_delta", "ema_decays", "ema_warmup_epochs",
                                                     "swa_windows", "early_stop_criterion", "n_features",
                                                     "hic_col", "seed", "val_only")},
                metrics={"final": {n: {k: v for k, v in fa.items() if k != "val_per_key" and k != "test_per_key"}
                                   for n, fa in final_arms.items()},
                         "epochs_run": epochs_run, "cap_binding": final["cap_binding"],
                         "stop_reason": stop_reason, "primary_arm": primary},
                eval_protocol=cfg["protocol_description"],
                artifacts={"run_dir": run_dir, "metrics_json": os.path.join(run_dir, "metrics.json"),
                           "predictions": (os.path.join(run_dir, "predictions.npz") if cfg.get("save_checkpoints") else None),
                           "checkpoints": ckpt_paths,
                           "train_log": os.path.join(run_dir, "train.log")},
                hardware=hardware, duration_seconds=duration,
                tags=list(cfg.get("tags") or []) + [family, cfg["protocol_tag"], f"{nf}f"],
                conclusion=concl, notes=cfg.get("notes") or "", command=command, history=history,
                teacher=teacher_info)
        log(f"=== DONE {cfg['run_id']} duration={duration:.1f}s {concl} ===")
        return {"run_id": cfg["run_id"], "status": "completed", "run_dir": run_dir,
                "final": final, "metrics": metrics_json, "history": history,
                "duration_seconds": duration, "primary_arm": primary,
                "params": params, "data_id": meta["data_id"], "stopped_reason": stop_reason}
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "TrialPruned":
            log(f"trial pruned: {e}")
            raise
        import traceback
        log(f"!!! FAILED {cfg['run_id']}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        try:
            write_json(os.path.join(run_dir, "failure.json"),
                       {"run_id": cfg["run_id"], "error": f"{type(e).__name__}: {e}", "config": jsonable(cfg)})
        except Exception:  # noqa: BLE001
            pass
        raise


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    os.makedirs(cfg["run_dir"], exist_ok=True)
    log = Logger(os.path.join(cfg["run_dir"], "train.log"), prefix=f"[{cfg['run_id']}]")
    try:
        res = run_experiment(cfg, log=log, command=format_command())
        fa = res["final"]["arms"]
        print(f"[result] status=completed run_id={res['run_id']} primary={res['primary_arm']} "
              + " ".join(f"{n}:val={a_['val']['KL']:.5f}" + (f"/test={a_['test']['KL']:.5f}" if 'test' in a_ else "")
                         for n, a_ in fa.items())
              + f" epochs={res['final']['epochs_run']} stop={res['stopped_reason']} dur={res['duration_seconds']:.1f}s")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"[result] status=failed run_id={cfg['run_id']} error={type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
