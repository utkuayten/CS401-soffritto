#!/usr/bin/env python
"""Optuna HPO for the teacher-stacked residual corrector — VAL chr6 ONLY.

* data is built with ``test_chroms=[]``: the test chr9 split is never constructed, read or
  evaluated during tuning;
* the objective is the best val chr6 full-chromosome KL reached within the trial epoch cap
  (early stopping patience 40 on val chr6); MedianPruner on the best-so-far val KL;
* all trials are logged (TRIALS.md + trials.csv + sqlite study) in the run directory;
* no test metrics exist in this script at all.

Usage::

    PYTHONPATH=repo python repo/transofritto/archzoo_hic/tune_stack.py --n_features 9 \
        --trials 40 --timeout 1800 --epochs 120 --patience 40
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import optuna
import torch

from transofritto.archzoo_hic.paths import STACK_HPO_DIR, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_json
from transofritto.archzoo_hic.stack_data import build_stack_data, kl_batchmean_np, load_stack_teacher
from transofritto.archzoo_hic.stack_train import fit_stack
from transofritto.hic_hybrid.exp import Logger, now_iso, select_device, set_seed

CTX_CHOICES = {"conv": [0, 4, 8, 16, 32, 64], "mlp": [0, 4, 8, 16, 32, 64], "bilstm": [0, 4, 8, 16, 32, 64]}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default="HiC")
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--timeout", type=float, default=1800.0, help="seconds; study stops after this")
    p.add_argument("--epochs", type=int, default=120, help="trial epoch cap")
    p.add_argument("--patience", type=int, default=40, help="early-stopping patience inside a trial")
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--seg_len", type=int, default=256)
    p.add_argument("--seg_batch", type=int, default=16)
    p.add_argument("--eval_len", type=int, default=1024)
    p.add_argument("--n_startup_trials", type=int, default=8)
    p.add_argument("--n_warmup_epochs", type=int, default=40)
    p.add_argument("--prune_interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--study_name", type=str, default=None)
    p.add_argument("--no_rerun", action="store_true", help="(reserved) do not re-run existing study")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    nf = int(a.n_features)
    out_dir = a.out_dir or os.path.join(str(STACK_HPO_DIR), f"stack_{nf}f_s{a.seed}")
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    study_name = a.study_name or f"stack_resid_{nf}f_s{a.seed}"
    storage = f"sqlite:///{os.path.join(out_dir, 'study.db')}"
    log = Logger(os.path.join(out_dir, "tuner.log"), prefix=f"[tune_stack_{nf}f]")
    dev = select_device(a.device)
    csv = a.data_csv or default_data_csv(a.cell)
    log(f"=== tune_stack start nf={nf} trials={a.trials} timeout={a.timeout}s epochs={a.epochs} "
        f"patience={a.patience} device={dev} seed={a.seed} study={study_name} ===")
    teacher, _ = load_stack_teacher(a.cell, device=dev)
    # VAL ONLY: no test split built.
    data = build_stack_data(csv, n_features=nf, hic_col=a.hic_col,
                            val_chroms=[6], test_chroms=[], teacher=teacher, device=dev)
    assert data["arrays"]["test"] == {} and data["inp"]["test"] == {}, "test split must be empty in HPO"
    val_y = data["arrays"]["val"][6]["Y"].astype(np.float64)
    teacher_val = kl_batchmean_np(data["teacher_logp"]["val"][6], val_y)
    log(f"val chr6 rows={len(val_y)} teacher-only KL={teacher_val:.5f} train rows="
        f"{sum(v['X'].shape[0] for v in data['arrays']['train'].values())}")
    write_json(os.path.join(out_dir, "hpo_setup.json"), {
        "created_at": now_iso(), "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "cell": a.cell, "data_csv": csv, "csv_sha256": data["meta"]["csv_sha256"],
        "train_chroms": data["meta"]["train_chroms"], "val_chroms": [6], "test_chroms": [],
        "teacher_val_kl_chr6": teacher_val, "args": vars(a),
        "search_space": {"model_type": ["conv", "mlp", "bilstm"],
                         "context": CTX_CHOICES, "hidden": [32, 64, 128, 256], "layers": [1, 2, 3],
                         "lr": "log-uniform 1e-4..5e-3", "weight_decay": "log-uniform 1e-4..1e-1",
                         "lam": "log-uniform 1e-3..3.0", "dropout": [0.0, 0.1]},
        "optimizer": "AdamW, constant lr, grad_clip 1.0, seg_len 256, seg_batch 16, eval_len 1024",
        "pruning": {"pruner": "MedianPruner", "n_startup_trials": a.n_startup_trials,
                    "n_warmup_epochs": a.n_warmup_epochs, "interval": a.prune_interval},
    })

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=int(a.seed), multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=a.n_startup_trials,
                                         n_warmup_steps=a.n_warmup_epochs,
                                         interval_steps=int(a.prune_interval),
                                         n_min_trials=4)
    study = optuna.create_study(study_name=study_name, storage=storage, direction="minimize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        model_type = trial.suggest_categorical("model_type", ["conv", "mlp", "bilstm"])
        context = trial.suggest_categorical("context", CTX_CHOICES["conv"])  # same list for every model type (Optuna: no dynamic choices)
        hidden = trial.suggest_categorical("hidden", [32, 64, 128, 256])
        layers = trial.suggest_categorical("layers", [1, 2, 3])
        dropout = trial.suggest_categorical("dropout", [0.0, 0.1])
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
        lam = trial.suggest_float("lam", 1e-3, 3.0, log=True)
        cfg: Dict[str, Any] = {
            "cell": a.cell, "data_csv": csv, "n_features": nf,
            "hic_col": (a.hic_col if nf == 10 else None),
            "train_chroms": data["meta"]["train_chroms"], "val_chroms": [6], "test_chroms": [],
            "model_type": model_type, "context": int(context), "hidden": int(hidden),
            "layers": int(layers), "dropout": float(dropout), "lr": float(lr),
            "weight_decay": float(wd), "lam": float(lam), "grad_clip": 1.0,
            "seg_len": int(a.seg_len), "seg_batch": int(a.seg_batch), "eval_len": int(a.eval_len),
            "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
            "model_input": "stack", "seed": int(a.seed), "log_every": 0, "log_epochs": False,
            "teacher_ckpt": None, "teacher_hidden": None, "teacher_layers": None,
            "teacher_scaling": "standard",
        }
        tlog = Logger(os.path.join(out_dir, "logs", f"trial_{trial.number:03d}.log"),
                      prefix=f"[t{trial.number}]")

        def cb(epoch: int, best_val: float) -> None:
            if epoch % int(a.prune_interval) == 0:
                trial.report(float(best_val), step=int(epoch))
                if trial.should_prune():
                    raise optuna.TrialPruned(
                        f"pruned at epoch {epoch} best_val={best_val:.5f}")

        set_seed(int(a.seed))
        fit = fit_stack(cfg, dev, tlog, data=data, teacher=teacher, epoch_callback=cb)
        hist = [{k: h[k] for k in ("epoch", "train_kl", "train_reg", "val_kl", "best_val_kl",
                                   "epoch_sec", "delta_rms_val")} for h in fit["history"]]
        trial.set_user_attr("best_epoch", int(fit["best_epoch"]))
        trial.set_user_attr("epochs_run", int(fit["epochs_run"]))
        trial.set_user_attr("best_val_kl", float(fit["best_val_kl"]))
        trial.set_user_attr("params", int(fit["params"]["params_total"]))
        trial.set_user_attr("eff_context", int(fit["context"]))
        trial.set_user_attr("cap_binding", bool(fit["epochs_run"] >= int(a.epochs)))
        trial.set_user_attr("duration_sec", round(time.time() - t0, 2))
        trial.set_user_attr("history", json.dumps(hist))
        tlog(f"TRIAL {trial.number} done: val_kl={fit['best_val_kl']:.5f} @ep{fit['best_epoch']} "
             f"({fit['epochs_run']} ep, {time.time() - t0:.1f}s) model={model_type} ctx={context} "
             f"h={hidden} l={layers} drop={dropout} lr={lr:.2e} wd={wd:.2e} lam={lam:.3g}")
        return float(fit["best_val_kl"])

    t_start = time.time()
    try:
        study.optimize(objective, n_trials=int(a.trials), timeout=float(a.timeout),
                       gc_after_trial=True)
    except KeyboardInterrupt:
        log("KeyboardInterrupt — writing partial summary")
    elapsed = time.time() - t_start
    log(f"optimize finished in {elapsed:.1f}s; trials={len(study.trials)} states="
        f"{ {s: sum(1 for t in study.trials if t.state.name == s) for s in ('COMPLETE', 'PRUNED', 'FAIL')} }")

    # ---- persist trial table + markdown ----
    rows = []
    for t in study.trials:
        ua = t.user_attrs or {}
        rows.append({"number": int(t.number), "state": t.state.name,
                     "value_best_val_kl": (float(t.value) if t.value is not None else None),
                     "best_val_kl_attr": ua.get("best_val_kl"), "best_epoch": ua.get("best_epoch"),
                     "epochs_run": ua.get("epochs_run"), "params": ua.get("params"),
                     "cap_binding": ua.get("cap_binding"), "duration_sec": ua.get("duration_sec"),
                     **{k: v for k, v in t.params.items()}})
    import csv as _csv
    keys = ["number", "state", "value_best_val_kl", "best_val_kl_attr", "best_epoch", "epochs_run",
            "params", "cap_binding", "duration_sec", "model_type", "context", "hidden", "layers",
            "dropout", "lr", "weight_decay", "lam"]
    with open(os.path.join(out_dir, "trials.csv"), "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    write_json(os.path.join(out_dir, "trials.json"), rows)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    complete_sorted = sorted(complete, key=lambda t: float(t.value))
    best = complete_sorted[0] if complete_sorted else None
    best_any = sorted([t for t in study.trials if t.value is not None], key=lambda t: float(t.value))
    best = best or (best_any[0] if best_any else None)
    summary: Dict[str, Any] = {
        "created_at": now_iso(), "n_features": nf, "study_name": study_name,
        "n_trials": len(study.trials),
        "n_complete": len(complete),
        "n_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "n_fail": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL),
        "elapsed_sec": elapsed, "teacher_val_kl_chr6": teacher_val,
        "epochs_cap": int(a.epochs), "patience": int(a.patience), "seed": int(a.seed),
        "note": "val chr6 only; test chr9 never built or evaluated during HPO",
    }
    if best is not None:
        ua = best.user_attrs
        summary["best"] = {"number": int(best.number), "params": dict(best.params),
                           "value_best_val_kl": float(best.value), "best_epoch": ua.get("best_epoch"),
                           "epochs_run": ua.get("epochs_run"), "params_count": ua.get("params")}
    # best per model_type (complete only)
    per_type = {}
    for mt in ("conv", "mlp", "bilstm"):
        cand = sorted([t for t in complete if t.params.get("model_type") == mt],
                      key=lambda t: float(t.value))
        if cand:
            t = cand[0]
            per_type[mt] = {"number": int(t.number), "params": dict(t.params),
                            "value_best_val_kl": float(t.value),
                            "best_epoch": t.user_attrs.get("best_epoch"),
                            "epochs_run": t.user_attrs.get("epochs_run")}
    summary["best_per_model_type"] = per_type

    # top-10 table for markdown
    def _fmt_row(t, rank):
        p = t.params; ua = t.user_attrs
        v = float(t.value) if t.value is not None else float("nan")
        return (f"| {rank} | {t.number} | {t.state.name} | {v:.5f} | {ua.get('best_epoch', '')} | "
                f"{ua.get('epochs_run', '')} | {p.get('model_type', '')} | {p.get('context', '')} | "
                f"{p.get('hidden', '')} | {p.get('layers', '')} | {p.get('dropout', '')} | "
                f"{p.get('lr', float('nan')):.2e} | {p.get('weight_decay', float('nan')):.2e} | "
                f"{p.get('lam', float('nan')):.3g} | {ua.get('params', '')} | {ua.get('duration_sec', '')} |")
    lines = [f"# HPO trials — teacher-stacked residual corrector ({nf}f) — VAL chr6 only", "",
             f"- created: {now_iso()}; study `{study_name}`; seed {a.seed}; val chr6 only "
             f"(test chr9 never built/evaluated)", 
             f"- frozen teacher val chr6 KL (delta = 0): {teacher_val:.5f}",
             f"- trial epoch cap {a.epochs}, early-stopping patience {a.patience} (min_delta {a.min_delta}), "
             f"seg_len {a.seg_len}, seg_batch {a.seg_batch}, eval_len {a.eval_len}",
             f"- trials: {len(study.trials)} (complete {summary['n_complete']}, pruned {summary['n_pruned']}, "
             f"failed {summary['n_fail']}), elapsed {elapsed:.0f} s",
             f"- pruner: MedianPruner(n_startup_trials={a.n_startup_trials}, n_warmup_steps={a.n_warmup_epochs}, "
             f"interval={a.prune_interval}) on best-so-far val chr6 KL",
             f"- search space: model_type conv/mlp/bilstm; context (halo bins per side) [0,4,8,16,32,64]; "
             f"hidden [32,64,128,256]; layers [1,2,3]; dropout [0.0,0.1]; lr log 1e-4..5e-3; "
             f"weight_decay log 1e-4..1e-1; lam log 1e-3..3.0", "",
             "## Top trials (complete, by best val chr6 KL)", "",
             "| rank | trial | state | best val KL | best ep | epochs run | model | ctx | hidden | layers | drop | lr | wd | lam | params | sec |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(complete_sorted[:15]):
        lines.append(_fmt_row(t, i + 1))
    lines += ["", "## Best per model type", ""]
    for mt, v in per_type.items():
        lines.append(f"- **{mt}**: trial {v['number']} val {v['value_best_val_kl']:.5f} "
                     f"(ep {v['best_epoch']}, {v['epochs_run']} ep) `{json.dumps(v['params'])}`")
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    if pruned:
        lines += ["", "## Pruned trials", "",
                  "| trial | last reported best val KL | model | ctx | hidden | layers | lr | wd | lam |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for t in pruned:
            p = t.params
            iv = [v for k, v in sorted(t.intermediate_values.items())]
            last = f"{iv[-1]:.5f}" if iv else ""
            lines.append(f"| {t.number} | {last} | {p.get('model_type', '')} | {p.get('context', '')} | "
                         f"{p.get('hidden', '')} | {p.get('layers', '')} | "
                         f"{p.get('lr', float('nan')):.2e} | {p.get('weight_decay', float('nan')):.2e} | "
                         f"{p.get('lam', float('nan')):.3g} |")
    failed = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]
    if failed:
        lines += ["", "## Failed trials", ""]
        for t in failed:
            lines.append(f"- trial {t.number}: `{json.dumps(t.params)}`")
    lines += ["", "## Notes", "",
              "- Objective = best val chr6 full-chromosome KL within the trial cap; negative = better.",
              "- Pruning/reporting uses the best-so-far val KL at every prune interval; pruned trials are "
              "not counted as complete.",
              "- Selection optimism: the best trial of many is an optimistic val estimate; final configs are "
              "re-run at full budget with 3 seeds and evaluated once on test chr9.", ""]
    with open(os.path.join(out_dir, "TRIALS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    write_json(os.path.join(out_dir, "trials_summary.json"), jsonable(summary))
    if best is not None:
        write_json(os.path.join(out_dir, "best_config.json"), jsonable(summary["best"]))
    log(f"best trial: {json.dumps(jsonable(summary.get('best')))}")
    print(json.dumps(jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
