#!/usr/bin/env python
"""Resumable Optuna TPE hyper-parameter search for the Hi-C hybrid.

* sqlite storage (default ``<project>/runs/optuna_hic_hybrid.db``), ``load_if_exists=True``
  so re-running the same command resumes the study; ``n_jobs=1`` (single MPS device).
* one trial = one short training run (``--epochs`` epochs, early stopping ``--patience``),
  objective = best validation KL (lower is better).
* intermediate val KL is reported after every epoch; a Median/Hyperband pruner may stop
  unpromising trials early.
* OOM / NaN / exceptions mark the trial FAILED and the search continues.
* every trial's params / state / value are rewritten to ``trials.csv`` in the study dir
  and the best config is saved to ``best_config.json``.
* all progress lines are timestamped (safe for nohup/background monitoring).

Launch (once the real augmented CSV ``data/<cell>_genomic_hic.csv`` exists)::

    nohup caffeinate -dimsu /opt/anaconda3/envs/sago/bin/python \
        transofritto/hic_hybrid/optuna_search.py \
        --cell H1 --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
        --n_trials 30 --epochs 6 --patience 3 --batch_size 256 \
        > transofritto/runs/optuna_hic_hybrid.nohup.log 2>&1 &
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
import traceback
from datetime import datetime

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import optuna
from optuna.pruners import HyperbandPruner, MedianPruner, NopPruner
from optuna.samplers import TPESampler

from transofritto.hic_hybrid.data import (DEFAULT_SELECTED_COLS, DEFAULT_TEST_CHROMS,
                                          DEFAULT_TRAIN_CHROMS, DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import Logger, now_ts, resolve_cfg, run_training
from transofritto.hic_hybrid.paths import PROJECT_RUNS_DIR, TEACHER_REGISTRY, default_data_csv


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------
def suggest_params(trial: "optuna.Trial", args) -> dict:
    seq_len = int(trial.suggest_categorical("seq_len", list(args.seq_len_choices)))
    return {
        "d_model": int(trial.suggest_categorical("d_model", [128, 256])),
        "n_heads": int(trial.suggest_categorical("n_heads", [2, 4, 8])),
        "e_layers": int(trial.suggest_categorical("e_layers", [1, 2, 3])),
        "d_layers": int(trial.suggest_categorical("d_layers", [1, 2, 3])),
        "d_ff": int(trial.suggest_categorical("d_ff", [512, 1024, 2048])),
        "dropout": float(trial.suggest_float("dropout", 0.01, 0.2)),
        "factor": int(trial.suggest_categorical("factor", [3, 5])),
        "lr": float(trial.suggest_float("lr", 1e-5, 5e-4, log=True)),
        "weight_decay": float(trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)),
        "seq_len": seq_len,
        "label_len": seq_len // 2,          # label_len = seq_len // 2
        "activation": str(trial.suggest_categorical("activation", ["gelu", "relu"])),
        "attn": str(trial.suggest_categorical("attn", ["prob", "full"])),
    }


def make_pruner(args):
    kind = str(args.pruner).lower()
    if kind == "none":
        return NopPruner()
    if kind == "median":
        return MedianPruner(n_startup_trials=int(args.pruner_startup_trials),
                            n_warmup_steps=int(args.pruner_warmup_epochs), interval_steps=1)
    if kind == "hyperband":
        return HyperbandPruner(min_resource=1, max_resource=int(args.epochs),
                               reduction_factor=3)
    raise ValueError(f"unknown pruner {kind!r}")


# ---------------------------------------------------------------------------
# Study bookkeeping
# ---------------------------------------------------------------------------
def update_trials_csv(study: "optuna.Study", out_dir: str, inflight: dict = None) -> str:
    """Rewrite trials.csv from the study; bookkeeping must never fail a trial.

    ``inflight`` overrides the state/value of the trial whose ``objective`` is still
    executing (Optuna only marks it COMPLETE/PRUNED/FAILED *after* the objective returns,
    so without the override the just-finished trial would be shown as RUNNING).
    """
    try:
        return _update_trials_csv(study, out_dir, inflight=inflight)
    except Exception:  # pragma: no cover
        traceback.print_exc()
        return ""


def _update_trials_csv(study: "optuna.Study", out_dir: str, inflight: dict = None) -> str:
    path = os.path.join(out_dir, "trials.csv")
    cols = ["number", "state", "value_best_val_kl", "best_epoch", "epochs_run", "duration_sec",
            "ms_per_step_mean", "peak_rss_mb", "n_params", "error", "run_dir", "datetime_start",
            "datetime_end", "params_json"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in study.trials:
            ua = t.user_attrs
            hist = ua.get("history") or []
            ms = [h.get("ms_per_step") for h in hist if h.get("ms_per_step") is not None]
            state = str(t.state.name if hasattr(t.state, "name") else t.state)
            value = t.value
            if inflight and t.number == int(inflight.get("number", -1)):
                state = str(inflight.get("state", state))
                if value is None:
                    value = inflight.get("value")
            w.writerow({
                "number": t.number,
                "state": state,
                "value_best_val_kl": (value if value is not None else ""),
                "best_epoch": ua.get("best_epoch", ""),
                "epochs_run": ua.get("epochs_run", ""),
                "duration_sec": round(float(ua.get("duration_sec", 0.0)), 2) if ua.get("duration_sec") else "",
                "ms_per_step_mean": round(sum(ms) / len(ms), 2) if ms else "",
                "peak_rss_mb": ua.get("peak_rss_mb", ""),
                "n_params": ua.get("n_params", ""),
                "error": (ua.get("error") or "")[:300],
                "run_dir": ua.get("run_dir", ""),
                "datetime_start": str(getattr(t, "datetime_start", "") or ""),
                "datetime_end": str(getattr(t, "datetime_end", "") or ""),
                "params_json": json.dumps(t.params, sort_keys=True),
            })
    return path


def maybe_save_best(study: "optuna.Study", out_dir: str, log: Logger, extra: dict = None) -> None:
    try:
        _maybe_save_best(study, out_dir, log, extra=extra)
    except Exception:  # bookkeeping must never fail a completed trial
        log("[warn] best_config.json update failed:\n" + traceback.format_exc())


def _maybe_save_best(study: "optuna.Study", out_dir: str, log: Logger,
                     extra: dict = None) -> None:
    """``extra`` = the just-finished trial (still RUNNING in storage while the objective
    runs): {"number", "value", "params", "user_attrs", "history"}."""
    path = os.path.join(out_dir, "best_config.json")
    completed = [(float(t.value), int(t.number), dict(t.params),
                  {k: v for k, v in t.user_attrs.items() if k != "history"},
                  t.user_attrs.get("history"))
                 for t in study.get_trials(deepcopy=False)
                 if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    if extra is not None and extra.get("value") is not None:
        completed.append((float(extra["value"]), int(extra["number"]), dict(extra.get("params") or {}),
                          dict(extra.get("user_attrs") or {}), extra.get("history")))
    if not completed:
        return
    best_value, best_number, best_params, best_ua, best_hist = min(completed, key=lambda c: c[0])
    fmt = dict(best_params)
    fmt.setdefault("label_len", int(fmt.get("seq_len", 32)) // 2)
    payload = {
        "study_name": study.study_name,
        "trial_number": best_number,
        "best_val_kl": float(best_value),
        "params": best_params,
        "user_attrs": best_ua,
        "history": best_hist,
        "saved_at": now_ts(),
        "how_to_use": ("python transofritto/hic_hybrid/train_hic_hybrid.py --cell <cell> "
                       "--data_csv <csv> --seq_len {seq_len} --label_len {label_len} --pred_len 1 "
                       "--d_model {d_model} --n_heads {n_heads} --e_layers {e_layers} --d_layers {d_layers} "
                       "--d_ff {d_ff} --dropout {dropout} --factor {factor} --activation {activation} "
                       "--attn {attn} --lr {lr} --weight_decay {weight_decay} --epochs 15 --patience 3 "
                       "--batch_size <recommended>").format(**fmt),
    }
    prev = None
    if os.path.isfile(path):
        try:
            with open(path) as f:
                prev = json.load(f)
        except Exception:
            prev = None
    if prev is None or prev.get("best_val_kl", float("inf")) > payload["best_val_kl"] \
            or prev.get("trial_number") != payload["trial_number"]:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        log(f"[best] trial {best_number} val_kl={best_value:.5f} saved -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study_name", type=str, default="hic_hybrid")
    p.add_argument("--storage", type=str, default=None,
                   help="Optuna storage URL. Default: sqlite:///<project>/runs/optuna_hic_hybrid.db")
    p.add_argument("--out_dir", type=str, default=str(PROJECT_RUNS_DIR / "optuna_hic_hybrid"),
                   help="Directory for trials.csv, best_config.json, per-trial run dirs, logs")
    p.add_argument("--n_trials", type=int, default=30)
    p.add_argument("--timeout_hours", type=float, default=None)
    p.add_argument("--n_jobs", type=int, default=1, help="Keep 1 (single MPS device)")

    # fixed (non-tuned) run settings
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None,
                   help="Default: <project>/data/{cell}_genomic_hic.csv if present else repo CSV")
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--selected_cols", nargs="+", type=str, default=list(DEFAULT_SELECTED_COLS))
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--teacher_hidden", type=int, default=None)
    p.add_argument("--teacher_layers", type=int, default=None)
    p.add_argument("--teacher_scaling", type=str, default="standard", choices=["standard", "raw"])
    p.add_argument("--decoding_mode", type=str, default="lstm-teacher")
    p.add_argument("--pred_len", type=int, default=1)
    p.add_argument("--epochs", type=int, default=6, help="Epochs per trial (small budget)")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--max_steps_per_epoch", type=int, default=None)
    p.add_argument("--max_val_batches", type=int, default=None)
    p.add_argument("--max_test_batches", type=int, default=None)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seq_len_choices", nargs="+", type=int, default=[32, 64])

    # search control
    p.add_argument("--pruner", type=str, default="median", choices=["median", "hyperband", "none"])
    p.add_argument("--pruner_startup_trials", type=int, default=5)
    p.add_argument("--pruner_warmup_epochs", type=int, default=1)
    p.add_argument("--n_startup_trials", type=int, default=8)
    p.add_argument("--trial_records", action="store_true",
                   help="Also write .ivmex run records per trial (off by default)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.n_jobs != 1:
        raise SystemExit("n_jobs must be 1 (single MPS device)")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "optuna.log")
    log = Logger(log_path, prefix="[optuna]")
    storage = args.storage or ("sqlite:///" + os.path.join(str(PROJECT_RUNS_DIR), "optuna_hic_hybrid.db"))
    os.makedirs(os.path.dirname(storage.replace("sqlite:///", "")) or ".", exist_ok=True)
    if args.data_csv is None:
        args.data_csv = default_data_csv(args.cell)

    base_overrides = {
        "cell": args.cell, "data_csv": args.data_csv,
        "train_chroms": args.train_chroms, "val_chroms": args.val_chroms, "test_chroms": args.test_chroms,
        "selected_cols": args.selected_cols,
        "teacher_ckpt": args.teacher_ckpt, "teacher_hidden": args.teacher_hidden,
        "teacher_layers": args.teacher_layers, "teacher_scaling": args.teacher_scaling,
        "decoding_mode": args.decoding_mode, "pred_len": args.pred_len,
        "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "grad_clip": args.grad_clip, "seed": args.seed, "num_workers": args.num_workers,
        "device": args.device, "max_steps_per_epoch": args.max_steps_per_epoch,
        "max_val_batches": args.max_val_batches, "max_test_batches": args.max_test_batches,
        "log_every": args.log_every, "lr_schedule": "constant",
    }
    # validate base config early (paths, teacher, csv)
    _ = resolve_cfg(base_overrides)

    log(f"study={args.study_name} storage={storage} out_dir={args.out_dir}")
    log(f"n_trials={args.n_trials} timeout_hours={args.timeout_hours} epochs/trial={args.epochs} "
        f"patience={args.patience} batch={args.batch_size} device={args.device} pruner={args.pruner} "
        f"seq_len_choices={args.seq_len_choices}")
    log(f"data_csv={args.data_csv} cell={args.cell} teacher_ckpt={args.teacher_ckpt} "
        f"teacher_scaling={args.teacher_scaling} decoding_mode={args.decoding_mode}")

    pruner = make_pruner(args)
    study = optuna.create_study(
        study_name=args.study_name, storage=storage, direction="minimize",
        sampler=TPESampler(seed=args.seed, n_startup_trials=args.n_startup_trials),
        pruner=pruner, load_if_exists=True)
    n_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    log(f"loaded study: {len(study.trials)} existing trials ({n_done} complete); "
        f"best so far={study.best_value if n_done else None}")

    def objective(trial: "optuna.Trial") -> float:
        t0 = time.time()
        params = suggest_params(trial, args)
        run_id = f"trial_{trial.number:04d}"
        run_dir = os.path.join(args.out_dir, "trials", run_id)
        overrides = dict(base_overrides)
        overrides.update(params)
        overrides.update({
            "run_id": run_id, "run_dir": run_dir,
            "exp_dir": os.path.join(run_dir, "record"),
            "write_record": bool(args.trial_records),
            "tags": [f"optuna:{args.study_name}", f"trial:{trial.number}"],
            "objective": f"Optuna TPE trial {trial.number} of study {args.study_name}",
        })
        log(f"--- trial {trial.number} START params={json.dumps(params, sort_keys=True)}")
        state = {"history": []}

        def hook(epoch, rec):
            state["history"].append(rec)
            trial.report(float(rec["val_kl"]), epoch)
            if not isinstance(pruner, NopPruner) and trial.should_prune():
                state["pruned_at"] = epoch + 1
                log(f"--- trial {trial.number} PRUNE requested at epoch {epoch+1} (val_kl={rec['val_kl']:.5f})")
                raise optuna.TrialPruned()

        try:
            res = run_training(overrides, epoch_hook=hook, write_record=bool(args.trial_records))
        except optuna.TrialPruned:
            hist = state["history"]
            trial.set_user_attr("history", hist)
            trial.set_user_attr("epochs_run", len(hist))
            trial.set_user_attr("best_epoch", hist and min(hist, key=lambda h: h["val_kl"])["epoch"] or None)
            trial.set_user_attr("duration_sec", time.time() - t0)
            trial.set_user_attr("run_dir", run_dir)
            trial.set_user_attr("peak_rss_mb", hist[-1].get("mem_peak_rss_mb") if hist else None)
            trial.set_user_attr("error", f"pruned at epoch {state.get('pruned_at')}")
            update_trials_csv(study, args.out_dir,
                              inflight={"number": trial.number, "state": "PRUNED", "value": None})
            log(f"--- trial {trial.number} PRUNED after {len(hist)} epochs ({time.time()-t0:.0f}s)")
            raise

        status = res.get("status")
        hist = res.get("history") or state["history"]
        trial.set_user_attr("history", hist)
        trial.set_user_attr("epochs_run", len(hist))
        trial.set_user_attr("duration_sec", res.get("duration_seconds", time.time() - t0))
        trial.set_user_attr("run_dir", run_dir)
        trial.set_user_attr("peak_rss_mb", hist[-1].get("mem_peak_rss_mb") if hist else None)
        if res.get("model_info"):
            trial.set_user_attr("n_params", res["model_info"].get("params_trainable"))

        if status != "completed":
            err = str(res.get("error", status))
            trial.set_user_attr("error", err[:500])
            log(f"--- trial {trial.number} FAILED ({status}) after {time.time()-t0:.0f}s: {err[:300]}")
            update_trials_csv(study, args.out_dir,
                              inflight={"number": trial.number, "state": "FAILED", "value": None})
            # let Optuna mark the trial FAILED and continue the search
            raise RuntimeError(err)

        trial.set_user_attr("best_epoch", res.get("best_epoch"))
        trial.set_user_attr("error", "")
        best_val = float(res["best_val_kl"])
        # The trial is still RUNNING in optuna storage until this objective returns, so the
        # just-finished trial is passed explicitly to the csv / best-config writers.
        update_trials_csv(study, args.out_dir,
                          inflight={"number": trial.number, "state": "COMPLETE", "value": best_val})
        maybe_save_best(study, args.out_dir, log, extra={
            "number": trial.number, "value": best_val, "params": trial.params,
            "user_attrs": {k: v for k, v in trial.user_attrs.items() if k != "history"},
            "history": trial.user_attrs.get("history"),
        })
        log(f"--- trial {trial.number} DONE val_kl={res['best_val_kl']:.5f} @epoch {res['best_epoch']} "
            f"({len(hist)} epochs, {time.time()-t0:.0f}s, {hist[-1].get('ms_per_step', float('nan')):.1f} ms/step)")
        return float(res["best_val_kl"])

    timeout = None if args.timeout_hours is None else float(args.timeout_hours) * 3600.0
    t_study = time.time()
    try:
        study.optimize(objective, n_trials=int(args.n_trials), timeout=timeout, n_jobs=1,
                       gc_after_trial=True, catch=(Exception,))
    finally:
        try:
            update_trials_csv(study, args.out_dir)
            maybe_save_best(study, args.out_dir, log)
            states = {}
            for t in study.trials:
                k = t.state.name if hasattr(t.state, "name") else str(t.state)
                states[k] = states.get(k, 0) + 1
            log(f"study summary: trials={len(study.trials)} states={states} elapsed={time.time()-t_study:.0f}s")
            if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
                b = study.best_trial
                log(f"BEST trial {b.number} val_kl={study.best_value:.5f} params={json.dumps(b.params, sort_keys=True)}")
                log(f"best config -> {os.path.join(args.out_dir, 'best_config.json')}")
                log(f"trials csv  -> {os.path.join(args.out_dir, 'trials.csv')}")
        except Exception:  # pragma: no cover
            log("failed to write study summary:\n" + traceback.format_exc())
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
