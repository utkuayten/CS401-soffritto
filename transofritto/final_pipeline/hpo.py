#!/usr/bin/env python
"""Val-only Optuna HPO for the final pipeline (stack | timemixer | soffritto_backbone).

Every trial is a real ``train.run_experiment`` call with ``--val_only``: the test split is
never built or evaluated, no checkpoints are written, the objective is the trial's best
validation KL (aggregate over the protocol's val keys: chr6 for intra/loco, chr6 of the 4
training cells for loclo).  Trials are logged (sqlite study + trials.csv/json + TRIALS.md);
a ``.ivmex`` HPO record is written next to the study.

Search spaces
-------------
* ``stack``      model_type {conv,mlp,bilstm} x context {0,4,8,16,32,64} x hidden {32,64,128,256}
                 x layers {1,2,3} x dropout {0,0.1} x lr log[1e-4,5e-3] x wd log[1e-4,1e-1] x lam log[1e-3,3]
* ``timemixer``  d_model {64,96,128} x e_layers {2,3,4,5} x n_scales {2,3,4} x seg_len {256,512}
                 x moving_avg {7,15,25} x d_ff_factor {1,2,4} x head_mode {finest,sum} x residual {T,F}
                 x dropout {0,0.1} x lr log[5e-4,4e-3] x wd log[1e-3,2e-1]
* ``soffritto``  hidden {32,64,128} x layers {2,3,4} x lr {3e-4,1e-3,3e-3} x wd {1e-6,1e-2,1e-1}

Example::

    PYTHONPATH=repo python -m transofritto.final_pipeline.hpo --model stack --protocol intra --cell H1 \
        --n_features 9 --name stack_9f_s42 --n_trials 45 --epochs 300 --patience 60 \
        --out_dir runs/final_pipeline/_hpo/stack_9f_s42
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import optuna
from optuna.trial import TrialState

from transofritto.hic_hybrid.exp import Logger, git_info, now_iso, select_device

from . import train as train_mod
from .cells import CELLS, DEFAULT_HIC_COL
from .data import PROTOCOLS
from .paths import EXP_ROOT_DEFAULT, FINAL_RUNS_DIR, HPO_DIR

SEARCH_SPACES = {
    "stack": {"model_type": ["conv", "mlp", "bilstm"], "context": [0, 4, 8, 16, 32, 64],
              "hidden": [32, 64, 128, 256], "layers": [1, 2, 3], "dropout": [0.0, 0.1],
              "lr": "log[1e-4, 5e-3]", "weight_decay": "log[1e-4, 1e-1]", "lam": "log[1e-3, 3]"},
    "timemixer": {"d_model": [64, 96, 128], "e_layers": [2, 3, 4, 5], "n_scales": [2, 3, 4],
                  "seg_len": [256, 512], "moving_avg": [7, 15, 25], "d_ff_factor": [1, 2, 4],
                  "head_mode": ["finest", "sum"], "residual": [True, False], "dropout": [0.0, 0.1],
                  "lr": "log[5e-4, 4e-3]", "weight_decay": "log[1e-3, 2e-1]"},
    "soffritto": {"hidden": [32, 64, 128], "layers": [2, 3, 4], "lr": [3e-4, 1e-3, 3e-3],
                  "weight_decay": [1e-6, 1e-2, 1e-1]},
}


def suggest(model: str, trial: optuna.Trial) -> Dict[str, Any]:
    """Trial params -> {"model_config": {...}, "lr":..., "weight_decay":..., [lam]}."""
    if model == "stack":
        mt = trial.suggest_categorical("model_type", ["conv", "mlp", "bilstm"])
        ctx = trial.suggest_categorical("context", [0, 4, 8, 16, 32, 64])
        return {"model_config": {"model_type": mt, "context": int(ctx),
                                 "hidden": int(trial.suggest_categorical("hidden", [32, 64, 128, 256])),
                                 "layers": int(trial.suggest_categorical("layers", [1, 2, 3])),
                                 "dropout": float(trial.suggest_categorical("dropout", [0.0, 0.1]))},
                "lr": float(trial.suggest_float("lr", 1e-4, 5e-3, log=True)),
                "weight_decay": float(trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)),
                "lam": float(trial.suggest_float("lam", 1e-3, 3.0, log=True))}
    if model == "timemixer":
        d = int(trial.suggest_categorical("d_model", [64, 96, 128]))
        e = int(trial.suggest_categorical("e_layers", [2, 3, 4, 5]))
        sc = int(trial.suggest_categorical("n_scales", [2, 3, 4]))
        S = int(trial.suggest_categorical("seg_len", [256, 512]))
        return {"model_config": {"d_model": d, "e_layers": e, "n_scales": sc, "seg_len": S,
                                 "moving_avg": int(trial.suggest_categorical("moving_avg", [7, 15, 25])),
                                 "d_ff_factor": float(trial.suggest_categorical("d_ff_factor", [1, 2, 4])),
                                 "head_mode": str(trial.suggest_categorical("head_mode", ["finest", "sum"])),
                                 "residual": bool(trial.suggest_categorical("residual", [True, False])),
                                 "dropout": float(trial.suggest_categorical("dropout", [0.0, 0.1])),
                                 "downsample_window": 2, "layer_norm": False},
                "lr": float(trial.suggest_float("lr", 5e-4, 4e-3, log=True)),
                "weight_decay": float(trial.suggest_float("weight_decay", 1e-3, 2e-1, log=True))}
    if model == "soffritto":
        return {"model_config": {"hidden": int(trial.suggest_categorical("hidden", [32, 64, 128])),
                                 "layers": int(trial.suggest_categorical("layers", [2, 3, 4]))},
                "lr": float(trial.suggest_categorical("lr", [3e-4, 1e-3, 3e-3])),
                "weight_decay": float(trial.suggest_categorical("weight_decay", [1e-6, 1e-2, 1e-1]))}
    raise ValueError(f"unknown hpo model {model!r}")


def build_argv(a: argparse.Namespace, trial: optuna.Trial, params: Dict[str, Any], run_id: str) -> List[str]:
    argv = ["--model", ("soffritto" if a.model == "soffritto" else a.model),
            "--protocol", a.protocol, "--cell", a.cell, "--n_features", str(a.n_features),
            "--hic_col", a.hic_col,
            "--config", json.dumps(params["model_config"]),
            "--lr", repr(float(params["lr"])), "--weight_decay", repr(float(params["weight_decay"])),
            "--epochs", str(a.epochs), "--patience", str(a.patience), "--min_delta", repr(a.min_delta),
            "--seed", str(a.seed), "--val_only", "--no_record", "--save_checkpoints", "0",
            "--runs_root", os.path.join(a.out_dir, "trials"), "--run_id", run_id,
            "--device", a.device, "--exp_root", a.exp_root]
    if a.protocol == "loco":
        argv += ["--fold", str(int(a.fold))]
    if a.model == "stack":
        argv += ["--lam", repr(float(params["lam"])), "--seg_len", str(a.seg_len),
                 "--seg_batch", str(a.seg_batch), "--eval_len", str(a.eval_len)]
    if a.model == "timemixer":
        argv += ["--batch_size", str(a.batch_size)]
    if getattr(a, "ema_decays", None):
        argv += ["--ema_decays"] + [repr(float(d)) for d in a.ema_decays]
    return argv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=str, required=True, choices=["stack", "timemixer", "soffritto"])
    p.add_argument("--protocol", type=str, default="intra", choices=list(PROTOCOLS))
    p.add_argument("--cell", type=str, default="H1", choices=list(CELLS))
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL)
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--n_trials", type=int, default=20)
    p.add_argument("--timeout", type=float, default=None, help="seconds (study-level)")
    p.add_argument("--epochs", type=int, default=300, help="trial epoch cap")
    p.add_argument("--patience", type=int, default=60, help="early-stopping patience inside a trial")
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--seg_len", type=int, default=256)
    p.add_argument("--seg_batch", type=int, default=16)
    p.add_argument("--eval_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8, help="timemixer segments per batch")
    p.add_argument("--ema_decays", nargs="*", type=float, default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--n_startup_trials", type=int, default=10)
    p.add_argument("--pruner", type=str, default="median", choices=["median", "none"])
    p.add_argument("--pruner_warmup_epochs", type=int, default=45)
    p.add_argument("--pruner_startup_trials", type=int, default=None,
                   help="trials that always run to completion before pruning starts (default max(3, n_startup_trials//2))")
    p.add_argument("--pruner_interval", type=int, default=10)
    p.add_argument("--enqueue", type=str, default=None, help="JSON list of param dicts to enqueue first")
    p.add_argument("--n_jobs", type=int, default=1, help="parallel trial threads (shared in-process data caches)")
    p.add_argument("--resume", action="store_true", help="load existing sqlite study and add trials")
    p.add_argument("--no_record", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    a.out_dir = a.out_dir or os.path.join(str(HPO_DIR), a.name or f"{a.model}_{a.protocol}_{a.cell}_{a.n_features}f_s{a.seed}")
    os.makedirs(os.path.join(a.out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "trials"), exist_ok=True)
    name = a.name or os.path.basename(a.out_dir)
    log = Logger(os.path.join(a.out_dir, "tuner.log"), prefix=f"[hpo:{name}]")
    dev = select_device(a.device)
    storage = f"sqlite:///{os.path.join(a.out_dir, 'study.db')}"
    sampler = optuna.samplers.TPESampler(seed=int(a.seed), n_startup_trials=int(a.n_startup_trials),
                                         multivariate=True, group=True)
    pst = (int(a.pruner_startup_trials) if a.pruner_startup_trials is not None
           else max(3, int(a.n_startup_trials) // 2))
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=pst,
                                          n_warmup_steps=int(a.pruner_warmup_epochs),
                                          interval_steps=int(a.pruner_interval))
              if a.pruner == "median" else optuna.pruners.NopPruner())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=bool(a.resume),
                                direction="minimize", sampler=sampler, pruner=pruner)
    if a.enqueue and not a.resume:
        for item in json.loads(a.enqueue):
            study.enqueue_trial(item, skip_if_exists=True)
    setup = {"name": name, "model": a.model, "protocol": a.protocol, "cell": a.cell, "fold": a.fold,
             "n_features": a.n_features, "hic_col": a.hic_col, "search_space": SEARCH_SPACES[a.model],
             "trial_epoch_cap": a.epochs, "trial_patience": a.patience, "min_delta": a.min_delta,
             "pruner": a.pruner, "pruner_warmup_epochs": a.pruner_warmup_epochs,
             "pruner_interval": a.pruner_interval, "pruner_startup_trials": pst, "sampler": "TPE(multivariate, group, seed=%d, n_startup=%d)" % (a.seed, a.n_startup_trials),
             "seed": a.seed, "device": str(dev), "objective": "best val KL (test split never built)",
             "test_split_built": False, "created_at": now_iso(), "git": git_info(),
             "command": " ".join(sys.argv)}
    with open(os.path.join(a.out_dir, "hpo_setup.json"), "w") as f:
        json.dump(setup, f, indent=2, default=str)
    t_study = time.time()
    log(f"=== HPO {name} model={a.model} protocol={a.protocol} cell={a.cell} nf={a.n_features} "
        f"n_trials={a.n_trials} epochs={a.epochs} patience={a.patience} pruner={a.pruner} seed={a.seed} ===")
    n_done = 0

    def objective(trial: optuna.Trial) -> float:
        nonlocal n_done
        t0 = time.time()
        params = suggest(a.model, trial)
        run_id = f"{name}_t{trial.number:03d}"
        argv_t = build_argv(a, trial, params, run_id)
        args_t = train_mod.parse_args(argv_t)
        cfg = train_mod.resolve_config(args_t)
        os.makedirs(cfg["run_dir"], exist_ok=True)
        tlog = Logger(os.path.join(cfg["run_dir"], "train.log"), prefix=f"[t{trial.number:03d}]")
        tlog(f"trial {trial.number} params={json.dumps(params, default=str)}")

        report_every = max(1, int(a.pruner_interval)) if a.pruner != "none" else 0

        def cb(epoch: int, best_val: float) -> None:
            if not report_every or (epoch % report_every != 0):
                return
            trial.report(float(best_val), step=int(epoch))
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruned at epoch {epoch} best_val={best_val:.5f}")

        try:
            res = train_mod.run_experiment(cfg, device=dev, log=tlog, command=" ".join(argv_t),
                                           epoch_callback=cb)
        except optuna.TrialPruned:
            best = min([h["best_val_kl"] for h in _read_hist(cfg["run_dir"])] or [float("nan")])
            trial.set_user_attr("epochs_run", len(_read_hist(cfg["run_dir"])))
            trial.set_user_attr("pruned_at_best_val", best)
            raise
        fa = res["final"]["arms"]["raw"]
        trial.set_user_attr("epochs_run", int(res["final"]["epochs_run"]))
        trial.set_user_attr("best_epoch", int(fa["best_epoch"]))
        trial.set_user_attr("cap_binding", bool(res["final"]["cap_binding"]))
        trial.set_user_attr("stop_reason", res["stopped_reason"])
        trial.set_user_attr("duration_seconds", float(res["duration_seconds"]))
        trial.set_user_attr("params_total", int(res["params"]["params_total"]))
        trial.set_user_attr("run_dir", cfg["run_dir"])
        trial.set_user_attr("data_id", res["data_id"])
        trial.set_user_attr("params", params)
        n_done += 1
        log(f"trial {trial.number} DONE val={fa['val']['KL']:.5f} best_ep={fa['best_epoch']} "
            f"run={res['final']['epochs_run']} stop={res['stopped_reason']} dur={res['duration_seconds']:.0f}s "
            f"params={json.dumps(params, default=str)}")
        return float(fa["val"]["KL"])

    def _read_hist(run_dir: str):
        try:
            with open(os.path.join(run_dir, "metrics.json")) as f:
                return json.load(f)["history"]
        except Exception:  # noqa: BLE001
            return []

    # pre-warm in-process data / teacher caches in the main thread (thread-safe shared reads)
    try:
        _argv = build_argv(a, optuna.trial.FixedTrial(
            {"model_type": "conv", "context": 4, "hidden": 64, "layers": 1, "dropout": 0.0,
             "lr": 1e-3, "weight_decay": 1e-2, "lam": 1e-2, "d_model": 64, "e_layers": 2, "n_scales": 2,
             "seg_len": 256, "moving_avg": 7, "d_ff_factor": 1, "head_mode": "finest", "residual": True,
             "hidden": 64, "layers": 2}), {"model_config": {}}, "warm")
        from .data import build_protocol_data
        from .teachers import resolve_teacher, load_frozen_teacher, teacher_logp_for_data
        _d = build_protocol_data(a.protocol, cell=a.cell, fold=a.fold, n_features=a.n_features,
                                 hic_col=a.hic_col, include_test=False)
        if a.model == "stack":
            _t, _ti = load_frozen_teacher(resolve_teacher(_d["meta"]), dev)
            teacher_logp_for_data(_d, _t, _ti, dev)
        del _argv
    except Exception as e:  # noqa: BLE001
        log(f"cache pre-warm skipped: {type(e).__name__}: {e}")
    try:
        study.optimize(objective, n_trials=int(a.n_trials), timeout=a.timeout, gc_after_trial=True,
                       n_jobs=int(a.n_jobs))
    finally:
        elapsed = time.time() - t_study
        _write_summary(a, study, setup, elapsed, log)
    return 0


def _write_summary(a: argparse.Namespace, study: optuna.Study, setup: Dict[str, Any], elapsed: float, log) -> None:
    trials = list(study.trials)
    states = {s.name: sum(1 for t in trials if t.state == s) for s in TrialState}
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    rows = []
    for t in trials:
        ua = t.user_attrs
        rows.append({"number": t.number, "state": t.state.name, "value": t.value,
                     "best_val_kl_reported": (min(t.intermediate_values.values())
                                              if t.intermediate_values else ua.get("pruned_at_best_val")),
                     "epochs_run": ua.get("epochs_run"), "best_epoch": ua.get("best_epoch"),
                     "cap_binding": ua.get("cap_binding"), "stop_reason": ua.get("stop_reason"),
                     "duration_seconds": ua.get("duration_seconds"), "params_total": ua.get("params_total"),
                     "params": (ua.get("params") or dict(t.params)), "run_dir": ua.get("run_dir")})
    rows_sorted = sorted(rows, key=lambda r: (r["value"] is None, r["value"] if r["value"] is not None else 1e9))
    summary = {"name": setup["name"], "model": a.model, "protocol": a.protocol, "cell": a.cell,
               "fold": a.fold, "n_features": a.n_features, "search_space": setup["search_space"],
               "trial_epoch_cap": a.epochs, "trial_patience": a.patience, "pruner": setup["pruner"],
               "n_trials": len(trials), "n_complete": len(complete),
               "n_pruned": states.get("PRUNED", 0), "n_fail": states.get("FAIL", 0) + states.get("RUNNING", 0),
               "elapsed_sec": elapsed, "test_split_built": False,
               "best": None, "trials": rows_sorted, "generated_at": now_iso()}
    if complete:
        b = study.best_trial
        summary["best"] = {"number": b.number, "value": float(b.value),
                           "params": (b.user_attrs.get("params") or dict(b.params)),
                           "raw_params": dict(b.params),
                           "epochs_run": b.user_attrs.get("epochs_run"), "best_epoch": b.user_attrs.get("best_epoch"),
                           "cap_binding": b.user_attrs.get("cap_binding"), "run_dir": b.user_attrs.get("run_dir")}
    with open(os.path.join(a.out_dir, "study_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    # trials.csv (flattened)
    with open(os.path.join(a.out_dir, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "state", "value_best_val_kl", "epochs_run", "best_epoch", "cap_binding", "stop_reason",
                    "duration_seconds", "params_total", "model_config", "lr", "weight_decay", "lam"])
        for r in rows_sorted:
            p = r["params"] or {}
            w.writerow([r["number"], r["state"], r["value"], r["epochs_run"], r["best_epoch"], r["cap_binding"],
                        r["stop_reason"], r["duration_seconds"], r["params_total"],
                        json.dumps(p.get("model_config", {})), p.get("lr"), p.get("weight_decay"), p.get("lam")])
    # TRIALS.md
    L = [f"# HPO {setup['name']} — trials (val-only; test split never built)", "",
         f"- model `{a.model}` · protocol `{a.protocol}` cell `{a.cell}` nf {a.n_features} · trial cap {a.epochs} ep / "
         f"patience {a.patience} · pruner `{setup['pruner']}` · TPE seed {a.seed}",
         f"- trials: {len(trials)} (complete {len(complete)}, pruned {states.get('PRUNED', 0)}, "
         f"fail {states.get('FAIL', 0)}) · elapsed {elapsed:.0f} s", "",
         "| # | state | val KL (best) | epochs run | best ep | cap bound | stop | dur s | params |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows_sorted:
        v = f"{r['value']:.5f}" if r["value"] is not None else (
            f"{r['best_val_kl_reported']:.5f}@prune" if r["best_val_kl_reported"] is not None else "n/a")
        L.append(f"| {r['number']} | {r['state']} | {v} | {r['epochs_run']} | {r['best_epoch']} | {r['cap_binding']} | "
                 f"{r['stop_reason']} | {r['duration_seconds']} | `{json.dumps(r['params'], default=str)}` |")
    with open(os.path.join(a.out_dir, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    log(f"summary: {len(trials)} trials, {len(complete)} complete, pruned {states.get('PRUNED', 0)}, "
        f"fail {states.get('FAIL', 0)}, elapsed {elapsed:.0f}s; best=" +
        (f"{summary['best']['value']:.5f} t{summary['best']['number']}" if summary["best"] else "n/a"))
    # .ivmex record
    if not a.no_record:
        rid = f"fp_hpo_{setup['name']}"
        exp = os.path.join(a.exp_root, rid)
        os.makedirs(os.path.join(exp, "config"), exist_ok=True)
        git = git_info()
        rj = {"run_id": rid, "created_at": now_iso(), "owner_agent": "ml-trainer",
              "objective": f"Val-only Optuna HPO: {a.model} ({a.protocol}, {a.cell}, {a.n_features}f)",
              "status": "completed",
              "model": {"name": f"{a.model} search", "search_space": setup["search_space"]},
              "dataset": {"name": f"{a.cell}_genomic_hic.csv", "split": f"protocol={a.protocol}; test split never built",
                          "n_features": a.n_features},
              "seed": a.seed,
              "code": {"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                       "entrypoint": "transofritto/final_pipeline/hpo.py"},
              "environment": {"created_at": setup["created_at"], "device": str(a.device)},
              "hyperparameters": {"setup": setup, "best": summary["best"]},
              "metrics": {"hpo": {k: summary[k] for k in ("n_trials", "n_complete", "n_pruned", "n_fail", "elapsed_sec", "best")}},
              "history": [],
              "eval_protocol": f"val-only: test split never built; objective = best val KL within {a.epochs}-epoch trial cap, "
                               f"patience {a.patience}, pruner {setup['pruner']} (warmup {setup['pruner_warmup_epochs']} ep, "
                               f"interval {setup['pruner_interval']}), TPE seed {a.seed}.",
              "artifacts": {"trials_md": os.path.join(a.out_dir, "TRIALS.md"),
                            "trials_csv": os.path.join(a.out_dir, "trials.csv"),
                            "study_summary": os.path.join(a.out_dir, "study_summary.json"),
                            "study_db": os.path.join(a.out_dir, "study.db"),
                            "hpo_setup": os.path.join(a.out_dir, "hpo_setup.json")},
              "hardware": {"device": str(a.device)}, "duration_seconds": elapsed,
              "cost_note": "local Apple M3 (16 GB unified memory); no cloud cost", "parent_run": None,
              "tags": [a.model, a.protocol, a.cell, f"{a.n_features}f", "hpo", "val_only"],
              "conclusion": (f"{summary['n_trials']} trials ({summary['n_complete']} complete, {summary['n_pruned']} pruned, "
                             f"{summary['n_fail']} failed); best " +
                             (f"trial {summary['best']['number']} val {summary['best']['value']:.5f} "
                              f"`{json.dumps(summary['best']['params'], default=str)}`" if summary["best"] else "n/a")),
              "teacher": None}
        with open(os.path.join(exp, "run.json"), "w") as f:
            json.dump(rj, f, indent=2, default=str)
        with open(os.path.join(exp, "config", "hpo_setup.json"), "w") as f:
            json.dump(setup, f, indent=2, default=str)
        with open(os.path.join(exp, "config", "command.txt"), "w") as f:
            f.write(setup["command"] + "\n")
        lines = [f"# HPO {rid}", "", f"- objective: {rj['objective']}", "- test split never built (val-only)",
                 f"- trials: {summary['n_trials']} (complete {summary['n_complete']}, pruned {summary['n_pruned']}, failed {summary['n_fail']})",
                 f"- elapsed: {elapsed:.0f} s", f"- trial budget: {a.epochs} ep cap / patience {a.patience}",
                 f"- best: {rj['conclusion']}", "", f"Full trial table: `{os.path.join(a.out_dir, 'TRIALS.md')}`", ""]
        with open(os.path.join(exp, "notes.md"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
