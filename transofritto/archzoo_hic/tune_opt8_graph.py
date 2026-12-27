#!/usr/bin/env python
"""Option 8A — val-chr6-only Optuna HPO for the Hi-C graph-topology Soffritto model.

Parallel TPE workers sharing one Optuna SQLite study (``TPESampler(multivariate=True,
n_startup_trials=8)``, direction=minimize).  Each trial is a
``train_soffritto_ext.py --val_only`` subprocess (test chr9 is never built): Soffritto
backbone hidden 64 / layers 4, chunk 32, lr 1e-3, wd 0.01, AdamW (unchanged); short budget
``--epochs 60 --patience 12``, seed 42; objective = best val chr6 full-chromosome KL (raw arm).

Search space (20 trials on 9f by default):
  graph_mode   {hidden, input}
  K            {4, 8, 16, 32}            (half-window in bins)
  kernel       {gauss, laplace, cosine3}
  tau          10 ** U[-0.7, 0.3]        (0.2 .. 2.0; eig100 is ~N(0,1))
  gate         log U[0.1, 2.0]           (residual graph gate g)
  graph_layers {1, 2}                    (hidden mode)
  learn_gate   {False, True}             (hidden mode; sigmoid gate initialised at g)
Fixed: lr, wd, hidden, layers, chunk, epochs-cap, patience (isolate the topology effect).

Usage:
  python tune_opt8_graph.py --study opt8_graph_9f --nf 9 --workers 6 --trials_per_worker 1 --n_total 20
  (the parent spawns 6 worker processes; each loops asking for 1 trial until n_total is reached
   or the workers' budget is spent; the parent then writes TRIALS.md / trials.json / best_config.json)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, PROJECT_DIR, REPO_DIR
from transofritto.archzoo_hic.record import write_json

HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt78_hpo")
TRAINER = "repo/transofritto/archzoo_hic/train_soffritto_ext.py"
# enqueued first (must use the exact Optuna param names: tau is searched as log10_tau)
CANONICAL = {"graph_mode": "hidden", "K": 8, "kernel": "gauss", "log10_tau": -0.30103, "gate": 0.5,
             "graph_layers": 1, "learn_gate": False}


def cfg_tag(c: Dict[str, Any]) -> str:
    return (f"g{c['graph_mode'][0]}_{c['kernel']}_K{c['K']}_t{float(c['tau']):.3g}_g{float(c['gate']):.3g}"
            f"_L{int(c.get('graph_layers', 1))}" + ("_lg" if c.get("learn_gate") else ""))


def run_config(c: Dict[str, Any], nf: int, run_root: str, run_id: str, epochs: int, patience: int,
               seed: int, device: str) -> Dict[str, Any]:
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--n_features", str(nf), "--graph_mode", c["graph_mode"],
           "--K", str(c["K"]), "--graph_kernel", c["kernel"], "--graph_tau", str(c["tau"]),
           "--gate", str(c["gate"]), "--graph_layers", str(int(c.get("graph_layers", 1))),
           "--seed", str(seed), "--epochs", str(epochs), "--patience", str(patience),
           "--val_only", "--no_record", "--device", device, "--run_id", run_id, "--runs_root", run_root]
    if c.get("learn_gate"):
        cmd.append("--learn_gate")
    env = dict(os.environ, PYTHONPATH=str(REPO_DIR))
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, stdout=f, stderr=subprocess.STDOUT)
    out = {"run_id": run_id, "config": {k: c[k] for k in ("graph_mode", "K", "kernel", "tau", "gate",
                                                         "graph_layers", "learn_gate") if k in c},
           "n_features": nf, "seed": seed, "epochs_cap": epochs, "patience": patience,
           "returncode": p.returncode, "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        arm = m["final"]["arms"]["raw"]; hist = m["history"]
        out.update({"status": "completed", "best_val_kl": arm["best_val_kl"], "best_epoch": arm["best_epoch"],
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "val_spearman": arm["val"].get("SpearmanR"), "val_wasserstein": arm["val"].get("Wasserstein"),
                    "val_reload_delta": arm["val_reload_check_abs_delta"],
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_rss_mb": m["hardware"]["peak_memory"], "duration_seconds": m["duration_seconds"],
                    "params_total": m["model"]["params_total"], "params_graph": m["model"]["params_graph"],
                    "val_trajectory": [round(h["val_kl"], 6) for h in hist]})
    else:
        out.update({"status": "failed", "best_val_kl": None,
                    "error_tail": open(os.path.join(run_dir, "trial.out")).read()[-800:]})
    with open(os.path.join(run_dir, "trial_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def render(run_root: str, trials: List[Dict[str, Any]], extra_title: str = "") -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    write_json(os.path.join(run_root, "trials.json"), {"trials": trials})
    L = [f"# Option 8A graph-topology HPO trials (val chr6 only — test split never built) {extra_title}", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt8_graph.py`.", "",
         "| run_id | mode | kernel | K | tau | gate | L | learn_g | val KL | best ep | epochs | cap | ep s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(ok, key=lambda x: x["best_val_kl"]):
        c = t["config"]
        L.append(f"| {t['run_id']} | {c.get('graph_mode')} | {c.get('kernel')} | {c.get('K')} | {float(c.get('tau')):.3g} | "
                 f"{float(c.get('gate')):.3g} | {c.get('graph_layers')} | {c.get('learn_gate')} | {t['best_val_kl']:.5f} | "
                 f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.1f} |")
    fails = [t for t in trials if t.get("status") != "completed"]
    if fails:
        L += ["", "## Failed trials", ""] + [f"- {t['run_id']}: {t.get('error_tail', '')[-200:]}" for t in fails]
    L += ["", f"Completed {len(ok)}/{len(trials)} trials."]
    with open(os.path.join(run_root, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def worker(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(HPO_ROOT, args.study)
    os.makedirs(run_root, exist_ok=True)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    if args.worker == 0:
        # create study once and enqueue the canonical config (+ optional extra seeds)
        try:
            study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize",
                                        sampler=optuna.samplers.TPESampler(seed=1000, multivariate=True,
                                                                           n_startup_trials=8),
                                        load_if_exists=True)
            if len(study.trials) == 0:
                study.enqueue_trial(CANONICAL, skip_if_exists=True)
                for extra in (json.loads(args.extra_enqueue) if args.extra_enqueue else []):
                    study.enqueue_trial(extra, skip_if_exists=True)
        except Exception as e:  # noqa: BLE001  (race on creation: another worker created it)
            print(f"[worker0] study create race: {e!r}")
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1000 + args.worker, multivariate=True,
                                                                   n_startup_trials=8))

    def objective(trial):
        mode = trial.suggest_categorical("graph_mode", ["hidden", "input"])
        K = trial.suggest_categorical("K", [4, 8, 16, 32])
        kernel = trial.suggest_categorical("kernel", ["gauss", "laplace", "cosine3"])
        tau = 10.0 ** trial.suggest_float("log10_tau", -0.7, 0.3)
        gate = trial.suggest_float("gate", 0.1, 2.0, log=True)
        # always suggest graph_layers / learn_gate so the optuna parameter space is static
        layers = trial.suggest_categorical("graph_layers", [1, 2])
        learn_gate = trial.suggest_categorical("learn_gate", [False, True])
        if mode == "input":
            layers, learn_gate = 1, False
        c = {"graph_mode": mode, "K": K, "kernel": kernel, "tau": round(float(tau), 4),
             "gate": round(float(gate), 4), "graph_layers": layers, "learn_gate": learn_gate}
        rid = f"t{trial.number:02d}_{cfg_tag(c)}"
        res = run_config(c, args.nf, run_root, rid, args.epochs, args.patience, args.seed, args.device)
        trial.set_user_attr("run_id", rid)
        trial.set_user_attr("result", {k: res.get(k) for k in ("best_val_kl", "best_epoch", "epochs_run",
                                                               "wall_sec", "status")})
        if res.get("status") != "completed" or res.get("best_val_kl") is None:
            raise optuna.TrialPruned("failed")
        return float(res["best_val_kl"])

    study.optimize(objective, n_trials=args.trials_per_worker, gc_after_trial=True)
    return 0


def summary(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(HPO_ROOT, args.study)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    study = optuna.load_study(study_name=args.study, storage=storage)
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    pruned = [t for t in study.trials if t.state.name == "PRUNED"]
    trials = []
    for t in study.trials:
        rid = t.user_attrs.get("run_id")
        if not rid:
            continue
        tr_path = os.path.join(run_root, rid, "trial_result.json")
        if os.path.exists(tr_path):
            trials.append(json.load(open(tr_path)))
    render(run_root, trials, extra_title=f"({args.study})")
    order = sorted(done, key=lambda t: t.value)
    best = order[0] if order else None
    out = {"study": args.study, "n_trials": len(study.trials), "n_complete": len(done), "n_pruned": len(pruned),
           "wall_sec_total": float(sum((t.user_attrs.get("result") or {}).get("wall_sec", 0) or 0 for t in study.trials)),
           "best": ({"number": best.number, "val_kl": best.value, "params": best.params,
                     "run_id": best.user_attrs.get("run_id")} if best else None),
           "top5": [{"number": t.number, "val_kl": t.value, "params": t.params,
                     "run_id": t.user_attrs.get("run_id")} for t in order[:5]]}
    write_json(os.path.join(run_root, "trials_summary.json"), out)
    write_json(os.path.join(run_root, "best_config.json"),
               {"study": args.study, "n_features": args.nf, "best": out["best"], "top5": out["top5"],
                "epochs_cap": args.epochs, "patience": args.patience, "seed": args.seed})
    print("[summary]", json.dumps({k: v for k, v in out.items() if k != "top5"}))
    return 0


def fixed(args) -> int:
    """Run an explicit list of configs (no Optuna) with a process pool: --fixed_configs file.json."""
    import concurrent.futures as cf
    run_root = os.path.join(HPO_ROOT, args.study)
    os.makedirs(run_root, exist_ok=True)
    cfgs = json.load(open(args.fixed_configs))
    trials: List[Dict[str, Any]] = []
    t0 = time.time()

    def one(i_c):
        i, c = i_c
        rid = f"f{i:02d}_{cfg_tag(c)}"
        return run_config(c, args.nf, run_root, rid, args.epochs, args.patience, args.seed, args.device)

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(one, list(enumerate(cfgs))):
            trials.append(res)
            render(run_root, trials, extra_title=f"({args.study}, fixed configs)")
            print(f"[{len(trials)}/{len(cfgs)}] {res['run_id']}: {res.get('status')} best_val_kl={res.get('best_val_kl')} "
                  f"ep={res.get('best_epoch')} wall={res.get('wall_sec', 0):.0f}s", flush=True)
    render(run_root, trials, extra_title=f"({args.study}, fixed configs)")
    ok = [t for t in trials if t.get("status") == "completed"]
    best = sorted(ok, key=lambda t: t["best_val_kl"])
    write_json(os.path.join(run_root, "trials_summary.json"),
               {"study": args.study, "n_features": args.nf, "n_trials": len(trials), "n_complete": len(ok),
                "elapsed_sec": time.time() - t0,
                "top5": [{"run_id": t["run_id"], "val_kl": t["best_val_kl"], "config": t["config"]} for t in best[:5]]})
    print("[fixed done]", json.dumps({"n_complete": len(ok), "best": [t["run_id"] for t in best[:3]]}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--trials_per_worker", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--worker", type=int, default=None, help="internal: run one optuna worker")
    ap.add_argument("--extra_enqueue", type=str, default=None, help="JSON list of extra configs to enqueue first")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--fixed_configs", type=str, default=None, help="JSON list of explicit configs (no optuna)")
    a = ap.parse_args(argv)
    if a.fixed_configs:
        return fixed(a)
    if a.worker is not None:
        return worker(a)
    if a.summary_only:
        return summary(a)
    run_root = os.path.join(HPO_ROOT, a.study)
    os.makedirs(run_root, exist_ok=True)
    t0 = time.time()
    procs = []
    for w in range(a.workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--study", a.study, "--nf", str(a.nf), "--worker", str(w),
               "--trials_per_worker", str(a.trials_per_worker), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--seed", str(a.seed), "--device", a.device]
        if a.extra_enqueue and w == 0:
            cmd += ["--extra_enqueue", a.extra_enqueue]
        p = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                             stdout=open(os.path.join(run_root, f"worker{w}.log"), "w"), stderr=subprocess.STDOUT)
        procs.append(p)
        if w == 0:
            time.sleep(4)          # let worker 0 create the study / enqueue before the others start
    for p in procs:
        p.wait()
    print(f"[parent] all workers done in {time.time()-t0:.0f}s")
    return summary(a)


if __name__ == "__main__":
    sys.exit(main())
