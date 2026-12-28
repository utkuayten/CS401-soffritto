#!/usr/bin/env python
"""Option 3 (xLSTM) / Option 4 (TimeMixer) — VAL chr6 ONLY Optuna HPO.

Parallel TPE workers sharing one SQLite study (``TPESampler(multivariate=True,
n_startup_trials=10)``, direction=minimize).  Each trial is a
``train_fullchrom_seq.py --val_only`` subprocess: the test chr9 split is never built
(``test_chroms=[]``), scalers are fit on the training chromosomes only, and the objective is
the best val chr6 full-chromosome KL reached within the trial epoch cap (early-stopping
patience on val chr6).  All trials are logged (``TRIALS.md``, ``trials.csv``, ``trials.json``,
``trials_summary.json``, ``best_config.json``, ``study.db``).

Search spaces (see ``suggest_config``):
  xLSTM: d_model {64,96,128}, num_blocks {2,3,4,6}, num_heads {2,4}, ffn_factor {0,1.3,2},
         dropout {0,0.1}, chunk_len {64,128,256}, lr logU[2e-4,6e-3], wd logU[1e-4,1e-1];
         bidirectional is evaluated as an explicit extra config on the best unidirectional config.
  TimeMixer: d_model {32,64,96,128}, e_layers {1,2,3,4}, n_scales {2,3,4}, moving_avg {7,15,25,51},
         seg_len {256,512}, d_ff_factor {1,2,4}, head_mode {sum,finest}, residual {F,T},
         dropout {0,0.1}, lr logU[3e-4,6e-3], wd logU[1e-4,1e-1].

Usage:
  python tune_opt34.py --arch xlstm --study xlstm_9f --workers 4 --trials_per_worker 5 \
      --epochs 60 --patience 20 --device cpu --cpu_threads 1
  python tune_opt34.py --arch timemixer --study timemixer_9f --workers 2 --trials_per_worker 6 \
      --epochs 150 --patience 40 --device mps
  (parent spawns the workers; afterwards it writes TRIALS.md / trials.json / best_config.json)
"""

from __future__ import annotations

import argparse
import json
import math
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
from transofritto.archzoo_hic.train_fullchrom_seq import OPT34_HPO_DIR, arch_tag

TRAINER = "repo/transofritto/archzoo_hic/train_fullchrom_seq.py"


# ---------------------------------------------------------------------------
# search spaces
# ---------------------------------------------------------------------------
def suggest_config(trial, arch: str) -> Dict[str, Any]:
    if arch == "xlstm":
        c = {
            "d_model": trial.suggest_categorical("d_model", [64, 96, 128]),
            "num_blocks": trial.suggest_categorical("num_blocks", [2, 3, 4, 6]),
            "num_heads": trial.suggest_categorical("num_heads", [2, 4]),
            "ffn_factor": trial.suggest_categorical("ffn_factor", [0.0, 1.3, 2.0]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1]),
            "chunk_len": trial.suggest_categorical("chunk_len", [64, 128, 256]),
        }
        lr = trial.suggest_float("lr", 2e-4, 6e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    elif arch == "timemixer":
        c = {
            "d_model": trial.suggest_categorical("d_model", [32, 64, 96, 128]),
            "e_layers": trial.suggest_categorical("e_layers", [1, 2, 3, 4]),
            "n_scales": trial.suggest_categorical("n_scales", [2, 3, 4]),
            "moving_avg": trial.suggest_categorical("moving_avg", [7, 15, 25, 51]),
            "seg_len": trial.suggest_categorical("seg_len", [256, 512]),
            "d_ff_factor": trial.suggest_categorical("d_ff_factor", [1.0, 2.0, 4.0]),
            "head_mode": trial.suggest_categorical("head_mode", ["sum", "finest"]),
            "residual": trial.suggest_categorical("residual", [False, True]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1]),
        }
        lr = trial.suggest_float("lr", 3e-4, 6e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    else:
        raise ValueError(arch)
    return {"arch_config": c, "lr": float(lr), "weight_decay": float(wd)}


def space_doc(arch: str) -> Dict[str, Any]:
    if arch == "xlstm":
        return {"d_model": [64, 96, 128], "num_blocks": [2, 3, 4, 6], "num_heads": [2, 4],
                "ffn_factor": [0.0, 1.3, 2.0], "dropout": [0.0, 0.1], "chunk_len": [64, 128, 256],
                "lr": "log-uniform [2e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]",
                "fixed": {"proj_factor": 2.0, "qkv_proj_blocksize": 4, "conv_kernel": 4, "bidirectional": False,
                          "bias": False, "embed_bias": True, "head_hidden": 0}}
    return {"d_model": [32, 64, 96, 128], "e_layers": [1, 2, 3, 4], "n_scales": [2, 3, 4],
            "moving_avg": [7, 15, 25, 51], "seg_len": [256, 512], "d_ff_factor": [1.0, 2.0, 4.0],
            "head_mode": ["sum", "finest"], "residual": [False, True], "dropout": [0.0, 0.1],
            "lr": "log-uniform [3e-4, 6e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]",
            "fixed": {"downsample_window": 2, "batch_size": 8, "layer_norm": False}}


def run_config(c: Dict[str, Any], arch: str, nf: int, run_root: str, run_id: str, epochs: int,
               patience: int, seed: int, device: str, cpu_threads: int = 1) -> Dict[str, Any]:
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--arch", arch, "--arch_config", json.dumps(c["arch_config"]),
           "--n_features", str(nf), "--lr", str(c["lr"]), "--weight_decay", str(c["weight_decay"]),
           "--epochs", str(epochs), "--patience", str(patience), "--seed", str(seed),
           "--val_only", "--no_record", "--device", device, "--cpu_threads", str(cpu_threads),
           "--run_id", run_id, "--runs_root", run_root]
    env = dict(os.environ, PYTHONPATH=str(REPO_DIR))
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": run_id, "arch": arch, "config": c, "n_features": nf, "seed": seed,
                           "epochs_cap": epochs, "patience": patience, "returncode": p.returncode,
                           "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        arm = m["final"]["arms"]["raw"]
        hist = m["history"]
        out.update({"status": "completed", "best_val_kl": arm["best_val_kl"], "best_epoch": arm["best_epoch"],
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "val_spearman": arm["val"].get("SpearmanR"),
                    "val_reload_delta": arm["val_reload_check_abs_delta"],
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_memory": m["hardware"]["peak_memory"],
                    "duration_seconds": m["duration_seconds"],
                    "params_total": m["model"]["params_total"],
                    "val_trajectory": [round(h["val_kl"], 6) for h in hist]})
    else:
        tail = ""
        try:
            tail = open(os.path.join(run_dir, "trial.out")).read()[-800:]
        except Exception:
            pass
        out.update({"status": "failed", "best_val_kl": None, "error_tail": tail})
    with open(os.path.join(run_dir, "trial_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def render(run_root: str, arch: str, trials: List[Dict[str, Any]], extra_title: str = "") -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    write_json(os.path.join(run_root, "trials.json"), {"arch": arch, "trials": trials})
    cols = (["run_id", "d_model", "L", "h", "ffn", "drop", "chunk", "lr", "wd", "val KL", "best ep", "epochs", "cap", "ep s"]
            if arch == "xlstm" else
            ["run_id", "d_model", "e", "sc", "ma", "S", "ff", "head", "res", "drop", "lr", "wd", "val KL", "best ep", "epochs", "cap", "ep s"])
    L = [f"# {arch} HPO trials (val chr6 only — test split never built) {extra_title}", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt34.py`.", "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]

    def fnum(v: float, nd: int = 2) -> str:
        if v is None:
            return "n/a"
        if abs(v) < 0.01:
            return f"{v:.1e}"
        return f"{v:.{nd}f}"

    for t in sorted(ok, key=lambda x: x["best_val_kl"]):
        c = t["config"]["arch_config"]
        lr, wd = t["config"]["lr"], t["config"]["weight_decay"]
        if arch == "xlstm":
            L.append(f"| {t['run_id']} | {c['d_model']} | {c['num_blocks']} | {c['num_heads']} | {c['ffn_factor']} | "
                     f"{c['dropout']} | {c['chunk_len']} | {fnum(lr)} | {fnum(wd)} | {t['best_val_kl']:.5f} | "
                     f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.1f} |")
        else:
            L.append(f"| {t['run_id']} | {c['d_model']} | {c['e_layers']} | {c['n_scales']} | {c['moving_avg']} | "
                     f"{c['seg_len']} | {c['d_ff_factor']} | {c['head_mode']} | {int(bool(c['residual']))} | "
                     f"{c['dropout']} | {fnum(lr)} | {fnum(wd)} | {t['best_val_kl']:.5f} | {t['best_epoch']} | "
                     f"{t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.2f} |")
    fails = [t for t in trials if t.get("status") != "completed"]
    if fails:
        L += ["", "## Failed trials", ""] + [f"- {t['run_id']}: {t.get('error_tail', '')[-300:]}" for t in fails]
    L += ["", f"Completed {len(ok)}/{len(trials)} trials."]
    with open(os.path.join(run_root, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    # csv
    import csv
    with open(os.path.join(run_root, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "run_id", "status", "best_val_kl", "best_epoch", "epochs_run", "cap_binding",
                    "epoch_sec_median", "params_total", "wall_sec", "config_json"])
        for t in trials:
            w.writerow([t.get("number"), t["run_id"], t.get("status"), t.get("best_val_kl"), t.get("best_epoch"),
                        t.get("epochs_run"), t.get("cap_binding"), t.get("epoch_sec_median"), t.get("params_total"),
                        round(t.get("wall_sec", 0), 1), json.dumps(t["config"])])


def worker(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(OPT34_HPO_DIR, args.study)
    os.makedirs(run_root, exist_ok=True)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 180, "check_same_thread": False}})
    if args.worker == 0:
        try:
            study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize",
                                        sampler=optuna.samplers.TPESampler(seed=1000, multivariate=True, n_startup_trials=10),
                                        load_if_exists=True)
            if len(study.trials) == 0:
                for extra in (json.loads(args.extra_enqueue) if args.extra_enqueue else []):
                    study.enqueue_trial(extra, skip_if_exists=True)
        except Exception as e:  # noqa: BLE001 (creation race)
            print(f"[worker0] study create race: {e!r}")
    study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1000 + args.worker, multivariate=True,
                                                                   n_startup_trials=10))

    def objective(trial):
        c = suggest_config(trial, args.arch)
        rid = f"t{trial.number:02d}_{arch_tag(args.arch, c['arch_config'])}"
        res = run_config(c, args.arch, args.nf, run_root, rid, args.epochs, args.patience, args.seed,
                         args.device, args.cpu_threads)
        trial.set_user_attr("run_id", rid)
        trial.set_user_attr("result", {k: res.get(k) for k in ("best_val_kl", "best_epoch", "epochs_run",
                                                               "wall_sec", "status", "params_total")})
        if res.get("status") != "completed" or res.get("best_val_kl") is None:
            raise optuna.TrialPruned("failed")
        return float(res["best_val_kl"])

    study.optimize(objective, n_trials=args.trials_per_worker, gc_after_trial=True)
    return 0


def summary(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(OPT34_HPO_DIR, args.study)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 180, "check_same_thread": False}})
    trials: List[Dict[str, Any]] = []
    order: List[int] = []
    try:
        study = optuna.load_study(study_name=args.study, storage=storage)
        for t in study.trials:
            rid = t.user_attrs.get("run_id")
            if not rid:
                continue
            p = os.path.join(run_root, rid, "trial_result.json")
            if os.path.exists(p):
                tr = json.load(open(p))
                tr["number"] = int(t.number)
                tr["optuna_state"] = t.state.name
                tr["optuna_value"] = t.value
                trials.append(tr)
                order.append(int(t.number))
        states = {s: sum(1 for t in study.trials if t.state.name == s) for s in ("COMPLETE", "PRUNED", "FAIL")}
        n_opt = len(study.trials)
    except Exception as e:  # noqa: BLE001
        states = {"error": str(e)}
        n_opt = len(trials)
    render(run_root, args.arch, trials)
    ok = sorted([t for t in trials if t.get("status") == "completed"], key=lambda x: x["best_val_kl"])
    out = {"study": args.study, "arch": args.arch, "n_features": args.nf, "n_trials": n_opt, "states": states,
           "n_completed_trial_runs": len(ok), "top5": ok[:5], "best": (ok[0] if ok else None)}
    write_json(os.path.join(run_root, "trials_summary.json"), out)
    write_json(os.path.join(run_root, "best_config.json"),
               {"study": args.study, "arch": args.arch, "n_features": args.nf, "epochs_cap": args.epochs,
                "patience": args.patience, "seed": args.seed, "best": ok[0] if ok else None,
                "top5": [{"run_id": t["run_id"], "best_val_kl": t["best_val_kl"], "config": t["config"]} for t in ok[:5]]})
    print("[summary]", json.dumps({"study": args.study, "n_trials": n_opt, "states": states,
                                   "best_val_kl": (ok[0]["best_val_kl"] if ok else None),
                                   "best_config": (ok[0]["config"] if ok else None)}))
    return 0


def fixed(args) -> int:
    """Run an explicit list of configs (no Optuna) with a process pool."""
    import concurrent.futures as cf
    run_root = os.path.join(OPT34_HPO_DIR, args.study)
    os.makedirs(run_root, exist_ok=True)
    cfgs = json.load(open(args.fixed_configs))
    trials: List[Dict[str, Any]] = []
    t0 = time.time()

    def one(i_c):
        i, c = i_c
        rid = f"f{i:02d}_{arch_tag(args.arch, c['arch_config'])}"
        r = run_config(c, args.arch, args.nf, run_root, rid, args.epochs, args.patience, args.seed,
                       args.device, args.cpu_threads)
        r["number"] = i
        return r

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(one, list(enumerate(cfgs))):
            trials.append(res)
            render(run_root, args.arch, trials, extra_title=f"({args.study}, fixed configs)")
            print(f"[{len(trials)}/{len(cfgs)}] {res['run_id']}: {res.get('status')} "
                  f"best_val_kl={res.get('best_val_kl')} ep={res.get('best_epoch')} wall={res.get('wall_sec', 0):.0f}s", flush=True)
    ok = sorted([t for t in trials if t.get("status") == "completed"], key=lambda x: x["best_val_kl"])
    write_json(os.path.join(run_root, "trials_summary.json"),
               {"study": args.study, "arch": args.arch, "n_features": args.nf, "n_trials": len(trials),
                "n_complete": len(ok), "n_pruned": 0, "n_fail": len(trials) - len(ok), "elapsed_sec": time.time() - t0,
                "best": ({"run_id": ok[0]["run_id"], "best_val_kl": ok[0]["best_val_kl"], "config": ok[0]["config"],
                          "best_epoch": ok[0].get("best_epoch"), "epochs_run": ok[0].get("epochs_run"),
                          "cap_binding": ok[0].get("cap_binding"), "params_total": ok[0].get("params_total")} if ok else None),
                "top5": [{"run_id": t["run_id"], "best_val_kl": t["best_val_kl"], "config": t["config"],
                          "best_epoch": t.get("best_epoch"), "epochs_run": t.get("epochs_run"),
                          "cap_binding": t.get("cap_binding"), "params_total": t.get("params_total")} for t in ok[:5]]})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, required=True, choices=["xlstm", "timemixer"])
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=9)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--trials_per_worker", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--cpu_threads", type=int, default=1)
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--extra_enqueue", type=str, default=None)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--fixed_configs", type=str, default=None)
    a = ap.parse_args(argv)
    if a.fixed_configs:
        return fixed(a)
    if a.worker is not None:
        return worker(a)
    run_root = os.path.join(OPT34_HPO_DIR, a.study)
    os.makedirs(run_root, exist_ok=True)
    if a.summary_only:
        return summary(a)
    # study setup file
    setup = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "arch": a.arch, "study": a.study,
             "n_features": a.nf, "epochs_cap": a.epochs, "patience": a.patience, "seed": a.seed,
             "device": a.device, "cpu_threads": (a.cpu_threads if a.device == "cpu" else None),
             "workers": a.workers, "trials_per_worker": a.trials_per_worker,
             "search_space": space_doc(a.arch),
             "optimizer": "AdamW, constant lr, grad_clip 1.0",
             "data": {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [],
                      "note": "val chr6 only; test chr9 split never built during HPO"},
             "objective": "best val chr6 full-chromosome KL within the trial epoch cap",
             "pruning": "none during a trial; early stopping patience on val chr6 inside each trial",
             "command": " ".join([sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:]))}
    write_json(os.path.join(run_root, "hpo_setup.json"), setup)
    t0 = time.time()
    procs = []
    for w in range(a.workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--arch", a.arch, "--study", a.study, "--nf", str(a.nf),
               "--worker", str(w), "--trials_per_worker", str(a.trials_per_worker), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--seed", str(a.seed), "--device", a.device,
               "--cpu_threads", str(a.cpu_threads)]
        if a.extra_enqueue and w == 0:
            cmd += ["--extra_enqueue", a.extra_enqueue]
        p = subprocess.Popen(cmd, cwd=str(PROJECT_DIR), env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                             stdout=open(os.path.join(run_root, f"worker{w}.log"), "w"), stderr=subprocess.STDOUT)
        procs.append(p)
        if w == 0:
            time.sleep(4)
    for p in procs:
        p.wait()
    elapsed = time.time() - t0
    print(f"[parent] all workers done in {elapsed:.0f}s")
    setup["elapsed_sec"] = elapsed
    write_json(os.path.join(run_root, "hpo_setup.json"), setup)
    a.summary_only = True
    return summary(a)


if __name__ == "__main__":
    sys.exit(main())
