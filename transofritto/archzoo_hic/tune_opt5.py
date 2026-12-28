#!/usr/bin/env python
"""Option 5 (ModernTCN / TSMixer / DLinear) — VAL chr6 ONLY Optuna HPO.

Parallel TPE workers sharing one SQLite study (``TPESampler(multivariate=True,
n_startup_trials=10)``, direction=minimize).  Each trial is a
``train_fullchrom_seq.py --val_only`` subprocess: the test chr9 split is never built
(``test_chroms=[]``), scalers are fit on the training chromosomes only, and the objective is
the best val chr6 full-chromosome KL reached within the trial epoch cap (early-stopping
patience on val chr6).  All trials are logged (``TRIALS.md``, ``trials.csv``, ``trials.json``,
``trials_summary.json``, ``best_config.json``, ``study.db``).

Search spaces (see ``suggest_config``):
  moderntcn: dims = [d, 2d] (2 stages) or [d, 2d, 2d] (3 stages) with d in {24, 32, 48};
             num_blocks per stage in {1, 2}; large_size in {15, 31, 51}; ffn_ratio {2, 4};
             dropout {0, 0.1}; patch_size {8, 16}; lr logU[3e-4, 5e-3]; wd logU[1e-4, 1e-1].
  tsmixer:   seg_len {128, 256, 512}; d_model {64, 128, 256}; e_layers {2, 4, 6};
             dropout {0, 0.1, 0.2}; norm {none, layer}; lr logU[3e-4, 5e-3]; wd logU[1e-4, 1e-1].
  dlinear:   seg_len {128, 256, 512}; moving_avg {7, 15, 25, 51}; individual {False, True};
             lr logU[3e-4, 8e-3]; wd logU[1e-5, 1e-1].

Usage:
  python tune_opt5.py --arch moderntcn --study opt5_moderntcn_10f --nf 10 --workers 3 \
      --trials_per_worker 6 --epochs 80 --patience 25 --device mps
  (parent spawns the workers; afterwards it writes TRIALS.md / trials.json / best_config.json)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import PROJECT_DIR, REPO_DIR
from transofritto.archzoo_hic.record import write_json
from transofritto.archzoo_hic.train_fullchrom_seq import OPT5_HPO_DIR, arch_tag

TRAINER = "repo/transofritto/archzoo_hic/train_fullchrom_seq.py"
OPT5_ARCHS = ("moderntcn", "tsmixer", "dlinear")


# ---------------------------------------------------------------------------
# search spaces
# ---------------------------------------------------------------------------
def suggest_config(trial, arch: str) -> Dict[str, Any]:
    if arch == "moderntcn":
        # NB: every categorical suggestion has a STATIC value space (Optuna multivariate TPE
        # rejects dynamic categorical spaces across trials); the stage-dependent lists are
        # derived after sampling.
        n_stages = trial.suggest_categorical("n_stages", [2, 3])
        d = trial.suggest_categorical("d_base", [24, 26, 32])
        dims = [d, 2 * d] if n_stages == 2 else [d, 2 * d, 2 * d]
        nblk = trial.suggest_categorical("blocks_per_stage", [1, 2])
        num_blocks = [int(nblk)] * n_stages
        k = trial.suggest_categorical("large_size", [15, 31, 51])
        large_size = [int(k)] * n_stages
        c = {
            "dims": dims, "num_blocks": num_blocks, "large_size": large_size,
            "ffn_ratio": float(trial.suggest_categorical("ffn_ratio", [2.0, 4.0])),
            "dropout": float(trial.suggest_categorical("dropout", [0.0, 0.1])),
            "head_dropout": 0.1,
            "patch_size": int(trial.suggest_categorical("patch_size", [8, 16])),
            "small_size": 5, "use_multi_scale": True, "downsample_ratio": 2,
        }
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    elif arch == "tsmixer":
        c = {
            "seg_len": int(trial.suggest_categorical("seg_len", [128, 256, 512])),
            "d_model": int(trial.suggest_categorical("d_model", [64, 128, 256])),
            "e_layers": int(trial.suggest_categorical("e_layers", [2, 4, 6])),
            "dropout": float(trial.suggest_categorical("dropout", [0.0, 0.1, 0.2])),
            "norm": str(trial.suggest_categorical("norm", ["none", "layer"])),
        }
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    elif arch == "dlinear":
        c = {
            "seg_len": int(trial.suggest_categorical("seg_len", [128, 256, 512])),
            "moving_avg": int(trial.suggest_categorical("moving_avg", [7, 15, 25, 51])),
            "individual": bool(trial.suggest_categorical("individual", [False, True])),
        }
        lr = trial.suggest_float("lr", 3e-4, 8e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
    else:
        raise ValueError(arch)
    return {"arch_config": c, "lr": float(lr), "weight_decay": float(wd)}


def space_doc(arch: str) -> Dict[str, Any]:
    if arch == "moderntcn":
        return {"n_stages": [2, 3], "d_base": [24, 26, 32], "dims": "[d, 2d] or [d, 2d, 2d]",
                "blocks_per_stage": [1, 2], "large_size": [15, 31, 51],
                "ffn_ratio": [2.0, 4.0], "dropout": [0.0, 0.1], "patch_size": [8, 16],
                "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]",
                "fixed": {"small_size": 5, "use_multi_scale": True, "downsample_ratio": 2,
                          "head_dropout": 0.1, "batch_size": "1 chromosome/step"}}
    if arch == "tsmixer":
        return {"seg_len": [128, 256, 512], "d_model": [64, 128, 256], "e_layers": [2, 4, 6],
                "dropout": [0.0, 0.1, 0.2], "norm": ["none", "layer"],
                "lr": "log-uniform [3e-4, 5e-3]", "weight_decay": "log-uniform [1e-4, 1e-1]",
                "fixed": {"batch_size": 8}}
    return {"seg_len": [128, 256, 512], "moving_avg": [7, 15, 25, 51], "individual": [False, True],
            "lr": "log-uniform [3e-4, 8e-3]", "weight_decay": "log-uniform [1e-5, 1e-1]",
            "fixed": {"batch_size": 8}}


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


def _short_cfg(c: Dict[str, Any], arch: str) -> str:
    a = c["arch_config"]
    if arch == "moderntcn":
        return (f"dims={a['dims']} nb={a['num_blocks']} k={a['large_size'][0]} ff={a['ffn_ratio']:g} "
                f"dr={a['dropout']:g} ps={a['patch_size']} lr={c['lr']:.2e} wd={c['weight_decay']:.1e}")
    if arch == "tsmixer":
        return (f"S{a['seg_len']} d{a['d_model']} e{a['e_layers']} dr{a['dropout']:g} n={a['norm']} "
                f"lr={c['lr']:.2e} wd={c['weight_decay']:.1e}")
    return (f"S{a['seg_len']} ma{a['moving_avg']} ind={int(bool(a['individual']))} "
            f"lr={c['lr']:.2e} wd={c['weight_decay']:.1e}")


def render(run_root: str, arch: str, trials: List[Dict[str, Any]]) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    write_json(os.path.join(run_root, "trials.json"), {"arch": arch, "trials": trials})
    L = [f"# {arch} HPO trials (Option 5; val chr6 only — test chr9 never built)", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt5.py`.", "",
         "| rank | run_id | val chr6 KL | best ep | epochs | cap | params | ep s | config |",
         "|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(sorted(ok, key=lambda x: x["best_val_kl"]), 1):
        L.append(f"| {i} | {t['run_id']} | {t['best_val_kl']:.5f} | {t['best_epoch']} | {t['epochs_run']} | "
                 f"{t['cap_binding']} | {t['params_total']} | {t['epoch_sec_median']:.2f} | `{_short_cfg(t['config'], arch)}` |")
    fails = [t for t in trials if t.get("status") != "completed"]
    if fails:
        L += ["", "## Failed trials", ""] + [f"- {t['run_id']}: {t.get('error_tail', '')[-300:]}" for t in fails]
    L += ["", f"Completed {len(ok)}/{len(trials)} trials."]
    with open(os.path.join(run_root, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(run_root, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "run_id", "status", "best_val_kl", "best_epoch", "epochs_run", "cap_binding",
                    "epoch_sec_median", "params_total", "wall_sec", "config_json"])
        for t in trials:
            w.writerow([t.get("number"), t["run_id"], t.get("status"), t.get("best_val_kl"), t.get("best_epoch"),
                        t.get("epochs_run"), t.get("cap_binding"), t.get("epoch_sec_median"), t.get("params_total"),
                        round(t.get("wall_sec", 0), 1), json.dumps(t["config"])])


def _runs_root(study: str) -> str:
    return os.path.join(OPT5_HPO_DIR, study)


def worker(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = _runs_root(args.study)
    os.makedirs(run_root, exist_ok=True)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 180, "check_same_thread": False}})
    if args.worker == 0:
        try:
            study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize",
                                        sampler=optuna.samplers.TPESampler(seed=1000, multivariate=True, n_startup_trials=10),
                                        load_if_exists=True)
            if len(study.trials) == 0 and args.extra_enqueue:
                for extra in json.loads(args.extra_enqueue):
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
    run_root = _runs_root(args.study)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 180, "check_same_thread": False}})
    trials: List[Dict[str, Any]] = []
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
    """Run an explicit list of configs (no Optuna) with a process pool (confirmation runs)."""
    import concurrent.futures as cf
    run_root = _runs_root(args.study)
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
            render(run_root, args.arch, trials)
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
    ap.add_argument("--arch", type=str, required=True, choices=list(OPT5_ARCHS))
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--trials_per_worker", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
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
    run_root = _runs_root(a.study)
    os.makedirs(run_root, exist_ok=True)
    if a.summary_only:
        return summary(a)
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
