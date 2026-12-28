#!/usr/bin/env python
"""Option 6 (multi-scale windowed transformer + RoPE/ALiBi + teacher-history) — VAL chr6
ONLY Optuna HPO (10f, teacher_history, seq_len=32 fixed -> identical windows to multiarch).

Parallel TPE workers sharing one SQLite study.  Every trial is a
``train_ms_window.py --val_only`` subprocess (test chr9 never built), objective = best
val chr6 KL within the trial epoch cap.

Search space (all categorical value spaces are STATIC; family-dependent values are derived
after sampling so multivariate TPE stays compatible across trials):

  fine_mode  {"patch", "inv"}
  pos_enc    {"abs", "rope", "alibi"}      (patch family; inv uses "abs" = no PE)
  fusion     {"concat", "gate"}            (patch family; inv uses "concat")
  patch_cfg  {"8x4", "8x8", "16x8", "16x16"}   (patch_len x patch_stride; (32-patch_len)%stride==0)
  scales     {"none", "10x8", "10x8,100x4", "10x8,100x8", "10x16,100x8", "10x8,100x8,1000x4"}
  d_model    {64, 128}
  e_layers   {2, 3}
  d_ff_factor{2.0, 4.0}                    (d_ff = round(d_ff_factor * d_model))
  dropout    {0.0, 0.1}
  lr         log-uniform [5e-4, 5e-3]
  weight_decay log-uniform [1e-4, 1e-1]
  fixed      n_heads=4, alibi_scale=10 bins, rope_base=10000, batch_size=128,
             mode=teacher_history, n_features=10 (HiC 10th), seq_len=32, label_len=16, pred_len=1

Usage:
  python tune_opt6.py --study opt6_ms_10f_teacher --workers 3 --trials_per_worker 7 \
      --epochs 70 --patience 18 --device mps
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

TRAINER = "repo/transofritto/archzoo_hic/train_ms_window.py"
OPT6_HPO_DIR = os.path.join(str(PROJECT_DIR), "runs", "archzoo", "_opt6_hpo")
PATCH_CFGS = ["8x4", "8x8", "16x8", "16x16"]
SCALE_KEYS = ["none", "10x8", "10x8,100x4", "10x8,100x8", "10x16,100x8", "10x8,100x8,1000x4"]


def _scale_list(key: str) -> List[List[int]]:
    if key == "none":
        return []
    out = []
    for part in key.split(","):
        p, n = part.split("x")
        out.append([int(p), int(n)])
    return out


def _tag(cfg: dict) -> str:
    sc = "-".join(f"{p}x{n}" for p, n in cfg.get("scales", [])) or "noscale"
    if cfg.get("fine_mode") == "inv":
        return f"inv_d{cfg['d_model']}_e{cfg['e_layers']}_sc{sc}_dr{cfg['dropout']:g}"
    return (f"{cfg['fine_mode']}_{cfg['pos_enc']}_{cfg['fusion']}_d{cfg['d_model']}_e{cfg['e_layers']}"
            f"_pl{cfg['patch_len']}s{cfg['patch_stride']}_sc{sc}_dr{cfg['dropout']:g}")


def suggest_config(trial) -> Dict[str, Any]:
    fine_mode = trial.suggest_categorical("fine_mode", ["patch", "inv"])
    pos_enc = trial.suggest_categorical("pos_enc", ["abs", "rope", "alibi"])
    fusion = trial.suggest_categorical("fusion", ["concat", "gate"])
    patch_cfg = trial.suggest_categorical("patch_cfg", PATCH_CFGS)
    scales_key = trial.suggest_categorical("scales", SCALE_KEYS)
    d_model = trial.suggest_categorical("d_model", [64, 128])
    e_layers = trial.suggest_categorical("e_layers", [2, 3])
    d_ff_factor = trial.suggest_categorical("d_ff_factor", [2.0, 4.0])
    dropout = trial.suggest_categorical("dropout", [0.0, 0.1])
    lr = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
    pl, ps = (int(x) for x in patch_cfg.split("x"))
    c: Dict[str, Any] = {
        "fine_mode": fine_mode, "d_model": int(d_model), "e_layers": int(e_layers), "n_heads": 4,
        "d_ff": int(round(float(d_ff_factor) * int(d_model))), "dropout": float(dropout),
        "scales": _scale_list(scales_key), "seq_len": 32,
    }
    if fine_mode == "patch":
        c.update({"pos_enc": pos_enc, "fusion": fusion, "patch_len": pl, "patch_stride": ps})
    else:
        c.update({"pos_enc": "abs", "fusion": "concat"})
    return {"arch_config": c, "lr": float(lr), "weight_decay": float(wd),
            "tag_params": {"pos_enc": pos_enc, "fusion": fusion, "patch_cfg": patch_cfg,
                           "scales_key": scales_key, "d_ff_factor": d_ff_factor}}


def space_doc() -> Dict[str, Any]:
    return {"fine_mode": ["patch", "inv"], "pos_enc": ["abs", "rope", "alibi"], "fusion": ["concat", "gate"],
            "patch_cfg": PATCH_CFGS, "scales": SCALE_KEYS, "d_model": [64, 128], "e_layers": [2, 3],
            "d_ff_factor": [2.0, 4.0], "dropout": [0.0, 0.1], "lr": "log-uniform [5e-4, 5e-3]",
            "weight_decay": "log-uniform [1e-4, 1e-1]",
            "fixed": {"n_heads": 4, "alibi_scale": 10.0, "rope_base": 10000.0, "batch_size": 128,
                      "mode": "teacher_history", "n_features": 10, "seq_len": 32, "label_len": 16, "pred_len": 1},
            "note": "inv family ignores pos_enc/fusion/patch_cfg (variates are unordered; no time PE); "
                    "every categorical value space is static (Optuna multivariate TPE requirement)"}


def run_config(c: Dict[str, Any], nf: int, mode: str, run_root: str, run_id: str, epochs: int,
               patience: int, seed: int, device: str) -> Dict[str, Any]:
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--arch_config", json.dumps(c["arch_config"]), "--mode", mode,
           "--n_features", str(nf), "--lr", str(c["lr"]), "--weight_decay", str(c["weight_decay"]),
           "--epochs", str(epochs), "--patience", str(patience), "--seed", str(seed),
           "--val_only", "--no_record", "--device", device, "--batch_size", "128",
           "--run_id", run_id, "--runs_root", run_root]
    env = dict(os.environ, PYTHONPATH=str(REPO_DIR))
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": run_id, "config": c, "mode": mode, "n_features": nf, "seed": seed,
                           "epochs_cap": epochs, "patience": patience, "returncode": p.returncode,
                           "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        f = m["final"]
        hist = m["history"]
        out.update({"status": "completed", "best_val_kl": f["best_val_kl"], "best_epoch": f["best_epoch"],
                    "epochs_run": f["epochs_run"], "cap_binding": f["cap_binding"],
                    "val_spearman": f["val"].get("SpearmanR"),
                    "val_reload_delta": f.get("val_reload_check_abs_delta"),
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_memory": m["hardware"]["peak_memory"],
                    "duration_seconds": m["duration_seconds"],
                    "params_total": m["model"]["params_total"],
                    "params_trainable": m["model"]["params_trainable"],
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


def _short_cfg(c: Dict[str, Any]) -> str:
    a = c["arch_config"]
    if a["fine_mode"] == "patch":
        return (f"patch {a['pos_enc']}/{a['fusion']} pl{a['patch_len']}s{a['patch_stride']} scales={a['scales']} "
                f"d{a['d_model']} e{a['e_layers']} ff{a['d_ff']} dr{a['dropout']:g} lr={c['lr']:.2e} wd={c['weight_decay']:.1e}")
    return (f"inv scales={a['scales']} d{a['d_model']} e{a['e_layers']} ff{a['d_ff']} dr{a['dropout']:g} "
            f"lr={c['lr']:.2e} wd={c['weight_decay']:.1e}")


def render(run_root: str, trials: List[Dict[str, Any]]) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    write_json(os.path.join(run_root, "trials.json"), {"trials": trials})
    L = ["# Option 6 HPO trials (multi-scale windowed transformer; val chr6 only — test chr9 never built)", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt6.py`.", "",
         "| rank | run_id | val chr6 KL | best ep | epochs | cap | params | ep s | config |",
         "|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(sorted(ok, key=lambda x: x["best_val_kl"]), 1):
        L.append(f"| {i} | {t['run_id']} | {t['best_val_kl']:.5f} | {t['best_epoch']} | {t['epochs_run']} | "
                 f"{t['cap_binding']} | {t['params_total']} | {t['epoch_sec_median']:.2f} | `{_short_cfg(t['config'])}` |")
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


def worker(args) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(OPT6_HPO_DIR, args.study)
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
        except Exception as e:  # noqa: BLE001
            print(f"[worker0] study create race: {e!r}")
    study = optuna.create_study(study_name=args.study, storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1000 + args.worker, multivariate=True,
                                                                   n_startup_trials=10))

    def objective(trial):
        c = suggest_config(trial)
        rid = f"t{trial.number:02d}_{_tag(c['arch_config'])}"
        res = run_config(c, args.nf, args.mode, run_root, rid, args.epochs, args.patience, args.seed, args.device)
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
    run_root = os.path.join(OPT6_HPO_DIR, args.study)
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
    render(run_root, trials)
    ok = sorted([t for t in trials if t.get("status") == "completed"], key=lambda x: x["best_val_kl"])
    out = {"study": args.study, "n_features": args.nf, "mode": args.mode, "n_trials": n_opt, "states": states,
           "n_completed_trial_runs": len(ok), "top5": ok[:5], "best": (ok[0] if ok else None)}
    write_json(os.path.join(run_root, "trials_summary.json"), out)
    write_json(os.path.join(run_root, "best_config.json"),
               {"study": args.study, "n_features": args.nf, "mode": args.mode, "epochs_cap": args.epochs,
                "patience": args.patience, "seed": args.seed, "best": ok[0] if ok else None,
                "top5": [{"run_id": t["run_id"], "best_val_kl": t["best_val_kl"], "config": t["config"]} for t in ok[:5]]})
    print("[summary]", json.dumps({"study": args.study, "n_trials": n_opt, "states": states,
                                   "best_val_kl": (ok[0]["best_val_kl"] if ok else None),
                                   "best_config": (ok[0]["config"] if ok else None)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=10)
    ap.add_argument("--mode", type=str, default="teacher_history", choices=["plain", "teacher_history"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--trials_per_worker", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--patience", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--extra_enqueue", type=str, default=None)
    ap.add_argument("--summary_only", action="store_true")
    a = ap.parse_args(argv)
    if a.worker is not None:
        return worker(a)
    run_root = os.path.join(OPT6_HPO_DIR, a.study)
    os.makedirs(run_root, exist_ok=True)
    if a.summary_only:
        return summary(a)
    setup = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "study": a.study, "n_features": a.nf,
             "mode": a.mode, "epochs_cap": a.epochs, "patience": a.patience, "seed": a.seed,
             "device": a.device, "workers": a.workers, "trials_per_worker": a.trials_per_worker,
             "search_space": space_doc(), "optimizer": "AdamW, constant lr, grad_clip 1.0",
             "data": {"train_chroms": "1..22 except 6,9", "val_chroms": [6], "test_chroms": [],
                      "note": "val chr6 only (3,310 windows, identical to multiarch_hic); test chr9 never built"},
             "objective": "best val chr6 KL within the trial epoch cap",
             "pruning": "none during a trial; early stopping patience on val chr6 inside each trial",
             "command": " ".join([sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:]))}
    write_json(os.path.join(run_root, "hpo_setup.json"), setup)
    t0 = time.time()
    procs = []
    for w in range(a.workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--study", a.study, "--nf", str(a.nf), "--mode", a.mode,
               "--worker", str(w), "--trials_per_worker", str(a.trials_per_worker), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--seed", str(a.seed), "--device", a.device]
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
