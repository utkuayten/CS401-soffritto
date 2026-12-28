#!/usr/bin/env python
"""Option 9 — val-chr6-only Optuna HPO for GATxSoffritto (honest protocol, extended space).

Parallel TPE workers sharing one Optuna SQLite study (same pattern as
``transofritto/archzoo_hic/tune_opt8_graph.py``).  Every trial is a
``train_gat_hic.py --val_only --no_record`` subprocess: the **test chromosome chr9 is never
loaded or evaluated** (``--val_only``); the objective is the best val chr6 full-chromosome KL
reached during training (early stopping on val chr6).  Training seed is fixed (42) for all
trials; final configs are re-run on seeds 42/43/44.

Search space (all trials, static parameter space):
  gat_hidden   {8, 16, 32, 64}            GATv2 output width per head
  gat_heads    {2, 4, 8}                  attention heads (concat; GAT out = hidden*heads)
  gat_layers   {1, 2, 3}                  stacked GATv2 layers (Option 9 extension; 1 = original)
  hop_set      {"1-2-4", "1-2-4-8"}       undirected band-hop edges (+ self-loops)
  lstm_hidden  {16, 32, 64}               BiLSTM hidden per direction
  lstm_layers  {1, 2, 3}                  BiLSTM layers
  dropout      U(0, 0.3)                  GATv2 dropout + input dropout of the GAT block
  lr           10**U(log10 1e-4, log10 5e-3)
  weight_decay 10**U(-5, -1)              AdamW weight decay
  edge_mode    nf=9 : {none, l0.5_s2, g0.5_s2}   (Option 8B Hi-C attention edge bias; structure only)
               nf=10: {none, l0.5_s2}            (+ HiC scalar node feature)
Fixed: AdamW, grad clip 1.0, one step/epoch accumulated over all train chroms, loss
KLDiv(batchmean), full-chromosome graph (no cross-chrom edges), min_delta 1e-5.

Subcommands
  (default)  parent: spawn ``--workers`` worker processes, wait, write summary.
  --fixed_configs file.json   run an explicit list of configs with a process pool (confirm /
                              finals / bench; no Optuna), override run_root with --run_root.

Artifacts under ``--hpo_root/<study>/``: worker logs, per-trial dirs (train.log, metrics.json,
best_model.pt, trial_result.json), trials.json, TRIALS.md, trials_summary.json, best_config.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAINER = os.path.join(HERE, "train_gat_hic.py")
GAT_RUNS = os.path.join(PROJECT, "runs", "gat_hic")
DEFAULT_HPO_ROOT = os.path.join(GAT_RUNS, "_opt9_hpo")
FEATURES_HIC = os.path.join(PROJECT, "data", "gat_hic", "H1_features_hic.npz")

# default GATxSoffritto config (train_gat_hic.py defaults) — enqueued first as the reference
DEFAULT_CFG: Dict[str, Any] = {
    "gat_hidden": 8, "gat_heads": 2, "gat_layers": 1, "hop_set": "1-2-4",
    "lstm_hidden": 64, "lstm_layers": 2, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-6,
    "edge_mode": "none",
}
EDGE_MODES: Dict[str, Dict[str, Any]] = {
    "none": {"mode": "none"},
    "l0.5_s2": {"mode": "similarity", "kernel": "laplace", "tau": 0.5, "scale": 2.0},
    "g0.5_s2": {"mode": "similarity", "kernel": "gauss", "tau": 0.5, "scale": 2.0},
}


def hop_list_of(hop_set: str) -> List[int]:
    return [int(x) for x in str(hop_set).split("-")]


def cfg_tag(c: Dict[str, Any]) -> str:
    hop = str(c["hop_set"]).replace("-", "")
    return (f"gh{c['gat_hidden']}h{c['gat_heads']}L{c['gat_layers']}_hop{hop}"
            f"_lh{c['lstm_hidden']}ll{c['lstm_layers']}_dr{float(c['dropout']):.3g}"
            f"_lr{float(c['lr']):.1e}_wd{float(c['weight_decay']):.1e}_e{str(c['edge_mode']).replace('.', '')}")


def run_config(c: Dict[str, Any], nf: int, run_root: str, run_id: str, epochs: int, patience: int,
               seed: int, device: str, val_only: bool, record: bool, tags: List[str],
               objective: str = None, min_delta: float = 1e-5, extra: List[str] = None) -> Dict[str, Any]:
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--cell", "H1", "--n_features", str(nf),
           "--seed", str(seed), "--device", device, "--epochs", str(epochs), "--patience", str(patience),
           "--min_delta", str(min_delta),
           "--gat_hidden", str(c["gat_hidden"]), "--gat_heads", str(c["gat_heads"]),
           "--gat_layers", str(c.get("gat_layers", 1)),
           "--lstm_hidden", str(c["lstm_hidden"]), "--lstm_layers", str(c["lstm_layers"]),
           "--hop_list"] + [str(h) for h in hop_list_of(c["hop_set"])] + [
           "--dropout", str(c["dropout"]), "--lr", str(c["lr"]), "--weight_decay", str(c["weight_decay"]),
           "--run_id", run_id, "--out_dir", run_dir]
    em = EDGE_MODES[c.get("edge_mode", "none")]
    if em["mode"] != "none":
        cmd += ["--hic_edge_mode", "similarity", "--hic_edge_kernel", em["kernel"],
                "--hic_edge_temp", str(em["tau"]), "--hic_edge_scale", str(em["scale"]),
                "--hic_edge_features_file", FEATURES_HIC, "--hic_edge_col", "9"]
    if val_only:
        cmd.append("--val_only")
    if not record:
        cmd.append("--no_record")
    if tags:
        cmd += ["--tags"] + list(tags)
    if objective:
        cmd += ["--objective", objective]
    if extra:
        cmd += list(extra)
    env = dict(os.environ, PYTHONPATH=REPO)
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": run_id, "config": dict(c), "n_features": nf, "seed": seed,
                           "epochs_cap": epochs, "patience": patience, "min_delta": min_delta,
                           "val_only": val_only, "returncode": p.returncode,
                           "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        f = m["final"]
        h = m["history"]
        ep_secs = sorted(x["epoch_sec"] for x in h)
        hrs = sorted(x["epoch_sec"] for x in h)
        out.update({"status": "completed", "best_val_kl": float(f["val"]["KL"]),
                    "best_epoch": int(f["best_epoch"]), "epochs_run": int(f["epochs_run"]),
                    "cap_binding": bool(f["epochs_run"] >= epochs),
                    "best_epoch_at_cap": bool(int(f["best_epoch"]) >= epochs - max(2, epochs // 20)),
                    "val_spearman": f["val"].get("SpearmanR"), "val_mae": f["val"].get("MAE"),
                    "test_kl": (f.get("test") or {}).get("KL"),
                    "test_spearman": (f.get("test") or {}).get("SpearmanR"),
                    "reload_delta": f.get("test_reload_check_abs_delta"),
                    "epoch_sec_median": ep_secs[len(ep_secs) // 2],
                    "duration_seconds": m.get("duration_seconds"),
                    "params_total": m.get("model", {}).get("params_total"),
                    "peak_memory": m.get("hardware", {}).get("peak_memory"),
                    "val_trajectory": [round(x["val_kl"], 6) for x in h]})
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


def render(run_root: str, trials: List[Dict[str, Any]], title: str) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    with open(os.path.join(run_root, "trials.json"), "w") as f:
        json.dump({"trials": trials}, f, indent=2)
    L = [f"# {title}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_gat_honest.py`.", ""]
    if ok:
        L += ["| rank | run_id | nf | seed | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | config |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, t in enumerate(sorted(ok, key=lambda x: x["best_val_kl"]), 1):
            c = t["config"]
            L.append(f"| {i} | {t['run_id']} | {t['n_features']}f | {t['seed']} | {t['best_val_kl']:.5f} | "
                     f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.2f} | "
                     f"{t['wall_sec']:.0f} | {t.get('params_total')} | `{json.dumps(c, sort_keys=True)}` |")
    if any(t.get("status") != "completed" for t in trials):
        L += ["", "## Failed", ""] + [f"- {t['run_id']}: {str(t.get('error_tail', ''))[-300:]}"
                                      for t in trials if t.get("status") != "completed"]
    with open(os.path.join(run_root, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# Optuna workers
# ---------------------------------------------------------------------------
def suggest_cfg(trial, nf: int) -> Dict[str, Any]:
    c = {
        "gat_hidden": trial.suggest_categorical("gat_hidden", [8, 16, 32, 64]),
        "gat_heads": trial.suggest_categorical("gat_heads", [2, 4, 8]),
        "gat_layers": trial.suggest_categorical("gat_layers", [1, 2, 3]),
        "hop_set": trial.suggest_categorical("hop_set", ["1-2-4", "1-2-4-8"]),
        "lstm_hidden": trial.suggest_categorical("lstm_hidden", [16, 32, 64]),
        "lstm_layers": trial.suggest_categorical("lstm_layers", [1, 2, 3]),
        "dropout": round(trial.suggest_float("dropout", 0.0, 0.3), 3),
        "lr": float(f"{trial.suggest_float('lr', 1e-4, 5e-3, log=True):.3e}"),
        "weight_decay": float(f"{trial.suggest_float('weight_decay', 1e-5, 1e-1, log=True):.3e}"),
        "edge_mode": trial.suggest_categorical("edge_mode", (["none", "l0.5_s2", "g0.5_s2"] if nf == 9
                                                             else ["none", "l0.5_s2"])),
    }
    return c


def worker(a) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(a.hpo_root, a.study)
    os.makedirs(run_root, exist_ok=True)
    db = os.path.join(run_root, "study.db")
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{db}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    if a.worker == 0:
        try:
            st = optuna.create_study(study_name=a.study, storage=storage, direction="minimize",
                                     sampler=optuna.samplers.TPESampler(seed=1000, multivariate=True,
                                                                        n_startup_trials=8),
                                     load_if_exists=True)
            if len(st.trials) == 0:
                st.enqueue_trial(DEFAULT_CFG, skip_if_exists=True)
                if a.nf == 9:
                    st.enqueue_trial({**DEFAULT_CFG, "edge_mode": "l0.5_s2"}, skip_if_exists=True)
                for extra in (json.loads(a.extra_enqueue) if a.extra_enqueue else []):
                    st.enqueue_trial(extra, skip_if_exists=True)
        except Exception as e:  # noqa: BLE001  (race on creation)
            print(f"[worker0] study create race: {e!r}", flush=True)
    study = optuna.create_study(study_name=a.study, storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1000 + a.worker, multivariate=True,
                                                                   n_startup_trials=8))

    def objective(trial):
        c = suggest_cfg(trial, a.nf)
        rid = f"t{trial.number:03d}_{cfg_tag(c)}"
        res = run_config(c, a.nf, run_root, rid, a.epochs, a.patience, a.seed, a.device,
                         val_only=True, record=False, tags=["opt9_hpo"], objective="Option 9 val-only HPO trial",
                         min_delta=a.min_delta)
        trial.set_user_attr("run_id", rid)
        trial.set_user_attr("result", {k: res.get(k) for k in ("best_val_kl", "best_epoch", "epochs_run",
                                                               "wall_sec", "status", "params_total",
                                                               "epoch_sec_median")})
        if res.get("status") != "completed" or res.get("best_val_kl") is None:
            raise optuna.TrialPruned("failed")
        return float(res["best_val_kl"])

    study.optimize(objective, n_trials=a.trials_per_worker, gc_after_trial=True)
    return 0


def summary(a) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(a.hpo_root, a.study)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    study = optuna.load_study(study_name=a.study, storage=storage)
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
    render(run_root, trials, f"Option 9 GATxSoffritto honest HPO — study {a.study} (val chr6 only, "
                             f"{a.epochs} ep / patience {a.patience}, seed {a.seed})")
    order = sorted(done, key=lambda t: t.value)
    top = [{"number": t.number, "val_kl": float(t.value), "params": t.params,
            "run_id": t.user_attrs.get("run_id"), "result": t.user_attrs.get("result")} for t in order[:8]]
    out = {"study": a.study, "n_features": a.nf, "n_trials": len(study.trials), "n_complete": len(done),
           "n_pruned": len(pruned), "epochs_cap": a.epochs, "patience": a.patience, "seed": a.seed,
           "sum_trial_wall_sec": float(sum((t.user_attrs.get("result") or {}).get("wall_sec", 0) or 0
                                           for t in study.trials)),
           "best": top[0] if top else None, "top8": top}
    with open(os.path.join(run_root, "trials_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    if top:
        with open(os.path.join(run_root, "best_config.json"), "w") as f:
            json.dump({"study": a.study, "n_features": a.nf, "epochs_cap": a.epochs, "patience": a.patience,
                       "seed": a.seed, "best": top[0], "top8": top}, f, indent=2)
    print("[summary]", json.dumps({k: v for k, v in out.items() if k not in ("top8",)}))
    return 0


def fixed(a) -> int:
    """Explicit config list (no Optuna) with a process pool: confirm / finals / bench."""
    cfgs = json.load(open(a.fixed_configs))
    run_root = a.run_root or os.path.join(a.hpo_root, a.study)
    list_dir = a.list_dir or run_root          # where trials.json / TRIALS.md are written
    os.makedirs(run_root, exist_ok=True)
    os.makedirs(list_dir, exist_ok=True)
    trials: List[Dict[str, Any]] = []
    t0 = time.time()

    def one(i_c):
        i, job = i_c
        c = job.get("config", job)
        nf = int(job.get("n_features", a.nf))
        seed = int(job.get("seed", a.seed))
        rid = job.get("run_id") or f"f{i:02d}_{nf}f_{cfg_tag(c)}_s{seed}"
        return run_config(c, nf, run_root, rid, a.epochs, a.patience, seed, a.device,
                          val_only=bool(job.get("val_only", a.val_only)), record=bool(not a.no_record and not job.get("val_only", a.val_only)),
                          tags=job.get("tags", ["opt9"]), objective=job.get("objective") or a.objective,
                          min_delta=a.min_delta, extra=job.get("extra"))

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(one, list(enumerate(cfgs))):
            trials.append(res)
            render(list_dir, trials, f"Option 9 GATxSoffritto — {a.study} (fixed configs, {a.epochs} ep / patience {a.patience})")
            print(f"[{len(trials)}/{len(cfgs)}] {res['run_id']}: {res.get('status')} val={res.get('best_val_kl')} "
                  f"test={res.get('test_kl')} ep={res.get('best_epoch')}/{res.get('epochs_run')} "
                  f"wall={res.get('wall_sec', 0):.0f}s", flush=True)
    ok = sorted([t for t in trials if t.get("status") == "completed"], key=lambda x: x["best_val_kl"])
    with open(os.path.join(list_dir, "trials_summary.json"), "w") as f:
        json.dump({"study": a.study, "n_features": a.nf, "n_trials": len(trials), "n_complete": len(ok),
                   "elapsed_sec": time.time() - t0, "epochs_cap": a.epochs, "patience": a.patience,
                   "best": ({"run_id": ok[0]["run_id"], "val_kl": ok[0]["best_val_kl"], "config": ok[0]["config"]} if ok else None)},
                  f, indent=2)
    print("[fixed done]", json.dumps({"n_complete": len(ok), "best": ok[0]["run_id"] if ok else None}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--trials_per_worker", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min_delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--worker", type=int, default=None, help="internal: run one optuna worker")
    ap.add_argument("--extra_enqueue", type=str, default=None, help="JSON list of extra configs to enqueue first")
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--fixed_configs", type=str, default=None)
    ap.add_argument("--run_root", type=str, default=None)
    ap.add_argument("--list_dir", type=str, default=None, help="fixed mode: where trials.json/TRIALS.md are written")
    ap.add_argument("--val_only", action="store_true", default=False)
    ap.add_argument("--no_record", action="store_true", default=False)
    ap.add_argument("--objective", type=str, default=None)
    ap.add_argument("--hpo_root", type=str, default=DEFAULT_HPO_ROOT)
    a = ap.parse_args(argv)
    if a.fixed_configs:
        return fixed(a)
    if a.worker is not None:
        return worker(a)
    if a.summary_only:
        return summary(a)
    run_root = os.path.join(a.hpo_root, a.study)
    os.makedirs(run_root, exist_ok=True)
    t0 = time.time()
    procs = []
    for w in range(a.workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--study", a.study, "--nf", str(a.nf), "--worker", str(w),
               "--trials_per_worker", str(a.trials_per_worker), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--min_delta", str(a.min_delta),
               "--seed", str(a.seed), "--device", a.device, "--hpo_root", a.hpo_root]
        if a.extra_enqueue and w == 0:
            cmd += ["--extra_enqueue", a.extra_enqueue]
        p = subprocess.Popen(cmd, cwd=PROJECT, env=dict(os.environ, PYTHONPATH=REPO),
                             stdout=open(os.path.join(run_root, f"worker{w}.log"), "w"), stderr=subprocess.STDOUT)
        procs.append(p)
        if w == 0:
            time.sleep(5)
    rc = [p.wait() for p in procs]
    print(f"[parent] all workers done in {time.time() - t0:.0f}s rc={rc}", flush=True)
    return summary(a)


if __name__ == "__main__":
    sys.exit(main())
