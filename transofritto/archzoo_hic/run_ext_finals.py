#!/usr/bin/env python
"""Final-run launcher for the extended Soffritto trainer (Option 7 losses / Option 8A topology).

Reads a JSON job list (``--jobs``), each job:
  {"run_id", "n_features", "seed", "variant", "eps", "lam", "sinkhorn_tau",
   "graph_mode", "K", "graph_kernel", "graph_tau", "gate", "graph_layers", "learn_gate",
   "ema_decay" (optional)}

Every job is a ``train_soffritto_ext.py`` FINAL run (honest protocol: no ``--val_only``; test
chr9 built + evaluated once at the end with the best-val checkpoint; .ivmex record written;
run dir under ``runs/archzoo/<run_id>``).  Runs a subprocess pool (``--concurrency``).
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

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, PROJECT_DIR, REPO_DIR

TRAINER = "repo/transofritto/archzoo_hic/train_soffritto_ext.py"


def job_cmd(j: Dict[str, Any], epochs: int, patience: int, device: str) -> List[str]:
    cmd = [sys.executable, TRAINER, "--n_features", str(j["n_features"]), "--seed", str(j["seed"]),
           "--epochs", str(epochs), "--patience", str(patience), "--device", device,
           "--run_id", j["run_id"], "--runs_root", str(ARCHZOO_RUNS_DIR),
           "--variant", j.get("variant", "none"), "--eps", str(j.get("eps", 0.0)), "--lam", str(j.get("lam", 0.0)),
           "--sinkhorn_tau", str(j.get("sinkhorn_tau", 0.1)),
           "--graph_mode", j.get("graph_mode", "none"), "--K", str(j.get("K", 8)),
           "--graph_kernel", j.get("graph_kernel", "gauss"), "--graph_tau", str(j.get("graph_tau", 0.5)),
           "--gate", str(j.get("gate", 0.5)), "--graph_layers", str(j.get("graph_layers", 1)),
           "--objective", j.get("objective", "Extended Soffritto final"),
           "--notes", j.get("notes", "")]
    if j.get("learn_gate"):
        cmd.append("--learn_gate")
    if j.get("ema_decay") is not None:
        cmd += ["--ema_decay", str(j["ema_decay"])]
    cmd += ["--tags"] + list(j.get("tags", []))      # --tags (nargs=*) must be the last option
    return cmd


def run_job(j: Dict[str, Any], epochs: int, patience: int, device: str) -> Dict[str, Any]:
    run_dir = os.path.join(str(ARCHZOO_RUNS_DIR), j["run_id"])
    os.makedirs(run_dir, exist_ok=True)
    cmd = job_cmd(j, epochs, patience, device)
    t0 = time.time()
    with open(os.path.join(run_dir, "driver.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                           stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": j["run_id"], "returncode": p.returncode, "wall_sec": time.time() - t0,
                           "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp)); arms = m["final"]["arms"]
        out.update({"status": "completed",
                    "val_kl": arms["raw"]["best_val_kl"], "best_epoch": arms["raw"]["best_epoch"],
                    "test_kl": (arms["raw"].get("test") or {}).get("KL"),
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "reload_delta": arms["raw"].get("val_reload_check_abs_delta"),
                    "duration_seconds": m["duration_seconds"]})
        for a, v in arms.items():
            if a != "raw":
                out[f"{a}_val_kl"] = v["best_val_kl"]
                out[f"{a}_test_kl"] = (v.get("test") or {}).get("KL")
                out[f"{a}_best_epoch"] = v["best_epoch"]
    else:
        out.update({"status": "failed", "error_tail": open(os.path.join(run_dir, "driver.out")).read()[-600:]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=str, required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--device", type=str, default="mps")
    a = ap.parse_args(argv)
    jobs = json.load(open(a.jobs))
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(run_job, j, a.epochs, a.patience, a.device): j for j in jobs}
        for fut in cf.as_completed(futs):
            r = fut.result(); results.append(r)
            print(f"[{len(results)}/{len(jobs)}] {r['run_id']}: {r.get('status')} val={r.get('val_kl')} "
                  f"test={r.get('test_kl')} ep={r.get('best_epoch')}/{r.get('epochs_run')} wall={r.get('wall_sec', 0):.0f}s "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    json.dump({"jobs_file": a.jobs, "epochs": a.epochs, "patience": a.patience, "results": results,
               "elapsed_sec": time.time() - t0},
              open(os.path.join(os.path.dirname(os.path.abspath(a.jobs)), "finals_results_"
                                + os.path.basename(a.jobs).replace(".json", "") + ".json"), "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
