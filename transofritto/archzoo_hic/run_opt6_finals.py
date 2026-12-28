#!/usr/bin/env python
"""Final-run launcher for Option 6 (multi-scale windowed transformer).

Reads a JSON job list (``--jobs``); each job::

  {"run_id", "arch_config" (MSConfig dict), "mode" ("plain"|"teacher_history"),
   "n_features" (9|10), "seed", "epochs", "patience", "lr", "weight_decay",
   "device" ("mps"|"cpu"), "tags" (list), "notes", "objective"}

Every job is a ``train_ms_window.py`` FINAL run (honest protocol: test chr9 built +
evaluated once at the end with the best-val checkpoint; .ivmex record written; run dir
under ``runs/archzoo/<run_id>``).  Subprocess pool with ``--concurrency``.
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

TRAINER = "repo/transofritto/archzoo_hic/train_ms_window.py"


def job_cmd(j: Dict[str, Any]) -> List[str]:
    cmd = [sys.executable, TRAINER, "--arch_config", json.dumps(j["arch_config"]),
           "--mode", j.get("mode", "teacher_history"),
           "--n_features", str(j["n_features"]), "--seed", str(j["seed"]),
           "--epochs", str(j["epochs"]), "--patience", str(j["patience"]),
           "--lr", str(j["lr"]), "--weight_decay", str(j["weight_decay"]),
           "--batch_size", str(j.get("batch_size", 128)),
           "--device", j.get("device", "mps"),
           "--run_id", j["run_id"], "--runs_root", str(ARCHZOO_RUNS_DIR),
           "--objective", j.get("objective", "Option 6 multi-scale windowed transformer final"),
           "--notes", j.get("notes", "")]
    cmd += ["--tags"] + list(j.get("tags", []))
    return cmd


def run_job(j: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = os.path.join(str(ARCHZOO_RUNS_DIR), j["run_id"])
    os.makedirs(run_dir, exist_ok=True)
    cmd = job_cmd(j)
    t0 = time.time()
    with open(os.path.join(run_dir, "driver.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                           stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": j["run_id"], "seed": j["seed"], "n_features": j["n_features"],
                           "mode": j.get("mode"), "returncode": p.returncode, "wall_sec": time.time() - t0,
                           "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        f = m["final"]
        out.update({"status": "completed", "val_kl": f["best_val_kl"], "best_epoch": f["best_epoch"],
                    "test_kl": (f.get("test") or {}).get("KL"),
                    "val_spearman": f["val"].get("SpearmanR"),
                    "test_spearman": (f.get("test") or {}).get("SpearmanR"),
                    "epochs_run": f["epochs_run"], "cap_binding": f["cap_binding"],
                    "reload_delta": f.get("val_reload_check_abs_delta"),
                    "duration_seconds": m["duration_seconds"],
                    "params_total": m["model"]["params_total"],
                    "params_trainable": m["model"]["params_trainable"],
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_memory": m["hardware"]["peak_memory"]})
    else:
        tail = ""
        try:
            tail = open(os.path.join(run_dir, "driver.out")).read()[-600:]
        except Exception:
            pass
        out.update({"status": "failed", "error_tail": tail})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=str, required=True)
    ap.add_argument("--concurrency", type=int, default=2)
    a = ap.parse_args(argv)
    jobs = json.load(open(a.jobs))
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[{len(results)}/{len(jobs)}] {r['run_id']}: {r.get('status')} val={r.get('val_kl')} "
                  f"test={r.get('test_kl')} ep={r.get('best_epoch')}/{r.get('epochs_run')} "
                  f"wall={r.get('wall_sec', 0):.0f}s elapsed={time.time()-t0:.0f}s", flush=True)
    results.sort(key=lambda r: r["run_id"])
    outp = os.path.join(os.path.dirname(os.path.abspath(a.jobs)),
                        "finals_results_" + os.path.basename(a.jobs).replace(".json", "") + ".json")
    with open(outp, "w") as f:
        json.dump({"jobs_file": a.jobs, "concurrency": a.concurrency, "results": results,
                   "elapsed_sec": time.time() - t0}, f, indent=2)
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
