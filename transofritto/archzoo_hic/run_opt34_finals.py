#!/usr/bin/env python
"""Final-run launcher for the Option 3 (xLSTM) / Option 4 (TimeMixer) trainers.

Reads a JSON job list (``--jobs``), each job::

  {"run_id", "arch" ("xlstm"|"timemixer"), "arch_config" (dict), "lr", "weight_decay",
   "n_features" (9|10), "seed", "epochs", "patience", "batch_size" (timemixer, optional),
   "device" ("mps"|"cpu"), "cpu_threads" (cpu only), "tags" (list), "notes", "objective"}

Every job is a ``train_fullchrom_seq.py`` FINAL run (honest protocol: no ``--val_only``;
test chr9 built + evaluated once at the end with the best-val checkpoint; .ivmex record
written; run dir under ``runs/archzoo/<run_id>``).  Runs a subprocess pool
(``--concurrency``): use 4 concurrent CPU jobs (1 thread each) for xLSTM, 2-3 concurrent
MPS jobs for TimeMixer (see BENCH_OPT34.md).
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

TRAINER = "repo/transofritto/archzoo_hic/train_fullchrom_seq.py"


def job_cmd(j: Dict[str, Any]) -> List[str]:
    cmd = [sys.executable, TRAINER, "--arch", j["arch"], "--arch_config", json.dumps(j["arch_config"]),
           "--n_features", str(j["n_features"]), "--seed", str(j["seed"]),
           "--epochs", str(j["epochs"]), "--patience", str(j["patience"]),
           "--lr", str(j["lr"]), "--weight_decay", str(j["weight_decay"]),
           "--device", j.get("device", "mps"), "--cpu_threads", str(j.get("cpu_threads", 1)),
           "--run_id", j["run_id"], "--runs_root", str(ARCHZOO_RUNS_DIR),
           "--objective", j.get("objective", f"{j['arch']} final"),
           "--notes", j.get("notes", "")]
    if j.get("batch_size") is not None:
        cmd += ["--batch_size", str(j["batch_size"])]
    if j.get("ema_decay") is not None:
        cmd += ["--ema_decay", str(j["ema_decay"]), "--ema_warmup_epochs", str(j.get("ema_warmup_epochs", 1.0))]
    cmd += ["--tags"] + list(j.get("tags", []))          # --tags (nargs=*) must be last
    return cmd


def run_job(j: Dict[str, Any]) -> Dict[str, Any]:
    run_dir = os.path.join(str(ARCHZOO_RUNS_DIR), j["run_id"])
    os.makedirs(run_dir, exist_ok=True)
    cmd = job_cmd(j)
    t0 = time.time()
    with open(os.path.join(run_dir, "driver.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                           stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": j["run_id"], "arch": j["arch"], "n_features": j["n_features"],
                           "seed": j["seed"], "returncode": p.returncode, "wall_sec": time.time() - t0,
                           "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        prim = m["final"].get("primary_arm", "raw")
        arm = m["final"]["arms"][prim]
        out.update({"status": "completed", "val_kl": arm["best_val_kl"], "best_epoch": arm["best_epoch"],
                    "test_kl": (arm.get("test") or {}).get("KL"),
                    "val_spearman": arm["val"].get("SpearmanR"),
                    "test_spearman": (arm.get("test") or {}).get("SpearmanR"),
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "reload_delta": arm.get("val_reload_check_abs_delta"),
                    "duration_seconds": m["duration_seconds"],
                    "params_total": m["model"]["params_total"],
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_memory": m["hardware"]["peak_memory"], "primary_arm": prim})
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
    ap.add_argument("--concurrency", type=int, default=4)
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
