#!/usr/bin/env python
"""Run a list of ``train.py`` jobs (jobs JSON) with a fixed number of worker processes.

jobs JSON: ``[{"run_id": "...", "argv": ["--model", "stack", ...]}, ...]`` (argv = train.py CLI
arguments, without the program name).  Each job's stdout/stderr goes to ``<log_dir>/<run_id>.log``;
a job whose run dir already has ``metrics.json`` is skipped with ``--skip-existing``.
Writes ``<log_dir>/jobs_status.json`` with per-job return code and duration.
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
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

from .paths import PROJECT_DIR, REPO_DIR


def _run_one(job: Dict[str, Any], log_dir: str, py: str) -> Dict[str, Any]:
    run_id = job["run_id"]
    log_path = os.path.join(log_dir, f"{run_id}.log")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.time()
    with open(log_path, "w") as f:
        f.write("[driver] " + " ".join([py, "-u", "-m", "transofritto.final_pipeline.train"] + job["argv"]) + "\n")
        f.flush()
        rc = subprocess.call([py, "-u", "-m", "transofritto.final_pipeline.train"] + job["argv"],
                             cwd=str(PROJECT_DIR), env=env, stdout=f, stderr=subprocess.STDOUT)
    return {"run_id": run_id, "returncode": rc, "seconds": round(time.time() - t0, 1), "log": log_path}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=str, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--log_dir", type=str, default=None)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--runs_root", type=str, default=None, help="override --runs_root of every job")
    a = p.parse_args(argv)
    with open(a.jobs) as f:
        jobs: List[Dict[str, Any]] = json.load(f)
    if a.runs_root:
        for j in jobs:
            argv = list(j["argv"])
            if "--runs_root" in argv:
                argv[argv.index("--runs_root") + 1] = a.runs_root
            else:
                argv += ["--runs_root", a.runs_root]
            j["argv"] = argv
    log_dir = a.log_dir or (os.path.dirname(os.path.abspath(a.jobs)) + "/_driver_logs")
    os.makedirs(log_dir, exist_ok=True)
    py = sys.executable
    todo = []
    status: List[Dict[str, Any]] = []
    for j in jobs:
        argv = j["argv"]
        rr = argv[argv.index("--runs_root") + 1] if "--runs_root" in argv else None
        rid = argv[argv.index("--run_id") + 1] if "--run_id" in argv else None
        if a.skip_existing and rr and rid and os.path.isfile(os.path.join(rr, rid, "metrics.json")):
            status.append({"run_id": rid, "returncode": 0, "skipped": True, "seconds": 0.0})
            continue
        j["run_id"] = rid or j.get("run_id") or f"job{len(todo)}"
        todo.append(j)
    print(f"[run_jobs] {len(todo)} to run, {len(status)} skipped, workers={a.workers}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {ex.submit(_run_one, j, log_dir, py): j for j in todo}
        for fut in cf.as_completed(futs):
            r = fut.result()
            status.append(r)
            print(f"[run_jobs] {r['run_id']}: rc={r['returncode']} {r['seconds']}s", flush=True)
    with open(os.path.join(log_dir, "jobs_status.json"), "w") as f:
        json.dump(status, f, indent=2)
    bad = [s for s in status if s["returncode"] != 0]
    print(f"[run_jobs] done: {len(status)} jobs, {len(bad)} failed", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
