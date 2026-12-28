#!/usr/bin/env python
"""Generic job-list launcher for Option 10 confirm / HPO-trial / finals runs.

Jobs file (JSON): {"jobs": [{"run_id": str, "script": "repo/transofritto/archzoo_hic/xxx.py",
"args": [..], "runs_root": "/abs/dir (where <run_id>/metrics.json will appear)",
"val_only": bool, "tag": str, "meta": {...}}], "concurrency": 3}

Each job is a subprocess ``python <script> <args>`` (cwd = project root, PYTHONPATH = repo,
stdout+stderr -> <runs_root>/<run_id>/job.out — the trainers write their own train.log).  After
the job finishes the launcher reads <runs_root>/<run_id>/metrics.json and stores a summary row
in <jobs_dir>/trials.json + TRIALS.md (best val KL, test KL, best epoch, epochs, cap binding,
reload delta, epoch seconds, wall time).  Failed jobs keep their error tail.

Usage: python run_opt10_jobs.py --jobs runs/archzoo/_opt10_hpo/<name>/jobs.json [--concurrency 3]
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

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    run_id = job["run_id"]
    runs_root = job["runs_root"]
    run_dir = os.path.join(runs_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(PROJECT, job["script"])] + [str(x) for x in job["args"]]
    env = dict(os.environ, PYTHONPATH=REPO)
    t0 = time.time()
    with open(os.path.join(run_dir, "job.out"), "w") as f:
        p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    res: Dict[str, Any] = {"run_id": run_id, "script": job["script"], "args": job["args"],
                           "runs_root": runs_root, "val_only": bool(job.get("val_only", False)),
                           "tag": job.get("tag"), "meta": job.get("meta", {}), "returncode": p.returncode,
                           "wall_sec": round(wall, 1), "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        h = m.get("history") or []
        res.update({"status": "completed", "metrics": m})
        fin = m.get("final") or {}
        if "val" in fin and isinstance(fin.get("val"), dict):
            res["best_val_kl"] = float(fin["val"]["KL"])
            res["best_epoch"] = int(fin.get("best_epoch"))
            res["epochs_run"] = int(fin.get("epochs_run"))
            res["epochs_cap"] = int(fin.get("epochs_cap"))
            res["cap_binding"] = bool(fin.get("cap_binding"))
            res["best_epoch_near_cap"] = bool(int(fin.get("best_epoch", 0)) >= int(fin.get("epochs_cap", 0)) - max(2, int(fin.get("epochs_cap", 1)) // 10))
            res["test_kl"] = ((fin.get("test") or {}).get("KL"))
            res["val_spearman"] = fin["val"].get("SpearmanR")
            res["test_spearman"] = (fin.get("test") or {}).get("SpearmanR")
            res["reload_delta"] = fin.get("test_reload_check_abs_delta")
            res["epoch_sec_median"] = (m.get("hardware") or {}).get("epoch_sec_median")
            res["params_total"] = (m.get("model") or {}).get("params_total")
            res["peak_memory"] = (m.get("hardware") or {}).get("peak_memory")
            res["num_windows"] = m.get("num_windows")
        elif m.get("stage") == "pretrain":
            res["status"] = "completed_pretrain"
            res["first_train_mse"] = fin.get("first_train_mse")
            res["last_train_mse"] = fin.get("last_train_mse")
            res["epochs_run"] = fin.get("epochs_run")
            res["params_total"] = (m.get("model") or {}).get("params_total")
            res["epoch_sec_median"] = (m.get("hardware") or {}).get("epoch_sec_median")
    else:
        tail = ""
        try:
            tail = open(os.path.join(run_dir, "job.out")).read()[-700:]
        except Exception:
            pass
        res.update({"status": "failed", "error_tail": tail})
    mp2 = os.path.join(run_dir, "trial_result.json")
    slim = {k: v for k, v in res.items() if k != "metrics"}
    with open(mp2, "w") as f:
        json.dump(slim, f, indent=2)
    return res


def render(out_dir: str, rows: List[Dict[str, Any]], title: str) -> None:
    ok = [r for r in rows if str(r.get("status", "")).startswith("completed")]
    with open(os.path.join(out_dir, "trials.json"), "w") as f:
        json.dump({"trials": [{k: v for k, v in r.items() if k != "metrics"} for r in rows]}, f, indent=2)
    L = [f"# {title}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `run_opt10_jobs.py`.", ""]
    if ok:
        L += ["| rank | run_id | tag | nf | val chr6 KL | test chr9 KL | best ep | epochs run | cap | ep s | wall s | params |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        kk = lambda r: r.get("best_val_kl") if r.get("best_val_kl") is not None else -1.0
        for i, r in enumerate(sorted(ok, key=kk), 1):
            meta = r.get("meta") or {}
            v = r.get("best_val_kl")
            t = r.get("test_kl")
            ep = r.get("epoch_sec_median")
            vs = f"{v:.5f}" if v is not None else "n/a"
            ts = f"{t:.5f}" if t is not None else "-"
            es = f"{ep:.2f}" if ep else "-"
            L.append(f"| {i} | {r['run_id']} | {r.get('tag')} | {meta.get('n_features', '')} | {vs} | {ts} | "
                     f"{r.get('best_epoch', '-')} | {r.get('epochs_run', '-')} | {r.get('cap_binding', '-')} | "
                     f"{es} | {r.get('wall_sec', 0):.0f} | {r.get('params_total', '-')} |")
    fails = [r for r in rows if not str(r.get("status", "")).startswith("completed")]
    if fails:
        L += ["", "## Failed", ""] + [f"- {r['run_id']}: {str(r.get('error_tail', ''))[-300:]}" for r in fails]
    with open(os.path.join(out_dir, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=str, required=True)
    ap.add_argument("--concurrency", type=int, default=None)
    a = ap.parse_args(argv)
    spec = json.load(open(a.jobs))
    jobs = spec["jobs"]
    conc = int(a.concurrency or spec.get("concurrency", 3))
    out_dir = os.path.dirname(os.path.abspath(a.jobs))
    title = spec.get("title", os.path.basename(out_dir))
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    print(f"[jobs] {len(jobs)} jobs, concurrency {conc}, out {out_dir}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in cf.as_completed(futs):
            r = fut.result()
            rows.append(r)
            render(out_dir, rows, title)
            print(f"[{len(rows)}/{len(jobs)}] {r['run_id']}: {r.get('status')} val={r.get('best_val_kl')} "
                  f"test={r.get('test_kl')} ep={r.get('best_epoch')}/{r.get('epochs_run')} "
                  f"mse={r.get('last_train_mse')} wall={r.get('wall_sec', 0):.0f}s", flush=True)
    ok = [r for r in rows if str(r.get("status", "")).startswith("completed")]
    with open(os.path.join(out_dir, "trials_summary.json"), "w") as f:
        json.dump({"title": title, "n_jobs": len(jobs), "n_completed": len(ok), "elapsed_sec": time.time() - t0,
                   "rows": [{k: v for k, v in r.items() if k != "metrics"} for r in rows]}, f, indent=2)
    print(f"[jobs done] {len(ok)}/{len(jobs)} completed in {time.time() - t0:.0f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
