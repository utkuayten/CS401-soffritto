#!/usr/bin/env python
"""Batch-size (128/256/512) and 2-process concurrency benchmark for multiarch_hic (H1 MPS).

1. For each windowed architecture (Autoformer, iTransformer, PatchTST), plain 10f, runs one
   real full training epoch (warm-up + all batches) at the requested batch sizes and records
   s/epoch, ms/step, steps, peak MPS driver-allocated memory and peak RSS.  The batch 128
   numbers from ``bench_speed.py`` are the baseline.
2. Concurrency test: launches two identical 1-epoch workers (default: iTransformer plain 10f,
   batch 128) sequentially and then simultaneously, and compares total wall time + memory.
   Concurrency is only worth using if the concurrent wall time is clearly below the
   sequential one and memory stays comfortably < ~8 GB MPS driver / < ~10 GB RSS in total.

Writes ``<out_dir>/batch_bench.json`` + ``BATCH_BENCH.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transofritto.multiarch_hic.paths import BENCH_ROOT, default_data_csv


def _worker(a) -> int:
    import torch
    from transofritto.multiarch_hic.bench_speed import bench_windowed
    device = torch.device(a.device)
    r = bench_windowed(a.arch, a.n_features, a.mode, device, default_data_csv(a.cell),
                       batch_size=a.batch_size)
    print("RESULT_JSON " + json.dumps(r, default=str))
    return 0


def _sys_mem_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 1024 ** 3, 2), "available_gb": round(vm.available / 1024 ** 3, 2),
                "used_gb": round(vm.used / 1024 ** 3, 2)}
    except Exception:
        return {}


def _spawn_worker(a, arch, batch, nf=10, mode="plain") -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--arch", arch,
           "--batch_size", str(batch), "--n_features", str(nf), "--mode", mode,
           "--cell", a.cell, "--device", a.device]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def _collect(p: subprocess.Popen, wall: float) -> Dict[str, Any]:
    out, err = p.communicate()
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT_JSON ")]
    if not lines:
        return {"ok": False, "rc": p.returncode, "wall_s": round(wall, 2), "stderr": err[-800:]}
    r = json.loads(lines[-1][len("RESULT_JSON "):])
    r["wall_s"] = round(wall, 2)
    r["ok"] = True
    return r


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--arch", type=str, default="itransformer")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--n_features", type=int, default=10)
    p.add_argument("--mode", type=str, default="plain")
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--batch_sizes", nargs="+", type=int, default=[256, 512])
    p.add_argument("--archs", nargs="+", default=["autoformer", "itransformer", "patchtst"])
    p.add_argument("--modes", nargs="+", default=["plain"])
    p.add_argument("--include_teacher", nargs="+", default=[],
                   help="archs for which the teacher_history variant is also timed at each batch size")
    p.add_argument("--skip_batch", action="store_true")
    p.add_argument("--skip_concurrency", action="store_true")
    p.add_argument("--concurrency_arch", type=str, default="itransformer")
    p.add_argument("--concurrency_batch", type=int, default=128)
    p.add_argument("--concurrency_reps", type=int, default=2)
    p.add_argument("--out_dir", type=str, default=str(BENCH_ROOT))
    a = p.parse_args(argv)
    if a.worker:
        return _worker(a)

    os.makedirs(a.out_dir, exist_ok=True)
    t_all = time.time()
    results: List[Dict[str, Any]] = []
    if not a.skip_batch:
        for arch in a.archs:
            modes = list(a.modes) + (["teacher_history"] if arch in a.include_teacher else [])
            for bs in a.batch_sizes:
                for mode in modes:
                    t0 = time.time()
                    res = _collect(_spawn_worker(a, arch, bs, a.n_features, mode), 0.0)
                    res["wall_s"] = round(time.time() - t0, 2)
                    res["system_memory_after"] = _sys_mem_gb()
                    results.append(res)
                    print(f"[batch] {arch:12s} bs={bs:4d} {mode:15s} ok={res.get('ok')} "
                          f"epoch={res.get('epoch_sec')}s ({res.get('ms_per_step_steady_median')} ms/step) "
                          f"mps_peak={res.get('mps_driver_peak_mb')}MB rss={res.get('peak_rss_mb')}MB", flush=True)

    conc: Dict[str, Any] = {}
    if not a.skip_concurrency:
        arch, bs = a.concurrency_arch, a.concurrency_batch
        seq_runs = []
        t_seq0 = time.time()
        for i in range(a.concurrency_reps):
            t0 = time.time()
            r = _collect(_spawn_worker(a, arch, bs), 0.0)
            r["wall_s"] = round(time.time() - t0, 2); r["rep"] = i
            seq_runs.append(r)
        seq_wall = round(time.time() - t_seq0, 2)
        mem_before = _sys_mem_gb()
        t0 = time.time()
        procs = [_spawn_worker(a, arch, bs) for _ in range(a.concurrency_reps)]
        # poll system memory while running
        peak_used = mem_before.get("used_gb", 0.0)
        while any(pr.poll() is None for pr in procs):
            m = _sys_mem_gb()
            peak_used = max(peak_used, m.get("used_gb", 0.0))
            time.sleep(1.0)
        conc_wall = round(time.time() - t0, 2)
        conc_runs = [_collect(pr, 0.0) for pr in procs]
        for r in conc_runs:
            r["wall_s"] = round(r.get("wall_s", 0.0) + 0.0, 2)
        conc = {
            "arch": arch, "batch_size": bs, "reps": a.concurrency_reps,
            "sequential_wall_s": seq_wall,
            "sequential_runs": seq_runs,
            "concurrent_wall_s": conc_wall,
            "concurrent_runs": conc_runs,
            "speedup_seq_over_conc": round(seq_wall / conc_wall, 3) if conc_wall > 0 else None,
            "system_memory_before": mem_before,
            "system_memory_used_peak_gb": round(peak_used, 2),
            "sum_mps_peak_mb": round(sum(float(r.get("mps_driver_peak_mb") or 0) for r in conc_runs), 1),
            "sum_rss_mb": round(sum(float(r.get("peak_rss_mb") or 0) for r in conc_runs), 1),
        }
        print(f"[concurrency] {arch} bs={bs} seq_wall={seq_wall}s conc_wall={conc_wall}s "
              f"speedup={conc['speedup_seq_over_conc']}x sum_mps_peak={conc['sum_mps_peak_mb']}MB "
              f"sum_rss={conc['sum_rss_mb']}MB sys_used_peak={conc['system_memory_used_peak_gb']}GB", flush=True)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": a.device,
           "cell": a.cell, "batch_results": results, "concurrency": conc,
           "total_bench_sec": round(time.time() - t_all, 1)}
    with open(os.path.join(a.out_dir, "batch_bench.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    write_md(os.path.join(a.out_dir, "BATCH_BENCH.md"), out)
    print(f"[batch] wrote {os.path.join(a.out_dir, 'batch_bench.json')} ({out['total_bench_sec']}s)")
    return 0


def write_md(path: str, d: Dict[str, Any]) -> None:
    L = ["# multiarch_hic — batch-size & concurrency benchmark (H1, M3 MPS, 16 GB)", "",
         f"Generated {d['generated_at']} | device {d['device']}", "",
         "## Batch size (plain 10f, full real epoch; batch 128 = baseline from SPEED_BENCHMARK.md: "
         "Autoformer 21.3 s, iTransformer 15.6 s, PatchTST 60.7 s)", "",
         "| arch | mode | batch | steps/epoch | epoch s | ms/step | ms/sample | MPS driver peak MB | peak RSS MB | ok |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    base = {("autoformer", "plain"): 21.29, ("itransformer", "plain"): 15.57, ("patchtst", "plain"): 60.66}
    for r in d["batch_results"]:
        ep = r.get("epoch_sec")
        nsamp = 46584
        L.append(f"| {r.get('arch')} | {r.get('mode')} | {r.get('batch_size')} | {r.get('steps_per_epoch')} | "
                 f"{ep} | {r.get('ms_per_step_steady_median')} | "
                 f"{(1000.0 * ep * r.get('steps_per_epoch', 1) / nsamp if ep else None)} | "
                 f"{r.get('mps_driver_peak_mb')} | {r.get('peak_rss_mb')} | {r.get('ok')} |")
    c = d.get("concurrency") or {}
    if c:
        L += ["", f"## Concurrency (2 workers, {c['arch']} plain 10f, batch {c['batch_size']}, full 1-epoch workers)", "",
              f"- sequential total wall (2 workers one after another): **{c['sequential_wall_s']} s**",
              f"- concurrent total wall (2 workers at the same time): **{c['concurrent_wall_s']} s**",
              f"- speedup sequential/concurrent: **{c['speedup_seq_over_conc']}×**",
              f"- sum of per-process MPS driver peak: {c['sum_mps_peak_mb']} MB; sum peak RSS: {c['sum_rss_mb']} MB; "
              f"system used peak: {c['system_memory_used_peak_gb']} GB (of {c['system_memory_before'].get('total_gb')} GB)", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
