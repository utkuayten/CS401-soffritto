#!/usr/bin/env python
"""Option 9 benchmark — GATxSoffritto (MPS) throughput / memory vs process concurrency.

Runs the default honest GATxSoffritto config (and one large config: 64 hidden x 4 heads x 2
layers, BiLSTM 64x2, hops 1-2-4-8) for a few epochs at concurrency 1/4/6/8, ``--val_only``
(test chr9 never built), and reports per-epoch median seconds, aggregate epochs/s (and the
equivalent wall time of a 400-epoch run per worker), process RSS (sum of per-run peak RSS) and
the MPS driver allocation, plus system swap usage.

Writes ``transofritto/runs/archzoo/_bench/BENCH_OPT9.md`` (+ json).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAINER = os.path.join(HERE, "train_gat_hic.py")
BENCH_DIR = os.path.join(PROJECT, "runs", "archzoo", "_bench")

CONFIGS = {
    "default_gh8_h2_L1_hop124_lh64ll2": dict(nf=9, args=["--gat_hidden", "8", "--gat_heads", "2", "--gat_layers", "1",
                                                          "--hop_list", "1", "2", "4", "--lstm_hidden", "64", "--lstm_layers", "2"]),
    "large_gh64_h4_L2_hop1248_lh64ll2": dict(nf=10, args=["--gat_hidden", "64", "--gat_heads", "4", "--gat_layers", "2",
                                                           "--hop_list", "1", "2", "4", "8", "--lstm_hidden", "64", "--lstm_layers", "2",
                                                           "--hic_edge_mode", "similarity"]),
}


def swap_used_mb() -> float:
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        m = re.search(r"used = ([0-9.]+)M", out)
        return float(m.group(1)) if m else float("nan")
    except Exception:
        return float("nan")


def run_one(name: str, cfg: dict, epochs: int, tag: str) -> dict:
    out_dir = os.path.join(BENCH_DIR, "opt9_tmp", f"{tag}_{name}")
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--cell", "H1", "--n_features", str(cfg["nf"]), "--seed", "42",
           "--device", "mps", "--epochs", str(epochs), "--patience", str(epochs + 5), "--val_only", "--no_record",
           "--run_id", f"bench_opt9_{tag}_{name}", "--out_dir", out_dir] + cfg["args"]
    env = dict(os.environ, PYTHONPATH=REPO)
    t0 = time.time()
    with open(os.path.join(out_dir, "bench.out"), "w") as f:
        p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    res = {"name": name, "tag": tag, "epochs": epochs, "returncode": p.returncode, "wall_sec": round(wall, 2)}
    mp = os.path.join(out_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        h = m["history"]
        eps = sorted(x["epoch_sec"] for x in h)
        rss = [x.get("mem_rss_mb") or 0 for x in h]
        pk = m.get("hardware", {}).get("peak_memory", "")
        mm = re.search(r"peak RSS ([0-9.]+) MB", pk)
        dm = re.search(r"mps driver allocated at end ([0-9.]+) MB", pk)
        res.update({"status": "ok", "epoch_sec_median": eps[len(eps) // 2], "epoch_sec_min": eps[0],
                    "epoch_sec_max": eps[-1], "peak_rss_mb": float(mm.group(1)) if mm else max(rss),
                    "mps_driver_end_mb": float(dm.group(1)) if dm else None,
                    "params_total": m["model"].get("params_total"),
                    "startup_overhead_sec": round(wall - sum(x["epoch_sec"] for x in h), 2)})
    else:
        res.update({"status": "failed", "tail": open(os.path.join(out_dir, "bench.out")).read()[-500:]})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 6, 8])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()))
    a = ap.parse_args()
    os.makedirs(BENCH_DIR, exist_ok=True)
    rows = []
    for cname in a.configs:
        cfg = CONFIGS[cname]
        for k in a.concurrency:
            sw0 = swap_used_mb()
            t0 = time.time()
            with cf.ThreadPoolExecutor(max_workers=k) as ex:
                res = list(ex.map(lambda i: run_one(cname, cfg, a.epochs, f"c{k}_w{i}"), list(range(k))))
            sw1 = swap_used_mb()
            ok = [r for r in res if r.get("status") == "ok"]
            if not ok:
                print("FAILED", cname, k, res[0].get("tail")); continue
            ep_med = sorted(r["epoch_sec_median"] for r in ok)
            row = {"config": cname, "concurrency": k, "n_ok": len(ok),
                   "epoch_sec_median_worker": ep_med[len(ep_med) // 2],
                   "epoch_sec_median_all": sorted(r["epoch_sec_median"] for r in ok),
                   "agg_epochs_per_sec": k / max(1e-9, ep_med[len(ep_med) // 2]),
                   "approx_wall_400ep_per_worker_sec": 400 * ep_med[len(ep_med) // 2],
                   "sum_peak_rss_mb": sum(r["peak_rss_mb"] for r in ok),
                   "mps_driver_end_mb_max": max((r["mps_driver_end_mb"] or 0) for r in ok),
                   "params_total": ok[0].get("params_total"),
                   "all_group_wall_sec": round(time.time() - t0, 1),
                   "swap_used_before_mb": sw0, "swap_used_after_mb": sw1,
                   "raw": [{kk: r[kk] for kk in ("name", "epoch_sec_median", "peak_rss_mb", "mps_driver_end_mb", "wall_sec")} for r in ok]}
            rows.append(row)
            print(f"[{cname}] conc={k}: ep_med={row['epoch_sec_median_worker']:.2f}s agg={row['agg_epochs_per_sec']:.3f} ep/s "
                  f"sumRSS={row['sum_peak_rss_mb']:.0f}MB mps={row['mps_driver_end_mb_max']:.0f}MB swap {sw0:.0f}->{sw1:.0f}MB", flush=True)
    json.dump({"rows": rows, "epochs_per_run": a.epochs}, open(os.path.join(BENCH_DIR, "bench_opt9.json"), "w"), indent=2)
    L = ["# Option 9 benchmark — GATxSoffritto on Apple M3 16 GB (MPS)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `repo/GAT/hic_gat/bench_opt9.py` "
         f"({a.epochs} epochs per run, `--val_only`, seed 42, honest protocol).", "",
         "| config | params | procs | epochs/s (agg) | epoch s per worker (median of procs) | 400-ep run wall per worker | sum peak RSS MB | MPS driver MB | swap used after MB |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['config']} | {r['params_total']} | {r['concurrency']} | {r['agg_epochs_per_sec']:.3f} | "
                 f"{r['epoch_sec_median_worker']:.2f} | {r['approx_wall_400ep_per_worker_sec']:.0f} s | {r['sum_peak_rss_mb']:.0f} | "
                 f"{r['mps_driver_end_mb_max']:.0f} | {r['swap_used_after_mb']:.0f} |")
    L += ["", "Notes:",
          "- epoch = one full-chromosome pass over all 20 train chromosomes (one AdamW step/epoch) + val chr6 pass;",
          "- `sum peak RSS` = sum of per-process peak RSS (an upper bound of the resident memory of a concurrent group);",
          "- the per-worker epoch seconds include the val pass and gradient accumulation over all train chroms;",
          "- MPS is a single device shared by all processes -> per-process epochs slow down with concurrency while aggregate throughput rises."]
    open(os.path.join(BENCH_DIR, "BENCH_OPT9.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(BENCH_DIR, "BENCH_OPT9.md"))


if __name__ == "__main__":
    main()
