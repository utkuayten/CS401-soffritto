#!/usr/bin/env python
"""Option 8B — Hi-C edge bias in GATxSoffritto: val-only HPO grid + 3-seed finals runner.

Wraps ``train_gat_hic.py`` (unmodified architecture/optimiser: GATv2Conv(9/10 -> 8, 2 heads,
dropout 0.10) -> ELU -> LayerNorm(res + proj) -> BiLSTM(16, 64, 2 layers, bidirectional) ->
Linear(128, 16) -> LogSoftmax; KL batchmean per full chromosome, one AdamW step/epoch over
all train chroms, lr 1e-3, wd 1e-6) and adds the Option 8B flag ``--hic_edge_mode similarity``:

    b_ij = s * (k_ij - 1) in [-s, 0],   k_ij = exp(-|eig_i - eig_j| / tau)            (laplace)
                                             or exp(-(eig_i - eig_j)^2 / (2 tau^2))    (gauss)
    k_ij *= valid_i * valid_j   (masked Hi-C bins — raw 0.0 — get bias -s)

added to the GATv2 attention logits of the existing band-hop edges (hops 1, 2, 4; the
self-loops re-added by PyG get bias 0).  The Hi-C eigenvector column (``HiC`` = hic_eig100
from ``data/gat_hic/H1_features_hic.npz`` col 9) is used as *structure only* for the edge
bias; node features stay 9f in the 9f condition (no scalar Hi-C channel).

Modes
-----
hpo     val-chr6-only grid over (kernel, tau, scale) at the existing honest budget
        (100 epochs, patience 20, seed 42, ``--val_only``: test chr9 is never loaded) plus a
        ``none`` reference trial (identical to the existing 9f seed-42 baseline).
finals  3 seeds x {9f, 10f} x {none, best edge config} at ``--epochs 200 --patience 30``
        (the 100-epoch cap is binding: existing GAT runs peak at epoch ~98-100), honest
        protocol, test chr9 evaluated once per run, .ivmex records written by train_gat_hic.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
REPO = HERE.parents[1]
TRAINER = str(HERE / "train_gat_hic.py")
GAT_RUNS = PROJECT / "runs" / "gat_hic"
HPO_DIR = GAT_RUNS / "_opt8b_hpo"

HPO_GRID = [
    {"kernel": "laplace", "tau": 0.5, "scale": 0.5},
    {"kernel": "laplace", "tau": 0.5, "scale": 1.0},
    {"kernel": "laplace", "tau": 0.5, "scale": 2.0},
    {"kernel": "laplace", "tau": 0.5, "scale": 4.0},
    {"kernel": "gauss", "tau": 0.5, "scale": 0.5},
    {"kernel": "gauss", "tau": 0.5, "scale": 1.0},
    {"kernel": "gauss", "tau": 0.5, "scale": 2.0},
    {"kernel": "gauss", "tau": 0.5, "scale": 4.0},
    {"kernel": "laplace", "tau": 1.0, "scale": 2.0},
    {"kernel": "gauss", "tau": 1.0, "scale": 2.0},
]


def tag_of(c: dict) -> str:
    if c.get("mode") == "none":
        return "none"
    k = "g" if c["kernel"] == "gauss" else "l"
    return f"edge_{k}{c['tau']:g}_s{c['scale']:g}"


def run_one(out_dir: Path, run_id: str, nf: int, cfg: dict, seed: int, epochs: int, patience: int,
            val_only: bool, record: bool, extra: list) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--cell", "H1", "--n_features", str(nf), "--seed", str(seed),
           "--device", "mps", "--epochs", str(epochs), "--patience", str(patience),
           "--out_dir", str(out_dir), "--run_id", run_id, "--tags", "opt8b"]
    if cfg.get("mode") != "none":
        cmd += ["--hic_edge_mode", "similarity", "--hic_edge_kernel", cfg["kernel"],
                "--hic_edge_temp", str(cfg["tau"]), "--hic_edge_scale", str(cfg["scale"]),
                "--hic_edge_features_file", str(PROJECT / "data" / "gat_hic" / "H1_features_hic.npz"),
                "--hic_edge_col", "9"]
    if val_only:
        cmd.append("--val_only")
    if not record:
        cmd.append("--no_record")
    cmd += extra
    t0 = time.time()
    with open(out_dir / "train.out", "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT), env=dict(os.environ, PYTHONPATH=str(REPO)),
                           stdout=f, stderr=subprocess.STDOUT)
    res = {"run_id": run_id, "out_dir": str(out_dir), "n_features": nf, "seed": seed, "config": cfg,
           "epochs_cap": epochs, "patience": patience, "val_only": val_only, "returncode": p.returncode,
           "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = out_dir / "metrics.json"
    if p.returncode == 0 and mp.exists():
        m = json.load(open(mp)); f = m["final"]; h = m["history"]
        res.update({"status": "completed", "best_val_kl": f["val"]["KL"], "best_epoch": f["best_epoch"],
                    "epochs_run": f["epochs_run"], "cap_binding": bool(f["epochs_run"] >= epochs),
                    "val_spearman": f["val"].get("SpearmanR"),
                    "test_kl": (f.get("test") or {}).get("KL"),
                    "test_spearman": (f.get("test") or {}).get("SpearmanR"),
                    "reload_delta": f.get("test_reload_check_abs_delta"),
                    "epoch_sec_median": sorted(x["epoch_sec"] for x in h)[len(h) // 2],
                    "duration_seconds": m["duration_seconds"], "gat_impl": m["model"].get("gat_impl"),
                    "peak_memory": m.get("hardware", {}).get("peak_memory"),
                    "val_trajectory": [round(x["val_kl"], 6) for x in h]})
    else:
        res.update({"status": "failed", "best_val_kl": None,
                    "error_tail": open(out_dir / "train.out").read()[-800:]})
    with open(out_dir / "trial_result.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def render(path_md: Path, path_json: Path, trials: list, title: str) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    json.dump({"trials": trials}, open(path_json, "w"), indent=2)
    L = [f"# {title}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `run_gat_edge.py`.", "",
         "| run_id | nf | edge config | seed | val KL | best ep | epochs | cap | ep s | wall s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(ok, key=lambda x: x["best_val_kl"]):
        c = t["config"]
        cs = "none" if c.get("mode") == "none" else f"{c['kernel']} tau={c['tau']} s={c['scale']}"
        L.append(f"| {t['run_id']} | {t['n_features']}f | {cs} | {t['seed']} | {t['best_val_kl']:.5f} | "
                 f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.2f} | {t['wall_sec']:.0f} |")
    fails = [t for t in trials if t.get("status") != "completed"]
    if fails:
        L += ["", "## Failed", ""] + [f"- {t['run_id']}: {t.get('error_tail', '')[-200:]}" for t in fails]
    path_md.write_text("\n".join(L) + "\n")


def cmd_hpo(a) -> int:
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = [{"mode": "none"}] + HPO_GRID
    trials = []

    def one(i_c):
        i, c = i_c
        rid = f"hpo8b_9f_{tag_of(c)}_seed{a.seed}"
        return run_one(HPO_DIR / rid, rid, a.nf, c, a.seed, a.epochs, a.patience, val_only=True, record=False,
                       extra=["--objective", f"Option 8B val-only HPO trial ({tag_of(c)})"])

    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for res in ex.map(one, list(enumerate(cfgs))):
            trials.append(res)
            render(HPO_DIR / "TRIALS.md", HPO_DIR / "trials.json", trials, "Option 8B GAT Hi-C edge-bias HPO (val chr6 only)")
            print(f"[{len(trials)}/{len(cfgs)}] {res['run_id']}: {res.get('status')} val={res.get('best_val_kl')} "
                  f"ep={res.get('best_epoch')} wall={res.get('wall_sec', 0):.0f}s", flush=True)
    ok = [t for t in trials if t.get("status") == "completed"]
    base = next((t for t in ok if t["config"].get("mode") == "none"), None)
    for t in ok:
        t["delta_vs_none"] = (t["best_val_kl"] - base["best_val_kl"]) if base else None
    ok_sorted = sorted(ok, key=lambda t: t["best_val_kl"])
    json.dump({"n_trials": len(trials), "n_complete": len(ok), "reference_none": base and base["best_val_kl"],
               "best": ok_sorted[0] if ok_sorted else None,
               "top3": [{"run_id": t["run_id"], "val_kl": t["best_val_kl"], "delta_vs_none": t.get("delta_vs_none"),
                         "config": t["config"]} for t in ok_sorted[:3]]},
              open(HPO_DIR / "trials_summary.json", "w"), indent=2)
    print("[hpo done]", json.dumps({"best": ok_sorted[0]["run_id"] if ok_sorted else None,
                                    "val": ok_sorted[0]["best_val_kl"] if ok_sorted else None}))
    return 0


def cmd_finals(a) -> int:
    best_cfg = json.load(open(HPO_DIR / "trials_summary.json"))["best"]["config"] if a.edge_config is None else json.loads(a.edge_config)
    jobs = []
    for nf in [int(x) for x in a.nf]:
        for seed in [int(s) for s in a.seeds]:
            # {"mode": "none"} = existing GATxSoffritto baseline rerun at the same (extended) budget
            # (9f: no Hi-C at all; 10f: Hi-C scalar node feature only)
            jobs.append((nf, {"mode": "none"}, seed))
            jobs.append((nf, dict(best_cfg), seed))
    trials = []

    def one(j):
        nf, c, seed = j
        rid = f"gat_hic_h1_{nf}f_opt8b_{tag_of(c)}_e{a.epochs}_s{seed}"
        return run_one(GAT_RUNS / rid, rid, nf, c, seed, a.epochs, a.patience, val_only=False, record=True,
                       extra=["--objective", f"Option 8B honest final: GATxSoffritto {nf}f Hi-C edge bias ({tag_of(c)}) seed {seed}; "
                              f"budget {a.epochs} epochs / patience {a.patience} (existing 100-epoch cap was binding); "
                              f"paired against the none rerun at the identical budget."])

    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for res in ex.map(one, jobs):
            trials.append(res)
            render(GAT_RUNS / "_opt8b_finals" / "TRIALS.md", GAT_RUNS / "_opt8b_finals" / "trials.json", trials,
                   f"Option 8B GAT Hi-C edge-bias finals (honest, {a.epochs} epochs / patience {a.patience})")
            print(f"[{len(trials)}/{len(jobs)}] {res['run_id']}: {res.get('status')} val={res.get('best_val_kl')} "
                  f"test={res.get('test_kl')} ep={res.get('best_epoch')}/{res.get('epochs_run')} wall={res.get('wall_sec', 0):.0f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hpo")
    h.add_argument("--nf", type=int, default=9)
    h.add_argument("--concurrency", type=int, default=4)
    h.add_argument("--epochs", type=int, default=100)
    h.add_argument("--patience", type=int, default=20)
    h.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("finals")
    f.add_argument("--concurrency", type=int, default=4)
    f.add_argument("--epochs", type=int, default=200)
    f.add_argument("--patience", type=int, default=30)
    f.add_argument("--seeds", nargs="+", default=[42, 43, 44])
    f.add_argument("--nf", nargs="+", default=[9, 10])
    f.add_argument("--edge_config", type=str, default=None, help="JSON config; default = HPO best")
    a = ap.parse_args()
    (GAT_RUNS / "_opt8b_finals").mkdir(parents=True, exist_ok=True)
    return cmd_hpo(a) if a.cmd == "hpo" else cmd_finals(a)


if __name__ == "__main__":
    sys.exit(main())
