#!/usr/bin/env python
"""Option 7 — val-chr6-only HPO (calibrated grid) over Soffritto loss variants.

Every trial is a ``train_soffritto_ext.py --val_only`` subprocess (test chr9 is never built)
with the unmodified Soffritto backbone (hidden 64 / layers 4, chunk 32, carry, lr 1e-3,
wd 0.01, AdamW), seed 42, short budget: ``--epochs 60 --patience 12 --min_delta 1e-5``.
Selection metric = best val chr6 full-chromosome KL (plain KL vs targets — the reported
metric, never the auxiliary term).  Trials run concurrently (``--concurrency``, default 6;
benchmark: 6 concurrent processes ~ 6x aggregate throughput at ~0.7 GB RSS each on M3 MPS).

Grid values are calibrated on the *baseline* val-chr6 distribution (ema arm of
``az_soffritto_ema_9f_s42``): KL 0.0368, BCE_CDF 0.286, W1 0.0280, TV 0.077, H(p) 2.211,
so lam * aux spans ~0.01x .. ~1x of the KL for each family:

  * baseline            none
  * label_uniform       eps in {0.01, 0.03, 0.05, 0.1}
  * label_ordinal       eps in {0.01, 0.03, 0.05, 0.1}
  * cdf_bce             lam in {0.005, 0.01, 0.05, 0.1, 0.5}
  * wasserstein         lam in {0.05, 0.1, 0.5, 1.0, 2.0}
  * sinkhorn            (lam 0.1, tau 0.1), (lam 0.5, tau 0.1)
  * entropy             lam in {-0.01, 0.002, 0.01}     (negative = confidence penalty)
  * tv                  lam in {0.05, 0.1, 0.5}

stdout per trial -> ``<run_dir>/trial.out``; results -> ``trials.json`` / ``TRIALS.md``.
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

from transofritto.archzoo_hic.losses_opt7 import variant_tag
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, PROJECT_DIR, REPO_DIR
from transofritto.archzoo_hic.record import write_json

HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt78_hpo")
TRAINER = "repo/transofritto/archzoo_hic/train_soffritto_ext.py"


def grid_9f() -> List[Dict[str, Any]]:
    g: List[Dict[str, Any]] = [{"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1}]
    for eps in (0.01, 0.03, 0.05, 0.1):
        g.append({"variant": "label_uniform", "eps": eps, "lam": 0.0})
        g.append({"variant": "label_ordinal", "eps": eps, "lam": 0.0})
    for lam in (0.005, 0.01, 0.05, 0.1, 0.5):
        g.append({"variant": "cdf_bce", "eps": 0.0, "lam": lam})
    for lam in (0.05, 0.1, 0.5, 1.0, 2.0):
        g.append({"variant": "wasserstein", "eps": 0.0, "lam": lam})
    for lam in (0.1, 0.5):
        g.append({"variant": "sinkhorn", "eps": 0.0, "lam": lam, "sinkhorn_tau": 0.1})
    for lam in (-0.01, 0.002, 0.01):
        g.append({"variant": "entropy", "eps": 0.0, "lam": lam})
    for lam in (0.05, 0.1, 0.5):
        g.append({"variant": "tv", "eps": 0.0, "lam": lam})
    return g


def grid_10f() -> List[Dict[str, Any]]:
    """Reduced 10f grid (chosen after the 9f stage: 9f winner was wasserstein around lam 0.1;
    label smoothing hurt at every eps on 9f; cdf_bce best at the smallest lam 0.005).
    15 trials: baseline; wasserstein lam {0.05, 0.1, 0.2, 0.5}; entropy lam {0.002, 0.005, 0.01};
    cdf_bce lam {0.005, 0.01, 0.05}; label_ordinal eps {0.03, 0.1}; label_uniform eps 0.01;
    tv lam 0.1; sinkhorn (lam 0.1, tau 0.1)."""
    g: List[Dict[str, Any]] = [{"variant": "none", "eps": 0.0, "lam": 0.0, "sinkhorn_tau": 0.1}]
    for lam in (0.05, 0.1, 0.2, 0.5):
        g.append({"variant": "wasserstein", "eps": 0.0, "lam": lam})
    for lam in (0.002, 0.005, 0.01):
        g.append({"variant": "entropy", "eps": 0.0, "lam": lam})
    for lam in (0.005, 0.01, 0.05):
        g.append({"variant": "cdf_bce", "eps": 0.0, "lam": lam})
    for eps in (0.03, 0.1):
        g.append({"variant": "label_ordinal", "eps": eps, "lam": 0.0})
    g.append({"variant": "label_uniform", "eps": 0.01, "lam": 0.0})
    g.append({"variant": "tv", "eps": 0.0, "lam": 0.1})
    g.append({"variant": "sinkhorn", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1})
    return g


def run_one(trial: Dict[str, Any], nf: int, run_root: str, epochs: int, patience: int,
            seed: int, device: str, extra: List[str]) -> Dict[str, Any]:
    rid = trial["run_id"]
    run_dir = os.path.join(run_root, rid)
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, TRAINER, "--n_features", str(nf), "--variant", trial["variant"],
           "--eps", str(trial.get("eps", 0.0)), "--lam", str(trial.get("lam", 0.0)),
           "--sinkhorn_tau", str(trial.get("sinkhorn_tau", 0.1)), "--seed", str(seed),
           "--epochs", str(epochs), "--patience", str(patience), "--val_only", "--no_record",
           "--device", device, "--run_id", rid, "--runs_root", run_root] + list(extra)
    env = dict(os.environ, PYTHONPATH=str(REPO_DIR))
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_DIR), env=env, stdout=f, stderr=subprocess.STDOUT)
    out = {"run_id": rid, **{k: trial.get(k) for k in ("variant", "eps", "lam", "sinkhorn_tau")},
           "n_features": nf, "seed": seed, "epochs_cap": epochs, "patience": patience,
           "returncode": p.returncode, "wall_sec": time.time() - t0,
           "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp))
        arm = m["final"]["arms"]["raw"]
        hist = m["history"]
        out.update({"status": "completed", "best_val_kl": arm["best_val_kl"], "best_epoch": arm["best_epoch"],
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "val_kl_reload": arm["val"]["KL"], "val_spearman": arm["val"].get("SpearmanR"),
                    "val_wasserstein": arm["val"].get("Wasserstein"), "val_mae": arm["val"].get("MAE"),
                    "val_reload_delta": arm["val_reload_check_abs_delta"],
                    "train_kl_last": hist[-1]["train_kl"], "train_loss_at_best": None,
                    "epoch_sec_median": m["hardware"]["epoch_sec_median"],
                    "peak_rss_mb": m["hardware"]["peak_memory"], "duration_seconds": m["duration_seconds"],
                    "val_trajectory": [round(h["val_kl"], 6) for h in hist]})
        be = arm["best_epoch"]
        if 1 <= be <= len(hist):
            out["train_loss_at_best"] = hist[be - 1].get("train_loss")
            out["train_aux_at_best"] = hist[be - 1].get("train_aux")
        out["nan_or_inf"] = any(not (v == v) for v in out["val_trajectory"])
    else:
        out.update({"status": "failed", "best_val_kl": None, "error_tail": open(os.path.join(run_dir, "trial.out")).read()[-800:]})
    with open(os.path.join(run_dir, "trial_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def render(trials: List[Dict[str, Any]], path_md: str, path_json: str) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    base = next((t for t in ok if t["variant"] == "none"), None)
    for t in ok:
        t["delta_vs_baseline"] = (t["best_val_kl"] - base["best_val_kl"]) if base else None
    write_json(path_json, {"trials": trials})
    L = ["# Option 7 HPO trials (val chr6 only — test split never built)", "",
         f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt7.py`.", "",
         "| run_id | variant | eps | lam | val KL (best) | Δ vs baseline | best ep | epochs | cap | ep s | wall s |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(ok, key=lambda x: x["best_val_kl"]):
        L.append(f"| {t['run_id']} | {t['variant']} | {t.get('eps')} | {t.get('lam')} | {t['best_val_kl']:.5f} | "
                 f"{(t['delta_vs_baseline'] or 0.0):+.5f} | {t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | "
                 f"{t['epoch_sec_median']:.1f} | {t['wall_sec']:.0f} |")
    fails = [t for t in trials if t.get("status") != "completed"]
    if fails:
        L += ["", "## Failed trials", ""] + [f"- {t['run_id']}: {t.get('error_tail', '')[-200:]}" for t in fails]
    L += ["", f"Completed {len(ok)}/{len(trials)} trials."]
    with open(path_md, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nf", type=int, choices=[9, 10], default=9)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--only", nargs="*", default=None, help="optional list of grid tags to run")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    nf = int(a.nf)
    run_root = os.path.join(HPO_ROOT, f"opt7_{nf}f")
    os.makedirs(run_root, exist_ok=True)
    grid = grid_9f() if nf == 9 else grid_10f()
    for i, t in enumerate(grid):
        tag = variant_tag(t["variant"], eps=t.get("eps", 0.0), lam=t.get("lam", 0.0), tau=t.get("sinkhorn_tau", 0.1))
        t["run_id"] = f"t{i:02d}_{tag}"
        t["_tag"] = tag
    if a.only:
        grid = [t for t in grid if t["_tag"] in set(a.only)]
    if a.dry_run:
        print(json.dumps([t["run_id"] for t in grid], indent=1))
        return 0
    trials: List[Dict[str, Any]] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(run_one, t, nf, run_root, a.epochs, a.patience, a.seed, a.device, []): t for t in grid}
        for fut in cf.as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001
                res = {"run_id": t["run_id"], **t, "status": "failed", "best_val_kl": None, "error_tail": repr(e)}
            trials.append(res)
            render(trials, os.path.join(run_root, "TRIALS.md"), os.path.join(run_root, "trials.json"))
            print(f"[{len(trials)}/{len(grid)}] {res['run_id']}: {res.get('status')} best_val_kl={res.get('best_val_kl')} "
                  f"ep={res.get('best_epoch')} wall={res.get('wall_sec', 0):.0f}s elapsed={time.time()-t0:.0f}s", flush=True)
    render(trials, os.path.join(run_root, "TRIALS.md"), os.path.join(run_root, "trials.json"))
    ok = [t for t in trials if t.get("status") == "completed"]
    best = {}
    for t in ok:
        v = t["variant"]
        if v not in best or t["best_val_kl"] < best[v]["best_val_kl"]:
            best[v] = {k: t[k] for k in ("run_id", "variant", "eps", "lam", "best_val_kl", "best_epoch", "epochs_run")}
    summary = {"n_features": nf, "seed": a.seed, "epochs_cap": a.epochs, "patience": a.patience,
               "elapsed_sec": time.time() - t0, "n_trials": len(trials), "n_completed": len(ok),
               "n_failed": len(trials) - len(ok), "best_per_variant": best,
               "best_overall": min(ok, key=lambda t: t["best_val_kl"]) if ok else None}
    write_json(os.path.join(run_root, "trials_summary.json"), summary)
    print("[done]", json.dumps({k: v for k, v in summary.items() if k != "best_overall"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
