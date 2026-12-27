#!/usr/bin/env python
"""Launch the Option-1 final stack-residual runs from the val-only HPO results.

For each feature set (9f, 10f): take the best HPO trial config (val chr6 KL) and run seeds
42/43/44 at the full budget (200 epochs cap / patience 30; the test chr9 split is built and
evaluated once per final run).  Also runs two single-seed ablations with the best 9f config:
``teacher_only`` (residual reads only the frozen teacher log-probs) and ``features_only``
(residual reads only the 9 input features; no teacher; logits = model output).

Usage: PYTHONPATH=repo python repo/transofritto/archzoo_hic/run_stack_finals.py [--dry_run]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, REPO_DIR

HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_hpo_stack")
ENTRY = str(REPO_DIR / "transofritto" / "archzoo_hic" / "stack_train.py")
SEEDS = (42, 43, 44)


def build_cmd(nf, p, seed, run_id, model_input="stack", epochs=200, patience=30):
    return [sys.executable, "-u", ENTRY,
            "--n_features", str(nf), "--hic_col", "HiC",
            "--model_input", model_input,
            "--model_type", str(p["model_type"]), "--context", str(int(p["context"])),
            "--hidden", str(int(p["hidden"])), "--layers", str(int(p["layers"])),
            "--dropout", str(float(p["dropout"])), "--lr", repr(float(p["lr"])),
            "--weight_decay", repr(float(p["weight_decay"])), "--lam", repr(float(p["lam"])),
            "--epochs", str(int(epochs)), "--patience", str(int(patience)), "--min_delta", "1e-5",
            "--seg_len", "256", "--seg_batch", "16", "--eval_len", "1024",
            "--seed", str(int(seed)), "--device", "mps",
            "--runs_root", str(ARCHZOO_RUNS_DIR), "--run_id", run_id,
            "--tags", "h1", "stack_residual", "option1", "final",
            "--objective", (f"Teacher-stacked residual corrector (HPO best {nf}f config, seed {seed}) over the "
                            f"frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--skip_ablations", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    a = ap.parse_args(argv)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_DIR)
    driver = os.path.join(HPO_DIR, "stack_finals_driver.log")
    jobs = []
    best = {}
    for nf in (9, 10):
        s = json.load(open(os.path.join(HPO_DIR, f"stack_{nf}f_s42", "trials_summary.json")))
        p = s["best"]["params"]
        best[nf] = {"hpo_trial": s["best"]["number"], "hpo_val": s["best"]["value_best_val_kl"], "params": p}
        for seed in SEEDS:
            rid = f"az_stack_{p['model_type']}_{nf}f_s{seed}"
            jobs.append((nf, p, seed, rid, "stack"))
    if not a.skip_ablations:
        p9 = best[9]["params"]
        jobs.append((9, p9, 42, "az_stack_teacher_only_s42", "teacher_only"))
        jobs.append((9, p9, 42, "az_stack_features_only_s42", "features_only"))
    for nf, p, seed, rid, mi in jobs:
        cmd = build_cmd(nf, p, seed, rid, model_input=mi, epochs=a.epochs, patience=a.patience)
        print("CMD:", " ".join(cmd))
        if a.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, env=env)
        line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} rc={rc} run_id={rid} nf={nf} input={mi} seed={seed} "
                f"wall={time.time() - t0:.1f}s params={json.dumps(p)}")
        print(line, flush=True)
        with open(driver, "a") as f:
            f.write(line + "\n")
    with open(os.path.join(HPO_DIR, "stack_finals_chosen.json"), "w") as f:
        json.dump(best, f, indent=2)
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
