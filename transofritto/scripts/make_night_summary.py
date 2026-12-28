#!/usr/bin/env python
"""Collect all final runs (runs/final_*/metrics.json) into runs/NIGHT_SUMMARY.md tables
and print a per-run one-line summary (used to build the narrative sections by hand)."""
import glob
import json
import os
import sys

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
RUNS = os.path.join(PROJ, "runs")
EXP = "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments"


def load(run_id):
    rd = os.path.join(RUNS, run_id)
    mp = os.path.join(rd, "metrics.json")
    if not os.path.isfile(mp):
        return None
    m = json.load(open(mp))
    rj = {}
    for p in (os.path.join(rd, "run.json"), os.path.join(EXP, run_id, "run.json")):
        if os.path.isfile(p):
            rj = json.load(open(p))
            break
    cfgp = os.path.join(rd, "config.json")
    cfg = json.load(open(cfgp)) if os.path.isfile(cfgp) else {}
    return {"run_id": run_id, "metrics": m, "run": rj, "cfg": cfg, "run_dir": rd}


def wall_seconds(run_id):
    """Wall time from the driver log line `END <run_id> rc=0 wall=NNNs`."""
    log = os.path.join(RUNS, "night_final_runs.log")
    if os.path.isfile(log):
        for line in open(log):
            if f" END {run_id} " in line:
                for tok in line.split():
                    if tok.startswith("wall="):
                        return tok[5:].rstrip("s")
    tr = os.path.join(RUNS, f"{run_id}.log")
    if os.path.isfile(tr):
        for line in open(tr, errors="replace"):
            if "=== DONE" in line and "duration=" in line:
                return line.split("duration=")[1].split("s")[0]
    return ""


def main():
    ids = sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "final_*"))
                 if os.path.isdir(d) and os.path.isfile(os.path.join(d, "metrics.json")))
    rows = []
    for rid in ids:
        d = load(rid)
        if not d:
            continue
        fin = d["metrics"]["final"]
        cfg = d["cfg"]
        rj = d["run"]
        hw = d["metrics"].get("hardware", {})
        rows.append({
            "run_id": rid,
            "cell": cfg.get("cell"),
            "enc_in": cfg.get("enc_in"),
            "cols": cfg.get("selected_cols", []),
            "seed": cfg.get("seed"),
            "epochs_run": fin.get("epochs_run"),
            "best_epoch": fin.get("best_epoch"),
            "val_kl": fin["val"]["KL"],
            "val_sp": fin["val"]["SpearmanR"],
            "val_mae": fin["val"]["MAE"],
            "test_kl": fin["test"]["KL"],
            "test_sp": fin["test"]["SpearmanR"],
            "test_mae": fin["test"]["MAE"],
            "test_wass": fin["test"]["Wasserstein"],
            "test_ks": fin["test"]["KSstat"],
            "wall_s": wall_seconds(rid),
            "params_trainable": d["metrics"].get("model", {}).get("params_trainable"),
            "peak": hw.get("peak_memory"),
            "data_csv": cfg.get("data_csv"),
            "status": rj.get("status"),
            "split_val": cfg.get("val_chroms"),
            "split_test": cfg.get("test_chroms"),
            "git": (rj.get("code", {}) or {}).get("git_commit", ""),
        })
    if not rows:
        print("no completed final runs found")
        return 1
    out = os.path.join(RUNS, "night_final_table.md")
    with open(out, "w") as f:
        f.write("| run_id | cell | in_dim | seed | epochs run | best ep | val KL | val Sp | val MAE | test KL | test Sp | test MAE | test Wass | test KS | wall s | trainable params | peak mem |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['run_id']} | {r['cell']} | {r['enc_in']} | {r['seed']} | {r['epochs_run']} | {r['best_epoch']} | "
                    f"{r['val_kl']:.5f} | {r['val_sp']:.4f} | {r['val_mae']:.5f} | {r['test_kl']:.5f} | {r['test_sp']:.4f} | "
                    f"{r['test_mae']:.5f} | {r['test_wass']:.4f} | {r['test_ks']:.4f} | {r['wall_s']} | {r['params_trainable']} | {r['peak']} |\n")
    print("wrote", out, "rows", len(rows))
    for r in rows:
        print(f"{r['run_id']:28s} cell={r['cell']:7s} in={r['enc_in']} seed={r['seed']} ep={r['epochs_run']}(best {r['best_epoch']}) "
              f"val={r['val_kl']:.5f}/{r['val_sp']:.4f} test={r['test_kl']:.5f}/{r['test_sp']:.4f} wall={r['wall_s']}s status={r['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
