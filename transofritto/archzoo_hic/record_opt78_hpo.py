#!/usr/bin/env python
"""Write .ivmex experiment records for the Option 7 / Option 8 HPO studies (val chr6 only).

The HPO trials themselves are val-only short runs (no test split, no individual .ivmex record);
their trial dirs live under ``runs/archzoo/_opt78_hpo/...`` (Option 7 / 8A) and
``runs/gat_hic/_opt8b_hpo/...`` (Option 8B).  This script summarises each study into one
``.ivmex/experiments/<study_id>/{run.json,notes.md,config/}`` record.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, PROJECT_RUNS_DIR
from transofritto.archzoo_hic.record import write_experiment_record, write_json
from transofritto.hic_hybrid.exp import environment_info, git_info, now_iso, select_device

HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt78_hpo")
GAT_RUNS = os.path.join(str(PROJECT_RUNS_DIR), "gat_hic")


def _load(p: str) -> Any:
    try:
        return json.load(open(p))
    except Exception:
        return None


def _write(exp_root: str, study_id: str, objective: str, summary: Dict[str, Any], artifacts: Dict[str, Any],
           protocol: str, run_dir: str, notes: str) -> None:
    env = environment_info(select_device("mps")); env["created_at"] = now_iso()
    git = git_info()
    write_experiment_record(
        os.path.join(exp_root, study_id), run_dir, run_id=study_id, created_at=env["created_at"],
        objective=objective, status="completed",
        model_info={"name": summary.get("model", "soffritto_ext HPO")},
        dataset={"name": "H1_genomic_hic.csv", "split": "train chr1-22 \\ {6,9}; val chr6 only (test chr9 never built)",
                 "n_features": summary.get("n_features")},
        seed=42, code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                       "entrypoint": "transofritto/archzoo_hic/tune_opt7.py | tune_opt8_graph.py | repo/GAT/hic_gat/run_gat_edge.py"},
        environment=env, hyperparameters={"search_space_file": artifacts.get("trials_json")}, metrics=summary,
        eval_protocol=protocol, artifacts=artifacts, hardware={"device": "mps", "gpu_count": 1},
        duration_seconds=summary.get("elapsed_sec"), tags=["H1", "hpo", "val_only", "opt7" if "opt7" in study_id else "opt8"],
        conclusion=summary.get("conclusion", ""), notes=notes, command=summary.get("command", ""), history=[])


def main() -> int:
    exp_root = os.environ.get("EXP_ROOT", str(EXP_ROOT_DEFAULT))
    protocol = ("HPO / tuning on val chr6 ONLY: every trial runs with --val_only (test chr9 split never built or touched); "
                "selection metric = best val chr6 full-chromosome KL; seed 42; short early-stopped budget.")
    n = 0
    for nf in (9, 10):
        d = os.path.join(HPO_ROOT, f"opt7_{nf}f")
        s = _load(os.path.join(d, "trials_summary.json"))
        if s:
            best = s.get("best_overall") or {}
            summary = {"n_features": nf, "elapsed_sec": s.get("elapsed_sec"), "n_trials": s.get("n_trials"),
                       "n_completed": s.get("n_completed"), "n_failed": s.get("n_failed"),
                       "epochs_cap": s.get("epochs_cap"), "patience": s.get("patience"),
                       "best_per_variant_val_kl": {k: v["best_val_kl"] for k, v in (s.get("best_per_variant") or {}).items()},
                       "best_trial": {"run_id": best.get("run_id"), "variant": best.get("variant"), "eps": best.get("eps"),
                                      "lam": best.get("lam"), "val_kl": best.get("best_val_kl"),
                                      "best_epoch": best.get("best_epoch"), "epochs_run": best.get("epochs_run")},
                       "conclusion": f"Option 7 {nf}f calibrated-grid HPO (val chr6 only): {s.get('n_completed')}/{s.get('n_trials')} trials; "
                                     f"best {best.get('run_id')} val {best.get('best_val_kl'):.5f}. See runs/archzoo/OPT7_LOSSES_REPORT.md",
                       "command": "python repo/transofritto/archzoo_hic/tune_opt7.py --nf %d --concurrency 6" % nf}
            _write(exp_root, f"hpo_opt7_{nf}f_s42", f"Option 7 calibrated grid HPO over Soffritto loss variants ({nf}f), val chr6 only",
                   summary, {"trials_md": os.path.join(d, "TRIALS.md"), "trials_json": os.path.join(d, "trials.json"),
                             "trials_summary": os.path.join(d, "trials_summary.json"), "trial_dirs": d},
                   protocol, d, "Val-only trials (no test split); every trial dir has config.json/metrics.json/train.log.")
            n += 1
    d = os.path.join(HPO_ROOT, "opt8a_graph_9f")
    s = _load(os.path.join(d, "trials_summary.json"))
    if s:
        b = s.get("best") or {}
        summary = {"n_features": 9, "n_trials": s.get("n_trials"), "n_complete": s.get("n_complete"),
                   "n_pruned": s.get("n_pruned"), "wall_sec_total": s.get("wall_sec_total"),
                   "best": b, "top5": s.get("top5"),
                   "conclusion": f"Option 8A Optuna TPE HPO (val chr6 only, 14 trials): best {b.get('run_id')} val {b.get('val_kl'):.5f} "
                                 f"(seed-42 baseline 0.03821). See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md",
                   "command": "python repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1"}
        _write(exp_root, "hpo_opt8a_graph_9f_s42", "Option 8A Optuna HPO: Hi-C graph topology on Soffritto (9f), val chr6 only",
               summary, {"trials_md": os.path.join(d, "TRIALS.md"), "trials_json": os.path.join(d, "trials.json"),
                         "best_config": os.path.join(d, "best_config.json"), "study_db": os.path.join(d, "study.db"),
                         "trial_dirs": d},
               protocol, d, "Parallel Optuna TPE workers on one SQLite study; every trial is a --val_only subprocess of train_soffritto_ext.py.")
        n += 1
    d = os.path.join(GAT_RUNS, "_opt8b_hpo")
    s = _load(os.path.join(d, "trials_summary.json"))
    if s:
        b = s.get("best") or {}
        summary = {"n_features": 9, "n_trials": s.get("n_trials"), "n_complete": s.get("n_complete"),
                   "reference_none_val_kl": s.get("reference_none"), "best": {"run_id": b.get("run_id"), "config": b.get("config"),
                                                                               "val_kl": b.get("best_val_kl")},
                   "top3": s.get("top3"),
                   "conclusion": f"Option 8B GAT Hi-C edge-bias grid (val chr6 only, 11 trials, 100 ep): best {b.get('run_id')} val "
                                 f"{b.get('best_val_kl'):.5f} vs none {s.get('reference_none'):.5f}. See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md",
                   "command": "python repo/GAT/hic_gat/run_gat_edge.py hpo --nf 9 --concurrency 6 --epochs 100 --patience 20"}
        _write(exp_root, "hpo_opt8b_edge_9f_s42", "Option 8B GATxSoffritto Hi-C attention edge-bias grid (9f), val chr6 only",
               summary, {"trials_md": os.path.join(d, "TRIALS.md"), "trials_json": os.path.join(d, "trials.json"),
                         "trials_summary": os.path.join(d, "trials_summary.json"), "trial_dirs": d},
               protocol, d, "Val-only (--val_only: test chr9 never loaded); 11 configs, seed 42, 100 epochs / patience 20.")
        n += 1
    print(f"[record_opt78_hpo] wrote {n} HPO study records under {exp_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
