#!/usr/bin/env python
"""Write .ivmex experiment records for the Option 3 (xLSTM) / Option 4 (TimeMixer) HPO studies."""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT
from transofritto.archzoo_hic.record import write_json
from transofritto.hic_hybrid.exp import git_info, now_iso


def main() -> int:
    hpo_root = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt34_hpo")
    for d in sorted(glob.glob(os.path.join(hpo_root, "*"))):
        name = os.path.basename(d)
        if name == "pilot" or not os.path.isdir(d):
            continue
        sp = os.path.join(d, "trials_summary.json")
        if not os.path.exists(sp):
            continue
        s = json.load(open(sp))
        hsp = os.path.join(d, "hpo_setup.json")
        if os.path.exists(hsp):
            setup = json.load(open(hsp))
        else:
            setup = {"arch": s.get("arch"), "n_features": s.get("n_features"),
                     "search_space": "fixed configs: top HPO configs re-run at a longer epoch budget (val chr6 only)",
                     "seed": 42, "device": "cpu/mps", "workers": 4, "note": "confirmation study (fixed_configs mode)"}
        arch = setup.get("arch") or s.get("arch")
        best = s.get("best") or ((s.get("top5") or [None])[0])
        if best and "best_val_kl" in best and "number" not in best:
            best = dict(best)
        rid = f"az_hpo_{name}"
        exp = os.path.join(str(EXP_ROOT_DEFAULT), rid)
        os.makedirs(os.path.join(exp, "config"), exist_ok=True)
        for src, dst in (("hpo_setup.json", "hpo_setup.json"), ("trials.csv", "trials.csv"),
                         ("TRIALS.md", "TRIALS.md"), ("best_config.json", "best_config.json")):
            p = os.path.join(d, src)
            if os.path.exists(p):
                shutil.copyfile(p, os.path.join(exp, "config", dst))
        git = git_info()
        rj = {
            "run_id": rid, "created_at": now_iso(), "owner_agent": "ml-trainer",
            "objective": f"Optuna TPE HPO (val chr6 only) for the {arch} full-chromosome backbone, "
                         f"{setup.get('n_features')}f",
            "status": "completed" if s.get("n_trials") else "partial",
            "model": {"name": f"{arch} search", "search_space": setup.get("search_space")},
            "dataset": {"name": "H1_genomic_hic.csv", "split": "train=chr1..22\\{6,9} val=[6] test=[] (test never built)"},
            "seed": setup.get("seed", 42),
            "code": {"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                     "entrypoint": "transofritto/archzoo_hic/tune_opt34.py"},
            "environment": {"created_at": setup.get("created_at")},
            "hyperparameters": {"setup": setup, "best": best, "top5": s.get("top5")},
            "metrics": {"hpo": {k: s.get(k) for k in ("n_trials", "n_complete", "n_pruned", "n_fail", "states",
                                                      "n_completed_trial_runs")}},
            "eval_protocol": "VAL chr6 only: every trial runs train_fullchrom_seq.py --val_only (test_chroms=[]) so the "
                             "test chr9 split is never built or evaluated; objective = best val chr6 full-chromosome KL "
                             "within the trial epoch cap; early stopping patience on val chr6 inside each trial; "
                             "TPE sampler (multivariate, n_startup_trials=10), fresh seeds 42; test chr9 is evaluated "
                             "ONCE per final run at the end.",
            "artifacts": {"trials_md": os.path.join(d, "TRIALS.md"), "trials_csv": os.path.join(d, "trials.csv"),
                          "trials_json": os.path.join(d, "trials.json"), "study_db": os.path.join(d, "study.db"),
                          "hpo_setup": os.path.join(d, "hpo_setup.json"), "best_config": os.path.join(d, "best_config.json"),
                          "trial_run_dirs": d},
            "hardware": {"device": setup.get("device"), "workers": setup.get("workers"),
                         "cpu_threads": setup.get("cpu_threads"),
                         "note": "one subprocess per trial; see runs/archzoo/_bench/BENCH_OPT34.md"},
            "duration_seconds": (s.get("elapsed_sec") or (setup.get("elapsed_sec") if isinstance(setup, dict) else None)),
            "cost_note": "local Apple M3 16 GB; no cloud cost", "parent_run": None,
            "tags": ["H1", f"{arch}", "hpo", "val_only", f"{setup.get('n_features')}f"],
            "conclusion": (f"{s.get('n_trials')} Optuna trials ({s.get('states')}); best val chr6 "
                           f"{best.get('best_val_kl'):.5f} @ep{best.get('best_epoch')} "
                           f"`{json.dumps(best.get('config'))}`" if best else "no completed trials"),
        }
        write_json(os.path.join(exp, "run.json"), rj)
        lines = [f"# HPO {rid}", "", f"- objective: {rj['objective']}",
                 "- val chr6 only; test chr9 never built during HPO",
                 f"- trials: {s.get('n_trials')} ({s.get('states')})",
                 f"- best: trial run `{best.get('run_id')}` val chr6 {best.get('best_val_kl'):.5f} @ep{best.get('best_epoch')} "
                 f"({best.get('epochs_run')} epochs, cap_binding={best.get('cap_binding')})", "",
                 f"Best config: `{json.dumps(best.get('config'))}`", "",
                 f"Full trial table: `{os.path.join(d, 'TRIALS.md')}`", "",
                 "## Notes", "- The HPO best value is an optimistic val estimate (max over trials); the chosen config is "
                 "re-run at the full final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once per "
                 "final run with the best-val checkpoint.", ""]
        with open(os.path.join(exp, "notes.md"), "w") as f:
            f.write("\n".join(lines))
        with open(os.path.join(exp, "config", "command.txt"), "w") as f:
            f.write(setup.get("command", "") + "\n")
        print("wrote", exp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
