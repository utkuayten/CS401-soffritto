#!/usr/bin/env python
"""Write .ivmex experiment records for the Option 5 (ModernTCN/TSMixer/DLinear) and Option 6
(multi-scale windowed transformer) HPO studies (val chr6 only).

Trial runs themselves are val-only short runs (test chr9 never built, no individual .ivmex
record); their dirs live under ``runs/archzoo/_opt5_hpo/<study>`` and
``runs/archzoo/_opt6_hpo/<study>``.  This script summarises each study into one
``.ivmex/experiments/<study_id>/{run.json, notes.md, config/}`` record.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Any, Dict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT
from transofritto.archzoo_hic.record import write_experiment_record, write_json
from transofritto.hic_hybrid.exp import git_info, now_iso

HPO_ROOTS = {
    "opt5": os.path.join(str(ARCHZOO_RUNS_DIR), "_opt5_hpo"),
    "opt6": os.path.join(str(ARCHZOO_RUNS_DIR), "_opt6_hpo"),
}


def _load(p: str) -> Any:
    try:
        return json.load(open(p))
    except Exception:
        return None


def main() -> int:
    exp_root = os.environ.get("EXP_ROOT", str(EXP_ROOT_DEFAULT))
    n = 0
    for opt, root in HPO_ROOTS.items():
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            s = _load(os.path.join(d, "trials_summary.json"))
            setup = _load(os.path.join(d, "hpo_setup.json")) or {}
            if not s:
                continue
            best = s.get("best") or {}
            sd = setup.get('seed', 42)
            rid = f"hpo_{name}" if name.endswith(f"_s{sd}") else f"hpo_{name}_s{sd}"
            exp = os.path.join(exp_root, rid)
            os.makedirs(os.path.join(exp, "config"), exist_ok=True)
            for src, dst in (("hpo_setup.json", "hpo_setup.json"), ("trials.csv", "trials.csv"),
                             ("TRIALS.md", "TRIALS.md"), ("best_config.json", "best_config.json")):
                p = os.path.join(d, src)
                if os.path.exists(p):
                    shutil.copyfile(p, os.path.join(exp, "config", dst))
            git = git_info()
            states = s.get("states") or {}
            n_trials = s.get("n_trials")
            n_done = s.get("n_completed_trial_runs", s.get("n_complete"))
            arch = setup.get("arch") or ("ms_window" if opt == "opt6" else name)
            delta = (best.get("best_val_kl") if best else None)
            objective = (f"Optuna TPE HPO (val chr6 only) for {arch} ({opt.upper()}), "
                         f"{setup.get('n_features', s.get('n_features'))}f"
                         + (f", mode {setup.get('mode')}" if setup.get("mode") else ""))
            entry = "transofritto/archzoo_hic/tune_opt5.py" if opt == "opt5" else "transofritto/archzoo_hic/tune_opt6.py"
            rj = {
                "run_id": rid, "created_at": now_iso(), "owner_agent": "ml-trainer",
                "objective": objective,
                "status": "completed" if s.get("n_trials") else "partial",
                "model": {"name": f"{arch} search", "search_space": setup.get("search_space")},
                "dataset": {"name": "H1_genomic_hic.csv", "split": "train=chr1..22\\{6,9} val=[6] test=[] (test never built)"},
                "seed": setup.get("seed", 42),
                "code": {"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                         "entrypoint": entry},
                "environment": {"created_at": setup.get("created_at")},
                "hyperparameters": {"setup": setup, "best": best, "top5": s.get("top5")},
                "metrics": {"hpo": {"n_trials": n_trials, "states": states, "n_completed_trial_runs": n_done}},
                "eval_protocol": ("VAL chr6 only: every trial runs the trainer with --val_only (test_chroms=[]) so the test "
                                  "chr9 split is never built or evaluated; objective = best val chr6 KL within the trial "
                                  "epoch cap; early stopping patience on val chr6 inside each trial; seed 42; test chr9 is "
                                  "evaluated ONCE per final run at the end with the best-val checkpoint."),
                "artifacts": {"trials_md": os.path.join(d, "TRIALS.md"), "trials_csv": os.path.join(d, "trials.csv"),
                              "trials_json": os.path.join(d, "trials.json"), "study_db": os.path.join(d, "study.db"),
                              "hpo_setup": os.path.join(d, "hpo_setup.json"), "best_config": os.path.join(d, "best_config.json"),
                              "trial_run_dirs": d},
                "hardware": {"device": setup.get("device"), "workers": setup.get("workers"),
                             "note": "one subprocess per trial; see runs/archzoo/_bench/BENCH_OPT5.md"},
                "duration_seconds": setup.get("elapsed_sec"),
                "cost_note": "local Apple M3 16 GB; no cloud cost", "parent_run": None,
                "tags": ["H1", arch, "hpo", "val_only", f"{setup.get('n_features')}f", opt],
                "conclusion": (f"{n_trials} Optuna trials ({states}); {n_done} completed trial runs; best val chr6 "
                               f"{delta:.5f} @ep{best.get('best_epoch')} `{json.dumps(best.get('config'))}`"
                               if best else "no completed trials"),
            }
            write_json(os.path.join(exp, "run.json"), rj)
            lines = [f"# HPO {rid}", "", f"- objective: {objective}",
                     "- val chr6 only; test chr9 never built during HPO",
                     f"- trials: {n_trials} ({states}); completed trial runs: {n_done}",
                     (f"- best: trial run `{best.get('run_id')}` val chr6 {delta:.5f} @ep{best.get('best_epoch')} "
                      f"({best.get('epochs_run')} epochs, cap_binding={best.get('cap_binding')})" if best else "- no best"),
                     "", f"Best config: `{json.dumps(best.get('config'))}`", "",
                     f"Full trial table: `{os.path.join(d, 'TRIALS.md')}`", "",
                     "## Notes",
                     "- The HPO best value is an optimistic val estimate (max over trials); the chosen config is "
                     "re-run at the final budget with fresh seeds 42/43/44 and the test chr9 split is evaluated once "
                     "per final run with the best-val checkpoint.", ""]
            with open(os.path.join(exp, "notes.md"), "w") as f:
                f.write("\n".join(lines))
            with open(os.path.join(exp, "config", "command.txt"), "w") as f:
                f.write(setup.get("command", "") + "\n")
            print("wrote", exp)
            n += 1
    print(f"recorded {n} HPO studies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
