#!/usr/bin/env python
"""Write .ivmex experiment records for the val-chr6-only stack-residual HPO studies."""

from __future__ import annotations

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
    hpo = os.path.join(str(ARCHZOO_RUNS_DIR), "_hpo_stack")
    for nf in (9, 10):
        d = os.path.join(hpo, f"stack_{nf}f_s42")
        s = json.load(open(os.path.join(d, "trials_summary.json")))
        setup = json.load(open(os.path.join(d, "hpo_setup.json")))
        rid = f"az_hpo_stack_{nf}f"
        exp = os.path.join(str(EXP_ROOT_DEFAULT), rid)
        os.makedirs(os.path.join(exp, "config"), exist_ok=True)
        shutil.copyfile(os.path.join(d, "hpo_setup.json"), os.path.join(exp, "config", "hpo_setup.json"))
        shutil.copyfile(os.path.join(d, "trials.csv"), os.path.join(exp, "config", "trials.csv"))
        git = git_info()
        rj = {
            "run_id": rid, "created_at": now_iso(), "owner_agent": "ml-trainer",
            "objective": f"Optuna HPO (val chr6 only) for the teacher-stacked residual corrector, {nf}f",
            "status": "completed",
            "model": {"name": f"StackResidual search ({nf}f)", "search_space": setup["search_space"]},
            "dataset": {"name": os.path.basename(setup["data_csv"]), "version_or_hash": setup["csv_sha256"],
                        "split": f"train={setup['train_chroms']} val=[6] test=[] (test never built)"},
            "seed": 42, "code": {"git_commit": git.get("git_commit"), "branch": git.get("branch"),
                                 "dirty": git.get("dirty"),
                                 "entrypoint": "transofritto/archzoo_hic/tune_stack.py"},
            "environment": {"created_at": setup.get("created_at")},
            "hyperparameters": {"setup": setup, "best": s.get("best"), "best_per_model_type": s.get("best_per_model_type")},
            "metrics": {"hpo": {k: s.get(k) for k in ("n_trials", "n_complete", "n_pruned", "n_fail", "elapsed_sec",
                                                      "teacher_val_kl_chr6", "best")}},
            "eval_protocol": "VAL chr6 only: test chr9 split was never built or evaluated during HPO "
                             "(build_stack_data called with test_chroms=[]); objective = best val chr6 full-chrom KL "
                             "within 120-epoch trial cap, early stop patience 40, MedianPruner on best-so-far val KL; "
                             "TPE sampler seed 42.",
            "artifacts": {"trials_md": os.path.join(d, "TRIALS.md"), "trials_csv": os.path.join(d, "trials.csv"),
                          "trials_json": os.path.join(d, "trials.json"), "study_db": os.path.join(d, "study.db"),
                          "hpo_setup": os.path.join(d, "hpo_setup.json"),
                          "best_config": os.path.join(d, "best_config.json")},
            "hardware": {"device": "mps", "note": "small residual model; MPS driver ~1.1-1.3 GB"},
            "duration_seconds": s.get("elapsed_sec"), "cost_note": "local Apple M3", "parent_run": None,
            "tags": ["H1", "stack_residual", "hpo", "val_only", f"{nf}f"],
            "conclusion": (f"{s['n_trials']} trials ({s['n_complete']} complete, {s['n_pruned']} pruned, "
                           f"{s['n_fail']} failed); best trial {s['best']['number']} val chr6 "
                           f"{s['best']['value_best_val_kl']:.5f} (teacher 0.03687) "
                           f"`{json.dumps(s['best']['params'])}`"),
            "teacher": {"frozen": True, "name": "H1_intra_cell_line_model.pth (hidden 64 / layers 4)"},
        }
        write_json(os.path.join(exp, "run.json"), rj)
        lines = [f"# HPO {rid}", "", f"- objective: {rj['objective']}", "- val chr6 only; test chr9 never built",
                 f"- trials: {s['n_trials']} (complete {s['n_complete']}, pruned {s['n_pruned']}, failed {s['n_fail']})",
                 f"- elapsed: {s['elapsed_sec']:.0f} s", f"- teacher val chr6 KL: {s['teacher_val_kl_chr6']:.5f}",
                 f"- best: trial {s['best']['number']} val {s['best']['value_best_val_kl']:.5f} "
                 f"`{json.dumps(s['best']['params'])}`", "",
                 f"Full trial tables: `{os.path.join(d, 'TRIALS.md')}`", "",
                 "## Notes", "- Best trial is an optimistic val estimate (max over many trials); final configs are "
                 "re-run at full budget (200 epochs / patience 30) with fresh seeds 42/43/44 and the test chr9 split "
                 "is evaluated once per final run.", ""]
        with open(os.path.join(exp, "notes.md"), "w") as f:
            f.write("\n".join(lines))
        with open(os.path.join(exp, "config", "command.txt"), "w") as f:
            f.write(f"PYTHONPATH=repo /opt/anaconda3/envs/sago/bin/python repo/transofritto/archzoo_hic/tune_stack.py "
                    f"--n_features {nf} --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42\n")
        print("wrote", exp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
