"""Experiment record helpers for ``archzoo_hic`` (.ivmex convention).

Each final run gets
  * ``<runs_root>/<run_id>/{best_model.pt, metrics.json, train.log, config.json,
    run_meta.json, test_predictions.npz}``
  * ``<exp_root>/<run_id>/{run.json, notes.md, config/resolved_config.json, config/command.txt}``
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def _fmt(v: Any, nd: int = 5) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return "n/a"


def write_experiment_record(exp_dir: str, run_dir: str, *, run_id: str, created_at: str,
                            objective: str, status: str, model_info: Dict[str, Any],
                            dataset: Dict[str, Any], seed: int, code: Dict[str, Any],
                            environment: Dict[str, Any], hyperparameters: Dict[str, Any],
                            metrics: Dict[str, Any], eval_protocol: str,
                            artifacts: Dict[str, Any], hardware: Dict[str, Any],
                            duration_seconds: Optional[float], tags: List[str],
                            conclusion: str, notes: str, command: str,
                            history: Optional[List[Dict[str, Any]]] = None,
                            teacher: Optional[Dict[str, Any]] = None,
                            parent_run: Optional[str] = None) -> Dict[str, Any]:
    run_json = {
        "run_id": run_id,
        "created_at": created_at,
        "owner_agent": "ml-trainer",
        "objective": objective,
        "status": status,
        "model": model_info,
        "dataset": dataset,
        "seed": int(seed),
        "code": code,
        "environment": environment,
        "hyperparameters": jsonable(hyperparameters),
        "metrics": jsonable(metrics),
        "history": jsonable(history or []),
        "eval_protocol": eval_protocol,
        "artifacts": artifacts,
        "hardware": hardware,
        "duration_seconds": duration_seconds,
        "cost_note": "local Apple M3 (8 CPU cores / 10-core GPU, 16 GB unified memory); no cloud cost",
        "parent_run": parent_run,
        "tags": list(tags),
        "conclusion": conclusion,
        "teacher": teacher,
    }
    os.makedirs(os.path.join(exp_dir, "config"), exist_ok=True)
    write_json(os.path.join(exp_dir, "run.json"), run_json)
    write_json(os.path.join(exp_dir, "config", "resolved_config.json"), jsonable(hyperparameters))
    with open(os.path.join(exp_dir, "config", "command.txt"), "w") as f:
        f.write(command + "\n")
    write_json(os.path.join(run_dir, "run.json"), run_json)

    lines = [f"# Run {run_id}", "",
             f"- **created_at:** {created_at}",
             f"- **owner:** ml-trainer",
             f"- **status:** {status}",
             f"- **objective:** {objective}", "",
             "## What was run", "",
             f"- model: `{json.dumps(model_info, default=str)}`",
             f"- dataset: `{json.dumps(dataset, default=str)}`",
             f"- hyperparameters: `{json.dumps(jsonable(hyperparameters), default=str)}`",
             f"- seed: {seed}",
             f"- code: commit {code.get('git_commit')} branch {code.get('branch')} dirty={code.get('dirty')}",
             f"- command: `{command}`",
             f"- duration: {duration_seconds} s",
             f"- hardware: `{json.dumps(hardware, default=str)}`", "",
             "## Eval protocol", "", eval_protocol, ""]
    hist = history or []
    if hist:
        keys = ["epoch", "train_kl", "val_kl", "reg", "epoch_sec", "ms_per_step",
                "mem_mps_driver_mb", "mem_rss_mb"]
        present = [k for k in keys if any(k in h for h in hist)]
        lines += ["## Training history", "",
                  "| " + " | ".join(present) + " |",
                  "|" + "---|" * len(present)]
        for h in hist[:300]:
            lines.append("| " + " | ".join(
                str(h.get(k)) if not isinstance(h.get(k), float) else
                (f"{h.get(k):.5f}" if k in ("train_kl", "val_kl") else f"{h.get(k):.4g}")
                for k in present) + " |")
        if len(hist) > 300:
            lines.append(f"| ... ({len(hist) - 300} more epochs in run.json / metrics.json) |" +
                         " |" * (len(present) - 1))
        lines.append("")
    lines += ["## Metrics", "", "```json", json.dumps(jsonable(metrics), indent=2, default=str),
              "```", "", "## Artifacts", "", "```json",
              json.dumps(jsonable(artifacts), indent=2, default=str), "```", "",
              "## Notes / caveats", "", notes or "(none)", "",
              "## Conclusion", "", conclusion or "(pending)", ""]
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "notes.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return run_json
