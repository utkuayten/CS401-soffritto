"""Experiment record + JSON/notes writers (.ivmex conventions, same as hic_hybrid).

Each run writes:
  * ``<run_dir>/{metrics.json, config.json, run_meta.json, train.log, best_model.pt,
                  test_predictions.npz}``
  * ``<exp_dir>/run.json``, ``<exp_dir>/notes.md``, ``<exp_dir>/config/{resolved_config.json,
    command.txt}``.
"""

from __future__ import annotations

import json
import os
import shlex
from typing import Any, Dict, List, Optional


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def format_command(argv: Optional[List[str]] = None) -> str:
    import sys
    argv = list(sys.argv if argv is None else argv)
    return " ".join(shlex.quote(str(a)) for a in argv)


def build_run_json(cfg: Dict[str, Any], *, status: str, env: Dict[str, Any],
                   data_meta: Dict[str, Any], model_info: Dict[str, Any],
                   teacher_info: Optional[Dict[str, Any]], git: Dict[str, Any],
                   history: List[Dict[str, Any]], metrics: Dict[str, Any],
                   artifacts: Dict[str, Any], duration: Optional[float],
                   hardware: Dict[str, Any], objective: str, eval_protocol: str,
                   conclusion: str = "") -> Dict[str, Any]:
    return {
        "run_id": cfg["run_id"],
        "created_at": env.get("created_at"),
        "owner_agent": "ml-trainer",
        "objective": objective,
        "status": status,
        "model": model_info,
        "dataset": {
            "name": os.path.basename(cfg["data_csv"]),
            "version_or_hash": data_meta.get("csv_sha256"),
            "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
            "rows": data_meta.get("csv_rows"),
            "num_windows": {k: v.get("num_windows") for k, v in (data_meta.get("splits") or {}).items()}
                           if data_meta.get("splits") else None,
            "n_features": cfg["n_features"],
            "hic_col": cfg.get("hic_col") if int(cfg["n_features"]) == 10 else None,
        },
        "seed": int(cfg["seed"]),
        "code": {"git_commit": git.get("git_commit"), "dirty": git.get("dirty"),
                 "branch": git.get("branch"),
                 "entrypoint": "transofritto/multiarch_hic/train_multiarch.py"},
        "environment": env,
        "hyperparameters": jsonable(cfg),
        "metrics": metrics,
        "history": history,
        "eval_protocol": eval_protocol,
        "artifacts": artifacts,
        "hardware": hardware,
        "duration_seconds": duration,
        "cost_note": "local Apple M3 8-core / 16 GB unified memory; no cloud cost",
        "parent_run": None,
        "tags": list(cfg.get("tags") or []) + [cfg["cell"], cfg["arch"],
                                               f"{cfg['n_features']}f", cfg["mode"]],
        "conclusion": conclusion,
        "teacher": teacher_info,
    }


def write_notes(exp_dir: str, run_json: Dict[str, Any], cfg: Dict[str, Any],
                log_rel: str, eval_protocol: str, command: str) -> None:
    rj = run_json
    lines = [f"# Run {rj['run_id']}", "",
             f"- **created_at:** {rj['created_at']}",
             f"- **owner:** {rj['owner_agent']}",
             f"- **status:** {rj['status']}",
             f"- **objective:** {rj['objective']}", "",
             "## What was run", "",
             f"- architecture: `{cfg['arch']}`; mode: `{cfg['mode']}`; features: {cfg['n_features']}f"
             f" (hic_col={cfg.get('hic_col') if int(cfg['n_features']) == 10 else 'none'})",
             f"- cell: {cfg['cell']}, data_csv: `{cfg['data_csv']}` (sha256 `{rj['dataset']['version_or_hash']}`)",
             f"- split: train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
             f"- selected_cols: {cfg['selected_cols']}",
             f"- geometry: seq_len={cfg['seq_len']} label_len={cfg['label_len']} pred_len={cfg['pred_len']}",
             f"- arch_hyperparams: `{json.dumps(cfg.get('arch_hparams', {}), default=str)}`",
             f"- optimizer: AdamW lr={cfg['lr']} weight_decay={cfg['weight_decay']} "
             f"schedule={cfg['lr_schedule']} grad_clip={cfg['grad_clip']}; batch_size={cfg['batch_size']} "
             f"epochs={cfg['epochs']} patience={cfg['patience']} min_delta={cfg['min_delta']} seed={cfg['seed']}",
             f"- device: {rj['hardware'].get('device')} ({rj['hardware'].get('device_name', '')})",
             f"- code: commit {rj['code'].get('git_commit')} branch {rj['code'].get('branch')} dirty={rj['code'].get('dirty')}",
             f"- command: `{command}`",
             f"- log: `{log_rel}`", "",
             "## Eval protocol", "", eval_protocol, ""]
    hist = rj.get("history") or []
    if hist:
        keys = ["epoch", "train_kl", "val_kl", "val_spearman", "epoch_sec", "ms_per_step"]
        lines += ["## Training history", "",
                  "| epoch | train KL | val KL | val Spearman | epoch sec | ms/step |",
                  "|---|---|---|---|---|---|"]
        for h in hist[:400]:
            lines.append(
                f"| {h.get('epoch')} | {_f(h.get('train_kl'))} | {_f(h.get('val_kl'), 5)} | "
                f"{_f(h.get('val_spearman'), 4)} | {_f(h.get('epoch_sec'), 1)} | {_f(h.get('ms_per_step'), 1)} |")
        if len(hist) > 400:
            lines.append(f"| ... | ({len(hist) - 400} more epochs in run.json / metrics.json) | | | | |")
        lines.append("")
    m = rj.get("metrics") or {}
    if m:
        lines += ["## Final metrics", "", "```json", json.dumps(m, indent=2, default=str), "```", ""]
    lines += ["## Artifacts", "", "```json", json.dumps(rj.get("artifacts", {}), indent=2, default=str), "```", ""]
    lines += ["## Notes / caveats", "", cfg.get("notes") or "(none)", "",
              "## Conclusion", "", rj.get("conclusion") or "(pending)", ""]
    with open(os.path.join(exp_dir, "notes.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _f(v: Any, nd: int = 5) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return "nan"


def write_record(exp_dir: str, run_json: Dict[str, Any], cfg: Dict[str, Any],
                 log_rel: str, eval_protocol: str, command: str) -> None:
    os.makedirs(os.path.join(exp_dir, "config"), exist_ok=True)
    write_json(os.path.join(exp_dir, "run.json"), run_json)
    write_json(os.path.join(exp_dir, "config", "resolved_config.json"), jsonable(cfg))
    with open(os.path.join(exp_dir, "config", "command.txt"), "w") as f:
        f.write(command + "\n")
    write_notes(exp_dir, run_json, cfg, log_rel, eval_protocol, command)
