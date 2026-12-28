#!/usr/bin/env python
"""Build ``transofritto/release/WEIGHTS_MANIFEST.json`` (+ README) for released checkpoints.

For every run directory given (or matched by a glob) the manifest lists each saved arm's
checkpoint with sha256, size, config, protocol, metrics (val / test KL), git commit and data id.
``--copy`` also snapshots the checkpoints into ``transofritto/release/weights/<run_id>/`` so the
release folder is self-contained; each weight can then be re-scored with
``python -m transofritto.final_pipeline.evaluate --ckpt <file> --config <run dir>/config.json``.

Examples::

    python -m transofritto.final_pipeline.make_manifest --runs "runs/final_pipeline/h1/*" --copy
    python -m transofritto.final_pipeline.make_manifest --runs runs/final_pipeline/h1/stack_9f_conv_s42
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

from transofritto.archzoo_hic.record import jsonable, write_json
from transofritto.hic_hybrid.data import file_sha256
from transofritto.hic_hybrid.exp import git_info, now_iso

from .paths import PROJECT_DIR, RELEASE_DIR, WEIGHTS_DIR

MANIFEST = RELEASE_DIR / "WEIGHTS_MANIFEST.json"
README = RELEASE_DIR / "WEIGHTS_MANIFEST.md"


def _arm_file(arm: str) -> str:
    return "best_model.pt" if arm == "raw" else f"{arm}_best_model.pt"


def collect_run(run_dir: str, copy: bool = False) -> List[Dict[str, Any]]:
    run_dir = os.path.abspath(run_dir.rstrip("/"))
    cfg_p, met_p = os.path.join(run_dir, "config.json"), os.path.join(run_dir, "metrics.json")
    if not (os.path.isfile(cfg_p) and os.path.isfile(met_p)):
        return []
    with open(cfg_p) as f:
        cfg = json.load(f)
    with open(met_p) as f:
        met = json.load(f)
    meta_p = os.path.join(run_dir, "run_meta.json")
    rmeta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    git = rmeta.get("git", {})
    entries = []
    arms = met.get("final", {}).get("arms", {})
    for arm, fa in arms.items():
        ck = os.path.join(run_dir, _arm_file(arm))
        if not os.path.isfile(ck):
            continue
        e: Dict[str, Any] = {
            "run_id": cfg["run_id"], "arm": arm, "family": cfg["family"],
            "protocol": cfg["protocol"], "protocol_tag": cfg["protocol_tag"], "cell": cfg["cell"],
            "fold": cfg.get("fold"), "n_features": cfg["n_features"], "hic_col": cfg.get("hic_col"),
            "seed": cfg["seed"], "model_config": cfg["model_config"], "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"], "epochs_cap": cfg["epochs"], "patience": cfg["patience"],
            "stopping": {"epochs_run": met["final"]["epochs_run"], "stop_reason": met["final"].get("stop_reason"),
                         "cap_binding": met["final"]["cap_binding"]},
            "ema_decays": cfg.get("ema_decays"), "swa_windows": cfg.get("swa_windows"),
            "checkpoint": os.path.relpath(ck, str(PROJECT_DIR)),
            "sha256": file_sha256(ck), "bytes": os.path.getsize(ck),
            "params_total": met.get("model", {}).get("params_total"),
            "best_epoch": fa.get("best_epoch"), "val_kl": fa["val"]["KL"], "val_spearman": fa["val"].get("SpearmanR"),
            "test_kl": (fa.get("test") or {}).get("KL"), "test_spearman": (fa.get("test") or {}).get("SpearmanR"),
            "val_reload_check_abs_delta": fa.get("val_reload_check_abs_delta"),
            "data_id": met.get("data", {}).get("data_id"),
            "git_commit": git.get("git_commit"), "created_at": rmeta.get("created_at"),
            "run_dir": os.path.relpath(run_dir, str(PROJECT_DIR)),
        }
        if copy:
            dst_dir = os.path.join(str(WEIGHTS_DIR), cfg["run_id"])
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, _arm_file(arm))
            if not os.path.isfile(dst) or file_sha256(dst) != e["sha256"]:
                shutil.copyfile(ck, dst)
            shutil.copyfile(cfg_p, os.path.join(dst_dir, "config.json"))
            e["release_path"] = os.path.relpath(dst, str(PROJECT_DIR))
        entries.append(e)
    return entries


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run dirs or glob patterns")
    p.add_argument("--copy", action="store_true", help="copy checkpoints into release/weights/<run_id>/")
    p.add_argument("--reset", action="store_true", help="discard existing manifest entries")
    p.add_argument("--remove", action="store_true", help="remove the listed runs from the manifest")
    a = p.parse_args(argv)
    dirs: List[str] = []
    for pat in a.runs:
        hits = sorted(glob.glob(pat))
        dirs += [h for h in hits if os.path.isdir(h)] if hits else ([pat] if os.path.isdir(pat) else [])
    dirs = list(dict.fromkeys(dirs))
    if not dirs:
        print("[manifest] no run dirs matched")
        return 1
    old: Dict[str, Any] = {}
    if MANIFEST.is_file() and not a.reset:
        old = json.load(open(MANIFEST))
    entries: Dict[str, Dict[str, Any]] = {f"{e['run_id']}::{e['arm']}": e for e in old.get("entries", [])}
    new_keys = set()
    for d in dirs:
        es = collect_run(d, copy=a.copy)
        if not es:
            print(f"[manifest] skip (no config/metrics/checkpoints): {d}")
        for e in es:
            k = f"{e['run_id']}::{e['arm']}"
            new_keys.add(k)
            if a.remove:
                entries.pop(k, None)
            else:
                entries[k] = e
        if es:
            print(f"[manifest] {os.path.basename(d)}: {len(es)} arm checkpoint(s)")
    man = {"updated_at": now_iso(), "git_commit": git_info().get("git_commit"),
           "description": "Released checkpoints of the Transofritto Hi-C project. Every entry is a "
                          "best-val checkpoint saved by transofritto/final_pipeline/train.py; re-score with "
                          "`python -m transofritto.final_pipeline.evaluate --ckpt <checkpoint> --config <config.json>` "
                          "(recomputes protocol data + scalers, strict-loads the weights and asserts the metrics vs "
                          "the run's metrics.json). val KL = selection split (chr6 / LOCLO aggregate), test KL = "
                          "chr9 (or LOCLO held-out chr9 / LOCO fold) evaluated once. Lower is better.",
           "metric": "KL(q||p) = F.kl_div(logp, y, reduction='batchmean') full-coverage",
           "entries": [entries[k] for k in sorted(entries)]}
    write_json(str(MANIFEST), jsonable(man))
    # human-readable README
    L = ["# Weights manifest", "",
         f"Updated {man['updated_at']} · git `{man['git_commit']}` · machine-readable: `WEIGHTS_MANIFEST.json`", "",
         man["description"], "",
         "| run_id | arm | family | protocol | nf | seed | val KL | test KL | best ep | fold | params | sha256 | release path |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in man["entries"]:
        L.append(f"| {e['run_id']} | {e['arm']} | {e['family']} | {e['protocol_tag']} | {e['n_features']} | {e['seed']} | "
                 f"{e['val_kl']:.5f} | " + (f"{e['test_kl']:.5f}" if e.get('test_kl') is not None else "—") +
                 f" | {e.get('best_epoch')} | {e.get('fold') if e.get('fold') is not None else '—'} | {e.get('params_total')} | "
                 f"`{e['sha256'][:16]}` | {('`' + e['release_path'] + '`') if e.get('release_path') else '—'} |")
    with open(str(README), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"[manifest] {len(man['entries'])} entries -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
