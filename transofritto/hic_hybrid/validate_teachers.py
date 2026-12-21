#!/usr/bin/env python
"""Validate the published Soffritto intra-cell-line teacher checkpoints on chr9.

For every cell line:
  * load ``<cell>_intra_cell_line_model.pth`` + ``*_hyperparameters.json`` strictly into
    ``SoffrittoTeacher`` (nn.LSTM(9, hidden, layers, bidirectional) -> Linear(2h,16) -> LogSoftmax);
  * run a full-chromosome forward on chr9 (same protocol as Soffritto prediction: the whole
    chromosome in genomic order, batch=1);
  * compute KL / MAE / MSE / Spearman / Wasserstein / KS against target_1..target_16;
  * compare two input preprocessings: ``standard`` (StandardScaler fit on train chroms
    1-22 except 6/9, as in Soffritto training) and ``raw`` (unscaled CSV values).

Outputs: ``<project>/runs/teacher_validation/teacher_validation_report.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
import torch

from transofritto.hic_hybrid.data import (DEFAULT_TRAIN_CHROMS, SOFFRITTO_TEACHER_COLS,
                                          TARGET_COLS, apply_scaler, fit_scaler)
from transofritto.hic_hybrid.exp import compute_metrics_from_logp, now_ts
from transofritto.hic_hybrid.model import load_teacher
from transofritto.hic_hybrid.paths import (DOWNLOADS_TEACHERS_DIR, PROJECT_RUNS_DIR,
                                           REPO_DATA_DIR, TEACHERS_DIR, TEACHER_REGISTRY)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def teacher_predict_full_chrom(teacher, x: np.ndarray, device: torch.device) -> np.ndarray:
    """Full-chromosome forward, batch=1, genomic order (Soffritto prediction protocol)."""
    xb = torch.from_numpy(x.astype(np.float32))[None].to(device)
    logp = teacher(xb)[0]
    return logp.float().cpu().numpy()


def build_jobs(extra: List[str] = None) -> List[Dict[str, object]]:
    jobs: List[Dict[str, object]] = []
    for cell, reg in TEACHER_REGISTRY.items():
        jobs.append({"name": f"{cell}_intra", "cell": cell, "ckpt": reg["ckpt"],
                     "hidden": reg["hidden"], "layers": reg["layers"], "role": "own-cell test (chr9)"})
    # reference: H1 left-out teacher and H9 left-out teacher on their own left-out cell
    for cell in ("H1", "H9"):
        base = DOWNLOADS_TEACHERS_DIR / f"{cell}_left_out_model.pth"
        hp = DOWNLOADS_TEACHERS_DIR / f"{cell}_left_out_model_hyperparameters.json"
        if base.is_file() and hp.is_file():
            with open(hp) as f:
                h = json.load(f)
            jobs.append({"name": f"{cell}_left_out_ref", "cell": cell, "ckpt": str(base),
                         "hidden": h["hidden_size"], "layers": h["num_layers"],
                         "role": "LOCLO reference (not used for training)"})
    # H1 intra recovered from git history (kept in runs/teacher_validation as provenance copy)
    alt = PROJECT_RUNS_DIR / "teacher_validation" / "H1_intra_cell_line_model.pth"
    if alt.is_file():
        jobs.append({"name": "H1_intra_git_provenance_copy", "cell": "H1", "ckpt": str(alt),
                     "hidden": 64, "layers": 4, "role": "identical copy of data/teachers H1 ckpt (hash check)"})
    return jobs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    p.add_argument("--test_chrom", type=int, default=9)
    p.add_argument("--out_dir", type=str, default=os.path.join(str(PROJECT_RUNS_DIR), "teacher_validation"))
    p.add_argument("--data_csv_template", type=str, default=None,
                   help="Optional template with {cell}, e.g. <project>/data/{cell}_genomic_hic.csv "
                        "(default: repo/transofritto/data/{cell}_genomic.csv)")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(a.device)
    print(f"[{now_ts()}] teacher validation device={device} test_chrom={a.test_chrom}")

    jobs = build_jobs()
    report: Dict[str, object] = {"generated_at": now_ts(), "device": str(device),
                                 "test_chrom": a.test_chrom, "train_chroms": DEFAULT_TRAIN_CHROMS,
                                 "teacher_cols": SOFFRITTO_TEACHER_COLS, "results": []}
    df_cache: Dict[str, pd.DataFrame] = {}
    for job in jobs:
        cell = str(job["cell"])
        csv_path = (a.data_csv_template.format(cell=cell) if a.data_csv_template
                    else str(REPO_DATA_DIR / f"{cell}_genomic.csv"))
        if cell not in df_cache:
            df_cache[cell] = pd.read_csv(csv_path)
        df = df_cache[cell]
        tr = df[df["chrom"].isin(DEFAULT_TRAIN_CHROMS)]
        te = df[df["chrom"] == a.test_chrom]
        scaler = fit_scaler(tr[SOFFRITTO_TEACHER_COLS].to_numpy(np.float64))
        X_std = apply_scaler(te[SOFFRITTO_TEACHER_COLS].to_numpy(np.float64), scaler)
        X_raw = te[SOFFRITTO_TEACHER_COLS].to_numpy(np.float32)
        y = te[TARGET_COLS].to_numpy(np.float64)

        entry: Dict[str, object] = {"name": job["name"], "cell": cell, "role": job["role"],
                                    "ckpt": job["ckpt"], "data_csv": csv_path,
                                    "test_chrom_rows": int(len(te)), "status": "ok"}
        try:
            t0 = time.time()
            teacher, info = load_teacher(job["ckpt"], job["hidden"], job["layers"], device=device)
            entry.update({"hidden": info["hidden_dim"], "layers": info["num_layers"],
                          "n_params": info["n_params"], "strict_load": True,
                          "ckpt_sha256": sha256_file(job["ckpt"]),
                          "hparams_json": info["hparams_json"],
                          "hp_json_values": info["hp_json_values"]})
            for mode, X in (("standard", X_std), ("raw", X_raw)):
                t1 = time.time()
                logp = teacher_predict_full_chrom(teacher, X, device)
                m = compute_metrics_from_logp(logp, y)
                m["sec"] = round(time.time() - t1, 2)
                m["logp_finite"] = bool(np.isfinite(logp).all())
                entry[mode] = m
            entry["load_sec"] = round(t1 - t0, 2)
            sm, rm = entry["standard"], entry["raw"]
            print(f"[{now_ts()}] {job['name']:28s} h={info['hidden_dim']:3d} L={info['num_layers']} "
                  f"standard KL={sm['KL']:.4f} Sp={sm['SpearmanR']:.4f} MAE={sm['MAE']:.5f} | "
                  f"raw KL={rm['KL']:.4f} Sp={rm['SpearmanR']:.4f}")
        except Exception as e:  # noqa: BLE001
            entry["status"] = "failed"
            entry["error"] = f"{type(e).__name__}: {e}"
            print(f"[{now_ts()}] {job['name']}: FAILED {entry['error']}")
        report["results"].append(entry)

    out_json = os.path.join(a.out_dir, "teacher_validation_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # markdown summary
    lines = [f"# Teacher validation report (chr{a.test_chrom} test, {report['generated_at']})", "",
             "Inputs: 9 Soffritto features in fixed order. `standard` = z-scored with train-chrom",
             "(1-22 except 6/9) mean/std; `raw` = unscaled CSV values. Full-chromosome forward (batch=1).",
             "", "| teacher | cell | hidden/layers | input | KL | MAE | MSE | Spearman | Wasserstein | KS |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in report["results"]:
        if e.get("status") != "ok":
            lines.append(f"| {e['name']} | {e['cell']} | - | - | FAILED: {e.get('error')} | | | | | |")
            continue
        for mode in ("standard", "raw"):
            m = e[mode]
            lines.append(f"| {e['name']} | {e['cell']} | {e['hidden']}/{e['layers']} | {mode} | "
                         f"{m['KL']:.4f} | {m['MAE']:.5f} | {m['MSE']:.6f} | {m['SpearmanR']:.4f} | "
                         f"{m['Wasserstein']:.4f} | {m['KSstat']:.4f} |")
    lines += ["", "Reproduce: `python -m transofritto.hic_hybrid.validate_teachers --device cpu`", ""]
    with open(os.path.join(a.out_dir, "teacher_validation_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[{now_ts()}] wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
