#!/usr/bin/env python
"""Reference: frozen Soffritto teacher KL on chr6 (val) and chr9 (test) for every cell.

Protocol: full-chromosome forward (single sequence of all bins of the chromosome),
standardized 9-col input (train-chrom StandardScaler, same as hybrid `teacher_scaling=standard`),
KLDivLoss-like KL computed by exp.compute_metrics_from_logp.  This is the SAME protocol the
hybrid's val/test numbers use in the sense that both compare log-prob distributions against
the target_1..16 distributions (`KL_batchmean_rows`), but the teacher sees the whole
chromosome as one sequence while the hybrid sees seq_len=32 windows -> NOT identical inputs.
Writes runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO = "/Users/ozgun/ivmeX/Default Project/transofritto/repo"
sys.path.insert(0, REPO)
from transofritto.hic_hybrid.data import SOFFRITTO_TEACHER_COLS, TARGET_COLS, apply_scaler, fit_scaler
from transofritto.hic_hybrid.exp import compute_metrics_from_logp
from transofritto.hic_hybrid.model import load_teacher
from transofritto.hic_hybrid.paths import PROJECT_RUNS_DIR, REPO_DATA_DIR, TEACHER_REGISTRY


def teacher_logp_full(teacher, x, device):
    teacher.eval()
    with torch.no_grad():
        return teacher(torch.from_numpy(np.asarray(x, np.float32))[None].to(device))[0].cpu().numpy()


def main():
    device = torch.device("cpu")
    out = {"protocol": "full-chromosome forward, teacher_scaling=standard (train-chrom z-score), 9 cols in SOFFRITTO_TEACHER_COLS order",
           "cells": {}}
    for cell, reg in TEACHER_REGISTRY.items():
        df = pd.read_csv(REPO_DATA_DIR / f"{cell}_genomic.csv")
        chroms = sorted(df["chrom"].unique().tolist())
        train_chroms = [c for c in chroms if c not in (6, 9)]
        tr = df[df["chrom"].isin(train_chroms)]
        scaler = fit_scaler(tr[SOFFRITTO_TEACHER_COLS].to_numpy(np.float64))
        teacher, info = load_teacher(reg["ckpt"], reg["hidden"], reg["layers"], device=device)
        entry = {"ckpt": reg["ckpt"], "hidden": info["hidden_dim"], "layers": info["num_layers"],
                 "train_chroms": train_chroms, "chroms": {}}
        for chrom in (6, 9):
            te = df[df["chrom"] == chrom]
            X = apply_scaler(te[SOFFRITTO_TEACHER_COLS].to_numpy(np.float64), scaler)
            y = te[TARGET_COLS].to_numpy(np.float64)
            logp = teacher_logp_full(teacher, X, device)
            m = compute_metrics_from_logp(logp, y)
            entry["chroms"][str(chrom)] = {"rows": int(len(te)), "KL": float(m["KL"]),
                                           "KL_batchmean_rows": float(m.get("KL_batchmean_rows", m["KL"])),
                                           "SpearmanR": float(m["SpearmanR"]), "MAE": float(m["MAE"]),
                                           "Wasserstein": float(m["Wasserstein"]), "KSstat": float(m["KSstat"])}
            print(f"{cell:7s} chr{chrom} rows={len(te)} teacher KL={m['KL']:.5f} Sp={m['SpearmanR']:.4f} MAE={m['MAE']:.5f} KS={m['KSstat']:.4f}")
        out["cells"][cell] = entry
    p = os.path.join(str(PROJECT_RUNS_DIR), "teacher_validation", "teacher_ref_kl_by_cell_chr6_chr9.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", p)


if __name__ == "__main__":
    main()
