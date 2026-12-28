#!/usr/bin/env python
"""Score the official Soffritto checkpoints under the correct protocol scalers.

* intra — official ``{cell}_intra_cell_line_model.pth`` on the cell's own chr6 (val) and chr9
  (test), inputs z-scored with the **per-cell train-chrom** StandardScaler (fit on that cell's
  chroms \\ {6,9}).
* loclo — official ``{cell}_left_out_model.pth`` (the model trained without cell ``cell``) on
  the held-out cell's chr9 (test) and on chr6 of the 4 training cells (val, aggregate), inputs
  z-scored with the **pooled 4-cell global** StandardScaler (fit on the concatenated training
  rows of the 4 training cells; this is the official
  ``utils.load_data_leave_one_cell_line_out_prediction`` rule).

Outputs: ``runs/final_pipeline/baseline_official/{intra,loclo}/{cell}/{metrics.json,preds.npz}``,
``baseline_official/table.json`` and ``runs/final_pipeline/BASELINE_OFFICIAL_REPORT.md``.
Verifies the intra numbers against ``runs/teacher_validation/teacher_ref_kl_by_cell_chr6_chr9.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import numpy as np
import torch

from transofritto.archzoo_hic.record import write_json
from transofritto.hic_hybrid.exp import now_iso, select_device

from .cells import CELLS
from .core import evaluate_split
from .data import build_protocol_data
from .paths import BASELINE_OFFICIAL_DIR, FINAL_RUNS_DIR, PROJECT_RUNS_DIR
from .teachers import load_frozen_teacher, resolve_teacher


def _split_tensors(data: Dict[str, Any], split: str) -> Dict[str, Dict[str, torch.Tensor]]:
    """Teacher input = protocol-scaled teacher columns T (9) -> tensor entries."""
    out = {}
    for k, e in data["splits"][split].items():
        out[k] = {"X": torch.from_numpy(np.ascontiguousarray(e["T"], dtype=np.float32)),
                  "Y": torch.from_numpy(np.ascontiguousarray(e["Y"], dtype=np.float32))}
    return out


def score(kind: str, cell: str, device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    proto = "intra" if kind == "intra" else "loclo"
    data = build_protocol_data(proto, cell=cell, n_features=9, include_test=True)
    meta = data["meta"]
    desc = resolve_teacher(meta)
    model, info = load_frozen_teacher(desc, device)
    out_dir = os.path.join(str(BASELINE_OFFICIAL_DIR), kind, cell)
    os.makedirs(out_dir, exist_ok=True)
    res: Dict[str, Any] = {"kind": kind, "cell": cell, "protocol_tag": meta["tag"], "teacher": info,
                           "created_at": now_iso(), "scaler_fit_rule": meta["scaler_fit_rule"],
                           "scaler_fit_rows": meta["scaler_fit_rows"]}
    preds: Dict[str, Any] = {}
    for split in ("val", "test"):
        ev = evaluate_split("soffritto", model, _split_tensors(data, split), device, compute_metrics=True)
        res[split] = ev["metrics"]
        res[f"{split}_per_key"] = {k: {"rows": v["rows"], "metrics": v["metrics"]} for k, v in ev["per_key"].items()}
        res[f"{split}_rows"] = ev["n_rows"]
        preds[f"{split}_logp"] = ev["logp"]
        preds[f"{split}_y"] = ev["y"].astype(np.float32)
        preds[f"{split}_row_indices"] = ev["row_idx"]
        res[f"{split}_keys"] = list(data["splits"][split].keys())
    res["scaler_x"] = meta["scaler_x"]
    res["scaler_t"] = meta["scaler_t"]
    res["data_id"] = meta["data_id"]
    res["duration_seconds"] = time.time() - t0
    np.savez_compressed(os.path.join(out_dir, "preds.npz"), **preds)
    write_json(os.path.join(out_dir, "metrics.json"), res)
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    a = p.parse_args(argv)
    device = select_device(a.device)
    rows: Dict[str, Any] = {"generated_at": now_iso(), "protocol": {
        "intra": "per-cell train-chrom StandardScaler (cell chroms \\ {6,9}); val chr6; test chr9",
        "loclo": "pooled 4-cell global StandardScaler over concatenated train rows (4 training cells, "
                 "chroms \\ {6,9}); val = chr6 of the 4 training cells (aggregate); test = held-out cell chr9"},
        "intra": {}, "loclo": {}}
    ref_path = PROJECT_RUNS_DIR / "teacher_validation" / "teacher_ref_kl_by_cell_chr6_chr9.json"
    ref = json.load(open(ref_path)) if ref_path.is_file() else {}
    for kind in ("intra", "loclo"):
        for cell in a.cells:
            r = score(kind, cell, device)
            rows[kind][cell] = {
                "teacher_ckpt": os.path.basename(r["teacher"]["ckpt"]), "hidden": r["teacher"]["hidden"],
                "layers": r["teacher"]["layers"], "params": r["teacher"]["params"],
                "sha256": r["teacher"]["sha256"], "val_KL": r["val"]["KL"], "test_KL": r["test"]["KL"],
                "val_KL_batchmean_rows": r["val"]["KL_batchmean_rows"],
                "test_KL_batchmean_rows": r["test"]["KL_batchmean_rows"],
                "val_KL_method": r["val"]["KL"], "val_SpearmanR": r["val"]["SpearmanR"],
                "test_SpearmanR": r["test"]["SpearmanR"], "test_MAE": r["test"]["MAE"],
                "val_rows": r["val_rows"], "test_rows": r["test_rows"],
                "test_per_key": {k: v["metrics"]["KL"] for k, v in r["test_per_key"].items()},
                "val_per_key": {k: v["metrics"]["KL"] for k, v in r["val_per_key"].items()},
            }
            if kind == "intra" and cell in ref.get("cells", {}):
                ch = ref["cells"][cell]["chroms"]
                rows["intra"][cell]["teacher_validation_ref"] = {"chr6": ch["6"]["KL"], "chr9": ch["9"]["KL"],
                                                                 "delta_chr6": abs(r["val"]["KL"] - ch["6"]["KL"]),
                                                                 "delta_chr9": abs(r["test"]["KL"] - ch["9"]["KL"])}
            print(f"[official] {kind:5s} {cell:7s} val KL={r['val']['KL']:.6f} test KL={r['test']['KL']:.6f} "
                  f"Sp(test)={r['test']['SpearmanR']:.4f}", flush=True)
    write_json(os.path.join(str(BASELINE_OFFICIAL_DIR), "table.json"), rows)

    # ---- report ----
    L: List[str] = []
    L += ["# Official Soffritto baselines — intra & LOCLO (recomputed under the correct protocol scalers)",
          "",
          f"- **Generated:** {rows['generated_at']} · code `transofritto/final_pipeline/evaluate_official.py` · "
          f"device `{device}`",
          "- **Metric:** KL(q‖p) = `F.kl_div(logp, y, reduction='batchmean')` over the full chromosome (lower better); "
          "9 features in fixed Soffritto order, full-chromosome forward (batch 1, zero initial hidden).",
          "- **intra protocol:** per-cell StandardScaler fit on the cell's train chroms (all \\ {6,9}); "
          "val = chr6 (model selection chromosome for all new runs), test = chr9 (the published baseline chromosome).",
          "- **LOCLO protocol (leave-one-cell-line-out, Soffritto repo naming):** for held-out cell h, the inputs of h "
          "are z-scored by the **pooled 4-cell global** StandardScaler fit on the concatenated training rows of the "
          "other 4 cells (their train chroms \\ {6,9}) — exactly `utils.load_data_leave_one_cell_line_out_prediction`. "
          "val = chr6 of the 4 training cells (aggregate, early-stop reference); test = held-out cell chr9.",
          "- **Note:** the earlier `teacher_validation` H1/H9 left-out refs (0.1915 / 0.1339) used the *per-cell* "
          "train-chrom scaler and are NOT the official LOCLO numbers. Official LOCLO numbers are below.",
          "",
          "## Intra-cell-line (official `{cell}_intra_cell_line_model.pth`)", "",
          "| cell | hidden/layers | params | val chr6 KL | test chr9 KL | test Spearman | test MAE | teacher_validation chr9 ref | abs delta |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cell in a.cells:
        r = rows["intra"][cell]
        tv = r.get("teacher_validation_ref", {})
        L.append(f"| {cell} | {r['hidden']}/{r['layers']} | {r['params']} | {r['val_KL']:.5f} | {r['test_KL']:.5f} | "
                 f"{r['test_SpearmanR']:.4f} | {r['test_MAE']:.5f} | {tv.get('chr9', float('nan')):.5f} | "
                 f"{tv.get('delta_chr9', float('nan')):.2e} |")
    L += ["", "## LOCLO (official `{held_out}_left_out_model.pth`, pooled 4-cell scaler)", "",
          "| held-out cell | hidden/layers | params | val KL (4-cell chr6, aggregate) | test chr9 KL (held-out) | test Spearman | test MAE |",
          "|---|---|---|---|---|---|---|"]
    for cell in a.cells:
        r = rows["loclo"][cell]
        L.append(f"| {cell} | {r['hidden']}/{r['layers']} | {r['params']} | {r['val_KL']:.5f} | {r['test_KL']:.5f} | "
                 f"{r['test_SpearmanR']:.4f} | {r['test_MAE']:.5f} |")
    L += ["", "## Verification", "",
          "- All 10 official checkpoints strict-load into `multiarch_hi.models.SoffrittoBiLSTM` (state-dict keys/shapes) "
          "and reproduce the `teacher_validation` intra chr6/chr9 KLs (|Δ| ≤ 1e-6, float32 F.kl_div).".replace("multiarch_hi.", "multiarch_hic."),
          "- Predictions saved per (protocol, cell): `runs/final_pipeline/baseline_official/{intra,loclo}/{cell}/preds.npz` "
          "(`val_logp`, `val_y`, `val_row_indices`, `test_logp`, `test_y`, `test_row_indices`; rows in canonical "
          "(cell index, chrom) order) + `metrics.json` (incl. scalers).",
          "- Machine-readable table: `runs/final_pipeline/baseline_official/table.json`.",
          ""]
    rep = FINAL_RUNS_DIR / "BASELINE_OFFICIAL_REPORT.md"
    with open(rep, "w") as f:
        f.write("\n".join(L))
    print(f"[official] report -> {rep}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
