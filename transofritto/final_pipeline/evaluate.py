#!/usr/bin/env python
"""Standalone reproducible evaluation for final_pipeline runs.

Rebuilds the protocol data + scalers from the config (and asserts they equal the scalers
recorded at training time), strict-loads the checkpoint, recomputes full-coverage metrics on
val (and test when the run was a final run) and asserts that the recomputed KL / Spearman
equal the values saved in ``metrics.json`` (|delta| <= 1e-9).  Works for every family
(soffritto | stack | timemixer) and every protocol (intra | loclo | loco).

Usage::

    PYTHONPATH=repo python -m transofritto.final_pipeline.evaluate --run_dir <run dir>
    PYTHONPATH=repo python -m transofritto.final_pipeline.evaluate --run_dir <run dir> --arm ema0.9999 \
        --save_preds /tmp/preds.npz
    PYTHONPATH=repo python -m transofritto.final_pipeline.evaluate --ckpt <best_model.pt> \
        --config <config.json> --saved_metrics <metrics.json> --arm raw
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import numpy as np
import torch

from transofritto.hic_hybrid.exp import select_device

from .cells import DEFAULT_HIC_COL
from .core import evaluate_split, prepare_stack_inputs, prepare_tensors
from .data import build_protocol_data
from .models import build_model
from .teachers import load_frozen_teacher, resolve_teacher, teacher_logp_for_data

TOL = 1e-9


def arm_checkpoint(run_dir: str, arm: str) -> str:
    return os.path.join(run_dir, "best_model.pt" if arm == "raw" else f"{arm}_best_model.pt")


def evaluate_run(run_dir: Optional[str] = None, ckpt: Optional[str] = None, config: Optional[str] = None,
                 saved_metrics: Optional[str] = None, arm: Optional[str] = None,
                 splits: str = "auto", save_preds: Optional[str] = None, device: Optional[str] = "auto",
                 verbose: bool = True) -> Dict[str, Any]:
    if run_dir is not None:
        config = config or os.path.join(run_dir, "config.json")
        saved_metrics = saved_metrics or os.path.join(run_dir, "metrics.json")
        with open(saved_metrics) as f:
            sm = json.load(f)
        arm = arm or sm.get("final", {}).get("primary_arm", "raw") or "raw"
        ckpt = ckpt or arm_checkpoint(run_dir, arm)
    if config is None or ckpt is None:
        raise ValueError("provide --run_dir or both --ckpt and --config")
    with open(config) as f:
        cfg = json.load(f)
    if saved_metrics is None and run_dir is None:
        cand = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "metrics.json")
        saved_metrics = cand if os.path.isfile(cand) else None
    sm = None
    saved_arm = None
    if saved_metrics and os.path.isfile(saved_metrics):
        with open(saved_metrics) as f:
            sm = json.load(f)
        arm = arm or sm.get("final", {}).get("primary_arm", "raw") or "raw"
        saved_arm = sm.get("final", {}).get("arms", {}).get(arm)
    arm = arm or "raw"
    family = cfg["family"]
    nf = int(cfg["n_features"])
    dev = select_device(device)

    want_test = (splits in ("test", "both")) or (splits == "auto" and saved_arm is not None and "test" in saved_arm)
    data = build_protocol_data(cfg["protocol"], cell=cfg["cell"], fold=cfg.get("fold"), n_features=nf,
                               hic_col=(cfg.get("hic_col") or DEFAULT_HIC_COL), include_test=want_test)
    meta = data["meta"]
    checks: Dict[str, Any] = {"run_id": cfg["run_id"], "arm": arm, "family": family,
                              "protocol_tag": meta["tag"], "ckpt": ckpt}
    # ---- 1) data / scaler reconstruction check ----
    if sm is not None:
        sd = sm.get("data", {})
        if sd:
            for k in ("scaler_x", "scaler_t"):
                if sd[k]["mean"] != meta[k]["mean"] or [round(v, 12) for v in sd[k]["scale"]] != [round(v, 12) for v in meta[k]["scale"]]:
                    raise AssertionError(f"rebuilt {k} differs from the saved scaler")
            for k in ("train_keys", "val_keys"):
                if sd[k] != meta[k]:
                    raise AssertionError(f"rebuilt {k} differs from saved")
            if sd["rows"]["train"] != meta["rows"]["train"] or sd["rows"]["val"] != meta["rows"]["val"]:
                raise AssertionError("rebuilt row counts differ from saved")
            if want_test and sd["rows"].get("test") != meta["rows"].get("test"):
                raise AssertionError("rebuilt test rows differ from saved")
            checks["data_rebuild_check"] = "ok" if (sd["data_id"] == meta["data_id"]) else "ok (val_only rebuild: test not rebuilt)"
    if cfg.get("val_only"):
        assert not data["splits"]["test"]
    # ---- 2) model + strict load ----
    model = build_model(family, nf, cfg["model_config"]).to(dev)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    # ---- 3) inputs ----
    if family == "stack":
        desc = resolve_teacher(meta)
        teacher, tinfo = load_frozen_teacher(desc, dev)
        tlogp = teacher_logp_for_data(data, teacher, tinfo, dev)
        keys = ["val"] + (["test"] if want_test else [])
        stack_in = prepare_stack_inputs(data["splits"], tlogp, nf, keys=keys)
        val_in, test_in = stack_in["val"], stack_in.get("test", {})
    else:
        tens = prepare_tensors(data["splits"], keys=("val", "test"))
        val_in, test_in = tens["val"], tens["test"]
    eval_kw = {"eval_len": int(cfg.get("eval_len") or 1024)}
    out: Dict[str, Any] = {}
    preds: Dict[str, Any] = {}
    for split_name, split_in in (("val", val_in), ("test", test_in)):
        if not split_in:
            continue
        if splits in ("val", "test") and split_name != splits:
            continue
        ev = evaluate_split(family, model, split_in, dev, compute_metrics=True, **eval_kw)
        m = ev["metrics"]
        rec: Dict[str, Any] = {"metrics": m, "per_key": {k: {"rows": v["rows"], "KL": v["metrics"]["KL"]} for k, v in ev["per_key"].items()},
                               "n_rows": ev["n_rows"]}
        if saved_arm is not None and split_name in saved_arm:
            for k in ("KL_batchmean_rows", "KL", "SpearmanR"):
                d = abs(float(m[k]) - float(saved_arm[split_name][k]))
                rec[f"delta_{k}"] = d
                if d > TOL:
                    raise AssertionError(f"{split_name} {k} recomputed differs from saved by {d:.3e} > {TOL}")
            rec["assert_vs_saved"] = "PASS"
            # cross-check saved prediction arrays (if present)
            rdir = os.path.dirname(os.path.abspath(ckpt))
            npz_path = os.path.join(rdir, "predictions.npz")
            if os.path.isfile(npz_path):
                z = np.load(npz_path)
                k_lp = f"{arm}_{split_name}_logp"
                if k_lp in z.files:
                    md = float(np.max(np.abs(z[k_lp].astype(np.float64) - ev["logp"].astype(np.float64))))
                    rec["max_abs_diff_saved_logp"] = md
                    if md > 1e-6:
                        raise AssertionError(f"saved predictions differ from recomputed by {md:.3e}")
        elif saved_arm is not None:
            rec["assert_vs_saved"] = "not in saved metrics (skipped)"
        preds[f"{split_name}_logp"] = ev["logp"]
        preds[f"{split_name}_y"] = ev["y"].astype(np.float32)
        preds[f"{split_name}_row_indices"] = ev["row_idx"]
        out[split_name] = rec
        if verbose:
            print(f"[evaluate] {cfg['run_id']} arm={arm} {split_name}: KL={m['KL']:.6f} "
                  f"KL_batchmean_rows={m['KL_batchmean_rows']:.6f} Sp={m['SpearmanR']:.4f}"
                  + (f" | vs saved: dKL={rec.get('delta_KL_batchmean_rows', float('nan')):.2e} "
                     f"{rec.get('assert_vs_saved', '')}" if "delta_KL_batchmean_rows" in rec else ""), flush=True)
    checks["splits"] = out
    checks["pass"] = bool(all(v.get("assert_vs_saved") in ("PASS", "not in saved metrics (skipped)")
                               for v in out.values()))
    if save_preds:
        os.makedirs(os.path.dirname(os.path.abspath(save_preds)), exist_ok=True)
        np.savez_compressed(save_preds, **preds)
        checks["saved_preds"] = save_preds
    return checks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", type=str, default=None)
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--saved_metrics", type=str, default=None)
    p.add_argument("--arm", type=str, default=None)
    p.add_argument("--split", type=str, default="auto", choices=["auto", "val", "test", "both"])
    p.add_argument("--save_preds", "--save-preds", dest="save_preds", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_json", type=str, default=None)
    a = p.parse_args(argv)
    res = evaluate_run(run_dir=a.run_dir, ckpt=a.ckpt, config=a.config, saved_metrics=a.saved_metrics,
                       arm=a.arm, splits=a.split, save_preds=a.save_preds, device=a.device)
    print(f"[evaluate] pass={res['pass']}")
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(res, f, indent=2, default=str)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
