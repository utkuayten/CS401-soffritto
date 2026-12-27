#!/usr/bin/env python
"""5-fold chromosome cross-validation for the Soffritto full-chromosome BiLSTM (Option 2.3).

* The 20 training chromosomes (1..22 except 6 and 9) are split into 5 folds of 4 chromosomes
  (greedy balance by row count, deterministic).
* Fold f trains a fresh Soffritto BiLSTM (hidden 64 / layers 4, chunk 32, lr 1e-3, wd 0.01,
  200 epochs cap / patience 30) on the 16 non-held-out training chromosomes; the feature
  scaler is fit on those 16 chromosomes ONLY.  val = chr6 (global val; allowed for early
  stopping / selection, never trained), test = chr9 (never trained).  Best-val chr6
  checkpoint; val chr6 + test chr9 evaluated at the end of the fold.
* The 5 fold models' probability predictions on chr6 / chr9 are ensembled (prob_avg and
  logp_avg; protocol chosen on val chr6 only) and evaluated on val chr6 + test chr9.

Also supports ``--ensemble_glob`` to ensemble the predictions of several fold runs (e.g.
two seeds) without retraining.  ``--resume`` skips folds that already have metrics.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch

from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import (Logger, environment_info, git_info, mem_stats, now_iso,
                                         select_device, set_seed, system_memory_info)
from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, HIC_COL_CHOICES,
                                             build_full_chrom_arrays, feature_cols)
from transofritto.multiarch_hic.metrics import compute_metrics_from_logp
from transofritto.multiarch_hic.models import build_soffritto, count_params
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import (TrainingDiverged, evaluate_soffritto_full_chrom,
                                                   load_model_state, save_checkpoint,
                                                   train_one_epoch_soffritto)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json


# ---------------------------------------------------------------------------
def make_folds(train_chroms: List[int], lengths: Dict[int, int], n_folds: int = 5) -> List[List[int]]:
    """Greedy balance: assign chromosomes (largest first) to the fold with fewest rows."""
    order = sorted(train_chroms, key=lambda c: (-lengths[c], c))
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    load = [0] * n_folds
    for c in order:
        j = int(np.argmin(load))
        folds[j].append(c)
        load[j] += lengths[c]
    return [sorted(f) for f in folds]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--prefix", type=str, default=None, help="default az_cv5_soffritto_{nf}f_s{seed}")
    p.add_argument("--runs_root", type=str, default=str(ARCHZOO_RUNS_DIR))
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="smoke only")
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--ensemble_glob", type=str, default=None,
                   help="skip training; ensemble fold dirs matching this glob into run_id")
    p.add_argument("--run_id", type=str, default=None, help="ensemble output run id (with --ensemble_glob)")
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
def train_fold(cfg: Dict[str, Any], fold: int, fold_chroms: List[int], fold_train: List[int],
               device: torch.device, log: Logger, command: str) -> Dict[str, Any]:
    run_dir = cfg["fold_dirs"][fold]
    exp_dir = os.path.join(cfg["exp_root"], cfg["fold_run_ids"][fold])
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")
    flog = Logger(log_path, prefix=f"[cv5_f{fold}]")
    t_start = time.time()
    set_seed(cfg["seed"])
    arrays, data_meta = build_full_chrom_arrays(
        cfg["data_csv"], n_features=cfg["n_features"], hic_col=cfg.get("hic_col") or DEFAULT_HIC_COL,
        train_chroms=fold_train, val_chroms=cfg["val_chroms"], test_chroms=cfg["test_chroms"],
        teacher_scaling="standard")
    flog(f"fold {fold}: held-out {fold_chroms}; fold-train {fold_train}; rows train="
         f"{ {c: int(v['X'].shape[0]) for c, v in arrays['train'].items()} }")
    hp = cfg["arch_hparams"]
    model = build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                            num_layers=hp["num_layers"]).to(device)
    params = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    tcfg = {"batch_size": cfg["batch_size"], "max_chunks_per_epoch": cfg["max_chunks_per_epoch"],
            "grad_clip": cfg["grad_clip"], "log_every": cfg["log_every"]}
    val_chrom = int(cfg["val_chroms"][0])
    best_val, best_epoch, bad, epochs_run = float("inf"), -1, 0, 0
    best_state = None
    history = []
    for epoch in range(cfg["epochs"]):
        tr = train_one_epoch_soffritto(model, arrays["train"], opt, device, tcfg, flog, epoch,
                                       seed=cfg["seed"] + 1000 * fold)
        val = evaluate_soffritto_full_chrom(model, {val_chrom: arrays["val"][val_chrom]}, device,
                                            compute_metrics=False)
        val_kl = float(val["kl"])
        if not np.isfinite(val_kl):
            raise TrainingDiverged(f"non-finite val KL fold {fold} epoch {epoch + 1}")
        epochs_run = epoch + 1
        if val_kl < best_val - cfg["min_delta"]:
            best_val, best_epoch, bad = val_kl, epochs_run, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        ms = mem_stats(device)
        history.append({"epoch": epochs_run, "train_kl": tr["train_kl"], "val_kl": val_kl,
                        "best_val_kl": best_val, "best_epoch": best_epoch,
                        "epoch_sec": tr["epoch_sec"], "steps": tr["steps"],
                        "mem_mps_driver_mb": ms.get("mps_driver_mb"), "mem_rss_mb": ms.get("rss_mb")})
        flog(f"epoch {epochs_run}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={val_kl:.5f} "
             f"best={best_val:.5f}@{best_epoch} ep_sec={tr['epoch_sec']:.1f}")
        if bad >= cfg["patience"]:
            flog(f"early stop at epoch {epochs_run}")
            break
    best_path = os.path.join(run_dir, "best_model.pt")
    eval_model = build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                 num_layers=hp["num_layers"]).to(device)
    eval_model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    eval_model.eval()
    save_checkpoint(best_path, eval_model, cfg, {"fold": fold, "epoch": best_epoch, "val_kl": best_val})
    # reload strictly and evaluate val (full metrics) + test once
    payload = load_model_state(best_path)
    eval_model.load_state_dict(payload["model_state_dict"], strict=True)
    eval_model.eval()

    def _full(split: str):
        per, logps, ys, idxs = {}, [], [], []
        kl_sum, n = 0.0, 0
        for c in sorted(arrays[split].keys()):
            ev = evaluate_soffritto_full_chrom(eval_model, {c: arrays[split][c]}, device,
                                               compute_metrics=True)
            per[str(int(c))] = {"rows": ev["n_rows"], "metrics": ev["metrics"],
                                "window_matched_kl": ev["window_matched_metrics"]["KL_batchmean_rows"]}
            logps.append(ev["logp"]); ys.append(ev["y"]); idxs.append(arrays[split][c]["row_idx"])
            kl_sum += ev["metrics"]["KL_batchmean_rows"] * ev["n_rows"]; n += ev["n_rows"]
        lp = np.concatenate(logps); yy = np.concatenate(ys)
        mm = compute_metrics_from_logp(lp, yy)
        mm["KL_batchmean_rows"] = float(kl_sum / n)
        return {"metrics": mm, "per_chrom": per, "logp": lp, "y": yy, "row_idx": np.concatenate(idxs)}

    ve = _full("val"); te = _full("test")
    rd = abs(float(ve["metrics"]["KL_batchmean_rows"]) - best_val)
    duration = time.time() - t_start
    np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"),
                        val_logp=ve["logp"], val_y=ve["y"].astype(np.float32),
                        val_row_indices=ve["row_idx"], test_logp=te["logp"],
                        test_y=te["y"].astype(np.float32), test_row_indices=te["row_idx"])
    cap_binding = bool(epochs_run >= cfg["epochs"])
    final = {"best_val_kl": best_val, "best_epoch": best_epoch, "epochs_run": epochs_run,
             "epochs_cap": cfg["epochs"], "cap_binding": cap_binding,
             "val": ve["metrics"], "val_per_chrom": ve["per_chrom"],
             "val_reload_check_abs_delta": rd, "test": te["metrics"], "test_per_chrom": te["per_chrom"],
             "fold": fold, "held_out_chroms": fold_chroms, "fold_train_chroms": fold_train}
    flog(f"TEST (once) fold {fold} @ep{best_epoch}: KL={te['metrics']['KL']:.5f} Sp={te['metrics']['SpearmanR']:.4f} "
         f"| val KL={ve['metrics']['KL']:.5f} (reload delta {rd:.2e})")
    params_d = count_params(eval_model)
    metrics_json = {"final": final, "history": history, "duration_seconds": duration,
                    "run_id": cfg["fold_run_ids"][fold], "arch": "soffritto_cv5_fold", "fold": fold,
                    "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"]}
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
    write_json(os.path.join(run_dir, "run_meta.json"),
               {"run_id": cfg["fold_run_ids"][fold], "fold": fold, "held_out_chroms": fold_chroms,
                "fold_train_chroms": fold_train, "seed": cfg["seed"], "epochs_run": epochs_run,
                "best_epoch": best_epoch, "best_val_kl": best_val, "cap_binding": cap_binding,
                "val_kl": ve["metrics"]["KL"], "test_kl": te["metrics"]["KL"],
                "duration_seconds": duration, "params": params_d, "device": str(device), "command": command})
    hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                "peak_memory": f"peak RSS {max((h.get('mem_rss_mb') or 0) for h in history):.0f} MB; "
                               f"peak mps_driver {max((h.get('mem_mps_driver_mb') or 0) for h in history):.0f} MB",
                "system_memory": system_memory_info()}
    if not cfg["no_record"]:
        env = environment_info(device); env["created_at"] = now_iso(); env["system_memory"] = system_memory_info()
        git = git_info()
        concl = (f"5-fold chrom CV fold {fold} (held-out {fold_chroms}, trained on {len(fold_train)} chroms): "
                 f"val chr6 KL {ve['metrics']['KL']:.5f} (best {best_val:.5f}@ep{best_epoch}, {epochs_run} ep), "
                 f"test chr9 KL {te['metrics']['KL']:.5f}")
        write_experiment_record(
            exp_dir, run_dir, run_id=cfg["fold_run_ids"][fold], created_at=env["created_at"],
            objective=f"Soffritto 5-fold chromosome CV — fold {fold} (held-out train chroms {fold_chroms})",
            status="completed",
            model_info={"name": f"soffritto_cv5_fold{fold}(enc_in={cfg['n_features']})", **params_d,
                        "arch_hparams": hp},
            dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": data_meta["csv_sha256"],
                     "split": f"fold_train={fold_train} (held_out={fold_chroms}) val={cfg['val_chroms']} "
                              f"test={cfg['test_chroms']}", "rows": data_meta["csv_rows"],
                     "n_features": cfg["n_features"], "hic_col": cfg["hic_col"]},
            seed=cfg["seed"], code={"git_commit": git.get("git_commit"), "branch": git.get("branch"),
                                    "dirty": git.get("dirty"),
                                    "entrypoint": "transofritto/archzoo_hic/cv5_soffritto.py"},
            environment=env, hyperparameters={**cfg, "fold": fold, "held_out_chroms": fold_chroms,
                                              "fold_train_chroms": fold_train},
            metrics=metrics_json, eval_protocol="fold scaler fit on fold-train chroms only; select/early-stop on "
            "val chr6; test chr9 once at fold end",
            artifacts={"checkpoints": [best_path], "predictions": os.path.join(run_dir, "test_predictions.npz"),
                       "reports": [os.path.join(run_dir, "metrics.json")], "log": log_path},
            hardware=hardware, duration_seconds=duration,
            tags=list(cfg.get("tags") or []) + ["H1", "soffritto", "cv5", f"fold{fold}", f"{cfg['n_features']}f"],
            conclusion=concl, notes=cfg.get("notes") or "", command=command, history=history)
    return {"fold": fold, "val_kl": ve["metrics"]["KL"], "test_kl": te["metrics"]["KL"],
            "best_val_kl": best_val, "best_epoch": best_epoch, "epochs_run": epochs_run,
            "cap_binding": cap_binding, "duration_seconds": duration}


# ---------------------------------------------------------------------------
def norm_logp(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True); z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def ensemble_arrays(logps: List[np.ndarray], protocol: str) -> np.ndarray:
    st = np.stack([norm_logp(l) for l in logps], axis=0)
    if protocol == "prob_avg":
        p = np.exp(st).mean(axis=0); p /= p.sum(axis=-1, keepdims=True)
        return np.log(np.clip(p, 1e-300, None))
    return norm_logp(st.mean(axis=0))


def ensemble_runs(dirs: List[str], out_dir: str, out_id: str, cfg: Dict[str, Any], log: Logger,
                  members: Optional[str] = None, command: str = "") -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    val_l, test_l, val_y, test_y = [], [], None, None
    names = []
    for d in dirs:
        f = os.path.join(d, "test_predictions.npz")
        if not os.path.exists(f):
            log(f"ensemble: skip {d} (no test_predictions.npz)")
            continue
        z = np.load(f)
        val_l.append(z["val_logp"]); test_l.append(z["test_logp"])
        val_y = z["val_y"].astype(np.float64); test_y = z["test_y"].astype(np.float64)
        names.append(os.path.basename(d))
    assert len(val_l) >= 1, "no ensemble members"
    res: Dict[str, Any] = {"members": names, "n_members": len(names)}
    out_preds = {}
    for split, L, y in (("val", val_l, val_y), ("test", test_l, test_y)):
        res[split] = {"n_rows": int(len(y))}
        singles = []
        for l in L:
            mm = compute_metrics_from_logp(norm_logp(l), y)
            singles.append(mm["KL"])
        res[split]["singles_kl"] = [float(v) for v in singles]
        res[split]["single_mean_kl"] = float(np.mean(singles))
        res[split]["single_sd_kl"] = float(np.std(singles, ddof=1)) if len(singles) > 1 else 0.0
        for proto in ("prob_avg", "logp_avg"):
            e = ensemble_arrays(L, proto)
            mm = compute_metrics_from_logp(e, y)
            mm["KL_batchmean_rows"] = mm["KL"]
            res[split][proto] = mm
            out_preds[f"{split}_{proto}_logp"] = e.astype(np.float32)
    # protocol choice by val chr6 only
    proto = "prob_avg" if res["val"]["prob_avg"]["KL"] <= res["val"]["logp_avg"]["KL"] else "logp_avg"
    res["selected_protocol_by_val"] = proto
    res["val_selected"] = res["val"][proto]; res["test_selected"] = res["test"][proto]
    log(f"ensemble {out_id} over {names}: val single mean {res['val']['single_mean_kl']:.5f} -> "
        f"prob_avg {res['val']['prob_avg']['KL']:.5f} / logp_avg {res['val']['logp_avg']['KL']:.5f} "
        f"(val-selected {proto}); TEST single mean {res['test']['single_mean_kl']:.5f} -> "
        f"prob_avg {res['test']['prob_avg']['KL']:.5f} / logp_avg {res['test']['logp_avg']['KL']:.5f}")
    np.savez_compressed(os.path.join(out_dir, "predictions_all_protocols.npz"),
                        val_prob_avg_logp=out_preds["val_prob_avg_logp"], val_logp_avg_logp=out_preds["val_logp_avg_logp"],
                        val_y=val_y.astype(np.float32),
                        test_prob_avg_logp=out_preds["test_prob_avg_logp"],
                        test_logp_avg_logp=out_preds["test_logp_avg_logp"], test_y=test_y.astype(np.float32))
    # primary test_predictions.npz = val-selected protocol (for the offline ensembler)
    np.savez_compressed(os.path.join(out_dir, "test_predictions.npz"),
                        val_logp=out_preds[f"val_{proto}_logp"], val_y=val_y.astype(np.float32),
                        test_logp=out_preds[f"test_{proto}_logp"], test_y=test_y.astype(np.float32))
    metrics_json = {"run_id": out_id, "arch": "soffritto_cv5_ensemble", "ensemble": res,
                    "n_features": cfg.get("n_features"), "seed": cfg.get("seed"),
                    "members": members or names, "created_at": now_iso()}
    write_json(os.path.join(out_dir, "metrics.json"), metrics_json)
    if not cfg.get("no_record", False):
        exp_dir = os.path.join(cfg["exp_root"], out_id)
        write_experiment_record(
            exp_dir, out_dir, run_id=out_id, created_at=now_iso(),
            objective=f"5-fold chromosome CV ensemble ({len(names)} fold models) by probability averaging "
                      f"(protocol chosen on val chr6)",
            status="completed",
            model_info={"name": f"soffritto_cv5_ensemble({len(names)} members)",
                        "members": members or names, "protocol_by_val": proto},
            dataset={"name": os.path.basename(cfg.get("data_csv", "")), "split": "val=chr6 test=chr9"},
            seed=cfg.get("seed", 42),
            code={"git_commit": git_info().get("git_commit"), "branch": git_info().get("branch"),
                  "dirty": git_info().get("dirty"), "entrypoint": "transofritto/archzoo_hic/cv5_soffritto.py"},
            environment={"created_at": now_iso(), "python": sys.version.split()[0], "torch": torch.__version__},
            hyperparameters={"protocols": ["prob_avg", "logp_avg"], "selected_protocol_by_val": proto},
            metrics=metrics_json, eval_protocol="fold scalers; select on val chr6; test chr9 once",
            artifacts={"reports": [os.path.join(out_dir, "metrics.json")],
                       "predictions": os.path.join(out_dir, "predictions_all_protocols.npz")},
            hardware={"device": cfg.get("device", "auto")}, duration_seconds=None,
            tags=["H1", "soffritto", "cv5", "ensemble"], conclusion=(
                f"val chr6 {res['val_selected']['KL']:.5f} (selected {proto}); test chr9 "
                f"{res['test_selected']['KL']:.5f}"), notes="", command=command)
    return res


def main(argv=None) -> int:
    a = parse_args(argv)
    nf = int(a.n_features); seed = int(a.seed)
    prefix = a.prefix or f"az_cv5_soffritto_{nf}f_s{seed}"
    cfg: Dict[str, Any] = {
        "cell": a.cell, "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "selected_cols": feature_cols(nf, a.hic_col),
        "arch": "soffritto", "arch_hparams": {"hidden_dim": int(a.hidden_dim), "num_layers": int(a.num_layers)},
        "batch_size": int(a.batch_size), "lr": float(a.lr), "weight_decay": float(a.weight_decay),
        "grad_clip": float(a.grad_clip), "epochs": int(a.epochs), "patience": int(a.patience),
        "min_delta": float(a.min_delta), "n_folds": int(a.n_folds),
        "val_chroms": [int(c) for c in a.val_chroms], "test_chroms": [int(c) for c in a.test_chroms],
        "seed": seed, "device": a.device, "log_every": int(a.log_every),
        "max_chunks_per_epoch": a.max_chunks_per_epoch, "runs_root": a.runs_root,
        "exp_root": a.exp_root, "no_record": bool(a.no_record), "notes": a.notes,
        "tags": list(a.tags or []), "prefix": prefix,
    }
    device = select_device(a.device)
    os.makedirs(a.runs_root, exist_ok=True)
    driver_log = Logger(os.path.join(a.runs_root, f"_{prefix}_driver.log"), prefix=f"[cv5_{nf}f_s{seed}]")
    command = format_command()

    # -------- ensemble-only mode --------
    if a.ensemble_glob:
        out_id = a.run_id or f"{prefix}_ens"
        out_dir = os.path.join(a.runs_root, out_id)
        dirs = sorted(glob.glob(a.ensemble_glob))
        log = Logger(os.path.join(out_dir, "ensemble.log"), prefix=f"[{out_id}]") if os.path.isdir(out_dir) or True else driver_log
        os.makedirs(out_dir, exist_ok=True)
        res = ensemble_runs(dirs, out_dir, out_id, cfg, log, members=a.ensemble_glob, command=command)
        print(json.dumps({"out_id": out_id, "val_selected": res["val_selected"]["KL"],
                          "test_selected": res["test_selected"]["KL"],
                          "protocol": res["selected_protocol_by_val"]}, indent=2))
        return 0

    # -------- fold assignment --------
    csv = cfg["data_csv"]
    import pandas as pd
    chrom_col = pd.read_csv(csv, usecols=["chrom"])["chrom"].to_numpy()
    lengths = {int(c): int((chrom_col == c).sum()) for c in a.train_chroms}
    folds = make_folds([int(c) for c in a.train_chroms], lengths, cfg["n_folds"])
    cfg["folds"] = folds
    cfg["fold_run_ids"] = [f"{prefix}_fold{f}" for f in range(cfg["n_folds"])]
    cfg["fold_dirs"] = [os.path.join(a.runs_root, rid) for rid in cfg["fold_run_ids"]]
    write_json(os.path.join(a.runs_root, f"{prefix}_folds.json"),
               {"prefix": prefix, "folds": folds, "fold_row_counts": [int(sum(lengths[c] for c in f)) for f in folds],
                "fold_run_ids": cfg["fold_run_ids"], "seed": seed, "cfg": {k: v for k, v in cfg.items() if k != "folds"}})
    driver_log(f"folds (held-out train chroms): {folds}; row counts {[sum(lengths[c] for c in f) for f in folds]}")

    fold_results = []
    for f in range(cfg["n_folds"]):
        rid = cfg["fold_run_ids"][f]
        mpath = os.path.join(cfg["fold_dirs"][f], "metrics.json")
        if a.resume and os.path.exists(mpath):
            mm = json.load(open(mpath))
            driver_log(f"fold {f}: resume from existing {mpath}")
            fold_results.append({"fold": f, "val_kl": mm["final"]["val"]["KL"], "test_kl": mm["final"]["test"]["KL"],
                                 "best_val_kl": mm["final"]["best_val_kl"], "best_epoch": mm["final"]["best_epoch"],
                                 "epochs_run": mm["final"]["epochs_run"], "cap_binding": mm["final"]["cap_binding"],
                                 "duration_seconds": mm.get("duration_seconds")})
            continue
        fold_train = [int(c) for c in a.train_chroms if int(c) not in folds[f]]
        try:
            fr = train_fold(cfg, f, folds[f], fold_train, device, driver_log, command)
        except Exception as e:  # noqa: BLE001
            import traceback
            driver_log(f"fold {f} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            print(f"[result] status=failed fold={f} error={type(e).__name__}: {e}")
            return 1
        fold_results.append(fr)
        driver_log(f"fold {f} done: val {fr['val_kl']:.5f} test {fr['test_kl']:.5f} best_ep {fr['best_epoch']} "
                    f"({fr['epochs_run']} ep, cap_binding={fr['cap_binding']}, {fr['duration_seconds']:.0f}s)")

    # -------- ensemble of the fold models --------
    out_id = f"{prefix}_ens"
    out_dir = os.path.join(a.runs_root, out_id)
    os.makedirs(out_dir, exist_ok=True)
    ens_log = Logger(os.path.join(out_dir, "ensemble.log"), prefix=f"[{out_id}]")
    ens = ensemble_runs(cfg["fold_dirs"], out_dir, out_id, cfg, ens_log, command=command)
    ens["fold_results"] = fold_results
    write_json(os.path.join(out_dir, "metrics.json"), {"run_id": out_id, "arch": "soffritto_cv5_ensemble",
                                                       "ensemble": ens, "n_features": nf, "seed": seed,
                                                       "created_at": now_iso()})
    driver_log(f"CV5 ensemble {out_id}: val {ens['val_selected']['KL']:.5f} test {ens['test_selected']['KL']:.5f} "
               f"(protocol {ens['selected_protocol_by_val']}); per-fold val {[round(r['val_kl'], 5) for r in fold_results]} "
               f"test {[round(r['test_kl'], 5) for r in fold_results]}")
    print(json.dumps({"prefix": prefix, "fold_results": fold_results,
                      "ensemble_val": ens["val_selected"]["KL"], "ensemble_test": ens["test_selected"]["KL"],
                      "protocol": ens["selected_protocol_by_val"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
