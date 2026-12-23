#!/usr/bin/env python
"""Validation-only tuning of Autoformer on H1 (val chr6 KL only — test chr9 is never built).

The Autoformer defaults inherited from the PatchTST parser (dropout 0.2474, lr 4.894e-4)
were shown in the seed-42 suite to diverge / produce a pathological eval-mode output (see
README §10).  This script runs a small set of candidate configurations under the exact same
honest protocol and data geometry as the suite (seq_len 32, label_len 16, pred_len 1,
enc_in 9/10, train chr1-22 excl. 6/9, train-only scaler, selection on val chr6 KL) and
records each trial's val-KL curve.  **No test split is built or evaluated** (`test_chroms=[]`),
so no tuning decision can depend on chr9.

Outputs: ``<out_dir>/<trial_id>/metrics_val_only.json``,
``<out_dir>/trials_summary.json`` and ``<out_dir>/TRIALS.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch

from transofritto.hic_hybrid.data import DEFAULT_TRAIN_CHROMS, DEFAULT_VAL_CHROMS
from transofritto.hic_hybrid.exp import Logger, set_seed
from transofritto.multiarch_hic.config import COND_DEFAULTS
from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, DEFAULT_LABEL_LEN,
                                             DEFAULT_PRED_LEN, DEFAULT_SEQ_LEN,
                                             build_window_data, build_window_loaders)
from transofritto.multiarch_hic.models import (build_window_model, count_params,
                                                materialize_window_model)
from transofritto.multiarch_hic.paths import MULTIARCH_RUNS_DIR, default_data_csv
from transofritto.multiarch_hic.run_common import (evaluate_windowed, train_one_epoch_windowed)

TUNE_DIR = MULTIARCH_RUNS_DIR / "_tune_autoformer"

# Common non-searched Autoformer settings (kept from the repo parser defaults / official code)
_BASE = {"n_heads": 8, "e_layers": 2, "d_layers": 1, "embed_type": 1, "embed": "timeF",
         "freq": "w", "activation": "gelu"}

# Candidate configurations (val chr6 only).  T01 = stable "official-like" baseline:
# larger model (d_model 128), small dropout, Autoformer's own factor=1, lr 1e-4.
TRIALS: List[Dict[str, Any]] = [
    {"id": "t01_d128_ff1024_ma25_f1_do05_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t02_d128_ff1024_ma25_f1_do00_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.0, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t03_d64_ff1024_ma25_f1_do05_lr1e4", "n_features": 10, "d_model": 64, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t04_d128_ff1024_ma25_f1_do05_lr2e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    {"id": "t05_d128_ff1024_ma5_f1_do05_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 5, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t06_d128_ff1024_ma25_f5_do05_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 5, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t07_d128_ff1024_ma25_f1_do10_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.10, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    {"id": "t08_d128_ff2048_ma25_f1_do05_lr1e4", "n_features": 10, "d_model": 128, "d_ff": 2048,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3},
    # ---- refinement round around t04 (best of round 1: d128, d_ff 1024, ma25, f1, do 0.05, lr 2e-4) ----
    {"id": "u01_d128_ff1024_ma25_f1_do05_lr3e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 3e-4, "weight_decay": 5.55477304e-3},
    {"id": "u02_d128_ff1024_ma25_f1_do05_lr4e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 4e-4, "weight_decay": 5.55477304e-3},
    {"id": "u03_d128_ff1024_ma25_f1_do00_lr2e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.0, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    {"id": "u04_d128_ff1024_ma25_f5_do05_lr2e4", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 5, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    {"id": "u05_d64_ff1024_ma25_f1_do05_lr2e4", "n_features": 10, "d_model": 64, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    {"id": "u06_d128_ff2048_ma25_f1_do05_lr2e4", "n_features": 10, "d_model": 128, "d_ff": 2048,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    # ---- round 3: official Autoformer drops the positional embedding (embed_type=0 ->
    #      DataEmbedding_wo_pos); the repo parser default embed_type=1 adds one ----
    {"id": "v01_d128_ff1024_ma25_f1_do05_lr2e4_embed0", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3, "embed_type": 0},
    {"id": "v02_d128_ff1024_ma25_f1_do05_lr1e4_embed0", "n_features": 10, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3, "embed_type": 0},
    # ---- confirmation of the round-1/2 winner (t04 config) on 9f plain ----
    {"id": "c01_t04_d128_ff1024_ma25_f1_do05_lr2e4_9f", "n_features": 9, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 2e-4, "weight_decay": 5.55477304e-3},
    # ---- confirmation of the second candidate (v02 config: embed_type 0, lr 1e-4) on 9f plain ----
    {"id": "c02_v02config_embed0_lr1e4_9f", "n_features": 9, "d_model": 128, "d_ff": 1024,
     "moving_avg": 25, "factor": 1, "dropout": 0.05, "lr": 1e-4, "weight_decay": 5.55477304e-3, "embed_type": 0},
    # ---- round 4: the earlier stable diagnostic config (d64, factor 5, dropout 0, repo lr
    #      4.894e-4) got val 0.1642@8 on 9f plain in _diag; check it on 10f plain ----
    {"id": "d03_d64_ff1024_ma25_f5_do00_lr4p89e4_embed1", "n_features": 10, "d_model": 64, "d_ff": 1024,
     "moving_avg": 25, "factor": 5, "dropout": 0.0, "lr": 4.894470598e-4, "weight_decay": 5.55477304e-3},
]
TRIAL_KEYS = ["n_features", "d_model", "d_ff", "moving_avg", "factor", "dropout", "lr", "weight_decay"]
HP_KEYS = ["d_model", "n_heads", "e_layers", "d_layers", "d_ff", "moving_avg", "factor",
           "dropout", "embed_type", "embed", "freq", "activation"]


def trial_hparams(trial: Dict[str, Any]) -> Dict[str, Any]:
    hp = dict(_BASE)
    for k in HP_KEYS:
        if k in trial:
            hp[k] = trial[k]
    return hp


def run_trial(trial: Dict[str, Any], args, device: torch.device, cache: Dict[int, Any]) -> Dict[str, Any]:
    nf = int(trial.get("n_features", 10))
    if nf not in cache:
        ds, meta = build_window_data(
            default_data_csv("H1"), n_features=nf, hic_col=DEFAULT_HIC_COL,
            train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=list(DEFAULT_VAL_CHROMS),
            test_chroms=[],   # never build/evaluate test chr9 during tuning
            seq_len=DEFAULT_SEQ_LEN, label_len=DEFAULT_LABEL_LEN, pred_len=DEFAULT_PRED_LEN)
        loaders = build_window_loaders(ds, batch_size=args.batch_size, num_workers=0, seed=42)
        cache[nf] = (ds, loaders, meta)
    ds, loaders, meta = cache[nf]
    hp = trial_hparams(trial)
    set_seed(args.seed)
    model = build_window_model("autoformer", nf, "plain", arch_hparams=hp, cond_hparams=COND_DEFAULTS)
    materialize_window_model(model, ds["train"], device, n_items=2)
    model.to(device)
    params = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(trial["lr"]), weight_decay=float(trial["weight_decay"]))
    cfg = {"batch_size": int(args.batch_size), "lr": float(trial["lr"]),
           "weight_decay": float(trial["weight_decay"]), "grad_clip": 1.0,
           "max_steps_per_epoch": None, "log_every": 0, "lr_schedule": "constant",
           "epochs": int(args.epochs)}
    log = Logger(None)
    history: List[Dict[str, Any]] = []
    best_val, best_epoch, bad = float("inf"), -1, 0
    diverged = False
    t0 = time.time()
    for epoch in range(args.epochs):
        tr = train_one_epoch_windowed(model, loaders["train"], opt, None, False, device, cfg, log, epoch)
        val = evaluate_windowed(model, loaders["val"], device, compute_metrics=False)
        val_kl = float(val["kl"])
        history.append({"epoch": epoch + 1, "train_kl": float(tr["train_kl"]), "val_kl": val_kl,
                        "epoch_sec": round(float(tr["epoch_sec"]), 2),
                        "ms_per_step": round(float(tr["ms_per_step"]), 1)})
        improved = val_kl < (best_val - args.min_delta)
        if improved:
            best_val, best_epoch, bad = val_kl, epoch + 1, 0
        else:
            bad += 1
        print(f"[{trial['id']}] ep {epoch+1:3d}/{args.epochs} train={tr['train_kl']:.4f} val={val_kl:.5f} "
              f"best={best_val:.5f}@{best_epoch} ({tr['epoch_sec']:.1f}s/ep)", flush=True)
        if (not torch.isfinite(torch.tensor(val_kl))) or val_kl > 50.0 or tr["train_kl"] > 50.0:
            diverged = True
            print(f"[{trial['id']}] DIVERGED at epoch {epoch+1} (train={tr['train_kl']:.3g} val={val_kl:.3g}) -- stop", flush=True)
            break
        if bad >= args.patience:
            print(f"[{trial['id']}] early stop at epoch {epoch+1} (patience {args.patience})", flush=True)
            break
    dur = time.time() - t0
    max_train = max(h["train_kl"] for h in history)
    res = {
        "trial_id": trial["id"], "val_only": True, "test_evaluated": False,
        "n_features": nf, "config": {**trial_hparams(trial), "lr": trial["lr"],
                                     "weight_decay": trial["weight_decay"], "batch_size": args.batch_size,
                                     "epochs_cap": args.epochs, "patience": args.patience,
                                     "seed": args.seed, "mode": "plain", "test_chroms": []},
        "params_trainable": params["params_trainable"],
        "best_val_kl": best_val, "best_epoch": best_epoch, "epochs_run": len(history),
        "cap_binding": bool(len(history) >= args.epochs), "best_epoch_is_last": bool(best_epoch == len(history)),
        "diverged": diverged, "max_train_kl": max_train, "final_train_kl": history[-1]["train_kl"],
        "duration_seconds": round(dur, 1), "val_history": history,
    }
    out_dir = os.path.join(args.out_dir, trial["id"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics_val_only.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def _row(r: Dict[str, Any]) -> str:
    c = r["config"]
    return (f"| {r['trial_id']} | {r['n_features']} | {c['d_model']} | {c['d_ff']} | {c['moving_avg']} | {c['factor']} | "
            f"{c['dropout']} | {c['lr']:.0e} | {c['weight_decay']:.4f} | "
            f"**{r['best_val_kl']:.5f}** | {r['best_epoch']} | {r['epochs_run']}/{c['epochs_cap']} | "
            f"{r['max_train_kl']:.3f} | {r['diverged']} | {r['duration_seconds']/60:.1f} |")


def write_summary(out_dir: str) -> None:
    trials = []
    for tid in sorted(os.listdir(out_dir)):
        p = os.path.join(out_dir, tid, "metrics_val_only.json")
        if os.path.isfile(p):
            trials.append(json.load(open(p)))
    trials.sort(key=lambda r: (r["n_features"], r["best_val_kl"]))
    with open(os.path.join(out_dir, "trials_summary.json"), "w") as f:
        json.dump({"val_only": True, "test_evaluated": False, "trials": trials}, f, indent=2)
    L = ["# Autoformer validation-only tuning (H1, val chr6 KL only — test chr9 never built/evaluated)", "",
         "| trial_id | nf | d_model | d_ff | moving_avg | factor | dropout | lr | wd | best val KL | best ep | epochs run | max train KL | diverged | min |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in trials:
        L.append(_row(r))
    L += ["", "All trials: plain mode, batch 128, constant LR, seed 42, train chroms 1–22\\{6,9}, val chr6 only, "
          "no test split built (`test_chroms=[]`). Selection metric = val chr6 KL (KLDivLoss batchmean).", ""]
    with open(os.path.join(out_dir, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", nargs="+", default=["all"], help="trial ids or 'all' (built-in list) or JSON file path")
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="mps", choices=["mps", "cpu"])
    p.add_argument("--out_dir", type=str, default=str(TUNE_DIR))
    p.add_argument("--resume", action="store_true", help="skip trials whose metrics_val_only.json exists")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(a.device)

    # trial definitions: built-in list, or a JSON file, or quick CLI "(trial|10f/9f)" specs
    if len(a.trials) == 1 and os.path.isfile(a.trials[0]):
        trials = json.load(open(a.trials[0]))
    elif a.trials == ["all"]:
        trials = [dict(t) for t in TRIALS]
    else:
        # ids may refer to built-in trials, or be a JSON string of a trial dict
        by_id = {t["id"]: t for t in TRIALS}
        trials = []
        for spec in a.trials:
            if spec in by_id:
                trials.append(dict(by_id[spec]))
            elif os.path.isfile(spec):
                trials.extend(json.load(open(spec)))
            else:
                trials.append(json.loads(spec))
    cache: Dict[int, Any] = {}
    for trial in trials:
        out_dir = os.path.join(a.out_dir, trial["id"])
        if a.resume and os.path.isfile(os.path.join(out_dir, "metrics_val_only.json")):
            print(f"[skip] {trial['id']} (already done)", flush=True)
            continue
        print(f"[trial] {trial['id']} config={trial_hparams(trial)} lr={trial['lr']} wd={trial['weight_decay']} "
              f"nf={trial.get('n_features', 10)}", flush=True)
        res = run_trial(trial, a, device, cache)
        print(f"[trial done] {res['trial_id']} best_val={res['best_val_kl']:.5f}@{res['best_epoch']} "
              f"run={res['epochs_run']} diverged={res['diverged']} ({res['duration_seconds']:.0f}s)", flush=True)
        write_summary(a.out_dir)
    write_summary(a.out_dir)
    print(f"[tune] summary: {os.path.join(a.out_dir, 'TRIALS.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
