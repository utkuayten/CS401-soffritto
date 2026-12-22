#!/usr/bin/env python
"""Optuna TPE search for GATxSoffritto + HiC (10-feature H1), HONEST objective = val chr6 KL.

Test chr9 is never touched during the search: the objective is the best val-chr6 KL reached
during training (early stopping on val chr6). After the study, the best params are written to
best_config.json and a STUDY_SUMMARY.md; re-run the best config with the full default budget
via `train_gat_hic.py` to get the headline test number.

Usage:
  python optuna_tune_gat_hic.py --n_trials 20 --epochs 50 --patience 10 --min_delta 1e-4 \
      --out_dir runs/gat_hic/_optuna --storage runs/gat_hic/_optuna/gat_hic_h1_10f.db
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import optuna

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_gat_hic import BASE_COLS, GATHiCTrainer, find_project_root  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="H1")
    ap.add_argument("--n_features", type=int, default=10)
    ap.add_argument("--features_file", default=None)
    ap.add_argument("--labels_file", default=None)
    ap.add_argument("--val_chromosome", default="6")
    ap.add_argument("--test_chromosome", default="9")
    ap.add_argument("--n_trials", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=None, help="wall-clock budget in seconds (soft stop between trials)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42, help="training seed for every trial")
    ap.add_argument("--sampler_seed", type=int, default=7)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--storage", default=None)
    ap.add_argument("--study_name", default="gat_hic_h1_10f")
    args = ap.parse_args()

    project = find_project_root()
    out_dir = Path(args.out_dir) if args.out_dir else project / "runs" / "gat_hic" / "_optuna"
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = args.storage or str(out_dir / f"{args.study_name}.db")
    features_file = args.features_file or str(project / "data" / "gat_hic" / f"{args.cell}_features_hic.npz")
    labels_file = args.labels_file or str(project / "repo" / "GAT" / "data" / f"{args.cell}_labels.npz")
    selected_cols = BASE_COLS + (["HiC"] if args.n_features == 10 else [])

    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
    # sqlite + single process (MPS is a single device); no pruning (full val curve is short)
    study = optuna.create_study(
        study_name=args.study_name, storage=f"sqlite:///{storage}",
        sampler=sampler, direction="minimize", load_if_exists=False,
    )
    t_study = time.time()
    print(f"[optuna] study={args.study_name} storage={storage} n_trials={args.n_trials} "
          f"epochs={args.epochs} patience={args.patience} min_delta={args.min_delta} seed={args.seed}", flush=True)

    def objective(trial: optuna.Trial):
        gat_hidden = trial.suggest_categorical("gat_hidden", [4, 8, 16])
        gat_heads = trial.suggest_categorical("gat_heads", [1, 2, 4])
        lstm_hidden = trial.suggest_categorical("lstm_hidden", [32, 64, 96])
        lstm_layers = trial.suggest_categorical("lstm_layers", [1, 2, 3])
        dropout = trial.suggest_float("dropout", 0.0, 0.3)
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)
        # fixed: hop_list=(1,2,4), batch = full chrom, one step/epoch, grad_clip 1.0
        t0 = time.time()
        tr = GATHiCTrainer(
            cell=args.cell, features_file=features_file, labels_file=labels_file,
            train_chroms=[k for k in _chrom_keys(features_file) if k not in (args.val_chromosome, args.test_chromosome)],
            val_chromosome=args.val_chromosome, test_chromosome=args.test_chromosome,
            selected_cols=selected_cols, n_features_file=args.n_features,
            hop_list=(1, 2, 4), gat_hidden=gat_hidden, gat_heads=gat_heads,
            lstm_hidden=lstm_hidden, lstm_layers=lstm_layers, dropout=dropout,
            lr=lr, weight_decay=weight_decay, epochs=args.epochs, grad_clip=1.0,
            patience=args.patience, min_delta=args.min_delta, seed=args.seed,
            device=args.device, protocol="honest", gat_impl="auto",
            log=lambda *a, **k: None,
        )
        tr.fit()
        val_kl = float(tr.best_sel_kl)
        trial.set_user_attr("best_epoch", int(tr.best_epoch))
        trial.set_user_attr("epochs_run", int(tr.epochs_run))
        trial.set_user_attr("duration_sec", round(time.time() - t0, 1))
        trial.set_user_attr("final_train_kl", float(tr.history[-1]["train_kl"]))
        trial.set_user_attr("last_val_kl", float(tr.history[-1]["val_kl"]))
        print(f"[trial {trial.number:02d}] val_kl={val_kl:.5f} best_ep={tr.best_epoch} "
              f"run={tr.epochs_run} dur={time.time() - t0:.1f}s params="
              f"gh={gat_hidden} hd={gat_heads} lh={lstm_hidden} ll={lstm_layers} "
              f"do={dropout:.3f} lr={lr:.2e} wd={weight_decay:.2e}", flush=True)
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        return val_kl

    def cb(study: optuna.Study, trial: optuna.Trial):
        if args.timeout is not None and (time.time() - t_study) >= args.timeout:
            study.stop()

    try:
        study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, callbacks=[cb], gc_after_trial=False)
    except KeyboardInterrupt:
        print("[optuna] interrupted — keeping finished trials", flush=True)

    # ---- finalize artifacts ----
    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        r = {"trial": t.number, "val_kl": t.value, **t.params, **t.user_attrs}
        rows.append(r)
    rows_sorted = sorted(rows, key=lambda r: r["val_kl"])
    if rows:
        fieldnames = list(rows_sorted[0].keys())
        with open(out_dir / "trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_sorted)
        best = rows_sorted[0]
        best_cfg = {k: best[k] for k in ["gat_hidden", "gat_heads", "lstm_hidden", "lstm_layers", "dropout", "lr", "weight_decay"]}
        best_cfg.update({
            "trial": best["trial"], "val_kl": best["val_kl"], "best_epoch": best["best_epoch"], "epochs_run": best["epochs_run"],
            "search_epochs": args.epochs, "search_patience": args.patience, "search_min_delta": args.min_delta,
            "hop_list": [1, 2, 4], "seed": args.seed, "n_features": args.n_features,
            "features_file": features_file, "selection": "val chr6 KL (honest; test chr9 never used in search)",
        })
        (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2))
        dur = time.time() - t_study
        L = []
        L.append("# Optuna study — GATxSoffritto + HiC (10-feature H1), honest val-chr6 objective\n")
        L.append(f"- study `{args.study_name}`, storage `{storage}`, TPE sampler seed {args.sampler_seed}")
        L.append(f"- trials completed: **{len(rows)}** / requested {args.n_trials}; wall {dur:.1f}s ({dur / 60:.1f} min)")
        L.append(f"- per-trial budget: epochs {args.epochs}, patience {args.patience}, min_delta {args.min_delta}, training seed {args.seed}, device {args.device}")
        L.append(f"- search space: gat_hidden {{4,8,16}}, gat_heads {{1,2,4}}, lstm_hidden {{32,64,96}}, lstm_layers {{1,2,3}}, "
                 "dropout U(0,0.3), lr logU(3e-4,5e-3), weight_decay logU(1e-7,1e-3); fixed hops (1,2,4), AdamW, grad_clip 1.0, one step/epoch")
        L.append("- test chr9 was NOT used for any trial; objective = best val chr6 KL during training.\n")
        L.append("| rank | trial | val chr6 KL | best epoch | epochs run | gat_hidden | gat_heads | lstm_hidden | lstm_layers | dropout | lr | weight_decay | dur s |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(rows_sorted, 1):
            L.append(f"| {i} | {r['trial']} | {r['val_kl']:.5f} | {r['best_epoch']} | {r['epochs_run']} | {r['gat_hidden']} | {r['gat_heads']} | "
                     f"{r['lstm_hidden']} | {r['lstm_layers']} | {r['dropout']:.3f} | {r['lr']:.2e} | {r['weight_decay']:.2e} | {r['duration_sec']:.1f} |")
        L.append("")
        L.append(f"**Best trial {best['trial']}**: val chr6 KL {best['val_kl']:.5f} with "
                 f"gat_hidden {best_cfg['gat_hidden']}, gat_heads {best_cfg['gat_heads']}, lstm_hidden {best_cfg['lstm_hidden']}, "
                 f"lstm_layers {best_cfg['lstm_layers']}, dropout {best_cfg['dropout']:.4f}, lr {best_cfg['lr']:.3e}, wd {best_cfg['weight_decay']:.3e}. "
                 "A full-budget honest re-run of this config (`epochs 100, patience 20, min_delta 1e-5`) is reported in `runs/GAT_HIC_SUMMARY.md` if present "
                 "(run_id `gat_hic_h1_10f_optuna_best_seed42`).")
        L.append("")
        (out_dir / "STUDY_SUMMARY.md").write_text("\n".join(L))
        print(f"[optuna] best trial {best['trial']} val_kl={best['val_kl']:.5f} -> {out_dir / 'best_config.json'}", flush=True)
    else:
        print("[optuna] no completed trials", flush=True)


def _chrom_keys(features_file: str):
    import numpy as np
    return [str(k) for k in np.load(features_file, allow_pickle=False).files]


if __name__ == "__main__":
    main()
