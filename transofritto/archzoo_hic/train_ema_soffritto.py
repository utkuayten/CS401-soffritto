#!/usr/bin/env python
"""Soffritto full-chromosome trainer with EMA and SWA weight averaging (Option 2.2).

Architecture / optimisation identical to the ``multiarch_hic`` Soffritto baseline
(``SoffrittoBiLSTM`` hidden 64 / layers 4, chunk 32, lr 1e-3, wd 0.01, grad clip 1.0,
200 epochs cap / patience 30, select on val chr6 full-chromosome KL).  The raw-weight
trajectory is bit-identical to ``train_multiarch.py --arch soffritto`` for the same seed
(EMA/SWA bookkeeping does not consume RNG), which lets the ``raw`` arm serve as a
reproduction check of the baseline.

Two averaged-weight arms are tracked in the same run:

* **EMA** — exponential moving average of the weights, updated after every optimizer step
  inside the epoch loop (by wrapping ``AdamW.step``): ``ema <- d * ema + (1 - d) * w``.
  ``n_updates`` steps of warmup (default = 1 epoch) simply copy the current weights, so
  the early random initialisation is not blended in.  Several decays are tracked at once
  (val-only tuning of the decay; val chr6 only).
* **SWA** — sliding-window uniform average of the epoch-end weight snapshots over the last
  ``W`` epochs; at every epoch where a full window exists the average is evaluated on val
  chr6, and the best window (by val chr6 KL) is kept.  Several window sizes are tracked at
  once (val-only tuning of W).

Honest protocol: select/early-stop on val chr6 (raw, EMA and SWA each keep their own
best-val checkpoint); the test chr9 split is built and evaluated ONCE at the end (final
mode) with each arm's best-val checkpoint.  ``--val_only`` never builds the test split.
"""

from __future__ import annotations

import argparse
import collections
import copy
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
from transofritto.multiarch_hic.models import build_soffritto, count_params
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import (TrainingDiverged, evaluate_soffritto_full_chrom,
                                                   load_model_state, save_checkpoint,
                                                   train_one_epoch_soffritto)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json

EMA_TUNE_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_ema_tune")


# ---------------------------------------------------------------------------
# EMA optimizer wrapper
# ---------------------------------------------------------------------------
class EMAAdamW(torch.optim.AdamW):
    """AdamW that also updates exponential-moving-average shadows after every step."""

    def __init__(self, named_params, decays, warmup_steps: int = 0, **kw):
        params = [p for _, p in named_params]
        super().__init__(params, **kw)
        self._names = [n for n, _ in named_params]
        self._params = params
        self.decays = [float(d) for d in decays]
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0
        self.shadows: Dict[float, List[torch.Tensor]] = {
            d: [p.detach().clone() for p in params] for d in self.decays}

    @torch.no_grad()
    def step(self, closure=None):
        out = super().step(closure)
        self.num_updates += 1
        if self.num_updates <= self.warmup_steps:
            for d in self.decays:      # warm-up: shadow simply tracks the weights
                for s, p in zip(self.shadows[d], self._params):
                    s.copy_(p.detach())
        else:
            for d in self.decays:
                one_m = 1.0 - d
                for s, p in zip(self.shadows[d], self._params):
                    s.mul_(d).add_(p.detach(), alpha=one_m)
        return out

    def shadow_state(self, decay: float) -> Dict[str, torch.Tensor]:
        return {n: s.detach().cpu().clone() for n, s in zip(self._names, self.shadows[float(decay)])}

    def shadow_state_frac(self, decay: float, frac: float) -> Dict[str, torch.Tensor]:
        """state = (1-frac) * params + frac * shadow (interpolation; frac=1 -> pure shadow)."""
        return {n: ((1.0 - frac) * p.detach() + frac * s.detach()).cpu().clone()
                for n, p, s in zip(self._names, self._params, self.shadows[float(decay)])}


def mean_state(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out = {}
    n = float(len(states))
    for k in states[0]:
        acc = states[0][k].clone().float()
        for s in states[1:]:
            acc += s[k].float()
        out[k] = (acc / n).to(states[0][k].dtype)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32, help="Soffritto chunk length in bins")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--ema_decays", nargs="+", type=float, default=[0.99, 0.999, 0.9995, 0.9999])
    p.add_argument("--ema_warmup_epochs", type=float, default=1.0)
    p.add_argument("--swa_windows", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--track_swa", type=int, default=1)
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--fixed_ema", type=float, default=None,
                   help="(optional) single EMA decay; if given, only this decay is tracked")
    p.add_argument("--fixed_swa", type=int, default=None, help="(optional) single SWA window")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="smoke only")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    nf = int(a.n_features)
    seed = int(a.seed)
    decays = [float(a.fixed_ema)] if a.fixed_ema is not None else [float(x) for x in a.ema_decays]
    windows = [int(a.fixed_swa)] if a.fixed_swa is not None else [int(x) for x in a.swa_windows]
    run_id = a.run_id or f"az_soffritto_ema_{nf}f_s{seed}"
    runs_root = a.runs_root or (EMA_TUNE_DIR if a.val_only else str(ARCHZOO_RUNS_DIR))
    run_dir = os.path.join(runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    dec_tag = "ema" + "+".join(str(d) for d in decays)
    return {
        "run_id": run_id, "cell": a.cell, "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "selected_cols": feature_cols(nf, a.hic_col),
        "arch": "soffritto", "mode": "plain",
        "train_chroms": [int(c) for c in a.train_chroms], "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": ([] if a.val_only else [int(c) for c in a.test_chroms]),
        "val_only": bool(a.val_only),
        "arch_hparams": {"hidden_dim": int(a.hidden_dim), "num_layers": int(a.num_layers)},
        "batch_size": int(a.batch_size), "lr": float(a.lr), "weight_decay": float(a.weight_decay),
        "grad_clip": float(a.grad_clip), "lr_schedule": "constant",
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "ema_decays": decays, "ema_warmup_epochs": float(a.ema_warmup_epochs),
        "swa_windows": (windows if int(a.track_swa) else []),
        "seed": seed, "device": a.device, "log_every": int(a.log_every),
        "max_chunks_per_epoch": a.max_chunks_per_epoch,
        "run_id": run_id, "run_dir": run_dir, "exp_dir": exp_dir, "runs_root": runs_root,
        "exp_root": a.exp_root, "write_record": (not a.no_record and not a.val_only),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []), "ema_tag": dec_tag,
        "protocol": ("honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; "
                     "per-arm select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once "
                     "at the end (final mode only) with each arm's best-val checkpoint"),
    }


def _eval_state(state: Dict[str, torch.Tensor], model_eval, val_arrays,
                device, seq_len=32, pred_len=1, compute_metrics=False):
    model_eval.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
    model_eval.eval()
    return evaluate_soffritto_full_chrom(model_eval, val_arrays, device, seq_len=seq_len,
                                         pred_len=pred_len, compute_metrics=compute_metrics)


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]")
    command = format_command()
    t_start = time.time()
    device = select_device(cfg["device"])
    try:
        set_seed(cfg["seed"])
        log(f"=== START {cfg['run_id']} soffritto+EMA/SWA nf={cfg['n_features']} seed={cfg['seed']} "
            f"val_only={cfg['val_only']} decays={cfg['ema_decays']} swa_windows={cfg['swa_windows']} ===")
        write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
        arrays, data_meta = build_full_chrom_arrays(
            cfg["data_csv"], n_features=cfg["n_features"], hic_col=cfg.get("hic_col") or DEFAULT_HIC_COL,
            train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
            test_chroms=(cfg["test_chroms"] if len(cfg["test_chroms"]) else [6]),
            teacher_scaling="standard")
        if cfg["val_only"]:
            arrays["test"] = {}
        log("data rows: " + json.dumps({sp: {str(c): int(v["X"].shape[0]) for c, v in d.items()}
                                        for sp, d in arrays.items()}))
        hp = cfg["arch_hparams"]
        model = build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                num_layers=hp["num_layers"]).to(device)
        params = count_params(model)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        steps_per_epoch_est = sum(max(1, int(v["X"].shape[0]) // int(cfg["batch_size"]))
                                  for v in arrays["train"].values())
        warmup_steps = int(round(cfg["ema_warmup_epochs"] * steps_per_epoch_est))
        opt = EMAAdamW(named, cfg["ema_decays"], warmup_steps=warmup_steps, lr=cfg["lr"],
                       weight_decay=cfg["weight_decay"])
        log(f"model: hidden={hp['hidden_dim']} layers={hp['num_layers']} params={params['params_total']} "
            f"chunk={cfg['batch_size']} steps/epoch~{steps_per_epoch_est} ema_warmup_steps={warmup_steps}")
        tcfg = {"batch_size": cfg["batch_size"], "max_chunks_per_epoch": cfg["max_chunks_per_epoch"],
                "grad_clip": cfg["grad_clip"], "log_every": cfg["log_every"]}
        val_chrom = int(cfg["val_chroms"][0])
        val_arrays = {val_chrom: arrays["val"][val_chrom]}
        eval_model = build_soffritto(cfg["n_features"], hidden_dim=hp["hidden_dim"],
                                     num_layers=hp["num_layers"]).to(device)
        decays = list(cfg["ema_decays"])
        windows = list(cfg["swa_windows"])
        wmax = max(windows) if windows else 0
        swa_buf: collections.deque = collections.deque(maxlen=max(1, wmax))

        best: Dict[str, Dict[str, Any]] = {"raw": {"val": float("inf"), "epoch": -1, "state": None}}
        for d in decays:
            best[f"ema{d}"] = {"val": float("inf"), "epoch": -1, "state": None}
        for W in windows:
            best[f"swa{W}"] = {"val": float("inf"), "epoch": -1, "state": None}
        history: List[Dict[str, Any]] = []
        best_raw = float("inf"); best_raw_epoch = -1
        bad_epochs = 0; epochs_run = 0
        for epoch in range(cfg["epochs"]):
            tr = train_one_epoch_soffritto(model, arrays["train"], opt, device, tcfg, log, epoch,
                                           seed=cfg["seed"])
            model.eval()
            val_raw = evaluate_soffritto_full_chrom(model, val_arrays, device,
                                                    compute_metrics=False)
            raw_kl = float(val_raw["kl"])
            if not np.isfinite(raw_kl):
                raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
            epochs_run = epoch + 1
            improved = raw_kl < (best_raw - cfg["min_delta"])
            if improved:
                best_raw, best_raw_epoch, bad_epochs = raw_kl, epochs_run, 0
                best["raw"] = {"val": raw_kl, "epoch": epochs_run,
                               "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            else:
                bad_epochs += 1
            rec: Dict[str, Any] = {"epoch": epochs_run, "train_kl": tr["train_kl"], "val_kl": raw_kl,
                                   "best_val_kl": best_raw, "best_epoch": best_raw_epoch,
                                   "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
                                   "steps": tr["steps"]}
            # ---- EMA arms (pure shadow at this epoch; also 50% interpolation for reference) ----
            for d in decays:
                st = opt.shadow_state(d)
                kl = float(_eval_state(st, eval_model, val_arrays, device)["kl"])
                frac = opt.shadow_state_frac(d, 0.5)
                kl50 = float(_eval_state(frac, eval_model, val_arrays, device)["kl"])
                rec[f"ema{d}_val_kl"] = kl
                rec[f"ema{d}_mix50_val_kl"] = kl50
                if kl < best[f"ema{d}"]["val"] - cfg["min_delta"]:
                    best[f"ema{d}"] = {"val": kl, "epoch": epochs_run, "state": st}
            # ---- SWA arms ----
            swa_buf.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            for W in windows:
                if len(swa_buf) >= W:
                    st = mean_state(list(swa_buf)[-W:])
                    kl = float(_eval_state(st, eval_model, val_arrays, device)["kl"])
                    rec[f"swa{W}_val_kl"] = kl
                    if kl < best[f"swa{W}"]["val"] - cfg["min_delta"]:
                        best[f"swa{W}"] = {"val": kl, "epoch": epochs_run, "state": st}
            ms = mem_stats(device)
            rec.update({"mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
                        "mem_mps_driver_mb": ms.get("mps_driver_mb")})
            history.append(rec)
            log(f"epoch {epochs_run}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={raw_kl:.5f} "
                f"best={best_raw:.5f}@{best_raw_epoch} ep_sec={tr['epoch_sec']:.1f} | "
                + " ".join(f"ema{d}={rec[f'ema{d}_val_kl']:.5f}" for d in decays) + " | "
                + " ".join(f"swa{W}={rec.get(f'swa{W}_val_kl', float('nan')):.5f}" for W in windows))
            if bad_epochs >= cfg["patience"]:
                log(f"early stop at epoch {epochs_run} (raw val no improvement for {cfg['patience']} epochs)")
                break

        # ---- persist best checkpoints for each arm ----
        arm_paths = {}
        for arm, b in best.items():
            if b["state"] is None:
                continue
            if arm == "raw":
                fname = "best_model.pt"
            elif arm.startswith("ema"):
                fname = f"ema_{arm[3:]}_best_model.pt"
            else:
                fname = f"{arm}_best_model.pt"
            pth = os.path.join(run_dir, fname)
            eval_model.load_state_dict({k: v.to(device) for k, v in b["state"].items()}, strict=True)
            save_checkpoint(pth, eval_model, cfg, {"arm": arm, "epoch": b["epoch"], "val_kl": b["val"]})
            arm_paths[arm] = pth

        # ---- final evaluation of each arm's best-val checkpoint (val full metrics; test ONCE) ----
        def full_eval(state: Dict[str, torch.Tensor], split: str):
            eval_model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
            eval_model.eval()
            out = {"metrics": {}, "logp": np.zeros((0, 16)), "y": np.zeros((0, 16)), "row_idx": np.zeros((0,), np.int64)}
            if split == "test" and not arrays.get(split):
                return out
            per = {}
            logps, ys, idxs = [], [], []
            kl_sum, n = 0.0, 0
            for c in sorted(arrays[split].keys()):
                ev = evaluate_soffritto_full_chrom(eval_model, {c: arrays[split][c]}, device,
                                                   compute_metrics=True)
                per[str(int(c))] = {"rows": ev["n_rows"], "metrics": ev["metrics"],
                                    "window_matched_kl": ev["window_matched_metrics"]["KL_batchmean_rows"]}
                logps.append(ev["logp"]); ys.append(ev["y"])
                idxs.append(arrays[split][c]["row_idx"])
                kl_sum += ev["metrics"]["KL_batchmean_rows"] * ev["n_rows"]; n += ev["n_rows"]
            from transofritto.multiarch_hic.metrics import compute_metrics_from_logp
            lp = np.concatenate(logps); yy = np.concatenate(ys)
            mm = compute_metrics_from_logp(lp, yy)
            mm["KL_batchmean_rows"] = float(kl_sum / n)
            return {"metrics": mm, "per_chrom": per, "logp": lp, "y": yy, "row_idx": np.concatenate(idxs)}

        final: Dict[str, Any] = {"best_epoch": best_raw_epoch, "epochs_run": epochs_run,
                                 "epochs_cap": cfg["epochs"],
                                 "cap_binding": bool(epochs_run >= cfg["epochs"]),
                                 "arms": {}}
        preds: Dict[str, Any] = {}
        for arm, b in best.items():
            if b["state"] is None:
                continue
            # reload from disk (strict) to verify save/load
            payload = load_model_state(arm_paths[arm])
            state = payload["model_state_dict"]
            ve = full_eval(state, "val")
            te = full_eval(state, "test")
            rd = abs(float(ve["metrics"]["KL_batchmean_rows"]) - float(b["val"]))
            final["arms"][arm] = {"best_val_kl": b["val"], "best_epoch": b["epoch"],
                                  "val": ve["metrics"], "val_per_chrom": ve["per_chrom"],
                                  "val_reload_check_abs_delta": rd}
            if te["metrics"]:
                final["arms"][arm]["test"] = te["metrics"]
                final["arms"][arm]["test_per_chrom"] = te["per_chrom"]
                log(f"TEST (once) arm {arm} @ep{b['epoch']}: KL={te['metrics']['KL']:.5f} "
                    f"Sp={te['metrics']['SpearmanR']:.4f}")
            log(f"VAL arm {arm} @ep{b['epoch']}: KL={ve['metrics']['KL']:.5f} (reload delta {rd:.2e})")
            preds[f"{arm}_val_logp"] = ve["logp"]; preds[f"{arm}_val_y"] = ve["y"].astype(np.float32)
            preds[f"{arm}_val_row_indices"] = ve["row_idx"]
            if te["metrics"]:
                preds[f"{arm}_test_logp"] = te["logp"]; preds[f"{arm}_test_y"] = te["y"].astype(np.float32)
                preds[f"{arm}_test_row_indices"] = te["row_idx"]

        duration = time.time() - t_start
        np.savez_compressed(os.path.join(run_dir, "predictions_all_arms.npz"), **preds)
        # primary predictions file (EMA arm = first decay if present else raw) for the ensembler
        prim = next((arm for arm in best if arm.startswith("ema") and best[arm]["state"] is not None), "raw")
        if best[prim]["state"] is not None:
            npz = {"val_logp": preds[f"{prim}_val_logp"], "val_y": preds[f"{prim}_val_y"],
                   "val_row_indices": preds[f"{prim}_val_row_indices"]}
            if f"{prim}_test_logp" in preds:
                npz.update({"test_logp": preds[f"{prim}_test_logp"], "test_y": preds[f"{prim}_test_y"],
                            "test_row_indices": preds[f"{prim}_test_row_indices"]})
            np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"), **npz)
        peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
        peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in history)
        ep_med = sorted(h["epoch_sec"] for h in history)[len(history) // 2]
        hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                    "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                    "system_memory": system_memory_info(), "epoch_sec_median": ep_med,
                    "steps_per_epoch": history[0]["steps"] if history else None}
        model_info = {"name": f"soffritto+EMA/SWA(enc_in={cfg['n_features']})", **params,
                      "arch_hparams": hp, "averaging": {"ema_decays": decays, "swa_windows": windows,
                                                        "ema_warmup_epochs": cfg["ema_warmup_epochs"]}}
        metrics_json = {"final": final, "history": history, "duration_seconds": duration,
                        "hardware": hardware, "model": model_info, "run_id": cfg["run_id"],
                        "arch": "soffritto_ema_swa", "n_features": cfg["n_features"],
                        "hic_col": cfg["hic_col"], "seed": cfg["seed"], "cell": cfg["cell"],
                        "data_csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"],
                        "primary_arm": prim}
        write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
        concl = (f"soffritto+EMA/SWA {cfg['n_features']}f seed {cfg['seed']}: raw best val {best['raw']['val']:.5f}"
                 f"@ep{best['raw']['epoch']}")
        for arm, b in best.items():
            if arm == "raw" or b["state"] is None:
                continue
            a_ = final["arms"][arm]
            concl += (f"; {arm} val {b['val']:.5f}@ep{b['epoch']}"
                      + (f" test {a_['test']['KL']:.5f}" if "test" in a_ else ""))
        if cfg["write_record"]:
            env = environment_info(device); env["created_at"] = now_iso()
            env["system_memory"] = system_memory_info()
            git = git_info()
            write_experiment_record(
                exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
                objective=cfg.get("objective") or "Soffritto full-chrom BiLSTM + EMA/SWA weight averaging",
                status="completed", model_info=model_info,
                dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": data_meta["csv_sha256"],
                         "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                         "rows": data_meta["csv_rows"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"]},
                seed=cfg["seed"], code={"git_commit": git.get("git_commit"), "branch": git.get("branch"),
                                        "dirty": git.get("dirty"),
                                        "entrypoint": "transofritto/archzoo_hic/train_ema_soffritto.py"},
                environment=env, hyperparameters=cfg, metrics=metrics_json, eval_protocol=cfg["protocol"],
                artifacts={"checkpoints": sorted(arm_paths.values()),
                           "predictions": os.path.join(run_dir, "predictions_all_arms.npz"),
                           "reports": [os.path.join(run_dir, "metrics.json")],
                           "log": os.path.join(run_dir, "train.log")},
                hardware=hardware, duration_seconds=duration,
                tags=list(cfg.get("tags") or []) + ["H1", "soffritto", "ema", "swa", f"{cfg['n_features']}f"],
                conclusion=concl, notes=cfg.get("notes") or "", command=command, history=history)
        write_json(os.path.join(run_dir, "run_meta.json"), {
            "run_id": cfg["run_id"], "arch": "soffritto_ema_swa", "seed": cfg["seed"],
            "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "epochs_run": epochs_run,
            "best_epoch_raw": best_raw_epoch, "best_val_kl_raw": best_raw, "cap_binding": final["cap_binding"],
            "arms": {k: {"val": v["val"], "epoch": v["epoch"]} for k, v in best.items() if v["state"] is not None},
            "duration_seconds": duration, "params": params, "device": str(device), "command": command,
            "primary_arm": prim})
        print(f"[result] status=completed run_id={cfg['run_id']} raw_val={best['raw']['val']:.5f}@ep{best['raw']['epoch']} "
              + " ".join(f"{k}={v['val']:.5f}@{v['epoch']}" for k, v in best.items() if k != 'raw' and v['state'] is not None)
              + f" duration={duration:.1f}s")
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        print(f"[result] status=failed run_id={cfg['run_id']} error={type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
