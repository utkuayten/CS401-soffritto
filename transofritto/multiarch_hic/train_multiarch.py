#!/usr/bin/env python
"""CLI: train one multiarch_hic run (Soffritto / Autoformer / iTransformer / PatchTST).

Examples
--------
Single run (H1, 10 features incl. Hi-C as 10th input, PatchTST plain, seed 42)::

    PYTHONPATH=repo /opt/anaconda3/envs/sago/bin/python \
        repo/transofritto/multiarch_hic/train_multiarch.py \
        --arch patchtst --cell H1 --n_features 10 --hic_col HiC --mode plain \
        --seed 42 --epochs 200 --patience 35 --run_id mh_patchtst_10f_plain_s42

Soffritto (full-chromosome BiLSTM, 10 features, long budget)::

    ... train_multiarch.py --arch soffritto --n_features 10 --mode plain \
        --seed 42 --epochs 250 --patience 40 --run_id mh_soffritto_10f_plain_s42

Outputs: ``<runs_root>/<run_id>/{best_model.pt, metrics.json, train.log, config.json,
run_meta.json, test_predictions.npz}`` and the ``.ivmex`` record
``<exp_root>/<run_id>/{run.json, notes.md, config/...}``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import torch

from transofritto.hic_hybrid.exp import Logger, git_info, now_iso
from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.multiarch_hic.config import (ARCHS, ARCH_DEFAULTS, ARCH_HPARAM_KEYS,
                                               COND_DEFAULTS, MODES, WINDOW_ARCHS,
                                               arch_hyperparams, default_run_id)
from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, DEFAULT_LABEL_LEN,
                                             DEFAULT_PRED_LEN, DEFAULT_SEQ_LEN, HIC_COL_CHOICES,
                                             build_full_chrom_arrays, build_window_data,
                                             build_window_loaders, feature_cols)
from transofritto.multiarch_hic.metrics import compute_metrics_from_logp
from transofritto.multiarch_hic.models import (build_soffritto, build_window_model,
                                                count_params, materialize_window_model)
from transofritto.multiarch_hic.paths import (EXP_ROOT_DEFAULT, MULTIARCH_RUNS_DIR,
                                              default_data_csv)
from transofritto.multiarch_hic.record import (build_run_json, format_command, jsonable,
                                               write_json, write_record)
from transofritto.multiarch_hic.run_common import (TrainingDiverged, collect_env,
                                                    evaluate_soffritto_full_chrom,
                                                    evaluate_windowed, load_model_state,
                                                    make_scheduler, save_checkpoint,
                                                    train_one_epoch_soffritto,
                                                    train_one_epoch_windowed)
from transofritto.multiarch_hic.teacher import load_frozen_teacher


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ---- identity / data ----
    p.add_argument("--arch", type=str, required=True, choices=ARCHS)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None,
                   help="Default: <project>/data/{cell}_genomic_hic.csv")
    p.add_argument("--n_features", type=int, default=10, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES),
                   help="10th input column when --n_features 10 (default HiC = hic_eig100)")
    p.add_argument("--mode", "--decoding_mode", dest="mode", type=str, default="plain",
                   choices=MODES, help="plain | teacher_history (frozen teacher prob history)")
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    # ---- geometry ----
    p.add_argument("--seq_len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--label_len", type=int, default=DEFAULT_LABEL_LEN)
    p.add_argument("--pred_len", type=int, default=DEFAULT_PRED_LEN)
    # ---- optimisation ----
    p.add_argument("--epochs", type=int, default=None, help="Default: per-architecture long budget")
    p.add_argument("--patience", type=int, default=None, help="Early-stopping patience (epochs)")
    p.add_argument("--min_delta", type=float, default=1e-5,
                   help="Minimum val-KL improvement to count as a new best")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Windowed: batch size (default 128). Soffritto: chunk length in bins (default 32)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--lr_schedule", type=str, default="constant",
                   choices=["constant", "cosine", "warmup_cosine", "step"])
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--step_gamma", type=float, default=0.9)
    # ---- architecture hyperparameter overrides (None => repo-tuned default of --arch) ----
    for name in ("d_model", "n_heads", "e_layers", "d_layers", "d_ff", "dropout", "factor",
                 "moving_avg", "kernel_size", "patch_len", "stride", "fc_dropout",
                 "head_dropout", "revin", "decomposition", "individual", "embed_type",
                 "use_norm", "hidden_dim", "num_layers"):
        p.add_argument(f"--{name}", type=float if name in ("dropout", "fc_dropout", "head_dropout") else
                       (str if name in ("embed", "freq", "activation", "padding_patch") else int),
                       default=None)
    p.add_argument("--embed", type=str, default=None)
    p.add_argument("--freq", type=str, default=None)
    p.add_argument("--activation", type=str, default=None)
    p.add_argument("--padding_patch", type=str, default=None)
    # ---- teacher-history conditioning head (iTransformer / PatchTST) ----
    p.add_argument("--cond_d_cond", type=int, default=None)
    p.add_argument("--cond_n_heads", type=int, default=None)
    p.add_argument("--cond_layers", type=int, default=None)
    p.add_argument("--cond_d_ff", type=int, default=None)
    p.add_argument("--cond_dropout", type=float, default=None)
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--teacher_hidden", type=int, default=None)
    p.add_argument("--teacher_layers", type=int, default=None)
    # ---- runtime ----
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_steps_per_epoch", type=int, default=None, help="Stop smoke (windowed)")
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="Stop smoke (Soffritto)")
    p.add_argument("--max_val_batches", type=int, default=None)
    p.add_argument("--max_test_batches", type=int, default=None)
    p.add_argument("--log_every", type=int, default=50)
    # ---- outputs ----
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=str(MULTIARCH_RUNS_DIR))
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--run_dir", type=str, default=None)
    p.add_argument("--exp_dir", type=str, default=None)
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--no_record", action="store_true")
    return p.parse_args(argv)


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    arch = a.arch
    if arch == "soffritto" and a.mode != "plain":
        raise ValueError("soffritto is the LSTM itself; only --mode plain is supported")
    cell = a.cell
    data_csv = a.data_csv or default_data_csv(cell)
    selected = feature_cols(a.n_features, a.hic_col)
    defaults = ARCH_DEFAULTS[arch]

    # architecture hyperparameters (explicit overrides only where valid for this arch)
    all_hp_keys = set()
    for k in ARCH_HPARAM_KEYS.values():
        all_hp_keys.update(k)
    ov_hp = {}
    for k in all_hp_keys:
        v = getattr(a, k, None)
        if v is not None:
            if k not in ARCH_HPARAM_KEYS[arch]:
                raise ValueError(f"--{k} is not a hyperparameter of --arch {arch}. "
                                 f"Allowed: {ARCH_HPARAM_KEYS[arch]}")
            ov_hp[k] = v
    arch_hp = arch_hyperparams(arch, ov_hp)

    cond_hp = dict(COND_DEFAULTS)
    for k in list(COND_DEFAULTS.keys()):
        v = getattr(a, f"cond_{k}", None)
        if v is not None:
            cond_hp[k] = v

    def pick(name: str, default=None):
        v = getattr(a, name, None)
        if v is None:
            return defaults.get(name, default)
        return v

    seed = int(a.seed)
    run_id = a.run_id or default_run_id(arch, a.n_features, a.mode, seed)
    runs_root = a.runs_root
    exp_root = a.exp_root
    run_dir = a.run_dir or os.path.join(runs_root, run_id)
    exp_dir = a.exp_dir or os.path.join(exp_root, run_id)

    cfg: Dict[str, Any] = {
        "arch": arch, "cell": cell, "data_csv": os.path.abspath(data_csv),
        "n_features": int(a.n_features), "hic_col": a.hic_col if int(a.n_features) == 10 else None,
        "selected_cols": selected, "mode": a.mode,
        "train_chroms": [int(c) for c in a.train_chroms],
        "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": [int(c) for c in a.test_chroms],
        "seq_len": int(a.seq_len), "label_len": int(a.label_len), "pred_len": int(a.pred_len),
        "epochs": int(pick("epochs")), "patience": int(pick("patience")),
        "min_delta": float(a.min_delta),
        "batch_size": int(pick("batch_size")),
        "lr": float(pick("lr")), "weight_decay": float(pick("weight_decay")),
        "grad_clip": float(pick("grad_clip", 1.0)),
        "lr_schedule": a.lr_schedule, "warmup_ratio": float(a.warmup_ratio),
        "min_lr_ratio": float(a.min_lr_ratio), "step_gamma": float(a.step_gamma),
        "arch_hparams": arch_hp,
        "cond_hparams": (cond_hp if a.mode == "teacher_history" and arch != "autoformer" else None),
        "teacher_ckpt": a.teacher_ckpt, "teacher_hidden": a.teacher_hidden,
        "teacher_layers": a.teacher_layers,
        "teacher_scaling": "standard",
        "seed": seed,
        "device": a.device, "num_workers": int(a.num_workers),
        "max_steps_per_epoch": a.max_steps_per_epoch,
        "max_chunks_per_epoch": a.max_chunks_per_epoch,
        "max_val_batches": a.max_val_batches, "max_test_batches": a.max_test_batches,
        "log_every": int(a.log_every),
        "run_id": run_id, "run_dir": run_dir, "exp_dir": exp_dir,
        "runs_root": runs_root, "exp_root": exp_root,
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "write_record": (not a.no_record),
        "protocol": "honest: train chroms excl. val/test; scaler fit on train only; "
                    "select/early-stop on val chr6 KL; test chr9 evaluated once at the end "
                    "with the best-val checkpoint",
    }
    return cfg


# ---------------------------------------------------------------------------
# Windowed run
# ---------------------------------------------------------------------------
def run_windowed(cfg: Dict[str, Any], device: torch.device, log: Logger, command: str) -> Dict[str, Any]:
    from transofritto.multiarch_hic.models import WindowedMultiArch

    t_start = time.time()
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    arch = cfg["arch"]

    datasets, data_meta = build_window_data(
        cfg["data_csv"], n_features=cfg["n_features"], hic_col=cfg["hic_col"] or DEFAULT_HIC_COL,
        train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
        test_chroms=cfg["test_chroms"], seq_len=cfg["seq_len"], label_len=cfg["label_len"],
        pred_len=cfg["pred_len"], teacher_scaling=cfg["teacher_scaling"], verbose=True)
    for sp in ("train", "val"):
        if sp not in datasets:
            raise ValueError(f"dataset split '{sp}' is empty (check chrom lists vs CSV)")
    log("data: " + json.dumps({k: {"rows": v["rows_in_split"], "windows": v["num_windows"]}
                               for k, v in data_meta["splits"].items()}))
    loaders = build_window_loaders(datasets, batch_size=cfg["batch_size"],
                                   num_workers=cfg["num_workers"], seed=cfg["seed"])

    teacher, teacher_info = None, None
    if cfg["mode"] == "teacher_history":
        teacher, teacher_info = load_frozen_teacher(cfg["cell"], device=None,
                                                    ckpt=cfg["teacher_ckpt"], hidden=cfg["teacher_hidden"],
                                                    layers=cfg["teacher_layers"])
        teacher_info["ckpt_sha256"] = _sha256(teacher_info["ckpt_path"])

    model = build_window_model(arch, cfg["n_features"], cfg["mode"], teacher=teacher,
                               seq_len=cfg["seq_len"], label_len=cfg["label_len"],
                               pred_len=cfg["pred_len"], arch_hparams=cfg["arch_hparams"],
                               cond_hparams=cfg["cond_hparams"])
    materialize_window_model(model, datasets["train"], device, n_items=2)   # LazyLinear init + .to(device)
    model.to(device)
    params = count_params(model)
    log(f"model: arch={arch} mode={cfg['mode']} enc_in={cfg['n_features']} params_total={params['params_total']} "
        f"trainable={params['params_trainable']} arch_hparams={cfg['arch_hparams']}")

    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(loaders["train"])
    if cfg["max_steps_per_epoch"] is not None:
        steps_per_epoch = min(steps_per_epoch, int(cfg["max_steps_per_epoch"]))
    scheduler, sched_per_step = make_scheduler(optimizer, cfg, steps_per_epoch)

    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = -1
    epochs_run = 0
    bad_epochs = 0
    best_path = os.path.join(run_dir, "best_model.pt")
    last_path = os.path.join(run_dir, "last_model.pt")
    diverged: Optional[str] = None

    for epoch in range(cfg["epochs"]):
        tr = train_one_epoch_windowed(model, loaders["train"], optimizer, scheduler,
                                      sched_per_step, device, cfg, log, epoch)
        # per-epoch validation: KL only (fast, selection metric); full metrics once at the end
        val = evaluate_windowed(model, loaders["val"], device, max_batches=cfg["max_val_batches"],
                                compute_metrics=False)
        val_kl = float(val["kl"])
        if not np.isfinite(val_kl):
            raise TrainingDiverged(f"non-finite validation KL at epoch {epoch+1}")
        epochs_run = epoch + 1
        improved = val_kl < (best_val - cfg["min_delta"])
        if improved:
            best_val, best_epoch = val_kl, epoch + 1
            bad_epochs = 0
            save_checkpoint(best_path, model, cfg, {"epoch": epoch + 1, "val_kl": val_kl,
                                                    "arch": arch, "mode": cfg["mode"]})
        else:
            bad_epochs += 1
        save_checkpoint(last_path, model, cfg, {"epoch": epoch + 1, "val_kl": val_kl})
        rec = {"epoch": epoch + 1, "train_kl": tr["train_kl"], "val_kl": val_kl,
               "val_spearman": val["metrics"].get("SpearmanR"),
               "val_mae": val["metrics"].get("MAE"),
               "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
               "steps": tr["steps"], "final_lr": tr["final_lr"],
               "best_val_kl": best_val, "best_epoch": best_epoch,
               **{k: v for k, v in tr.items() if k.startswith("mem_")}}
        history.append(rec)
        log(f"epoch {epoch+1}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={val_kl:.5f} "
            f"best={best_val:.5f}@{best_epoch} "
            f"epoch_sec={tr['epoch_sec']:.1f} ms/step={tr['ms_per_step']:.1f} "
            f"rss={tr.get('mem_rss_mb', 'n/a')}MB"
            + (f" mps_drv={tr.get('mem_mps_driver_mb', 'n/a')}MB" if "mem_mps_driver_mb" in tr else ""))
        if bad_epochs >= cfg["patience"]:
            log(f"early stop at epoch {epoch+1} (no val improvement > {cfg['min_delta']} for {cfg['patience']} epochs)")
            break

    # ---- final: reload best-val checkpoint, verify, evaluate val + test (test ONCE) ----
    payload = load_model_state(best_path)
    teacher_reload = teacher if cfg["mode"] == "teacher_history" else None
    model_best = build_window_model(arch, cfg["n_features"], cfg["mode"], teacher=teacher_reload,
                                    seq_len=cfg["seq_len"], label_len=cfg["label_len"],
                                    pred_len=cfg["pred_len"], arch_hparams=cfg["arch_hparams"],
                                    cond_hparams=cfg["cond_hparams"])
    materialize_window_model(model_best, datasets["train"], device, n_items=2)
    model_best.load_state_dict(payload["model_state_dict"], strict=True)
    model_best.to(device)
    model_best.eval()

    val_eval = evaluate_windowed(model_best, loaders["val"], device, max_batches=cfg["max_val_batches"])
    reload_delta = abs(float(val_eval["kl"]) - best_val)
    test_eval = None
    if "test" in loaders:
        test_eval = evaluate_windowed(model_best, loaders["test"], device, max_batches=cfg["max_test_batches"])
        log(f"TEST (once, best@{best_epoch}): KL={test_eval['metrics']['KL']:.5f} "
            f"Sp={test_eval['metrics']['SpearmanR']:.4f} MAE={test_eval['metrics']['MAE']:.5f} "
            f"Wass={test_eval['metrics']['Wasserstein']:.4f} KS={test_eval['metrics']['KSstat']:.4f}")

    duration = time.time() - t_start
    cap_binding = bool(epochs_run >= cfg["epochs"])
    best_epoch_is_last = bool(best_epoch == epochs_run)
    final_block: Dict[str, Any] = {
        "best_val_kl": float(best_val), "best_epoch": int(best_epoch), "epochs_run": int(epochs_run),
        "epochs_cap": int(cfg["epochs"]), "cap_binding": cap_binding,
        "best_epoch_is_last": best_epoch_is_last,
        "val": val_eval["metrics"], "val_reload_check_abs_delta": float(reload_delta),
    }
    if test_eval is not None:
        final_block["test"] = test_eval["metrics"]

    # predictions
    pred_path = os.path.join(run_dir, "test_predictions.npz")
    npz: Dict[str, Any] = {"val_logp": val_eval["logp"], "val_y": val_eval["y"],
                           "val_row_indices": datasets["val"].target_row_indices()[
                               : len(val_eval["logp"])]}
    if test_eval is not None:
        npz.update({"test_logp": test_eval["logp"], "test_y": test_eval["y"],
                    "test_row_indices": datasets["test"].target_row_indices()[:
                        len(test_eval["logp"])]})
    np.savez_compressed(pred_path, **npz)

    metrics_json = {
        "final": final_block, "history": history, "duration_seconds": duration,
        "hardware": {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                     "peak_memory": _peak_mem_str(history)},
        "model": {"name": f"{arch}[{cfg['mode']}](enc_in={cfg['n_features']})", **params,
                  "arch_hparams": cfg["arch_hparams"], "cond_hparams": cfg["cond_hparams"],
                  "teacher": teacher_info},
        "teacher": teacher_info,
        "run_id": cfg["run_id"], "arch": arch, "mode": cfg["mode"],
        "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"],
        "cell": cfg["cell"], "data_csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"],
        "num_windows": {k: v["num_windows"] for k, v in data_meta["splits"].items()},
    }
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    write_json(os.path.join(run_dir, "data_meta.json"), _slim_data_meta(data_meta))
    write_json(os.path.join(run_dir, "scaler_stats.json"),
               {"scaler_x": data_meta["scaler_x"], "scaler_teacher": data_meta["scaler_teacher"]})
    write_json(os.path.join(run_dir, "run_meta.json"),
               {"run_id": cfg["run_id"], "arch": arch, "mode": cfg["mode"], "seed": cfg["seed"],
                "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                "epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_kl": best_val,
                "cap_binding": cap_binding, "duration_seconds": duration,
                "params": params, "device": str(device), "command": command})

    status = "completed"
    conclusion = (f"{arch} [{cfg['mode']}] {cfg['n_features']}f ({cfg['hic_col'] or 'no HiC'}) "
                  f"seed {cfg['seed']}: best val(chr6) KL {best_val:.5f} at epoch {best_epoch} "
                  f"({epochs_run}/{cfg['epochs']} epochs run, cap_binding={cap_binding}); "
                  + (f"test(chr9) KL {test_eval['metrics']['KL']:.5f}, "
                     f"Sp {test_eval['metrics']['SpearmanR']:.4f}." if test_eval else "no test split.")
                  + f" reload_delta={reload_delta:.2e}")
    artifacts = {
        "checkpoints": [best_path, last_path],
        "figures": [], "reports": [os.path.join(run_dir, "metrics.json")],
        "predictions": pred_path,
        "log": os.path.join(run_dir, "train.log"),
    }
    eval_protocol = (
        f"Windowed protocol (identical to hic_hybrid): windows seq_len={cfg['seq_len']} "
        f"label_len={cfg['label_len']} pred_len={cfg['pred_len']}, never crossing chromosome "
        f"boundaries; train chroms {cfg['train_chroms']} (optimal windows "
        f"{data_meta['splits'].get('train', {}).get('num_windows')}), val chr{cfg['val_chroms']} "
        f"({data_meta['splits'].get('val', {}).get('num_windows')} windows), test chr{cfg['test_chroms']} "
        f"({data_meta['splits'].get('test', {}).get('num_windows')} windows). Scalers fit on train "
        f"chroms only; teacher cols z-scored with train stats. Objective KLDivLoss(batchmean) on "
        f"LogSoftmax outputs [B,pred_len,16] vs target probs. Select/early-stop on val chr6 KL; "
        f"test chr9 evaluated once with the best-val checkpoint. GT target history (batch_y) is "
        f"never an input to any model ({cfg['mode']}).")
    objective = cfg.get("objective") or (
        f"Train {arch} ({cfg['mode']}, {cfg['n_features']} features) for {cfg['cell']} under the honest "
        f"protocol; select on val chr6 KL, single test eval on chr9.")

    if cfg["write_record"]:
        env = collect_env(device)
        env["created_at"] = now_iso()
        env["system_memory_at_end"] = None
        run_json = build_run_json(cfg, status=status, env=env, data_meta=data_meta,
                                  model_info=metrics_json["model"], teacher_info=teacher_info,
                                  git=git_info(), history=history, metrics=metrics_json,
                                  artifacts=artifacts, duration=duration,
                                  hardware=metrics_json["hardware"], objective=objective,
                                  eval_protocol=eval_protocol, conclusion=conclusion)
        write_record(exp_dir, run_json, cfg, os.path.join(run_dir, "train.log"),
                     eval_protocol, command)
        write_json(os.path.join(run_dir, "run.json"), run_json)

    return {"status": status, "run_id": cfg["run_id"], "run_dir": run_dir, "exp_dir": exp_dir,
            "best_val_kl": best_val, "best_epoch": best_epoch, "epochs_run": epochs_run,
            "test_metrics": test_eval["metrics"] if test_eval else None, "duration_seconds": duration}


# ---------------------------------------------------------------------------
# Soffritto run (full-chromosome)
# ---------------------------------------------------------------------------
def run_soffritto(cfg: Dict[str, Any], device: torch.device, log: Logger, command: str) -> Dict[str, Any]:
    t_start = time.time()
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    arrays, data_meta = build_full_chrom_arrays(
        cfg["data_csv"], n_features=cfg["n_features"], hic_col=cfg["hic_col"] or DEFAULT_HIC_COL,
        train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
        test_chroms=cfg["test_chroms"], teacher_scaling=cfg["teacher_scaling"])
    log("data (full-chromosome): " + json.dumps({sp: {str(c): L for c, L in d.items()}
                                                 for sp, d in data_meta["rows"].items()}))

    hp = cfg["arch_hparams"]
    model = build_soffritto(cfg["n_features"], hidden_dim=int(hp["hidden_dim"]),
                            num_layers=int(hp["num_layers"])).to(device)
    params = count_params(model)
    log(f"model: arch=soffritto enc_in={cfg['n_features']} hidden={hp['hidden_dim']} layers={hp['num_layers']} "
        f"params_total={params['params_total']} trainable={params['params_trainable']} chunk={cfg['batch_size']}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler, sched_per_step = make_scheduler(optimizer, cfg, 1)

    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = -1
    epochs_run = 0
    bad_epochs = 0
    best_path = os.path.join(run_dir, "best_model.pt")
    last_path = os.path.join(run_dir, "last_model.pt")
    # val selection metric: full-chromosome val chr6 KL (frozen-teacher protocol)
    val_chrom = int(cfg["val_chroms"][0])

    for epoch in range(cfg["epochs"]):
        tr = train_one_epoch_soffritto(model, arrays["train"], optimizer, device, cfg, log, epoch,
                                       seed=cfg["seed"])
        if scheduler is not None:
            scheduler.step()
        val = evaluate_soffritto_full_chrom(model, {val_chrom: arrays["val"][val_chrom]},
                                            device, seq_len=cfg["seq_len"], pred_len=cfg["pred_len"],
                                            compute_metrics=False)
        val_kl = float(val["kl"])
        if not np.isfinite(val_kl):
            raise TrainingDiverged(f"non-finite Soffritto validation KL at epoch {epoch+1}")
        epochs_run = epoch + 1
        improved = val_kl < (best_val - cfg["min_delta"])
        if improved:
            best_val, best_epoch = val_kl, epoch + 1
            bad_epochs = 0
            save_checkpoint(best_path, model, cfg, {"epoch": epoch + 1, "val_kl": val_kl,
                                                    "arch": "soffritto"})
        else:
            bad_epochs += 1
        save_checkpoint(last_path, model, cfg, {"epoch": epoch + 1, "val_kl": val_kl})
        rec = {"epoch": epoch + 1, "train_kl": tr["train_kl"], "val_kl": val_kl,
               "val_spearman": val["metrics"].get("SpearmanR"),
               "val_mae": val["metrics"].get("MAE"),
               "val_window_matched_kl": val["window_matched_metrics"].get("KL_batchmean_rows"),
               "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"], "steps": tr["steps"],
               "final_lr": tr["final_lr"], "best_val_kl": best_val, "best_epoch": best_epoch,
               **{k: v for k, v in tr.items() if k.startswith("mem_")}}
        history.append(rec)
        log(f"epoch {epoch+1}/{cfg['epochs']} train_kl={tr['train_kl']:.5f} val_kl={val_kl:.5f} "
            f"val_wm_kl={val['window_matched_metrics'].get('KL_batchmean_rows', float('nan')):.5f} "
            f"best={best_val:.5f}@{best_epoch} "
            f"epoch_sec={tr['epoch_sec']:.1f} ms/step={tr['ms_per_step']:.1f}")
        if bad_epochs >= cfg["patience"]:
            log(f"early stop at epoch {epoch+1} (no val improvement > {cfg['min_delta']} for {cfg['patience']} epochs)")
            break

    # ---- final: reload best-val checkpoint, evaluate val + test (test ONCE) ----
    payload = load_model_state(best_path)
    model_best = build_soffritto(cfg["n_features"], hidden_dim=int(hp["hidden_dim"]),
                                 num_layers=int(hp["num_layers"])).to(device)
    model_best.load_state_dict(payload["model_state_dict"], strict=True)
    model_best.eval()
    val_eval = evaluate_soffritto_full_chrom(model_best, arrays["val"], device,
                                             seq_len=cfg["seq_len"], pred_len=cfg["pred_len"])
    reload_delta = abs(float(val_eval["kl"]) - best_val)
    test_eval = evaluate_soffritto_full_chrom(model_best, arrays["test"], device,
                                               seq_len=cfg["seq_len"], pred_len=cfg["pred_len"])
    log(f"TEST (once, best@{best_epoch}): full-chrom KL={test_eval['metrics']['KL']:.5f} "
        f"Sp={test_eval['metrics']['SpearmanR']:.4f} | window-matched KL="
        f"{test_eval['window_matched_metrics']['KL_batchmean_rows']:.5f}")

    duration = time.time() - t_start
    cap_binding = bool(epochs_run >= cfg["epochs"])
    final_block = {
        "best_val_kl": float(best_val), "best_epoch": int(best_epoch), "epochs_run": int(epochs_run),
        "epochs_cap": int(cfg["epochs"]), "cap_binding": cap_binding,
        "best_epoch_is_last": bool(best_epoch == epochs_run),
        "val": val_eval["metrics"],
        "val_window_matched": val_eval["window_matched_metrics"],
        "val_reload_check_abs_delta": float(reload_delta),
        "test": test_eval["metrics"],
        "test_window_matched": test_eval["window_matched_metrics"],
        "val_per_chrom": val_eval["per_chrom"], "test_per_chrom": test_eval["per_chrom"],
    }

    pred_path = os.path.join(run_dir, "test_predictions.npz")
    chr_val = int(cfg["val_chroms"][0])
    chr_test = int(cfg["test_chroms"][0])
    np.savez_compressed(
        pred_path,
        val_logp=val_eval["logp"], val_y=val_eval["y"],
        val_row_indices=arrays["val"][chr_val]["row_idx"],
        test_logp=test_eval["logp"], test_y=test_eval["y"],
        test_row_indices=arrays["test"][chr_test]["row_idx"])

    metrics_json = {
        "final": final_block, "history": history, "duration_seconds": duration,
        "hardware": {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                     "peak_memory": _peak_mem_str(history)},
        "model": {"name": f"soffritto[full-chrom](enc_in={cfg['n_features']})", **params,
                  "arch_hparams": hp, "cond_hparams": None, "teacher": None},
        "teacher": None,
        "run_id": cfg["run_id"], "arch": "soffritto", "mode": "plain",
        "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"],
        "cell": cfg["cell"], "data_csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"],
        "num_windows": None,
        "full_chrom_rows": {sp: {str(c): L for c, L in d.items()} for sp, d in data_meta["rows"].items()},
    }
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    write_json(os.path.join(run_dir, "data_meta.json"), _slim_data_meta(data_meta))
    write_json(os.path.join(run_dir, "scaler_stats.json"),
               {"scaler_x": data_meta["scaler_x"], "scaler_teacher": data_meta["scaler_teacher"]})
    write_json(os.path.join(run_dir, "run_meta.json"),
               {"run_id": cfg["run_id"], "arch": "soffritto", "mode": "plain", "seed": cfg["seed"],
                "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                "epochs_run": epochs_run, "best_epoch": best_epoch, "best_val_kl": best_val,
                "cap_binding": cap_binding, "duration_seconds": duration,
                "params": params, "device": str(device), "command": command})

    status = "completed"
    conclusion = (f"soffritto (full-chrom BiLSTM, hidden {hp['hidden_dim']}/layers {hp['num_layers']}) "
                  f"{cfg['n_features']}f ({cfg['hic_col'] or 'no HiC'}) seed {cfg['seed']}: "
                  f"best val(chr6) full-chrom KL {best_val:.5f} at epoch {best_epoch} "
                  f"({epochs_run}/{cfg['epochs']} epochs run, cap_binding={cap_binding}); "
                  f"test(chr9) full-chrom KL {test_eval['metrics']['KL']:.5f} "
                  f"(Sp {test_eval['metrics']['SpearmanR']:.4f}), window-matched test KL "
                  f"{test_eval['window_matched_metrics']['KL_batchmean_rows']:.5f}; "
                  f"reload_delta={reload_delta:.2e}")
    artifacts = {
        "checkpoints": [best_path, last_path], "figures": [],
        "reports": [os.path.join(run_dir, "metrics.json")],
        "predictions": pred_path, "log": os.path.join(run_dir, "train.log"),
    }
    eval_protocol = (
        f"Soffritto full-chromosome protocol (matches frozen-teacher validation): one sequence "
        f"per chromosome in genomic order, zero initial hidden, full-chromosome forward for val "
        f"chr{cfg['val_chroms']} (all rows) and test chr{cfg['test_chroms']} (all rows). Train "
        f"chroms {cfg['train_chroms']} in chunks of {cfg['batch_size']} bins, hidden carried across "
        f"chunks within a chromosome (detached) and reset per chromosome. Scalers fit on train "
        f"chroms only. Select/early-stop on val chr6 full-chromosome KL; test chr9 evaluated once "
        f"with the best-val checkpoint. Also reported: window-matched metrics on rows "
        f"[seq_len={cfg['seq_len']}:] of each chromosome = exactly the rows the windowed models predict.")
    objective = cfg.get("objective") or (
        f"Train Soffritto BiLSTM from scratch ({cfg['n_features']} features) for {cfg['cell']}; "
        f"select on val chr6 full-chromosome KL, single test eval on chr9.")

    if cfg["write_record"]:
        env = collect_env(device)
        env["created_at"] = now_iso()
        run_json = build_run_json(cfg, status=status, env=env, data_meta=data_meta,
                                  model_info=metrics_json["model"], teacher_info=None,
                                  git=git_info(), history=history, metrics=metrics_json,
                                  artifacts=artifacts, duration=duration,
                                  hardware=metrics_json["hardware"], objective=objective,
                                  eval_protocol=eval_protocol, conclusion=conclusion)
        write_record(exp_dir, run_json, cfg, os.path.join(run_dir, "train.log"),
                     eval_protocol, command)
        write_json(os.path.join(run_dir, "run.json"), run_json)

    return {"status": status, "run_id": cfg["run_id"], "run_dir": run_dir, "exp_dir": exp_dir,
            "best_val_kl": best_val, "best_epoch": best_epoch, "epochs_run": epochs_run,
            "test_metrics": test_eval["metrics"],
            "test_window_matched_metrics": test_eval["window_matched_metrics"],
            "duration_seconds": duration}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slim_data_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in meta.items() if k not in ("scaler_x", "scaler_teacher")}
    out["scaler_x"] = meta.get("scaler_x")
    out["scaler_teacher"] = meta.get("scaler_teacher")
    return jsonable(out)


def _peak_mem_str(history: List[Dict[str, Any]]) -> str:
    if not history:
        return ""
    peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
    peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in history)
    return f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB"


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    if cfg["write_record"] and not a.no_record:
        os.makedirs(exp_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]")
    command = format_command()

    device = torch.device("cpu")
    try:
        from transofritto.hic_hybrid.exp import select_device, set_seed
        device = select_device(cfg["device"])
        set_seed(cfg["seed"])
        log(f"=== START run_id={cfg['run_id']} arch={cfg['arch']} mode={cfg['mode']} "
            f"n_features={cfg['n_features']} hic_col={cfg['hic_col']} cell={cfg['cell']} "
            f"device={device} seed={cfg['seed']} ===")
        log(f"config: {json.dumps({k: cfg[k] for k in ('epochs', 'patience', 'batch_size', 'lr', 'weight_decay', 'grad_clip', 'lr_schedule', 'seq_len', 'label_len', 'pred_len')})}")
        log(f"arch_hparams={cfg['arch_hparams']} cond_hparams={cfg['cond_hparams']}")
        write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
        write_json(os.path.join(exp_dir, "config", "resolved_config.json"), jsonable(cfg))
        with open(os.path.join(exp_dir, "config", "command.txt"), "w") as f:
            f.write(command + "\n")

        if cfg["arch"] == "soffritto":
            res = run_soffritto(cfg, device, log, command)
        else:
            res = run_windowed(cfg, device, log, command)
    except Exception as e:  # noqa: BLE001
        log(f"FAILED: {type(e).__name__}: {e}")
        import traceback
        log(traceback.format_exc())
        # honest failed record
        try:
            if cfg["write_record"]:
                env = collect_env(device); env["created_at"] = now_iso()
                rj = build_run_json(cfg, status="failed", env=env, data_meta={},
                                    model_info={}, teacher_info=None, git=git_info(), history=[],
                                    metrics={"error": f"{type(e).__name__}: {e}"},
                                    artifacts={}, duration=None,
                                    hardware={"device": str(device), "gpu_count": 0, "peak_memory": ""},
                                    objective=cfg.get("objective") or "failed run",
                                    eval_protocol="failed", conclusion=f"FAILED: {type(e).__name__}: {e}")
                write_record(exp_dir, rj, cfg, os.path.join(run_dir, "train.log"), "failed", command)
        except Exception:
            pass
        print(f"\n[result] status=failed run_id={cfg['run_id']} error={type(e).__name__}: {e}")
        return 1

    print(f"\n[result] status={res['status']} run_id={res['run_id']} run_dir={res['run_dir']} "
          f"exp_dir={res['exp_dir']}")
    print(f"[result] best_val_kl={res['best_val_kl']:.5f} at epoch {res['best_epoch']} "
          f"epochs_run={res['epochs_run']} duration={res['duration_seconds']:.1f}s")
    if res.get("test_metrics"):
        print("[result] test: " + " ".join(f"{k}={v:.5f}" for k, v in res["test_metrics"].items()))
    print(f"[result] best checkpoint: {os.path.join(res['run_dir'], 'best_model.pt')}")
    print(f"[result] record: {os.path.join(res['exp_dir'], 'run.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
