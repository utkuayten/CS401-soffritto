#!/usr/bin/env python
"""Option 10B — masked-patch pretraining (train chroms only) + supervised fine-tuning.

Stage ``pretrain``
  * data: windows of the TRAIN chromosomes only (``--train_chroms``, default chr1-22 \\ {6,9});
    no val/test chromosome is loaded, no target column is used; features = 9 base or 10 (+HiC),
    train-chrom z-scored (``ms_data.build_ms_datasets`` with ``val_chroms=[] test_chroms=[]``);
  * model: ``patch_mask.PatchMaskPretrainer`` (patch embed + TransformerEncoder + patch decoder);
  * objective: masked-patch reconstruction MSE (mask_ratio * N random patches per window are
    replaced by a learned mask token; the loss is taken on the masked patches' feature values);
  * runs ``--epochs`` epochs with AdamW (constant lr), saves checkpoints at ``--ckpt_epochs``
    (and the last epoch) as ``pretrain_ep{N}.pt`` / ``pretrain_last.pt``.

Stage ``finetune``
  * data: the honest windowed protocol (train chroms excl. val/test, val chr6, test chr9 only
    at the end of a final run; ``--val_only`` never builds the test split);
  * model: ``patch_mask.PatchMaskFinetune`` (same patch embedding + encoder, flatten head,
    optional teacher-history conditioner; ``--mode teacher_history|plain``);
  * ``--init_from pretrain_ep{N}.pt`` initialises the patch embedding + encoder from the
    pretrained checkpoint (head + conditioner stay fresh); without it the model is the
    from-scratch control with the identical architecture;
  * loss KLDiv(batchmean) on LogSoftmax outputs; select / early-stop on val chr6 KL; test chr9
    evaluated once with the best-val checkpoint (reload-verified); .ivmex record for finals.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import (Logger, compute_metrics_from_logp, environment_info,
                                         git_info, mem_stats, now_iso, select_device, set_seed,
                                         system_memory_info)
from transofritto.multiarch_hic.data import DEFAULT_HIC_COL, HIC_COL_CHOICES, feature_cols
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import TrainingDiverged, load_model_state, save_checkpoint
from transofritto.archzoo_hic.ms_data import build_ms_datasets, build_ms_loaders
from transofritto.archzoo_hic.patch_mask import (PatchMaskConfigs, build_patch_finetune,
                                                 build_patch_pretrainer, count_params)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json
from transofritto.archzoo_hic.train_bert_window import (batch_to_device, build_teacher_for, evaluate,
                                                         train_one_epoch)

OPT10_HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt10_hpo")
OPT10_CACHE_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt10_cache")
OPT10B_PRETRAIN_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt10b_pretrain")

ALLOWED_KEYS = [k for k in PatchMaskConfigs.__dataclass_fields__ if k not in ("enc_in", "c_out", "seq_len")]


def pm_tag(cfg: PatchMaskConfigs, extra: str = "") -> str:
    return (f"p{cfg.patch_len}s{cfg.stride}N{cfg.n_patches}_d{cfg.d_model}_e{cfg.n_layers}_h{cfg.n_heads}"
            f"_ff{cfg.d_ff}_dr{cfg.dropout:g}_nf{int(bool(cfg.norm_first))}_mr{cfg.mask_ratio:g}{extra}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=str, required=True, choices=["pretrain", "finetune"])
    p.add_argument("--arch_config", type=str, default="{}", help="JSON dict of PatchMaskConfigs fields")
    p.add_argument("--mode", type=str, default="teacher_history", choices=["plain", "teacher_history"])
    p.add_argument("--init_from", type=str, default=None, help="pretrained checkpoint (finetune)")
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=10, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--label_len", type=int, default=16)
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--ckpt_epochs", type=str, default="10,20,40", help="pretrain: intermediate checkpoints")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--val_only", action="store_true")
    p.add_argument("--max_steps_per_epoch", type=int, default=None)
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--cache_dir", type=str, default=OPT10_CACHE_DIR)
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def parse_arch(a) -> Dict[str, Any]:
    arch_cfg = json.loads(a.arch_config) if a.arch_config.strip() else {}
    bad = [k for k in arch_cfg if k not in ALLOWED_KEYS]
    if bad:
        raise ValueError(f"unknown arch_config keys {bad}; allowed {ALLOWED_KEYS}")
    out = {}
    for k, v in arch_cfg.items():
        out[k] = bool(v) if k == "norm_first" else v
    out.setdefault("norm_first", True)
    out.setdefault("mask_ratio", 0.4)
    return out


def _cfg_dict(a, arch_cfg, run_id, runs_root, exp_dir) -> Dict[str, Any]:
    return {
        "stage": a.stage, "run_id": run_id, "arch": "patch_mask_pretrain" if a.stage == "pretrain" else "patch_mask_finetune",
        "cell": a.cell, "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": int(a.n_features), "hic_col": (a.hic_col if int(a.n_features) == 10 else None),
        "selected_cols": feature_cols(int(a.n_features), a.hic_col),
        "mode": (a.mode if a.stage == "finetune" else None), "init_from": (a.init_from if a.stage == "finetune" else None),
        "seq_len": int(a.seq_len), "label_len": int(a.label_len), "pred_len": 1,
        "train_chroms": [int(c) for c in a.train_chroms],
        "val_chroms": ([int(c) for c in a.val_chroms] if a.stage == "finetune" else []),
        "test_chroms": ([int(c) for c in a.test_chroms] if (a.stage == "finetune" and not a.val_only) else []),
        "val_only": bool(a.val_only and a.stage == "finetune"),
        "arch_config": jsonable(arch_cfg), "lr": float(a.lr), "weight_decay": float(a.weight_decay),
        "grad_clip": float(a.grad_clip), "lr_schedule": "constant", "optimizer": "AdamW",
        "batch_size": int(a.batch_size), "epochs": int(a.epochs), "patience": int(a.patience),
        "min_delta": float(a.min_delta), "ckpt_epochs": a.ckpt_epochs, "seed": int(a.seed),
        "device": a.device, "log_every": int(a.log_every), "max_steps_per_epoch": a.max_steps_per_epoch,
        "cache_dir": a.cache_dir, "run_dir": os.path.join(runs_root, run_id), "exp_dir": exp_dir,
        "runs_root": runs_root, "exp_root": a.exp_root,
        "write_record": bool(not a.no_record and not (a.stage == "finetune" and a.val_only)),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
    }


# ---------------------------------------------------------------------------
# Pretraining (train chromosomes only)
# ---------------------------------------------------------------------------
def run_pretrain(a, arch_cfg, log, device, command, t_start) -> int:
    cfg_hp = {k: v for k, v in arch_cfg.items()}
    seed = int(a.seed)
    cfg0 = PatchMaskConfigs(seq_len=int(a.seq_len), enc_in=int(a.n_features), **{k: v for k, v in cfg_hp.items() if k in ALLOWED_KEYS})
    run_id = a.run_id or f"opt10b_pre_{cfg0.enc_in}f_{pm_tag(cfg0)}_s{seed}"
    runs_root = a.runs_root or OPT10B_PRETRAIN_DIR
    exp_dir = os.path.join(a.exp_root, run_id)
    cfg = _cfg_dict(a, arch_cfg, run_id, runs_root, exp_dir)
    run_dir = cfg["run_dir"]
    os.makedirs(run_dir, exist_ok=True)
    write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
    set_seed(seed)
    log(f"=== PRETRAIN {run_id} nf={a.n_features} seed={seed} device={device} arch={json.dumps(cfg['arch_config'])} "
        f"lr={a.lr} wd={a.weight_decay} batch={a.batch_size} epochs={a.epochs} ===")
    log(f"train chroms (only) = {cfg['train_chroms']}  (val/test chroms never loaded, no targets used)")
    datasets, meta = build_ms_datasets(
        cfg["data_csv"], n_features=cfg["n_features"], hic_col=(cfg["hic_col"] or DEFAULT_HIC_COL),
        train_chroms=cfg["train_chroms"], val_chroms=[], test_chroms=[], seq_len=cfg["seq_len"],
        label_len=cfg["label_len"], pred_len=1, scales=[], teacher_scaling="standard", teacher=None,
        teacher_hist_path=None, require_teacher_hist=False)
    assert list(datasets.keys()) == ["train"], f"pretrain must see train windows only, got {list(datasets.keys())}"
    loaders = build_ms_loaders(datasets, batch_size=cfg["batch_size"], num_workers=0, seed=seed)
    model = build_patch_pretrainer(arch_hparams=arch_cfg, n_features=cfg["n_features"], seq_len=cfg["seq_len"]).to(device)
    params = count_params(model)
    log(f"model: PatchMaskPretrainer params={params['params_total']} N_patches={model.embed.n_patches} "
        f"patch_len={model.embed.patch_len} stride={model.embed.stride} mask_ratio={model.cfg.mask_ratio} "
        f"windows={len(datasets['train'])} steps/epoch={len(loaders['train'])}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1234)
    ckpt_epochs = sorted(int(x) for x in str(a.ckpt_epochs).split(",") if x.strip())
    history: List[Dict[str, Any]] = []
    best_epoch_min = None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        loss_sum, n_rows, n_steps, n_masked = 0.0, 0, 0, 0
        max_steps = cfg.get("max_steps_per_epoch")
        for step, batch in enumerate(loaders["train"]):
            if max_steps is not None and step >= int(max_steps):
                break
            bx = batch[0].float().to(device)
            loss, mask = model.masked_mse(bx, float(model.cfg.mask_ratio), generator=gen)
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                raise TrainingDiverged(f"non-finite pretrain loss at epoch {epoch} step {step+1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"])))
            opt.step()
            bs = int(bx.shape[0])
            loss_sum += lv * bs
            n_rows += bs
            n_steps += 1
            n_masked += int(mask.sum().item())
        sec = time.time() - t0
        ms = mem_stats(device)
        rec = {"epoch": epoch, "train_mse": loss_sum / max(1, n_rows), "epoch_sec": sec,
               "ms_per_step": 1000.0 * sec / max(1, n_steps), "steps": n_steps, "rows": n_rows,
               "masked_patches": n_masked, "mem_rss_mb": ms.get("rss_mb"),
               "mem_peak_rss_mb": ms.get("peak_rss_mb"), "mem_mps_driver_mb": ms.get("mps_driver_mb")}
        history.append(rec)
        if epoch == 1 or epoch % max(1, cfg["epochs"] // 12) == 0 or epoch == cfg["epochs"] or epoch in ckpt_epochs:
            log(f"epoch {epoch:03d}/{cfg['epochs']} masked-MSE={rec['train_mse']:.5f} ep_sec={sec:.2f} "
                f"ms/step={rec['ms_per_step']:.1f} masked_patches={n_masked}")
        if epoch in ckpt_epochs or epoch == cfg["epochs"]:
            name = f"pretrain_ep{epoch}.pt" if epoch != cfg["epochs"] else "pretrain_last.pt"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "arch_config": jsonable(cfg["arch_config"]), "n_features": cfg["n_features"],
                        "seq_len": cfg["seq_len"], "epoch": epoch, "train_mse": rec["train_mse"],
                        "run_id": run_id, "config": jsonable(cfg)}, os.path.join(run_dir, name))
    # copy last checkpoint under its epoch name too (so --init_from ..._ep{E}.pt always exists)
    last_ep_path = os.path.join(run_dir, f"pretrain_ep{cfg['epochs']}.pt")
    if not os.path.exists(last_ep_path):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arch_config": jsonable(cfg["arch_config"]), "n_features": cfg["n_features"],
                    "seq_len": cfg["seq_len"], "epoch": cfg["epochs"], "train_mse": history[-1]["train_mse"],
                    "run_id": run_id, "config": jsonable(cfg)}, last_ep_path)
    duration = time.time() - t_start
    peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
    peak_mps = max((h.get("mem_mps_driver_mb") or 0) for h in history)
    eps = sorted(h["epoch_sec"] for h in history)
    hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                "peak_memory": f"peak RSS {peak_rss:.0f} MB; mps_driver ~{peak_mps:.0f} MB",
                "system_memory": system_memory_info(), "epoch_sec_median": eps[len(eps) // 2]}
    model_info = {"name": "PatchMaskPretrainer", **params, "arch_hparams": {**cfg["arch_config"], "seq_len": cfg["seq_len"]},
                  "n_patches": int(model.embed.n_patches)}
    metrics_json = {"stage": "pretrain", "final": {"epochs_run": cfg["epochs"], "first_train_mse": history[0]["train_mse"],
                                                   "last_train_mse": history[-1]["train_mse"]},
                    "history": history, "duration_seconds": duration, "hardware": hardware, "model": model_info,
                    "run_id": run_id, "arch": "patch_mask_pretrain", "n_features": cfg["n_features"],
                    "seed": cfg["seed"], "num_windows": {"train": len(datasets["train"])},
                    "arch_config": cfg["arch_config"], "csv_sha256": meta["csv_sha256"],
                    "lr": cfg["lr"], "weight_decay": cfg["weight_decay"], "batch_size": cfg["batch_size"]}
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    env = environment_info(device); env["created_at"] = now_iso(); env["system_memory"] = system_memory_info()
    git = git_info()
    write_json(os.path.join(run_dir, "run_meta.json"), jsonable(
        {"run_id": run_id, "created_at": env["created_at"], "git": git, "environment": env, "command": command,
         "config": jsonable(cfg), "data": {"csv": cfg["data_csv"], "csv_sha256": meta["csv_sha256"],
                                           "train_chroms": cfg["train_chroms"]},
         "status": "completed", "duration_seconds": duration}))
    concl = (f"Option 10B masked-patch pretraining {run_id}: {cfg['n_features']}f {pm_tag(model.cfg)} seed {seed}, "
             f"{cfg['epochs']} epochs on train chroms only ({len(datasets['train'])} windows); masked-patch MSE "
             f"{history[0]['train_mse']:.5f} -> {history[-1]['train_mse']:.5f}; duration {duration:.0f}s")
    if cfg["write_record"]:
        write_experiment_record(
            exp_dir, run_dir, run_id=run_id, created_at=env["created_at"],
            objective=cfg.get("objective") or "Option 10B masked-patch self-supervised pretraining (train chroms only)",
            status="completed", model_info=model_info,
            dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": meta["csv_sha256"],
                     "split": f"train={cfg['train_chroms']} (no val/test chrom loaded)", "rows": meta["csv_rows"],
                     "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "selected_cols": cfg["selected_cols"]},
            seed=cfg["seed"],
            code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                  "entrypoint": "transofritto/archzoo_hic/train_patch_mask.py --stage pretrain"},
            environment=env,
            hyperparameters={k: cfg[k] for k in ("arch_config", "lr", "weight_decay", "grad_clip", "optimizer",
                                                 "batch_size", "epochs", "n_features", "seq_len", "label_len")},
            metrics={"final": metrics_json["final"]}, eval_protocol=(
                "Self-supervised masked-patch reconstruction (MSE on masked patches) on windows of the train "
                "chromosomes only; mask_ratio random patches per window replaced by a learned mask token; "
                "no chromosome 6 / 9 window and no Hi-C target is used."),
            artifacts={"run_dir": run_dir, "checkpoints": sorted([os.path.join(run_dir, f) for f in os.listdir(run_dir) if f.endswith('.pt')]),
                       "metrics_json": os.path.join(run_dir, "metrics.json"), "train_log": os.path.join(run_dir, "train.log")},
            hardware=hardware, duration_seconds=duration, tags=(cfg["tags"] or ["patch_mask_pretrain"]) + [f"{cfg['n_features']}f"],
            conclusion=concl, notes=cfg["notes"], history=history, command=command)
    log(f"=== DONE PRETRAIN {run_id} duration={duration:.1f}s {concl} ===")
    return 0


# ---------------------------------------------------------------------------
# Fine-tuning (honest windowed protocol)
# ---------------------------------------------------------------------------
def run_finetune(a, arch_cfg, log, device, command, t_start) -> int:
    seed = int(a.seed)
    cfg0 = PatchMaskConfigs(seq_len=int(a.seq_len), enc_in=int(a.n_features), **{k: v for k, v in arch_cfg.items() if k in ALLOWED_KEYS})
    run_id = a.run_id or (f"az_patchmask_{pm_tag(cfg0)}_{a.n_features}f_{a.mode[:7]}_s{seed}"
                          + ("_pre" if a.init_from else "_scratch"))
    runs_root = a.runs_root or (OPT10_HPO_DIR if a.val_only else str(ARCHZOO_RUNS_DIR))
    exp_dir = os.path.join(a.exp_root, run_id)
    cfg = _cfg_dict(a, arch_cfg, run_id, runs_root, exp_dir)
    run_dir = cfg["run_dir"]
    os.makedirs(run_dir, exist_ok=True)
    set_seed(seed)
    log(f"=== START FINETUNE {run_id} mode={a.mode} nf={cfg['n_features']} seed={seed} val_only={cfg['val_only']} "
        f"device={device} arch={json.dumps(cfg['arch_config'])} init_from={a.init_from} lr={cfg['lr']} wd={cfg['weight_decay']} ===")
    write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
    teacher = build_teacher_for(cfg)
    os.makedirs(cfg["cache_dir"], exist_ok=True)
    th_path = (os.path.join(cfg["cache_dir"], f"thist_{'trainval' if cfg['val_only'] else 'all'}_{cfg['n_features']}f"
                                                f"_s{cfg['seq_len']}_l{cfg['label_len']}_p1.npz")
               if cfg["mode"] == "teacher_history" else None)
    datasets, meta = build_ms_datasets(
        cfg["data_csv"], n_features=cfg["n_features"], hic_col=(cfg["hic_col"] or DEFAULT_HIC_COL),
        train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"], test_chroms=cfg["test_chroms"],
        seq_len=cfg["seq_len"], label_len=cfg["label_len"], pred_len=1, scales=[], teacher_scaling="standard",
        teacher=teacher, teacher_hist_path=th_path, require_teacher_hist=(cfg["mode"] == "teacher_history"),
        device="cpu", cache_batch=512)
    if cfg["val_only"]:
        assert "test" not in datasets, "val_only must not build the test split"
    log("windows: " + json.dumps({k: v["rows"] for k, v in meta["split_summaries"].items()}))
    loaders = build_ms_loaders(datasets, batch_size=cfg["batch_size"], num_workers=0, seed=seed)

    model = build_patch_finetune(arch_hparams=cfg["arch_config"], n_features=cfg["n_features"], mode=cfg["mode"],
                                 seq_len=cfg["seq_len"], label_len=cfg["label_len"], pred_len=1).to(device)
    init_report = None
    if a.init_from:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
        if int(ck.get("n_features", -1)) != cfg["n_features"]:
            raise ValueError(f"pretrained checkpoint n_features={ck.get('n_features')} != {cfg['n_features']}")
        for kk in ("patch_len", "stride", "d_model", "n_heads", "n_layers", "d_ff", "norm_first"):
            if kk in ck.get("arch_config", {}) and ck["arch_config"][kk] != cfg["arch_config"].get(kk, PatchMaskConfigs().__dict__[kk]):
                raise ValueError(f"pretrained arch mismatch on {kk}: {ck['arch_config'][kk]} vs {cfg['arch_config'].get(kk)}")
        init_report = model.load_pretrained(ck["state_dict"])
        init_report.update({"init_from": a.init_from, "pretrain_epoch": ck.get("epoch"), "pretrain_run_id": ck.get("run_id")})
        log(f"init_from {a.init_from}: {json.dumps(init_report)}")
    params = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    log(f"model: PatchMaskFinetune params_total={params['params_total']} trainable={params['params_trainable']} "
        f"N_patches={model.embed.n_patches} steps/epoch={len(loaders['train'])}")

    history: List[Dict[str, Any]] = []
    best_val, best_epoch = float("inf"), -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_epochs, epochs_run = 0, 0
    best_path = os.path.join(run_dir, "best_model.pt")
    last_path = os.path.join(run_dir, "last_model.pt")
    val_loader = loaders["val"]
    for epoch in range(cfg["epochs"]):
        tr = train_one_epoch(model, loaders["train"], opt, device, cfg, epoch)
        ev = evaluate(model, val_loader, device, compute_metrics=False)
        vkl = float(ev["kl"])
        if not math.isfinite(vkl):
            raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
        epochs_run = epoch + 1
        if vkl < best_val - cfg["min_delta"]:
            best_val, best_epoch, bad_epochs = vkl, epochs_run, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_checkpoint(best_path, model, jsonable(cfg), {"epoch": best_epoch, "val_kl": best_val, "mode": cfg["mode"]})
        else:
            bad_epochs += 1
        rec = {"epoch": epochs_run, "train_kl": tr["train_kl"], "val_kl": vkl, "best_val_kl": best_val,
               "best_epoch": best_epoch, "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
               "steps": tr["steps"], "grad_norm": tr["last_grad_norm"], "mem_rss_mb": tr["mem_rss_mb"],
               "mem_peak_rss_mb": tr["mem_peak_rss_mb"], "mem_mps_driver_mb": tr["mem_mps_driver_mb"]}
        if device.type == "mps":
            try:
                rec["mem_mps_driver_peak_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
            except Exception:
                pass
        history.append(rec)
        log(f"epoch {epochs_run:03d} train_kl={tr['train_kl']:.5f} val_kl={vkl:.5f} best={best_val:.5f}@{best_epoch} {tr['epoch_sec']:.2f}s")
        if bad_epochs >= cfg["patience"]:
            log(f"early stop at epoch {epochs_run} (val no improvement for {cfg['patience']} epochs)")
            break
    if best_state is None:
        raise TrainingDiverged("no finite val KL reached")
    save_checkpoint(last_path, model, jsonable(cfg), {"epoch": epochs_run, "val_kl": float(history[-1]["val_kl"])})

    payload = load_model_state(best_path)
    model_best = build_patch_finetune(arch_hparams=cfg["arch_config"], n_features=cfg["n_features"], mode=cfg["mode"],
                                      seq_len=cfg["seq_len"], label_len=cfg["label_len"], pred_len=1).to(device)
    model_best.load_state_dict(payload["model_state_dict"], strict=True)
    model_best.eval()
    ve = evaluate(model_best, val_loader, device)
    reload_delta = abs(float(ve["kl"]) - float(best_val))
    log(f"VAL @ep{best_epoch}: KL={ve['metrics']['KL']:.5f} Sp={ve['metrics']['SpearmanR']:.4f} (reload delta {reload_delta:.2e})")
    test_eval = None
    if "test" in loaders:
        test_eval = evaluate(model_best, loaders["test"], device)
        log(f"TEST (once) @ep{best_epoch}: KL={test_eval['metrics']['KL']:.5f} Sp={test_eval['metrics']['SpearmanR']:.4f} "
            f"MAE={test_eval['metrics']['MAE']:.5f} Wass={test_eval['metrics']['Wasserstein']:.4f} KS={test_eval['metrics']['KSstat']:.4f}")
    duration = time.time() - t_start
    cap_binding = bool(epochs_run >= cfg["epochs"])
    final: Dict[str, Any] = {"best_val_kl": float(best_val), "best_epoch": int(best_epoch), "epochs_run": int(epochs_run),
                             "epochs_cap": int(cfg["epochs"]), "cap_binding": cap_binding,
                             "best_epoch_is_last": bool(best_epoch == epochs_run), "val": ve["metrics"],
                             "val_reload_check_abs_delta": float(reload_delta), "val_windows": int(datasets["val"].n_total)}
    if test_eval is not None:
        final["test"] = test_eval["metrics"]; final["test_windows"] = int(datasets["test"].n_total)
    pred_path = os.path.join(run_dir, "test_predictions.npz")
    npz = {"val_logp": ve["logp"], "val_y": ve["y"],
           "val_row_indices": datasets["val"].target_row_indices()[: len(ve["logp"])]}
    if test_eval is not None:
        npz.update({"test_logp": test_eval["logp"], "test_y": test_eval["y"],
                    "test_row_indices": datasets["test"].target_row_indices()[: len(test_eval["logp"])]})
    np.savez_compressed(pred_path, **npz)
    peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
    peak_mps = max((h.get("mem_mps_driver_peak_mb") or h.get("mem_mps_driver_mb") or 0) for h in history)
    eps = sorted(h["epoch_sec"] for h in history)
    hardware = {"device": str(device), "gpu_count": 1 if device.type != "cpu" else 0,
                "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                "system_memory": system_memory_info(), "epoch_sec_median": eps[len(eps) // 2],
                "steps_per_epoch": (history[0]["steps"] if history else None)}
    model_info = {"name": f"PatchMaskFinetune[{cfg['mode']}](enc_in={cfg['n_features']})", **params,
                  "arch_hparams": {**cfg["arch_config"], "seq_len": cfg["seq_len"]},
                  "n_patches": int(model_best.embed.n_patches),
                  "init_from": init_report,
                  "cond_hparams": ({"d_cond": 64, "n_heads": 4, "n_layers": 1, "d_ff": 128} if cfg["mode"] == "teacher_history" else None),
                  "teacher": ({"cell": cfg["cell"], "frozen": True, "history": "precomputed offline (ms_data)"}
                              if cfg["mode"] == "teacher_history" else None)}
    metrics_json = {"final": final, "history": history, "duration_seconds": duration, "hardware": hardware,
                    "model": model_info, "run_id": cfg["run_id"], "arch": "patch_mask_finetune", "mode": cfg["mode"],
                    "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"], "cell": cfg["cell"],
                    "data_csv": cfg["data_csv"], "csv_sha256": meta["csv_sha256"], "arch_config": cfg["arch_config"],
                    "seq_len": cfg["seq_len"], "num_windows": {k: v["rows"] for k, v in meta["split_summaries"].items()},
                    "val_only": cfg["val_only"], "lr": cfg["lr"], "weight_decay": cfg["weight_decay"],
                    "batch_size": cfg["batch_size"], "init_from": init_report}
    write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
    env = environment_info(device); env["created_at"] = now_iso(); env["system_memory"] = system_memory_info()
    git = git_info()
    write_json(os.path.join(run_dir, "run_meta.json"), jsonable(
        {"run_id": cfg["run_id"], "created_at": env["created_at"], "git": git, "environment": env, "command": command,
         "config": jsonable(cfg), "data": {"csv": cfg["data_csv"], "csv_sha256": meta["csv_sha256"],
                                           "selected_cols": cfg["selected_cols"], "train_chroms": cfg["train_chroms"],
                                           "val_chroms": cfg["val_chroms"], "test_chroms": cfg["test_chroms"]},
         "status": "completed", "duration_seconds": duration}))
    concl = (f"PatchMaskFinetune[{pm_tag(model_best.cfg)}][{cfg['mode']}] {cfg['n_features']}f seed {cfg['seed']} "
             f"{'pretrained' if a.init_from else 'from-scratch'}: best val(chr6) KL {best_val:.5f} @ep{best_epoch} "
             f"(run {epochs_run}/{cfg['epochs']}, cap_binding={cap_binding}); "
             + (f"test(chr9) KL {test_eval['metrics']['KL']:.5f}, Sp {test_eval['metrics']['SpearmanR']:.4f}; " if test_eval else "no test split; ")
             + f"reload_delta={reload_delta:.2e}")
    eval_protocol = (
        f"Windowed protocol (same windows as multiarch_hic): seq_len={cfg['seq_len']}, pred_len=1; val chr6 = "
        f"{datasets['val'].n_total} windows, test chr9 = {(datasets['test'].n_total if 'test' in datasets else 'not built')} "
        f"windows; scalers fit on train chroms only; loss KLDiv(batchmean) on LogSoftmax outputs; select/early-stop on "
        f"val chr6 KL; test chr9 evaluated once with the best-val checkpoint; GT target history never an input ({cfg['mode']}).")
    if cfg["write_record"]:
        write_experiment_record(
            exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
            objective=cfg.get("objective") or f"Option 10B masked-patch pretraining -> fine-tune ({cfg['mode']})",
            status="completed", model_info=model_info,
            dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": meta["csv_sha256"],
                     "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                     "rows": meta["csv_rows"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                     "selected_cols": cfg["selected_cols"]},
            seed=cfg["seed"],
            code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                  "entrypoint": "transofritto/archzoo_hic/train_patch_mask.py --stage finetune"},
            environment=env,
            hyperparameters={k: cfg[k] for k in ("arch_config", "mode", "init_from", "lr", "weight_decay", "grad_clip",
                                                 "lr_schedule", "optimizer", "batch_size", "epochs", "patience",
                                                 "min_delta", "n_features", "hic_col", "seq_len", "label_len")},
            metrics={"best_val_kl": best_val, "best_epoch": best_epoch, "final": final},
            eval_protocol=eval_protocol,
            artifacts={"run_dir": run_dir, "best_model": best_path, "metrics_json": os.path.join(run_dir, "metrics.json"),
                       "predictions": pred_path, "train_log": os.path.join(run_dir, "train.log")},
            hardware=hardware, duration_seconds=duration,
            tags=(cfg["tags"] or ["patch_mask"]) + [cfg["mode"], f"{cfg['n_features']}f", "pretrained" if a.init_from else "scratch"],
            conclusion=concl, notes=cfg["notes"], history=history, command=command)
    log(f"=== DONE FINETUNE {run_id} duration={duration:.1f}s {concl} ===")
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    arch_cfg = parse_arch(a)
    if a.stage == "pretrain":
        a.val_only = False
    seed = int(a.seed)
    cfg0 = PatchMaskConfigs(seq_len=int(a.seq_len), enc_in=int(a.n_features), **{k: v for k, v in arch_cfg.items() if k in ALLOWED_KEYS})
    if a.stage == "pretrain":
        run_id = a.run_id or f"opt10b_pre_{cfg0.enc_in}f_{pm_tag(cfg0)}_s{seed}"
        runs_root = a.runs_root or OPT10B_PRETRAIN_DIR
    else:
        run_id = a.run_id or (f"az_patchmask_{pm_tag(cfg0)}_{a.n_features}f_{a.mode[:7]}_s{seed}" + ("_pre" if a.init_from else "_scratch"))
        runs_root = a.runs_root or (OPT10_HPO_DIR if a.val_only else str(ARCHZOO_RUNS_DIR))
    run_dir = os.path.join(runs_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{run_id}]")
    command = format_command()
    t_start = time.time()
    device = select_device(a.device)
    try:
        if a.stage == "pretrain":
            return run_pretrain(a, arch_cfg, log, device, command, t_start)
        return run_finetune(a, arch_cfg, log, device, command, t_start)
    except Exception as e:  # noqa: BLE001
        log(f"!!! FAILED {run_id}: {type(e).__name__}: {e}")
        try:
            write_json(os.path.join(run_dir, "failure.json"), {"run_id": run_id, "error": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
        raise


if __name__ == "__main__":
    sys.exit(main())
