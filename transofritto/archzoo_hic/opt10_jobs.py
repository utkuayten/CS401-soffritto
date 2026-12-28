#!/usr/bin/env python
"""Job-file builders for Option 10 (GenomicBERT A + masked-patch B), used with ``run_opt10_jobs.py``.

Pure helpers (no compute): each function returns a job dict with the exact command-line arguments
of ``train_bert_window.py`` / ``train_patch_mask.py``; ``write_jobs`` saves the JSON job file
(kept under ``runs/archzoo/_opt10_hpo/<stage>/jobs.json`` for reproducibility).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ARCHZOO_RUNS = os.path.join(PROJECT, "runs", "archzoo")
OPT10_HPO = os.path.join(ARCHZOO_RUNS, "_opt10_hpo")
OPT10B_PRETRAIN = os.path.join(ARCHZOO_RUNS, "_opt10b_pretrain")
BERT_SCRIPT = "repo/transofritto/archzoo_hic/train_bert_window.py"
PATCH_SCRIPT = "repo/transofritto/archzoo_hic/train_patch_mask.py"
BERT_KEYS = ("d_model", "num_layers", "n_heads", "d_ff", "dropout", "rt2_concat", "norm_first")
PATCH_KEYS = ("patch_len", "stride", "d_model", "n_heads", "n_layers", "d_ff", "dropout", "norm_first", "mask_ratio")


def bert_arch(cfg: dict) -> dict:
    return {k: cfg[k] for k in BERT_KEYS if k in cfg}


def patch_arch(cfg: dict) -> dict:
    return {k: cfg[k] for k in PATCH_KEYS if k in cfg}


def bert_job(run_id, cfg, mode, nf, seq_len, lr, wd, batch, epochs, patience, seed, runs_root, val_only,
             tag, min_delta=1e-5, objective=None):
    args = ["--arch_config", json.dumps(bert_arch(cfg)), "--mode", mode, "--n_features", str(nf),
            "--seq_len", str(seq_len), "--lr", str(lr), "--weight_decay", str(wd), "--batch_size", str(batch),
            "--epochs", str(epochs), "--patience", str(patience), "--min_delta", str(min_delta),
            "--seed", str(seed), "--run_id", run_id, "--runs_root", runs_root]
    if val_only:
        args += ["--val_only", "--no_record"]
    if objective:
        args += ["--objective", objective]
    if tag:
        args += ["--tags"] + ([tag] if isinstance(tag, str) else list(tag))
    return {"run_id": run_id, "script": BERT_SCRIPT, "args": args, "runs_root": runs_root, "val_only": bool(val_only),
            "tag": tag, "meta": {"n_features": nf, "mode": mode, "seq_len": seq_len, "lr": lr, "wd": wd,
                                 "batch": batch, "epochs": epochs, "patience": patience, "seed": seed,
                                 "arch": bert_arch(cfg)}}


def patch_pretrain_job(run_id, cfg, nf, seq_len, lr, wd, batch, epochs, ckpt_epochs, seed, tag,
                       objective=None, runs_root=None):
    runs_root = runs_root or OPT10B_PRETRAIN
    args = ["--stage", "pretrain", "--arch_config", json.dumps(patch_arch(cfg)), "--n_features", str(nf),
            "--seq_len", str(seq_len), "--lr", str(lr), "--weight_decay", str(wd), "--batch_size", str(batch),
            "--epochs", str(epochs), "--ckpt_epochs", str(ckpt_epochs), "--seed", str(seed),
            "--run_id", run_id, "--runs_root", runs_root]
    if objective:
        args += ["--objective", objective]
    if tag:
        args += ["--tags"] + ([tag] if isinstance(tag, str) else list(tag))
    return {"run_id": run_id, "script": PATCH_SCRIPT, "args": args, "runs_root": runs_root, "val_only": False,
            "tag": tag, "meta": {"n_features": nf, "seq_len": seq_len, "lr": lr, "wd": wd, "batch": batch,
                                 "epochs": epochs, "seed": seed, "arch": patch_arch(cfg)}}


def patch_ft_job(run_id, cfg, mode, nf, seq_len, lr, wd, batch, epochs, patience, seed, init_from, runs_root,
                 val_only, tag, min_delta=1e-5, objective=None):
    args = ["--stage", "finetune", "--arch_config", json.dumps(patch_arch(cfg)), "--mode", mode,
            "--n_features", str(nf), "--seq_len", str(seq_len), "--lr", str(lr), "--weight_decay", str(wd),
            "--batch_size", str(batch), "--epochs", str(epochs), "--patience", str(patience),
            "--min_delta", str(min_delta), "--seed", str(seed), "--run_id", run_id, "--runs_root", runs_root]
    if init_from:
        args += ["--init_from", init_from]
    if val_only:
        args += ["--val_only", "--no_record"]
    if objective:
        args += ["--objective", objective]
    if tag:
        args += ["--tags"] + ([tag] if isinstance(tag, str) else list(tag))
    return {"run_id": run_id, "script": PATCH_SCRIPT, "args": args, "runs_root": runs_root, "val_only": bool(val_only),
            "tag": tag, "meta": {"n_features": nf, "mode": mode, "seq_len": seq_len, "lr": lr, "wd": wd,
                                 "batch": batch, "epochs": epochs, "patience": patience, "seed": seed,
                                 "init_from": init_from, "arch": patch_arch(cfg)}}


def write_jobs(path, jobs, title, concurrency=3):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"title": title, "concurrency": int(concurrency), "jobs": jobs}, f, indent=2)
    print(f"wrote {path}: {len(jobs)} jobs, concurrency {concurrency}")
    return path
