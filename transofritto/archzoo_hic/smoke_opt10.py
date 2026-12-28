#!/usr/bin/env python
"""Invariant / faithfulness smoke tests for Option 10A (honest GenomicBERT), CPU, deterministic.

Checks:
  A1  eval windows identical to the windowed protocol: val chr6 = 3,310 / test chr9 = 2,172 windows
      (seq_len 32); target row indices equal those of the Option 6 finals' saved predictions
  A2  prototype faithfulness: ``bert_window.GenomicBERT`` == ``repo/GenomicBert/bert_genomic.py::
      GenomicBERT`` given the same state_dict (strict load) and input -> identical log-probs
  A3  plain mode ignores the teacher history (output unchanged with perturbed history)
  A4  teacher_history mode depends on the teacher history (output changes)
  A5  teacher history semantics: cached history == teacher_prob_history(teacher, x_teacher) for the
      same fine windows (last 16 prob steps + zero pad step; no target involved)
  A6  target is never an input: forward signature takes only features; perturbing batch_y -> delta 0
  A7  reload delta == 0: checkpoint saved with save_checkpoint, reloaded into a fresh model
  A8  rt2_concat: head input dim = d_model + 1 (True) / d_model (False); the last-step 2-stage
      value has a non-zero gradient into the logits
  A9  no cross-chromosome leakage: val dataset holds chr6 windows only, test chr9 only; train
      chroms exclude 6/9; scaler means/variances come from train chroms only (chr6 rows would
      give different statistics)
  A10 log-probs are finite, normalised (sum exp == 1) and shaped [B, 16]; eval deterministic
Writes runs/archzoo/_smoke/opt10/smoke_opt10_invariants.json.
"""
from __future__ import annotations

import sys as _sys
_sys.dont_write_bytecode = True     # do not drop __pycache__ into repo/GenomicBert when importing the prototype

import importlib.util
import inspect
import json
import os
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.bert_window import (GenomicBERT, GenomicBERTConfigs, GenomicBERTWindow,
                                                  build_bert_window_model)
from transofritto.archzoo_hic.ms_data import build_ms_datasets
from transofritto.hic_hybrid.data import DEFAULT_TRAIN_CHROMS
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.multiarch_hic.data import build_full_chrom_arrays
from transofritto.multiarch_hic.run_common import load_model_state, save_checkpoint
from transofritto.multiarch_hic.teacher import load_frozen_teacher, teacher_prob_history

OUT_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt10")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, ok: bool, detail: Any = None) -> None:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=str)[:300]}", flush=True)


def main() -> int:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    csv = default_data_csv("H1")

    # ---------------- data (val_only: test split NOT built here) ----------------
    ds, meta = build_ms_datasets(csv, n_features=10, train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=[6],
                                 test_chroms=[], seq_len=32, label_len=16, pred_len=1, scales=[],
                                 teacher_scaling="standard", teacher=None, teacher_hist_path=None,
                                 require_teacher_hist=False)
    # separate build including chr9 purely to compare target row indices with the saved Option 6 predictions
    ds_full, _ = build_ms_datasets(csv, n_features=10, train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=[6],
                                   test_chroms=[9], seq_len=32, label_len=16, pred_len=1, scales=[],
                                   teacher_scaling="standard", teacher=None, teacher_hist_path=None,
                                   require_teacher_hist=False)
    ref = np.load(os.path.join(str(ARCHZOO_RUNS_DIR), "az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42",
                               "test_predictions.npz"))
    ok1 = (len(ds["val"]) == 3310 and len(ds_full["test"]) == 2172 and len(ds_full["val"]) == 3310
           and np.array_equal(ds["val"].target_row_indices(), ref["val_row_indices"])
           and np.array_equal(ds_full["test"].target_row_indices(), ref["test_row_indices"]))
    check("A1 windows/rows identical to windowed protocol", ok1,
          {"val": len(ds["val"]), "test": len(ds_full["test"]),
           "val_rows_eq_opt6_ref": bool(np.array_equal(ds["val"].target_row_indices(), ref["val_row_indices"])),
           "test_rows_eq_opt6_ref": bool(np.array_equal(ds_full["test"].target_row_indices(), ref["test_row_indices"]))})

    # ---------------- A2 prototype faithfulness ----------------
    proto_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "GenomicBert", "bert_genomic.py")
    a2_detail: Dict[str, Any] = {"prototype_path": proto_path}
    try:
        sys.path.insert(0, os.path.dirname(proto_path))
        spec = importlib.util.spec_from_file_location("bert_genomic_proto", proto_path)
        proto = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proto)          # needs data_loader.data_loader on sys.path (repo/GenomicBert)
        cfg = GenomicBERTConfigs(seq_len=32, enc_in=10, c_out=16, d_model=64, n_heads=4, num_layers=2, d_ff=128,
                                 dropout=0.1, rt2_concat=True, norm_first=False, max_len=32)
        mine = GenomicBERT(cfg).eval()
        theirs = proto.GenomicBERT(enc_in=10, c_out=16, d_model=64, n_heads=4, num_layers=2, d_ff=128,
                                   dropout=0.1, max_len=32, rt2_idx=8).eval()
        theirs.load_state_dict(mine.state_dict(), strict=True)
        x = torch.randn(7, 32, 10)
        with torch.no_grad():
            a = mine(x); b = theirs(x)
        delta = float((a - b).abs().max())
        a2_detail.update({"max_abs_delta": delta, "shape_mine": list(a.shape), "shape_proto": list(b.shape)})
        check("A2 prototype equivalence (same state_dict -> identical output)", delta < 1e-6, a2_detail)
    except Exception as e:  # noqa: BLE001
        a2_detail["error"] = f"{type(e).__name__}: {e}"
        check("A2 prototype equivalence (same state_dict -> identical output)", False, a2_detail)

    # ---------------- model-level checks (small config) ----------------
    hp = {"d_model": 48, "num_layers": 2, "n_heads": 4, "d_ff": 96, "dropout": 0.0, "rt2_concat": True,
          "norm_first": False}
    m_plain = build_bert_window_model(10, "plain", arch_hparams=hp, seq_len=32, label_len=16).eval()
    m_teach = build_bert_window_model(10, "teacher_history", arch_hparams=hp, seq_len=32, label_len=16).eval()
    B = 12
    bx = torch.randn(B, 32, 10)
    bxt = torch.softmax(torch.randn(B, 17, 16), dim=-1)
    with torch.no_grad():
        o_plain = m_plain(bx, None, None, bxt)
        o_plain_pert = m_plain(bx, None, None, torch.softmax(torch.randn(B, 17, 16), dim=-1))
        o_plain_none = m_plain(bx)
        o_teach = m_teach(bx, None, None, bxt)
        o_teach_pert = m_teach(bx, None, None, torch.softmax(torch.randn(B, 17, 16), dim=-1))
        o_teach_2 = m_teach(bx, None, None, bxt)
    d3 = max(float((o_plain - o_plain_pert).abs().max()), float((o_plain - o_plain_none).abs().max()))
    check("A3 plain ignores teacher history", d3 == 0.0, {"max_delta": d3})
    d4 = float((o_teach - o_teach_pert).abs().max())
    check("A4 teacher_history uses teacher history", d4 > 1e-4, {"max_delta": d4})
    d10 = max(float((torch.exp(o_plain).sum(-1) - 1).abs().max()), float((torch.exp(o_teach).sum(-1) - 1).abs().max()))
    ok10 = (bool(torch.isfinite(o_plain).all()) and bool(torch.isfinite(o_teach).all())
            and tuple(o_teach.shape) == (B, 16) and d10 < 1e-5 and float((o_teach - o_teach_2).abs().max()) == 0.0)
    check("A10 finite/normalised [B,16]/eval-deterministic", ok10, {"sum_exp_err": d10, "shape": list(o_teach.shape)})

    # ---------------- A5 teacher history semantics (frozen teacher) ----------------
    teacher, _info = load_frozen_teacher("H1", device=None)
    teacher.eval()
    # the same val windows WITH the offline-computed frozen-teacher history (in memory, no cache file)
    ds_teacher, _m = build_ms_datasets(csv, n_features=10, train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=[6],
                                       test_chroms=[], seq_len=32, label_len=16, pred_len=1, scales=[],
                                       teacher_scaling="standard", teacher=teacher, teacher_hist_path=None,
                                       require_teacher_hist=True)
    arrays, _meta = build_full_chrom_arrays(csv, n_features=10, hic_col="HiC", train_chroms=list(DEFAULT_TRAIN_CHROMS),
                                            val_chroms=[6], test_chroms=[9], teacher_scaling="standard")
    T6 = np.ascontiguousarray(arrays["val"][6]["T"], dtype=np.float32)     # [L, 9] teacher cols chr6
    L6 = T6.shape[0]
    ch = ds_teacher["val"].chunks[0]
    idxs = [0, 1, 57, 1000, len(ds["val"]) - 1]
    th = ch["thist"]
    max_d, pad_ok = 0.0, True
    for i in idxs:
        win = torch.from_numpy(T6[i:i + 32][None])                          # window start = i, target p = i+32
        with torch.no_grad():
            ref_h = teacher_prob_history(teacher, win, 16, 1, 16)[0].numpy()   # [17,16]
        max_d = max(max_d, float(np.abs(th[i] - ref_h).max()))
        pad_ok = pad_ok and bool(np.all(th[i, 16] == 0.0))
    # manual reconstruction of the last 16 teacher prob steps for idx 57
    i = 57
    with torch.no_grad():
        probs = torch.exp(teacher(torch.from_numpy(T6[i:i + 32][None])))[0].numpy()
    man = np.concatenate([probs[-16:], np.zeros((1, 16), np.float32)], 0)
    man_d = float(np.abs(th[i] - man).max())
    check("A5 teacher history == teacher_prob_history (16 probs + zero pad)", max_d < 1e-6 and man_d < 1e-6 and pad_ok,
          {"max_abs_delta_vs_api": max_d, "max_abs_delta_vs_manual": man_d, "pad_step_zero": pad_ok})

    # ---------------- A6 target never an input ----------------
    sig = inspect.signature(GenomicBERTWindow.forward)
    names = list(sig.parameters.keys())
    from torch.utils.data import default_collate
    batch = default_collate([ds_teacher["val"][3], ds_teacher["val"][4]])
    with torch.no_grad():
        o1 = m_teach.forward_batch(batch)
        batch2 = list(batch); batch2[-1] = torch.rand_like(batch2[-1]) * 3.0 + 1.0
        o2 = m_teach.forward_batch(tuple(batch2))
    ok6 = (names == ["self", "bx", "bc", "bm", "bxt"]) and float((o1 - o2).abs().max()) == 0.0
    check("A6 target is never an input (forward signature; batch_y perturb delta 0)", ok6,
          {"forward_params": names, "delta": float((o1 - o2).abs().max())})

    # ---------------- A7 reload delta == 0 ----------------
    tmp_ckpt = os.path.join(OUT_DIR, "_smoke_bert_ckpt.pt")
    save_checkpoint(tmp_ckpt, m_teach, {"tag": "smoke"}, {"epoch": 1, "val_kl": 0.0})
    payload = load_model_state(tmp_ckpt)
    m2 = build_bert_window_model(10, "teacher_history", arch_hparams=hp, seq_len=32, label_len=16).eval()
    m2.load_state_dict(payload["model_state_dict"], strict=True)
    with torch.no_grad():
        o3 = m2(bx, None, None, bxt)
    d7 = float((o3 - o_teach).abs().max())
    check("A7 reload delta == 0", d7 == 0.0, {"max_abs_delta": d7})
    try:
        os.remove(tmp_ckpt)
    except OSError:
        pass

    # ---------------- A8 rt2_concat ----------------
    hp_no = {**hp, "rt2_concat": False}
    m_no = build_bert_window_model(10, "plain", arch_hparams=hp_no, seq_len=32, label_len=16).eval()
    ok8 = (m_plain.net.head[0].in_features == hp["d_model"] + 1 and m_no.net.head[0].in_features == hp["d_model"])
    xg = bx.clone().requires_grad_(True)
    logits, _ = m_plain.net.forward_logits(xg)
    logits.sum().backward()
    g_last = float(xg.grad[:, -1, 8].abs().sum())
    ok8 = ok8 and g_last > 0
    check("A8 rt2_concat head dim + last-step 2-stage gradient", ok8,
          {"head_in_true": m_plain.net.head[0].in_features, "head_in_false": m_no.net.head[0].in_features,
           "grad_last_step_2stage": g_last,
           "grad_last_step_2stage_nort2": float(
               (lambda xx: (m_no.net.forward_logits(xx)[0].sum().backward(), float(xx.grad[:, -1, 8].abs().sum()))[1])(
                   bx.clone().requires_grad_(True)))})

    # ---------------- A9 no cross-chrom leakage / train-only scaler ----------------
    per_val = list(ds["val"].windows_per_chrom().keys())
    per_test = list(ds_full["test"].windows_per_chrom().keys())
    mean_tr = np.array(meta["scaler_x"]["mean"])
    # recompute the scaler on all chroms including val chr6 -> must differ (proves val was excluded)
    from transofritto.hic_hybrid.data import load_dataframe, apply_scaler
    from transofritto.multiarch_hic.data import feature_cols
    cols = feature_cols(10, "HiC")
    df_all = load_dataframe(csv, cols, list(cols[:9]), ["target_1"], allow_missing_hic=False)
    Xall = df_all[cols].to_numpy(dtype=np.float64)
    mean_all = Xall.mean(axis=0)
    Xtr = np.concatenate([arrays["train"][c]["X"] for c in arrays["train"]], 0)
    ok9 = (per_val == [6] and per_test == [9] and 6 not in arrays["train"] and 9 not in arrays["train"]
           and float(np.abs(Xtr.mean(axis=0)).max()) < 1e-3 and float(np.abs(mean_tr - mean_all).max()) > 1e-4)
    check("A9 no cross-chrom leakage; train-only scaler", ok9,
          {"val_chroms": per_val, "test_chroms": per_test, "train_has_6_9": [6 in arrays["train"], 9 in arrays["train"]],
           "train_z_mean_abs_max": float(np.abs(Xtr.mean(axis=0)).max()),
           "scaler_mean_vs_all_chroms_diff": float(np.abs(mean_tr - mean_all).max())})

    n_pass = sum(1 for r in RESULTS if r["pass"])
    out = {"n_checks": len(RESULTS), "n_pass": n_pass, "elapsed_sec": time.time() - t0, "results": RESULTS}
    write_json(os.path.join(OUT_DIR, "smoke_opt10_invariants.json"), out)
    print(f"\n{n_pass}/{len(RESULTS)} checks passed, {time.time() - t0:.1f}s -> {OUT_DIR}/smoke_opt10_invariants.json")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
