#!/usr/bin/env python
"""Invariant tests + tiny smoke training runs for the multiarch_hic package.

Sections
--------
A. Data invariants: identical eval windows across 9f/10f and architectures, scalers fit on
   train chroms only, 10th (Hi-C) column standardised with nonzero variance, parity with
   hic_hybrid's datasets/scalers/teacher scaling, Soffritto full-chrom arrays aligned with
   windowed target rows.
B. Model invariants (all arch x mode x 9f/10f, on MPS): forward shape (B, 1, 16), finite
   loss/log-probs, teacher-history tensor == exp(teacher(x_teacher)) last 16 steps + zero
   pad, teacher frozen/eval, no GT target leakage (perturb batch_y -> identical output;
   perturb x_teacher -> different output only in teacher_history mode), checkpoint
   save/reload consistency <= 1e-6 on CPU and MPS, metric parity with hic_hybrid.
C. Soffritto invariants: strict frozen-teacher load + identical full-chrom forward,
   hidden-carry semantics, window-matched row alignment.
D. Repo-equivalence checks (subprocess per arch): plain iTransformer/PatchTST match the repo
   models exactly; Autoformer repo bugs reproduced + our fixed adaptation matches where the
   repo code works.
E. Smoke training: 2 epochs x (few steps) for all 14 conditions via the real CLI on MPS
   (Soffritto 9f/10f; Autoformer/iTransformer/PatchTST x 9f/10f x plain/teacher_history).

Writes ``<out_dir>/smoke_invariants.json``, ``smoke_runs.json`` and ``SMOKE_REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # <repo> (repo/transofritto/multiarch_hic -> repo)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid import data as hh_data
from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS, SOFFRITTO_TEACHER_COLS, TARGET_COLS,
                                          apply_scaler, build_datasets, fit_scaler)
from transofritto.hic_hybrid.exp import compute_metrics_from_logp as hh_compute_metrics
from transofritto.hic_hybrid.exp import _kl_loss as hh_kl_loss
from transofritto.hic_hybrid.model import load_teacher
from transofritto.hic_hybrid.paths import EXP_ROOT_DEFAULT, TEACHER_REGISTRY

from transofritto.multiarch_hic.config import (ARCH_DEFAULTS, ARCH_HPARAM_KEYS, COND_DEFAULTS,
                                               suite_conditions)
from transofritto.multiarch_hic.data import (BASE_FEATURE_COLS, build_full_chrom_arrays,
                                             build_window_data, feature_cols)
from transofritto.multiarch_hic.metrics import compute_metrics_from_logp, kl_loss
from transofritto.multiarch_hic.models import (build_soffritto, build_window_model,
                                                count_params, materialize_window_model)
from transofritto.multiarch_hic.paths import SMOKE_ROOT, default_data_csv
from transofritto.multiarch_hic.run_common import evaluate_soffritto_full_chrom, save_checkpoint
from transofritto.multiarch_hic.teacher import (load_frozen_teacher, teacher_prob_history)

PY = sys.executable
TRAIN_SCRIPT = os.path.join(HERE, "train_multiarch.py")
EQUIV_SCRIPT = os.path.join(HERE, "checks_repo_equivalence.py")


class _SynthDS:
    """Tiny synthetic windowed dataset for dry materialisation / invariant tests."""

    def __init__(self, n_features: int, n: int = 2):
        self.nf = n_features
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(1000 + i)
        bx = torch.randn(32, self.nf, generator=g)
        by = torch.softmax(torch.randn(17, 16, generator=g), dim=-1)
        bxm = torch.randn(32, 2, generator=g)
        bym = torch.randn(17, 2, generator=g)
        bxt = torch.randn(32, 9, generator=g)
        return bx, by, bxm, bym, bxt


# ---------------------------------------------------------------------------
# A. Data invariants
# ---------------------------------------------------------------------------
def check_data_invariants(device: torch.device) -> Dict[str, Any]:
    res: Dict[str, Any] = {"ok": True, "checks": {}}
    csv = default_data_csv("H1")
    assert os.path.basename(csv) == "H1_genomic_hic.csv", csv

    ds9, meta9 = build_window_data(csv, n_features=9)
    ds10, meta10 = build_window_data(csv, n_features=10, hic_col="HiC")

    # 1) identical window counts across 9f/10f (and therefore across arch/mode: windows only
    #    depend on chrom layout + seq_len + pred_len)
    counts = {sp: int(len(ds10[sp])) for sp in ("train", "val", "test")}
    counts9 = {sp: int(len(ds9[sp])) for sp in ("train", "val", "test")}
    res["checks"]["window_counts_10f"] = counts
    res["checks"]["window_counts_9f"] = counts9
    win_ok = counts == counts9
    res["checks"]["window_counts_identical_9f_10f"] = win_ok
    if os.path.basename(csv) == "H1_genomic_hic.csv":
        win_ok = win_ok and counts == {"train": 46584, "val": 3310, "test": 2172}
    res["checks"]["window_counts_H1_expected"] = win_ok

    # 2) feature columns
    cols_ok = (meta9["selected_cols"] == BASE_FEATURE_COLS
               and meta10["selected_cols"] == BASE_FEATURE_COLS + ["HiC"]
               and meta10["enc_in"] == 10 and meta9["enc_in"] == 9)
    res["checks"]["feature_cols_ok"] = cols_ok

    # 3) scaler fit on TRAIN chroms only
    import pandas as pd
    df = pd.read_csv(csv)
    m_train = df["chrom"].isin(list(DEFAULT_TRAIN_CHROMS)).to_numpy()
    m_val = df["chrom"].isin(list(DEFAULT_VAL_CHROMS)).to_numpy()
    X_raw = df[meta10["selected_cols"]].to_numpy(dtype=np.float64)
    rec_mean = X_raw[m_train].mean(axis=0)
    rec_scale = X_raw[m_train].std(axis=0, ddof=0)
    rec_scale = np.where(rec_scale == 0, 1.0, rec_scale)
    cached_mean = np.asarray(meta10["scaler_x"]["mean"])
    cached_scale = np.asarray(meta10["scaler_x"]["scale"])
    scaler_train_only = bool(np.allclose(rec_mean, cached_mean, atol=1e-9, rtol=0)
                             and np.allclose(rec_scale, cached_scale, atol=1e-9, rtol=0))
    # if the scaler had been fit on all rows (or val rows), stats would differ
    all_mean = X_raw.mean(axis=0)
    all_scale = X_raw.std(axis=0, ddof=0)
    all_scale = np.where(all_scale == 0, 1.0, all_scale)
    val_only_mean = X_raw[m_val].mean(axis=0)
    # the Hi-C column is roughly standardised genome-wide, so compare tightly (1e-6)
    differs_from_all = bool(np.any(np.abs(all_mean - cached_mean) > 1e-6)
                            or np.any(np.abs(all_scale - cached_scale) > 1e-6))
    differs_from_val = bool(np.abs(val_only_mean[9] - cached_mean[9]) > 1e-3)
    res["checks"]["scaler_fit_on_train_only"] = scaler_train_only
    res["checks"]["scaler_10th_col_mean_train_vs_all_vs_val"] = [
        float(cached_mean[9]), float(all_mean[9]), float(val_only_mean[9])]
    res["checks"]["scaler_differs_from_all_row_fit"] = differs_from_all
    res["checks"]["scaler_differs_from_val_fit"] = differs_from_val

    # 4) 10th (Hi-C) column: nonzero raw variance + standardised properly on train
    x10_train = ds10["train"].data_x
    hic_raw_std = float(X_raw[m_train, 9].std(ddof=0))
    hic_train_mean = float(x10_train[:, 9].mean())
    hic_train_std = float(x10_train[:, 9].std(ddof=0))
    hic_val = ds10["val"].data_x[:, 9]
    hic_ok = (hic_raw_std > 1e-3 and abs(hic_train_mean) < 1e-5
              and abs(hic_train_std - 1.0) < 1e-4
              and abs(float(hic_val.mean())) > 1e-3)  # val uses train stats -> not re-centred
    res["checks"]["hic_col"] = {"raw_std_train": hic_raw_std, "train_mean": hic_train_mean,
                                "train_std": hic_train_std, "val_mean": float(hic_val.mean()),
                                "val_std": float(hic_val.std(ddof=0))}
    res["checks"]["hic_col_standardised_ok"] = bool(hic_ok)
    # 9f dataset's last column is '2-stage', 10f's 10th is HiC; first 9 columns identical
    same9 = bool(np.array_equal(ds10["val"].data_x[:, :9], ds9["val"].data_x[:, :9]))
    res["checks"]["first9_cols_identical_9f_10f"] = same9

    # 5) parity with hic_hybrid's build_datasets (same windows, data, teacher scaling)
    hh_ds, hh_meta = build_datasets(csv, selected_cols=meta10["selected_cols"],
                                    teacher_cols=list(SOFFRITTO_TEACHER_COLS),
                                    target_cols=list(TARGET_COLS), seq_len=32, label_len=16,
                                    pred_len=1, scale_x=True, teacher_scaling="standard")
    parity = True
    for sp in ("train", "val", "test"):
        parity = parity and (len(hh_ds[sp]) == len(ds10[sp]))
    for idx in (0, 17, len(ds10["val"]) - 1):
        a = ds10["val"][idx]
        b = hh_ds["val"][idx]
        parity = parity and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    parity = parity and (meta10["scaler_x"] == hh_meta["scaler_x"]) and \
        (meta10["scaler_teacher"] == hh_meta["scaler_teacher"])
    res["checks"]["hic_hybrid_dataset_parity"] = bool(parity)
    res["checks"]["teacher_scaler_columns"] = meta10["teacher_cols"]
    res["checks"]["teacher_scaling"] = meta10["teacher_scaling"]
    # teacher input uses 9 columns (never Hi-C)
    res["checks"]["teacher_input_dim_9"] = int(ds10["train"][0][4].shape[-1]) == 9

    # 6) Soffritto full-chrom arrays: same scaler, aligned rows, window-matched slice
    arr10, fmeta = build_full_chrom_arrays(csv, n_features=10, hic_col="HiC")
    arr9, _ = build_full_chrom_arrays(csv, n_features=9)
    same_scaler = (fmeta["scaler_x"] == meta10["scaler_x"]
                   and fmeta["scaler_teacher"] == meta10["scaler_teacher"])
    res["checks"]["fullchrom_scaler_equals_window_scaler"] = bool(same_scaler)
    same_val_x = bool(np.array_equal(np.concatenate([arr10["val"][6]["X"]]), ds10["val"].data_x))
    same_val_y = bool(np.array_equal(np.concatenate([arr10["val"][6]["Y"]]), ds10["val"].data_y))
    row_idx = arr10["val"][6]["row_idx"]
    tgt_rows = ds10["val"].target_row_indices()
    wm_ok = bool(np.array_equal(tgt_rows, row_idx[32:]))
    avail_windows = bool(np.array_equal(tgt_rows, ds10["val"].row_indices[ds10["val"].valid_starts + 32]))
    res["checks"]["fullchrom_val_rows_equal_window_data"] = bool(same_val_x and same_val_y)
    res["checks"]["soffritto_window_matched_rows_aligned"] = wm_ok and avail_windows
    lens = {int(c): int(arr10["train"][c]["X"].shape[0]) for c in arr10["train"]}
    expected_train_windows = sum(max(0, L - 32) for L in lens.values())
    res["checks"]["sum_train_windows_from_chrom_lengths"] = expected_train_windows
    res["checks"]["fullchrom_9f_10f_same_first9"] = bool(
        np.array_equal(arr10["val"][6]["X"][:, :9], arr9["val"][6]["X"]))
    res["checks"]["fullchrom_csv_rows"] = {sp: int(sum(v["X"].shape[0] for v in d.values()))
                                           for sp, d in arr10.items()}

    ok_keys = ["window_counts_identical_9f_10f", "window_counts_H1_expected", "feature_cols_ok",
               "scaler_fit_on_train_only", "scaler_differs_from_all_row_fit",
               "scaler_differs_from_val_fit", "hic_col_standardised_ok",
               "first9_cols_identical_9f_10f", "hic_hybrid_dataset_parity", "teacher_input_dim_9",
               "fullchrom_scaler_equals_window_scaler", "fullchrom_val_rows_equal_window_data",
               "soffritto_window_matched_rows_aligned", "fullchrom_9f_10f_same_first9"]
    res["ok"] = all(bool(res["checks"][k]) for k in ok_keys)
    return res


# ---------------------------------------------------------------------------
# B. Model invariants
# ---------------------------------------------------------------------------
def _hp(arch):
    return {k: ARCH_DEFAULTS[arch][k] for k in ARCH_HPARAM_KEYS[arch]}


def _build(arch, nf, mode, teacher, device):
    m = build_window_model(arch, nf, mode,
                           teacher=(teacher if mode == "teacher_history" else None),
                           arch_hparams=_hp(arch), cond_hparams=COND_DEFAULTS)
    materialize_window_model(m, _SynthDS(nf), device, n_items=2)
    return m


def check_model_invariants(device: torch.device) -> Dict[str, Any]:
    res: Dict[str, Any] = {"ok": True, "per_condition": {}}
    teacher, tinfo = load_frozen_teacher("H1", device=None)
    teacher_frozen = all(not p.requires_grad for p in teacher.parameters()) and not teacher.training

    # teacher-history tensor exactness
    with torch.no_grad():
        x_t = torch.randn(6, 32, 9)
        ref_lp = teacher(x_t)
        ref_hist = torch.cat([torch.exp(ref_lp)[:, -16:, :], torch.zeros(6, 1, 16)], dim=1)
    hist = teacher_prob_history(teacher, x_t, 16, 1, 16)
    hist_equal = bool(torch.equal(hist, ref_hist))
    hist_pad_zero = bool(float(hist[:, -1, :].abs().max()) == 0.0)
    res["teacher"] = {"frozen": teacher_frozen, "history_tensor_exact": hist_equal,
                      "zero_pad_step": hist_pad_zero, "history_shape": list(hist.shape),
                      "ckpt": tinfo["ckpt_path"], "hidden": tinfo["hidden_dim"],
                      "layers": tinfo["num_layers"],
                      "history_sum_per_step_max_err": float((hist[:, :16].sum(-1) - 1).abs().max())}

    for arch in ("autoformer", "itransformer", "patchtst"):
        for nf in (9, 10):
            for mode in ("plain", "teacher_history"):
                key = f"{arch}_{nf}f_{mode}"
                torch.manual_seed(0)
                m = _build(arch, nf, mode, teacher, device)
                m.eval()
                B = 4
                g = torch.Generator().manual_seed(7)
                bx = torch.randn(B, 32, nf, generator=g).to(device)
                by = torch.softmax(torch.randn(B, 17, 16, generator=g), dim=-1).to(device)
                bxm = torch.randn(B, 32, 2, generator=g).to(device)
                bym = torch.randn(B, 17, 2, generator=g).to(device)
                bxt = torch.randn(B, 32, 9, generator=g).to(device)

                with torch.no_grad():
                    out = m(bx, bxm, batch_x_teacher=(bxt if mode == "teacher_history" else None),
                            batch_x_mark_dec=bym)
                shape_ok = tuple(out.shape) == (B, 1, 16)
                finite = bool(torch.isfinite(out).all())
                logprob_norm = float(out.exp().sum(-1).sub(1.0).abs().max())
                loss = kl_loss(out, by[:, -1:, :])
                loss_finite = bool(torch.isfinite(loss))

                # GT-leakage: perturb seq_y (batch_y) via forward_batch -> identical output
                with torch.no_grad():
                    out_fb = m.forward_batch((bx, by, bxm, bym, bxt))
                    by_pert = torch.rand_like(by) * 100.0 - 50.0
                    out_by_pert = m.forward_batch((bx, by_pert, bxm, bym, bxt))
                    out_xt_pert = m(bx, bxm, batch_x_teacher=(bxt + 1.0 if mode == "teacher_history" else bxt),
                                    batch_x_mark_dec=bym)
                y_leak = float((out_by_pert - out_fb).abs().max())
                same_as_direct = float((out_fb - out).abs().max())
                xt_pert_diff = float((out_xt_pert - out).abs().max())

                # teacher stays eval after model.train()
                m.train()
                teacher_eval_after_train = (m.teacher is None) or (not m.teacher.training)
                m.eval()

                # checkpoint save/reload consistency on CPU and MPS
                reload_res = {}
                for dev_name, dev in (("cpu", torch.device("cpu")), ("mps", device)):
                    m2 = build_window_model(arch, nf, mode,
                                            teacher=(teacher if mode == "teacher_history" else None),
                                            arch_hparams=_hp(arch), cond_hparams=COND_DEFAULTS)
                    materialize_window_model(m2, _SynthDS(nf), dev, n_items=2)
                    ck = os.path.join(str(SMOKE_ROOT), "_ckpt_test.pt")
                    save_checkpoint(ck, m, {"arch": arch, "nf": nf, "mode": mode}, {"epoch": 1})
                    payload = torch.load(ck, map_location="cpu", weights_only=False)
                    m2.load_state_dict(payload["model_state_dict"], strict=True)
                    m2.to(dev); m2.eval()
                    with torch.no_grad():
                        o_ref = m.to(dev).eval()(bx.to(dev), bxm.to(dev),
                                                 batch_x_teacher=(bxt.to(dev) if mode == "teacher_history" else None),
                                                 batch_x_mark_dec=bym.to(dev))
                        o_new = m2(bx.to(dev), bxm.to(dev),
                                   batch_x_teacher=(bxt.to(dev) if mode == "teacher_history" else None),
                                   batch_x_mark_dec=bym.to(dev))
                    reload_res[dev_name] = float((o_ref - o_new).abs().max())
                    m.to(device)
                os.remove(ck)
                ok = (shape_ok and finite and loss_finite and logprob_norm < 1e-5
                      and y_leak == 0.0 and same_as_direct == 0.0
                      and ((mode == "plain" and xt_pert_diff == 0.0) or
                           (mode == "teacher_history" and xt_pert_diff > 1e-6))
                      and teacher_eval_after_train
                      and max(reload_res.values()) <= 1e-6)
                res["per_condition"][key] = {
                    "ok": bool(ok), "shape": list(out.shape), "finite": finite,
                    "logprob_norm_max_err": logprob_norm, "loss": float(loss),
                    "batch_y_perturb_max_diff": y_leak, "forward_batch_vs_direct": same_as_direct,
                    "x_teacher_perturb_max_diff": xt_pert_diff,
                    "teacher_eval_after_model_train": bool(teacher_eval_after_train),
                    "reload_max_abs_diff": reload_res,
                    "params": count_params(m),
                }
                res["ok"] = res["ok"] and ok

    # metric parity with hic_hybrid (same function object + manual checks)
    rng = np.random.default_rng(1234)
    logits = rng.normal(size=(64, 16)) * 2.0
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    y = np.exp(rng.normal(size=(64, 16)))
    y = y / y.sum(axis=1, keepdims=True)
    m_a = compute_metrics_from_logp(logp, y)
    m_h = hh_compute_metrics(logp, y)
    lp_t = torch.from_numpy(logp.astype(np.float32)).reshape(64, 1, 16).requires_grad_(False)
    y_t = torch.from_numpy(y.astype(np.float32)).reshape(64, 1, 16)
    kl_manual = F.kl_div(torch.from_numpy(logp), torch.from_numpy(y), reduction="batchmean").item()
    kl_loss_parity = float(abs(kl_loss(lp_t, y_t).item() - hh_kl_loss(lp_t, y_t).item()))
    res["metrics"] = {
        "same_function_object": compute_metrics_from_logp is hh_compute_metrics,
        "identical_dict": m_a == m_h,
        "KL": m_a["KL"], "KL_manual_batchmean": kl_manual,
        "KL_abs_diff_vs_manual": abs(m_a["KL"] - kl_manual),
        "kl_loss_vs_hic_hybrid_kl_loss_abs_diff": kl_loss_parity,
        "keys": sorted(m_a.keys()),
    }
    res["ok"] = res["ok"] and (compute_metrics_from_logp is hh_compute_metrics) and (m_a == m_h) \
        and abs(m_a["KL"] - kl_manual) < 1e-9 and kl_loss_parity == 0.0
    return res


# ---------------------------------------------------------------------------
# C. Soffritto invariants
# ---------------------------------------------------------------------------
def check_soffritto_invariants(device: torch.device) -> Dict[str, Any]:
    res: Dict[str, Any] = {"ok": True, "checks": {}}
    reg = TEACHER_REGISTRY["H1"]
    teacher, _ = load_teacher(reg["ckpt"], reg["hidden"], reg["layers"])
    ours = build_soffritto(9, hidden_dim=64, num_layers=4)
    ours.load_state_dict(teacher.state_dict(), strict=True)
    res["checks"]["strict_load_frozen_teacher_ckpt"] = True
    x = torch.randn(2, 50, 9)
    teacher.eval(); ours.eval()
    with torch.no_grad():
        d1 = float((ours(x) - teacher(x)).abs().max())
        out, hx = ours.forward_with_state(x, ours.init_hidden(2))
        d2 = float((out - ours(x)).abs().max())
    res["checks"]["matches_frozen_teacher_module"] = d1
    res["checks"]["zero_hidden_state_equals_fresh"] = d2
    res["checks"]["module_names"] = sorted(k.split(".")[0] for k in dict(ours.named_children()).keys())

    # 10 features: forward shape (1, L, 16), log-probs normalised
    m10 = build_soffritto(10, hidden_dim=64, num_layers=4).to(device).eval()
    with torch.no_grad():
        o = m10(torch.randn(1, 128, 10, device=device))
    res["checks"]["10f_forward_shape"] = list(o.shape)
    res["checks"]["10f_logprob_norm_err"] = float(o.exp().sum(-1).sub(1.0).abs().max())
    # hidden carry semantics: chunked forward with carried hidden differs from fresh-hidden chunks
    # (backward direction restarts per chunk; forward direction is carried, detached)
    xl = torch.randn(1, 64, 10, device=device)
    m10.train()
    a, hx = m10.forward_with_state(xl[:, :32], m10.init_hidden(1, device=device))
    b_carry, _ = m10.forward_with_state(xl[:, 32:], hx)
    b_fresh, _ = m10.forward_with_state(xl[:, 32:], m10.init_hidden(1, device=device))
    res["checks"]["hidden_carry_changes_second_chunk_max_diff"] = float((b_carry - b_fresh).abs().max())
    res["checks"]["hidden_carry_semantics"] = bool(float((b_carry - b_fresh).abs().max()) > 1e-6)

    # full-chrom eval works and equals manual metric computation; window-matched subset size
    arr, _ = build_full_chrom_arrays(default_data_csv("H1"), n_features=10, hic_col="HiC")
    ev = evaluate_soffritto_full_chrom(m10, {6: arr["val"][6]}, device)
    L6 = int(arr["val"][6]["X"].shape[0])
    res["checks"]["fullchrom_val_rows"] = L6
    res["checks"]["window_matched_rows"] = ev["window_matched_rows"]
    res["checks"]["window_matched_rows_expected"] = L6 - 32
    res["checks"]["fullchrom_metrics_finite"] = bool(np.isfinite(ev["kl"]) and np.isfinite(ev["metrics"]["SpearmanR"]))
    res["checks"]["window_matched_metrics_finite"] = bool(np.isfinite(ev["window_matched_metrics"]["KL"]))
    ok = (d1 <= 1e-5 and d2 <= 1e-6
          and tuple(o.shape) == (1, 128, 16)
          and res["checks"]["10f_logprob_norm_err"] < 1e-5
          and res["checks"]["hidden_carry_semantics"]
          and ev["window_matched_rows"] == L6 - 32
          and res["checks"]["fullchrom_metrics_finite"]
          and res["checks"]["window_matched_metrics_finite"])
    res["ok"] = bool(ok)
    return res


# ---------------------------------------------------------------------------
# D. Repo equivalence (subprocess per arch)
# ---------------------------------------------------------------------------
def check_repo_equivalence() -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    out = {}
    ok = True
    for arch in ("itransformer", "patchtst", "autoformer"):
        p = subprocess.run([PY, EQUIV_SCRIPT, "--arch", arch], capture_output=True, text=True,
                           env=env, timeout=600)
        last = [ln for ln in p.stdout.strip().splitlines() if ln.strip().startswith("{")]
        entry = json.loads(last[-1]) if last else {"arch": arch, "ok": False,
                                                   "stderr": p.stderr[-800:]}
        entry["returncode"] = p.returncode
        out[arch] = entry
        ok = ok and bool(entry.get("ok")) and p.returncode == 0
    return {"ok": bool(ok), "per_arch": out}


# ---------------------------------------------------------------------------
# E. Smoke training runs via the real CLI (all 14 conditions)
# ---------------------------------------------------------------------------
def smoke_run_id(arch: str, nf: int, mode: str) -> str:
    m = "plain" if mode == "plain" else "teacher"
    return f"multiarch_smoke_{arch}_{nf}f_{m}_s42"


def run_smoke_trainings(device: str, smoke_root: str, exp_root: str) -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    results: List[Dict[str, Any]] = []
    for cond in suite_conditions():
        arch, nf, mode = cond["arch"], cond["n_features"], cond["mode"]
        rid = smoke_run_id(arch, nf, mode)
        run_dir = os.path.join(smoke_root, rid)
        metrics_path = os.path.join(run_dir, "metrics.json")
        if os.path.isfile(metrics_path):
            # resumable smoke: reuse an existing completed run
            m = json.load(open(metrics_path))
            fin = m["final"]
            smoke_ok = bool(np.isfinite(fin["best_val_kl"]) and np.isfinite(fin["test"]["KL"])
                            and fin.get("val_reload_check_abs_delta", 0.0) <= 1e-6)
            if arch == "soffritto":
                smoke_ok = smoke_ok and bool(np.isfinite(fin["test_window_matched"]["KL_batchmean_rows"]))
            results.append({"run_id": rid, "arch": arch, "n_features": nf, "mode": mode,
                            "status": "completed (cached)", "run_dir": run_dir,
                            "best_val_kl": fin["best_val_kl"],
                            "test_kl": fin["test"]["KL"], "epochs_run": fin["epochs_run"],
                            "epoch_sec": [h["epoch_sec"] for h in m["history"]],
                            "val_reload_check_abs_delta": fin.get("val_reload_check_abs_delta"),
                            "smoke_ok": smoke_ok})
            continue
        cmd = [PY, TRAIN_SCRIPT, "--arch", arch, "--cell", "H1", "--n_features", str(nf),
               "--hic_col", "HiC", "--mode", mode, "--epochs", "2", "--patience", "35",
               "--seed", "42", "--device", device, "--log_every", "2",
               "--run_id", rid, "--runs_root", smoke_root, "--exp_root", exp_root,
               "--tags", "multiarch", "smoke"]
        if arch == "soffritto":
            cmd += ["--max_chunks_per_epoch", "8"]
        else:
            cmd += ["--max_steps_per_epoch", "4", "--max_val_batches", "2", "--max_test_batches", "2"]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
        dur = time.time() - t0
        entry = {"run_id": rid, "arch": arch, "n_features": nf, "mode": mode,
                 "returncode": p.returncode, "wall_s": round(dur, 1), "run_dir": run_dir}
        if p.returncode == 0 and os.path.isfile(metrics_path):
            m = json.load(open(metrics_path))
            fin = m["final"]
            test_kl = fin["test"]["KL"]
            entry.update({
                "status": "completed",
                "epochs_run": fin["epochs_run"], "best_epoch": fin["best_epoch"],
                "best_val_kl": fin["best_val_kl"], "test_kl": test_kl,
                "val_reload_check_abs_delta": fin.get("val_reload_check_abs_delta"),
                "finite": bool(np.isfinite(fin["best_val_kl"]) and np.isfinite(test_kl)),
                "params_trainable": m["model"]["params_trainable"],
                "epoch_sec": [h["epoch_sec"] for h in m["history"]],
            })
            if arch == "soffritto":
                entry["test_window_matched_kl"] = fin["test_window_matched"]["KL_batchmean_rows"]
                entry["finite"] = bool(entry["finite"] and np.isfinite(entry["test_window_matched_kl"]))
            entry["smoke_ok"] = bool(entry["finite"] and fin.get("val_reload_check_abs_delta", 0.0) <= 1e-6)
        else:
            entry.update({"status": "failed", "stderr_tail": p.stderr[-1200:], "smoke_ok": False})
        results.append(entry)
        print(f"[smoke] {rid}: rc={p.returncode} wall={dur:.1f}s "
              f"val={entry.get('best_val_kl')} test={entry.get('test_kl')} ok={entry.get('smoke_ok')}",
              flush=True)
    return {"ok": all(r.get("smoke_ok") for r in results), "runs": results}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def write_report(out_dir: str, inv: Dict[str, Any], runs: Dict[str, Any]) -> None:
    L = ["# multiarch_hic — smoke test & invariant report", "",
         f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    L += ["## Summary", "",
          f"- data invariants: **{inv['data']['ok']}**",
          f"- model invariants (all arch x mode x 9f/10f on MPS): **{inv['models']['ok']}**",
          f"- soffritto invariants: **{inv['soffritto']['ok']}**",
          f"- repo equivalence: **{inv['repo_equivalence']['ok']}**",
          f"- smoke training runs (14 conditions): **{runs['ok']}**", ""]
    L += ["## Model invariants", "",
          "| condition | shape | loss | logprob norm err | batch_y perturb Δ | x_teacher perturb Δ | teacher eval | reload Δ cpu | reload Δ mps | params (trainable) | ok |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in inv["models"]["per_condition"].items():
        L.append(f"| {k} | {tuple(v['shape'])} | {v['loss']:.4f} | {v['logprob_norm_max_err']:.1e} | "
                 f"{v['batch_y_perturb_max_diff']:.1e} | {v['x_teacher_perturb_max_diff']:.3e} | "
                 f"{v['teacher_eval_after_model_train']} | {v['reload_max_abs_diff']['cpu']:.1e} | "
                 f"{v['reload_max_abs_diff']['mps']:.1e} | {v['params']['params_trainable']} | {v['ok']} |")
    L += ["", "## Repo equivalence", "", "```json",
          json.dumps(inv["repo_equivalence"], indent=1), "```", ""]
    L += ["## Smoke training runs (2 epochs, few steps)", "",
          "| run_id | arch | nf | mode | status | val KL | test KL | epochs | epoch sec | wall s | ok |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs["runs"]:
        L.append(f"| {r['run_id']} | {r['arch']} | {r['n_features']} | {r['mode']} | {r.get('status')} | "
                 f"{r.get('best_val_kl', float('nan')):.5f} | {r.get('test_kl', float('nan')):.5f} | "
                 f"{r.get('epochs_run', '')} | {r.get('epoch_sec', '')} | {r.get('wall_s', '')} | {r.get('smoke_ok')} |")
    L += ["", "> Smoke-run metrics come from 4 steps/epoch and 2-batch val/test subsets — they only",
          "> validate plumbing (finite loss, checkpoint, record); they are NOT performance numbers.", ""]
    with open(os.path.join(out_dir, "SMOKE_REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="mps", choices=["mps", "cpu"])
    p.add_argument("--out_dir", type=str, default=str(SMOKE_ROOT))
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--skip_trainings", action="store_true")
    p.add_argument("--skip_repo_equiv", action="store_true")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device(a.device)
    if a.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available; falling back to cpu")
        device = torch.device("cpu")

    t0 = time.time()
    inv: Dict[str, Any] = {}
    print("[smoke] data invariants ...", flush=True)
    inv["data"] = check_data_invariants(device)
    print(f"[smoke] data ok={inv['data']['ok']} ({time.time()-t0:.1f}s)", flush=True)
    print("[smoke] model invariants ...", flush=True)
    inv["models"] = check_model_invariants(device)
    print(f"[smoke] models ok={inv['models']['ok']} ({time.time()-t0:.1f}s)", flush=True)
    print("[smoke] soffritto invariants ...", flush=True)
    inv["soffritto"] = check_soffritto_invariants(device)
    print(f"[smoke] soffritto ok={inv['soffritto']['ok']} ({time.time()-t0:.1f}s)", flush=True)
    if a.skip_repo_equiv:
        inv["repo_equivalence"] = {"ok": True, "skipped": True}
    else:
        print("[smoke] repo equivalence ...", flush=True)
        inv["repo_equivalence"] = check_repo_equivalence()
        print(f"[smoke] repo equivalence ok={inv['repo_equivalence']['ok']} ({time.time()-t0:.1f}s)", flush=True)

    with open(os.path.join(a.out_dir, "smoke_invariants.json"), "w") as f:
        json.dump(inv, f, indent=2, default=str)

    if a.skip_trainings:
        runs = {"ok": True, "runs": [], "skipped": True}
    else:
        print("[smoke] smoke training runs (14 conditions) ...", flush=True)
        runs = run_smoke_trainings(str(device), a.out_dir, a.exp_root)
    with open(os.path.join(a.out_dir, "smoke_runs.json"), "w") as f:
        json.dump(runs, f, indent=2, default=str)

    write_report(a.out_dir, inv, runs)
    all_ok = bool(inv["data"]["ok"] and inv["models"]["ok"] and inv["soffritto"]["ok"]
                  and inv["repo_equivalence"]["ok"] and runs["ok"])
    print(f"\n[smoke] ALL_OK={all_ok} (total {time.time()-t0:.1f}s)")
    print(f"[smoke] report: {os.path.join(a.out_dir, 'SMOKE_REPORT.md')}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
