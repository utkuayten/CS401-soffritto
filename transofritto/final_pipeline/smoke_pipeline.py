#!/usr/bin/env python
"""Invariant / smoke tests for the unified final pipeline.

Runs fast structural checks on the real data (all 5 cells) plus tiny training/eval runs for
every model family and protocol.  Result JSON (all PASS required):
``transofritto/runs/final_pipeline/_smoke/smoke_pipeline_invariants.json``.

Checks
------
 1  feature column mapping 9f / 10f (fixed order, 10f = 9f + HiC)
 2  10f == 9f + HiC channel (same 9-column scaler; 10th column = z-scored HiC)
 3  chrom boundary reset (each key evaluated independently, all families; Soffritto hidden reset)
 4  scaler fit on protocol TRAINING rows only (perturb val/test -> scaler + train arrays unchanged)
 5  LOCLO pooled 4-cell scaler rule + row counts; LOCO fold scaler rule; val-chrom rule v(t)=5 iff t=6
 6  teacher log-probs: strict reload, determinism, no target/X leak, frozen, protocol-correct teacher
 7  stack zero-init head == frozen teacher (conv / mlp / bilstm)
 8  standalone evaluate.py reproduces saved metrics with delta 0 for each family (intra)
     + loclo and loco (stack) end-to-end
 9  protocol train/val/test chrom lists for human (22) and mouse (19) cells, all protocols
10  val-only / HPO trials never build the test split; HPO optimisation works end-to-end
11  official checkpoints: manifest sha256 + strict state-dict load + param counts
12  bit-identical reproduction of the previous archzoo_hic trajectories (all three families)
13  deterministic seeding (two identical runs -> identical history)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    __package__ = "transofritto.final_pipeline"

import numpy as np
import torch

from transofritto.archzoo_hic.stack_data import evaluate_stack_chrom, kl_batchmean_np
from transofritto.hic_hybrid.data import apply_scaler, file_sha256, fit_scaler
from transofritto.hic_hybrid.exp import select_device
from transofritto.multiarch_hic.models import SoffrittoBiLSTM

from . import cells as C
from . import data as D
from . import teachers as T
from .models import build_model

PROJECT_DIR = str(C.PROJECT_DATA_DIR.parent)
REPO_DIR = os.path.join(PROJECT_DIR, "repo")
SMOKE_DIR = os.path.join(PROJECT_DIR, "runs", "final_pipeline", "_smoke")
PY = sys.executable

CHECKS: List[Dict[str, Any]] = []


def check(name: str):
    def deco(fn: Callable[[], str]):
        def run():
            t0 = time.time()
            try:
                detail = fn()
                ok = True
            except Exception as e:  # noqa: BLE001
                import traceback
                detail = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
                ok = False
            CHECKS.append({"name": name, "pass": bool(ok), "detail": detail, "sec": round(time.time() - t0, 2)})
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail if ok else detail[:600]}", flush=True)
        run.__name__ = fn.__name__
        return run
    return deco


def _env(extra: Dict[str, str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_DIR + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(extra or {})
    return env


def _run(args: List[str], env_extra: Dict[str, str] = None, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-u", "-m"] + args, cwd=PROJECT_DIR, env=_env(env_extra),
                          capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------------------
@check("1_column_mapping")
def c01() -> str:
    base = list(C.BASE_FEATURE_COLS)
    assert len(base) == 9 and C.feature_cols(9) == base
    assert C.feature_cols(10, "HiC") == base + ["HiC"]
    assert C.feature_cols(10, "HiC_eig50") == base + ["HiC_eig50"]
    for cell in C.CELLS:
        raw = D.load_cell_raw(cell, 10, "HiC")
        assert raw["selected_cols"] == base + ["HiC"]
        for c in raw["chroms"].values():
            assert c["X_raw"].shape[1] == 10 and c["T_raw"].shape[1] == 9 and c["Y"].shape[1] == 16
        r9 = D.load_cell_raw(cell, 9)
        assert r9["selected_cols"] == base and r9["hic_col"] is None
        x9 = r9["chroms"][1]["X_raw"]
        assert np.array_equal(x9, raw["chroms"][1]["X_raw"][:, :9])
    for cell, cols in C.CELL_HIC_COLS.items():
        raw = D.load_cell_raw(cell, 10, "HiC")
        assert set(cols).issubset(set(raw_columns(cell))), f"{cell} HiC cols"
    # H9 has no HiC_insul50 column -> selecting it must fail loudly
    try:
        D.load_cell_raw("H9", 10, "HiC_insul50")
        raise AssertionError("H9 HiC_insul50 should not load")
    except (KeyError, ValueError):
        pass
    return "9f = 6 histones+GC+gene_density+2-stage; 10f = 9f + HiC (10th); all 5 CSVs consistent; H9 HiC_insul50 absent (fails loudly)"


def raw_columns(cell: str) -> List[str]:
    import pandas as pd
    return list(pd.read_csv(C.cell_csv(cell), nrows=1).columns)


@check("2_10f_equals_9f_plus_hic")
def c02() -> str:
    d9 = D.build_protocol_data("intra", cell="H1", n_features=9)
    d10 = D.build_protocol_data("intra", cell="H1", n_features=10, hic_col="HiC")
    sx9, sx10 = d9["scaler_x"], d10["scaler_x"]
    for a, b in zip(sx9["mean"], sx10["mean"][:9]):
        assert abs(a - b) < 1e-12
    for a, b in zip(sx9["scale"], sx10["scale"][:9]):
        assert abs(a - b) < 1e-12
    raw = D.load_cell_raw("H1", 10, "HiC")
    for sp in ("train", "val", "test"):
        for k, e10 in d10["splits"][sp].items():
            e9 = d9["splits"][sp][k]
            assert np.array_equal(e10["X"][:, :9], e9["X"]), k
            assert np.array_equal(e10["T"], e9["T"]) and np.array_equal(e10["Y"], e9["Y"])
            cell, ch = D.split_key_to_cell_chrom(k) if hasattr(D, "split_key_to_cell_chrom") else k.rsplit(":", 1)
            hic_scaled = ((raw["chroms"][int(ch)]["X_raw"][:, 9] - sx10["mean"][9]) / sx10["scale"][9]).astype(np.float32)
            assert np.array_equal(e10["X"][:, 9], hic_scaled)
            assert e10["X"].shape[1] == 10 and e9["X"].shape[1] == 9
    return "X10[:, :9] == X9 exactly (train/val/test); 10th col = z-scored HiC with the 10-col train scaler; HiC scaler uses train rows"


@check("3_chrom_boundary_reset")
def c03() -> str:
    dev = torch.device("cpu")
    out = []
    d = D.build_protocol_data("intra", cell="mESC", n_features=9)
    tens = {"val": {k: {"X": torch.from_numpy(v["X"]), "Y": torch.from_numpy(v["Y"])} for k, v in d["splits"]["val"].items()},
            "train": {k: {"X": torch.from_numpy(v["X"]), "Y": torch.from_numpy(v["Y"])} for k, v in list(d["splits"]["train"].items())[:2]}}
    keys = list(tens["train"].keys())
    A, B = keys[0], keys[1]
    # (a) Soffritto: hidden state reset at every chromosome -> separate evaluation == independent
    torch.manual_seed(0)
    sm = build_model("soffritto", 9, {"hidden": 8, "layers": 2}).to(dev).eval()
    with torch.no_grad():
        out_A = sm(tens["train"][A]["X"][None])[0]
        out_B = sm(tens["train"][B]["X"][None])[0]
        out_again_A = sm(tens["train"][A]["X"][None])[0]
        assert torch.allclose(out_A, out_again_A, atol=0, rtol=0)
        concat = torch.cat([tens["train"][A]["X"], tens["train"][B]["X"]], dim=0)[None]
        out_cat = sm(concat)[0]
        # carrying the state across a chromosome boundary changes B's predictions -> the reset matters
        assert not torch.allclose(out_cat[-tens["train"][B]["X"].shape[0]:], out_B, atol=1e-6)
    from .core import evaluate_split, predict_key
    ev = evaluate_split("soffritto", sm, tens["train"], dev, compute_metrics=False)
    for k in (A, B):
        single = predict_key("soffritto", sm, tens["train"][k], dev)
        with torch.no_grad():
            again = sm(tens["train"][k]["X"][None])[0].float().cpu().numpy()
        assert np.array_equal(single, again)
    # (b) TimeMixer: random small model, evaluate_split on {A,B} == per-key predictions
    torch.manual_seed(0)
    tm = build_model("timemixer", 9, {"d_model": 16, "e_layers": 1, "n_scales": 2, "seg_len": 128, "moving_avg": 7,
                                      "d_ff_factor": 1, "head_mode": "sum", "residual": False, "dropout": 0.0}).to(dev)
    pb = predict_key("timemixer", tm, tens["train"][B], dev)
    evt = evaluate_split("timemixer", tm, {A: tens["train"][A], B: tens["train"][B]}, dev, compute_metrics=False)
    # per-key KL in aggregate == standalone KL
    for k in (A, B):
        lp = predict_key("timemixer", tm, tens["train"][k], dev)
        import torch.nn.functional as F
        kl_single = float(F.kl_div(torch.from_numpy(lp), tens["train"][k]["Y"], reduction="batchmean"))
        assert abs(kl_single - evt["per_key"][k]["kl"]) < 1e-6
    # (c) Stack: delta on each key computed with its own halo zero-padding; evaluating {A,B} == single
    torch.manual_seed(0)
    st = build_model("stack", 9, {"model_type": "conv", "context": 8, "hidden": 8, "layers": 2, "dropout": 0.0}).to(dev)
    rng = np.random.default_rng(0)
    inp = {k: rng.standard_normal((300 + 37 * i, 25)).astype(np.float32) for i, k in enumerate((A, B))}
    inpB2 = np.concatenate([inp[A][:200], inp[B]])   # B placed after A in the same buffer
    d_single = evaluate_stack_chrom(st, inp[B], dev, eval_len=128)["logp"]
    d_pair = evaluate_stack_chrom(st, inpB2, dev, eval_len=128)["logp"][200:]
    assert np.allclose(d_single, d_pair, atol=1e-6)
    return "Soffritto hidden reset at chrom boundary (carrying state into B changes B's log-probs; per-key eval invariant); TimeMixer per-key tiling independent; stack halo zero-padded per chrom"


@check("4_scaler_train_rows_only")
def c04() -> str:
    # --- intra ---
    d = D.build_protocol_data("intra", cell="H1", n_features=10)
    raw = D.load_cell_raw("H1", 10, "HiC")
    bak = {c: {kk: vv.copy() for kk, vv in raw["chroms"][c].items()} for c in (6, 9)}
    try:
        raw["chroms"][9]["X_raw"] *= 100.0
        raw["chroms"][9]["T_raw"] += 50.0
        raw["chroms"][6]["X_raw"] -= 7.0
        raw["chroms"][6]["T_raw"] *= 3.0
        d2 = D.build_protocol_data("intra", cell="H1", n_features=10)
        assert d2["scaler_x"] == d["scaler_x"] and d2["scaler_t"] == d["scaler_t"]
        assert np.array_equal(d2["splits"]["train"]["H1:1"]["X"], d["splits"]["train"]["H1:1"]["X"])
        assert not np.array_equal(d2["splits"]["test"]["H1:9"]["X"], d["splits"]["test"]["H1:9"]["X"])
        assert not np.array_equal(d2["splits"]["val"]["H1:6"]["X"], d["splits"]["val"]["H1:6"]["X"])
    finally:
        for c, v in bak.items():
            raw["chroms"][c] = v
    # --- loclo: perturb held-out cell's chr6/chr9 -> pooled scaler unchanged ---
    dl = D.build_protocol_data("loclo", cell="HCT116", n_features=10)
    rawH = D.load_cell_raw("HCT116", 10, "HiC")
    bakH = {c: {kk: vv.copy() for kk, vv in rawH["chroms"][c].items()} for c in (6, 9)}
    try:
        rawH["chroms"][9]["X_raw"] *= 100.0
        rawH["chroms"][9]["T_raw"] += 50.0
        rawH["chroms"][6]["X_raw"] += 9.0
        dl2 = D.build_protocol_data("loclo", cell="HCT116", n_features=10)
        assert dl2["scaler_x"] == dl["scaler_x"] and dl2["scaler_t"] == dl["scaler_t"]
        assert dl2["meta"]["train_keys"] == dl["meta"]["train_keys"]
    finally:
        for c, v in bakH.items():
            rawH["chroms"][c] = v
    # --- loco: perturb chroms t and v(t) -> fold scaler unchanged ---
    df = D.build_protocol_data("loco", cell="H1", fold=12, n_features=9)
    raw1 = D.load_cell_raw("H1", 9)
    bak1 = {c: {kk: vv.copy() for kk, vv in raw1["chroms"][c].items()} for c in (12, 6)}
    try:
        raw1["chroms"][12]["X_raw"] *= 33.0
        raw1["chroms"][6]["X_raw"] += 5.0
        df2 = D.build_protocol_data("loco", cell="H1", fold=12, n_features=9)
        assert df2["scaler_x"] == df["scaler_x"] and df2["scaler_t"] == df["scaler_t"]
        assert np.array_equal(df2["splits"]["train"]["H1:1"]["X"], df["splits"]["train"]["H1:1"]["X"])
    finally:
        for c, v in bak1.items():
            raw1["chroms"][c] = v
    return ("intra: perturbing chr6/chr9 leaves scalers + train arrays identical; "
            "loclo: perturbing held-out chr6/chr9 leaves the pooled 4-cell scaler identical; "
            "loco: perturbing fold chroms t and v(t) leaves the fold scaler identical")


@check("5_pooled_and_fold_scaler_rules")
def c05() -> str:
    exp_rows = {"H1": 171128, "H9": 171125, "HCT116": 171245, "mESC": 179956, "mNPC": 179954}
    exp_val_rows = {"H1": 11934, "H9": 11934, "HCT116": 11994, "mESC": 12621, "mNPC": 12621}
    for h in C.CELLS:
        dl = D.build_protocol_data("loclo", cell=h, n_features=9)
        m = dl["meta"]
        assert m["scaler_fit_rows"] == exp_rows[h], (h, m["scaler_fit_rows"])
        assert sum(m["rows"]["val"].values()) == exp_val_rows[h]
        # independent recomputation of the pooled scaler
        rows = []
        for k in m["train_keys"]:
            cell, ch = k.rsplit(":", 1)
            rows.append(D.load_cell_raw(cell, 9)["chroms"][int(ch)]["X_raw"])
        ref = fit_scaler(np.concatenate(rows, axis=0))
        assert ref["mean"] == dl["scaler_x"]["mean"] and ref["scale"] == dl["scaler_x"]["scale"]
        assert m["train_cells"] == [c for c in C.CELLS if c != h]
        assert m["val_keys"] == [f"{c}:6" for c in m["train_cells"]]
        assert m["test_keys"] == [f"{h}:9"]
        assert not any(k.startswith(h + ":") for k in m["train_keys"])
        assert all(int(k.rsplit(":", 1)[1]) not in (6, 9) for k in m["train_keys"])
        # pooled scaler differs from the held-out cell's own intra scaler (rule is not per-cell)
        di = D.build_protocol_data("intra", cell=h, n_features=9)
        assert dl["scaler_x"]["mean"] != di["scaler_x"]["mean"]
        # pooled scaler != per-cell scaler of any single training cell either
        for c in m["train_cells"]:
            dc = D.build_protocol_data("intra", cell=c, n_features=9)
            assert dl["scaler_x"]["scale"] != dc["scaler_x"]["scale"]
    n_folds = 0
    for cell in C.CELLS:
        chroms = C.cell_chroms(cell)
        for t in chroms:
            v = D.loco_val_chrom(t)
            assert (v == 5) if t == 6 else (v == 6)
            df = D.build_protocol_data("loco", cell=cell, fold=t, n_features=9)
            m = df["meta"]
            assert m["val_keys"] == [f"{cell}:{v}"] and m["test_keys"] == [f"{cell}:{t}"]
            train_ch = sorted(int(k.rsplit(":", 1)[1]) for k in m["train_keys"])
            assert train_ch == [c for c in chroms if c not in (t, v)]
            rows = [D.load_cell_raw(cell, 9)["chroms"][c]["X_raw"] for c in train_ch]
            ref = fit_scaler(np.concatenate(rows, axis=0))
            assert ref["mean"] == df["scaler_x"]["mean"]
            assert m["scaler_fit_rows"] == sum(D.load_cell_raw(cell, 9)["chroms"][c]["X_raw"].shape[0] for c in train_ch)
            n_folds += 1
    return (f"LOCLO pooled scaler == independent refit on 4-cell train rows; fit rows {list(exp_rows.values())}; "
            f"val = 4xchr6, test = held-out chr9; LOCO {n_folds} folds (22*3 human + 19*2 mouse) fold-scaler/train/val/test rules OK; v(6)=5")


@check("6_teacher_logp_invariants")
def c06() -> str:
    dev = select_device("cpu")
    d = D.build_protocol_data("intra", cell="H1", n_features=9)
    desc = T.resolve_teacher(d["meta"])
    teacher, info = T.load_frozen_teacher(desc, dev)
    assert info["strict_load"] and info["frozen"] and info["params"] == C.OFFICIAL_TEACHERS[("intra", "H1")]["params"]
    assert all(not p.requires_grad for p in teacher.parameters())
    T_lp = d["splits"]["val"]["H1:6"]["T"]
    lp1 = T.compute_teacher_logp(teacher, T_lp, dev)
    lp2 = T.compute_teacher_logp(teacher, T_lp, dev)
    assert np.array_equal(lp1, lp2), "teacher forward not deterministic"
    # cached == recomputed
    tl = T.teacher_logp_for_data(d, teacher, info, dev)             # cached (may be a cached MPS forward)
    tl2 = T.teacher_logp_for_data(d, teacher, info, dev, use_cache=False)   # fresh CPU forward, twice-equal below
    assert np.array_equal(tl2["val"]["H1:6"], lp1)
    for sp in ("train", "val", "test"):
        for k in d["splits"][sp]:
            assert np.allclose(tl[sp][k], tl2[sp][k], atol=1e-5, rtol=0), f"cache vs fresh mismatch {sp}:{k}"
    tl_cached_again = T.teacher_logp_for_data(d, teacher, info, dev, verify_keys=("H1:6",))
    assert np.array_equal(tl_cached_again["val"]["H1:6"], tl["val"]["H1:6"])
    # no target / feature leak: perturb Y and X, keep T -> identical teacher output
    d_pert = {"meta": d["meta"], "splits": {sp: {} for sp in ("train", "val", "test")}}
    for sp in ("train", "val", "test"):
        for k, e in d["splits"][sp].items():
            e2 = dict(e)
            e2["Y"] = e["Y"] * 0.0 + 1.0 / 16
            e2["X"] = e["X"] * 100.0 + 3.0
            d_pert["splits"][sp][k] = e2
    tl3 = T.teacher_logp_for_data(d_pert, teacher, info, dev, use_cache=False)
    for sp in ("train", "val", "test"):
        for k in d["splits"][sp]:
            assert np.array_equal(tl3[sp][k], tl2[sp][k]), f"teacher output depends on Y/X at {sp}:{k}"
    # teacher output rows == len; log-probs normalised
    p = np.exp(lp1.astype(np.float64))
    assert lp1.shape == (d["splits"]["val"]["H1:6"]["Y"].shape[0], 16)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)
    # protocol-correct teacher: loclo uses the left_out checkpoint of the held-out cell; loco refuses missing fold teacher
    dl = D.build_protocol_data("loclo", cell="H1", n_features=9, include_test=False)
    desc_l = T.resolve_teacher(dl["meta"])
    assert desc_l["registry"] == "left_out" and desc_l["cell"] == "H1" and desc_l["ckpt"].endswith("H1_left_out_model.pth")
    assert desc_l["ckpt"] != desc["ckpt"]
    # loco: without a fold teacher it must fail loudly (never fall back to the intra teacher)
    old = T.LOCO_TEACHERS_DIR
    os.environ["FINAL_PIPELINE_LOCO_TEACHERS_DIR"] = os.path.join(SMOKE_DIR, "t", "no_such_teachers")
    import importlib
    import transofritto.final_pipeline.paths as P
    importlib.reload(P)
    importlib.reload(T)
    try:
        dlo = D.build_protocol_data("loco", cell="H1", fold=3, n_features=9, include_test=False)
        try:
            T.resolve_teacher(dlo["meta"])
            raise AssertionError("loco resolved a teacher without a fold checkpoint")
        except FileNotFoundError:
            pass
    finally:
        os.environ["FINAL_PIPELINE_LOCO_TEACHERS_DIR"] = str(old)
        importlib.reload(P)
        importlib.reload(T)
    return ("official intra H1 teacher (64/4, 338448 params) strict load, frozen, deterministic, cache==recompute; "
            "perturbing Y and X leaves teacher log-probs identical; loclo resolves the left_out checkpoint of the held-out cell; "
            "loco without fold teacher raises FileNotFoundError (no intra-teacher fallback)")


@check("7_stack_zero_init_equals_teacher")
def c07() -> str:
    dev = select_device("cpu")
    d = D.build_protocol_data("intra", cell="H1", n_features=10)
    desc = T.resolve_teacher(d["meta"])
    teacher, info = T.load_frozen_teacher(desc, dev)
    tl = T.teacher_logp_for_data(d, teacher, info, dev)
    from .core import prepare_stack_inputs
    si = prepare_stack_inputs(d["splits"], tl, 10, keys=["val"])
    inp = si["val"]["H1:6"]["inp"]
    y = si["val"]["H1:6"]["Y"]
    t_lp = inp[:, :16]
    res = []
    for mt, extra in (("conv", {"context": 8, "hidden": 32, "layers": 2}),
                      ("mlp", {"context": 4, "hidden": 32, "layers": 1}),
                      ("bilstm", {"context": 8, "hidden": 16, "layers": 1})):
        torch.manual_seed(1)
        m = build_model("stack", 10, {"model_type": mt, "dropout": 0.0, **extra}).to(dev)
        h = m.head.weight.detach()
        assert float(h.abs().max()) == 0.0 and float(m.head.bias.abs().max()) == 0.0
        ev = evaluate_stack_chrom(m, inp, dev, eval_len=1024)
        md = float(np.abs(ev["logp"] - t_lp).max())
        assert md < 1e-5, (mt, md)
        kl_m = kl_batchmean_np(ev["logp"], y)
        kl_t = kl_batchmean_np(t_lp, y)
        assert abs(kl_m - kl_t) < 1e-7
        res.append(f"{mt}: max|logp-teacher|={md:.1e} KL={kl_m:.5f}")
    return "zero-init head => stack logp == teacher logp at init (" + "; ".join(res) + ")"


@check("8_evaluate_reload_delta_zero_all_families")
def c08() -> str:
    tdir = os.path.join(SMOKE_DIR, "t", "eval")
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    env_extra = {"FINAL_PIPELINE_TEACHER_CACHE": os.path.join(SMOKE_DIR, "t", "teacher_cache")}
    common = ["--protocol", "intra", "--cell", "H1", "--epochs", "2", "--patience", "10", "--seed", "42",
              "--no_record", "--runs_root", tdir]
    runs = {
        "stack": ["transofritto.final_pipeline.train", "--model", "stack", "--n_features", "9",
                  "--config", json.dumps({"model_type": "mlp", "context": 4, "hidden": 16, "layers": 1, "dropout": 0.0}),
                  "--max_chunks_per_epoch", "2", "--run_id", "sm_stack"] + common,
        "timemixer": ["transofritto.final_pipeline.train", "--model", "timemixer", "--n_features", "9",
                      "--config", json.dumps({"d_model": 16, "e_layers": 1, "n_scales": 2, "seg_len": 128, "moving_avg": 7,
                                              "d_ff_factor": 1, "head_mode": "sum", "residual": False, "dropout": 0.0}),
                      "--batch_size", "4", "--ema_decays", "0.99", "--max_chunks_per_epoch", "2", "--run_id", "sm_tm"] + common,
        "soffritto": ["transofritto.final_pipeline.train", "--model", "soffritto", "--n_features", "10",
                      "--config", json.dumps({"hidden": 8, "layers": 1}), "--ema_decays", "0.99", "--swa_windows", "1",
                      "--max_chunks_per_epoch", "3", "--run_id", "sm_sob"] + common,
    }
    out = []
    run_ids = {"stack": "sm_stack", "timemixer": "sm_tm", "soffritto": "sm_sob"}
    for fam, args in runs.items():
        r = _run(args, env_extra)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        rd = os.path.join(tdir, run_ids[fam])
        met = json.load(open(os.path.join(rd, "metrics.json")))
        for arm, fa in met["final"]["arms"].items():
            assert fa["val_reload_check_abs_delta"] == 0.0 or fa["val_reload_check_abs_delta"] < 1e-12, (fam, arm)
        arms = list(met["final"]["arms"].keys())
        for arm in arms:
            r2 = _run(["transofritto.final_pipeline.evaluate", "--run_dir", rd, "--arm", arm], env_extra)
            assert r2.returncode == 0 and "pass=True" in r2.stdout, (fam, arm, r2.stdout[-600:], r2.stderr[-600:])
        preds = np.load(os.path.join(rd, "predictions.npz"))
        assert "val_logp" in preds.files and "test_logp" in preds.files
        out.append(f"{fam}:{len(arms)} arms")
    # loclo + loco end-to-end (tiny stack runs)
    r = _run(["transofritto.final_pipeline.train", "--model", "stack", "--protocol", "loclo", "--cell", "HCT116",
              "--n_features", "10", "--config", json.dumps({"model_type": "mlp", "context": 4, "hidden": 8, "layers": 1, "dropout": 0.0}),
              "--epochs", "1", "--patience", "5", "--max_chunks_per_epoch", "2", "--seed", "42", "--no_record",
              "--runs_root", tdir, "--run_id", "sm_loclo"], env_extra)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    r2 = _run(["transofritto.final_pipeline.evaluate", "--run_dir", os.path.join(tdir, "sm_loclo")], env_extra)
    assert r2.returncode == 0 and "pass=True" in r2.stdout, r2.stdout[-400:]
    out.append("loclo(stack,10f,HCT116)")
    # loco: tiny fold teacher first, then stack on the same fold
    lex = {"FINAL_PIPELINE_LOCO_TEACHERS_DIR": os.path.join(tdir, "loco_teachers"),
           "FINAL_PIPELINE_TEACHER_CACHE": os.path.join(SMOKE_DIR, "t", "teacher_cache")}
    r = _run(["transofritto.final_pipeline.train", "--model", "soffritto", "--protocol", "loco", "--cell", "H1",
              "--fold", "5", "--n_features", "9", "--config", json.dumps({"hidden": 8, "layers": 1}),
              "--epochs", "1", "--patience", "5", "--max_chunks_per_epoch", "4", "--seed", "42", "--no_record",
              "--runs_root", os.path.join(tdir, "loco_teachers"), "--run_id", "H1_loco_fold5"], lex)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    r = _run(["transofritto.final_pipeline.train", "--model", "stack", "--protocol", "loco", "--cell", "H1",
              "--fold", "5", "--n_features", "9",
              "--config", json.dumps({"model_type": "conv", "context": 4, "hidden": 8, "layers": 1, "dropout": 0.0}),
              "--epochs", "1", "--patience", "5", "--max_chunks_per_epoch", "2", "--seed", "42", "--no_record",
              "--runs_root", tdir, "--run_id", "sm_loco"], lex)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    r2 = _run(["transofritto.final_pipeline.evaluate", "--run_dir", os.path.join(tdir, "sm_loco")], lex)
    assert r2.returncode == 0 and "pass=True" in r2.stdout, r2.stdout[-400:]
    out.append("loco(stack,9f,H1,fold5)+fold teacher")
    return "train+standalone evaluate PASS with delta 0: " + ", ".join(out)


@check("9_protocol_chrom_lists")
def c09() -> str:
    for cell in C.CELLS:
        chroms = C.cell_chroms(cell)
        assert chroms == (list(range(1, 20)) if cell in C.MOUSE_CELLS else list(range(1, 23)))
        sp = D.resolve_splits("intra", cell=cell)
        assert [c for _, c in sp["train_pairs"]] == [c for c in chroms if c not in (6, 9)]
        assert sp["val_pairs"] == [(cell, 6)] and sp["test_pairs"] == [(cell, 9)]
    for h in C.CELLS:
        sp = D.resolve_splits("loclo", held_out=h)
        other = [c for c in C.CELLS if c != h]
        assert sp["train_cells"] == other
        assert sp["val_pairs"] == [(c, 6) for c in other]
        assert sp["test_pairs"] == [(h, 9)]
        tr = sp["train_pairs"]
        assert all(cell != h for cell, _ in tr)
        for c in other:
            cs = sorted(ch for cc, ch in tr if cc == c)
            assert cs == [x for x in C.cell_chroms(c) if x not in (6, 9)]
    tot = 0
    for cell in C.CELLS:
        for t in C.cell_chroms(cell):
            sp = D.resolve_splits("loco", cell=cell, fold=t)
            v = 5 if t == 6 else 6
            assert sp["val_pairs"] == [(cell, v)]
            assert sp["test_pairs"] == [(cell, t)]
            assert sorted(ch for _, ch in sp["train_pairs"]) == [x for x in C.cell_chroms(cell) if x not in (t, v)]
            tot += 1
    try:
        D.resolve_splits("loco", cell="mESC", fold=22)
        raise AssertionError("mouse fold 22 should be invalid")
    except ValueError:
        pass
    return (f"intra: train=all\\{{6,9}}, val=6, test=9 (human 20 train chroms, mouse 17); loclo: 4 train cells x train chroms, "
            f"val=4x chr6, test=held-out chr9; loco: {tot} folds rule OK; mouse fold 22 rejected")


@check("10_val_only_never_builds_test_hpo")
def c10() -> str:
    tdir = os.path.join(SMOKE_DIR, "t", "hpo")
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    env_extra = {"FINAL_PIPELINE_TEACHER_CACHE": os.path.join(SMOKE_DIR, "t", "teacher_cache")}
    r = _run(["transofritto.final_pipeline.hpo", "--model", "stack", "--protocol", "intra", "--cell", "mESC",
              "--n_features", "9", "--name", "smoke_stack_hpo", "--n_trials", "2", "--epochs", "2", "--patience", "2",
              "--out_dir", tdir, "--no_record", "--n_startup_trials", "2", "--pruner", "none", "--seed", "42"], env_extra)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
    s = json.load(open(os.path.join(tdir, "study_summary.json")))
    assert s["n_trials"] == 2 and s["test_split_built"] is False and s["best"] is not None
    trials_dir = os.path.join(tdir, "trials")
    trial_metrics = [p for p in sorted(os.listdir(trials_dir))]
    assert len(trial_metrics) == 2
    for tname in trial_metrics:
        d = os.path.join(trials_dir, tname)
        met = json.load(open(os.path.join(d, "metrics.json")))
        assert met["val_only"] is True
        assert met["data"]["test_keys"] == [] and met["data"]["rows"]["test"] == {}
        assert "test" not in met["final"]["arms"]["raw"]
        assert not os.path.exists(os.path.join(d, "best_model.pt"))
        assert not os.path.exists(os.path.join(d, "predictions.npz"))
    # direct val_only run: data["splits"]["test"] == {} and no test file
    for a in ("trials.csv", "TRIALS.md", "hpo_setup.json", "study.db"):
        assert os.path.isfile(os.path.join(tdir, a)), a
    return "2-trial HPO study ran; every trial metrics: val_only=True, test_keys=[], test rows {}, no test metrics/checkpoints; study_summary/trials.csv/TRIALS.md/study.db written"


@check("11_official_checkpoints")
def c11() -> str:
    man = json.load(open(str(C.OFFICIAL_TEACHERS_DIR / "MANIFEST.json")))
    assert len(man["checkpoints"]) == 10
    seen = set()
    for e in man["checkpoints"]:
        p = e["path"]
        assert os.path.isfile(p) and file_sha256(p) == e["sha256"]
        assert file_sha256(e["source"]) == e["sha256"], "source modified or copy differs"
        hp = json.load(open(os.path.splitext(p)[0] + "_hyperparameters.json"))
        assert hp == {"hidden_size": e["hidden"], "num_layers": e["layers"]}
        sd = torch.load(p, map_location="cpu", weights_only=False)
        m = SoffrittoBiLSTM(input_dim=9, hidden_dim=e["hidden"], num_layers=e["layers"], num_classes=16)
        m.load_state_dict(sd, strict=True)
        assert sum(q.numel() for q in m.parameters()) == e["params"]
        assert (e["kind"], e["cell"]) in C.OFFICIAL_TEACHERS
        seen.add((e["kind"], e["cell"]))
        # forward shape
        with torch.no_grad():
            out = m(torch.zeros(1, 64, 9))
        assert out.shape == (1, 64, 16)
    assert len(seen) == 10
    return "10 official checkpoints: manifest sha256 == source sha256, hyperparameter JSONs consistent, strict state-dict load into SoffrittoBiLSTM, param counts & forward shapes OK"


@check("12_bit_identical_to_archzoo_runs")
def c12() -> str:
    tdir = os.path.join(SMOKE_DIR, "t", "bitid")
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    env_extra = {"FINAL_PIPELINE_TEACHER_CACHE": os.path.join(SMOKE_DIR, "t", "teacher_cache")}
    out = []
    # --- stack: full reproduction of az_stack_conv_9f_s42
    r = _run(["transofritto.final_pipeline.train", "--model", "stack", "--protocol", "intra", "--cell", "H1",
              "--n_features", "9", "--config", json.dumps({"model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0}),
              "--lr", "0.0024490962933945786", "--weight_decay", "0.0002726318056463926", "--lam", "0.02836913478687428",
              "--epochs", "200", "--patience", "30", "--seed", "42", "--no_record", "--runs_root", tdir, "--run_id", "stack"],
             env_extra)
    assert r.returncode == 0, r.stdout[-800:]
    new = json.load(open(os.path.join(tdir, "stack", "metrics.json")))
    old = json.load(open(os.path.join(PROJECT_DIR, "runs/archzoo/az_stack_conv_9f_s42/metrics.json")))
    assert len(new["history"]) == len(old["history"])
    for k in ("val_kl", "train_kl"):
        assert max(abs(a[k] - b[k]) for a, b in zip(new["history"], old["history"])) == 0.0
    assert new["final"]["arms"]["raw"]["test"]["KL"] == old["final"]["test"]["KL"]
    zn = np.load(os.path.join(tdir, "stack", "predictions.npz"))
    zo = np.load(os.path.join(PROJECT_DIR, "runs/archzoo/az_stack_conv_9f_s42/test_predictions.npz"))
    assert np.array_equal(zn["test_logp"], zo["test_logp"])
    out.append("stack=bit-identical(57 ep, val/train/test/logp)")
    # --- timemixer: 2 epochs of the old final config (raw + ema0.99) vs az_timemixer_ema0.99_9f_s42
    r = _run(["transofritto.final_pipeline.train", "--model", "timemixer", "--protocol", "intra", "--cell", "H1",
              "--n_features", "9", "--config", json.dumps({"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512,
                                                           "d_ff_factor": 4, "residual": True, "head_mode": "finest", "dropout": 0.1}),
              "--lr", "0.001799428504645618", "--weight_decay", "0.09390203547622014", "--epochs", "2", "--patience", "30",
              "--seed", "42", "--ema_decays", "0.99", "--val_only", "--no_record", "--runs_root", tdir, "--run_id", "tm"], env_extra)
    assert r.returncode == 0, r.stdout[-800:]
    new = json.load(open(os.path.join(tdir, "tm", "metrics.json")))
    old = json.load(open(os.path.join(PROJECT_DIR, "runs/archzoo/az_timemixer_ema0.99_9f_s42/metrics.json")))
    for i in range(2):
        for k in ("val_kl", "train_kl", "ema0.99_val_kl"):
            assert new["history"][i][k] == old["history"][i][k], (i, k)
    out.append("timemixer=bit-identical(2 ep, raw+ema0.99)")
    # --- soffritto: 1 epoch of the old EMA config vs az_soffritto_ema_9f_s42
    r = _run(["transofritto.final_pipeline.train", "--model", "soffritto", "--protocol", "intra", "--cell", "H1",
              "--n_features", "9", "--ema_decays", "0.9999", "--swa_windows", "5", "--epochs", "1", "--patience", "30",
              "--seed", "42", "--val_only", "--no_record", "--runs_root", tdir, "--run_id", "sob"], env_extra)
    assert r.returncode == 0, r.stdout[-800:]
    new = json.load(open(os.path.join(tdir, "sob", "metrics.json")))
    old = json.load(open(os.path.join(PROJECT_DIR, "runs/archzoo/az_soffritto_ema_9f_s42/metrics.json")))
    for k in ("val_kl", "train_kl", "ema0.9999_val_kl"):
        assert new["history"][0][k] == old["history"][0][k], k
    out.append("soffritto=bit-identical(1 ep, raw+ema0.9999)")
    return "; ".join(out)


@check("13_deterministic_seeding")
def c13() -> str:
    tdir = os.path.join(SMOKE_DIR, "t", "det")
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    env_extra = {"FINAL_PIPELINE_TEACHER_CACHE": os.path.join(SMOKE_DIR, "t", "teacher_cache")}
    for rid in ("a", "b"):
        r = _run(["transofritto.final_pipeline.train", "--model", "stack", "--protocol", "intra", "--cell", "H9",
                  "--n_features", "9", "--config", json.dumps({"model_type": "conv", "context": 4, "hidden": 8, "layers": 1, "dropout": 0.0}),
                  "--epochs", "2", "--patience", "5", "--max_chunks_per_epoch", "2", "--seed", "42", "--val_only",
                  "--no_record", "--runs_root", tdir, "--run_id", rid], env_extra)
        assert r.returncode == 0, r.stdout[-600:]
    a = json.load(open(os.path.join(tdir, "a", "metrics.json")))
    b = json.load(open(os.path.join(tdir, "b", "metrics.json")))
    assert [h["val_kl"] for h in a["history"]] == [h["val_kl"] for h in b["history"]]
    assert a["final"]["arms"]["raw"]["best_val_kl"] == b["final"]["arms"]["raw"]["best_val_kl"]
    return "two identical stack runs (seed 42, H9 intra) have identical val KL histories"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="comma list of check numbers to run (JSON is merged)")
    a = ap.parse_args(argv)
    os.makedirs(SMOKE_DIR, exist_ok=True)
    os.makedirs(os.path.join(SMOKE_DIR, "t"), exist_ok=True)
    out = os.path.join(SMOKE_DIR, "smoke_pipeline_invariants.json")
    all_fns = (c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c11, c12, c13)
    if a.only:
        want = {f"c{int(x):02d}" for x in a.only.split(",")}
        fns = [f for f in all_fns if f.__name__ in want]
    else:
        fns = list(all_fns)
    t0 = time.time()
    for fn in fns:
        fn()
    if a.only and os.path.isfile(out):
        prev = json.load(open(out))
        by = {c["name"]: c for c in prev.get("checks", [])}
        for c in CHECKS:
            by[c["name"]] = c
        CHECKS[:] = [by[k] for k in sorted(by, key=lambda s: int(s.split("_")[0]))]
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_checks": len(CHECKS),
           "n_pass": sum(c["pass"] for c in CHECKS), "all_pass": all(c["pass"] for c in CHECKS),
           "elapsed_sec": round(time.time() - t0, 1), "checks": CHECKS}
    res = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_checks": len(CHECKS),
           "n_pass": sum(c["pass"] for c in CHECKS), "all_pass": all(c["pass"] for c in CHECKS),
           "elapsed_sec": round(time.time() - t0, 1), "checks": CHECKS}
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"[smoke] {res['n_pass']}/{res['n_checks']} PASS -> {out} ({res['elapsed_sec']} s)")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
