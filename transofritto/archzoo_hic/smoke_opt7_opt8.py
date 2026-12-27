#!/usr/bin/env python
"""Invariant checks for Option 7 (loss variants) and Option 8A (Hi-C graph topology).

Unit checks (in-process):
  L1  variant='none' == multiarch_hic.metrics.kl_loss exactly (0.0)
  L2  lam=0 for every aux variant and eps=0 for both label variants == kl_loss exactly (0.0)
  L3  label-smoothed targets are valid probability vectors (row sums 1, non-negative)
  L4  W1 == mean_k |CDF_p - CDF_y| == scipy wasserstein_distance / 15 (cost |i-j|/15)
  L5  Sinkhorn OT_tau -> W1 as tau shrinks (entropic bias positive, decreasing in tau)
  L6  all variants: finite loss + finite gradients; entropy == reference formula; TV in [0,1]
  G1  SoffrittoHiCGraph(gate=0) == SoffrittoBiLSTM from scratch (same RNG stream, output diff 0.0)
  G2  edge weights: rows sum to 1 for valid bins, masked bins isolated (zero rows), no weight
      outside |i-j|<=K, K=0 -> all-zero; changing eig of masked bins does not change valid rows
  G3  input diffusion: gate=0 -> X unchanged exactly; masked rows unchanged for any gate
  G4  graph model: finite forward/backward on MPS, gradients reach W, b (and learnable gate)
  G5  gate=0 graph model forward == plain SoffrittoBiLSTM forward with the same weights
  G6  no target leakage: model forward signature has no target; perturbing Y leaves logp unchanged
Trainer subprocess checks (MPS; run dirs under runs/archzoo/_smoke/opt78):
  T1  3 full epochs, seed 42, val_only -> val KL trajectory == mh_soffritto_9f_plain_s42 epochs 1-3
  T2  same seed twice (60 chunks/epoch, 2 epochs) -> identical val trajectory
  T3  lam=0 / eps=0 / gate=0(hidden) / K=0(hidden) / gate=0(input) -> identical to T2 (bit-identical)
  T4  reload delta == 0 (best_model.pt reload == in-memory best val KL)
  T5  K=8 gate=0.5 hidden graph run: finite val KL, differs from baseline, checkpoint saved
  T6  baseline checkpoint (az_soffritto_ema_9f_s42 raw arm) loads strictly into SoffrittoBiLSTM and
      (strict=False) into SoffrittoHiCGraph(gate=0) -> identical val chr6 KL == recorded 0.03821
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, MULTIARCH_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json

SMOKE_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt78")
PY = sys.executable
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAINER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_soffritto_ext.py")
R: Dict[str, Any] = {"checks": {}}


def check(name: str, ok: bool, detail: Any = None) -> None:
    R["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------------
def unit_loss_checks() -> None:
    from transofritto.archzoo_hic import losses_opt7 as L
    from transofritto.multiarch_hic.metrics import kl_loss
    from scipy.stats import wasserstein_distance
    torch.manual_seed(0)
    y = torch.softmax(torch.randn(64, 16) * 2, -1); y = y / y.sum(-1, keepdim=True)
    logits = torch.randn(64, 16); logp = F.log_softmax(logits, -1)
    kl = kl_loss(logp, y)
    t, p = L.compute_loss(logp, y, "none")
    check("L1 none==kl_loss", float(abs(t - kl)) == 0.0, float(abs(t - kl)))
    worst = 0.0
    for v in L.AUX_VARIANTS:
        t0, _ = L.compute_loss(logp, y, v, lam=0.0); worst = max(worst, float(abs(t0 - kl)))
    for v in L.LABEL_VARIANTS:
        t0, _ = L.compute_loss(logp, y, v, eps=0.0); worst = max(worst, float(abs(t0 - kl)))
    check("L2 lam0/eps0 == kl_loss", worst == 0.0, worst)
    ok = True; det = {}
    for v in L.LABEL_VARIANTS:
        for eps in (0.01, 0.03, 0.05, 0.1):
            ys = L.smooth_uniform(y, eps) if v == "label_uniform" else L.smooth_ordinal(y, eps)
            s = float(ys.sum(-1).sub(1).abs().max()); mn = float(ys.min())
            ok &= (s < 1e-6 and mn >= 0.0); det[f"{v}_{eps}"] = [s, mn]
    check("L3 smoothed targets valid distributions", ok, det)
    idx = np.arange(16)
    pn = torch.softmax(logits, -1).numpy(); yn = y.numpy()
    sc = float(np.mean([wasserstein_distance(idx, idx, pn[i], yn[i]) for i in range(64)])) / 15.0
    w1 = float(L.wasserstein1_loss(logp, y))
    check("L4 W1 == scipy(CDF)/15", abs(w1 - sc) < 1e-6, {"ours": w1, "scipy_div15": sc})
    ots = {str(tau): float(L.sinkhorn_ot_loss(logp, y, tau=tau, iters=300)) for tau in (0.5, 0.2, 0.1, 0.05)}
    ok = ots["0.5"] > ots["0.2"] > ots["0.1"] > ots["0.05"] >= w1 - 1e-6
    check("L5 Sinkhorn -> W1 as tau shrinks (positive entropic bias)", ok, {"W1": w1, "ot": ots})
    ok = True; det = {}
    for v in L.LOSS_VARIANTS:
        lg = logits.clone().requires_grad_(True); lp = F.log_softmax(lg, -1)
        tot, _ = L.compute_loss(lp, y, v, eps=0.05, lam=0.1 if v in L.AUX_VARIANTS else 0.0)
        tot.backward()
        f = bool(torch.isfinite(tot)) and bool(torch.isfinite(lg.grad).all())
        ok &= f; det[v] = [float(tot), float(lg.grad.norm())]
    check("L6 finite loss + gradients for all variants", ok, det)
    lp = F.log_softmax(logits, -1)
    h_ref = float(-(torch.exp(lp) * lp).sum(-1).mean())
    tv = float(L.tv_loss(logp, y))
    check("L6b entropy / TV reference", abs(float(L.entropy_loss(logp)) - h_ref) < 1e-6 and 0.0 <= tv <= 1.0,
          {"H": h_ref, "TV": tv})


def unit_graph_checks() -> None:
    from transofritto.archzoo_hic import hic_graph as G
    from transofritto.multiarch_hic.models import build_soffritto, SoffrittoBiLSTM
    torch.manual_seed(0)
    T = 64
    eig = torch.randn(T); eig[10:13] = 0.0; valid = eig != 0
    idx = torch.arange(T); win = (idx[:, None] - idx[None, :]).abs() <= 8
    det = {}
    ok = True
    for kern in G.GRAPH_KERNELS:
        A = G.hic_edge_weights(eig, valid, K=8, kernel=kern, tau=0.5)
        rs = A[valid].sum(-1)
        good = (abs(float(rs.min()) - 1) < 1e-5 and abs(float(rs.max()) - 1) < 1e-5
                and float(A[~valid].abs().sum()) == 0.0 and float(A[~win].abs().sum()) == 0.0
                and float(A.diag()[valid].min()) > 0.0)
        ok &= good; det[kern] = {"rowsum_min": float(rs.min()), "rowsum_max": float(rs.max()),
                                 "masked_rows_abs": float(A[~valid].abs().sum()),
                                 "outside_window_abs": float(A[~win].abs().sum())}
    check("G2a edge weights: row-stochastic, masked isolated, local window only", ok, det)
    A1 = G.hic_edge_weights(eig, valid, K=8, kernel="gauss", tau=0.5)
    eig2 = eig.clone(); eig2[10:13] = 5.0                       # perturb masked bins only
    A2 = G.hic_edge_weights(eig2, valid, K=8, kernel="gauss", tau=0.5)
    A0 = G.hic_edge_weights(eig, valid, K=0)
    check("G2b masked eig does not affect valid rows; K=0 -> zero adjacency",
          float((A1 - A2).abs().max()) == 0.0 and float(A0.abs().sum()) == 0.0,
          {"diff": float((A1 - A2).abs().max()), "K0_abs": float(A0.abs().sum())})

    torch.manual_seed(7); base = build_soffritto(9)
    torch.manual_seed(7); g0 = G.build_soffritto_graph(9, gate=0.0, K=8)
    x = torch.randn(1, 40, 9)
    o_b = base(x); o_g = g0(x, eig[:40], valid[:40])[0]
    check("G1/G5 gate=0 graph model == SoffrittoBiLSTM (same init stream)", float((o_b - o_g).abs().max()) == 0.0,
          float((o_b - o_g).abs().max()))
    # same weights loaded explicitly
    g0b = G.build_soffritto_graph(9, gate=0.0, K=8); missing, unexpected = g0b.load_state_dict(base.state_dict(), strict=False)
    del missing, unexpected
    same_sd = {k: v for k, v in base.state_dict().items()}
    base2 = SoffrittoBiLSTM(9); base2.load_state_dict(same_sd)
    g0b.load_state_dict(same_sd, strict=False)
    check("G5b loaded weights gate=0 == baseline", float((base2(x) - g0b(x, eig[:40], valid[:40])[0]).abs().max()) == 0.0)
    torch.manual_seed(7); g5 = G.build_soffritto_graph(9, gate=0.5, K=8)
    check("G1b gate=0.5 differs from baseline", float((o_b - g5(x, eig[:40], valid[:40])[0]).abs().max()) > 1e-4,
          float((o_b - g5(x, eig[:40], valid[:40])[0]).abs().max()))
    g5.train()
    out = g5(x, eig[:40], valid[:40])[0]
    y_ = torch.softmax(torch.randn(40, 16), -1)
    loss = F.kl_div(out.reshape(-1, 16), y_, reduction="batchmean")
    loss.backward()
    ok = all(bool(torch.isfinite(p.grad).all()) for p in g5.parameters() if p.grad is not None)
    check("G4 gradients finite; reach graph W/b", ok and float(g5.graph[0].W.grad.norm()) > 0 and float(g5.graph[0].b.grad.norm()) > 0,
          {"W": float(g5.graph[0].W.grad.norm()), "b": float(g5.graph[0].b.grad.norm())})
    # learn gate
    torch.manual_seed(7); gl = G.build_soffritto_graph(9, gate=0.5, K=8, learn_gate=True)
    gl.train(); o = gl(x, eig[:40], valid[:40])[0]; F.kl_div(o.reshape(-1, 16), y_, reduction="batchmean").backward()
    check("G4b learnable gate grad finite", bool(torch.isfinite(gl.graph[0].gate_logit.grad)) and float(gl.graph[0].gate_logit.grad) != 0.0,
          float(gl.graph[0].gate_logit.grad))
    X = torch.randn(T, 9)
    Xp0 = G.diffuse_inputs(X, eig, valid, K=8, kernel="gauss", tau=0.5, gate=0.0)
    Xp1 = G.diffuse_inputs(X, eig, valid, K=8, kernel="gauss", tau=0.5, gate=1.0)
    check("G3 input diffusion: gate=0 identity; masked rows untouched",
          float((Xp0 - X).abs().max()) == 0.0 and float((Xp1[~valid] - X[~valid]).abs().max()) == 0.0
          and float((Xp1[valid] - X[valid]).abs().max()) > 1e-3,
          {"g0": float((Xp0 - X).abs().max()), "masked": float((Xp1[~valid] - X[~valid]).abs().max())})
    # G6: forward has no target argument; perturbing Y cannot change logp (API-level)
    import inspect
    sig = list(inspect.signature(G.SoffrittoHiCGraph.forward).parameters)
    check("G6 forward signature has no target argument", sig == ["self", "x", "eig", "valid"], sig)
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        gm = G.build_soffritto_graph(9, K=8, gate=0.5).to(dev)
        xm = torch.randn(1, 32, 9, device=dev); em = eig[:32].to(dev); vm = valid[:32].to(dev)
        o = gm(xm, em, vm); l = F.kl_div(o.reshape(-1, 16), torch.softmax(torch.randn(32, 16, device=dev), -1), reduction="batchmean")
        l.backward()
        ok = bool(torch.isfinite(o).all()) and bool(torch.isfinite(l)) and all(
            bool(torch.isfinite(p.grad).all()) for p in gm.parameters() if p.grad is not None)
        check("G4c MPS forward/backward finite", ok, {"loss": float(l)})


# ---------------------------------------------------------------------------
def run_trainer(args: List[str], log_name: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=REPO)
    cmd = [PY, TRAINER] + args + ["--device", "mps", "--no_record", "--runs_root", SMOKE_DIR]
    with open(os.path.join(SMOKE_DIR, log_name), "w") as f:
        return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)


def metrics_of(run_id: str) -> Dict[str, Any]:
    with open(os.path.join(SMOKE_DIR, run_id, "metrics.json")) as f:
        return json.load(f)


def trainer_checks() -> None:
    os.makedirs(SMOKE_DIR, exist_ok=True)
    common = ["--n_features", "9", "--seed", "42", "--val_only"]
    # ---- T2/T3/T4/T5: tiny 2-epoch runs (60 chunks/epoch), launched 3 at a time ----
    tiny = {
        "s_none_a": common + ["--variant", "none", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_none_b": common + ["--variant", "none", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_w1_lam0": common + ["--variant", "wasserstein", "--lam", "0", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_lu_eps0": common + ["--variant", "label_uniform", "--eps", "0", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_g_hidden_g0": common + ["--graph_mode", "hidden", "--K", "8", "--gate", "0", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_g_hidden_K0": common + ["--graph_mode", "hidden", "--K", "0", "--gate", "0.5", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_g_input_g0": common + ["--graph_mode", "input", "--K", "8", "--gate", "0", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_g_hidden": common + ["--graph_mode", "hidden", "--K", "8", "--gate", "0.5", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_w1": common + ["--variant", "wasserstein", "--lam", "0.1", "--epochs", "2", "--max_chunks_per_epoch", "60"],
        "s_ema": common + ["--variant", "cdf_bce", "--lam", "0.01", "--ema_decay", "0.9999", "--epochs", "2", "--max_chunks_per_epoch", "60"],
    }
    t0 = time.time()
    names = list(tiny)
    for i in range(0, len(names), 3):
        procs = [(n, subprocess.Popen([PY, TRAINER] + tiny[n] + ["--device", "mps", "--no_record", "--runs_root", SMOKE_DIR,
                                                                 "--run_id", n], env=dict(os.environ, PYTHONPATH=REPO),
                                      stdout=open(os.path.join(SMOKE_DIR, f"_{n}.log"), "w"), stderr=subprocess.STDOUT))
                 for n in names[i:i + 3]]
        for n, p in procs:
            p.wait()
    R["tiny_runs_sec"] = time.time() - t0
    tr = {n: [h["val_kl"] for h in metrics_of(n)["history"]] for n in names}
    check("T2 same-seed determinism (identical val trajectory)", tr["s_none_a"] == tr["s_none_b"], tr["s_none_a"])
    for n in ("s_w1_lam0", "s_lu_eps0", "s_g_hidden_g0", "s_g_hidden_K0", "s_g_input_g0"):
        check(f"T3 {n} == baseline trajectory", tr[n] == tr["s_none_a"], tr[n])
    rd = [metrics_of(n)["final"]["arms"]["raw"]["val_reload_check_abs_delta"] for n in names]
    check("T4 reload delta == 0 for all tiny runs", all(x == 0.0 for x in rd), rd)
    m = metrics_of("s_g_hidden")
    check("T5 hidden graph K=8 gate=0.5: finite val KL, differs from baseline",
          np.isfinite(tr["s_g_hidden"]).all() and tr["s_g_hidden"] != tr["s_none_a"]
          and os.path.exists(os.path.join(SMOKE_DIR, "s_g_hidden", "best_model.pt")),
          {"graph": tr["s_g_hidden"], "base": tr["s_none_a"], "graph_params": m["model"]["params_graph"]})
    m = metrics_of("s_w1")
    check("T5b wasserstein lam=0.1: finite val KL, differs from baseline",
          np.isfinite(tr["s_w1"]).all() and tr["s_w1"] != tr["s_none_a"], {"w1": tr["s_w1"], "base": tr["s_none_a"]})
    m = metrics_of("s_ema")
    check("T5c EMA arm tracked with aux loss", "ema0.9999" in m["final"]["arms"] and np.isfinite(m["final"]["arms"]["ema0.9999"]["best_val_kl"]),
          {"ema_best_val": m["final"]["arms"]["ema0.9999"]["best_val_kl"], "raw": m["final"]["arms"]["raw"]["best_val_kl"]})
    # ---- T1: baseline trajectory reproduction (3 full epochs) ----
    t1 = time.time()
    p = run_trainer(common + ["--variant", "none", "--epochs", "3", "--run_id", "s_base_rep"], "_s_base_rep.log")
    R["t1_sec"] = time.time() - t1
    with open(os.path.join(str(MULTIARCH_RUNS_DIR), "mh_soffritto_9f_plain_s42", "metrics.json")) as f:
        ref = json.load(f)["history"][:3]
    got = metrics_of("s_base_rep")["history"]
    ref_v = [h["val_kl"] for h in ref]; got_v = [h["val_kl"] for h in got]
    ref_t = [h["train_kl"] for h in ref]; got_t = [h["train_kl"] for h in got]
    check("T1 baseline trajectory reproduced (val KL epochs 1-3 == multiarch baseline)",
          p.returncode == 0 and np.allclose(ref_v, got_v, atol=0, rtol=0) and np.allclose(ref_t, got_t, atol=1e-6, rtol=0),
          {"ref_val": ref_v, "got_val": got_v, "ref_train": ref_t, "got_train": got_t})
    # ---- T6: baseline checkpoint into graph model (gate=0) ----
    ck_path = os.path.join(str(ARCHZOO_RUNS_DIR), "az_soffritto_ema_9f_s42", "best_model.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)["model_state_dict"]
    from transofritto.archzoo_hic.train_soffritto_ext import attach_topology, evaluate_graph_full_chrom
    from transofritto.multiarch_hic.data import build_full_chrom_arrays
    from transofritto.multiarch_hic.run_common import evaluate_soffritto_full_chrom
    from transofritto.archzoo_hic import hic_graph as G
    from transofritto.multiarch_hic.models import build_soffritto
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    from transofritto.hic_hybrid.data import DEFAULT_TRAIN_CHROMS
    arrays, _ = build_full_chrom_arrays(default_data_csv("H1"), n_features=9, train_chroms=list(DEFAULT_TRAIN_CHROMS),
                                        val_chroms=[6], test_chroms=[6], teacher_scaling="standard")
    arrays["val"] = {6: arrays["val"][6]}
    attach_topology(arrays, default_data_csv("H1"), "HiC")
    mb = build_soffritto(9).to(dev); mb.load_state_dict({k: v.to(dev) for k, v in ck.items()}, strict=True); mb.eval()
    kl_b = float(evaluate_soffritto_full_chrom(mb, arrays["val"], dev, compute_metrics=False)["kl"])
    mg = G.build_soffritto_graph(9, gate=0.0, K=8).to(dev)
    mg.load_state_dict({k: v.to(dev) for k, v in ck.items()}, strict=False); mg.eval()
    kl_g0 = float(evaluate_graph_full_chrom(mg, arrays["val"], dev, compute_metrics=False)["kl"])
    mg8 = G.build_soffritto_graph(9, gate=0.5, K=8, kernel="gauss", tau=0.5).to(dev)
    mg8.load_state_dict({k: v.to(dev) for k, v in ck.items()}, strict=False); mg8.eval()
    kl_g5 = float(evaluate_graph_full_chrom(mg8, arrays["val"], dev, compute_metrics=False)["kl"])
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "az_soffritto_ema_9f_s42", "metrics.json")) as f:
        rec_kl = json.load(f)["final"]["arms"]["raw"]["best_val_kl"]
    check("T6 baseline ckpt -> SoffrittoHiCGraph(gate=0) == baseline val KL (0.03821); gate=0.5 signal active",
          abs(kl_b - rec_kl) < 1e-6 and abs(kl_g0 - kl_b) == 0.0 and abs(kl_g5 - kl_b) > 1e-5,
          {"kl_baseline": kl_b, "recorded": rec_kl, "kl_graph_gate0": kl_g0, "kl_graph_gate0.5": kl_g5})


def main() -> int:
    unit_loss_checks()
    unit_graph_checks()
    trainer_checks()
    n_pass = sum(1 for v in R["checks"].values() if v["pass"])
    R["summary"] = {"n_pass": n_pass, "n_total": len(R["checks"])}
    write_json(os.path.join(SMOKE_DIR, "smoke_opt78_invariants.json"), R)
    print(f"[summary] {n_pass}/{len(R['checks'])} invariants PASS -> {os.path.join(SMOKE_DIR, 'smoke_opt78_invariants.json')}")
    return 0 if n_pass == len(R["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
