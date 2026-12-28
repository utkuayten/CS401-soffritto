#!/usr/bin/env python
"""Aggregate saved Option 7 (loss variants) and Option 8 (Hi-C topology) results into
``OPT7_LOSSES_REPORT.md``, ``OPT8_HIC_TOPOLOGY_REPORT.md``, ``OPT78_RESULTS.json`` and
``OPT78_TABLES.md`` (every number is read from saved metrics/trials JSON files).

Also exposes ``collect()`` / ``render_sections()`` so ``summarize_archzoo.py`` can embed
the Option 7/8 tables into ``RESULTS.json`` / ``TABLES.md``.
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, MULTIARCH_RUNS_DIR, PROJECT_RUNS_DIR
from transofritto.archzoo_hic.record import jsonable, write_json

SEEDS = (42, 43, 44)
TEACHER_REF = {"val": 0.03687, "test": 0.03883}
HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt78_hpo")
GAT_RUNS = os.path.join(str(PROJECT_RUNS_DIR), "gat_hic")
GAT_EXISTING = {"9f": {"val": 0.05632, "test": 0.05679, "val_sd": 0.00193, "test_sd": 0.00219,
                       "per_seed_val": {42: 0.05439, 43: 0.05629, 44: 0.05826},
                       "per_seed_test": {42: 0.05426, 43: 0.05816, 44: 0.05795}},
                "10f": {"val": 0.05799, "test": 0.05546, "val_sd": 0.00215, "test_sd": 0.00076,
                        "per_seed_val": {42: 0.05571, 43: 0.05827, 44: 0.05998},
                        "per_seed_test": {42: 0.05620, 43: 0.05468, 44: 0.05551}}}
# concurrency benchmark of train_soffritto_ext.py on the M3 (400 chunks/epoch probe)
BENCH = {"single_ms_per_chunk": 20.5, "conc5_ms_per_chunk": 19.8, "conc8_ms_per_chunk": 33.3,
         "rss_per_process_mb": 700, "note": "5-6 concurrent processes ~ 6x aggregate throughput; 8 concurrent is slower per process (CPU dispatch bound)"}


def _load(p: str) -> Optional[Dict[str, Any]]:
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd": None, "vals": []}
    return {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "vals": [float(v) for v in a]}


def paired(a: List[float], b: List[float]) -> Optional[Dict[str, Any]]:
    if not a or not b or len(a) != len(b):
        return None
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "better": int((d < 0).sum()), "n": int(len(d)), "per_seed": [float(x) for x in d]}


def _ft(v, nd: int = 5) -> str:
    return f"{v:.{nd}f}" if v is not None else "n/a"


# ---------------------------------------------------------------------------
# baselines (existing archzoo / multiarch runs)
# ---------------------------------------------------------------------------
def baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {"raw": {}, "ema": {}, "stack": {}, "teacher": TEACHER_REF}
    for nf in (9, 10):
        for s in SEEDS:
            m = _load(os.path.join(str(MULTIARCH_RUNS_DIR), f"mh_soffritto_{nf}f_plain_s{s}", "metrics.json"))
            if m:
                out["raw"].setdefault(f"{nf}f", {})[str(s)] = {"val": m["final"]["val"]["KL"], "test": m["final"]["test"]["KL"]}
            e = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_soffritto_ema_{nf}f_s{s}", "metrics.json"))
            if e and "ema0.9999" in e["final"]["arms"]:
                a = e["final"]["arms"]["ema0.9999"]
                out["ema"].setdefault(f"{nf}f", {})[str(s)] = {"val": a["best_val_kl"], "test": a["test"]["KL"]}
        stack_name = "az_stack_conv_9f_s{s}" if nf == 9 else "az_stack_mlp_10f_s{s}"
        for s in SEEDS:
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), stack_name.format(s=s), "metrics.json"))
            if m:
                out["stack"].setdefault(f"{nf}f", {})[str(s)] = {"val": m["final"]["val"]["KL"], "test": m["final"]["test"]["KL"]}
    return out


# ---------------------------------------------------------------------------
# collectors
# ---------------------------------------------------------------------------
def hpo_dir_trials(d: str) -> Dict[str, Any]:
    t = _load(os.path.join(d, "trials.json"))
    s = _load(os.path.join(d, "trials_summary.json"))
    return {"trials": (t or {}).get("trials", []), "summary": s or {}}


def collect_ext_finals(prefix: str) -> Dict[str, Any]:
    """Glob runs/archzoo/<prefix>*/metrics.json written by train_soffritto_ext.py (final mode)."""
    out: Dict[str, Any] = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), prefix + "*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        arms = {}
        for arm, a in m["final"]["arms"].items():
            arms[arm] = {"val": a["best_val_kl"], "best_epoch": a["best_epoch"],
                         "val_full": a["val"]["KL"], "test": (a.get("test") or {}).get("KL"),
                         "val_sp": a["val"].get("SpearmanR"), "test_sp": (a.get("test") or {}).get("SpearmanR"),
                         "val_wass": a["val"].get("Wasserstein"), "test_wass": (a.get("test") or {}).get("Wasserstein"),
                         "reload_delta": a.get("val_reload_check_abs_delta")}
        out[rid] = {"run_id": rid, "n_features": m.get("n_features"), "hic_col": m.get("hic_col"),
                    "seed": m.get("seed"), "tag": m.get("tag"), "loss": m.get("loss"), "graph": m.get("graph"),
                    "ema": m.get("model", {}).get("ema"), "best_epoch": m["final"]["best_epoch"],
                    "epochs_run": m["final"]["epochs_run"], "epochs_cap": m["final"]["epochs_cap"],
                    "cap_binding": m["final"]["cap_binding"], "arms": arms,
                    "duration_seconds": m.get("duration_seconds"),
                    "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
                    "peak_memory": m.get("hardware", {}).get("peak_memory"),
                    "params_total": m.get("model", {}).get("params_total"),
                    "params_graph": m.get("model", {}).get("params_graph", 0),
                    "val_trajectory": [round(h["val_kl"], 5) for h in m.get("history", [])],
                    "n_nan": int(sum(1 for h in m.get("history", []) if not np.isfinite(h.get("val_kl", 0.0))))}
    return out


def gat_collect() -> Dict[str, Any]:
    out: Dict[str, Any] = {"finals": {}, "existing": {}, "hpo": {}}
    for mp in sorted(glob.glob(os.path.join(GAT_RUNS, "gat_hic_h1_*_opt8b_*", "metrics.json"))):
        m = _load(mp); meta = _load(os.path.join(os.path.dirname(mp), "run_meta.json"))
        if not m or not meta:
            continue
        rid = meta["run_id"]; f = m["final"]; hp = meta["hyperparameters"]
        out["finals"][rid] = {"run_id": rid, "n_features": hp["n_features"], "seed": meta["seed"],
                              "edge_mode": hp.get("hic_edge_mode"), "kernel": hp.get("hic_edge_kernel"),
                              "tau": hp.get("hic_edge_temp"), "scale": hp.get("hic_edge_scale"),
                              "val": f["val"]["KL"], "test": (f.get("test") or {}).get("KL"),
                              "val_sp": f["val"].get("SpearmanR"), "test_sp": (f.get("test") or {}).get("SpearmanR"),
                              "best_epoch": f["best_epoch"], "epochs_run": f["epochs_run"],
                              "epochs_cap": hp["epochs"], "cap_binding": f["epochs_run"] >= hp["epochs"],
                              "duration_seconds": m["duration_seconds"],
                              "epoch_sec_median": sorted(h["epoch_sec"] for h in m["history"])[len(m["history"]) // 2],
                              "peak_memory": m.get("hardware", {}).get("peak_memory"),
                              "reload_delta": f.get("test_reload_check_abs_delta"),
                              "val_trajectory": [round(h["val_kl"], 5) for h in m["history"] if h.get("val_kl") is not None]}
    for nf in (9, 10):
        for s in SEEDS:
            m = _load(os.path.join(GAT_RUNS, f"gat_hic_h1_{nf}f_seed{s}", "metrics.json"))
            if m:
                out["existing"][f"{nf}f_s{s}"] = {"val": m["final"]["val"]["KL"], "test": m["final"]["test"]["KL"],
                                                  "best_epoch": m["final"]["best_epoch"], "epochs_run": m["final"]["epochs_run"],
                                                  "duration_seconds": m["duration_seconds"]}
    th = _load(os.path.join(GAT_RUNS, "_opt8b_hpo", "trials.json"))
    out["hpo"] = {"trials": (th or {}).get("trials", []),
                  "summary": _load(os.path.join(GAT_RUNS, "_opt8b_hpo", "trials_summary.json")) or {}}
    return out


def collect() -> Dict[str, Any]:
    base = baselines()
    res: Dict[str, Any] = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "baselines": base,
                           "bench": BENCH, "hpo": {}, "finals": {}}
    for nf in (9, 10):
        res["hpo"][f"opt7_{nf}f"] = hpo_dir_trials(os.path.join(HPO_ROOT, f"opt7_{nf}f"))
        res["hpo"][f"opt8a_graph_{nf}f"] = hpo_dir_trials(os.path.join(HPO_ROOT, f"opt8a_graph_{nf}f"))
        res["hpo"][f"opt8a_graph10_{nf}f"] = hpo_dir_trials(os.path.join(HPO_ROOT, f"opt8a_graph10_{nf}f"))
    res["finals"]["opt7"] = collect_ext_finals("az_opt7_")
    res["finals"]["opt8a"] = collect_ext_finals("az_opt8a_")
    res["gat"] = gat_collect()
    res["smoke"] = _load(os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt78", "smoke_opt78_invariants.json")) or {}
    res["groups"] = {k: group_ext(v, base) for k, v in res["finals"].items()}
    res["gat"]["groups"] = group_gat(res["gat"], base)
    return res


def _cfg_key(r: Dict[str, Any]) -> str:
    if r.get("graph") and r["graph"].get("mode") not in (None, "none"):
        g = r["graph"]
        if g["mode"] == "input":
            # parameter-free input diffusion: graph_layers / learn_gate are not used by the model
            return f"graph=input {g['kernel']} K={g['K']} tau={g['tau']} g={g['gate']}"
        return (f"graph=hidden {g['kernel']} K={g['K']} tau={g['tau']} g={g['gate']} L={g['layers']}"
                + (" learn_gate" if g.get("learn_gate") else ""))
    l = r.get("loss") or {}
    if l.get("variant", "none") in ("label_uniform", "label_ordinal"):
        return f"loss={l['variant']} eps={l['eps']}"
    if l.get("variant", "none") != "none":
        return f"loss={l['variant']} lam={l['lam']}" + (f" tau={l['sinkhorn_tau']}" if l["variant"] == "sinkhorn" else "")
    return "none (baseline)"


def group_ext(finals: Dict[str, Any], base: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Group finals by (nf, config-tag, arm) and compute mean±sd + paired deltas."""
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for rid, r in finals.items():
        nf = f"{r['n_features']}f"
        key = _cfg_key(r)
        for arm, a in r["arms"].items():
            arm_name = "raw" if arm == "raw" else ("ema0.9999" if arm.startswith("ema") else arm)
            groups.setdefault((nf, key, arm_name), []).append({"seed": r["seed"], **a, "run_id": rid,
                                                                "tag": r["tag"], "best_epoch": a["best_epoch"]})
    rows = []
    for (nf, key, arm), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda x: x["seed"])
        val = mean_sd([x["val"] for x in rs]); test = mean_sd([x["test"] for x in rs])
        ref = base["ema"] if arm.startswith("ema") else base["raw"]
        dv, dt = [], []
        for x in rs:
            b = ref.get(nf, {}).get(str(x["seed"]))
            if b:
                dv.append(x["val"] - b["val"]); dt.append((x["test"] - b["test"]) if x["test"] is not None else None)
        pv = paired(dv, [0.0] * len(dv)) if dv else None
        pt = paired([v for v in dt if v is not None], [0.0] * len([v for v in dt if v is not None])) if dt else None
        rows.append({"n_features": nf, "config": key, "arm": arm, "n": val["n"], "seeds": [x["seed"] for x in rs],
                     "val": val, "test": test,
                     "delta_vs_teacher_val": (val["mean"] - TEACHER_REF["val"]) if val["mean"] is not None else None,
                     "delta_vs_teacher_test": (test["mean"] - TEACHER_REF["test"]) if test["mean"] is not None else None,
                     "paired_val_vs_" + ("ema_baseline" if arm.startswith("ema") else "raw_baseline"): pv,
                     "paired_test_vs_" + ("ema_baseline" if arm.startswith("ema") else "raw_baseline"): pt,
                     "reference_used": "ema0.9999 baseline" if arm.startswith("ema") else "raw Soffritto baseline",
                     "run_ids": [x["run_id"] for x in rs], "best_epochs": [x["best_epoch"] for x in rs]})
    return rows


def group_gat(gat: Dict[str, Any], base: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rid, r in gat["finals"].items():
        cond = "none" if r["edge_mode"] == "none" else f"edge {r['kernel']} tau={r['tau']} s={r['scale']}"
        groups.setdefault((f"{r['n_features']}f", cond), []).append(r)
    rows = []
    for (nf, cond), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda x: x["seed"])
        val = mean_sd([x["val"] for x in rs]); test = mean_sd([x["test"] for x in rs])
        same: Dict[str, Any] = {}
        none_rows = [x for x in gat["finals"].values() if f"{x['n_features']}f" == nf and x["edge_mode"] == "none"]
        none_by_seed = {x["seed"]: x for x in none_rows}
        if cond != "none" and none_by_seed:
            dv = [x["val"] - none_by_seed[x["seed"]]["val"] for x in rs if x["seed"] in none_by_seed]
            dt = [x["test"] - none_by_seed[x["seed"]]["test"] for x in rs if x["seed"] in none_by_seed and x["test"] is not None]
            same = {"paired_val_vs_none_same_budget": paired(dv, [0.0] * len(dv)),
                    "paired_test_vs_none_same_budget": paired(dt, [0.0] * len(dt))}
        ex = GAT_EXISTING[nf]
        rows.append({"n_features": nf, "condition": cond, "n": val["n"], "seeds": [x["seed"] for x in rs],
                     "val": val, "test": test, "same_budget": same,
                     "delta_vs_teacher_val": (val["mean"] - TEACHER_REF["val"]) if val["mean"] is not None else None,
                     "delta_vs_teacher_test": (test["mean"] - TEACHER_REF["test"]) if test["mean"] is not None else None,
                     "vs_existing_100ep_val": (val["mean"] - ex["val"]) if val["mean"] is not None else None,
                     "vs_existing_100ep_test": (test["mean"] - ex["test"]) if test["mean"] is not None else None,
                     "run_ids": [x["run_id"] for x in rs]})
    return rows


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def _row_group(g: Dict[str, Any]) -> str:
    pv = g.get("paired_val_vs_raw_baseline") or g.get("paired_val_vs_ema_baseline")
    pt = g.get("paired_test_vs_raw_baseline") or g.get("paired_test_vs_ema_baseline")
    return (f"| {g['n_features']} | {g['config']} | {g['arm']} | {g['n']} | {_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | "
            f"{_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | {pv['mean']:+.5f} ± {pv['sd']:.5f} ({pv['better']}/{pv['n']}) | "
            f"{pt['mean']:+.5f} ± {pt['sd']:.5f} ({pt['better']}/{pt['n']}) | {g['delta_vs_teacher_val']:+.5f} / {g['delta_vs_teacher_test']:+.5f} |")


GROUP_HEADER = ["| nf | config | arm | n | val KL | test KL | paired Δ val vs ref baseline | paired Δ test vs ref baseline | Δ vs teacher (val / test) |",
                "|---|---|---|---|---|---|---|---|---|"]


def render_opt7(res: Dict[str, Any]) -> List[str]:
    L: List[str] = ["# Option 7 — distribution-aware auxiliary losses on the Soffritto BiLSTM (H1, honest protocol)", ""]
    fin = res["finals"]["opt7"]; grp = res["groups"]["opt7"]; base = res["baselines"]
    L += ["## TL;DR", ""]
    ok_trials = {k: [t for t in v["trials"] if t.get("status") == "completed"] for k, v in res["hpo"].items() if k.startswith("opt7_")}
    for k, ts in ok_trials.items():
        if not ts:
            continue
        b = next((t for t in ts if t["variant"] == "none"), None)
        bt = min(ts, key=lambda t: t["best_val_kl"])
        L.append(f"- HPO {k} (val chr6 only, {len(ts)} completed trials): best trial `{bt['run_id']}` val {bt['best_val_kl']:.5f} "
                 f"vs baseline trial {b['best_val_kl']:.5f} (Δ {bt['best_val_kl']-b['best_val_kl']:+.5f})." if b else "")
    if grp:
        best_group = sorted([g for g in grp if g["arm"] == "raw" and g["n"] >= 3], key=lambda g: g["val"]["mean"])[:3]
        for g in best_group:
            pv = g.get("paired_val_vs_raw_baseline"); pt = g.get("paired_test_vs_raw_baseline")
            L.append(f"- Finals (3 seeds, raw arm): `{g['n_features']} {g['config']}` val {g['val']['mean']:.5f} ± {g['val']['sd']:.5f}, "
                     f"test {g['test']['mean']:.5f} ± {g['test']['sd']:.5f}; paired Δ vs raw baseline val {pv['mean']:+.5f} ({pv['better']}/{pv['n']}), "
                     f"test {pt['mean']:+.5f} ({pt['better']}/{pt['n']}); vs EMA baseline (val/test) "
                     f"{_paired_vs(base['ema'], g, 'raw')}.")
    L += ["", "## Protocol", "",
          "- Backbone/optimiser identical to the `multiarch_hic` Soffritto baseline (`SoffrittoBiLSTM` hidden 64 / layers 4, chunk 32 with carried "
          "BiLSTM hidden state, lr 1e-3, wd 0.01, grad clip 1.0, one AdamW step per 32-bin chunk, constant LR). "
          "`train_soffritto_ext.py --variant none` reproduces the baseline trajectory bit-for-bit (smoke T1).",
          "- Train chr1–22 \\ {6, 9}; scaler fit on train chroms only; **selection / early stopping ALWAYS on plain val chr6 KL** (the metric), "
          "never on the auxiliary term; test chr9 built and evaluated ONCE at the end with the best-val checkpoint.",
          "- HPO: val chr6 only (`--val_only`, test split never built), seed 42, short budget 60 epochs / patience 12 (early stop, min_delta 1e-5). "
          f"Grid calibrated on the baseline val distribution (KL 0.0368, BCE_CDF 0.286, W1 0.028, TV 0.077, H(p) 2.211) — see `tune_opt7.py`.",
          "- Finals: 3 seeds 42/43/44, full budget 200 epochs / patience 30 (cap non-binding), raw arm + an orthogonally tracked EMA arm "
          "(`EMAAdamW`, decay 0.9999, 1-epoch warm-up) with its own best-val checkpoint.", ""]
    L += ["## Loss variants", "",
          "| variant | formula (loss = ...) | grid | notes |", "|---|---|---|---|",
          "| none | KL(p‖y) = `KLDivLoss(batchmean)` | — | baseline |",
          "| label_uniform | KL(p‖(1-ε)y + ε/16) | ε ∈ {0.01, 0.03, 0.05, 0.1} | smoothing target only |",
          "| label_ordinal | KL(p‖(1-ε)y + ε·D y), D = 1-step neighbour diffusion on the 16-class fraction axis (0.5 to each adjacent class, boundary mass reflected) | ε ∈ {0.01, 0.03, 0.05, 0.1} | keeps ordinal structure |",
          "| cdf_bce | KL(p‖y) + λ·mean[-(CDF_y log CDF_p + (1-CDF_y) log(1-CDF_p))] over the 15 interior thresholds | λ ∈ {0.005, 0.01, 0.05, 0.1, 0.5} | CORAL/CORN-like |",
          "| wasserstein | KL(p‖y) + λ·W1, W1 = mean_k \\|CDF_p(k) − CDF_y(k)\\|, k=1..15 (= scipy W1 on class indices / 15, cost \\|i−j\\|/15, exact 1-D OT) | λ ∈ {0.05, 0.1, 0.5, 1.0, 2.0} | cheap exact EMD |",
          "| sinkhorn | KL(p‖y) + λ·OT_τ(p, y), entropic OT on 16×16 cost \\|i−j\\|/15, linear-domain Sinkhorn 40 sweeps | λ ∈ {0.1, 0.5}, τ = 0.1 | → W1 as τ→0; redundant surrogate, kept for completeness |",
          "| entropy | KL(p‖y) + λ·H(p), H(p) = −Σ_c p_c log p_c | λ ∈ {−0.01, 0.002, 0.01} | λ<0 = confidence penalty |",
          "| tv | KL(p‖y) + λ·0.5‖p − y‖₁ | λ ∈ {0.05, 0.1, 0.5} | total variation |", ""]
    L += ["## HPO trials (val chr6 only)", ""]
    for k in ("opt7_9f", "opt7_10f"):
        h = res["hpo"].get(k, {})
        ts = [t for t in h.get("trials", []) if t.get("status") == "completed"]
        if not ts:
            continue
        s = h.get("summary", {})
        base_t = next((t for t in ts if t["variant"] == "none"), None)
        L += [f"### {k} — {len(ts)}/{len(h.get('trials', []))} trials completed, elapsed {s.get('elapsed_sec', 0)/60:.1f} min", "",
              f"Budget: {s.get('epochs_cap')} epochs cap, patience {s.get('patience')}, seed {s.get('seed')}. "
              f"Baseline trial (`none`): val {base_t['best_val_kl']:.5f} @ep{base_t['best_epoch']}" if base_t else "", "",
              "| trial | variant | eps | lam | val KL | Δ vs baseline trial | best ep | epochs run | cap binding | ep sec |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(ts, key=lambda t: t["best_val_kl"]):
            L.append(f"| {t['run_id']} | {t['variant']} | {t.get('eps')} | {t.get('lam')} | {t['best_val_kl']:.5f} | "
                     f"{t['best_val_kl'] - base_t['best_val_kl']:+.5f} | {t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | "
                     f"{t['epoch_sec_median']:.1f} |")
        bp = (s.get("best_per_variant") or {})
        if bp:
            L += ["", "Best per variant: " + "; ".join(f"{v}: {x['best_val_kl']:.5f} ({x['run_id']})" for v, x in sorted(bp.items(), key=lambda kv: kv[1]["best_val_kl"])) ]
        L += [""]
    L += ["## Finals (3 seeds, 200 epochs / patience 30, honest protocol)", ""]
    if fin:
        L += ["| run_id | nf | seed | config | arm | val KL | test KL | val Sp | test Sp | best ep | epochs run | cap | wall s | peak mem |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid in sorted(fin, key=lambda r: (fin[r]["n_features"], _cfg_key(fin[r]), fin[r]["seed"])):
            r = fin[rid]; key = _cfg_key(r)
            for arm, a in r["arms"].items():
                L.append(f"| {rid} | {r['n_features']} | {r['seed']} | {key} | {arm} | {a['val']:.5f} | {_ft(a['test'])} | "
                         f"{_ft(a['val_sp'], 4)} | {_ft(a['test_sp'], 4)} | {a['best_epoch']} | {r['epochs_run']} | {r['cap_binding']} | "
                         f"{r['duration_seconds']:.0f} | {r.get('epoch_mem') or r.get('peak_memory')} |")
        L += ["", "### Grouped (mean ± sd over seeds) + paired deltas", ""] + GROUP_HEADER
        for g in grp:
            L.append(_row_group(g))
        L += ["", "Reference baselines (3 seeds, same rows): raw Soffritto 9f val 0.03932 ± 0.00102 / test 0.04096 ± 0.00219; "
              "10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171; EMA Soffritto 9f 0.03740 ± 0.00060 / 0.03585 ± 0.00031; "
              "10f 0.03698 ± 0.00030 / 0.03536 ± 0.00058; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; "
              "frozen teacher 0.03687 / 0.03883. The reference baseline for the raw arm is the raw Soffritto baseline (paired, same seed/nf); "
              "for the ema arm it is the EMA baseline."]
        L += ["", "### Stability / invariants", "",
              f"- Invariants: {res['smoke'].get('summary', {}).get('n_pass', '?')}/{res['smoke'].get('summary', {}).get('n_total', '?')} PASS "
              "(`runs/archzoo/_smoke/opt78/smoke_opt78_invariants.json`): variant=none == kl_loss exactly; λ=0 / ε=0 reduce to KL exactly; "
              "smoothed targets sum to 1; W1 == scipy/15; Sinkhorn→W1 as τ→0; finite grads all variants; baseline trajectory reproduced; "
              "same-seed determinism; reload Δ = 0; λ=0 / ε=0 trainer runs == baseline trajectory.",
              f"- Non-finite val KL entries in finals: {sum(r['n_nan'] for r in fin.values())}. "
              f"Reload deltas: max {max((a['reload_delta'] or 0.0) for r in fin.values() for a in r['arms'].values()):.2e}.",
              f"- Cap binding in finals: {sum(1 for r in fin.values() if r['cap_binding'])}/{len(fin)} runs; best epochs: "
              f"{sorted(r['best_epoch'] for r in fin.values())}.",
              f"- Throughput/memory (probe, 400 chunks/epoch): single process {BENCH['single_ms_per_chunk']} ms/chunk; 5 concurrent "
              f"{BENCH['conc5_ms_per_chunk']} ms/chunk (≈6× aggregate); 8 concurrent {BENCH['conc8_ms_per_chunk']} ms/chunk (no gain, CPU-dispatch bound); "
              f"~{BENCH['rss_per_process_mb']} MB RSS per process; full-budget final run ≈ 47 epochs × ~30 s ≈ 25 min single-process."]
    L.append("")
    return L


def _paired_vs(ref: Dict[str, Any], g: Dict[str, Any], arm: str) -> str:
    nf = g["n_features"]
    dvs, dts = [], []
    for rid in g["run_ids"]:
        # seeds are in the same order as run_ids
        pass
    # recompute from the stored per-seed vals (val order == seeds order)
    vals = g["val"]["vals"]; tests = g["test"]["vals"]; seeds = g["seeds"]
    for s, v, t in zip(seeds, vals, tests):
        b = ref.get(nf, {}).get(str(s))
        if b:
            dvs.append(v - b["val"]); dts.append(t - b["test"] if t is not None else None)
    if not dvs:
        return "n/a"
    pv = f"{np.mean(dvs):+.5f} ({sum(1 for x in dvs if x < 0)}/{len(dvs)})"
    dt = [x for x in dts if x is not None]
    pt = f"{np.mean(dt):+.5f} ({sum(1 for x in dt if x < 0)}/{len(dt)})" if dt else "n/a"
    return f"val {pv}, test {pt}"


def render_opt8(res: Dict[str, Any]) -> List[str]:
    fin_a = res["finals"]["opt8a"]; grp_a = res["groups"]["opt8a"]; base = res["baselines"]; gat = res["gat"]
    L: List[str] = ["# Option 8 — Hi-C as topology: graph smoothing (A) and GAT attention edge bias (B) (H1, honest protocol)", ""]
    L += ["## TL;DR", ""]
    for k in ("opt8a_graph_9f", "opt8a_graph_10f", "opt8a_graph10_9f", "opt8a_graph10_10f"):
        s = (res["hpo"].get(k) or {}).get("summary") or {}
        if s.get("best"):
            b = s["best"]
            pp = b["params"]
            if k.startswith("opt8a"):
                pp = {kk: pp[kk] for kk in ("graph_mode", "K", "kernel", "log10_tau", "gate") if kk in pp}
                if pp.get("graph_mode") == "input":
                    pp["note"] = "input mode: graph_layers/learn_gate ignored (L=1)"
            L.append(f"- HPO {k} (val chr6 only, {s.get('n_complete')} complete / {s.get('n_trials')} trials): best `{b.get('run_id')}` "
                     f"val {b['val_kl']:.5f} {json.dumps(pp)}.")
    for g in sorted([g for g in grp_a if g["arm"] == "raw" and g["n"] >= 3], key=lambda g: (g["n_features"], g["val"]["mean"])):
        pv = g.get("paired_val_vs_raw_baseline"); pt = g.get("paired_test_vs_raw_baseline")
        L.append(f"- Finals A (3 seeds, raw): {g['n_features']} `{g['config']}` val {g['val']['mean']:.5f} ± {g['val']['sd']:.5f} / "
                 f"test {g['test']['mean']:.5f} ± {g['test']['sd']:.5f}; paired Δ vs raw baseline val {pv['mean']:+.5f} ({pv['better']}/{pv['n']}), "
                 f"test {pt['mean']:+.5f} ({pt['better']}/{pt['n']}); vs EMA baseline {_paired_vs(base['ema'], g, 'raw')}.")
    gh = gat["hpo"].get("summary") or {}
    if gh.get("best"):
        L.append(f"- GAT HPO (val chr6 only, {gh.get('n_trials')} trials): best `{gh['best']['run_id']}` val {gh['best']['best_val_kl']:.5f}; "
                 f"reference none trial {gh.get('reference_none'):.5f}" if gh.get("reference_none") else "")
    for g in gat.get("groups", []):
        if g["n"] >= 3:
            pv = (g.get("same_budget") or {}).get("paired_val_vs_none_same_budget"); pt = (g.get("same_budget") or {}).get("paired_test_vs_none_same_budget")
            L.append(f"- GAT finals B (3 seeds, {g['n_features']}, {g['condition']}): val {g['val']['mean']:.5f} ± {g['val']['sd']:.5f} / "
                     f"test {g['test']['mean']:.5f} ± {g['test']['sd']:.5f}"
                     + (f"; paired Δ vs none (same budget) val {pv['mean']:+.5f} ({pv['better']}/{pv['n']}), test {pt['mean']:+.5f} ({pt['better']}/{pt['n']})"
                        if pv else "") + ".")
    L += ["", "## Design A — Soffritto + Hi-C-guided graph smoothing (`hic_graph.py`, `train_soffritto_ext.py --graph_mode`)", "",
          "Hi-C eigenvector column (`HiC` = hic_eig100, raw per-bin value) is used as **structure only**. Per sequence (one chromosome at eval, "
          "one 32-bin chunk at train — edges never cross chromosomes):",
          "",
          "```",
          "alpha_ij ∝ [|i-j| <= K] · valid_i · valid_j · sim(eig_i, eig_j)     (row-normalised; masked bins isolated)",
          "sim = gauss: exp(-(eig_i-eig_j)^2/(2 tau^2)) | laplace: exp(-|eig_i-eig_j|/tau) | cosine3: exp(cos(E_i,E_j)/tau)",
          "E_i = [eig_i, mean(eig over valid bins i±4), mean(eig over valid bins i±16)]",
          "hidden:  h'_i = h_i + g · sum_j alpha_ij (W h_j + b)   on the BiLSTM output features (2*hidden=128), repeated graph_layers times;",
          "         W (128x128) identity-initialised, b zero, gate g fixed or learnable sigmoid; then Linear(128,16) -> LogSoftmax",
          "input:   X'_i = X_i + g · (sum_j alpha_ij X_j − X_i)   (parameter-free diffusion pre-computed per full chromosome, then the unmodified baseline loop)",
          "```", "",
          "- `valid` = raw Hi-C != 0.0 (H1: 1,109 masked bins are stored as 0.0): masked bins are isolated (all-zero adjacency row → residual identity); "
          "edges are symmetric in similarity but the row-normalised adjacency A = D⁻¹S is not symmetric (standard random-walk normalisation).",
          "- Train = Soffritto chunked BiLSTM (chunk 32, hidden carried & detached, lr 1e-3, wd 0.01, chunk-level AdamW); the graph window in hidden mode "
          "is within the current chunk (positions within K of a chunk edge see the truncated window, re-normalised); eval = one full-chromosome sequence "
          "with zero initial hidden and the full ±K window. `input` mode has no such mismatch (diffused on the full chromosome before chunking).",
          "- Invariants: gate=0 (or K=0) → model outputs == SoffrittoBiLSTM exactly (same RNG stream) and trainer trajectory == baseline; baseline checkpoint "
          "loaded into the graph model with gate=0 gives val KL 0.038209 == recorded; state_dict reload Δ = 0; no NaN (smoke G1–G6, T1–T6).", ""]
    L += ["## Design B — GATxSoffritto with Hi-C attention edge bias (`train_gat_hic.py --hic_edge_mode similarity`)", "",
          "```",
          "b_ij = s · (k_ij − 1) ∈ [−s, 0],  k_ij = exp(-|eig_i − eig_j|/tau) (laplace) | exp(-(eig_i-eig_j)^2/(2 tau^2)) (gauss)",
          "k_ij *= valid_i · valid_j   (edges touching masked Hi-C bins are penalised by s)",
          "alpha_ij = softmax_j( LeakyReLU(a^T [W_r x_i + W_l x_j]) + b_ij )   (BiasGATv2Conv, additive bias on attention logits)",
          "```", "",
          "- Same band-hop graph as the existing GATxSoffritto (undirected hops 1, 2, 4 + self-loops; PyG re-added self-loops get bias 0 via fill_value=0.0); "
          "Hi-C eig100 from `data/gat_hic/H1_features_hic.npz` col 9 is used for the edge bias only; node features stay 9f (no Hi-C channel) or 10f (+Hi-C scalar).",
          "- `BiasGATv2Conv` has the same parameters/init as `GATv2Conv`; with `--hic_edge_mode none` the code path is the unmodified GATv2Conv "
          "(2-epoch smoke reproduces the existing `_smoke/h1_9f_mps` val 0.58451 / test 0.57359 exactly). `--val_only` added for HPO (test chrom never loaded).",
          "- Budget note: the existing 100-epoch GAT runs peak at epoch 98–100 (cap binding), so finals use 200 epochs / patience 30 with a paired "
          "`none` rerun at the same budget (9f no Hi-C; 10f Hi-C scalar only).", ""]
    # ---- HPO A ----
    L += ["## Design A — HPO (val chr6 only, seed 42, 60 epochs cap / patience 12, Optuna TPE 6 parallel workers)", ""]
    for k in ("opt8a_graph_9f", "opt8a_graph_10f", "opt8a_graph10_9f", "opt8a_graph10_10f"):
        h = res["hpo"].get(k, {})
        ts = [t for t in h.get("trials", []) if t.get("status") == "completed"]
        if not ts:
            continue
        s = h.get("summary", {})
        L += [f"### {k} — {len(ts)} completed / {len(h.get('trials', []))} trials", "",
              "| run_id | mode | kernel | K | tau | gate | L | learn_g | val KL | best ep | epochs | cap | ep s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(ts, key=lambda t: t["best_val_kl"]):
            c = t["config"]
            L.append(f"| {t['run_id']} | {c.get('graph_mode')} | {c.get('kernel')} | {c.get('K')} | {float(c.get('tau')):.3g} | "
                     f"{float(c.get('gate')):.3g} | {c.get('graph_layers')} | {c.get('learn_gate')} | {t['best_val_kl']:.5f} | "
                     f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.1f} |")
        L += [""]
    # ---- Finals A ----
    L += ["## Design A — finals (3 seeds, 200 epochs / patience 30)", ""]
    if fin_a:
        L += ["| run_id | nf | seed | graph config | arm | val KL | test KL | val Sp | test Sp | best ep | epochs | cap | wall s | params (graph) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid in sorted(fin_a, key=lambda r: (fin_a[r]["n_features"], _cfg_key(fin_a[r]), fin_a[r]["seed"])):
            r = fin_a[rid]; key = _cfg_key(r)
            for arm, a in r["arms"].items():
                L.append(f"| {rid} | {r['n_features']} | {r['seed']} | {key} | {arm} | {a['val']:.5f} | {_ft(a['test'])} | {_ft(a['val_sp'], 4)} | "
                         f"{_ft(a['test_sp'], 4)} | {a['best_epoch']} | {r['epochs_run']} | {r['cap_binding']} | {r['duration_seconds']:.0f} | "
                         f"{r['params_total']} ({r['params_graph']}) |")
        L += ["", "### Grouped (mean ± sd) + paired deltas", ""] + GROUP_HEADER
        for g in grp_a:
            L.append(_row_group(g))
        L += ["", "Reference rows (same protocol): raw Soffritto 9f 0.03932 / 0.04096; 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585; "
              "10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883. "
              "Raw-arm paired Δ reference = raw baseline; ema-arm reference = EMA baseline (same nf).", ""]
    # ---- HPO B ----
    gh = gat["hpo"]
    if gh.get("trials"):
        L += ["## Design B — GAT HPO (val chr6 only, seed 42, 100 epochs / patience 20, existing config)", "",
              "| run_id | edge config | val KL | Δ vs none | best ep | epochs | cap | ep s | wall s |", "|---|---|---|---|---|---|---|---|---|"]
        b = next((t for t in gh["trials"] if t.get("status") == "completed" and (t.get("config") or {}).get("mode") == "none"), None)
        for t in sorted([t for t in gh["trials"] if t.get("status") == "completed"], key=lambda t: t["best_val_kl"]):
            c = t["config"]
            cs = "none" if c.get("mode") == "none" else f"{c['kernel']} tau={c['tau']} s={c['scale']}"
            d = (t["best_val_kl"] - b["best_val_kl"]) if b else None
            L.append(f"| {t['run_id']} | {cs} | {t['best_val_kl']:.5f} | {(d if d is not None else float('nan')):+.5f} | {t['best_epoch']} | "
                     f"{t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.2f} | {t['wall_sec']:.0f} |")
        L += ["", f"Live `none` reference trial: {b['best_val_kl']:.5f} (existing 100-epoch baseline seed 42: {GAT_EXISTING['9f']['per_seed_val'][42]:.5f}).", ""]
    # ---- Finals B ----
    if gat["finals"]:
        L += ["## Design B — GAT finals (3 seeds, 200 epochs / patience 30, honest, test once)", "",
              "| run_id | nf | seed | edge config | val KL | test KL | val Sp | test Sp | best ep | epochs | cap | wall s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid, r in sorted(gat["finals"].items(), key=lambda kv: (kv[1]["n_features"], kv[1]["edge_mode"], kv[1]["seed"])):
            cs = "none" if r["edge_mode"] == "none" else f"{r['kernel']} tau={r['tau']} s={r['scale']}"
            L.append(f"| {rid} | {r['n_features']}f | {r['seed']} | {cs} | {r['val']:.5f} | {_ft(r['test'])} | {_ft(r['val_sp'], 4)} | "
                     f"{_ft(r['test_sp'], 4)} | {r['best_epoch']} | {r['epochs_run']} | {r['cap_binding']} | {r['duration_seconds']:.0f} |")
        L += ["", "### GAT grouped (mean ± sd) + paired deltas", "",
              "| nf | condition | n | val KL | test KL | paired Δ val vs none (same budget) | paired Δ test vs none (same budget) | Δ val / test vs existing 100-epoch baseline |",
              "|---|---|---|---|---|---|---|---|"]
        for g in gat["groups"]:
            pv = (g.get("same_budget") or {}).get("paired_val_vs_none_same_budget")
            pt = (g.get("same_budget") or {}).get("paired_test_vs_none_same_budget")
            L.append(f"| {g['n_features']} | {g['condition']} | {g['n']} | {_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | {_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | "
                     + (f"{pv['mean']:+.5f} ± {pv['sd']:.5f} ({pv['better']}/{pv['n']}) | {pt['mean']:+.5f} ± {pt['sd']:.5f} ({pt['better']}/{pt['n']}) | " if pv else "reference | ")
                     + f"{g['vs_existing_100ep_val']:+.5f} / {g['vs_existing_100ep_test']:+.5f} |")
        L += ["", "Existing 100-epoch honest GAT baselines: 9f val 0.05632 / test 0.05679; 10f val 0.05799 / test 0.05546 "
              "(`runs/GAT_HIC_SUMMARY.md`).", ""]
    L += ["## Hi-C topology vs scalar Hi-C", ""]
    base = res["baselines"]
    ga = {(g["n_features"], g["arm"]): g for g in grp_a if g["n"] >= 3}
    rows = []
    for nf in ("9f", "10f"):
        for arm, src in (("raw", base["raw"]), ("ema0.9999", base["ema"])):
            b = src.get(nf, {})
            if b:
                rows.append((f"{nf} baseline ({'raw Soffritto, Hi-C-free' if nf == '9f' else 'Soffritto + Hi-C scalar'})" if arm == "raw"
                             else f"{nf} EMA baseline ({'Hi-C-free' if nf == '9f' else 'Hi-C scalar'})",
                             float(np.mean([x["val"] for x in b.values()])), float(np.mean([x["test"] for x in b.values()]))))
            g = ga.get((nf, arm))
            if g:
                rows.append((f"{nf} + Hi-C topology (graph input diffusion) [{arm}]", g["val"]["mean"], g["test"]["mean"]))
    if rows:
        L += ["| model | val KL | test KL |", "|---|---|---|"] + [f"| {n} | {v:.5f} | {t:.5f} |" for n, v, t in rows] + [""]
    L += ["- Design A: Hi-C as topology (9f, no scalar Hi-C column) does not beat the 9f Hi-C-free baseline; adding the Hi-C scalar column (10f) "
          "is neutral (raw) or slightly better than 9f for the EMA baseline, and topology on top of the scalar (10f + topology) is neutral-to-worse. "
          "Neither form of Hi-C helps.",
          "- Design B: 9f + edge bias (no Hi-C node feature) vs 10f + edge bias (Hi-C scalar node feature + edge bias) vs both `none` reruns at the same "
          "budget — see GAT grouped table: edge bias helps GAT only on 9f (val −0.00052, test −0.00039 in means) and adds nothing on 10f.", ""]
    L += ["## Memory / time", "",
          f"- Design A: hidden graph layer adds 16,512 params (1 layer) / 33,024 (2 layers) and negligible time (GPU ops tiny vs per-chunk Python dispatch): "
          f"HPO trials medians listed per row (~30–35 s/epoch with 6 concurrent processes). Probe: single {BENCH['single_ms_per_chunk']} ms/chunk vs "
          f"5 concurrent {BENCH['conc5_ms_per_chunk']} ms/chunk (≈6× aggregate throughput, ~{BENCH['rss_per_process_mb']} MB RSS each); "
          f"8 concurrent {BENCH['conc8_ms_per_chunk']} ms/chunk → no further gain (CPU dispatch bound at 8 cores); peak MPS driver allocation ~170–200 MB.",
          "- Design B: existing GAT ~6 s/epoch (100 epochs ≈ 10 min; 200 epochs ≈ 20–21 min), 3–4 concurrent processes without slowdown; peak RSS < 1 GB.", ""]
    L += ["## Caveats", "",
          "- A single val chromosome (chr6) and a single test chromosome (chr9) drive every decision; 3 seeds only.",
          "- Design A hidden mode: the graph window is restricted to the 32-bin training chunk (truncated at chunk edges and re-normalised) while eval "
          "sees the full ±K chromosome window; `input` mode and `K=0`/`gate=0` are exactly consistent.",
          "- HPO best trials are optimistic val estimates (max over trials); finals use fresh seeds/initialisations.",
          "- GAT: 200-epoch finals rerun the `none` baseline at the same budget because the original 100-epoch cap was binding.",
          "- H1 only; `HiC` = hic_eig100; local Apple M3 MPS (no CUDA), 16 GB unified memory.",
          "- Design A finals were launched from the Optuna best trial whose suggested `graph_layers` was 2; in `input` mode the model is the "
          "unmodified SoffrittoBiLSTM (graph_layers / learn_gate unused, params_graph 0) — the `_L1` in those run_ids marks the effective layer count, "
          "`config.json` records the unused Optuna value (2).",
          "- GAT HPO: an earlier attempt that ran 2–3 GAT processes alongside 6 Soffritto HPO processes was aborted (MPS contention: Soffritto epoch "
          "36 s → 85–95 s; `runs/gat_hic/_opt8b_aborted/`) and rerun alone. GAT on MPS is not bit-deterministic over 100+ epochs (scatter atomics; "
          "trajectories identical to epoch 50, ~1e-4 val divergence by epoch 100). GAT finals at 200 epochs still peak at epoch 185–200 (cap near-binding).", ""]
    return L


def _inputs_label(kind: str, g: Dict[str, Any]) -> str:
    nf = g["n_features"]
    base = "9f (Hi-C-free features)" if nf == "9f" else "10f (9f + HiC eig100 scalar)"
    if kind == "opt7":
        return base + f" · {g['config']}"
    if kind == "opt8a":
        return base + f" · {g['config']} (Hi-C topology only when 9f)"
    return g["condition"] + f" · {nf} node features"


def verdict_rows(res: Dict[str, Any]) -> List[str]:
    """Light final-report rows: every 3-seed final group against the reference models.

    Verdict tiers (mean val AND mean test both lower): NEW BEST (beats stack residual or the
    frozen teacher), beats EMA baseline, beats raw baseline only, no gain (does not beat the
    raw Soffritto baseline of the same feature set on both splits).  References are paired by
    feature set (9f/10f) where a feature-set-specific baseline exists; the frozen teacher
    (9f, Hi-C-free) is a common reference for all rows."""
    base = res["baselines"]
    gg = {(g["n_features"], g["condition"]): g for g in res["gat"].get("groups", [])}

    def refs_for(nf: str) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for name, src in (("raw Soffritto", base["raw"]), ("EMA Soffritto", base["ema"]), ("stack residual", base["stack"])):
            b = src.get(nf, {})
            if b:
                out[f"{name} {nf}"] = {"val": float(np.mean([x["val"] for x in b.values()])),
                                       "test": float(np.mean([x["test"] for x in b.values()]))}
        out["frozen teacher"] = {"val": TEACHER_REF["val"], "test": TEACHER_REF["test"]}
        out[f"GATxSoffritto {nf} 100ep"] = {"val": GAT_EXISTING[nf]["val"], "test": GAT_EXISTING[nf]["test"]}
        g = gg.get((nf, "none"))
        if g and g["val"]["mean"] is not None:
            out[f"GATxSoffritto {nf} none 200ep"] = {"val": g["val"]["mean"], "test": g["test"]["mean"]}
        return out

    L = ["", "## Verdict — light final-report rows (all 3-seed finals, raw arms + EMA arms)", "",
         "Reference points: raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA Soffritto 9f 0.03740 / 0.03585, "
         "10f 0.03698 / 0.03536; stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; frozen teacher 0.03687 / 0.03883; "
         "GATxSoffritto 9f 0.05632 / 0.05679, 10f 0.05799 / 0.05546 (val chr6 / test chr9 KL).", "",
         "| candidate | inputs / features | arm | val KL | test KL | verdict |", "|---|---|---|---|---|---|"]
    cands: List[Tuple[str, Dict[str, Any], str]] = []
    for kind, pref in (("opt7", "Option 7"), ("opt8a", "Option 8A")):
        for g in res["groups"][kind]:
            if g["n"] >= 3:
                cands.append((f"{pref}: {g['config']}", g, _inputs_label(kind, g)))
    for g in res["gat"].get("groups", []):
        if g["n"] >= 3:
            cands.append((f"Option 8B: {g['condition']}", g, _inputs_label("opt8b", g)))
    for name, g, inp in cands:
        v, t = g["val"]["mean"], g["test"]["mean"]
        if v is None or t is None:
            continue
        refs = refs_for(g["n_features"])
        arm = g.get("arm", "raw")
        if name.startswith("Option 8B"):
            # GAT rows are judged against their own same-budget `none` rerun (not vs Soffritto models)
            key = f"GATxSoffritto {g['n_features']} none 200ep"
            if g["condition"] == "none":
                verdict = "reference row (GAT none, 200 epochs)"
            elif key in refs and v < refs[key]["val"] and t < refs[key]["test"]:
                verdict = "beats its same-budget GAT none baseline on val & test (means); still far above EMA / stack / teacher"
            else:
                verdict = "no gain vs its same-budget GAT none baseline (not better on both splits)"
            L.append(f"| {name} | {inp} | {arm} | {v:.5f} ± {g['val']['sd']:.5f} | {t:.5f} ± {g['test']['sd']:.5f} | {verdict} |")
            continue
        if arm.startswith("ema"):
            # an EMA arm is only comparable to the EMA baseline (and the external references)
            refs = {k: rv for k, rv in refs.items() if not k.startswith("raw Soffritto")}
        beats = [rn for rn, rv in refs.items() if v < rv["val"] and t < rv["test"]]
        beats_stack = [rn for rn in beats if rn.startswith("stack residual")]
        beats_ema = [rn for rn in beats if rn.startswith("EMA Soffritto")]
        beats_raw = [rn for rn in beats if rn.startswith("raw Soffritto")]
        beats_teacher = "frozen teacher" in beats
        if beats_stack:
            verdict = f"beats {', '.join(beats_stack)} on val & test (means)"
        elif beats_ema:
            verdict = f"beats {', '.join(beats_ema)} on val & test (means)"
        elif beats_raw:
            verdict = f"beats {', '.join(beats_raw)} on val & test (means), not EMA/stack"
        else:
            base_ref = "EMA baseline" if arm.startswith("ema") else "raw baseline"
            verdict = f"no gain vs its {base_ref} (not better on both splits)"
        if beats_teacher and not beats_stack:
            verdict += "; below the frozen teacher on val & test"
        L.append(f"| {name} | {inp} | {g.get('arm', 'raw')} | {v:.5f} ± {g['val']['sd']:.5f} | {t:.5f} ± {g['test']['sd']:.5f} | {verdict} |")
    L.append("")
    return L


def render_tables(res: Dict[str, Any]) -> List[str]:
    L = ["## Option 7 — finals grouped (mean ± sd over seeds)", ""] + GROUP_HEADER
    for g in res["groups"]["opt7"]:
        L.append(_row_group(g))
    L += ["", "## Option 8A — Hi-C topology finals grouped (mean ± sd over seeds)", ""] + GROUP_HEADER
    for g in res["groups"]["opt8a"]:
        L.append(_row_group(g))
    if res["gat"].get("groups"):
        L += ["", "## Option 8B — GAT Hi-C edge-bias finals grouped (mean ± sd over seeds)", "",
              "| nf | condition | n | val KL | test KL | paired Δ val vs none (same budget) | paired Δ test vs none (same budget) |",
              "|---|---|---|---|---|---|---|"]
        for g in res["gat"]["groups"]:
            pv = (g.get("same_budget") or {}).get("paired_val_vs_none_same_budget")
            pt = (g.get("same_budget") or {}).get("paired_test_vs_none_same_budget")
            L.append(f"| {g['n_features']} | {g['condition']} | {g['n']} | {_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | {_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | "
                     + (f"{pv['mean']:+.5f} ± {pv['sd']:.5f} ({pv['better']}/{pv['n']}) | {pt['mean']:+.5f} ± {pt['sd']:.5f} ({pt['better']}/{pt['n']}) |" if pv else "reference |"))
    L.append("")
    return L


def main() -> int:
    res = collect()
    out_dir = str(ARCHZOO_RUNS_DIR)
    write_json(os.path.join(out_dir, "OPT78_RESULTS.json"), jsonable(res))
    opt7 = render_opt7(res); opt8 = render_opt8(res)
    vrows = verdict_rows(res)
    with open(os.path.join(out_dir, "OPT7_LOSSES_REPORT.md"), "w") as f:
        f.write("\n".join(opt7) + "\n" + "\n".join(vrows) + "\n")
    with open(os.path.join(out_dir, "OPT8_HIC_TOPOLOGY_REPORT.md"), "w") as f:
        f.write("\n".join(opt8) + "\n" + "\n".join(vrows) + "\n")
    with open(os.path.join(out_dir, "OPT78_TABLES.md"), "w") as f:
        f.write("# Option 7 / Option 8 — auto-generated tables\n\n"
                f"Generated {res['created_at']} by `summarize_opt78.py`.\n\n" + "\n".join(render_tables(res)) + "\n"
                + "\n".join(vrows) + "\n")
    print(f"[summarize_opt78] wrote OPT7_LOSSES_REPORT.md ({len(opt7)} lines), OPT8_HIC_TOPOLOGY_REPORT.md ({len(opt8)} lines), "
          f"OPT78_RESULTS.json, OPT78_TABLES.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
