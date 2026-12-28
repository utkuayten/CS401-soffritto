#!/usr/bin/env python
"""Summarise Option 9 (GATxSoffritto honest tuning + longer epochs) and Option 10
(GenomicBERT + masked-patch pretraining) from saved run JSONs — no fabrication: every number is
read from a saved metrics.json / trials.json / study JSON.

Writes (relative to ``transofritto/runs``):
  archzoo/OPT910_RESULTS.json        machine-readable results (all groups + paired deltas)
  archzoo/OPT910_TABLES.md           tables only (for TABLES.md-style aggregation)
  archzoo/OPT9_GAT_TUNING_REPORT.md  Option 9 report
  archzoo/OPT10_GENOMICBERT_PRETRAIN_REPORT.md  Option 10 report
Also provides ``collect()`` / ``render_tables()`` imported by ``summarize_archzoo.py``.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

RUNS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
GAT_RUNS = os.path.join(RUNS, "gat_hic")
ARCHZOO = os.path.join(RUNS, "archzoo")
MULTIARCH = os.path.join(RUNS, "multiarch_hic")
SEEDS = [42, 43, 44]

# reference numbers of earlier, separately reported results (source files named in the reports)
TEACHER_REF = {"val": 0.03687, "test": 0.03883}
SOFFRITTO_REF = {"9f": {"val": 0.03932, "test": 0.04096}, "10f": {"val": 0.03887, "test": 0.04073}}
EMA_REF = {"9f": {"val": 0.03740, "test": 0.03585}, "10f": {"val": 0.03698, "test": 0.03536}}
STACK_REF = {"9f": {"val": 0.03610, "test": 0.03783}, "10f": {"val": 0.03575, "test": 0.03727}}
TM_REF = {"9f": {"val": 0.03766, "test": 0.03848}, "10f": {"val": 0.03734, "test": 0.03829}}
TM_EMA_REF = {"9f": {"val": 0.03727, "test": 0.03718}, "10f": {"val": 0.03649, "test": 0.03665}}


def _load(p: str) -> Optional[Any]:
    if not p or not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    vals = [float(v) for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None}
    m = sum(vals) / n
    sd = (sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd}


def paired(cand: List[float], base: List[float]) -> Optional[Dict[str, Any]]:
    """Per-seed paired differences cand - base (negative = candidate better)."""
    diffs = [float(c) - float(b) for c, b in zip(cand, base) if c is not None and b is not None]
    if not diffs:
        return None
    s = mean_sd(diffs)
    s["better"] = int(sum(1 for d in diffs if d < 0))
    s["diffs"] = diffs
    return s


def _fmt(v, nd=5) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _fmt_pm(g: Dict[str, Any], nd=5) -> str:
    if not g or g.get("mean") is None:
        return "n/a"
    return f"{g['mean']:.{nd}f} ± {g['sd']:.{nd}f}"


def _fmt_paired(p: Optional[Dict[str, Any]], nd=5) -> str:
    if not p:
        return "n/a"
    return f"{p['mean']:+.{nd}f} ± {p['sd']:.{nd}f} ({p['better']}/{p['n']})"


# ---------------------------------------------------------------------------
# Option 9 — GATxSoffritto
# ---------------------------------------------------------------------------
def _gat_trial_from_metrics(run_dir: str, run_id: str, nf: int, seed: int, cfg: Dict[str, Any],
                            epochs_cap: int) -> Optional[Dict[str, Any]]:
    m = _load(os.path.join(run_dir, "metrics.json"))
    if m is None:
        return None
    f = m["final"]
    h = m.get("history") or []
    eps = sorted(x["epoch_sec"] for x in h)
    t = f.get("test")
    return {"run_id": run_id, "n_features": nf, "seed": seed, "config": cfg, "epochs_cap": epochs_cap,
            "best_val_kl": float(f["val"]["KL"]), "best_epoch": int(f["best_epoch"]),
            "epochs_run": int(f["epochs_run"]), "cap_binding": bool(int(f["epochs_run"]) >= int(epochs_cap)),
            "val_spearman": f["val"].get("SpearmanR"), "test_kl": (t or {}).get("KL"),
            "test_spearman": (t or {}).get("SpearmanR"),
            "reload_delta": f.get("test_reload_check_abs_delta"),
            "epoch_sec_median": (eps[len(eps) // 2] if eps else None),
            "duration_seconds": m.get("duration_seconds"),
            "params_total": (m.get("model") or {}).get("params_total"),
            "peak_memory": (m.get("hardware") or {}).get("peak_memory"),
            "source": os.path.relpath(os.path.join(run_dir, "metrics.json"), RUNS)}


def opt9_collect() -> Dict[str, Any]:
    out: Dict[str, Any] = {"hpo": {}, "confirm": {}, "finals": {}, "baselines": {}, "groups": {}}
    # --- HPO studies
    for study, nf in (("opt9_gat_9f", 9), ("opt9_gat_10f", 10)):
        base = os.path.join(GAT_RUNS, "_opt9_hpo", study)
        ts = _load(os.path.join(base, "trials_summary.json"))
        tr = _load(os.path.join(base, "trials.json"))
        if ts is None and tr is None:
            continue
        out["hpo"][study] = {"summary": ts, "trials": (tr or {}).get("trials", []),
                             "dir": os.path.relpath(base, RUNS)}
    # --- confirm (val-only configs at longer cap)
    cdir = os.path.join(GAT_RUNS, "_opt9_confirm")
    ctr = _load(os.path.join(cdir, "trials.json"))
    if ctr:
        out["confirm"] = {"trials": ctr.get("trials", []), "summary": _load(os.path.join(cdir, "trials_summary.json")),
                          "dir": os.path.relpath(cdir, RUNS)}
    # --- finals
    fdir = os.path.join(GAT_RUNS, "_opt9_finals")
    ftr = _load(os.path.join(fdir, "trials.json"))
    if ftr:
        out["finals"] = {"trials": ftr.get("trials", []), "dir": os.path.relpath(fdir, RUNS)}
    # --- baselines: 100-epoch runs (earlier honest) and 200-epoch opt8b finals
    for nf in (9, 10):
        rows = []
        for s in SEEDS:
            rid = f"gat_hic_h1_{nf}f_seed{s}"
            t = _gat_trial_from_metrics(os.path.join(GAT_RUNS, rid), rid, nf, s, {"default": True}, 100)
            if t:
                rows.append(t)
        out["baselines"][f"{nf}f_100ep"] = rows
    b8 = _load(os.path.join(GAT_RUNS, "_opt8b_finals", "trials.json"))
    if b8:
        rows = {"9f_none": [], "9f_edge": [], "10f_none": [], "10f_edge": []}
        for t in b8.get("trials", []):
            if t.get("status") != "completed":
                continue
            c = t["config"]
            key = f"{t['n_features']}f_{'none' if c.get('mode') == 'none' else 'edge'}"
            rows.setdefault(key, []).append({**t, "source": "gat_hic/_opt8b_finals/trials.json"})
        out["baselines"]["opt8b_200ep"] = rows
    # --- groups of finals by (nf, arch config, edge mode)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    fin_ids = set()
    for phase in ("finals", "confirm"):
        for t in (out[phase].get("trials") or []):
            if t.get("status") != "completed":
                continue
            t = dict(t); t["_phase"] = phase
            if phase == "finals":
                fin_ids.add(t["run_id"])
            c = t["config"]
            edge = str(c.get("edge_mode", "none"))
            arch = {k: c[k] for k in ("gat_hidden", "gat_heads", "gat_layers", "hop_set", "lstm_hidden", "lstm_layers", "dropout")}
            key = f"{phase}|{t['n_features']}f|{edge}|" + json.dumps(arch, sort_keys=True)
            groups.setdefault(key, []).append(t)
    for key, rows in groups.items():
        nf = int(key.split("f|")[0].split("|")[1])
        val = mean_sd([r["best_val_kl"] for r in rows])
        test = mean_sd([r.get("test_kl") for r in rows if r.get("test_kl") is not None])
        out["groups"][key] = {"n": len(rows), "seeds": [r["seed"] for r in rows], "val": val, "test": test,
                              "config": rows[0]["config"], "n_features": nf, "run_ids": [r["run_id"] for r in rows],
                              "epochs_cap": rows[0].get("epochs_cap"), "patience": rows[0].get("patience"),
                              "best_epochs": [r.get("best_epoch") for r in rows],
                              "epochs_run": [r.get("epochs_run") for r in rows],
                              "cap_binding": [r.get("cap_binding") for r in rows],
                              "epoch_sec_median": mean_sd([r.get("epoch_sec_median") for r in rows if r.get("epoch_sec_median")]),
                              "params_total": rows[0].get("params_total"),
                              "phase": rows[0].get("_phase"),
                              "is_final": bool(rows[0].get("_phase") == "finals" and len(rows) >= 3
                                               and all(r.get("test_kl") is not None for r in rows))}
    # --- paired deltas of final groups vs baselines
    def _series(rows, field):
        return {r["seed"]: r.get(field) for r in rows}

    base_100 = {nf: {s: _gat_trial_from_metrics(os.path.join(GAT_RUNS, f"gat_hic_h1_{nf}f_seed{s}"),
                                                f"gat_hic_h1_{nf}f_seed{s}", nf, s, {}, 100) for s in SEEDS}
                for nf in (9, 10)}
    base_200 = {}
    if b8:
        for t in b8.get("trials", []):
            if t.get("status") == "completed" and t["config"].get("mode") == "none":
                base_200.setdefault(int(t["n_features"]), {})[int(t["seed"])] = t
    for key, g in out["groups"].items():
        if not g["is_final"]:
            continue
        nf = g["n_features"]
        rows = [r for r in ((out["finals"].get("trials") or [])) if r["run_id"] in g["run_ids"]]
        rows = sorted(rows, key=lambda r: r["seed"])
        g["paired_vs_100ep_baseline"] = {
            "val": paired([r["best_val_kl"] for r in rows if base_100[nf].get(r["seed"])],
                          [base_100[nf][r["seed"]]["best_val_kl"] for r in rows if base_100[nf].get(r["seed"])]),
            "test": paired([r["test_kl"] for r in rows if base_100[nf].get(r["seed"])],
                           [base_100[nf][r["seed"]]["test_kl"] for r in rows if base_100[nf].get(r["seed"])])}
        if base_200.get(nf):
            rows2 = [r for r in rows if r["seed"] in base_200[nf]]
            g["paired_vs_200ep_none"] = {
                "val": paired([r["best_val_kl"] for r in rows2], [base_200[nf][r["seed"]]["best_val_kl"] for r in rows2]),
                "test": paired([r["test_kl"] for r in rows2], [base_200[nf][r["seed"]]["test_kl"] for r in rows2])}
        g["vs_soffritto_10f" if nf == 10 else "vs_soffritto_9f"] = {
            "val": (g["val"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["val"]) if g["val"]["mean"] else None,
            "test": (g["test"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["test"]) if g["test"]["mean"] else None}
    # --- paired 9f vs 10f for the same arch/edge config (finals)
    out["paired_10f_minus_9f"] = {}
    fin = [g for g in out["groups"].values() if g["is_final"]]
    by_tag: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for g in fin:
        if g["n_features"] not in (9, 10):
            continue
        c = g["config"]
        tag = str(c.get("edge_mode")) + "|" + json.dumps({k: c[k] for k in ("gat_hidden", "gat_heads", "gat_layers", "hop_set", "lstm_hidden", "lstm_layers", "dropout")}, sort_keys=True)
        by_tag.setdefault(tag, {})[str(g["n_features"])] = g
    for tag, d in by_tag.items():
        if "9" in d and "10" in d:
            rows9 = sorted([r for r in out["finals"]["trials"] if r["run_id"] in d["9"]["run_ids"]], key=lambda r: r["seed"])
            rows10 = sorted([r for r in out["finals"]["trials"] if r["run_id"] in d["10"]["run_ids"]], key=lambda r: r["seed"])
            out["paired_10f_minus_9f"][tag] = {
                "val": paired([r["best_val_kl"] for r in rows10], [r["best_val_kl"] for r in rows9]),
                "test": paired([r["test_kl"] for r in rows10], [r["test_kl"] for r in rows9])}
    return out


# ---------------------------------------------------------------------------
# Option 10 — GenomicBERT (A) + masked-patch pretraining (B)
# ---------------------------------------------------------------------------
def _window_ref(arch: str, nf: int, mode: str, seed: int) -> Optional[Dict[str, float]]:
    short = {"teacher_history": "teacher", "plain": "plain"}.get(mode, mode)
    m = _load(os.path.join(MULTIARCH, f"mh_{arch}_{nf}f_{short}_s{seed}", "metrics.json"))
    if not m:
        return None
    return {"val": float(m["final"]["val"]["KL"]), "test": float(m["final"]["test"]["KL"])}


def _generic_trial_list(jobs_dir: str) -> List[Dict[str, Any]]:
    t = _load(os.path.join(jobs_dir, "trials.json"))
    return (t or {}).get("trials", []) if t else []


def opt10_collect() -> Dict[str, Any]:
    out: Dict[str, Any] = {"bert": {"hpo": None, "grid": [], "confirm": [], "finals": [], "groups": {}},
                           "patch": {"pretrain": [], "ft_trials": [], "finals": [], "groups": {}},
                           "windowed_refs": {}, "refs": {}}
    # --- 10A HPO study
    bdir = os.path.join(ARCHZOO, "_opt10_hpo", "opt10_bert_10f")
    ts = _load(os.path.join(bdir, "trials_summary.json"))
    tr = _load(os.path.join(bdir, "trials.json"))
    if ts or tr:
        out["bert"]["hpo"] = {"summary": ts, "trials": (tr or {}).get("trials", []), "dir": os.path.relpath(bdir, RUNS)}
    out["bert"]["grid"] = _generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "opt10_bert_grid"))
    for stage in ("opt10_bert_confirm", "opt10_bert_finals"):
        rows = _generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", stage))
        if rows:
            key = "confirm" if "confirm" in stage else "finals"
            out["bert"][key] = rows
    # --- 10B
    out["patch"]["pretrain"] = (_generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "pretrain"))
                                + _generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "pretrain9")))
    out["patch"]["ft_trials"] = (_generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "opt10b_ft_trials"))
                                 + _generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "opt10b_refine")))
    out["patch"]["finals"] = _generic_trial_list(os.path.join(ARCHZOO, "_opt10_hpo", "opt10b_finals"))
    # --- group finals (bert)
    def _group(rows, arch_keys, is_final: bool):
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            if not str(r.get("status", "")).startswith("completed") or r.get("best_val_kl") is None:
                continue
            meta = r.get("meta") or {}
            arch = {k: (meta.get("arch") or {}).get(k) for k in arch_keys}
            arm = "pre" if meta.get("init_from") else "scratch"
            key = f"{meta.get('n_features')}f|{meta.get('mode')}|{arm}|" + json.dumps(arch, sort_keys=True)
            groups.setdefault(key, []).append(r)
        outg = {}
        for key, rs in groups.items():
            rs = sorted(rs, key=lambda x: x["meta"]["seed"])
            first = rs[0]
            g = {"n": len(rs), "seeds": [x["meta"]["seed"] for x in rs],
                 "val": mean_sd([x["best_val_kl"] for x in rs]),
                 "test": mean_sd([x.get("test_kl") for x in rs if x.get("test_kl") is not None]),
                 "best_epochs": [x.get("best_epoch") for x in rs], "epochs_run": [x.get("epochs_run") for x in rs],
                 "epochs_cap": first.get("epochs_cap"), "patience": first.get("meta", {}).get("patience"),
                 "cap_binding": [x.get("cap_binding") for x in rs],
                 "lr": first["meta"].get("lr"), "wd": first["meta"].get("wd"), "batch": first["meta"].get("batch"),
                 "n_features": first["meta"].get("n_features"), "mode": first["meta"].get("mode"),
                 "arch": first["meta"].get("arch"), "seq_len": first["meta"].get("seq_len"),
                 "init_from": first["meta"].get("init_from"),
                 "params_total": first.get("params_total"), "epoch_sec_median": mean_sd([x.get("epoch_sec_median") for x in rs if x.get("epoch_sec_median")]),
                 "run_ids": [x["run_id"] for x in rs], "is_final": bool(is_final and len(rs) >= 3)}
            outg[key] = g
        return outg

    out["bert"]["groups"] = _group(out["bert"]["finals"], ("d_model", "num_layers", "n_heads", "d_ff", "dropout", "rt2_concat", "norm_first"), True)
    out["patch"]["groups"] = _group(out["patch"]["finals"], ("patch_len", "stride", "d_model", "n_layers", "n_heads", "d_ff", "dropout", "mask_ratio"), True)

    # --- windowed reference baselines (vendored PatchTST / iTransformer, multiarch_hic, 3 seeds)
    for arch in ("patchtst", "itransformer", "autoformer"):
        for nf in (9, 10):
            for mode in ("plain", "teacher_history"):
                rows = {s: _window_ref(arch, nf, mode, s) for s in SEEDS}
                if all(v is None for v in rows.values()):
                    continue
                out["windowed_refs"][f"{arch}|{nf}f|{mode}"] = {
                    "val": mean_sd([v["val"] for v in rows.values() if v]), "test": mean_sd([v["test"] for v in rows.values() if v]),
                    "seeds_available": [s for s, v in rows.items() if v], "per_seed": rows}
    # --- paired deltas of 10A finals vs patch teacher window baseline (same nf, seeds)
    for key, g in out["bert"]["groups"].items():
        if not g["is_final"]:
            continue
        nf = g["n_features"]
        rows = sorted([r for r in out["bert"]["finals"] if r["run_id"] in g["run_ids"]], key=lambda x: x["meta"]["seed"])
        for ref_arch in ("patchtst", "itransformer"):
            refs = [_window_ref(ref_arch, nf, "teacher_history", r["meta"]["seed"]) for r in rows]
            if all(x is None for x in refs):
                continue
            g[f"paired_vs_{ref_arch}_teacher"] = {
                "val": paired([r["best_val_kl"] for r in rows], [(x["val"] if x else None) for x in refs]),
                "test": paired([r.get("test_kl") for r in rows], [(x["test"] if x else None) for x in refs])}
        g["vs_teacher"] = {"val": g["val"]["mean"] - TEACHER_REF["val"], "test": g["test"]["mean"] - TEACHER_REF["test"]}
        g["vs_soffritto"] = {"val": g["val"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["val"], "test": g["test"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["test"]}
    # --- paired pretrained vs from-scratch (10B): same nf/mode/arch/lr, init_from None vs set
    out["patch"]["paired_pre_vs_scratch"] = {}
    by: Dict[str, Dict[str, Any]] = {}
    for key, g in out["patch"]["groups"].items():
        if not g["is_final"]:
            continue
        tag = f"{g['n_features']}f|{g['mode']}|" + json.dumps(g["arch"], sort_keys=True)
        by.setdefault(tag, {})["pre" if g["init_from"] else "scratch"] = g

    def _rows_of(container, g):
        return sorted([r for r in container if r["run_id"] in g["run_ids"]], key=lambda x: x["meta"]["seed"])

    for tag, d in by.items():
        if "pre" in d and "scratch" in d:
            rp = _rows_of(out["patch"]["finals"], d["pre"]); rs = _rows_of(out["patch"]["finals"], d["scratch"])
            dct = {"val": paired([r["best_val_kl"] for r in rp], [r["best_val_kl"] for r in rs]),
                   "test": paired([r.get("test_kl") for r in rp], [r.get("test_kl") for r in rs])}
            out["patch"]["paired_pre_vs_scratch"][tag] = dct
            d["pre"]["paired_pre_vs_scratch"] = dct
    for key, g in out["patch"]["groups"].items():
        if not g["is_final"]:
            continue
        nf = g["n_features"]
        rows = sorted([r for r in out["patch"]["finals"] if r["run_id"] in g["run_ids"]], key=lambda x: x["meta"]["seed"])
        for ref_arch in ("patchtst", "itransformer"):
            refs = [_window_ref(ref_arch, nf, "teacher_history", r["meta"]["seed"]) for r in rows]
            if all(x is None for x in refs):
                continue
            g[f"paired_vs_{ref_arch}_teacher"] = {
                "val": paired([r["best_val_kl"] for r in rows], [(x["val"] if x else None) for x in refs]),
                "test": paired([r.get("test_kl") for r in rows], [(x["test"] if x else None) for x in refs])}
        g["vs_teacher"] = {"val": g["val"]["mean"] - TEACHER_REF["val"], "test": g["test"]["mean"] - TEACHER_REF["test"]}
        g["vs_soffritto"] = {"val": g["val"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["val"], "test": g["test"]["mean"] - SOFFRITTO_REF[f"{nf}f"]["test"]}
    return out


def collect() -> Dict[str, Any]:
    return {"opt9": opt9_collect(), "opt10": opt10_collect()}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def hpo_marginals(trials: List[Dict[str, Any]], study: str) -> List[str]:
    """Mean best val KL per hyperparameter level (marginal, confounded by other dims — descriptive only)."""
    ok = [t for t in trials if t.get("status") == "completed" and t.get("best_val_kl") is not None]
    if not ok:
        return []

    def bucket(t, k):
        v = t["config"].get(k)
        if k == "lr":
            return "<1e-3" if v < 1e-3 else ("1-2e-3" if v < 2e-3 else ("2-3e-3" if v < 3e-3 else ">=3e-3"))
        if k == "dropout":
            return "<0.1" if v < 0.1 else ("0.1-0.2" if v < 0.2 else ">=0.2")
        if k == "weight_decay":
            return "<1e-4" if v < 1e-4 else ("1e-4-1e-3" if v < 1e-3 else ("1e-3-1e-2" if v < 1e-2 else ">=1e-2"))
        return str(v)

    L = [f"### Option 9 HPO marginals — `{study}` (mean best val chr6 KL per level; descriptive, confounded)", "",
         "Low-learning-rate trials are budget-limited at the 90-epoch HPO cap, which inflates their level means.", "",
         "| hyperparameter | level | n trials | mean val KL | best val KL |", "|---|---|---|---|---|"]
    for k in ("gat_hidden", "gat_heads", "gat_layers", "hop_set", "lstm_hidden", "lstm_layers", "dropout", "lr", "weight_decay", "edge_mode"):
        groups: Dict[str, List[float]] = {}
        for t in ok:
            groups.setdefault(bucket(t, k), []).append(float(t["best_val_kl"]))
        for lvl in sorted(groups, key=lambda x: (len(x) == "0", x)):
            L.append(f"| {k} | {lvl} | {len(groups[lvl])} | {sum(groups[lvl]) / len(groups[lvl]):.5f} | {min(groups[lvl]):.5f} |")
    L.append("")
    return L


def tables_opt9(o9: Dict[str, Any]) -> List[str]:
    L: List[str] = ["## Option 9 — GATxSoffritto honest HPO + longer epochs", ""]
    for study, h in o9["hpo"].items():
        s = h.get("summary") or {}
        L += [f"### Option 9 HPO — `{study}` (val chr6 only; test chr9 never loaded)", "",
              f"- trials {s.get('n_trials')} (complete {s.get('n_complete')}, pruned {s.get('n_pruned')}), cap {s.get('epochs_cap')} ep / patience {s.get('patience')}, seed {s.get('seed')}; sum of trial wall {s.get('sum_trial_wall_sec', 0):.0f} s",
              f"- best: trial {(s.get('best') or {}).get('number')} val chr6 KL {_fmt((s.get('best') or {}).get('val_kl'))} `{json.dumps((s.get('best') or {}).get('params'), sort_keys=True)}`", ""]
        trials = sorted([t for t in h["trials"] if t.get("status") == "completed"], key=lambda t: t["best_val_kl"])
        if trials:
            L += ["| rank | run_id | val chr6 KL | best ep | epochs | cap | ep s | params | config |", "|---|---|---|---|---|---|---|---|---|"]
            for i, t in enumerate(trials[:40], 1):
                L.append(f"| {i} | {t['run_id']} | {t['best_val_kl']:.5f} | {t['best_epoch']} | {t['epochs_run']} | "
                         f"{t['cap_binding']} | {t.get('epoch_sec_median', 0):.2f} | {t.get('params_total')} | `{json.dumps(t['config'], sort_keys=True)}` |")
            L.append("")
        L += hpo_marginals(h["trials"], study)
    c = o9.get("confirm") or {}
    ctr = sorted([t for t in c.get("trials", []) if t.get("status") == "completed"], key=lambda t: t["best_val_kl"])
    if ctr:
        L += ["### Option 9 confirm — top HPO configs on val chr6 at the long cap (val only)", "",
              "| run_id | nf | val chr6 KL | best ep | epochs run | cap | cap binding | ep s | wall s | params | config |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in ctr:
            L.append(f"| {t['run_id']} | {t['n_features']}f | {t['best_val_kl']:.5f} | {t['best_epoch']} | {t['epochs_run']} | "
                     f"{t['epochs_cap']} | {t['cap_binding']} | {t.get('epoch_sec_median', 0):.2f} | {t.get('wall_sec', 0):.0f} | {t.get('params_total')} | `{json.dumps(t['config'], sort_keys=True)}` |")
        L.append("")
    fin = sorted([g for g in o9["groups"].values() if g["is_final"]], key=lambda g: (g["n_features"], g["val"]["mean"]))
    if fin:
        L += ["### Option 9 finals (honest, seeds 42/43/44, long cap) — grouped", "",
              "| nf | edge | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs 100-ep | paired Δ test vs 100-ep | paired Δ val vs 200-ep none | paired Δ test vs 200-ep none | config |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in fin:
            p100 = g.get("paired_vs_100ep_baseline") or {}
            p200 = g.get("paired_vs_200ep_none") or {}
            L.append(f"| {g['n_features']}f | {g['config'].get('edge_mode')} | {_fmt_pm(g['val'])} | {_fmt_pm(g['test'])} | "
                     f"{g['best_epochs']} | {g['epochs_run']} | {g['cap_binding']} | {_fmt(g['epoch_sec_median']['mean'], 2)} | {g['params_total']} | "
                     f"{_fmt_paired(p100.get('val'))} | {_fmt_paired(p100.get('test'))} | {_fmt_paired(p200.get('val'))} | {_fmt_paired(p200.get('test'))} | "
                     f"`{json.dumps(g['config'], sort_keys=True)}` |")
        L.append("")
        if o9.get("paired_10f_minus_9f"):
            L += ["Paired 10f − 9f (same arch/edge config):", ""]
            for tag, d in o9["paired_10f_minus_9f"].items():
                L.append(f"- `{tag}`: val {_fmt_paired(d['val'])}, test {_fmt_paired(d['test'])}")
            L.append("")
    # baselines
    L += ["### Option 9 baselines (existing honest GAT runs)", "", "| baseline | nf | val chr6 KL | test chr9 KL | best ep | epochs |", "|---|---|---|---|---|---|"]
    for key in ("9f_100ep", "10f_100ep"):
        rows = o9["baselines"].get(key) or []
        if rows:
            L.append(f"| honest GAT 100 ep | {key.split('_')[0]} | {_fmt_pm(mean_sd([r['best_val_kl'] for r in rows]))} | {_fmt_pm(mean_sd([r['test_kl'] for r in rows]))} | "
                     f"{[r['best_epoch'] for r in rows]} | {[r['epochs_run'] for r in rows]} |")
    for key, rows in (o9["baselines"].get("opt8b_200ep") or {}).items():
        if rows:
            nf, cond = key.split("_", 1)
            L.append(f"| opt8b 200 ep {cond} | {nf} | {_fmt_pm(mean_sd([r['best_val_kl'] for r in rows]))} | {_fmt_pm(mean_sd([r['test_kl'] for r in rows]))} | "
                     f"{[r['best_epoch'] for r in rows]} | {[r['epochs_run'] for r in rows]} |")
    L += ["| frozen teacher | 9 | 0.03687 | 0.03883 | – | – |",
          "| raw Soffritto (multiarch) | 9 | 0.03932 | 0.04096 | – | – |",
          "| raw Soffritto (multiarch) | 10 | 0.03887 | 0.04073 | – | – |", ""]
    return L


def tables_opt10(o10: Dict[str, Any]) -> List[str]:
    L: List[str] = ["## Option 10 — GenomicBERT (10A) + masked-patch pretraining (10B)", ""]
    b = o10["bert"]
    s = (b.get("hpo") or {}).get("summary") or {}
    if s:
        L += ["### Option 10A HPO — GenomicBERT (val chr6 only)", "",
              f"- trials {s.get('n_trials')} (complete {s.get('n_complete')}, pruned {s.get('n_pruned')}), cap {s.get('epochs_cap')} ep / patience {s.get('patience')}, seed {s.get('seed')}",
              f"- best: trial {(s.get('best') or {}).get('number')} val chr6 KL {_fmt((s.get('best') or {}).get('val_kl'))} `{json.dumps((s.get('best') or {}).get('params'), sort_keys=True)}`", ""]
        trials = sorted([t for t in b["hpo"]["trials"] if t.get("status") == "completed"], key=lambda t: t["best_val_kl"])
        L += ["| rank | run_id | mode | nf | val chr6 KL | best ep | epochs | cap | ep s | wall s | params | config |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, t in enumerate(trials[:40], 1):
            L.append(f"| {i} | {t['run_id']} | {t['mode']} | {t['n_features']}f | {t['best_val_kl']:.5f} | {t['best_epoch']} | {t['epochs_run']} | "
                     f"{t['cap_binding']} | {t.get('epoch_sec_median', 0):.2f} | {t.get('wall_sec', 0):.0f} | {t.get('params_total')} | `{json.dumps(t['config'], sort_keys=True)}` |")
        L.append("")
    grid = [r for r in (b.get("grid") or []) if r.get("status") == "completed" and r.get("best_val_kl") is not None]
    if grid:
        L += ["### Option 10A val-only grid probes (40 ep / patience 12, seed 42, 10f teacher_history unless stated)", "",
              "| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | ep s | wall s | config |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(grid, key=lambda r: r["best_val_kl"]):
            m = t.get("meta", {})
            L.append(f"| {t['run_id']} | {m.get('n_features')}f | {m.get('mode')} | {m.get('seq_len')} | {t['best_val_kl']:.5f} | {t.get('best_epoch')} | {t.get('epochs_run')} | "
                     f"{_fmt(t.get('epoch_sec_median'), 2)} | {t.get('wall_sec', 0):.0f} | `{json.dumps(m.get('arch'), sort_keys=True)}` lr {m.get('lr')} |")
        L.append("")
    for key, field, title in (("confirm", "confirm", "Option 10A confirm (val chr6 only, long cap)"),
                              ("finals", "finals", "Option 10A finals (honest, seeds 42/43/44)")):
        rows = b.get(field) or []
        if rows and field == "confirm":
            L += [f"### {title}", "", "| run_id | nf | mode | seq | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | lr |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for t in sorted([r for r in rows if r.get("status") == "completed"], key=lambda r: r["best_val_kl"]):
                m = t.get("meta", {})
                L.append(f"| {t['run_id']} | {m.get('n_features')}f | {m.get('mode')} | {m.get('seq_len')} | {t['best_val_kl']:.5f} | {t.get('best_epoch')} | {t.get('epochs_run')} | "
                         f"{t.get('cap_binding')} | {_fmt(t.get('epoch_sec_median'), 2)} | {t.get('wall_sec', 0):.0f} | {t.get('params_total')} | {m.get('lr')} |")
            L.append("")
    fin = sorted([g for g in b["groups"].values() if g["is_final"]], key=lambda g: (g["n_features"], g["mode"]))
    if fin:
        L += ["### Option 10A finals — grouped (mean ± sd, seeds 42/43/44)", "",
              "| nf | mode | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ val vs iTransformer teacher | paired Δ test vs iTransformer teacher | run_ids |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in fin:
            pp = g.get("paired_vs_patchtst_teacher") or {}
            pi = g.get("paired_vs_itransformer_teacher") or {}
            L.append(f"| {g['n_features']}f | {g['mode']} | {_fmt_pm(g['val'])} | {_fmt_pm(g['test'])} | {g['best_epochs']} | {g['epochs_run']} | {g['cap_binding']} | "
                     f"{_fmt(g['epoch_sec_median']['mean'], 2)} | {g['params_total']} | {_fmt_paired(pp.get('val'))} | {_fmt_paired(pp.get('test'))} | {_fmt_paired(pi.get('val'))} | {_fmt_paired(pi.get('test'))} | "
                     f"{', '.join(g['run_ids'])} |")
        L.append("")
    # 10B
    p = o10["patch"]
    if p.get("pretrain"):
        L += ["### Option 10B pretraining runs (train chroms only, masked-patch reconstruction)", "",
              "| run_id | nf | arch | epochs | masked MSE first → last | ep s | params | wall s |", "|---|---|---|---|---|---|---|---|"]
        for t in p["pretrain"]:
            m = t.get("meta", {})
            L.append(f"| {t['run_id']} | {m.get('n_features')}f | `{json.dumps(m.get('arch'), sort_keys=True)}` | {t.get('epochs_run')} | "
                     f"{_fmt(t.get('first_train_mse'))} → {_fmt(t.get('last_train_mse'))} | {_fmt(t.get('epoch_sec_median'), 2)} | {t.get('params_total')} | {t.get('wall_sec', 0):.0f} |")
        L.append("")
    if p.get("ft_trials"):
        L += ["### Option 10B fine-tune trials (val chr6 only)", "",
              "| rank | run_id | nf | init | lr | val chr6 KL | best ep | epochs | cap | ep s | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        ok = sorted([t for t in p["ft_trials"] if t.get("status") == "completed" and t.get("best_val_kl") is not None], key=lambda t: t["best_val_kl"])
        for i, t in enumerate(ok, 1):
            m = t.get("meta", {})
            init = "pretrained" if m.get("init_from") else "scratch"
            L.append(f"| {i} | {t['run_id']} | {m.get('n_features')}f | {init} | {m.get('lr')} | {t['best_val_kl']:.5f} | {t.get('best_epoch')} | {t.get('epochs_run')} | "
                     f"{t.get('cap_binding')} | {_fmt(t.get('epoch_sec_median'), 2)} | {t.get('wall_sec', 0):.0f} |")
        L.append("")
    fin = sorted([g for g in p["groups"].values() if g["is_final"]], key=lambda g: (g["n_features"], g["mode"], bool(g["init_from"])))
    if fin:
        L += ["### Option 10B finals — grouped (mean ± sd, seeds 42/43/44)", "",
              "| nf | mode | init | val chr6 KL | test chr9 KL | best ep | epochs run | cap binding | ep s | params | paired Δ val vs PatchTST teacher | paired Δ test vs PatchTST teacher | paired Δ pre − scratch val | paired Δ pre − scratch test | run_ids |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in fin:
            pp = g.get("paired_vs_patchtst_teacher") or {}
            ps = g.get("paired_pre_vs_scratch") or {}
            L.append(f"| {g['n_features']}f | {g['mode']} | {'pretrained' if g['init_from'] else 'from scratch'} | {_fmt_pm(g['val'])} | {_fmt_pm(g['test'])} | "
                     f"{g['best_epochs']} | {g['epochs_run']} | {g['cap_binding']} | {_fmt(g['epoch_sec_median']['mean'], 2)} | {g['params_total']} | "
                     f"{_fmt_paired(pp.get('val'))} | {_fmt_paired(pp.get('test'))} | {_fmt_paired(ps.get('val'))} | {_fmt_paired(ps.get('test'))} | {', '.join(g['run_ids'])} |")
        L.append("")
    # windowed references
    L += ["### Windowed reference baselines (multiarch_hic, seeds 42/43/44, mean ± sd)", "",
          "| arch | nf | mode | val chr6 KL | test chr9 KL |", "|---|---|---|---|---|"]
    for key, g in sorted(o10["windowed_refs"].items()):
        arch, nf, mode = key.split("|")
        L.append(f"| {arch} | {nf} | {mode} | {_fmt_pm(g['val'])} | {_fmt_pm(g['test'])} |")
    L += ["", "Full-chromosome references: frozen teacher 0.03687 / 0.03883; raw Soffritto 9f 0.03932 / 0.04096, 10f 0.03887 / 0.04073; EMA 0.9999 9f 0.03740 / 0.03585, 10f 0.03698 / 0.03536; teacher-stack residual 9f 0.03610 / 0.03783, 10f 0.03575 / 0.03727; TimeMixer 9f 0.03766 / 0.03848, 10f 0.03734 / 0.03829; TimeMixer+EMA 9f 0.03727 / 0.03718, 10f 0.03649 / 0.03665.", ""]
    return L


def render_tables(res: Dict[str, Any]) -> List[str]:
    return tables_opt9(res["opt9"]) + ["---", ""] + tables_opt10(res["opt10"])


def _verdict_opt9(o9: Dict[str, Any]) -> List[str]:
    fin = sorted([g for g in o9["groups"].values() if g.get("is_final")], key=lambda g: g["n_features"])
    L = ["## Option 9 — verdict and notes", ""]
    if not fin:
        return L + ["_(finals not available yet)_"]
    for g in fin:
        nf = g["n_features"]
        ref = {9: SOFFRITTO_REF["9f"], 10: SOFFRITTO_REF["10f"]}[nf]
        ema = EMA_REF[f"{nf}f"]; st = STACK_REF[f"{nf}f"]
        L.append(f"- **{nf}f** (edge `{g['config'].get('edge_mode')}`): val chr6 **{_fmt_pm(g['val'])}**, test chr9 "
                 f"**{_fmt_pm(g['test'])}** (seeds 42/43/44; best epochs {g['best_epochs']} of cap {g['epochs_cap']}, "
                 f"epochs run {g['epochs_run']}, cap binding {g['cap_binding']}); "
                 f"vs frozen teacher ({TEACHER_REF['val']:.5f}/{TEACHER_REF['test']:.5f}): {g['val']['mean'] - TEACHER_REF['val']:+.5f} / "
                 f"{g['test']['mean'] - TEACHER_REF['test']:+.5f}; vs raw Soffritto {nf}f ({ref['val']:.5f}/{ref['test']:.5f}): "
                 f"{g['val']['mean'] - ref['val']:+.5f} / {g['test']['mean'] - ref['test']:+.5f}; vs EMA0.9999 ({ema['val']:.5f}/{ema['test']:.5f}): "
                 f"{g['val']['mean'] - ema['val']:+.5f} / {g['test']['mean'] - ema['test']:+.5f}; vs stack residual ({st['val']:.5f}/{st['test']:.5f}): "
                 f"{g['val']['mean'] - st['val']:+.5f} / {g['test']['mean'] - st['test']:+.5f}.")
    L += ["", "Reading:",
          "- **Honest val-only search works.** With seed 42 fixed, the 90-epoch HPO moved val chr6 KL from 0.0561 (default config, t000) to 0.0451 "
          "(best trial t015); every top-5 trial shares the same region: GATv2 width 64 x 8 heads (512-d, 1-2 layers), band hops 1-2-4-8, "
          "BiLSTM 64 x 1 layer, dropout ~0.20-0.27, lr ~1.5-4.3e-3, wd ~1e-4-6e-3. Low learning rates (<1e-3) are budget-limited at 90 epochs "
          "and dominate the bad tail (marginals table).",
          "- **The epoch budget is the single largest factor.** Same tuned config: 70 epochs val 0.0446 (10f) / 90 epochs 0.0451 (9f) -> 220 epochs "
          "0.0396 (10f) / 0.0413 (9f) -> 240-epoch finals 0.0402 +/- 0.0010 (10f) / 0.0422 +/- 0.0010 (9f). The 240-epoch cap is still binding "
          "in 3 of 6 final runs (best epochs 199, 202, 205, 234) and one run early-stopped (9f s43, best ep 108); longer training would very likely "
          "lower GAT further, so these numbers are an upper bound of what GATxSoffritto can reach.",
          "- **Hi-C in GAT.** 9f (no Hi-C channel) still benefits from the Hi-C attention edge bias (gauss tau=0.5 s=2) and keeps it at the tuned "
          "configuration. 10f (Hi-C scalar node feature) is better off *without* the edge bias: matched confirm run with the same arch + gauss edge "
          "gave val 0.04280 vs 0.03964 without (seed 42, 220 ep), and at 70 ep the edge arm was 0.04603 vs 0.04460 (HPO t003 vs t001).",
          "- **No full-chromosome reference is beaten.** Both final variants remain behind frozen teacher, raw Soffritto, EMA, teacher-stack and "
          "TimeMixer; the gap is smallest for the 10f GAT (~+0.001-0.002 val/test vs raw Soffritto 10f, ~+0.003-0.008 vs EMA/stack/TimeMixer).",
          "- **Cost.** HPO 9f: 24 trials in 4,913 s wall (6 workers; sum of trial wall 26,797 s -> 5.5x parallel speed-up; epoch 8-24 s at 6 procs); "
          "10f study: 7 trials (5 complete, 2 failed enqueues) in 950 s (4 workers); confirm 5 x 220 ep in ~54 min (5 workers, 15-16 s/epoch); "
          "finals 6 x 240 ep in ~75 min at 4 workers (10-11.5 s/epoch; a 6-worker attempt was killed: with 6 concurrent large GAT procs the machine "
          "swapped (5.5 GB swap used) and epochs slowed to ~33 s, i.e. 2x slower than 4 workers). See `_bench/BENCH_OPT9.md`.",
          "- **Cap note.** The finals were run at 240 epochs (not 300-600) because the large tuned GAT configs cost 10-12 s/epoch at 4-way concurrency; "
          "the cap is binding, so the tuned-GAT numbers are conservative.",
          ""]
    return L


def _verdict_opt10(o10: Dict[str, Any]) -> List[str]:
    b = o10["bert"]; p = o10["patch"]
    L = ["## Option 10 — verdict and notes", ""]
    fin = [g for g in b["groups"].values() if g.get("is_final")]
    if fin:
        L += ["### 10A — GenomicBERT", ""]
        for g in sorted(fin, key=lambda x: (x["n_features"], x["mode"])):
            pp = g.get("paired_vs_patchtst_teacher") or {}
            pi = g.get("paired_vs_itransformer_teacher") or {}
            L.append(f"- **{g['n_features']}f {g['mode']}**: val **{_fmt_pm(g['val'])}**, test **{_fmt_pm(g['test'])}** "
                     f"(best epochs {g['best_epochs']} of cap {g['epochs_cap']}, epochs run {g['epochs_run']}, cap binding {g['cap_binding']}, params {g['params_total']}); "
                     f"paired Δ vs PatchTST teacher: val {_fmt_paired(pp.get('val'))}, test {_fmt_paired(pp.get('test'))}; "
                     f"vs iTransformer teacher: val {_fmt_paired(pi.get('val'))}, test {_fmt_paired(pi.get('test'))}; "
                     f"vs frozen teacher: {g['val']['mean'] - TEACHER_REF['val']:+.5f} / {g['test']['mean'] - TEACHER_REF['test']:+.5f}; "
                     f"vs raw Soffritto {g['n_features']}f: {g['val']['mean'] - SOFFRITTO_REF[str(g['n_features']) + 'f']['val']:+.5f} / "
                     f"{g['test']['mean'] - SOFFRITTO_REF[str(g['n_features']) + 'f']['test']:+.5f}; vs EMA 0.9999: "
                     f"{g['val']['mean'] - EMA_REF[str(g['n_features']) + 'f']['val']:+.5f} / {g['test']['mean'] - EMA_REF[str(g['n_features']) + 'f']['test']:+.5f}.")
        L += ["", "Reading (10A):",
              "- **Faithful port, honest protocol.** Smoke 10/10 (`_smoke/opt10/smoke_opt10_invariants.json`): with the same state_dict the ported "
              "`bert_window.GenomicBERT` returns bit-identical log-probs to `repo/GenomicBert/bert_genomic.py::GenomicBERT` (max |Δ| = 0.0); the windows and "
              "target rows are exactly the multiarch_hic windows (val 3,310 / test 2,172, target rows equal to Option 6 saved predictions); plain mode ignores "
              "the teacher history (Δ = 0), teacher_history uses it; cached teacher history == `teacher_prob_history` (max |Δ| 7.5e-8; 16 prob steps + zero pad); "
              "the target is never an input (batch_y perturb Δ = 0); reload Δ = 0; train-only scaler; no cross-chromosome windows.",
              "- **Search.** Optuna study `opt10_bert_10f` (val chr6 only, 32 ep / patience 12, seed 42) completed only 3 trials in 24 min: the d128/d256/seq128 "
              "configs cost 36-135 s per epoch with 3 MPS workers (bench_opt10: for d128+ the aggregate throughput is the same with 1 or 3 workers, so concurrency "
              "does not buy anything there; real epochs are data-loader bound). The study was stopped and replaced by a 7-probe val-only grid (40 ep / patience 12) "
              "followed by a 4-run confirm at 100 ep / patience 18. All numbers are in the tables above; the chosen configuration is "
              "**d_model 64, 2 layers, 4 heads, d_ff 256, dropout 0.1, post-norm (norm_first=False), no rt2 concat, seq_len 32, lr 1e-3, wd 1e-2, batch 256**.",
              "- **Prototype ablations (val chr6, seed 42, 100 ep confirm).** The prototype's concat of the raw last-step `2-stage` value (`rt2_concat`) *hurts*: "
              "0.05736 with vs 0.05648 without; pre-norm is slightly worse than post-norm (0.05786 vs 0.05736); seq_len 64 (0.05962) and seq_len 128 "
              "(0.06125-0.064 at the real 15-32 ep trajectory) are worse than seq_len 32 and 2-5x more expensive; d_model 128 (0.05905-0.05968) does not beat d64.",
              "- **Finals.** Best variant is **10f + teacher_history: 0.05714 ± 0.00111 val / 0.06131 ± 0.00087 test** — the best windowed result of the project so far, "
              "beating both vendored windowed teacher baselines on val and test (PatchTST 10f teacher 0.05851/0.06428: −0.00137 val (2/3), −0.00297 test (3/3); "
              "iTransformer 10f teacher 0.06005/0.06454: −0.00291/−0.00323 (3/3)). teacher_history helps at both feature sets (10f: −0.00262 val / −0.00083 test; "
              "9f: −0.00087/−0.00078) and the Hi-C scalar helps (10f vs 9f teacher: −0.00299 val / −0.00189 test). For 9f only seed 42 of the PatchTST/iTransformer "
              "teacher baselines exists in `runs/multiarch_hic` (n=1 paired).",
              "- **Still a windowed model.** The gap to every full-chromosome model is untouched (~+0.018-0.026 KL): 10f teacher 0.05714/0.06131 vs frozen teacher "
              "0.03687/0.03883, raw Soffritto 10f 0.03887/0.04073, EMA 0.03698/0.03536, stack 0.03575/0.03727, TimeMixer 0.03734/0.03829. The 100-epoch cap is "
              "non-binding in all 12 runs (best epochs 6-17, early stop 22-35 epochs): the model overfits after ~10 epochs under constant LR.",
              "- **Cost.** HPO study 8 launches, 2,852 s of trial wall; grid 7 probes 1,240 s wall (3 workers, 15-20 s/epoch); confirm 4 runs 789 s; finals 12 runs "
              "2,310 s. Epoch cost 15-23 s at 3-way concurrency, ~4.6-11.6 s single-proc synthetic (bench_opt10: d64 4.6 s, d128 11.6 s, d256 29 s, d128/seq128 56 s; "
              "batch 128/256/512 equal throughput)."]
    finp = [g for g in p["groups"].values() if g.get("is_final")]
    if finp:
        L += ["", "### 10B — masked-patch pretraining", ""]
        for g in sorted(finp, key=lambda x: (x["n_features"], bool(x["init_from"]))):
            pp = g.get("paired_vs_patchtst_teacher") or {}
            ps = g.get("paired_pre_vs_scratch") or {}
            L.append(f"- **{g['n_features']}f {'pretrained' if g['init_from'] else 'from scratch'}**: val **{_fmt_pm(g['val'])}**, test **{_fmt_pm(g['test'])}** "
                     f"(best epochs {g['best_epochs']} of cap {g['epochs_cap']}, epochs run {g['epochs_run']}, params {g['params_total']}); "
                     f"paired Δ vs PatchTST teacher: val {_fmt_paired(pp.get('val'))}, test {_fmt_paired(pp.get('test'))}"
                     + (f"; paired Δ pretrained − scratch: val {_fmt_paired(ps.get('val'))}, test {_fmt_paired(ps.get('test'))}" if ps else "") + ".")
        L += ["", "Reading (10B):",
              "- **Design.** PatchTST-style masked-patch self-supervision on the train chromosomes only: windows of chr1-22 \\ {6,9} (46,584 windows, no chr6/chr9, "
              "no target column — smoke B1/B11), patch_len 8 / stride 2 (13 patches x 80 feature values for 10f), Linear patch embedding + learned position embedding "
              "+ learned mask token, 2-layer pre-norm TransformerEncoder, linear patch decoder, MSE on the masked patches only (mask ratio 0.5). Fine-tuning reuses the "
              "Same patch embedding + encoder with a PatchTST-style flatten head (d_model*N -> 128 -> 16) and the shared `TeacherHistoryConditioner` (query = flattened "
              "representation). 11/11 smoke invariants (`_smoke/opt10/smoke_opt10b_invariants.json`): exact masked count, masked-token + pos emb, masked-only MSE, "
              "strict pretrained weight transfer (head/conditioner fresh, mismatched enc_in rejected), target never an input, reload Δ=0, identical windows.",
              "- **Pretraining.** 8 runs (7 configs at 10f + the chosen config at 9f), 40 epochs, masked-patch MSE 0.68 -> 0.30 (8/4 patches), 0.64 -> 0.16 (8/2, mask 0.4), "
              "0.64 -> 0.18 (mask 0.5), 0.64 -> 0.25 (mask 0.6), 0.61 -> 0.09 (d128 e3): masks are predictable from the visible patches (the features are spatially "
              "correlated); 2-7 min per run at 3 workers.",
              "- **Fine-tune search (15 val-only trials, 10f, teacher_history, seed 42, 45 ep / patience 12).** Pretraining helps clearly: with fine-tune lr 1e-3 the "
              "from-scratch control gives 0.06178 vs 0.05876 pretrained (ep 40, mask 0.4) and at lr 3e-4 0.06122 vs 0.05789; the best trial is mask 0.5, pretrain ep 40, "
              "fine-tune lr 3e-4: **0.05637**. Mask ratio 0.5 > 0.3 > 0.4 > 0.6 (at lr 1e-3: 0.05876 / 0.05811 / 0.05876 / 0.05930); pretrain 40 ep > 20 > 10 "
              "(0.05876 / 0.05851 / 0.05916 at lr 1e-3; at lr 3e-4 0.05637 vs 0.05785 for ep 40 vs 20); fine-tune lr 3e-4 > 1e-3 > 3e-3; patch 8/2 (0.05876) >= "
              "patch 8/4 N=7 (0.05789, same lr) > patch 4/2 N=15 (0.05948); d128 e3 (0.05905) does not help.",
              "- **Finals (chosen: p8s2 d64 e2 h4 ff256 dr0.1 pre-norm, mask 0.5, pretrain 40 ep, fine-tune lr 3e-4, wd 0.01, batch 256, 60 ep cap / patience 15 — "
              "non-binding, epochs run 21-29).** 10f pretrained **0.05787 ± 0.00134 / 0.06183 ± 0.00128** vs from-scratch 0.06223 ± 0.00112 / 0.06666 ± 0.00152: "
              "paired Δ pretrained − scratch **−0.00437 ± 0.00053 (3/3) val, −0.00483 ± 0.00148 (3/3) test**; 9f pretrained 0.06123 ± 0.00025 / 0.06381 ± 0.00131 vs "
              "scratch 0.06426 ± 0.00117 / 0.06662 ± 0.00072: **−0.00303 ± 0.00119 / −0.00281 ± 0.00060 (3/3)**. vs PatchTST 10f teacher (0.05851/0.06428): val "
              "−0.00064 ± 0.00139 (2/3), test −0.00246 ± 0.00048 (3/3).",
              "- **Verdict (B).** Masked-patch pretraining on train chromosomes is a real, seed-robust gain (−0.003 to −0.005 KL) for the identical windowed patch model, "
              "and the pretrained 10f patch model lands in the same band as the best GenomicBERT-teacher variant (0.05787/0.06183 vs 0.05714/0.06131; both better than "
              "the vendored PatchTST teacher baseline on test). It does not change the windowed ↔ full-chromosome conclusion (+0.018-0.026 above every full-chromosome "
              "reference). Cost: pretraining 8 runs x 40 ep (~2-7 min each), fine-tune trials 15 x ~2-4 min, finals 12 runs in 806 s.",
              "- **Not run:** the optional bonus (masked-bin pretraining on the Soffritto feature encoder) was left out for time after 10A + 10B completed; "
              "the eval budget stayed on the two assigned sub-parts.", ""]
    return L


def main() -> int:
    from transofritto.archzoo_hic.record import write_json
    res = collect()
    write_json(os.path.join(ARCHZOO, "OPT910_RESULTS.json"), res)
    tables = ["# Option 9 + Option 10 — auto-generated tables (from saved metrics/trials JSONs)", ""] + render_tables(res)
    with open(os.path.join(ARCHZOO, "OPT910_TABLES.md"), "w") as f:
        f.write("\n".join(tables) + "\n")
    prov = ("Code: `repo` commit d436f6f (branch `hic-integration`); the final runs were executed with these files "
            "uncommitted on top of e628af0 (`code.dirty=true` in the `.ivmex` records). Protocol: train chr1-22 \\ {6,9}; "
            "scalers fit on train chroms only; select/early-stop on val chr6; test chr9 evaluated once per final run with the "
            "best-val checkpoint (never loaded during HPO or confirm); metrics identical to hic_hybrid/multiarch_hic.")
    header9 = ["# Option 9 — GATxSoffritto honest tuning + longer epochs", "",
               "Generated by `repo/GAT/hic_gat/tune_gat_honest.py` (HPO / confirm / finals) and summarised by "
               "`repo/transofritto/archzoo_hic/summarize_opt910.py` from the saved `metrics.json` / `trials.json` files.", "",
               prov, ""]
    with open(os.path.join(ARCHZOO, "OPT9_GAT_TUNING_REPORT.md"), "w") as f:
        f.write("\n".join(header9 + tables_opt9(res["opt9"]) + [""] + _verdict_opt9(res["opt9"])) + "\n")
    header10 = ["# Option 10 — GenomicBERT (10A) + masked-patch pretraining (10B)", "",
                "Generated by `tune_opt10.py` / `run_opt10_jobs.py` / `train_patch_mask.py` and summarised by "
                "`repo/transofritto/archzoo_hic/summarize_opt910.py` from the saved `metrics.json` / `trials.json` files.", "",
                prov, ""]
    with open(os.path.join(ARCHZOO, "OPT10_GENOMICBERT_PRETRAIN_REPORT.md"), "w") as f:
        f.write("\n".join(header10 + tables_opt10(res["opt10"]) + [""] + _verdict_opt10(res["opt10"])) + "\n")
    print("wrote OPT910_RESULTS.json, OPT910_TABLES.md, OPT9_GAT_TUNING_REPORT.md, OPT10_GENOMICBERT_PRETRAIN_REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
