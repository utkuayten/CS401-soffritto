#!/usr/bin/env python
"""Aggregate saved archzoo_hic results into RESULTS.json + TABLES.md (no fabrication:
every number is read from saved metrics/metrics.json/trials.json files).

Collects:
  * Option 1: HPO summaries (val chr6 only) for 9f and 10f; final stack runs
    (runs/archzoo/az_stack_*/metrics.json) with mean ± sd and paired deltas vs the frozen
    teacher and the 3-seed Soffritto baseline;
  * Option 2.2: val-only EMA/SWA tuning runs (runs/archzoo/_ema_tune/*/metrics.json) and
    final EMA/SWA runs (runs/archzoo/az_soffritto_ema_*/metrics.json);
  * Option 2.3: 5-fold CV fold runs and ensembles (runs/archzoo/az_cv5_*_fold*/metrics.json,
    runs/archzoo/az_cv5_*_ens/metrics.json);
  * Option 2.1: offline ensemble summary (runs/archzoo/_ensemble/summary.json) if present.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, MULTIARCH_RUNS_DIR
from transofritto.archzoo_hic.record import jsonable, write_json
from transofritto.hic_hybrid.exp import now_iso

SEEDS = (42, 43, 44)
TEACHER_REF = {"val": 0.03687, "test": 0.03883}


def _ft(v: Optional[float]) -> str:
    return f"{v:.5f}" if v is not None else "n/a"


def _load(p: str) -> Optional[Dict[str, Any]]:
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def mean_sd(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "sd": None, "vals": []}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "vals": [float(v) for v in a]}


def paired(a: List[float], b: List[float]) -> Dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "better": int((d < 0).sum()), "n": int(len(d)), "per_seed": [float(x) for x in d]}


# ---------------------------------------------------------------------------
def baseline_soffritto() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for nf in (9, 10):
        rows = {}
        for s in SEEDS:
            m = _load(os.path.join(str(MULTIARCH_RUNS_DIR), f"mh_soffritto_{nf}f_plain_s{s}", "metrics.json"))
            if m:
                rows[str(s)] = {"val": m["final"]["val"]["KL"], "test": m["final"]["test"]["KL"]}
        out[f"{nf}f"] = rows
    return out


def hpo_summary() -> Dict[str, Any]:
    out = {}
    for nf in (9, 10):
        d = os.path.join(str(ARCHZOO_RUNS_DIR), "_hpo_stack", f"stack_{nf}f_s42")
        s = _load(os.path.join(d, "trials_summary.json"))
        if s:
            out[f"{nf}f"] = s
    return out


def stack_finals() -> Dict[str, Any]:
    out = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "az_stack_*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        f = m["final"]
        out[rid] = {
            "run_id": rid, "n_features": m.get("n_features"), "hic_col": m.get("hic_col"),
            "model_input": m.get("model_input"), "seed": m.get("seed"),
            "arch_hparams": m.get("model", {}).get("arch_hparams"),
            "params": m.get("model", {}).get("params_total"),
            "best_val_kl": f["best_val_kl"], "best_epoch": f["best_epoch"],
            "epochs_run": f["epochs_run"], "epochs_cap": f["epochs_cap"], "cap_binding": f["cap_binding"],
            "val": f["val"]["KL"], "test": (f.get("test") or {}).get("KL"),
            "val_sp": f["val"].get("SpearmanR"), "test_sp": (f.get("test") or {}).get("SpearmanR"),
            "val_reload_check_abs_delta": f.get("val_reload_check_abs_delta"),
            "duration_seconds": m.get("duration_seconds"),
            "hardware": m.get("hardware", {}).get("peak_memory"),
            "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
            "dtype": m.get("model_input"),
        }
    return out


def ema_tuning() -> Dict[str, Any]:
    out = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "_ema_tune", "*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        arms = m["final"]["arms"]
        out[rid] = {"seed": m.get("seed"), "n_features": m.get("n_features"),
                    "epochs_run": m["final"]["epochs_run"], "cap_binding": m["final"]["cap_binding"],
                    "arms": {a: {"val": v["best_val_kl"], "best_epoch": v["best_epoch"]} for a, v in arms.items()},
                    "history_epochs": len(m.get("history", []))}
    return out


def ema_finals() -> Dict[str, Any]:
    out = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "az_soffritto_ema*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        f = m["final"]
        arms = {}
        for a, v in f["arms"].items():
            arms[a] = {"val": v["val"]["KL"], "test": (v.get("test") or {}).get("KL"),
                       "best_epoch": v["best_epoch"], "best_val_kl": v["best_val_kl"],
                       "val_sp": v["val"].get("SpearmanR"), "test_sp": (v.get("test") or {}).get("SpearmanR"),
                       "val_reload_check_abs_delta": v.get("val_reload_check_abs_delta")}
        out[rid] = {"run_id": rid, "seed": m.get("seed"), "n_features": m.get("n_features"),
                    "epochs_run": f["epochs_run"], "cap_binding": f["cap_binding"], "arms": arms,
                    "duration_seconds": m.get("duration_seconds"),
                    "hardware": m.get("hardware", {}).get("peak_memory"),
                    "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
                    "primary_arm": m.get("primary_arm"),
                    "model": {k: m.get("model", {}).get(k) for k in ("params_total", "averaging")}}
    return out


def cv5() -> Dict[str, Any]:
    folds, ens = {}, {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "az_cv5_*", "metrics.json"))):
        m = _load(mp)
        if not m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        if m.get("arch") == "soffritto_cv5_fold":
            f = m["final"]
            folds[rid] = {"run_id": rid, "fold": m.get("fold"), "seed": m.get("seed"),
                          "n_features": m.get("n_features"), "held_out": f["held_out_chroms"],
                          "val": f["val"]["KL"], "test": f["test"]["KL"], "best_val_kl": f["best_val_kl"],
                          "best_epoch": f["best_epoch"], "epochs_run": f["epochs_run"],
                          "cap_binding": f["cap_binding"], "duration_seconds": m.get("duration_seconds"),
                          "val_reload_check_abs_delta": f.get("val_reload_check_abs_delta")}
        elif m.get("arch") == "soffritto_cv5_ensemble":
            e = m["ensemble"]
            ens[rid] = {"run_id": rid, "n_members": e["n_members"], "members": e["members"],
                        "protocol_by_val": e["selected_protocol_by_val"],
                        "val_single_mean": e["val"]["single_mean_kl"], "test_single_mean": e["test"]["single_mean_kl"],
                        "val_prob_avg": e["val"]["prob_avg"]["KL"], "test_prob_avg": e["test"]["prob_avg"]["KL"],
                        "val_logp_avg": e["val"]["logp_avg"]["KL"], "test_logp_avg": e["test"]["logp_avg"]["KL"],
                        "val_selected": e["val_selected"]["KL"], "test_selected": e["test_selected"]["KL"],
                        "val_selected_sp": e["val_selected"].get("SpearmanR"),
                        "test_selected_sp": e["test_selected"].get("SpearmanR")}
    return {"folds": folds, "ensembles": ens}


def offline() -> Dict[str, Any]:
    return _load(os.path.join(str(ARCHZOO_RUNS_DIR), "_ensemble", "summary.json")) or {}


# ---------------------------------------------------------------------------
def main() -> int:
    res: Dict[str, Any] = {"created_at": now_iso()}
    res["baseline_soffritto_multiarch"] = baseline_soffritto()
    res["hpo"] = hpo_summary()
    res["stack_finals"] = stack_finals()
    res["ema_tuning"] = ema_tuning()
    res["ema_finals"] = ema_finals()
    res["cv5"] = cv5()
    res["offline_ensemble"] = offline()
    # ---- Options 7 & 8 (loss variants / Hi-C topology); optional, read from the same saved JSONs ----
    try:
        from transofritto.archzoo_hic.summarize_opt78 import collect as _collect78, render_tables as _render78
        _o78 = _collect78()
        res["opt7"] = {"hpo": {k: v for k, v in _o78["hpo"].items() if k.startswith("opt7_")},
                       "finals": _o78["finals"]["opt7"], "groups": _o78["groups"]["opt7"]}
        res["opt8"] = {"hpo": {k: v for k, v in _o78["hpo"].items() if k.startswith("opt8a_")},
                       "finals_a": _o78["finals"]["opt8a"], "groups_a": _o78["groups"]["opt8a"],
                       "gat_hpo": _o78["gat"]["hpo"], "gat_finals": _o78["gat"]["finals"],
                       "gat_groups": _o78["gat"]["groups"]}
    except Exception as _e:  # noqa: BLE001
        _o78 = None
        print(f"[opt78] skipped: {_e!r}")
    # ---- Options 3 & 4 (xLSTM / TimeMixer full-chromosome backbones); optional, read from saved JSONs ----
    try:
        from transofritto.archzoo_hic.summarize_opt34 import collect as _collect34, render_tables as _render34
        _o34 = _collect34()
        res["opt3"] = {"hpo": {k: v["summary"] for k, v in _o34["hpo"].items() if k.startswith("xlstm")},
                       "finals": _o34["finals"]["xlstm"], "groups": _o34["groups"]["xlstm"]}
        res["opt4"] = {"hpo": {k: v["summary"] for k, v in _o34["hpo"].items() if k.startswith("timemixer")},
                       "finals": _o34["finals"]["timemixer"], "groups": _o34["groups"]["timemixer"]}
        res["opt34_bench"] = _o34.get("bench")
        res["opt34_smoke"] = _o34.get("smoke")
    except Exception as _e:  # noqa: BLE001
        _o34 = None
        print(f"[opt34] skipped: {_e!r}")
    # ---- Options 5 & 6 (full-chromosome MLP/conv baselines + multi-scale windowed transformer) ----
    _o5 = _o6 = None
    try:
        from transofritto.archzoo_hic.summarize_opt5 import collect as _collect5, render_tables as _render5
        _o5 = _collect5()
        res["opt5"] = {"hpo": {k: v["summary"] for k, v in _o5["hpo"].items()},
                       "finals": _o5["finals"], "groups": _o5["groups"],
                       "tm_ema_groups": _o5["tm_ema"]["groups"]}
    except Exception as _e:  # noqa: BLE001
        _o5 = None
        print(f"[opt5] skipped: {_e!r}")
    try:
        from transofritto.archzoo_hic.summarize_opt6 import collect as _collect6, render_tables as _render6
        _o6 = _collect6()
        res["opt6"] = {"hpo": {k: v["summary"] for k, v in _o6["hpo"].items()},
                       "finals": _o6["finals"], "groups": _o6["groups"]}
    except Exception as _e:  # noqa: BLE001
        _o6 = None
        print(f"[opt6] skipped: {_e!r}")
    # ---- Options 9 & 10 (GATxSoffritto honest tuning + long epochs; GenomicBERT + masked-patch pretraining) ----
    _o910 = None
    try:
        from transofritto.archzoo_hic.summarize_opt910 import collect as _collect910, render_tables as _render910
        _o910 = _collect910()
        res["opt9"] = _o910["opt9"]
        res["opt10"] = _o910["opt10"]
    except Exception as _e:  # noqa: BLE001
        _o910 = None
        print(f"[opt910] skipped: {_e!r}")
    write_json(os.path.join(str(ARCHZOO_RUNS_DIR), "RESULTS.json"), jsonable(res))

    L: List[str] = ["# archzoo_hic — auto-generated tables (from saved metrics JSONs)", "",
                    f"Generated {res['created_at']} by `repo/transofritto/archzoo_hic/summarize_archzoo.py`.", ""]

    # ---------------- Option 1: HPO ----------------
    L += ["## Option 1 — HPO (val chr6 only)", ""]
    for key, s in res["hpo"].items():
        b = s.get("best") or {}
        L.append(f"- **{key}**: trials {s.get('n_trials')} (complete {s.get('n_complete')}, pruned {s.get('n_pruned')}, "
                 f"fail {s.get('n_fail')}), elapsed {s.get('elapsed_sec', 0):.0f} s, teacher val {s.get('teacher_val_kl_chr6'):.5f}; "
                 f"best trial {b.get('number')} val {b.get('value_best_val_kl', float('nan')):.5f} "
                 f"(ep {b.get('best_epoch')}, {b.get('epochs_run')} ep) `{json.dumps(b.get('params'))}`")
        for mt, v in (s.get("best_per_model_type") or {}).items():
            L.append(f"  - best {mt}: trial {v['number']} val {v['value_best_val_kl']:.5f} (ep {v['best_epoch']}) "
                     f"`{json.dumps(v['params'])}`")
    L.append("")

    # ---------------- Option 1: finals ----------------
    sf = res["stack_finals"]
    L += ["## Option 1 — final stack residual runs (seeds 42/43/44)", "",
          "| run_id | input | type (ctx,h,l) | nf | seed | val KL | test KL | best ep | epochs | cap | dur s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sf.items():
        ah = r["arch_hparams"] or {}
        L.append(f"| {rid} | {r['model_input']} | {ah.get('model_type')} ({ah.get('context')},{ah.get('hidden')},{ah.get('layers')}) | "
                 f"{r['n_features']} | {r['seed']} | {r['val']:.5f} | {_ft(r['test'])} | {r['best_epoch']} | "
                 f"{r['epochs_run']} | {r['cap_binding']} | {r['duration_seconds']:.1f} |")
    L.append("")
    # group stack finals by (model_input, nf, config)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for rid, r in sf.items():
        ah = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in (r["arch_hparams"] or {}).items()}
        key = f"{r['model_input']} {r['n_features']}f " + json.dumps(ah, sort_keys=True)
        groups.setdefault(key, []).append(r)
    res["stack_groups"] = {}
    for key, rows in groups.items():
        v = mean_sd([r["val"] for r in rows]); t = mean_sd([r["test"] for r in rows if r["test"] is not None])
        res["stack_groups"][key] = {"n": len(rows), "val": v, "test": t, "seeds": [r["seed"] for r in rows]}
    L += ["### Option 1 — grouped (mean ± sd) + paired deltas", "",
          "| group | n | val KL | test KL | Δ val vs teacher | Δ test vs teacher | paired Δ val vs Soffritto baseline (same nf) | paired Δ test vs Soffritto baseline (same nf) |",
          "|---|---|---|---|---|---|---|---|"]
    base = res["baseline_soffritto_multiarch"]
    res["stack_paired"] = {}
    for key, g in res["stack_groups"].items():
        rows = [r for r in sf.values() if (f"{r['model_input']} {r['n_features']}f " +
                                           json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                                       for k, v in (r["arch_hparams"] or {}).items()},
                                                      sort_keys=True)) == key]
        nf = rows[0]["n_features"]
        dvs, dts = [], []
        for r in rows:
            bm = base.get(f"{nf}f", {}).get(str(r["seed"]))
            if bm and r["test"] is not None:
                dvs.append(r["val"] - bm["val"]); dts.append(r["test"] - bm["test"])
        pv = paired(dvs, [0.0] * len(dvs)) if dvs else None
        pt = paired(dts, [0.0] * len(dts)) if dts else None
        res["stack_paired"][key] = {"vs_teacher_val": (g["val"]["mean"] - TEACHER_REF["val"]) if g["val"]["mean"] else None,
                                    "vs_teacher_test": (g["test"]["mean"] - TEACHER_REF["test"]) if g["test"]["n"] else None,
                                    "paired_val_vs_baseline": pv, "paired_test_vs_baseline": pt}
        L.append(f"| {key} | {g['n']} | {g['val']['mean']:.5f} ± {g['val']['sd']:.5f} | "
                 + (f"{g['test']['mean']:.5f} ± {g['test']['sd']:.5f} | " if g['test']['n'] else "n/a | ")
                 + f"{(g['val']['mean'] - TEACHER_REF['val']):+.5f} | "
                 + (f"{(g['test']['mean'] - TEACHER_REF['test']):+.5f} | " if g['test']['n'] else "n/a | ")
                 + (f"{pv['mean']:+.5f} ± {pv['sd']:.5f} ({pv['better']}/{pv['n']}) | " if pv else "n/a | ")
                 + (f"{pt['mean']:+.5f} ± {pt['sd']:.5f} ({pt['better']}/{pt['n']}) |" if pt else "n/a |"))
    L.append("")
    L += ["Teacher reference: val chr6 0.03687, test chr9 0.03883. Soffritto baseline: 9f val 0.03932 ± 0.00102 / "
          "test 0.04096 ± 0.00219; 10f val 0.03887 ± 0.00098 / test 0.04073 ± 0.00171 (multiarch, seeds 42/43/44).", ""]

    # ---------------- Option 2.2 EMA tuning ----------------
    L += ["## Option 2.2 — EMA / SWA val-only tuning runs (val chr6 only, no test split)", ""]
    for rid, r in res["ema_tuning"].items():
        L.append(f"- `{rid}` (nf {r['n_features']}, seed {r['seed']}, epochs run {r['epochs_run']}, cap_binding={r['cap_binding']}):")
        for a, v in r["arms"].items():
            L.append(f"  - {a}: val {v['val']:.5f} @ep{v['best_epoch']}")
    L.append("")

    # ---------------- Option 2.2 EMA finals ----------------
    ef = res["ema_finals"]
    L += ["## Option 2.2 — final EMA/SWA runs", "",
          "| run_id | seed | arm | val KL | test KL | best ep |", "|---|---|---|---|---|---|"]
    arm_names = sorted({a for r in ef.values() for a in r["arms"]})
    for rid, r in ef.items():
        for a in arm_names:
            if a in r["arms"]:
                v = r["arms"][a]
                L.append(f"| {rid} | {r['seed']} | {a} | {v['val']:.5f} | {_ft(v['test'])} | {v['best_epoch']} |")
    L += ["", "### Option 2.2 — grouped per (nf, arm) (mean ± sd over seeds)", "",
          "| nf | arm | n | val KL | test KL | paired Δ val vs Soffritto baseline (same nf, raw) | paired Δ test vs Soffritto baseline (same nf, raw) |",
          "|---|---|---|---|---|---|---|"]
    for nf_, a in sorted({(int(r["n_features"]), a) for r in ef.values() for a in r["arms"]}):
        rows = [(r["seed"], r["arms"][a]) for r in ef.values()
                if int(r["n_features"]) == nf_ and a in r["arms"] and r["arms"][a]["test"] is not None]
        if not rows:
            continue
        v = mean_sd([x[1]["val"] for x in rows]); t = mean_sd([x[1]["test"] for x in rows])
        dvs, dts = {}, {}
        for sd_, arm in rows:
            bm = base.get(f"{nf_}f", {}).get(str(sd_))
            if bm:
                dvs[sd_] = arm["val"] - bm["val"]; dts[sd_] = arm["test"] - bm["test"]
        pv = paired(list(dvs.values()), [0.0] * len(dvs)) if dvs else None
        pt = paired(list(dts.values()), [0.0] * len(dts)) if dts else None
        res.setdefault("ema_grouped", {})[f"{nf_}f_{a}"] = {
            "val": v, "test": t, "paired_val_vs_baseline": pv, "paired_test_vs_baseline": pt}
        L.append(f"| {nf_}f | {a} | {v['n']} | {v['mean']:.5f} ± {v['sd']:.5f} | {t['mean']:.5f} ± {t['sd']:.5f} | "
                 + (f"{pv['mean']:+.5f} ± {pv['sd']:.5f} ({pv['better']}/{pv['n']}) | " if pv else "n/a | ")
                 + (f"{pt['mean']:+.5f} ± {pt['sd']:.5f} ({pt['better']}/{pt['n']}) |" if pt else "n/a |"))
    L.append("")

    # ---------------- Option 2.3 CV ----------------
    cv = res["cv5"]
    L += ["## Option 2.3 — 5-fold chromosome CV", "",
          "| fold run | fold | held-out train chroms | val chr6 KL | test chr9 KL | best ep | epochs | cap |",
          "|---|---|---|---|---|---|---|---|"]
    for rid, r in cv["folds"].items():
        L.append(f"| {rid} | {r['fold']} | {r['held_out']} | {r['val']:.5f} | {r['test']:.5f} | {r['best_epoch']} | "
                 f"{r['epochs_run']} | {r['cap_binding']} |")
    L += ["", "| ensemble | n | protocol (val) | val single mean | val ens | test single mean | test ens | val logp_avg | test logp_avg |",
          "|---|---|---|---|---|---|---|---|---|"]
    for rid, e in cv["ensembles"].items():
        L.append(f"| {rid} | {e['n_members']} | {e['protocol_by_val']} | {e['val_single_mean']:.5f} | {e['val_selected']:.5f} | "
                 f"{e['test_single_mean']:.5f} | {e['test_selected']:.5f} | {e['val_logp_avg']:.5f} | {e['test_logp_avg']:.5f} |")
    L.append("")
    for rid, rows in cv["folds"].items():
        pass
    if cv["folds"]:
        vals = mean_sd([r["val"] for r in cv["folds"].values()]); tests = mean_sd([r["test"] for r in cv["folds"].values()])
        L += [f"- per-fold spread (all fold runs): val {vals['mean']:.5f} ± {vals['sd']:.5f} (range "
              f"{min(vals['vals']):.5f}–{max(vals['vals']):.5f}); test {tests['mean']:.5f} ± {tests['sd']:.5f} "
              f"(range {min(tests['vals']):.5f}–{max(tests['vals']):.5f})", ""]

    if _o78 is not None:
        L += ["", "---", ""] + _render78(_o78)
    if _o34 is not None and (_o34["finals"]["xlstm"] or _o34["finals"]["timemixer"] or _o34["hpo"]):
        L += ["", "---", ""] + _render34(_o34)
    if _o5 is not None and (any(_o5["finals"].values()) or _o5["hpo"] or _o5["tm_ema"]["runs"]):
        L += ["", "---", ""] + _render5(_o5)
    if _o6 is not None and (_o6["finals"] or _o6["hpo"]):
        L += ["", "---", ""] + _render6(_o6)
    if _o910 is not None and (_o910["opt9"]["hpo"] or _o910["opt9"]["groups"] or _o910["opt10"]["bert"]["groups"]):
        L += ["", "---", ""] + _render910(_o910)
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "TABLES.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote RESULTS.json and TABLES.md ({len(L)} lines); stack runs={len(sf)}, ema finals={len(ef)}, "
          f"cv folds={len(cv['folds'])}, cv ensembles={len(cv['ensembles'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
