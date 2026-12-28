#!/usr/bin/env python
"""Option 6 (multi-scale windowed transformer + RoPE/ALiBi + teacher-history) — collect
saved results and write ``runs/archzoo/OPT6_MULTISCALE_REPORT.md`` (+ OPT6_RESULTS.json).

Reads ONLY saved JSON files (no fabrication):
  * ``runs/archzoo/_opt6_hpo/<study>/{hpo_setup.json, trials_summary.json, trials.json}``
  * ``runs/archzoo/az_ms_*/metrics.json`` (final runs)
  * multiarch_hic windowed baselines ``runs/multiarch_hic/mh_*/metrics.json``
  * full-chromosome references (teacher, raw Soffritto, EMA0.9999, stack, TimeMixer)
  * benchmark ``_bench/bench_opt6.json``, smoke ``_smoke/opt6/smoke_opt6_invariants.json``.

``collect()`` / ``render_tables()`` are imported by ``summarize_archzoo.py``.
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

import numpy as np

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, MULTIARCH_RUNS_DIR
from transofritto.archzoo_hic.record import jsonable, write_json
from transofritto.hic_hybrid.exp import now_iso

SEEDS = (42, 43, 44)
TEACHER_REF = {"val": 0.03687, "test": 0.03883}
HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt6_hpo")
BENCH_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_bench", "bench_opt6.json")
SMOKE_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt6", "smoke_opt6_invariants.json")
TM_TAG = "d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1"
WINDOW_BASELINES = [("patchtst", 10, "teacher"), ("itransformer", 10, "teacher"),
                    ("patchtst", 10, "plain"), ("itransformer", 10, "plain"),
                    ("patchtst", 9, "plain"), ("itransformer", 9, "plain"),
                    ("patchtst", 9, "teacher"), ("itransformer", 9, "teacher")]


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


def paired_delta(a: Dict[int, float], b: Dict[int, float]) -> Optional[Dict[str, Any]]:
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    d = np.asarray([a[s] - b[s] for s in seeds], dtype=np.float64)
    return {"seeds": seeds, "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "better": int((d < 0).sum()), "n": int(len(d)), "per_seed": {str(s): float(x) for s, x in zip(seeds, d)}}


def _ft(v: Optional[float], nd: int = 5) -> str:
    return f"{v:.{nd}f}" if v is not None else "n/a"


def _fmt_delta(p: Optional[Dict[str, Any]]) -> str:
    if not p:
        return "n/a"
    return f"{p['mean']:+.5f} ± {p['sd']:.5f} ({p['better']}/{p['n']})"


def _clean_cfg(cfg: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(cfg, dict):
        return cfg
    return {k: cfg[k] for k in ("arch_config", "lr", "weight_decay") if k in cfg}


# ---------------------------------------------------------------------------
def load_window_baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for arch, nf, mode in WINDOW_BASELINES:
        key = f"{arch}_{nf}f_{mode}"
        rows = {}
        for s in SEEDS:
            m = _load(os.path.join(str(MULTIARCH_RUNS_DIR), f"mh_{arch}_{nf}f_{mode}_s{s}", "metrics.json"))
            if m:
                rows[s] = {"val": float(m["final"]["val"]["KL"]), "test": float(m["final"]["test"]["KL"])}
        if rows:
            out[key] = rows
    return out


def load_fullchrom_baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {"teacher": TEACHER_REF, "raw_soffritto": {}, "ema09999": {}, "stack": {}, "timemixer": {}}
    for nf in (9, 10):
        raw, ema, tm = {}, {}, {}
        for s in SEEDS:
            m = _load(os.path.join(str(MULTIARCH_RUNS_DIR), f"mh_soffritto_{nf}f_plain_s{s}", "metrics.json"))
            if m:
                raw[s] = {"val": float(m["final"]["val"]["KL"]), "test": float(m["final"]["test"]["KL"])}
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_soffritto_ema_{nf}f_s{s}", "metrics.json"))
            if m and "ema0.9999" in m["final"]["arms"]:
                a = m["final"]["arms"]["ema0.9999"]
                ema[s] = {"val": float(a["best_val_kl"]), "test": float(a["test"]["KL"])}
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_timemixer_{TM_TAG}_{nf}f_s{s}", "metrics.json"))
            if m:
                a = m["final"]["arms"]["raw"]
                tm[s] = {"val": float(a["best_val_kl"]), "test": float(a["test"]["KL"])}
        out["raw_soffritto"][nf] = raw
        out["ema09999"][nf] = ema
        out["timemixer"][nf] = tm
    for nf, prefix in ((9, "az_stack_conv_9f_s"), (10, "az_stack_mlp_10f_s")):
        st = {}
        for s in SEEDS:
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"{prefix}{s}", "metrics.json"))
            if m:
                a = m["final"]["arms"]["raw"] if "arms" in m["final"] else m["final"]
                st[s] = {"val": float(a["best_val_kl"] if "best_val_kl" in a else a["val"]["KL"]),
                         "test": float(a["test"]["KL"])}
        out["stack"][nf] = st
    return out


def collect_finals() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "az_ms_*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m or m.get("val_only"):
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        f = m["final"]
        if "best_val_kl" not in f:
            continue
        out[rid] = {
            "run_id": rid, "n_features": int(m.get("n_features", 0)), "mode": m.get("mode"),
            "fine_mode": m.get("fine_mode"), "seed": int(m.get("seed", 0)), "tag": m.get("tag"),
            "arch_config": m.get("arch_config"), "lr": m.get("lr"), "weight_decay": m.get("weight_decay"),
            "params_total": m.get("model", {}).get("params_total"),
            "params_trainable": m.get("model", {}).get("params_trainable"),
            "val_kl": float(f["best_val_kl"]), "best_epoch": int(f["best_epoch"]),
            "test_kl": float(f["test"]["KL"]) if f.get("test") else None,
            "val": f.get("val"), "test": f.get("test"),
            "epochs_run": int(f["epochs_run"]), "epochs_cap": int(f["epochs_cap"]),
            "cap_binding": bool(f["cap_binding"]),
            "reload_delta": f.get("val_reload_check_abs_delta"),
            "val_windows": f.get("val_windows"), "test_windows": f.get("test_windows"),
            "duration_seconds": float(m.get("duration_seconds", float("nan"))),
            "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
            "peak_memory": m.get("hardware", {}).get("peak_memory"),
        }
    return out


def collect_hpo() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not os.path.isdir(HPO_ROOT):
        return out
    for d in sorted(glob.glob(os.path.join(HPO_ROOT, "*"))):
        name = os.path.basename(d)
        if not os.path.isdir(d):
            continue
        s = _load(os.path.join(d, "trials_summary.json"))
        setup = _load(os.path.join(d, "hpo_setup.json"))
        if not s:
            continue
        trials = (_load(os.path.join(d, "trials.json")) or {}).get("trials") or []
        out[name] = {"dir": d, "setup": setup,
                     "summary": {k: v for k, v in s.items() if k != "top5"},
                     "top5": [{k: t.get(k) for k in ("run_id", "best_val_kl", "best_epoch", "epochs_run",
                                                     "cap_binding", "params_total", "config")}
                              for t in s.get("top5", [])],
                     "trials": [{k: t.get(k) for k in ("run_id", "status", "best_val_kl", "best_epoch",
                                                       "epochs_run", "cap_binding", "params_total",
                                                       "epoch_sec_median", "wall_sec", "config")} for t in trials]}
    return out


def collect() -> Dict[str, Any]:
    res: Dict[str, Any] = {"created_at": now_iso(), "teacher_ref": TEACHER_REF,
                           "window_baselines": load_window_baselines(),
                           "fullchrom_baselines": load_fullchrom_baselines(),
                           "hpo": collect_hpo(), "finals": collect_finals(), "groups": {}}
    res["bench"] = _load(BENCH_JSON)
    res["smoke"] = _load(SMOKE_JSON)
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for rid, r in res["finals"].items():
        buckets.setdefault(f"{r['tag']}|{r['mode']}|{r['n_features']}f", []).append(r)
    wb = res["window_baselines"]; fb = res["fullchrom_baselines"]
    for key, rows in buckets.items():
        rows = sorted(rows, key=lambda x: x["seed"])
        nf = rows[0]["n_features"]
        v = {r["seed"]: r["val_kl"] for r in rows}
        t = {r["seed"]: r["test_kl"] for r in rows if r["test_kl"] is not None}
        val = mean_sd(list(v.values())); test = mean_sd(list(t.values()))
        g: Dict[str, Any] = {
            "tag": rows[0]["tag"], "mode": rows[0]["mode"], "fine_mode": rows[0]["fine_mode"],
            "n_features": nf, "n": len(rows), "seeds": list(v.keys()), "arch_config": rows[0]["arch_config"],
            "lr": rows[0]["lr"], "weight_decay": rows[0]["weight_decay"],
            "params_total": rows[0]["params_total"], "params_trainable": rows[0]["params_trainable"],
            "val": val, "test": test,
            "best_epochs": [r["best_epoch"] for r in rows], "epochs_run": [r["epochs_run"] for r in rows],
            "cap_binding": [r["cap_binding"] for r in rows], "epochs_cap": [r["epochs_cap"] for r in rows],
            "durations": [r["duration_seconds"] for r in rows],
            "reload_deltas": [r["reload_delta"] for r in rows], "run_ids": [r["run_id"] for r in rows],
            "val_windows": rows[0]["val_windows"], "test_windows": rows[0]["test_windows"],
            "vs_teacher": {"val": val["mean"] - TEACHER_REF["val"], "test": test["mean"] - TEACHER_REF["test"]},
            "paired": {},
        }
        # windowed multiarch baselines: same nf/mode first, plus all others (paired on shared seeds)
        for bkey, bset in wb.items():
            bv = {s: x["val"] for s, x in bset.items()}
            bt = {s: x["test"] for s, x in bset.items()}
            g["paired"][f"window:{bkey}"] = {"val": paired_delta(v, bv), "test": paired_delta(t, bt),
                                             "baseline_val_mean": float(np.mean(list(bv.values()))),
                                             "baseline_test_mean": float(np.mean(list(bt.values())))}
        for name, src in (("raw_soffritto", fb["raw_soffritto"]), ("ema09999", fb["ema09999"]),
                          ("stack", fb["stack"]), ("timemixer", fb["timemixer"])):
            bv = {s: x["val"] for s, x in src[nf].items()}
            bt = {s: x["test"] for s, x in src[nf].items()}
            g["paired"][name] = {"val": paired_delta(v, bv), "test": paired_delta(t, bt),
                                 "baseline_val_mean": float(np.mean(list(bv.values()))),
                                 "baseline_test_mean": float(np.mean(list(bt.values())))}
        res["groups"][key] = g
    return res


# ---------------------------------------------------------------------------
def _hpo_table(res: Dict[str, Any]) -> List[str]:
    L: List[str] = []
    for name, h in res["hpo"].items():
        s = h["summary"]; sk = h.get("setup") or {}
        best = s.get("best") or {}
        st = s.get("states") or {}
        L += [f"### HPO study `{name}` (val chr6 only; test chr9 never built)", "",
              f"- trials: {s.get('n_trials')} (complete {st.get('COMPLETE')}, pruned {st.get('PRUNED')}, fail {st.get('FAIL')}); "
              f"completed trial runs {s.get('n_completed_trial_runs')}; epoch cap {sk.get('epochs_cap', 'n/a')} / patience "
              f"{sk.get('patience', 'n/a')}; device {sk.get('device', 'n/a')} ({sk.get('workers', 'n/a')} workers)",
              f"- search space: `{json.dumps(sk.get('search_space'))}`",
              f"- best: val chr6 **{_ft(best.get('best_val_kl'))}** @ep{best.get('best_epoch')} "
              f"({best.get('epochs_run')} ep, cap binding {best.get('cap_binding')}) "
              f"`{json.dumps(_clean_cfg(best.get('config')))}`", ""]
        top = h.get("top5") or []
        if top:
            L += ["| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for i, t in enumerate(top, 1):
                cfg = t.get("config") or {}
                L.append(f"| {i} | {t.get('run_id')} | {_ft(t.get('best_val_kl'))} | {t.get('best_epoch')} | "
                         f"{t.get('epochs_run')} | {t.get('cap_binding')} | {t.get('params_total')} | "
                         f"{cfg.get('lr', 0):.2e} | {cfg.get('weight_decay', 0):.2e} | "
                         f"`{json.dumps(cfg.get('arch_config'))}` |")
            L.append("")
        # HPO-only factor summary (single-seed val estimates; optimistic)
        trials = [t for t in h.get("trials") or [] if t.get("status") == "completed" and t.get("best_val_kl")]
        if trials:
            def best_by(pred, label):
                sel = [t for t in trials if pred(t["config"]["arch_config"])]
                if not sel:
                    return None
                b = min(sel, key=lambda x: x["best_val_kl"])
                return label, b["best_val_kl"], len(sel)
            stats: List[str] = []
            for pe in ("abs", "rope", "alibi"):
                r = best_by(lambda a, pe=pe: a.get("fine_mode") == "patch" and a.get("pos_enc") == pe, f"patch/{pe}")
                if r:
                    stats.append(f"best patch+{r[0].split('/')[1]} = {r[1]:.5f} (n={r[2]})")
            for fu in ("concat", "gate"):
                r = best_by(lambda a, fu=fu: a.get("fine_mode") == "patch" and a.get("fusion") == fu, f"fusion={fu}")
                if r:
                    stats.append(f"best patch/{fu} = {r[1]:.5f} (n={r[2]})")
            r = best_by(lambda a: a.get("fine_mode") == "patch" and len(a.get("scales", [])) == 0, "noscale")
            if r:
                stats.append(f"best patch fine-only (no coarse) = {r[1]:.5f} (n={r[2]})")
            r = best_by(lambda a: a.get("fine_mode") == "patch" and len(a.get("scales", [])) > 0, "noscale")
            if r:
                stats.append(f"best patch with coarse context = {r[1]:.5f} (n={r[2]})")
            r = best_by(lambda a: a.get("fine_mode") == "inv", "inv")
            if r:
                stats.append(f"best inv family = {r[1]:.5f} (n={r[2]})")
            r = best_by(lambda a: a.get("fine_mode") == "patch", "patch")
            if r:
                stats.append(f"best patch family overall = {r[1]:.5f} (n={r[2]})")
            L += ["HPO-only factor summary (single-seed val chr6 bests; optimistic, not 3-seed evidence):", ""]
            L += [f"- {x}" for x in stats] + [""]
    if not L:
        L = ["(no HPO study recorded yet)", ""]
    return L


def _finals_table(res: Dict[str, Any]) -> List[str]:
    L = ["| run_id | fine | nf | mode | seed | val KL | test KL | val Sp | test Sp | best ep | run/cap | cap | dur s | ep s (med) | params (trainable) | val/test win | reload Δ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(res["finals"].items()):
        v = r["val"] or {}; t = r["test"] or {}
        L.append(f"| {rid} | {r['fine_mode']} | {r['n_features']}f | {r['mode']} | {r['seed']} | {r['val_kl']:.5f} | "
                 f"{_ft(r['test_kl'])} | {_ft(v.get('SpearmanR'), 4)} | {_ft(t.get('SpearmanR'), 4)} | {r['best_epoch']} | "
                 f"{r['epochs_run']} / {r['epochs_cap']} | {r['cap_binding']} | {r['duration_seconds']:.0f} | "
                 f"{_ft(r['epoch_sec_median'], 2)} | {r['params_total']:,} ({r.get('params_trainable')}) | "
                 f"{r.get('val_windows')}/{r.get('test_windows')} | {_ft(r['reload_delta'], 1)} |")
    return L


def _group_table(res: Dict[str, Any]) -> List[str]:
    cols = [("window:patchtst_10f_teacher", "Δ vs PatchTST 10f teacher"),
            ("window:itransformer_10f_teacher", "Δ vs iTransformer 10f teacher"),
            ("raw_soffritto", "Δ vs raw Soffritto (same nf)"),
            ("ema09999", "Δ vs EMA0.9999 (same nf)"),
            ("stack", "Δ vs stack (same nf)"),
            ("timemixer", "Δ vs TimeMixer (same nf)")]
    L = ["| config (tag) | family | mode | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | "
         + " | ".join(f"{c[1]} val | {c[1]} test" for c in cols) + " |",
         "|---|---|---|---|---|---|---|---|---|" + "---|---|" * len(cols)]
    for key, g in res["groups"].items():
        p = g["paired"]
        L.append(f"| {g['tag']} | {g['fine_mode']} | {g['mode']} | {g['n_features']}f | {g['n']} | "
                 f"{_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | {_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | "
                 f"{g['vs_teacher']['val']:+.5f} | {g['vs_teacher']['test']:+.5f} | "
                 + " | ".join(f"{_fmt_delta(p[c[0]]['val'])} | {_fmt_delta(p[c[0]]['test'])}" for c in cols) + " |")
    return L


def _verdict_lines(res: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if not res["groups"]:
        return ["(no final runs yet)"]
    fb = res["fullchrom_baselines"]; wb = res["window_baselines"]
    refs_txt = ("reference (mean, seeds 42/43/44): PatchTST 10f teacher "
                f"{_ft(np.mean([x['val'] for x in wb['patchtst_10f_teacher'].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in wb['patchtst_10f_teacher'].values()]))}; iTransformer 10f teacher "
                f"{_ft(np.mean([x['val'] for x in wb['itransformer_10f_teacher'].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in wb['itransformer_10f_teacher'].values()]))}; teacher "
                f"{TEACHER_REF['val']:.5f}/{TEACHER_REF['test']:.5f}; raw Soffritto 10f "
                f"{_ft(np.mean([x['val'] for x in fb['raw_soffritto'][10].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in fb['raw_soffritto'][10].values()]))}; EMA0.9999 10f "
                f"{_ft(np.mean([x['val'] for x in fb['ema09999'][10].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in fb['ema09999'][10].values()]))}; stack 10f "
                f"{_ft(np.mean([x['val'] for x in fb['stack'][10].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in fb['stack'][10].values()]))}; TimeMixer 10f "
                f"{_ft(np.mean([x['val'] for x in fb['timemixer'][10].values()]))}/"
                f"{_ft(np.mean([x['test'] for x in fb['timemixer'][10].values()]))}.")
    out += ["Reference rows — " + refs_txt, ""]
    for key, g in res["groups"].items():
        nf = g["n_features"]; vm, tm = g["val"]["mean"], g["test"]["mean"]
        p = g["paired"]
        out.append(f"- `{g['tag']}` [{g['fine_mode']}/{g['mode']}] {nf}f: val {_ft(vm)} ± {_ft(g['val']['sd'])}, "
                   f"test {_ft(tm)} ± {_ft(g['test']['sd'])} (n={g['n']}). vs teacher: {vm - TEACHER_REF['val']:+.5f} / "
                   f"{tm - TEACHER_REF['test']:+.5f}; vs PatchTST 10f teacher: "
                   f"{vm - p['window:patchtst_10f_teacher']['baseline_val_mean']:+.5f} / "
                   f"{tm - p['window:patchtst_10f_teacher']['baseline_test_mean']:+.5f}; vs iTransformer 10f teacher: "
                   f"{vm - p['window:itransformer_10f_teacher']['baseline_val_mean']:+.5f} / "
                   f"{tm - p['window:itransformer_10f_teacher']['baseline_test_mean']:+.5f}; vs raw Soffritto same nf: "
                   f"{vm - p['raw_soffritto']['baseline_val_mean']:+.5f} / {tm - p['raw_soffritto']['baseline_test_mean']:+.5f}; "
                   f"vs EMA0.9999 same nf: {vm - p['ema09999']['baseline_val_mean']:+.5f} / "
                   f"{tm - p['ema09999']['baseline_test_mean']:+.5f}; vs TimeMixer same nf: "
                   f"{vm - p['timemixer']['baseline_val_mean']:+.5f} / {tm - p['timemixer']['baseline_test_mean']:+.5f}.")
        out.append(f"  - paired vs PatchTST 10f teacher: val Δ {_fmt_delta(p['window:patchtst_10f_teacher']['val'])}, "
                   f"test Δ {_fmt_delta(p['window:patchtst_10f_teacher']['test'])}; paired vs iTransformer 10f teacher: "
                   f"val Δ {_fmt_delta(p['window:itransformer_10f_teacher']['val'])}, test Δ "
                   f"{_fmt_delta(p['window:itransformer_10f_teacher']['test'])}; paired vs raw Soffritto: val Δ "
                   f"{_fmt_delta(p['raw_soffritto']['val'])}, test Δ {_fmt_delta(p['raw_soffritto']['test'])}; paired vs "
                   f"EMA0.9999: val Δ {_fmt_delta(p['ema09999']['val'])}, test Δ {_fmt_delta(p['ema09999']['test'])}; "
                   f"paired vs stack: val Δ {_fmt_delta(p['stack']['val'])}, test Δ {_fmt_delta(p['stack']['test'])}; "
                   f"paired vs TimeMixer: val Δ {_fmt_delta(p['timemixer']['val'])}, test Δ {_fmt_delta(p['timemixer']['test'])}.")
    # paired 10f(+HiC) - 9f within the same config/mode
    keys10 = [k for k, g in res["groups"].items() if g["n_features"] == 10]
    for k10 in keys10:
        g10 = res["groups"][k10]
        k9 = f"{g10['tag']}|{g10['mode']}|9f"
        g9 = res["groups"].get(k9)
        if not g9:
            continue
        r10 = {r["seed"]: r for r in res["finals"].values() if r["tag"] == g10["tag"] and r["mode"] == g10["mode"] and r["n_features"] == 10}
        r9 = {r["seed"]: r for r in res["finals"].values() if r["tag"] == g9["tag"] and r["mode"] == g9["mode"] and r["n_features"] == 9}
        dv = paired_delta({s: r10[s]["val_kl"] for s in r10}, {s: r9[s]["val_kl"] for s in r9})
        dt = paired_delta({s: r10[s]["test_kl"] for s in r10}, {s: r9[s]["test_kl"] for s in r9})
        out.append(f"- `{g10['tag']}` [{g10['mode']}] paired Δ 10f(+HiC) − 9f: val {_fmt_delta(dv)}, test {_fmt_delta(dt)} "
                   f"(negative = 10f better).")
    return out


def render_report(res: Dict[str, Any]) -> str:
    L: List[str] = ["# Option 6 — multi-scale windowed transformer + RoPE/ALiBi + teacher-history", "",
                    f"Generated {res['created_at']} by `repo/transofritto/archzoo_hic/summarize_opt6.py` from saved "
                    "metrics/trials JSONs (no fabricated numbers).", "",
                    "## Design", "",
                    "- **Windows**: exactly the `multiarch_hic` windowed windows (`seq_len=32`, `label_len=16`, "
                    "`pred_len=1`): val chr6 = 3,310 windows, test chr9 = 2,172 windows, identical target row indices; "
                    "the fine window / teacher input / target tensors are bit-identical to the multiarch_hic window "
                    "tensors (invariant D1).",
                    "- **Multi-scale context** (`ms_data.py`): per prediction bin p, in addition to the fine window "
                    "`x[p-seq_len:p]`, average-pooled feature blocks of the same chromosome that end at p at several "
                    "coarse scales `(pool=P bins, n_tokens=N)`: token j = mean of `X[p-(N-j)P : p-(N-j-1)P]` (train-z-"
                    "scored features, cumsum-computed, strictly before p, same chromosome). A block is valid only if "
                    "fully inside the chromosome; otherwise the token is zero-filled and masked (0). Example "
                    "`scales=[[10,8],[100,8]]` = 8 tokens of 10-bin (0.5 Mb) blocks (4 Mb) + 8 tokens of 100-bin (5 Mb) "
                    "blocks (40 Mb) before p. Coarse-block means equal a manual computation (D2); synthetic chr1=1 / "
                    "chr2=7 test shows no cross-chromosome leakage (D3). Coarse teacher-prob summaries were left as an "
                    "optional extension (not implemented).",
                    "- **Model** (`ms_model.py`, `MSWindowTransformer`, two families):",
                    "  - `patch` (time tokens): fine path-patches (`patch_len` x C features -> `d_model`), coarse tokens "
                    "(`Linear(C -> d_model)` per block + token-type embedding), every token carries a position in bin "
                    "coordinates relative to the target bin (fine patch: right-edge offset; coarse token: "
                    "`-(N-1-j)P`). `fusion=concat`: one pre-norm transformer encoder over `[fine ; coarse]` tokens with "
                    "invalid coarse tokens masked as keys, readout = last fine token; `fusion=gate`: gated hierarchical "
                    "encoder (fine encoder + coarse encoder, single-query cross-attention from the target fine token to "
                    "the coarse tokens, `out = h_fine + sigmoid(W[h_fine, ctx]) * W_o ctx`).",
                    "  - `inv` (multi-scale iTransformer-style variate tokens): each variate token = `Linear(seq_len + "
                    "2*sum N_k -> d_model)` of `[fine series ; coarse pooled values ; coarse validity mask]`; transformer "
                    "encoder over the C variate tokens (no time PE: variates are unordered); flattened readout -> "
                    "`d_model`.",
                    "  - **Relative position encoding** (`patch` family; self-attention in the encoder): `abs` = learned "
                    "absolute positional embedding per token index (baseline); `rope` = rotary embedding on q/k using "
                    "the bin-offset position (relative; translation-invariant, D9); `alibi` = per-head bias "
                    "`-softplus(slope_h)*|pos_i-pos_j|/alibi_scale` with learnable slopes initialised at the ALiBi "
                    "geometric sequence `2^{-8h/H}` (`alibi_scale=10` bins = 0.5 Mb; D10). `abs` uses a learned "
                    "`[n_tok, d_model]` table whose perturbation changes the output (D11).",
                    "  - **Teacher-history** (`mode=teacher_history`): identical semantics to multiarch_hic — the frozen "
                    "9-feature Soffritto teacher's probabilities for the last 16 bins of the fine window + one zero pad "
                    "step = `[B,17,16]`, computed inside the model from the 9 teacher columns of the fine window "
                    "(bit-equal to `multiarch_hic.teacher.teacher_prob_history`, D4), fed to the same "
                    "`TeacherHistoryConditioner` (query = readout, residual logit correction, small init). No "
                    "ground-truth target history: the forward signature accepts only features, and perturbing the target "
                    "does not change the output (D5).",
                    "- **Honest protocol**: train chr1–22\\{6,9}; train-only scalers; select / early-stop on val chr6 KL; "
                    "test chr9 built + evaluated ONCE per final run with the best-val checkpoint; HPO on val chr6 only "
                    "(test never built).", ""]
    L += ["## HPO and matched ablation (val chr6 only)", ""]
    for name, h in res["hpo"].items():
        sk = h.get("setup") or {}
        if sk:
            L += [f"- `{name}`: objective {sk.get('objective')}; optimizer {sk.get('optimizer')}; device {sk.get('device')} "
                  f"({sk.get('workers')} workers); epochs cap {sk.get('epochs_cap')} / patience {sk.get('patience')}; "
                  f"data {json.dumps(sk.get('data'))}"]
    L.append("")
    L += _hpo_table(res)
    if "opt6_ablation_10f_s42" in res["hpo"]:
        L += ["The `opt6_ablation_10f_s42` study is a **matched val-only ablation** around the HPO-best patch config "
              "(identical lr 8.89e-4, wd 2.12e-3, d128/e3/pl8s8/dropout 0.1, seed 42, 70 ep / patience 18): one factor "
              "changed per run - position encoding `{abs, rope, alibi}`, coarse scales `{[[10,8]], none}`, fusion "
              "`concat` (gate was covered by HPO trials t04/t06/t07). 5 of 6 variants completed; the 6th (`abs_gate`) "
              "was killed at a shell timeout and is not reported.", ""]
    L += ["## Final runs (seeds 42/43/44, test chr9 once per run with the best-val checkpoint)", ""]
    if res["finals"]:
        L += _finals_table(res)
    else:
        L += ["(no final runs recorded yet)"]
    L += ["", "### Grouped (mean ± sd over seeds) and paired deltas", ""]
    if res["groups"]:
        L += _group_table(res)
    else:
        L += ["(no groups)"]
    L += ["", "Paired deltas are per-seed differences (model − baseline; negative = model better); 9f teacher windowed "
          "baselines are seed-42-only in multiarch_hic so their paired Δ is n=1 when applicable.", ""]
    L += ["## Benchmark (memory / throughput)", ""]
    if res.get("bench"):
        b = res["bench"]
        L += [f"Full table: `runs/archzoo/_bench/BENCH_OPT6.md` ({b.get('steps_per_worker')} timed steps per worker; "
              f"training epoch = 363 steps x batch 128 = 46,584 windows).  These are synthetic steady-state steps "
              f"(fixed tensors, no optimizer step / data loading / val pass): measured `epoch_sec_median` in the real "
              f"final runs was 14-20 s under 4-process MPS concurrency (vs 2-4 s/epoch aggregate here at 3 processes), "
              f"so the benchmark is a lower bound; peak RSS per process ~350-460 MB, MPS driver 92-187 MB.", ""]
        for g in b.get("groups", []):
            if "error" in g:
                L.append(f"- `{g['config']}` {g['device']} x{g['workers']}: ERROR {str(g['error'])[:120]}")
                continue
            L.append(f"- `{g['config']}` {g['device']} x{g['workers']} procs: {g['ms_per_step_mean']:.1f} ms/step, "
                     f"agg {g['agg_windows_per_s']:.0f} windows/s -> {g['agg_epoch_sec']:.2f} s/epoch; peak RSS sum "
                     f"{g['peak_rss_mb_sum']:.0f} MB; MPS driver {g.get('mps_driver_mb_max', 0):.0f} MB")
        L.append("")
    if res.get("smoke"):
        s = res["smoke"]
        L += ["## Invariants (`smoke_opt6.py`)", "",
              f"{s.get('n_pass')}/{s.get('n_checks')} checks passed (all_pass={s.get('all_pass')}): eval windows "
              "identical to multiarch_hic (3,310 / 2,172, same row indices, bit-identical fine/teacher/target); coarse "
              "blocks equal manual computation + mask; no cross-chromosome leakage (synthetic); teacher history exact; "
              "target-perturb Δ=0; reload Δ=0; determinism; all variants finite/normalised; RoPE & ALiBi translation "
              "invariance; ALiBi slopes geometric init; abs baseline uses learned embedding; gate all-masked finite; "
              "token geometry; plain ignores teacher input; teacher_history uses teacher + coarse. Details: "
              "`runs/archzoo/_smoke/opt6/smoke_opt6_invariants.json`.", ""]
    L += ["## Verdict", ""] + _verdict_lines(res) + [""]
    return "\n".join(L) + "\n"


def render_tables(res: Dict[str, Any]) -> List[str]:
    L: List[str] = ["## Option 6 — multi-scale windowed transformer + RoPE/ALiBi + teacher-history", "",
                    "Full report: `OPT6_MULTISCALE_REPORT.md` (design, HPO factor summary, finals, bench, invariants).", ""]
    for name, h in res["hpo"].items():
        s = h["summary"]; best = s.get("best") or {}
        L.append(f"- HPO `{name}` (val chr6 only, test never built): {s.get('n_trials')} trials; best val chr6 "
                 f"{_ft(best.get('best_val_kl'))} @ep{best.get('best_epoch')} `{json.dumps(_clean_cfg(best.get('config')))}`")
    if res["groups"]:
        L.append("")
        L += _group_table(res)
    else:
        L.append("- (no final runs)")
    L.append("")
    return L


def main() -> int:
    res = collect()
    write_json(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT6_RESULTS.json"), jsonable(res))
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT6_MULTISCALE_REPORT.md"), "w") as f:
        f.write(render_report(res))
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT6_TABLES.md"), "w") as f:
        f.write("# Option 6 — auto-generated tables\n\n" + "\n".join(render_tables(res)) + "\n")
    print("wrote OPT6_RESULTS.json, OPT6_MULTISCALE_REPORT.md, OPT6_TABLES.md; finals:", len(res["finals"]),
          "groups:", len(res["groups"]), "hpo:", list(res["hpo"].keys()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
