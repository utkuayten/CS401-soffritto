#!/usr/bin/env python
"""Aggregate multiarch_hic runs into paired tables (mean ± sd across seeds).

Reads every ``<runs_root>/<run_id>/metrics.json`` (excluding ``_smoke``/``_bench``/
``_suite_logs``), and writes:
  * ``<runs_root>/summary.json`` — all aggregates + paired deltas
  * ``<runs_root>/SUMMARY.md``   — tables:
      1. per-condition mean ± sd across seeds (val chr6 / test chr9: KL, Spearman, MAE,
         Wasserstein, KSstat; best epoch; epochs run; cap binding)
      2. paired Δ 10f − 9f (same arch/mode/seed; negative = Hi-C better)
      3. paired Δ teacher_history − plain (same arch/n_features/seed)
      4. comparison vs frozen Soffritto teacher reference (full-chromosome protocol; not
         like-for-like for windowed models — caveat printed)
      Soffritto rows show both the full-chromosome protocol metrics and the window-matched
      subset metrics (same target rows as the windowed models).

Usage::

    PYTHONPATH=repo python transofritto/multiarch_hic/summarize.py \
        --runs_root "runs/multiarch_hic" [--out_dir runs/multiarch_hic]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transofritto.multiarch_hic.paths import MULTIARCH_RUNS_DIR, TEACHER_REF_JSON

ARCH_ORDER = ["soffritto", "autoformer", "itransformer", "patchtst"]
METRICS = ["KL", "SpearmanR", "MAE", "Wasserstein", "KSstat"]


def _mean_sd(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
    vals = [float(v) for v in vals if v is not None and abs(float(v)) == abs(float(v))]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    else:
        sd = 0.0
    return m, sd


def load_runs(runs_root: str) -> List[Dict[str, Any]]:
    runs = []
    for p in sorted(glob.glob(os.path.join(runs_root, "*", "metrics.json"))):
        run_dir = os.path.dirname(p)
        rid = os.path.basename(run_dir)
        if rid.startswith("_"):
            continue
        try:
            m = json.load(open(p))
        except Exception as e:  # noqa: BLE001
            print(f"[summarize] skip unreadable {p}: {e}")
            continue
        fin = m.get("final") or {}
        if "val" not in fin or "test" not in fin:
            continue
        rec: Dict[str, Any] = {
            "run_id": rid, "arch": m.get("arch"), "n_features": int(m.get("n_features", 0)),
            "mode": m.get("mode", "plain"), "seed": int(m.get("seed", -1)),
            "cell": m.get("cell"), "val": fin["val"], "test": fin["test"],
            "best_epoch": fin.get("best_epoch"), "epochs_run": fin.get("epochs_run"),
            "cap_binding": fin.get("cap_binding"), "best_epoch_is_last": fin.get("best_epoch_is_last"),
            "reload_delta": fin.get("val_reload_check_abs_delta"),
            "duration_seconds": m.get("duration_seconds"),
        }
        if m.get("arch") == "soffritto":
            rec["val_window_matched"] = fin.get("val_window_matched")
            rec["test_window_matched"] = fin.get("test_window_matched")
        runs.append(rec)
    return runs


def _group_key(r: Dict[str, Any]) -> Tuple[str, int, str]:
    return (r["arch"], r["n_features"], "plain" if r["arch"] == "soffritto" else r["mode"])


def aggregate(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        groups[_group_key(r)].append(r)
    table = {}
    for (arch, nf, mode), rs in groups.items():
        rs = sorted(rs, key=lambda x: x["seed"])
        entry: Dict[str, Any] = {"arch": arch, "n_features": nf, "mode": mode,
                                 "n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
                                 "run_ids": [r["run_id"] for r in rs], "val": {}, "test": {}}
        for split in ("val", "test"):
            for met in METRICS:
                m, sd = _mean_sd([r[split].get(met) for r in rs])
                entry[split][met] = {"mean": m, "sd": sd}
            if arch == "soffritto":
                wm = "val_window_matched" if split == "val" else "test_window_matched"
                entry[f"{split}_window_matched"] = {}
                for met in METRICS:
                    m, sd = _mean_sd([(r.get(wm) or {}).get(met) for r in rs])
                    entry[f"{split}_window_matched"][met] = {"mean": m, "sd": sd}
        for field in ("best_epoch", "epochs_run"):
            m, sd = _mean_sd([r.get(field) for r in rs])
            entry[field] = {"mean": m, "sd": sd}
        entry["cap_binding_count"] = int(sum(bool(r.get("cap_binding")) for r in rs))
        m, sd = _mean_sd([r.get("duration_seconds") for r in rs])
        entry["duration_seconds"] = {"mean": m, "sd": sd}
        table[f"{arch}|{nf}f|{mode}"] = entry
    return table


def paired(runs: List[Dict[str, Any]], vary: str, va: Any, vb: Any,
           match_fields=("arch", "n_features", "mode", "seed")) -> Dict[str, Any]:
    """Paired deltas A - B on identical seeds, matching everything except ``vary``
    (``vary`` is 'n_features' or 'mode').  Negative delta = A better (lower KL)."""

    def norm_mode(r):
        return "plain" if r["arch"] == "soffritto" else r["mode"]

    def key(r, value=None):
        return tuple((norm_mode(r) if f == "mode" else r[f]) if f != vary else value
                     for f in match_fields)

    index: Dict[Tuple, Dict[str, Any]] = {}
    for r in runs:
        index[key(r, r[vary])] = r
    out: Dict[str, Any] = {}
    for r in runs:
        if r[vary] != va:
            continue
        rb = index.get(key(r, vb))
        if rb is None:
            continue
        if vary == "n_features":
            label = f"{r['arch']}|{norm_mode(r)}|{va}→{vb}"
            group = norm_mode(r)
        else:
            label = f"{r['arch']}|{r['n_features']}f|{va}→{vb}"
            group = f"{r['n_features']}f"
        e = out.setdefault(label, {"arch": r["arch"], "group": group, "seeds": [],
                                   "val_delta": [], "test_delta": []})
        e["seeds"].append(r["seed"])
        e["val_delta"].append(r["val"]["KL"] - rb["val"]["KL"])
        e["test_delta"].append(r["test"]["KL"] - rb["test"]["KL"])
    for e in out.values():
        for fld in ("val_delta", "test_delta"):
            m, sd = _mean_sd(e[fld])
            e[f"{fld}_mean"] = m
            e[f"{fld}_sd"] = sd
            e[f"{fld}_better_count"] = int(sum(v < 0 for v in e[fld]))
            e[f"{fld}_per_seed"] = [round(v, 6) for v in e[fld]]
        e["seeds"] = sorted(e["seeds"])
    return out


def teacher_reference(cell: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(str(TEACHER_REF_JSON)):
        return None
    try:
        d = json.load(open(str(TEACHER_REF_JSON)))
        c = d["cells"][cell]
        return {"chr6_KL": c["chroms"]["6"]["KL"], "chr9_KL": c["chroms"]["9"]["KL"],
                "chr6_SpearmanR": c["chroms"]["6"].get("SpearmanR"),
                "chr9_SpearmanR": c["chroms"]["9"].get("SpearmanR")}
    except Exception:
        return None


def _fmt_m_sd(d: Optional[Dict[str, Any]], nd: int = 5) -> str:
    if not d or d.get("mean") is None:
        return "—"
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}"


def build_summary(runs_root: str, out_dir: str, cell: str = "H1", write: bool = True) -> Dict[str, Any]:
    runs = load_runs(runs_root)
    table = aggregate(runs)
    d_hic = paired(runs, "n_features", 10, 9)
    d_teacher = paired(runs, "mode", "teacher_history", "plain")
    tref = teacher_reference(cell)
    summary = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "runs_root": os.path.abspath(runs_root), "cell": cell,
               "n_runs": len(runs), "groups": table,
               "paired_delta_10f_minus_9f": d_hic,
               "paired_delta_teacher_minus_plain": d_teacher,
               "teacher_reference": tref}
    if write:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        with open(os.path.join(out_dir, "SUMMARY.md"), "w") as f:
            f.write(render_md(summary))
    return summary


def render_md(s: Dict[str, Any]) -> str:
    L = ["# multiarch_hic — summary (paired across seeds)", "",
         f"Generated: {s['generated_at']} | cell: {s['cell']} | runs found: {s['n_runs']} | root: `{s['runs_root']}`", ""]
    t = s["teacher_reference"]
    if t:
        L += [f"Frozen H1 Soffritto teacher reference (full-chromosome forward, 9 cols): chr6 KL "
              f"**{t['chr6_KL']:.5f}** (Sp {t['chr6_SpearmanR']:.4f}) | chr9 KL **{t['chr9_KL']:.5f}** "
              f"(Sp {t['chr9_SpearmanR']:.4f}).", ""]
    L += ["## 1. Mean ± sample sd across seeds", "",
          "| arch | nf | mode | seeds | val chr6 KL | val Sp | test chr9 KL | test Sp | test MAE | test Wass | test KS | best epoch | epochs run | cap binding | s/run |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arch in ARCH_ORDER:
        for nf in (9, 10):
            for mode in ("plain", "teacher_history"):
                if arch == "soffritto" and mode == "teacher_history":
                    continue
                g = s["groups"].get(f"{arch}|{nf}f|{mode}")
                if not g:
                    continue
                ep = g["best_epoch"]["mean"]
                er = g["epochs_run"]["mean"]
                L.append(f"| {arch} | {nf} | {mode} | {g['n_seeds']} {g['seeds']} | "
                         f"{_fmt_m_sd(g['val']['KL'])} | {_fmt_m_sd(g['val']['SpearmanR'], 4)} | "
                         f"{_fmt_m_sd(g['test']['KL'])} | {_fmt_m_sd(g['test']['SpearmanR'], 4)} | "
                         f"{_fmt_m_sd(g['test']['MAE'])} | {_fmt_m_sd(g['test']['Wasserstein'], 3)} | "
                         f"{_fmt_m_sd(g['test']['KSstat'], 4)} | "
                         f"{('—' if ep is None else f'{ep:.1f}')} | {('—' if er is None else f'{er:.1f}')} | "
                         f"{g['cap_binding_count']}/{g['n_seeds']} | {_fmt_m_sd(g['duration_seconds'], 0)} |")
    # Soffritto window-matched rows
    soff = [g for k, g in s["groups"].items() if g["arch"] == "soffritto"]
    if soff:
        L += ["", "Soffritto **window-matched** metrics (rows ``[seq_len:]`` of chr6/chr9 = the exact target rows the windowed models predict):", "",
              "| nf | val chr6 KL (wm) | val Sp (wm) | test chr9 KL (wm) | test Sp (wm) |", "|---|---|---|---|---|"]
        for g in sorted(soff, key=lambda x: x["n_features"]):
            v = g.get("val_window_matched", {}); te = g.get("test_window_matched", {})
            L.append(f"| {g['n_features']} | {_fmt_m_sd(v.get('KL'))} | {_fmt_m_sd(v.get('SpearmanR'), 4)} | "
                     f"{_fmt_m_sd(te.get('KL'))} | {_fmt_m_sd(te.get('SpearmanR'), 4)} |")

    def delta_block(title: str, d: Dict[str, Any], a_name: str, b_name: str) -> List[str]:
        out = ["", f"## {title}", "",
               f"Δ = {a_name} − {b_name} (negative => {a_name} better / lower KL). Paired on identical seeds.", "",
               "| arch | group | seeds | val Δ per seed | val Δ mean ± sd | val better | test Δ per seed | test Δ mean ± sd | test better |",
               "|---|---|---|---|---|---|---|---|---|"]
        for label in sorted(d.keys()):
            e = d[label]
            out.append(f"| {e['arch']} | {e.get('group', label.split('|')[1])} | {e['seeds']} | {e['val_delta_per_seed']} | "
                       f"{e['val_delta_mean']:+.5f} ± {e['val_delta_sd']:.5f} | {e['val_delta_better_count']}/{len(e['val_delta'])} | "
                       f"{e['test_delta_per_seed']} | {e['test_delta_mean']:+.5f} ± {e['test_delta_sd']:.5f} | "
                       f"{e['test_delta_better_count']}/{len(e['test_delta'])} |")
        if len(d) == 0:
            out.append("| — | — | — | — | — | — | — | — | — |")
        return out

    L += delta_block("2. Paired Δ 10f(+HiC) − 9f (all architectures; Soffritto = full-chromosome protocol)",
                     s["paired_delta_10f_minus_9f"], "10f", "9f")
    L += delta_block("3. Paired Δ teacher_history − plain", s["paired_delta_teacher_minus_plain"], "teacher_history", "plain")
    if t:
        L += ["", "## 4. vs frozen H1 teacher (reference only — different protocol for windowed models)", "",
              "| arch | nf | mode | val chr6 KL | val / teacher chr6 | test chr9 KL | test / teacher chr9 |",
              "|---|---|---|---|---|---|---|"]
        for arch in ARCH_ORDER:
            for nf in (9, 10):
                for mode in ("plain", "teacher_history"):
                    if arch == "soffritto" and mode == "teacher_history":
                        continue
                    g = s["groups"].get(f"{arch}|{nf}f|{mode}")
                    if not g or g["val"]["KL"]["mean"] is None:
                        continue
                    vk = g["val"]["KL"]["mean"]; tk = g["test"]["KL"]["mean"]
                    L.append(f"| {arch} | {nf} | {mode} | {vk:.5f} | {vk / t['chr6_KL']:.2f}× | {tk:.5f} | {tk / t['chr9_KL']:.2f}× |")
        L += ["", "> The frozen teacher sees the whole chromosome (full-chromosome forward, 9 features, no Hi-C).",
              "> Soffritto is the only architecture evaluated on the same protocol (full chromosome); the",
              "> windowed models see 32-bin windows and predict one bin — ratios are not like-for-like.", ""]
    L += [""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_root", type=str, default=str(MULTIARCH_RUNS_DIR))
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--print", action="store_true", help="Print SUMMARY.md to stdout too")
    a = p.parse_args(argv)
    out_dir = a.out_dir or a.runs_root
    s = build_summary(a.runs_root, out_dir, cell=a.cell)
    print(f"[summarize] {s['n_runs']} runs -> {os.path.join(out_dir, 'summary.json')} + SUMMARY.md")
    if a.print:
        print(render_md(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
