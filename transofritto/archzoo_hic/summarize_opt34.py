#!/usr/bin/env python
"""Option 3 (xLSTM / mLSTM) + Option 4 (TimeMixer) — collect saved results, write reports.

Reads ONLY saved JSON files (no fabrication):
  * ``runs/archzoo/_opt34_hpo/<study>/{hpo_setup.json, trials_summary.json, trials.json}``
  * ``runs/archzoo/az_xlstm_*/metrics.json`` and ``runs/archzoo/az_timemixer_*/metrics.json``
    (final runs; ``run_id`` contains ``_S<seg>`` etc. — grouped by arch + config tag + n_features)
  * baselines: ``runs/multiarch_hic/mh_soffritto_{nf}f_plain_s{seed}/metrics.json`` (raw
    Soffritto), ``runs/archzoo/az_soffritto_ema_{nf}f_s{seed}/metrics.json`` (EMA 0.9999 arm),
    ``runs/archzoo/az_stack_conv_9f_s{seed}`` / ``az_stack_mlp_10f_s{seed}`` (Option 1 stack),
    frozen teacher reference val 0.03687 / test 0.03883.
  * benchmark ``runs/archzoo/_bench/bench_opt34.json``, smoke
    ``runs/archzoo/_smoke/opt34/smoke_opt34_invariants.json``.

Outputs:
  * ``runs/archzoo/OPT3_XLSTM_REPORT.md``
  * ``runs/archzoo/OPT4_TIMEMIXER_REPORT.md``
  * ``runs/archzoo/OPT34_RESULTS.json``
  * ``runs/archzoo/OPT34_TABLES.md``
  * ``collect()`` / ``render_tables()`` are imported by ``summarize_archzoo.py`` to append the
    Option 3/4 tables to ``TABLES.md`` and ``RESULTS.json``.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, MULTIARCH_RUNS_DIR
from transofritto.archzoo_hic.record import jsonable, write_json
from transofritto.hic_hybrid.exp import now_iso

SEEDS = (42, 43, 44)
TEACHER_REF = {"val": 0.03687, "test": 0.03883}
HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt34_hpo")
BENCH_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_bench", "bench_opt34.json")
SMOKE_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt34", "smoke_opt34_invariants.json")
ARCHS = ("xlstm", "timemixer")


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


def _clean_cfg(cfg: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Config dict as stored in trials (arch_config / lr / weight_decay only)."""
    if not isinstance(cfg, dict):
        return cfg
    return {k: cfg[k] for k in ("arch_config", "lr", "weight_decay") if k in cfg}


def _ft(v: Optional[float], nd: int = 5) -> str:
    return f"{v:.{nd}f}" if v is not None else "n/a"


def _fmt_delta(p: Optional[Dict[str, Any]]) -> str:
    if not p:
        return "n/a"
    return f"{p['mean']:+.5f} ± {p['sd']:.5f} ({p['better']}/{p['n']})"


# ---------------------------------------------------------------------------
# reference baselines
# ---------------------------------------------------------------------------
def load_baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {"raw_soffritto": {}, "ema09999": {}, "stack": {}, "teacher": TEACHER_REF}
    for nf in (9, 10):
        raw = {}
        for s in SEEDS:
            m = _load(os.path.join(str(MULTIARCH_RUNS_DIR), f"mh_soffritto_{nf}f_plain_s{s}", "metrics.json"))
            if m:
                raw[s] = {"val": float(m["final"]["val"]["KL"]), "test": float(m["final"]["test"]["KL"])}
        out["raw_soffritto"][nf] = raw
        ema = {}
        for s in SEEDS:
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_soffritto_ema_{nf}f_s{s}", "metrics.json"))
            if m and "ema0.9999" in m["final"]["arms"]:
                a = m["final"]["arms"]["ema0.9999"]
                ema[s] = {"val": float(a["best_val_kl"]), "test": float(a["test"]["KL"])}
        out["ema09999"][nf] = ema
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


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------
def collect_finals(arch: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_{arch}_*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m or m.get("val_only"):
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        if arch == "timemixer" and "_ema" in rid:
            continue                      # Option 4b TimeMixer+EMA add-on runs are reported in OPT5_BASELINES_REPORT.md
        arm = m["final"]["arms"]["raw"]
        h = m.get("history") or []
        out[rid] = {
            "run_id": rid, "arch": arch, "n_features": int(m.get("n_features", 0)),
            "hic_col": m.get("hic_col"), "seed": int(m.get("seed", 0)),
            "arch_config": m.get("arch_config") or m.get("model", {}).get("arch_hparams"),
            "tag": m.get("tag"), "lr": m.get("lr"), "weight_decay": m.get("weight_decay"),
            "params_total": m.get("model", {}).get("params_total"),
            "val_kl": float(arm["best_val_kl"]), "best_epoch": int(arm["best_epoch"]),
            "test_kl": float(arm["test"]["KL"]) if arm.get("test") else None,
            "val": arm.get("val"), "test": arm.get("test"),
            "epochs_run": int(m["final"]["epochs_run"]), "epochs_cap": int(m["final"]["epochs_cap"]),
            "cap_binding": bool(m["final"]["cap_binding"]),
            "reload_delta": arm.get("val_reload_check_abs_delta"),
            "duration_seconds": float(m.get("duration_seconds", float("nan"))),
            "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
            "peak_memory": m.get("hardware", {}).get("peak_memory"),
            "steps_per_epoch": m.get("hardware", {}).get("steps_per_epoch"),
            "history_epochs": len(h),
        }
    return out


def collect_hpo() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not os.path.isdir(HPO_ROOT):
        return out
    for d in sorted(glob.glob(os.path.join(HPO_ROOT, "*"))):
        name = os.path.basename(d)
        if name == "pilot" or not os.path.isdir(d):
            continue
        s = _load(os.path.join(d, "trials_summary.json"))
        setup = _load(os.path.join(d, "hpo_setup.json"))
        if not s:
            continue
        trials = (_load(os.path.join(d, "trials.json")) or {}).get("trials") or []
        out[name] = {"dir": d, "setup": setup, "summary": {k: v for k, v in s.items() if k != "top5"},
                     "top5": [{k: t.get(k) for k in ("run_id", "best_val_kl", "best_epoch", "epochs_run",
                                                     "cap_binding", "params_total", "config")}
                              for t in s.get("top5", [])],
                     "trials": [{k: t.get(k) for k in ("run_id", "status", "best_val_kl", "best_epoch", "epochs_run",
                                                       "cap_binding", "params_total", "epoch_sec_median", "wall_sec",
                                                       "config")} for t in trials]}
    return out


def collect() -> Dict[str, Any]:
    res: Dict[str, Any] = {"created_at": now_iso(), "teacher_ref": TEACHER_REF,
                           "baselines": load_baselines(), "hpo": collect_hpo(), "finals": {}, "groups": {}}
    for arch in ARCHS:
        res["finals"][arch] = collect_finals(arch)
    res["bench"] = _load(BENCH_JSON)
    res["smoke"] = _load(SMOKE_JSON)
    # groups: arch x config tag x nf
    base = res["baselines"]
    for arch in ARCHS:
        groups: Dict[str, Any] = {}
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for rid, r in res["finals"][arch].items():
            key = f"{arch}|{r['tag']}|{r['n_features']}f"
            buckets.setdefault(key, []).append(r)
        for key, rows in buckets.items():
            nf = rows[0]["n_features"]
            rows = sorted(rows, key=lambda x: x["seed"])
            val = mean_sd([r["val_kl"] for r in rows])
            test = mean_sd([r["test_kl"] for r in rows])
            seeds = [r["seed"] for r in rows]
            v = {r["seed"]: r["val_kl"] for r in rows}
            t = {r["seed"]: r["test_kl"] for r in rows if r["test_kl"] is not None}
            g: Dict[str, Any] = {
                "arch": arch, "tag": rows[0]["tag"], "n_features": nf, "n": len(rows), "seeds": seeds,
                "arch_config": rows[0]["arch_config"], "lr": rows[0]["lr"], "weight_decay": rows[0]["weight_decay"],
                "params_total": rows[0]["params_total"], "val": val, "test": test,
                "best_epochs": [r["best_epoch"] for r in rows], "epochs_run": [r["epochs_run"] for r in rows],
                "cap_binding": [r["cap_binding"] for r in rows],
                "epochs_cap": [r["epochs_cap"] for r in rows],
                "durations": [r["duration_seconds"] for r in rows],
                "reload_deltas": [r["reload_delta"] for r in rows],
                "run_ids": [r["run_id"] for r in rows],
                "vs_teacher": {"val": (val["mean"] - TEACHER_REF["val"]) if val["mean"] is not None else None,
                               "test": (test["mean"] - TEACHER_REF["test"]) if test["mean"] is not None else None},
                "paired": {},
            }
            for bname, bset in (("raw_soffritto", base["raw_soffritto"]), ("ema09999", base["ema09999"]),
                                ("stack", base["stack"])):
                bv = {s: b["val"] for s, b in bset.get(nf, {}).items()}
                bt = {s: b["test"] for s, b in bset.get(nf, {}).items()}
                g["paired"][bname] = {"val": paired_delta(v, bv), "test": paired_delta(t, bt),
                                      "baseline_val_mean": (float(np.mean(list(bv.values()))) if bv else None),
                                      "baseline_test_mean": (float(np.mean(list(bt.values()))) if bt else None)}
            groups[key] = g
        res["groups"][arch] = groups
    return res


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
ARCH_META = {
    "xlstm": {
        "title": "Option 3 — xLSTM (mLSTM) full-chromosome backbone",
        "report": "OPT3_XLSTM_REPORT.md",
        "impl": [
            "Faithful pure-PyTorch re-implementation of the NX-AI xLSTM **mLSTM** block stack "
            "(`repo/transofritto/archzoo_hic/xlstm_hic.py`), equations/code from Beck et al. 2024 "
            "(arXiv:2405.04517) and the official repo files `xlstm/blocks/xlstm_block.py`, "
            "`xlstm/blocks/mlstm/{layer,cell,backends}.py`, `xlstm/components/{conv,feedforward,init,linear_headwise,ln}.py`.",
            "Layer: up-projection `d -> 2*inner` (`inner = round(2.0*d)`), split `(x_mlstm, z)`; causal depthwise "
            "conv1d (k=4, SiLU); headwise block-diagonal q/k/v projections (`qkv_proj_blocksize=4`); stabilised "
            "mLSTM cell (`i~ = exp(w_i[q,k,v]+b_i)`, `f~ = sigmoid(w_f[q,k,v]+b_f)` with weights 0 / bias linspace "
            "3..6, matrix memory `C_t = f_t C_{t-1} + i_t k_t v_t^T`, normaliser `n_t`, `h_t = C_t q_t / max(|n_t^T q_t|, "
            "exp(-m_t))`, `m_t = max(log f_t + m_{t-1}, log i_t)`), multi-head (softmax-free) + MultiHeadLayerNorm "
            "(group norm, residual weight `1+w`); learnable skip `h_tilde + skip*conv_act`; `* SiLU(z)`; down-projection.",
            "Block (= official `xLSTMBlock`): `x = x + mLSTM(LN(x))`; optional `x = x + GatedFFN(LN(x))` (GELU gate, "
            "`ffn_factor` in {0, 1.3, 2.0}; official default 1.3).  Official init: small_init (proj_up/qkv), wang_init "
            "(proj_down/FFN down with num_blocks), zero LN weights, zero forget weights, linspace 3..6 forget bias, "
            "N(0,0.1) input-gate bias, ones skip.  `bias=False` in blocks (official); input embedding `Linear(nf, d)`.",
            "Recurrence evaluated with the official **chunkwise-parallel** mLSTM form (`chunkwise_simple`, NS=1 per "
            "carried chunk): within a chunk all positions in parallel (S x S gate-decay matrix), state `(C, n, m)` + "
            "3-bin causal-conv state carried across consecutive chunks of the same chromosome, reset at chromosome "
            "start; detached between chunks in training (truncated BPTT, one AdamW step per chunk), carried without "
            "detach in evaluation (full-chromosome forward with the same chunking). Verified against the official "
            "sequential recurrent step in float64 (max abs diff 6e-13) and parity vs a literal copy of the official "
            "`mLSTMLayer.forward` (max abs diff 1.8e-7).",
            "`bidirectional` option: a second mLSTM stream reads every chunk in reverse order (chunk-local bidirectional "
            "mLSTM = the mLSTM analogue of the Soffritto `nn.LSTM(bidirectional=True)` chunk protocol), states carried "
            "per stream, outputs concatenated before the linear 16-class head + LogSoftmax.",
        ],
        "hp": ["d_model", "num_blocks", "num_heads", "ffn_factor", "dropout", "chunk_len", "bidirectional"],
        "study_prefix": "xlstm",
    },
    "timemixer": {
        "title": "Option 4 — TimeMixer full-chromosome multi-scale backbone",
        "report": "OPT4_TIMEMIXER_REPORT.md",
        "impl": [
            "Faithful pure-PyTorch re-implementation of the TimeMixer encoder core (ICLR 2024, `kwuking/TimeMixer`, "
            "`models/TimeMixer.py`, `channel_independence=0` path) adapted to per-bin 16-class labeling "
            "(`repo/transofritto/archzoo_hic/timemixer_hic.py`).",
            "Multi-scale inputs: repeated average pooling (kernel = stride = `downsample_window` = 2) -> lengths "
            "`seg_len // 2^i`; per-scale linear embedding (`DataEmbedding_wo_pos` = Linear(C -> d_model)).",
            "`e_layers` Past-Decomposable-Mixing blocks: moving-average decomposition (replicate boundary padding, odd "
            "`moving_avg` kernel) into seasonal = x - trend and trend; cross-layer MLP (d -> d_ff -> d, GELU) on both; "
            "bottom-up **season** mixing (`MultiScaleSeasonMixing`: Linear(L_i -> L_{i+1}) -> GELU -> Linear over the "
            "time axis, added to the next coarser scale); top-down **trend** mixing (`MultiScaleTrendMixing`: Linear("
            "L_{i+1} -> L_i) -> GELU -> Linear, added to the next finer scale); out_i = mixed season_i + mixed trend_i "
            "(official ci=0 path; `residual=True` adds the official ci=1 residual `ori + out_cross_layer(out)`; "
            "`layer_norm=True` enables the official block's (otherwise unused) input LayerNorm).",
            "Per-bin output: head_mode `sum` = official multi-predictor-mixing analogue: one Linear(d -> 16) head per "
            "scale, coarser-scale logits nearest-upsampled to the bin grid and summed, then LogSoftmax; `finest` = "
            "head on the scale-0 representation only.",
            "Variable-length chromosomes: the time-mixing linear layers have fixed S-dependent shapes, so the model runs "
            "on `seg_len`-bin segments (official TimeMixer is a fixed-seq_len forecaster).  Evaluation covers every bin "
            "exactly once: non-overlapping tiles of `seg_len`, last tile right-aligned to the chromosome end, only "
            "uncovered bins kept (L < seg_len: zero-pad + first L bins).  Training: `round(L/seg_len)` random crops "
            "per chromosome per epoch, shuffled into batches of `batch_size` segments; short chromosomes zero-padded "
            "and masked out of the loss (masked batchmean KL = mean per-row KL over valid bins). Parity vs a literal "
            "copy of the official `PastDecomposableMixing` (ci=0): max abs diff 0.0.",
        ],
        "hp": ["d_model", "e_layers", "n_scales", "moving_avg", "seg_len", "d_ff_factor", "head_mode", "residual", "dropout"],
        "study_prefix": "timemixer",
    },
}


def _group_table(res: Dict[str, Any], arch: str) -> List[str]:
    L = ["| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher "
         "| paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 "
         "| paired Δ val vs stack | paired Δ test vs stack |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in res["groups"][arch].items():
        p = g["paired"]
        L.append(f"| {g['tag']} | {g['n_features']}f | {g['n']} | {_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | "
                 f"{_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | {g['vs_teacher']['val']:+.5f} | "
                 f"{g['vs_teacher']['test']:+.5f} | {_fmt_delta(p['raw_soffritto']['val'])} | {_fmt_delta(p['raw_soffritto']['test'])} | "
                 f"{_fmt_delta(p['ema09999']['val'])} | {_fmt_delta(p['ema09999']['test'])} | {_fmt_delta(p['stack']['val'])} | "
                 f"{_fmt_delta(p['stack']['test'])} |")
    return L


def _finals_table(res: Dict[str, Any], arch: str) -> List[str]:
    L = ["| run_id | nf | seed | val KL | test KL | val Sp | test Sp | best ep | epochs run / cap | cap binding | dur s | ep s (med) | params | reload Δ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(res["finals"][arch].items()):
        v = r["val"] or {}
        t = r["test"] or {}
        L.append(f"| {rid} | {r['n_features']}f | {r['seed']} | {r['val_kl']:.5f} | {_ft(r['test_kl'])} | "
                 f"{_ft(v.get('SpearmanR'), 4)} | {_ft(t.get('SpearmanR'), 4)} | {r['best_epoch']} | {r['epochs_run']} / {r['epochs_cap']} | "
                 f"{r['cap_binding']} | {r['duration_seconds']:.0f} | {_ft(r['epoch_sec_median'], 2)} | {r['params_total']:,} | "
                 f"{r['reload_delta']:.1e} |" if r["reload_delta"] is not None else
                 f"| {rid} | {r['n_features']}f | {r['seed']} | {r['val_kl']:.5f} | {_ft(r['test_kl'])} | "
                 f"{_ft(v.get('SpearmanR'), 4)} | {_ft(t.get('SpearmanR'), 4)} | {r['best_epoch']} | {r['epochs_run']} / {r['epochs_cap']} | "
                 f"{r['cap_binding']} | {r['duration_seconds']:.0f} | {_ft(r['epoch_sec_median'], 2)} | {r['params_total']:,} | n/a |")
    return L


def _hpo_table(res: Dict[str, Any], arch: str) -> List[str]:
    L: List[str] = []
    prefix = ARCH_META[arch]["study_prefix"]
    for name, h in res["hpo"].items():
        if not name.startswith(prefix):
            continue
        s = h["summary"]
        best = s.get("best") or ((s.get("top5") or [{}])[0]) or {}
        sk = h.get("setup") or {}
        # older summary files may lack 'best' / 'states' — fall back to top5 / n_complete
        if best and "best_val_kl" not in best and best.get("value") is not None:
            best = dict(best, best_val_kl=best.get("value"))
        if sk.get("mode") == "fixed_configs" or "states" not in s:
            tline = (f"fixed-config confirmation study ({s.get('n_trials')} configs, {s.get('n_complete')} completed) "
                     if sk.get("mode") == "fixed_configs" else
                     f"trials: {s.get('n_trials')} (complete {s.get('n_complete')}, pruned {s.get('n_pruned')}, fail {s.get('n_fail')})")
        else:
            st = s.get("states") or {}
            tline = (f"trials: {s.get('n_trials')} (complete {st.get('COMPLETE')}, pruned {st.get('PRUNED')}, "
                     f"fail {st.get('FAIL')})")
        if best and best.get("run_id") and "best_val_kl" not in best:
            # fixed-mode summaries without 'best': top5[0] has best_val_kl
            best = s.get("top5", [{}])[0]
        L += [f"### HPO study `{name}` (val chr6 only; test chr9 never built)", "",
              f"- {tline}; epoch cap {sk.get('epochs_cap', 'n/a')} / patience {sk.get('patience', 'n/a')}; "
              f"device {sk.get('device', 'n/a')} ({sk.get('workers', 'n/a')} workers); search space: `{json.dumps(sk.get('search_space'))}`",
              f"- best: val chr6 **{_ft(best.get('best_val_kl'))}** @ep{best.get('best_epoch')} "
              f"({best.get('epochs_run')} ep, cap binding {best.get('cap_binding')}) `{json.dumps(_clean_cfg(best.get('config')))}`", ""]
        top = h.get("top5") or []
        if top:
            L += ["| rank | run_id | val chr6 KL | best ep | epochs | cap | params | lr | wd | arch_config |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for i, t in enumerate(top, 1):
                cfg = t.get("config") or {}
                L.append(f"| {i} | {t.get('run_id')} | {_ft(t.get('best_val_kl'))} | {t.get('best_epoch')} | {t.get('epochs_run')} | "
                         f"{t.get('cap_binding')} | {t.get('params_total')} | {cfg.get('lr', 0):.2e} | {cfg.get('weight_decay', 0):.2e} | "
                         f"`{json.dumps(cfg.get('arch_config'))}` |")
            L.append("")
    if not L:
        L = ["(no HPO study recorded yet)", ""]
    return L


def render_report(res: Dict[str, Any], arch: str) -> str:
    meta = ARCH_META[arch]
    b = res["baselines"]
    L: List[str] = [f"# {meta['title']}", "",
                    f"Generated {res['created_at']} by `repo/transofritto/archzoo_hic/summarize_opt34.py` from saved metrics/trials JSONs "
                    "(no fabricated numbers).", ""]
    L += ["## Implementation", ""] + [f"- {x}" for x in meta["impl"]] + [""]
    # search space
    studies = [n for n in res["hpo"] if n.startswith(meta["study_prefix"])]
    if studies:
        sk = res["hpo"][studies[0]].get("setup") or {}
        L += ["## Tuning search space (val chr6 only)", "",
              f"`{json.dumps(sk.get('search_space'))}`", "",
              f"Objective: {sk.get('objective')}; optimizer {sk.get('optimizer')}; data {json.dumps(sk.get('data'))}", ""]
    L += ["## HPO trials (val chr6 only — test chr9 never built or evaluated during HPO)", ""]
    L += _hpo_table(res, arch)
    L += ["## Final runs (seeds 42/43/44; test chr9 evaluated ONCE per run with the best-val checkpoint)", ""]
    if res["finals"][arch]:
        L += _finals_table(res, arch)
    else:
        L += ["(no final runs recorded yet)"]
    L += ["", "### Grouped (mean ± sd over seeds) and paired deltas", ""]
    if res["groups"][arch]:
        L += _group_table(res, arch)
    else:
        L += ["(no groups)"]
    L += ["", "Reference rows (same protocol, seeds 42/43/44):", "",
          f"- frozen Soffritto teacher: val chr6 {TEACHER_REF['val']:.5f} / test chr9 {TEACHER_REF['test']:.5f}",
          f"- raw Soffritto BiLSTM 9f: val {_ft(np.mean([v['val'] for v in b['raw_soffritto'][9].values()]))} / "
          f"test {_ft(np.mean([v['test'] for v in b['raw_soffritto'][9].values()]))}; 10f: val "
          f"{_ft(np.mean([v['val'] for v in b['raw_soffritto'][10].values()]))} / test "
          f"{_ft(np.mean([v['test'] for v in b['raw_soffritto'][10].values()]))}",
          f"- Soffritto + EMA0.9999 9f: val {_ft(np.mean([v['val'] for v in b['ema09999'][9].values()]))} / "
          f"test {_ft(np.mean([v['test'] for v in b['ema09999'][9].values()]))}; 10f: val "
          f"{_ft(np.mean([v['val'] for v in b['ema09999'][10].values()]))} / test "
          f"{_ft(np.mean([v['test'] for v in b['ema09999'][10].values()]))}",
          f"- Option 1 stack residual 9f (conv 64/3): val {_ft(np.mean([v['val'] for v in b['stack'][9].values()]))} / "
          f"test {_ft(np.mean([v['test'] for v in b['stack'][9].values()]))}; 10f (mlp 256/1): val "
          f"{_ft(np.mean([v['val'] for v in b['stack'][10].values()]))} / test "
          f"{_ft(np.mean([v['test'] for v in b['stack'][10].values()]))}", ""]
    # bench
    if res.get("bench"):
        L += ["## Benchmark (memory / throughput)", "",
              f"Full table: `runs/archzoo/_bench/BENCH_OPT34.md` (steps per worker: {res['bench'].get('steps_per_worker')}; "
              f"training epoch = {res['bench'].get('train_bins')} bins).", ""]
        for g in res["bench"].get("groups", []):
            if g.get("arch") != arch or "error" in g:
                continue
            L.append(f"- `{g['config']}` {g['device']} x{g['workers']} procs"
                     + (f" (threads {g.get('cpu_threads')})" if g.get("cpu_threads") else "")
                     + f": {g['ms_per_step_mean']:.1f} ms/step, agg {g['agg_bins_per_s']:.0f} bins/s -> {g['agg_epoch_sec']:.2f} s/epoch; "
                       f"peak RSS sum {g['peak_rss_mb_sum']:.0f} MB; MPS driver {g.get('mps_driver_mb_max', 0):.0f} MB")
        L.append("")
    if res.get("smoke"):
        s = res["smoke"]
        L += ["## Invariants (`smoke_opt34.py`)", "", f"{s.get('n_pass')}/{s.get('n_checks')} checks passed "
              f"(all_pass={s.get('all_pass')}); details in `runs/archzoo/_smoke/opt34/smoke_opt34_invariants.json`.", ""]
    # verdict
    L += ["## Verdict", ""] + _verdict_lines(res, arch) + [""]
    return "\n".join(L) + "\n"


def _verdict_lines(res: Dict[str, Any], arch: str) -> List[str]:
    out: List[str] = []
    b = res["baselines"]
    groups = res["groups"][arch]
    if not groups:
        return ["(no final runs yet)"]
    refs = {
        "raw_soffritto": {nf: (float(np.mean([v["val"] for v in b["raw_soffritto"][nf].values()])),
                               float(np.mean([v["test"] for v in b["raw_soffritto"][nf].values()]))) for nf in (9, 10)},
        "ema09999": {nf: (float(np.mean([v["val"] for v in b["ema09999"][nf].values()])),
                          float(np.mean([v["test"] for v in b["ema09999"][nf].values()]))) for nf in (9, 10)},
        "stack": {nf: (float(np.mean([v["val"] for v in b["stack"][nf].values()])),
                       float(np.mean([v["test"] for v in b["stack"][nf].values()]))) for nf in (9, 10)},
    }
    for key, g in groups.items():
        nf = g["n_features"]
        vm, tm = g["val"]["mean"], g["test"]["mean"]
        out.append(f"- `{g['tag']}` {nf}f: val {_ft(vm)} ± {_ft(g['val']['sd'])}, test {_ft(tm)} ± {_ft(g['test']['sd'])} "
                   f"(n={g['n']}). vs teacher ({TEACHER_REF['val']:.5f}/{TEACHER_REF['test']:.5f}): "
                   f"{vm - TEACHER_REF['val']:+.5f} / {tm - TEACHER_REF['test']:+.5f}; vs raw Soffritto same nf "
                   f"({refs['raw_soffritto'][nf][0]:.5f}/{refs['raw_soffritto'][nf][1]:.5f}): "
                   f"{vm - refs['raw_soffritto'][nf][0]:+.5f} / {tm - refs['raw_soffritto'][nf][1]:+.5f}; vs EMA0.9999 "
                   f"({refs['ema09999'][nf][0]:.5f}/{refs['ema09999'][nf][1]:.5f}): "
                   f"{vm - refs['ema09999'][nf][0]:+.5f} / {tm - refs['ema09999'][nf][1]:+.5f}; vs stack "
                   f"({refs['stack'][nf][0]:.5f}/{refs['stack'][nf][1]:.5f}): "
                   f"{vm - refs['stack'][nf][0]:+.5f} / {tm - refs['stack'][nf][1]:+.5f}.")
        p = g["paired"]["raw_soffritto"]
        if p["val"]:
            out.append(f"  - paired vs raw Soffritto (same nf): val Δ {_fmt_delta(p['val'])}, test Δ {_fmt_delta(p['test'])}; "
                       f"paired vs stack: val Δ {_fmt_delta(g['paired']['stack']['val'])}, test Δ {_fmt_delta(g['paired']['stack']['test'])}.")
    return out


def render_tables(res: Dict[str, Any]) -> List[str]:
    L: List[str] = ["## Option 3 — xLSTM (mLSTM) full-chromosome backbone", ""]
    for arch in ("xlstm", "timemixer"):
        if arch == "timemixer":
            L += ["", "## Option 4 — TimeMixer full-chromosome multi-scale backbone", ""]
        L += [f"Reports: `OPT3_XLSTM_REPORT.md` / `OPT4_TIMEMIXER_REPORT.md`; HPO & run details there.", ""]
        for name, h in res["hpo"].items():
            if not name.startswith(ARCH_META[arch]["study_prefix"]):
                continue
            s = h["summary"]; best = s.get("best") or {}
            L.append(f"- HPO `{name}` (val chr6 only, test never built): {s.get('n_trials')} trials; best val chr6 "
                     f"{_ft(best.get('best_val_kl'))} @ep{best.get('best_epoch')} `{json.dumps(_clean_cfg(best.get('config')))}`")
        if res["groups"][arch]:
            L.append("")
            L += _group_table(res, arch)
        else:
            L.append("- (no final runs)")
        L.append("")
    return L


def main() -> int:
    res = collect()
    write_json(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT34_RESULTS.json"), jsonable(res))
    for arch in ARCHS:
        with open(os.path.join(str(ARCHZOO_RUNS_DIR), ARCH_META[arch]["report"]), "w") as f:
            f.write(render_report(res, arch))
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT34_TABLES.md"), "w") as f:
        f.write("# Option 3/4 — auto-generated tables\n\n" + "\n".join(render_tables(res)) + "\n")
    print("wrote OPT34_RESULTS.json, OPT3_XLSTM_REPORT.md, OPT4_TIMEMIXER_REPORT.md, OPT34_TABLES.md; "
          f"finals xlstm={len(res['finals']['xlstm'])} timemixer={len(res['finals']['timemixer'])}; hpo studies={list(res['hpo'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
