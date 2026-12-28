#!/usr/bin/env python
"""Option 5 (ModernTCN / TSMixer / DLinear) + Option 4b TimeMixer+EMA0.9999 add-on — collect
saved results and write ``runs/archzoo/OPT5_BASELINES_REPORT.md`` (+ OPT5_RESULTS.json).

Reads ONLY saved JSON files (no fabrication):
  * ``runs/archzoo/_opt5_hpo/<study>/{hpo_setup.json, trials_summary.json, trials.json}``
  * ``runs/archzoo/az_{moderntcn,tsmixer,dlinear}_*/metrics.json`` (final runs, arms.raw)
  * ``runs/archzoo/az_timemixer_ema_*_s*/metrics.json`` (Option 4b: arms.raw + arms.ema0.9999)
  * baselines: multiarch raw Soffritto, archzoo EMA0.9999 / stack, TimeMixer finals
    (``az_timemixer_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1_{nf}f_s*``), teacher ref
  * benchmark ``_bench/bench_opt5.json``, smoke ``_smoke/opt5/smoke_opt5_invariants.json``.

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
HPO_ROOT = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt5_hpo")
BENCH_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_bench", "bench_opt5.json")
SMOKE_JSON = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt5", "smoke_opt5_invariants.json")
ARCHS = ("moderntcn", "tsmixer", "dlinear")
TM_TAG = "d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1"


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


def load_baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {"raw_soffritto": {}, "ema09999": {}, "stack": {}, "timemixer": {}, "teacher": TEACHER_REF}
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
        tm = {}
        for s in SEEDS:
            m = _load(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_timemixer_{TM_TAG}_{nf}f_s{s}", "metrics.json"))
            if m:
                a = m["final"]["arms"]["raw"]
                tm[s] = {"val": float(a["best_val_kl"]), "test": float(a["test"]["KL"])}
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


def collect_finals(arch: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), f"az_{arch}_*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m or m.get("val_only"):
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        if arch == "timemixer" and "_ema" not in rid:
            continue
        arms = m["final"].get("arms") or {}
        if "raw" not in arms:
            continue
        a = arms["raw"]
        h = m.get("history") or []
        out[rid] = {
            "run_id": rid, "arch": arch, "n_features": int(m.get("n_features", 0)),
            "hic_col": m.get("hic_col"), "seed": int(m.get("seed", 0)),
            "arch_config": m.get("arch_config") or m.get("model", {}).get("arch_hparams"),
            "tag": m.get("tag"), "lr": m.get("lr"), "weight_decay": m.get("weight_decay"),
            "params_total": m.get("model", {}).get("params_total"),
            "val_kl": float(a["best_val_kl"]), "best_epoch": int(a["best_epoch"]),
            "test_kl": float(a["test"]["KL"]) if a.get("test") else None,
            "val": a.get("val"), "test": a.get("test"),
            "epochs_run": int(m["final"]["epochs_run"]), "epochs_cap": int(m["final"]["epochs_cap"]),
            "cap_binding": bool(m["final"]["cap_binding"]),
            "reload_delta": a.get("val_reload_check_abs_delta"),
            "duration_seconds": float(m.get("duration_seconds", float("nan"))),
            "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
            "peak_memory": m.get("hardware", {}).get("peak_memory"),
            "steps_per_epoch": m.get("hardware", {}).get("steps_per_epoch"),
            "history_epochs": len(h),
        }
    return out


def collect_tm_ema() -> Dict[str, Any]:
    """Option 4b: TimeMixer + EMA add-on runs (raw arm + one EMA arm per run)."""
    out: Dict[str, Any] = {"runs": {}, "groups": {}, "val_sweep": {}}
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "az_timemixer_ema*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m or m.get("val_only"):
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        arms = m["final"].get("arms") or {}
        ema_arms = [a for a in arms if a.startswith("ema")]
        if "raw" not in arms or not ema_arms:
            continue
        ema_arm = ema_arms[0]
        row = {"run_id": rid, "n_features": int(m.get("n_features", 0)), "seed": int(m.get("seed", 0)),
               "arch_config": m.get("arch_config"), "lr": m.get("lr"), "weight_decay": m.get("weight_decay"),
               "params_total": m.get("model", {}).get("params_total"), "ema_arm": ema_arm,
               "epochs_run": int(m["final"]["epochs_run"]), "epochs_cap": int(m["final"]["epochs_cap"]),
               "cap_binding": bool(m["final"]["cap_binding"]),
               "duration_seconds": float(m.get("duration_seconds", float("nan"))),
               "epoch_sec_median": m.get("hardware", {}).get("epoch_sec_median"),
               "peak_memory": m.get("hardware", {}).get("peak_memory"), "arms": {}}
        for arm in ("raw", ema_arm):
            a = arms[arm]
            row["arms"][arm] = {"val_kl": float(a["best_val_kl"]), "best_epoch": int(a["best_epoch"]),
                                "test_kl": (float(a["test"]["KL"]) if a.get("test") else None),
                                "val": a.get("val"), "test": a.get("test"),
                                "reload_delta": a.get("val_reload_check_abs_delta")}
        out["runs"][rid] = row
        buckets.setdefault(f"{ema_arm}|{row['n_features']}f", []).append(row)
    b = load_baselines()
    for key, rows in buckets.items():
        ema_arm = rows[0]["ema_arm"]
        nf = rows[0]["n_features"]
        rows = sorted(rows, key=lambda r: r["seed"])
        g: Dict[str, Any] = {"n_features": nf, "n": len(rows), "seeds": [r["seed"] for r in rows],
                             "ema_arm": ema_arm, "arms": {}}
        for arm in ("raw", ema_arm):
            v = {r["seed"]: r["arms"][arm]["val_kl"] for r in rows}
            t = {r["seed"]: r["arms"][arm]["test_kl"] for r in rows if r["arms"][arm]["test_kl"] is not None}
            arm_g: Dict[str, Any] = {"val": mean_sd(list(v.values())), "test": mean_sd(list(t.values())),
                                     "best_epochs": [r["arms"][arm]["best_epoch"] for r in rows],
                                     "paired": {}}
            for bname, bset in (("raw_soffritto", b["raw_soffritto"]), ("ema09999_soffritto", b["ema09999"]),
                                ("stack", b["stack"]), ("timemixer_raw", b["timemixer"])):
                bv = {s: x["val"] for s, x in bset[nf].items()}
                bt = {s: x["test"] for s, x in bset[nf].items()}
                arm_g["paired"][bname] = {"val": paired_delta(v, bv), "test": paired_delta(t, bt)}
            g["arms"][arm] = arm_g
        g["paired_ema_minus_raw"] = {
            "val": paired_delta({r["seed"]: r["arms"][ema_arm]["val_kl"] for r in rows},
                                {r["seed"]: r["arms"]["raw"]["val_kl"] for r in rows}),
            "test": paired_delta({r["seed"]: r["arms"][ema_arm]["test_kl"] for r in rows},
                                 {r["seed"]: r["arms"]["raw"]["test_kl"] for r in rows})}
        out["groups"][key] = g
    # val-only decay sweep runs (val chr6 only, single seed) for reference
    for mp in sorted(glob.glob(os.path.join(str(ARCHZOO_RUNS_DIR), "_opt5_hpo", "timemixer_ema_tune", "*", "metrics.json"))):
        m = _load(mp)
        if not m or "final" not in m:
            continue
        rid = m.get("run_id") or os.path.basename(os.path.dirname(mp))
        arms = m["final"].get("arms") or {}
        ema_arms = [a for a in arms if a.startswith("ema")]
        if "raw" not in arms or not ema_arms:
            continue
        out["val_sweep"][rid] = {"ema_arm": ema_arms[0], "raw_val": float(arms["raw"]["best_val_kl"]),
                                 "raw_best_epoch": int(arms["raw"]["best_epoch"]),
                                 "ema_val": float(arms[ema_arms[0]]["best_val_kl"]),
                                 "ema_best_epoch": int(arms[ema_arms[0]]["best_epoch"]),
                                 "epochs_run": int(m["final"]["epochs_run"]), "seed": int(m.get("seed", 0)),
                                 "n_features": int(m.get("n_features", 0))}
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
                     "trials": [{k: t.get(k) for k in ("run_id", "status", "best_val_kl", "best_epoch", "epochs_run",
                                                       "cap_binding", "params_total", "epoch_sec_median", "wall_sec",
                                                       "config")} for t in trials]}
    return out


def collect() -> Dict[str, Any]:
    res: Dict[str, Any] = {"created_at": now_iso(), "teacher_ref": TEACHER_REF,
                           "baselines": load_baselines(), "hpo": collect_hpo(), "finals": {}, "groups": {},
                           "tm_ema": collect_tm_ema()}
    for arch in ARCHS:
        res["finals"][arch] = collect_finals(arch)
    res["bench"] = _load(BENCH_JSON)
    res["smoke"] = _load(SMOKE_JSON)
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
            v = {r["seed"]: r["val_kl"] for r in rows}
            t = {r["seed"]: r["test_kl"] for r in rows if r["test_kl"] is not None}
            g: Dict[str, Any] = {
                "arch": arch, "tag": rows[0]["tag"], "n_features": nf, "n": len(rows),
                "seeds": [r["seed"] for r in rows], "arch_config": rows[0]["arch_config"],
                "lr": rows[0]["lr"], "weight_decay": rows[0]["weight_decay"],
                "params_total": rows[0]["params_total"], "val": val, "test": test,
                "best_epochs": [r["best_epoch"] for r in rows], "epochs_run": [r["epochs_run"] for r in rows],
                "cap_binding": [r["cap_binding"] for r in rows], "epochs_cap": [r["epochs_cap"] for r in rows],
                "durations": [r["duration_seconds"] for r in rows],
                "reload_deltas": [r["reload_delta"] for r in rows],
                "run_ids": [r["run_id"] for r in rows],
                "vs_teacher": {"val": (val["mean"] - TEACHER_REF["val"]) if val["mean"] is not None else None,
                               "test": (test["mean"] - TEACHER_REF["test"]) if test["mean"] is not None else None},
                "paired": {},
            }
            for bname, bset in (("raw_soffritto", base["raw_soffritto"]), ("ema09999", base["ema09999"]),
                                ("stack", base["stack"]), ("timemixer", base["timemixer"])):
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
    "moderntcn": {
        "title": "Option 5a — ModernTCN full-chromosome baseline",
        "impl": [
            "Pure-PyTorch adaptation of ModernTCN (ICLR 2024, `luodhhh/ModernTCN`: `ModernTCN-Long-term-forecasting/models/"
            "ModernTCN.py` + `ModernTCN_Layer.py`) in `repo/transofritto/archzoo_hic/moderntcn_hic.py`.",
            "Kept reference structure: per-variate stem `Conv1d(1, dims[0], patch_size)` + BatchNorm; inter-stage "
            "downsampling `BatchNorm1d + Conv1d(dims[i] -> dims[i+1], stride=downsample_ratio)` with replicate last-value "
            "padding; `Stage` = `num_blocks[i]` `Block`s = `ReparamLargeKernelConv` (two-branch large-kernel + small-kernel "
            "depthwise conv, groups=nvars*dmodel, each conv+BN) -> BatchNorm1d(dmodel) -> conv-FFN1 (per-variate, groups=nvars, "
            "1x1 conv dmodel->dff, GELU, dff->dmodel, dropout) -> conv-FFN2 (cross-variate, groups=dmodel after transposing "
            "variates/dims) + residual; official multi-scale fusing (1x1 `lat_layer` -> k=3 `smooth_layer` -> projected to "
            "`align_dim=dims[-1]` -> repeated `ConvTranspose1d(stride=downsample_ratio)+BN` upsampling to the bin grid -> "
            "summed over stages).",
            "Adaptations for per-bin 16-class labeling (documented deviations): **dense stem** (`patch_stride=1`, "
            "`padding='same'`, kernel `patch_size`) so the output stays at bin resolution; **per-bin head** `Linear(nvars*"
            "align_dim -> 16)` shared across positions + LogSoftmax (replaces the forecasting `Flatten_Head`); RevIN not "
            "used (de-normalising class probabilities is undefined; inputs are train-z-scored); no time covariates (`te`).",
            "Variable chromosome lengths: fully convolutional -> **one full-chromosome forward per training step** (batch 1, "
            "no padding, no tiling, no boundary artefacts; shuffled chromosome order per epoch, 22 steps/epoch); evaluation "
            "= one forward per chromosome. Optional `forward(x, valid_mask)` zero-fills padded log-probs for padded batches; "
            "no recurrence/state -> no cross-chromosome information.",
        ],
        "hp": ["dims", "num_blocks", "large_size", "ffn_ratio", "patch_size", "dropout"],
    },
    "tsmixer": {
        "title": "Option 5b — TSMixer all-MLP baseline",
        "impl": [
            "Pure-PyTorch adaptation of the TSMixer all-MLP block structure (Chen et al. 2023; TSLib reference "
            "`thuml/Time-Series-Library/models/TSMixer.py` `ResBlock`) in `repo/transofritto/archzoo_hic/tsmixer_hic.py`: "
            "each block = time-mixing MLP (`Linear(L -> d_model) -> ReLU -> Linear(d_model -> L) -> Dropout`, shared over "
            "channels) with residual + feature-mixing MLP (`Linear(C -> d_model) -> ReLU -> Linear(d_model -> C) -> Dropout`, "
            "shared over time) with residual; `e_layers` blocks.",
            "Options: `norm` = `none` (TSLib ResBlock) or `layer` (pre-LayerNorm over the time / feature axis before each "
            "mixing MLP, the original TSMixer normalisation); `dropout`; `d_model`; `e_layers`; tile length `seg_len`.",
            "Per-bin head: shared per-position `Linear(C -> 16)` + LogSoftmax (documented deviation: the official "
            "`projection = Linear(seq_len -> pred_len)` forecasting head is replaced).",
            "Fixed tile length `seg_len` (time-mixing weights are L-shaped): training on random crops of `seg_len` bins "
            "(chromosomes shorter than `seg_len` zero-padded, padded rows masked out of the loss; `round(L/seg_len)` crops "
            "per chromosome per epoch, batches of 8 segments), evaluation with exact full coverage (non-overlapping tiles, "
            "last tile right-aligned, only uncovered bins kept) - same coverage kernel as TimeMixer. No attention/state; no "
            "cross-chromosome information.",
        ],
        "hp": ["seg_len", "d_model", "e_layers", "dropout", "norm"],
    },
    "dlinear": {
        "title": "Option 5c — DLinear-style decomposition-linear baseline",
        "impl": [
            "Pure-PyTorch adaptation of DLinear (Zeng et al. 2023; references TSLib `models/DLinear.py` and this repo's "
            "`PatchTST/PatchTST_supervised/models/DLinear.py`) in `repo/transofritto/archzoo_hic/dlinear_hic.py`.",
            "Decomposition: replicate-pad moving average (`nn.AvgPool1d(kernel=K, stride=1)`, exact official `moving_avg`) "
            "-> `trend`, `seasonal = x - trend`; temporal linear maps `Linear(seg_len -> seg_len)` applied per channel on the "
            "seasonal and trend branches (shared across channels `individual=False` or one map per channel "
            "`individual=True`); `x_out = seasonal_out + trend_out`; per-bin head `Linear(C -> 16)` + LogSoftmax.",
            "Documented deviation from forecast DLinear: the official temporal maps go `seq_len -> pred_len`; for per-bin "
            "labeling they are `L -> L` filters (one output per input bin) and the head maps the C-channel output to 16 "
            "class log-probs at each bin. `seg_len` is therefore the linear filter's context length (tuned 128/256/512).",
            "Fixed tile length `seg_len`: trained on random crops, evaluated with exact non-overlapping tiling (last tile "
            "right-aligned; chromosomes shorter than `seg_len` zero-padded). Linear in the inputs except decomposition + "
            "softmax; no state; no cross-chromosome information.",
        ],
        "hp": ["seg_len", "moving_avg", "individual"],
    },
}


def _group_table(res: Dict[str, Any], arch: str) -> List[str]:
    L = ["| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher "
         "| paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 "
         "| paired Δ val vs stack | paired Δ test vs stack | paired Δ val vs TimeMixer | paired Δ test vs TimeMixer |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in res["groups"][arch].items():
        p = g["paired"]
        L.append(f"| {g['tag']} | {g['n_features']}f | {g['n']} | {_ft(g['val']['mean'])} ± {_ft(g['val']['sd'])} | "
                 f"{_ft(g['test']['mean'])} ± {_ft(g['test']['sd'])} | {g['vs_teacher']['val']:+.5f} | "
                 f"{g['vs_teacher']['test']:+.5f} | {_fmt_delta(p['raw_soffritto']['val'])} | {_fmt_delta(p['raw_soffritto']['test'])} | "
                 f"{_fmt_delta(p['ema09999']['val'])} | {_fmt_delta(p['ema09999']['test'])} | {_fmt_delta(p['stack']['val'])} | "
                 f"{_fmt_delta(p['stack']['test'])} | {_fmt_delta(p['timemixer']['val'])} | {_fmt_delta(p['timemixer']['test'])} |")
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
                 f"{_ft(r['reload_delta'], 1) if r['reload_delta'] is not None else 'n/a'} |")
    return L


def _hpo_table(res: Dict[str, Any], arch: str) -> List[str]:
    L: List[str] = []
    for name, h in res["hpo"].items():
        if not name.startswith(f"opt5_{arch}"):
            continue
        s = h["summary"]; sk = h.get("setup") or {}
        best = s.get("best") or {}
        st = s.get("states") or {}
        L += [f"### HPO study `{name}` (val chr6 only; test chr9 never built)", "",
              f"- trials: {s.get('n_trials')} (complete {st.get('COMPLETE')}, pruned {st.get('PRUNED')}, fail {st.get('FAIL')}); "
              f"completed trial runs {s.get('n_completed_trial_runs')}; epoch cap {sk.get('epochs_cap', 'n/a')} / patience "
              f"{sk.get('patience', 'n/a')}; device {sk.get('device', 'n/a')} ({sk.get('workers', 'n/a')} workers); "
              f"search space: `{json.dumps(sk.get('search_space'))}`",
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
    if not L:
        L = ["(no HPO study recorded yet)", ""]
    return L


def _tm_ema_lines(res: Dict[str, Any]) -> List[str]:
    tm = res["tm_ema"]
    L: List[str] = ["## Option 4b / 5 add-on — TimeMixer + EMA", ""]
    if not tm["runs"]:
        return L + ["(no TimeMixer+EMA runs recorded yet)", ""]
    L += ["Best TimeMixer config from `OPT4_TIMEMIXER_REPORT.md` (`d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1`, lr 1.8e-3, "
          "wd 9.39e-2), same trainer (`train_fullchrom_seq.py --ema_decay d --ema_warmup_epochs 1`). Raw and EMA each keep "
          "their own best-val chr6 checkpoint; early stopping driven by the raw arm; test chr9 evaluated once per arm at "
          "the end. Honest protocol unchanged. **Decay scaling finding:** a literal per-optimizer-step `EMA 0.9999` (the "
          "Soffritto value) has a 10,000-step time constant; TimeMixer's tiled trainer takes only 12 optimizer steps per "
          "epoch (+ val pass ~9 s/epoch), so 0.9999 is ~830 epochs wide and never converges within a 300-epoch run "
          "(literal-0.9999 arm: val 0.133 — a mis-scaled negative control, kept below). The data-normalized equivalent of "
          "Soffritto EMA0.9999 is `0.9999^(4096 bins/step / 32 bins/step) = 0.9999^128 = 0.9873` (same ~6.8-epoch data "
          "horizon), i.e. decay ~0.99. Decay was chosen on val chr6 only (single seed 42, 9f, 320 ep cap / patience 45):"]
    if tm.get("val_sweep"):
        L += ["", "| val-only tune run | seed | arm | val chr6 KL | best ep | epochs run |", "|---|---|---|---|---|---|"]
        for rid, v in sorted(tm["val_sweep"].items()):
            L.append(f"| {rid} | {v['seed']} | raw | {v['raw_val']:.5f} | {v['raw_best_epoch']} | {v['epochs_run']} |")
            L.append(f"| {rid} | {v['seed']} | {v['ema_arm']} | {v['ema_val']:.5f} | {v['ema_best_epoch']} | {v['epochs_run']} |")
        L.append("")
    L += ["Chosen for the finals: **decay 0.99** (data-normalized equivalent of Soffritto EMA0.9999; 0.03786 vs val-best "
          "0.98 = 0.03774, raw 0.03822, all within 1.2e-4 on this single-seed sweep). Literal 0.9999 is reported as the "
          "mis-scaled control (9f only; the 10f literal runs were aborted after the 9f round showed the failure).", "",
          "| run_id | nf | seed | raw val KL | raw test KL | raw best ep | EMA arm | EMA val KL | EMA test KL | EMA best ep | epochs run/cap | cap | dur s | ep s (med) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in sorted(tm["runs"].items()):
        a = r["arms"]["raw"]; e = r["arms"][r["ema_arm"]]
        L.append(f"| {rid} | {r['n_features']}f | {r['seed']} | {a['val_kl']:.5f} | {_ft(a['test_kl'])} | {a['best_epoch']} | "
                 f"{r['ema_arm']} | {e['val_kl']:.5f} | {_ft(e['test_kl'])} | {e['best_epoch']} | {r['epochs_run']} / {r['epochs_cap']} | "
                 f"{r['cap_binding']} | {r['duration_seconds']:.0f} | {_ft(r['epoch_sec_median'], 2)} |")
    L += ["", "### Grouped (mean ± sd over seeds 42/43/44) and paired deltas", "",
          "| nf | arm | n | val chr6 KL | test chr9 KL | paired Δ val vs its raw arm | paired Δ test vs its raw arm | "
          "paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 Soffritto | "
          "paired Δ test vs EMA0.9999 Soffritto | paired Δ val vs TimeMixer raw (OPT4) | paired Δ test vs TimeMixer raw (OPT4) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in tm["groups"].items():
        nf = g["n_features"]
        ema_arm = g["ema_arm"]
        e = g["arms"][ema_arm]
        p_ema_raw = g["paired_ema_minus_raw"]
        pe = e["paired"]
        pr = g["arms"]["raw"]["paired"]
        L.append(f"| {nf}f | raw | {g['n']} | {_ft(g['arms']['raw']['val']['mean'])} ± {_ft(g['arms']['raw']['val']['sd'])} | "
                 f"{_ft(g['arms']['raw']['test']['mean'])} ± {_ft(g['arms']['raw']['test']['sd'])} | - | - | "
                 f"{_fmt_delta(pr['raw_soffritto']['val'])} | {_fmt_delta(pr['raw_soffritto']['test'])} | "
                 f"{_fmt_delta(pr['ema09999_soffritto']['val'])} | {_fmt_delta(pr['ema09999_soffritto']['test'])} | "
                 f"{_fmt_delta(pr['timemixer_raw']['val'])} | {_fmt_delta(pr['timemixer_raw']['test'])} |")
        L.append(f"| {nf}f | {ema_arm} | {g['n']} | {_ft(e['val']['mean'])} ± {_ft(e['val']['sd'])} | "
                 f"{_ft(e['test']['mean'])} ± {_ft(e['test']['sd'])} | {_fmt_delta(p_ema_raw['val'])} | "
                 f"{_fmt_delta(p_ema_raw['test'])} | {_fmt_delta(pe['raw_soffritto']['val'])} | "
                 f"{_fmt_delta(pe['raw_soffritto']['test'])} | {_fmt_delta(pe['ema09999_soffritto']['val'])} | "
                 f"{_fmt_delta(pe['ema09999_soffritto']['test'])} | {_fmt_delta(pe['timemixer_raw']['val'])} | "
                 f"{_fmt_delta(pe['timemixer_raw']['test'])} |")
    L.append("")
    return L


def _verdict_lines(res: Dict[str, Any], arch: str) -> List[str]:
    out: List[str] = []
    b = res["baselines"]
    groups = res["groups"][arch]
    if not groups:
        return ["(no final runs yet)"]
    refs = {}
    for name, src in (("raw_soffritto", b["raw_soffritto"]), ("ema09999", b["ema09999"]),
                      ("stack", b["stack"]), ("timemixer", b["timemixer"])):
        refs[name] = {nf: (float(np.mean([v["val"] for v in src[nf].values()])),
                           float(np.mean([v["test"] for v in src[nf].values()]))) for nf in (9, 10)}
    for key, g in groups.items():
        nf = g["n_features"]; vm, tm = g["val"]["mean"], g["test"]["mean"]
        out.append(f"- `{g['tag']}` {nf}f: val {_ft(vm)} ± {_ft(g['val']['sd'])}, test {_ft(tm)} ± {_ft(g['test']['sd'])} "
                   f"(n={g['n']}). vs teacher ({TEACHER_REF['val']:.5f}/{TEACHER_REF['test']:.5f}): "
                   f"{vm - TEACHER_REF['val']:+.5f} / {tm - TEACHER_REF['test']:+.5f}; vs raw Soffritto same nf "
                   f"({refs['raw_soffritto'][nf][0]:.5f}/{refs['raw_soffritto'][nf][1]:.5f}): "
                   f"{vm - refs['raw_soffritto'][nf][0]:+.5f} / {tm - refs['raw_soffritto'][nf][1]:+.5f}; vs EMA0.9999 "
                   f"({refs['ema09999'][nf][0]:.5f}/{refs['ema09999'][nf][1]:.5f}): "
                   f"{vm - refs['ema09999'][nf][0]:+.5f} / {tm - refs['ema09999'][nf][1]:+.5f}; vs stack "
                   f"({refs['stack'][nf][0]:.5f}/{refs['stack'][nf][1]:.5f}): "
                   f"{vm - refs['stack'][nf][0]:+.5f} / {tm - refs['stack'][nf][1]:+.5f}; vs TimeMixer "
                   f"({refs['timemixer'][nf][0]:.5f}/{refs['timemixer'][nf][1]:.5f}): "
                   f"{vm - refs['timemixer'][nf][0]:+.5f} / {tm - refs['timemixer'][nf][1]:+.5f}.")
        p = g["paired"]["raw_soffritto"]
        if p["val"]:
            out.append(f"  - paired vs raw Soffritto (same nf): val Δ {_fmt_delta(p['val'])}, test Δ {_fmt_delta(p['test'])}; "
                       f"paired vs TimeMixer: val Δ {_fmt_delta(g['paired']['timemixer']['val'])}, "
                       f"test Δ {_fmt_delta(g['paired']['timemixer']['test'])}; paired vs stack: val Δ "
                       f"{_fmt_delta(g['paired']['stack']['val'])}, test Δ {_fmt_delta(g['paired']['stack']['test'])}.")
    # paired 10f(+HiC) - 9f within the same arch/tag (negative = 10f better)
    tags = sorted({g["tag"] for g in groups.values()})
    for tag in tags:
        g9 = next((g for g in groups.values() if g["tag"] == tag and g["n_features"] == 9), None)
        g10 = next((g for g in groups.values() if g["tag"] == tag and g["n_features"] == 10), None)
        if not (g9 and g10):
            continue
        r9 = {r["seed"]: r for r in res["finals"][arch].values() if r["tag"] == tag and r["n_features"] == 9}
        r10 = {r["seed"]: r for r in res["finals"][arch].values() if r["tag"] == tag and r["n_features"] == 10}
        dv = paired_delta({s: r10[s]["val_kl"] for s in r10}, {s: r9[s]["val_kl"] for s in r9})
        dt = paired_delta({s: r10[s]["test_kl"] for s in r10}, {s: r9[s]["test_kl"] for s in r9})
        out.append(f"- `{tag}` paired Δ 10f(+HiC) − 9f: val {_fmt_delta(dv)}, test {_fmt_delta(dt)} (negative = 10f better).")
    return out


def render_report(res: Dict[str, Any]) -> str:
    L: List[str] = ["# Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA add-on)", "",
                    f"Generated {res['created_at']} by `repo/transofritto/archzoo_hic/summarize_opt5.py` from saved "
                    "metrics/trials JSONs (no fabricated numbers).", "",
                    "Honest protocol throughout: train chr1–22 \\ {6,9}; scalers fit on train chroms only; select / "
                    "early-stop on val chr6 KL; test chr9 built + evaluated ONCE per final run with the best-val checkpoint; "
                    "HPO (val chr6 only) never builds the test split. `HiC` = eig100 as the 10th input for 10f.", ""]
    for arch in ARCHS:
        meta = ARCH_META[arch]
        L += [f"## {meta['title']}", "", "### Implementation notes", ""] + [f"- {x}" for x in meta["impl"]] + [""]
        studies = [n for n in res["hpo"] if n.startswith(f"opt5_{arch}")]
        if studies:
            sk = res["hpo"][studies[0]].get("setup") or {}
            L += ["### Tuning search space (val chr6 only)", "", f"`{json.dumps(sk.get('search_space'))}`", "",
                  f"Objective: {sk.get('objective')}; optimizer {sk.get('optimizer')}; data {json.dumps(sk.get('data'))}", ""]
        L += ["### HPO trials (val chr6 only — test chr9 never built or evaluated)", ""]
        L += _hpo_table(res, arch)
        L += ["### Final runs (seeds 42/43/44; 9f and 10f; test chr9 evaluated once per run)", ""]
        if res["finals"][arch]:
            L += _finals_table(res, arch)
        else:
            L += ["(no final runs recorded yet)"]
        L += ["", "### Grouped (mean ± sd over seeds) and paired deltas", ""]
        L += _group_table(res, arch) if res["groups"][arch] else ["(no groups)"]
        L += ["", "Reference rows (same protocol, seeds 42/43/44):", "",
              f"- frozen Soffritto teacher: val chr6 {TEACHER_REF['val']:.5f} / test chr9 {TEACHER_REF['test']:.5f}",
              f"- raw Soffritto BiLSTM 9f: val {_ft(np.mean([v['val'] for v in res['baselines']['raw_soffritto'][9].values()]))} / "
              f"test {_ft(np.mean([v['test'] for v in res['baselines']['raw_soffritto'][9].values()]))}; 10f: val "
              f"{_ft(np.mean([v['val'] for v in res['baselines']['raw_soffritto'][10].values()]))} / test "
              f"{_ft(np.mean([v['test'] for v in res['baselines']['raw_soffritto'][10].values()]))}",
              f"- Soffritto + EMA0.9999 9f: val {_ft(np.mean([v['val'] for v in res['baselines']['ema09999'][9].values()]))} / "
              f"test {_ft(np.mean([v['test'] for v in res['baselines']['ema09999'][9].values()]))}; 10f: val "
              f"{_ft(np.mean([v['val'] for v in res['baselines']['ema09999'][10].values()]))} / test "
              f"{_ft(np.mean([v['test'] for v in res['baselines']['ema09999'][10].values()]))}",
              f"- Option 1 stack residual 9f (conv 64/3): val {_ft(np.mean([v['val'] for v in res['baselines']['stack'][9].values()]))} / "
              f"test {_ft(np.mean([v['test'] for v in res['baselines']['stack'][9].values()]))}; 10f (mlp 256/1): val "
              f"{_ft(np.mean([v['val'] for v in res['baselines']['stack'][10].values()]))} / test "
              f"{_ft(np.mean([v['test'] for v in res['baselines']['stack'][10].values()]))}",
              f"- TimeMixer (OPT4, `{TM_TAG}`) 9f: val {_ft(np.mean([v['val'] for v in res['baselines']['timemixer'][9].values()]))} / "
              f"test {_ft(np.mean([v['test'] for v in res['baselines']['timemixer'][9].values()]))}; 10f: val "
              f"{_ft(np.mean([v['val'] for v in res['baselines']['timemixer'][10].values()]))} / test "
              f"{_ft(np.mean([v['test'] for v in res['baselines']['timemixer'][10].values()]))}", ""]
        L += [f"### Verdict — {arch}", ""] + _verdict_lines(res, arch) + [""]
    L += _tm_ema_lines(res)
    if res.get("bench"):
        L += ["## Benchmark (memory / throughput)", "",
              f"Full table: `runs/archzoo/_bench/BENCH_OPT5.md` ({res['bench'].get('steps_per_worker')} timed steps per "
              f"worker; training epoch = {res['bench'].get('train_bins')} bins; moderntcn synthetic step = one full "
              f"chromosome of {res['bench'].get('mtcn_step_len')} bins, 22 steps/epoch).", ""]
        for g in res["bench"].get("groups", []):
            if "error" in g:
                continue
            L.append(f"- `{g['config']}` {g['device']} x{g['workers']} procs"
                     + (f" (threads {g.get('cpu_threads')})" if g.get("cpu_threads") else "")
                     + f": {g['ms_per_step_mean']:.1f} ms/step, agg {g['agg_bins_per_s']:.0f} bins/s -> "
                       f"{g['agg_epoch_sec']:.2f} s/epoch; peak RSS sum {g['peak_rss_mb_sum']:.0f} MB; "
                       f"MPS driver {g.get('mps_driver_mb_max', 0):.0f} MB")
        L.append("")
    if res.get("smoke"):
        s = res["smoke"]
        L += ["## Invariants (`smoke_opt5.py`)", "",
              f"{s.get('n_pass')}/{s.get('n_checks')} checks passed (all_pass={s.get('all_pass')}); details in "
              f"`runs/archzoo/_smoke/opt5/smoke_opt5_invariants.json`.", ""]
    return "\n".join(L) + "\n"


def render_tables(res: Dict[str, Any]) -> List[str]:
    L: List[str] = ["## Option 5 — ModernTCN / TSMixer / DLinear full-chromosome baselines (+ TimeMixer+EMA)", "",
                    "Full report: `OPT5_BASELINES_REPORT.md` (implementation, HPO trials, finals, bench, invariants).", ""]
    for arch in ARCHS:
        for name, h in res["hpo"].items():
            if not name.startswith(f"opt5_{arch}"):
                continue
            s = h["summary"]; best = s.get("best") or {}
            L.append(f"- HPO `{name}` (val chr6 only, test never built): {s.get('n_trials')} trials; best val chr6 "
                     f"{_ft(best.get('best_val_kl'))} @ep{best.get('best_epoch')} `{json.dumps(_clean_cfg(best.get('config')))}`")
        if res["groups"][arch]:
            L.append("")
            L += _group_table(res, arch)
        else:
            L.append(f"- {arch}: (no final runs)")
        L.append("")
    L += _tm_ema_lines(res)
    return L


def main() -> int:
    res = collect()
    write_json(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT5_RESULTS.json"), jsonable(res))
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT5_BASELINES_REPORT.md"), "w") as f:
        f.write(render_report(res))
    with open(os.path.join(str(ARCHZOO_RUNS_DIR), "OPT5_TABLES.md"), "w") as f:
        f.write("# Option 5 — auto-generated tables\n\n" + "\n".join(render_tables(res)) + "\n")
    print("wrote OPT5_RESULTS.json, OPT5_BASELINES_REPORT.md, OPT5_TABLES.md; finals:",
          {a: len(res["finals"][a]) for a in ARCHS}, "tm_ema runs:", len(res["tm_ema"]["runs"]),
          "hpo studies:", list(res["hpo"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
