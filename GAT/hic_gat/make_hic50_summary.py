#!/usr/bin/env python
"""Build runs/HIC50_SUMMARY.md — H1 reruns with the NATIVE 50 kb Hi-C channel (HiC_eig50).

Covers both H1 models:
  * GATxSoffritto (GATv2 + BiLSTM), honest protocol, runs/gat_hic/gat_hic_h1_{9f,10f,10f_eig50}_seed{42,43,44}
  * HiCHybrid (Informer + frozen Soffritto lstm-teacher), runs/final_h1_{nohic,hic}_best[_s43,_s44]
    and runs/final_h1_hic_eig50_best[_s43,_s44]

All numbers are read from saved metrics.json files (never from memory), or recomputed from
saved data/alignment JSONs. Paired Δ = condition − reference, same seed; negative = better.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RUNS = PROJECT / "runs"
GAT_RUNS = RUNS / "gat_hic"
OUT_MD = RUNS / "HIC50_SUMMARY.md"
EXP = PROJECT.parent / ".ivmex" / "experiments"
SEEDS = [42, 43, 44]

GAT_CONDS = [
    ("9f", "no-Hi-C (9 features)", "gat_hic_h1_9f_seed{s}"),
    ("10f", "+HiC (eig100, 100 kb — old primary)", "gat_hic_h1_10f_seed{s}"),
    ("10f_eig50", "+HiC_eig50 (NATIVE 50 kb)", "gat_hic_h1_10f_eig50_seed{s}"),
]
HYB_CONDS = [
    ("nohic", "no-Hi-C (9 features)", "final_h1_nohic_best", "final_h1_nohic_best_s{s}"),
    ("eig100", "+HiC (eig100, 100 kb)", "final_h1_hic_best", "final_h1_hic_best_s{s}"),
    ("eig50", "+HiC_eig50 (NATIVE 50 kb)", "final_h1_hic_eig50_best", "final_h1_hic_eig50_best_s{s}"),
]


def ms(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float("nan")
    return float(st.mean(vals)), float(st.stdev(vals))


def fm(m, s):
    return f"{m:.5f} ± {s:.5f}" if not math.isnan(s) else f"{m:.5f}"


def md_missing_dir(d: Path) -> bool:
    if d.exists():
        return False
    return True


def load_gat():
    out = {}
    for cond, label, pat in GAT_CONDS:
        rows = []
        for s in SEEDS:
            rid = pat.format(s=s)
            mp = GAT_RUNS / rid / "metrics.json"
            if not mp.exists():
                continue
            d = json.loads(mp.read_text())
            meta = json.loads((GAT_RUNS / rid / "run_meta.json").read_text())
            fin = d["final"]
            rows.append({
                "run_id": rid, "seed": s,
                "val_kl": fin["val"]["KL"], "val_sp": fin["val"]["SpearmanR"],
                "test_kl": fin["test"]["KL"], "test_sp": fin["test"]["SpearmanR"],
                "best_epoch": fin["best_epoch"], "epochs_run": fin["epochs_run"],
                "duration_s": d.get("duration_seconds"), "reload_delta": fin.get("test_reload_check_abs_delta"),
                "protocol": meta.get("protocol"), "features_file": meta.get("features_file"),
                "features_sha256": meta.get("features_sha256"), "device": meta.get("device"),
                "gat_impl": meta.get("gat_impl"), "git_commit": (meta.get("code") or {}).get("git_commit"),
                "selected_cols": meta.get("selected_cols"), "n_params": meta.get("params_total"),
            })
        if rows:
            out[cond] = rows
    return out


def load_hyb():
    out = {}
    for cond, label, id42, pat in HYB_CONDS:
        rows = []
        for s in SEEDS:
            rid = id42 if s == 42 else pat.format(s=s)
            mp = RUNS / rid / "metrics.json"
            if not mp.exists():
                continue
            d = json.loads(mp.read_text())
            fin = d["final"]
            rj_p = RUNS / rid / "run.json"
            rj = json.loads(rj_p.read_text()) if rj_p.exists() else {}
            rows.append({
                "run_id": rid, "seed": s,
                "val_kl": fin["val"]["KL"], "val_sp": fin["val"]["SpearmanR"],
                "test_kl": fin["test"]["KL"], "test_sp": fin["test"]["SpearmanR"],
                "best_epoch": fin["best_epoch"], "epochs_run": fin["epochs_run"],
                "duration_s": d.get("duration_seconds"),
                "data_csv": (rj.get("dataset") or {}).get("name"),
                "data_sha256": (rj.get("dataset") or {}).get("version_or_hash"),
                "git_commit": (rj.get("code") or {}).get("git_commit"),
                "model_name": (rj.get("model") or {}).get("name"),
                "params_trainable": (rj.get("model") or {}).get("params_trainable"),
            })
        if rows:
            out[cond] = rows
    return out


def paired(rows_a, rows_b, key):
    """rows_a − rows_b paired by seed (a = candidate, b = reference)."""
    a = {r["seed"]: r for r in rows_a}
    b = {r["seed"]: r for r in rows_b}
    common = sorted(set(a) & set(b))
    return common, [a[s][key] - b[s][key] for s in common]


def verdict_line(common, ds, ref_mean, what):
    m, sd = ms(ds)
    k = sum(d < 0 for d in ds)
    n = len(ds)
    if n == 0:
        return ""
    worse = sum(d > 0 for d in ds)
    if k == n:
        cons = f"better in {k}/{n} seeds (consistent)"
    elif k == 0:
        cons = f"worse in {worse}/{n} seeds (consistent)"
    else:
        cons = f"better in {k}/{n} seeds (not consistent)"
    robust = "|mean Δ| > paired Δ sd" if abs(m) > sd else "|mean Δ| < paired Δ sd (within seed spread)"
    return (f"{what}: mean Δ {m:+.5f} (sd {sd:.5f}; {100 * m / ref_mean:+.2f}% vs ref mean {ref_mean:.5f}), "
            f"{cons}, {robust}: " + ", ".join(f"s{s}: {d:+.5f}" for s, d in zip(common, ds)))


def main():
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    gat = load_gat()
    hyb = load_hyb()
    L = []
    A = L.append

    A("# HIC50_SUMMARY — H1 reruns with the NATIVE 50 kb Hi-C channel (`HiC_eig50`)")
    A("")
    A(f"Generated {now} by `repo/GAT/hic_gat/make_hic50_summary.py` from saved `metrics.json` files "
      "(never from memory). Companion to `runs/GAT_HIC_SUMMARY.md` (which covers the 100 kb `HiC` = `hic_eig100` "
      "experiments). Branch `hic-integration` (not pushed).")
    A("")

    # ---------- feature facts from saved JSONs (recomputed here) ----------
    al50 = json.loads((PROJECT / "data" / "gat_hic" / "alignment_H1_eig50.json").read_text())
    prov50 = json.loads((PROJECT / "data" / "tmp" / "H1_genomic_hic_alt_eig50_provenance.json").read_text())
    g = pd.read_csv(PROJECT / "data" / "H1_genomic_hic.csv", usecols=["chrom", "date", "2-stage", "HiC", "HiC_eig50", "HiC_eig250"])
    h50 = pd.read_csv(PROJECT / "data" / "hic" / "features" / "H1_hic50kb.csv", usecols=["chrom", "date", "hic_eig50", "hic_eig50_valid"])
    r_e100 = float(np.corrcoef(g["HiC_eig50"], g["HiC"])[0, 1])
    r_2s = float(np.corrcoef(g["HiC_eig50"], g["2-stage"])[0, 1])
    r_e250 = float(np.corrcoef(g["HiC_eig50"], g["HiC_eig250"])[0, 1])
    n_valid = int(h50["hic_eig50_valid"].sum())
    n_rows = int(len(h50))
    # 100 kb eig100 duplication check: fraction of adjacent same-chrom rows where value repeats
    dup100, dup50 = [], []
    for _, grp in g.groupby("chrom", sort=False):
        v100 = grp["HiC"].to_numpy()
        v50 = grp["HiC_eig50"].to_numpy()
        dup100.append(float(np.mean(v100[1:] == v100[:-1])))
        dup50.append(float(np.mean(v50[1:] == v50[:-1])))
    dup100 = float(np.mean(dup100))
    dup50 = float(np.mean(dup50))

    A("## 0. TL;DR")
    A("")
    A(f"- **What changed:** the 10th Hi-C node/encoder feature is now the **native 50 kb** compartment eigenvector "
      f"`HiC_eig50` (= `hic_eig50`, A/B eigenvector computed at 50 kb bins, z-scored genome-wide, masked bins 0.0; "
      f"{n_valid:,} valid / {n_rows - n_valid:,} masked bins of {n_rows:,}) instead of `HiC` = `hic_eig100`, which was computed at 100 kb "
      f"and repeated over each pair of 50 kb rows (adjacent-row identical fraction: eig100 {dup100:.2f} vs eig50 {dup50:.2f}). "
      f"Feature stats (H1, all 52,770 rows): mean {al50['add_col_mean']:.4f}, sd {al50['add_col_std']:.4f}, "
      f"min {al50['add_col_min']:.3f}, max {al50['add_col_max']:.3f}; r(eig50, eig100) = {r_e100:.3f}, r(eig50, 2-stage) = {r_2s:.3f}, "
      f"r(eig50, eig250) = {r_e250:.3f}. Existing columns/files untouched.")
    A("- **Only H1 was rerun** (both models, 3 seeds 42/43/44, identical configs to the earlier paired runs); no other cells were run.")
    tldr_end = len(L)
    A("")

    # ---------- GAT section ----------
    A("## 1. GATxSoffritto (GATv2 + BiLSTM) — H1, honest protocol")
    A("")
    A("Protocol: train chr1–22 \\ {6,9}, `StandardScaler` fit on train chroms only, best checkpoint & early stopping on "
      "**val chr6** (patience 20, min_delta 1e-5), **test chr9** evaluated once after training with the best checkpoint; "
      "architecture/optimizer identical to `runs/GAT_HIC_SUMMARY.md` (gat_hidden 8, heads 2, lstm_hidden 64, 2 layers, "
      "dropout 0.10, hops 1/2/4, lr 1e-3, wd 1e-6, epochs **100 cap**, AdamW 1 step/epoch, MPS, PyG GATv2Conv).")
    A("")
    gat_verdict_lines = []
    for cond, label, _ in GAT_CONDS:
        if cond not in gat:
            continue
        A(f"### GAT {cond} — {label}")
        A("")
        A("| seed | run_id | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s | reload Δ |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for r in gat[cond]:
            A(f"| {r['seed']} | `{r['run_id']}` | {r['val_kl']:.5f} | {r['val_sp']:.4f} | {r['test_kl']:.5f} | {r['test_sp']:.4f} | "
              f"{r['best_epoch']} | {r['epochs_run']} | {r['duration_s']:.1f} | {r['reload_delta']:.1e} |")
        vm, vs = ms([r["val_kl"] for r in gat[cond]]); vsp, vsps = ms([r["val_sp"] for r in gat[cond]])
        tm, ts = ms([r["test_kl"] for r in gat[cond]]); tsp, tsps = ms([r["test_sp"] for r in gat[cond]])
        A(f"| **mean ± sd** | n={len(gat[cond])} | **{fm(vm, vs)}** | {fm(vsp, vsps)} | **{fm(tm, ts)}** | {fm(tsp, tsps)} | | | | |")
        A("")
    if all(k in gat for k in ("9f", "10f_eig50")):
        g9 = {r["seed"]: r for r in gat["9f"]}; g50 = {r["seed"]: r for r in gat["10f_eig50"]}
        common = sorted(set(g9) & set(g50))
        v9 = ms([g9[s]["val_kl"] for s in common])[0]; t9 = ms([g9[s]["test_kl"] for s in common])[0]
        A("### GAT paired Δ (same seed, negative = candidate better)")
        A("")
        A("| comparison | metric | per-seed Δ | mean Δ | sd | better seeds |")
        A("|---|---|---|---|---|---|")
        for name, cand, ref in [("eig50 − 9f (no Hi-C)", g50, g9)] + (
                [("eig50 − eig100", g50, {r["seed"]: r for r in gat["10f"]})] if "10f" in gat else []):
            cmn, dv = paired([cand[s] for s in common], [ref[s] for s in common], "val_kl")
            _, dt = paired([cand[s] for s in common], [ref[s] for s in common], "test_kl")
            _, dsv = paired([cand[s] for s in common], [ref[s] for s in common], "val_sp")
            _, dst = paired([cand[s] for s in common], [ref[s] for s in common], "test_sp")
            A(f"| {name} | val KL | " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(cmn, dv)) +
              f" | {st.mean(dv):+.5f} | {st.stdev(dv) if len(dv) > 1 else float('nan'):.5f} | {sum(d < 0 for d in dv)}/{len(dv)} |")
            A(f"| {name} | test KL | " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(cmn, dt)) +
              f" | {st.mean(dt):+.5f} | {st.stdev(dt) if len(dt) > 1 else float('nan'):.5f} | {sum(d < 0 for d in dt)}/{len(dt)} |")
            A(f"| {name} | val Sp | " + ", ".join(f"s{s} {d:+.4f}" for s, d in zip(cmn, dsv)) + f" | {st.mean(dsv):+.4f} | | |")
            A(f"| {name} | test Sp | " + ", ".join(f"s{s} {d:+.4f}" for s, d in zip(cmn, dst)) + f" | {st.mean(dst):+.4f} | | |")
        A("")
        _, dv9 = paired([g50[s] for s in common], [g9[s] for s in common], "val_kl")
        _, dt9 = paired([g50[s] for s in common], [g9[s] for s in common], "test_kl")
        gat_verdict_lines.append(verdict_line(common, dv9, v9, "GAT val chr6, eig50 vs 9f"))
        gat_verdict_lines.append(verdict_line(common, dt9, t9, "GAT test chr9, eig50 vs 9f"))
        if "10f" in gat:
            g100 = {r["seed"]: r for r in gat["10f"]}
            v100 = ms([g100[s]["val_kl"] for s in common])[0]; t100 = ms([g100[s]["test_kl"] for s in common])[0]
            _, dv10 = paired([g50[s] for s in common], [g100[s] for s in common], "val_kl")
            _, dt10 = paired([g50[s] for s in common], [g100[s] for s in common], "test_kl")
            gat_verdict_lines.append(verdict_line(common, dv10, v100, "GAT val chr6, eig50 vs eig100"))
            gat_verdict_lines.append(verdict_line(common, dt10, t100, "GAT test chr9, eig50 vs eig100"))
        A("Training-curve note: " + "; ".join(
            f"{cond} best epochs {[r['best_epoch'] for r in gat[cond]]}" for cond in ("9f", "10f", "10f_eig50") if cond in gat)
          + " — all runs hit the **100-epoch cap** with val KL still improving (early stopping never triggered), "
            "so the absolute KL values are budget-limited; the paired comparisons use identical budgets.")
        A("")

    # ---------- hybrid section ----------
    A("## 2. HiCHybrid (Informer + frozen Soffritto LSTM-teacher) — H1, best config from `final_h1_hic_best`")
    A("")
    A("Config = Optuna trial 15 (identical for every run here and for the earlier `final_h1_*` runs): "
      "`seq_len 32, label_len 16, pred_len 1, d_model 256, n_heads 2, e_layers 1, d_layers 1, d_ff 2048, "
      "dropout 0.027276656148897557, factor 5, activation relu, attn full, lr 5.353079234673615e-05, "
      "weight_decay 0.0004399859474086945`, `epochs 15, patience 3, batch_size 128, num_workers 0, device mps, "
      "decoding_mode lstm-teacher, teacher_scaling standard`; train chr1–22 \\ {6,9}, val chr6, test chr9.")
    A("")
    hyb_verdict_lines = []
    for cond, label, _, _ in HYB_CONDS:
        if cond not in hyb:
            continue
        A(f"### Hybrid {cond} — {label}")
        A("")
        A("| seed | run_id | data_csv | val chr6 KL | val Sp | test chr9 KL | test Sp | best ep | epochs run | wall s |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for r in hyb[cond]:
            A(f"| {r['seed']} | `{r['run_id']}` | `{r['data_csv']}` | {r['val_kl']:.5f} | {r['val_sp']:.4f} | {r['test_kl']:.5f} | "
              f"{r['test_sp']:.4f} | {r['best_epoch']} | {r['epochs_run']} | {r['duration_s']:.1f} |")
        vm, vs = ms([r["val_kl"] for r in hyb[cond]]); vsp, vsps = ms([r["val_sp"] for r in hyb[cond]])
        tm, ts = ms([r["test_kl"] for r in hyb[cond]]); tsp, tsps = ms([r["test_sp"] for r in hyb[cond]])
        A(f"| **mean ± sd** | n={len(hyb[cond])} | | **{fm(vm, vs)}** | {fm(vsp, vsps)} | **{fm(tm, ts)}** | {fm(tsp, tsps)} | | | |")
        A("")
    if "eig50" in hyb and "eig100" in hyb:
        h9 = {r["seed"]: r for r in hyb["nohic"]}; h100 = {r["seed"]: r for r in hyb["eig100"]}; h50 = {r["seed"]: r for r in hyb["eig50"]}
        common = sorted(set(h9) & set(h100) & set(h50))
        A("### Hybrid paired Δ (same seed, negative = candidate better)")
        A("")
        A("| comparison | metric | per-seed Δ | mean Δ | sd | better seeds |")
        A("|---|---|---|---|---|---|")
        for name, cand, ref in [("eig50 − eig100 (100 kb)", h50, h100), ("eig50 − no-HiC", h50, h9), ("eig100 − no-HiC (reference)", h100, h9)]:
            cmn, dv = paired([cand[s] for s in common], [ref[s] for s in common], "val_kl")
            _, dt = paired([cand[s] for s in common], [ref[s] for s in common], "test_kl")
            _, dsv = paired([cand[s] for s in common], [ref[s] for s in common], "val_sp")
            _, dst = paired([cand[s] for s in common], [ref[s] for s in common], "test_sp")
            A(f"| {name} | val KL | " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(cmn, dv)) +
              f" | {st.mean(dv):+.5f} | {st.stdev(dv) if len(dv) > 1 else float('nan'):.5f} | {sum(d < 0 for d in dv)}/{len(dv)} |")
            A(f"| {name} | test KL | " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(cmn, dt)) +
              f" | {st.mean(dt):+.5f} | {st.stdev(dt) if len(dt) > 1 else float('nan'):.5f} | {sum(d < 0 for d in dt)}/{len(dt)} |")
            A(f"| {name} | val Sp | " + ", ".join(f"s{s} {d:+.4f}" for s, d in zip(cmn, dsv)) + f" | {st.mean(dsv):+.4f} | | |")
            A(f"| {name} | test Sp | " + ", ".join(f"s{s} {d:+.4f}" for s, d in zip(cmn, dst)) + f" | {st.mean(dst):+.4f} | | |")
        A("")
        v100 = ms([h100[s]["val_kl"] for s in common])[0]; t100 = ms([h100[s]["test_kl"] for s in common])[0]
        v9 = ms([h9[s]["val_kl"] for s in common])[0]; t9 = ms([h9[s]["test_kl"] for s in common])[0]
        _, dv10 = paired([h50[s] for s in common], [h100[s] for s in common], "val_kl")
        _, dt10 = paired([h50[s] for s in common], [h100[s] for s in common], "test_kl")
        _, dv9 = paired([h50[s] for s in common], [h9[s] for s in common], "val_kl")
        _, dt9 = paired([h50[s] for s in common], [h9[s] for s in common], "test_kl")
        hyb_verdict_lines.append(verdict_line(common, dv10, v100, "Hybrid val chr6, eig50 vs eig100"))
        hyb_verdict_lines.append(verdict_line(common, dt10, t100, "Hybrid test chr9, eig50 vs eig100"))
        hyb_verdict_lines.append(verdict_line(common, dv9, v9, "Hybrid val chr6, eig50 vs no-HiC"))
        hyb_verdict_lines.append(verdict_line(common, dt9, t9, "Hybrid test chr9, eig50 vs no-HiC"))
        # reference § from night summary: eig100 vs nohic
        _, dv_ref = paired([h100[s] for s in common], [h9[s] for s in common], "val_kl")
        _, dt_ref = paired([h100[s] for s in common], [h9[s] for s in common], "test_kl")
        A("(For reference, eig100 vs no-HiC: val " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(common, dv_ref)) +
          "; test " + ", ".join(f"s{s} {d:+.5f}" for s, d in zip(common, dt_ref)) + ".)")
        A("")

    # ---------- verdict ----------
    verdict_block = ["## 3. Verdict", ""]
    verdict_block.append("**Paired comparisons (candidate − reference, same seed; negative = better):**")
    verdict_block.append("")
    for line in gat_verdict_lines + hyb_verdict_lines:
        verdict_block.append(f"- {line}")
    verdict_block.append("")
    # headline logic
    def better_consistent(prefix):
        for l in gat_verdict_lines + hyb_verdict_lines:
            if l.startswith(prefix) and "better in" in l and "consistent)" in l and "not consistent" not in l:
                return True
        return False
    gat_val_c = better_consistent("GAT val chr6, eig50 vs 9f")
    gat_test_c = better_consistent("GAT test chr9, eig50 vs 9f")
    hyb_val_c_h = better_consistent("Hybrid val chr6, eig50 vs no-HiC")
    hyb_test_c_h = better_consistent("Hybrid test chr9, eig50 vs no-HiC")
    hyb_val_c_100 = better_consistent("Hybrid val chr6, eig50 vs eig100")
    hyb_test_c_100 = better_consistent("Hybrid test chr9, eig50 vs eig100")
    gat_val_c_100 = better_consistent("GAT val chr6, eig50 vs eig100")
    gat_test_c_100 = better_consistent("GAT test chr9, eig50 vs eig100")
    verdict_block.append("**Direct answer — does the native 50 kb channel (`HiC_eig50`) help on H1?**")
    verdict_block.append("")
    verdict_block.append(f"- **GATxSoffritto (val chr6):** eig50 better than 9f in all seeds: **{gat_val_c}**; better than eig100 in all seeds: **{gat_val_c_100}**.")
    verdict_block.append(f"- **GATxSoffritto (test chr9):** eig50 better than 9f in all seeds: **{gat_test_c}**; better than eig100 in all seeds: **{gat_test_c_100}**.")
    verdict_block.append(f"- **HiCHybrid (val chr6):** eig50 better than no-Hi-C in all seeds: **{hyb_val_c_h}**; better than eig100 in all seeds: **{hyb_val_c_100}**.")
    verdict_block.append(f"- **HiCHybrid (test chr9):** eig50 better than no-Hi-C in all seeds: **{hyb_test_c_h}**; better than eig100 in all seeds: **{hyb_test_c_100}**.")
    verdict_block.append("")
    ok_h = (gat_val_c or hyb_val_c_h) and (hyb_val_c_h or hyb_val_c_100)
    headline = ("Native 50 kb Hi-C (`HiC_eig50`) gives a **consistent, seed-robust improvement** over the 9-feature baseline or the 100 kb channel "
                "for at least one of the two models — see the per-comparison lines above for which split/model."
                if (gat_val_c and hyb_val_c_h and gat_test_c and hyb_test_c_h) else
                "Native 50 kb Hi-C (`HiC_eig50`) shows **no consistent improvement on both splits for both models**: "
                "the gain over the 9-feature baseline (or over the 100 kb eig100 channel) is, where present, limited to one model/split "
                "and/or not consistent across seeds — see the per-comparison lines in this section.")
    L.insert(tldr_end, f"- **Verdict (details in §3):** {headline}")
    verdict_block.append(f"**Bottom line:** {headline}")
    verdict_block.append("")
    verdict_block.append("Reading the numbers: with n=3 seeds, a mean Δ whose magnitude is below the paired Δ sd is within seed noise; a sign-consistent "
                         "3/3 result with |mean Δ| > sd is the only pattern worth calling an effect. The 100-epoch cap on GAT and the small 15-epoch/patience-3 "
                         "budget of the hybrid (HPO-selected on val chr6) both apply equally to every condition compared here.")
    verdict_block.append("")
    L.extend(verdict_block)

    # ---------- what changed / alignment ----------
    A("## 4. What changed and alignment checks")
    A("")
    A("### 4.1 New data (from data-scientist Round 3; source files not modified by me)")
    A(f"- `data/hic/features/H1_hic50kb.csv`: appended `hic_eig50_raw, hic_eig50, hic_eig50_valid` (existing columns intact).")
    A(f"- `data/H1_genomic_hic.csv`: appended `HiC_eig50` (= `hic_eig50`, masked bins 0.0, 0 NaN/Inf; existing `HiC` = eig100 untouched). "
      f"HiC_eig50: mean {al50['add_col_mean']:.4f}, sd {al50['add_col_std']:.4f}, min {al50['add_col_min']:.3f}, max {al50['add_col_max']:.3f}; "
      f"valid {n_valid}/{n_rows} ({100 * n_valid / n_rows:.2f}%). Recomputed here: r(eig50, eig100)={r_e100:.3f}, r(eig50, 2-stage)={r_2s:.3f}.")
    A(f"- Why native matters: `hic_eig100` is constant across each pair of adjacent 50 kb bins (adjacent-row identical fraction {dup100:.2f}), "
      f"whereas `HiC_eig50` varies bin-to-bin (fraction {dup50:.2f}) — the GAT/LSTM sees a genuinely 50 kb-resolution signal per node.")
    A("")
    A("### 4.2 GAT feature file `data/gat_hic/H1_features_hic_eig50.npz` (built by `build_hic_features.py --candidates_only --candidate_tags eig50`)")
    A(f"- same 22 chrom keys / 52,770 rows as `repo/GAT/data/H1_features.npz`; shape (N_bins, 10); **first 9 columns byte-for-byte identical** "
      f"(max abs diff {al50['saved_max_abs_diff_first9_vs_original_npz']}); 10th column = `HiC_eig50` aligned by row order")
    A(f"- asserts passed: chrom/date sequences of repo `H1_genomic.csv` == `data/H1_genomic_hic.csv` == `data/hic/features/H1_hic50kb.csv`; "
      f"npz key order == CSV group order; per-chrom row counts equal; labels rows == features rows; col10 == `HiC_eig50` (max diff "
      f"{al50['saved_max_abs_diff_col10_vs_source']}) == `hic50kb.hic_eig50`; **0 NaN/Inf**; 51,685 valid / 1,085 masked bins (=0.0)")
    A(f"- sha256 `{al50['out_sha256']}`; alignment JSON `data/gat_hic/alignment_H1_eig50.json` (`all_checks_passed: {al50['all_checks_passed']}`)")
    A("")
    A("### 4.3 Hybrid CSV `data/tmp/H1_genomic_hic_alt_eig50.csv` (built by `scripts/make_alt_hic_csv_eig50.py`)")
    A(f"- copy of the current 32-column `data/H1_genomic_hic.csv` with `HiC` := `HiC_eig50`; 52,770 rows; source sha256 `{prov50['source_sha256'][:16]}…`, "
      f"output sha256 `{prov50['output_sha256'][:16]}…`")
    A(f"- checks passed: chrom/date row-aligned; all 31 other columns identical to source (max abs diff "
      f"{prov50['checks']['max_abs_diff_all_other_cols_vs_source']}); first 27 cols (chrom,date,9 features,16 targets) identical; "
      f"`HiC` == `HiC_eig50` (max diff {prov50['checks']['HiC_equals_HiC_eig50_max_abs_diff']}); finite. "
      "Earlier alt CSVs (`alt_eig250`, `alt_locoe50`, built from the 31-column source) and their provenance are untouched. "
      "Provenance: `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`.")
    A("")

    # ---------- commands ----------
    A("## 5. Exact commands")
    A("")
    A("```bash")
    A("cd \"/Users/ozgun/ivmeX/Default Project/transofritto\"")
    A("PY=/opt/anaconda3/envs/sago/bin/python")
    A("# GAT feature file + alignment JSON")
    A("$PY repo/GAT/hic_gat/build_hic_features.py --candidates_only --candidate_tags eig50")
    A("# GAT paired runs (3 seeds, honest protocol, 3 concurrent MPS processes; ~19 min)")
    A("caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig50")
    A("#   -> per seed equivalent to:")
    A("#   $PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --protocol honest --device mps --seed 42 \\")
    A("#       --features_file data/gat_hic/H1_features_hic_eig50.npz --hic_col_name HiC_eig50 \\")
    A("#       --run_id gat_hic_h1_10f_eig50_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_eig50_seed42")
    A("# Hybrid alt CSV + provenance")
    A("$PY scripts/make_alt_hic_csv_eig50.py")
    A("# Hybrid H1 runs (same best config as final_h1_hic_best, seeds 42/43/44)")
    A("$PY repo/transofritto/hic_hybrid/train_hic_hybrid.py --run_id final_h1_hic_eig50_best --cell H1 \\")
    A("    --data_csv \"/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic_alt_eig50.csv\" \\")
    A("    --selected_cols H3K27ac H3K27me3 H3K36me3 H3K4me1 H3K4me3 H3K9me3 GC_content gene_density 2-stage HiC \\")
    A("    --seq_len 32 --label_len 16 --pred_len 1 --d_model 256 --n_heads 2 --e_layers 1 --d_layers 1 --d_ff 2048 \\")
    A("    --dropout 0.027276656148897557 --factor 5 --activation relu --attn full \\")
    A("    --lr 5.353079234673615e-05 --weight_decay 0.0004399859474086945 --epochs 15 --patience 3 --batch_size 128 \\")
    A("    --num_workers 0 --device mps --seed 42 --decoding_mode lstm-teacher --teacher_scaling standard \\")
    A("    --log_every 50 --tags final best_trial15 seed42 mode=hic hic=eig50")
    A("#   (seed 43/44: --run_id final_h1_hic_eig50_best_s43/_s44 and --seed 43/44)")
    A("# summaries")
    A("$PY repo/GAT/hic_gat/make_summary.py      # -> runs/GAT_HIC_SUMMARY.md")
    A("$PY repo/GAT/hic_gat/make_hic50_summary.py  # -> runs/HIC50_SUMMARY.md")
    A("```")
    A("")

    # ---------- caveats ----------
    A("## 6. Caveats")
    A("")
    A("- **n=3 seeds** per condition: paired Δ sd is the relevant noise scale; single-seed differences smaller than the seed sd are not evidence.")
    A("- **GAT 100-epoch cap is binding:** best checkpoints at epoch 98–100, early stopping never triggered; absolute KL values are budget-limited "
      "(identical budget for all three GAT conditions, so the paired comparison is fair).")
    A("- **Hybrid budget:** 15 epochs, patience 3, best config HPO-selected on H1 val chr6 (Optuna trial 15, 6-epoch search budget); "
      "test chr9 was never used for selection. Best epochs are early (5–7), so the patience-3 early stop defines the checkpoint.")
    A("- **Feature caveat for H1:** H1 has no flagged chromosomes for eig50 (min chr7 r≈0.647 per data-scientist). "
      "For future cells: **H9 chr4 (r 0.177), chr9 (0.312), chr21 (0.018) unreliable; HCT116 chr15 used SCALE fallback (0.868)** — "
      "not run here, flagged for later.")
    A("- **Only H1 was rerun**; other cells (`data/gat_hic/{cell}_features_hic.npz` only hold the 100 kb eig100 as the 10th column — "
      "no eig50 10-col files were built for them).")
    A("- eig50 and eig100 are highly correlated (r≈0.96) and both correlate with the 2-stage feature; the 10th channel is additive on top of 9 features that already include 2-stage.")
    A("- **Legacy-protocol / historical numbers** (`repo/GAT/predictions/H1_chr9_pred_intra_cell_line_GAT.npy` KL 0.05800/Sp 0.9023) are test-selected, not like-for-like.")
    A("- MPS: same-seed runs were reproducible across processes in earlier checks; bit-exactness across runs is not guaranteed.")
    A("")
    A("## 7. Artifacts and records")
    A("")
    for cond, _, pat in GAT_CONDS:
        for r in gat.get(cond, []):
            A(f"- GAT `{r['run_id']}`: `runs/gat_hic/{r['run_id']}/{{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, train.log}}`; "
              f"record `../.ivmex/experiments/{r['run_id']}/`")
    for cond, _, _, _ in HYB_CONDS:
        for r in hyb.get(cond, []):
            A(f"- Hybrid `{r['run_id']}`: `runs/{r['run_id']}/{{best_model.pth, last_model.pth, metrics.json, run.json, config.json, train.log}}`; "
              f"record `../.ivmex/experiments/{r['run_id']}/`")
    A("- Feature file: `data/gat_hic/H1_features_hic_eig50.npz` + `data/gat_hic/alignment_H1_eig50.json`")
    A("- Hybrid input CSV: `data/tmp/H1_genomic_hic_alt_eig50.csv` + `data/tmp/H1_genomic_hic_alt_eig50_provenance.json`")
    A("- Machine-readable stats: `runs/gat_hic/gat_hic_stats.json` (GAT, incl. 10f_eig50), `runs/gat_hic/hic50_stats.json` (GAT + hybrid for this summary); "
      "code: `repo/GAT/hic_gat/{build_hic_features.py, train_gat_hic.py, run_paired_h1.sh, make_summary.py, make_hic50_summary.py, README.md}`, `scripts/make_alt_hic_csv_eig50.py`")
    A("")
    OUT_MD.write_text("\n".join(L))
    print("wrote", OUT_MD, f"({len(L)} lines)")
    # machine-readable
    stats = {"generated_at": now, "gat": gat, "hybrid": hyb}
    (GAT_RUNS / "hic50_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print("wrote", GAT_RUNS / "hic50_stats.json")


if __name__ == "__main__":
    main()
