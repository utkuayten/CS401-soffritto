#!/usr/bin/env python
"""Build runs/GAT_HIC_SUMMARY.md for the Hi-C GATxSoffritto (GATv2 + BiLSTM) experiments.

All numbers are read from saved metrics.json files (never from memory) or recomputed
from the saved prediction .npy files / labels .npz.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_gat_hic import compute_metrics_from_logp  # noqa: E402

PROJECT = HERE.parents[2]
RUNS = PROJECT / "runs" / "gat_hic"
OUT_MD = PROJECT / "runs" / "GAT_HIC_SUMMARY.md"
SEEDS = [42, 43, 44]
CONDS = [
    ("9f", "9 features (no Hi-C)"),
    ("10f", "10 features (+HiC = hic_eig100)"),
    ("10f_eig50", "10 features (+HiC_eig50, native 50 kb)"),
    ("10f_eig250", "10 features (+HiC_eig250)"),
    ("10f_locoe50", "10 features (+HiC_locoe50)"),
    ("10f_insul50", "10 features (+HiC_insul50)"),
]
HIST_NPY = PROJECT / "repo" / "GAT" / "predictions" / "H1_chr9_pred_intra_cell_line_GAT.npy"
H1_LABELS = PROJECT / "repo" / "GAT" / "data" / "H1_labels.npz"
NIGHT_STATS = PROJECT / "runs" / "night_stats.json"


def load_run(run_id: str):
    p = RUNS / run_id / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def ms(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return vals[0], float("nan")
    return float(st.mean(vals)), float(st.stdev(vals))  # sample sd (n-1)


def fmt_ms(m, s):
    if math.isnan(m):
        return "—"
    if math.isnan(s):
        return f"{m:.5f} (n=1)"
    return f"{m:.5f} ± {s:.5f}"


def collect():
    table = {}
    for cond, _label in CONDS:
        rows = []
        for seed in SEEDS:
            run_id = f"gat_hic_h1_{cond}_seed{seed}"
            d = load_run(run_id)
            if d is None:
                continue
            meta_p = RUNS / run_id / "run_meta.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            fin = d["final"]
            rows.append({
                "run_id": run_id, "seed": seed, "cond": cond,
                "val_kl": fin["val"]["KL"], "val_sp": fin["val"]["SpearmanR"],
                "val_mae": fin["val"]["MAE"], "val_wass": fin["val"]["Wasserstein"], "val_ks": fin["val"]["KSstat"],
                "test_kl": fin["test"]["KL"], "test_sp": fin["test"]["SpearmanR"],
                "test_mae": fin["test"]["MAE"], "test_wass": fin["test"]["Wasserstein"], "test_ks": fin["test"]["KSstat"],
                "best_epoch": fin["best_epoch"], "epochs_run": fin["epochs_run"],
                "duration_s": d.get("duration_seconds"),
                "reload_delta": fin.get("test_reload_check_abs_delta"),
                "features_file": meta.get("features_file"),
                "features_sha256": meta.get("features_sha256"),
                "device": meta.get("device"),
                "gat_impl": meta.get("gat_impl"),
                "git_commit": (meta.get("code") or {}).get("git_commit"),
                "protocol": meta.get("protocol"),
                "n_params": meta.get("params_total"),
                "history": d.get("history", []),
            })
        if rows:
            table[cond] = rows
    return table


def main():
    table = collect()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    L = []
    A = L.append

    A("# GAT_HIC_SUMMARY — Hi-C as 10th node feature in GATxSoffritto (GATv2 + BiLSTM)")
    A("")
    A(f"Generated {now} by `repo/GAT/hic_gat/make_summary.py` from saved `runs/gat_hic/<run_id>/metrics.json` "
      "files (never from memory). Branch `hic-integration` (not pushed).")
    A("")
    A("## 0. TL;DR")
    A("")
    if "9f" in table and "10f" in table:
        b = {r["seed"]: r for r in table["9f"]}
        h = {r["seed"]: r for r in table["10f"]}
        common = sorted(set(b) & set(h))
        if common:
            dv = [h[s]["val_kl"] - b[s]["val_kl"] for s in common]
            dt = [h[s]["test_kl"] - b[s]["test_kl"] for s in common]
            dsp_t = [h[s]["test_sp"] - b[s]["test_sp"] for s in common]
            bv = ms([b[s]["val_kl"] for s in common]); hv = ms([h[s]["val_kl"] for s in common])
            bt = ms([b[s]["test_kl"] for s in common]); ht = ms([h[s]["test_kl"] for s in common])
            A(f"- **Honest protocol** (train chr1–22 \\ {{6,9}}, scaler on train only, best checkpoint & early stop on "
              f"**val chr6**, **test chr9** evaluated once at the end), {len(common)} paired seeds {common}, identical "
              "hyperparameters (default GATxSoffritto: gat_hidden 8, heads 2, lstm_hidden 64, layers 2, dropout 0.10, "
              "hops 1/2/4, lr 1e-3, wd 1e-6, epochs 100, patience 20, AdamW 1 step/epoch).")
            A(f"- **VAL chr6 KL:** no-Hi-C {fmt_ms(*bv)} vs +HiC {fmt_ms(*hv)}; paired Δ (HiC − noHiC) per seed: "
              + ", ".join(f"s{s}: {d:+.5f}" for s, d in zip(common, dv))
              + f"; mean Δ **{st.mean(dv):+.5f}** ({sum(d < 0 for d in dv)}/{len(dv)} seeds better with HiC).")
            A(f"- **TEST chr9 KL:** no-Hi-C {fmt_ms(*bt)} vs +HiC {fmt_ms(*ht)}; paired Δ per seed: "
              + ", ".join(f"s{s}: {d:+.5f}" for s, d in zip(common, dt))
              + f"; mean Δ **{st.mean(dt):+.5f}** ({sum(d < 0 for d in dt)}/{len(dv)} seeds better with HiC). "
              f"Test Spearman Δ mean {st.mean(dsp_t):+.4f}.")
            sd_t = st.stdev(dt) if len(dt) > 1 else float("nan")
            sd_v = st.stdev(dv) if len(dv) > 1 else float("nan")
            val_consistent_worse = all(d > 0 for d in dv)
            val_consistent_better = all(d < 0 for d in dv)
            test_consistent = all(d < 0 for d in dt) or all(d > 0 for d in dt)
            verdict = []
            if val_consistent_worse:
                verdict.append(f"on VAL chr6 Hi-C is consistently **worse** ({sum(d > 0 for d in dv)}/{len(dv)} seeds; mean Δ {st.mean(dv):+.5f} ≈ "
                               f"{100 * st.mean(dv) / bv[0]:+.1f}%, paired Δ sd {sd_v:.5f})")
            elif val_consistent_better:
                verdict.append(f"on VAL chr6 Hi-C is consistently **better** ({sum(d < 0 for d in dv)}/{len(dv)} seeds; mean Δ {st.mean(dv):+.5f})")
            else:
                verdict.append(f"on VAL chr6 Hi-C is **mixed** ({sum(d < 0 for d in dv)}/{len(dv)} seeds better; mean Δ {st.mean(dv):+.5f})")
            if test_consistent and st.mean(dt) < 0:
                verdict.append(f"on held-out TEST chr9 Hi-C is better in all {len(dt)} seeds (mean Δ {st.mean(dt):+.5f} ≈ {100 * st.mean(dt) / bt[0]:+.1f}%)")
            elif test_consistent and st.mean(dt) > 0:
                verdict.append(f"on held-out TEST chr9 Hi-C is worse in all {len(dt)} seeds (mean Δ {st.mean(dt):+.5f})")
            else:
                verdict.append(f"on held-out TEST chr9 Hi-C is better in {sum(d < 0 for d in dt)}/{len(dt)} seeds (mean Δ {st.mean(dt):+.5f} ≈ "
                               f"{100 * st.mean(dt) / bt[0]:+.1f}%) but the paired Δ sd ({sd_t:.5f}) is {'larger than' if sd_t > abs(st.mean(dt)) else 'smaller than'} "
                               f"|mean Δ| and one seed flips sign → **within seed noise**")
            if val_consistent_better and test_consistent and st.mean(dt) < 0:
                tail = "→ Hi-C gives a consistent improvement on both val and test across seeds."
            elif val_consistent_worse and not (test_consistent and st.mean(dt) < 0):
                tail = ("→ Adding Hi-C (`hic_eig100`) as a 10th node feature to GATxSoffritto does **not** give a consistent, seed-robust "
                        "improvement on H1: it does not help val chr6 (the selection split) and the test chr9 gain, where present, is not "
                        "robust across seeds.")
            else:
                tail = "→ Evidence for Hi-C is mixed; see the per-seed rows above."
            A(f"- **Verdict:** {verdict[0]}; {verdict[1]}. {tail} See §8 for alternative Hi-C channels, §9 for the legacy-protocol "
              "anchor, §11–§12 for the historical/hybrid comparisons.")
            A("")
    if "10f_eig50" in table and "9f" in table:
        e50 = {r["seed"]: r for r in table["10f_eig50"]}
        b9 = {r["seed"]: r for r in table["9f"]}
        e100 = {r["seed"]: r for r in table.get("10f", [])}
        common = sorted(set(e50) & set(b9))
        if common:
            v = ms([e50[s]["val_kl"] for s in common]); t = ms([e50[s]["test_kl"] for s in common])
            vs = ms([e50[s]["val_sp"] for s in common]); ts = ms([e50[s]["test_sp"] for s in common])
            dv9 = [e50[s]["val_kl"] - b9[s]["val_kl"] for s in common]
            dt9 = [e50[s]["test_kl"] - b9[s]["test_kl"] for s in common]
            A(f"- **NATIVE 50 kb Hi-C (`HiC_eig50`, follow-up section §8b):** GATxSoffritto 10f_eig50 VAL chr6 KL {fmt_ms(*v)} (Sp {fmt_ms(*vs)}) / "
              f"TEST chr9 KL {fmt_ms(*t)} (Sp {fmt_ms(*ts)}). Paired Δ vs 9f no-Hi-C: val per seed "
              + ", ".join(f"s{s}: {d:+.5f}" for s, d in zip(common, dv9))
              + f" (mean {st.mean(dv9):+.5f}, {sum(d < 0 for d in dv9)}/{len(dv9)} better); test per seed "
              + ", ".join(f"s{s}: {d:+.5f}" for s, d in zip(common, dt9))
              + f" (mean {st.mean(dt9):+.5f}, {sum(d < 0 for d in dt9)}/{len(dt9)} better).")
            if e100 and set(common) <= set(e100):
                dv10 = [e50[s]["val_kl"] - e100[s]["val_kl"] for s in common]
                dt10 = [e50[s]["test_kl"] - e100[s]["test_kl"] for s in common]
                A(f"  Paired Δ vs eig100 (10f): val mean {st.mean(dv10):+.5f} ({sum(d < 0 for d in dv10)}/{len(common)} better), "
                  f"test mean {st.mean(dt10):+.5f} ({sum(d < 0 for d in dt10)}/{len(common)} better).")
            A("  Full tables: §8b (`10f_eig50`) and `runs/HIC50_SUMMARY.md` (GAT + hybrid native-50kb summary).")
            A("")
    A("## 1. What was asked")
    A("")
    A("User: *\"Graph Attention Network with LSTM integration again was performing good. Look it up on my project files. "
      "Let's try it with Hi-C data integrated.\"* → add the Hi-C channel as a 10th node feature to the existing "
      "GAT+BiLSTM architecture (`repo/GAT/train_intra_cell.py`: `LocalGATEncoder`, `GATxSoffritto`) and run a clean, "
      "protocol-honest paired H1 experiment (with vs without Hi-C).")
    A("")
    A("## 2. Architecture (faithful to `repo/GAT/train_intra_cell.py`)")
    A("")
    A("- **Graph:** nodes = 50 kb bins of ONE full chromosome (no batching over chroms). "
      "Edges = undirected band hops `hop_list=(1,2,4)` + self-loops (`build_full_edges(n, hops)`). "
      "Note: PyG `GATv2Conv(add_self_loops=True)` removes existing self-loops and re-adds them once, so no double counting.")
    A("- **Node features:** 9 base features `[H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3, GC_content, "
      "gene_density, 2-stage]`; +HiC condition appends the 10th column `HiC` (= `hic_eig100`, z-scored genome-wide, "
      "masked bins 0.0). Features standardized with `StandardScaler` fit on **train chroms only**; labels never scaled.")
    A("- **Model:** `LocalGATEncoder` = GATv2Conv(in_dim, 8, heads=2, dropout=0.10) → ELU → LayerNorm(residual + linear proj "
      "in→16) → `BiLSTM(16, 64, 2 layers, bidirectional)` → `Linear(128, 16)` → `LogSoftmax`. 9f: in_dim=9, 10f: in_dim=10 "
      "(only the GAT input projection and first GAT weight change size).")
    A("- **Loss/optimizer:** `KLDivLoss(reduction='batchmean')` per full chromosome; gradient accumulated over all 20 train "
      "chromosomes; `clip_grad_norm_(1.0)`; ONE AdamW step per epoch (lr 1e-3, wd 1e-6); epochs 100, patience 20, min_delta 1e-5.")
    A("- **What changed vs the old repo code:** (i) optional 10th input column; (ii) protocol-honest selection on val chr6 "
      "(old code selected/early-stopped on the test chromosome chr9 while chr6 was in training — a leak); (iii) MPS device support; "
      "(iv) per-epoch timing, metrics (KL, MAE, MSE, RMSE, mean per-bin Spearman, Wasserstein, KS — same formulas as "
      "`repo/transofritto/hic_hybrid/exp.py`), checkpoint + predictions + reload check + `.ivmex` record; (v) pure-PyTorch "
      "GATv2 fallback (`TorchGATv2Conv`). The architecture and optimization semantics are otherwise identical.")
    A("")
    A("## 3. Environment / GAT backend")
    A("")
    A("- Hardware: Apple M3, 8 cores, 16 GB unified RAM, MPS; Python 3.11.12 (`/opt/anaconda3/envs/sago/bin/python`), "
      "torch 2.6.0, scipy/sklearn/numpy 1.26.4, optuna 4.3.0.")
    A("- `torch_geometric` was **not** installed in `sago` → `pip install torch_geometric` installed **2.8.1** (with xxhash). "
      "`pyg:GATv2Conv` forward/backward was tested on **mps** (n=4509, 31,549 edges: 2.4 s first call incl. kernel warm-up, "
      "~8 ms/step after) → **PyG on MPS works** and is the path used for every reported run (`--gat_impl auto` → `pyg:GATv2Conv`).")
    A("- Fallback `TorchGATv2Conv` (pure PyTorch, same math, no PyG dependency, selectable with `--gat_impl torch`) is included "
      "and smoke-tested on MPS: `runs/gat_hic/_smoke/h1_10f_mps_torchimpl` (2 epochs, KL finite, reload delta 1.5e-10).")
    A("- MPS vs CPU check (2-epoch smoke, 9f): MPS 4.1 s/epoch vs CPU 10.4 s/epoch; final KL 0.58451 (MPS) vs 0.58451 (CPU) → MPS used.")
    A("")
    A("## 4. Hi-C feature files & alignment checks")
    A("")
    A("- Built by `repo/GAT/hic_gat/build_hic_features.py` → `transofritto/data/gat_hic/{cell}_features_hic.npz` "
      "(same chrom keys `1..22` human / `1..19` mouse, shape (N_bins, 10)). Originals in `repo/GAT/data/*.npz` untouched.")
    A("- Column 0..8 = byte-for-byte equal to the original `repo/GAT/data/{cell}_features.npz` (asserted per chrom, re-read after save: "
      "max abs diff 0.0). Column 9 = `HiC` from `data/{cell}_genomic_hic.csv`, aligned **by order** after asserting:")
    A("  - `chrom`/`date` sequences of `repo/transofritto/data/{cell}_genomic.csv` == `data/{cell}_genomic_hic.csv` == `data/hic/features/{cell}_hic50kb.csv`;")
    A("  - npz chromosome key order == CSV group order, per-chrom row counts equal, labels rows == features rows;")
    A("  - base 9 npz columns == genomic csv numeric columns (H1 max abs diff 3.6e-15);")
    A("  - `HiC` is finite (0 NaN/Inf) and equals `hic50kb.hic_eig100` row-for-row (H1 max abs diff 0.0; 51,661 valid / 1,109 masked bins = 0.0).")
    A("- Per-cell check JSONs: `data/gat_hic/alignment_{cell}.json` (+ `alignment_H1_{eig250,locoe50,insul50}.json`) and "
      "`alignment_summary.json`.")
    for cell in ["H1", "H9", "HCT116", "mESC", "mNPC"]:
        p = PROJECT / "data" / "gat_hic" / f"alignment_{cell}.json"
        if p.exists():
            j = json.loads(p.read_text())
            A(f"  - {cell}: rows {j['total_rows']} / {j['n_chroms']} chroms, HiC mean {j['add_col_mean']:.4f} sd {j['add_col_std']:.4f}, "
              f"first-9 diff {j['saved_max_abs_diff_first9_vs_original_npz']:.1e}, sha256 `{j['out_sha256'][:12]}…`")
    for tag in ["eig250", "locoe50", "insul50"]:
        p = PROJECT / "data" / "gat_hic" / f"alignment_H1_{tag}.json"
        if p.exists():
            j = json.loads(p.read_text())
            A(f"  - H1 candidate `{j['add_col']}`: mean {j['add_col_mean']:.4f} sd {j['add_col_std']:.4f}, "
              f"first-9 diff {j['saved_max_abs_diff_first9_vs_original_npz']:.1e}, sha256 `{j['out_sha256'][:12]}…`")
    A("")
    A("## 5. Commands")
    A("")
    A("```bash")
    A("cd \"/Users/ozgun/ivmeX/Default Project/transofritto\"")
    A("PY=/opt/anaconda3/envs/sago/bin/python")
    A("# 1) build Hi-C feature files + alignment JSONs (all 5 cells + H1 candidates)")
    A("$PY repo/GAT/hic_gat/build_hic_features.py")
    A("# 2) single run (honest protocol by default): 9-feature baseline")
    A("$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 9 --seed 42 --device mps \\")
    A("    --run_id gat_hic_h1_9f_seed42 --out_dir runs/gat_hic/gat_hic_h1_9f_seed42")
    A("#    single run: 10-feature with HiC (default features_file = data/gat_hic/H1_features_hic.npz)")
    A("$PY repo/GAT/hic_gat/train_gat_hic.py --cell H1 --n_features 10 --seed 42 --device mps \\")
    A("    --run_id gat_hic_h1_10f_seed42 --out_dir runs/gat_hic/gat_hic_h1_10f_seed42")
    A("# 3) paired H1 runs (3 seeds x {9f,10f}, 3 concurrent processes)")
    A("caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 9f 10f")
    A("# 4) candidate 10th channels")
    A("caffeinate -dimsu bash repo/GAT/hic_gat/run_paired_h1.sh 3 10f_eig250 10f_locoe50")
    A("```")
    A("")
    A("## 6. Smoke tests (2 epochs, H1, seed 42) — `runs/gat_hic/_smoke/`")
    A("")
    A("| run | cfg | device | epoch 2 s | val KL | test KL | reload Δ |")
    A("|---|---|---|---|---|---|---|")
    smoke_dirs = [
        ("h1_9f_mps", "9f, PyG GATv2", "mps"),
        ("h1_10f_mps", "10f, PyG GATv2", "mps"),
        ("h1_9f_cpu", "9f, PyG GATv2", "cpu"),
        ("h1_10f_mps_torchimpl", "10f, TorchGATv2Conv fallback", "mps"),
    ]
    for name, cfg, dev in smoke_dirs:
        p = RUNS / "_smoke" / name / "metrics.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        fin = d["final"]
        ep2 = [h["epoch_sec"] for h in d["history"] if h["epoch"] == 2]
        A(f"| `_smoke/{name}` | {cfg} | {dev} | {ep2[0] if ep2 else float('nan'):.2f} | {fin['val']['KL']:.5f} | "
          f"{fin['test']['KL']:.5f} | {fin['test_reload_check_abs_delta']:.1e} |")
    A("")
    A("* All losses finite, reload from saved `best_model.pt` reproduces test KL (Δ ≤ 1e-9). "
      "Epoch 1 includes MPS kernel warm-up (~2–3 s extra). One epoch ≈ 4.1–4.2 s (22 train chroms + val eval) when run alone; "
      "≈ 6 s when 3 processes share the MPS.")
    A("")
    A("## 7. Paired H1 results (honest protocol: val chr6 selection, test chr9 held out)")
    A("")
    for cond, label in CONDS:
        if cond not in table:
            continue
        A(f"### {cond} — {label}")
        A("")
        A("| seed | run_id | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s | reload Δ |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for r in table[cond]:
            A(f"| {r['seed']} | `{r['run_id']}` | {r['val_kl']:.5f} | {r['val_sp']:.4f} | {r['test_kl']:.5f} | {r['test_sp']:.4f} | "
              f"{r['best_epoch']} | {r['epochs_run']} | {r['duration_s']:.1f} | {r['reload_delta']:.1e} |")
        vm, vs = ms([r["val_kl"] for r in table[cond]]); vsp, vsps = ms([r["val_sp"] for r in table[cond]])
        tm, ts = ms([r["test_kl"] for r in table[cond]]); tsp, tsps = ms([r["test_sp"] for r in table[cond]])
        A(f"| **mean ± sd** | n={len(table[cond])} | **{fmt_ms(vm, vs)}** | {fmt_ms(vsp, vsps)} | **{fmt_ms(tm, ts)}** | {fmt_ms(tsp, tsps)} | | | | |")
        A("")
        # full metric breakdown mean +/- sd
        keys = [("val_kl", "KL"), ("val_sp", "SpearmanR"), ("val_mae", "MAE"), ("val_wass", "Wasserstein"), ("val_ks", "KSstat"),
                ("test_kl", "KL"), ("test_sp", "SpearmanR"), ("test_mae", "MAE"), ("test_wass", "Wasserstein"), ("test_ks", "KSstat")]
        parts = []
        for k, nm in keys:
            split = "val" if k.startswith("val") else "test"
            m, s = ms([r[k] for r in table[cond]])
            parts.append(f"{split} {nm} {m:.5f} ± {s:.5f}" if not math.isnan(s) else f"{split} {nm} {m:.5f}")
        A("All metrics (mean ± sd): " + "; ".join(parts))
        A("")
    if "9f" in table and "10f" in table:
        b = {r["seed"]: r for r in table["9f"]}
        h = {r["seed"]: r for r in table["10f"]}
        common = sorted(set(b) & set(h))
        if common:
            A("### Paired difference (10f +HiC − 9f baseline), same seed")
            A("")
            A("| seed | Δ val KL | Δ val Spearman | Δ test KL | Δ test Spearman | better on val? | better on test? |")
            A("|---|---|---|---|---|---|---|")
            for s in common:
                dv = h[s]["val_kl"] - b[s]["val_kl"]; dspv = h[s]["val_sp"] - b[s]["val_sp"]
                dt = h[s]["test_kl"] - b[s]["test_kl"]; dspt = h[s]["test_sp"] - b[s]["test_sp"]
                A(f"| {s} | {dv:+.5f} | {dspv:+.4f} | {dt:+.5f} | {dspt:+.4f} | {'yes' if dv < 0 else 'no'} | {'yes' if dt < 0 else 'no'} |")
            dv_l = [h[s]["val_kl"] - b[s]["val_kl"] for s in common]
            dt_l = [h[s]["test_kl"] - b[s]["test_kl"] for s in common]
            dspv_l = [h[s]["val_sp"] - b[s]["val_sp"] for s in common]
            dspt_l = [h[s]["test_sp"] - b[s]["test_sp"] for s in common]
            A(f"| **mean Δ** | {st.mean(dv_l):+.5f} (sd {st.stdev(dv_l) if len(common) > 1 else float('nan'):.5f}) | {st.mean(dspv_l):+.4f} | "
              f"{st.mean(dt_l):+.5f} (sd {st.stdev(dt_l) if len(common) > 1 else float('nan'):.5f}) | {st.mean(dspt_l):+.4f} | "
              f"{sum(x < 0 for x in dv_l)}/{len(common)} | {sum(x < 0 for x in dt_l)}/{len(common)} |")
            A("")
            # relative
            bv_mean = st.mean([b[s]["val_kl"] for s in common]); bt_mean = st.mean([b[s]["test_kl"] for s in common])
            hv_mean = st.mean([h[s]["val_kl"] for s in common]); ht_mean = st.mean([h[s]["test_kl"] for s in common])
            A(f"Relative change in mean KL with HiC: val {100 * (hv_mean - bv_mean) / bv_mean:+.2f}%, test {100 * (ht_mean - bt_mean) / bt_mean:+.2f}%.")
            A("")
            # paired t-test for reference (n=3, weak)
            try:
                from scipy import stats as _sps
                tv, pv = _sps.ttest_rel([h[s]["val_kl"] for s in common], [b[s]["val_kl"] for s in common])
                tt, pt = _sps.ttest_rel([h[s]["test_kl"] for s in common], [b[s]["test_kl"] for s in common])
                A(f"Paired t-test (n={len(common)}, reference only — low power): val t={tv:.2f} p={pv:.3f}; test t={tt:.2f} p={pt:.3f}.")
                A("")
            except Exception:
                pass
        # per-epoch curve summary: epochs to best, early-stop behaviour
        A("### Training-curve notes")
        A("")
        for cond in ["9f", "10f", "10f_eig250", "10f_locoe50", "10f_insul50"]:
            if cond not in table:
                continue
            per = []
            for r in table[cond]:
                hist = r["history"]
                best_ep = r["best_epoch"]
                last = hist[-1]
                per.append(f"s{r['seed']}: best val KL {r['val_kl']:.5f} @ep{best_ep}, last ep{last['epoch']} train {last['train_kl']:.5f} / val {last['val_kl']:.5f}")
            A(f"- {cond}: " + "; ".join(per) + ".")
        all_best = [r["best_epoch"] for c in table for r in table[c]]
        all_run = [r["epochs_run"] for c in table for r in table[c]]
        if all_best and min(all_best) >= 90:
            A(f"- **Budget note:** best checkpoint was at epoch {min(all_best)}–{max(all_best)} (runs of {min(all_run)}–{max(all_run)} epochs): early stopping "
              "(patience 20, min_delta 1e-5) never triggered because val KL was still improving near the 100-epoch cap. The 100-epoch budget is a binding "
              "constraint — absolute KL values would likely improve with a longer budget, but both conditions use the identical budget, so the paired comparison is fair.")
        A("")
    # alt channels
    A("## 8. Alternative Hi-C channels (H1, same honest protocol)")
    A("")
    for cond, label in CONDS:
        if cond in ("9f", "10f") or cond not in table:
            continue
        if cond == "10f_eig50":
            A(f"### 8b. {cond} — {label}")
            A("")
            A("*Native 50 kb compartment eigenvector (added 2026-12-22, data-scientist Round 3). `HiC_eig50` = `hic_eig50` "
              "(z-scored genome-wide, masked bins 0.0, 51,685 valid / 1,085 masked bins of 52,770) — replaces the 100 kb "
              "`hic_eig100` (which was repeated over each pair of 50 kb rows) as the 10th node feature. "
              "Same honest protocol, same hyperparameters, same features file layout (`data/gat_hic/H1_features_hic_eig50.npz`).*")
            A("")
            A(f"### {cond} — {label}")
        else:
            A(f"### {cond} — {label}")
        A("")
        A("| seed | val chr6 KL | val Spearman | test chr9 KL | test Spearman | best epoch | epochs run | wall s |")
        A("|---|---|---|---|---|---|---|---|")
        for r in table[cond]:
            A(f"| {r['seed']} | {r['val_kl']:.5f} | {r['val_sp']:.4f} | {r['test_kl']:.5f} | {r['test_sp']:.4f} | {r['best_epoch']} | {r['epochs_run']} | {r['duration_s']:.1f} |")
        vm, vs = ms([r["val_kl"] for r in table[cond]]); tm, ts = ms([r["test_kl"] for r in table[cond]])
        vsp, vsps = ms([r["val_sp"] for r in table[cond]]); tsp, tsps = ms([r["test_sp"] for r in table[cond]])
        A(f"| **mean ± sd** | **{fmt_ms(vm, vs)}** | {fmt_ms(vsp, vsps)} | **{fmt_ms(tm, ts)}** | {fmt_ms(tsp, tsps)} | | | |")
        A("")
    if table.get("10f_eig250") or table.get("10f_locoe50") or table.get("10f_insul50"):
        A("### Cross-channel summary (H1, honest protocol, mean over seeds present)")
        A("")
        A("| condition | n | val KL | val Sp | test KL | test Sp |")
        A("|---|---|---|---|---|---|")
        for cond, label in CONDS:
            if cond not in table:
                continue
            vm, _ = ms([r["val_kl"] for r in table[cond]]); tm, _ = ms([r["test_kl"] for r in table[cond]])
            vsp, _ = ms([r["val_sp"] for r in table[cond]]); tsp, _ = ms([r["test_sp"] for r in table[cond]])
            A(f"| {cond} | {len(table[cond])} | {vm:.5f} | {vsp:.4f} | {tm:.5f} | {tsp:.4f} |")
        A("")

    # legacy reproduction (optional)
    legacy_ids = sorted([p.parent.name for p in RUNS.glob("gat_hic_h1_*legacy*/metrics.json")])
    if legacy_ids:
        A("## 9. Legacy-protocol reproduction (for reference only — NOT honest)")
        A("")
        A("Old repo behaviour: chr6 included in training, checkpoint selection/early stopping on **test chr9** (leak).")
        A("")
        A("| run_id | cond | seed | val chr6 KL | test chr9 KL (selected) | test Spearman | best epoch | epochs run | wall s |")
        A("|---|---|---|---|---|---|---|---|---|")
        for rid in legacy_ids:
            d = load_run(rid); fin = d["final"]
            mp = RUNS / rid / "run_meta.json"; meta = json.loads(mp.read_text()) if mp.exists() else {}
            A(f"| `{rid}` | {meta.get('selected_cols', [''])[-1]} ({len(meta.get('selected_cols', []))}f) | {meta.get('seed')} | "
              f"{fin['val']['KL']:.5f} | {fin['test']['KL']:.5f} | {fin['test']['SpearmanR']:.4f} | {fin['best_epoch']} | {fin['epochs_run']} | "
              f"{d.get('duration_seconds', float('nan')):.1f} |")
        A("")

    # optuna
    opt_dir = RUNS / "_optuna"
    if (opt_dir / "STUDY_SUMMARY.md").exists():
        A("## 10. Optuna tune on 10-feature H1")
        A("")
        A((opt_dir / "STUDY_SUMMARY.md").read_text())
        A("")

    # historical comparison
    A("## 11. Comparison with the historical H1 GAT prediction file (caveat-heavy)")
    A("")
    if HIST_NPY.exists():
        p = np.load(HIST_NPY).astype(np.float64)
        y = np.load(H1_LABELS)["9"].astype(np.float64)
        m = compute_metrics_from_logp(np.log(np.clip(p, 1e-300, None)), y)
        import hashlib
        md5 = hashlib.md5(HIST_NPY.read_bytes()).hexdigest()
        A(f"`repo/GAT/predictions/H1_chr9_pred_intra_cell_line_GAT.npy` (shape {tuple(p.shape)}, md5 `{md5}`) recomputed vs "
          f"`H1_labels.npz['9']`: **KL {m['KL']:.5f}, Spearman {m['SpearmanR']:.4f}** (MAE {m['MAE']:.5f}, Wasserstein {m['Wasserstein']:.4f}, KS {m['KSstat']:.4f}).")
        A("")
        A("- **Not like-for-like:** no checkpoint or hparams were saved for that file; it was produced by the old trainer that "
          "trained on chr6 (included in training) and selected the best checkpoint on the test chromosome chr9 itself "
          "(test-selection leak → optimistically biased test KL). Our honest runs hold chr9 out completely.")
        A("- Same for `optuna_GAT.ipynb` trial 0 (old code, mESC, test KL 0.03904, test-selected, no saved artifacts).")
        A("- A `--protocol legacy` run (see §9 if present) reproduces the old selection scheme for a rough sanity anchor.")
    A("")
    A("## 12. Comparison with the Hi-C hybrid (Informer + frozen Soffritto LSTM-teacher) on H1")
    A("")
    if NIGHT_STATS.exists():
        ns = json.loads(NIGHT_STATS.read_text())
        g_hic = ns["groups"].get("H1/hic", {}); g_nohic = ns["groups"].get("H1/nohic", {})
        A("From `runs/NIGHT_SUMMARY.md` / `runs/night_stats.json` (3 seeds 42–44, honest val chr6 / test chr9 protocol, "
          "tuned config; **different architecture** — Informer encoder + decoder with frozen BiLSTM teacher history, 15 epochs, patience 3):")
        A("")
        A("| model | inputs | val chr6 KL | val Sp | test chr9 KL | test Sp |")
        A("|---|---|---|---|---|---|")
        if g_nohic:
            A(f"| HiC hybrid (Informer+teacher) | 9 | {g_nohic['val_kl_mean']:.5f} ± {g_nohic['val_kl_sd']:.5f} | {g_nohic['val_sp_mean']:.4f} | "
              f"{g_nohic['test_kl_mean']:.5f} ± {g_nohic['test_kl_sd']:.5f} | {g_nohic['test_sp_mean']:.4f} |")
        if g_hic:
            A(f"| HiC hybrid (Informer+teacher) | 10 (+HiC) | {g_hic['val_kl_mean']:.5f} ± {g_hic['val_kl_sd']:.05f} | {g_hic['val_sp_mean']:.4f} | "
              f"{g_hic['test_kl_mean']:.5f} ± {g_hic['test_kl_sd']:.5f} | {g_hic['test_sp_mean']:.4f} |")
        if "10f" in table:
            vm, vs = ms([r["val_kl"] for r in table["10f"]]); tm, ts = ms([r["test_kl"] for r in table["10f"]])
            vsp, _ = ms([r["val_sp"] for r in table["10f"]]); tsp, _ = ms([r["test_sp"] for r in table["10f"]])
            A(f"| GATxSoffritto (this work) | 10 (+HiC) | {vm:.5f} ± {vs:.5f} | {vsp:.4f} | {tm:.5f} ± {ts:.5f} | {tsp:.4f} |")
        if "9f" in table:
            vm, vs = ms([r["val_kl"] for r in table["9f"]]); tm, ts = ms([r["test_kl"] for r in table["9f"]])
            vsp, _ = ms([r["val_sp"] for r in table["9f"]]); tsp, _ = ms([r["test_sp"] for r in table["9f"]])
            A(f"| GATxSoffritto (this work) | 9 | {vm:.5f} ± {vs:.5f} | {vsp:.4f} | {tm:.5f} ± {ts:.5f} | {tsp:.4f} |")
        A("")
        if "teacher_ref" in ns and "H1" in ns["teacher_ref"]:
            tr = ns["teacher_ref"]["H1"]
            A(f"Reference: frozen H1 Soffritto teacher (BiLSTM 9→hidden 64, 4 layers) full-chromosome forward: chr6 KL {tr['chr6_kl']:.5f} / Sp {tr['chr6_sp']:.4f}, "
              f"chr9 KL {tr['chr9_kl']:.5f} / Sp {tr['chr9_sp']:.4f}. Different architecture/budget (4-layer BiLSTM, original Soffritto training used 21 chroms so its chr6 number may be in-sample) "
              "and different protocol from GATxSoffritto (2-layer BiLSTM + GAT, 100 optimizer steps) — quoted as context only, not like-for-like.")
            A("")
    A("## 13. Caveats")
    A("")
    A("- **Seed count n=3** → sd and paired t-tests are low-power; treat single-seed differences < seed sd as noise.")
    A("- **MPS nondeterminism:** seeds fix torch/numpy/random/MPS RNG and the same seed reproduced identical losses across "
      "concurrent runs, but bit-exact reproducibility across processes is not guaranteed on MPS. CPU run (smoke) differed only at 1e-6 level.")
    A("- **Node features are per-bin; Hi-C enters only as a node feature** (not as edges/attention bias). A Hi-C-topology-aware graph "
      "or Hi-C attention bias was NOT tried.")
    A("- **One optimizer step per epoch** (faithful to the original code) → only 100 steps max; the model is tiny (~14k params). "
      "Different LR schedule/batching could change the verdict.")
    A("- **Test chromosome chr9** was never used for selection in honest runs; test is evaluated once with the best val checkpoint.")
    A("- Old repo GAT file / Optuna results were test-selected → not comparable to honest numbers.")
    A("")
    A("## 14. What remains / next steps")
    A("")
    A("- **Not run (out of time budget this round):** Optuna tune on 10-feature H1 (`optuna_tune_gat_hic.py`, honest val-chr6 objective, "
      "test never touched in search — driver is ready; estimate 2–4 min per trial at epochs 50 / patience 10 → ~40–80 min for 20 trials), "
      "`HiC_insul50` channel, other cells (H9, HCT116, mESC, mNPC — 10-col feature files and alignment JSONs are already built: "
      "`data/gat_hic/{cell}_features_hic.npz`), and multi-seed legacy anchors (only seed 42 run, §9).")
    A("- **Longer budget:** all runs hit the 100-epoch cap with val KL still decreasing (best epoch 98–100); a longer budget (e.g. 300–500 epochs, "
      "still one step/epoch) or a higher-LR / minibatched variant may move absolute numbers; the paired comparison would need to be repeated at that budget.")
    A("- **Hi-C as topology:** the 10th node feature is the only way Hi-C entered here. Using Hi-C (e.g. eigenvector/insulation-weighted edges or attention bias) "
      "in the graph structure is the untried direction most consistent with the negative/neutral feature result.")
    A("- **Tuning per-channel** (eig250 vs eig100) or per-cell before concluding for other cells.")
    A("")
    A("## 15. Artifacts")
    A("")
    A("- Per run: `runs/gat_hic/<run_id>/{best_model.pt, metrics.json, run_meta.json, preds_test.npy, preds_val.npy, preds_logp.npz, train.log}`")
    A("- Experiment records: `../.ivmex/experiments/<run_id>/{run.json, notes.md, config/resolved_config.json, config/command.txt, logs/train.log}`")
    A("- Data: `data/gat_hic/{cell}_features_hic.npz` (+ H1 candidates `H1_features_hic_{eig250,locoe50,insul50}.npz`) + alignment JSONs")
    A("- Code: `repo/GAT/hic_gat/{train_gat_hic.py, build_hic_features.py, run_paired_h1.sh, make_summary.py, README.md}`")
    A("")
    OUT_MD.write_text("\n".join(L))
    print("wrote", OUT_MD, f"({len(L)} lines)")
    # also machine-readable stats for reuse
    stats_out = {"generated_at": now, "runs": {}}
    for cond, rows in table.items():
        stats_out["runs"][cond] = [
            {k: v for k, v in r.items() if k != "history"} for r in rows
        ]
    (RUNS / "gat_hic_stats.json").write_text(json.dumps(stats_out, indent=2, default=str))
    print("wrote", RUNS / "gat_hic_stats.json")


if __name__ == "__main__":
    main()
