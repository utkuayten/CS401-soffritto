#!/usr/bin/env python
"""Round 3 assembly: validate the hic_eig50 outputs of all 5 cells, write
EIG50_SUMMARY.md, a diagnostic figure, and merge Round-3 records into
QC.json / QC.md / STATUS.json without touching other cells' existing records.

Reads  data/hic/features/{cell}_hic50kb.csv, data/{cell}_genomic_hic.csv,
       data/hic/features/{cell}_qc.eig50.json
Optionally compares against pre-Round-3 backups in /private/tmp/ivmex/r3_backups
(text/numeric invariance of pre-existing columns).
"""
import datetime, hashlib, json, os
import numpy as np
import pandas as pd

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
FEAT = f"{ROOT}/data/hic/features"
AUG = f"{ROOT}/data"
REPO = f"{ROOT}/repo/transofritto/data"
BACKUP = "/private/tmp/ivmex/r3_backups"
CELLS = ["H1", "H9", "HCT116", "mESC", "mNPC"]
NOW = datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()


def atomic_write_text(path, text):
    tmp = path + ".tmp_assemble"
    with open(tmp, "w", newline="") as fh:
        fh.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1) + "\n")


def corr(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None, int(ok.sum())
    xx, yy = x[ok], y[ok]
    if xx.std() == 0 or yy.std() == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(xx, yy)[0, 1]), int(ok.sum())


def validate_cell(cell):
    feat_csv = f"{FEAT}/{cell}_hic50kb.csv"
    aug_csv = f"{AUG}/{cell}_genomic_hic.csv"
    repo_csv = f"{REPO}/{cell}_genomic.csv"
    feat = pd.read_csv(feat_csv)
    aug = pd.read_csv(aug_csv)
    repo = pd.read_csv(repo_csv)
    n = len(repo)
    v = {"cell": cell, "n_rows_repo": int(n), "n_rows_feat": int(len(feat)),
         "n_rows_aug": int(len(aug)),
         "rows_equal_repo": bool(len(feat) == n and len(aug) == n)}
    assert v["rows_equal_repo"]
    cd = bool((feat["chrom"].values == repo["chrom"].values).all()
              and (feat["date"].values == repo["date"].values).all()
              and (aug["chrom"].values == repo["chrom"].values).all()
              and (aug["date"].values == repo["date"].values).all())
    v["chrom_date_identical"] = cd
    assert cd
    assert list(feat.columns[-3:]) == ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"]
    assert aug.columns[-1] == "HiC_eig50"
    assert list(aug.columns[:len(repo.columns)]) == list(repo.columns)

    # exact text prefixes
    with open(feat_csv, newline="") as fh:
        flines = fh.read().split("\n")[:-1]
    with open(aug_csv, newline="") as fh:
        alines = fh.read().split("\n")[:-1]
    with open(repo_csv, newline="") as fh:
        rlines = fh.read().split("\n")[:-1]
    v["repo_27_columns_byte_identical_aug"] = all(alines[i].startswith(rlines[i] + ",") for i in range(n + 1))
    assert v["repo_27_columns_byte_identical_aug"]
    v["base_27_numeric_identical"] = True
    for col in repo.columns:
        if repo[col].dtype.kind in "fi":
            if not np.allclose(aug[col].values, repo[col].values, equal_nan=True):
                v["base_27_numeric_identical"] = False
        elif not (aug[col].values == repo[col].values).all():
            v["base_27_numeric_identical"] = False
    assert v["base_27_numeric_identical"]
    # compare to pre-round-3 backups if present
    bf = f"{BACKUP}/{cell}_hic50kb.csv"
    ba = f"{BACKUP}/{cell}_genomic_hic.csv"
    if os.path.exists(bf) and os.path.exists(ba):
        with open(bf, newline="") as fh:
            bfl = fh.read().split("\n")[:-1]
        with open(ba, newline="") as fh:
            bal = fh.read().split("\n")[:-1]
        assert len(bfl) == n + 1 and len(bal) == n + 1
        v["existing_feature_columns_byte_identical"] = all(flines[i].startswith(bfl[i] + ",") for i in range(n + 1))
        v["existing_aug_columns_byte_identical"] = all(alines[i].startswith(bal[i] + ",") for i in range(n + 1))
        bfeat = pd.read_csv(bf); baug = pd.read_csv(ba)
        num_ok = True
        for col in bfeat.columns:
            if bfeat[col].dtype.kind in "fi":
                if not np.allclose(feat[col].values, bfeat[col].values, equal_nan=True):
                    num_ok = False
            elif not (feat[col].values == bfeat[col].values).all():
                num_ok = False
        for col in baug.columns:
            if baug[col].dtype.kind in "fi":
                if not np.allclose(aug[col].values, baug[col].values, equal_nan=True):
                    num_ok = False
            elif not (aug[col].values == baug[col].values).all():
                num_ok = False
        v["existing_columns_numeric_identical"] = num_ok
        v["existing_column_counts"] = {"feature_before": int(bfeat.shape[1]), "feature_after": int(feat.shape[1]),
                                        "aug_before": int(baug.shape[1]), "aug_after": int(aug.shape[1])}
        v["original_sha256_backup"] = {"feature": hashlib.sha256(open(bf, "rb").read()).hexdigest(),
                                        "aug": hashlib.sha256(open(ba, "rb").read()).hexdigest()}
        assert v["existing_feature_columns_byte_identical"] and v["existing_aug_columns_byte_identical"] and num_ok
    else:
        v["existing_feature_columns_byte_identical"] = None
        v["existing_aug_columns_byte_identical"] = None

    # new column checks
    raw = feat["hic_eig50_raw"].values.astype(float)
    val = feat["hic_eig50"].values.astype(float)
    vld = feat["hic_eig50_valid"].values.astype(int)
    hi = aug["HiC_eig50"].values.astype(float)
    assert set(np.unique(vld)).issubset({0, 1})
    assert np.array_equal(np.isfinite(raw), vld == 1), "raw finite != valid"
    assert np.isfinite(hi).all() and np.isfinite(val).all()
    assert (val[~np.isfinite(raw)] == 0.0).all() and (val[np.isfinite(raw)] != 0.0).all()
    assert np.allclose(hi, val, rtol=1e-8, atol=1e-12)
    v["HiC_eig50_finite_no_nan_inf"] = True
    v["HiC_eig50_nan_or_inf"] = 0
    v["zero_feature_where_valid0"] = True
    v["valid_rows_zero_feature"] = int(((vld == 1) & (val == 0.0)).sum())
    v["valid_rows_nonzero_feature"] = int(((vld == 1) & (val != 0.0)).sum())
    v["invalid_rows_nonzero_feature"] = int(((vld == 0) & (val != 0.0)).sum())
    vv = val[vld == 1]
    v["mean_valid"] = float(vv.mean()); v["sd_valid"] = float(vv.std())
    v["min_valid"] = float(vv.min()); v["max_valid"] = float(vv.max())
    v["n_valid"] = int(vld.sum()); v["frac_valid"] = float(vld.mean())
    # status per feature column
    v["columns"] = {"feature_csv_total": int(feat.shape[1]), "feature_csv_appended": ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"],
                    "aug_csv_total": int(aug.shape[1]), "aug_csv_appended": ["HiC_eig50"]}
    return v, feat, aug, repo


def per_chrom_summary(cell, feat, repo, qc):
    valid = feat["hic_eig50_valid"].values == 1
    out = {}
    for ch in [f"chr{i}" for i in range(1, 30) if f"chr{i}" in qc["per_chrom"]]:
        cn = int(ch[3:])
        m = feat["chrom"].values == cn
        vm = valid[m]
        r_ts, n_ts = corr(feat["hic_eig50"].values[m][vm], repo["2-stage"].values[m][vm])
        r_gd, n_gd = corr(feat["hic_eig50"].values[m][vm], repo["gene_density"].values[m][vm])
        r100 = None; n100 = 0
        if "hic_eig100" in feat.columns:
            ok = vm & (feat["hic_eig100_valid"].values[m] == 1) & np.isfinite(feat["hic_eig100"].values[m])
            r100, n100 = corr(feat["hic_eig50"].values[m][ok], feat["hic_eig100"].values[m][ok])
        a = qc["per_chrom"][ch]
        out[ch] = {"n_bins": a.get("n_bins"), "n_keep": a.get("n_keep"),
                   "n_csv_rows": int(m.sum()), "n_valid_rows": int(vm.sum()),
                   "r_2stage": r_ts, "r_gene_density": r_gd, "r_eig100": r100,
                   "flipped": a.get("flipped"), "normalization_used": a.get("normalization_used"),
                   "fallback_used": a.get("fallback_used"),
                   "eigval_abs_1": a.get("eigval_abs_1"), "eigval_abs_2": a.get("eigval_abs_2"),
                   "frac_var_1": a.get("frac_var_1"), "frac_var_2": a.get("frac_var_2"),
                   "status": a.get("status")}
    return out


def make_figure(cells_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 2, figsize=(13, 14), dpi=110, constrained_layout=True)
    for row, cell in enumerate(CELLS):
        feat, repo = cells_data[cell]
        m = feat["chrom"].values == 1
        d = feat.loc[m]
        dt = repo.loc[m].reset_index(drop=True)
        x = d["date"].values / 1e6
        valid = d["hic_eig50_valid"].values == 1
        e50 = d["hic_eig50"].values.astype(float)
        e100 = d["hic_eig100"].values.astype(float)
        ts = dt["2-stage"].values.astype(float)
        # z-score within chr1 over rows valid for all three (for visual comparability);
        # plot on the full 50 kb grid with NaN in missing bins so lines break at gaps
        ok = valid & np.isfinite(e100) & np.isfinite(ts)
        grid_n = int(d["date"].max() // 50000) + 1
        xg = np.arange(grid_n) * 50000 / 1e6
        idx = (d["date"].values // 50000).astype(int)
        def on_grid(a):
            g = np.full(grid_n, np.nan)
            g[idx[ok]] = (a[ok] - a[ok].mean()) / a[ok].std()
            return g
        ax = axes[row, 0]
        ax.plot(xg, on_grid(ts), color="#888888", lw=0.6, label="2-stage (z)")
        ax.plot(xg, on_grid(e100), color="#1f77b4", lw=0.6, alpha=0.85, label="hic_eig100 (z)")
        ax.plot(xg, on_grid(e50), color="#d62728", lw=0.6, alpha=0.75, label="hic_eig50 (z)")
        r50, _ = corr(e50[valid], ts[valid])
        r100, _ = corr(e100[np.isfinite(e100)], ts[np.isfinite(e100)])
        ax.set_title(f"{cell} chr1 — r(eig50,2-stage)={r50:.3f}, r(eig100,2-stage)={r100:.3f}", fontsize=9)
        ax.set_ylabel("z-score (chr1)")
        ax.tick_params(labelsize=7)
        if row == 4:
            ax.set_xlabel("chr1 position (Mb)")
        if row == 0:
            ax.legend(fontsize=6, ncol=3, loc="upper right")
        ax2 = axes[row, 1]
        ax2.scatter(e50[valid], ts[valid], s=2, alpha=0.3, color="#d62728", edgecolors="none")
        ax2.set_xlabel("hic_eig50 (z)")
        ax2.set_ylabel("2-stage")
        ax2.set_title(f"{cell} chr1: eig50 vs 2-stage (r={r50:.3f}, n={int(valid.sum())})", fontsize=9)
        ax2.tick_params(labelsize=7)
    fig.suptitle("Round 3 — 50 kb compartment eigenvector (hic_eig50) vs 100 kb eigenvector and 2-stage, chr1", fontsize=11)
    out = f"{FEAT}/eig50_diagnostic_chr1.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    qc_path = f"{FEAT}/QC.json"
    status_path = f"{ROOT}/data/hic/STATUS.json"
    qc = json.load(open(qc_path))
    status = json.load(open(status_path))
    qc_before = json.loads(json.dumps(qc))
    st_before = json.loads(json.dumps(status))

    validations = {}
    summaries = {}
    per_chrom_all = {}
    cells_data = {}
    for cell in CELLS:
        v, feat, aug, repo = validate_cell(cell)
        q = json.load(open(f"{FEAT}/{cell}_qc.eig50.json"))
        pc = per_chrom_summary(cell, feat, repo, q)
        valid = feat["hic_eig50_valid"].values == 1
        val = feat["hic_eig50"].values.astype(float)
        r_ts, n_ts = corr(val[valid], repo["2-stage"].values[valid])
        r_gd, n_gd = corr(val[valid], repo["gene_density"].values[valid])
        r100 = None; n100 = 0
        if "hic_eig100" in feat.columns:
            ok = valid & (feat["hic_eig100_valid"].values == 1) & np.isfinite(feat["hic_eig100"].values)
            r100, n100 = corr(val[ok], feat["hic_eig100"].values[ok])
        r250 = None
        if "hic_eig250" in feat.columns:
            ok2 = valid & (feat["hic_eig250_valid"].values == 1) & np.isfinite(feat["hic_eig250"].values)
            r250, _ = corr(val[ok2], feat["hic_eig250"].values[ok2])
        rr = {c: d["r_2stage"] for c, d in pc.items() if d["r_2stage"] is not None}
        cmin = min(rr, key=rr.get); cmax = max(rr, key=rr.get)
        flags = {c: float(r) for c, r in rr.items() if r < 0.4}
        summ = {"cell": cell,
                "rows": int(len(feat)),
                "n_valid_rows": int(valid.sum()),
                "frac_valid_rows": float(valid.mean()),
                "valid_pct": round(100 * float(valid.mean()), 2),
                "mean_valid": float(val[valid].mean()),
                "sd_valid": float(val[valid].std()),
                "min_valid": float(val[valid].min()),
                "max_valid": float(val[valid].max()),
                "r_2stage": r_ts, "n_2stage": n_ts,
                "r_eig100": r100, "n_eig100": n100,
                "r_gene_density": r_gd, "n_gene_density": n_gd,
                "r_eig250": r250,
                "per_chrom_r_2stage_min": {"chrom": cmin, "r": float(rr[cmin])},
                "per_chrom_r_2stage_max": {"chrom": cmax, "r": float(rr[cmax])},
                "flagged_chroms_r_lt_0.4": flags,
                "fallback_chroms": {c: d["fallback_used"] for c, d in pc.items() if d["fallback_used"]},
                "runtime_sec": q.get("runtime_sec")}
        # cross-check with per-cell QC json summary
        qs = q["summary"]["hic_eig50"]
        assert abs(qs["r_2stage"] - r_ts) < 1e-9 and abs(qs["sd"] - summ["sd_valid"]) < 1e-9
        summaries[cell] = summ
        per_chrom_all[cell] = pc
        validations[cell] = v
        cells_data[cell] = (feat, repo)
        # add validation into per-cell qc.eig50.json (idempotent)
        q["validation_assembly"] = v
        q["summary"]["hic_eig50"]["per_chrom_r_2stage"] = {
            "min": float(rr[cmin]), "min_chrom": cmin, "max": float(rr[cmax]), "max_chrom": cmax,
            "flagged_r_lt_0.4": flags}
        atomic_write_json(f"{FEAT}/{cell}_qc.eig50.json", q)
        print(f"[assemble] {cell}: valid={summ['n_valid_rows']}/{summ['rows']} ({summ['valid_pct']}%) "
              f"r2stage={r_ts:.3f} rE100={r100 if r100 is None else round(r100,3)} "
              f"rGD={r_gd:.3f} min={cmin}:{rr[cmin]:.3f} max={cmax}:{rr[cmax]:.3f} flags={flags}", flush=True)

    # ---------------- figure ----------------
    fig_path = make_figure(cells_data)

    # ---------------- EIG50_SUMMARY.md ----------------
    lines = []
    lines.append("# Round 3 — 50 kb A/B compartment eigenvector (`hic_eig50`)\n")
    lines.append(f"Generated {NOW}. Script: `data/hic/scripts/hic_features_eig50.py` (compute) + "
                 "`data/hic/scripts/assemble_eig50.py` (validation + merge).\n")
    lines.append("Recipe (identical to `hic_eig100` but on the **50 kb balanced cis matrix**, per chromosome): "
                 "`compartment_eig(M50, ignore_diags=2, min_cov=0.10)` from `hic_features.py` "
                 "(E(d)=nanmean of diagonal d, O/E=M/E(|i-j|), mask |i-j|<=2, keep bins with >=10% finite off-band "
                 "partners, NaN->0, column-centre, correlation matrix over kept bins, eigenvector of largest "
                 "|eigenvalue|, z-score over kept 50 kb bins of that chromosome); sign oriented per chromosome so "
                 "Pearson r(eig, `2-stage`) > 0 (no `target_*` used); mapped to CSV rows by `date // 50000` "
                 "(verified against hictkpy 50 kb bin starts). Bins not kept/masked: NaN in `hic_eig50_raw`, 0.0 in "
                 "`hic_eig50`, `hic_eig50_valid=0`. Memory: one chromosome at a time, `OPENBLAS_NUM_THREADS=1`, "
                 "`gc.collect()` per chromosome; peak RSS ~1.4–2.0 GB across cells.\n")
    lines.append("Files: `data/hic/features/{cell}_hic50kb.csv` (+ `hic_eig50_raw,hic_eig50,hic_eig50_valid` at end), "
                 "`data/{cell}_genomic_hic.csv` (+ `HiC_eig50` at end), "
                 "`data/hic/features/{cell}_qc.eig50.json`, figure `data/hic/features/eig50_diagnostic_chr1.png`.\n")

    lines.append("## Overall summary\n")
    lines.append("| cell | rows | valid rows | valid % | mean ± sd (valid) | r(eig50, 2-stage) | r(eig50, eig100) | r(eig50, gene_density) | r(eig50, eig250) | min per-chrom r(2-stage) | max per-chrom r(2-stage) | flagged chroms (r<0.4) | runtime (s) |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|")
    for cell in CELLS:
        s = summaries[cell]
        fl = ", ".join(f"{c}={r:.3f}" for c, r in s["flagged_chroms_r_lt_0.4"].items()) or "none"
        mn = s["per_chrom_r_2stage_min"]; mx = s["per_chrom_r_2stage_max"]
        lines.append(f"| {cell} | {s['rows']:,} | {s['n_valid_rows']:,} | {s['valid_pct']:.2f}% | "
                     f"{s['mean_valid']:.4f} ± {s['sd_valid']:.4f} | {s['r_2stage']:.3f} | "
                     f"{s['r_eig100']:.3f} | {s['r_gene_density']:.3f} | "
                     f"{'n/a' if s['r_eig250'] is None else format(s['r_eig250'], '.3f')} | "
                     f"{mn['chrom']} {mn['r']:.3f} | {mx['chrom']} {mx['r']:.3f} | {fl} | {s['runtime_sec']} |")
    lines.append("")
    lines.append("Genome-wide correlations are Pearson r over CSV rows where `hic_eig50_valid=1` (and the paired feature "
                 "is valid/finite). Mean/sd are over valid rows; z-scoring is per chromosome over kept 50 kb bins "
                 "(existing recipe), so per-chrom means are ~0 and per-chrom sd ~1 while genome-wide mean/sd stay "
                 "near 0/1 (weighted across valid bins).\n")

    lines.append("## Flagged / special chromosomes\n")
    lines.append("- **H9 chr4 — flagged, UNRELIABLE at 50 kb**: r(eig50, 2-stage) = **0.177**, r(eig50, eig100) = **0.247**, "
                 "r(eig50, gene_density) = 0.090. Diagnosis: the top two correlation-matrix eigenvalues are nearly "
                 "degenerate (λ1=56.1, frac 0.0149; λ2=47.7, frac 0.0126) and the rank-1 eigenvector is not the A/B "
                 "mode; the rank-2 eigenvector tracks 2-stage at |r|=0.781 and eig100 at 0.954 (opposite sign) → "
                 "degenerate-mode ordering issue, not a mapping bug. eig100 (r=0.815) and eig250 are fine; consider "
                 "masking H9 chr4 `HiC_eig50` or using `HiC_eig250`/`eig100` for chr4.")
    lines.append("- **H9 chr9 — flagged (weak)**: r(eig50, 2-stage) = **0.312**, r(eig50, eig100) = 0.812, r(eig50, gene_density) = 0.145. "
                 "Consistent with the known weak chr9 at 100 kb (r=0.329); same biology/sparsity, 50 kb tracks eig100.")
    lines.append("- **H9 chr21 — flagged (unreliable, known)**: r(eig50, 2-stage) = **0.018**, r(eig50, eig100) = 0.812, "
                 "r(eig50, gene_density) = 0.092, r(eig50, eig250) = -0.271. Same chromosome flagged in Round 2 for "
                 "eig100 (r=0.055); both eig100 and eig50 are unreliable on H9 chr21, while eig250 is usable "
                 "(r(2-stage)=0.624, n_keep=156).")
    lines.append("- **HCT116 chr15 — fallback SCALE at 50 kb**: KR weights are all-NaN on chr15 at 50 kb (0 finite "
                 "weights; same issue as Round 2 locoe50). `hic_eig50` for chr15 was computed with the `SCALE` "
                 "normalization (valid rows 1,530/1,531; r(2-stage)=0.868, r(gene_density)=0.275). Flagged in QC "
                 "(`normalization_used=SCALE`, `fallback_used=SCALE`); eig100/eig250 for chr15 remain KR and are normal. "
                 "HCT116 weakest other chromosome: chr4 r=0.581.")
    lines.append("- **H1 chr7** (r=0.647) and **mNPC chr13** (r=0.721) are the weakest non-flagged chromosomes, "
                 "consistent with their Round-2 eig100 weakness (H1 chr7 0.756; mNPC chr13 0.71).")
    lines.append("")

    lines.append("## Per-chromosome detail (all cells)\n")
    for cell in CELLS:
        lines.append(f"### {cell}\n")
        lines.append("| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---|")
        for ch, d in per_chrom_all[cell].items():
            f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
            flip = "yes" if d["flipped"] else "no"
            norm = d["normalization_used"] or ""
            if d["fallback_used"]:
                norm += " (fallback)"
            lines.append(f"| {ch} | {d['n_keep']}/{d['n_bins']} | {d['n_valid_rows']}/{d['n_csv_rows']} | "
                         f"{f3(d['r_2stage'])} | {f3(d['r_gene_density'])} | {f3(d['r_eig100'])} | {flip} | {norm} |")
        lines.append("")

    lines.append("## Validation checks (final CSVs vs repo CSVs)\n")
    lines.append("| cell | rows feat=aug=repo | chrom/date identical | base 27 cols byte+numeric identical | pre-existing cols byte+numeric identical | HiC_eig50 finite (NaN/Inf) | zero only where valid=0 | valid rows zero-valued | mean ± sd valid |")
    lines.append("|---|---:|---|---|---|---|---:|---:|---|")
    for cell in CELLS:
        v = validations[cell]
        lines.append(f"| {cell} | {v['n_rows_feat']} = {v['n_rows_aug']} = {v['n_rows_repo']} | "
                     f"{v['chrom_date_identical']} | {v['repo_27_columns_byte_identical_aug']}/{v['base_27_numeric_identical']} | "
                     f"{v.get('existing_feature_columns_byte_identical')}/{v.get('existing_columns_numeric_identical')} | "
                     f"{v['HiC_eig50_finite_no_nan_inf']} ({v['HiC_eig50_nan_or_inf']}) | {v['zero_feature_where_valid0']} | "
                     f"{v['valid_rows_zero_feature']} | {v['mean_valid']:.4f} ± {v['sd_valid']:.4f} |")
    lines.append("")
    lines.append("Column counts after Round 3: "
                 + "; ".join(f"{c}: feature {validations[c]['columns']['feature_csv_total']} cols, aug {validations[c]['columns']['aug_csv_total']} cols"
                             for c in CELLS) + ".\n")
    lines.append("## Caveats\n")
    lines.append("- 50 kb matrices are much sparser than 100 kb; the coverage filter keeps 64%–99% of 50 kb bins per "
                 "chromosome (worst chr22 ~64–74%, H9 chr13 78%, HCT116/H1 chr22 ~64–72%). Masked/low-coverage bins "
                 "are NaN in raw and 0.0 with `valid=0` (valid rows are 97.9%–99.7% of CSV rows because the repo CSV "
                 "itself is already filtered to bins with features).")
    lines.append("- Per-chromosome z-scoring follows the existing `hic_eig100` recipe exactly; genome-wide valid mean "
                 "is within ±0.034 of 0 and sd 0.998–1.007 for all cells.")
    lines.append("- `HiC` remains `hic_eig100` unchanged for provenance; `HiC_eig50` is appended at the end of the "
                 "augmented CSVs and `hic_eig50_raw,hic_eig50,hic_eig50_valid` at the end of the feature CSVs. "
                 "Existing columns were verified byte-identical/numerically identical to pre-Round-3 files "
                 "(backups in `/private/tmp/ivmex/r3_backups` and repo CSV).")
    lines.append("- `hic_eig50` is a drop-in 10th feature (`HiC_eig50`) for all cells (finite everywhere, 0.0 where "
                 "invalid, validity mask available in feature CSV), but H9 chr4 (degenerate leading eigenvector) and "
                 "H9 chr21 (and weaker chr9) should be handled (masked or replaced) if used as-is; HCT116 chr15 relies "
                 "on the SCALE fallback.")
    lines.append("")
    lines.append(f"Diagnostic figure: `{fig_path}` (chr1 per cell: z-scored 2-stage / eig100 / eig50 and eig50 vs 2-stage scatter).\n")
    summary_md = f"{FEAT}/EIG50_SUMMARY.md"
    atomic_write_text(summary_md, "\n".join(lines) + "\n")
    print(f"[assemble] wrote {summary_md}", flush=True)

    # ---------------- append QC.md section (idempotent markers) ----------------
    qc_md_path = f"{FEAT}/QC.md"
    qc_md = open(qc_md_path).read()
    start = "<!-- ROUND3-EIG50-START -->"
    end = "<!-- ROUND3-EIG50-END -->"
    sec = []
    sec.append(start)
    sec.append("## Round 3 — 50 kb eigenvector (`hic_eig50`)\n")
    sec.append(f"Generated {NOW}. Full details: [`EIG50_SUMMARY.md`](EIG50_SUMMARY.md), per-cell machine-readable QC: "
               "`{cell}_qc.eig50.json`; figure `eig50_diagnostic_chr1.png`. Columns added: `hic_eig50_raw,hic_eig50,hic_eig50_valid` "
               "at end of `{cell}_hic50kb.csv`; `HiC_eig50` at end of `data/{cell}_genomic_hic.csv` (existing columns unchanged).\n")
    sec.append("| cell | valid rows | valid % | mean ± sd | r(eig50, 2-stage) | r(eig50, eig100) | r(eig50, gene_density) | min per-chrom r(2-stage) | flagged (r<0.4) | runtime (s) |")
    sec.append("|---|---:|---:|---|---:|---:|---:|---|---|---:|")
    for cell in CELLS:
        s = summaries[cell]
        mn = s["per_chrom_r_2stage_min"]
        fl = ", ".join(f"{c}={r:.3f}" for c, r in s["flagged_chroms_r_lt_0.4"].items()) or "none"
        sec.append(f"| {cell} | {s['n_valid_rows']:,}/{s['rows']:,} | {s['valid_pct']:.2f}% | {s['mean_valid']:.4f} ± {s['sd_valid']:.4f} | "
                   f"{s['r_2stage']:.3f} | {s['r_eig100']:.3f} | {s['r_gene_density']:.3f} | {mn['chrom']} {mn['r']:.3f} | {fl} | {s['runtime_sec']} |")
    sec.append("")
    sec.append("- H9 chr4 is unreliable at 50 kb (r=0.177 with 2-stage, r=0.247 with eig100; near-degenerate top eigenvalues 56.1 vs 47.7; rank-2 eigenvector gives |r|=0.781 with 2-stage / 0.954 with eig100). H9 chr9 r=0.312 and chr21 r=0.018 are weak (chr21 known weak at 100 kb too, r=0.055; eig250 r=0.624 usable).")
    sec.append("- HCT116 chr15: KR weights all-NaN at 50 kb → eig50 computed with SCALE fallback (r(2-stage)=0.868); flagged in `HCT116_qc.eig50.json`.")
    sec.append("- Validation: all 5 cells rows feat=aug=repo; `chrom`,`date` identical; repo 27 columns and pre-existing feature/augmented columns byte-identical + numerically identical; `HiC_eig50` finite (0 NaN/Inf), zero only where valid=0; valid rows zero-valued = 0; per-cell valid mean ± sd reported above (per-chromosome z-score recipe, genome-wide mean ≈0, sd ≈1).")
    sec.append("- `HiC` (=hic_eig100) unchanged. `HiC_eig50` is a drop-in 10th feature, with the H9 chr4/chr9/chr21 caveats above.")
    sec.append(end)
    block = "\n".join(sec) + "\n"
    if start in qc_md and end in qc_md:
        pre = qc_md.split(start)[0]
        post = qc_md.split(end)[1]
        qc_md_new = pre + block + post.lstrip("\n")
    else:
        qc_md_new = qc_md.rstrip("\n") + "\n\n" + block
    atomic_write_text(qc_md_path, qc_md_new)
    print(f"[assemble] updated {qc_md_path}", flush=True)

    # ---------------- merge QC.json ----------------
    for cell in CELLS:
        s = summaries[cell]
        v = validations[cell]
        qc["cells"][cell]["round3_eig50"] = {
            "feature": "hic_eig50", "round": 3, "updated": NOW,
            "files": {"qc_json": f"{FEAT}/{cell}_qc.eig50.json",
                      "features_csv": f"{FEAT}/{cell}_hic50kb.csv",
                      "augmented_csv": f"{AUG}/{cell}_genomic_hic.csv"},
            "columns_appended": {"features_csv": ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"],
                                 "augmented_csv": ["HiC_eig50"]},
            "params": {"bin_size_bp": 50000, "ignore_diags": 2, "min_cov": 0.10,
                       "zscore": "per chromosome over kept 50kb bins",
                       "orient_ref": "2-stage (per-chromosome Pearson r, flip if r<0)",
                       "mapping": "index = date // 50000 (verified vs hictkpy 50 kb bin starts)",
                       "memory": "one chromosome at a time, gc.collect(), OPENBLAS_NUM_THREADS=1"},
            "summary": s,
            "per_chrom": {c: {k: d[k] for k in ["n_bins", "n_keep", "n_csv_rows", "n_valid_rows", "r_2stage",
                                                 "r_gene_density", "r_eig100", "flipped", "normalization_used",
                                                 "fallback_used", "status"]} for c, d in per_chrom_all[cell].items()},
            "validation": v,
            "runtime_sec": s["runtime_sec"],
        }
    qc["updated"] = NOW
    r3 = qc.setdefault("round3_eig50_cells", [])
    for c in CELLS:
        if c not in r3:
            r3.append(c)
    # ensure existing records untouched
    for cell in CELLS:
        for k, val0 in qc_before["cells"][cell].items():
            if k == "round3_eig50":
                continue
            assert qc["cells"][cell][k] == val0, f"QC.json existing key modified: {cell}.{k}"
    atomic_write_json(qc_path, qc)
    print(f"[assemble] merged into {qc_path}", flush=True)

    # ---------------- merge STATUS.json ----------------
    status.setdefault("cells", {})
    for cell in CELLS:
        s = summaries[cell]
        v = validations[cell]
        status["cells"][cell]["round3_eig50"] = {
            "status": "done", "round": 3, "updated": NOW, "agent": "data-scientist",
            "feature": "hic_eig50",
            "rows": s["rows"], "valid_rows": s["n_valid_rows"], "valid_pct": s["valid_pct"],
            "mean_valid": s["mean_valid"], "sd_valid": s["sd_valid"],
            "r_2stage": s["r_2stage"], "r_eig100": s["r_eig100"],
            "r_gene_density": s["r_gene_density"], "r_eig250": s["r_eig250"],
            "per_chrom_r_2stage_min": s["per_chrom_r_2stage_min"],
            "per_chrom_r_2stage_max": s["per_chrom_r_2stage_max"],
            "flagged_chroms_r_lt_0.4": s["flagged_chroms_r_lt_0.4"],
            "fallback_chroms": s["fallback_chroms"],
            "columns_appended": {"features_csv": ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"],
                                 "augmented_csv": ["HiC_eig50"]},
            "files": {"qc_eig50_json": f"{FEAT}/{cell}_qc.eig50.json",
                      "features_csv": f"{FEAT}/{cell}_hic50kb.csv",
                      "augmented_csv": f"{AUG}/{cell}_genomic_hic.csv"},
            "validation": {k: v[k] for k in ["rows_equal_repo", "chrom_date_identical",
                                             "repo_27_columns_byte_identical_aug", "existing_feature_columns_byte_identical",
                                             "HiC_eig50_finite_no_nan_inf", "zero_feature_where_valid0"]},
            "runtime_sec": s["runtime_sec"],
            "scripts": ["hic_features_eig50.py", "assemble_eig50.py"],
        }
    status["updated"] = NOW
    status["round3_eig50"] = {"status": "done", "round": 3, "updated": NOW, "cells": CELLS,
                              "summary_md": f"{FEAT}/EIG50_SUMMARY.md",
                              "qc_md": f"{FEAT}/QC.md", "qc_json": qc_path,
                              "figure": fig_path}
    rcs = status.setdefault("rounds_completed", [])
    if 3 not in rcs:
        rcs.append(3)
    for cell in CELLS:
        for k, val0 in st_before["cells"][cell].items():
            if k == "round3_eig50":
                continue
            assert status["cells"][cell][k] == val0, f"STATUS.json existing key modified: {cell}.{k}"
    atomic_write_json(status_path, status)
    print(f"[assemble] merged into {status_path}", flush=True)

    print("[assemble] DONE", flush=True)


if __name__ == "__main__":
    main()
