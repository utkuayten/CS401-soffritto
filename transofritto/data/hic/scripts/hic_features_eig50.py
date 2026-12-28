#!/usr/bin/env python
"""Round 3: 50 kb A/B compartment eigenvector (`hic_eig50`).

Additive script for the Transofritto Hi-C channel.  It imports the exact helpers
used for `hic_eig100` / `hic_eig250` / `hic_locoe50` from `hic_features.py`
(MatrixSource, compartment_eig, orientation, _corr, per_bin_mean) and applies the
same recipe on the **50 kb balanced cis matrix** (one chromosome at a time):

    M50 = balanced dense cis matrix at 50 kb (NaN masked rows/cols)
    compartment_eig(M50): E(d)=nanmean diag d; O/E=M/E(|i-j|); mask |i-j|<=2;
        keep rows with >=10% finite off-band partners; NaN->0; centre columns;
        C=corrcoef(rows); eigenvector of largest |eigenvalue|; z-score over kept
        50 kb bins of that chromosome.
    orient per chromosome so Pearson r(eig, 2-stage) > 0 (50 kb rows, 1:1);
        record r(2-stage), r(gene_density), flipped, n_keep/n_bins, eigenvalues.
    map to CSV rows: index = date // 50000 (assert hictkpy 50 kb bin start ==
        date and index < nbins for the chromosome).

Outputs (all under transofritto/data/):
  hic/features/{cell}_hic50kb.csv : append hic_eig50_raw,hic_eig50,hic_eig50_valid
                                   at the END (text-level append: existing bytes
                                   and column order untouched).
  {cell}_genomic_hic.csv          : append HiC_eig50 at the END (text-level).
  hic/features/{cell}_qc.eig50.json: per-chromosome QC + genome-wide summary.

Usage:
  OPENBLAS_NUM_THREADS=1 hic_features_eig50.py --cell H9 --kind hic \
      --path ...hic --norm KR --species human
  ... --chroms chr22          (quick smoke test)
  ... --dry-run               (compute + print QC, write nothing)
"""
import argparse, datetime, gc, json, math, os, sys, time
import numpy as np
import pandas as pd
import hictkpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from hic_features import (ROOT, REPO_CSV, FEAT_DIR, AUG_DIR, CHROMS, MatrixSource,
                          compartment_eig, orientation, _corr, per_bin_mean)

BIN = 50000
IGNORE_DIAGS = 2
MIN_COV = 0.10


def _fmt(x, sig="%.10g"):
    return "" if x is None or not np.isfinite(x) else (sig % float(x))


def check_bin_table(path, chroms, feat_df):
    """Verify that the CSV `date` values are exactly hictkpy 50 kb bin starts.

    Returns {chrom: n_bins_from_file} and checks:
      * bin start grid is arange(n_bins)*50000 (uniform 50 kb bins);
      * for each chromosome, every CSV date is a bin start of that chromosome
        (date == (date//50000)*50000 and date//50000 < n_bins);
      * chromosome sizes match ceil(size/50000).
    """
    f = hictkpy.File(path, BIN)
    sizes = f.chromosomes()
    starts = {}
    for b in f.bins():
        starts.setdefault(str(b.chrom), []).append(int(b.start))
    del f
    nb = {}
    for c in chroms:
        arr = np.asarray(starts.get(c, []), dtype=np.int64)
        exp_n = math.ceil(int(sizes[c]) / BIN)
        assert len(arr) == exp_n, f"{c}: bin table len {len(arr)} != ceil(size/50kb) {exp_n}"
        assert (arr == np.arange(exp_n, dtype=np.int64) * BIN).all(), f"{c}: non-uniform 50 kb grid"
        sub = feat_df[feat_df["chrom"].values == int(c.replace("chr", ""))]
        d = sub["date"].values.astype(np.int64)
        assert len(d) > 0, f"{c}: no CSV rows"
        assert (d % BIN == 0).all(), f"{c}: CSV date not multiple of 50000"
        idx = d // BIN
        assert idx.min() >= 0 and idx.max() < exp_n, (c, idx.min(), idx.max(), exp_n)
        assert (arr[idx] == d).all(), f"{c}: CSV date != hictkpy 50 kb bin start"
        nb[c] = int(exp_n)
    return nb


def append_text_columns(path, new_cols, row_formatter, expect_n):
    """Append comma-separated columns to every line of a CSV, preserving all
    existing bytes exactly (text-level append).  Atomic replace."""
    with open(path, "r", newline="") as fh:
        txt = fh.read()
    assert txt.endswith("\n"), f"{path}: no trailing newline"
    lines = txt.split("\n")[:-1]
    assert len(lines) == expect_n + 1, (path, len(lines), expect_n + 1)
    old_hdr = lines[0].split(",")
    for c in new_cols:
        assert c not in old_hdr, f"{path}: column {c} already present"
    new_lines = [lines[0] + "," + ",".join(new_cols)]
    for i in range(expect_n):
        new_lines.append(lines[i + 1] + "," + row_formatter(i))
    tmp = path + ".tmp_eig50"
    with open(tmp, "w", newline="") as fh:
        fh.write("\n".join(new_lines) + "\n")
    os.replace(tmp, path)
    return lines, old_hdr


def compute_chrom_eig(src, chrom):
    M = src.dense(chrom, BIN)
    try:
        e, info = compartment_eig(M, ignore_diags=IGNORE_DIAGS, min_cov=MIN_COV)
    finally:
        del M
    return e, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--kind", choices=["hic", "mcool"], required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--species", choices=["human", "mouse"], required=True)
    ap.add_argument("--chroms", default=None)
    ap.add_argument("--fallback-norm", default="SCALE",
                    help="fallback normalization if primary fails (default SCALE; only used if available)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting existing hic_eig50 columns? (not supported; refuse instead)")
    a = ap.parse_args()

    t_start = time.time()
    cell = a.cell
    feat_csv = f"{FEAT_DIR}/{cell}_hic50kb.csv"
    aug_csv = f"{AUG_DIR}/{cell}_genomic_hic.csv"
    repo_csv = REPO_CSV.format(cell=cell)
    out_qc = f"{FEAT_DIR}/{cell}_qc.eig50.json"

    # ---- inputs ----
    repo = pd.read_csv(repo_csv)
    feat = pd.read_csv(feat_csv)
    n = len(repo)
    assert len(feat) == n, (len(feat), n)
    assert (feat["chrom"].values == repo["chrom"].values).all(), "chrom misalignment feat vs repo"
    assert (feat["date"].values == repo["date"].values).all(), "date misalignment feat vs repo"
    # in-memory only (never written back to the feature CSV): orientation/QC refs from repo
    feat["2-stage"] = repo["2-stage"].values
    feat["gene_density"] = repo["gene_density"].values
    assert "hic_eig50" not in feat.columns, f"{feat_csv}: hic_eig50 already present (refusing to overwrite)"
    assert "HiC_eig50" not in open(aug_csv).readline().split(","), "HiC_eig50 already in aug CSV"

    chroms = CHROMS[a.species] if not a.chroms else a.chroms.split(",")
    # ---- verify 50 kb bin coordinates against hictkpy bin table ----
    nbins_file = check_bin_table(a.path, chroms, feat)
    res_avail = sorted(int(x) for x in hictkpy.MultiResFile(a.path).resolutions())
    norms = sorted(hictkpy.File(a.path, BIN).avail_normalizations())
    print(f"[{cell}] rows={n} chroms={len(chroms)} kind={a.kind} norm={a.norm} "
          f"res={res_avail} norms={norms} bin_alignment=OK", flush=True)

    src = MatrixSource(a.kind, a.path, a.norm)
    src_fb = None

    raw50 = np.full(n, np.nan)
    qc = {"cell": cell, "round": 3, "feature": "hic_eig50",
          "generated": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat(),
          "dataset": {"kind": a.kind, "path": a.path, "normalization": a.norm,
                      "resolutions_bp": res_avail, "normalizations_available": norms,
                      "bin_size_bp": BIN},
          "params": {"ignore_diags": IGNORE_DIAGS, "min_cov": MIN_COV,
                     "zscore": "per chromosome over kept 50kb bins",
                     "orient_ref": "2-stage (per-chromosome Pearson r, flip if r<0; no target_* used)",
                     "mapping": "index = date // 50000 (verified against hictkpy 50 kb bin starts)",
                     "fallback_norm": a.fallback_norm,
                     "memory": "one chromosome at a time; gc.collect() each iteration; OPENBLAS_NUM_THREADS=1"},
          "row_alignment": {"n_rows_repo": int(n), "n_rows_feat": int(len(feat)),
                            "chrom_date_identical_to_repo": True, "bin_table_verified": True},
          "per_chrom": {}}
    t0 = time.time()
    for c in chroms:
        tc = time.time()
        cn = int(c.replace("chr", ""))
        pos = np.flatnonzero(feat["chrom"].values == cn)
        if len(pos) == 0:
            print(f"[{cell}] WARNING no CSV rows for {c}", flush=True)
            continue
        sub = feat.iloc[pos]
        rec = {"n_csv_rows": int(len(pos)), "n_bins_file": nbins_file[c],
               "primary_normalization": a.norm}
        e = None
        info = None
        used_norm = a.norm
        try:
            e, info = compute_chrom_eig(src, c)
        except Exception as ex:  # record, do not abort cell
            info = {"status": f"exception: {type(ex).__name__}: {ex}", "n_bins": nbins_file[c],
                    "n_keep": 0}
            e = None
            gc.collect()
        rec["primary_status"] = info.get("status")
        fallback_used = None
        if info.get("status") != "ok" and a.fallback_norm and a.fallback_norm in norms:
            # retry with fallback normalization (e.g. HCT116 chr15 KR is all-NaN at 50 kb)
            try:
                if src_fb is None:
                    src_fb = MatrixSource(a.kind, a.path, a.fallback_norm)
                e_fb, info_fb = compute_chrom_eig(src_fb, c)
                rec["fallback_status"] = info_fb.get("status")
                if info_fb.get("status") == "ok":
                    e, info = e_fb, info_fb
                    used_norm = a.fallback_norm
                    fallback_used = a.fallback_norm
                    rec["fallback_reason"] = f"primary {a.norm} at 50 kb: {rec['primary_status']}"
                else:
                    rec["fallback_info"] = info_fb
            except Exception as ex:
                rec["fallback_status"] = f"exception: {type(ex).__name__}: {ex}"
            gc.collect()
        rec.update(info)
        rec["normalization_used"] = used_norm
        rec["fallback_used"] = fallback_used

        if e is None or info.get("status") != "ok":
            rec["status"] = info.get("status", "failed")
            rec["n_valid_csv_rows"] = 0
            qc["per_chrom"][c] = rec
            gc.collect()
            print(f"[{cell}] {c}: eig50 FAILED status={rec['status']} ({time.time()-tc:.1f}s)", flush=True)
            continue

        assert len(e) == nbins_file[c], (c, len(e), nbins_file[c])
        e_or, r_ts, nts, fl = orientation(e, sub, BIN, "2-stage")
        s_gd = per_bin_mean(sub, "gene_density", BIN)
        gdref = np.full(len(e_or), np.nan)
        gdref[s_gd.index.values.astype(np.int64)] = s_gd.values
        r_gd, ngd = _corr(e_or, gdref)

        idx = (sub["date"].values // BIN).astype(np.int64)
        assert (idx * BIN == sub["date"].values).all()
        assert idx.max() < len(e_or)
        raw50[pos] = e_or[idx]
        ok_rows = np.isfinite(raw50[pos])
        r_ts_rows, n_ts_rows = _corr(raw50[pos][ok_rows], sub["2-stage"].values.astype(float)[ok_rows])
        r_gd_rows, n_gd_rows = _corr(raw50[pos][ok_rows], sub["gene_density"].values.astype(float)[ok_rows])
        rec.update({"status": "ok", "r_2stage": r_ts, "n_2stage": nts,
                    "r_gene_density": r_gd, "n_gene_density": ngd, "flipped": bool(fl),
                    "n_valid_csv_rows": int(ok_rows.sum()),
                    "frac_valid_csv_rows": float(ok_rows.mean()),
                    "r_2stage_rows": r_ts_rows, "n_2stage_rows": n_ts_rows,
                    "r_gene_density_rows": r_gd_rows})
        qc["per_chrom"][c] = rec
        gc.collect()
        print(f"[{cell}] {c}: keep={rec['n_keep']}/{rec['n_bins']} "
              f"valid_rows={rec['n_valid_csv_rows']}/{rec['n_csv_rows']} "
              f"r2stage={r_ts:.3f} rGD={r_gd if r_gd is None else round(r_gd,3)} flip={bool(fl)} "
              f"norm={used_norm}{' (fallback)' if fallback_used else ''} "
              f"eig1={rec.get('eigval_abs_1')} ({time.time()-tc:.1f}s, total {time.time()-t0:.0f}s)",
              flush=True)

    # ---- assemble ----
    if not np.isfinite(raw50).any():
        raise SystemExit("no valid eig50 values computed")
    assert not np.isinf(raw50).any(), "Inf in raw eig50"
    valid = np.isfinite(raw50)
    vals = np.where(valid, raw50, 0.0)

    ts = repo["2-stage"].values.astype(float)
    gd = repo["gene_density"].values.astype(float)
    r_ts, n_ts = _corr(raw50, ts)
    r_gd, n_gd = _corr(raw50, gd)
    if "hic_eig100" in feat.columns:
        e100 = feat["hic_eig100"].values.astype(float)
        ok = valid & feat["hic_eig100_valid"].values.astype(bool)
        r_e100, n_e100 = _corr(raw50[ok], e100[ok])
    else:
        r_e100, n_e100 = None, 0
    r_e250 = None
    if "hic_eig250" in feat.columns:
        e250 = feat["hic_eig250"].values.astype(float)
        ok2 = valid & feat["hic_eig250_valid"].values.astype(bool)
        r_e250, _ = _corr(raw50[ok2], e250[ok2])
    vv = raw50[valid]
    summ = {"hic_eig50": {
        "n_valid_rows": int(valid.sum()), "frac_valid_rows": float(valid.mean()),
        "mean": float(vv.mean()), "sd": float(vv.std()),
        "min": float(vv.min()), "max": float(vv.max()),
        "n_zero_valid_rows": int((vv == 0).sum()),
        "r_2stage": r_ts, "pearson_n_2stage": n_ts,
        "r_gene_density": r_gd, "pearson_n_gene_density": n_gd,
        "r_eig100": r_e100, "pearson_n_eig100": n_e100,
        "r_eig250": r_e250}}
    per_r = {c: r["r_2stage_rows"] for c, r in qc["per_chrom"].items()
             if r.get("status") == "ok" and r.get("r_2stage_rows") is not None}
    if per_r:
        cmin = min(per_r, key=per_r.get)
        cmax = max(per_r, key=per_r.get)
        summ["per_chrom_r_2stage"] = {"min": float(per_r[cmin]), "min_chrom": cmin,
                                      "max": float(per_r[cmax]), "max_chrom": cmax,
                                      "flagged_r_lt_0.4": {c: float(r) for c, r in per_r.items() if r < 0.4}}
    qc["summary"] = summ
    c1 = np.flatnonzero(feat["chrom"].values == 1)
    qc["chr1_check"] = {"n_rows": int(len(c1)),
                        "n_valid_rows": int(valid[c1].sum()),
                        "r_2stage": _corr(raw50[c1], ts[c1])[0],
                        "r_gene_density": _corr(raw50[c1], gd[c1])[0],
                        "r_eig100": (_corr(raw50[c1][valid[c1] & feat["hic_eig100_valid"].values[c1].astype(bool)],
                                           feat["hic_eig100"].values[c1][valid[c1] & feat["hic_eig100_valid"].values[c1].astype(bool)])[0]
                                     if "hic_eig100" in feat.columns else None)}
    # zero/NaN validity consistency
    qc["checks"] = {"valid_rows_nonzero_feature": int((valid & (vals != 0.0)).sum()),
                    "valid_rows_zero_feature": int((valid & (vals == 0.0)).sum()),
                    "invalid_rows_nonzero_feature": int((~valid & (vals != 0.0)).sum()),
                    "n_nan_feature": int(np.isnan(vals).sum()),
                    "n_inf_feature": int(np.isinf(vals).sum())}
    qc["rows"] = int(n)
    qc["runtime_sec"] = round(time.time() - t_start, 1)

    if a.dry_run:
        print(f"[{cell}] DRY RUN summary:", json.dumps(summ, indent=1), flush=True)
        return

    # ---- append feature CSV columns at END (text-level) ----
    old_feat_lines, old_feat_hdr = append_text_columns(
        feat_csv, ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"],
        lambda i: f"{_fmt(raw50[i])},{_fmt(vals[i])},{int(valid[i])}", n)
    # verify feature CSV
    chk = pd.read_csv(feat_csv)
    assert list(chk.columns[:len(old_feat_hdr)]) == old_feat_hdr
    assert len(chk) == n
    assert (chk["chrom"].values == repo["chrom"].values).all()
    assert (chk["date"].values == repo["date"].values).all()
    with open(feat_csv, newline="") as fh:
        nlines = fh.read().split("\n")[:-1]
    assert all(nlines[i].startswith(old_feat_lines[i] + ",") for i in range(n + 1)), "existing feature text changed"
    qc["verification_feature_csv"] = {
        "columns_appended": ["hic_eig50_raw", "hic_eig50", "hic_eig50_valid"],
        "n_rows": int(len(chk)), "chrom_date_identical": True,
        "existing_columns_byte_identical": True,
        "hic_eig50_nan_or_inf": int((~np.isfinite(chk["hic_eig50"].values)).sum()),
        "hic_eig50_valid_sum": int(chk["hic_eig50_valid"].sum()),
        "zero_feature_where_valid0": bool((chk.loc[chk["hic_eig50_valid"] == 0, "hic_eig50"] == 0.0).all())}
    print(f"[{cell}] updated {feat_csv} (+3 cols at end, {len(chk.columns)} cols total)", flush=True)

    # ---- append HiC_eig50 to augmented CSV at END (text-level) ----
    with open(aug_csv, "r", newline="") as fh:
        old_aug_lines = fh.read().split("\n")[:-1]
    assert len(old_aug_lines) == n + 1, (aug_csv, len(old_aug_lines), n + 1)
    with open(repo_csv, "r", newline="") as fh:
        repo_lines = fh.read().split("\n")[:-1]
    assert len(repo_lines) == n + 1
    # base 27 cols byte-identical to repo CSV
    assert all(old_aug_lines[i].startswith(repo_lines[i] + ",") for i in range(n + 1)), "aug != repo prefix"
    append_text_columns(aug_csv, ["HiC_eig50"],
                        lambda i: _fmt(vals[i]), n)
    with open(aug_csv, newline="") as fh:
        new_aug_lines = fh.read().split("\n")[:-1]
    assert all(new_aug_lines[i].startswith(repo_lines[i] + ",") for i in range(n + 1)), "repo 27 cols changed"
    assert all(new_aug_lines[i].startswith(old_aug_lines[i] + ",") for i in range(n + 1)), "existing aug cols changed"
    aug = pd.read_csv(aug_csv)
    assert len(aug) == n
    assert (aug["chrom"].values == repo["chrom"].values).all()
    assert (aug["date"].values == repo["date"].values).all()
    assert list(aug.columns[:len(repo.columns)]) == list(repo.columns)
    assert list(aug.columns[:len(old_aug_lines[0].split(","))]) == old_aug_lines[0].split(",")
    assert aug.columns[-1] == "HiC_eig50"
    x = aug["HiC_eig50"].values.astype(float)
    assert np.isfinite(x).all()
    # text formatting is "%.10g" -> compare at float32-ish tolerance
    assert np.allclose(x, vals, rtol=1e-8, atol=1e-12), "HiC_eig50 differs from featurized hic_eig50"
    chk_raw = chk["hic_eig50_raw"].values.astype(float)
    assert np.array_equal(np.isfinite(chk_raw), valid), "raw validity mismatch after CSV roundtrip"
    assert np.allclose(chk_raw[valid], raw50[valid], rtol=1e-8, atol=1e-12)
    assert np.allclose(chk["hic_eig50"].values.astype(float)[valid], vals[valid], rtol=1e-8, atol=1e-12)
    orig_numeric = True
    for col in repo.columns:
        if repo[col].dtype.kind in "fi":
            if not np.allclose(aug[col].values, repo[col].values, equal_nan=True):
                orig_numeric = False
        elif not (aug[col].values == repo[col].values).all():
            orig_numeric = False
    assert orig_numeric, "repo numeric columns changed"
    qc["verification_aug_csv"] = {
        "column_appended": "HiC_eig50", "n_rows": int(len(aug)),
        "chrom_date_identical": True, "orig_27_columns_byte_identical": True,
        "orig_27_columns_numeric_identical": bool(orig_numeric),
        "existing_aug_columns_byte_identical": True,
        "n_columns_total": int(aug.shape[1]),
        "HiC_eig50_nan_or_inf": int((~np.isfinite(x)).sum()),
        "HiC_eig50_mean": float(x.mean()), "HiC_eig50_sd": float(x.std())}
    print(f"[{cell}] updated {aug_csv} (+HiC_eig50 at end, {aug.shape[1]} cols total)", flush=True)

    with open(out_qc, "w") as fh:
        json.dump(qc, fh, indent=1)
    print(f"[{cell}] wrote {out_qc}", flush=True)
    print(f"[{cell}] summary: {json.dumps(summ['hic_eig50'], indent=1)}", flush=True)
    print(f"[{cell}] checks: {qc['checks']}", flush=True)
    print(f"[{cell}] runtime {qc['runtime_sec']} s", flush=True)


if __name__ == "__main__":
    main()
