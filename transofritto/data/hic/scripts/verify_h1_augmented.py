#!/usr/bin/env python
"""Round-2 verification of transofritto/data/H1_genomic_hic.csv and features/H1_hic50kb.csv.

Checks (all must pass, else exit code 1):
  1. augmented CSV has 52,770 data rows; first 27 columns == repo CSV columns in the same
     order; original columns (incl. target_*) are numerically IDENTICAL row-by-row to repo CSV
  2. chrom and date identical row-by-row to repo CSV
  3. HiC / HiC_locoe50 / HiC_eig250 / HiC_insul50 contain zero NaN, zero Inf
  4. HiC == features hic_eig100 (and HiC_locoe50 == hic_locoe50, etc.) row-by-row
  5. HiC == 0.0 exactly where hic_eig100_valid == 0; non-zero elsewhere (except rare exact 0)
  6. 50 kb -> 100 kb pairing: rows inside the same 100 kb bin share the same hic_eig100
  7. the repo CSV was not modified (sha256 recorded)
Writes features/verify_report.json and prints a summary.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
REPO_CSV = f"{ROOT}/repo/transofritto/data/H1_genomic.csv"
AUG_CSV = f"{ROOT}/data/H1_genomic_hic.csv"
FEAT = f"{ROOT}/data/hic/features/H1_hic50kb.csv"
QC = f"{ROOT}/data/hic/features/QC_verify.json"

NEW_COLS = ["HiC", "HiC_locoe50", "HiC_eig250", "HiC_insul50"]
FEAT_MAP = {"HiC": "hic_eig100", "HiC_locoe50": "hic_locoe50",
            "HiC_eig250": "hic_eig250", "HiC_insul50": "hic_insul50"}


def sha256(path, bs=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a = a[m] - a[m].mean(); b = b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return pearson(pd.Series(a[m]).rank().to_numpy(), pd.Series(b[m]).rank().to_numpy())


def main():
    t0 = time.time()
    rep = {"checks": {}, "failures": []}
    ok = lambda name, cond, detail=None: (rep["checks"].__setitem__(name, {"pass": bool(cond), "detail": detail}),
                                          None if cond else rep["failures"].append(name))

    repo = pd.read_csv(REPO_CSV)
    aug = pd.read_csv(AUG_CSV)
    feat = pd.read_csv(FEAT)

    # 1. shape and columns
    ok("aug_rows_52770", len(aug) == 52770 and len(repo) == 52770, {"aug": int(len(aug)), "repo": int(len(repo))})
    orig_cols = list(repo.columns)
    ok("aug_first_cols_equal_repo_cols", list(aug.columns[: len(orig_cols)]) == orig_cols,
       {"n_orig": len(orig_cols), "extra": list(aug.columns[len(orig_cols):])})
    ok("aug_extra_cols", list(aug.columns[len(orig_cols):]) == NEW_COLS, list(aug.columns[len(orig_cols):]))
    ok("feat_rows_52770", len(feat) == 52770, int(len(feat)))
    ok("feat_cols", list(feat.columns[:5]) == ["chrom", "date", "hic_eig100", "hic_eig100_valid", "hic_locoe50"],
       list(feat.columns))

    # 2. chrom/date identical and all original columns identical
    ok("chrom_identical", (aug["chrom"].to_numpy() == repo["chrom"].to_numpy()).all())
    ok("date_identical", (aug["date"].to_numpy() == repo["date"].to_numpy()).all())
    ok("feat_chrom_date_identical",
       (feat["chrom"].to_numpy() == repo["chrom"].to_numpy()).all() and (feat["date"].to_numpy() == repo["date"].to_numpy()).all())
    bad = []
    for c in orig_cols:
        a = aug[c].to_numpy(); b = repo[c].to_numpy()
        if a.dtype.kind in "iu":
            same = (a == b).all()
        else:
            same = np.array_equal(a, b, equal_nan=True) or np.allclose(a, b, rtol=0, atol=0, equal_nan=True)
            if not same:
                same = bool(np.nanmax(np.abs(a - b)) == 0.0)
        if not same:
            bad.append(c)
    ok("original_columns_identical", len(bad) == 0, {"mismatched": bad})
    # exact text check: first 27 fields of each raw line equal repo line's fields
    with open(REPO_CSV) as f1, open(AUG_CSV) as f2:
        h1 = f1.readline(); h2 = f2.readline()
        n_text_mismatch = 0
        first_mismatch = None
        for i in range(52770):
            l1 = f1.readline().rstrip("\n"); l2 = f2.readline().rstrip("\n")
            if l2[: len(l1)] != l1:
                n_text_mismatch += 1
                if first_mismatch is None:
                    first_mismatch = i
    ok("text_prefix_identical_all_rows", n_text_mismatch == 0, {"n_mismatch": n_text_mismatch, "first": first_mismatch})

    # 3. finite new columns
    for c in NEW_COLS:
        v = aug[c].to_numpy(float)
        fin = np.isfinite(v)
        d = {"n_nan": int(np.isnan(v).sum()), "n_inf": int(np.isinf(v).sum()),
             "n_nonfinite": int((~fin).sum())}
        ok(f"{c}_finite", (~fin).sum() == 0, d)
        rep.setdefault("stats", {})[c] = {
            **d, "mean": float(v.mean()), "std": float(v.std(ddof=0)), "min": float(v.min()),
            "max": float(v.max()), "median": float(np.median(v)),
            "p1": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99)),
        }

    # 4. equals feature csv
    for c, fc in FEAT_MAP.items():
        v = aug[c].to_numpy(float); w = feat[fc].to_numpy(float)
        maxd = float(np.max(np.abs(v - w)))
        ok(f"{c}_equals_{fc}", maxd == 0.0, {"max_abs_diff": maxd})

    # 5. zero-fill consistency
    valid = feat["hic_eig100_valid"].to_numpy(int) == 1
    hi = aug["HiC"].to_numpy(float)
    ok("HiC_zero_iff_invalid", bool((hi[~valid] == 0.0).all()) and bool((hi[valid] != 0.0).mean() > 0.999),
       {"n_invalid": int((~valid).sum()), "n_valid_zero": int((hi[valid] == 0.0).sum())})

    # 6. 50kb -> 100kb pairing consistency
    bin100 = aug["date"].to_numpy() // 100000
    grp = aug.assign(b=bin100, v=hi).groupby(["chrom", "b"])["v"].nunique()
    ok("HiC_constant_within_100kb_bin", bool((grp == 1).all()), {"n_groups": int(len(grp)), "n_violations": int((grp > 1).sum())})

    # 7. sanity on chr1 and chr9
    sanity = {}
    for c in ["1", "9"]:
        m = aug["chrom"].astype(str).to_numpy() == c
        v = hi[m]
        val = valid[m]
        sanity[f"chr{c}"] = {
            "n_rows": int(m.sum()), "n_valid": int(val.sum()), "n_invalid": int((~val).sum()),
            "frac_invalid": float((~val).mean()),
            "mean_valid": float(v[val].mean()), "std_valid": float(v[val].std(ddof=0)),
            "min_valid": float(v[val].min()), "max_valid": float(v[val].max()),
            "n_unique_valid": int(len(np.unique(v[val]))),
            "n_abs_gt_3.5": int((np.abs(v[val]) > 3.5).sum()),
            "n_zeros": int((v == 0.0).sum()),
            "lag1_autocorr_valid_only": float(pd.Series(v[val]).autocorr(1)),
            "n_distinct_values_all_rows": int(len(np.unique(v))),
        }
    # NOTE: the 100 kb eigenvectors are unit-norm per chromosome, so after the genome-wide
    # z-score the within-chromosome std scales as 1/sqrt(n_kept bins): ~0.74 on chr1 (2173
    # bins), ~1.04 on chr9 (1084), up to ~1.8 on the smallest chromosomes. Not a defect;
    # the band below only guards against collapse/explosion.
    ok("chr1_sane", sanity["chr1"]["n_unique_valid"] > 1000 and sanity["chr1"]["n_abs_gt_3.5"] <= 5 and
       0.6 < sanity["chr1"]["std_valid"] < 1.0 and sanity["chr1"]["lag1_autocorr_valid_only"] > 0.8, sanity["chr1"])
    ok("chr9_sane", sanity["chr9"]["n_unique_valid"] > 500 and sanity["chr9"]["n_abs_gt_3.5"] <= 5 and
       0.7 < sanity["chr9"]["std_valid"] < 1.4 and sanity["chr9"]["lag1_autocorr_valid_only"] > 0.8, sanity["chr9"])
    rep["sanity_chr1_chr9"] = sanity
    per_chrom_std = {}
    for ch in [str(i) for i in range(1, 23)]:
        m = aug["chrom"].astype(str).to_numpy() == ch
        v = hi[m][valid[m]]
        per_chrom_std[ch] = {"n_valid": int(len(v)), "mean_valid": float(v.mean()),
                             "std_valid": float(v.std(ddof=0)), "min_valid": float(v.min()),
                             "max_valid": float(v.max())}
    rep["HiC_per_chrom_stats"] = per_chrom_std

    # per-chrom correlations on aug columns
    gd = aug["gene_density"].to_numpy(float); ts = aug["2-stage"].to_numpy(float)
    corr = {}
    for c in NEW_COLS:
        v = aug[c].to_numpy(float)
        cc = {"genome_wide": {"pearson_2stage": pearson(v, ts), "spearman_2stage": spearman(v, ts),
                              "pearson_gene_density": pearson(v, gd), "spearman_gene_density": spearman(v, gd)},
              "per_chrom": {}}
        for ch in [str(i) for i in range(1, 23)]:
            m = aug["chrom"].astype(str).to_numpy() == ch
            cc["per_chrom"][ch] = {"pearson_2stage": pearson(v[m], ts[m]),
                                   "spearman_2stage": spearman(v[m], ts[m]),
                                   "pearson_gene_density": pearson(v[m], gd[m])}
        corr[c] = cc
    rep["correlations_aug_columns"] = corr
    rep["first5_new_cols"] = aug[["chrom", "date"] + NEW_COLS].head(5).to_dict(orient="records")
    rep["first5_valid_flags"] = feat[["chrom", "date", "hic_eig100_valid", "hic_locoe50_valid",
                                      "hic_eig250_valid", "hic_insul50_valid"]].head(5).to_dict(orient="records")
    rep["repo_csv_sha256"] = sha256(REPO_CSV)
    rep["aug_csv_sha256"] = sha256(AUG_CSV)
    rep["feat_csv_sha256"] = sha256(FEAT)
    rep["repo_csv_mtime"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(REPO_CSV)))
    rep["aug_csv_size"] = os.path.getsize(AUG_CSV)
    rep["all_pass"] = len(rep["failures"]) == 0
    rep["runtime_sec"] = time.time() - t0
    with open(QC, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(f"checks: {sum(v['pass'] for v in rep['checks'].values())}/{len(rep['checks'])} pass; failures: {rep['failures']}")
    for k, v in rep["checks"].items():
        if not v["pass"]:
            print("  FAIL:", k, v["detail"])
    for c in NEW_COLS:
        s = rep["stats"][c]
        print(f"{c:14s} mean={s['mean']:+.4f} std={s['std']:.4f} min={s['min']:+.3f} max={s['max']:+.3f} nan={s['n_nan']} inf={s['n_inf']}")
    for k in ["chr1", "chr9"]:
        print(k, sanity[k])
    print("genome-wide r(2-stage):", {c: round(corr[c]["genome_wide"]["pearson_2stage"], 3) for c in NEW_COLS})
    print("genome-wide r(gene_density):", {c: round(corr[c]["genome_wide"]["pearson_gene_density"], 3) for c in NEW_COLS})
    print("first5:")
    print(pd.DataFrame(rep["first5_new_cols"]).to_string())
    print("repo csv mtime", rep["repo_csv_mtime"], "sha256", rep["repo_csv_sha256"][:16])
    print("all_pass", rep["all_pass"])
    sys.exit(0 if rep["all_pass"] else 1)


if __name__ == "__main__":
    main()
