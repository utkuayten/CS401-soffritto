#!/usr/bin/env python
"""Finalize a cell: optional per-chromosome fallback patch, regenerate the
augmented repo CSV, and run row-alignment + content verification.

Usage:
  finalize_cell.py --cell HCT116
      [--patch-locoe50-chrom 15 --patch-locoe50-npy /path/chr15_locoe50_SCALE.npy]

Reads  data/hic/features/{cell}_hic50kb.csv
Writes data/{cell}_genomic_hic.csv  (= repo CSV rows + HiC / HiC_locoe50 /
       HiC_eig250 [+ HiC_eig250bw, HiC_insul50] columns; first 27 columns
       byte-identical to repo/transofritto/data/{cell}_genomic.csv)
Writes data/hic/features/{cell}_verify.json
"""
import argparse, json, os
import numpy as np
import pandas as pd

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
FEAT = f"{ROOT}/data/hic/features/{{cell}}_hic50kb.csv"
REPO = f"{ROOT}/repo/transofritto/data/{{cell}}_genomic.csv"
AUG = f"{ROOT}/data/{{cell}}_genomic_hic.csv"
EXPECTED_ROWS = {"H1": 52770, "H9": 52773, "HCT116": 52591, "mESC": 43121, "mNPC": 43123}
AUX_CAND = ["hic_eig250bw", "hic_insul50", "hic_locoe50_fallback", "hic_eig250bw_raw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--patch-locoe50-chrom", type=int, default=None)
    ap.add_argument("--patch-locoe50-npy", default=None)
    a = ap.parse_args()
    cell = a.cell
    feat = pd.read_csv(FEAT.format(cell=cell))
    repo_txt = open(REPO.format(cell=cell)).read()
    rlines = repo_txt.split("\n")
    assert rlines[-1] == ""
    rlines = rlines[:-1]
    rdf = pd.read_csv(REPO.format(cell=cell))
    n = len(rdf)
    assert n == EXPECTED_ROWS[cell], (n, EXPECTED_ROWS[cell])
    assert len(feat) == n
    assert (feat["chrom"].values == rdf["chrom"].values).all()
    assert (feat["date"].values == rdf["date"].values).all()

    patched = None
    if a.patch_locoe50_chrom is not None:
        v = np.load(a.patch_locoe50_npy)
        m = feat["chrom"].values == a.patch_locoe50_chrom
        assert m.sum() == len(v), (m.sum(), len(v))
        ok = np.isfinite(v)
        assert (feat.loc[m, "hic_locoe50_valid"].values == 0).all(), "patch target rows should be invalid before patching"
        feat.loc[m, "hic_locoe50_raw"] = v
        feat.loc[m, "hic_locoe50"] = np.where(ok, v, 0.0)
        feat.loc[m, "hic_locoe50_valid"] = ok.astype(int)
        patched = {"chrom": f"chr{a.patch_locoe50_chrom}", "n_rows": int(m.sum()), "n_valid": int(ok.sum()),
                   "normalization": "SCALE (KR had zero finite weights on this chromosome at 50 kb)"}
    feat.to_csv(FEAT.format(cell=cell), index=False, float_format="%.10g")

    # ---- augmented CSV: text-level append to the repo lines ----
    aug_cols = [("HiC", feat["hic_eig100"].values), ("HiC_locoe50", feat["hic_locoe50"].values),
                ("HiC_eig250", feat["hic_eig250"].values)]
    for k in feat.columns:
        if k.startswith("hic_") and k not in ("hic_eig100", "hic_locoe50", "hic_eig250") and not k.endswith("_valid") \
                and not k.endswith("_raw") and not k.endswith("_nrec"):
            aug_cols.append((f"HiC_{k[4:]}", feat[k].values))
    hdr = rlines[0] + "," + ",".join(c for c, _ in aug_cols)
    out_lines = [hdr]
    for i in range(n):
        vals = []
        for _, arr in aug_cols:
            x = arr[i]
            if not np.isfinite(x):
                x = 0.0
            vals.append("%.10g" % float(x))
        out_lines.append(rlines[i + 1] + "," + ",".join(vals))
    with open(AUG.format(cell=cell), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")

    # ---- verification ----
    aug = pd.read_csv(AUG.format(cell=cell))
    v = {"cell": cell, "n_rows_repo": int(n), "n_rows_aug": int(len(aug)),
         "row_count_matches_expected": bool(len(aug) == EXPECTED_ROWS[cell]),
         "chrom_date_identical": bool((aug["chrom"].values == rdf["chrom"].values).all() and
                                      (aug["date"].values == rdf["date"].values).all()),
         "orig_columns_identical_numeric": True, "orig_columns_identical_text": True,
         "extra_columns": [c for c in aug.columns if c not in rdf.columns],
         "extra_nan_or_inf": {}, "extra_stats": {}, "r_with_2stage": {}, "r_with_gene_density": {}}
    for c in rdf.columns:
        if rdf[c].dtype.kind in "fi":
            if not np.allclose(aug[c].values, rdf[c].values, equal_nan=True):
                v["orig_columns_identical_numeric"] = False
        else:
            if not (aug[c].values == rdf[c].values).all():
                v["orig_columns_identical_numeric"] = False
    with open(AUG.format(cell=cell)) as fh:
        alines = fh.readlines()
    v["orig_columns_identical_text"] = all(alines[i].startswith(rlines[i] + ",") for i in range(len(rlines)))
    for c in v["extra_columns"]:
        x = aug[c].values.astype(float)
        v["extra_nan_or_inf"][c] = int((~np.isfinite(x)).sum())
        v["extra_stats"][c] = {"mean": float(np.mean(x)), "sd": float(np.std(x)), "min": float(np.min(x)),
                               "max": float(np.max(x))}
        v["r_with_2stage"][c] = float(np.corrcoef(x, rdf["2-stage"].values.astype(float))[0, 1])
        v["r_with_gene_density"][c] = float(np.corrcoef(x, rdf["gene_density"].values.astype(float))[0, 1])
    # per-chromosome r (oriented feature)
    per = {}
    for cn in sorted(rdf["chrom"].unique()):
        m = rdf["chrom"].values == cn
        per[str(int(cn))] = {c: float(np.corrcoef(aug[c].values[m], rdf["2-stage"].values[m].astype(float))[0, 1])
                             for c in v["extra_columns"]}
    v["per_chrom_r_2stage"] = per
    m1 = rdf["chrom"].values == 1
    v["chr1_check"] = {c: {"r_2stage": float(np.corrcoef(aug[c].values[m1], rdf["2-stage"].values[m1].astype(float))[0, 1]),
                           "r_gene_density": float(np.corrcoef(aug[c].values[m1], rdf["gene_density"].values[m1].astype(float))[0, 1]),
                           "mean": float(np.mean(aug[c].values[m1])), "sd": float(np.std(aug[c].values[m1])),
                           "n": int(m1.sum())}
                       for c in v["extra_columns"]}
    v["validity_flags"] = {k: int(feat[k].sum()) for k in feat.columns if k.endswith("_valid")}
    v["patched"] = patched
    with open(f"{ROOT}/data/hic/features/{cell}_verify.json", "w") as fh:
        json.dump(v, fh, indent=1)
    print(json.dumps({k: v[k] for k in ["cell", "n_rows_repo", "n_rows_aug", "row_count_matches_expected",
                                         "chrom_date_identical", "orig_columns_identical_numeric",
                                         "orig_columns_identical_text", "extra_columns", "extra_nan_or_inf",
                                         "r_with_2stage", "r_with_gene_density", "validity_flags", "patched"]},
                     indent=1))
    print("chr1_check:", json.dumps(v["chr1_check"], indent=1))


if __name__ == "__main__":
    main()
