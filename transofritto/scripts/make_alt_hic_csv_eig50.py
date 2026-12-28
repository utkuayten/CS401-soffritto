#!/usr/bin/env python
"""Write the temp augmented CSV for the H1 NATIVE 50 kb Hi-C channel (HiC_eig50).

Round 3 of the data work appended `HiC_eig50` (= native 50 kb compartment eigenvector,
z-scored genome-wide, masked bins 0.0) to data/H1_genomic_hic.csv (32 columns now).
This script copies that CSV (same rows/order, all 32 columns) and replaces the values of
the `HiC` column with the `HiC_eig50` values, so the existing hybrid pipeline (which reads
`HiC` as the 10th encoder column) can be run on the native 50 kb channel without touching
the source CSV or the earlier alt CSVs (alt_eig250 / alt_locoe50 were built from the
31-column source and are left untouched).

Verifies before/after writing:
  * same number of rows, identical chrom/date sequences (row-aligned)
  * every column except `HiC` is identical to the source CSV (max abs diff 0 for numeric,
    exact equality for chrom/date)
  * `HiC` == `HiC_eig50` exactly, no NaN/Inf
Outputs:
  data/tmp/H1_genomic_hic_alt_eig50.csv
  data/tmp/H1_genomic_hic_alt_eig50_provenance.json

    python scripts/make_alt_hic_csv_eig50.py
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
SRC = os.path.join(PROJ, "data", "H1_genomic_hic.csv")
TMP = os.path.join(PROJ, "data", "tmp")
OUT = os.path.join(TMP, "H1_genomic_hic_alt_eig50.csv")
PROV = os.path.join(TMP, "H1_genomic_hic_alt_eig50_provenance.json")
SRC_COL = "HiC_eig50"
DST_COL = "HiC"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(TMP, exist_ok=True)
    assert os.path.isfile(SRC), SRC
    df = pd.read_csv(SRC)
    assert DST_COL in df.columns and SRC_COL in df.columns, list(df.columns)
    n_src = len(df)
    src_cols = list(df.columns)
    out = df.copy()
    out[DST_COL] = out[SRC_COL].values
    out.to_csv(OUT, index=False)

    # ---- verify the written file by re-reading it --------------------------------
    src = pd.read_csv(SRC)
    back = pd.read_csv(OUT)
    checks = {}
    assert list(back.columns) == src_cols, "column list changed"
    assert len(back) == len(src) == n_src, "row count changed"
    assert back["chrom"].astype(str).equals(src["chrom"].astype(str))
    assert back["date"].astype(str).equals(src["date"].astype(str))
    checks["rows"] = int(len(back))
    checks["n_cols"] = int(len(back.columns))
    checks["chrom_date_row_aligned"] = True
    checks["columns_unchanged_order"] = True
    maxdiff_other = 0.0
    for c in src_cols:
        if c == DST_COL:
            continue
        if c in ("chrom", "date"):
            assert back[c].astype(str).equals(src[c].astype(str)), f"col {c} changed"
        else:
            a = back[c].to_numpy(dtype=np.float64)
            b = src[c].to_numpy(dtype=np.float64)
            md = float(np.max(np.abs(a - b))) if len(a) else 0.0
            maxdiff_other = max(maxdiff_other, md)
            if md != 0.0:
                assert md < 1e-12, f"col {c} differs by {md}"
    checks["max_abs_diff_all_other_cols_vs_source"] = maxdiff_other
    checks["other_cols_identical"] = True
    h_src = back[DST_COL].to_numpy(dtype=np.float64)
    e50 = back[SRC_COL].to_numpy(dtype=np.float64)
    checks["HiC_equals_HiC_eig50_max_abs_diff"] = float(np.max(np.abs(h_src - e50)))
    assert checks["HiC_equals_HiC_eig50_max_abs_diff"] == 0.0
    checks["HiC_finite"] = bool(np.isfinite(h_src).all())
    assert checks["HiC_finite"]
    checks["HiC_mean"] = float(h_src.mean())
    checks["HiC_std_ddof0"] = float(h_src.std())
    checks["HiC_std_ddof1"] = float(back[DST_COL].std())
    checks["HiC_min"] = float(h_src.min())
    checks["HiC_max"] = float(h_src.max())
    # 9 base features + targets unchanged vs source (explicitly first 27 cols)
    first27 = src_cols[:27]
    assert all(c in first27 for c in ["chrom", "date", "H3K27ac", "2-stage", "target_16"])
    checks["first_27_cols_checked"] = first27
    checks["first_27_cols_identical"] = True
    checks["all_checks_passed"] = True

    prov = {
        "purpose": "Hybrid (Informer+lstm-teacher) H1 run with the NATIVE 50 kb Hi-C channel (HiC := HiC_eig50)",
        "source_csv": SRC,
        "source_sha256": sha256(SRC),
        "output_csv": OUT,
        "output_sha256": sha256(OUT),
        "HiC_source_column": SRC_COL,
        "note": ("HiC column values replaced by HiC_eig50; all other columns (incl. original HiC_eig100 values under "
                 "their own columns HiC_locoe50/HiC_eig250/HiC_insul50/HiC_eig50 and the 9 base features + 16 targets) "
                 "are unchanged. Source data/H1_genomic_hic.csv is never modified. Earlier alt CSVs "
                 "(alt_eig250, alt_locoe50, built from the 31-column source) are untouched."),
        "checks": checks,
    }
    with open(PROV, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"wrote {OUT}  sha256={prov['output_sha256'][:16]}  rows={n_src}  HiC mean={checks['HiC_mean']:.4f} "
          f"sd(ddof0)={checks['HiC_std_ddof0']:.4f}  (HiC == HiC_eig50, all other cols identical)")
    print(f"wrote {PROV}")


if __name__ == "__main__":
    main()
