#!/usr/bin/env python
"""Write a temp augmented CSV for the H1 alternative Hi-C channels (Phase E ablation).

Copies data/H1_genomic_hic.csv (all 31 columns, same row order) and replaces the `HiC`
column's *values* with the selected candidate column (e.g. HiC_eig250, HiC_locoe50).
All other columns (including the original HiC_* candidates) are unchanged. Output goes to
data/tmp/ only; the source CSV is never modified.

    python scripts/make_alt_hic_csv.py            # writes both eig250 + locoe50 variants
"""
import hashlib
import json
import os

import pandas as pd

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
SRC = os.path.join(PROJ, "data", "H1_genomic_hic.csv")
TMP = os.path.join(PROJ, "data", "tmp")
TARGETS = {"HiC_eig250": "H1_genomic_hic_alt_eig250.csv",
           "HiC_locoe50": "H1_genomic_hic_alt_locoe50.csv"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(TMP, exist_ok=True)
    df = pd.read_csv(SRC)
    src_hash = sha256(SRC)
    prov = {"source_csv": SRC, "source_sha256": src_hash, "rows": int(len(df)), "variants": {}}
    for col, fname in TARGETS.items():
        out = df.copy()
        out["HiC"] = out[col].values
        path = os.path.join(TMP, fname)
        out.to_csv(path, index=False)
        prov["variants"][col] = {"path": path, "sha256": sha256(path),
                                 "HiC_equals_col": True,
                                 "HiC_mean": float(out["HiC"].mean()), "HiC_std": float(out["HiC"].std()),
                                 "nan": int(out["HiC"].isna().sum())}
        print(f"wrote {path}  HiC := {col}  mean={out['HiC'].mean():.4f} std={out['HiC'].std():.4f}")
    with open(os.path.join(TMP, "H1_genomic_hic_alt_provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)


if __name__ == "__main__":
    main()
